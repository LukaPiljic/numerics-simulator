"""Chapter 2.3: systems of conservation laws (shallow water, Euler gas).

Water in a channel and gas in a pipe carry more than one conserved
quantity. Water conserves its depth h (mass) and the discharge hu
(momentum); gas conserves density, momentum and energy. The finite volume
update is the same as for one scalar law, u_i <- u_i - (dt/dx)(F_{i+1/2} -
F_{i-1/2}), only u is now a vector of m numbers per cell, and information
travels along m families of waves with speeds given by the eigenvalues of
the flux Jacobian: u - sqrt(g h) and u + sqrt(g h) for water, u - c, u and
u + c for gas.

A numerical flux only needs those speeds. Rusanov uses the largest one;
HLL (Harten, Lax, van Leer) uses the slowest and the fastest, S_L and S_R,
and replaces the whole Riemann fan by one averaged middle state, the exact
average of the fan between those two waves if the speed estimates bound the
true waves. With such estimates (on a dry bed the front speed u_L + 2 c_L) a
first order HLL step keeps the depth non-negative when water runs onto a dry
bed, as long as the time step respects the CFL condition for those
speeds. MUSCL + Heun needs half that step (see ``fv_solve_system``) and
a positive reconstruction: limiting h and hu separately can
put a tiny depth next to a finite discharge, the face velocity hu/h
explodes and the dry-front speed carries a film of water far ahead of the
front. Reconstructing the primitive variables (h, u) and forming hu = h u
at the faces avoids that, so ``shallow_water`` does it.

The reference solutions solve the Riemann problem exactly: one scalar
equation for the middle depth (or pressure), phi(h*) = f_L(h*) + f_R(h*) +
u_R - u_L = 0, where each f_K is a rarefaction or shock curve. phi is
increasing and concave, so Newton's method (chapter 6) started below the
root converges monotonically.

Contents:
    fluxes          SystemFlux, shallow_water, euler_gas, euler_primitive,
                    euler_conserved
    numerical flux  hll, SYSTEM_FLUXES (Lax-Friedrichs, Rusanov,
                    Lax-Wendroff from conservation, plus HLL)
    solver          fv_solve_system (first order or MUSCL + Heun)
    exact solutions dam_break_exact, euler_riemann_exact, sod_initial,
                    SOD_LEFT, SOD_RIGHT

Conventions:
    - A state array has shape (m, N): row k is the k-th conserved variable,
      the cells run along the last axis. Shallow water: (h, hu). Euler:
      (rho, rho u, E).
    - Numerical fluxes keep the scalar signature F(UL, UR, flux, lam) of
      ``conservation``; UL, UR have shape (m, faces).
    - Cells with h <= DRY (or rho <= DRY) are dry: their velocity is 0.
    - A SystemFlux may carry to_primitive/from_primitive; MUSCL then limits
      the primitive variables instead of the conserved ones.
    - Exact solutions return conserved variables of shape (m, len(x)) so
      they can be compared with the cell averages directly.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch06_iterative_methods.roots import newton
from numprog.part2.ch15_finite_volumes.conservation import (
    LIMITERS,
    FVResult,
    _fit_step,
    lax_friedrichs,
    lax_wendroff,
    muscl_faces,
    rusanov,
)

Array = NDArray[np.float64]

DRY = 1e-12
"""Depth (or density) below which a cell counts as dry."""

# --------------------------------------------------------------------------
# Physical fluxes
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SystemFlux:
    """The flux of a system U_t + f(U)_x = 0 with m conserved variables.

    Attributes:
        f: U -> f(U), both of shape (m, N).
        max_speed: U -> max_k |lambda_k(U)| per cell, shape (N,); sets the
            CFL time step and Rusanov's diffusion.
        eigen: U -> the eigenvalues of the flux Jacobian df/dU, sorted,
            shape (m, N).
        wave_speeds: (UL, UR) -> (S_L, S_R), estimates of the slowest and
            fastest signal at each face, for HLL. None: Davis' estimates
            S_L = min(lambda_1(UL), lambda_1(UR)), S_R = max(lambda_m(UL),
            lambda_m(UR)) from ``eigen``.
        names: names of the conserved variables, for labels.
        name: for labels.
        to_primitive, from_primitive: optional maps U -> W and W -> U, both
            of shape (m, N), between conserved and primitive variables.
            With a limiter, ``fv_solve_system`` reconstructs W at the faces
            and converts back, so positivity and bounded velocities of the
            primitive reconstruction carry over. None: limit U itself.
    """

    f: Callable[[Array], Array]
    max_speed: Callable[[Array], Array]
    eigen: Callable[[Array], Array] | None = None
    wave_speeds: Callable[[Array, Array], tuple[Array, Array]] | None = None
    names: tuple[str, ...] = ()
    name: str = ""
    to_primitive: Callable[[Array], Array] | None = None
    from_primitive: Callable[[Array], Array] | None = None

    @property
    def m(self) -> int:
        """Number of conserved variables."""
        return len(self.names)

    def speeds(self, UL: Array, UR: Array) -> tuple[Array, Array]:
        """(S_L, S_R) at every face, from ``wave_speeds`` or Davis' estimate.

        Raises:
            ValueError: if neither ``wave_speeds`` nor ``eigen`` is set.
        """
        if self.wave_speeds is not None:
            return self.wave_speeds(UL, UR)
        if self.eigen is None:
            raise ValueError("SystemFlux needs eigen or wave_speeds for HLL")
        lamL, lamR = self.eigen(UL), self.eigen(UR)
        return np.minimum(lamL[0], lamR[0]), np.maximum(lamL[-1], lamR[-1])


def _velocity(rho: Array, mom: Array) -> Array:
    """mom / rho where rho > DRY, else 0 (no velocity in a dry cell)."""
    wet = rho > DRY
    return np.where(wet, mom / np.where(wet, rho, 1.0), 0.0)


def shallow_water(g: float = 9.81) -> SystemFlux:
    """The shallow water equations for U = (h, hu):

        h_t + (hu)_x = 0,    (hu)_t + (hu^2 + g h^2 / 2)_x = 0.

    The eigenvalues are u - c and u + c with the gravity wave speed
    c = sqrt(g h). HLL uses Davis' speeds, with the dry-bed front speeds
    u_L + 2 c_L (dry right) and u_R - 2 c_R (dry left). MUSCL reconstructs
    the primitive variables (h, u): u is 0 in dry cells, and the face
    states (h, h u) have depth >= 0 and |u| bounded by the neighbouring
    cell velocities, so no film runs ahead of a dry front.

    Raises:
        ValueError: if g <= 0.
    """
    if not g > 0:
        raise ValueError(f"g must be positive, got {g}")

    def f(U: Array) -> Array:
        h, hu = U[0], U[1]
        u = _velocity(h, hu)
        return np.stack([hu, hu * u + 0.5 * g * h * h])

    def eigen(U: Array) -> Array:
        u = _velocity(U[0], U[1])
        c = np.sqrt(g * np.maximum(U[0], 0.0))
        return np.stack([u - c, u + c])

    def max_speed(U: Array) -> Array:
        u = _velocity(U[0], U[1])
        return np.abs(u) + np.sqrt(g * np.maximum(U[0], 0.0))

    def wave_speeds(UL: Array, UR: Array) -> tuple[Array, Array]:
        hL, hR = np.maximum(UL[0], 0.0), np.maximum(UR[0], 0.0)
        uL, uR = _velocity(hL, UL[1]), _velocity(hR, UR[1])
        cL, cR = np.sqrt(g * hL), np.sqrt(g * hR)
        sL = np.minimum(uL - cL, uR - cR)
        sR = np.maximum(uL + cL, uR + cR)
        dryL, dryR = hL <= DRY, hR <= DRY
        sL = np.where(dryL, uR - 2 * cR, np.where(dryR, uL - cL, sL))
        sR = np.where(dryR, uL + 2 * cL, np.where(dryL, uR + cR, sR))
        return sL, sR

    def to_primitive(U: Array) -> Array:
        return np.stack([U[0], _velocity(U[0], U[1])])

    def from_primitive(W: Array) -> Array:
        h = np.maximum(W[0], 0.0)
        return np.stack([h, h * W[1]])

    return SystemFlux(
        f,
        max_speed,
        eigen,
        wave_speeds,
        ("h", "hu"),
        f"shallow water g = {g:g}",
        to_primitive,
        from_primitive,
    )


def euler_primitive(U: ArrayLike, gamma: float = 1.4) -> tuple[Array, Array, Array]:
    """(rho, u, p) from the conserved (rho, rho u, E) of an ideal gas,
    p = (gamma - 1)(E - rho u^2 / 2)."""
    U = np.asarray(U, dtype=np.float64)
    rho = U[0]
    u = _velocity(rho, U[1])
    return rho, u, (gamma - 1) * (U[2] - 0.5 * U[1] * u)


def euler_conserved(
    rho: ArrayLike, u: ArrayLike, p: ArrayLike, gamma: float = 1.4
) -> Array:
    """(rho, rho u, E) with E = p / (gamma - 1) + rho u^2 / 2, shape (3, N)."""
    rho, u, p = np.broadcast_arrays(
        *(np.asarray(v, dtype=np.float64) for v in (rho, u, p))
    )
    return np.stack([rho, rho * u, p / (gamma - 1) + 0.5 * rho * u * u])


def euler_gas(gamma: float = 1.4) -> SystemFlux:
    """The 1D Euler equations of an ideal gas for U = (rho, rho u, E):

        f(U) = (rho u, rho u^2 + p, (E + p) u),  p = (gamma - 1)(E - rho u^2/2).

    The eigenvalues are u - c, u, u + c with the sound speed
    c = sqrt(gamma p / rho). The middle one carries the contact
    discontinuity, a jump in density that only drifts with the flow.

    Raises:
        ValueError: if gamma <= 1.
    """
    if not gamma > 1:
        raise ValueError(f"gamma must be > 1, got {gamma}")

    def _sound(U: Array) -> tuple[Array, Array, Array, Array]:
        rho, u, p = euler_primitive(U, gamma)
        wet = rho > DRY
        c2 = np.where(wet, gamma * np.maximum(p, 0.0) / np.where(wet, rho, 1.0), 0.0)
        return rho, u, p, np.sqrt(c2)

    def f(U: Array) -> Array:
        _, u, p, _ = _sound(U)
        return np.stack([U[1], U[1] * u + p, (U[2] + p) * u])

    def eigen(U: Array) -> Array:
        _, u, _, c = _sound(U)
        return np.stack([u - c, u, u + c])

    def max_speed(U: Array) -> Array:
        _, u, _, c = _sound(U)
        return np.abs(u) + c

    return SystemFlux(
        f, max_speed, eigen, None, ("rho", "rho u", "E"), f"Euler gamma = {gamma:g}"
    )


# --------------------------------------------------------------------------
# Numerical fluxes
# --------------------------------------------------------------------------


def hll(UL: Array, UR: Array, flux: SystemFlux, lam: float) -> Array:
    """The HLL flux: one constant middle state between the waves S_L <= S_R,

        F = f(UL)                                    if S_L >= 0,
        F = f(UR)                                    if S_R <= 0,
        F = (S_R f_L - S_L f_R + S_L S_R (UR - UL)) / (S_R - S_L)  otherwise.

    If S_L and S_R bound the true waves, the middle state is the exact average
    of the Riemann fan between S_L t and S_R t (integral form of the
    conservation law), and the depth stays non-negative under CFL 1 (first
    order). Davis' estimates can miss a strong shock (Sod: S_R = 1.18, shock
    speed 1.75), and none of this is a guarantee for arbitrary face states,
    see ``fv_solve_system``. Contacts are smeared, since the one middle state
    cannot represent them.

    Raises:
        ValueError: if the flux has neither ``eigen`` nor ``wave_speeds``.

    Cost: two flux evaluations and O(m * faces).
    """
    sL, sR = flux.speeds(UL, UR)
    fL, fR = flux.f(UL), flux.f(UR)
    den = np.where(sR > sL, sR - sL, 1.0)
    mid = (sR * fL - sL * fR + sL * sR * (UR - UL)) / den
    return np.where(sL >= 0, fL, np.where(sR <= 0, fR, mid))


SYSTEM_FLUXES = {
    "Lax-Friedrichs": lax_friedrichs,
    "Rusanov": rusanov,
    "HLL": hll,
    "Lax-Wendroff": lax_wendroff,
}

# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------


def _system_rhs(
    U: Array,
    flux: SystemFlux,
    numflux: Callable,
    lam: float,
    limiter: Callable | None,
    boundary: str,
) -> Array:
    if limiter is not None and flux.to_primitive is not None:
        WL, WR = muscl_faces(flux.to_primitive(U), limiter, boundary)
        UL, UR = flux.from_primitive(WL), flux.from_primitive(WR)
    else:
        UL, UR = muscl_faces(U, limiter, boundary)
    F = numflux(UL, UR, flux, lam)
    return -(F[:, 1:] - F[:, :-1])  # times 1/dx outside


def fv_solve_system(
    U0: ArrayLike,
    dx: float,
    times: Sequence[float],
    flux: SystemFlux,
    numerical_flux: str | Callable = "HLL",
    limiter: str | Callable | None = None,
    cfl: float = 0.9,
    dt: float | None = None,
    boundary: str = "outflow",
    x: ArrayLike | None = None,
) -> FVResult:
    """Evolve the (m, N) cell averages U0 of a system to the output times.

    The same scheme as ``conservation.fv_solve``: forward Euler with the
    numerical flux, or with a limiter MUSCL reconstruction plus Heun's
    method (SSP-RK2). The reconstruction limits every conserved variable,
    or the primitive ones if the flux has ``to_primitive`` (shallow water:
    (h, u)). The time step is dt = cfl dx / max_cells max_speed(U).

    Positivity of the depth (HLL, shallow water): a first order step keeps
    h >= 0 under the CFL condition for the HLL speeds. MUSCL + Heun halves
    that bound, cfl <= 0.5, because each Heun stage is a first order step
    from the two face states of a cell, each standing for half the cell,
    and it needs non-negative face depths (the (h, u) reconstruction of
    ``shallow_water`` gives them). The default cfl = 0.9 is meant for wet
    problems; on a dry bed use cfl <= 0.5 when h >= 0 must be guaranteed.

    Args:
        U0: initial cell averages, shape (m, N).
        dx: cell width.
        times: increasing output times (0 allowed).
        flux: the physical flux of the system.
        numerical_flux: name in SYSTEM_FLUXES or a function F(UL, UR, flux, lam).
        limiter: name in ``conservation.LIMITERS``, a function, or None.
        cfl: CFL number for the adaptive step.
        dt: fixed step instead.
        boundary: "periodic" or "outflow".
        x: cell centres to store (default: centres on [0, N dx]).

    Returns:
        FVResult with U of shape (len(times), m, N).

    Raises:
        ValueError: on a U0 that is not (m, N) with m = flux.m, unknown
            names, decreasing times or non-positive dx, dt, cfl.

    Cost: O(m N) flux evaluations per step (twice with MUSCL); about
    T max|lambda| / (cfl dx) steps.
    """
    U = np.array(U0, dtype=np.float64)
    if U.ndim != 2 or (flux.m and U.shape[0] != flux.m):
        raise ValueError(f"U0 must have shape ({flux.m or 'm'}, N), got {U.shape}")
    if isinstance(numerical_flux, str):
        if numerical_flux not in SYSTEM_FLUXES:
            raise ValueError(f"unknown numerical_flux {numerical_flux!r}")
        numflux = SYSTEM_FLUXES[numerical_flux]
    else:
        numflux = numerical_flux
    if isinstance(limiter, str):
        if limiter not in LIMITERS:
            raise ValueError(f"unknown limiter {limiter!r}")
        lim = LIMITERS[limiter]
    else:
        lim = limiter
    if boundary not in ("periodic", "outflow"):
        raise ValueError(f"boundary must be 'periodic' or 'outflow', got {boundary!r}")
    times = np.asarray(times, dtype=np.float64)
    if np.any(np.diff(times) < 0) or (len(times) and times[0] < 0):
        raise ValueError("times must be non-negative and increasing")
    if dx <= 0 or (dt is not None and dt <= 0) or cfl <= 0:
        raise ValueError("dx, dt and cfl must be positive")
    N = U.shape[1]
    xs = np.asarray(x, dtype=np.float64) if x is not None else dx * (np.arange(N) + 0.5)
    t, steps, out = 0.0, 0, []
    for t_out in times:
        while t < t_out - 1e-14 * max(1.0, t_out):
            if dt is not None:
                h = dt
            else:
                s = float(np.max(flux.max_speed(U)))
                h = np.inf if s == 0 else cfl * dx / s
            h, last = _fit_step(h, t_out - t)
            lam = h / dx
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                if lim is None:
                    U = U + lam * _system_rhs(U, flux, numflux, lam, None, boundary)
                else:
                    U1 = U + lam * _system_rhs(U, flux, numflux, lam, lim, boundary)
                    U2 = U1 + lam * _system_rhs(U1, flux, numflux, lam, lim, boundary)
                    U = 0.5 * (U + U2)
            t = t_out if last else t + h
            steps += 1
            if not np.all(np.isfinite(U)):
                break
        out.append(U.copy())
    return FVResult(xs, times, np.array(out), steps)


# --------------------------------------------------------------------------
# Exact Riemann solutions
# --------------------------------------------------------------------------


def _solve_star(
    phi: Callable[[float], float],
    dphi: Callable[[float], float],
    lower: float,
    guess: float,
    what: str,
) -> float:
    """Root of the increasing, concave phi by Newton (chapter 6).

    Started at ``lower`` when phi(lower) < 0, the iterates increase
    monotonically to the root; otherwise ``guess`` (the two-rarefaction
    value) is already the root.
    """
    x0 = lower if phi(lower) < 0 else guess
    res = newton(phi, dphi, x0, tol=1e-14, maxiter=100)
    if not res.converged or not res.x > 0:
        raise ValueError(f"Newton for the star {what} did not converge")
    return float(res.x)


def dam_break_exact(
    hl: float,
    hr: float,
    x: ArrayLike,
    t: float,
    ul: float = 0.0,
    ur: float = 0.0,
    g: float = 9.81,
    x0: float = 0.0,
) -> Array:
    """Exact solution of the shallow water Riemann problem (a dam break when
    ul = ur = 0): depth hl, velocity ul for x < x0 and hr, ur for x > x0.

    The middle depth h* solves f_L(h*) + f_R(h*) + ur - ul = 0 with
        f_K(h) = 2 (sqrt(g h) - sqrt(g h_K))                     (h <= h_K, rarefaction)
        f_K(h) = (h - h_K) sqrt(g/2 (h + h_K) / (h h_K))         (h > h_K, shock)
    by Newton's method, and u* = (ul + ur)/2 + (f_R(h*) - f_L(h*))/2.
    A dry side (hr = 0: Ritter's solution, front at ul + 2 sqrt(g hl)) or a
    dry middle (ur - ul >= 2(c_L + c_R)) has two rarefactions ending in
    h = 0.

    Returns:
        (h, hu) at the points x, shape (2, len(x)).

    Raises:
        ValueError: for negative depths, both sides dry, t < 0 or g <= 0.

    Cost: a few Newton steps plus O(len(x)).
    """
    if hl < 0 or hr < 0 or (hl == 0 and hr == 0):
        raise ValueError("hl, hr must be >= 0 and not both 0")
    if t < 0 or not g > 0:
        raise ValueError("t must be >= 0 and g > 0")
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    if t == 0:
        h = np.where(x < x0, hl, hr).astype(float)
        u = np.where(x < x0, ul if hl > 0 else 0.0, ur if hr > 0 else 0.0)
        return np.stack([h, h * u])
    xi = (x - x0) / t
    cl, cr = np.sqrt(g * hl), np.sqrt(g * hr)
    h = np.zeros_like(xi)
    u = np.zeros_like(xi)

    def left_fan(m: Array) -> None:
        c = (ul + 2 * cl - xi[m]) / 3
        u[m], h[m] = (ul + 2 * cl + 2 * xi[m]) / 3, c * c / g

    def right_fan(m: Array) -> None:
        c = (-ur + 2 * cr + xi[m]) / 3
        u[m], h[m] = (ur - 2 * cr + 2 * xi[m]) / 3, c * c / g

    if hl == 0 or hr == 0 or ur - ul >= 2 * (cl + cr):  # a dry region
        if hl > 0:
            m = xi < ul - cl
            h[m], u[m] = hl, ul
            left_fan((xi >= ul - cl) & (xi <= ul + 2 * cl))
        if hr > 0:
            m = xi > ur + cr
            h[m], u[m] = hr, ur
            right_fan((xi >= ur - 2 * cr) & (xi <= ur + cr))
        return np.stack([h, h * u])

    def fK(hs: float, hK: float) -> tuple[float, float]:
        if hs <= hK:
            return 2 * (np.sqrt(g * hs) - np.sqrt(g * hK)), np.sqrt(g / hs)
        G = np.sqrt(0.5 * g * (hs + hK) / (hs * hK))
        return (hs - hK) * G, G - (hs - hK) * g / (4 * G * hs * hs)

    def phi(hs: float) -> float:
        return fK(hs, hl)[0] + fK(hs, hr)[0] + ur - ul

    def dphi(hs: float) -> float:
        return fK(hs, hl)[1] + fK(hs, hr)[1]

    guess = (0.5 * (cl + cr) - 0.25 * (ur - ul)) ** 2 / g  # two rarefactions
    hs = _solve_star(phi, dphi, min(hl, hr), guess, "depth")
    us = 0.5 * (ul + ur) + 0.5 * (fK(hs, hr)[0] - fK(hs, hl)[0])
    cs = np.sqrt(g * hs)
    h[:], u[:] = hs, us
    if hs > hl:  # left shock
        m = xi < ul - cl * np.sqrt((hs + hl) * hs / (2 * hl * hl))
        h[m], u[m] = hl, ul
    else:  # left rarefaction
        m = xi < ul - cl
        h[m], u[m] = hl, ul
        left_fan((xi >= ul - cl) & (xi < us - cs))
    if hs > hr:  # right shock
        m = xi > ur + cr * np.sqrt((hs + hr) * hs / (2 * hr * hr))
        h[m], u[m] = hr, ur
    else:
        m = xi > ur + cr
        h[m], u[m] = hr, ur
        right_fan((xi <= ur + cr) & (xi > us + cs))
    return np.stack([h, h * u])


SOD_LEFT = (1.0, 0.0, 1.0)
"""Sod's left state (rho, u, p)."""
SOD_RIGHT = (0.125, 0.0, 0.1)
"""Sod's right state (rho, u, p)."""


def sod_initial(x: ArrayLike, x0: float = 0.5, gamma: float = 1.4) -> Array:
    """Sod's shock tube: SOD_LEFT for x < x0, SOD_RIGHT otherwise, as
    conserved variables of shape (3, len(x))."""
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    left = x < x0
    prim = [np.where(left, a, b) for a, b in zip(SOD_LEFT, SOD_RIGHT, strict=True)]
    return euler_conserved(*prim, gamma=gamma)


def euler_riemann_exact(
    left: Sequence[float],
    right: Sequence[float],
    x: ArrayLike,
    t: float,
    gamma: float = 1.4,
    x0: float = 0.0,
) -> Array:
    """Exact solution of the Riemann problem for the 1D Euler equations.

    left, right are primitive states (rho, u, p). The star pressure p*
    solves f_L(p*) + f_R(p*) + u_R - u_L = 0 with
        f_K(p) = (p - p_K) sqrt(A_K / (p + B_K))                     (p > p_K, shock)
        f_K(p) = 2 c_K/(gamma-1) ((p/p_K)^((gamma-1)/(2 gamma)) - 1)  (rarefaction)
    A_K = 2/((gamma+1) rho_K), B_K = (gamma-1)/(gamma+1) p_K, by Newton's
    method; u* = (u_L + u_R)/2 + (f_R(p*) - f_L(p*))/2. The solution has a
    left wave, the contact at speed u* (density jumps, p and u do not) and
    a right wave.

    Returns:
        (rho, rho u, E) at the points x, shape (3, len(x)).

    Raises:
        ValueError: for non-positive densities or pressures, gamma <= 1,
            t < 0, or data that create a vacuum.

    Cost: a few Newton steps plus O(len(x)).
    """
    rL, uL, pL = (float(v) for v in left)
    rR, uR, pR = (float(v) for v in right)
    if min(rL, pL, rR, pR) <= 0:
        raise ValueError("left and right need positive density and pressure")
    if not gamma > 1 or t < 0:
        raise ValueError("need gamma > 1 and t >= 0")
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    if t == 0:
        lft = x < x0
        prim = [np.where(lft, a, b) for a, b in ((rL, rR), (uL, uR), (pL, pR))]
        return euler_conserved(*prim, gamma=gamma)
    cL, cR = np.sqrt(gamma * pL / rL), np.sqrt(gamma * pR / rR)
    if 2 * (cL + cR) / (gamma - 1) <= uR - uL:
        raise ValueError("the data generate a vacuum")
    z = (gamma - 1) / (2 * gamma)
    G = (gamma - 1) / (gamma + 1)

    def fK(p: float, rK: float, pK: float, cK: float) -> tuple[float, float]:
        if p > pK:
            A, B = 2 / ((gamma + 1) * rK), G * pK
            q = np.sqrt(A / (p + B))
            return (p - pK) * q, q * (1 - 0.5 * (p - pK) / (p + B))
        return (
            2 * cK / (gamma - 1) * ((p / pK) ** z - 1),
            (p / pK) ** (-(gamma + 1) / (2 * gamma)) / (rK * cK),
        )

    def phi(p: float) -> float:
        return fK(p, rL, pL, cL)[0] + fK(p, rR, pR, cR)[0] + uR - uL

    def dphi(p: float) -> float:
        return fK(p, rL, pL, cL)[1] + fK(p, rR, pR, cR)[1]

    guess = ((cL + cR - 0.5 * (gamma - 1) * (uR - uL)) / (cL / pL**z + cR / pR**z)) ** (
        1 / z
    )
    ps = _solve_star(phi, dphi, min(pL, pR), guess, "pressure")
    us = 0.5 * (uL + uR) + 0.5 * (fK(ps, rR, pR, cR)[0] - fK(ps, rL, pL, cL)[0])
    xi = (x - x0) / t
    rho, u, p = np.empty_like(xi), np.full_like(xi, us), np.full_like(xi, ps)

    def side(sign: int, rK: float, uK: float, pK: float, cK: float) -> None:
        """Fill the side left (sign = -1) or right (+1) of the contact."""
        on = (xi > us) if sign > 0 else (xi <= us)
        if ps > pK:  # shock
            rho[on] = rK * (ps / pK + G) / (G * ps / pK + 1)
            S = uK + sign * cK * np.sqrt((gamma + 1) / (2 * gamma) * ps / pK + z)
            out = on & (sign * (xi - S) > 0)
            rho[out], u[out], p[out] = rK, uK, pK
            return
        rho[on] = rK * (ps / pK) ** (1 / gamma)
        cs = cK * (ps / pK) ** z
        head, tail = uK + sign * cK, us + sign * cs
        out = on & (sign * (xi - head) > 0)
        fan = on & ~out & (sign * (xi - tail) > 0)
        rho[out], u[out], p[out] = rK, uK, pK
        uf = 2 / (gamma + 1) * (-sign * cK + 0.5 * (gamma - 1) * uK + xi[fan])
        cf = 2 / (gamma + 1) * (cK - sign * 0.5 * (gamma - 1) * (uK - xi[fan]))
        u[fan] = uf
        rho[fan] = rK * (cf / cK) ** (2 / (gamma - 1))
        p[fan] = pK * (cf / cK) ** (2 * gamma / (gamma - 1))

    side(-1, rL, uL, pL, cL)
    side(+1, rR, uR, pR, cR)
    return euler_conserved(rho, u, p, gamma)
