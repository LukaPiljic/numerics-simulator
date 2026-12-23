"""Chapter 2.3: conservation laws and finite volumes.

A conservation law u_t + f(u)_x = 0 says that the amount of u in an interval
changes only by what flows through its ends. A finite volume method keeps
exactly that: it stores cell averages u_i and updates them with fluxes at
the cell faces,

    u_i^{n+1} = u_i^n - (dt/dx) (F_{i+1/2} - F_{i-1/2}),

so whatever leaves one cell enters its neighbour and the total is conserved
to rounding, also across shocks. Everything else is the choice of the
numerical flux F(u_L, u_R). For transport a stable scheme can still be badly
wrong: the modified equation shows that upwind adds diffusion and
Lax-Wendroff adds dispersion (wiggles). Godunov's theorem says that no
linear scheme can be both second order and free of new extrema; limiters
(MUSCL) get around it by being nonlinear.

Contents:
    fluxes          Flux, advection, burgers, lwr_traffic
    numerical flux  upwind, lax_friedrichs, lax_wendroff, rusanov, godunov,
                    NUMERICAL_FLUXES
    reconstruction  minmod, superbee, van_leer, LIMITERS, muscl_faces
    solver          FVResult, fv_solve (first order or MUSCL + Heun),
                    cfl_dt, cell_centers, cell_averages
    diagnostics     total_variation, l1_error, modified_equation
    exact solutions advect_exact, burgers_riemann

Conventions:
    - Cells i = 0 .. N-1 of width dx = (b - a)/N on [a, b]; u holds cell
      averages. Boundaries: "periodic" or "outflow" (zero-gradient ghosts).
    - A numerical flux has the signature F(uL, uR, flux, lam) with arrays
      uL, uR (the states left and right of every face) and lam = dt/dx.
    - fv_solve chooses dt = cfl * dx / max |f'(u)| in every step (or uses a
      fixed dt if given) and hits the requested output times exactly.
    - Systems (shallow water, Euler) live in ``systems``; muscl_faces,
      lax_friedrichs, rusanov and lax_wendroff also accept (m, N) states.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]

# --------------------------------------------------------------------------
# Physical fluxes
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Flux:
    """A flux function f(u) with its derivative (the wave speed).

    Attributes:
        f, df: u -> f(u) and u -> f'(u), vectorised.
        shape: "linear", "convex" (f'' > 0) or "concave" (f'' < 0); Godunov's
            flux uses it.
        sonic: the point u_s with f'(u_s) = 0 (convex/concave fluxes).
        name: for labels.
    """

    f: Callable[[Array], Array]
    df: Callable[[Array], Array]
    shape: str
    sonic: float = 0.0
    name: str = ""


def advection(a: float = 1.0) -> Flux:
    """f(u) = a u: every profile moves with speed a, unchanged."""
    return Flux(
        lambda u: a * u, lambda u: a + 0 * u, "linear", 0.0, f"advection a = {a:g}"
    )


def burgers() -> Flux:
    """f(u) = u^2 / 2: the speed is u itself, so fast parts overtake slow
    ones and shocks form from smooth data."""
    return Flux(lambda u: 0.5 * u * u, lambda u: u, "convex", 0.0, "Burgers")


def lwr_traffic(v_max: float = 1.0, rho_max: float = 1.0) -> Flux:
    """Lighthill-Whitham-Richards traffic flow: density rho, flux
    f = v_max rho (1 - rho / rho_max). Cars drive at v_max (1 - rho/rho_max);
    the flux is largest at half the maximal density. Waves move with
    f'(rho) = v_max (1 - 2 rho/rho_max): backwards in dense traffic, which
    is why jams travel against the direction of the cars."""
    return Flux(
        lambda r: v_max * r * (1 - r / rho_max),
        lambda r: v_max * (1 - 2 * r / rho_max),
        "concave",
        rho_max / 2,
        "LWR traffic",
    )


# --------------------------------------------------------------------------
# Numerical fluxes F(uL, uR)
# --------------------------------------------------------------------------


def upwind(uL: Array, uR: Array, flux: Flux, lam: float) -> Array:
    """Take the flux from the side the wave comes from (sign of the speed at
    the face average). First order; for linear advection with CFL number 1
    it is exact (a pure shift).

    For a nonlinear flux this choice violates the entropy condition at a
    transonic rarefaction: for Burgers with u_L = -1, u_R = 1 the average
    speed at the jump is 0, both neighbouring fluxes are equal, and the
    unphysical stationary "expansion shock" stays forever. Godunov's flux
    (the exact Riemann solution) opens the fan correctly."""
    a = flux.df(0.5 * (uL + uR))
    return np.where(a >= 0, flux.f(uL), flux.f(uR))


def lax_friedrichs(uL: Array, uR: Array, flux: Flux, lam: float) -> Array:
    """Central flux plus the diffusion (uR - uL) / (2 lam): stable for
    CFL <= 1, first order, very diffusive. Works unchanged for systems
    (states of shape (m, faces))."""
    return 0.5 * (flux.f(uL) + flux.f(uR)) - 0.5 / lam * (uR - uL)


def rusanov(uL: Array, uR: Array, flux: Flux, lam: float) -> Array:
    """Local Lax-Friedrichs: diffusion scaled by the local largest speed
    max(|f'(uL)|, |f'(uR)|) instead of dx/dt. Robust and simple.

    Also works for systems: with a ``systems.SystemFlux`` the states have
    shape (m, faces) and the speed is the largest |eigenvalue| per face."""
    if hasattr(flux, "max_speed"):  # a system: speeds of shape (faces,)
        s = np.maximum(flux.max_speed(uL), flux.max_speed(uR))
    else:
        s = np.maximum(np.abs(flux.df(uL)), np.abs(flux.df(uR)))
    return 0.5 * (flux.f(uL) + flux.f(uR)) - 0.5 * s * (uR - uL)


def lax_wendroff(uL: Array, uR: Array, flux: Flux, lam: float) -> Array:
    """Richtmyer's two-step Lax-Wendroff: the flux at the half time step,
    f(u_half) with u_half = (uL + uR)/2 - lam/2 (f(uR) - f(uL)). Second
    order for smooth solutions, oscillates at jumps."""
    u_half = 0.5 * (uL + uR) - 0.5 * lam * (flux.f(uR) - flux.f(uL))
    return flux.f(u_half)


def godunov(uL: Array, uR: Array, flux: Flux, lam: float) -> Array:
    """Godunov's flux: f at the exact solution of the Riemann problem
    between uL and uR, evaluated at the face.

    For a convex flux it is min_{[uL, uR]} f if uL <= uR and max_{[uR, uL]} f
    otherwise (concave: the other way round); the extremum is either an end
    point or the sonic point. Upwind for linear flux.
    """
    if flux.shape == "linear":
        return upwind(uL, uR, flux, lam)
    lo, hi = np.minimum(uL, uR), np.maximum(uL, uR)
    at_sonic = flux.f(np.clip(flux.sonic, lo, hi))
    fL, fR = flux.f(uL), flux.f(uR)
    ends_min, ends_max = np.minimum(fL, fR), np.maximum(fL, fR)
    if flux.shape == "convex":
        return np.where(uL <= uR, at_sonic, ends_max)  # min is at the sonic point
    return np.where(uL <= uR, ends_min, at_sonic)  # concave


NUMERICAL_FLUXES = {
    "upwind": upwind,
    "Lax-Friedrichs": lax_friedrichs,
    "Lax-Wendroff": lax_wendroff,
    "Rusanov": rusanov,
    "Godunov": godunov,
}

# --------------------------------------------------------------------------
# Slope limiters and MUSCL reconstruction
# --------------------------------------------------------------------------


def minmod(a: Array, b: Array) -> Array:
    """The smaller slope if both have the same sign, else 0 (most cautious)."""
    return np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def superbee(a: Array, b: Array) -> Array:
    """Roe's superbee: the most compressive limiter of Sweby's second-order TVD
    region (sharp, squares off waves)."""
    s1 = minmod(2 * a, b)
    s2 = minmod(a, 2 * b)
    return np.where(np.abs(s1) > np.abs(s2), s1, s2)


def van_leer(a: Array, b: Array) -> Array:
    """Van Leer's harmonic mean 2ab/(a + b) for same signs, else 0 (smooth)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a * b > 0, 2 * a * b / (a + b), 0.0)


def _unlimited(a: Array, b: Array) -> Array:
    return 0.5 * (a + b)


LIMITERS: dict[str, Callable[[Array, Array], Array]] = {
    "minmod": minmod,
    "superbee": superbee,
    "van Leer": van_leer,
    "none (central slope)": _unlimited,
}


def _ghosts(u: Array, boundary: str, g: int) -> Array:
    """Pad g ghost cells on both ends of the last axis (cells)."""
    if boundary == "periodic":
        return np.concatenate([u[..., -g:], u, u[..., :g]], axis=-1)
    if boundary == "outflow":
        lo = np.repeat(u[..., :1], g, axis=-1)
        hi = np.repeat(u[..., -1:], g, axis=-1)
        return np.concatenate([lo, u, hi], axis=-1)
    raise ValueError(f"boundary must be 'periodic' or 'outflow', got {boundary!r}")


def muscl_faces(
    u: Array, limiter: Callable[[Array, Array], Array] | None, boundary: str
) -> tuple[Array, Array]:
    """Left and right states at the N + 1 cell faces.

    Without a limiter the states are the cell averages (first order). With
    one, each cell gets a limited slope s_i = limiter(u_i - u_{i-1},
    u_{i+1} - u_i) and the face states are u_i + s_i/2 (left of face i+1/2)
    and u_{i+1} - s_{i+1}/2 (right of it).

    The cells run along the last axis, so u may also be an (m, N) array of
    m conserved variables (a system); each one is limited on its own.

    Returns:
        (uL, uR) at the faces i - 1/2 for i = 0 .. N (N + 1 faces).
    """
    U = _ghosts(u, boundary, 2)  # U[..., k] = u[..., k - 2]
    s = np.zeros_like(U)
    if limiter is not None:
        d = np.diff(U, axis=-1)
        s[..., 1:-1] = limiter(d[..., :-1], d[..., 1:])
    left = U + 0.5 * s  # value at the right edge of each cell
    right = U - 0.5 * s  # value at the left edge
    n = u.shape[-1]
    # face between cell k-1 and k (k = 0 .. n) in padded indices k+1 | k+2
    return left[..., 1 : n + 2], right[..., 2 : n + 3]


# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FVResult:
    """Snapshots of a finite volume run.

    Attributes:
        x: cell centres.
        times: the output times.
        U: cell averages at those times, shape (len(times), N), or
            (len(times), m, N) for a system (``systems.fv_solve_system``).
        steps: number of time steps taken.
    """

    x: Array
    times: Array
    U: Array
    steps: int


def cell_centers(a: float, b: float, N: int) -> tuple[Array, float]:
    """Centres of N equal cells on [a, b] and their width."""
    if N < 1 or not b > a:
        raise ValueError("need N >= 1 and b > a")
    dx = (b - a) / N
    return a + dx * (np.arange(N) + 0.5), dx


def cell_averages(u0: Callable[[Array], Array], a: float, b: float, N: int) -> Array:
    """Cell averages of u0 by 4-point Gauss-Legendre per cell (exact for
    polynomials up to degree 7; good enough for smooth data and for jumps at
    cell edges)."""
    x, dx = cell_centers(a, b, N)
    g = np.array(
        [-0.861136311594053, -0.339981043584856, 0.339981043584856, 0.861136311594053]
    )
    w = np.array(
        [0.347854845137454, 0.652145154862546, 0.652145154862546, 0.347854845137454]
    )
    pts = x[:, None] + 0.5 * dx * g[None, :]
    return 0.5 * (u0(pts) * w).sum(axis=1)


def cfl_dt(u: Array, flux: Flux, dx: float, cfl: float) -> float:
    """dt = cfl * dx / max |f'(u)|: no wave may cross more than cfl cells."""
    s = float(np.max(np.abs(flux.df(u))))
    return np.inf if s == 0 else cfl * dx / s


def _fit_step(h: float, left: float) -> tuple[float, bool]:
    """Fit the step h into the time left; True if it is the last one.

    A remainder of rounding size joins the last step: a sliver step of its own
    would cost Lax-Friedrichs a full average of the neighbours.
    """
    last = left <= h * (1 + 1e-9)
    return (left if left < h * (1 - 1e-9) else h), last


def _rhs(
    u: Array,
    flux: Flux,
    numflux: Callable,
    lam: float,
    limiter: Callable | None,
    boundary: str,
) -> Array:
    uL, uR = muscl_faces(u, limiter, boundary)
    F = numflux(uL, uR, flux, lam)
    return -(F[1:] - F[:-1])  # times 1/dx outside


def fv_solve(
    u0: ArrayLike,
    dx: float,
    times: Sequence[float],
    flux: Flux,
    numerical_flux: str | Callable = "Godunov",
    limiter: str | Callable | None = None,
    cfl: float = 0.9,
    dt: float | None = None,
    boundary: str = "periodic",
    x: ArrayLike | None = None,
) -> FVResult:
    """Evolve cell averages u0 to the given output times.

    Without a limiter: forward Euler with the numerical flux (first order,
    with the Lax-Wendroff flux second order). With a limiter (MUSCL), the face
    states are reconstructed linearly and the time step is Heun's method
    (SSP-RK2): second order away from extrema and jumps.

    MUSCL for linear advection with the upwind, Godunov or Rusanov flux is TVD
    for cfl <= 1/2 (minmod: 2/3). At a larger cfl, also at the default 0.9,
    new oscillations can appear. With the Lax-Wendroff flux or the limiter
    "none (central slope)" they appear even at a small cfl.

    Args:
        u0: initial cell averages.
        dx: cell width.
        times: increasing output times (0 allowed).
        flux: physical flux.
        numerical_flux: name in NUMERICAL_FLUXES or a function.
        limiter: name in LIMITERS, a function, or None (the cell averages).
        cfl: CFL number for the adaptive step.
        dt: fixed step instead (may violate the CFL condition on purpose).
        boundary: "periodic" or "outflow".
        x: cell centres to store in the result (default: centres on [0, N dx]).

    Raises:
        ValueError: on unknown names, decreasing times or bad arguments.

    Cost: O(N) per step; about T max|f'| / (cfl dx) steps.
    """
    u = np.array(u0, dtype=np.float64)
    if isinstance(numerical_flux, str) and numerical_flux not in NUMERICAL_FLUXES:
        raise ValueError(f"unknown numerical_flux {numerical_flux!r}")
    if isinstance(limiter, str) and limiter not in LIMITERS:
        raise ValueError(f"unknown limiter {limiter!r}")
    numflux = (
        NUMERICAL_FLUXES[numerical_flux]
        if isinstance(numerical_flux, str)
        else numerical_flux
    )
    lim = LIMITERS[limiter] if isinstance(limiter, str) else limiter
    times = np.asarray(times, dtype=np.float64)
    if np.any(np.diff(times) < 0) or (len(times) and times[0] < 0):
        raise ValueError("times must be non-negative and increasing")
    if dx <= 0 or (dt is not None and dt <= 0) or cfl <= 0:
        raise ValueError("dx, dt and cfl must be positive")
    xs = (
        np.asarray(x, dtype=np.float64)
        if x is not None
        else dx * (np.arange(len(u)) + 0.5)
    )
    t, steps, out = 0.0, 0, []
    for t_out in times:
        while t < t_out - 1e-14 * max(1.0, t_out):
            h = dt if dt is not None else cfl_dt(u, flux, dx, cfl)
            h, last = _fit_step(h, t_out - t)
            lam = h / dx
            with np.errstate(over="ignore", invalid="ignore"):
                if lim is None:
                    u = u + lam * _rhs(u, flux, numflux, lam, None, boundary)
                else:
                    u1 = u + lam * _rhs(u, flux, numflux, lam, lim, boundary)
                    u2 = u1 + lam * _rhs(u1, flux, numflux, lam, lim, boundary)
                    u = 0.5 * (u + u2)
            t = t_out if last else t + h
            steps += 1
            if not np.all(np.isfinite(u)):
                break
        out.append(u.copy())
    return FVResult(xs, times, np.array(out), steps)


# --------------------------------------------------------------------------
# Diagnostics and exact solutions
# --------------------------------------------------------------------------


def total_variation(u: ArrayLike, periodic: bool = True) -> float:
    """TV(u) = sum |u_{i+1} - u_i|. A TVD scheme never increases it, so
    monotone data stay monotone: no wiggles appear at a single jump."""
    u = np.asarray(u, dtype=np.float64)
    d = np.diff(np.append(u, u[0])) if periodic else np.diff(u)
    return float(np.sum(np.abs(d)))


def l1_error(u: ArrayLike, v: ArrayLike, dx: float) -> float:
    """Discrete L1 norm dx * sum |u - v| (the natural norm for conservation laws)."""
    return float(dx * np.sum(np.abs(np.asarray(u) - np.asarray(v))))


def modified_equation(
    scheme: str, a: float, dx: float, dt: float
) -> tuple[float, float]:
    """Leading terms of the PDE a scheme for u_t + a u_x = 0 really solves:

        u_t + a u_x = D u_xx + E u_xxx

    with c = a dt/dx the CFL number:
        upwind:          D = |a| dx (1 - |c|) / 2,       E = 0 (to leading order)
        Lax-Friedrichs:  D = dx^2 (1 - c^2) / (2 dt),    E = 0 (to leading order)
        Lax-Wendroff:    D = 0,                          E = a dx^2 (c^2 - 1) / 6

    D > 0 smears profiles (numerical diffusion), E disperses them: waves of
    different wavelength travel at different speeds, leaving wiggles
    behind (Lax-Wendroff's trailing oscillations, since E has the opposite sign
    of a for |c| < 1).

    Raises:
        ValueError: for an unknown scheme.
    """
    c = a * dt / dx
    if scheme == "upwind":
        return abs(a) * dx * (1 - abs(c)) / 2, 0.0
    if scheme == "Lax-Friedrichs":
        return dx * dx * (1 - c * c) / (2 * dt), 0.0
    if scheme == "Lax-Wendroff":
        return 0.0, a * dx * dx * (c * c - 1) / 6
    raise ValueError(f"unknown scheme {scheme!r}")


def advect_exact(
    u0: Callable[[Array], Array], a: float, x: ArrayLike, t: float, period: float = 1.0
) -> Array:
    """u(x, t) = u0(x - a t) on the periodic domain [0, period).

    x - a t is folded into [0, period) before u0 is called; for another
    interval pass a u0 that is itself periodic.
    """
    return u0(np.mod(np.asarray(x, dtype=np.float64) - a * t, period))


def burgers_riemann(
    uL: float, uR: float, x: ArrayLike, t: float, x0: float = 0.0
) -> Array:
    """Exact solution of Burgers' equation with a jump from uL to uR at x0.

    uL > uR: a shock moving with the Rankine-Hugoniot speed (uL + uR)/2.
    uL < uR: a rarefaction fan u = (x - x0)/t between uL t and uR t.
    """
    xi = (np.asarray(x, dtype=np.float64) - x0) / t if t > 0 else None
    if t <= 0:
        return np.where(np.asarray(x) < x0, uL, uR).astype(float)
    if uL > uR:
        s = 0.5 * (uL + uR)
        return np.where(xi < s, uL, uR).astype(float)
    return np.clip(xi, uL, uR)
