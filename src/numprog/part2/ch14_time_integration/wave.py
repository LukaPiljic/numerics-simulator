"""Chapter 2.2: the wave equation u_tt = c^2 Laplace(u) and the leapfrog scheme.

The heat equation forgets: every mode decays. The wave equation remembers:
every mode oscillates forever and the energy

    E = 1/2 integral ( u_t^2 + c^2 |grad u|^2 ) dx

stays constant. A good scheme for it should not damp, and should not grow.

Leapfrog takes the second difference in time and the 5-point (3-point in 1D)
Laplacian Delta_h in space:

    u^{n+1} = 2 u^n - u^{n-1} + (c dt)^2 Delta_h u^n.

It is explicit, second order in space and time, and needs a start value
u^1 = u^0 + dt v^0 + (c dt)^2 / 2 Delta_h u^0 (a Taylor step; plain
u^0 + dt v^0 would cost one order). A grid mode with Delta_h-eigenvalue
-lambda is multiplied per step by a root g of g^2 - (2 - (c dt)^2 lambda) g
+ 1 = 0. The two roots have product 1, so either both lie on the unit circle
(no damping at all) or one is larger than 1 (blow-up). They stay on the
circle iff (c dt)^2 lambda <= 4; the largest eigenvalue is just below
4 d / h^2, which gives the CFL condition

    c dt / h <= 1 / sqrt(d)     (d = 1, 2, 3).

The scheme conserves a discrete energy exactly (to round-off), the staggered
form returned by wave_energy; below the limit this energy is a norm and
bounds the solution. The price is dispersion: short waves travel too slowly,
by the factor wave_phase_speed. In 1D at c dt / h = 1 the recursion is exact
at the grid points (the "magic time step"): the dispersion vanishes. The
whole run is then exact if v0 = 0; a nonzero v0 leaves the O(h^2) error of
the start step.

Contents:
    grids and stability  wave_grid, wave_cfl_limit
    time stepping        WaveResult, wave_leapfrog_1d, wave_leapfrog_2d
    invariants           wave_energy
    exact solutions      dalembert (1D, Dirichlet walls via odd reflection)
    dispersion           wave_phase_speed

Conventions:
    - The domain is [0, L]^d with u = 0 on the boundary (a clamped string, a
      clamped membrane). N interior points per direction, h = L / (N + 1),
      the walls are not stored.
    - 1D states have shape (N,), 2D states shape (N, N) with
      u[i, j] = u(x_i, y_j): the first axis is x.
    - Initial data u0, v0 are arrays of that shape or callables evaluated on
      the grid (f(x) in 1D, f(X, Y) in 2D).
    - The Courant number is nu = c dt / h.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch06_iterative_methods import iterative as it

Array = NDArray[np.float64]
InitialData = ArrayLike | Callable[..., ArrayLike]

_BLOWUP = 1e100


# --------------------------------------------------------------------------
# Grids and the CFL limit
# --------------------------------------------------------------------------


def wave_grid(L: float, N: int) -> Array:
    """The N interior grid points x_j = j h, h = L / (N + 1), j = 1 .. N.

    Raises:
        ValueError: if L <= 0 or N < 1.
    """
    if not L > 0:
        raise ValueError(f"L must be positive, got {L}")
    if N < 1:
        raise ValueError(f"N must be at least 1, got {N}")
    return L * np.arange(1, N + 1) / (N + 1)


def wave_cfl_limit(c: float, h: float, d: int) -> float:
    """CFL limit dt = h / (c sqrt(d)) of the leapfrog step on a d-dimensional grid.

    From (c dt)^2 lambda_max <= 4 with lambda_max -> 4 d / h^2, the largest
    eigenvalue of -Delta_h. On a finite Dirichlet grid lambda_max is
    smaller, so the exact limit is larger by the factor
    1 / sin(N pi / (2 (N + 1))), 1.4 for N = 1 and 1.01 for N = 9: this step
    is stable for every N, and it is the sharp limit as N grows.

    Raises:
        ValueError: if c <= 0, h <= 0, or d is not an integer >= 1.
    """
    if not c > 0:
        raise ValueError(f"c must be positive, got {c}")
    if not h > 0:
        raise ValueError(f"h must be positive, got {h}")
    if isinstance(d, bool) or not isinstance(d, int | np.integer):
        raise ValueError(f"d must be an integer, got {d!r}")
    if d < 1:
        raise ValueError(f"d must be at least 1, got {d}")
    return h / (c * sqrt(d))


# --------------------------------------------------------------------------
# Discrete energy
# --------------------------------------------------------------------------


def _edge_differences(u: Array) -> list[Array]:
    """Differences across every grid edge, walls (u = 0) included, per axis."""
    padded = np.pad(u, 1)
    return [np.diff(padded, axis=a) for a in range(u.ndim)]


def wave_energy(
    u_prev: ArrayLike, u: ArrayLike, c: float, h: float, dt: float
) -> float:
    """Discrete energy of leapfrog between the time levels n (u_prev) and n+1 (u).

        E = h^d / 2 * ( |(u - u_prev) / dt|^2 + c^2 sum_edges D u_prev * D u / h^2 ),

    where D is the difference across one grid edge (walls count as 0) and d
    is u.ndim. The gradient term pairs the two levels, i.e. it is
    c^2 <u_prev, -Delta_h u>; with this staggered form leapfrog conserves E
    exactly in exact arithmetic. E is positive definite (a norm squared) iff
    (c dt)^2 lambda_max < 4, with lambda_max the largest eigenvalue of
    -Delta_h. The CFL condition (wave_cfl_limit) guarantees this on every
    grid; above the exact limit, which lies higher, E can be negative.

    Raises:
        ValueError: if the shapes differ, the arrays are not 1D or 2D, or
            c, h or dt is not positive.

    Cost: O(N^d).
    """
    up = np.array(u_prev, dtype=np.float64)
    uc = np.array(u, dtype=np.float64)
    if up.shape != uc.shape:
        raise ValueError(
            f"u_prev and u must have the same shape, got {up.shape} and {uc.shape}"
        )
    if uc.ndim not in (1, 2) or uc.size == 0:
        raise ValueError(f"u must be a non-empty 1D or 2D array, got shape {uc.shape}")
    if not (c > 0 and h > 0 and dt > 0):
        raise ValueError("need c > 0, h > 0 and dt > 0")
    kinetic = np.sum(((uc - up) / dt) ** 2)
    potential = sum(
        float(np.sum(a * b))
        for a, b in zip(_edge_differences(up), _edge_differences(uc), strict=True)
    )
    return float(0.5 * h**uc.ndim * (kinetic + c**2 * potential / h**2))


# --------------------------------------------------------------------------
# Leapfrog
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class WaveResult:
    """Outcome of a leapfrog run.

    Attributes:
        t: time of every level, t[0] = 0, shape (levels,).
        x: the interior grid points of one axis, shape (N,).
        u: the final level u^n, shape (N,) or (N, N).
        u_prev: the level before it, u^{n-1} (wave_energy(u_prev, u, ...)
            gives the final energy).
        energy: wave_energy between consecutive levels, energy[k] between
            levels k and k+1, shape (levels - 1,).
        max_norm: max |u| at every level, shape (levels,).
        states: every `keep_every`-th level (level 0 first), or None.

    A blow-up (max |u| above 1e100) stops the run early; then
    levels < steps + 1.
    """

    t: Array
    x: Array
    u: Array
    u_prev: Array
    energy: Array
    max_norm: Array
    states: Array | None = None


def _initial(
    data: InitialData, grid: tuple[Array, ...], shape: tuple[int, ...], name: str
) -> Array:
    values = data(*grid) if callable(data) else data
    arr = np.array(values, dtype=np.float64)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _check_run(
    c: float, L: float, N: int, dt: float, steps: int, keep_every: int
) -> Array:
    if not c > 0:
        raise ValueError(f"c must be positive, got {c}")
    if not dt > 0:
        raise ValueError(f"dt must be positive, got {dt}")
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    if keep_every < 0:
        raise ValueError(f"keep_every must be >= 0, got {keep_every}")
    return wave_grid(L, N)


def _laplacian_1d(u: Array, h: float) -> Array:
    """Delta_h u = (u_{j-1} - 2 u_j + u_{j+1}) / h^2 with u = 0 at the walls."""
    out = -2.0 * u
    out[1:] += u[:-1]
    out[:-1] += u[1:]
    return out / (h * h)


def _leapfrog(
    laplacian: Callable[[Array], Array],
    u0: Array,
    v0: Array,
    c: float,
    h: float,
    dt: float,
    steps: int,
    x: Array,
    keep_every: int,
) -> WaveResult:
    """The one leapfrog driver behind wave_leapfrog_1d and wave_leapfrog_2d."""
    s = (c * dt) ** 2
    u_prev = u0
    u = u0 + dt * v0 + 0.5 * s * laplacian(u0)
    norms = [float(np.max(np.abs(u_prev))), float(np.max(np.abs(u)))]
    energy = [wave_energy(u_prev, u, c, h, dt)]
    states = [u_prev.copy()] if keep_every else None
    if states is not None and keep_every == 1:
        states.append(u.copy())
    for k in range(2, steps + 1):
        if not norms[-1] < _BLOWUP:
            break
        u_prev, u = u, 2.0 * u - u_prev + s * laplacian(u)
        norms.append(float(np.max(np.abs(u))))
        energy.append(wave_energy(u_prev, u, c, h, dt))
        if states is not None and k % keep_every == 0:
            states.append(u.copy())
    n = len(norms)
    return WaveResult(
        t=dt * np.arange(n),
        x=x,
        u=u,
        u_prev=u_prev,
        energy=np.array(energy),
        max_norm=np.array(norms),
        states=None if states is None else np.array(states),
    )


def wave_leapfrog_1d(
    c: float,
    L: float,
    N: int,
    u0: InitialData,
    v0: InitialData,
    dt: float,
    steps: int,
    keep_every: int = 0,
) -> WaveResult:
    """Leapfrog for u_tt = c^2 u_xx on [0, L], u(0) = u(L) = 0.

    u0 and v0 (initial displacement and velocity) are arrays of shape (N,)
    or callables f(x) on wave_grid(L, N). The first step is the Taylor step
    u^1 = u^0 + dt v^0 + (c dt)^2 / 2 u0_xx, then
    u^{n+1} = 2 u^n - u^{n-1} + (c dt / h)^2 (u_{j-1} - 2 u_j + u_{j+1})^n.
    Stable for c dt / h <= 1 (wave_cfl_limit(c, h, 1)); then the energy
    wave_energy is conserved to round-off and the error is O(h^2 + dt^2).

    Raises:
        ValueError: for c, L or dt not positive, N < 1, steps < 1,
            keep_every < 0, or u0 / v0 of the wrong shape or not finite.

    Cost: O(N) per step, O(N steps) in total.
    """
    x = _check_run(c, L, N, dt, steps, keep_every)
    h = L / (N + 1)
    a = _initial(u0, (x,), (N,), "u0")
    b = _initial(v0, (x,), (N,), "v0")
    return _leapfrog(
        lambda u: _laplacian_1d(u, h), a, b, c, h, dt, steps, x, keep_every
    )


def wave_leapfrog_2d(
    c: float,
    L: float,
    N: int,
    u0: InitialData,
    v0: InitialData,
    dt: float,
    steps: int,
    keep_every: int = 0,
) -> WaveResult:
    """Leapfrog for u_tt = c^2 (u_xx + u_yy) on [0, L]^2, u = 0 on the boundary.

    u0 and v0 are arrays of shape (N, N) with u[i, j] = u(x_i, y_j), or
    callables f(X, Y) on the grid. The Laplacian is the 5-point stencil of
    chapter 6 (it.Poisson2D, scaled from the unit square to [0, L]^2).
    Stable for c dt / h <= 1 / sqrt(2) (wave_cfl_limit(c, h, 2)); then
    wave_energy is conserved to round-off.

    Raises:
        ValueError: for c, L or dt not positive, N < 1, steps < 1,
            keep_every < 0, or u0 / v0 of the wrong shape or not finite.

    Cost: O(N^2) per step, O(N^2 steps) in total.
    """
    x = _check_run(c, L, N, dt, steps, keep_every)
    h = L / (N + 1)
    X, Y = np.meshgrid(x, x, indexing="ij")
    a = _initial(u0, (X, Y), (N, N), "u0")
    b = _initial(v0, (X, Y), (N, N), "v0")
    A = it.poisson_2d(N)  # -Delta_h on the unit square

    def laplacian(u: Array) -> Array:
        return -A(u.ravel()).reshape(N, N) / (L * L)

    return _leapfrog(laplacian, a, b, c, h, dt, steps, x, keep_every)


# --------------------------------------------------------------------------
# Exact solution and dispersion
# --------------------------------------------------------------------------


def dalembert(
    u0: Callable[[Array], ArrayLike],
    c: float,
    L: float,
    x: ArrayLike,
    t: float,
    V0: Callable[[Array], ArrayLike] | None = None,
) -> Array:
    """d'Alembert's solution of u_tt = c^2 u_xx on [0, L] with u = 0 at both walls.

        u(x, t) = (F(x - ct) + F(x + ct)) / 2 + (G(x + ct) - G(x - ct)) / (2c),

    where F is the odd, 2L-periodic extension of u0 (the walls reflect a
    wave with a sign change) and G the even, 2L-periodic extension of V0,
    an antiderivative of the initial velocity v0 on [0, L] (None: v0 = 0).
    u0 must vanish at 0 and L.

    Raises:
        ValueError: if c <= 0 or L <= 0.
    """
    if not c > 0:
        raise ValueError(f"c must be positive, got {c}")
    if not L > 0:
        raise ValueError(f"L must be positive, got {L}")
    xs = np.asarray(x, dtype=np.float64)

    def reduce(z: Array) -> Array:  # into [-L, L)
        return np.mod(z + L, 2 * L) - L

    def F(z: Array) -> Array:
        r = reduce(z)
        return np.sign(r) * np.asarray(u0(np.abs(r)), dtype=np.float64)

    u = 0.5 * (F(xs - c * t) + F(xs + c * t))
    if V0 is not None:

        def G(z: Array) -> Array:
            return np.asarray(V0(np.abs(reduce(z))), dtype=np.float64)

        u = u + (G(xs + c * t) - G(xs - c * t)) / (2 * c)
    return u


def wave_phase_speed(courant: float, theta: ArrayLike) -> Array:
    """Numerical over exact phase speed of 1D leapfrog for a wave e^{i(kx - wt)}.

    Inserting the wave into the scheme gives the discrete dispersion
    relation sin(w dt / 2) = nu sin(theta / 2), with nu = c dt / h and
    theta = k h in (0, pi]. The ratio is

        c_num / c = 2 arcsin(nu sin(theta / 2)) / (nu theta),

    1 for long waves (theta -> 0), below 1 for short ones, and exactly 1
    for every theta at nu = 1. The spatial part alone (dt -> 0) gives
    sin(theta / 2) / (theta / 2); compare semi_discrete_symbol, which does
    the same for first derivatives.

    Raises:
        ValueError: if courant is not in (0, 1] (above 1 the arcsin has no
            real value: the scheme is unstable) or theta is not in (0, pi].

    Cost: O(len(theta)).
    """
    if not 0 < courant <= 1:
        raise ValueError(f"courant must be in (0, 1], got {courant}")
    th = np.asarray(theta, dtype=np.float64)
    if np.any(th <= 0) or np.any(th > np.pi):
        raise ValueError("theta must lie in (0, pi]")
    arg = np.minimum(courant * np.sin(th / 2), 1.0)
    return 2 * np.arcsin(arg) / (courant * th)
