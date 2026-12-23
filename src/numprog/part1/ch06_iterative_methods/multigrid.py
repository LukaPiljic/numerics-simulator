"""Chapter 6b: geometric multigrid and its Fourier analysis.

Relaxation (Jacobi, Gauss-Seidel) damps the oscillatory part of the error
in a few sweeps but hardly touches the smooth part, which is why its
iteration count grows with the grid. On a grid with twice the mesh width a
smooth error looks oscillatory again. Multigrid smooths, moves the residual
to the coarser grid, solves the error equation there recursively and
interpolates the correction back. Every grid removes the error it is good
at, so the number of cycles does not depend on N and the solver is O(n).
Local Fourier analysis predicts the factor per cycle before any code runs.

One coarse-grid correction, the building block of every cycle, in six
steps: smooth (nu1 sweeps), compute the residual r = f - A u, restrict it
to the coarse grid, solve the coarse error equation A_c e_c = r_c,
interpolate e_c back to the fine grid and add it, smooth again (nu2
sweeps). A cycle replaces the exact coarse solve by the same steps one
level down.

Contents:
    transfer, 1D        restrict_1d (full weighting or injection),
                        prolong_1d (linear interpolation)
    two-grid, 1D        two_grid_step_1d, TwoGridStages (every
                        intermediate vector of one coarse-grid correction)
    1D model problem    multigrid_1d (V-/W-cycles for -u'' = f),
                        full_multigrid_1d (FMG, nested iteration)
    2D model problem    multigrid_2d (V-/W-cycles for sigma u - Laplace(u) = f
                        on the Poisson2D grid), full_multigrid_2d
    preconditioner      multigrid_preconditioner (one V-cycle, for
                        iterative.pcg)
    Fourier analysis    smoothing_factor, two_grid_factor

Conventions:
    - Grids have N = 2^L - 1 interior points per side and zero Dirichlet
      boundary values; the coarsest grid is a single point, solved exactly.
      2D vectors are flat and lexicographic, as for iterative.Poisson2D.
    - Smoother: damped Jacobi, omega = 2/3 in 1D and 4/5 in 2D. Transfer:
      full weighting and (bi)linear interpolation; FMG interpolates the
      solution with cubic interpolation. Coarse operators are rediscretised
      with mesh width 2h.
    - cycle="V" visits each coarse grid once per cycle (gamma = 1), "W"
      twice (gamma = 2).
    - Signs: the error equation is solved for the correction that is
      *added*, A_c e_c = r_c with r = f - A u, then u <- u + P e_c (P the
      interpolation), so e_c approximates x* - u. Texts that define the
      error as u - x* solve A_c e_c = -r_c and subtract, u <- u - P e_c:
      the same vector, with both signs flipped.
    - The solvers return iterative.IterResult with the relative residual
      history, like every solver of numprog.part1.ch06_iterative_methods.iterative.
    - Inputs are copied, never modified; complex input is refused with a
      ValueError (a float64 copy would drop the imaginary part).
    - The cycles need nu >= 1 smoothing steps per level (without
      smoothing nothing removes the oscillatory error); only the single
      two-grid step and the Fourier analysis allow nu1 = nu2 = 0.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch04_direct_solvers.linear_direct import thomas
from numprog.part1.ch06_iterative_methods.iterative import (
    IterResult,
    Poisson2D,
    Preconditioner,
    _check_rhs,
    _iterate,
    _reject_complex,
    poisson_2d,
)

_CYCLES = {"V": 1, "W": 2}  # gamma: coarse-grid visits per level


def _cycle_gamma(cycle: str) -> int:
    if cycle not in _CYCLES:
        raise ValueError(f"cycle must be 'V' or 'W', got {cycle!r}")
    return _CYCLES[cycle]


def _check_nu(nu: int) -> None:
    if nu < 1:
        raise ValueError(f"nu must be >= 1, got {nu}")


def _laplace_1d(u: NDArray[np.float64], h: float) -> NDArray[np.float64]:
    """(2 u_i - u_{i-1} - u_{i+1}) / h^2 with zero boundary values."""
    p = np.pad(u, 1)
    return (2 * u - p[:-2] - p[2:]) / h**2


_RESTRICTIONS = ("full_weighting", "injection")


def restrict_1d(r: ArrayLike, kind: str = "full_weighting") -> NDArray[np.float64]:
    """Move a fine-grid vector (n = 2m + 1 interior points) to the coarse grid.

    Coarse point j (0-based) sits on fine point 2j + 1. Full weighting
    averages it with its two fine neighbours, stencil [1 2 1] / 4:

        r_c[j] = (r[2j] + 2 r[2j + 1] + r[2j + 2]) / 4;

    injection simply copies the value, r_c[j] = r[2j + 1]. Full weighting
    is (1/2) times the transpose of linear interpolation P, so R A P = A_c
    for the rediscretised coarse operator (the Galerkin product), and it
    damps the oscillatory part that the coarse grid cannot represent.

    Injection is fine for restricting a smooth *solution*, but not for the
    residual of the coarse-grid correction: R_inj A P = 2 A_c, and the
    rough part of a residual (of order 1/h^2) is passed on unfiltered,
    aliased to a smooth coarse mode, and overcorrected. One two-grid cycle
    can then make the error much larger (transient growth: the norm of
    the two-grid matrix grows like n^2), although its spectral radius
    still looks small. Use full weighting for residuals.

    Raises:
        ValueError: for an unknown kind, a complex r, or unless r is 1-D
            with an odd length >= 3.

    Cost: O(n).
    """
    if kind not in _RESTRICTIONS:
        raise ValueError(f"kind must be one of {_RESTRICTIONS}, got {kind!r}")
    _reject_complex(r, "r")
    r = np.asarray(r, dtype=np.float64)
    if r.ndim != 1 or len(r) < 3 or len(r) % 2 == 0:
        raise ValueError(f"r must be 1-D with an odd length >= 3, got {r.shape}")
    if kind == "injection":
        return r[1::2].copy()
    return (r[0:-2:2] + 2 * r[1::2] + r[2::2]) / 4


def prolong_1d(e_c: ArrayLike, n: int | None = None) -> NDArray[np.float64]:
    """Linear interpolation from m coarse points to n = 2m + 1 fine points.

    Fine points on a coarse point copy its value, the others in between
    take the mean of their two coarse neighbours, with the boundary value
    0 as the neighbour of the first and last fine point. So it reproduces
    exactly a vector that is linear between neighbouring coarse points and
    0 at both ends (a correction, which vanishes on a Dirichlet boundary),
    but not a linear function with a non-zero boundary value: from
    (1/4, 1/2, 3/4) the last fine point gets 3/8 instead of 7/8. (Full
    weighting, restrict_1d, keeps every linear vector at the coarse
    points.)

    Args:
        e_c: coarse values, length m >= 1.
        n: fine length; must be 2m + 1 (the default).

    Raises:
        ValueError: unless e_c is real, 1-D and non-empty and n = 2m + 1.

    Cost: O(n).
    """
    _reject_complex(e_c, "e_c")
    e_c = np.asarray(e_c, dtype=np.float64)
    if e_c.ndim != 1 or len(e_c) == 0:
        raise ValueError(f"e_c must be 1-D and non-empty, got shape {e_c.shape}")
    m = len(e_c)
    if n is None:
        n = 2 * m + 1
    if n != 2 * m + 1:
        raise ValueError(f"n must be 2 len(e_c) + 1 = {2 * m + 1}, got {n}")
    e = np.zeros(n)
    e[1::2] = e_c  # coarse points
    padded = np.pad(e_c, 1)
    e[0::2] = (padded[:-1] + padded[1:]) / 2
    return e


def _restrict_1d(r: NDArray[np.float64]) -> NDArray[np.float64]:
    """Full weighting (restrict_1d without the checks, for the cycles)."""
    return (r[0:-2:2] + 2 * r[1::2] + r[2::2]) / 4


_prolong_1d = prolong_1d


@dataclass(frozen=True, eq=False)
class TwoGridStages:
    """Every intermediate vector of one coarse-grid correction (1D).

    Attributes:
        smoothed: u after nu1 pre-smoothing sweeps.
        residual: r = f - A u for the smoothed u (fine grid).
        coarse_residual: r_c, the restricted residual.
        coarse_error: e_c, the exact solution of A_c e_c = r_c.
        correction: P e_c, the interpolated correction (fine grid).
        corrected: smoothed + correction.
        result: corrected after nu2 post-smoothing sweeps.
    """

    smoothed: NDArray[np.float64]
    residual: NDArray[np.float64]
    coarse_residual: NDArray[np.float64]
    coarse_error: NDArray[np.float64]
    correction: NDArray[np.float64]
    corrected: NDArray[np.float64]
    result: NDArray[np.float64]


def two_grid_step_1d(
    u: ArrayLike,
    f: ArrayLike,
    nu1: int = 2,
    nu2: int = 2,
    omega: float = 2.0 / 3.0,
    restriction: str = "full_weighting",
) -> TwoGridStages:
    """One two-grid cycle for -u'' = f on (0, 1), u(0) = u(1) = 0, in steps.

    1. nu1 damped Jacobi sweeps u <- u + omega (h^2 / 2) (f - A u);
    2. the residual r = f - A u, A = tridiag(-1, 2, -1) / h^2;
    3. r_c = restrict_1d(r, restriction) on the m = (n - 1) / 2 coarse points;
    4. the coarse error equation A_c e_c = r_c with A_c the same stencil for
       mesh width 2h, solved exactly (Thomas algorithm of chapter 4);
    5. u <- u + prolong_1d(e_c);
    6. nu2 damped Jacobi sweeps.

    Steps 2-5 are the coarse-grid correction: if A_c e_c = r_c held on the
    fine grid it would remove the error exactly; on the coarse grid it
    removes the smooth part, which the smoother leaves behind. The repeated
    step multiplies the error by a fixed matrix whose spectral radius is
    the two-grid factor (two_grid_factor predicts it for full weighting).

    Args:
        u: current approximation at the n interior points (n odd, >= 3).
        f: right-hand side at the same points.
        nu1, nu2: pre- and post-smoothing sweeps, >= 0.
        omega: Jacobi damping, in (0, 1].
        restriction: "full_weighting" or "injection".

    Returns:
        TwoGridStages with all intermediate vectors; .result is the new u.

    Raises:
        ValueError: on shape errors, complex u or f, negative nu1 / nu2,
            omega outside (0, 1] or an unknown restriction.

    Cost: O((nu1 + nu2 + 2) n).
    """
    _reject_complex(u, "u")
    _reject_complex(f, "f")
    u = np.array(u, dtype=np.float64)
    f = np.array(f, dtype=np.float64)
    if u.ndim != 1 or len(u) < 3 or len(u) % 2 == 0:
        raise ValueError(f"u must be 1-D with an odd length >= 3, got {u.shape}")
    if f.shape != u.shape:
        raise ValueError(f"f must have shape {u.shape}, got {f.shape}")
    if nu1 < 0 or nu2 < 0:
        raise ValueError(f"nu1 and nu2 must be >= 0, got {nu1}, {nu2}")
    if not 0 < omega <= 1:
        raise ValueError(f"omega must lie in (0, 1], got {omega}")
    n = len(u)
    h = 1.0 / (n + 1)
    for _ in range(nu1):
        u = u + omega * (f - _laplace_1d(u, h)) * h**2 / 2
    smoothed = u
    r = f - _laplace_1d(u, h)
    rc = restrict_1d(r, restriction)
    m, H = len(rc), 2 * h
    off = np.full(m - 1, -1.0 / H**2)
    ec = thomas(off, np.full(m, 2.0 / H**2), off, rc)
    corr = prolong_1d(ec, n)
    corrected = u + corr
    u = corrected
    for _ in range(nu2):
        u = u + omega * (f - _laplace_1d(u, h)) * h**2 / 2
    return TwoGridStages(smoothed, r, rc, ec, corr, corrected, u)


def _mg_cycle(
    u: NDArray[np.float64], f: NDArray[np.float64], h: float, nu: int, gamma: int
) -> NDArray[np.float64]:
    """One multigrid cycle for -u'' = f; gamma = 1 is the V-, gamma = 2 the W-cycle."""
    n = len(u)
    if n == 1:
        return np.array([f[0] * h**2 / 2])  # exact on the coarsest grid
    omega = 2.0 / 3.0  # damped Jacobi: kills high frequencies, the smoother
    for _ in range(nu):
        u = u + omega * (f - _laplace_1d(u, h)) * h**2 / 2
    rc = _restrict_1d(f - _laplace_1d(u, h))
    ec = np.zeros(len(rc))
    for _ in range(gamma):  # gamma cycles on the error equation
        ec = _mg_cycle(ec, rc, 2 * h, nu, gamma)
    u = u + _prolong_1d(ec, n)
    for _ in range(nu):
        u = u + omega * (f - _laplace_1d(u, h)) * h**2 / 2
    return u


def _check_rhs_1d(f: ArrayLike) -> NDArray[np.float64]:
    _reject_complex(f, "f")
    f = np.array(f, dtype=np.float64)
    n = len(f) if f.ndim == 1 else 0
    if n < 3 or (n + 1) & n != 0:
        raise ValueError("f needs N = 2^L - 1 >= 3 interior values")
    return f


def multigrid_1d(
    f: ArrayLike,
    nu: int = 2,
    tol: float = 1e-8,
    maxiter: int = 50,
    cycle: str = "V",
) -> IterResult:
    """Solve -u'' = f on (0, 1), u(0) = u(1) = 0, with multigrid cycles.

    Smoothing (damped Jacobi, omega = 2/3) removes the oscillatory part of
    the error in a few sweeps but barely touches the smooth part. On a grid
    with twice the mesh width that smooth part is oscillatory again, so the
    residual is restricted (full weighting), the error equation is solved
    recursively, and the correction is interpolated back. The V-cycle visits
    each coarse grid once per cycle, the W-cycle twice (it solves the coarse
    error equation more accurately and comes closer to the two-grid factor,
    see two_grid_factor). The number of cycles needed is independent of N.

    Args:
        f: right-hand side at the N = 2^L - 1 interior points, L >= 2.
        nu: pre- and post-smoothing steps per level, >= 1.
        cycle: "V" (gamma = 1) or "W" (gamma = 2).

    Raises:
        ValueError: unless f is real and 1-D with N + 1 a power of two and
            N >= 3, for nu < 1, or for an unknown cycle.

    Cost: O(N) per V-cycle, O(N log N) per W-cycle (each of the log N levels
    costs O(N) because it is visited 2^l times with N / 2^l points).
    """
    f = _check_rhs_1d(f)
    _check_nu(nu)
    gamma = _cycle_gamma(cycle)
    n = len(f)
    h = 1.0 / (n + 1)
    return _iterate(
        lambda u, r: _mg_cycle(u, f, h, nu, gamma),
        lambda u: _laplace_1d(u, h),
        f,
        np.zeros(n),
        tol,
        maxiter,
        False,
    )


def _fmg_interpolate(u: NDArray[np.float64]) -> NDArray[np.float64]:
    """Cubic interpolation of a coarse solution (1D or 2D, zero boundary).

    FMG interpolates the solution itself, not a smooth error, so it needs a
    higher order than the discretisation: linear interpolation would leave an
    O(h^2) error several times the discretisation error. Applied along each
    axis: (-1, 9, 9, -1) / 16 in the interior, one-sided (5, 15, -5, 1) / 16
    next to the boundary; linear on grids with fewer than 3 points.
    """
    for axis in range(u.ndim):
        c = np.moveaxis(u, axis, 0)
        m = c.shape[0]
        P = np.pad(c, [(1, 1)] + [(0, 0)] * (c.ndim - 1))
        out = np.zeros((2 * m + 1, *c.shape[1:]))
        out[1::2] = c
        if m < 3:
            out[0::2] = (P[:-1] + P[1:]) / 2
        else:
            out[2:-2:2] = (-P[:-3] + 9 * P[1:-2] + 9 * P[2:-1] - P[3:]) / 16
            out[0] = (5 * P[0] + 15 * P[1] - 5 * P[2] + P[3]) / 16
            out[-1] = (5 * P[-1] + 15 * P[-2] - 5 * P[-3] + P[-4]) / 16
        u = np.moveaxis(out, 0, axis)
    return u


def full_multigrid_1d(
    f: ArrayLike,
    nu: int = 2,
    cycles: int = 1,
    cycle: str = "V",
    tol: float = 1e-8,
    maxiter: int = 0,
) -> IterResult:
    """Full multigrid (FMG, nested iteration) for -u'' = f, u(0) = u(1) = 0.

    Restrict f to every grid (full weighting), solve the one-point problem
    exactly, then work upwards: interpolate the coarse solution (cubic, see
    _fmg_interpolate) to the next finer grid as its start value and improve
    it by `cycles` multigrid cycles. The start value differs from the fine
    discrete solution by about the coarse discretisation error, O(h^2), so
    one cycle per level is enough: a single pass ends at discretisation
    accuracy for O(N) work, about the cost of two V-cycles.

    Args:
        f: right-hand side at the N = 2^L - 1 interior points, L >= 2.
        nu: pre- and post-smoothing steps per level, >= 1.
        cycles: multigrid cycles per level in the FMG pass, >= 1.
        cycle: "V" or "W", the cycle used on every level.
        tol, maxiter: after the pass, run up to maxiter further cycles on the
            finest grid until the relative residual is <= tol (default: none).

    Returns:
        IterResult whose residuals[0] is the relative residual after the FMG
        pass; iterations counts only the extra cycles.

    Raises:
        ValueError: unless f is real and 1-D with N = 2^L - 1 >= 3,
            nu >= 1, cycles >= 1 and cycle is "V" or "W".

    Cost: O(N) for the pass with V-cycles (the levels form a geometric
    series N + N/2 + ...), O(N log N) with W-cycles; O(N) per extra V-cycle.
    """
    f = _check_rhs_1d(f)
    _check_nu(nu)
    gamma = _cycle_gamma(cycle)
    if cycles < 1:
        raise ValueError(f"cycles must be >= 1, got {cycles}")
    levels = [f]
    while len(levels[-1]) > 1:
        levels.append(_restrict_1d(levels[-1]))
    u = levels[-1] * 0.25 / 2  # exact on the coarsest grid (h = 1/2)
    for fl in reversed(levels[:-1]):
        n = len(fl)
        h = 1.0 / (n + 1)
        u = _fmg_interpolate(u)
        for _ in range(cycles):
            u = _mg_cycle(u, fl, h, nu, gamma)
    h = 1.0 / (len(f) + 1)
    return _iterate(
        lambda x, r: _mg_cycle(x, f, h, nu, gamma),
        lambda x: _laplace_1d(x, h),
        f,
        u,
        tol,
        maxiter,
        False,
    )


def _laplace_2d(U: NDArray[np.float64], h: float, shift: float) -> NDArray[np.float64]:
    """shift * U - Laplace(U) on a square grid with zero boundary values."""
    P = np.pad(U, 1)
    lap = 4 * U - P[:-2, 1:-1] - P[2:, 1:-1] - P[1:-1, :-2] - P[1:-1, 2:]
    return lap / h**2 + shift * U


def _restrict_2d(R: NDArray[np.float64]) -> NDArray[np.float64]:
    """Full weighting [1 2 1; 2 4 2; 1 2 1] / 16 onto the coarse grid."""
    Rp = np.pad(R, 1)
    # coarse point (I, J) sits on fine point (2I + 1, 2J + 1), i.e. padded
    # index 2I + 2; weights 4 (centre), 2 (edges), 1 (corners) / 16
    c, lo, hi = slice(2, -1, 2), slice(1, -2, 2), slice(3, None, 2)
    return (
        4 * Rp[c, c]
        + 2 * (Rp[lo, c] + Rp[hi, c] + Rp[c, lo] + Rp[c, hi])
        + (Rp[lo, lo] + Rp[lo, hi] + Rp[hi, lo] + Rp[hi, hi])
    ) / 16


def _prolong_2d(Ec: NDArray[np.float64], N: int) -> NDArray[np.float64]:
    """Bilinear interpolation from the coarse grid to N x N fine points."""
    Ec = np.pad(Ec, 1)
    E = np.zeros((N + 2, N + 2))
    E[0::2, 0::2] = Ec
    E[1::2, 0::2] = (Ec[:-1, :] + Ec[1:, :]) / 2
    E[0::2, 1::2] = (Ec[:, :-1] + Ec[:, 1:]) / 2
    E[1::2, 1::2] = (Ec[:-1, :-1] + Ec[1:, :-1] + Ec[:-1, 1:] + Ec[1:, 1:]) / 4
    return E[1:-1, 1:-1]


def _mg_cycle_2d(
    U: NDArray[np.float64],
    F: NDArray[np.float64],
    h: float,
    shift: float,
    nu: int,
    gamma: int = 1,
) -> NDArray[np.float64]:
    """One V- (gamma = 1) or W-cycle (gamma = 2) for shift u - Laplace(u) = f."""
    N = U.shape[0]
    d = 4 / h**2 + shift  # the diagonal
    if N == 1:
        return F / d  # exact on the coarsest grid
    omega = 0.8  # damped Jacobi, the best smoother weight for the 2D stencil
    for _ in range(nu):
        U = U + omega * (F - _laplace_2d(U, h, shift)) / d
    Rc = _restrict_2d(F - _laplace_2d(U, h, shift))
    Ec = np.zeros_like(Rc)
    for _ in range(gamma):
        Ec = _mg_cycle_2d(Ec, Rc, 2 * h, shift, nu, gamma)
    U = U + _prolong_2d(Ec, N)
    for _ in range(nu):
        U = U + omega * (F - _laplace_2d(U, h, shift)) / d
    return U


def _check_multigrid_grid(N: int) -> None:
    if N < 3 or (N + 1) & N != 0:
        raise ValueError(f"multigrid needs N = 2^L - 1 >= 3 points per side, got {N}")


def _grid_side(f: NDArray[np.float64]) -> int:
    N = int(np.sqrt(f.size) + 0.5)
    if f.ndim != 1 or N * N != f.size:
        raise ValueError("f must be a flat array of N^2 values")
    _check_multigrid_grid(N)
    return N


def multigrid_2d(
    f: ArrayLike,
    shift: float = 0.0,
    nu: int = 2,
    x0: ArrayLike | None = None,
    tol: float = 1e-8,
    maxiter: int = 50,
    cycle: str = "V",
) -> IterResult:
    """Solve shift u - Laplace(u) = f on the unit square with multigrid cycles.

    The 2D version of multigrid_1d, on the Poisson2D grid (zero boundary,
    lexicographic order): damped Jacobi smoothing (omega = 4/5), full
    weighting restriction (stencil [1 2 1; 2 4 2; 1 2 1] / 16), bilinear
    interpolation, and the same operator rediscretised with mesh width 2h
    on every coarser grid, down to a single point. shift >= 0 covers one
    implicit Euler step of the heat equation (shift = 1/dt). The number of
    cycles is independent of N, so the solver is O(n).

    Args:
        f: right-hand side at the N^2 interior points (flat, lexicographic),
            N = 2^L - 1 >= 3.
        shift: sigma >= 0.
        nu: pre- and post-smoothing steps per level, >= 1.
        x0: start vector (default zero), e.g. the previous time step.
        cycle: "V" (gamma = 1) or "W" (gamma = 2).

    Raises:
        ValueError: unless f is real with N = 2^L - 1 >= 3, shift >= 0,
            nu >= 1, x0 fits (and is real) and cycle is "V" or "W".

    Cost: O(n) per V- or W-cycle, n = N^2 (in 2D a level has a quarter of
    the points, so even visiting it twice halves the work).
    """
    _reject_complex(f, "f")
    f = np.asarray(f, dtype=np.float64)
    N = _grid_side(f)
    _check_nu(nu)
    gamma = _cycle_gamma(cycle)
    A = poisson_2d(N, shift)
    b, x = _check_rhs(f, A.n, x0)
    h = A.h

    def step(x: NDArray, r: NDArray) -> NDArray:
        U = x.reshape(N, N)
        return _mg_cycle_2d(U, b.reshape(N, N), h, A.shift, nu, gamma).ravel()

    return _iterate(step, A, b, x, tol, maxiter, False)


def full_multigrid_2d(
    f: ArrayLike,
    shift: float = 0.0,
    nu: int = 2,
    cycles: int = 1,
    cycle: str = "V",
    tol: float = 1e-8,
    maxiter: int = 0,
) -> IterResult:
    """Full multigrid for shift u - Laplace(u) = f on the unit square.

    The 2D version of full_multigrid_1d: restrict f to every grid, solve
    the one-point problem, then interpolate (bicubic, see _fmg_interpolate)
    and apply `cycles` cycles of multigrid_2d on each finer grid. One pass
    reaches the discretisation error O(h^2); the W-cycle leaves an algebraic
    error well below it, the V-cycle one of the same size.

    Args:
        f: right-hand side at the N^2 interior points (flat, lexicographic),
            N = 2^L - 1 >= 3.
        shift: sigma >= 0.
        nu: pre- and post-smoothing steps per level, >= 1.
        cycles: cycles per level in the FMG pass, >= 1.
        cycle: "V" or "W".
        tol, maxiter: optional extra cycles on the finest grid afterwards.

    Returns:
        IterResult whose residuals[0] is the relative residual after the FMG
        pass; iterations counts only the extra cycles.

    Raises:
        ValueError: unless f is real with N = 2^L - 1 >= 3, shift >= 0,
            nu >= 1, cycles >= 1 and cycle is "V" or "W".

    Cost: O(n) for the pass, n = N^2, about the work of 4/3 cycles per
    finest-grid cycle used.
    """
    _reject_complex(f, "f")
    f = np.array(f, dtype=np.float64)
    N = _grid_side(f)
    _check_nu(nu)
    gamma = _cycle_gamma(cycle)
    if cycles < 1:
        raise ValueError(f"cycles must be >= 1, got {cycles}")
    A = poisson_2d(N, shift)
    levels = [f.reshape(N, N)]
    while levels[-1].shape[0] > 1:
        levels.append(_restrict_2d(levels[-1]))
    U = levels[-1] / (4 / 0.5**2 + A.shift)  # exact on the coarsest grid
    for Fl in reversed(levels[:-1]):
        n = Fl.shape[0]
        h = 1.0 / (n + 1)
        U = _fmg_interpolate(U)
        for _ in range(cycles):
            U = _mg_cycle_2d(U, Fl, h, A.shift, nu, gamma)

    def step(x: NDArray, r: NDArray) -> NDArray:
        return _mg_cycle_2d(x.reshape(N, N), levels[0], A.h, A.shift, nu, gamma).ravel()

    return _iterate(step, A, f, U.ravel(), tol, maxiter, False)


def multigrid_preconditioner(A: Poisson2D, nu: int = 1) -> Preconditioner:
    """One V-cycle from z = 0 as M^{-1} r, for pcg (multigrid-preconditioned CG).

    With the same number nu >= 1 of pre- and post-smoothing steps the
    V-cycle is a symmetric positive definite operator, so CG may use it
    (without smoothing it would be singular: it could not see the modes
    the coarse grid misses). M^{-1} A then
    has a condition number bounded independently of N: PCG needs a constant
    number of iterations, and CG repairs the cases where plain V-cycles
    converge slowly.

    Raises:
        ValueError: if A is not a Poisson2D with N = 2^L - 1 >= 3, or for
            nu < 1.

    Cost: one V-cycle, O(n), per application.
    """
    if not isinstance(A, Poisson2D):
        raise ValueError("multigrid_preconditioner needs a Poisson2D operator")
    _check_multigrid_grid(A.N)
    _check_nu(nu)
    N, h, shift = A.N, A.h, A.shift

    def apply(r: NDArray[np.float64]) -> NDArray[np.float64]:
        R = np.asarray(r, dtype=np.float64).reshape(N, N)
        return _mg_cycle_2d(np.zeros((N, N)), R, h, shift, nu).ravel()

    return apply


# Local Fourier analysis. On the infinite grid with h = 1 every Fourier mode
# e^{i theta . x} is an eigenfunction of the 3- / 5-point Laplacian and of
# the damped Jacobi and lexicographic Gauss-Seidel (SOR) error propagators.
# A mode is "high" if some |theta_k| >= pi/2: the coarse grid cannot see it.


def _check_lfa(omega: float, kind: str, d: int, n_theta: int) -> None:
    if kind not in ("jacobi", "gauss_seidel"):
        raise ValueError(f"kind must be 'jacobi' or 'gauss_seidel', got {kind!r}")
    if not 0 < omega < 2:
        raise ValueError(f"omega must lie in (0, 2), got {omega}")
    if d not in (1, 2):
        raise ValueError(f"d must be 1 or 2, got {d}")
    if n_theta < 4 or n_theta % 4 != 0:
        raise ValueError(f"n_theta must be a positive multiple of 4, got {n_theta}")


def _smoother_symbol(
    theta: NDArray[np.float64], omega: float, kind: str
) -> NDArray[np.complex128]:
    """S(theta) for frequencies theta of shape (..., d)."""
    d = theta.shape[-1]
    if kind == "jacobi":
        return (1 - omega * np.sum(1 - np.cos(theta), axis=-1) / d).astype(complex)
    # SOR, lexicographic: (2d - omega E^-) e_new = ((1 - omega) 2d + omega E^+) e_old
    ep = np.sum(np.exp(1j * theta), axis=-1)
    return ((1 - omega) * 2 * d + omega * ep) / (2 * d - omega * np.conj(ep))


def smoothing_factor(
    omega: float, kind: str = "jacobi", d: int = 1, n_theta: int = 256
) -> float:
    """Smoothing factor mu = max over high frequencies of |S(theta)|.

    The amplification of the worst oscillatory mode by one smoothing step,
    found by local Fourier analysis of the model Laplacian. Damped Jacobi
    has S(theta) = 1 - (omega / d) sum_k (1 - cos theta_k): mu = 1/3 at
    omega = 2/3 in 1D and mu = 3/5 at omega = 4/5 in 2D (both optimal).
    Lexicographic Gauss-Seidel (kind="gauss_seidel", omega = 1; other omega
    give SOR) has mu = 1/sqrt(5) in 1D and 1/2 in 2D, with no damping
    parameter to tune.

    Args:
        omega: relaxation weight in (0, 2).
        kind: "jacobi" (damped Jacobi) or "gauss_seidel" (lexicographic SOR).
        d: dimension, 1 or 2.
        n_theta: frequencies theta_k = pi j / (n_theta / 2) per direction;
            a multiple of 4, so that 0, +-pi/2 and pi lie on the grid.

    Raises:
        ValueError: for omega outside (0, 2), an unknown kind, d not 1 or 2,
            or a bad n_theta.

    Cost: O(n_theta^d) symbol evaluations.
    """
    _check_lfa(omega, kind, d, n_theta)
    j = np.arange(-n_theta // 2, n_theta // 2 + 1)
    t = np.pi * j / (n_theta // 2)
    theta = np.stack(np.meshgrid(*([t] * d), indexing="ij"), axis=-1)
    # decide "high" on the integer indices: pi * j / m can round below pi / 2
    J = np.stack(np.meshgrid(*([j] * d), indexing="ij"), axis=-1)
    high = 4 * np.max(np.abs(J), axis=-1) >= n_theta // 2 * 2
    return float(np.max(np.abs(_smoother_symbol(theta[high], omega, kind))))


def two_grid_factor(
    omega: float,
    kind: str = "jacobi",
    d: int = 1,
    nu1: int = 1,
    nu2: int = 1,
    n_theta: int = 64,
) -> float:
    """Asymptotic convergence factor of the two-grid method, by Fourier analysis.

    The two-grid cycle is nu1 smoothing steps, an exact coarse-grid
    correction (full weighting, linear / bilinear interpolation, the
    Laplacian rediscretised with mesh width 2h), and nu2 smoothing steps.
    Restriction couples each low frequency theta in [-pi/2, pi/2)^d with
    its 2^d - 1 aliases theta + pi alpha, so the cycle acts on the 2^d
    harmonics as the matrix S^nu2 (I - p Lc^{-1} p^T L) S^nu1, where L and
    Lc are the fine and coarse symbols and p_alpha = prod_k (1 + cos
    theta_k^alpha) / 2. The factor is the largest spectral radius over
    theta != 0, independent of h. With one or two smoothing steps in total
    it is close to mu^(nu1 + nu2) (1D damped Jacobi, omega = 2/3: exactly
    1/3 and 1/9); with more, the coarse-grid correction rather than the
    smoother limits it and it can be several times larger (1D, omega =
    2/3, nu1 = nu2 = 2: 5/81 against mu^4 = 1/81). It is the h -> 0
    factor that W-cycles approach; V-cycles converge somewhat more slowly,
    and on a bounded grid the measured factors can be a little smaller.

    Args:
        omega: relaxation weight in (0, 2).
        kind: "jacobi" or "gauss_seidel" (lexicographic SOR).
        d: dimension, 1 or 2.
        nu1, nu2: pre- and post-smoothing steps, >= 0.
        n_theta: low frequencies per direction, a multiple of 4.

    Raises:
        ValueError: as smoothing_factor, or for negative nu1 / nu2.

    Cost: O(n_theta^d 8^d) for the 2^d x 2^d eigenvalue problems.
    """
    _check_lfa(omega, kind, d, n_theta)
    if nu1 < 0 or nu2 < 0:
        raise ValueError(f"nu1 and nu2 must be >= 0, got {nu1}, {nu2}")
    m = n_theta // 2
    t = np.pi / 2 * np.arange(-m, m) / m
    low = np.stack(np.meshgrid(*([t] * d), indexing="ij"), axis=-1).reshape(-1, d)
    low = low[np.any(low != 0, axis=1)]  # theta = 0 is the constant mode
    alphas = np.array(np.meshgrid(*([[0, 1]] * d), indexing="ij")).reshape(d, -1).T
    theta = low[:, None, :] + np.pi * alphas[None, :, :]  # (K, 2^d, d)
    L = np.sum(2 - 2 * np.cos(theta), axis=-1)
    Lc = np.sum(2 - 2 * np.cos(2 * low), axis=-1) / 4  # mesh width 2
    p = np.prod((1 + np.cos(theta)) / 2, axis=-1)
    S = _smoother_symbol(theta, omega, kind)
    K = np.eye(len(alphas)) - p[:, :, None] * (p * L)[:, None, :] / Lc[:, None, None]
    M = (S**nu2)[:, :, None] * K * (S**nu1)[:, None, :]
    return float(np.max(np.abs(np.linalg.eigvals(M))))
