"""Capstone: the heat equation u_t = Laplace(u) from start to finish.

On the unit square with u = 0 on the boundary, the method of lines first
discretises space with the 5-point stencil of chapter 6 (A = Poisson2D),
which leaves the linear ODE system

    u'(t) = -A u(t),   u(0) = u0,

with N^2 unknowns. The eigenvalues of -A run from about -8/h^2 to about
-2 pi^2 (chapter 7): the finer the grid, the stiffer the system. Explicit
Euler (chapter 5) is only stable for dt <= 2 / lambda_max(A) ~ h^2 / 4;
implicit Euler is stable for every dt but solves one linear system
(I/dt + A) u_new = u_old / dt per step, which is where the solvers of
chapters 4 and 6 compete, and where chapter 8 explains their speed.

Contents:
    initial values      initial_mode, initial_hot_square
    exact solutions     mode_decay (continuous), mode_decay_implicit (one
                        implicit Euler run on the mode, exactly)
    stability           explicit_stability_limit
    time stepping       HeatResult, heat_explicit, heat_implicit (solvers:
                        "lu", "cg", "pcg_ssor", "pcg_mg", "multigrid")

Conventions:
    - Grid values are flat arrays of length N^2 in the lexicographic order
      of Poisson2D (reshape(N, N) for a picture).
    - "multigrid" and "pcg_mg" need N = 2^L - 1 >= 3; the other solvers take
      any N >= 1.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch04_direct_solvers.linear_direct import lu_partial_pivot, lu_solve
from numprog.part1.ch06_iterative_methods import iterative as it
from numprog.part1.ch06_iterative_methods import multigrid as mg

SOLVERS = ("lu", "cg", "pcg_ssor", "pcg_mg", "multigrid")


def _grid(N: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if N < 1:
        raise ValueError(f"N must be at least 1, got {N}")
    x = np.arange(1, N + 1) / (N + 1)
    return np.meshgrid(x, x)  # X varies along a row (j), Y down the rows (i)


def initial_mode(N: int) -> NDArray[np.float64]:
    """u0 = sin(pi x) sin(pi y): the slowest mode, an eigenvector of A.

    Raises:
        ValueError: if N < 1.
    """
    X, Y = _grid(N)
    return (np.sin(np.pi * X) * np.sin(np.pi * Y)).ravel()


def initial_hot_square(N: int) -> NDArray[np.float64]:
    """u0 = 1 on the square [1/4, 3/4]^2, 0 elsewhere: a hot plate in the middle.

    The jump contains modes of every scale, up to the fast ones that make
    explicit Euler blow up. By symmetry these are only the modes
    sin(j pi x) sin(k pi y) with odd j and k.

    Raises:
        ValueError: if N < 1.
    """
    X, Y = _grid(N)
    hot = (np.abs(X - 0.5) <= 0.25) & (np.abs(Y - 0.5) <= 0.25)
    return hot.astype(np.float64).ravel()


def mode_decay(t: ArrayLike) -> NDArray[np.float64]:
    """Amplitude exp(-2 pi^2 t) of the exact solution for u0 = initial_mode."""
    return np.exp(-2 * np.pi**2 * np.asarray(t, dtype=np.float64))


def mode_decay_implicit(N: int, dt: float, steps: int) -> float:
    """Amplitude after `steps` implicit Euler steps on initial_mode, exactly.

    The mode is an eigenvector of A with lambda_h = (8/h^2) sin^2(pi h/2), so
    each step multiplies it by 1 / (1 + dt lambda_h). The gap to mode_decay
    is the discretisation error: O(dt) from time, O(h^2) from space.
    """
    h = 1.0 / (N + 1)
    lam = 8 / h**2 * np.sin(np.pi * h / 2) ** 2
    return float((1 + dt * lam) ** -steps)


def explicit_stability_limit(N: int) -> float:
    """Largest stable explicit Euler step 2 / lambda_max(A), about h^2 / 4.

    Explicit Euler multiplies the eigencomponent of lambda by 1 - dt lambda;
    it stays bounded iff dt lambda <= 2 for every eigenvalue, so the largest
    eigenvalue (the most oscillating grid mode) sets the step.

    Raises:
        ValueError: if N < 1.
    """
    return 2.0 / it.poisson_2d(N).eigenvalue_bounds()[1]


@dataclass(frozen=True, eq=False)
class HeatResult:
    """Outcome of a heat equation run.

    Attributes:
        t: time after every step, t[0] = 0, shape (steps + 1,).
        u: the final state (flat, N^2 values).
        max_norm: max |u| after every step, shape (steps + 1,).
        iterations: solver iterations per step (0 for explicit Euler and
            for LU, which solves directly), shape (steps,).
        states: every `keep_every`-th state as rows, or None.
    """

    t: NDArray[np.float64]
    u: NDArray[np.float64]
    max_norm: NDArray[np.float64]
    iterations: NDArray[np.int64]
    states: NDArray[np.float64] | None = None


def _check(N: int, u0: ArrayLike, dt: float, steps: int) -> NDArray[np.float64]:
    u = np.array(u0, dtype=np.float64)
    if u.shape != (N * N,):
        raise ValueError(f"u0 must have shape ({N * N},), got {u.shape}")
    if not dt > 0 or steps < 1:
        raise ValueError("need dt > 0 and steps >= 1")
    return u


def heat_explicit(
    N: int, u0: ArrayLike, dt: float, steps: int, keep_every: int = 0
) -> HeatResult:
    """Explicit Euler for u' = -A u: u <- u - dt A u.

    One matrix-free stencil application per step, no linear system. Stable
    only for dt <= explicit_stability_limit(N); above it the most
    oscillating grid mode grows by |1 - dt lambda_max| > 1 per step. A
    blow-up stops the run early (max |u| above 1e100); the arrays are then
    shorter than steps + 1.

    Raises:
        ValueError: for bad shapes, dt <= 0 or steps < 1.

    Cost: O(N^2) per step.
    """
    u = _check(N, u0, dt, steps)
    A = it.poisson_2d(N)
    norms = [float(np.max(np.abs(u)))]
    states = [u.copy()] if keep_every else None
    for k in range(1, steps + 1):
        u = u - dt * A(u)
        norms.append(float(np.max(np.abs(u))))
        if states is not None and k % keep_every == 0:
            states.append(u.copy())
        if not norms[-1] < 1e100:
            break
    n = len(norms)
    return HeatResult(
        t=dt * np.arange(n),
        u=u,
        max_norm=np.array(norms),
        iterations=np.zeros(n - 1, dtype=np.int64),
        states=None if states is None else np.array(states),
    )


def heat_implicit(
    N: int,
    u0: ArrayLike,
    dt: float,
    steps: int,
    solver: str = "multigrid",
    tol: float = 1e-10,
    keep_every: int = 0,
) -> HeatResult:
    """Implicit Euler for u' = -A u: (I/dt + A) u_new = u_old / dt per step.

    Stable for every dt (its stability function 1 / (1 - z) has modulus
    below 1 on the whole negative real axis). The step matrix is
    poisson_2d(N, shift = 1/dt), symmetric positive definite, solved with

        "lu"         dense LU with partial pivoting (chapter 4), factored
                     once, then two triangular solves per step: O(n^3) once
                     plus O(n^2) per step, O(n^2) memory
        "cg"         conjugate gradients (chapter 6)
        "pcg_ssor"   CG with the SSOR preconditioner
        "pcg_mg"     CG with one multigrid V-cycle as preconditioner
                     (needs N = 2^L - 1 >= 3)
        "multigrid"  V-cycles until tol (needs N = 2^L - 1 >= 3)

    The iterative solvers start from u_old and stop at the relative residual
    tol. u_old is close to u_new only if dt is small against the decay times
    of the modes in u_old; for a larger dt it is no better a start than 0.

    Raises:
        ValueError: for bad shapes, dt <= 0, steps < 1 or an unknown solver
            (and the grid condition of "multigrid" and "pcg_mg").
        RuntimeError: if an iterative solver does not reach tol (possible for
            very large dt or very small tol).

    Cost: per step O(n^2) (LU) or O(n) per iteration (the others).
    """
    u = _check(N, u0, dt, steps)
    if solver not in SOLVERS:
        raise ValueError(f"unknown solver {solver!r}, use one of {SOLVERS}")
    B = it.poisson_2d(N, 1.0 / dt)
    if solver == "lu":
        factors = lu_partial_pivot(B.to_dense())
    elif solver == "pcg_ssor":
        M_inv = it.ssor_preconditioner(B)
    elif solver == "pcg_mg":
        M_inv = mg.multigrid_preconditioner(B)

    norms = [float(np.max(np.abs(u)))]
    iterations = []
    states = [u.copy()] if keep_every else None
    for k in range(1, steps + 1):
        rhs = u / dt
        if solver == "lu":
            u, its = lu_solve(*factors, rhs), 0
        else:
            if solver == "cg":
                res = it.cg(B, rhs, x0=u, tol=tol)
            elif solver == "multigrid":
                res = mg.multigrid_2d(rhs, shift=1.0 / dt, x0=u, tol=tol)
            else:
                res = it.pcg(B, rhs, M_inv, x0=u, tol=tol)
            if not res.converged:
                raise RuntimeError(
                    f"{solver} did not reach tol = {tol:g} in step {k} "
                    f"({res.iterations} iterations)"
                )
            u, its = res.x, res.iterations
        norms.append(float(np.max(np.abs(u))))
        iterations.append(its)
        if states is not None and k % keep_every == 0:
            states.append(u.copy())
    return HeatResult(
        t=dt * np.arange(steps + 1),
        u=u,
        max_norm=np.array(norms),
        iterations=np.array(iterations, dtype=np.int64),
        states=None if states is None else np.array(states),
    )
