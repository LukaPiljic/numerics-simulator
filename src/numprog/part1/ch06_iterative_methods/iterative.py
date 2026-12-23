"""Chapter 6a: iterative solvers for linear systems.

For large sparse A, elimination costs O(n^3) time and O(n^2) memory. An
iterative method only needs products A x: it corrects x step by step with
the residual r = b - A x.

Contents:
    model problems      Poisson2D, poisson_2d (matrix-free 5-point stencil),
                        LinearOperator (any x -> A x),
                        ConvectionDiffusion2D (non-symmetric, matrix-free)
    result type         IterResult
    relaxation          richardson, jacobi (also damped), gauss_seidel, sor
    splitting analysis  splitting_matrix, iteration_matrix, spectral_radius,
                        splitting_iteration (any splitting, plain loop)
    gradient methods    steepest_descent (true or recursive residual), cg
                        (optionally keeps its residuals and directions),
                        momentum_descent (need SPD A)
    preconditioning     pcg, jacobi_preconditioner, ssor_preconditioner
    non-symmetric A     gmres (restarted, Arnoldi + Givens), bicgstab

Multigrid (multigrid_1d, multigrid_2d, full multigrid, the multigrid
preconditioner and local Fourier analysis) lives in
numprog.part1.ch06_iterative_methods.multigrid.

Conventions:
    - A may be a square ndarray, a matrix-free operator (Poisson2D,
      ConvectionDiffusion2D), which never stores the N^2 x N^2 matrix, or a
      sparse CSRMatrix (numprog.part1.ch06_iterative_methods.sparse), which stores only
      the non-zeros, or a LinearOperator wrapping any function x -> A x.
    - Every solver returns an IterResult with the relative residual history
      ||b - A x_k|| / ||b|| for k = 0 .. iterations. It stops when that is
      <= tol (relative, never absolute). Divergence (non-finite residual or
      growth by 1e10) stops early with converged=False instead of raising.
    - Inputs are copied, never modified. Complex input is refused with a
      ValueError (a float64 copy would silently drop the imaginary part);
      only spectral_radius takes a complex matrix.
    - The error is e_k = x_k - x* (iterate minus solution), so the residual
      is r_k = b - A x_k = -A e_k and a splitting method propagates the
      error as e_{k+1} = (I - M^-1 A) e_k. Texts that define the error the
      other way round, e = x* - x_k, get r = A e; the iteration matrix is
      the same.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch04_direct_solvers.linear_direct import forward_substitution
from numprog.part1.ch06_iterative_methods.sparse import CSRMatrix, _reject_complex
from numprog.part1.ch07_eigenvalues.eigen import givens_rotation
from numprog.part1.ch07_eigenvalues.nonsymmetric import arnoldi_step


@dataclass(frozen=True, eq=False)
class IterResult:
    """Outcome of an iterative solver.

    Attributes:
        x: final iterate.
        residuals: relative residuals ||b - A x_k|| / ||b||, k = 0 .. iterations.
        converged: whether the relative residual reached tol.
        iterates: all iterates, shape (iterations + 1, n), if requested.
        residual_vectors: the residual vectors r_0, r_1, ... the method
            worked with, shape (iterations + 1, n), if requested (cg with
            keep_directions=True).
        directions: the search directions p_0, p_1, ..., one per step,
            shape (iterations, n), if requested (cg with keep_directions).
    """

    x: NDArray[np.float64]
    residuals: NDArray[np.float64]
    converged: bool
    iterates: NDArray[np.float64] | None = None
    residual_vectors: NDArray[np.float64] | None = None
    directions: NDArray[np.float64] | None = None

    @property
    def iterations(self) -> int:
        return len(self.residuals) - 1


# --------------------------------------------------------------------------
# Model problem: 2D Poisson equation, matrix-free
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Poisson2D:
    """Matrix-free 5-point discretisation of sigma u - Laplace(u) on the unit square.

    N interior points per direction, mesh width h = 1/(N+1), zero Dirichlet
    boundary, unknowns in lexicographic order (row by row). Calling the
    object applies the matrix:

        (A u)_ij = (4 u_ij - u_{i-1,j} - u_{i+1,j} - u_{i,j-1} - u_{i,j+1}) / h^2
                   + shift * u_ij.

    shift = 0 (default) is the Poisson matrix. One implicit Euler step of
    the heat equation u_t = Laplace(u) solves (I/dt + A_0) u_new = u_old/dt,
    which is this operator with shift = 1/dt >= 0: still symmetric positive
    definite, and better conditioned the larger the shift.

    Memory O(n) for n = N^2 unknowns instead of O(n^2) for the dense matrix.
    """

    N: int
    shift: float = 0.0

    @property
    def n(self) -> int:
        return self.N * self.N

    @property
    def h(self) -> float:
        return 1.0 / (self.N + 1)

    def __call__(self, u: ArrayLike) -> NDArray[np.float64]:
        """Matrix-vector product A u (u real). Cost: O(n)."""
        _reject_complex(u, "u")
        U = np.asarray(u, dtype=np.float64).reshape(self.N, self.N)
        P = np.pad(U, 1)
        AU = 4 * U - P[:-2, 1:-1] - P[2:, 1:-1] - P[1:-1, :-2] - P[1:-1, 2:]
        return (AU / self.h**2 + self.shift * U).ravel()

    def diagonal(self) -> NDArray[np.float64]:
        """Diagonal of A (all 4 / h^2 + shift). Cost: O(n)."""
        return np.full(self.n, 4.0 / self.h**2 + self.shift)

    def to_dense(self) -> NDArray[np.float64]:
        """The n x n matrix, for tests and the dense benchmark. Cost: O(n^2) memory."""
        T = 2 * np.eye(self.N) - np.eye(self.N, k=1) - np.eye(self.N, k=-1)
        eye = np.eye(self.N)
        dense = (np.kron(eye, T) + np.kron(T, eye)) / self.h**2
        return dense + self.shift * np.eye(self.n)

    def eigenvalue_bounds(self) -> tuple[float, float]:
        """Smallest and largest eigenvalue of A (known in closed form)."""
        s = np.pi * self.h / 2
        lo, hi = 8 / self.h**2 * np.sin(s) ** 2, 8 / self.h**2 * np.cos(s) ** 2
        return lo + self.shift, hi + self.shift

    @cached_property
    def _red(self) -> NDArray[np.bool_]:
        i, j = np.indices((self.N, self.N))
        return (i + j) % 2 == 0

    def sor_sweep(
        self, u: NDArray[np.float64], b: NDArray[np.float64], omega: float
    ) -> None:
        """One red-black SOR sweep on u, in place.

        Red points ((i + j) even) first, then black ones. Points of one
        colour only have neighbours of the other colour, so each half-sweep
        is a single vectorised update (and could run in parallel). For
        omega = 1 this is red-black Gauss-Seidel, which converges as fast as
        the lexicographic version on this problem.

        Cost: O(n).
        """
        N, h2 = self.N, self.h**2
        P = np.pad(u.reshape(N, N), 1)
        B = b.reshape(N, N)
        inner = P[1:-1, 1:-1]
        d = 4 + self.shift * h2  # diagonal times h^2
        for mask in (self._red, ~self._red):
            gs = (h2 * B + P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / d
            inner[mask] = (1 - omega) * inner[mask] + omega * gs[mask]
        u[:] = inner.ravel()


@dataclass(frozen=True)
class ConvectionDiffusion2D:
    """Matrix-free -Laplace(u) + w . grad(u) on the unit square (non-symmetric).

    The same grid, boundary and ordering as Poisson2D, plus a constant wind
    w = (wx, wy) that carries u along, discretised with central differences:

        (A u)_ij = Poisson2D part + wx (u_i,j+1 - u_i,j-1) / (2h)
                                  + wy (u_i+1,j - u_i-1,j) / (2h),

    with j the x index (along a row) and i the y index. The convection part
    is skew-symmetric, so A is not symmetric for w != 0 and CG does not
    apply; its symmetric part is still the Poisson matrix, so x^T A x > 0.
    The scheme is free of wiggles while the mesh Peclet number
    max |w_k| h / 2 stays below 1.
    """

    N: int
    wind: tuple[float, float] = (0.0, 0.0)

    @property
    def n(self) -> int:
        return self.N * self.N

    @property
    def h(self) -> float:
        return 1.0 / (self.N + 1)

    @property
    def symmetric(self) -> bool:
        return self.wind[0] == 0 and self.wind[1] == 0

    def __call__(self, u: ArrayLike) -> NDArray[np.float64]:
        """Matrix-vector product A u (u real). Cost: O(n)."""
        _reject_complex(u, "u")
        U = np.asarray(u, dtype=np.float64).reshape(self.N, self.N)
        P = np.pad(U, 1)
        h, (wx, wy) = self.h, self.wind
        AU = (4 * U - P[:-2, 1:-1] - P[2:, 1:-1] - P[1:-1, :-2] - P[1:-1, 2:]) / h**2
        AU += wx * (P[1:-1, 2:] - P[1:-1, :-2]) / (2 * h)
        AU += wy * (P[2:, 1:-1] - P[:-2, 1:-1]) / (2 * h)
        return AU.ravel()

    def diagonal(self) -> NDArray[np.float64]:
        """Diagonal of A (all 4 / h^2; central differences add nothing). O(n)."""
        return np.full(self.n, 4.0 / self.h**2)

    def to_dense(self) -> NDArray[np.float64]:
        """The n x n matrix, for tests. Cost: O(n^2) memory."""
        N, h = self.N, self.h
        eye = np.eye(N)
        T = (2 * eye - np.eye(N, k=1) - np.eye(N, k=-1)) / h**2
        D = (np.eye(N, k=1) - np.eye(N, k=-1)) / (2 * h)
        wx, wy = self.wind
        return (
            np.kron(eye, T)
            + np.kron(T, eye)
            + wx * np.kron(eye, D)
            + wy * np.kron(D, eye)
        )


def poisson_2d(N: int, shift: float = 0.0) -> Poisson2D:
    """The matrix-free 2D Poisson operator with N x N interior points.

    Raises:
        ValueError: if N < 1 or shift < 0.
    """
    if N < 1:
        raise ValueError(f"N must be at least 1, got {N}")
    if shift < 0:
        raise ValueError(f"shift must be >= 0, got {shift}")
    return Poisson2D(int(N), float(shift))


@dataclass(frozen=True, eq=False)
class LinearOperator:
    """Any matrix given only by its product x -> A x.

    For Krylov methods (cg, gmres, bicgstab), which never look inside A:
    a Hessian known through Hessian-vector products (optim.newton_cg), a
    product of factors, a stencil on another grid. symmetric=True is the
    caller's promise (cg cannot check it); diag is optional and only needed
    by jacobi, gauss_seidel, sor and jacobi_preconditioner (sor and
    gauss_seidel also build the dense matrix with n matvecs).

    Calling it raises ValueError for a complex x or a complex result of
    matvec (only real operators).
    """

    matvec: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    n: int
    symmetric: bool = True
    diag: NDArray[np.float64] | None = None

    def __call__(self, x: ArrayLike) -> NDArray[np.float64]:
        _reject_complex(x, "x")
        y = self.matvec(np.asarray(x, dtype=np.float64))
        _reject_complex(y, "the result of matvec")
        return np.asarray(y, dtype=np.float64)

    def diagonal(self) -> NDArray[np.float64]:
        if self.diag is None:
            raise ValueError("this LinearOperator has no diagonal")
        return np.asarray(self.diag, dtype=np.float64)

    def to_dense(self) -> NDArray[np.float64]:
        """The n x n matrix, column by column (n matvecs; for tests)."""
        return np.column_stack([self(e) for e in np.eye(self.n)])


# --------------------------------------------------------------------------
# Helpers shared by all solvers
# --------------------------------------------------------------------------

Operator = (
    NDArray[np.float64] | Poisson2D | ConvectionDiffusion2D | CSRMatrix | LinearOperator
)
# operators that are applied by calling them and know their n and diagonal
_MATRIX_FREE = (Poisson2D, ConvectionDiffusion2D, CSRMatrix, LinearOperator)


def _operator(A: ArrayLike | Operator) -> tuple[Callable[[NDArray], NDArray], int]:
    """Return (matvec, n) for a square ndarray or a matrix-free operator."""
    if isinstance(A, CSRMatrix) and A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {A.shape}")
    if isinstance(A, _MATRIX_FREE):
        return A, A.n
    _reject_complex(A, "A")
    M = np.asarray(A, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] == 0:
        raise ValueError(f"matrix must be square and non-empty, got shape {M.shape}")
    return (lambda x: M @ x), M.shape[0]


def _check_rhs(
    b: ArrayLike, n: int, x0: ArrayLike | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Real copies of b and x0 (zeros by default), both of shape (n,)."""
    _reject_complex(b, "b")
    _reject_complex(x0, "x0")
    b = np.array(b, dtype=np.float64)
    if b.shape != (n,):
        raise ValueError(f"b must have shape ({n},), got {b.shape}")
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=np.float64)
    if x.shape != (n,):
        raise ValueError(f"x0 must have shape ({n},), got {x.shape}")
    return b, x


Step = Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]
RecursiveStep = Callable[
    [NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.float64], NDArray[np.float64]],
]


def _iterate(
    step: Step | RecursiveStep,
    matvec: Callable[[NDArray], NDArray],
    b: NDArray[np.float64],
    x: NDArray[np.float64],
    tol: float,
    maxiter: int,
    keep_iterates: bool,
    recursive: bool = False,
) -> IterResult:
    """Run x <- step(x, r) with the true residual r = b - A x after each step.

    Owns the bookkeeping shared by all stationary methods: relative residual
    history, stopping rule, divergence check, optional iterate history.
    With recursive=True, step returns (x_new, r_new) with an updated
    residual instead; it is confirmed against the true residual once it
    reaches tol.
    """
    nb = float(np.linalg.norm(b))
    if nb == 0.0:
        x = np.zeros_like(x)
        return IterResult(x, np.array([0.0]), True, x[None] if keep_iterates else None)
    r = b - matvec(x)
    residuals = [float(np.linalg.norm(r)) / nb]
    iterates = [x.copy()] if keep_iterates else None
    converged = residuals[0] <= tol
    for _ in range(maxiter):
        if converged:
            break
        with np.errstate(over="ignore", invalid="ignore"):
            if recursive:
                x_new, r_new = step(x, r)
            else:
                x_new = step(x, r)
                r_new = b - matvec(x_new)
            res = float(np.linalg.norm(r_new)) / nb
            if recursive and res <= tol:  # confirm with the true residual
                r_new = b - matvec(x_new)
                res = float(np.linalg.norm(r_new)) / nb
        if not np.isfinite(res):
            break  # diverged; keep the last finite iterate
        x, r = x_new, r_new
        residuals.append(res)
        if iterates is not None:
            iterates.append(x.copy())
        if res > 1e10 * residuals[0]:
            break  # diverged
        converged = res <= tol
    return IterResult(
        x,
        np.array(residuals),
        bool(converged),
        np.array(iterates) if iterates is not None else None,
    )


def _diagonal(A: ArrayLike | Poisson2D) -> NDArray[np.float64]:
    d = A.diagonal() if isinstance(A, _MATRIX_FREE) else np.diag(np.asarray(A, float))
    if np.any(d == 0):
        raise ValueError("zero on the diagonal")
    return d


# --------------------------------------------------------------------------
# Relaxation methods
# --------------------------------------------------------------------------


def richardson(
    A: ArrayLike | Poisson2D,
    b: ArrayLike,
    omega: float,
    x0: ArrayLike | None = None,
    tol: float = 1e-8,
    maxiter: int = 10_000,
    keep_iterates: bool = False,
) -> IterResult:
    """Richardson iteration x <- x + omega (b - A x).

    Converges iff rho(I - omega A) < 1; for SPD A the best omega is
    2 / (lambda_min + lambda_max). Only needs products A x.

    Raises:
        ValueError: if A is not square and non-empty, b or x0 does not have
            shape (n,), or an input is complex.

    Cost: one matvec + O(n) per iteration.
    """
    matvec, n = _operator(A)
    b, x = _check_rhs(b, n, x0)
    return _iterate(
        lambda x, r: x + omega * r, matvec, b, x, tol, maxiter, keep_iterates
    )


def jacobi(
    A: ArrayLike | Poisson2D,
    b: ArrayLike,
    x0: ArrayLike | None = None,
    tol: float = 1e-8,
    maxiter: int = 10_000,
    keep_iterates: bool = False,
    omega: float = 1.0,
) -> IterResult:
    """(Damped) Jacobi iteration x <- x + omega D^-1 (b - A x), D = diag(A).

    Component i of the plain step (omega = 1) is chosen so that equation i
    holds exactly when all other components keep their old values. Every
    component is updated from the *old* vector (a new array per step), so
    all n updates are independent and could run in parallel. Converges for
    strictly diagonally dominant A, and for SPD A if 2D - A is SPD too.
    0 < omega < 1 damps the step (M = D / omega): useless as a solver, but
    the smoother of multigrid (omega = 2/3 for the 1D model problem, 4/5
    for the 2D one).

    Raises:
        ValueError: unless omega > 0, on a zero diagonal entry (or a
            LinearOperator without diag), shape errors or complex input.

    Cost: one matvec + O(n) per iteration.
    """
    if not omega > 0:
        raise ValueError(f"omega must be positive, got {omega}")
    matvec, n = _operator(A)
    b, x = _check_rhs(b, n, x0)
    d = _diagonal(A) / omega
    return _iterate(lambda x, r: x + r / d, matvec, b, x, tol, maxiter, keep_iterates)


def sor(
    A: ArrayLike | Poisson2D,
    b: ArrayLike,
    omega: float,
    x0: ArrayLike | None = None,
    tol: float = 1e-8,
    maxiter: int = 10_000,
    keep_iterates: bool = False,
) -> IterResult:
    """Successive over-relaxation: Gauss-Seidel step, extrapolated by omega.

        x_i <- (1 - omega) x_i + omega (b_i - sum_{j != i} a_ij x_j) / a_ii

    in place, so x_j for j < i are already the new values. Dense A is swept
    in lexicographic order; Poisson2D uses red-black ordering (vectorised).

    Raises:
        ValueError: unless 0 < omega < 2, on a zero diagonal (or a
            LinearOperator without diag), shape errors or complex input.

    Cost: one sweep per iteration, O(n^2) dense or O(n) for Poisson2D, plus
    one matvec for the residual.
    """
    if not 0 < omega < 2:
        raise ValueError(f"omega must lie in (0, 2), got {omega}")
    matvec, n = _operator(A)
    b, x = _check_rhs(b, n, x0)
    d = _diagonal(A)
    if isinstance(A, Poisson2D):

        def step(x: NDArray, r: NDArray) -> NDArray:
            x = x.copy()
            A.sor_sweep(x, b, omega)
            return x

    elif isinstance(A, CSRMatrix):
        indptr, cols, vals = A.indptr, A.indices, A.data

        def step(x: NDArray, r: NDArray) -> NDArray:
            # lexicographic sweep over the stored entries only: O(nnz)
            x = x.copy()
            for i in range(n):
                lo, hi = indptr[i], indptr[i + 1]
                sigma = vals[lo:hi] @ x[cols[lo:hi]] - d[i] * x[i]
                x[i] = (1 - omega) * x[i] + omega * (b[i] - sigma) / d[i]
            return x

    else:
        if isinstance(A, ConvectionDiffusion2D | LinearOperator):
            M = A.to_dense()
        else:
            M = np.asarray(A, dtype=np.float64)

        def step(x: NDArray, r: NDArray) -> NDArray:
            x = x.copy()
            for i in range(n):
                sigma = M[i] @ x - M[i, i] * x[i]
                x[i] = (1 - omega) * x[i] + omega * (b[i] - sigma) / d[i]
            return x

    return _iterate(step, matvec, b, x, tol, maxiter, keep_iterates)


def gauss_seidel(
    A: ArrayLike | Poisson2D,
    b: ArrayLike,
    x0: ArrayLike | None = None,
    tol: float = 1e-8,
    maxiter: int = 10_000,
    keep_iterates: bool = False,
) -> IterResult:
    """Gauss-Seidel iteration: sor with omega = 1 (in place, uses new values).

    Raises:
        ValueError: on a zero diagonal entry (or a LinearOperator without
            diag), shape errors or complex input.

    Cost: as sor.
    """
    return sor(A, b, 1.0, x0=x0, tol=tol, maxiter=maxiter, keep_iterates=keep_iterates)


# --------------------------------------------------------------------------
# Splitting analysis: M, the iteration matrix and its spectral radius
# --------------------------------------------------------------------------

# method -> M as a function of (D, strict lower part L, identity, omega);
# all are lower triangular, so a step needs only a forward substitution
_SPLITTINGS: dict[str, Callable[..., NDArray[np.float64]]] = {
    "richardson": lambda D, L, eye, w: eye / w,
    "richardson_in_place": lambda D, L, eye, w: eye / w + L,
    "jacobi": lambda D, L, eye, w: D / w,
    "gauss_seidel": lambda D, L, eye, w: D + L,
    "sor": lambda D, L, eye, w: D / w + L,
}


def splitting_matrix(
    A: ArrayLike | Operator, method: str, omega: float = 1.0
) -> NDArray[np.float64]:
    """The matrix M of the splitting x <- x + M^-1 (b - A x).

    With D the diagonal and L the strictly lower part of A:

        richardson           M = I / omega
        richardson_in_place  M = I / omega + L (Richardson, but each new
                             component is used at once, like Gauss-Seidel)
        jacobi               M = D / omega (omega = 1: Jacobi, < 1: damped)
        gauss_seidel         M = D + L
        sor                  M = D / omega + L

    The ideal M is A itself (one step solves the system), but solving with
    it is the original problem; M = I costs nothing and approximates A
    badly. The methods sit in between: M must be cheap to solve with
    (diagonal or triangular) and close to A. Every fixed point of the
    iteration solves A x = b, since x = x + M^-1 (b - A x) means
    M^-1 (b - A x) = 0. Dense and small n only (for analysis).

    Raises:
        ValueError: for an unknown method, omega <= 0 (or omega outside
            (0, 2) for sor), a zero diagonal entry (Jacobi, Gauss-Seidel,
            SOR), a non-square or a complex A.
    """
    if method not in _SPLITTINGS:
        raise ValueError(f"method must be one of {tuple(_SPLITTINGS)}, got {method!r}")
    if not omega > 0 or (method == "sor" and not omega < 2):
        raise ValueError(f"omega out of range for {method}: {omega}")
    if isinstance(A, _MATRIX_FREE):
        A = A.to_dense()
    _reject_complex(A, "A")
    A = np.array(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError(f"A must be square and non-empty, got shape {A.shape}")
    D = np.diag(np.diag(A))
    if method not in ("richardson", "richardson_in_place") and np.any(np.diag(A) == 0):
        raise ValueError("zero on the diagonal of A")
    return _SPLITTINGS[method](D, np.tril(A, -1), np.eye(len(A)), float(omega))


def iteration_matrix(
    A: ArrayLike | Operator, method: str, omega: float = 1.0
) -> NDArray[np.float64]:
    """G = I - M^-1 A, the matrix that multiplies the error in every step.

    e_{k+1} = G e_k for e_k = x_k - x*, so the method converges for every
    start vector if and only if spectral_radius(G) < 1. Sufficient
    conditions: Jacobi and Gauss-Seidel converge for strictly diagonally
    dominant A; Gauss-Seidel and SOR with 0 < omega < 2 converge for SPD A
    (and omega outside (0, 2) never works, since |det G_SOR| = |1 -
    omega|^n); Jacobi converges for SPD A if 2D - A is SPD as well.
    Neither of Jacobi and Gauss-Seidel is always the better one: there
    are matrices where only one of them converges.

    Args:
        method: as splitting_matrix.

    Raises:
        ValueError: as splitting_matrix.

    Cost: O(n^3) (a dense triangular solve with n right-hand sides).
    """
    M = splitting_matrix(A, method, omega)
    A = A.to_dense() if isinstance(A, _MATRIX_FREE) else np.asarray(A, dtype=float)
    return np.eye(len(M)) - forward_substitution(M, A)


def spectral_radius(G: ArrayLike) -> float:
    """rho(G) = max |lambda_i(G)|, the asymptotic factor per step.

    G may be real or complex (it is not cast to float).

    Raises:
        ValueError: if G is not a non-empty square matrix.

    Cost: O(n^3) (all eigenvalues).
    """
    G = np.asarray(G, dtype=np.complex128 if np.iscomplexobj(G) else np.float64)
    if G.ndim != 2 or G.shape[0] != G.shape[1] or G.shape[0] == 0:
        raise ValueError(f"G must be square and non-empty, got shape {G.shape}")
    return float(np.max(np.abs(np.linalg.eigvals(G))))


def splitting_iteration(
    A: ArrayLike,
    b: ArrayLike,
    method: str,
    omega: float = 1.0,
    x0: ArrayLike | None = None,
    tol: float = 1e-8,
    maxiter: int = 10_000,
    keep_iterates: bool = False,
) -> IterResult:
    """x <- x + M^-1 (b - A x) for any M of splitting_matrix (dense A).

    One driver for all splittings: the methods differ only in M. It is the
    reference for the fast solvers (richardson, jacobi, sor) and the only
    one for the in-place Richardson iteration.

    Raises:
        ValueError: as splitting_matrix, or on shape errors.

    Cost: one matvec + one O(n^2) forward substitution per iteration.
    """
    M = splitting_matrix(A, method, omega)
    A = np.asarray(A, dtype=np.float64)
    matvec, n = _operator(A)
    b, x = _check_rhs(b, n, x0)
    return _iterate(
        lambda x, r: x + forward_substitution(M, r),
        matvec,
        b,
        x,
        tol,
        maxiter,
        keep_iterates,
    )


# --------------------------------------------------------------------------
# Gradient methods for SPD matrices
# --------------------------------------------------------------------------

_NOT_SPD = "matrix must be symmetric positive definite"


def _require_symmetric(A: ArrayLike | Poisson2D) -> None:
    """Reject non-symmetric input (Poisson2D is SPD by construction)."""
    if isinstance(A, Poisson2D):
        return
    if isinstance(A, ConvectionDiffusion2D):
        if not A.symmetric:
            raise ValueError(f"{_NOT_SPD} (the wind makes it non-symmetric)")
        return
    if isinstance(A, CSRMatrix):
        if not A.is_symmetric():
            raise ValueError(f"{_NOT_SPD} (it is not symmetric)")
        return
    if isinstance(A, LinearOperator):
        if not A.symmetric:
            raise ValueError(f"{_NOT_SPD} (the operator says it is not symmetric)")
        return
    _reject_complex(A, "A")
    M = np.asarray(A, dtype=np.float64)
    scale = float(np.max(np.abs(M))) if M.size else 0.0
    if not np.allclose(M, M.T, rtol=1e-12, atol=1e-12 * scale):
        raise ValueError(f"{_NOT_SPD} (it is not symmetric)")


def steepest_descent(
    A: ArrayLike | Poisson2D,
    b: ArrayLike,
    x0: ArrayLike | None = None,
    tol: float = 1e-8,
    maxiter: int = 10_000,
    keep_iterates: bool = False,
    recursive_residual: bool = False,
) -> IterResult:
    """Steepest descent on f(x) = 1/2 x^T A x - b^T x with exact line search.

    The residual r = b - A x is the negative gradient; the step length
    alpha = r^T r / r^T A r minimises f along r (set the derivative of
    f(x + alpha r) in alpha to zero). Consecutive directions are
    orthogonal, which makes the path zig-zag; the error shrinks by at least
    the factor (kappa - 1) / (kappa + 1) per step in the A-norm.

    recursive_residual=False computes the true residual b - A x after every
    step: two matvecs per step. recursive_residual=True updates it as
    r <- r - alpha A r, reusing the product A r of the step length: one
    matvec per step. In floating point the recursive r slowly drifts away
    from b - A x, so it is checked against the true residual once it
    reaches tol (as in cg).

    Raises:
        ValueError: if A is not symmetric positive definite (dense
            non-symmetric input, or a direction with r^T A r <= 0), on
            shape errors or complex input.

    Cost: two matvecs + O(n) per iteration, one with recursive_residual.
    """
    _require_symmetric(A)
    matvec, n = _operator(A)
    b, x = _check_rhs(b, n, x0)

    def recursive_step(x: NDArray, r: NDArray) -> tuple[NDArray, NDArray]:
        Ar = matvec(r)  # shared by the step length and the residual update
        rAr = float(r @ Ar)
        if rAr <= 0:
            raise ValueError(f"{_NOT_SPD} (found r^T A r <= 0)")
        alpha = float(r @ r) / rAr
        return x + alpha * r, r - alpha * Ar

    if recursive_residual:
        return _iterate(
            recursive_step, matvec, b, x, tol, maxiter, keep_iterates, recursive=True
        )
    # the driver recomputes the true residual b - A x: the second matvec
    return _iterate(
        lambda x, r: recursive_step(x, r)[0], matvec, b, x, tol, maxiter, keep_iterates
    )


def cg(
    A: ArrayLike | Poisson2D,
    b: ArrayLike,
    x0: ArrayLike | None = None,
    tol: float = 1e-8,
    maxiter: int | None = None,
    keep_iterates: bool = False,
    keep_directions: bool = False,
) -> IterResult:
    """Conjugate gradient method for symmetric positive definite A.

    Like steepest descent, but every new direction is made A-conjugate to
    all previous ones (p_i^T A p_j = 0), so no direction is walked twice:
    in exact arithmetic CG finishes after at most n steps. The A-norm of
    the error is bounded by 2 ((sqrt(kappa) - 1) / (sqrt(kappa) + 1))^k times
    its initial value. The residual is updated recursively
    (r <- r - alpha A p), one matvec per step.

    In exact arithmetic the residuals are mutually orthogonal
    (r_i^T r_j = 0), every residual is orthogonal to all earlier
    directions, and the directions are mutually A-conjugate. In floating
    point these relations decay as the steps accumulate rounding errors,
    which is why CG is used as an iterative method with a tolerance, not
    as a direct one that stops after n steps.

    Args:
        maxiter: default 10 n.
        keep_directions: also store the residual vectors r_0, r_1, ... and
            the directions p_0, p_1, ... (IterResult.residual_vectors and
            .directions), for checking the relations above.

    Raises:
        ValueError: if A is not symmetric positive definite (dense
            non-symmetric input, or a direction with p^T A p <= 0), on
            shape errors or complex input.

    Cost: one matvec + O(n) per iteration.
    """
    _require_symmetric(A)
    matvec, n = _operator(A)
    b, x = _check_rhs(b, n, x0)
    maxiter = 10 * n if maxiter is None else maxiter
    nb = float(np.linalg.norm(b))
    if nb == 0.0:
        x = np.zeros(n)
        return IterResult(
            x,
            np.array([0.0]),
            True,
            x[None] if keep_iterates else None,
            x[None] if keep_directions else None,
            np.zeros((0, n)) if keep_directions else None,
        )

    r = b - matvec(x)
    p = r.copy()
    rr = float(r @ r)
    residuals = [np.sqrt(rr) / nb]
    iterates = [x.copy()] if keep_iterates else None
    rvecs = [r.copy()] if keep_directions else None
    dirs: list[NDArray[np.float64]] | None = [] if keep_directions else None
    converged = residuals[0] <= tol
    for _ in range(maxiter):
        if converged:
            break
        Ap = matvec(p)
        pAp = float(p @ Ap)
        if pAp <= 0:
            raise ValueError(f"{_NOT_SPD} (found p^T A p <= 0)")
        if dirs is not None:
            dirs.append(p.copy())
        alpha = rr / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rr_new = float(r @ r)
        if not np.isfinite(rr_new):
            break
        beta = rr_new / rr
        if np.sqrt(rr_new) / nb <= tol:
            # the recursive r drifts away from b - A x in floating point:
            # confirm with the true residual. If that is still too large,
            # restart from it (beta = 0): p belongs to the old r, and going
            # on with it can stagnate or diverge
            r = b - matvec(x)
            rr_new = float(r @ r)
            beta = 0.0
        residuals.append(np.sqrt(rr_new) / nb)
        if iterates is not None:
            iterates.append(x.copy())
        if rvecs is not None:
            rvecs.append(r.copy())
        converged = residuals[-1] <= tol
        p = r + beta * p
        rr = rr_new
    return IterResult(
        x,
        np.array(residuals),
        bool(converged),
        np.array(iterates) if iterates is not None else None,
        np.array(rvecs) if rvecs is not None else None,
        np.array(dirs).reshape(len(dirs), n) if dirs is not None else None,
    )


# --------------------------------------------------------------------------
# Preconditioned CG
# --------------------------------------------------------------------------

Preconditioner = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def pcg(
    A: ArrayLike | Poisson2D,
    b: ArrayLike,
    M_inv: Preconditioner,
    x0: ArrayLike | None = None,
    tol: float = 1e-8,
    maxiter: int | None = None,
    keep_iterates: bool = False,
) -> IterResult:
    """Preconditioned conjugate gradient method.

    CG needs about sqrt(kappa) steps. A preconditioner M ~ A, SPD and cheap
    to invert, turns the problem into one with the matrix M^{-1} A, whose
    condition number can be much smaller. The algorithm is CG with one
    extra line, z = M^{-1} r, per step:

        alpha = r^T z / p^T A p,  x += alpha p,  r -= alpha A p,
        z = M^{-1} r,             p = z + (r_new^T z_new / r^T z) p.

    It is CG in the inner product <x, y>_M = x^T M y, so M^{-1} A is never
    formed and stays "symmetric" in that inner product.

    Args:
        M_inv: function r -> M^{-1} r for an SPD M, for example
            jacobi_preconditioner(A) or ssor_preconditioner(A).
            M_inv = identity gives exactly cg.
        maxiter: default 10 n.

    Returns:
        IterResult with the residual history ||b - A x_k|| / ||b|| (the true
        residual, not the preconditioned one, so runs are comparable).

    Raises:
        ValueError: as cg, or if r^T M^{-1} r <= 0 (preconditioner not
            positive definite).

    Cost: one matvec, one application of M_inv and O(n) per iteration.
    """
    _require_symmetric(A)
    matvec, n = _operator(A)
    b, x = _check_rhs(b, n, x0)
    maxiter = 10 * n if maxiter is None else maxiter
    nb = float(np.linalg.norm(b))
    if nb == 0.0:
        x = np.zeros(n)
        return IterResult(x, np.array([0.0]), True, x[None] if keep_iterates else None)

    def precondition(r: NDArray) -> tuple[NDArray, float]:
        z = np.asarray(M_inv(r), dtype=np.float64)
        rz = float(r @ z)
        if not rz > 0 and np.any(r):
            raise ValueError("the preconditioner must be positive definite")
        return z, rz

    r = b - matvec(x)
    z, rz = precondition(r)
    p = z.copy()
    residuals = [float(np.linalg.norm(r)) / nb]
    iterates = [x.copy()] if keep_iterates else None
    converged = residuals[0] <= tol
    for _ in range(maxiter):
        if converged:
            break
        Ap = matvec(p)
        pAp = float(p @ Ap)
        if pAp <= 0:
            raise ValueError(f"{_NOT_SPD} (found p^T A p <= 0)")
        alpha = rz / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        res = float(np.linalg.norm(r)) / nb
        if not np.isfinite(res):
            break
        restart = res <= tol
        if restart:  # confirm with the true residual, as in cg
            r = b - matvec(x)
            res = float(np.linalg.norm(r)) / nb
        residuals.append(res)
        if iterates is not None:
            iterates.append(x.copy())
        converged = res <= tol
        if converged:
            break
        z, rz_new = precondition(r)
        p = z.copy() if restart else z + (rz_new / rz) * p
        rz = rz_new
    return IterResult(
        x,
        np.array(residuals),
        bool(converged),
        np.array(iterates) if iterates is not None else None,
    )


def jacobi_preconditioner(A: ArrayLike | Poisson2D) -> Preconditioner:
    """M = diag(A): rescales every unknown, z_i = r_i / a_ii.

    Removes bad scaling (rows and columns of very different size) for free.
    For the Poisson matrix the diagonal is constant, so it changes nothing.

    Raises:
        ValueError: on a zero diagonal entry.

    Cost: O(n) per application.
    """
    d = _diagonal(A).copy()
    return lambda r: r / d


def ssor_preconditioner(A: Poisson2D, omega: float | None = None) -> Preconditioner:
    """Symmetric SOR preconditioner for the 2D Poisson operator, matrix-free.

    M^{-1} r is one SOR sweep on A z = r from z = 0 in lexicographic order,
    followed by one sweep in reverse order. The backward sweep makes M
    symmetric (M = w/(2-w) (D/w + L) D^{-1} (D/w + U)), so it can be used in
    pcg. With the SOR-optimal omega = 2 / (1 + sin(pi h)) the condition
    number drops from O(h^-2) to O(h^-1): PCG needs O(N^(1/2)) iterations
    instead of O(N).

    Gauss-Seidel in lexicographic order looks sequential, but point (i, j)
    only waits for (i-1, j) and (i, j-1). All points on an anti-diagonal
    i + j = k are independent, so each sweep is 2N - 1 vectorised updates
    (a wavefront), with exactly the lexicographic result.

    (Red-black ordering would be fully parallel, but red-black SSOR only
    improves kappa by a constant factor, whatever omega is.)

    Args:
        A: the Poisson2D operator.
        omega: relaxation parameter in (0, 2); default 2 / (1 + sin(pi h)).
            omega = 1 gives symmetric Gauss-Seidel.

    Raises:
        ValueError: if A is not a Poisson2D or omega is not in (0, 2).

    Cost: O(n) flops per application, in 2 (2N - 1) vectorised steps.
    """
    if not isinstance(A, Poisson2D):
        raise ValueError("ssor_preconditioner needs a Poisson2D operator")
    if omega is None:
        omega = 2 / (1 + np.sin(np.pi * A.h))
    if not 0 < omega < 2:
        raise ValueError(f"omega must be in (0, 2), got {omega}")
    N, h2 = A.N, A.h**2
    d = 4 + A.shift * h2  # diagonal times h^2
    i, j = np.indices((N, N))
    # padded coordinates of the points on each anti-diagonal i + j = k
    fronts = [(i[i + j == k] + 1, j[i + j == k] + 1) for k in range(2 * N - 1)]

    def apply(r: NDArray[np.float64]) -> NDArray[np.float64]:
        R = np.pad(np.asarray(r, dtype=np.float64).reshape(N, N), 1)
        Z = np.zeros((N + 2, N + 2))
        for order in (fronts, fronts[::-1]):
            for fi, fj in order:
                neighbours = (
                    Z[fi - 1, fj] + Z[fi + 1, fj] + Z[fi, fj - 1] + Z[fi, fj + 1]
                )
                gs = (h2 * R[fi, fj] + neighbours) / d
                Z[fi, fj] = (1 - omega) * Z[fi, fj] + omega * gs
        return Z[1:-1, 1:-1].ravel()

    return apply


def momentum_descent(
    A: ArrayLike | Poisson2D,
    b: ArrayLike,
    learning_rate: float,
    momentum: float = 0.0,
    x0: ArrayLike | None = None,
    tol: float = 1e-8,
    maxiter: int = 10_000,
    keep_iterates: bool = False,
) -> IterResult:
    """Gradient descent with heavy-ball momentum on f(x) = 1/2 x^T A x - b^T x.

        x_{k+1} = x_k + lr * r_k + momentum * (x_k - x_{k-1}),  r_k = b - A x_k

    With momentum = 0 this is exactly richardson(A, b, lr): fixed-step
    gradient descent, as in machine learning. With the optimal pair
    (lr, momentum) the rate improves from (kappa - 1)/(kappa + 1) to
    (sqrt(kappa) - 1)/(sqrt(kappa) + 1), the rate of CG, but it needs the
    extreme eigenvalues that CG never asks for.

    Raises:
        ValueError: on dense non-symmetric input, shape errors or complex
            input.

    Cost: one matvec + O(n) per iteration.
    """
    _require_symmetric(A)
    matvec, n = _operator(A)
    b, x = _check_rhs(b, n, x0)
    if momentum == 0.0:
        return _iterate(
            lambda x, r: x + learning_rate * r,
            matvec,
            b,
            x,
            tol,
            maxiter,
            keep_iterates,
        )
    previous = [x.copy()]

    def step(x: NDArray, r: NDArray) -> NDArray:
        x_new = x + learning_rate * r + momentum * (x - previous[0])
        previous[0] = x
        return x_new

    return _iterate(step, matvec, b, x, tol, maxiter, keep_iterates)


# --------------------------------------------------------------------------
# Non-symmetric systems: GMRES and BiCGSTAB
# --------------------------------------------------------------------------


def gmres(
    A: ArrayLike | Operator,
    b: ArrayLike,
    x0: ArrayLike | None = None,
    tol: float = 1e-8,
    restart: int | None = 30,
    maxiter: int | None = None,
) -> IterResult:
    """Restarted GMRES(m) for any non-singular A, symmetric or not.

    Step k picks the x_k in x0 + span{r0, A r0, ..., A^(k-1) r0} (the Krylov
    space) with the smallest residual ||b - A x_k||. Arnoldi with modified
    Gram-Schmidt builds an orthonormal basis Q of that space and the small
    Hessenberg matrix H with A Q_k = Q_k+1 H, so the minimisation shrinks to
    the (k+1) x k least squares problem min ||beta e1 - H y||. (The Arnoldi
    step is nonsymmetric.arnoldi_step of chapter 7, where the same H gives
    Ritz values.) The QR factorisation of H is updated with one Givens
    rotation per step (the same rotations as in the QR algorithm of chapter
    7), which also gives the residual norm for free: the last entry of the
    rotated right-hand side.

    The residual never increases. Without restarts GMRES stops after at
    most n steps in exact arithmetic, and on a symmetric matrix it needs
    about as many steps as CG. But step k stores k vectors and costs O(k n)
    for the orthogonalisation, so after `restart` steps x is updated and
    the method starts again from the new residual. Restarting throws away
    information and can slow convergence down or even stall it.

    Args:
        restart: m, the number of steps per cycle; None for no restarts.
        maxiter: total number of Arnoldi steps, default 10 n. Each step
            is one matvec; there is one more for r_0 and one per cycle for
            its true residual, so a run of k steps in c cycles costs
            k + c + 1 matvecs.

    Returns:
        IterResult; the residual history holds the Givens estimate after
        every step (equal to the true residual up to rounding), and the
        true residual at the end of every cycle.

    Raises:
        ValueError: for bad shapes, complex input or restart < 1.

    Cost: one matvec + O(k n) per step k of a cycle, O(m n) memory.
    """
    matvec, n = _operator(A)
    b, x = _check_rhs(b, n, x0)
    m = n if restart is None else int(restart)
    if m < 1:
        raise ValueError(f"restart must be at least 1, got {restart}")
    m = min(m, n)
    maxiter = 10 * n if maxiter is None else maxiter
    nb = float(np.linalg.norm(b))
    if nb == 0.0:
        return IterResult(np.zeros(n), np.array([0.0]), True)

    r = b - matvec(x)
    beta = float(np.linalg.norm(r))
    residuals = [beta / nb]
    steps = 0
    while residuals[-1] > tol and steps < maxiter and np.isfinite(beta):
        Q = np.zeros((m + 1, n))  # rows are the basis vectors q_0 .. q_m
        H = np.zeros((m + 1, m))
        g = np.zeros(m + 1)  # rotated right-hand side beta e1
        rotations: list[tuple[float, float]] = []
        Q[0] = r / beta
        g[0] = beta
        k = 0
        while k < m and steps < maxiter:
            h_next = arnoldi_step(matvec, Q, H, k)  # also stores q_k+1
            col_norm = float(np.linalg.norm(H[: k + 2, k]))  # = ||A q_k||
            for i, (c, s) in enumerate(rotations):  # earlier rotations on column k
                H[i, k], H[i + 1, k] = (
                    c * H[i, k] + s * H[i + 1, k],
                    (-s * H[i, k] + c * H[i + 1, k]),
                )
            c, s = givens_rotation(H[k, k], H[k + 1, k])
            rotations.append((c, s))
            H[k, k] = c * H[k, k] + s * H[k + 1, k]
            H[k + 1, k] = 0.0
            g[k], g[k + 1] = c * g[k], -s * g[k]
            k += 1
            steps += 1
            residuals.append(abs(g[k]) / nb)
            if residuals[-1] <= tol or h_next <= 1e-14 * col_norm:
                break  # converged, or the Krylov space is invariant: exact
        # solve the triangular k x k system R y = g and update x
        y = np.zeros(k)
        for i in range(k - 1, -1, -1):
            y[i] = (g[i] - H[i, i + 1 : k] @ y[i + 1 :]) / H[i, i]
        x = x + y @ Q[:k]
        r = b - matvec(x)
        beta = float(np.linalg.norm(r))
        residuals[-1] = beta / nb  # true residual at the end of the cycle
    return IterResult(x, np.array(residuals), bool(residuals[-1] <= tol))


def bicgstab(
    A: ArrayLike | Operator,
    b: ArrayLike,
    x0: ArrayLike | None = None,
    tol: float = 1e-8,
    maxiter: int | None = None,
) -> IterResult:
    """BiCGSTAB (van der Vorst) for non-symmetric A, with constant memory.

    CG for symmetric A gets its short recurrences from symmetry. BiCG keeps
    them for any A by working with two sequences (one for A, a "shadow" one
    for A^T); BiCGSTAB replaces the A^T part by a local one-dimensional
    residual minimisation in every step, which smooths BiCG's erratic
    convergence. Memory and work per step are constant (a handful of
    vectors, two matvecs), unlike GMRES; the price is that the residual is
    not monotone and the method can break down (a zero inner product).

    Args:
        maxiter: number of steps (two matvecs each), default 10 n.

    Returns:
        IterResult with the recursively updated relative residual after
        every step (the true residual up to rounding); converged=False
        after a breakdown.

    Raises:
        ValueError: for bad shapes or complex input.

    Cost: two matvecs + O(n) per step, O(n) memory.
    """
    matvec, n = _operator(A)
    b, x = _check_rhs(b, n, x0)
    maxiter = 10 * n if maxiter is None else maxiter
    nb = float(np.linalg.norm(b))
    if nb == 0.0:
        return IterResult(np.zeros(n), np.array([0.0]), True)

    r = b - matvec(x)
    r_hat = r.copy()  # fixed shadow residual
    rho = alpha = omega = 1.0
    v = p = np.zeros(n)
    residuals = [float(np.linalg.norm(r)) / nb]
    for _ in range(maxiter):
        if residuals[-1] <= tol:
            break
        rho_new = float(r_hat @ r)
        if rho_new == 0.0:
            break  # breakdown
        beta = (rho_new / rho) * (alpha / omega)
        p = r + beta * (p - omega * v)
        v = matvec(p)
        r_hat_v = float(r_hat @ v)
        if r_hat_v == 0.0:
            break  # breakdown
        alpha = rho_new / r_hat_v
        s = r - alpha * v
        if float(np.linalg.norm(s)) / nb <= tol:
            x = x + alpha * p
            residuals.append(float(np.linalg.norm(s)) / nb)
            break
        t = matvec(s)
        tt = float(t @ t)
        omega = float(t @ s) / tt if tt > 0 else 0.0
        if omega == 0.0:
            break  # breakdown
        x = x + alpha * p + omega * s
        r = s - omega * t
        rho = rho_new
        res = float(np.linalg.norm(r)) / nb
        if not np.isfinite(res):
            break
        residuals.append(res)
    return IterResult(x, np.array(residuals), bool(residuals[-1] <= tol))
