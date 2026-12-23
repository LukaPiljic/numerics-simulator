"""Chapter 7: symmetric eigenvalue problem.

The roots of the characteristic polynomial are badly conditioned, so
eigenvalues are never computed that way. Power iteration amplifies the
dominant eigendirection in every step, at rate |lambda_2 / lambda_1|. A
shift and an inversion make any wanted eigenvalue the dominant one. The QR
iteration produces similar matrices that converge to a diagonal matrix, and
so delivers all eigenvalues at once. Symmetric eigenvalues are well
conditioned (|d lambda| <= ||E||_2), non-symmetric ones need not be.

Contents:
    vector iterations   EigResult, power_iteration (optionally shifted),
                        inverse_iteration,
                        rayleigh_quotient_iteration
    deflation           DeflationResult, deflated_power_iteration
    QR iteration        givens_rotation, givens_qr, householder_tridiagonal,
                        QRIterationResult, qr_iteration (Householder reduction,
                        Wilkinson shift, deflation)
    localisation        gershgorin_discs (any square matrix)
    PageRank            random_web_graph, PageRankResult, pagerank (power
                        iteration on the Google matrix, not symmetric)
    SVD and PCA         SVDResult, svd_via_eig (eigenvalues of A^T A),
                        randomized_range, randomized_svd (random sketch,
                        top k singular triplets),
                        PCAResult, pca (eigenvectors of the covariance)
    Krylov              LanczosResult, lanczos (matrix-free, optional full
                        reorthogonalisation), ritz values and vectors

Spectral clustering (two_moons, similarity_graph, graph_laplacian,
fiedler_vector, spectral_bipartition) lives in numprog.part1.ch07_eigenvalues.spectral.
Nonsymmetric and rectangular matrices (hessenberg, qr_iteration_general for
the real Schur form, the Arnoldi process with its Ritz values, and pinv)
live in numprog.part1.ch07_eigenvalues.nonsymmetric, the cyclic Jacobi
method (JacobiResult, jacobi_eigenvalue) in numprog.part1.ch07_eigenvalues.jacobi,
and the decompositions as tools (householder_steps, givens_solve,
low_rank_approximation, gershgorin_condition_bound) in
numprog.part1.ch07_eigenvalues.decompositions.

Conventions:
    - The solvers are for real symmetric matrices only and raise ValueError
      for anything else (a non-symmetric matrix may have complex
      eigenvalues, which a symmetric code cannot represent). Symmetry is
      checked with relative tolerances.
    - Inputs are copied and never modified. Without a start vector x0 the
      vector iterations start from a seeded random vector
      (np.random.default_rng(0)), so every run is reproducible.
    - Eigenvectors have unit 2-norm; their sign is arbitrary.
    - The vector iterations stop when the residual ||A x - rho x||_2 is at
      most tol * ||A||_F, with rho = x^T A x the Rayleigh quotient.
    - inverse_iteration and rayleigh_quotient_iteration solve with chapter
      4's LU with the singularity check off (tol=0.0): A - mu I is meant to
      be nearly singular. An exact zero pivot means mu is an eigenvalue to
      working precision; mu is then moved by eps * ||A||_F (4 times further
      on each new zero pivot, at most 5 moves) and the solve repeated,
      because the eigenvector is still needed.
    - The solvers work on A / 2^e with max|a_ij| / 2^e in [1/2, 1), an
      exact scaling (as nonsymmetric.qr_iteration_general), and scale the
      eigenvalues back: ||A||_F cannot overflow or underflow, so matrices
      with entries near 1e200 or 1e-300 behave like their scaled versions.
    - Givens rotations follow [[c, s], [-s, c]] @ [a, b] = [r, 0].
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import hypot

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch04_direct_solvers.linear_direct import lu_partial_pivot, lu_solve

EPS = float(np.finfo(np.float64).eps)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _check_symmetric(A: ArrayLike) -> NDArray[np.float64]:
    """Return a float64 copy of A, or raise unless A is real and symmetric.

    Symmetric means square 2-D with n >= 1 and A == A^T up to rtol = 1e-12
    and atol = 1e-12 * max|A| (relative, so the scale of A does not matter).

    Raises:
        ValueError: if A is complex, not a non-empty square matrix, has
            entries that are not finite, or is not symmetric.
    """
    raw = np.asarray(A)
    if np.iscomplexobj(raw):
        raise ValueError("A must be real (complex input is not supported)")
    A = np.array(raw, dtype=np.float64)  # np.array copies
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError(f"need a non-empty square symmetric matrix, got {A.shape}")
    if not np.all(np.isfinite(A)):
        raise ValueError("A must have finite entries")
    scale = float(np.max(np.abs(A)))
    if not np.allclose(A, A.T, rtol=1e-12, atol=1e-12 * scale):
        raise ValueError("matrix must be symmetric (A == A^T)")
    return A


def _reject_complex(x: ArrayLike, name: str) -> None:
    """Raise ValueError if x is complex (a float64 copy would drop Im x)."""
    if np.iscomplexobj(x):
        raise ValueError(f"{name} must be real (complex input is not supported)")


def _scale_by_power_of_two(A: NDArray[np.float64]) -> tuple[NDArray[np.float64], int]:
    """(A / 2^e, e) with max|a_ij| / 2^e in [1/2, 1), or (A, 0) for A = 0.

    The scaling is exact (only the exponents change), so results computed
    from A / 2^e and multiplied by 2^e are those of A, without overflow or
    underflow in ||A||_F or in products of entries.
    """
    a_max = float(np.max(np.abs(A), initial=0.0))
    e = int(np.frexp(a_max)[1]) if a_max > 0 else 0
    return np.ldexp(A, -e), e


def _start_vector(
    n: int, x0: ArrayLike | None, name: str = "x0"
) -> NDArray[np.float64]:
    """Normalised copy of x0, or a seeded random unit vector if x0 is None.

    name is the argument's name in the caller, for the error message.

    Raises:
        ValueError: if x0 is complex, does not have shape (n,) or is zero.
    """
    if x0 is None:
        x = np.random.default_rng(0).standard_normal(n)
    else:
        _reject_complex(x0, name)
        x = np.array(x0, dtype=np.float64)
        if x.shape != (n,):
            raise ValueError(f"{name} must have shape ({n},), got {x.shape}")
    norm = np.linalg.norm(x)
    if norm == 0:
        raise ValueError(f"{name} must not be the zero vector")
    return x / norm


@dataclass(frozen=True, eq=False)
class EigResult:
    """Result of a vector iteration for one eigenpair.

    Attributes:
        value: the eigenvalue estimate (Rayleigh quotient of `vector`).
        vector: the eigenvector estimate, unit 2-norm.
        values: Rayleigh quotient after each iteration (the history).
        converged: True if the residual test was met within maxiter.
        vectors: shape (k + 1, n), the start vector and every iterate, or
            None unless the solver was called with keep_vectors=True.
    """

    value: float
    vector: NDArray[np.float64]
    values: NDArray[np.float64]
    converged: bool
    vectors: NDArray[np.float64] | None = None


def _result(
    value: float,
    x: NDArray[np.float64],
    values: list[float],
    converged: bool,
    vectors: list[NDArray[np.float64]] | None,
) -> EigResult:
    return EigResult(
        value=float(value),
        vector=x,
        values=np.array(values, dtype=np.float64),
        converged=converged,
        vectors=None if vectors is None else np.array(vectors),
    )


# --------------------------------------------------------------------------
# vector iterations
# --------------------------------------------------------------------------


def power_iteration(
    A: ArrayLike,
    x0: ArrayLike | None = None,
    tol: float = 1e-12,
    maxiter: int = 5000,
    keep_vectors: bool = False,
    *,
    shift: float = 0.0,
) -> EigResult:
    """Eigenvalue of largest modulus by power iteration (optionally shifted).

    Repeats x <- A x / ||A x||. Writing x in the eigenbasis, the component
    along u_1 grows fastest, so the angle to u_1 shrinks by |lambda_2 /
    lambda_1| per step. The eigenvalue estimate is the Rayleigh quotient
    x^T A x, whose error is the square of the vector error for symmetric A.
    values[k] is the estimate after step k + 1; texts that count the
    quotient of x0 itself as lambda^(0) have values[k] = lambda^(k+1).

    With a shift mu the iteration runs on A - mu I (no inversion, unlike
    inverse_iteration) and reports eigenvalues of A. It finds the
    eigenvalue lambda_i farthest from mu, which is always the smallest or
    the largest one, at rate max_{j != i} |lambda_j - mu| / |lambda_i - mu|.
    When the two ends are equally far (mu at their midpoint) the shifted
    eigenvalues have equal modulus and opposite sign: it does not converge.

    Pitfall: if x0 has no component along u_1, exact arithmetic never
    creates one and the iteration converges to the next eigenvalue instead
    (e.g. diag(3, 2, 1) with x0 = (0, 1, 1) gives 2). In floating point,
    rounding usually brings the component in, but not for a diagonal matrix.
    The default random start vector makes this practically impossible.

    For a negative dominant eigenvalue x flips sign every step; the
    residual test still converges. If lambda_1 = ... = lambda_r is repeated,
    x tends to the projection of x0 onto that eigenspace: an eigenvector,
    but one that depends on x0. If lambda_2 = -lambda_1, x oscillates
    between two directions and the residual test is never met.

    Args:
        A: real symmetric matrix (not modified).
        x0: start vector; default a seeded random vector.
        tol: stop when ||A x - rho x||_2 <= tol * ||A||_F.
        maxiter: maximal number of steps.
        keep_vectors: store every iterate in EigResult.vectors.
        shift: iterate with A - shift I (keyword only).

    Raises:
        ValueError: if A is not symmetric, x0 has the wrong shape or shift
            is not finite.

    Cost: one matrix-vector product, O(n^2), per step.
    """
    A = _check_symmetric(A)
    shift = float(shift)
    if not np.isfinite(shift):
        raise ValueError(f"shift must be finite, got {shift}")
    x = _start_vector(A.shape[0], x0)
    A, e = _scale_by_power_of_two(A)
    shift = float(np.ldexp(shift, -e))
    norm_a = float(np.linalg.norm(A))
    vectors = [x] if keep_vectors else None
    values: list[float] = []
    y = A @ x - shift * x
    rho = float(x @ y)  # Rayleigh quotient of A - shift I
    converged = False
    for _ in range(maxiter):
        norm_y = np.linalg.norm(y)
        if norm_y == 0:  # (A - shift I) x = 0: x is an eigenvector for shift
            rho, converged = 0.0, True
            break
        x = y / norm_y
        y = A @ x - shift * x
        rho = float(x @ y)
        values.append(rho + shift)
        if vectors is not None:
            vectors.append(x)
        # (A - shift I) x - rho x = A x - (rho + shift) x
        if np.linalg.norm(y - rho * x) <= tol * norm_a:
            converged = True
            break
    return _result(np.ldexp(rho + shift, e), x, np.ldexp(values, e), converged, vectors)


def _lu_with_shift(
    A: NDArray[np.float64], mu: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """LU of A - mu I with the singularity check off.

    An exact zero pivot means mu is an eigenvalue to working precision: move
    mu by delta = eps * ||A||_F and factor again. The moved mu can land on
    the next eigenvalue of a tight cluster, so every further zero pivot
    moves it 4 times further (delta, 5 delta, 21 delta, ...), 5 times at
    most.

    Raises:
        ValueError: if A - mu I still has a zero pivot after the 5 moves.
    """
    eye = np.eye(A.shape[0])
    norm_a = float(np.linalg.norm(A))
    delta = EPS * (norm_a if norm_a > 0 else 1.0)
    for _ in range(5):
        try:
            return lu_partial_pivot(A - mu * eye, tol=0.0)
        except ValueError:
            mu += delta
            delta *= 4.0
    return lu_partial_pivot(A - mu * eye, tol=0.0)


def inverse_iteration(
    A: ArrayLike,
    mu: float,
    x0: ArrayLike | None = None,
    tol: float = 1e-12,
    maxiter: int = 500,
    keep_vectors: bool = False,
) -> EigResult:
    """Eigenvalue nearest to the shift mu by inverse iteration.

    Power iteration on (A - mu I)^{-1}, whose eigenvalues are
    1 / (lambda_i - mu): the eigenvalue nearest to mu becomes the dominant
    one. The vector error shrinks by |lambda_near - mu| / |lambda_next - mu|
    per step, so a good shift converges fast. A - mu I is factored once
    (chapter 4's LU) and every step is one forward and one back
    substitution.

    The closer mu is to an eigenvalue, the more nearly singular A - mu I is,
    so the LU runs with tol=0.0. That is harmless: the solve error points
    almost entirely along the wanted eigenvector. If mu hits an eigenvalue
    exactly (exact zero pivot), mu is moved by eps * ||A||_F and A factored
    again (further moves, 4 times larger each, if the moved mu hits the
    next eigenvalue of a cluster).

    Args:
        A: real symmetric matrix (not modified).
        mu: the shift, a finite real number.
        x0: start vector; default a seeded random vector.
        tol: stop when ||A x - rho x||_2 <= tol * ||A||_F.
        maxiter: maximal number of steps.
        keep_vectors: store every iterate in EigResult.vectors.

    Raises:
        ValueError: if A is not symmetric, mu is not finite, x0 has the
            wrong shape, or A - mu I keeps an exact zero pivot after 5 moves
            of mu (a cluster of more than about 300 eigenvalues within
            eps ||A||_F of each other).

    Cost: (2/3) n^3 once for the LU, then O(n^2) per step.
    """
    A = _check_symmetric(A)
    mu = float(mu)
    if not np.isfinite(mu):
        raise ValueError(f"mu must be finite, got {mu}")
    x = _start_vector(A.shape[0], x0)
    A, e = _scale_by_power_of_two(A)
    norm_a = float(np.linalg.norm(A))
    P, L, R = _lu_with_shift(A, float(np.ldexp(mu, -e)))
    vectors = [x] if keep_vectors else None
    values: list[float] = []
    rho = float(x @ A @ x)
    converged = False
    for _ in range(maxiter):
        y = lu_solve(P, L, R, x)
        x = y / np.linalg.norm(y)
        Ax = A @ x
        rho = float(x @ Ax)
        values.append(rho)
        if vectors is not None:
            vectors.append(x)
        if np.linalg.norm(Ax - rho * x) <= tol * norm_a:
            converged = True
            break
    return _result(np.ldexp(rho, e), x, np.ldexp(values, e), converged, vectors)


def rayleigh_quotient_iteration(
    A: ArrayLike,
    x0: ArrayLike | None = None,
    tol: float = 1e-14,
    maxiter: int = 50,
    keep_vectors: bool = False,
) -> EigResult:
    """Eigenpair by Rayleigh quotient iteration (inverse iteration, new shift).

    Inverse iteration whose shift is the current Rayleigh quotient
    rho = x^T A x. As x improves, so does the shift, and for symmetric A
    the error drops cubically: a few steps reach machine precision. The
    price is a new LU of A - rho I in every step, and which eigenvalue it
    finds depends on x0 (usually one near the Rayleigh quotient of x0).

    If rho hits an eigenvalue exactly (exact zero pivot) while x is not yet
    an eigenvector, rho is moved by eps * ||A||_F for that solve (as in
    inverse_iteration); the residual test alone decides convergence.

    Args:
        A: real symmetric matrix (not modified).
        x0: start vector; default a seeded random vector.
        tol: stop when ||A x - rho x||_2 <= tol * ||A||_F.
        maxiter: maximal number of steps.
        keep_vectors: store every iterate in EigResult.vectors.

    Raises:
        ValueError: if A is not symmetric or x0 has the wrong shape.

    Cost: (2/3) n^3 per step (a fresh LU), cubic convergence.
    """
    A = _check_symmetric(A)
    x = _start_vector(A.shape[0], x0)
    A, e = _scale_by_power_of_two(A)
    norm_a = float(np.linalg.norm(A))
    vectors = [x] if keep_vectors else None
    values: list[float] = []
    Ax = A @ x
    rho = float(x @ Ax)
    converged = bool(np.linalg.norm(Ax - rho * x) <= tol * norm_a)
    for _ in range(maxiter):
        if converged:
            break
        y = lu_solve(*_lu_with_shift(A, rho), x)
        x = y / np.linalg.norm(y)
        Ax = A @ x
        rho = float(x @ Ax)
        values.append(rho)
        if vectors is not None:
            vectors.append(x)
        converged = bool(np.linalg.norm(Ax - rho * x) <= tol * norm_a)
    return _result(np.ldexp(rho, e), x, np.ldexp(values, e), converged, vectors)


# --------------------------------------------------------------------------
# Givens QR and QR iteration
# --------------------------------------------------------------------------

Rotation = tuple[int, float, float]  # (i, c, s): acts on rows/columns i-1, i


def givens_rotation(a: float, b: float) -> tuple[float, float]:
    """Rotation (c, s) with [[c, s], [-s, c]] @ [a, b] = [r, 0], r = hypot(a, b).

    Returns (1.0, 0.0) for b == 0 (nothing to eliminate).

    Cost: O(1). a and b are divided by max(|a|, |b|) first: hypot avoids
    overflow in a^2 + b^2, and the scaling keeps c^2 + s^2 = 1 for subnormal
    input, where a / hypot(a, b) would be rounded to a few bits.
    """
    if b == 0:
        return 1.0, 0.0
    scale = max(abs(a), abs(b))
    a, b = a / scale, b / scale
    r = hypot(a, b)
    return float(a / r), float(b / r)


def _triangularize(R: NDArray[np.float64]) -> list[Rotation]:
    """Reduce square R to upper triangular form in place, return the rotations.

    Column by column, the entries below the diagonal are eliminated from the
    bottom up, each with a rotation of two neighbouring rows. Only the rows
    down to the last nonzero entry of the column need a rotation, so a
    Hessenberg or tridiagonal matrix needs a single one per column. The
    eliminated entry is set to an exact 0.
    """
    n = R.shape[0]
    rotations: list[Rotation] = []
    for k in range(n - 1):
        below = np.flatnonzero(R[k + 1 :, k])
        if below.size == 0:
            continue
        for i in range(k + 1 + int(below[-1]), k, -1):
            c, s = givens_rotation(R[i - 1, k], R[i, k])
            if s == 0:
                continue
            upper, lower = R[i - 1, k:].copy(), R[i, k:].copy()
            R[i - 1, k:] = c * upper + s * lower
            R[i, k:] = -s * upper + c * lower
            R[i, k] = 0.0
            rotations.append((i, c, s))
    return rotations


def _rotate_columns(M: NDArray[np.float64], rotations: list[Rotation]) -> None:
    """M <- M G_1^T G_2^T ... in place (columns i-1, i for each rotation)."""
    for i, c, s in rotations:
        left, right = M[:, i - 1].copy(), M[:, i].copy()
        M[:, i - 1] = c * left + s * right
        M[:, i] = -s * left + c * right


def givens_qr(A: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """QR factorisation A = Q R of a square matrix with Givens rotations.

    Each rotation G_j zeroes one entry below the diagonal, so
    G_m ... G_1 A = R and Q = G_1^T ... G_m^T. Entries that are already
    zero are skipped: a tridiagonal (or Hessenberg) matrix needs only n - 1
    rotations instead of n (n - 1) / 2.

    Returns:
        (Q, R) with Q orthogonal and R upper triangular, with exact zeros
        below the diagonal.

    Raises:
        ValueError: if A is complex or not a non-empty square matrix.

    Cost: O(n^3) for a dense matrix, O(n^2) for a tridiagonal one (n - 1
    rotations, each touching two rows of R and two columns of Q).
    """
    _reject_complex(A, "A")
    R = np.array(A, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] != R.shape[1] or R.shape[0] == 0:
        raise ValueError(f"matrix must be square and non-empty, got {R.shape}")
    rotations = _triangularize(R)
    Q = np.eye(R.shape[0])
    _rotate_columns(Q, rotations)
    return Q, R


def householder_tridiagonal(
    A: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reduce a symmetric matrix to tridiagonal form, A = Q T Q^T.

    Step k uses a Householder reflection H = I - 2 v v^T that maps the part
    of column k below the sub-diagonal to zero. Applied from both sides
    (H A H, a similarity transform) it keeps the eigenvalues and the
    symmetry, and it does not refill the zeros of earlier columns. After
    n - 2 steps T is tridiagonal. The sign in v = x + sign(x_0) ||x|| e_1
    avoids cancellation; the other choice, u = x - ||x|| e_1 (H x =
    +||x|| e_1), is valid too but cancels when x is near +||x|| e_1.

    Returns:
        (T, Q) with T symmetric tridiagonal (exact zeros outside the three
        diagonals) and Q = H_1 ... H_{n-2} orthogonal.

    Raises:
        ValueError: if A is not symmetric.

    Cost: (10/3) n^3 for T (two one-sided rank-1 updates per step, symmetry
    not exploited; a symmetric rank-2 update needs (4/3) n^3), plus 2 n^3
    for Q (forward accumulation).
    """
    T = _check_symmetric(A)
    n = T.shape[0]
    Q = np.eye(n)
    for k in range(n - 2):
        x = T[k + 1 :, k]
        if not np.any(x[1:]):
            continue  # column already tridiagonal
        # v from x / 2^e (exact), so the squares in the norms cannot
        # underflow when x is tiny (as nonsymmetric._reflector does)
        v = np.ldexp(x, -int(np.frexp(np.max(np.abs(x)))[1]))
        norm_v = float(np.linalg.norm(v))
        v[0] += norm_v if v[0] >= 0 else -norm_v
        v /= np.linalg.norm(v)
        # H T H on the trailing rows and columns, Q <- Q H
        T[k + 1 :, k:] -= 2.0 * np.outer(v, v @ T[k + 1 :, k:])
        T[:, k + 1 :] -= 2.0 * np.outer(T[:, k + 1 :] @ v, v)
        Q[:, k + 1 :] -= 2.0 * np.outer(Q[:, k + 1 :] @ v, v)
    # keep the three diagonals only (the rest is zero up to rounding) and
    # make T exactly symmetric
    d = np.diag(T).copy()
    e = np.diag(T, -1).copy()
    return np.diag(d) + np.diag(e, -1) + np.diag(e, 1), Q


@dataclass(frozen=True, eq=False)
class QRIterationResult:
    """Result of qr_iteration.

    Attributes:
        eigenvalues: all eigenvalues, ascending.
        eigenvectors: orthonormal eigenvectors as columns, in the same
            order, or None unless compute_vectors=True.
        iterations: number of QR steps.
        converged: True if the matrix became diagonal within maxiter.
        iterates: the full matrix before the first and after every step,
            or None unless keep_iterates=True.
    """

    eigenvalues: NDArray[np.float64]
    eigenvectors: NDArray[np.float64] | None
    iterations: int
    converged: bool
    iterates: list[NDArray[np.float64]] | None = None


def _qr_step(
    T: NDArray[np.float64],
    lo: int,
    hi: int,
    mu: float,
    V: NDArray[np.float64] | None,
) -> None:
    """One shifted QR step on the block T[lo:hi, lo:hi], in place.

    B - mu I = Q R, B <- R Q + mu I = Q^T B Q. The block must be decoupled
    from the rest of T (zero rows and columns outside it). R Q is formed by
    applying the rotations to the columns of R, never forming Q. Only the
    lower triangle is kept and mirrored, so T stays exactly symmetric (and
    exactly tridiagonal if it was). V, if given, collects V <- V Q.
    """
    m = hi - lo
    B = T[lo:hi, lo:hi] - mu * np.eye(m)
    rotations = _triangularize(B)
    _rotate_columns(B, rotations)
    B += mu * np.eye(m)
    T[lo:hi, lo:hi] = np.tril(B) + np.tril(B, -1).T
    if V is not None:
        _rotate_columns(V[:, lo:hi], rotations)


def _wilkinson_shift(a: float, b: float, c: float) -> float:
    """Eigenvalue of [[a, b], [b, c]] nearer to c (cancellation-free form)."""
    if b == 0:
        return c
    d = (a - c) / 2
    sign = 1.0 if d >= 0 else -1.0
    return c - sign * b * b / (abs(d) + hypot(d, b))


def _active_start(T: NDArray[np.float64], hi: int) -> int:
    """Start lo of the block T[lo:hi, lo:hi] that is decoupled from rows < lo.

    The largest lo with T[lo:hi, :lo] exactly zero (deflated entries are set
    to exact zeros), so a reducible matrix is split into independent blocks.
    """
    lower = np.tril(T[:hi, :hi], -1) != 0
    # first nonzero column of each row's strictly lower part (row index if none)
    first = np.where(lower.any(axis=1), lower.argmax(axis=1), np.arange(hi))
    smallest = hi
    for lo in range(hi - 1, 0, -1):
        smallest = min(smallest, int(first[lo]))
        if smallest >= lo:
            return lo
    return 0


def qr_iteration(
    A: ArrayLike,
    shift: bool = True,
    compute_vectors: bool = False,
    tol: float | None = None,
    maxiter: int = 10_000,
    keep_iterates: bool = False,
    tridiagonalize: bool = True,
) -> QRIterationResult:
    """All eigenvalues (and optionally eigenvectors) of a symmetric matrix.

    QR iteration: A_k = Q_k R_k, A_{k+1} = R_k Q_k = Q_k^T A_k Q_k. Every
    A_k is similar to A (same eigenvalues) and stays symmetric, and the
    entries below the diagonal decay like (lambda_{i+1} / lambda_i)^k
    (eigenvalues ordered by modulus), so A_k tends to a diagonal matrix.

    shift=False runs exactly that on the full matrix until
    max|offdiag(A_k)| <= tol * ||A||_F. It is slow for close eigenvalues and
    stalls for eigenvalues of equal modulus (e.g. +1 and -1).

    shift=True works on the active (not yet deflated) block B and uses the
    Wilkinson shift mu, the eigenvalue of B's trailing 2 x 2 block nearer
    to its last diagonal entry: B - mu I = Q R, B <- R Q + mu I. The last row
    of B then converges to zero very fast (for symmetric tridiagonal
    matrices almost always cubically, at least quadratically). Once
    max|B[-1, :-1]| <= tol * max(|b_mm| + |b_{m-1,m-1}|, eps ||A||_F), that
    row and column are set to zero and B shrinks by one (deflation); the
    floor eps ||A||_F lets a block of zero eigenvalues deflate before its
    off-diagonal entries reach the subnormal range. The whole last row is
    tested, not only the sub-diagonal entry, so dense input works too; for
    tridiagonal input it is the same. On a dense block the Wilkinson shift
    can be useless (fliplr(eye(4)) gives mu = 0 and eigenvalues +1, -1 of
    equal modulus), so after 10 steps without deflation one exceptional
    shift b_mm + 0.75 ||B[-1, :-1]|| is used.

    tridiagonalize=True (default) first reduces a dense A to tridiagonal
    form T = Q^T A Q by Householder reflections, once, so every QR step after
    that needs only n - 1 rotations: O(n) work with band storage, O(n^2) in
    this dense implementation. Already tridiagonal input is used as it is. Pass
    False to watch the full matrix converge (with keep_iterates).

    compute_vectors=True multiplies all rotations (and Q) into V;
    A = V diag V^T.

    Args:
        A: real symmetric matrix (not modified).
        shift: Wilkinson shift and deflation (default) or the plain method.
        compute_vectors: also return the eigenvectors.
        tol: convergence tolerance, default eps.
        maxiter: maximal number of QR steps.
        keep_iterates: store a copy of the full matrix after every step
            (the first one is T if the matrix was tridiagonalised).
        tridiagonalize: reduce a dense A to tridiagonal form first.

    Raises:
        ValueError: if A is not symmetric.

    Cost: (10/3) n^3 once for the Householder reduction (plus 2 n^3 for the
    vectors), then O(n^2) per step
    in this dense storage (n - 1 rotations; O(n) per step with band storage;
    O(n^3) per step without the reduction). With shifts,
    about two steps per eigenvalue.
    """
    T, e = _scale_by_power_of_two(_check_symmetric(A))
    n = T.shape[0]
    tol = EPS if tol is None else tol
    norm_a = float(np.linalg.norm(T))
    V = np.eye(n) if compute_vectors else None
    if tridiagonalize and n > 2 and np.any(np.tril(T, -2)):
        T, Q = householder_tridiagonal(T)
        if V is not None:
            V = Q
    iterates = [T.copy()] if keep_iterates else None
    iterations = 0

    def record() -> None:
        if iterates is not None:
            iterates.append(T.copy())

    if not shift:

        def is_diagonal() -> bool:
            return float(np.max(np.abs(np.tril(T, -1)), initial=0.0)) <= tol * norm_a

        converged = is_diagonal()
        while not converged and iterations < maxiter:
            _qr_step(T, 0, n, 0.0, V)
            iterations += 1
            record()
            converged = is_diagonal()
    else:
        hi = n
        converged = False
        stalled = 0
        floor = EPS * norm_a
        while True:
            # deflate converged rows at the bottom of the active block
            while hi > 1:
                last = float(np.max(np.abs(T[hi - 1, : hi - 1])))
                scale = abs(T[hi - 1, hi - 1]) + abs(T[hi - 2, hi - 2])
                if last > tol * max(scale, floor):
                    break
                T[hi - 1, : hi - 1] = 0.0
                T[: hi - 1, hi - 1] = 0.0
                hi -= 1
                stalled = 0
            if hi <= 1:
                converged = True
                break
            if iterations >= maxiter:
                break
            lo = _active_start(T, hi)
            stalled += 1
            if stalled % 10 == 0:  # exceptional shift, breaks symmetric stalls
                mu = T[hi - 1, hi - 1] + 0.75 * float(
                    np.linalg.norm(T[hi - 1, lo : hi - 1])
                )
            else:
                mu = _wilkinson_shift(
                    T[hi - 2, hi - 2], T[hi - 1, hi - 2], T[hi - 1, hi - 1]
                )
            _qr_step(T, lo, hi, mu, V)
            iterations += 1
            record()

    eigenvalues = np.ldexp(np.diag(T), e)
    order = np.argsort(eigenvalues)
    return QRIterationResult(
        eigenvalues=eigenvalues[order],
        eigenvectors=None if V is None else V[:, order],
        iterations=iterations,
        converged=converged,
        iterates=None if iterates is None else [np.ldexp(M, e) for M in iterates],
    )


# --------------------------------------------------------------------------
# Gershgorin discs
# --------------------------------------------------------------------------


def gershgorin_discs(
    A: ArrayLike,
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Gershgorin discs of a square matrix (real or complex, any symmetry).

    Every eigenvalue lies in the union of the discs |z - a_ii| <= r_i with
    r_i = sum_{j != i} |a_ij|: for an eigenvector x with |x_i| maximal,
    row i of A x = lambda x gives |lambda - a_ii| |x_i| <= r_i |x_i|. A
    group of k discs disjoint from the others contains exactly k eigenvalues.

    Returns:
        (centers, radii) with centers = diag(A) (complex) and radii >= 0.

    Raises:
        ValueError: if A is not a non-empty square matrix.

    Cost: O(n^2).
    """
    A = np.array(A, dtype=np.complex128)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError(f"matrix must be square and non-empty, got {A.shape}")
    off = np.abs(A)
    np.fill_diagonal(off, 0.0)
    return np.diag(A).copy(), off.sum(axis=1)


# --------------------------------------------------------------------------
# PageRank
# --------------------------------------------------------------------------


def random_web_graph(
    n_pages: int, links_per_page: int = 3, seed: int = 0
) -> NDArray[np.float64]:
    """Adjacency matrix of a small random web graph with a few hubs.

    adj[i, j] = 1 if page i links to page j. Every page links to exactly
    links_per_page distinct other pages (no self-links), drawn with
    probability proportional to 1 / (j + 1) (Zipf): low page numbers attract
    many links and become hubs. Deterministic for a given seed.

    Raises:
        ValueError: unless 1 <= links_per_page < n_pages.

    Cost: O(n_pages^2).
    """
    n, k = int(n_pages), int(links_per_page)
    if not 1 <= k < n:
        raise ValueError(f"need 1 <= links_per_page < n_pages, got {k} and {n}")
    rng = np.random.default_rng(seed)
    popularity = 1.0 / np.arange(1, n + 1)
    adj = np.zeros((n, n))
    for i in range(n):
        p = popularity.copy()
        p[i] = 0.0  # no self-links
        adj[i, rng.choice(n, size=k, replace=False, p=p / p.sum())] = 1.0
    return adj


@dataclass(frozen=True, eq=False)
class PageRankResult:
    """Result of pagerank.

    Attributes:
        ranks: the PageRank vector, non-negative, sums to 1.
        changes: ||x_{k+1} - x_k||_1 for every iteration.
        converged: True if the last change was <= tol within maxiter.
    """

    ranks: NDArray[np.float64]
    changes: NDArray[np.float64]
    converged: bool


def pagerank(
    adjacency: ArrayLike,
    alpha: float = 0.85,
    tol: float = 1e-10,
    maxiter: int = 1000,
) -> PageRankResult:
    """PageRank by power iteration on the Google matrix, without forming it.

    A random surfer follows one of the out-links of the current page with
    probability alpha (links weighted by adjacency[i, j]) and jumps to a
    uniformly random page otherwise. A page without out-links (dangling)
    sends the surfer to a uniformly random page. The ranks are the
    stationary distribution, the eigenvector of the column-stochastic
    Google matrix G for its eigenvalue 1:

        x <- alpha * ((x / outdeg) @ adj) + (alpha * dangling_mass + 1 - alpha) / n

    Two iterates differ by a vector with sum 0, on which G acts as alpha
    times a stochastic matrix, so the change shrinks by a factor <= alpha
    per step: alpha -> 1 converges slowly.

    Args:
        adjacency: square non-negative matrix, adjacency[i, j] > 0 if page
            i links to page j.
        alpha: damping factor, 0 < alpha < 1.
        tol: stop when ||x_{k+1} - x_k||_1 <= tol.
        maxiter: maximal number of iterations.

    Raises:
        ValueError: if adjacency is complex, not square, non-empty and
            non-negative, or alpha is not in (0, 1).

    Cost: O(n^2) per iteration with a dense adjacency (O(number of links)
    with a sparse one); at most about log(tol) / log(alpha) iterations
    (usually fewer: the bound alpha per step is rarely attained).
    """
    _reject_complex(adjacency, "adjacency")
    adj = np.array(adjacency, dtype=np.float64)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1] or adj.shape[0] == 0:
        raise ValueError(f"adjacency must be square and non-empty, got {adj.shape}")
    if not np.all(np.isfinite(adj)) or np.any(adj < 0):
        raise ValueError("adjacency must be finite and non-negative")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    n = adj.shape[0]
    outdeg = adj.sum(axis=1)
    dangling = outdeg == 0
    # dangling rows of adj are zero, so dividing them by 1 changes nothing
    safe_outdeg = np.where(dangling, 1.0, outdeg)
    x = np.full(n, 1.0 / n)
    changes: list[float] = []
    converged = False
    for _ in range(maxiter):
        x_new = alpha * ((x / safe_outdeg) @ adj)
        x_new += (alpha * x[dangling].sum() + 1 - alpha) / n
        changes.append(float(np.abs(x_new - x).sum()))
        x = x_new
        if changes[-1] <= tol:
            converged = True
            break
    return PageRankResult(
        ranks=x / x.sum(), changes=np.array(changes), converged=converged
    )


# --------------------------------------------------------------------------
# SVD via A^T A, and PCA
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SVDResult:
    """Thin singular value decomposition A = U diag(s) Vt.

    Attributes:
        U: m x k with orthonormal columns, k = min(m, n).
        s: singular values, descending, >= 0.
        Vt: k x n with orthonormal rows.
    """

    U: NDArray[np.float64]
    s: NDArray[np.float64]
    Vt: NDArray[np.float64]


def _fix_signs(V: NDArray[np.float64]) -> NDArray[np.float64]:
    """Flip columns so that the entry of largest modulus is positive."""
    idx = np.argmax(np.abs(V), axis=0)
    return V * np.where(V[idx, np.arange(V.shape[1])] < 0, -1.0, 1.0)


def _orthonormal_columns(
    W: NDArray[np.float64], keep: float = 0.5
) -> NDArray[np.float64]:
    """Gram-Schmidt (twice) over the columns of W, completing lost ones.

    A column that is (nearly) dependent on the previous ones, i.e. keeps at
    most the fraction `keep` of its norm after orthogonalisation, is
    replaced by the unit vector e_i with the largest part orthogonal to them
    (at least 1/sqrt(m) of it remains), so the result always has
    orthonormal columns.

    Cost: O(m k^2), plus O(m^2 k) for completed columns.
    """
    m, k = W.shape
    Q = np.zeros((m, k))
    for j in range(k):
        v, start = W[:, j].copy(), float(np.linalg.norm(W[:, j]))
        for _ in range(2):
            v -= Q[:, :j] @ (Q[:, :j].T @ v)
        if not (start > 0 and np.linalg.norm(v) > keep * start):
            E = np.eye(m) - Q[:, :j] @ Q[:, :j].T  # projector onto the rest
            v = E[:, np.argmax(np.linalg.norm(E, axis=0))].copy()
            for _ in range(2):
                v -= Q[:, :j] @ (Q[:, :j].T @ v)
        Q[:, j] = v / np.linalg.norm(v)
    return Q


def svd_via_eig(A: ArrayLike) -> SVDResult:
    """Singular value decomposition from the eigenvalues of A^T A.

    A^T A = V diag(s^2) V^T is symmetric positive semidefinite, so
    qr_iteration gives V and s = sqrt(lambda). Then A v_i = s_i u_i, so
    u_i = A v_i / s_i (made orthonormal once more by Gram-Schmidt, and
    completed where s_i is 0). For a wide A the SVD of A^T is transposed.

    This is the textbook route and it shows the chapter's theme: forming
    A^T A squares the condition number, exactly like the normal equations of
    least squares (chapter 2). A singular value s_i is perturbed by about
    eps * s_max^2 / s_i, so values below sqrt(eps) * s_max ~ 1e-8 * s_max
    are lost. Library SVDs (Golub-Kahan bidiagonalisation) work on A itself
    and keep them. A is scaled by a power of two first (exactly), so A^T A
    cannot overflow or underflow; s is scaled back.

    Raises:
        ValueError: unless A is a real, finite, non-empty 2-D array.

    Cost: O(m n^2) for A^T A and U, plus the eigenvalue problem of size
    n = min(m, n) (O(n^3)).
    """
    _reject_complex(A, "A")
    A = np.array(A, dtype=np.float64)
    if A.ndim != 2 or A.size == 0:
        raise ValueError(f"need a non-empty 2-D array, got shape {A.shape}")
    if not np.all(np.isfinite(A)):
        raise ValueError("A must have finite entries")
    m, n = A.shape
    if m < n:
        t = svd_via_eig(A.T)
        return SVDResult(U=t.Vt.T, s=t.s, Vt=t.U.T)
    A, e = _scale_by_power_of_two(A)
    res = qr_iteration(A.T @ A, compute_vectors=True)
    order = np.argsort(res.eigenvalues)[::-1]
    s = np.sqrt(np.maximum(res.eigenvalues[order], 0.0))
    V = _fix_signs(res.eigenvectors[:, order])
    with np.errstate(divide="ignore", invalid="ignore"):
        W = np.where(s > 0, (A @ V) / s, 0.0)
    return SVDResult(U=_orthonormal_columns(W), s=np.ldexp(s, e), Vt=V.T)


def _gram_schmidt_twice(Y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Orthonormal m x k basis containing the range of Y (m x k): classical
    Gram-Schmidt applied twice per column ("twice is enough"). A direction
    is kept down to 1e-12 of its column's norm; below that the remainder is
    rounding noise, and the column is replaced by a unit vector orthogonal
    to the others (see _orthonormal_columns), so the shape is always m x k.
    """
    return _orthonormal_columns(Y, keep=1e-12)


def randomized_range(
    A: ArrayLike, ell: int, power_iters: int = 0, seed: int = 0
) -> NDArray[np.float64]:
    """Orthonormal m x ell basis Q of the range of A Omega, Omega Gaussian
    (steps 1 to 3 of randomized_svd). Q Q^T A approximates A. If A Omega
    has rank below ell, Q is completed by unit vectors orthogonal to it.

    Raises:
        ValueError: unless A is a real 2-D array and 1 <= ell <= min(m, n).
    """
    _reject_complex(A, "A")
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError(f"need a 2-D array, got shape {A.shape}")
    m, n = A.shape
    if not 1 <= ell <= min(m, n):
        raise ValueError(f"need 1 <= ell <= {min(m, n)}, got {ell}")
    rng = np.random.default_rng(seed)
    Y = A @ rng.standard_normal((n, ell))
    for _ in range(power_iters):
        Z = _gram_schmidt_twice(A.T @ _gram_schmidt_twice(Y))
        Y = A @ Z
    return _gram_schmidt_twice(Y)


def randomized_svd(
    A: ArrayLike,
    k: int,
    oversample: int = 10,
    power_iters: int = 1,
    seed: int = 0,
) -> SVDResult:
    """The k largest singular triplets from a random sketch (Halko,
    Martinsson and Tropp 2011).

    1. Multiply A by a random n x (k + p) Gaussian matrix: Y = A Omega. Its
       columns are random combinations of A's columns, so they lie mostly in
       the span of the top singular vectors.
    2. Optionally sharpen with q power iterations Y <- A (A^T Y), which
       raises the singular values to the power 2q + 1 and so separates the
       top ones from the tail (re-orthonormalised each time).
    3. Q = orthonormal basis of Y; B = Q^T A is small, (k + p) x n.
    4. SVD of B (svd_via_eig), U = Q U_B; keep k triplets.

    Without power iterations the expected error obeys
    E ||A - Q Q^T A||_F <= sqrt(1 + k / (p - 1)) (sum_{j>k} s_j^2)^(1/2):
    almost the best rank-k error, with p = 10 extra columns.

    A is scaled by a power of two first (exactly) and s scaled back, so the
    norms in the Gram-Schmidt steps cannot overflow or underflow.

    Raises:
        ValueError: unless A is a real, finite 2-D array, 1 <= k,
            oversample >= 0 and k + oversample <= min(m, n).

    Cost: O(m n (k + p)) per pass over A (2 q + 2 passes), far below the
    O(m n min(m, n)) of a full SVD when k is small.
    """
    _reject_complex(A, "A")
    A = np.array(A, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError(f"need a 2-D array, got shape {A.shape}")
    if not np.all(np.isfinite(A)):
        raise ValueError("A must have finite entries")
    m, n = A.shape
    ell = k + oversample
    if k < 1 or oversample < 0 or ell > min(m, n):
        raise ValueError(
            f"need 1 <= k, oversample >= 0 and k + oversample <= {min(m, n)}, "
            f"got k = {k}, oversample = {oversample}"
        )
    A, e = _scale_by_power_of_two(A)
    Q = randomized_range(A, ell, power_iters, seed)
    small = svd_via_eig(Q.T @ A)
    return SVDResult(U=Q @ small.U[:, :k], s=np.ldexp(small.s[:k], e), Vt=small.Vt[:k])


@dataclass(frozen=True)
class PCAResult:
    """Principal component analysis of a data matrix X (samples as rows).

    Attributes:
        mean: column means of X, shape (d,).
        components: principal directions as rows, shape (k, d), orthonormal,
            ordered by decreasing variance.
        explained_variance: variance of the data along each component.
        explained_variance_ratio: that variance over the total variance
            (sums to 1 only if all components are kept).
        scores: coordinates of the centred samples in the component basis,
            (X - mean) @ components.T, shape (n, k).
    """

    mean: NDArray[np.float64]
    components: NDArray[np.float64]
    explained_variance: NDArray[np.float64]
    explained_variance_ratio: NDArray[np.float64]
    scores: NDArray[np.float64]


def pca(X: ArrayLike, n_components: int | None = None) -> PCAResult:
    """Principal component analysis with the chapter's own eigensolver.

    Centre the data, form the covariance C = Xc^T Xc / (n - 1) (symmetric
    positive semidefinite) and diagonalise it with qr_iteration. The
    eigenvectors are the directions of largest variance, the eigenvalues
    the variances along them. Keeping the first k components is the best
    rank-k approximation of the centred data in the least-squares sense.

    The sign of each component is fixed so that its entry of largest
    modulus is positive, which makes the result reproducible.

    Args:
        X: data, shape (n samples, d features), n >= 2.
        n_components: number k of components to keep, 1 <= k <= d
            (default: all d).

    The centred data are scaled by a power of two (exactly) before the
    covariance is formed, so components and ratios do not suffer from
    overflow or underflow; the variances are scaled back (to inf or 0 if
    they themselves leave the double range, for data beyond about 1e154
    or below 1e-162).

    Raises:
        ValueError: for a complex or non-2-D X, fewer than 2 samples or a
            bad k.

    Cost: O(n d^2) for the covariance, O(d^3) for the eigenvalue problem.
    """
    _reject_complex(X, "X")
    X = np.array(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
        raise ValueError(f"need data of shape (n >= 2, d >= 1), got {X.shape}")
    n, d = X.shape
    k = d if n_components is None else int(n_components)
    if not 1 <= k <= d:
        raise ValueError(f"n_components must be in [1, {d}], got {n_components}")
    mean = X.mean(axis=0)
    Xc = X - mean
    Xs, e = _scale_by_power_of_two(Xc)
    res = qr_iteration(Xs.T @ Xs / (n - 1), compute_vectors=True)
    order = np.argsort(res.eigenvalues)[::-1]
    variance = np.maximum(res.eigenvalues[order], 0.0)  # of Xs, times 4^-e
    components = _fix_signs(res.eigenvectors[:, order]).T[:k]
    total = float(variance.sum())
    ratio = variance[:k] / total if total > 0 else np.zeros(k)
    with np.errstate(over="ignore", under="ignore"):  # 4^e: may leave the range
        explained = np.ldexp(variance[:k], 2 * e)
    return PCAResult(
        mean=mean,
        components=components,
        explained_variance=explained,
        explained_variance_ratio=ratio,
        scores=Xc @ components.T,
    )


# --------------------------------------------------------------------------
# Deflation: several eigenpairs with the power iteration
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class DeflationResult:
    """Result of deflated_power_iteration.

    Attributes:
        values: the k eigenvalues found, in order of decreasing modulus
            (repeated ones as often as their multiplicity).
        vectors: the eigenvectors as columns, shape (n, k).
        iterations: power-iteration steps needed for each pair.
        histories: the Rayleigh quotient history of each pair.
        converged: True if every pair met the tolerance.
    """

    values: NDArray[np.float64]
    vectors: NDArray[np.float64]
    iterations: list[int]
    histories: list[NDArray[np.float64]]
    converged: bool


def deflated_power_iteration(
    A: ArrayLike, k: int, tol: float = 1e-12, maxiter: int = 5000
) -> DeflationResult:
    """The k eigenpairs of largest modulus by power iteration and deflation.

    After the power iteration has found (lambda_1, u_1), Hotelling's
    deflation removes that pair:

        A_2 = A - lambda_1 u_1 u_1^T

    has the same eigenvectors, with lambda_1 replaced by 0 (A symmetric,
    u_1 orthogonal to all others). So the power iteration on A_2 finds
    lambda_2, and so on. Pair j converges at rate |lambda_{j+1} / lambda_j|:
    a small gap anywhere slows down exactly that pair.

    The code deflates by projection, B_j = P A P with P = I - U U^T and U
    the vectors found so far, and starts each pair from a fresh seeded
    random vector, projected orthogonal to U. A fresh vector matters for a
    repeated eigenvalue: the first pair converges to the projection of its
    start vector onto the eigenspace, so the same start vector, projected,
    would have no component left there and skip the other copies.
    For exact eigenpairs this is the same matrix as Hotelling's, but it
    keeps the iterates orthogonal to U even when the rest of the spectrum
    is zero (k > rank A): A - lambda_1 u_1 u_1^T - ... is then rounding
    noise, whose dominant "eigenvector" is arbitrary. Convergence is
    measured against the original matrix, ||B_j x - rho x|| <= tol ||A||_F,
    and if ||B_j||_F <= tol ||A||_F already, the remaining pairs are the
    projected start vector, completed to an orthonormal set, with 0
    iterations: every vector orthogonal to U is then an eigenvector to the
    tolerance.

    Each deflation uses the computed, slightly wrong u_j, so the errors of
    earlier pairs carry over into later ones; for many eigenpairs, subspace
    (block) iteration or the QR iteration are the better tools. Deflation
    is the idea behind finding the first few principal components one by
    one.

    Args:
        A: real symmetric matrix (not modified).
        k: number of eigenpairs, 1 <= k <= n.
        tol, maxiter: passed to power_iteration for each pair (tol
            relative to ||A||_F).

    Raises:
        ValueError: if A is not symmetric or k is out of range.

    Cost: k power iterations, O(n^2) per step, plus O(n^2 j) for the
    projected matrix of pair j.
    """
    A = _check_symmetric(A)
    n = A.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"k must be in [1, {n}], got {k}")
    A, e = _scale_by_power_of_two(A)  # exact; values are scaled back
    norm_a = float(np.linalg.norm(A))
    values, vectors, iterations, histories = [], [], [], []
    converged = True
    rng = np.random.default_rng(0)  # one generator: a new draw for every pair
    x0 = rng.standard_normal(n)
    B, x0 = A, x0 / np.linalg.norm(x0)
    for j in range(k):
        if j > 0:
            # B = P A P, P = I - U U^T, in low-rank form; start orthogonal to U
            U = np.column_stack(vectors)
            AU = A @ U
            B = A - U @ AU.T - AU @ U.T + U @ (U.T @ AU) @ U.T
            B = (B + B.T) / 2
            # project the rounding errors too (columns last), so B x stays
            # orthogonal to U even when B is nothing but rounding noise
            B = B - (B @ U) @ U.T
            B = B - U @ (U.T @ B)
            for _ in range(10):  # j < n: a zero projection has probability 0
                x = rng.standard_normal(n)
                x0 = x.copy()
                for _ in range(2):
                    x0 = x0 - U @ (U.T @ x0)
                if np.linalg.norm(x0) > 1e-3 * np.linalg.norm(x):
                    break
            x0 = x0 / np.linalg.norm(x0)
        norm_b = float(np.linalg.norm(B))
        if norm_b <= tol * norm_a:
            # the rest of the spectrum is zero to the tolerance: any
            # orthonormal vectors orthogonal to U are eigenvectors; start
            # from x0 and complete by unit vectors (_orthonormal_columns)
            W = np.column_stack(vectors + [x0] * (k - j))
            for x in _orthonormal_columns(W, keep=1e-8)[:, j:].T:
                rho = float(x @ A @ x)
                values.append(rho)
                vectors.append(x)
                iterations.append(0)
                histories.append(np.array([rho]))
            break
        res = power_iteration(B, x0=x0, tol=tol * norm_a / norm_b, maxiter=maxiter)
        values.append(res.value)
        vectors.append(res.vector)
        iterations.append(len(res.values))
        histories.append(res.values)
        converged = converged and res.converged
    return DeflationResult(
        values=np.ldexp(values, e),
        vectors=np.column_stack(vectors),
        iterations=iterations,
        histories=[np.ldexp(h, e) for h in histories],
        converged=converged,
    )


# --------------------------------------------------------------------------
# Lanczos: the Krylov view of the symmetric eigenvalue problem
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LanczosResult:
    """Result of k Lanczos steps: A Q^T = Q^T T + beta_k q_{k+1} e_k^T.

    T is tridiagonal and the Lanczos vectors are the rows of Q, so
    T = Q A Q^T. The last term is the residual of step k (not stored); it is
    0 when the Krylov space is invariant.

    Attributes:
        alpha: diagonal of T, shape (k,).
        beta: off-diagonal of T, shape (k - 1,).
        Q: the Lanczos vectors as rows, shape (k, n); orthonormal in exact
            arithmetic (and in floating point with reorthogonalisation).
    """

    alpha: NDArray[np.float64]
    beta: NDArray[np.float64]
    Q: NDArray[np.float64]

    @property
    def steps(self) -> int:
        return len(self.alpha)

    def tridiagonal(self) -> NDArray[np.float64]:
        """T = Q A Q^T (Lanczos vectors as rows of Q) as a dense k x k matrix."""
        return np.diag(self.alpha) + np.diag(self.beta, 1) + np.diag(self.beta, -1)

    def ritz(
        self, compute_vectors: bool = False
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        """Ritz values (eigenvalues of T, ascending) and Ritz vectors.

        The Ritz vectors Q^T s_i (s_i eigenvectors of T) are returned as the
        columns of an n x k matrix, or None. T is solved with qr_iteration.

        Cost: O(k^2) per QR step on the tridiagonal T, O(k^3 + n k^2) with
        vectors.
        """
        res = qr_iteration(self.tridiagonal(), compute_vectors=compute_vectors)
        if not compute_vectors:
            return res.eigenvalues, None
        return res.eigenvalues, self.Q.T @ res.eigenvectors


Matvec = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def lanczos(
    A: ArrayLike | Matvec,
    k: int,
    x0: ArrayLike | None = None,
    reorthogonalize: bool = True,
    n: int | None = None,
) -> LanczosResult:
    """k steps of the Lanczos process for a symmetric matrix or operator.

    The Krylov space span{x0, A x0, ..., A^(k-1) x0} contains far better
    eigenvector approximations than its last vector A^(k-1) x0, which is all
    the power iteration keeps. Lanczos builds an orthonormal basis q_1 ..
    q_k of it with a three-term recurrence (symmetry makes all other inner
    products vanish):
        beta_j q_j+1 = A q_j - alpha_j q_j - beta_j-1 q_j-1,
        alpha_j = q_j^T A q_j.
    The eigenvalues of the small tridiagonal T = Q A Q^T (Ritz values; Q
    has the q_j as rows) approximate the extremal eigenvalues of A after a
    few dozen steps, at the cost of one matvec per step.

    In floating point the q_j lose orthogonality as soon as a Ritz value
    converges, and copies of converged eigenvalues ("ghosts") appear among
    the Ritz values. reorthogonalize=True removes the components along all
    previous q_j explicitly (two Gram-Schmidt passes), which keeps Q
    orthonormal to working precision at O(n k) extra cost per step.

    Args:
        A: symmetric ndarray (checked), or a function v -> A v for a
            symmetric operator that is never stored (then n is required,
            unless a Poisson2D-like object with attribute n is passed).
            Symmetry of an operator is the caller's promise.
        k: number of steps, k >= 1. Stops early, with fewer steps, if the
            Krylov space becomes invariant (beta = 0: T is then exact); with
            reorthogonalisation that happens at n steps at the latest. The
            plain recurrence may run past n steps in floating point, which
            is how ghost eigenvalues pile up.
        x0: start vector, default a seeded random vector.
        reorthogonalize: full reorthogonalisation (default) or the plain
            three-term recurrence.
        n: dimension, for a plain function A.

    Raises:
        ValueError: for a non-symmetric matrix, a missing or bad n, k out of
            range (k < 1), or a bad x0.

    Cost: k matvecs + O(n k) (plain) or O(n k^2) (reorthogonalised).
    """
    if callable(A) and not isinstance(A, np.ndarray):
        matvec = A
        n = getattr(A, "n", n)
        if n is None or n < 1:
            raise ValueError("pass n for a matrix-free operator")
    else:
        M = _check_symmetric(A)
        n = M.shape[0]

        def matvec(v: NDArray[np.float64]) -> NDArray[np.float64]:
            return M @ v

    if k < 1:
        raise ValueError(f"need k >= 1, got {k}")
    q = _start_vector(n, x0)
    Q = np.zeros((k, n))
    alpha = np.zeros(k)
    beta = np.zeros(max(k - 1, 0))
    Q[0] = q
    scale = 0.0
    for j in range(k):
        w = np.asarray(matvec(Q[j]), dtype=np.float64)
        if j > 0:
            w = w - beta[j - 1] * Q[j - 1]
        alpha[j] = Q[j] @ w
        w = w - alpha[j] * Q[j]
        if reorthogonalize:
            for _ in range(2):  # "twice is enough"
                w = w - Q[: j + 1].T @ (Q[: j + 1] @ w)
        if j == k - 1:
            break
        b = float(np.linalg.norm(w))
        scale = max(scale, abs(alpha[j]), b)
        complete = reorthogonalize and j + 1 == n  # nothing left to span
        if b <= 1e-14 * scale or complete:  # invariant subspace: T is exact
            return LanczosResult(alpha[: j + 1], beta[:j], Q[: j + 1])
        beta[j] = b
        Q[j + 1] = w / b
    return LanczosResult(alpha, beta, Q)
