"""Chapter 4: direct solvers for linear systems.

Gaussian elimination brings A x = b to triangular form. The LU factorisation
stores those steps, so every further right-hand side costs only O(n^2).
Without pivoting a tiny pivot can blow up rounding errors (a stability
issue); cond(A) decides how much a small residual says about the error.

Contents:
    triangular systems  forward_substitution, back_substitution
    LU factorisation    lu_nopivot, lu_doolittle (row by row, the same
                        operations in another order), lu_partial_pivot,
                        lu_complete_pivot, lu_solve, lu_complete_solve,
                        gauss_solve
    short arithmetic    gauss_solve_rounded (every operation rounded to a
                        FloatSystem of chapter 1, e.g. 3 decimal digits),
                        RoundedGauss
    diagnostics         growth_factor, elimination_stages
    structured systems  thomas (tridiagonal), bandwidth, band_lu and
                        band_solve (band matrices), cholesky (symmetric
                        positive definite), ldlt and ldlt_solve (symmetric,
                        also indefinite, without pivoting)
    test matrices       hilbert
    helpers             check_square_system, default_pivot_tol, unpack_lu
                        (shared with the blocked LU of chapter 18 in
                        the follow-up project Numerics-Further)

Conventions:
    - Every function copies its input to float64 before working in place; the
      caller's arrays are never modified.
    - Right-hand sides b may have shape (n,) or (n, k) (k systems at once);
      the result has the same shape.
    - Factorisations follow P A = L R: L unit lower triangular, R upper
      triangular (R as in German "rechts", called U in most English texts),
      P an n x n permutation matrix. Complete pivoting also permutes the
      columns: P A Q = L R with a second permutation matrix Q.
    - LDL^T returns L unit lower triangular and d as a vector (D = diag(d)).
    - Singularity: lu_partial_pivot raises if the largest available pivot is
      <= tol (default n * eps * max|A|), not only if it is exactly 0.
      lu_complete_pivot and ldlt use the same default tolerance.
      lu_nopivot, the naive method, only stops at an exact zero pivot.
    - Formulas and error messages count rows, steps and pivots from 1
      (x_1, ..., x_n, "zero pivot in step 1"); array indices in the code
      start at 0.
"""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch01_floating_point.formats import FloatSystem


def _reject_complex(*arrays: ArrayLike | None) -> None:
    """Refuse complex input, which a float64 copy would silently truncate."""
    if any(a is not None and np.iscomplexobj(a) for a in arrays):
        raise ValueError("complex input is not supported (real systems only)")


def check_square_system(
    A: ArrayLike, b: ArrayLike | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Validate a square system and return float64 copies of A and b.

    Returns:
        (A, b) as new float64 arrays; b is None if none was given.

    Raises:
        ValueError: if A is not a square 2-D array with n >= 1, or b does not
            have shape (n,) or (n, k), or either is complex (converting it
            to float64 would silently drop the imaginary part).
    """
    _reject_complex(A, b)
    A = np.array(A, dtype=np.float64)  # np.array copies
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {A.shape}")
    n = A.shape[0]
    if n == 0:
        raise ValueError("matrix must not be empty")
    if b is None:
        return A, None
    b = np.array(b, dtype=np.float64)
    if b.ndim not in (1, 2) or b.shape[0] != n:
        raise ValueError(f"right-hand side must have shape ({n},) or ({n}, k)")
    return A, b


# --------------------------------------------------------------------------
# Triangular systems
# --------------------------------------------------------------------------


def forward_substitution(
    L: ArrayLike, b: ArrayLike, unit_diagonal: bool = False
) -> NDArray[np.float64]:
    """Solve L y = b for a lower triangular square matrix L.

    The first equation contains only y_1; solve it, then go downwards:
        y_i = (b_i - sum_{j < i} l_ij y_j) / l_ii.
    Entries above the diagonal are ignored.

    Args:
        L: lower triangular matrix.
        b: right-hand side(s), shape (n,) or (n, k).
        unit_diagonal: treat the diagonal as ones without reading it (the L
            of an LU factorisation stored in one packed array).

    Raises:
        ValueError: on shape errors, or a zero diagonal entry when
            unit_diagonal is False (L singular).

    Cost: O(n^2) per right-hand side.
    """
    L, y = check_square_system(L, b)
    n = L.shape[0]
    if not unit_diagonal and np.any(np.diag(L) == 0):
        raise ValueError("L is singular (zero on the diagonal)")
    for i in range(n):
        y[i] = y[i] - L[i, :i] @ y[:i]
        if not unit_diagonal:
            y[i] = y[i] / L[i, i]
    return y


def back_substitution(R: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Solve R x = b for an upper triangular square matrix R.

    The last equation contains only x_n; solve it, then go upwards:
        x_i = (b_i - sum_{j > i} r_ij x_j) / r_ii.
    Entries below the diagonal are ignored.

    Raises:
        ValueError: if R is not square, b does not match, or a diagonal
            entry is zero (R singular).

    Cost: O(n^2) per right-hand side.
    """
    R, x = check_square_system(R, b)
    n = R.shape[0]
    diag = np.diag(R)
    if np.any(diag == 0):
        raise ValueError("R is singular (zero on the diagonal)")
    for i in range(n - 1, -1, -1):
        x[i] = (x[i] - R[i, i + 1 :] @ x[i + 1 :]) / diag[i]
    return x


# --------------------------------------------------------------------------
# LU factorisation
# --------------------------------------------------------------------------


def default_pivot_tol(A: NDArray[np.float64]) -> float:
    """The default pivot tolerance n * eps * max|A|: pivots at or below it
    count as zero.

    Raises:
        ValueError: if A is not a non-empty 2-D array.
    """
    A = np.asarray(A)
    if A.ndim != 2 or A.size == 0:
        raise ValueError(f"A must be a non-empty 2-D array, got shape {A.shape}")
    return A.shape[0] * np.finfo(np.float64).eps * float(np.max(np.abs(A)))


def _pivot_and_check(
    F: NDArray[np.float64],
    perm: NDArray[np.intp],
    k: int,
    pivoting: bool,
    tol: float,
) -> None:
    """Choose the pivot of step k (swapping whole rows of F) and check it."""
    if pivoting:
        m = k + int(np.argmax(np.abs(F[k:, k])))
        if abs(F[m, k]) <= tol:
            raise ValueError("matrix is singular to working precision")
        if m != k:
            # whole rows: the multipliers in columns < k move along
            F[[k, m]] = F[[m, k]]
            perm[[k, m]] = perm[[m, k]]
    elif F[k, k] == 0:
        raise ValueError(f"zero pivot in step {k + 1}; use partial pivoting")


def _complete_pivot(
    F: NDArray[np.float64],
    rows: NDArray[np.intp],
    cols: NDArray[np.intp],
    k: int,
    tol: float,
) -> None:
    """Move the largest |F_ij|, i, j >= k, to (k, k) by a row and a column swap."""
    n = F.shape[0]
    flat = int(np.argmax(np.abs(F[k:, k:])))
    i, j = k + flat // (n - k), k + flat % (n - k)
    if abs(F[i, j]) <= tol:
        raise ValueError("matrix is singular to working precision")
    if i != k:
        F[[k, i]] = F[[i, k]]
        rows[[k, i]] = rows[[i, k]]
    if j != k:
        # whole columns: R entries above row k move along with them
        F[:, [k, j]] = F[:, [j, k]]
        cols[[k, j]] = cols[[j, k]]


def _eliminate_step(F: NDArray[np.float64], k: int) -> None:
    """Step k on the packed array: multipliers into column k, rank-1 update."""
    F[k + 1 :, k] /= F[k, k]
    F[k + 1 :, k + 1 :] -= np.outer(F[k + 1 :, k], F[k, k + 1 :])


def _eliminate_step_loops(F: NDArray[np.float64], k: int) -> None:
    """The same step as _eliminate_step, spelled out entry by entry."""
    n = F.shape[0]
    for i in range(k + 1, n):
        F[i, k] = F[i, k] / F[k, k]
        for j in range(k + 1, n):
            F[i, j] = F[i, j] - F[i, k] * F[k, j]


def _lu_packed(
    A: NDArray[np.float64], pivoting: bool, tol: float, vectorized: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Gaussian elimination in place on A (already a copy).

    Returns the packed factors (multipliers below the diagonal, R on and
    above it) and the row permutation as an index vector.
    """
    n = A.shape[0]
    perm = np.arange(n)
    step = _eliminate_step if vectorized else _eliminate_step_loops
    for k in range(n):
        _pivot_and_check(A, perm, k, pivoting, tol)
        if k < n - 1:
            step(A, k)
    return A, perm


def unpack_lu(F: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Split a packed LU factor (L below the diagonal, R on and above it, as
    the factorisations store it in place) into (L, R), L with unit diagonal.

    Raises:
        ValueError: if F is complex or not a square 2-D array.
    """
    _reject_complex(F)
    F = np.asarray(F, dtype=np.float64)
    if F.ndim != 2 or F.shape[0] != F.shape[1]:
        raise ValueError(f"F must be square, got shape {F.shape}")
    n = F.shape[0]
    return np.tril(F, -1) + np.eye(n), np.triu(F)


def lu_nopivot(A: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """LU factorisation A = L R without pivoting.

    Eliminates column by column with the diagonal entry as pivot. This is
    the naive method: it only stops at an *exact* zero pivot, so a tiny
    pivot (e.g. 1e-17) runs through and silently produces huge multipliers
    and a wrong result. Use lu_partial_pivot for real work.

    Returns:
        (L, R) with L unit lower triangular and R upper triangular.

    Raises:
        ValueError: on shape errors or an exact zero pivot.

    Cost: (2/3) n^3 flops.
    """
    A, _ = check_square_system(A)
    F, _ = _lu_packed(A, pivoting=False, tol=0.0)
    return unpack_lu(F)


def lu_doolittle(A: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """LU factorisation A = L R without pivoting, computed row by row.

    Compare the entries of A = L R, a_ij = sum_k l_ik r_kj with l_ii = 1.
    Row i of A involves only rows 1..i of L and R, so the rows can be
    computed in order: first the multipliers of row i, then row i of R,
        l_ij = (a_ij - sum_{k<j} l_ik r_kj) / r_jj,    j < i,
        r_ij =  a_ij - sum_{k<i} l_ik r_kj,             j >= i.
    This is the compact (Doolittle) scheme. It does exactly the operations
    of column-wise elimination (lu_nopivot), only in another order:
    elimination subtracts l_ik r_kj from a_ij in step k, for all (i, j) at
    once, while this scheme finishes one row before it starts the next.
    The sums are subtracted term by term in the order k = 1, 2, ..., as
    elimination does, so both give the same factors bit for bit. Since the
    factors with unit diagonal L are unique, any order gives the same L, R
    in exact arithmetic.

    Returns:
        (L, R) with L unit lower triangular and R upper triangular.

    Raises:
        ValueError: on shape errors or an exact zero pivot r_ii (the message
            counts steps from 1).

    Cost: (2/3) n^3 flops, as lu_nopivot.
    """
    A, _ = check_square_system(A)
    n = A.shape[0]
    L = np.eye(n)
    R = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            s = A[i, j]
            for k in range(j):
                s = s - L[i, k] * R[k, j]
            L[i, j] = s / R[j, j]
        row = A[i, i:].copy()
        for k in range(i):
            row -= L[i, k] * R[k, i:]
        if row[0] == 0:
            raise ValueError(f"zero pivot in step {i + 1}; use partial pivoting")
        R[i, i:] = row
    return L, R


def lu_partial_pivot(
    A: ArrayLike, tol: float | None = None, vectorized: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """LU factorisation P A = L R with partial (row) pivoting.

    In step k the row with the largest |a_ik|, i >= k, becomes the pivot row,
    so every multiplier satisfies |l_ik| <= 1. Rows are swapped completely,
    including the multipliers already computed in columns < k.

    Args:
        A: square matrix (not modified).
        tol: a pivot with |pivot| <= tol counts as zero. Default
            n * eps * max|A|; pass 0.0 to stop only at an exact zero pivot.
        vectorized: True does each step as one rank-1 update (fast); False
            runs the same algorithm as a Python loop over the entries (same
            result, for the runtime comparison only).

    Returns:
        (P, L, R) with P a permutation matrix, L unit lower triangular and
        R upper triangular.

    Raises:
        ValueError: on shape errors, or if A is singular to working precision.

    Cost: (2/3) n^3 flops.
    """
    A, _ = check_square_system(A)
    tol = default_pivot_tol(A) if tol is None else tol
    F, perm = _lu_packed(A, pivoting=True, tol=tol, vectorized=vectorized)
    L, R = unpack_lu(F)
    return np.eye(A.shape[0])[perm], L, R


def lu_complete_pivot(
    A: ArrayLike, tol: float | None = None
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    """LU factorisation P A Q = L R with complete (row and column) pivoting.

    In step k the largest |a_ij| of the whole remaining block i, j >= k
    becomes the pivot and is moved to position (k, k) by one row and one
    column swap. Like partial pivoting this keeps |l_ik| <= 1, but it also
    bounds the growth of R much more tightly (Wilkinson's bound grows like
    n^(log n / 4) instead of 2^(n-1)). The price is a search over O(n^2)
    entries per step, O(n^3) comparisons in total, which is why partial
    pivoting is the default in practice.

    Args:
        A: square matrix (not modified).
        tol: a pivot with |pivot| <= tol counts as zero. Default
            n * eps * max|A|; pass 0.0 to stop only at an exact zero pivot.

    Returns:
        (P, Q, L, R) with P, Q permutation matrices, L unit lower triangular
        and R upper triangular. Every pivot r_kk is the largest entry in
        absolute value of its row of R. With tol = 0.0 a matrix of numerical
        rank r shows tiny pivots after r_rr (rank-revealing in practice);
        with the default tol it raises instead.

    Raises:
        ValueError: on shape errors, or if A is singular to working precision.

    Cost: (2/3) n^3 flops plus about n^3 / 3 comparisons for the pivot
    search.
    """
    F, _ = check_square_system(A)
    n = F.shape[0]
    tol = default_pivot_tol(F) if tol is None else tol
    rows = np.arange(n)
    cols = np.arange(n)
    for k in range(n):
        _complete_pivot(F, rows, cols, k, tol)
        if k < n - 1:
            _eliminate_step(F, k)
    L, R = unpack_lu(F)
    eye = np.eye(n)
    return eye[rows], eye[:, cols], L, R


def lu_solve(
    P: ArrayLike, L: ArrayLike, R: ArrayLike, b: ArrayLike
) -> NDArray[np.float64]:
    """Solve A x = b from a factorisation P A = L R.

    Solves L y = P b (forward), then R x = y (backward). The argument order
    matches lu_partial_pivot, so lu_solve(*lu_partial_pivot(A), b) works.

    Raises:
        ValueError: on shape errors, complex input or a zero diagonal entry
            of R.

    Cost: O(n^2) per right-hand side; b may have shape (n,) or (n, k).
    """
    P, b = check_square_system(P, b)
    y = forward_substitution(L, P @ b, unit_diagonal=True)
    return back_substitution(R, y)


def lu_complete_solve(
    P: ArrayLike, Q: ArrayLike, L: ArrayLike, R: ArrayLike, b: ArrayLike
) -> NDArray[np.float64]:
    """Solve A x = b from a factorisation P A Q = L R.

    With x = Q y the system becomes L R y = P b: forward and back
    substitution give y, the column permutation gives x. The argument order
    matches lu_complete_pivot, so lu_complete_solve(*lu_complete_pivot(A), b)
    works.

    Raises:
        ValueError: on shape errors or a zero diagonal entry of R.

    Cost: O(n^2) per right-hand side; b may have shape (n,) or (n, k).
    """
    Q, _ = check_square_system(Q)
    y = lu_solve(P, L, R, b)
    return Q @ y


def gauss_solve(
    A: ArrayLike, b: ArrayLike, pivoting: bool = True, tol: float | None = None
) -> NDArray[np.float64]:
    """Solve A x = b by Gaussian elimination (factorise, then lu_solve).

    Args:
        A: square matrix (not modified).
        b: right-hand side(s), shape (n,) or (n, k).
        pivoting: use partial pivoting (default) or the naive lu_nopivot.
        tol: singularity tolerance for lu_partial_pivot; ignored without
            pivoting.

    Raises:
        ValueError: on shape errors or complex input. With pivoting also if
            a pivot is <= tol (default n * eps * max|A|, so a matrix with a
            condition number near 1 / (n eps) or with badly scaled rows is
            refused); without pivoting only at an exact zero pivot.

    Cost: (2/3) n^3 + O(n^2) per right-hand side.
    """
    A, b = check_square_system(A, b)
    if pivoting:
        P, L, R = lu_partial_pivot(A, tol=tol)
    else:
        L, R = lu_nopivot(A)
        P = np.eye(A.shape[0])
    return lu_solve(P, L, R, b)


# --------------------------------------------------------------------------
# Elimination in short arithmetic
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundedGauss:
    """Gaussian elimination in a FloatSystem: every intermediate result.

    Attributes:
        x: the computed solution, x_1, ..., x_n in the original order.
        perm: the row order after pivoting (0-based original row indices).
        multipliers: the rounded multipliers as ((i, k), l_ik) pairs, column
            by column, with the 0-based indices of L in P A = L R (a row swap
            in a later step moves the multipliers along with their row).
        R: the rounded upper triangular matrix, row by row.
        y: the rounded right-hand side after elimination (R x = y).
    """

    x: tuple[Fraction, ...]
    perm: tuple[int, ...]
    multipliers: tuple[tuple[tuple[int, int], Fraction], ...]
    R: tuple[tuple[Fraction, ...], ...]
    y: tuple[Fraction, ...]


def _exact_real(v: object, name: str) -> Fraction:
    """v as an exact Fraction; ValueError naming the argument otherwise."""
    try:
        return Fraction(v)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must hold finite real numbers, got {v!r}") from None


def gauss_solve_rounded(
    A: ArrayLike, b: ArrayLike, system: FloatSystem, pivoting: bool = True
) -> RoundedGauss:
    """Solve A x = b by Gaussian elimination, rounding after every operation.

    The hand calculation with t significant digits: the entries of A and b
    are rounded into `system` first, then every product, difference and
    quotient is rounded at once (rd(a - rd(l * b)), never a fused or
    exact intermediate). Back substitution subtracts the terms r_ij x_j one
    by one in the order j = i+1, ..., n and divides last. Eliminated
    entries are set to 0 exactly. With pivoting the row of largest
    |a_ik| (the first one on ties) becomes the pivot row.

    Args:
        A: square matrix of exact numbers (ints, Fractions or floats; a
            float counts as its exact binary value).
        b: right-hand side, shape (n,).
        system: the arithmetic, e.g. FloatSystem(10, 3, -20, 20) for three
            significant decimal digits.
        pivoting: partial (column) pivoting or none.

    Returns:
        RoundedGauss with the solution and every intermediate result.

    Raises:
        ValueError: on shape errors, entries that are not finite real
            numbers (complex, NaN, infinite), or a pivot that is 0 after
            rounding (the message counts steps from 1).
        OverflowError: if an intermediate result exceeds the largest
            number of the system.

    Cost: (2/3) n^3 roundings in exact rational arithmetic, for small n.
    """
    A_arr = np.asarray(A, dtype=object)
    b_arr = np.asarray(b, dtype=object)
    if A_arr.ndim != 2 or A_arr.shape[0] != A_arr.shape[1] or A_arr.shape[0] == 0:
        raise ValueError(f"A must be a non-empty square matrix, got {A_arr.shape}")
    n = A_arr.shape[0]
    if b_arr.shape != (n,):
        raise ValueError(f"b must have shape ({n},), got {b_arr.shape}")
    rd = system.round
    M = [[rd(_exact_real(v, "A")) for v in row] for row in A_arr]
    y = [rd(_exact_real(v, "b")) for v in b_arr]
    perm = list(range(n))
    L: list[list[Fraction]] = [[] for _ in range(n)]  # row i: l_i1, l_i2, ...
    for k in range(n):
        if pivoting:
            m = max(range(k, n), key=lambda i: (abs(M[i][k]), -i))
            if m != k:
                M[k], M[m] = M[m], M[k]
                y[k], y[m] = y[m], y[k]
                L[k], L[m] = L[m], L[k]
                perm[k], perm[m] = perm[m], perm[k]
        if M[k][k] == 0:
            raise ValueError(f"zero pivot in step {k + 1} after rounding")
        for i in range(k + 1, n):
            l_ik = rd(M[i][k] / M[k][k])
            L[i].append(l_ik)
            M[i][k] = Fraction(0)
            for j in range(k + 1, n):
                M[i][j] = rd(M[i][j] - rd(l_ik * M[k][j]))
            y[i] = rd(y[i] - rd(l_ik * y[k]))
    x = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, n):
            s = rd(s - rd(M[i][j] * x[j]))
        x[i] = rd(s / M[i][i])
    return RoundedGauss(
        x=tuple(x),
        perm=tuple(perm),
        multipliers=tuple(((i, k), L[i][k]) for k in range(n) for i in range(k + 1, n)),
        R=tuple(tuple(row) for row in M),
        y=tuple(y),
    )


# --------------------------------------------------------------------------
# Diagnostics and test matrices
# --------------------------------------------------------------------------


def _pivot_strategy(pivoting: bool | str) -> str:
    """Normalise a pivoting argument: a string names the strategy; anything
    else is read as a truth value (True, 1 -> "partial"; False, 0 -> "none"),
    as before the strategies had names."""
    if not isinstance(pivoting, str):
        return "partial" if bool(pivoting) else "none"
    if pivoting in ("none", "partial", "complete"):
        return pivoting
    raise ValueError(
        f"pivoting must be 'none', 'partial' or 'complete', got {pivoting!r}"
    )


def growth_factor(A: ArrayLike, pivoting: bool | str = True) -> float:
    """Growth factor rho = max_k max_ij |a_ij^(k)| / max_ij |a_ij| of
    Gaussian elimination (Wilkinson's definition).

    A^(1) = A, and A^(k+1) is the working matrix after step k (eliminated
    entries count as 0); the maximum runs over all stages, not only over the
    final R = A^(n). Rounding errors are committed in every stage, so the
    backward error of LU is bounded by a modest multiple of rho * eps *
    max|A|, with or without pivoting. With partial pivoting rho is at most
    2^(n-1) (attained by a Wilkinson-type matrix) but almost always small;
    complete pivoting keeps it far smaller in the worst case; without
    pivoting a tiny pivot makes it arbitrarily large, even when the final R
    is small again (the intermediate entries cancel).

    Args:
        A: square, nonsingular matrix.
        pivoting: "none", "partial" or "complete" (the pivot choices of
            lu_nopivot, lu_partial_pivot or lu_complete_pivot, the latter two
            with tol=0.0). True (or 1) means "partial", False (or 0) "none".

    Raises:
        ValueError: on shape errors, an unknown pivoting strategy or a zero
            pivot.

    Cost: (2/3) n^3 flops plus about n^3 / 3 comparisons for the stage
    maxima (complete pivoting adds as many for the pivot search).
    """
    F, _ = check_square_system(A)
    strategy = _pivot_strategy(pivoting)
    n = F.shape[0]
    rows = np.arange(n)
    cols = np.arange(n)
    peak = float(np.max(np.abs(F)))
    scale = peak
    for k in range(n):
        if strategy == "complete":
            _complete_pivot(F, rows, cols, k, tol=0.0)
        else:
            _pivot_and_check(F, rows, k, strategy == "partial", tol=0.0)
        if k < n - 1:
            _eliminate_step(F, k)
            # rows 0..k are final rows of R and already counted in an earlier
            # stage; only the active block changes
            peak = max(peak, float(np.max(np.abs(F[k + 1 :, k + 1 :]))))
    return peak / scale


def elimination_stages(
    A: ArrayLike, pivoting: bool | str = True
) -> list[tuple[NDArray[np.float64], ...]]:
    """The working matrix after each elimination step, for visualisation.

    Entry k is (M_k, rows_k) for "none" and "partial": the matrix after k
    steps in the current row order, with the eliminated entries below the
    diagonal set to exactly 0 (multipliers are not shown), and the original
    row index of every row. For "complete" entry k is (M_k, rows_k, cols_k),
    where cols_k holds the original column index of every column and M_k is
    in the current row and column order. Entry 0 is the unpermuted A; the
    swaps of step k belong to step k. The last entry equals R of
    lu_nopivot, lu_partial_pivot or lu_complete_pivot, and rows / cols give
    their P and Q (P = eye[rows], Q = eye[:, cols]).

    Args:
        A: square matrix (not modified).
        pivoting: "none", "partial" or "complete". True (or 1) means "partial",
            False (or 0) means "none".

    Raises:
        ValueError: on shape errors, an unknown pivoting strategy or a zero
            pivot (exact zero without pivoting, an all-zero column or block
            with pivoting).

    Cost: (2/3) n^3 flops plus n copies of the matrix (O(n^3) memory
    traffic); complete pivoting adds about n^3 / 3 comparisons.
    """
    F, _ = check_square_system(A)
    strategy = _pivot_strategy(pivoting)
    n = F.shape[0]
    rows = np.arange(n)
    cols = np.arange(n)

    def snapshot(M: NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
        if strategy == "complete":
            return (M, rows.copy(), cols.copy())
        return (M, rows.copy())

    stages = [snapshot(F.copy())]
    below = np.tril(np.ones((n, n), dtype=bool), -1)
    for k in range(n - 1):
        if strategy == "complete":
            _complete_pivot(F, rows, cols, k, tol=0.0)
        else:
            _pivot_and_check(F, rows, k, strategy == "partial", tol=0.0)
        _eliminate_step(F, k)
        M = F.copy()
        M[below & (np.arange(n) <= k)] = 0.0
        stages.append(snapshot(M))
    # the last pivot is never used for elimination, but R must not be singular
    # (lu_nopivot and the pivoted factorisations raise here too)
    if strategy == "complete":
        _complete_pivot(F, rows, cols, n - 1, tol=0.0)
    else:
        _pivot_and_check(F, rows, n - 1, strategy == "partial", tol=0.0)
    return stages


def hilbert(n: int) -> NDArray[np.float64]:
    """Hilbert matrix H[i, j] = 1 / (i + j + 1) for 0-based i, j (1 / (i + j - 1)
    with indices from 1), the classic ill-conditioned test matrix:
    cond(H_n) grows like e^(3.5 n).

    Raises:
        ValueError: if n < 1.

    Cost: O(n^2).
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    i = np.arange(n)
    return 1.0 / (i[:, None] + i[None, :] + 1.0)


# --------------------------------------------------------------------------
# Structured systems
# --------------------------------------------------------------------------


def thomas(
    lower: ArrayLike, diag: ArrayLike, upper: ArrayLike, b: ArrayLike
) -> NDArray[np.float64]:
    """Solve a tridiagonal system with the Thomas algorithm.

    Gaussian elimination restricted to the three diagonals: one sweep down
    eliminates the sub-diagonal, one sweep up is the back substitution. No
    pivoting, which is stable for strictly diagonally dominant matrices such
    as the natural spline system of chapter 2.

    Args:
        lower: sub-diagonal, length n - 1 (lower[i] = A[i + 1, i]).
        diag: main diagonal, length n.
        upper: super-diagonal, length n - 1 (upper[i] = A[i, i + 1]).
        b: right-hand side, length n.

    Raises:
        ValueError: on length mismatch, complex input or a zero pivot.

    Cost: O(n) (8n flops) instead of (2/3) n^3 for dense elimination.
    """
    _reject_complex(lower, diag, upper, b)
    lo = np.asarray(lower, dtype=np.float64)
    d = np.array(diag, dtype=np.float64)
    up = np.asarray(upper, dtype=np.float64)
    x = np.array(b, dtype=np.float64)
    n = len(d)
    if n == 0 or d.ndim != 1 or lo.shape != (n - 1,) or up.shape != (n - 1,):
        raise ValueError("need diag of length n >= 1 and lower, upper of length n - 1")
    if x.shape != (n,):
        raise ValueError(f"b must have shape ({n},), got {x.shape}")
    for i in range(1, n):
        if d[i - 1] == 0:
            raise ValueError(f"zero pivot in step {i}")
        m = lo[i - 1] / d[i - 1]
        d[i] -= m * up[i - 1]
        x[i] -= m * x[i - 1]
    if d[-1] == 0:
        raise ValueError(f"zero pivot in step {n}")
    x[-1] /= d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (x[i] - up[i] * x[i + 1]) / d[i]
    return x


def bandwidth(A: ArrayLike) -> tuple[int, int]:
    """Lower and upper bandwidth (p, q) of a square matrix.

    p is the largest i - j with a_ij != 0 (0 for an upper triangular
    matrix), q the largest j - i. A diagonal matrix has (0, 0), a
    tridiagonal one (1, 1); the band holds the 1 + p + q diagonals around
    the main diagonal.

    Raises:
        ValueError: if A is not a non-empty square matrix.

    Cost: O(n^2).
    """
    A, _ = check_square_system(A)
    i, j = np.nonzero(A)
    if i.size == 0:
        return 0, 0
    return int(max(np.max(i - j), 0)), int(max(np.max(j - i), 0))


def _check_band(
    A: NDArray[np.float64], p: int | None, q: int | None
) -> tuple[int, int]:
    """Default (p, q) to the bandwidth of A; reject entries outside the band."""
    p0, q0 = bandwidth(A)
    p = p0 if p is None else int(p)
    q = q0 if q is None else int(q)
    if p < 0 or q < 0:
        raise ValueError(f"bandwidths p, q must be >= 0, got p = {p}, q = {q}")
    if p0 > p or q0 > q:
        raise ValueError(
            f"A has bandwidth (p, q) = ({p0}, {q0}), wider than the given ({p}, {q})"
        )
    return p, q


def band_lu(
    A: ArrayLike, p: int | None = None, q: int | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """LU factorisation A = L R of a band matrix, without pivoting.

    Elimination never leaves the band: in step k only the rows k+1 ... k+p
    have an entry below the pivot, and row k reaches only up to column
    k+q. So L keeps the lower bandwidth p and R the upper bandwidth q (no
    fill-in outside the band), and the work per step is p (q + 1)
    multiply-subtracts instead of (n - k)^2. Row swaps would widen the
    band of R to p + q; this routine does not pivot, which is safe for
    strictly diagonally dominant or symmetric positive definite matrices.
    The Thomas algorithm is the case p = q = 1.

    Args:
        A: square band matrix (stored densely here, not modified).
        p, q: lower and upper bandwidth; default: bandwidth(A).

    Returns:
        (L, R), L unit lower triangular with bandwidth p, R upper
        triangular with bandwidth q.

    Raises:
        ValueError: on shape errors, negative p or q, entries of A outside
            the band, or an exact zero pivot.

    Cost: about 2 n p q flops (n p divisions); O(n) for fixed p, q,
    instead of (2/3) n^3. The band check scans the dense storage once,
    O(n^2) comparisons (a banded storage scheme would avoid it).
    """
    F, _ = check_square_system(A)
    p, q = _check_band(F, p, q)
    _band_lu_inplace(F, p, q)
    return unpack_lu(F)


def _band_lu_inplace(F: NDArray[np.float64], p: int, q: int) -> None:
    """Overwrite the validated band matrix F with its packed factors L \\ R."""
    n = F.shape[0]
    for k in range(n):
        if F[k, k] == 0:
            raise ValueError(f"zero pivot in step {k + 1}; band_lu does not pivot")
        lo, hi = min(n, k + p + 1), min(n, k + q + 1)
        if lo > k + 1:
            F[k + 1 : lo, k] /= F[k, k]
            F[k + 1 : lo, k + 1 : hi] -= np.outer(F[k + 1 : lo, k], F[k, k + 1 : hi])


def band_solve(
    A: ArrayLike, b: ArrayLike, p: int | None = None, q: int | None = None
) -> NDArray[np.float64]:
    """Solve A x = b for a band matrix with band_lu and banded substitutions.

    Forward substitution reads only the p entries of L left of the diagonal,
    back substitution the q entries of R right of it.

    Args:
        A: square band matrix (not modified).
        b: right-hand side(s), shape (n,) or (n, k).
        p, q: lower and upper bandwidth; default: bandwidth(A).

    Raises:
        ValueError: as band_lu, or if b does not match A.

    Cost: about 2 n p q flops for the factorisation plus 2 n (p + q + 1)
    per right-hand side, and one O(n^2) band check.
    """
    F, x = check_square_system(A, b)
    p, q = _check_band(F, p, q)
    _band_lu_inplace(F, p, q)  # L below the diagonal (unit diagonal), R on and above
    n = F.shape[0]
    for i in range(n):
        j0 = max(0, i - p)
        x[i] = x[i] - F[i, j0:i] @ x[j0:i]
    for i in range(n - 1, -1, -1):
        j1 = min(n, i + q + 1)
        x[i] = (x[i] - F[i, i + 1 : j1] @ x[i + 1 : j1]) / F[i, i]
    return x


def _is_symmetric(A: NDArray[np.float64]) -> bool:
    """A == A^T up to rtol = 1e-12 and atol = 1e-12 * max|A|.

    Relative, as eigen._check_symmetric: the scale of A does not matter, so
    a nonsymmetric matrix scaled by 1e-12 is still rejected.
    """
    scale = float(np.max(np.abs(A))) if A.size else 0.0
    return bool(np.allclose(A, A.T, rtol=1e-12, atol=1e-12 * scale))


def cholesky(A: ArrayLike) -> NDArray[np.float64]:
    """Cholesky factorisation A = G G^T of a symmetric positive definite A.

    Column by column: g_jj = sqrt(a_jj - sum_k g_jk^2), then the entries
    below it. Half the work of LU and no pivoting needed; it fails exactly
    when A is not positive definite (a radicand <= 0).

    Returns:
        G, lower triangular with positive diagonal.

    Raises:
        ValueError: on shape errors, or if A is not symmetric or not
            positive definite.

    Cost: (1/3) n^3 flops.
    """
    A, _ = check_square_system(A)
    if not _is_symmetric(A):
        raise ValueError("matrix is not symmetric positive definite (not symmetric)")
    n = A.shape[0]
    G = np.zeros_like(A)
    for j in range(n):
        radicand = A[j, j] - G[j, :j] @ G[j, :j]
        if radicand <= 0:
            raise ValueError("matrix is not symmetric positive definite")
        G[j, j] = np.sqrt(radicand)
        G[j + 1 :, j] = (A[j + 1 :, j] - G[j + 1 :, :j] @ G[j, :j]) / G[j, j]
    return G


def ldlt(
    A: ArrayLike, tol: float | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Factorisation A = L D L^T of a symmetric matrix, without pivoting.

    Column by column, as in Cholesky but without square roots:
        d_j    = a_jj - sum_{k<j} l_jk^2 d_k,
        l_ij   = (a_ij - sum_{k<j} l_ik l_jk d_k) / d_j,   i > j.
    The d_j may be negative, so unlike Cholesky this also works for
    symmetric *indefinite* matrices, as long as every leading principal
    minor is nonzero (d_j = det A_j / det A_{j-1}). For SPD matrices all
    d_j > 0 and L diag(sqrt(d)) is the Cholesky factor. Without pivoting
    small d_j can cause growth; robust indefinite solvers use symmetric
    pivoting with 2 x 2 blocks (Bunch-Kaufman), not done here.

    Args:
        A: symmetric square matrix (not modified).
        tol: a pivot with |d_j| <= tol counts as zero. Default
            n * eps * max|A|; pass 0.0 to stop only at an exact zero.

    Returns:
        (L, d) with L unit lower triangular and d the diagonal of D.

    Raises:
        ValueError: on shape errors, if A is not symmetric, or if a pivot
            d_j is zero to working precision (a leading minor vanishes).

    Cost: (1/3) n^3 flops, no square roots.
    """
    A, _ = check_square_system(A)
    if not _is_symmetric(A):
        raise ValueError("matrix must be symmetric")
    n = A.shape[0]
    tol = default_pivot_tol(A) if tol is None else tol
    L = np.eye(n)
    d = np.empty(n)
    for j in range(n):
        Ld = L[j, :j] * d[:j]  # l_jk d_k
        d[j] = A[j, j] - L[j, :j] @ Ld
        if abs(d[j]) <= tol:
            raise ValueError(
                f"zero pivot d_{j + 1}: leading principal minor {j + 1} vanishes"
            )
        L[j + 1 :, j] = (A[j + 1 :, j] - L[j + 1 :, :j] @ Ld) / d[j]
    return L, d


def ldlt_solve(L: ArrayLike, d: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Solve A x = b from A = L D L^T.

    Three steps: L z = b (forward, unit diagonal), y = z / d, L^T x = y
    (backward). The argument order matches ldlt, so ldlt_solve(*ldlt(A), b)
    works.

    Raises:
        ValueError: on shape errors, complex input, if d does not have shape
            (n,), or if d has a zero entry.

    Cost: 2 n^2 flops per right-hand side; b may have shape (n,) or (n, k).
    """
    _reject_complex(d)
    L, b = check_square_system(L, b)
    n = L.shape[0]
    d = np.array(d, dtype=np.float64)
    if d.shape != (n,):
        raise ValueError(f"d must have shape ({n},), got {d.shape}")
    if np.any(d == 0):
        raise ValueError("d has a zero entry (D singular)")
    z = forward_substitution(L, b, unit_diagonal=True)
    y = z / d if z.ndim == 1 else z / d[:, None]
    Lt = np.tril(L, -1).T + np.eye(n)  # unit diagonal, whatever L stores there
    return back_substitution(Lt, y)
