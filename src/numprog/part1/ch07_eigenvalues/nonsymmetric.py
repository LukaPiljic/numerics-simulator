"""Chapter 7b: nonsymmetric eigenproblems, Arnoldi and the pseudoinverse.

A real nonsymmetric matrix may have complex eigenvalues, always in
conjugate pairs, and it need not have an orthogonal basis of eigenvectors.
What always exists is the real Schur form A = Z T Z^T: Z orthogonal and T
upper triangular except for 2 x 2 blocks on the diagonal, one block per
complex pair. The QR algorithm computes it in two phases. A Householder
reduction to Hessenberg form (zeros below the subdiagonal) costs O(n^3)
once and makes every QR step O(n^2). Francis's implicit double shift then
uses both eigenvalues of the trailing 2 x 2 block as shifts, complex or
not, in real arithmetic, and the subdiagonal entries decay quadratically.

The Arnoldi process is the Krylov version of the same reduction: after k
matvecs, A Q_k = Q_k+1 H_k with H_k a (k+1) x k Hessenberg matrix. The
eigenvalues of its square part (Ritz values) approximate the eigenvalues
at the edge of the spectrum first. GMRES (chapter 6) uses the same process
to minimise the residual.

Contents:
    Hessenberg form     hessenberg (Householder, A = Q H Q^T)
    QR algorithm        SchurResult, qr_iteration_general (Francis double
                        shift or none, deflation, 2 x 2 blocks)
    Krylov              arnoldi_step (one step, shared with
                        iterative.gmres), ArnoldiResult, arnoldi (Ritz values
                        after every step)
    pseudoinverse       pinv (any m x n matrix, from eigen.svd_via_eig)

Conventions:
    - Matrices are real; eigenvalues are returned as complex128 arrays
      (imaginary part exactly 0 for the real ones), complex pairs next to
      each other with the positive imaginary part first.
    - A matrix entry is negligible, and set to an exact 0, when it is at
      most tol times the sum of the moduli of its two diagonal neighbours.
    - Arnoldi vectors are stored as rows of Q, as in iterative.gmres and
      eigen.lanczos; operators are ndarrays or functions v -> A v with n.
    - Inputs are copied, never modified.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch07_eigenvalues.eigen import (
    EPS,
    _reject_complex,
    _start_vector,
    givens_rotation,
    svd_via_eig,
)

Matvec = Callable[[NDArray[np.float64]], NDArray[np.float64]]
SHIFTS = ("francis", "none")


def _check_square(A: ArrayLike) -> NDArray[np.float64]:
    """Return a float64 copy of A, or raise unless A is real, square and finite."""
    raw = np.asarray(A)
    if np.iscomplexobj(raw):
        raise ValueError("A must be real (complex input is not supported)")
    M = np.array(raw, dtype=np.float64)  # np.array copies
    if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] == 0:
        raise ValueError(f"A must be a non-empty square matrix, got shape {M.shape}")
    if not np.all(np.isfinite(M)):
        raise ValueError("A must have finite entries")
    return M


# --------------------------------------------------------------------------
# Hessenberg reduction
# --------------------------------------------------------------------------


def hessenberg(A: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reduce a square matrix to upper Hessenberg form, A = Q H Q^T.

    The nonsymmetric version of eigen.householder_tridiagonal: step k
    reflects the part of column k below the subdiagonal onto a multiple of
    e_1 with H_k = I - 2 v v^T, applied from both sides. The right
    multiplication only mixes columns k+1 .. n-1, so the zeros created in
    column k survive. A symmetric A gives a tridiagonal H. The reflectors
    are built from the column scaled by a power of two (_reflector), so
    entries near 1e-170 or 1e170 are handled as well as entries near 1.

    Returns:
        (H, Q) with H upper Hessenberg (exact zeros below the subdiagonal)
        and Q = H_1 ... H_{n-2} orthogonal.

    Raises:
        ValueError: unless A is a real, non-empty, finite square matrix.

    Cost: (10/3) n^3 for H, plus 2 n^3 for Q (forward accumulation).
    """
    H = _check_square(A)
    n = H.shape[0]
    Q = np.eye(n)
    for k in range(n - 2):
        v = _reflector(H[k + 1 :, k])
        if not np.any(v):
            continue  # column already in Hessenberg form
        H[k + 1 :, k:] -= 2.0 * np.outer(v, v @ H[k + 1 :, k:])
        H[:, k + 1 :] -= 2.0 * np.outer(H[:, k + 1 :] @ v, v)
        Q[:, k + 1 :] -= 2.0 * np.outer(Q[:, k + 1 :] @ v, v)
        H[k + 2 :, k] = 0.0  # zero up to rounding
    return H, Q


# --------------------------------------------------------------------------
# QR algorithm for the real Schur form
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SchurResult:
    """Result of qr_iteration_general: the real Schur form A = Z T Z^T.

    Attributes:
        eigenvalues: all eigenvalues (complex128) in the order of the
            diagonal blocks of T, top to bottom.
        T: quasi upper triangular: 1 x 1 blocks for real eigenvalues,
            2 x 2 blocks for complex pairs, exact zeros elsewhere below
            the diagonal.
        Z: orthogonal Schur vectors as columns.
        iterations: number of QR steps.
        converged: True if T reached real Schur form within maxiter.
        subdiagonals: |diag(H, -1)| of the Hessenberg iterate before the
            first and after every QR step, shape (iterations + 1, n - 1).
    """

    eigenvalues: NDArray[np.complex128]
    T: NDArray[np.float64]
    Z: NDArray[np.float64]
    iterations: int
    converged: bool
    subdiagonals: NDArray[np.float64]


def _reflector(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Unit v with (I - 2 v v^T) x = -+||x|| e_1, or 0 if x is already so.

    v points along x + sign(x_0) ||x|| e_1 (no cancellation). It is computed
    from x / 2^e, 2^e the power of two just above max|x_i|: the scaling is
    exact, and the squares in ||.|| can neither underflow nor overflow.
    """
    v = np.array(x, dtype=np.float64)  # a copy
    if not np.any(v[1:]):
        return np.zeros_like(v)
    v = np.ldexp(v, -int(np.frexp(np.max(np.abs(v)))[1]))
    norm_v = float(np.linalg.norm(v))
    v[0] += norm_v if v[0] >= 0 else -norm_v
    return v / np.linalg.norm(v)


def _reflect(
    H: NDArray[np.float64],
    Z: NDArray[np.float64],
    v: NDArray[np.float64],
    k: int,
    hi: int,
) -> None:
    """H <- P H P, Z <- Z P with P = I - 2 v v^T acting on rows/columns k.."""
    m = len(v)
    rows = slice(k, k + m)
    lo_col = max(k - 1, 0)  # H is Hessenberg plus a bulge: nothing further left
    H[rows, lo_col:] -= 2.0 * np.outer(v, v @ H[rows, lo_col:])
    top = min(k + m + 1, hi)  # rows below the bulge are zero in these columns
    H[:top, rows] -= 2.0 * np.outer(H[:top, rows] @ v, v)
    Z[:, rows] -= 2.0 * np.outer(Z[:, rows] @ v, v)


def _francis_step(
    H: NDArray[np.float64],
    Z: NDArray[np.float64],
    lo: int,
    hi: int,
    s: float,
    t: float,
) -> None:
    """One implicit double-shift QR step on the block H[lo:hi, lo:hi], hi - lo >= 3.

    The shifts are the roots of z^2 - s z + t. Only the first column of
    (H - mu1 I)(H - mu2 I), three numbers, is formed; the reflector built
    from it creates a bulge below the subdiagonal, and further reflectors
    chase the bulge down and out of the block (implicit Q theorem). The
    whole matrix is updated, so T is the Schur form of A, not of a block.
    """
    x = H[lo, lo] ** 2 + H[lo, lo + 1] * H[lo + 1, lo] - s * H[lo, lo] + t
    y = H[lo + 1, lo] * (H[lo, lo] + H[lo + 1, lo + 1] - s)
    z = H[lo + 1, lo] * H[lo + 2, lo + 1]
    for k in range(lo, hi - 2):
        v = _reflector(np.array([x, y, z]))
        if np.any(v):
            _reflect(H, Z, v, k, hi)
        if k > lo:
            H[k + 1 : k + 3, k - 1] = 0.0  # the old bulge, chased away
        x, y = H[k + 1, k], H[k + 2, k]
        z = H[k + 3, k] if k < hi - 3 else 0.0
    v = _reflector(np.array([x, y]))
    if np.any(v):
        _reflect(H, Z, v, hi - 2, hi)
    if hi - 3 >= lo:
        H[hi - 1, hi - 3] = 0.0


def _plain_qr_step(
    H: NDArray[np.float64], Z: NDArray[np.float64], lo: int, hi: int
) -> None:
    """One unshifted QR step B = Q R -> R Q on the Hessenberg block, Givens.

    The block needs one rotation per column; the rotations are applied to
    the rows of the whole matrix first (Q^T H), then to its columns (H Q).
    """
    n = H.shape[0]
    rotations = []
    for k in range(lo, hi - 1):
        c, s = givens_rotation(H[k, k], H[k + 1, k])
        upper, lower = H[k, k:n].copy(), H[k + 1, k:n].copy()
        H[k, k:n] = c * upper + s * lower
        H[k + 1, k:n] = -s * upper + c * lower
        H[k + 1, k] = 0.0
        rotations.append((k, c, s))
    for k, c, s in rotations:
        for M, top in ((H, min(k + 2, hi)), (Z, Z.shape[0])):
            left, right = M[:top, k].copy(), M[:top, k + 1].copy()
            M[:top, k] = c * left + s * right
            M[:top, k + 1] = -s * left + c * right


def _block_eigenvalues(
    a: float, b: float, c: float, d: float
) -> tuple[complex, complex]:
    """Eigenvalues of [[a, b], [c, d]]; for real ones the root farther from d
    first (the other from the product, without cancellation)."""
    p = (a - d) / 2
    disc = p * p + b * c
    if disc >= 0:
        root = p + (np.sqrt(disc) if p >= 0 else -np.sqrt(disc))  # no cancellation
        lam1 = d + root
        lam2 = d - b * c / root if root != 0 else d
        return complex(lam1), complex(lam2)
    re, im = (a + d) / 2, float(np.sqrt(-disc))
    return complex(re, im), complex(re, -im)


def _split_real_block(H: NDArray[np.float64], Z: NDArray[np.float64], k: int) -> None:
    """Rotate the decoupled 2 x 2 block at (k, k) to upper triangular if its
    eigenvalues are real (a real Schur form keeps 2 x 2 blocks only for
    complex pairs)."""
    a, b, c, d = H[k, k], H[k, k + 1], H[k + 1, k], H[k + 1, k + 1]
    if c == 0:
        return
    lam, _ = _block_eigenvalues(a, b, c, d)
    if lam.imag != 0:
        return
    # (lam - d, c) is an eigenvector: rotate it onto e_1
    cs, sn = givens_rotation(lam.real - d, c)
    upper, lower = H[k, k:].copy(), H[k + 1, k:].copy()
    H[k, k:] = cs * upper + sn * lower
    H[k + 1, k:] = -sn * upper + cs * lower
    for M, top in ((H, k + 2), (Z, Z.shape[0])):
        left, right = M[:top, k].copy(), M[:top, k + 1].copy()
        M[:top, k] = cs * left + sn * right
        M[:top, k + 1] = -sn * left + cs * right
    H[k + 1, k] = 0.0


def _schur_eigenvalues(T: NDArray[np.float64]) -> NDArray[np.complex128]:
    n = T.shape[0]
    out: list[complex] = []
    i = 0
    while i < n:
        if i + 1 < n and T[i + 1, i] != 0:
            out.extend(
                _block_eigenvalues(T[i, i], T[i, i + 1], T[i + 1, i], T[i + 1, i + 1])
            )
            i += 2
        else:
            out.append(complex(T[i, i]))
            i += 1
    return np.array(out, dtype=np.complex128)


def qr_iteration_general(
    A: ArrayLike,
    shift: str = "francis",
    tol: float | None = None,
    maxiter: int = 10_000,
) -> SchurResult:
    """Real Schur form and all eigenvalues of a real square matrix.

    Phase 1 reduces A to Hessenberg form (hessenberg). Phase 2 runs QR
    steps on the active block H[lo:hi, lo:hi], the bottom block not yet
    split off. A subdiagonal entry is negligible when |h_{l,l-1}| <= tol
    (|h_{l-1,l-1}| + |h_{l,l}|); it is set to zero, which decouples the
    matrix. A 1 x 1 block at the bottom is a real eigenvalue, a 2 x 2 block
    a complex pair or two real ones (then rotated to triangular form).

    shift="francis" uses the eigenvalues of the trailing 2 x 2 block of the
    active block as a pair of shifts, applied implicitly in real arithmetic
    (_francis_step), so complex pairs converge too, quadratically in
    general. Every 10th step without deflation uses an exceptional shift,
    which breaks cycles (e.g. for permutation matrices). shift="none" runs the
    plain QR algorithm: the subdiagonal entry h_{i+1,i} decays like
    |lambda_{i+1} / lambda_i|^k, slowly for close moduli, not at all for
    distinct eigenvalues of equal modulus inside an active block larger
    than 2 x 2 (it returns converged=False after maxiter steps instead of
    raising; blocks of size <= 2 are always solved directly).

    Args:
        A: real square matrix (not modified).
        shift: "francis" (default) or "none".
        tol: relative deflation tolerance, default eps.
        maxiter: maximal number of QR steps over all blocks.

    Returns:
        SchurResult with A = Z T Z^T and the subdiagonal history.

    Raises:
        ValueError: unless A is a real, non-empty, finite square matrix, or for an
            unknown shift or tol < 0 or maxiter < 0.

    Cost: (10/3) n^3 for the Hessenberg form (plus 2 n^3 for Z), then
    O(n^2) per QR step (O(n) per step on the active block alone, but the
    whole T and Z are updated); with Francis shifts about 2-3 steps per
    eigenvalue, O(n^3) in total.

    The iteration runs on A / 2^e with max|A_ij| / 2^e in [1/2, 1), an exact
    scaling, so matrices with entries near 1e-200 or 1e200 converge like
    their scaled versions.
    """
    if shift not in SHIFTS:
        raise ValueError(f"shift must be 'francis' or 'none', got {shift!r}")
    tol = EPS if tol is None else float(tol)
    if tol < 0 or maxiter < 0:
        raise ValueError(f"tol and maxiter must be >= 0, got {tol}, {maxiter}")
    M = _check_square(A)
    # scale by an exact power of two to max|entry| in [1/2, 1): the shift
    # polynomial in _francis_step squares entries, which would overflow
    # near 1e155 and underflow near 1e-155; T and the eigenvalues are
    # scaled back at the end (for eigenvalues: exactly)
    a_max = float(np.max(np.abs(M)))
    e = int(np.frexp(a_max)[1]) if a_max > 0 else 0
    H, Z = hessenberg(np.ldexp(M, -e))
    n = H.shape[0]
    norm_a = float(np.linalg.norm(H))
    history = [np.abs(np.diag(H, -1))]
    iterations = 0
    stalled = 0
    hi = n
    converged = True
    while hi > 0:
        lo = hi - 1  # find the bottom unreduced block H[lo:hi, lo:hi]
        while lo > 0:
            scale = abs(H[lo - 1, lo - 1]) + abs(H[lo, lo])
            if scale == 0:
                scale = norm_a
            if abs(H[lo, lo - 1]) <= tol * scale:
                H[lo, lo - 1] = 0.0
                break
            lo -= 1
        size = hi - lo
        if size <= 2:
            if size == 2:
                _split_real_block(H, Z, lo)
            hi = lo
            stalled = 0
            continue
        if iterations >= maxiter:
            converged = False
            break
        if shift == "none":
            _plain_qr_step(H, Z, lo, hi)
        else:
            stalled += 1
            if stalled % 10 == 0:  # exceptional shift (EISPACK's choice)
                w = abs(H[hi - 1, hi - 2]) + abs(H[hi - 2, hi - 3])
                s, t = 1.5 * w, w * w
            else:
                a, b = H[hi - 2, hi - 2], H[hi - 2, hi - 1]
                c, d = H[hi - 1, hi - 2], H[hi - 1, hi - 1]
                s, t = a + d, a * d - b * c
            _francis_step(H, Z, lo, hi, s, t)
        iterations += 1
        history.append(np.abs(np.diag(H, -1)))
    T = np.triu(H, -1)
    lam = _schur_eigenvalues(T)  # from the scaled T: 2 x 2 blocks multiply entries
    return SchurResult(
        eigenvalues=np.ldexp(lam.real, e) + 1j * np.ldexp(lam.imag, e),
        T=np.ldexp(T, e),
        Z=Z,
        iterations=iterations,
        converged=converged,
        subdiagonals=np.ldexp(np.array(history), e).reshape(
            len(history), max(n - 1, 0)
        ),
    )


# --------------------------------------------------------------------------
# Arnoldi process
# --------------------------------------------------------------------------


def arnoldi_step(
    matvec: Matvec, Q: NDArray[np.float64], H: NDArray[np.float64], k: int
) -> float:
    """Extend an Arnoldi basis by one vector, in place.

    Q[0 .. k] are orthonormal rows. w = A q_k is orthogonalised against them
    by modified Gram-Schmidt, which fills column k of H:
        h_ik = q_i^T w (i <= k),  h_{k+1,k} = ||w||,  q_{k+1} = w / h_{k+1,k}.
    q_{k+1} is stored in Q[k + 1] if Q has that row and h_{k+1,k} > 0.
    A tiny h_{k+1,k} means the Krylov space is (nearly) invariant; the
    caller decides relative to what.

    Args:
        matvec: v -> A v.
        Q: (rows >= k + 1, n), modified in place.
        H: (rows >= k + 2, cols >= k + 1), column k is overwritten.
        k: index of the newest basis vector.

    Returns:
        h_{k+1,k}.

    Raises:
        nothing itself: it validates nothing (a solver's inner loop); the
        caller owns the shapes of Q and H and the matvec.

    Cost: one matvec + 4 n (k + 1) flops.
    """
    w = np.asarray(matvec(Q[k]), dtype=np.float64)
    for i in range(k + 1):  # modified Gram-Schmidt
        H[i, k] = Q[i] @ w
        w = w - H[i, k] * Q[i]
    h_next = float(np.linalg.norm(w))
    H[k + 1, k] = h_next
    if k + 1 < Q.shape[0] and h_next > 0:
        Q[k + 1] = w / h_next
    return h_next


@dataclass(frozen=True, eq=False)
class ArnoldiResult:
    """Result of k Arnoldi steps: A Q_k^T = Q_{k+1}^T H (vectors as rows).

    Attributes:
        Q: orthonormal Arnoldi vectors as rows, shape (k + 1, n), or (k, n)
            if the Krylov space became invariant after k steps.
        H: Hessenberg matrix, shape (k + 1, k).
        ritz_values: for each step j = 1 .. k the eigenvalues of H[:j, :j]
            (complex128), sorted by decreasing real part.
    """

    Q: NDArray[np.float64]
    H: NDArray[np.float64]
    ritz_values: tuple[NDArray[np.complex128], ...]

    @property
    def steps(self) -> int:
        return self.H.shape[1]


def arnoldi(
    A: ArrayLike | Matvec,
    k: int,
    v0: ArrayLike | None = None,
    n: int | None = None,
) -> ArnoldiResult:
    """k steps of the Arnoldi process, with the Ritz values after every step.

    Builds an orthonormal basis q_0 .. q_k of the Krylov space
    span{v0, A v0, ..., A^k v0} (arnoldi_step) and the Hessenberg matrix
    H = Q^T A Q restricted to it. For symmetric A, H is tridiagonal and the
    process is Lanczos (eigen.lanczos) without its short recurrence. The
    Ritz values, eigenvalues of H[:j, :j] (qr_iteration_general), converge
    first to the eigenvalues at the edge of the spectrum, well separated
    from the rest; interior ones need far more steps.

    Args:
        A: square ndarray, or a function v -> A v (then n is required,
            unless the object has an attribute n, as iterative.Poisson2D).
        k: number of steps, 1 <= k; stops early if the Krylov space becomes
            invariant (h_{j+1,j} <= 1e-14 times the largest entry of H so
            far, then the Ritz values are exact eigenvalues).
        v0: start vector, default a seeded random vector.
        n: dimension, for a plain function A.

    Raises:
        ValueError: for a non-square A, a missing n, k < 1 or a bad v0.

    Cost: k matvecs + O(n k^2) for the orthogonalisation + O(k^4) for the
    Ritz values of all k steps (O(j^3) at step j).
    """
    if callable(A) and not isinstance(A, np.ndarray):
        matvec = A
        n = getattr(A, "n", n)
        if n is None or n < 1:
            raise ValueError("pass n for a matrix-free operator")
    else:
        M = _check_square(A)
        n = M.shape[0]

        def matvec(v: NDArray[np.float64]) -> NDArray[np.float64]:
            return M @ v

    if k < 1:
        raise ValueError(f"need k >= 1, got {k}")
    Q = np.zeros((k + 1, n))
    H = np.zeros((k + 1, k))
    Q[0] = _start_vector(n, v0, "v0")
    ritz: list[NDArray[np.complex128]] = []
    scale = 0.0
    for j in range(k):
        h_next = arnoldi_step(matvec, Q, H, j)
        lam = qr_iteration_general(H[: j + 1, : j + 1]).eigenvalues
        ritz.append(lam[np.lexsort((-lam.imag, -lam.real))])
        scale = max(scale, float(np.max(np.abs(H[: j + 2, j]))))
        if h_next <= 1e-14 * scale or j + 1 == n:  # invariant: H is exact
            return ArnoldiResult(
                Q[: j + 1].copy(), H[: j + 2, : j + 1].copy(), tuple(ritz)
            )
    return ArnoldiResult(Q, H, tuple(ritz))


# --------------------------------------------------------------------------
# Pseudoinverse
# --------------------------------------------------------------------------


def pinv(A: ArrayLike, rtol: float | None = None) -> NDArray[np.float64]:
    """Moore-Penrose pseudoinverse A^+ = V diag(1 / s_i) U^T from svd_via_eig.

    Singular values s_i <= rtol * s_max count as zero and are not inverted.
    A^+ b is the least squares solution of minimal norm; for full column
    rank A^+ = (A^T A)^{-1} A^T. The default rtol = max(m, n) sqrt(eps)
    (about 1e-7 for small matrices), not the eps-level cutoff of library
    routines: svd_via_eig computes s^2 as eigenvalues of A^T A, so a zero
    singular value comes out near sqrt(eps) s_max and must still count as
    zero.

    Raises:
        ValueError: unless A is a real, finite, non-empty 2-D array, or for
            rtol < 0.

    Cost: one svd_via_eig (O(m n min(m, n)) + O(min(m, n)^3)) and
    O(m n r) for the product, r the numerical rank.
    """
    _reject_complex(A, "A")
    A = np.array(A, dtype=np.float64)
    if A.ndim != 2 or A.size == 0:
        raise ValueError(f"need a non-empty 2-D array, got shape {A.shape}")
    rtol = max(A.shape) * float(np.sqrt(EPS)) if rtol is None else rtol
    if rtol < 0:
        raise ValueError(f"rtol must be >= 0, got {rtol}")
    res = svd_via_eig(A)
    keep = res.s > rtol * res.s[0]
    return (res.Vt[keep].T / res.s[keep]) @ res.U[:, keep].T
