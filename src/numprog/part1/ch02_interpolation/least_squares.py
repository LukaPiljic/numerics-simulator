"""Chapter 2b: linear least squares.

For a tall matrix A (m >= n) the system A x = b has, in general, no
solution. Least squares picks the x that minimises ||A x - b||_2. Then A x is
the orthogonal projection of b onto range(A), so the residual b - A x is
orthogonal to every column of A: A^T (b - A x) = 0.

Three ways to compute A = Q R differ in how much orthogonality of Q they
keep in floating point: classical Gram-Schmidt loses about kappa^2 eps,
modified Gram-Schmidt about kappa eps, Householder reflections only eps.

Contents:
    QR decomposition    qr_cgs (classical Gram-Schmidt), qr_mgs (modified),
                        qr_householder, apply_q, apply_qt
    solvers             lstsq_normal (normal equations), lstsq_qr (MGS),
                        lstsq_householder
    polynomial fit      polyfit
    regularisation      ridge (Tikhonov), polyfit_ridge, l_curve, l_curve_corner

Conventions:
    A is tall (m >= n). Gram-Schmidt returns the reduced Q (m x n) and R
    (n x n). Householder QR returns the compact form (V, R): column k of V
    is a unit vector v_k with zeros in rows 0..k-1, H_k = I - 2 v_k v_k^T,
    and Q = H_0 H_1 ... H_{n-1} is the full m x m orthogonal factor, used
    only through apply_q / apply_qt. The diagonal of the Householder R may
    be negative. A linearly dependent column gives R[k, k] = 0 and no NaN
    only if its residual cancels exactly; in general rounding leaves
    R[k, k] = O(eps ||A||) and a q_k of pure noise. The solvers apply the
    tolerance of numpy.linalg.matrix_rank to the singular values of R
    (those of A up to O(eps ||A||)): sigma_min(R) <= max(m, n) eps
    sigma_max(R) means rank deficient. Column norms are taken with exact
    power-of-two scaling, so entries near 1e-160 or 1e160 do not under- or
    overflow in the squares. All input must be real and finite: complex A
    or b raises ValueError (a float64 copy would drop the imaginary part),
    and so does inf or nan (the SVD of the rank test cannot take them).
"""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch02_interpolation.interpolation import _real, vandermonde_matrix
from numprog.part1.ch04_direct_solvers.linear_direct import (
    back_substitution,
    cholesky,
    forward_substitution,
)


def _check_tall(A: ArrayLike) -> NDArray[np.float64]:
    """Return A as a float matrix; ValueError unless real, finite and m >= n."""
    A = _real(A, "A")
    if A.ndim != 2:
        raise ValueError(f"A must be a 2-D matrix, got shape {A.shape}")
    if not np.all(np.isfinite(A)):
        raise ValueError("A must be finite (no inf or nan)")
    m, n = A.shape
    if m < n:
        raise ValueError(f"A has {m} rows but {n} columns; need m >= n")
    return A


def _check_rhs(b: ArrayLike, m: int) -> NDArray[np.float64]:
    """Return b as a real float vector of length m (ValueError otherwise)."""
    b = _real(b, "b")
    if b.shape != (m,):
        raise ValueError(f"b must have shape ({m},), got {b.shape}")
    if not np.all(np.isfinite(b)):
        raise ValueError("b must be finite (no inf or nan)")
    return b


def _column_norm(v: NDArray[np.float64]) -> float:
    """||v||_2 without under- or overflow in the squares.

    np.linalg.norm squares the entries: below about 1e-154 they underflow,
    above about 1e154 they overflow. Divide by the power of two 2^e just
    above max |v_i| first (exact, only the exponent moves) and multiply the
    norm back.
    """
    v_max = float(np.max(np.abs(v)))
    if v_max == 0.0 or not np.isfinite(v_max):
        return v_max
    e = int(np.frexp(v_max)[1])
    return float(np.ldexp(np.linalg.norm(np.ldexp(v, -e)), e))


def _check_rank(R: NDArray[np.float64], m: int) -> None:
    """Raise ValueError if the triangular factor R of an m x n A is singular.

    The singular values of R are those of A up to O(eps ||A||) (QR is
    backward stable), so this is numpy.linalg.matrix_rank's test,
    sigma_min <= max(m, n) eps sigma_max. The diagonal of R alone is not
    enough: an exactly rank deficient A often leaves every |R[k, k]| well
    above that tolerance while R is still numerically singular. R is scaled
    by a power of two first, so tiny or huge entries do not disturb the SVD.
    """
    n = R.shape[1]
    r_max = float(np.max(np.abs(R)))
    if r_max == 0.0:
        raise ValueError("A is rank deficient")
    sigma = np.linalg.svd(np.ldexp(R, -int(np.frexp(r_max)[1])), compute_uv=False)
    if sigma[-1] <= max(m, n) * np.finfo(np.float64).eps * sigma[0]:
        raise ValueError("A is rank deficient")


# --------------------------------------------------------------------------
# QR decomposition
# --------------------------------------------------------------------------


def qr_mgs(A: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reduced QR decomposition A = Q R by modified Gram-Schmidt.

    Column k of Q is column k of A, made orthogonal to q_0, ..., q_{k-1} and
    normalised. *Modified* Gram-Schmidt removes each new direction q_k from
    all remaining columns right away, instead of projecting the original
    column a_k against all previous q at the end (classical GS). Both are
    the same in exact arithmetic; MGS loses far less orthogonality in
    floating point.

    A linearly dependent column is zero after the projections only in exact
    arithmetic. If the residual cancels exactly, q_k is left as zero and
    R[k, k] = 0, so no NaN appears. In general rounding leaves
    R[k, k] = O(eps ||A||) and q_k is normalised noise, not orthogonal to
    the other columns; lstsq_qr catches both cases with its rank test (on
    the singular values of R, not on its diagonal).

    The norm of each column is computed with exact power-of-two scaling, so
    columns with entries near 1e-160 or 1e160 are normalised correctly.

    Returns:
        Q of shape (m, n) with orthonormal columns and an upper triangular
        R of shape (n, n).

    Raises:
        ValueError: if A is complex, not finite, not 2-D or has fewer rows
            than columns.

    Cost: O(m n^2), 2 m n^2 flops.
    """
    V = _check_tall(A).copy()
    m, n = V.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for k in range(n):
        R[k, k] = _column_norm(V[:, k])
        if R[k, k] > 0:
            Q[:, k] = V[:, k] / R[k, k]
        # remove direction q_k from all later columns
        R[k, k + 1 :] = Q[:, k] @ V[:, k + 1 :]
        V[:, k + 1 :] -= np.outer(Q[:, k], R[k, k + 1 :])
    return Q, R


def qr_cgs(A: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reduced QR decomposition A = Q R by classical Gram-Schmidt.

    Column a_k of A is projected against all previous q_0, ..., q_{k-1} at
    once, with the coefficients taken from the *original* column,
        R[:k, k] = Q[:, :k]^T a_k,   v = a_k - Q[:, :k] R[:k, k],
    and then normalised. In exact arithmetic this equals qr_mgs; in floating
    point the loss of orthogonality ||Q^T Q - I|| grows like cond(A)^2 eps,
    against cond(A) eps for MGS. It is here for that comparison (and because
    its matrix-vector form parallelises well).

    A dependent column gives R[k, k] = 0 and q_k = 0 only if its residual
    cancels exactly; otherwise R[k, k] = O(eps ||A||), as in qr_mgs. Column
    norms are scaled as in qr_mgs.

    Returns:
        Q of shape (m, n) and an upper triangular R of shape (n, n).

    Raises:
        ValueError: if A is complex, not finite, not 2-D or has fewer rows
            than columns.

    Cost: O(m n^2), 2 m n^2 flops.
    """
    A = _check_tall(A).copy()
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for k in range(n):
        R[:k, k] = Q[:, :k].T @ A[:, k]
        v = A[:, k] - Q[:, :k] @ R[:k, k]
        R[k, k] = _column_norm(v)
        if R[k, k] > 0:
            Q[:, k] = v / R[k, k]
    return Q, R


def qr_householder(
    A: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """QR decomposition by Householder reflections, in compact form (V, R).

    Step k mirrors the column x = A[k:, k] onto a multiple of e_1 with the
    reflection H = I - 2 v v^T, ||v|| = 1, where
        v ~ x - alpha e_1,   alpha = -sign(x_0) ||x||,
    so that H x = alpha e_1. The sign of alpha is chosen opposite to x_0 so
    that x_0 - alpha adds two numbers of the same sign (no cancellation).
    Each H_k is orthogonal to working precision whatever A is, so
    Q = H_0 ... H_{n-1} stays orthogonal to O(eps) even when A is
    ill-conditioned: this is the backward stable QR.

    Q is never formed: apply it with apply_q / apply_qt. The explicit
    reduced Q is apply_q(V, np.eye(m)[:, :n]).

    ||x|| is computed from x / 2^e with 2^e the power of two just above
    max|x_i| (exact scaling), so columns with entries near 1e-170 or 1e170,
    whose squares under- or overflow, are reflected correctly.

    Returns:
        V of shape (m, n), column k the unit Householder vector v_k
        (zero in rows 0..k-1, zero altogether if the column was already
        zero), and the upper triangular R of shape (n, n).

    Raises:
        ValueError: if A is complex, not finite, not 2-D or has fewer rows
            than columns.

    Cost: 2 m n^2 - (2/3) n^3 flops.
    """
    W = _check_tall(A).copy()
    m, n = W.shape
    V = np.zeros((m, n))
    for k in range(n):
        x = W[k:, k]
        x_max = float(np.max(np.abs(x)))
        if x_max == 0.0:
            continue  # nothing to eliminate, H_k = I
        # work with x / 2^e, max entry in [1/2, 1): the squares in the norm
        # can neither overflow nor underflow, and the scaling is exact
        e = int(np.frexp(x_max)[1])
        v = np.ldexp(x, -e)
        alpha_scaled = -np.copysign(np.linalg.norm(v), v[0])
        v[0] -= alpha_scaled
        v /= np.linalg.norm(v)
        alpha = float(np.ldexp(alpha_scaled, e))
        V[k:, k] = v
        # W[k:, k:] <- (I - 2 v v^T) W[k:, k:]
        W[k:, k:] -= 2.0 * np.outer(v, v @ W[k:, k:])
        W[k + 1 :, k] = 0.0
        W[k, k] = alpha
    return V, np.triu(W[:n, :])


def _check_reflectors(
    V: ArrayLike, x: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate (V, x) for apply_q / apply_qt; return float copies."""
    V = _check_tall(V)
    x = _real(x, "x", copy=True)
    if x.ndim not in (1, 2) or x.shape[0] != V.shape[0]:
        raise ValueError(
            f"x must have shape ({V.shape[0]},) or ({V.shape[0]}, p), got {x.shape}"
        )
    return V, x


def apply_qt(V: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Q^T x for the Householder factor Q = H_0 ... H_{n-1} of qr_householder.

    Q^T = H_{n-1} ... H_0, so the reflections act on x in the order
    H_0, H_1, ..., each as x <- x - 2 v (v^T x) on rows k..m-1.

    Args:
        V: Householder vectors from qr_householder, shape (m, n).
        x: a vector of shape (m,) or a block of columns of shape (m, p).

    Raises:
        ValueError: if V is not a finite tall matrix, x does not have m
            rows, or either is complex.

    Cost: 4 m n - 2 n^2 flops per column of x.
    """
    V, x = _check_reflectors(V, x)
    y = x.reshape(V.shape[0], -1)
    for k in range(V.shape[1]):
        v = V[k:, k]
        y[k:] -= 2.0 * np.outer(v, v @ y[k:])
    return y.reshape(x.shape)


def apply_q(V: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Q x for the Householder factor Q = H_0 ... H_{n-1} of qr_householder.

    The reflections act on x in reverse order, H_{n-1} first.

    Args:
        V: Householder vectors from qr_householder, shape (m, n).
        x: a vector of shape (m,) or a block of columns of shape (m, p).

    Raises:
        ValueError: if V is not a finite tall matrix, x does not have m
            rows, or either is complex.

    Cost: 4 m n - 2 n^2 flops per column of x.
    """
    V, x = _check_reflectors(V, x)
    y = x.reshape(V.shape[0], -1)
    for k in range(V.shape[1] - 1, -1, -1):
        v = V[k:, k]
        y[k:] -= 2.0 * np.outer(v, v @ y[k:])
    return y.reshape(x.shape)


# --------------------------------------------------------------------------
# Least squares solvers
# --------------------------------------------------------------------------


def lstsq_normal(A: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Least squares solution via the normal equations A^T A x = A^T b.

    Cheap and short, but cond(A^T A) = cond(A)^2: forming A^T A squares the
    condition number, so about half of the significant digits are lost
    (experiment 4.5 in notebook 02). A^T A is symmetric positive definite
    for full-rank A, so the square system is solved with the Cholesky
    factorisation A^T A = G G^T from chapter 4 and two triangular solves.

    Raises:
        ValueError: if A or b is complex or not finite, A has fewer rows
            than columns, b does not match, or A^T A is not positive
            definite in floating point. A rank deficient or very
            ill-conditioned A *may* raise here, but often
            a rounding-positive pivot lets Cholesky finish and an arbitrary
            minimiser with a large norm is returned; use lstsq_qr or
            lstsq_householder for a reliable rank test.

    Cost: O(m n^2) to form A^T A, plus (1/3) n^3 for Cholesky.
    """
    A = _check_tall(A)
    b = _check_rhs(b, A.shape[0])
    G = cholesky(A.T @ A)
    return back_substitution(G.T, forward_substitution(G, A.T @ b))


def lstsq_qr(A: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Least squares solution via QR: R x = Q^T b.

    With A = Q R, ||A x - b|| is minimal when R x = Q^T b, and the condition
    of R equals that of A (not its square). Q^T b is not computed as a matrix
    product: b goes through the same MGS projections as the columns of A,
        z_k = q_k . b,   b <- b - z_k q_k.
    This is the same as running MGS on the augmented matrix [A | b] and
    reading Q^T b from its last column (Bjorck), and it keeps MGS stable for
    least squares even though Q is not perfectly orthogonal.

    Raises:
        ValueError: if A or b is complex or not finite, A has fewer rows
            than columns, b does not match, or A is (numerically) rank
            deficient: sigma_min(R) <= max(m, n) * eps * sigma_max(R) for
            the singular values of R (the tolerance of
            numpy.linalg.matrix_rank).

    Cost: O(m n^2) for MGS, plus O(n^3) for the singular values of R.
    """
    A = _check_tall(A)
    m, n = A.shape
    b = _check_rhs(b, m)
    Q, R = qr_mgs(A)
    _check_rank(R, m)

    r = b.copy()
    z = np.empty(n)
    for k in range(n):
        z[k] = Q[:, k] @ r
        r -= z[k] * Q[:, k]
    return back_substitution(R, z)


def lstsq_householder(A: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Least squares solution via Householder QR: R x = (Q^T b)[:n].

    With the full orthogonal Q, ||A x - b|| = ||Q^T A x - Q^T b|| and
    Q^T A = [R; 0], so the first n entries of Q^T b determine x and the last
    m - n entries are the residual (its norm is ||A x - b||). This is the
    backward stable least squares solver: the computed x solves a nearby
    problem (A + dA) with ||dA|| = O(eps ||A||).

    Raises:
        ValueError: if A or b is complex or not finite, A has fewer rows
            than columns, b does not match, or A is (numerically) rank
            deficient: sigma_min(R) <= max(m, n) * eps * sigma_max(R) for
            the singular values of R (the tolerance of
            numpy.linalg.matrix_rank).

    Cost: 2 m n^2 - (2/3) n^3 flops for the factorisation, O(n^3) for the
    singular values of R in the rank test, O(m n) for Q^T b and O(n^2) for
    the triangular solve.
    """
    A = _check_tall(A)
    m, n = A.shape
    b = _check_rhs(b, m)
    V, R = qr_householder(A)
    _check_rank(R, m)
    return back_substitution(R, apply_qt(V, b)[:n])


# --------------------------------------------------------------------------
# Polynomial fit
# --------------------------------------------------------------------------


def polyfit(
    x: ArrayLike,
    y: ArrayLike,
    degree: int,
    method: Literal["qr", "normal"] = "qr",
) -> NDArray[np.float64]:
    """Least squares polynomial of the given degree through the data (x, y).

    Minimises sum_i (p(x_i) - y_i)^2 over all polynomials of degree <= degree,
    i.e. solves the tall Vandermonde system V c = y in the least squares
    sense. With degree = len(x) - 1 this is interpolation again.

    Returns:
        Coefficients in ascending order, c[k] multiplies x**k
        (evaluate with interpolation.monomial_eval).

    Raises:
        ValueError: if degree < 0, there are fewer points than coefficients,
            the shapes of x and y differ, x or y is complex, or method is
            unknown.

    Cost: O(m degree^2) for m points.
    """
    x = _real(x, "x")
    y = _real(y, "y")
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    V = vandermonde_matrix(x, degree)
    if method == "qr":
        return lstsq_qr(V, y)
    if method == "normal":
        return lstsq_normal(V, y)
    raise ValueError(f"unknown method {method!r}, use 'qr' or 'normal'")


# --------------------------------------------------------------------------
# Regularisation: ridge regression (Tikhonov) and the L-curve
# --------------------------------------------------------------------------


def ridge(A: ArrayLike, b: ArrayLike, lam: float) -> NDArray[np.float64]:
    """Minimise ||A x - b||^2 + lam ||x||^2 (ridge regression, Tikhonov).

    The penalty lam ||x||^2 = ||sqrt(lam) x||^2 is just more rows of the
    residual, so the problem is ordinary least squares for the augmented
    system
        [ A           ]       [ b ]
        [ sqrt(lam) I ] x  ~  [ 0 ],
    solved by lstsq_qr. The same x solves (A^T A + lam I) x = A^T b, but
    this way A^T A is never formed and its squared condition number never
    appears. For lam > 0 the augmented matrix has full column rank, so A
    may be rank deficient or even wide (m < n). Large lam pulls x towards 0:
    the singular values s_i of A are damped by the filter factors
    s_i^2 / (s_i^2 + lam), which leaves s_i >> sqrt(lam) alone and cuts off
    the small ones that amplify noise.

    In floating point a tiny lam acts like lam = 0: the augmented matrix
    has sigma_min >= sqrt(lam), and once sqrt(lam) falls below about
    (m + n) eps sigma_max(A), the rank test of lstsq_qr (on the singular
    values of R) no longer sees the extra rows, so a rank deficient or
    wide A raises.

    Raises:
        ValueError: if lam is negative or not finite, A or b is complex or
            not finite, the shapes do not match, or lam is 0 (or tiny, see
            above) and A is rank deficient or wide.

    Cost: O((m + n) n^2).
    """
    if not np.isfinite(lam) or lam < 0:
        raise ValueError(f"lam must be finite and >= 0, got {lam}")
    A = _real(A, "A")
    if A.ndim != 2:
        raise ValueError(f"A must be a 2-D matrix, got shape {A.shape}")
    m, n = A.shape
    b = _check_rhs(b, m)
    if lam == 0:
        return lstsq_qr(A, b)
    A_aug = np.vstack([A, np.sqrt(lam) * np.eye(n)])
    return lstsq_qr(A_aug, np.concatenate([b, np.zeros(n)]))


def polyfit_ridge(
    x: ArrayLike, y: ArrayLike, degree: int, lam: float
) -> NDArray[np.float64]:
    """Polynomial least squares fit with a penalty lam on the coefficients.

    Like polyfit, but minimises sum_i (p(x_i) - y_i)^2 + lam ||c||^2 over
    the monomial coefficients c (all of them, the constant included). In a
    neural network the same penalty is called weight decay.

    Returns:
        Coefficients in ascending order (evaluate with
        interpolation.monomial_eval).

    Raises:
        ValueError: as polyfit and ridge.

    Cost: O((m + degree) degree^2) for m points.
    """
    x = _real(x, "x")
    y = _real(y, "y")
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    return ridge(vandermonde_matrix(x, degree), y, lam)


def l_curve(
    A: ArrayLike, b: ArrayLike, lams: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Residual norms ||A x_lam - b|| and solution norms ||x_lam|| over lams.

    Plotted against each other on log-log axes, the points form an "L":
    for small lam the solution norm explodes while the residual barely
    shrinks (fitting noise), for large lam the residual grows while the
    solution barely shrinks (over-smoothing). The corner balances both.
    As lam grows, the residual norm never decreases and the solution norm
    never increases.

    Raises:
        ValueError: as ridge, or if lams is not a 1-D array of values > 0.

    Cost: one ridge solve per lam.
    """
    lams = _real(lams, "lams")
    if lams.ndim != 1 or np.any(lams <= 0):
        raise ValueError("lams must be a 1-D array of positive numbers")
    A = _real(A, "A")
    b = _real(b, "b")
    residual_norms = np.empty(len(lams))
    solution_norms = np.empty(len(lams))
    for k, lam in enumerate(lams):
        x = ridge(A, b, float(lam))
        residual_norms[k] = np.linalg.norm(A @ x - b)
        solution_norms[k] = np.linalg.norm(x)
    return residual_norms, solution_norms


def l_curve_corner(
    lams: ArrayLike, residual_norms: ArrayLike, solution_norms: ArrayLike
) -> int:
    """Index of the corner of the L-curve: the point of maximum curvature.

    The curve (log rho(t), log eta(t)) with t = log lam is differentiated by
    finite differences (np.gradient), and the signed curvature
        kappa = (rho' eta'' - rho'' eta') / (rho'^2 + eta'^2)^(3/2)
    is largest where the curve bends most sharply towards the origin. This
    needs no knowledge of the noise and no test data, but it is a heuristic:
    the error of the solution at the corner is usually within a small
    factor of the best possible error, while the corner lam itself can be
    orders of magnitude away from the best lam (the error is flat there).
    Where the curve is flat (very small lam, where the norms no longer
    change) the curvature is 0/0; such points are skipped.

    Raises:
        ValueError: if the arrays differ in length or have fewer than 3
            points, if lams is not strictly increasing and positive, if a
            norm is not positive and finite, or if no curvature is finite.

    Cost: O(len(lams)).
    """
    lams = _real(lams, "lams")
    res = _real(residual_norms, "residual_norms")
    sol = _real(solution_norms, "solution_norms")
    if not (lams.shape == res.shape == sol.shape) or lams.ndim != 1 or len(lams) < 3:
        raise ValueError("need three 1-D arrays of the same length >= 3")
    if not (np.all(np.isfinite(lams)) and lams[0] > 0 and np.all(np.diff(lams) > 0)):
        raise ValueError("lams must be strictly increasing, positive and finite")
    for name, v in (("residual_norms", res), ("solution_norms", sol)):
        if not (np.all(np.isfinite(v)) and np.all(v > 0)):
            raise ValueError(f"{name} must be positive and finite")
    t, rho, eta = np.log(lams), np.log(res), np.log(sol)
    d_rho, d_eta = np.gradient(rho, t), np.gradient(eta, t)
    dd_rho, dd_eta = np.gradient(d_rho, t), np.gradient(d_eta, t)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = (d_rho * dd_eta - dd_rho * d_eta) / (d_rho**2 + d_eta**2) ** 1.5
    if not np.any(np.isfinite(kappa)):
        raise ValueError("the curve is flat: no finite curvature")
    return int(np.argmax(np.where(np.isfinite(kappa), kappa, -np.inf)))
