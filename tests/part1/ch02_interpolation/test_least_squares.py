"""Tests for numprog.part1.ch02_interpolation.least_squares."""

import numpy as np
import pytest

from numprog.part1.ch02_interpolation.interpolation import monomial_eval
from numprog.part1.ch02_interpolation.least_squares import (
    apply_q,
    apply_qt,
    l_curve,
    l_curve_corner,
    lstsq_householder,
    lstsq_normal,
    lstsq_qr,
    polyfit,
    polyfit_ridge,
    qr_cgs,
    qr_householder,
    qr_mgs,
    ridge,
)
from numprog.viz import empirical_order

EPS = np.finfo(np.float64).eps

# --- modified Gram-Schmidt QR --------------------------------------------------


def test_qr_mgs_properties() -> None:
    A = np.random.default_rng(21).standard_normal((30, 5))
    Q, R = qr_mgs(A)
    assert Q.shape == (30, 5) and R.shape == (5, 5)
    np.testing.assert_allclose(Q.T @ Q, np.eye(5), atol=1e-13)
    np.testing.assert_allclose(np.tril(R, -1), 0)
    np.testing.assert_allclose(Q @ R, A, atol=1e-13)


def test_qr_mgs_rejects_wide_matrix() -> None:
    with pytest.raises(ValueError):
        qr_mgs(np.ones((2, 3)))


def test_qr_mgs_zero_column_gives_no_nan() -> None:
    A = np.column_stack([np.ones(4), np.ones(4)])  # second column is dependent
    with np.errstate(all="raise"):
        Q, R = qr_mgs(A)
    assert np.all(np.isfinite(Q)) and np.all(np.isfinite(R))
    assert abs(R[1, 1]) < 1e-14


# --- classical Gram-Schmidt and Householder QR ---------------------------------


def _householder_q(A: np.ndarray) -> np.ndarray:
    """Explicit reduced Q of qr_householder."""
    V, _ = qr_householder(A)
    return apply_q(V, np.eye(A.shape[0])[:, : A.shape[1]])


def test_qr_cgs_properties() -> None:
    A = np.random.default_rng(41).standard_normal((30, 5))
    Q, R = qr_cgs(A)
    assert Q.shape == (30, 5) and R.shape == (5, 5)
    np.testing.assert_allclose(Q.T @ Q, np.eye(5), atol=1e-13)
    np.testing.assert_allclose(np.tril(R, -1), 0)
    np.testing.assert_allclose(Q @ R, A, atol=1e-13)
    # unique reduced QR with positive diagonal: same as NumPy up to signs
    np.testing.assert_allclose(np.abs(R), np.abs(np.linalg.qr(A)[1]), atol=1e-12)


def test_qr_cgs_zero_column_and_bad_input() -> None:
    A = np.column_stack([np.ones(4), np.ones(4)])
    with np.errstate(all="raise"):
        Q, R = qr_cgs(A)
    assert np.all(np.isfinite(Q)) and abs(R[1, 1]) < 1e-14
    with pytest.raises(ValueError):
        qr_cgs(np.ones((2, 3)))


def test_householder_reflects_onto_e1() -> None:
    x = np.array([3.0, 1.0, -2.0, 5.0])
    V, R = qr_householder(x[:, None])
    v = V[:, 0]
    assert np.linalg.norm(v) == pytest.approx(1.0, rel=1e-15)
    Hx = x - 2 * v * (v @ x)
    # H x = alpha e_1 with |alpha| = ||x||, sign opposite to x_0
    assert Hx[0] == pytest.approx(-np.linalg.norm(x), rel=1e-15)
    np.testing.assert_allclose(Hx[1:], 0, atol=1e-15)
    assert R[0, 0] == pytest.approx(Hx[0], rel=1e-15)


@pytest.mark.parametrize("shape", [(30, 5), (6, 6)])
def test_qr_householder_properties(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(42)
    A = rng.standard_normal(shape)
    A_before = A.copy()
    m, n = shape
    V, R = qr_householder(A)
    np.testing.assert_array_equal(A, A_before)  # input not mutated
    assert V.shape == (m, n) and R.shape == (n, n)
    for k in range(n):
        assert np.all(V[:k, k] == 0)
        assert np.linalg.norm(V[:, k]) == pytest.approx(1.0, rel=1e-14)
    np.testing.assert_allclose(np.tril(R, -1), 0)
    # A = Q [R; 0] with the full Q
    RO = np.vstack([R, np.zeros((m - n, n))])
    np.testing.assert_allclose(apply_q(V, RO), A, atol=1e-13)
    np.testing.assert_allclose(np.abs(R), np.abs(np.linalg.qr(A)[1]), atol=1e-12)
    Q = _householder_q(A)
    np.testing.assert_allclose(Q.T @ Q, np.eye(n), atol=1e-14)


def test_apply_q_and_qt_are_inverse_isometries() -> None:
    rng = np.random.default_rng(43)
    V, _ = qr_householder(rng.standard_normal((12, 4)))
    x = rng.standard_normal(12)
    x_before = x.copy()
    y = apply_qt(V, x)
    np.testing.assert_array_equal(x, x_before)  # input not mutated
    assert np.linalg.norm(y) == pytest.approx(np.linalg.norm(x), rel=1e-14)
    np.testing.assert_allclose(apply_q(V, y), x, atol=1e-14)
    np.testing.assert_allclose(apply_qt(V, apply_q(V, x)), x, atol=1e-14)
    # a block of columns is the same as column by column
    X = rng.standard_normal((12, 3))
    np.testing.assert_allclose(
        apply_q(V, X), np.column_stack([apply_q(V, X[:, j]) for j in range(3)])
    )
    with pytest.raises(ValueError):
        apply_q(V, np.ones(11))
    with pytest.raises(ValueError):
        apply_qt(V, np.ones((12, 2, 2)))


def test_qr_householder_zero_column_and_bad_input() -> None:
    A = np.column_stack([np.zeros(4), np.arange(4.0)])
    with np.errstate(all="raise"):
        V, R = qr_householder(A)
    assert np.all(np.isfinite(V)) and np.all(np.isfinite(R)) and R[0, 0] == 0
    RO = np.vstack([R, np.zeros((2, 2))])
    np.testing.assert_allclose(apply_q(V, RO), A, atol=1e-14)
    with pytest.raises(ValueError):
        qr_householder(np.ones((2, 3)))
    with pytest.raises(ValueError):
        qr_householder(np.ones(3))


def _lauchli(n: int, delta: float) -> np.ndarray:
    return np.vstack([np.ones((1, n)), delta * np.eye(n)])


def _hilbert(n: int) -> np.ndarray:
    i = np.arange(n)
    return 1.0 / (i[:, None] + i[None, :] + 1)


@pytest.mark.parametrize("scale", [1e-170, 1e170])
def test_householder_survives_extreme_scaling(scale: float) -> None:
    # the squares of entries near 1e-170 underflow and near 1e170 overflow;
    # the reflectors must not care: Q is the same, R and x scale with A
    rng = np.random.default_rng(29)
    A = rng.standard_normal((12, 4))
    b = rng.standard_normal(12)
    V, R = qr_householder(A)
    Vs, Rs = qr_householder(scale * A)
    assert np.all(np.isfinite(Vs)) and np.all(np.isfinite(Rs))
    np.testing.assert_allclose(Vs, V, atol=1e-14)
    np.testing.assert_allclose(Rs / scale, R, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        lstsq_householder(scale * A, b) * scale, lstsq_householder(A, b), rtol=1e-12
    )
    np.testing.assert_allclose(
        lstsq_householder(A, scale * b) / scale, lstsq_householder(A, b), rtol=1e-12
    )


@pytest.mark.parametrize(
    "matrices",
    [
        [_lauchli(6, d) for d in np.logspace(-1, -6, 6)],  # cond 25 .. 2e6
        [_hilbert(n) for n in range(3, 7)],  # cond 5e2 .. 1.5e7
    ],
    ids=["lauchli", "hilbert"],
)
def test_loss_of_orthogonality_scales_with_condition(matrices) -> None:
    # ||Q^T Q - I|| ~ kappa^2 eps (CGS), kappa eps (MGS), eps (Householder).
    # The kappa range stays below kappa^2 eps ~ 1, where CGS saturates.
    kappa = [np.linalg.cond(A) for A in matrices]

    def loss(Q: np.ndarray) -> float:
        return float(np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), 2))

    cgs = [loss(qr_cgs(A)[0]) for A in matrices]
    mgs = [loss(qr_mgs(A)[0]) for A in matrices]
    hh = [loss(_householder_q(A)) for A in matrices]
    assert 1.5 < empirical_order(kappa, cgs) < 2.5
    assert 0.6 < empirical_order(kappa, mgs) < 1.4
    assert abs(empirical_order(kappa, hh)) < 0.3
    assert max(hh) < 100 * EPS * matrices[0].shape[1]
    # at the worst condition the three are ordered CGS > MGS > Householder
    assert cgs[-1] > 100 * mgs[-1] and mgs[-1] > 100 * hh[-1]


# --- least squares -------------------------------------------------------------


@pytest.mark.parametrize("solver", [lstsq_normal, lstsq_qr, lstsq_householder])
def test_lstsq_matches_numpy(solver) -> None:
    rng = np.random.default_rng(22)
    A = rng.standard_normal((40, 4))
    b = rng.standard_normal(40)
    x = solver(A, b)
    np.testing.assert_allclose(x, np.linalg.lstsq(A, b, rcond=None)[0], rtol=1e-10)
    # the residual is orthogonal to range(A)
    np.testing.assert_allclose(A.T @ (b - A @ x), 0, atol=1e-11)


def test_lstsq_square_system_is_exact() -> None:
    A = np.array([[2.0, 1.0], [1.0, 3.0]])
    b = np.array([3.0, 5.0])
    np.testing.assert_allclose(lstsq_qr(A, b), np.linalg.solve(A, b), rtol=1e-14)


@pytest.mark.parametrize("solver", [lstsq_normal, lstsq_qr, lstsq_householder])
def test_lstsq_rejects_underdetermined(solver) -> None:
    with pytest.raises(ValueError):
        solver(np.ones((2, 3)), np.ones(2))


@pytest.mark.parametrize("solver", [lstsq_normal, lstsq_qr, lstsq_householder])
def test_lstsq_rejects_wrong_rhs_shape(solver) -> None:
    with pytest.raises(ValueError):
        solver(np.ones((4, 2)), np.ones(3))


@pytest.mark.parametrize("solver", [lstsq_qr, lstsq_householder])
def test_lstsq_qr_rank_deficient_raises(solver) -> None:
    A = np.column_stack([np.ones(5), np.ones(5)])
    with pytest.raises(ValueError, match="rank deficient"):
        solver(A, np.arange(5.0))


def test_lstsq_householder_residual_and_ill_conditioning() -> None:
    rng = np.random.default_rng(44)
    A = rng.standard_normal((25, 4))
    b = rng.standard_normal(25)
    x = lstsq_householder(A, b)
    # the last m - n entries of Q^T b carry the residual norm
    V, _ = qr_householder(A)
    assert np.linalg.norm(apply_qt(V, b)[4:]) == pytest.approx(
        np.linalg.norm(A @ x - b), rel=1e-12
    )
    # Laeuchli with delta = 1e-7: normal equations lose everything (1 + delta^2
    # rounds to 1), Householder still matches the SVD-based reference.
    L = _lauchli(4, 1e-7)
    c = np.arange(1.0, 6.0)
    ref = np.linalg.lstsq(L, c, rcond=None)[0]
    x_h = lstsq_householder(L, c)
    assert np.linalg.norm(x_h - ref) / np.linalg.norm(ref) < 1e-6
    try:
        err_normal = np.linalg.norm(lstsq_normal(L, c) - ref) / np.linalg.norm(ref)
    except ValueError:  # Cholesky saw a singular L^T L
        err_normal = np.inf
    assert err_normal > 1e-2


def test_qr_beats_normal_equations_when_ill_conditioned() -> None:
    rng = np.random.default_rng(23)
    U, _ = np.linalg.qr(rng.standard_normal((50, 6)))
    V, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    A = U @ np.diag(np.logspace(0, -7, 6)) @ V.T  # cond(A) = 1e7
    x_true = np.ones(6)
    b = A @ x_true  # zero residual

    def err(x):
        return np.linalg.norm(x - x_true) / np.linalg.norm(x_true)

    assert err(lstsq_qr(A, b)) < 1e-6 < err(lstsq_normal(A, b))


# --- polynomial fit ------------------------------------------------------------


@pytest.mark.parametrize("method", ["qr", "normal"])
def test_polyfit_matches_numpy(method) -> None:
    rng = np.random.default_rng(24)
    x = np.linspace(-1, 1, 30)
    y = np.cos(2 * x) + 0.01 * rng.standard_normal(30)
    np.testing.assert_allclose(
        polyfit(x, y, 4, method=method),
        np.polynomial.polynomial.polyfit(x, y, 4),
        rtol=1e-8,
        atol=1e-10,
    )


def test_polyfit_full_degree_interpolates() -> None:
    x = np.array([-1.0, 0.0, 2.0, 3.0])
    y = np.array([2.0, -1.0, 0.5, 4.0])
    c = polyfit(x, y, 3)
    np.testing.assert_allclose(np.polynomial.polynomial.polyval(x, c), y, atol=1e-12)


def test_polyfit_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        polyfit([0.0, 1.0], [1.0, 2.0], 2)  # 3 coefficients, 2 points
    with pytest.raises(ValueError):
        polyfit([0.0, 1.0, 2.0], [1.0, 2.0], 1)
    with pytest.raises(ValueError):
        polyfit([0.0, 1.0, 2.0], [1.0, 2.0, 0.0], 1, method="svd")


# --------------------------------------------------------------------------
# Ridge regression and the L-curve
# --------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(30, 8), (8, 30)])  # tall and wide
def test_ridge_matches_closed_form(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(31)
    A = rng.standard_normal(shape)
    b = rng.standard_normal(shape[0])
    for lam in (1e-3, 0.5, 20.0):
        expected = np.linalg.solve(A.T @ A + lam * np.eye(shape[1]), A.T @ b)
        np.testing.assert_allclose(ridge(A, b, lam), expected, rtol=1e-10, atol=1e-12)


def test_ridge_lam_zero_is_least_squares_and_large_lam_shrinks_to_zero() -> None:
    rng = np.random.default_rng(32)
    A = rng.standard_normal((25, 6))
    b = rng.standard_normal(25)
    np.testing.assert_allclose(ridge(A, b, 0.0), lstsq_qr(A, b))
    np.testing.assert_allclose(ridge(A, b, 1e-14), lstsq_qr(A, b), rtol=1e-10)
    # for huge lam, x ~ A^T b / lam
    lam = 1e10
    np.testing.assert_allclose(ridge(A, b, lam), A.T @ b / lam, rtol=1e-8)


def test_ridge_handles_rank_deficient_matrix() -> None:
    rng = np.random.default_rng(33)
    A = rng.standard_normal((20, 4))
    A = np.column_stack([A, A[:, 0]])  # duplicate column: rank 4
    b = rng.standard_normal(20)
    with pytest.raises(ValueError):
        ridge(A, b, 0.0)
    x = ridge(A, b, 1e-6)
    # the penalty splits the weight evenly between the two equal columns
    assert x[0] == pytest.approx(x[4], rel=1e-6)


def test_ridge_rejects_bad_input() -> None:
    A = np.ones((4, 2))
    with pytest.raises(ValueError):
        ridge(A, np.ones(4), -1.0)
    with pytest.raises(ValueError):
        ridge(A, np.ones(3), 1.0)
    with pytest.raises(ValueError):
        ridge(np.ones(4), np.ones(4), 1.0)


def test_l_curve_is_monotone() -> None:
    rng = np.random.default_rng(34)
    A = rng.standard_normal((40, 12))
    b = rng.standard_normal(40)
    lams = np.logspace(-6, 4, 30)
    res, sol = l_curve(A, b, lams)
    assert np.all(np.diff(res) >= -1e-12)  # residual grows with lam
    assert np.all(np.diff(sol) <= 1e-12)  # solution norm shrinks
    with pytest.raises(ValueError):
        l_curve(A, b, [0.0, 1.0])


def test_l_curve_corner_regularises_an_ill_posed_problem() -> None:
    # A discrete ill-posed problem: singular values from 1 down to 1e-8, an
    # exact solution whose coefficients decay with them (Picard condition),
    # and 0.01 % noise. Without regularisation the noise is amplified 10^8
    # times; the error at the corner is within a small factor of the best
    # error (the corner lam itself need not be close to the best lam).
    rng = np.random.default_rng(2)
    U, _ = np.linalg.qr(rng.standard_normal((60, 30)))
    V, _ = np.linalg.qr(rng.standard_normal((30, 30)))
    s = np.logspace(0, -8, 30)
    A = U @ np.diag(s) @ V.T
    x_true = V @ (np.sqrt(s) * rng.choice([-1, 1], 30))
    b_exact = A @ x_true
    b = b_exact + 1e-4 * np.linalg.norm(b_exact) * rng.standard_normal(60) / np.sqrt(60)
    lams = np.logspace(-14, 0, 57)
    res, sol = l_curve(A, b, lams)
    k = l_curve_corner(lams, res, sol)

    def error(lam: float) -> float:
        return np.linalg.norm(ridge(A, b, lam) - x_true) / np.linalg.norm(x_true)

    best = min(error(lam) for lam in lams)
    assert error(lams[0]) > 10  # practically no regularisation: useless
    assert error(lams[k]) < 5 * best
    assert error(lams[k]) < 0.1


def test_l_curve_corner_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        l_curve_corner([1.0, 2.0], [1.0, 2.0], [2.0, 1.0])
    with pytest.raises(ValueError):
        l_curve_corner([1.0, 2.0, 3.0], [1.0, 2.0], [3.0, 2.0, 1.0])


def test_polyfit_ridge_tames_overfitting() -> None:
    def truth(x: np.ndarray) -> np.ndarray:
        return np.sin(2.5 * x) + 0.5 * x

    rng = np.random.default_rng(2)
    x = np.sort(rng.uniform(-1, 1, 20))
    y = truth(x) + 0.1 * rng.standard_normal(20)
    xt = np.linspace(-1, 1, 400)

    def rmse(c: np.ndarray) -> float:
        return float(np.sqrt(np.mean((monomial_eval(c, xt) - truth(xt)) ** 2)))

    np.testing.assert_allclose(polyfit_ridge(x, y, 5, 0.0), polyfit(x, y, 5))
    plain = rmse(polyfit(x, y, 15))
    damped = rmse(polyfit_ridge(x, y, 15, 1e-2))
    assert plain > 10  # degree 15 through 20 noisy points: wild
    assert damped < 0.15  # same degree, small penalty: close to the truth
    with pytest.raises(ValueError):
        polyfit_ridge(x, y[:-1], 3, 1.0)


# --- regressions from the Part 1 audit ---


def _dependent_systems(count: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Random 10 x 3 systems whose last column is the sum of the other two."""
    rng = np.random.default_rng(3)
    out = []
    for _ in range(count):
        A = rng.standard_normal((10, 3))
        A[:, 2] = A[:, 0] + A[:, 1]  # rounding leaves R[2, 2] ~ eps, not 0
        out.append((A, rng.standard_normal(10)))
    return out


@pytest.mark.parametrize("solver", [lstsq_qr, lstsq_householder])
def test_lstsq_rank_deficient_generic_column_raises(solver) -> None:
    for A, b in _dependent_systems(1000):  # n eps missed 2 (MGS) and 2 (HH)
        assert np.linalg.matrix_rank(A) == 2
        with pytest.raises(ValueError, match="rank deficient"):
            solver(A, b)


@pytest.mark.parametrize("qr", [qr_mgs, qr_cgs])
def test_qr_generic_dependent_column_has_tiny_pivot(qr) -> None:
    A, _ = _dependent_systems(1)[0]
    Q, R = qr(A)
    assert np.all(np.isfinite(Q)) and np.all(np.isfinite(R))
    # the pivot is at roundoff level relative to ||A|| (it need not be 0)
    assert abs(R[2, 2]) <= 10 * EPS * np.linalg.norm(A, 2)
    np.testing.assert_allclose(Q @ R, A, atol=1e-13)


def test_householder_reflects_onto_e1_for_negative_first_entry() -> None:
    x = np.array([-3.0, 1.0, -2.0, 5.0])
    V, R = qr_householder(x[:, None])
    v = V[:, 0]
    Hx = x - 2 * v * (v @ x)
    # sign of alpha opposite to x_0 < 0, so alpha = +||x|| (no cancellation)
    assert Hx[0] == pytest.approx(np.linalg.norm(x), rel=1e-15)
    np.testing.assert_allclose(Hx[1:], 0, atol=1e-15)
    assert R[0, 0] == pytest.approx(np.linalg.norm(x), rel=1e-15)


@pytest.mark.parametrize("lam", [float("nan"), float("inf"), -float("inf")])
def test_ridge_rejects_non_finite_lam(lam: float) -> None:
    with pytest.raises(ValueError, match="lam"):
        ridge(np.eye(2), np.ones(2), lam)


def test_l_curve_corner_ignores_flat_segment() -> None:
    A = np.array([[1.0], [0.0]])
    b = np.array([1.0, 1.0])
    lams = np.array([1e-22, 1e-21, 1e-20, 1e-2, 1e-1, 1.0, 10.0])
    res, sol = l_curve(A, b, lams)
    # reference curvature: closed-form ridge solution x = 1 / (1 + lam)
    x = 1.0 / (1.0 + lams)
    t, rho, eta = np.log(lams), np.log(np.hypot(x - 1.0, 1.0)), np.log(x)
    d_rho, d_eta = np.gradient(rho, t), np.gradient(eta, t)
    dd_rho, dd_eta = np.gradient(d_rho, t), np.gradient(d_eta, t)
    with np.errstate(invalid="ignore"):
        kappa = (d_rho * dd_eta - dd_rho * d_eta) / (d_rho**2 + d_eta**2) ** 1.5
    assert np.isnan(kappa[0])  # the flat start really is 0/0
    assert l_curve_corner(lams, res, sol) == int(np.nanargmax(kappa))


@pytest.mark.parametrize(
    "lams", [[1.0, 1.0, 2.0], [0.0, 1.0, 2.0], [3.0, 2.0, 1.0], [1.0, np.nan, 2.0]]
)
def test_l_curve_corner_rejects_non_increasing_lams(lams: list[float]) -> None:
    with pytest.raises(ValueError, match="lams"):
        l_curve_corner(lams, [1.0, 2.0, 3.0], [3.0, 2.0, 1.0])


# --- regressions from the public-release audit -----------------------------------


@pytest.mark.parametrize("solver", [lstsq_qr, lstsq_householder])
@pytest.mark.parametrize(("m", "n", "r"), [(4, 3, 2), (6, 4, 3), (100, 10, 9)])
def test_every_exactly_rank_deficient_matrix_is_rejected(solver, m, n, r) -> None:
    """A = B C has rank r < n. The diagonal of R missed about 1 in 12 of them
    and returned an x of norm about 1e14; the singular values of R do not."""
    seeds = 120 if m < 100 else 20
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((m, r)) @ rng.standard_normal((r, n))
        assert np.linalg.matrix_rank(A) == r  # the reference agrees
        with pytest.raises(ValueError, match="rank deficient"):
            solver(A, rng.standard_normal(m))


@pytest.mark.parametrize("solver", [lstsq_qr, lstsq_householder])
def test_rank_test_accepts_ill_conditioned_full_rank_matrices(solver) -> None:
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        U, _ = np.linalg.qr(rng.standard_normal((30, 6)))
        V, _ = np.linalg.qr(rng.standard_normal((6, 6)))
        A = U @ np.diag(np.logspace(0, -10, 6)) @ V.T  # cond(A) = 1e10
        x = solver(A, A @ np.ones(6))
        assert np.linalg.norm(x - 1) < 1e-3


@pytest.mark.parametrize("scale", [1e-160, 1e-165, 1e155, 1e160])
def test_gram_schmidt_survives_extreme_scaling(scale: float) -> None:
    """np.linalg.norm squares the entries: they under- or overflowed."""
    rng = np.random.default_rng(8)
    A = rng.standard_normal((6, 3))
    b = rng.standard_normal(6)
    x_ref = np.linalg.lstsq(A, b, rcond=None)[0]  # same x for (s A, s b)
    for solver in (lstsq_qr, lstsq_householder):
        x = solver(scale * A, scale * b)
        assert np.linalg.norm(x - x_ref) <= 1e-13 * np.linalg.norm(x_ref)
    for qr in (qr_mgs, qr_cgs):
        Q, R = qr(scale * A)
        np.testing.assert_allclose(Q.T @ Q, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(Q @ R, scale * A, rtol=1e-13)


@pytest.mark.parametrize("qr", [qr_mgs, qr_cgs])
def test_gram_schmidt_with_columns_of_very_different_size(qr) -> None:
    rng = np.random.default_rng(9)
    A = rng.standard_normal((8, 3)) * np.array([1e-170, 1.0, 1e160])
    Q, R = qr(A)
    np.testing.assert_allclose(Q.T @ Q, np.eye(3), atol=1e-14)
    for k in range(3):  # each column reproduced to its own scale
        np.testing.assert_allclose(Q @ R[:, k], A[:, k], rtol=1e-13)


_COMPLEX_LSQ = {
    "lstsq_qr b": lambda: lstsq_qr(np.eye(2), np.array([1j, 1])),
    "lstsq_qr A": lambda: lstsq_qr(np.eye(2) * 1j, np.ones(2)),
    "lstsq_householder": lambda: lstsq_householder(np.eye(2), np.array([1j, 1])),
    "lstsq_normal": lambda: lstsq_normal(np.eye(2), np.array([1j, 1])),
    "qr_mgs": lambda: qr_mgs(np.array([[1j], [1.0]])),
    "qr_cgs": lambda: qr_cgs(np.array([[1j], [1.0]])),
    "qr_householder": lambda: qr_householder(np.array([[1j], [1.0]])),
    "apply_qt": lambda: apply_qt(np.eye(2), np.array([1j, 1])),
    "polyfit": lambda: polyfit([0, 1, 2], np.array([0, 1j, 2]), 1),
    "ridge": lambda: ridge(np.eye(2), np.array([1j, 1]), 0.1),
    "polyfit_ridge": lambda: polyfit_ridge([0, 1, 2], np.array([0, 1j, 2]), 1, 0.1),
    "l_curve": lambda: l_curve(np.eye(2), np.array([1j, 1]), [0.1, 1.0]),
}


@pytest.mark.parametrize("name", list(_COMPLEX_LSQ))
def test_least_squares_rejects_complex_input(name: str) -> None:
    """lstsq_qr(I, [1j, 1]) returned [0, 1]: the imaginary part was dropped."""
    with pytest.raises(ValueError, match="must be real"):
        _COMPLEX_LSQ[name]()


def test_l_curve_returns_the_norms_themselves() -> None:
    """Monotonicity and the corner survive squaring the norms; the values do not."""
    rng = np.random.default_rng(10)
    A = rng.standard_normal((20, 6))
    b = rng.standard_normal(20)
    lams = np.logspace(-4, 2, 7)
    res, sol = l_curve(A, b, lams)
    for k, lam in enumerate(lams):
        # the ridge solution from the normal equations, an independent route
        x = np.linalg.solve(A.T @ A + lam * np.eye(6), A.T @ b)
        assert res[k] == pytest.approx(np.linalg.norm(A @ x - b), rel=1e-10)
        assert sol[k] == pytest.approx(np.linalg.norm(x), rel=1e-10)


@pytest.mark.parametrize("solver", [lstsq_qr, lstsq_householder, lstsq_normal])
def test_lstsq_rejects_non_finite_input(solver) -> None:
    A = np.array([[1.0, np.nan], [0.0, 1.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="finite"):
        solver(A, np.ones(3))
    with pytest.raises(ValueError, match="finite"):
        solver(np.eye(3)[:, :2], np.array([1.0, np.inf, 0.0]))
