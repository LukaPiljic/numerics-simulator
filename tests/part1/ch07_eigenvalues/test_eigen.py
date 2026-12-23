"""Tests for numprog.part1.ch07_eigenvalues.eigen."""

import numpy as np
import pytest

from numprog.part1.ch06_iterative_methods.iterative import poisson_2d
from numprog.part1.ch07_eigenvalues.eigen import (
    EigResult,
    deflated_power_iteration,
    gershgorin_discs,
    givens_qr,
    givens_rotation,
    householder_tridiagonal,
    inverse_iteration,
    lanczos,
    pagerank,
    pca,
    power_iteration,
    qr_iteration,
    random_web_graph,
    rayleigh_quotient_iteration,
    svd_via_eig,
)


def _sym_with_spectrum(spectrum, seed: int = 0):
    n = len(spectrum)
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
    return Q @ np.diag(spectrum) @ Q.T, Q


def _same_up_to_sign(v, w, atol):
    assert min(np.linalg.norm(v - w), np.linalg.norm(v + w)) < atol


# --------------------------------------------------------------------------
# power, inverse and Rayleigh quotient iteration
# --------------------------------------------------------------------------


def test_power_iteration_dominant_pair() -> None:
    A, Q = _sym_with_spectrum([5.0, 2.0, 1.0, -1.0, 0.5])
    res = power_iteration(A)
    assert res.converged
    assert res.value == pytest.approx(5.0, abs=1e-10)
    _same_up_to_sign(res.vector, Q[:, 0], 1e-8)
    assert np.linalg.norm(A @ res.vector - res.value * res.vector) < 1e-10


@pytest.mark.parametrize("ratio", [0.5, 0.8, 0.9])
def test_power_iteration_rate(ratio: float) -> None:
    A, Q = _sym_with_spectrum([1.0, ratio, 0.3 * ratio, 0.1])
    res = power_iteration(A, maxiter=40, tol=0.0, keep_vectors=True)
    # tan of the angle to u1 shrinks by exactly |lambda_2/lambda_1| once the
    # lambda_3 part has died out; the sine only does so once the angle is small
    cosines = np.abs(res.vectors @ Q[:, 0])
    tangents = np.sqrt(np.maximum(1 - cosines**2, 0)) / cosines
    rate = np.median(tangents[11:21] / tangents[10:20])
    assert rate == pytest.approx(ratio, abs=0.01)


def test_power_start_orthogonal_to_dominant() -> None:
    # documented pitfall: no e1 component in x0, so the iteration finds 2
    res = power_iteration(np.diag([3.0, 2.0, 1.0]), x0=np.array([0.0, 1.0, 1.0]))
    assert res.value == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("shift", "expected"), [(0.0, 5.0), (1.0, 5.0), (2.5, -2.0), (4.0, -2.0)]
)
def test_shifted_power_iteration_reaches_an_end_of_the_spectrum(
    shift, expected
) -> None:
    A, Q = _sym_with_spectrum([5.0, 1.0, -2.0], seed=3)
    res = power_iteration(A, shift=shift)
    assert res.converged
    assert res.value == pytest.approx(expected, abs=1e-10)
    _same_up_to_sign(res.vector, Q[:, [5.0, 1.0, -2.0].index(expected)], 1e-8)


@pytest.mark.parametrize("shift", [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
def test_shifted_power_iteration_rate(shift) -> None:
    spectrum = np.array([5.0, 1.0, -2.0, 0.5])
    A, Q = _sym_with_spectrum(spectrum, seed=4)
    dist = np.sort(np.abs(spectrum - shift))[::-1]
    i = int(np.argmax(np.abs(spectrum - shift)))
    res = power_iteration(A, shift=shift, maxiter=30, tol=0.0, keep_vectors=True)
    cosines = np.abs(res.vectors @ Q[:, i])
    tangents = np.sqrt(np.maximum(1 - cosines**2, 0)) / cosines
    ok = tangents[:-1] > 1e-12  # above the rounding floor
    rate = np.median(tangents[1:][ok][8:] / tangents[:-1][ok][8:])
    assert rate == pytest.approx(dist[1] / dist[0], abs=0.01)


def test_shifted_power_iteration_fails_at_the_midpoint() -> None:
    # eigenvalues 2 and 7: A - 4.5 I has the eigenvalues -2.5 and 2.5, and
    # (A - 4.5 I)^2 = 6.25 I exactly, so no rounding can break the tie;
    # x0 = (2, 1) is no eigenvector (those are (2, -1) and (1, 2))
    A = np.array([[3.0, 2.0], [2.0, 6.0]])
    x0 = np.array([2.0, 1.0])
    res = power_iteration(A, x0=x0, shift=4.5, maxiter=500)
    assert not res.converged
    assert power_iteration(A, x0=x0, shift=4.4).converged


def test_shifted_power_iteration_matches_power_on_the_shifted_matrix() -> None:
    A, _ = _sym_with_spectrum([4.0, 1.0, -3.0, 2.0], seed=5)
    x0 = np.arange(1.0, 5.0)
    a = power_iteration(A, x0=x0, shift=1.5, maxiter=20, tol=0.0)
    b = power_iteration(A - 1.5 * np.eye(4), x0=x0, maxiter=20, tol=0.0)
    np.testing.assert_allclose(a.values, b.values + 1.5, atol=1e-13)
    np.testing.assert_allclose(a.vector, b.vector, atol=1e-13)
    with pytest.raises(ValueError, match="shift"):
        power_iteration(A, shift=np.inf)


def test_power_iteration_values_start_after_the_first_step() -> None:
    # values[k] is the Rayleigh quotient of x_{k+1}, not of x0
    A = np.array([[2.0, 2.0], [2.0, 5.0]])
    x = np.array([1.0, -1.0])
    res = power_iteration(A, x0=x, maxiter=3, tol=0.0)
    for k in range(3):
        x = A @ x / np.linalg.norm(A @ x)
        assert res.values[k] == pytest.approx(x @ A @ x / (x @ x), abs=1e-14)


def test_power_iteration_repeated_dominant_eigenvalue() -> None:
    # lambda_1 = lambda_2 = 3: the limit is the projection of x0 onto the
    # two-dimensional eigenspace, a valid eigenvector that depends on x0
    A, Q = _sym_with_spectrum([3.0, 3.0, 1.0, 0.5], seed=6)
    P = Q[:, :2] @ Q[:, :2].T
    for seed in range(3):
        x0 = np.random.default_rng(seed).standard_normal(4)
        res = power_iteration(A, x0=x0)
        assert res.converged and res.value == pytest.approx(3.0, abs=1e-10)
        assert np.linalg.norm(A @ res.vector - 3.0 * res.vector) < 1e-10
        target = P @ x0 / np.linalg.norm(P @ x0)
        _same_up_to_sign(res.vector, target, 1e-8)


def test_power_iteration_equal_and_opposite_moduli_oscillate() -> None:
    A, _ = _sym_with_spectrum([2.0, -2.0, 1.0], seed=7)
    res = power_iteration(A, maxiter=300)
    assert not res.converged


def test_inverse_iteration_finds_nearest() -> None:
    A, _ = _sym_with_spectrum([4.0, 2.0, 1.0, -3.0])
    for mu, expected in [(1.8, 2.0), (0.6, 1.0), (-10.0, -3.0)]:
        assert inverse_iteration(A, mu).value == pytest.approx(expected, abs=1e-10)


def test_inverse_iteration_shift_on_eigenvalue() -> None:
    A = np.diag([1.0, 2.0, 3.0])
    res = inverse_iteration(A, 2.0)
    assert res.value == pytest.approx(2.0)
    _same_up_to_sign(res.vector, np.array([0.0, 1.0, 0.0]), 1e-10)


def test_rqi_cubic_convergence() -> None:
    rng = np.random.default_rng(1)
    M = rng.standard_normal((6, 6))
    A = M + M.T
    ev = np.linalg.eigvalsh(A)
    res = rayleigh_quotient_iteration(A, x0=rng.standard_normal(6))
    assert res.converged and len(res.values) <= 7
    err = np.array([np.min(np.abs(ev - v)) for v in res.values])
    for k in range(len(err) - 1):
        # skip the eps floor
        if 1e-13 < err[k + 1] and err[k] < 1e-2:
            assert err[k + 1] <= 10 * err[k] ** 3  # cubic


def test_rqi_exact_zero_pivot_is_not_convergence() -> None:
    # rho_0 = 2 is an eigenvalue exactly, but x0 is no eigenvector (residual 1):
    # the zero pivot must not be taken as convergence
    A = np.diag([1.0, 2.0, 3.0])
    res = rayleigh_quotient_iteration(A, x0=np.array([1.0, 0.0, 1.0]))
    assert res.converged
    assert np.linalg.norm(A @ res.vector - res.value * res.vector) < 1e-12
    assert np.min(np.abs(res.value - np.array([1.0, 2.0, 3.0]))) < 1e-12


def test_rejects_non_symmetric() -> None:
    R = np.array([[0.0, 1.0], [-1.0, 0.0]])
    for fn in (power_iteration, rayleigh_quotient_iteration):
        with pytest.raises(ValueError, match="symmetric"):
            fn(R)


def test_input_untouched_and_scalar_types() -> None:
    A, _ = _sym_with_spectrum([3.0, 1.0])
    A0 = A.copy()
    res = power_iteration(A)
    np.testing.assert_array_equal(A, A0)
    assert isinstance(res.value, float) and isinstance(res, EigResult)


# --------------------------------------------------------------------------
# Givens QR and QR iteration
# --------------------------------------------------------------------------


def test_givens_rotation() -> None:
    c, s = givens_rotation(3.0, 4.0)
    G = np.array([[c, s], [-s, c]])
    np.testing.assert_allclose(G @ [3.0, 4.0], [5.0, 0.0], atol=1e-15)
    assert givens_rotation(2.0, 0.0) == (1.0, 0.0)


@pytest.mark.parametrize("tridiagonal", [False, True])
def test_givens_qr(tridiagonal: bool) -> None:
    A = np.random.default_rng(2).standard_normal((6, 6))
    if tridiagonal:
        A = np.triu(np.tril(A, 1), -1)
    Q, R = givens_qr(A)
    np.testing.assert_allclose(Q @ R, A, atol=1e-13)
    np.testing.assert_allclose(Q.T @ Q, np.eye(6), atol=1e-14)
    np.testing.assert_array_equal(R, np.triu(R))
    np.testing.assert_allclose(np.abs(R), np.abs(np.linalg.qr(A)[1]), atol=1e-12)


@pytest.mark.parametrize("shift", [False, True])
def test_qr_iteration_eigenvalues(shift: bool) -> None:
    A, _ = _sym_with_spectrum([6.0, 3.0, 1.0, -2.0, -4.5], seed=3)
    res = qr_iteration(A, shift=shift)
    assert res.converged
    np.testing.assert_allclose(res.eigenvalues, np.linalg.eigvalsh(A), atol=1e-11)


def test_qr_iteration_vectors() -> None:
    M = np.random.default_rng(4).standard_normal((7, 7))
    A = M + M.T
    res = qr_iteration(A, compute_vectors=True)
    V, lam = res.eigenvectors, res.eigenvalues
    np.testing.assert_allclose(A @ V, V * lam, atol=1e-11)
    np.testing.assert_allclose(V.T @ V, np.eye(7), atol=1e-12)
    for k in range(7):
        _same_up_to_sign(V[:, k], np.linalg.eigh(A)[1][:, k], 1e-9)


def test_shift_needs_far_fewer_iterations() -> None:
    # close eigenvalues: slow without shift
    A, _ = _sym_with_spectrum(np.linspace(1.0, 2.0, 8), seed=5)
    plain = qr_iteration(A, shift=False, maxiter=20_000)
    shifted = qr_iteration(A, shift=True)
    assert shifted.iterations * 10 < plain.iterations


def test_qr_shift_needed_for_equal_modulus() -> None:
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert not qr_iteration(A, shift=False, maxiter=200).converged
    res = qr_iteration(A, shift=True)
    assert res.converged and res.iterations <= 2
    np.testing.assert_allclose(res.eigenvalues, [-1.0, 1.0], atol=1e-15)


def test_qr_iterates_and_trivial_sizes() -> None:
    A, _ = _sym_with_spectrum([3.0, 2.0, 1.0], seed=6)
    res = qr_iteration(A, shift=False, keep_iterates=True, tridiagonalize=False)
    assert len(res.iterates) == res.iterations + 1
    off = [np.max(np.abs(M - np.diag(np.diag(M)))) for M in res.iterates]
    assert off[-1] < off[0] * 1e-10
    np.testing.assert_allclose(qr_iteration([[5.0]]).eigenvalues, [5.0])


def test_qr_rejects_non_symmetric() -> None:
    with pytest.raises(ValueError, match="symmetric"):
        qr_iteration([[0.0, 1.0], [-1.0, 0.0]])


# --------------------------------------------------------------------------
# Gershgorin discs
# --------------------------------------------------------------------------


def test_gershgorin_values() -> None:
    A = np.array([[4.0, 1.0, -1.0], [0.5, -2.0, 0.0], [2.0, 2.0, 1.0]])
    c, r = gershgorin_discs(A)
    np.testing.assert_allclose(c, [4.0, -2.0, 1.0])
    np.testing.assert_allclose(r, [2.0, 0.5, 4.0])


@pytest.mark.parametrize("symmetric", [True, False])
def test_eigenvalues_in_union_of_discs(symmetric: bool) -> None:
    M = np.random.default_rng(7).standard_normal((8, 8)) + np.diag(np.arange(8.0) * 3)
    A = (M + M.T) / 2 if symmetric else M
    c, r = gershgorin_discs(A)
    for lam in np.linalg.eigvals(A):
        assert np.any(np.abs(lam - c) <= r + 1e-12)


# --------------------------------------------------------------------------
# PageRank
# --------------------------------------------------------------------------


def _google_matrix(adj, alpha):
    n = len(adj)
    out = adj.sum(axis=1)
    S = np.where(out[:, None] > 0, adj / np.where(out == 0, 1, out)[:, None], 1.0 / n)
    return alpha * S.T + (1 - alpha) / n  # column-stochastic


def test_random_web_graph() -> None:
    adj = random_web_graph(30, links_per_page=4, seed=1)
    assert adj.shape == (30, 30)
    assert (np.diag(adj) == 0).all() and (adj.sum(axis=1) == 4).all()
    np.testing.assert_array_equal(adj, random_web_graph(30, links_per_page=4, seed=1))
    with pytest.raises(ValueError):
        random_web_graph(5, links_per_page=5)


def test_pagerank_matches_dominant_eigenvector() -> None:
    adj = random_web_graph(25, seed=2)
    adj[3] = 0  # one dangling page
    res = pagerank(adj, alpha=0.85)
    assert res.converged and res.ranks.sum() == pytest.approx(1.0)
    w, V = np.linalg.eig(_google_matrix(adj, 0.85))
    v = np.real(V[:, np.argmax(np.real(w))])
    np.testing.assert_allclose(res.ranks, v / v.sum(), atol=1e-9)


@pytest.mark.parametrize("alpha", [0.5, 0.85, 0.95])
def test_pagerank_rate_bounded_by_alpha(alpha: float) -> None:
    res = pagerank(random_web_graph(40, seed=3), alpha=alpha, tol=1e-13)
    ok = res.changes[:-1] > 1e-11  # above the rounding noise
    ratios = res.changes[1:][ok] / res.changes[:-1][ok]
    assert np.max(ratios[2:]) <= alpha + 1e-6


def test_pagerank_validation() -> None:
    adj = random_web_graph(5, seed=0)
    for alpha in (0.0, 1.0):
        with pytest.raises(ValueError):
            pagerank(adj, alpha=alpha)
    with pytest.raises(ValueError):
        pagerank(-adj)


# --------------------------------------------------------------------------
# Householder tridiagonalisation
# --------------------------------------------------------------------------


def test_householder_tridiagonal() -> None:
    M = np.random.default_rng(8).standard_normal((7, 7))
    A = M + M.T
    T, Q = householder_tridiagonal(A)
    np.testing.assert_allclose(Q @ T @ Q.T, A, atol=1e-12)
    np.testing.assert_allclose(Q.T @ Q, np.eye(7), atol=1e-13)
    assert (np.triu(T, 2) == 0).all() and (np.tril(T, -2) == 0).all()
    np.testing.assert_allclose(np.linalg.eigvalsh(T), np.linalg.eigvalsh(A), atol=1e-12)


def test_qr_iteration_tridiagonalizes_dense_input() -> None:
    M = np.random.default_rng(9).standard_normal((12, 12))
    A = M + M.T
    res = qr_iteration(A, compute_vectors=True, keep_iterates=True)
    # the first stored iterate is already tridiagonal, so every step is cheap
    assert (np.tril(res.iterates[0], -2) == 0).all()
    np.testing.assert_allclose(res.eigenvalues, np.linalg.eigvalsh(A), atol=1e-11)
    V = res.eigenvectors
    np.testing.assert_allclose(A @ V, V * res.eigenvalues, atol=1e-11)


# --- SVD via the normal matrix, PCA --------------------------------------------


def _with_singular_values(m, sigma, seed=0):
    rng = np.random.default_rng(seed)
    n = len(sigma)
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return U @ np.diag(sigma) @ V.T


@pytest.mark.parametrize("shape", [(30, 10), (10, 10), (8, 20)])
def test_svd_via_eig_matches_numpy_and_reconstructs(shape):
    A = np.random.default_rng(1).standard_normal(shape)
    res = svd_via_eig(A)
    k = min(shape)
    assert res.U.shape == (shape[0], k) and res.Vt.shape == (k, shape[1])
    np.testing.assert_allclose(res.s, np.linalg.svd(A, compute_uv=False), rtol=1e-10)
    assert np.all(np.diff(res.s) <= 0)
    np.testing.assert_allclose(res.U.T @ res.U, np.eye(k), atol=1e-10)
    np.testing.assert_allclose(res.Vt @ res.Vt.T, np.eye(k), atol=1e-12)
    np.testing.assert_allclose(res.U @ np.diag(res.s) @ res.Vt, A, atol=1e-10)


def test_svd_via_eig_squares_the_condition_number():
    sigma = np.logspace(0, -10, 11)
    A = _with_singular_values(40, sigma)
    s = svd_via_eig(A).s
    rel = np.abs(s - sigma) / sigma
    # A^T A has eigenvalues sigma^2: below sqrt(eps) they drown in rounding
    assert np.all(rel[sigma >= 1e-4] < 1e-6)
    assert rel[-1] > 0.1
    # a backward stable SVD keeps them all
    ref = np.linalg.svd(A, compute_uv=False)
    assert np.all(np.abs(ref - sigma) / sigma < 1e-4)


def test_svd_via_eig_rank_deficient_keeps_orthonormal_u():
    A = _with_singular_values(12, np.array([3.0, 1.0, 0.0, 0.0]), seed=2)
    res = svd_via_eig(A)
    np.testing.assert_allclose(res.s[:2], [3.0, 1.0], rtol=1e-10)
    assert np.all(res.s[2:] < 1e-7)
    np.testing.assert_allclose(res.U.T @ res.U, np.eye(4), atol=1e-10)
    np.testing.assert_allclose(res.U @ np.diag(res.s) @ res.Vt, A, atol=1e-7)


def test_svd_via_eig_rejects_bad_input():
    for bad in (np.ones(3), np.ones((0, 3))):
        with pytest.raises(ValueError):
            svd_via_eig(bad)


def _cloud(n=2000, seed=3):
    rng = np.random.default_rng(seed)
    angle = 0.5
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    X = rng.standard_normal((n, 2)) * [3.0, 0.5] @ R.T + [10.0, -2.0]
    return X, R


def test_pca_finds_the_principal_axes():
    X, R = _cloud()
    res = pca(X)
    np.testing.assert_allclose(res.mean, X.mean(axis=0))
    # first component along the long axis R[:, 0], up to sign
    assert abs(res.components[0] @ R[:, 0]) > 0.999
    np.testing.assert_allclose(res.explained_variance, [9.0, 0.25], rtol=0.1)
    cov = np.cov(X, rowvar=False)
    np.testing.assert_allclose(
        res.explained_variance, np.linalg.eigvalsh(cov)[::-1], rtol=1e-10
    )
    assert res.explained_variance_ratio.sum() == pytest.approx(1.0)


def test_pca_scores_and_reconstruction():
    X = np.random.default_rng(4).standard_normal((50, 6)) @ np.diag(
        [5, 3, 2, 1, 0.5, 0.1]
    )
    full = pca(X)
    np.testing.assert_allclose(
        full.components @ full.components.T, np.eye(6), atol=1e-12
    )
    np.testing.assert_allclose(full.scores, (X - full.mean) @ full.components.T)
    np.testing.assert_allclose(full.scores @ full.components + full.mean, X, atol=1e-10)
    two = pca(X, n_components=2)
    assert two.components.shape == (2, 6) and two.scores.shape == (50, 2)
    np.testing.assert_allclose(two.components, full.components[:2])
    # explained ratio still relative to the total variance
    assert two.explained_variance_ratio.sum() < 1


def test_pca_signs_are_deterministic():
    X, _ = _cloud()
    c = pca(X).components
    for row in c:
        assert row[np.argmax(np.abs(row))] > 0
    np.testing.assert_array_equal(c, pca(X).components)


def test_pca_rejects_bad_input():
    X = np.ones((5, 3))
    for k in (0, 4):
        with pytest.raises(ValueError):
            pca(X, n_components=k)
    with pytest.raises(ValueError):
        pca(np.ones((1, 3)))
    with pytest.raises(ValueError):
        pca(np.ones(4))


def test_svd_via_eig_square_and_half_rank():
    # completing U must work even when few directions are left
    sigma = np.r_[np.linspace(5, 1, 20), np.zeros(20)]
    A = _with_singular_values(40, sigma, seed=8)
    res = svd_via_eig(A)
    np.testing.assert_allclose(res.U.T @ res.U, np.eye(40), atol=1e-10)
    np.testing.assert_allclose(res.U @ np.diag(res.s) @ res.Vt, A, atol=1e-7)


# --- deflation ---------------------------------------------------------------------


def test_deflation_finds_the_largest_eigenpairs_by_modulus():
    A, _ = _sym_with_spectrum([9.0, -7.0, 4.0, 2.0, 1.0, 0.5], seed=30)
    res = deflated_power_iteration(A, 3)
    np.testing.assert_allclose(res.values, [9.0, -7.0, 4.0], rtol=1e-9)
    assert res.vectors.shape == (6, 3)
    np.testing.assert_allclose(res.vectors.T @ res.vectors, np.eye(3), atol=1e-6)
    for lam, v in zip(res.values, res.vectors.T, strict=True):
        assert np.linalg.norm(A @ v - lam * v) < 1e-8 * np.linalg.norm(A)
    assert res.converged


def test_deflation_iterations_follow_the_eigenvalue_ratios():
    # ratios |l2/l1| = 0.5 (fast), |l3/l2| = 0.95 (slow), |l4/l3| = 0.5 (fast)
    A, _ = _sym_with_spectrum([8.0, 4.0, 3.8, 1.9, 0.1], seed=31)
    res = deflated_power_iteration(A, 3)
    fast, slow, fast2 = res.iterations
    assert slow > 5 * fast and slow > 5 * fast2


def test_deflation_all_pairs_rebuild_the_matrix():
    A, _ = _sym_with_spectrum([5.0, 3.0, -2.0, 1.0], seed=32)
    res = deflated_power_iteration(A, 4, tol=1e-14, maxiter=20_000)
    np.testing.assert_allclose(
        res.vectors @ np.diag(res.values) @ res.vectors.T, A, atol=1e-8
    )


def test_deflation_rejects_bad_k_and_non_symmetric():
    A, _ = _sym_with_spectrum([3.0, 2.0, 1.0], seed=33)
    for k in (0, 4):
        with pytest.raises(ValueError):
            deflated_power_iteration(A, k)
    with pytest.raises(ValueError):
        deflated_power_iteration(np.array([[1.0, 2.0], [0.0, 1.0]]), 1)


# --------------------------------------------------------------------------
# Lanczos
# --------------------------------------------------------------------------


def _strakos(n: int = 30, rho: float = 0.9) -> np.ndarray:
    # eigenvalues dense near 0.1, sparse near 100: the classic matrix on
    # which plain Lanczos loses orthogonality (Strakos 1991)
    i = np.arange(n)
    return 0.1 + i / (n - 1) * (100 - 0.1) * rho ** (n - 1 - i)


def _random_symmetric(n: int, seed: int) -> np.ndarray:
    M = np.random.default_rng(seed).standard_normal((n, n))
    return (M + M.T) / 2


def test_lanczos_full_run_gives_the_exact_spectrum() -> None:
    A = _random_symmetric(25, 50)
    res = lanczos(A, 25)
    values, vectors = res.ritz(compute_vectors=True)
    np.testing.assert_allclose(values, np.linalg.eigvalsh(A), atol=1e-10)
    np.testing.assert_allclose(res.Q @ res.Q.T, np.eye(25), atol=1e-13)
    np.testing.assert_allclose(res.Q @ A @ res.Q.T, res.tridiagonal(), atol=1e-12)
    np.testing.assert_allclose(A @ vectors, vectors * values, atol=1e-9)


def test_lanczos_extremal_ritz_values_converge_first() -> None:
    A = _random_symmetric(200, 51)
    exact = np.linalg.eigvalsh(A)
    values, _ = lanczos(A, 60).ritz()
    # 60 of 200 steps: the outermost eigenvalues are already exact,
    # the interior ones are not
    assert values[-1] == pytest.approx(exact[-1], abs=1e-8)
    assert values[0] == pytest.approx(exact[0], abs=1e-8)
    assert np.min(np.abs(exact[100] - values)) > 1e-6


def test_lanczos_beats_power_iteration_on_matrix_free_poisson() -> None:
    P = poisson_2d(30)
    lam_max = P.eigenvalue_bounds()[1]
    values, _ = lanczos(P, 80).ritz()  # n taken from P.n
    assert abs(values[-1] - lam_max) / lam_max < 1e-8
    power = power_iteration(P.to_dense(), tol=1e-10, maxiter=500)
    assert abs(power.value - lam_max) / lam_max > 1e-6  # 500 steps not enough


def test_plain_lanczos_produces_ghost_eigenvalues() -> None:
    A = np.diag(_strakos())
    plain = lanczos(A, 80, reorthogonalize=False)
    ritz_plain, _ = plain.ritz()
    ritz_full, _ = lanczos(A, 30).ritz()
    # 80 steps on a 30 x 30 matrix: the plain recurrence keeps finding the
    # largest eigenvalue again and again, and Q is far from orthonormal
    assert np.sum(np.abs(ritz_plain - 100) < 1e-6) >= 3
    q = plain.Q[:30]
    assert np.max(np.abs(q @ q.T - np.eye(30))) > 0.1
    np.testing.assert_allclose(ritz_full, _strakos(), atol=1e-8)


def test_lanczos_stops_on_invariant_subspace_and_rejects_bad_input() -> None:
    A = np.diag([1.0, 2.0, 3.0, 4.0])
    res = lanczos(A, 4, x0=[1.0, 1.0, 0.0, 0.0])  # spans only e1, e2
    assert res.steps == 2
    np.testing.assert_allclose(res.ritz()[0], [1.0, 2.0])
    with pytest.raises(ValueError):
        lanczos(np.array([[1.0, 2.0], [0.0, 1.0]]), 2)  # not symmetric
    with pytest.raises(ValueError):
        lanczos(A, 0)
    assert lanczos(A, 9).steps == 4  # reorthogonalised: at most n steps
    with pytest.raises(ValueError):
        lanczos(lambda v: v, 3)  # function without n
    assert lanczos(lambda v: 2 * v, 1, n=3).alpha[0] == pytest.approx(2.0)


# ---- randomized SVD -------------------------------------------------------------


def _decaying_matrix(m=300, n=200, seed=0):
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = 1 / np.arange(1, n + 1)
    return U @ np.diag(s) @ V.T, s


def test_randomized_range_meets_the_halko_martinsson_tropp_bound() -> None:
    from numprog.part1.ch07_eigenvalues.eigen import randomized_range

    A, s = _decaying_matrix()
    k, p = 10, 10
    errs = [
        np.linalg.norm(A - (Q := randomized_range(A, k + p, 0, seed)) @ (Q.T @ A))
        for seed in range(30)
    ]
    bound = np.sqrt(1 + k / (p - 1)) * np.sqrt(np.sum(s[k:] ** 2))
    assert np.mean(errs) <= bound
    Q = randomized_range(A, k + p, 0, 0)
    np.testing.assert_allclose(Q.T @ Q, np.eye(k + p), atol=1e-12)


def test_randomized_svd_power_iterations_sharpen_the_result() -> None:
    from numprog.part1.ch07_eigenvalues.eigen import randomized_svd

    A, s = _decaying_matrix()
    k = 10
    best = np.sqrt(np.sum(s[k:] ** 2))  # Eckart-Young
    errs = []
    for q in (0, 1, 2):
        r = randomized_svd(A, k, power_iters=q)
        errs.append(np.linalg.norm(A - r.U @ np.diag(r.s) @ r.Vt))
    assert errs[0] > errs[1] > errs[2] >= best * (1 - 1e-12)
    assert errs[2] < 1.01 * best
    r = randomized_svd(A, k, power_iters=2)
    np.testing.assert_allclose(r.s, s[:k], rtol=2e-3)
    with pytest.raises(ValueError):
        randomized_svd(A, 195)


# --- regressions from the Part 1 audit ---


def test_qr_iteration_eigenvectors_orthonormal_for_rank_one() -> None:
    v = np.array([0, -1, 1, 1, 2, 0, 1, 1, 0, -2, 0, -2, -2, -1, 2, -1.0])
    A = np.outer(v, v)  # eigenvalues v.v (once) and 0 (15 times)
    for tridiagonalize in (True, False):
        res = qr_iteration(A, compute_vectors=True, tridiagonalize=tridiagonalize)
        assert res.converged
        V = res.eigenvectors
        np.testing.assert_allclose(V.T @ V, np.eye(16), atol=1e-12)
        np.testing.assert_allclose(V @ np.diag(res.eigenvalues) @ V.T, A, atol=1e-12)
        expected = np.zeros(16)
        expected[-1] = v @ v
        np.testing.assert_allclose(res.eigenvalues, expected, atol=1e-12)


def test_givens_rotation_is_a_rotation_for_subnormal_input() -> None:
    for a, b in [(1e-323, 5e-324), (-5.4e-319, -3.5e-321), (3.0, 4.0)]:
        c, s = givens_rotation(a, b)
        assert c * c + s * s == pytest.approx(1.0, abs=1e-15)
        # rounding of the products: a few ulps, at least the subnormal spacing
        assert abs(-s * a + c * b) <= 4e-16 * max(abs(a), abs(b)) + 1e-322


def test_randomized_svd_of_exactly_low_rank_matrix() -> None:
    from numprog.part1.ch07_eigenvalues.eigen import randomized_range, randomized_svd

    A = np.diag([1.0, 1.0] + [0.0] * 10)
    Q = randomized_range(A, 6)
    assert Q.shape == (12, 6)
    np.testing.assert_allclose(Q.T @ Q, np.eye(6), atol=1e-12)
    res = randomized_svd(A, 3, oversample=3)
    np.testing.assert_allclose(res.s, [1.0, 1.0, 0.0], atol=1e-12)
    # a 3 x 3 block in a 30 x 20 zero matrix: singular values from NumPy
    rng = np.random.default_rng(2)
    B = np.zeros((30, 20))
    B[:3, :3] = rng.standard_normal((3, 3))
    res = randomized_svd(B, 3, oversample=4)
    np.testing.assert_allclose(
        res.s, np.linalg.svd(B, compute_uv=False)[:3], rtol=1e-10
    )
    # rank one and zero: shapes as documented, no error
    e1 = np.zeros((20, 20))
    e1[0, 0] = 1.0
    res = randomized_svd(e1, 3)
    assert res.U.shape == (20, 3) and res.s.shape == (3,)
    np.testing.assert_allclose(res.s, [1.0, 0.0, 0.0], atol=1e-12)
    res = randomized_svd(np.zeros((20, 20)), 3)
    np.testing.assert_allclose(res.s, 0.0, atol=0)


def test_deflation_with_a_zero_eigenvalue() -> None:
    A, _ = _sym_with_spectrum([3.0, 2.0, 0.0])
    res = deflated_power_iteration(A, 3)
    np.testing.assert_allclose(res.values, [3.0, 2.0, 0.0], atol=1e-12)
    V = res.vectors
    np.testing.assert_allclose(V.T @ V, np.eye(3), atol=1e-10)
    for j in range(3):
        r = A @ V[:, j] - res.values[j] * V[:, j]
        assert np.linalg.norm(r) <= 1e-10 * np.linalg.norm(A)
    for small in (1e-13, 1e-9):  # below and above the tolerance
        A, _ = _sym_with_spectrum([3.0, 2.0, small, 0.0], seed=1)
        res = deflated_power_iteration(A, 4)
        for j in range(4):
            r = A @ res.vectors[:, j] - res.values[j] * res.vectors[:, j]
            assert np.linalg.norm(r) <= 1e-10 * np.linalg.norm(A)


@pytest.mark.parametrize("as_array", [False, True])
def test_symmetric_solvers_reject_complex_and_non_finite_input(as_array: bool) -> None:
    H = [[2, 1j], [-1j, 2]]  # Hermitian, eigenvalues 1 and 3
    bad = [H, [[1.0, np.inf], [np.inf, 1.0]], [[np.nan, 0.0], [0.0, 1.0]]]
    for A in bad:
        A = np.array(A) if as_array else A
        for solver in (qr_iteration, power_iteration, rayleigh_quotient_iteration):
            with pytest.raises(ValueError):
                solver(A)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_full_matrix_qr_iteration_does_not_stall_on_a_zero_shift(n: int) -> None:
    A = np.fliplr(np.eye(n))  # eigenvalues +-1; the trailing 2 x 2 block gives mu = 0
    res = qr_iteration(A, tridiagonalize=False, compute_vectors=True)
    assert res.converged and res.iterations < 100
    np.testing.assert_allclose(res.eigenvalues, np.linalg.eigvalsh(A), atol=1e-12)
    V = res.eigenvectors
    np.testing.assert_allclose(V @ np.diag(res.eigenvalues) @ V.T, A, atol=1e-12)
    A = np.array([[0.0, 0, -1], [0, 1, 0], [-1, 0, 0]])
    res = qr_iteration(A, tridiagonalize=False)
    assert res.converged
    np.testing.assert_allclose(res.eigenvalues, np.linalg.eigvalsh(A), atol=1e-12)


# --- regressions from the public-release audit ---


@pytest.mark.parametrize("k", [3, 4])
def test_deflation_finds_every_copy_of_a_repeated_eigenvalue(k: int) -> None:
    # the same start vector for every pair has no component left in the
    # eigenspace of 2 after the first copy: it used to return 5, 2, -1
    A, _ = _sym_with_spectrum([5.0, 2.0, 2.0, -1.0], seed=0)
    res = deflated_power_iteration(A, k)
    assert res.converged
    np.testing.assert_allclose(res.values, [5.0, 2.0, 2.0, -1.0][:k], atol=1e-9)
    V = res.vectors
    np.testing.assert_allclose(V.T @ V, np.eye(k), atol=1e-8)
    assert np.linalg.norm(A @ V - V * res.values) <= 1e-9 * np.linalg.norm(A)
    # decreasing modulus, as documented
    assert np.all(np.diff(np.abs(res.values)) <= 1e-9)


@pytest.mark.parametrize("c", [1.0, -2.5])
@pytest.mark.parametrize("n", [3, 4, 5])
def test_deflation_of_a_multiple_of_the_identity(c: float, n: int) -> None:
    # every vector is an eigenvector; the projected start vector used to
    # be exactly 0 for n = 4 and 5 and raised
    res = deflated_power_iteration(c * np.eye(n), n)
    assert res.converged
    np.testing.assert_allclose(res.values, np.full(n, c), rtol=1e-14)
    np.testing.assert_allclose(res.vectors.T @ res.vectors, np.eye(n), atol=1e-12)


def _scaled_problem(power: int):
    """2^power B for a symmetric B with known spectrum, and that spectrum
    times 2^power (exact: only the exponents change)."""
    spectrum = np.array([3.0, -2.0, 1.5, 0.75, -0.5, 0.25])
    B, _ = _sym_with_spectrum(spectrum, seed=11)
    return np.ldexp(B, power), np.sort(np.ldexp(spectrum, power))


# 2^530 ~ 3.5e159: ||A||_F overflows; 2^-1000 ~ 9e-302: products underflow
SCALES = [530, -1000]


@pytest.mark.parametrize("power", SCALES)
def test_qr_iteration_at_extreme_scales(power: int) -> None:
    A, lam = _scaled_problem(power)
    res = qr_iteration(A, compute_vectors=True)
    assert res.converged and res.iterations > 0
    np.testing.assert_allclose(res.eigenvalues, lam, rtol=1e-12)
    V = res.eigenvectors
    np.testing.assert_allclose(V.T @ V, np.eye(6), atol=1e-12)


@pytest.mark.parametrize("power", SCALES)
def test_power_iteration_at_extreme_scales(power: int) -> None:
    A, lam = _scaled_problem(power)
    res = power_iteration(A)
    assert res.converged
    assert res.value == pytest.approx(lam[-1], rel=1e-10, abs=0)  # 3 * 2^power
    assert np.all(np.isfinite(res.values))
    res = power_iteration(A, shift=lam[-1])  # farthest from the top: -2
    assert res.converged and res.value == pytest.approx(lam[0], rel=1e-10, abs=0)


@pytest.mark.parametrize("power", SCALES)
def test_inverse_iteration_at_extreme_scales(power: int) -> None:
    A, lam = _scaled_problem(power)
    for target in lam:
        res = inverse_iteration(A, target + 0.1 * np.ldexp(1.0, power))
        assert res.converged and res.value == pytest.approx(target, rel=1e-12, abs=0)


@pytest.mark.parametrize("power", SCALES)
def test_rayleigh_quotient_iteration_at_extreme_scales(power: int) -> None:
    A, lam = _scaled_problem(power)
    res = rayleigh_quotient_iteration(A)
    assert res.converged
    assert np.min(np.abs(lam - res.value)) <= 1e-12 * np.ldexp(1.0, power)


@pytest.mark.parametrize("power", SCALES)
def test_deflated_power_iteration_at_extreme_scales(power: int) -> None:
    A, lam = _scaled_problem(power)
    res = deflated_power_iteration(A, 6)
    assert res.converged
    np.testing.assert_allclose(np.sort(res.values), lam, rtol=1e-9)


def _scaled_data(power: int):
    B = np.random.default_rng(12).standard_normal((9, 5))
    return B, np.ldexp(B, power)


@pytest.mark.parametrize("power", SCALES)
def test_svd_via_eig_at_extreme_scales(power: int) -> None:
    B, A = _scaled_data(power)
    s_ref = np.ldexp(np.linalg.svd(B, compute_uv=False), power)
    np.testing.assert_allclose(svd_via_eig(A).s, s_ref, rtol=1e-10)
    np.testing.assert_allclose(svd_via_eig(A.T).s, s_ref, rtol=1e-10)


@pytest.mark.parametrize("power", SCALES)
def test_randomized_svd_at_extreme_scales(power: int) -> None:
    from numprog.part1.ch07_eigenvalues.eigen import randomized_svd

    B, A = _scaled_data(power)
    s_ref = np.ldexp(np.linalg.svd(B, compute_uv=False), power)
    r = randomized_svd(A, 2, oversample=3, power_iters=2)
    np.testing.assert_allclose(r.s, s_ref[:2], rtol=1e-8)


@pytest.mark.parametrize("power", SCALES)
def test_pca_at_extreme_scales(power: int) -> None:
    # the variances themselves leave the double range at these scales
    # (s^2), but directions and ratios do not depend on the scale
    B, A = _scaled_data(power)
    ref = np.linalg.eigh(np.cov(B, rowvar=False))
    order = np.argsort(ref[0])[::-1]
    res = pca(A)
    for v, w in zip(res.components, ref[1][:, order].T, strict=True):
        _same_up_to_sign(v, w, 1e-10)
    np.testing.assert_allclose(
        res.explained_variance_ratio, ref[0][order] / ref[0].sum(), rtol=1e-10
    )
    np.testing.assert_allclose(
        res.scores,
        np.ldexp((B - B.mean(axis=0)) @ res.components.T, power),
        rtol=1e-10,
        atol=0,
    )


def test_inverse_iteration_moves_the_shift_past_a_cluster() -> None:
    # nine eigenvalues on consecutive doubles 1, 1 + eps, ..., 1 + 8 eps:
    # mu = 1 is an exact zero pivot, and the first move (eps ||A||_F = 3 eps)
    # lands on the next eigenvalue 1 + 3 eps, a second zero pivot
    eps = np.finfo(np.float64).eps
    d = 1.0 + eps * np.arange(9)
    A = np.diag(d)
    res = inverse_iteration(A, 1.0)
    assert res.converged
    assert d[0] <= res.value <= d[-1]
    assert np.linalg.norm(A @ res.vector - res.value * res.vector) <= 1e-14
    # one zero pivot only: unchanged behaviour
    res = inverse_iteration(np.diag([1.0, 2.0]), 1.0)
    assert res.converged and res.value == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("mu", [np.nan, np.inf, -np.inf])
def test_inverse_iteration_rejects_a_non_finite_shift(mu: float) -> None:
    with pytest.raises(ValueError, match="mu"):
        inverse_iteration(np.diag([1.0, 2.0]), mu)


def test_randomized_svd_rejects_a_negative_oversample() -> None:
    from numprog.part1.ch07_eigenvalues.eigen import randomized_svd

    A = np.random.default_rng(13).standard_normal((20, 15))
    with pytest.raises(ValueError, match="oversample"):
        randomized_svd(A, 3, oversample=-2)
    assert randomized_svd(A, 3, oversample=0).s.shape == (3,)


def _complex_cases():
    from numprog.part1.ch07_eigenvalues.eigen import randomized_range, randomized_svd

    Z = [[1j, 0.0], [0.0, 2.0]]
    return [
        ("A", lambda z: givens_qr(z)),
        ("adjacency", lambda z: pagerank(z)),
        ("A", lambda z: svd_via_eig(z)),
        ("A", lambda z: randomized_range(z, 1)),
        ("A", lambda z: randomized_svd(z, 1, oversample=0)),
        ("X", lambda z: pca(z)),
        ("x0", lambda z: power_iteration(np.eye(2), x0=z[0])),
        ("x0", lambda z: inverse_iteration(np.diag([1.0, 2.0]), 0.5, x0=z[0])),
        ("x0", lambda z: lanczos(np.eye(2), 1, x0=z[0])),
    ], Z


@pytest.mark.parametrize("case", range(9))
@pytest.mark.parametrize("as_array", [False, True])
def test_routines_reject_complex_input_by_name(case: int, as_array: bool) -> None:
    # a float64 copy used to drop the imaginary part with only a warning
    cases, Z = _complex_cases()
    name, call = cases[case]
    with pytest.raises(ValueError, match=f"^{name} must be real"):
        call(np.array(Z) if as_array else Z)


def test_wilkinson_shift_is_the_eigenvalue_nearer_to_c() -> None:
    from numprog.part1.ch07_eigenvalues.eigen import _wilkinson_shift

    # [[1, 1], [1, 3]] has eigenvalues 2 -+ sqrt(2); 2 + sqrt(2) is nearer to 3
    assert _wilkinson_shift(1.0, 1.0, 3.0) == pytest.approx(2 + np.sqrt(2), rel=1e-15)
    rng = np.random.default_rng(14)
    for a, b, c in rng.standard_normal((50, 3)):
        ev = np.linalg.eigvalsh([[a, b], [b, c]])
        near = ev[np.argmin(np.abs(ev - c))]
        assert _wilkinson_shift(a, b, c) == pytest.approx(near, abs=1e-14)


def test_wilkinson_shift_needs_about_two_steps_per_eigenvalue() -> None:
    # the right shift: about 2.2 n steps; the eigenvalue farther from b_mm
    # as the shift would need about 5 n
    n = 50
    for seed in range(3):
        M = np.random.default_rng(seed).standard_normal((n, n))
        res = qr_iteration(M + M.T)
        assert res.converged and res.iterations <= 3 * n, (seed, res.iterations)


def test_lanczos_vectors_are_rows_of_q() -> None:
    # the documented relations T = Q A Q^T and A Q^T = Q^T T + beta_k q e_k^T
    M = np.random.default_rng(15).standard_normal((30, 30))
    A = M + M.T
    res = lanczos(A, 8)
    Q, T = res.Q, res.tridiagonal()
    assert Q.shape == (8, 30)
    np.testing.assert_allclose(Q @ A @ Q.T, T, atol=1e-12)
    R = A @ Q.T - Q.T @ T  # beta_k q_{k+1} e_k^T: only the last column
    assert np.linalg.norm(R[:, :-1]) <= 1e-12 * np.linalg.norm(A)
    assert np.linalg.norm(R[:, -1]) > 1e-3
