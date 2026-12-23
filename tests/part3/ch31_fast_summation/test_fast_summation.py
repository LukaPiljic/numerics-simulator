"""Tests for numprog.part3.ch31_fast_summation.fast_summation (chapter 31)."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from numprog import viz
from numprog.part1.ch06_iterative_methods import iterative as it
from numprog.part3.ch12_particles import particles as pt
from numprog.part3.ch31_fast_summation import fast_summation as fs


def _rbf(X, Y):
    """Gaussian kernel exp(-r^2 / 2) with length scale 0.5."""
    return np.exp(-0.5 * (cdist(X, Y) / 0.5) ** 2)


def _matern32(X, Y):
    """Matern-3/2 kernel (1 + sqrt3 r) exp(-sqrt3 r) with length scale 0.2."""
    r = np.sqrt(3) * cdist(X, Y) / 0.2
    return (1 + r) * np.exp(-r)


def _charges(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, 2)), rng.standard_normal(n)


def _reference(X, q):
    """u_i = sum_{j != i} q_j log|x_i - x_j| with SciPy distances."""
    R = cdist(X, X)
    np.fill_diagonal(R, 1.0)  # log 1 = 0 drops the self term
    return np.log(R) @ q


# --------------------------------------------------------------------------
# Box lists
# --------------------------------------------------------------------------


def test_interaction_list_sizes() -> None:
    assert len(fs.interaction_list(3, 4, 3)) == 27  # interior box
    assert len(fs.interaction_list(0, 0, 2)) == 12  # corner: 16 boxes - 4 near
    assert len(fs.interaction_list(0, 0, 3)) == 12
    assert len(fs.interaction_list(0, 1, 1)) == 0  # no far field on level 1
    assert len(fs.near_neighbors(5, 5, 4)) == 9
    assert len(fs.near_neighbors(0, 0, 4)) == 4


def test_interaction_list_is_well_separated_and_symmetric() -> None:
    lev = 3
    n = 2**lev
    pairs = set()
    for r in range(n):
        for c in range(n):
            il = fs.interaction_list(r, c, lev)
            # never a neighbour, always a child of the parent's neighbours
            assert np.all(np.maximum(abs(il[:, 0] - r), abs(il[:, 1] - c)) >= 2)
            assert np.all(np.maximum(abs(il[:, 0] // 2 - r // 2),
                                     abs(il[:, 1] // 2 - c // 2)) <= 1)  # fmt: skip
            pairs |= {(r, c, int(a), int(b)) for a, b in il}
    assert all((a, b, r, c) in pairs for r, c, a, b in pairs)


def test_box_validation() -> None:
    with pytest.raises(ValueError, match="outside"):
        fs.interaction_list(4, 0, 2)
    with pytest.raises(ValueError, match="level"):
        fs.near_neighbors(0, 0, 11)


# --------------------------------------------------------------------------
# Translations
# --------------------------------------------------------------------------


def test_m2m_and_l2l_are_exact_shifts() -> None:
    rng = np.random.default_rng(1)
    p = 12
    # charges in the child box (centre offset z0, half the side of the parent)
    z0 = complex(0.25, -0.25)
    zc = rng.uniform(-0.5, 0.5, 20) + 1j * rng.uniform(-0.5, 0.5, 20)  # child sides
    q = rng.standard_normal(20)
    a_child = fs.p2m_coefficients(zc, q, p)
    a_parent = fs.p2m_coefficients(z0 + 0.5 * zc, q, p)  # in parent sides
    np.testing.assert_allclose(fs.m2m_matrix(z0, p) @ a_child, a_parent, atol=1e-12)
    # a local expansion (a polynomial) moved to another centre is unchanged
    b = rng.standard_normal(p + 1) + 1j * rng.standard_normal(p + 1)
    w = rng.uniform(-0.25, 0.25, 7) + 1j * rng.uniform(-0.25, 0.25, 7)  # child sides
    zp = -z0  # parent centre - child centre, parent sides
    parent_val = np.polyval(b[::-1], 0.5 * w - zp)  # (z - z_parent) / h_parent
    child_val = np.polyval((fs.l2l_matrix(zp, p) @ b)[::-1], w)
    np.testing.assert_allclose(child_val, parent_val, rtol=1e-11)


def test_m2l_error_falls_geometrically() -> None:
    rng = np.random.default_rng(2)
    zs = rng.uniform(-0.5, 0.5, 30) + 1j * rng.uniform(-0.5, 0.5, 30)
    q = rng.standard_normal(30)
    z0 = complex(2.0, 1.0)  # source centre, target centre at 0
    zt = rng.uniform(-0.5, 0.5, 10) + 1j * rng.uniform(-0.5, 0.5, 10)
    exact = np.log(np.abs(zt[:, None] - (z0 + zs)[None, :])) @ q
    errs = []
    ps = list(range(2, 21, 3))
    for p in ps:
        b = fs.m2l_matrix(z0, p) @ fs.p2m_coefficients(zs, q, p)
        approx = np.real(np.polyval(b[::-1], zt))
        errs.append(np.max(np.abs(approx - exact)))
    rate = np.exp(np.polyfit(ps, np.log(errs), 1)[0])
    # source radius r = sqrt2/2, target radius r, distance d = sqrt5: r / (d - r)
    r = np.sqrt(2) / 2
    assert rate < r / (np.sqrt(5) - r) + 0.05


def test_m2l_error_stays_below_the_bound() -> None:
    # sources and targets anywhere in the discs around two boxes 2 sides apart
    rng = np.random.default_rng(13)
    c = np.sqrt(2) / (4 - np.sqrt(2))
    r = np.sqrt(2) / 2
    ang = 2 * np.pi * rng.random((2, 60))
    rad = r * np.sqrt(rng.random((2, 60)))
    rad[:, :20] = r  # on the rims, and the two closest points
    ang[:, 0] = np.pi, 0.0
    zs, zt = rad * np.exp(1j * ang)
    for q in (np.ones(60), rng.standard_normal(60), np.eye(60)[0]):
        exact = np.log(np.abs(zt[:, None] - (2.0 + zs)[None, :])) @ q
        for p in range(1, 21):
            b = fs.m2l_matrix(complex(2.0), p) @ fs.p2m_coefficients(zs, q, p)
            err = np.max(np.abs(np.real(np.polyval(b[::-1], zt)) - exact))
            assert err <= 1.3 * c**p * np.abs(q).sum()


# --------------------------------------------------------------------------
# FMM
# --------------------------------------------------------------------------


def test_fmm_matches_direct_sum() -> None:
    X, q = _charges(1500)
    ref = _reference(X, q)
    r = fs.fmm_potential(X, q, p_order=20, levels=3)
    assert np.max(np.abs(r.potential - ref)) < 1e-8 * np.max(np.abs(ref))
    np.testing.assert_allclose(fs.log_potential_direct(X, q), ref, atol=1e-10)
    # every pair is either summed directly or reaches the target via M2L
    assert r.p2p < len(X) * (len(X) - 1)
    assert r.p2m == r.l2p == len(X)


@pytest.mark.parametrize(("n", "levels"), [(2000, 5), (300, 6)])
def test_fmm_is_accurate_on_deep_trees_with_empty_boxes(n, levels) -> None:
    # many M2M / L2L hops and mostly empty leaves (300 points on 4096 leaves)
    X, q = _charges(n, seed=12)
    ref = _reference(X, q)
    r = fs.fmm_potential(X, q, p_order=12, levels=levels)
    assert np.linalg.norm(r.potential - ref) < 1e-6 * np.linalg.norm(ref)
    assert r.m2l > 0 and r.l2l > 0


def test_fmm_error_decays_geometrically_in_p() -> None:
    X, q = _charges(1200, seed=3)
    ref = _reference(X, q)
    ps = list(range(2, 17, 2))
    errs = [np.linalg.norm(fs.fmm_potential(X, q, p, 3).potential - ref) for p in ps]
    errs = np.array(errs) / np.linalg.norm(ref)
    slope = np.polyfit(ps, np.log(errs), 1)[0]
    # bound (sqrt2 / (4 - sqrt2))^p = 0.55^p; random charges give about 0.34^p
    assert 0.25 < np.exp(slope) < 0.45
    assert np.all(np.diff(errs) < 0)


def test_coincident_particles_contribute_zero_to_each_other() -> None:
    X, q = _charges(400, seed=14)
    X[7] = X[3]
    R = cdist(X, X)
    R[R == 0] = 1.0  # log 1 = 0 drops the self terms and the coincident pair
    ref = np.log(R) @ q
    np.testing.assert_allclose(fs.log_potential_direct(X, q), ref, atol=1e-10)
    u = fs.fmm_potential(X, q, p_order=20, levels=3).potential
    np.testing.assert_allclose(u, ref, atol=1e-8 * np.abs(ref).max())


def test_operation_counts_fmm_linear_bh_nlogn_far_below_direct() -> None:
    rng = np.random.default_rng(4)
    Ns = [1024, 4096, 16384]
    fmm, bh = [], []
    for N in Ns:
        X, q = rng.random((N, 2)), rng.standard_normal(N)
        r = fs.fmm_potential(X, q, p_order=8, levels=fs.default_levels(N))
        fmm.append(r.work)
        bh.append(pt.barnes_hut_forces(X, theta=0.5)[1])
    direct = [N * (N - 1) for N in Ns]
    e_fmm = viz.empirical_order(Ns, fmm)
    e_bh = viz.empirical_order(Ns, bh)
    assert 0.9 < e_fmm < 1.12
    assert e_bh > e_fmm + 0.05
    assert fmm[-1] < direct[-1] / 20  # direct sum: N (N - 1) kernel entries


def test_fmm_high_order_on_level_two_matches_direct() -> None:
    # levels = 2 with p = 30: the truncation error is below roundoff
    X, q = _charges(300, seed=5)
    r = fs.fmm_potential(X, q, p_order=30, levels=2)
    np.testing.assert_allclose(r.potential, _reference(X, q), atol=1e-9)
    assert fs.default_levels(10) == 2 and fs.default_levels(16 * 4**5) == 5


def test_fmm_validation() -> None:
    X, q = _charges(20)
    with pytest.raises(ValueError, match="x must"):
        fs.fmm_potential(X + 1.0, q)
    with pytest.raises(ValueError, match="q must"):
        fs.fmm_potential(X, q[:5])
    with pytest.raises(ValueError, match="p_order"):
        fs.fmm_potential(X, q, p_order=0)
    with pytest.raises(ValueError, match="levels"):
        fs.fmm_potential(X, q, levels=1)
    # inputs are not modified
    X0, q0 = X.copy(), q.copy()
    fs.fmm_potential(X, q, 4, 2)
    assert np.array_equal(X, X0) and np.array_equal(q, q0)


# --------------------------------------------------------------------------
# ACA
# --------------------------------------------------------------------------


def _clusters(seed=6):
    rng = np.random.default_rng(seed)
    return rng.random((300, 2)) * 0.3, rng.random((400, 2)) * 0.3 + [0.6, 0.0]


def test_aca_rank_grows_like_log_one_over_tol() -> None:
    S, T = _clusters()
    A = cdist(S, T)
    A = np.log(A)
    s = np.linalg.svd(A, compute_uv=False)
    tols = 10.0 ** -np.arange(2, 12, 2)
    ranks = []
    for tol in tols:
        B = fs.aca(fs.log_kernel, S, T, tol)
        err = np.linalg.norm(B.to_dense() - A) / np.linalg.norm(A)
        assert err < 10 * tol
        # close to the optimal (SVD) rank, and only k (m + n) entries used
        assert B.rank <= np.sum(s > tol * s[0]) + 5
        assert B.evaluations == B.rank * (300 + 400)
        ranks.append(B.rank)
    x = np.log(1 / tols)
    slope, icpt = np.polyfit(x, ranks, 1)
    assert slope > 0
    assert np.max(np.abs(np.polyval([slope, icpt], x) - ranks)) <= 2  # linear


def test_aca_on_dense_matrix_and_smooth_kernel() -> None:
    S, T = _clusters(7)
    A = _rbf(S, T)
    B1 = fs.aca(_rbf, S, T, 1e-8)
    B2 = fs.aca(A, tol=1e-8)
    for B in (B1, B2):
        assert np.linalg.norm(B.to_dense() - A) < 1e-6 * np.linalg.norm(A)
    x = np.random.default_rng(0).standard_normal(400)
    np.testing.assert_allclose(B1.matvec(x), A @ x, atol=1e-6 * np.linalg.norm(A))
    # an exactly rank-3 matrix is recovered after 3 crosses
    rng = np.random.default_rng(8)
    R = rng.standard_normal((50, 3)) @ rng.standard_normal((3, 40))
    B = fs.aca(R, tol=1e-12)
    assert B.rank == 3
    np.testing.assert_allclose(B.to_dense(), R, atol=1e-10)


def test_aca_tolerance_is_relative() -> None:
    S, T = _clusters()
    A = np.log(cdist(S, T))
    rank = fs.aca(A, tol=1e-6).rank
    for scale in (1e6, 1e-10, 1e-13, 1e-16):
        B = fs.aca(scale * A, tol=1e-6)
        assert B.rank == rank
        assert np.linalg.norm(B.to_dense() / scale - A) < 1e-5 * np.linalg.norm(A)
    assert fs.aca(np.zeros((5, 4))).rank == 0


def test_aca_validation() -> None:
    S, T = _clusters()
    with pytest.raises(ValueError, match="tol"):
        fs.aca(fs.log_kernel, S, T, tol=0.0)
    with pytest.raises(ValueError, match="rows and cols"):
        fs.aca(fs.log_kernel, S)
    with pytest.raises(ValueError, match="max_rank"):
        fs.aca(np.ones((3, 3)), max_rank=0)


# --------------------------------------------------------------------------
# HODLR and H-matrices
# --------------------------------------------------------------------------


def test_hodlr_storage_grows_like_n_log_n() -> None:
    Ns = [256, 1024, 4096]
    storage = []
    for N in Ns:
        x = (np.arange(N) + 0.5) / N
        H = fs.hodlr(fs.log_kernel, leaf=32, tol=1e-8, points=x)
        storage.append(H.storage)
    assert storage[-1] < Ns[-1] ** 2 / 10
    nlogn = [N * np.log2(N) for N in Ns]
    # ranks of adjacent 1D blocks grow only slowly (log of the size)
    assert viz.empirical_order(nlogn, storage) == pytest.approx(1.0, abs=0.15)
    assert viz.empirical_order(Ns, storage) < 1.35


def test_hodlr_matvec_agrees_with_dense() -> None:
    rng = np.random.default_rng(9)
    N, tol = 1024, 1e-8
    x = rng.random(N)
    A = np.log(np.abs(x[:, None] - x[None, :]) + np.eye(N))  # log 1 = 0 diagonal
    H = fs.hodlr(fs.log_kernel, leaf=32, tol=tol, points=x)
    v = rng.standard_normal(N)
    depth = np.log2(N / 32)
    err = np.linalg.norm(H(v) - A @ v) / (np.linalg.norm(A) * np.linalg.norm(v))
    assert err < 10 * depth * tol
    np.testing.assert_allclose(H.to_dense(), A, atol=1e-5)
    np.testing.assert_allclose(H.diagonal(), np.diag(A), atol=0)
    # a dense input in a scrambled order gives the same operator
    H2 = fs.hodlr(A, leaf=32, tol=tol, points=x)
    np.testing.assert_allclose(H2(v), A @ v, atol=1e-5)
    b = H.blocks()
    covered = np.sum((b[:, 1] - b[:, 0]) * (b[:, 3] - b[:, 2]))
    assert covered == N * N  # the blocks tile the matrix


def test_hodlr_operator_solves_with_cg() -> None:
    rng = np.random.default_rng(10)
    x = np.sort(rng.random(400))
    A = _matern32(x[:, None], x[:, None]) + 1e-2 * np.eye(400)
    H = fs.hodlr(A, leaf=25, tol=1e-10)
    b = rng.standard_normal(400)
    res = it.cg(H.as_operator(), b, tol=1e-10, maxiter=2000)
    assert res.converged
    np.testing.assert_allclose(res.x, np.linalg.solve(A, b), rtol=1e-5, atol=1e-6)


def test_h_matrix_keeps_ranks_bounded_in_2d() -> None:
    rng = np.random.default_rng(11)
    tol = 1e-6
    hod, hm = [], []
    for N in (512, 2048):
        X = rng.random((N, 2))
        hod.append(fs.hodlr(fs.log_kernel, 32, tol, points=X).max_rank)
        H = fs.h_matrix(fs.log_kernel, X, leaf=32, eta=1.0, tol=tol)
        hm.append(H.max_rank)
    # HODLR ranks grow ~ sqrt(N) in 2D (the interface is a curve)
    assert hod[1] > 1.25 * hod[0]
    assert hm[1] <= hm[0] + 3
    assert hm[1] < hod[1] / 2
    A = fs.log_kernel(X, X)
    v = rng.standard_normal(len(X))
    err = np.linalg.norm(H(v) - A @ v) / (np.linalg.norm(A) * np.linalg.norm(v))
    assert err < 100 * tol


def test_hierarchical_validation() -> None:
    with pytest.raises(ValueError, match="points"):
        fs.hodlr(fs.log_kernel)
    with pytest.raises(ValueError, match="square"):
        fs.hodlr(np.ones((3, 4)))
    with pytest.raises(ValueError, match="leaf"):
        fs.hodlr(np.eye(4), leaf=0)
    with pytest.raises(ValueError, match="eta"):
        fs.h_matrix(fs.log_kernel, np.random.default_rng(0).random((10, 2)), eta=0)
    H = fs.hodlr(np.eye(8), leaf=2)
    with pytest.raises(ValueError, match="x must"):
        H(np.ones(3))
