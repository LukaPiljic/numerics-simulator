"""Tests for numprog.part3.ch18_sparse_hpc_linalg.dense_blocked (chapter 18)."""

from math import log2

import numpy as np
import pytest
import scipy.linalg as sla

from numprog import viz
from numprog.part1.ch04_direct_solvers.linear_direct import lu_partial_pivot
from numprog.part3.ch18_sparse_hpc_linalg import dense_blocked as db


def _fix_signs(R: np.ndarray) -> np.ndarray:
    return R * np.sign(np.diag(R))[:, None]


# --------------------------------------------------------------------------
# Blocked LU
# --------------------------------------------------------------------------


@pytest.mark.parametrize("b", [1, 3, 8, 16, 37, 100])
def test_lu_blocked_matches_unblocked_partial_pivoting(b: int) -> None:
    A = np.random.default_rng(0).standard_normal((37, 37))
    A0 = A.copy()
    P, L, R = lu_partial_pivot(A)
    res = db.lu_blocked(A, b)
    np.testing.assert_array_equal(A, A0)  # input untouched
    np.testing.assert_array_equal(res.P, P)  # the same pivots
    np.testing.assert_allclose(res.L, L, atol=1e-12)
    np.testing.assert_allclose(res.R, R, atol=1e-11)
    # against SciPy: A = P_s L R, so P_s = P^T
    Ps, Ls, Rs = sla.lu(A)
    np.testing.assert_array_equal(res.P.T, Ps)
    np.testing.assert_allclose(res.L, Ls, atol=1e-12)
    np.testing.assert_allclose(res.R, Rs, atol=1e-11)


def test_lu_blocked_needs_pivoting_and_detects_singularity() -> None:
    A = np.array([[0.0, 1.0, 2.0], [1.0, 1.0, 1.0], [2.0, 0.0, 1.0]])
    res = db.lu_blocked(A, 2)
    np.testing.assert_allclose(res.P @ A, res.L @ res.R, atol=1e-14)
    assert np.all(np.abs(res.L) <= 1.0)
    with pytest.raises(ValueError, match="singular"):
        db.lu_blocked(np.ones((4, 4)), 2)
    with pytest.raises(ValueError, match="b must"):
        db.lu_blocked(np.eye(3), 0)
    with pytest.raises(ValueError, match="square"):
        db.lu_blocked(np.ones((3, 2)), 2)


def test_lu_blocked_may_break_a_tie_between_pivots_differently() -> None:
    A = np.array([[-3, 3, -1, 0], [-2, -2, 1, -2], [3, 0, 0, 2], [0, -3, 1, -3.0]])
    P = lu_partial_pivot(A)[0]
    for b in (1, 2, 4):
        res = db.lu_blocked(A, b)
        np.testing.assert_allclose(res.P @ A, res.L @ res.R, atol=1e-14)
        if b != 2:  # one panel column or one panel: the same operations
            np.testing.assert_array_equal(res.P, P)


@pytest.mark.parametrize("n", [1, 7, 20, 64])
def test_flops_are_independent_of_block_size(n: int) -> None:
    exact = n * (n - 1) // 2 + (n - 1) * n * (2 * n - 1) // 3  # ~ (2/3) n^3
    for b in (1, 2, 5, 16, n, 2 * n):
        assert db.blocked_lu_counts(n, b)[0] == exact


def test_tile_model_words_fall_like_one_over_b() -> None:
    bs = np.array([2, 4, 8, 16, 32])
    words = [db.blocked_lu_counts(2048, int(b))[1] for b in bs]
    assert viz.empirical_order(bs, words) == pytest.approx(-1.0, abs=0.05)
    n = 2048
    assert words[0] == pytest.approx(4 * n**3 / (3 * bs[0]), rel=0.05)


def test_cache_misses_fall_until_tiles_exceed_the_cache() -> None:
    n, M = 32, 128
    misses = {b: db.blocked_lu_cache_misses(n, b, M).misses for b in (1, 2, 4, 8, 16)}
    assert misses[1] > 1.5 * misses[2]
    assert misses[2] > misses[4] > misses[8]
    best = min(misses.values())
    assert misses[16] > 2 * best  # a tile no longer fits: traffic returns
    # a cache that holds the whole matrix: every word is loaded exactly once
    assert db.blocked_lu_cache_misses(n, 4, 1024).misses == n * n


def test_cache_misses_jump_when_a_tile_and_three_rows_no_longer_fit() -> None:
    # between two uses of a U entry: the U tile and about three rows of length b
    for n, M, last, first in ((32, 128, 9, 10), (48, 128, 9, 10), (32, 64, 6, 7)):
        assert last**2 + 3 * last <= M < first**2 + 3 * first
        fits, too_big = (db.blocked_lu_cache_misses(n, b, M).misses
                         for b in (last, first))  # fmt: skip
        assert too_big > 1.4 * fits


def test_trace_length_counts_the_multiplier_reads() -> None:
    n = 64
    for b in (1, 2, 4, 8, 16):
        predicted = (2 / 3 + 1 / (3 * b)) * n**3
        assert len(db.blocked_lu_trace(n, b)) == pytest.approx(predicted, rel=0.02)


def test_trace_touches_every_entry_and_two_words_per_update() -> None:
    n = 12
    updates = sum((n - j - 1) ** 2 for j in range(n))  # a_ij -= l_it u_tj
    for b in (1, 4, 12):
        trace = db.blocked_lu_trace(n, b)
        np.testing.assert_array_equal(np.unique(trace), 8 * np.arange(n * n))
        assert 2 * updates < len(trace) < 4 * updates
    with pytest.raises(ValueError, match="power of two"):
        db.blocked_lu_cache_misses(8, 2, 100)


# --------------------------------------------------------------------------
# TSQR vs. Householder QR
# --------------------------------------------------------------------------


@pytest.mark.parametrize("p", [1, 2, 3, 4, 6, 8])
def test_tsqr_r_equals_householder_r_up_to_signs(p: int) -> None:
    A = np.random.default_rng(1).standard_normal((60, 5))
    R_ref = np.linalg.qr(A)[1]
    res = db.tsqr(A, p)
    np.testing.assert_allclose(_fix_signs(res.R), _fix_signs(R_ref), atol=1e-12)
    assert np.allclose(np.tril(res.R, -1), 0.0)
    if p & (p - 1) == 0:
        h = db.householder_qr_parallel(A, p)
        np.testing.assert_allclose(_fix_signs(h.R), _fix_signs(R_ref), atol=1e-12)


@pytest.mark.parametrize("p", [2, 4, 8, 16])
def test_latency_log_p_versus_n_log_p(p: int) -> None:
    n = 6
    A = np.random.default_rng(2).standard_normal((16 * n, n))
    t = db.tsqr(A, p, alpha=1.0, beta=0.0)
    h = db.householder_qr_parallel(A, p, alpha=1.0, beta=0.0)
    L = int(log2(p))
    assert t.time == L  # critical path: one message per tree level
    assert t.messages == p - 1
    assert h.time == (2 * n - 1) * L  # two allreduces per column, one for the last
    assert h.messages == (2 * n - 1) * p * L
    assert len(t.tree) == p - 1 and max(lv for lv, _, _ in t.tree) == L - 1


def test_simulated_costs_match_closed_forms() -> None:
    n, p, alpha, beta = 5, 8, 1e-6, 1e-9
    A = np.random.default_rng(3).standard_normal((80, n))
    for method, run in (("tsqr", db.tsqr), ("householder", db.householder_qr_parallel)):
        res = run(A, p, alpha=alpha, beta=beta)
        messages, time = db.qr_comm_cost(method, n, p, alpha, beta)
        assert res.messages == messages
        assert res.time == pytest.approx(time, rel=1e-12)
    # TSQR sends only the triangle: p - 1 messages of n (n + 1) / 2 numbers
    assert db.tsqr(A, p).bytes_sent == (p - 1) * 8 * n * (n + 1) // 2


def test_tsqr_does_the_flops_of_its_tree_on_top() -> None:
    # each of the p - 1 combines is a QR of a 2n x n matrix
    m, n, p = 256, 8, 4
    A = np.random.default_rng(4).standard_normal((m, n))
    total = lambda res: sum(e.end - e.start for e in res.spmd.events)  # noqa: E731
    one = total(db.tsqr(A, 1, 0.0, 0.0, 1.0))
    assert total(db.tsqr(A, p, 0.0, 0.0, 1.0)) == pytest.approx(
        one + (p - 1) * 8 / 3 * n**3
    )
    assert total(db.householder_qr_parallel(A, p, 0.0, 0.0, 1.0)) < 1.03 * one


def test_rank_deficient_r_factors_differ_beyond_signs() -> None:
    A = np.random.default_rng(5).standard_normal((64, 4))
    A[:, 1] = A[:, 0]
    t, h = db.tsqr(A, 4).R, db.householder_qr_parallel(A, 4).R
    np.testing.assert_allclose(t.T @ t, A.T @ A, atol=1e-12)
    np.testing.assert_allclose(h.T @ h, A.T @ A, atol=1e-12)
    assert np.max(np.abs(np.abs(t) - np.abs(h))) > 0.1


def test_tsqr_validation() -> None:
    with pytest.raises(ValueError, match="rows"):
        db.tsqr(np.ones((10, 4)), 3)
    with pytest.raises(ValueError, match="p must"):
        db.tsqr(np.ones((10, 2)), 0)
    with pytest.raises(ValueError, match="power of two"):
        db.householder_qr_parallel(np.ones((30, 2)), 3)
    with pytest.raises(ValueError, match="method"):
        db.qr_comm_cost("cholesky", 3, 4, 1.0, 0.0)
