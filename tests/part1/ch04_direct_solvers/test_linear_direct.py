"""Tests for numprog.part1.ch04_direct_solvers.linear_direct."""

from decimal import ROUND_HALF_EVEN, Context, Decimal
from fractions import Fraction

import numpy as np
import pytest
import scipy.linalg
from scipy.linalg import hilbert as scipy_hilbert

from numprog.part1.ch01_floating_point.formats import FloatSystem
from numprog.part1.ch04_direct_solvers.linear_direct import (
    back_substitution,
    band_lu,
    band_solve,
    bandwidth,
    cholesky,
    elimination_stages,
    forward_substitution,
    gauss_solve,
    gauss_solve_rounded,
    growth_factor,
    hilbert,
    ldlt,
    ldlt_solve,
    lu_complete_pivot,
    lu_complete_solve,
    lu_doolittle,
    lu_nopivot,
    lu_partial_pivot,
    lu_solve,
    thomas,
    unpack_lu,
)

# --- triangular systems --------------------------------------------------------


def test_back_substitution_matches_solve() -> None:
    rng = np.random.default_rng(20)
    R = np.triu(rng.standard_normal((6, 6))) + 6 * np.eye(6)
    b = rng.standard_normal(6)
    np.testing.assert_allclose(
        back_substitution(R, b), np.linalg.solve(R, b), rtol=1e-12
    )


def test_back_substitution_zero_diagonal() -> None:
    with pytest.raises(ValueError):
        back_substitution([[1.0, 2.0], [0.0, 0.0]], [1.0, 1.0])
    with pytest.raises(ValueError):
        back_substitution(np.ones((2, 3)), [1.0, 1.0])
    with pytest.raises(ValueError):
        back_substitution(np.eye(3), [1.0, 1.0])


def test_forward_substitution_matches_solve() -> None:
    rng = np.random.default_rng(41)
    L = np.tril(rng.standard_normal((6, 6))) + 6 * np.eye(6)
    b = rng.standard_normal(6)
    np.testing.assert_allclose(
        forward_substitution(L, b), np.linalg.solve(L, b), rtol=1e-12
    )


def test_forward_substitution_unit_diagonal_ignores_diagonal() -> None:
    L = np.array([[5.0, 0.0], [2.0, 7.0]])  # diagonal must not be read
    y = forward_substitution(L, [1.0, 4.0], unit_diagonal=True)
    np.testing.assert_allclose(y, [1.0, 2.0])


def test_substitution_ignores_other_triangle() -> None:
    L = np.array([[2.0, 99.0], [1.0, 4.0]])
    np.testing.assert_allclose(forward_substitution(L, [2.0, 9.0]), [1.0, 2.0])
    R = np.array([[2.0, 1.0], [99.0, 4.0]])
    np.testing.assert_allclose(back_substitution(R, [4.0, 8.0]), [1.0, 2.0])


def test_substitution_multiple_rhs() -> None:
    rng = np.random.default_rng(42)
    L = np.tril(rng.standard_normal((5, 5))) + 5 * np.eye(5)
    B = rng.standard_normal((5, 3))
    np.testing.assert_allclose(
        forward_substitution(L, B), np.linalg.solve(L, B), rtol=1e-12
    )
    np.testing.assert_allclose(
        back_substitution(L.T, B), np.linalg.solve(L.T, B), rtol=1e-12
    )


def test_substitution_shape_errors() -> None:
    with pytest.raises(ValueError):
        forward_substitution(np.eye(3), np.ones(2))
    with pytest.raises(ValueError):
        forward_substitution(np.ones((2, 3)), np.ones(2))
    with pytest.raises(ValueError):
        forward_substitution(np.zeros((0, 0)), np.zeros(0))
    with pytest.raises(ValueError):
        forward_substitution([[0.0, 0.0], [1.0, 1.0]], [1.0, 1.0])  # zero diagonal


# --- LU factorisation ----------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 5, 17, 40])
def test_partial_pivot_factorisation(n: int) -> None:
    A = np.random.default_rng(n).standard_normal((n, n))
    P, L, R = lu_partial_pivot(A)
    np.testing.assert_allclose(P @ A, L @ R, atol=1e-12)
    np.testing.assert_array_equal(np.diag(L), 1.0)
    np.testing.assert_array_equal(L, np.tril(L))
    np.testing.assert_array_equal(R, np.triu(R))
    assert (np.abs(L) <= 1 + 1e-15).all()  # pivoting bounds the multipliers
    np.testing.assert_array_equal(P @ P.T, np.eye(n))


def test_partial_pivot_matches_scipy() -> None:
    A = np.random.default_rng(3).standard_normal((8, 8))
    P, L, R = lu_partial_pivot(A)
    p_ref, l_ref, u_ref = scipy.linalg.lu(A)  # scipy: A = p L U
    np.testing.assert_allclose(P, p_ref.T)
    np.testing.assert_allclose(L, l_ref, atol=1e-13)
    np.testing.assert_allclose(R, u_ref, atol=1e-13)


def test_loop_and_vectorized_versions_agree() -> None:
    A = np.random.default_rng(4).standard_normal((12, 12))
    for fast, slow in zip(
        lu_partial_pivot(A), lu_partial_pivot(A, vectorized=False), strict=True
    ):
        np.testing.assert_allclose(fast, slow, atol=1e-14)


def test_nopivot_factorisation() -> None:
    # diagonally dominant, so elimination without pivoting is safe
    A = np.random.default_rng(5).standard_normal((6, 6)) + 6 * np.eye(6)
    L, R = lu_nopivot(A)
    np.testing.assert_allclose(L @ R, A, atol=1e-12)
    np.testing.assert_array_equal(np.diag(L), 1.0)


@pytest.mark.parametrize("n", [1, 3, 10, 30])
def test_gauss_solve_matches_numpy(n: int) -> None:
    rng = np.random.default_rng(100 + n)
    A = rng.standard_normal((n, n))
    b = rng.standard_normal(n)
    B = rng.standard_normal((n, 4))
    np.testing.assert_allclose(
        gauss_solve(A, b), np.linalg.solve(A, b), rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(
        lu_solve(*lu_partial_pivot(A), B), np.linalg.solve(A, B), rtol=1e-9, atol=1e-12
    )


def test_permutation_matrix_needs_pivoting() -> None:
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="pivot"):
        lu_nopivot(A)
    np.testing.assert_allclose(gauss_solve(A, [2.0, 3.0]), [3.0, 2.0])


def test_tiny_pivot_breaks_nopivot_only() -> None:
    tiny = 1e-17
    A = np.array([[tiny, 1.0], [1.0, 1.0]])
    b = np.array([1.0, 2.0])
    exact = np.array([1 / (1 - tiny), (1 - 2 * tiny) / (1 - tiny)])
    # without pivoting x_1 comes out completely wrong
    assert np.max(np.abs(gauss_solve(A, b, pivoting=False) - exact)) > 0.5
    np.testing.assert_allclose(gauss_solve(A, b), exact, atol=4e-16)


def test_swap_in_second_step() -> None:
    # step 1 keeps row 0; in step 2 row 2 has the larger entry -> swap rows 1
    # and 2, which must also swap their multipliers in column 0
    A = np.array([[4.0, 1.0, 2.0], [2.0, 0.5, 3.0], [1.0, 3.0, 1.0]])
    P, L, R = lu_partial_pivot(A)
    np.testing.assert_allclose(P @ A, L @ R, atol=1e-14)
    np.testing.assert_allclose(L[:, 0], [1.0, 0.25, 0.5])


def test_singular_detected_with_tolerance() -> None:
    # rank 2, but in floating point no pivot is exactly 0
    S = np.arange(1.0, 10.0).reshape(3, 3)
    with pytest.raises(ValueError, match="singular"):
        lu_partial_pivot(S)
    lu_partial_pivot(S, tol=0.0)  # an == 0 check would not notice


def test_lu_integer_input() -> None:
    A = np.array([[2, 1], [4, 3]])
    for got, ref in zip(
        lu_partial_pivot(A), lu_partial_pivot(A.astype(float)), strict=True
    ):
        np.testing.assert_array_equal(got, ref)


def test_lu_does_not_modify_input() -> None:
    A = np.random.default_rng(7).standard_normal((5, 5))
    copy = A.copy()
    lu_partial_pivot(A)
    lu_partial_pivot(A, vectorized=False)
    lu_nopivot(A)
    gauss_solve(A, np.ones(5))
    np.testing.assert_array_equal(A, copy)


def test_lu_shape_errors() -> None:
    for bad in (np.ones((2, 3)), np.zeros((0, 0)), np.ones(3)):
        with pytest.raises(ValueError):
            lu_partial_pivot(bad)
    with pytest.raises(ValueError):
        gauss_solve(np.eye(3), np.ones(4))


# --- growth factor, elimination stages, Hilbert --------------------------------


def test_growth_factor_wilkinson_matrix() -> None:
    # 1 on the diagonal, -1 below, 1 in the last column: partial pivoting
    # doubles the last column in every step -> growth 2^(n-1), the worst case
    n = 10
    W = np.eye(n) - np.tril(np.ones((n, n)), -1)
    W[:, -1] = 1.0
    assert growth_factor(W) == pytest.approx(2.0 ** (n - 1))


def _stage_growth(A: np.ndarray, partial: bool) -> float:
    """Reference: max over all stages k of max|A^(k)_ij|, over max|A_ij|,
    by plain row-by-row elimination (multipliers are not kept)."""
    M = np.array(A, dtype=float)
    n = M.shape[0]
    peak = np.abs(M).max()
    for k in range(n - 1):
        if partial:
            m = k + int(np.argmax(np.abs(M[k:, k])))
            M[[k, m]] = M[[m, k]]
        for i in range(k + 1, n):
            M[i, k:] = M[i, k:] - M[i, k] / M[k, k] * M[k, k:]
        peak = max(peak, np.abs(M).max())
    return float(peak / np.abs(A).max())


def test_growth_factor_takes_the_maximum_over_all_stages() -> None:
    # without pivoting the first step creates entries ~1e8 in rows 2..3;
    # the second step cancels them again, so the final R only reaches 1
    # (max|R| / max|A| = 0.5), while the backward error is governed by the
    # stage maximum ~5e7 (Wilkinson's definition)
    A = np.array([[1e-8, 1.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 2.0]])
    ref = _stage_growth(A, partial=False)
    assert ref == pytest.approx(5e7, rel=1e-6)
    assert growth_factor(A, pivoting="none") == pytest.approx(ref, rel=1e-12)
    assert growth_factor(A, pivoting="partial") == pytest.approx(
        _stage_growth(A, partial=True), rel=1e-12
    )


@pytest.mark.parametrize("partial", [False, True])
def test_growth_factor_matches_a_stage_by_stage_loop(partial: bool) -> None:
    rng = np.random.default_rng(12)
    for _ in range(5):
        A = rng.standard_normal((8, 8))
        assert growth_factor(A, pivoting=partial) == pytest.approx(
            _stage_growth(A, partial), rel=1e-10
        )


def test_growth_factor_small_and_huge() -> None:
    assert growth_factor(np.eye(4)) == pytest.approx(1.0)
    A = np.array([[1e-8, 1.0], [1.0, 1.0]])
    assert growth_factor(A, pivoting=False) == pytest.approx(1e8, rel=1e-6)
    assert growth_factor(A) <= 2.0


@pytest.mark.parametrize("pivoting", [False, True, "none", "partial", "complete"])
def test_elimination_stages(pivoting: bool | str) -> None:
    naive = pivoting in (False, "none")
    shift = 5 * np.eye(5) if naive else 0
    A = np.random.default_rng(8).standard_normal((5, 5)) + shift
    A0 = A.copy()
    stages = elimination_stages(A, pivoting=pivoting)
    np.testing.assert_array_equal(A, A0)
    assert len(stages) == 5
    np.testing.assert_array_equal(stages[0][0], A)
    for index in stages[0][1:]:
        np.testing.assert_array_equal(index, np.arange(5))
    for k, (M, *_) in enumerate(stages):
        for j in range(k):
            assert (M[j + 1 :, j] == 0).all()
    if pivoting == "complete":
        M, rows, cols = stages[-1]
        P, Q, _, R = lu_complete_pivot(A, tol=0.0)
        np.testing.assert_array_equal(np.eye(5)[rows], P)
        np.testing.assert_array_equal(np.eye(5)[:, cols], Q)
    elif naive:
        assert all(len(stage) == 2 for stage in stages)
        _, R = lu_nopivot(A)
    else:
        assert all(len(stage) == 2 for stage in stages)
        P, _, R = lu_partial_pivot(A, tol=0.0)
        np.testing.assert_array_equal(np.eye(5)[stages[-1][1]], P)
    np.testing.assert_allclose(stages[-1][0], R, atol=1e-13)
    # independent of the package: |det A| is the product of the pivots
    assert abs(np.prod(np.diag(stages[-1][0]))) == pytest.approx(
        abs(np.linalg.det(A)), rel=1e-10
    )


@pytest.mark.parametrize("pivoting", ["partial", "complete"])
def test_elimination_stages_pivot_is_the_largest_candidate(pivoting: str) -> None:
    # swaps only move entries, so the pivot of step k is *exactly* the
    # largest candidate of the matrix before that step: the remaining column
    # (partial) or the remaining block (complete)
    A = np.random.default_rng(36).standard_normal((6, 6))
    stages = elimination_stages(A, pivoting=pivoting)
    for k in range(5):
        before = np.abs(stages[k][0])
        candidates = before[k:, k] if pivoting == "partial" else before[k:, k:]
        assert abs(stages[k + 1][0][k, k]) == candidates.max()


def test_elimination_stages_complete_keeps_wilkinson_growth_small() -> None:
    n = 8
    W = _wilkinson(n)
    largest = {
        s: max(np.abs(stage[0]).max() for stage in elimination_stages(W, s))
        for s in ("partial", "complete")
    }
    assert largest["partial"] == 2.0 ** (n - 1)  # exact: powers of two
    assert largest["complete"] <= 2.0


def test_elimination_stages_rejects_unknown_strategy() -> None:
    with pytest.raises(ValueError, match="pivoting"):
        elimination_stages(np.eye(3), pivoting="rook")
    with pytest.raises(ValueError, match="zero pivot"):
        elimination_stages(np.array([[0.0, 1.0], [1.0, 1.0]]), pivoting="none")


def test_hilbert() -> None:
    np.testing.assert_allclose(hilbert(6), scipy_hilbert(6))
    with pytest.raises(ValueError):
        hilbert(0)


def test_hilbert_13_flagged_singular_by_default() -> None:
    # cond(H_13) ~ 1e18 > 1/eps: singular to working precision
    lu_partial_pivot(hilbert(12))
    with pytest.raises(ValueError, match="singular"):
        lu_partial_pivot(hilbert(13))


# --- Thomas algorithm ----------------------------------------------------------


def test_thomas_matches_dense_solve() -> None:
    rng = np.random.default_rng(9)
    n = 50
    lo, up = rng.standard_normal(n - 1), rng.standard_normal(n - 1)
    d = 4 + rng.random(n)  # diagonally dominant
    b = rng.standard_normal(n)
    A = np.diag(d) + np.diag(lo, -1) + np.diag(up, 1)
    np.testing.assert_allclose(thomas(lo, d, up, b), np.linalg.solve(A, b), rtol=1e-12)


def test_thomas_small_and_errors() -> None:
    np.testing.assert_allclose(thomas([], [2.0], [], [4.0]), [2.0])
    with pytest.raises(ValueError):
        thomas([1.0], [1.0, 1.0, 1.0], [1.0], [1.0, 1.0, 1.0])


# --- Cholesky ------------------------------------------------------------------


def test_cholesky_reconstructs_and_matches_numpy() -> None:
    M = np.random.default_rng(10).standard_normal((6, 6))
    A = M @ M.T + 6 * np.eye(6)
    G = cholesky(A)
    np.testing.assert_allclose(G @ G.T, A, atol=1e-12)
    np.testing.assert_allclose(G, np.linalg.cholesky(A), atol=1e-12)


def test_cholesky_rejects_non_spd() -> None:
    with pytest.raises(ValueError, match="positive definite"):
        cholesky([[1.0, 2.0], [2.0, 1.0]])  # symmetric, indefinite
    with pytest.raises(ValueError, match="positive definite"):
        cholesky([[2.0, 1.0], [0.0, 2.0]])  # not symmetric


# --- complete pivoting ---------------------------------------------------------


def _wilkinson(n: int) -> np.ndarray:
    W = np.eye(n) - np.tril(np.ones((n, n)), -1)
    W[:, -1] = 1.0
    return W


@pytest.mark.parametrize("n", [1, 4, 9])
def test_complete_pivot_factorisation(n: int) -> None:
    A = np.random.default_rng(n + 30).standard_normal((n, n))
    P, Q, L, R = lu_complete_pivot(A)
    np.testing.assert_allclose(P @ A @ Q, L @ R, atol=1e-12)
    assert np.all(P.sum(axis=0) == 1) and np.all(P.sum(axis=1) == 1)
    assert np.all(Q.sum(axis=0) == 1) and np.all(Q.sum(axis=1) == 1)
    np.testing.assert_array_equal(np.diag(L), np.ones(n))
    np.testing.assert_array_equal(L, np.tril(L))
    np.testing.assert_array_equal(R, np.triu(R))
    assert np.max(np.abs(L)) <= 1.0
    # each pivot was the largest entry of its block, so it dominates its row
    np.testing.assert_array_equal(np.abs(np.diag(R)), np.max(np.abs(R), axis=1))


def test_complete_pivot_first_pivot_is_global_max() -> None:
    A = np.array([[1.0, 2.0, 0.0], [3.0, -1.0, 7.0], [0.5, -9.0, 4.0]])
    P, Q, L, R = lu_complete_pivot(A)
    assert R[0, 0] == -9.0  # exact: just moved, no arithmetic
    assert (P @ A @ Q)[0, 0] == -9.0
    np.testing.assert_array_equal(R[0], [-9.0, 4.0, 0.5])  # row 3, columns 2, 3, 1


def test_complete_pivot_solve_matches_numpy() -> None:
    rng = np.random.default_rng(31)
    A = rng.standard_normal((7, 7))
    B = rng.standard_normal((7, 3))
    F = lu_complete_pivot(A)
    np.testing.assert_allclose(
        lu_complete_solve(*F, B), np.linalg.solve(A, B), rtol=1e-10
    )
    np.testing.assert_allclose(
        lu_complete_solve(*F, B[:, 0]), np.linalg.solve(A, B[:, 0]), rtol=1e-10
    )


def test_complete_pivot_singular_and_rank_revealing() -> None:
    rng = np.random.default_rng(32)
    A = rng.standard_normal((6, 3)) @ rng.standard_normal((3, 6))  # rank 3
    with pytest.raises(ValueError, match="singular"):
        lu_complete_pivot(A)
    R = lu_complete_pivot(A, tol=0.0)[3]
    r = np.abs(np.diag(R))
    assert r[2] > 1e-3 * r[0] and r[3] < 1e-12 * r[0]  # rank shows on the diagonal
    with pytest.raises(ValueError):
        lu_complete_pivot(np.ones((2, 3)))


def test_complete_pivot_does_not_modify_input() -> None:
    A = np.array([[1.0, 4.0], [2.0, 3.0]])
    A0 = A.copy()
    lu_complete_pivot(A)
    np.testing.assert_array_equal(A, A0)


@pytest.mark.parametrize("n", [5, 10, 20])
def test_wilkinson_growth_partial_vs_complete(n: int) -> None:
    W = _wilkinson(n)
    assert growth_factor(W, pivoting="partial") == pytest.approx(2.0 ** (n - 1))
    assert growth_factor(W, pivoting=True) == pytest.approx(2.0 ** (n - 1))
    assert growth_factor(W, pivoting="complete") <= 2.0


def test_complete_growth_stays_small_on_random_matrices() -> None:
    # Wilkinson's bound for complete pivoting is ~ n^(0.25 log n); in practice
    # the growth of random matrices is O(1)
    rng = np.random.default_rng(33)
    g = [growth_factor(rng.standard_normal((30, 30)), "complete") for _ in range(10)]
    assert max(g) < 30**0.5


def test_growth_factor_rejects_unknown_strategy() -> None:
    with pytest.raises(ValueError, match="pivoting"):
        growth_factor(np.eye(2), pivoting="rook")


def test_pivoting_accepts_truth_values_as_before() -> None:
    # 1 / 0 (and NumPy bools) mean partial / no pivoting, as True / False do
    A = np.array([[1e-8, 1.0], [1.0, 1.0]])
    assert growth_factor(A, pivoting=1) == growth_factor(A, pivoting="partial")
    assert growth_factor(A, pivoting=0) == growth_factor(A, pivoting="none")
    assert growth_factor(A, pivoting=np.bool_(False)) == growth_factor(A, "none")
    stages = elimination_stages(A, pivoting=1)
    np.testing.assert_array_equal(stages[-1][1], [1, 0])  # rows swapped


# --- LDL^T ---------------------------------------------------------------------


def test_symmetry_check_is_relative() -> None:
    # nonsymmetric at the 1e-12 scale: an absolute tolerance would let it pass
    A = 1e-12 * np.array([[2.0, 1.0], [0.0, 2.0]])
    with pytest.raises(ValueError, match="symmetric"):
        ldlt(A)
    with pytest.raises(ValueError, match="symmetric"):
        cholesky(A)
    # a symmetric matrix at that scale, and at 1e12, is fine
    S = np.array([[4.0, 1.0], [1.0, 3.0]])
    for scale in (1e-12, 1e12):
        G = cholesky(scale * S)
        np.testing.assert_allclose(G @ G.T, scale * S, rtol=1e-14)
        L, d = ldlt(scale * S)
        np.testing.assert_allclose(L @ np.diag(d) @ L.T, scale * S, rtol=1e-14)


def test_ldlt_agrees_with_cholesky_on_spd() -> None:
    M = np.random.default_rng(34).standard_normal((8, 8))
    A = M @ M.T + 8 * np.eye(8)
    L, d = ldlt(A)
    assert np.all(d > 0)
    np.testing.assert_allclose(L * np.sqrt(d), np.linalg.cholesky(A), atol=1e-12)
    np.testing.assert_allclose(L * np.sqrt(d), cholesky(A), atol=1e-12)
    np.testing.assert_allclose((L * d) @ L.T, A, atol=1e-12)


def test_ldlt_indefinite_where_cholesky_fails() -> None:
    rng = np.random.default_rng(35)
    Qm, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    A = Qm @ np.diag([5.0, 3.0, 1.0, -1.0, -2.0, -4.0]) @ Qm.T
    A = (A + A.T) / 2
    minors = [np.linalg.det(A[:k, :k]) for k in range(1, 7)]
    assert min(abs(m) for m in minors) > 1e-3
    with pytest.raises(ValueError, match="positive definite"):
        cholesky(A)
    L, d = ldlt(A)
    np.testing.assert_allclose((L * d) @ L.T, A, atol=1e-12)
    # d_j = det A_j / det A_{j-1}, so the signs of d are the inertia (Sylvester)
    np.testing.assert_allclose(d, np.array(minors) / np.r_[1.0, minors[:-1]], rtol=1e-9)
    assert np.sum(d > 0) == 3 and np.sum(d < 0) == 3
    b = rng.standard_normal(6)
    np.testing.assert_allclose(ldlt_solve(L, d, b), np.linalg.solve(A, b), rtol=1e-10)


def test_ldlt_exact_small_indefinite_example() -> None:
    # leading minors 4, -16, -80, so d = (4, -16/4, -80/-16) = (4, -4, 5)
    A = np.array([[4.0, 2.0, -2.0], [2.0, -3.0, 1.0], [-2.0, 1.0, 5.0]])
    L, d = ldlt(A)
    np.testing.assert_array_equal(d, [4.0, -4.0, 5.0])
    np.testing.assert_array_equal(
        L, [[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [-0.5, -0.5, 1.0]]
    )


def test_ldlt_solve_multiple_rhs() -> None:
    M = np.random.default_rng(36).standard_normal((5, 5))
    A = M + M.T + 10 * np.eye(5)
    B = np.random.default_rng(37).standard_normal((5, 2))
    np.testing.assert_allclose(
        ldlt_solve(*ldlt(A), B), np.linalg.solve(A, B), rtol=1e-10
    )


def test_ldlt_errors_and_no_mutation() -> None:
    with pytest.raises(ValueError, match="symmetric"):
        ldlt([[1.0, 2.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="minor"):
        ldlt([[0.0, 1.0], [1.0, 0.0]])  # symmetric, nonsingular, a_11 = 0
    with pytest.raises(ValueError, match="minor 2"):
        ldlt([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    with pytest.raises(ValueError, match="shape"):
        ldlt_solve(np.eye(2), [1.0, 1.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="zero"):
        ldlt_solve(np.eye(2), [1.0, 0.0], [1.0, 1.0])
    A = np.array([[2.0, 1.0], [1.0, -3.0]])
    A0 = A.copy()
    ldlt(A)
    np.testing.assert_array_equal(A, A0)


def test_public_helpers_validate_copy_and_unpack() -> None:
    from numprog.part1.ch04_direct_solvers import linear_direct as ld

    A = np.array([[4.0, 3.0], [6.0, 3.0]])
    b = np.array([1.0, 2.0])
    A2, b2 = ld.check_square_system(A, b)
    assert A2 is not A and b2 is not b
    np.testing.assert_array_equal(A2, A)
    assert ld.check_square_system(A)[1] is None
    with pytest.raises(ValueError, match="square"):
        ld.check_square_system(np.ones((2, 3)))
    with pytest.raises(ValueError, match="right-hand side"):
        ld.check_square_system(A, np.ones(3))
    assert ld.default_pivot_tol(A) == 2 * np.finfo(float).eps * 6.0
    with pytest.raises(ValueError, match="2-D"):
        ld.default_pivot_tol(np.ones(3))
    # the packed factor of P A = L R, compared with SciPy's LU
    P, L, R = scipy.linalg.lu(A)
    L2, R2 = ld.unpack_lu(np.tril(L, -1) + R)
    np.testing.assert_allclose(L2, L, atol=1e-15)
    np.testing.assert_allclose(R2, R, atol=1e-15)
    with pytest.raises(ValueError, match="square"):
        ld.unpack_lu(np.ones((2, 3)))


# --- regressions from the Part 1 audit ------------------------------------------


@pytest.mark.parametrize("pivoting", ["none", "partial", "complete"])
def test_elimination_stages_checks_the_last_pivot(pivoting: str) -> None:
    """A singular matrix whose zero pivot shows up only in the last step."""
    with pytest.raises(ValueError):
        elimination_stages(np.ones((2, 2)), pivoting)
    with pytest.raises(ValueError):
        elimination_stages([[1.0, 2.0], [2.0, 4.0]], pivoting)


def test_complex_input_is_rejected_not_truncated() -> None:
    A = np.array([[2.0, 1j], [1.0, 3.0]])
    for call in (
        lambda: lu_partial_pivot(A),
        lambda: lu_nopivot(A),
        lambda: gauss_solve(A, [1.0, 2.0]),
        lambda: gauss_solve(np.eye(2), np.array([1.0, 1j])),
        lambda: thomas([1.0], np.array([2 + 1j, 2.0]), [1.0], [1.0, 1.0]),
        lambda: thomas([1.0], [2 + 1j, 2.0], [1.0], [1.0, 1.0]),
        lambda: unpack_lu(A),
        lambda: ldlt_solve(np.eye(2), np.array([1 + 5j, 2.0]), [1.0, 2.0]),
    ):
        with pytest.raises(ValueError, match="complex"):
            call()


def test_rounded_multipliers_are_the_entries_of_the_final_l() -> None:
    # step 2 swaps two rows, so the first-column multipliers move with them
    A = [[1, 2, 3], [4, 5, 6], [7, 8, 10]]
    r = gauss_solve_rounded(A, [1, 1, 1], FloatSystem(10, 30, -40, 40))
    P, L, R = lu_partial_pivot(A)
    np.testing.assert_array_equal(np.eye(3)[list(r.perm)], P)
    ours = np.eye(3)
    for (i, k), value in r.multipliers:
        ours[i, k] = float(value)
    np.testing.assert_allclose(ours, L, atol=1e-14)
    np.testing.assert_allclose(np.array(r.R, dtype=float), R, atol=1e-13)


# --- 1-based messages ------------------------------------------------------------


def test_error_messages_count_steps_from_one() -> None:
    # the zero pivot appears in the second elimination step
    A = [[1.0, 2.0, 0.0], [2.0, 4.0, 1.0], [0.0, 1.0, 1.0]]
    for factor in (lu_nopivot, lu_doolittle):
        with pytest.raises(ValueError, match="zero pivot in step 2"):
            factor(A)
    with pytest.raises(ValueError, match="zero pivot d_2"):
        ldlt([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    with pytest.raises(ValueError, match="zero pivot in step 1"):
        thomas([1.0], [0.0, 1.0], [1.0], [1.0, 1.0])


# --- row-wise (Doolittle) LU -----------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 5, 17])
def test_doolittle_matches_scipy_and_is_unique(n: int) -> None:
    rng = np.random.default_rng(n)
    A = rng.standard_normal((n, n)) + n * np.eye(n)  # no pivoting needed
    L, R = lu_doolittle(A)
    P, Ls, Rs = scipy.linalg.lu(A)
    assert np.allclose(P, np.eye(n))  # SciPy did not swap either
    assert np.allclose(L, Ls) and np.allclose(R, Rs)  # the factors are unique
    assert np.allclose(np.diag(L), 1.0)
    assert np.allclose(np.triu(L, 1), 0.0) and np.allclose(np.tril(R, -1), 0.0)


def test_doolittle_does_the_same_operations_as_elimination() -> None:
    # same operations in another order: bit for bit the same factors
    rng = np.random.default_rng(3)
    for n in (3, 8, 25):
        A = rng.standard_normal((n, n)) + 2 * np.eye(n)
        L1, R1 = lu_nopivot(A)
        L2, R2 = lu_doolittle(A)
        assert np.array_equal(L1, L2) and np.array_equal(R1, R2)


def test_doolittle_on_an_exact_integer_example() -> None:
    # A = L0 R0 with integer factors comes back exactly
    L0 = np.array([[1, 0, 0], [2, 1, 0], [-1, 3, 1]], dtype=float)
    R0 = np.array([[2, 1, -1], [0, -1, 2], [0, 0, 3]], dtype=float)
    L, R = lu_doolittle(L0 @ R0)
    assert np.array_equal(L, L0) and np.array_equal(R, R0)
    A = L0 @ R0
    before = A.copy()
    lu_doolittle(A)
    assert np.array_equal(A, before)


# --- band matrices ---------------------------------------------------------------


def _band_matrix(n: int, p: int, q: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    i, j = np.indices((n, n))
    A[(i - j > p) | (j - i > q)] = 0.0
    A += (p + q + 2) * np.eye(n)  # strictly diagonally dominant
    return A


def test_bandwidth() -> None:
    assert bandwidth(np.eye(4)) == (0, 0)
    assert bandwidth(np.zeros((3, 3))) == (0, 0)
    assert bandwidth(_band_matrix(9, 2, 3, 0)) == (2, 3)
    assert bandwidth(np.triu(np.ones((5, 5)))) == (0, 4)
    with pytest.raises(ValueError, match="square"):
        bandwidth(np.ones((2, 3)))


@pytest.mark.parametrize(("p", "q"), [(0, 0), (1, 1), (2, 1), (0, 3), (3, 2)])
def test_band_lu_keeps_the_band_and_matches_scipy(p: int, q: int) -> None:
    A = _band_matrix(12, p, q, p + 10 * q)
    L, R = band_lu(A)
    assert np.allclose(L @ R, A)
    assert bandwidth(L) == (min(p, bandwidth(A)[0]), 0)  # no fill-in
    assert bandwidth(R)[1] <= q
    b = np.arange(12.0)
    ab = np.zeros((p + q + 1, 12))
    for d in range(-p, q + 1):  # SciPy's banded storage as the reference
        ab[q - d, max(d, 0) : 12 + min(d, 0)] = np.diag(A, d)
    assert np.allclose(band_solve(A, b), scipy.linalg.solve_banded((p, q), ab, b))
    B = np.column_stack([b, b**2])
    assert np.allclose(band_solve(A, B), np.linalg.solve(A, B))


def test_band_solve_agrees_with_thomas_and_lu() -> None:
    n = 50
    lo, di, up = np.ones(n - 1), 4 * np.ones(n), -np.ones(n - 1)
    A = np.diag(di) + np.diag(lo, -1) + np.diag(up, 1)
    b = np.sin(np.arange(n))
    assert np.allclose(band_solve(A, b, 1, 1), thomas(lo, di, up, b))
    # without pivoting the band LU is the LU: the same factors as lu_nopivot
    L, R = band_lu(A)
    L0, R0 = lu_nopivot(A)
    assert np.allclose(L, L0) and np.allclose(R, R0)


def test_band_lu_validates() -> None:
    A = _band_matrix(6, 1, 1, 0)
    with pytest.raises(ValueError, match="wider"):
        band_lu(A, 0, 1)
    with pytest.raises(ValueError, match=">= 0"):
        band_lu(A, -1, 1)
    with pytest.raises(ValueError, match="zero pivot in step 1"):
        band_lu([[0.0, 1.0], [1.0, 1.0]])
    before = A.copy()
    band_solve(A, np.ones(6))
    assert np.array_equal(A, before)
    # a wider band than needed is allowed
    assert np.allclose(band_solve(A, np.ones(6), 2, 3), np.linalg.solve(A, np.ones(6)))


# --- elimination with t significant digits ------------------------------------


_DEC3 = FloatSystem(10, 3, -20, 20)


def test_rounded_gauss_tiny_pivot_three_digits() -> None:
    # 0.002 x1 + x2 = 1, 3 x1 + x2 = 2: exact x1 = 1000/2998 = 0.33356...
    A = [[Fraction(2, 1000), 1], [3, 1]]
    without = gauss_solve_rounded(A, [1, 2], _DEC3, pivoting=False)
    with_piv = gauss_solve_rounded(A, [1, 2], _DEC3, pivoting=True)
    assert without.x == (Fraction(0), Fraction(1))  # x1 lost completely
    assert with_piv.x == (Fraction(333, 1000), Fraction(1))
    assert with_piv.perm == (1, 0) and without.perm == (0, 1)
    assert without.multipliers == (((1, 0), Fraction(1500)),)
    assert without.R[1][1] == Fraction(-1500)  # 1 - 1500 rounds to -1500 (3 digits)


def test_rounded_gauss_with_many_digits_is_exact_enough() -> None:
    rng = np.random.default_rng(7)
    fine = FloatSystem(10, 16, -50, 50)
    for _ in range(20):
        A = rng.integers(-9, 10, size=(4, 4))
        if abs(np.linalg.det(A)) < 1:
            continue
        b = rng.integers(-9, 10, size=4)
        x = gauss_solve_rounded(A.tolist(), b.tolist(), fine).x
        assert np.allclose([float(v) for v in x], np.linalg.solve(A, b), rtol=1e-12)


def _gauss_three_digits(A, b):
    """Independent reference: partial-pivoting elimination in decimal arithmetic
    with 3 significant digits, where every product, difference and quotient is
    rounded on its own (a decimal context rounds each operation it performs)."""
    ctx = Context(prec=3, rounding=ROUND_HALF_EVEN)
    n = len(b)
    M = [[ctx.plus(Decimal(float(v))) for v in row] for row in A]
    y = [ctx.plus(Decimal(float(v))) for v in b]
    perm = list(range(n))
    mult = {}
    for k in range(n):
        m = k
        for i in range(k + 1, n):  # first row of largest |a_ik|
            if abs(M[i][k]) > abs(M[m][k]):
                m = i
        M[k], M[m], y[k], y[m] = M[m], M[k], y[m], y[k]
        perm[k], perm[m] = perm[m], perm[k]
        swap = {k: m, m: k}  # earlier multipliers move with their rows
        mult = {(swap.get(i, i), c): v for (i, c), v in mult.items()}
        for i in range(k + 1, n):
            l_ik = ctx.divide(M[i][k], M[k][k])
            mult[(i, k)] = l_ik
            M[i][k] = Decimal(0)
            for j in range(k + 1, n):
                M[i][j] = ctx.subtract(M[i][j], ctx.multiply(l_ik, M[k][j]))
            y[i] = ctx.subtract(y[i], ctx.multiply(l_ik, y[k]))
    x = [Decimal(0)] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, n):
            s = ctx.subtract(s, ctx.multiply(M[i][j], x[j]))
        x[i] = ctx.divide(s, M[i][i])
    return x, y, M, perm, mult


def test_rounded_gauss_rounds_every_operation() -> None:
    # every stored number is a 3-digit number of the system, and every one
    # equals the decimal 3-digit reference, which rounds each product,
    # difference and quotient separately: rd(a - rd(l b)), not rd(a - l b)
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(30):
        A = rng.integers(-99, 100, size=(3, 3)) / 7
        b = rng.integers(-99, 100, size=3) / 3
        if abs(np.linalg.det(A)) < 0.1:
            continue
        r = gauss_solve_rounded(A, b, _DEC3)
        values = [*r.x, *r.y, *(v for row in r.R for v in row)]
        values += [m for _, m in r.multipliers]
        assert all(_DEC3.round(v) == v for v in values)
        assert all(abs(m) <= 1 for _, m in r.multipliers)  # partial pivoting
        x, y, M, perm, mult = _gauss_three_digits(A, b)
        assert r.x == tuple(Fraction(v) for v in x)
        assert r.y == tuple(Fraction(v) for v in y)
        assert r.R == tuple(tuple(Fraction(v) for v in row) for row in M)
        assert r.perm == tuple(perm)
        assert dict(r.multipliers) == {key: Fraction(v) for key, v in mult.items()}
        checked += 1
    assert checked >= 20


def test_rounded_gauss_hand_case_needs_the_inner_roundings() -> None:
    # 1 x1 + 1.23 x2 = 3, 0.456 x1 + 0.562 x2 = 0.456 with 3 digits, by hand:
    #   l = 0.456, l * 1.23 = 0.56088 -> 0.561, r22 = 0.562 - 0.561 = 0.001
    #   l * 3 = 1.368 -> 1.37, y2 = 0.456 - 1.37 = -0.914, x2 = -914
    #   1.23 * -914 = -1124.22 -> -1120, x1 = 3 + 1120 = 1123 -> 1120
    # Skipping an inner rounding gives r22 = 0.00112, y2 = -0.912 or
    # x1 = 1127.22 -> 1130. Exact: x = (1004.57..., -814.28...), det = 0.00112.
    A = [[1, Fraction(123, 100)], [Fraction(456, 1000), Fraction(562, 1000)]]
    b = [3, Fraction(456, 1000)]
    r = gauss_solve_rounded(A, b, _DEC3)
    assert r.multipliers == (((1, 0), Fraction(456, 1000)),)
    assert r.R[1] == (Fraction(0), Fraction(1, 1000))
    assert r.y == (Fraction(3), Fraction(-914, 1000))
    assert r.x == (Fraction(1120), Fraction(-914))


def test_rounded_gauss_validates() -> None:
    with pytest.raises(ValueError, match="square"):
        gauss_solve_rounded([[1, 2]], [1], _DEC3)
    with pytest.raises(ValueError, match="shape"):
        gauss_solve_rounded([[1, 0], [0, 1]], [1, 2, 3], _DEC3)
    with pytest.raises(ValueError, match="zero pivot in step 2"):
        gauss_solve_rounded([[1, 1], [1, 1]], [1, 2], _DEC3)
