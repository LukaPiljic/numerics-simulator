"""Tests for numprog.part3.ch18_sparse_hpc_linalg.hpc_linalg and the new sparse formats
(chapter 18)."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee as scipy_rcm

from numprog.part1.ch06_iterative_methods import iterative as it
from numprog.part1.ch06_iterative_methods.sparse import (
    CSRMatrix,
    ELLMatrix,
    laplacian_1d_csr,
    poisson_2d_csr,
    spmv_bytes,
)
from numprog.part2.ch16_finite_elements import fem
from numprog.part3.ch11_space_filling_curves import partition as pt
from numprog.part3.ch18_sparse_hpc_linalg import hpc_linalg as hl


def _scipy(A: CSRMatrix) -> csr_matrix:
    return csr_matrix((A.data, A.indices, A.indptr), shape=A.shape)


# --------------------------------------------------------------------------
# Formats
# --------------------------------------------------------------------------


def test_matmat_permuted_and_ell_match_dense() -> None:
    rng = np.random.default_rng(0)
    for _ in range(5):
        Ad = rng.integers(-3, 4, (7, 6)) * (rng.random((7, 6)) < 0.35)
        Bd = rng.integers(-3, 4, (6, 5)) * (rng.random((6, 5)) < 0.45)
        A, B = CSRMatrix.from_dense(Ad), CSRMatrix.from_dense(Bd)
        np.testing.assert_array_equal(A.matmat(B).to_dense(), Ad @ Bd)
    P = poisson_2d_csr(6)
    perm = rng.permutation(36)
    np.testing.assert_array_equal(
        P.permuted(perm).to_dense(), P.to_dense()[np.ix_(perm, perm)]
    )
    E = ELLMatrix.from_csr(P)
    x = rng.normal(size=36)
    np.testing.assert_allclose(E(x), P(x))
    assert E.width == 5 and E.stored == 36 * 5
    with pytest.raises(ValueError):
        P.permuted([0, 0, 1])


def test_ell_padding_and_spmv_traffic() -> None:
    m = fem.refine_uniform(fem.l_shape_mesh(2))
    K = fem.stiffness_matrix(m)
    E = ELLMatrix.from_csr(K)
    assert E.stored >= K.nnz
    x = np.arange(K.shape[0], dtype=float)
    np.testing.assert_allclose(E(x), K(x))
    # CSR: 12 bytes per non-zero plus vectors: intensity about 1/6 flop/byte
    intensity = 2 * K.nnz / spmv_bytes(K)
    assert 0.1 < intensity < 1 / 6
    assert spmv_bytes(E) > spmv_bytes(K) - 4 * (K.shape[0] + 1)


# --------------------------------------------------------------------------
# Reordering and fill
# --------------------------------------------------------------------------


def test_rcm_recovers_the_bandwidth_of_a_shuffled_poisson_matrix() -> None:
    A = poisson_2d_csr(20)
    shuffled = A.permuted(np.random.default_rng(1).permutation(400))
    perm = hl.reverse_cuthill_mckee(shuffled)
    assert sorted(perm) == list(range(400))
    ours = hl.bandwidth(shuffled.permuted(perm))
    ref = hl.bandwidth(
        shuffled.permuted(scipy_rcm(_scipy(shuffled), symmetric_mode=True))
    )
    assert hl.bandwidth(shuffled) > 10 * ours
    assert ours <= ref + 2


def test_rcm_handles_disconnected_graphs() -> None:
    A = poisson_2d_csr(4)
    coo = A.to_coo()
    B = CSRMatrix.from_coo(
        type(coo)(
            np.r_[coo.rows, coo.rows + 16],
            np.r_[coo.cols, coo.cols + 16],
            np.r_[coo.vals, coo.vals],
            (32, 32),
        )
    )
    perm = hl.reverse_cuthill_mckee(B)
    assert sorted(perm) == list(range(32))
    assert hl.bandwidth(B.permuted(perm)) <= 4


def _structural_cholesky_nnz(A: np.ndarray) -> int:
    """Boolean elimination: the exact structural count, no cancellation."""
    S = A != 0
    n = len(S)
    for k in range(n):
        nb = np.flatnonzero(S[k + 1 :, k]) + k + 1
        S[np.ix_(nb, nb)] = True
    return int(np.tril(S).sum())


@pytest.mark.parametrize("order", ["natural", "rcm", "nd"])
def test_symbolic_cholesky_counts_the_structural_non_zeros(order) -> None:
    N = 9
    A = poisson_2d_csr(N)
    perm = {
        "natural": None,
        "rcm": hl.reverse_cuthill_mckee(A),
        "nd": hl.nested_dissection_grid(N),
    }[order]
    Ad = A.to_dense() if perm is None else A.to_dense()[np.ix_(perm, perm)]
    res = hl.symbolic_cholesky(A, perm)
    assert res.nnz_L == _structural_cholesky_nnz(Ad)
    assert res.fill == res.nnz_L - N * N - (A.nnz - N * N) // 2
    # numerically the factor has at most that many non-zeros
    L = np.linalg.cholesky(Ad)
    assert np.sum(np.abs(L) > 1e-13) <= res.nnz_L


def test_nested_dissection_beats_banded_orderings_from_n_31() -> None:
    for N in (15, 31):
        A = poisson_2d_csr(N)
        nd = hl.symbolic_cholesky(A, hl.nested_dissection_grid(N)).nnz_L
        natural = hl.symbolic_cholesky(A).nnz_L
        rcm = hl.symbolic_cholesky(A, hl.reverse_cuthill_mckee(A)).nnz_L
        assert nd < rcm < natural
    perm = hl.nested_dissection_grid(31)
    assert sorted(perm) == list(range(31 * 31))


def test_elimination_tree_of_a_tridiagonal_matrix_is_a_path() -> None:
    res = hl.symbolic_cholesky(laplacian_1d_csr(6))
    np.testing.assert_array_equal(res.parent, [1, 2, 3, 4, 5, -1])
    assert res.fill == 0


# --------------------------------------------------------------------------
# Preconditioners
# --------------------------------------------------------------------------


def test_ilu0_is_exact_for_tridiagonal_and_matches_the_pattern() -> None:
    A = laplacian_1d_csr(30)
    M = hl.ilu0(A)
    b = np.random.default_rng(2).normal(size=30)
    np.testing.assert_allclose(A(M(b)), b, atol=1e-10)
    assert it.pcg(A, b, M, tol=1e-12).iterations == 1
    # on the 2D Poisson matrix: L U equals A on the pattern of A
    P = poisson_2d_csr(6)
    F = hl.ilu0(P)
    L = np.zeros((36, 36))
    U = np.zeros((36, 36))
    rows = np.repeat(np.arange(36), np.diff(P.indptr))
    lower = P.indices < rows
    L[rows[lower], P.indices[lower]] = F.lu[lower]
    L[np.arange(36), np.arange(36)] = 1
    U[rows[~lower], P.indices[~lower]] = F.lu[~lower]
    LU = L @ U
    Pd = P.to_dense()
    np.testing.assert_allclose(LU[Pd != 0], Pd[Pd != 0], atol=1e-12)


def test_ilu0_reduces_cg_iterations() -> None:
    A = poisson_2d_csr(24)
    b = np.ones(A.shape[0])
    plain = it.cg(A, b, tol=1e-8).iterations
    ilu = it.pcg(A, b, hl.ilu0(A), tol=1e-8).iterations
    assert ilu < 0.6 * plain


def test_two_level_schwarz_stays_bounded_where_one_level_grows() -> None:
    N = 48
    A = poisson_2d_csr(N)
    b = np.random.default_rng(0).normal(size=N * N)
    one, two = [], []
    for q in (2, 16):
        parts = pt.block_partition(N, q, q)
        one.append(it.pcg(A, b, hl.additive_schwarz(A, parts, 1), tol=1e-8).iterations)
        two.append(
            it.pcg(A, b, hl.additive_schwarz(A, parts, 1, True), tol=1e-8).iterations
        )
    assert one[1] > 1.8 * one[0]
    assert two[1] < 0.7 * one[1]
    assert two[1] < 1.6 * two[0]


def test_schwarz_with_one_subdomain_is_an_exact_solve() -> None:
    A = poisson_2d_csr(6)
    b = np.random.default_rng(3).normal(size=36)
    M = hl.additive_schwarz(A, np.zeros(36, dtype=int), overlap=0)
    np.testing.assert_allclose(A(M(b)), b, atol=1e-10)


def test_schwarz_accepts_any_part_labels() -> None:
    # labels only name the parts: gaps and negative labels change nothing
    A = poisson_2d_csr(6)
    r = np.random.default_rng(8).normal(size=36)
    labels = np.arange(36) // 12
    for coarse in (False, True):
        ref = hl.additive_schwarz(A, labels, 1, coarse)(r)
        for other in ([0, 1, 3], [-1, 0, 1]):
            M = hl.additive_schwarz(A, np.array(other)[labels], 1, coarse)
            np.testing.assert_allclose(M(r), ref, rtol=1e-12)


def test_amg_iterations_stay_bounded_on_refined_fem_meshes() -> None:
    iters_amg, iters_cg = [], []
    for n in (8, 16, 32, 64):
        m = fem.square_mesh(n)
        K = fem.stiffness_matrix(m).submatrix(m.free)
        b = np.ones(K.shape[0])
        amg = hl.smoothed_aggregation_amg(K)
        assert amg.operator_complexity < 2.0
        iters_amg.append(it.pcg(K, b, amg.preconditioner(), tol=1e-8).iterations)
        iters_cg.append(it.cg(K, b, tol=1e-8).iterations)
    # CG doubles per refinement (64x more unknowns: 8x the iterations);
    # AMG grows only slowly
    assert iters_cg[-1] > 6 * iters_cg[0]
    assert max(iters_amg) <= 1.6 * min(iters_amg)
    assert iters_cg[-1] > 5 * iters_amg[-1]


def test_amg_works_on_an_unstructured_mesh_and_coarsens() -> None:
    m = fem.refine_uniform(
        fem.refine_marked(fem.refine_uniform(fem.l_shape_mesh(4)), np.arange(40))
    )
    K = fem.stiffness_matrix(m).submatrix(m.free)
    amg = hl.smoothed_aggregation_amg(K)
    sizes = [M.shape[0] for M in amg.A]
    assert sizes == sorted(sizes, reverse=True) and amg.levels >= 3
    b = np.ones(K.shape[0])
    r = it.pcg(K, b, amg.preconditioner(), tol=1e-10)
    assert r.converged and r.iterations < 25
    assert all(M.is_symmetric(1e-10) for M in amg.A)


# --------------------------------------------------------------------------
# Krylov methods
# --------------------------------------------------------------------------


def test_cg_counted_matches_chapter_6_and_counts_two_reductions() -> None:
    A = poisson_2d_csr(16)
    b = np.random.default_rng(4).normal(size=256)
    ours = hl.cg_counted(A, b, tol=1e-10)
    ref = it.cg(A, b, tol=1e-10)
    assert ours.iterations == ref.iterations
    np.testing.assert_allclose(ours.x, ref.x, atol=1e-10)
    assert ours.reductions == 2 * ours.iterations + 1
    assert ours.matvecs == ours.iterations


def test_pipelined_cg_matches_cg_with_one_reduction_per_step() -> None:
    A = poisson_2d_csr(16)
    b = np.random.default_rng(5).normal(size=256)
    c = hl.cg_counted(A, b, tol=1e-10)
    p = hl.pipelined_cg(A, b, tol=1e-10)
    assert abs(p.iterations - c.iterations) <= 1
    np.testing.assert_allclose(p.x, c.x, atol=1e-8)
    k = min(len(p.residuals), len(c.residuals), 40)
    np.testing.assert_allclose(p.residuals[:k], c.residuals[:k], rtol=1e-6)
    assert p.reductions <= p.iterations + 2


def test_s_step_cg_with_s_1_is_cg_and_bases_behave_as_expected() -> None:
    A = poisson_2d_csr(31)
    b = np.random.default_rng(6).normal(size=961)
    c = hl.cg_counted(A, b, tol=1e-8)
    for basis in hl.BASES:
        r = hl.s_step_cg(A, b, 1, basis, tol=1e-8)
        assert r.iterations == c.iterations
        np.testing.assert_allclose(r.x, c.x, atol=1e-8)
    # well conditioned bases: CG's work in 1/s of the reductions
    for basis in ("newton", "chebyshev"):
        r = hl.s_step_cg(A, b, 8, basis, tol=1e-8)
        assert r.converged
        assert r.reductions <= c.reductions / 8 + 3
        assert r.matvecs - 20 <= 1.3 * c.matvecs
    # the monomial basis breaks down for large s
    assert not hl.s_step_cg(A, b, 12, "monomial", tol=1e-8).converged
    assert hl.s_step_cg(A, b, 12, "chebyshev", tol=1e-8).converged


def test_zero_right_hand_side_is_solved_at_once() -> None:
    A = poisson_2d_csr(5)
    for solve in (hl.cg_counted, hl.pipelined_cg, hl.s_step_cg):
        r = solve(A, np.zeros(25))
        assert r.converged and r.iterations == 0
        np.testing.assert_array_equal(r.x, 0.0)


def test_s_step_cg_counts_the_lanczos_steps_of_its_setup() -> None:
    for n, steps in ((5, 5), (40, 20)):  # at most n steps on n unknowns
        A = np.diag(np.arange(1.0, n + 1))
        b = np.ones(n)
        free = hl.s_step_cg(A, b, 1, bounds=(1.0, float(n)))
        assert hl.s_step_cg(A, b, 1).matvecs - free.matvecs == steps


def test_monomial_s_step_cg_loses_the_true_residual() -> None:
    # the updated residual still falls below the tolerance, b - A x does not
    A = poisson_2d_csr(31)
    b = np.random.default_rng(6).normal(size=961)

    def true_residual(basis: str, s: int) -> float:
        r = hl.s_step_cg(A, b, s, basis, tol=1e-10)
        assert r.converged and r.residuals[-1] <= 1e-10
        return float(np.linalg.norm(b - A(r.x)) / np.linalg.norm(b))

    assert true_residual("monomial", 6) < 1e-9
    assert true_residual("monomial", 10) > 1e-6
    assert true_residual("chebyshev", 10) < 2e-10


def test_pipelined_cg_stagnates_above_cg() -> None:
    for N in (15, 31):
        A = poisson_2d_csr(N)
        b = np.random.default_rng(6).normal(size=N * N)
        best = {}
        for solve in (hl.cg_counted, hl.pipelined_cg):
            runs = [solve(A, b, tol=0.0, maxiter=k * N).x for k in (4, 5, 6, 8)]
            best[solve] = min(np.linalg.norm(b - A(x)) for x in runs)
        assert 30 * best[hl.cg_counted] < best[hl.pipelined_cg]
        assert best[hl.pipelined_cg] < 3e4 * best[hl.cg_counted]


def test_eigenvalue_bounds_bracket_the_poisson_spectrum() -> None:
    N = 15
    A = poisson_2d_csr(N)
    lo, hi = hl.eigenvalue_bounds(A)
    scale = (N + 1) ** 2  # poisson_2d_csr includes 1/h^2
    true_lo = 8 * scale * np.sin(np.pi / (2 * (N + 1))) ** 2
    true_hi = 8 * scale * np.cos(np.pi / (2 * (N + 1))) ** 2
    assert true_hi <= hi <= 1.1 * true_hi
    assert true_lo <= lo <= 3 * true_lo  # Ritz values lie inside the spectrum


# --------------------------------------------------------------------------
# Mixed precision
# --------------------------------------------------------------------------


def test_low_precision_lu_has_a_backward_error_of_the_format() -> None:
    A = hl.matrix_with_condition(30, 10.0, rng=1)
    assert np.linalg.cond(A) == pytest.approx(10.0, rel=1e-6)
    for fmt, u in (("float32", 2.0**-24), ("bfloat16", 2.0**-8)):
        perm, F = hl.lu_low_precision(A, fmt)
        L = np.tril(F, -1) + np.eye(30)
        U = np.triu(F)
        err = np.max(np.abs(L @ U - A[perm])) / np.max(np.abs(A))
        assert u / 100 < err < 50 * u


def test_refinement_reaches_double_precision_when_kappa_u_is_small() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=50)
    A = hl.matrix_with_condition(50, 1e4, rng=2)
    r = hl.mixed_precision_refinement(A, A @ x, "float32", 6, x)
    assert r.errors[0] > 1e-6 and r.errors[-1] < 1e-12
    assert np.all(np.diff(r.errors[:3]) < 0)
    # bfloat16: kappa u ~ 4 > 1 for kappa 1e3, no convergence
    A2 = hl.matrix_with_condition(50, 1e3, rng=3)
    bad = hl.mixed_precision_refinement(A2, A2 @ x, "bfloat16", 6, x)
    assert bad.errors[-1] > 1e-2
    good = hl.mixed_precision_refinement(
        hl.matrix_with_condition(50, 10.0, rng=4),
        hl.matrix_with_condition(50, 10.0, rng=4) @ x,
        "bfloat16",
        12,
        x,
    )
    assert good.errors[-1] < 1e-10


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        hl.s_step_cg(poisson_2d_csr(4), np.ones(16), 0)
    with pytest.raises(ValueError):
        hl.s_step_cg(poisson_2d_csr(4), np.ones(16), 2, "legendre")
    with pytest.raises(ValueError):
        hl.matrix_with_condition(5, 0.5)
    with pytest.raises(ValueError):
        hl.nested_dissection_grid(0)
    with pytest.raises(ValueError):
        hl.additive_schwarz(poisson_2d_csr(3), np.zeros(4, dtype=int))
