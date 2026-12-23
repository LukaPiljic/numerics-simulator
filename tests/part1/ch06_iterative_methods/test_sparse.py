"""Tests for numprog.part1.ch06_iterative_methods.sparse: CSR storage checked against
scipy.sparse and the matrix-free operators of chapter 6, and used by the iterative
solvers."""

import numpy as np
import pytest
import scipy.sparse as sp

from numprog.part1.ch06_iterative_methods import iterative as it
from numprog.part1.ch06_iterative_methods import sparse as spm


def _random_sparse(m: int, n: int, density: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, n))
    A[rng.random((m, n)) > density] = 0.0
    return A


@pytest.mark.parametrize("seed", range(5))
def test_from_dense_matches_scipy_layout(seed: int) -> None:
    A = _random_sparse(7, 5, 0.4, seed)
    ours = spm.CSRMatrix.from_dense(A)
    ref = sp.csr_matrix(A)
    ref.sort_indices()
    np.testing.assert_array_equal(ours.indptr, ref.indptr)
    np.testing.assert_array_equal(ours.indices, ref.indices)
    np.testing.assert_array_equal(ours.data, ref.data)
    np.testing.assert_array_equal(ours.to_dense(), A)


def test_coo_sums_duplicates_like_assembly() -> None:
    # two "elements" both add into entry (1, 1): assembly relies on summing
    coo = spm.COOMatrix(
        [0, 1, 1, 1, 2], [0, 1, 1, 2, 2], [1.0, 2.0, 3.0, 4.0, 5.0], (3, 3)
    )
    A = coo.to_csr()
    assert A.nnz == 4
    np.testing.assert_array_equal(
        A.to_dense(), [[1.0, 0.0, 0.0], [0.0, 5.0, 4.0], [0.0, 0.0, 5.0]]
    )
    ref = sp.coo_matrix((coo.vals, (coo.rows, coo.cols)), shape=(3, 3)).toarray()
    np.testing.assert_array_equal(A.to_dense(), ref)


@pytest.mark.parametrize("seed", range(5))
def test_spmv_equals_dense_and_kernel(seed: int) -> None:
    A = _random_sparse(30, 20, 0.2, seed)
    x = np.random.default_rng(seed + 100).standard_normal(20)
    S = spm.CSRMatrix.from_dense(A)
    np.testing.assert_allclose(S(x), A @ x, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(S @ x, A @ x, rtol=1e-13, atol=1e-13)
    y = np.empty(30)
    spm.csr_spmv_kernel(S.indptr, S.indices, S.data, x, y)
    np.testing.assert_allclose(y, A @ x, rtol=1e-13, atol=1e-13)
    E = spm.ELLMatrix.from_csr(S)
    y2 = np.empty(30)
    spm.ell_spmv_kernel(E.indices, E.data, x, y2)
    np.testing.assert_allclose(y2, A @ x, rtol=1e-13, atol=1e-13)


def test_empty_rows_and_empty_matrix() -> None:
    A = np.zeros((4, 4))
    A[2, 1] = 3.0
    S = spm.CSRMatrix.from_dense(A)
    np.testing.assert_array_equal(S.indptr, [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(S(np.ones(4)), [0.0, 0.0, 3.0, 0.0])
    Z = spm.CSRMatrix.from_dense(np.zeros((3, 2)))
    assert Z.nnz == 0
    np.testing.assert_array_equal(Z(np.ones(2)), np.zeros(3))


def test_transpose_diagonal_and_symmetry() -> None:
    A = _random_sparse(6, 4, 0.5, 1)
    S = spm.CSRMatrix.from_dense(A)
    np.testing.assert_array_equal(S.T.to_dense(), A.T)
    B = _random_sparse(5, 5, 0.6, 2)
    B[np.diag_indices(5)] = [1.0, 0.0, 3.0, 4.0, 5.0]
    np.testing.assert_array_equal(spm.CSRMatrix.from_dense(B).diagonal(), np.diag(B))
    assert spm.CSRMatrix.from_dense(B + B.T).is_symmetric()
    C = B + B.T
    C[0, 4] += 1.0
    assert not spm.CSRMatrix.from_dense(C).is_symmetric()
    assert not S.is_symmetric()  # not even square


def test_csr_is_immutable_and_copies_input() -> None:
    data = np.array([1.0, 2.0])
    S = spm.CSRMatrix([0, 1, 2], [0, 1], data, (2, 2))
    data[0] = 99.0
    assert S.data[0] == 1.0
    with pytest.raises(ValueError):
        S.data[0] = 5.0


@pytest.mark.parametrize(
    "args",
    [
        ([1, 1, 2], [0, 1], [1.0, 2.0], (2, 2)),  # indptr does not start at 0
        ([0, 2, 1], [0, 1], [1.0, 2.0], (2, 2)),  # decreasing
        ([0, 1, 2], [0, 5], [1.0, 2.0], (2, 2)),  # column out of range
        ([0, 2, 2], [1, 0], [1.0, 2.0], (2, 2)),  # unsorted in a row
        ([0, 2, 2], [1, 1], [1.0, 2.0], (2, 2)),  # duplicate in a row
        ([0, 1], [0], [1.0], (2, 2)),  # indptr too short
    ],
)
def test_invalid_csr_is_rejected(args) -> None:
    with pytest.raises(ValueError):
        spm.CSRMatrix(*args)


def test_coo_to_csr_with_32_bit_indices() -> None:
    """In the browser (WebAssembly) np.intp has 32 bits. The position
    row * n + column of a 70,000 x 70,000 matrix needs more."""
    n = 70_000
    rows, cols = np.array([0, 50_000, n - 1, n - 1]), np.array([1, 7, 0, n - 1])
    coo = spm.COOMatrix(rows, cols, [1.0, 2.0, 3.0, 4.0], (n, n))
    for name in ("rows", "cols"):
        object.__setattr__(coo, name, getattr(coo, name).astype(np.int32))
    A = spm.CSRMatrix.from_coo(coo)
    np.testing.assert_array_equal(A.indices, cols)
    np.testing.assert_array_equal(np.flatnonzero(np.diff(A.indptr)), [0, 50_000, n - 1])
    np.testing.assert_array_equal(A.data, [1.0, 2.0, 3.0, 4.0])


def test_coo_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        spm.COOMatrix([0, 3], [0, 0], [1.0, 1.0], (3, 3))
    with pytest.raises(ValueError):
        spm.COOMatrix([0], [0, 1], [1.0], (3, 3))


@pytest.mark.parametrize("N", [1, 2, 5, 9])
@pytest.mark.parametrize("shift", [0.0, 3.5])
def test_poisson_csr_equals_matrix_free_operator(N: int, shift: float) -> None:
    S = spm.poisson_2d_csr(N, shift)
    P = it.poisson_2d(N, shift)
    np.testing.assert_allclose(S.to_dense(), P.to_dense(), rtol=1e-14)
    u = np.random.default_rng(N).standard_normal(N * N)
    np.testing.assert_allclose(S(u), P(u), rtol=1e-12)
    assert S.nnz == 5 * N * N - 4 * N  # 5-point stencil minus the boundary
    assert S.is_symmetric()


def test_laplacian_1d() -> None:
    T = spm.laplacian_1d_csr(4).to_dense()
    np.testing.assert_array_equal(T, 2 * np.eye(4) - np.eye(4, k=1) - np.eye(4, k=-1))
    with pytest.raises(ValueError):
        spm.laplacian_1d_csr(0)


# ---- the chapter 6 solvers accept a CSRMatrix -----------------------------


def test_cg_on_csr_equals_cg_on_matrix_free() -> None:
    N = 15
    b = np.random.default_rng(0).standard_normal(N * N)
    r_free = it.cg(it.poisson_2d(N), b, tol=1e-10)
    r_csr = it.cg(spm.poisson_2d_csr(N), b, tol=1e-10)
    assert r_csr.converged
    assert r_csr.iterations == r_free.iterations  # same arithmetic up to rounding
    np.testing.assert_allclose(r_csr.x, r_free.x, rtol=1e-8)


def test_pcg_jacobi_gmres_bicgstab_on_csr() -> None:
    N = 9
    A = spm.poisson_2d_csr(N)
    b = np.ones(N * N)
    x_ref = np.linalg.solve(A.to_dense(), b)
    for result in (
        it.pcg(A, b, it.jacobi_preconditioner(A), tol=1e-10),
        it.gmres(A, b, restart=30, tol=1e-10),
        it.bicgstab(A, b, tol=1e-10),
        it.jacobi(A, b, tol=1e-8, maxiter=20_000),
    ):
        assert result.converged
        np.testing.assert_allclose(result.x, x_ref, rtol=1e-5)


def test_gauss_seidel_on_csr_matches_dense_sweep() -> None:
    A_dense = _random_sparse(12, 12, 0.3, 4)
    A_dense += np.diag(np.abs(A_dense).sum(axis=1) + 1.0)  # diagonally dominant
    b = np.arange(12.0)
    r_dense = it.gauss_seidel(A_dense, b, tol=1e-12)
    r_csr = it.gauss_seidel(spm.CSRMatrix.from_dense(A_dense), b, tol=1e-12)
    assert r_csr.iterations == r_dense.iterations
    np.testing.assert_allclose(r_csr.x, r_dense.x, rtol=1e-10)
    r_sor = it.sor(spm.CSRMatrix.from_dense(A_dense), b, omega=1.2, tol=1e-10)
    assert r_sor.converged


def test_cg_rejects_non_symmetric_csr() -> None:
    A = spm.CSRMatrix.from_dense([[2.0, 1.0], [0.0, 2.0]])
    with pytest.raises(ValueError, match="symmetric"):
        it.cg(A, np.ones(2))


def test_solvers_reject_rectangular_csr() -> None:
    A = spm.CSRMatrix.from_dense(np.ones((3, 2)))
    for solver in (it.gmres, it.bicgstab, it.jacobi):
        with pytest.raises(ValueError, match="square"):
            solver(A, np.ones(3))


def test_spmv_kernels_compile_with_numba() -> None:
    numba = pytest.importorskip("numba")
    S = spm.poisson_2d_csr(8)
    E = spm.ELLMatrix.from_csr(S)
    x = np.arange(64.0)
    y1, y2 = np.empty(64), np.empty(64)
    numba.njit(spm.csr_spmv_kernel)(S.indptr, S.indices, S.data, x, y1)
    numba.njit(spm.ell_spmv_kernel)(E.indices, E.data, x, y2)
    np.testing.assert_allclose(y1, S @ x)
    np.testing.assert_allclose(y2, S @ x)


# --- edge cases and the remaining operations, against scipy.sparse -------------


def test_ell_of_a_matrix_without_stored_entries() -> None:
    for shape in ((3, 3), (4, 2)):
        Z = spm.CSRMatrix.from_dense(np.zeros(shape))
        E = spm.ELLMatrix.from_csr(Z)
        assert E.width == 0 and E.stored == 0
        np.testing.assert_array_equal(E(np.ones(shape[1])), np.zeros(shape[0]))
        y = np.full(shape[0], np.nan)
        spm.ell_spmv_kernel(E.indices, E.data, np.ones(shape[1]), y)
        np.testing.assert_array_equal(y, np.zeros(shape[0]))


def test_ell_checks_the_length_of_x_like_csr() -> None:
    S = spm.poisson_2d_csr(2)
    E = spm.ELLMatrix.from_csr(S)
    for bad in (np.ones(9), np.ones(3), np.ones((4, 1))):
        with pytest.raises(ValueError, match="x must have shape"):
            S(bad)
        with pytest.raises(ValueError, match="x must have shape"):
            E(bad)


def test_from_dense_keeps_nan_entries_like_scipy() -> None:
    A = np.array([[np.nan, 1.0, 0.0], [0.0, 0.0, np.inf], [2.0, np.nan, 0.0]])
    ours = spm.CSRMatrix.from_dense(A)
    ref = sp.csr_matrix(A)
    ref.sort_indices()
    np.testing.assert_array_equal(ours.indptr, ref.indptr)
    np.testing.assert_array_equal(ours.indices, ref.indices)
    np.testing.assert_array_equal(ours.data, ref.data)  # NaN == NaN here
    np.testing.assert_array_equal(ours.to_dense(), A)
    # with a threshold, small entries go but NaN stays
    T = spm.CSRMatrix.from_dense([[np.nan, 1e-9], [0.5, 2.0]], tol=1e-6)
    np.testing.assert_array_equal(T.indices, [0, 0, 1])


_S3 = spm.laplacian_1d_csr(3)
_Z3 = np.array([1.0, 1j, 2.0])  # complex arrays used to lose Im silently


@pytest.mark.parametrize(
    "call, name",
    [
        (lambda: spm.CSRMatrix.from_dense(np.array([[1.0, 1j], [0, 1]])), "A"),
        (lambda: spm.COOMatrix([0], [0], np.array([1j]), (1, 1)), "vals"),
        (lambda: spm.CSRMatrix([0, 1], [0], np.array([2 + 1j]), (1, 1)), "data"),
        (lambda: _S3(_Z3), "x"),
        (lambda: spm.ELLMatrix.from_csr(_S3)(_Z3), "x"),
        (lambda: _S3.scaled_rows(_Z3), "d"),
    ],
)
def test_complex_values_and_vectors_are_refused(call, name) -> None:
    with pytest.raises(ValueError, match=f"{name} must be real"):
        call()


def test_submatrix_matches_scipy_indexing() -> None:
    A = _random_sparse(8, 6, 0.5, 11)
    S, ref = spm.CSRMatrix.from_dense(A), sp.csr_matrix(A)
    rows, cols = [5, 0, 3, 7], [4, 1, 2]  # unsorted, rectangular result
    np.testing.assert_array_equal(
        S.submatrix(rows, cols).to_dense(), ref[rows][:, cols].toarray()
    )
    B = _random_sparse(6, 6, 0.5, 12)
    keep = [4, 1, 2]  # cols default to rows
    np.testing.assert_array_equal(
        spm.CSRMatrix.from_dense(B).submatrix(keep).to_dense(), B[np.ix_(keep, keep)]
    )
    for bad in ([0, 0], [8], []):
        with pytest.raises(ValueError, match="submatrix"):
            S.submatrix(bad, [0])


def test_permuted_is_p_a_p_transpose() -> None:
    A = _random_sparse(7, 7, 0.5, 13)  # non-symmetric
    perm = np.random.default_rng(14).permutation(7)
    assert not np.array_equal(perm[perm], np.arange(7))  # not its own inverse
    P = sp.identity(7, format="csr")[perm]  # row k of P A is row perm[k] of A
    ref = (P @ sp.csr_matrix(A) @ P.T).toarray()
    got = spm.CSRMatrix.from_dense(A).permuted(perm)
    np.testing.assert_array_equal(got.to_dense(), ref)
    np.testing.assert_array_equal(got.to_dense(), A[np.ix_(perm, perm)])
    with pytest.raises(ValueError, match="permutation"):
        spm.CSRMatrix.from_dense(A).permuted([0, 1, 2, 3, 4, 5, 5])


def test_matmat_matches_scipy_for_rectangular_factors() -> None:
    A = _random_sparse(5, 7, 0.4, 15)
    B = _random_sparse(7, 4, 0.4, 16)
    got = spm.CSRMatrix.from_dense(A).matmat(spm.CSRMatrix.from_dense(B))
    assert got.shape == (5, 4)
    ref = (sp.csr_matrix(A) @ sp.csr_matrix(B)).toarray()
    np.testing.assert_allclose(got.to_dense(), ref, rtol=1e-14, atol=1e-14)
    with pytest.raises(ValueError, match="do not match"):
        spm.CSRMatrix.from_dense(A).matmat(spm.CSRMatrix.from_dense(A))


def test_scaled_rows_is_diag_times_a() -> None:
    A = _random_sparse(4, 6, 0.6, 17)  # rectangular: rows and columns differ
    d = np.array([2.0, -1.0, 0.5, 3.0])
    got = spm.CSRMatrix.from_dense(A).scaled_rows(d)
    np.testing.assert_allclose(
        got.to_dense(), (sp.diags(d) @ sp.csr_matrix(A)).toarray()
    )
    S = spm.CSRMatrix.from_dense(A)
    # too long first: the old code silently used its first 4 entries
    for bad in (np.ones(5), np.ones(6), np.ones(3), np.ones((4, 1))):
        with pytest.raises(ValueError, match="d must have shape"):
            S.scaled_rows(bad)


def test_spmv_bytes_counts_values_indices_indptr_and_vectors() -> None:
    A = _random_sparse(9, 5, 0.4, 18)
    S = spm.CSRMatrix.from_dense(A)
    m, n, nnz = 9, 5, np.count_nonzero(A)
    assert spm.spmv_bytes(S) == 12 * nnz + 4 * (m + 1) + 8 * (m + n)
    assert spm.spmv_bytes(S, index_bytes=8) == 16 * nnz + 8 * (m + 1) + 8 * (m + n)
    E = spm.ELLMatrix.from_csr(S)
    width = int(np.max(np.count_nonzero(A, axis=1)))
    assert spm.spmv_bytes(E) == 12 * m * width + 8 * (m + n)
    # the 5-point matrix: 2 nnz / bytes is about 1/8 flop/byte, below the
    # 1/6 of values and indices alone
    P = spm.poisson_2d_csr(100)
    intensity = 2 * P.nnz / spm.spmv_bytes(P)
    assert 0.12 < intensity < 0.13 < 1 / 6
    assert 2 * P.nnz / (12 * P.nnz) == pytest.approx(1 / 6)
