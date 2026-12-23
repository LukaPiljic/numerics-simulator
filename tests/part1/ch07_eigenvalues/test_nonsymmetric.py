"""Tests for numprog.part1.ch07_eigenvalues.nonsymmetric."""

import numpy as np
import pytest

from numprog.part1.ch06_iterative_methods.iterative import poisson_2d
from numprog.part1.ch07_eigenvalues.eigen import lanczos
from numprog.part1.ch07_eigenvalues.nonsymmetric import (
    arnoldi,
    arnoldi_step,
    hessenberg,
    pinv,
    qr_iteration_general,
)


def _with_spectrum(spectrum, seed: int = 0):
    """A = S diag(spectrum) S^-1 with a random, well-conditioned S (real)."""
    n = len(spectrum)
    rng = np.random.default_rng(seed)
    S = np.eye(n) + 0.3 * rng.standard_normal((n, n))
    return S @ np.diag(spectrum) @ np.linalg.inv(S)


def _matched(ours, ref, atol):
    """Every reference eigenvalue has one of ours within atol (and vice versa)."""
    assert len(ours) == len(ref)
    for z in ref:
        assert np.min(np.abs(ours - z)) < atol
    for z in ours:
        assert np.min(np.abs(ref - z)) < atol


# --------------------------------------------------------------------------
# Hessenberg form
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 7, 20])
def test_hessenberg_form_and_similarity(n: int) -> None:
    A = np.random.default_rng(n).standard_normal((n, n))
    A_copy = A.copy()
    H, Q = hessenberg(A)
    assert np.all(np.tril(H, -2) == 0.0)  # exact zeros below the subdiagonal
    np.testing.assert_allclose(Q.T @ Q, np.eye(n), atol=1e-14)
    np.testing.assert_allclose(Q @ H @ Q.T, A, atol=1e-13)
    _matched(np.linalg.eigvals(H), np.linalg.eigvals(A), 1e-10)
    np.testing.assert_array_equal(A, A_copy)


def test_hessenberg_of_a_symmetric_matrix_is_tridiagonal() -> None:
    B = np.random.default_rng(1).standard_normal((8, 8))
    H, _ = hessenberg(B + B.T)
    np.testing.assert_allclose(np.triu(H, 2), 0.0, atol=1e-13)
    np.testing.assert_allclose(H, H.T, atol=1e-13)


def test_hessenberg_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="square"):
        hessenberg(np.ones((2, 3)))
    with pytest.raises(ValueError, match="finite"):
        hessenberg([[1.0, np.inf], [0.0, 1.0]])


# --------------------------------------------------------------------------
# QR algorithm for the real Schur form
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 5, 9, 30])
def test_general_qr_matches_numpy_including_complex_pairs(n: int) -> None:
    A = np.random.default_rng(10 + n).standard_normal((n, n))
    res = qr_iteration_general(A)
    assert res.converged
    ref = np.linalg.eigvals(A)
    _matched(res.eigenvalues, ref, 1e-10)
    # A = Z T Z^T with Z orthogonal and T quasi upper triangular
    np.testing.assert_allclose(res.Z.T @ res.Z, np.eye(n), atol=1e-13)
    np.testing.assert_allclose(res.Z @ res.T @ res.Z.T, A, atol=1e-12)
    assert np.all(np.tril(res.T, -2) == 0.0)
    sub = np.diag(res.T, -1)
    assert not np.any((sub[:-1] != 0) & (sub[1:] != 0))  # blocks are at most 2 x 2
    # a 2 x 2 block means a complex pair, a real eigenvalue a 1 x 1 block
    assert 2 * np.count_nonzero(sub) == np.count_nonzero(ref.imag)
    if n > 1:
        assert res.subdiagonals.shape == (res.iterations + 1, n - 1)


def test_general_qr_rotation_and_roots_of_unity() -> None:
    phi = 0.4
    R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    lam = qr_iteration_general(R).eigenvalues
    np.testing.assert_allclose(np.sort(np.angle(lam)), [-phi, phi], atol=1e-14)
    # the cyclic shift: all eigenvalues on the unit circle; the plain shifts
    # stall here and only the exceptional shift gets the iteration moving
    P = np.roll(np.eye(6), 1, axis=0)
    res = qr_iteration_general(P)
    assert res.converged
    _matched(res.eigenvalues, np.exp(2j * np.pi * np.arange(6) / 6), 1e-12)


def test_plain_qr_subdiagonal_decays_with_the_eigenvalue_ratio() -> None:
    lam = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    A = _with_spectrum(lam, seed=3)
    res = qr_iteration_general(A, shift="none")
    assert res.converged
    _matched(res.eigenvalues, lam, 1e-9)
    # h_{n,n-1} decays like |lambda_n / lambda_{n-1}|^k = (1/2)^k
    h = res.subdiagonals[:, -1]
    k = np.arange(len(h))
    fit = (k > 3) & (h > 1e-12)
    slope = np.polyfit(k[fit], np.log(h[fit]), 1)[0]
    assert slope == pytest.approx(np.log(0.5), rel=0.05)


def test_francis_shifts_converge_quadratically() -> None:
    lam = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    A = _with_spectrum(lam, seed=3)
    plain = qr_iteration_general(A, shift="none")
    res = qr_iteration_general(A)
    assert res.iterations <= 3 * len(lam) and 10 * res.iterations < plain.iterations
    # the last subdiagonal entry squares per step: h_{k+1} ~ C h_k^2 with a
    # steady C, while the linear factor h_{k+1} / h_k collapses
    h = res.subdiagonals[:, -1]
    h = h[1 : np.argmax(h == 0)]
    q = h[1:] / h[:-1] ** 2
    assert len(q) >= 3 and q[-3:].max() < 1.5 * q[-3:].min()
    linear = h[1:] / h[:-1]
    assert linear[-1] < 0.05 * linear[0]


def test_plain_qr_fails_for_eigenvalues_of_equal_modulus() -> None:
    # 1, i, -1, -i: no ratio |lambda_{i+1} / lambda_i| is below 1
    S = np.eye(4) + 0.3 * np.random.default_rng(7).standard_normal((4, 4))
    P = S @ np.roll(np.eye(4), 1, axis=0) @ np.linalg.inv(S)
    plain = qr_iteration_general(P, shift="none", maxiter=300)
    assert not plain.converged and plain.iterations == 300
    res = qr_iteration_general(P)
    assert res.converged
    _matched(res.eigenvalues, np.array([1, 1j, -1, -1j]), 1e-10)


def test_general_qr_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="shift"):
        qr_iteration_general(np.eye(3), shift="wilkinson")
    with pytest.raises(ValueError, match="square"):
        qr_iteration_general(np.ones(3))
    with pytest.raises(ValueError, match="tol"):
        qr_iteration_general(np.eye(3), tol=-1.0)


# --------------------------------------------------------------------------
# Arnoldi
# --------------------------------------------------------------------------


def test_arnoldi_relation_and_orthonormal_basis() -> None:
    A = np.random.default_rng(20).standard_normal((40, 40))
    res = arnoldi(A, 12)
    Q, H = res.Q, res.H
    assert Q.shape == (13, 40) and H.shape == (13, 12) and res.steps == 12
    np.testing.assert_allclose(Q @ Q.T, np.eye(13), atol=1e-13)
    np.testing.assert_allclose(A @ Q[:12].T, Q.T @ H, atol=1e-12)
    assert np.all(np.tril(H, -2) == 0.0)
    assert [len(r) for r in res.ritz_values] == list(range(1, 13))


def test_arnoldi_step_fills_one_column() -> None:
    A = np.random.default_rng(21).standard_normal((10, 10))
    Q, H = np.zeros((3, 10)), np.zeros((3, 2))
    Q[0] = np.ones(10) / np.sqrt(10)
    arnoldi_step(lambda v: A @ v, Q, H, 0)
    h = arnoldi_step(lambda v: A @ v, Q, H, 1)
    np.testing.assert_allclose(H[:2, 1], Q[:2] @ A @ Q[1], atol=1e-13)
    assert h == pytest.approx(np.linalg.norm(A @ Q[1] - Q[:2].T @ H[:2, 1]))
    np.testing.assert_allclose(Q @ Q.T, np.eye(3), atol=1e-13)


def test_arnoldi_outer_ritz_values_converge_first() -> None:
    # eigenvalues 1, 2, ..., 100 of a nonnormal matrix (Schur form T, Q T Q^T)
    n = 100
    lam = np.arange(1.0, n + 1)
    rng = np.random.default_rng(22)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    T = np.diag(lam) + np.triu(rng.standard_normal((n, n)) / np.sqrt(n), 1)
    res = arnoldi(Q @ T @ Q.T, 30)

    def distance(k: int) -> np.ndarray:
        """Distance of every eigenvalue to the nearest Ritz value of step k."""
        theta = res.ritz_values[k - 1]
        return np.array([np.min(np.abs(theta - z)) for z in lam])

    d = distance(30)
    assert d[0] < 1e-2 and d[-1] < 1e-2  # both ends have converged
    assert np.median(d[40:60]) > 0.3  # the interior has not (spacing 1)
    ends = [max(distance(k)[0], distance(k)[-1]) for k in (10, 20, 30)]
    assert ends[0] > 10 * ends[1] > 100 * ends[2]


def test_arnoldi_finds_an_outer_complex_pair() -> None:
    n = 60
    lam = np.linspace(-1.0, 1.0, n - 2)
    B = np.diag(lam)
    A = np.zeros((n, n))
    A[:-2, :-2] = B
    A[-2:, -2:] = [[0.5, -3.0], [3.0, 0.5]]  # eigenvalues 0.5 +- 3i
    Q, _ = np.linalg.qr(np.random.default_rng(23).standard_normal((n, n)))
    res = arnoldi(Q @ A @ Q.T, 20)
    theta = res.ritz_values[-1]
    for z in (0.5 + 3j, 0.5 - 3j):
        assert np.min(np.abs(theta - z)) < 1e-10


def test_arnoldi_stops_on_an_invariant_subspace_with_exact_ritz_values() -> None:
    n = 30
    A = np.diag(np.arange(1.0, n + 1))
    A[0, 1] = 2.0  # nonsymmetric, span{e_1, e_2, e_3} stays invariant
    v0 = np.zeros(n)
    v0[:3] = 1.0
    res = arnoldi(A, 10, v0=v0)
    assert res.steps == 3 and res.Q.shape == (3, n)
    _matched(res.ritz_values[-1], np.array([1.0, 2.0, 3.0]), 1e-12)
    # n steps give the whole spectrum
    B = np.random.default_rng(24).standard_normal((8, 8))
    full = arnoldi(B, 8)
    assert full.steps == 8
    _matched(full.ritz_values[-1], np.linalg.eigvals(B), 1e-10)


def test_arnoldi_on_a_symmetric_operator_is_lanczos() -> None:
    A = poisson_2d(8)  # matrix-free, n from the operator
    res = arnoldi(A, 15)
    ref = lanczos(A, 15)
    H = res.H[:15]
    np.testing.assert_allclose(np.triu(H, 2), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.diag(H), ref.alpha, atol=1e-10)
    np.testing.assert_allclose(np.abs(np.diag(H, -1)), np.abs(ref.beta), atol=1e-10)
    np.testing.assert_allclose(np.diag(H, 1), np.diag(H, -1), atol=1e-10)
    np.testing.assert_allclose(np.sort(res.ritz_values[-1].real), ref.ritz()[0])


def test_arnoldi_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="k >= 1"):
        arnoldi(np.eye(3), 0)
    with pytest.raises(ValueError, match="n"):
        arnoldi(lambda v: v, 2)
    with pytest.raises(ValueError, match="square"):
        arnoldi(np.ones((2, 3)), 1)
    with pytest.raises(ValueError, match="v0"):
        arnoldi(np.eye(3), 2, v0=np.zeros(3))


# --------------------------------------------------------------------------
# Pseudoinverse
# --------------------------------------------------------------------------


def _moore_penrose(A, X, atol) -> None:
    np.testing.assert_allclose(A @ X @ A, A, atol=atol)
    np.testing.assert_allclose(X @ A @ X, X, atol=atol)
    np.testing.assert_allclose((A @ X).T, A @ X, atol=atol)
    np.testing.assert_allclose((X @ A).T, X @ A, atol=atol)


@pytest.mark.parametrize("shape", [(12, 7), (7, 12)])
def test_pinv_satisfies_the_moore_penrose_conditions(shape) -> None:
    m, n = shape
    rng = np.random.default_rng(30)
    A = rng.standard_normal((m, 3)) @ rng.standard_normal((3, n))  # rank 3
    X = pinv(A)
    assert X.shape == (n, m)
    _moore_penrose(A, X, 1e-8)
    np.testing.assert_allclose(X, np.linalg.pinv(A), atol=1e-8)


def test_pinv_full_rank_and_minimal_norm_least_squares() -> None:
    rng = np.random.default_rng(31)
    A = rng.standard_normal((10, 4))
    np.testing.assert_allclose(pinv(A), np.linalg.solve(A.T @ A, A.T), atol=1e-10)
    # rank deficient: A^+ b is the least squares solution of minimal norm
    B = np.hstack([A, A[:, :1]])
    b = rng.standard_normal(10)
    x = pinv(B) @ b
    ref = np.linalg.lstsq(B, b, rcond=None)[0]
    np.testing.assert_allclose(x, ref, atol=1e-8)
    np.testing.assert_array_equal(pinv(np.zeros((2, 3))), np.zeros((3, 2)))


def test_pinv_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="2-D"):
        pinv(np.ones(3))
    with pytest.raises(ValueError, match="rtol"):
        pinv(np.eye(2), rtol=-1.0)


# --------------------------------------------------------------------------
# Extreme scaling
# --------------------------------------------------------------------------


def test_hessenberg_exact_zeros_for_tiny_entries() -> None:
    # entries near 1e-170: their squares underflow, ||x|| computed naively is 0
    A = np.random.default_rng(41).standard_normal((7, 7))
    H, Q = hessenberg(1e-170 * A)
    np.testing.assert_array_equal(np.tril(H, -2), 0.0)
    assert np.all(np.abs(np.diag(H, -1)) > 0)
    np.testing.assert_allclose(Q.T @ Q, np.eye(7), atol=1e-14)
    np.testing.assert_allclose(Q @ H @ Q.T / 1e-170, A, atol=1e-13)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_qr_iteration_general_converges_at_extreme_scales(scale: float) -> None:
    rng = np.random.default_rng(7)
    D = np.diag([3.0, 1.0, 1.0, -0.5, 0.25])
    D[1, 2], D[2, 1] = 2.0, -2.0  # the pair 1 +- 2i
    S = np.eye(5) + 0.3 * rng.standard_normal((5, 5))
    A = S @ D @ np.linalg.inv(S)
    ref = qr_iteration_general(A)
    res = qr_iteration_general(scale * A)
    assert res.converged
    assert np.all(np.isfinite(res.T)) and np.all(np.isfinite(res.eigenvalues))
    # eigenvalues are scale x those of A (NumPy as the reference)
    _matched(res.eigenvalues / scale, np.linalg.eigvals(A), atol=1e-10)
    np.testing.assert_allclose(res.eigenvalues / scale, ref.eigenvalues, rtol=1e-10)
    np.testing.assert_allclose(res.Z @ res.T @ res.Z.T / scale, A, atol=1e-12)


# --- regressions from the Part 1 audit ---


@pytest.mark.parametrize("as_array", [False, True])
def test_qr_iteration_general_rejects_complex_input(as_array: bool) -> None:
    A = [[1 + 1j, 0], [0, 1]]
    with pytest.raises(ValueError, match="real"):
        qr_iteration_general(np.array(A) if as_array else A)
    with pytest.raises(ValueError, match="real"):
        hessenberg(np.array(A) if as_array else A)


# --- regressions from the public-release audit ---


@pytest.mark.parametrize("as_array", [False, True])
def test_pinv_rejects_complex_input(as_array: bool) -> None:
    # pinv([[1j, 0], [0, 2]]) used to be [[0, 0], [0, 0.5]]
    A = [[1j, 0.0], [0.0, 2.0]]
    with pytest.raises(ValueError, match="^A must be real"):
        pinv(np.array(A) if as_array else A)


def test_block_eigenvalues_returns_the_root_farther_from_d_first() -> None:
    from numprog.part1.ch07_eigenvalues.nonsymmetric import _block_eigenvalues

    # [[0.5, 0], [0, -1]]: the root farther from d = -1 is 0.5, the one of
    # smaller modulus
    assert _block_eigenvalues(0.5, 0.0, 0.0, -1.0) == (0.5, -1.0)
    rng = np.random.default_rng(16)
    for a, b, c, d in rng.standard_normal((200, 4)):
        lam1, lam2 = _block_eigenvalues(a, b, c, d)
        ref = np.linalg.eigvals([[a, b], [c, d]])
        _matched(np.array([lam1, lam2]), ref, atol=1e-12)
        if lam1.imag == 0:
            assert abs(lam1 - d) >= abs(lam2 - d) - 1e-15
