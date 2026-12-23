"""Tests for numprog.part1.ch06_iterative_methods.iterative."""

from fractions import Fraction

import numpy as np
import pytest

from numprog.part1.ch06_iterative_methods.iterative import (
    ConvectionDiffusion2D,
    IterResult,
    bicgstab,
    cg,
    gauss_seidel,
    gmres,
    jacobi,
    jacobi_preconditioner,
    momentum_descent,
    pcg,
    poisson_2d,
    richardson,
    sor,
    ssor_preconditioner,
    steepest_descent,
)

# --- Poisson operator ----------------------------------------------------------


def test_poisson_matvec_matches_dense() -> None:
    P = poisson_2d(5)
    u = np.random.default_rng(1).standard_normal(25)
    np.testing.assert_allclose(P(u), P.to_dense() @ u, rtol=1e-12)


def test_poisson_dense_structure() -> None:
    A = poisson_2d(4).to_dense()
    h = 1 / 5
    np.testing.assert_array_equal(A, A.T)
    np.testing.assert_allclose(np.diag(A), 4 / h**2)
    assert np.count_nonzero(A[5]) == 5  # interior point: 5-point stencil
    assert np.count_nonzero(A[0]) == 3  # corner point: 2 neighbours


def test_poisson_eigenvalue_bounds() -> None:
    P = poisson_2d(6)
    ev = np.linalg.eigvalsh(P.to_dense())
    np.testing.assert_allclose(P.eigenvalue_bounds(), (ev[0], ev[-1]), rtol=1e-12)


def test_poisson_validation() -> None:
    with pytest.raises(ValueError):
        poisson_2d(0)


def test_iter_result_iterations() -> None:
    r = IterResult(
        x=np.zeros(2),
        residuals=np.array([1.0, 0.5, 0.1]),
        converged=True,
        iterates=None,
    )
    assert r.iterations == 2


# --- relaxation methods --------------------------------------------------------


def _diag_dominant(n: int = 8, seed: int = 2):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    A += np.diag(np.sum(np.abs(A), axis=1) + 1.0)
    return A, rng.standard_normal(n)


def _sor12(A, b, **kwargs):
    return sor(A, b, 1.2, **kwargs)


@pytest.mark.parametrize("solver", [jacobi, gauss_seidel, _sor12])
def test_relaxation_matches_solve(solver) -> None:
    A, b = _diag_dominant()
    res = solver(A, b, tol=1e-12)
    assert res.converged
    np.testing.assert_allclose(res.x, np.linalg.solve(A, b), rtol=1e-10)
    assert res.residuals[0] == pytest.approx(1.0)
    assert res.residuals[-1] <= 1e-12


def test_richardson_on_spd() -> None:
    M = np.random.default_rng(3).standard_normal((6, 6))
    A = M @ M.T + 6 * np.eye(6)
    ev = np.linalg.eigvalsh(A)
    b = np.ones(6)
    res = richardson(A, b, omega=2 / (ev[0] + ev[-1]), tol=1e-12)
    np.testing.assert_allclose(res.x, np.linalg.solve(A, b), rtol=1e-10)


def test_jacobi_one_step_uses_old_vector() -> None:
    A, b = _diag_dominant(4)
    x0 = np.ones(4)
    expected = (b - (A - np.diag(np.diag(A))) @ x0) / np.diag(A)
    np.testing.assert_allclose(jacobi(A, b, x0=x0, maxiter=1).x, expected, rtol=1e-14)


def test_gauss_seidel_one_step_in_place() -> None:
    A, b = _diag_dominant(4)
    x0 = np.ones(4)
    expected = np.linalg.solve(np.tril(A), b - np.triu(A, 1) @ x0)
    got = gauss_seidel(A, b, x0=x0, maxiter=1).x
    np.testing.assert_allclose(got, expected, rtol=1e-13)


def test_stopping_is_relative() -> None:
    A, b = _diag_dominant()
    small = jacobi(A, b, tol=1e-8).iterations
    assert small == jacobi(A, 1e6 * b, tol=1e-8).iterations


def test_poisson_solvers_agree_with_dense() -> None:
    P = poisson_2d(8)
    b = np.ones(P.n)
    ref = np.linalg.solve(P.to_dense(), b)
    lo, hi = P.eigenvalue_bounds()
    for res in (
        jacobi(P, b, tol=1e-10),
        gauss_seidel(P, b, tol=1e-10),
        sor(P, b, 1.5, tol=1e-10),
        richardson(P, b, omega=2 / (lo + hi), tol=1e-10),
    ):
        assert res.converged
        np.testing.assert_allclose(res.x, ref, rtol=1e-7)


def test_gauss_seidel_twice_as_fast_as_jacobi_on_poisson() -> None:
    P, b = poisson_2d(16), np.ones(256)
    ratio = jacobi(P, b, tol=1e-6).iterations / gauss_seidel(P, b, tol=1e-6).iterations
    assert ratio == pytest.approx(2.0, rel=0.1)  # rho_GS = rho_J^2


def test_jacobi_divergence_reported() -> None:
    A = np.array([[1.0, 3.0], [3.0, 1.0]])  # rho(I - D^-1 A) = 3
    res = jacobi(A, np.ones(2), maxiter=200)
    assert not res.converged
    assert np.isfinite(res.residuals).all()
    assert res.iterations < 200


def test_relaxation_validation() -> None:
    A, b = _diag_dominant(3)
    for omega in (0.0, 2.0):
        with pytest.raises(ValueError):
            sor(A, b, omega)
    with pytest.raises(ValueError):
        jacobi(np.array([[0.0, 1.0], [1.0, 1.0]]), np.ones(2))
    with pytest.raises(ValueError):
        jacobi(A, np.ones(4))


def test_keep_iterates_and_input_untouched() -> None:
    A, b = _diag_dominant(4)
    A0, b0 = A.copy(), b.copy()
    res = gauss_seidel(A, b, maxiter=5, tol=0.0, keep_iterates=True)
    assert res.iterates.shape == (6, 4)
    np.testing.assert_array_equal(A, A0)
    np.testing.assert_array_equal(b, b0)


# --- Krylov / gradient methods -------------------------------------------------


def _spd(n: int = 20, seed: int = 4, cond: float = 50.0):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
    return Q @ np.diag(np.linspace(1.0, cond, n)) @ Q.T, np.ones(n)


@pytest.mark.parametrize("solver", [steepest_descent, cg])
def test_krylov_matches_solve(solver) -> None:
    A, b = _spd()
    res = solver(A, b, tol=1e-12)
    np.testing.assert_allclose(res.x, np.linalg.solve(A, b), rtol=1e-9)


def test_cg_at_most_n_steps() -> None:
    A, b = _spd(n=20, cond=10.0)
    res = cg(A, b, tol=1e-10)
    assert res.converged
    assert res.iterations <= 20


def test_cg_matrix_free_poisson() -> None:
    P = poisson_2d(16)
    b = np.random.default_rng(5).standard_normal(P.n)
    res = cg(P, b, tol=1e-10)
    np.testing.assert_allclose(res.x, np.linalg.solve(P.to_dense(), b), rtol=1e-7)


def test_cg_iterations_grow_like_n_on_poisson() -> None:
    its = [cg(poisson_2d(N), np.ones(N * N), tol=1e-6).iterations for N in (16, 32, 64)]
    assert its[1] / its[0] == pytest.approx(2.0, rel=0.15)
    assert its[2] / its[1] == pytest.approx(2.0, rel=0.15)


def test_cg_rejects_non_spd() -> None:
    with pytest.raises(ValueError, match="positive definite"):
        cg(np.array([[2.0, 1.0], [0.0, 2.0]]), np.ones(2))  # not symmetric
    with pytest.raises(ValueError, match="positive definite"):
        cg(np.diag([1.0, -1.0]), np.ones(2))  # indefinite: p^T A p = 0
    with pytest.raises(ValueError, match="positive definite"):
        steepest_descent(np.diag([1.0, -2.0]), np.array([1.0, 1.0]))


def test_momentum_zero_is_richardson() -> None:
    A, b = _spd(n=6)
    r1 = momentum_descent(A, b, learning_rate=0.03, maxiter=50, tol=0.0)
    r2 = richardson(A, b, omega=0.03, maxiter=50, tol=0.0)
    np.testing.assert_allclose(r1.x, r2.x, rtol=1e-14)


def test_heavy_ball_beats_gradient_descent() -> None:
    A, b = _spd(n=30, cond=100.0)
    lo, hi = 1.0, 100.0
    gd = momentum_descent(A, b, learning_rate=2 / (lo + hi), tol=1e-8)
    beta = ((np.sqrt(hi) - np.sqrt(lo)) / (np.sqrt(hi) + np.sqrt(lo))) ** 2
    lr = 4 / (np.sqrt(hi) + np.sqrt(lo)) ** 2
    hb = momentum_descent(A, b, learning_rate=lr, momentum=beta, tol=1e-8)
    assert hb.converged
    assert hb.iterations < gd.iterations / 3


def test_cg_keep_iterates() -> None:
    A, b = _spd(n=2, cond=20.0)
    res = cg(A, b, tol=1e-12, keep_iterates=True)
    assert res.iterates.shape == (res.iterations + 1, 2)
    assert res.iterations == 2  # 2D quadratic: exactly 2 steps


# --- preconditioned CG ---------------------------------------------------------


def _badly_scaled_spd(n=60, seed=7):
    """D A D with a well-conditioned SPD A and a diagonal D over 4 decades."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = Q @ np.diag(np.linspace(1, 10, n)) @ Q.T
    d = np.logspace(0, 2, n)
    return d[:, None] * A * d[None, :]


def test_pcg_with_identity_is_cg():
    A = poisson_2d(8)
    b = np.random.default_rng(1).standard_normal(A.n)
    plain = cg(A, b, tol=1e-10)
    pre = pcg(A, b, lambda r: r, tol=1e-10)
    np.testing.assert_allclose(pre.residuals, plain.residuals, rtol=1e-8)
    np.testing.assert_allclose(pre.x, plain.x, rtol=1e-10)


def test_pcg_jacobi_fixes_bad_scaling():
    A = _badly_scaled_spd()
    b = np.random.default_rng(2).standard_normal(len(A))
    plain = cg(A, b, tol=1e-10)
    pre = pcg(A, b, jacobi_preconditioner(A), tol=1e-10)
    assert pre.converged
    np.testing.assert_allclose(pre.x, np.linalg.solve(A, b), rtol=1e-6)
    assert pre.iterations < plain.iterations / 3


def test_jacobi_preconditioner_changes_nothing_for_poisson():
    # constant diagonal: M = c I only rescales, the Krylov space is the same
    A = poisson_2d(16)
    b = np.ones(A.n)
    assert pcg(A, b, jacobi_preconditioner(A)).iterations == cg(A, b).iterations


def test_ssor_preconditioner_is_symmetric_positive_definite():
    A = poisson_2d(5)
    M_inv = ssor_preconditioner(A)
    Minv = np.column_stack([M_inv(e) for e in np.eye(A.n)])
    np.testing.assert_allclose(Minv, Minv.T, atol=1e-15)
    assert np.linalg.eigvalsh(Minv).min() > 0


def test_ssor_with_omega_one_is_symmetric_gauss_seidel():
    # one forward and one backward Gauss-Seidel sweep on A z = r from z = 0
    A = poisson_2d(4)
    D = A.to_dense()
    L = np.tril(D, -1)
    U = np.triu(D, 1)
    Dg = np.diag(np.diag(D))
    r = np.random.default_rng(3).standard_normal(A.n)
    M = (Dg + L) @ np.linalg.solve(Dg, Dg + U)
    np.testing.assert_allclose(ssor_preconditioner(A, 1.0)(r), np.linalg.solve(M, r))


def test_pcg_ssor_solves_poisson():
    A = poisson_2d(10)
    b = np.random.default_rng(4).standard_normal(A.n)
    res = pcg(A, b, ssor_preconditioner(A), tol=1e-12)
    assert res.converged
    np.testing.assert_allclose(res.x, np.linalg.solve(A.to_dense(), b), rtol=1e-8)


def test_ssor_pcg_iterations_grow_like_sqrt_n():
    Ns = np.array([16, 32, 64])
    it_cg, it_pcg = [], []
    for N in Ns:
        A = poisson_2d(N)
        b = np.ones(A.n)
        it_cg.append(cg(A, b).iterations)
        it_pcg.append(pcg(A, b, ssor_preconditioner(A)).iterations)
    slope_cg = np.polyfit(np.log(Ns), np.log(it_cg), 1)[0]
    slope_pcg = np.polyfit(np.log(Ns), np.log(it_pcg), 1)[0]
    assert slope_cg == pytest.approx(1.0, abs=0.15)
    assert slope_pcg == pytest.approx(0.5, abs=0.15)


def test_pcg_rejects_indefinite_preconditioner_and_bad_input():
    A = poisson_2d(4)
    with pytest.raises(ValueError, match="preconditioner"):
        pcg(A, np.ones(A.n), lambda r: -r)
    with pytest.raises(ValueError):
        pcg(np.array([[1.0, 2.0], [0.0, 1.0]]), np.ones(2), lambda r: r)
    with pytest.raises(ValueError):
        ssor_preconditioner(np.eye(3))
    with pytest.raises(ValueError):
        ssor_preconditioner(A, omega=2.0)


def test_pcg_zero_rhs_and_history():
    A = poisson_2d(4)
    res = pcg(A, np.zeros(A.n), ssor_preconditioner(A))
    assert res.converged and res.iterations == 0
    np.testing.assert_array_equal(res.x, 0)
    res = pcg(A, np.ones(A.n), ssor_preconditioner(A), keep_iterates=True)
    assert res.iterates.shape == (res.iterations + 1, A.n)


# --------------------------------------------------------------------------
# Non-symmetric systems: convection-diffusion, GMRES, BiCGSTAB
# --------------------------------------------------------------------------


def _nonsymmetric(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # eigenvalues in a disc of radius about sqrt(n) around n: well conditioned
    return np.eye(n) * n + rng.standard_normal((n, n))


def test_convection_diffusion_matvec_matches_dense() -> None:
    op = ConvectionDiffusion2D(7, (30.0, -12.0))
    M = op.to_dense()
    u = np.random.default_rng(40).standard_normal(op.n)
    np.testing.assert_allclose(op(u), M @ u, rtol=1e-12)
    np.testing.assert_allclose(op.diagonal(), np.diag(M))
    # convection is skew-symmetric: A - A^T = 2 * convection, A + A^T = 2 * Poisson
    np.testing.assert_allclose((M + M.T) / 2, poisson_2d(7).to_dense(), atol=1e-9)
    assert not np.allclose(M, M.T)
    assert ConvectionDiffusion2D(7).symmetric and not op.symmetric


def test_cg_rejects_the_nonsymmetric_operator() -> None:
    op = ConvectionDiffusion2D(5, (10.0, 0.0))
    with pytest.raises(ValueError, match="non-symmetric"):
        cg(op, np.ones(op.n))
    cg(ConvectionDiffusion2D(5), np.ones(25))  # no wind: symmetric, fine


@pytest.mark.parametrize("restart", [None, 10])
def test_gmres_matches_numpy_on_nonsymmetric_matrix(restart: int | None) -> None:
    A = _nonsymmetric(40, 41)
    b = np.random.default_rng(42).standard_normal(40)
    res = gmres(A, b, tol=1e-12, restart=restart)
    assert res.converged
    np.testing.assert_allclose(res.x, np.linalg.solve(A, b), rtol=1e-9, atol=1e-11)
    true = np.linalg.norm(b - A @ res.x) / np.linalg.norm(b)
    assert res.residuals[-1] == pytest.approx(true, rel=1e-6, abs=1e-15)


def test_gmres_residual_is_the_krylov_minimum() -> None:
    # full GMRES: after k steps the residual equals min ||b - A x|| over the
    # Krylov space K_k = span{b, A b, ..., A^(k-1) b}, computed by brute force
    A = _nonsymmetric(30, 43)
    b = np.random.default_rng(44).standard_normal(30)
    res = gmres(A, b, tol=1e-14, restart=None, maxiter=8)
    K = np.column_stack([np.linalg.matrix_power(A, j) @ b for j in range(8)])
    for k in range(1, 9):
        Kk, _ = np.linalg.qr(K[:, :k])  # orthonormal basis of K_k
        y, *_ = np.linalg.lstsq(A @ Kk, b, rcond=None)
        best = np.linalg.norm(b - A @ Kk @ y) / np.linalg.norm(b)
        assert res.residuals[k] == pytest.approx(best, rel=1e-6)
    assert np.all(np.diff(res.residuals) <= 1e-14)  # never increases


def test_gmres_on_poisson_needs_as_many_steps_as_cg() -> None:
    # same Krylov space; GMRES minimises the residual, CG the A-norm error
    A = poisson_2d(16)
    b = np.ones(A.n)
    steps_cg = cg(A, b, tol=1e-8).iterations
    steps_gmres = gmres(A, b, tol=1e-8, restart=None).iterations
    assert abs(steps_gmres - steps_cg) <= 0.1 * steps_cg


def test_restarted_gmres_stalls_on_the_cyclic_shift() -> None:
    # A e_i = e_(i+1): the Krylov space of b = e_1 misses the solution until
    # step n, so full GMRES finishes at step n exactly and every restarted
    # cycle makes no progress at all
    n = 12
    A = np.roll(np.eye(n), 1, axis=0)
    b = np.eye(n)[0]
    full = gmres(A, b, restart=None, tol=1e-10)
    assert full.converged and full.iterations == n
    np.testing.assert_allclose(full.residuals[:-1], 1.0)
    stalled = gmres(A, b, restart=5, tol=1e-10, maxiter=100)
    assert not stalled.converged
    np.testing.assert_allclose(stalled.residuals, 1.0)


def test_gmres_and_bicgstab_solve_convection_diffusion() -> None:
    op = ConvectionDiffusion2D(20, (40.0, 20.0))
    b = np.ones(op.n)
    x_ref = np.linalg.solve(op.to_dense(), b)
    for res in (gmres(op, b, restart=20), bicgstab(op, b)):
        assert res.converged
        np.testing.assert_allclose(res.x, x_ref, rtol=1e-6, atol=1e-10)


class _CountingOperator:
    """A dense matrix behind a LinearOperator that counts its matvecs."""

    def __init__(self, A: np.ndarray) -> None:
        from numprog.part1.ch06_iterative_methods import iterative as it

        self.A, self.calls = A, 0
        self.op = it.LinearOperator(self._matvec, len(A), symmetric=False)

    def _matvec(self, v: np.ndarray) -> np.ndarray:
        self.calls += 1
        return self.A @ v


def test_bicgstab_matches_numpy_with_two_matvecs_per_step() -> None:
    A = _nonsymmetric(40, 45)
    b = np.random.default_rng(46).standard_normal(40)
    counter = _CountingOperator(A)
    res = bicgstab(counter.op, b, tol=1e-12)
    assert res.converged
    np.testing.assert_allclose(res.x, np.linalg.solve(A, b), rtol=1e-8, atol=1e-10)
    true = np.linalg.norm(b - A @ res.x) / np.linalg.norm(b)
    assert true < 1e-10
    # one matvec for r_0, two per step (the last one may stop after the
    # first, when the half-step residual s is already small enough)
    k = res.iterations
    assert k >= 3
    assert counter.calls in (1 + 2 * k, 2 * k)
    # the work per step does not grow with k, unlike GMRES's orthogonalisation
    short = _CountingOperator(A)
    bicgstab(short.op, b, tol=1e-12, maxiter=k // 2)
    assert short.calls == 1 + 2 * (k // 2)


@pytest.mark.parametrize("restart, maxiter", [(5, 20), (5, 23), (7, 20), (None, 15)])
def test_gmres_counts_one_matvec_per_step_plus_one_per_cycle(restart, maxiter) -> None:
    counter = _CountingOperator(_nonsymmetric(40, 48))
    b = np.random.default_rng(49).standard_normal(40)
    res = gmres(counter.op, b, tol=0.0, restart=restart, maxiter=maxiter)
    assert not res.converged and res.iterations == maxiter  # all steps used
    m = 40 if restart is None else restart
    cycles = -(-maxiter // m)
    assert counter.calls == maxiter + cycles + 1  # + r_0 and a true residual each


def test_gauss_seidel_and_sor_need_the_diagonal_of_a_linear_operator() -> None:
    from numprog.part1.ch06_iterative_methods import iterative as it

    A = poisson_2d(4).to_dense()
    b = np.ones(16)
    ref = np.linalg.solve(A, b)
    with_diag = it.LinearOperator(lambda v: A @ v, 16, diag=np.diag(A))
    np.testing.assert_allclose(gauss_seidel(with_diag, b, tol=1e-12).x, ref, rtol=1e-9)
    np.testing.assert_allclose(sor(with_diag, b, 1.5, tol=1e-12).x, ref, rtol=1e-9)
    without = it.LinearOperator(lambda v: A @ v, 16)
    for solve in (gauss_seidel, jacobi, lambda A, b: sor(A, b, 1.5)):
        with pytest.raises(ValueError, match="no diagonal"):
            solve(without, b)


def _complex_cases():
    """(call, argument name) pairs; complex ndarrays used to lose Im silently."""
    from numprog.part1.ch06_iterative_methods import iterative as it

    z = np.array([1 + 1j, 2.0])  # a complex array, not a list
    H = np.array([[2.0, 1j], [-1j, 2.0]])  # Hermitian positive definite
    return [
        (lambda: cg(np.eye(2), z), "b"),
        (lambda: gmres(np.eye(2), z), "b"),
        (lambda: jacobi(np.eye(2), np.ones(2), x0=z), "x0"),
        (lambda: cg(H, np.ones(2)), "A"),
        (lambda: gmres(H, np.ones(2)), "A"),
        (lambda: richardson(H, np.ones(2), 0.3), "A"),
        (lambda: it.iteration_matrix(H, "jacobi"), "A"),
        (lambda: it.LinearOperator(lambda v: 1j * v, 2)(np.ones(2)), "the result"),
        (lambda: poisson_2d(3)(np.full(9, 1j)), "u"),
    ]


@pytest.mark.parametrize("case", range(9))
def test_complex_input_is_refused_not_cut_to_its_real_part(case: int) -> None:
    call, name = _complex_cases()[case]
    with pytest.raises(ValueError, match=f"{name} (must be real|of matvec)"):
        call()


def test_spectral_radius_of_a_complex_matrix() -> None:
    from numprog.part1.ch06_iterative_methods import iterative as it

    # eigenvalues +-i: rho = 1 (a float cast made the matrix 0 and rho 0)
    G = np.array([[0, 1j], [1j, 0]])
    assert it.spectral_radius(G) == pytest.approx(1.0, abs=1e-15)
    assert it.spectral_radius([[0, 2], [-2, 0]]) == pytest.approx(2.0, abs=1e-15)


def test_nonsymmetric_solvers_edge_cases() -> None:
    A = _nonsymmetric(10, 47)
    for solve in (gmres, bicgstab):
        res = solve(A, np.zeros(10))
        assert res.converged and np.all(res.x == 0)
        with pytest.raises(ValueError):
            solve(A, np.ones(9))
    with pytest.raises(ValueError):
        gmres(A, np.ones(10), restart=0)
    # x0 already the solution: no step needed
    x = np.linalg.solve(A, np.ones(10))
    assert gmres(A, np.ones(10), x0=x, tol=1e-8).iterations == 0


# --------------------------------------------------------------------------
# Shifted Poisson operator
# --------------------------------------------------------------------------


def test_shifted_poisson_is_consistent() -> None:
    A = poisson_2d(6, shift=40.0)
    M = A.to_dense()
    u = np.random.default_rng(70).standard_normal(A.n)
    np.testing.assert_allclose(A(u), M @ u, rtol=1e-12)
    np.testing.assert_allclose(
        M - poisson_2d(6).to_dense(), 40.0 * np.eye(36), atol=1e-9
    )
    np.testing.assert_allclose(A.diagonal(), np.diag(M))
    w = np.linalg.eigvalsh(M)
    np.testing.assert_allclose(A.eigenvalue_bounds(), (w[0], w[-1]), rtol=1e-10)
    with pytest.raises(ValueError):
        poisson_2d(6, shift=-1.0)


def test_sor_and_ssor_respect_the_shift() -> None:
    A = poisson_2d(10, shift=300.0)
    b = np.random.default_rng(71).standard_normal(A.n)
    x_ref = np.linalg.solve(A.to_dense(), b)
    np.testing.assert_allclose(
        sor(A, b, 1.2, tol=1e-11).x, x_ref, rtol=1e-8, atol=1e-12
    )
    res = pcg(A, b, ssor_preconditioner(A), tol=1e-11)
    np.testing.assert_allclose(res.x, x_ref, rtol=1e-8, atol=1e-12)


def test_cg_on_a_linear_operator() -> None:
    from numprog.part1.ch06_iterative_methods import iterative as it

    rng = np.random.default_rng(0)
    B = rng.standard_normal((20, 20))
    A = B @ B.T + 20 * np.eye(20)
    op = it.LinearOperator(lambda v: A @ v, 20, diag=np.diag(A))
    b = rng.standard_normal(20)
    res = it.cg(op, b, tol=1e-12)
    np.testing.assert_allclose(res.x, np.linalg.solve(A, b), rtol=1e-9)
    np.testing.assert_allclose(op.to_dense(), A)
    with pytest.raises(ValueError, match="symmetric"):
        it.cg(it.LinearOperator(lambda v: A @ v, 20, symmetric=False), b)
    with pytest.raises(ValueError, match="diagonal"):
        it.LinearOperator(lambda v: v, 3).diagonal()


# --- regressions from the Part 1 audit ------------------------------------------


@pytest.mark.parametrize("solver", ["cg", "pcg"])
def test_cg_converged_means_the_true_residual_is_small(solver: str) -> None:
    """The recursive residual can drift orders of magnitude below the true
    one on ill-conditioned systems; 'converged' must refer to b - A x."""
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(60):
        n = int(rng.integers(5, 60))
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        lam = np.logspace(0, rng.uniform(2, 11), n)
        A = (Q * lam) @ Q.T
        A = (A + A.T) / 2
        b = rng.standard_normal(n)
        for tol in (1e-8, 1e-10):
            if solver == "cg":
                res = cg(A, b, tol=tol)
            else:
                res = pcg(A, b, lambda r: r, tol=tol)
            true = np.linalg.norm(b - A @ res.x) / np.linalg.norm(b)
            if res.converged:
                bad += true > 2 * tol
                assert res.residuals[-1] == pytest.approx(true, rel=1e-6)
    assert bad == 0


@pytest.mark.parametrize("solver", ["cg", "pcg"])
def test_cg_restarts_when_the_true_residual_is_still_too_large(solver: str) -> None:
    """The recursive residual can reach tol before the true one does. The old
    direction does not belong to the recomputed residual: keeping it made the
    residual grow (to 1e19 in the second case) instead of converge."""
    N = 31
    x = np.arange(1, N + 1) / (N + 1)
    inside = (x >= 0.25) & (x <= 0.75)
    start = np.outer(inside, inside).astype(float).ravel()
    for dt in (3e3, 1e4):
        A = itm.Poisson2D(N, shift=1 / dt)
        b = start / dt
        if solver == "cg":
            res = cg(A, b, x0=start, tol=1e-10)
        else:
            M_inv = itm.ssor_preconditioner(A)
            res = pcg(A, b, M_inv, x0=start, tol=1e-10)
        assert res.converged and res.iterations < 200
        true = np.linalg.norm(b - A(res.x)) / np.linalg.norm(b)
        assert true <= 1.01e-10
        # a restart may lose a little, never orders of magnitude
        assert res.residuals.max() <= 10 * res.residuals[0]


def test_gmres_breakdown_test_is_scale_invariant() -> None:
    for s in (1.0, 1e-10, 1e-14):
        res = gmres(s * np.array([[0.0, 1.0], [-1.0, 0.0]]), [1.0, 1.0], restart=None)
        assert res.converged and res.iterations <= 2, (s, res.iterations)


# --------------------------------------------------------------------------
# damped Jacobi, splittings, iteration matrices
# --------------------------------------------------------------------------

from numprog.part1.ch06_iterative_methods import iterative as itm  # noqa: E402

# only Jacobi converges (rho_J = 0, rho_GS = 3), only Gauss-Seidel converges
# (rho_J ~ 1.69, rho_GS = 0): neither method is always the better one
ONLY_JACOBI = np.array([[2.0, 1, 3], [3, 1, -3], [-3, -1, 1]])
ONLY_GS = np.array([[2.0, -2, 2], [3, 1, -1], [0, -3, 4]])


def _dd_matrix(rng, n):
    A = rng.standard_normal((n, n))
    np.fill_diagonal(A, np.sum(np.abs(A), axis=1) + rng.uniform(0.1, 1, n))
    return A


def _spd_rot(rng, n, cond=10.0):
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return Q @ np.diag(np.geomspace(1, cond, n)) @ Q.T


@pytest.mark.parametrize("omega", [0.3, 2 / 3, 0.8, 1.0])
def test_damped_jacobi_is_x_plus_omega_d_inverse_r(omega) -> None:
    rng = np.random.default_rng(1)
    A, b = _dd_matrix(rng, 6), rng.standard_normal(6)
    run = jacobi(A, b, tol=0.0, maxiter=4, keep_iterates=True, omega=omega)
    x = np.zeros(6)
    for k in range(1, 5):
        x = x + omega * (b - A @ x) / np.diag(A)
        np.testing.assert_allclose(run.iterates[k], x, rtol=1e-13, atol=1e-14)


def test_damped_jacobi_default_is_plain_jacobi_and_checks_omega() -> None:
    A, b = 2 * np.eye(3) + 0.1, np.ones(3)
    a = jacobi(A, b, tol=0.0, maxiter=3, keep_iterates=True).iterates
    c = jacobi(A, b, tol=0.0, maxiter=3, keep_iterates=True, omega=1.0).iterates
    np.testing.assert_array_equal(a, c)
    for bad in (0.0, -0.5):
        with pytest.raises(ValueError, match="omega"):
            jacobi(A, b, omega=bad)


@pytest.mark.parametrize("method", ["richardson", "jacobi", "gauss_seidel", "sor"])
def test_iteration_matrix_matches_the_definition(method) -> None:
    rng = np.random.default_rng(2)
    A = _dd_matrix(rng, 5)
    w = 0.7 if method in ("richardson", "jacobi") else 1.3
    w = 0.1 if method == "richardson" else w
    D, L = np.diag(np.diag(A)), np.tril(A, -1)
    M = {
        "richardson": np.eye(5) / w,
        "jacobi": D / w,
        "gauss_seidel": D + L,
        "sor": D / w + L,
    }[method]
    G = itm.iteration_matrix(A, method, w)
    np.testing.assert_allclose(G, np.eye(5) - np.linalg.solve(M, A), atol=1e-12)
    rho = itm.spectral_radius(G)
    assert rho == pytest.approx(max(abs(np.linalg.eigvals(G))), rel=1e-12)


def test_iteration_matrix_propagates_the_error() -> None:
    rng = np.random.default_rng(3)
    A, x_star = _dd_matrix(rng, 4), rng.standard_normal(4)
    b, x0 = A @ x_star, rng.standard_normal(4)
    for method, run in (
        ("jacobi", jacobi(A, b, x0=x0, tol=0.0, maxiter=1, keep_iterates=True)),
        (
            "gauss_seidel",
            gauss_seidel(A, b, x0=x0, tol=0.0, maxiter=1, keep_iterates=True),
        ),
    ):
        G = itm.iteration_matrix(A, method)
        np.testing.assert_allclose(
            run.iterates[1] - x_star, G @ (x0 - x_star), atol=1e-12
        )


def test_poisson_spectral_radii_in_closed_form() -> None:
    n = 15
    h = 1 / (n + 1)
    A = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    rho_j = itm.spectral_radius(itm.iteration_matrix(A, "jacobi"))
    rho_gs = itm.spectral_radius(itm.iteration_matrix(A, "gauss_seidel"))
    w_opt = 2 / (1 + np.sin(np.pi * h))
    rho_sor = itm.spectral_radius(itm.iteration_matrix(A, "sor", w_opt))
    assert rho_j == pytest.approx(np.cos(np.pi * h), rel=1e-10)
    assert rho_gs == pytest.approx(np.cos(np.pi * h) ** 2, rel=1e-8)
    assert rho_sor == pytest.approx(w_opt - 1, rel=1e-4)  # defective: loose


def test_sufficient_convergence_criteria() -> None:
    rng = np.random.default_rng(4)
    for _ in range(30):
        n = int(rng.integers(2, 8))
        A = _dd_matrix(rng, n)  # strictly diagonally dominant
        assert itm.spectral_radius(itm.iteration_matrix(A, "jacobi")) < 1
        assert itm.spectral_radius(itm.iteration_matrix(A, "gauss_seidel")) < 1
        S = _spd_rot(rng, n, cond=float(rng.uniform(2, 1e3)))  # SPD
        for w in (0.2, 1.0, 1.5, 1.9):
            assert itm.spectral_radius(itm.iteration_matrix(S, "sor", w)) < 1
        # Jacobi on SPD A converges iff 2D - A is SPD as well
        D = np.diag(np.diag(S))
        jac_ok = itm.spectral_radius(itm.iteration_matrix(S, "jacobi")) < 1
        assert jac_ok == bool(np.all(np.linalg.eigvalsh(2 * D - S) > 0))


@pytest.mark.parametrize("omega", [0.5, 1.2, 1.8])
def test_sor_determinant_forces_omega_into_0_2(omega) -> None:
    rng = np.random.default_rng(5)
    A = _dd_matrix(rng, 5)
    G = itm.iteration_matrix(A, "sor", omega)
    assert abs(np.linalg.det(G)) == pytest.approx(abs(1 - omega) ** 5, rel=1e-9)
    with pytest.raises(ValueError, match="omega"):
        itm.iteration_matrix(A, "sor", 2.0)


def _fmatmul(X, Y):
    return [[sum(X[i][k] * Y[k][j] for k in range(len(Y))) for j in range(len(Y[0]))]
            for i in range(len(X))]  # fmt: skip


def _exact_iteration_matrix(A, M):
    """G = I - M^-1 A in fractions; M is lower triangular (forward substitution)."""
    n = len(A)
    A = [[Fraction(int(v)) for v in row] for row in A]
    M = [[Fraction(int(v)) for v in row] for row in M]
    G = []
    for i in range(n):  # row i of M^-1 A from rows 0..i-1 already solved
        row = [(A[i][j] - sum(M[i][k] * G[k][j] for k in range(i))) / M[i][i]
               for j in range(n)]  # fmt: skip
        G.append(row)
    return [[(i == j) - G[i][j] for j in range(n)] for i in range(n)]


def test_neither_jacobi_nor_gauss_seidel_is_always_better() -> None:
    for A, j_ok in ((ONLY_JACOBI, True), (ONLY_GS, False)):
        rho_j = max(abs(np.linalg.eigvals(np.eye(3) - np.diag(1 / np.diag(A)) @ A)))
        rho_gs = max(abs(np.linalg.eigvals(np.eye(3) - np.linalg.solve(np.tril(A), A))))
        assert itm.spectral_radius(itm.iteration_matrix(A, "jacobi")) == pytest.approx(
            rho_j, abs=1e-6
        )
        assert (rho_j < 1) == j_ok and (rho_gs < 1) == (not j_ok)
        # the converging iteration matrix is nilpotent (rho = 0 exactly):
        # G^3 = 0 in exact rational arithmetic, though eigvals reports noise
        M = np.diag(np.diag(A)) if j_ok else np.tril(A)
        G = _exact_iteration_matrix(A, M)
        assert any(any(v != 0 for v in row) for row in _fmatmul(G, G))
        assert all(v == 0 for row in _fmatmul(_fmatmul(G, G), G) for v in row)
        method = "jacobi" if j_ok else "gauss_seidel"
        G_num = itm.iteration_matrix(A, method)
        assert np.max(np.abs(np.linalg.matrix_power(G_num, 3))) < 1e-12
        b = A @ np.ones(3)
        rj = jacobi(A, b, tol=1e-10, maxiter=200)
        rg = gauss_seidel(A, b, tol=1e-10, maxiter=200)
        assert rj.converged == j_ok and rg.converged == (not j_ok)


def test_splitting_iteration_reproduces_the_fast_solvers() -> None:
    rng = np.random.default_rng(6)
    A, b = _dd_matrix(rng, 5), rng.standard_normal(5)
    kw = {"tol": 0.0, "maxiter": 3, "keep_iterates": True}
    pairs = (
        (
            itm.splitting_iteration(A, b, "jacobi", 0.8, **kw),
            jacobi(A, b, omega=0.8, **kw),
        ),
        (itm.splitting_iteration(A, b, "sor", 1.3, **kw), sor(A, b, 1.3, **kw)),
        (
            itm.splitting_iteration(A, b, "richardson", 0.05, **kw),
            richardson(A, b, 0.05, **kw),
        ),
    )
    for a, c in pairs:
        np.testing.assert_allclose(a.iterates, c.iterates, rtol=1e-12, atol=1e-13)


def test_in_place_richardson_is_gauss_seidel_on_a_unit_diagonal() -> None:
    rng = np.random.default_rng(7)
    A = _dd_matrix(rng, 4)
    A = A / np.diag(A)[:, None]  # unit diagonal
    b = rng.standard_normal(4)
    kw = {"tol": 0.0, "maxiter": 3, "keep_iterates": True}
    a = itm.splitting_iteration(A, b, "richardson_in_place", **kw).iterates
    np.testing.assert_allclose(a, gauss_seidel(A, b, **kw).iterates, atol=1e-13)
    # componentwise: x_i += b_i - sum_j a_ij x_j with the new x_j for j < i
    x = np.zeros(4)
    for i in range(4):
        x[i] += b[i] - A[i] @ x
    np.testing.assert_allclose(a[1], x, atol=1e-13)


def test_splitting_matrix_checks_its_arguments() -> None:
    A = np.array([[0.0, 1], [1, 2]])
    with pytest.raises(ValueError, match="method"):
        itm.splitting_matrix(A, "newton")
    with pytest.raises(ValueError, match="diagonal"):
        itm.splitting_matrix(A, "jacobi")
    with pytest.raises(ValueError, match="omega"):
        itm.splitting_matrix(A, "richardson", 0.0)
    with pytest.raises(ValueError, match="square"):
        itm.splitting_matrix(np.ones((2, 3)), "richardson")
    with pytest.raises(ValueError, match="square"):
        itm.spectral_radius(np.ones(3))
    # M = A would solve in one step; M = I / omega is free: the fixed point
    # of every splitting is the solution
    B = np.array([[4.0, 1], [1, 3]])
    x = itm.splitting_iteration(B, [1.0, 2.0], "gauss_seidel", tol=1e-14).x
    np.testing.assert_allclose(B @ x, [1, 2], atol=1e-12)


# --------------------------------------------------------------------------
# steepest descent with a recursive residual; CG's orthogonality
# --------------------------------------------------------------------------


def _counting(A):
    calls = [0]

    def matvec(x):
        calls[0] += 1
        return A @ x

    return itm.LinearOperator(matvec, len(A)), calls


def test_recursive_residual_steepest_descent_saves_one_matvec() -> None:
    rng = np.random.default_rng(8)
    A, b = _spd_rot(rng, 8, 30.0), rng.standard_normal(8)
    op_t, calls_t = _counting(A)
    op_r, calls_r = _counting(A)
    k = 12
    t = steepest_descent(op_t, b, tol=0.0, maxiter=k, keep_iterates=True)
    r = steepest_descent(
        op_r, b, tol=0.0, maxiter=k, keep_iterates=True, recursive_residual=True
    )
    np.testing.assert_allclose(r.iterates, t.iterates, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(r.residuals, t.residuals, rtol=1e-8)
    assert calls_t[0] == 2 * k + 1
    assert calls_r[0] == k + 1


def test_recursive_residual_steepest_descent_converges_to_the_solution() -> None:
    rng = np.random.default_rng(9)
    A, b = _spd_rot(rng, 10, 20.0), rng.standard_normal(10)
    res = steepest_descent(A, b, tol=1e-10, recursive_residual=True)
    assert res.converged
    np.testing.assert_allclose(A @ res.x, b, atol=1e-8)
    assert np.linalg.norm(b - A @ res.x) / np.linalg.norm(b) <= 1e-10
    zero = steepest_descent(A, np.zeros(10), recursive_residual=True)
    assert zero.converged and not zero.x.any()
    with pytest.raises(ValueError, match="symmetric"):
        steepest_descent(np.array([[1.0, 2], [0, 1]]), [1, 1], recursive_residual=True)


def test_steepest_descent_step_length_minimises_f_along_r() -> None:
    rng = np.random.default_rng(10)
    A, b = _spd_rot(rng, 5, 8.0), rng.standard_normal(5)
    x1 = steepest_descent(A, b, tol=0.0, maxiter=1, keep_iterates=True).iterates[1]

    def f(x):
        return 0.5 * x @ A @ x - b @ x

    ts = np.linspace(-1, 1, 201) * 1e-3
    values = [f(x1 + t * b) for t in ts]  # x0 = 0, so r0 = b
    assert int(np.argmin(values)) == 100
    # energy identity at the solution: f(x* + e) = f(x*) + 1/2 e^T A e
    x_star = np.linalg.solve(A, b)
    e = rng.standard_normal(5)
    assert f(x_star + e) == pytest.approx(f(x_star) + 0.5 * e @ A @ e, rel=1e-12)


def test_cg_residuals_orthogonal_and_directions_conjugate() -> None:
    rng = np.random.default_rng(11)
    A, b = _spd_rot(rng, 8, 50.0), rng.standard_normal(8)
    res = cg(A, b, tol=1e-14, keep_directions=True)
    R, P = res.residual_vectors, res.directions
    assert R.shape == (res.iterations + 1, 8) and P.shape == (res.iterations, 8)
    np.testing.assert_allclose(R[0], b)
    np.testing.assert_allclose(P[0], b)
    k = min(len(P), 7)
    Rn = R[:k] / np.linalg.norm(R[:k], axis=1)[:, None]
    gram = Rn @ Rn.T
    assert np.max(np.abs(gram - np.eye(k))) < 1e-10
    Pa = P[:k] / np.sqrt(np.einsum("ij,jk,ik->i", P[:k], A, P[:k]))[:, None]
    assert np.max(np.abs(Pa @ A @ Pa.T - np.eye(k))) < 1e-10
    # every residual is orthogonal to all earlier directions
    for i in range(1, k):
        for j in range(i):
            assert abs(R[i] @ P[j]) <= 1e-10 * np.linalg.norm(R[i]) * np.linalg.norm(
                P[j]
            )


def test_cg_loses_orthogonality_in_floating_point() -> None:
    rng = np.random.default_rng(12)
    A = _spd_rot(rng, 40, 1e6)
    res = cg(A, rng.standard_normal(40), tol=1e-12, keep_directions=True)
    R = res.residual_vectors
    Rn = R / np.linalg.norm(R, axis=1)[:, None]
    off = np.abs(Rn @ Rn.T - np.eye(len(R)))
    assert np.max(off[:5, :5]) < 1e-8  # the first steps are fine
    assert np.max(off) > 1e-2  # later residuals are far from orthogonal
    assert res.iterations > 40  # so CG needs more than n steps
    plain = cg(A, np.ones(40), keep_directions=False)
    assert plain.residual_vectors is None and plain.directions is None


def test_coordinate_line_searches_are_one_gauss_seidel_sweep() -> None:
    rng = np.random.default_rng(13)
    A, b, x0 = _spd_rot(rng, 5, 20.0), rng.standard_normal(5), rng.standard_normal(5)
    x = x0.copy()
    for i in range(5):  # exact line search along e_i: alpha = r_i / a_ii
        x[i] += (b - A @ x)[i] / A[i, i]
    gs = gauss_seidel(A, b, x0=x0, tol=0.0, maxiter=1, keep_iterates=True)
    np.testing.assert_allclose(gs.iterates[1], x, atol=1e-13)
