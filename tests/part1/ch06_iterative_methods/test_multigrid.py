"""Tests for numprog.part1.ch06_iterative_methods.multigrid."""

import numpy as np
import pytest

from numprog import viz
from numprog.part1.ch02_interpolation.fourier import fast_poisson_2d
from numprog.part1.ch04_direct_solvers.linear_direct import thomas
from numprog.part1.ch06_iterative_methods import multigrid as mg
from numprog.part1.ch06_iterative_methods.iterative import cg, pcg, poisson_2d
from numprog.part1.ch06_iterative_methods.multigrid import (
    full_multigrid_1d,
    full_multigrid_2d,
    multigrid_1d,
    multigrid_2d,
    multigrid_preconditioner,
    smoothing_factor,
    two_grid_factor,
)

# --- 1D and 2D cycles ------------------------------------------------------------


@pytest.mark.parametrize("L", [5, 7, 9])
def test_multigrid_iterations_independent_of_n(L: int) -> None:
    N = 2**L - 1
    h = 1 / (N + 1)
    x = np.linspace(h, 1 - h, N)
    f = np.pi**2 * np.sin(np.pi * x)
    res = multigrid_1d(f, tol=1e-10)
    assert res.converged
    assert res.iterations <= 12
    off = -np.ones(N - 1) / h**2
    ref = thomas(off, 2 * np.ones(N) / h**2, off, f)
    np.testing.assert_allclose(res.x, ref, rtol=1e-8)


def test_multigrid_validation() -> None:
    with pytest.raises(ValueError):
        multigrid_1d(np.ones(10))
    with pytest.raises(ValueError):
        multigrid_1d(np.ones(1))  # L = 1: no coarse grid


_NU_ENTRY_POINTS = {
    "multigrid_1d": lambda nu: multigrid_1d(np.ones(15), nu=nu),
    "full_multigrid_1d": lambda nu: mg.full_multigrid_1d(np.ones(15), nu=nu),
    "multigrid_2d": lambda nu: mg.multigrid_2d(np.ones(49), nu=nu),
    "full_multigrid_2d": lambda nu: mg.full_multigrid_2d(np.ones(49), nu=nu),
    "preconditioner": lambda nu: mg.multigrid_preconditioner(poisson_2d(7), nu=nu),
}


@pytest.mark.parametrize("entry", sorted(_NU_ENTRY_POINTS))
@pytest.mark.parametrize("nu", [0, -1])
def test_every_cycle_needs_at_least_one_smoothing_step(entry: str, nu: int) -> None:
    with pytest.raises(ValueError, match="nu must be >= 1"):
        _NU_ENTRY_POINTS[entry](nu)


def test_without_smoothing_the_v_cycle_preconditioner_is_singular() -> None:
    # why nu >= 1 is required: the bare coarse-grid correction has a kernel
    # (the modes the coarse grid cannot see), so it is no SPD preconditioner
    N = 7
    A = poisson_2d(N)
    smoothed = mg.multigrid_preconditioner(A, nu=1)
    M1 = np.column_stack([smoothed(e) for e in np.eye(N * N)])
    np.testing.assert_allclose(M1, M1.T, atol=1e-12 * np.abs(M1).max())
    assert np.linalg.eigvalsh(M1).min() > 0

    def bare(r):  # the same V-cycle with nu = 0
        return mg._mg_cycle_2d(np.zeros((N, N)), r.reshape(N, N), A.h, 0.0, 0)

    M0 = np.column_stack([bare(e).ravel() for e in np.eye(N * N)])
    # every level only passes on what its coarser grid returns, down to the
    # single point: the bare V-cycle has rank 1, not 49
    assert np.linalg.matrix_rank(M0) == 1


@pytest.mark.parametrize(
    "call, name",
    [
        (lambda: multigrid_1d(np.full(15, 1 + 1j)), "f"),
        (lambda: mg.full_multigrid_1d(np.full(15, 1j)), "f"),
        (lambda: mg.multigrid_2d(np.full(49, 1j)), "f"),
        (lambda: mg.full_multigrid_2d(np.full(49, 1j)), "f"),
        (lambda: mg.restrict_1d(np.full(7, 1j)), "r"),
        (lambda: mg.prolong_1d(np.full(3, 1j)), "e_c"),
        (lambda: mg.two_grid_step_1d(np.full(7, 1j), np.ones(7)), "u"),
        (lambda: mg.two_grid_step_1d(np.ones(7), np.full(7, 1j)), "f"),
    ],
)
def test_multigrid_refuses_complex_input(call, name) -> None:
    with pytest.raises(ValueError, match=f"{name} must be real"):
        call()


@pytest.mark.parametrize("shift", [0.0, 500.0])
def test_multigrid_2d_matches_dense_solve(shift: float) -> None:
    N = 15
    b = np.random.default_rng(72).standard_normal(N * N)
    res = multigrid_2d(b, shift=shift, tol=1e-11)
    assert res.converged
    x_ref = np.linalg.solve(poisson_2d(N, shift).to_dense(), b)
    np.testing.assert_allclose(res.x, x_ref, rtol=1e-8, atol=1e-12)


def test_multigrid_2d_needs_the_same_cycles_on_every_grid() -> None:
    cycles = [
        multigrid_2d(np.ones(N * N), tol=1e-8).iterations for N in (15, 31, 63, 127)
    ]
    assert max(cycles) - min(cycles) <= 2
    assert max(cycles) <= 15
    # CG on the same problems: iterations double with N
    cg_its = [cg(poisson_2d(N), np.ones(N * N), tol=1e-8).iterations for N in (15, 127)]
    assert cg_its[1] > 6 * cg_its[0]


def test_multigrid_2d_warm_start_and_bad_grids() -> None:
    N = 31
    b = np.ones(N * N)
    x = multigrid_2d(b, tol=1e-6).x
    assert multigrid_2d(b, x0=x, tol=1e-6).iterations == 0
    with pytest.raises(ValueError):
        multigrid_2d(np.ones(16 * 16))  # N + 1 not a power of two
    with pytest.raises(ValueError):
        multigrid_2d(np.ones(10))  # not a square number
    with pytest.raises(ValueError):
        multigrid_2d(b, shift=-1.0)


def test_multigrid_preconditioned_cg_has_constant_iterations() -> None:
    its = []
    for N in (15, 31, 63):
        A = poisson_2d(N, shift=10.0)
        res = pcg(A, np.ones(A.n), multigrid_preconditioner(A), tol=1e-8)
        assert res.converged
        its.append(res.iterations)
    assert max(its) <= 12 and max(its) - min(its) <= 3
    with pytest.raises(ValueError):
        multigrid_preconditioner(poisson_2d(10))


# --------------------------------------------------------------------------
# W-cycle, full multigrid and local Fourier analysis
# --------------------------------------------------------------------------


def _factor(residuals: np.ndarray, skip: int = 3) -> float:
    """Asymptotic convergence factor per cycle from a residual history."""
    k = len(residuals) - 1 - skip
    return float((residuals[-1] / residuals[skip]) ** (1 / k))


def _sine_1d(L: int):
    N = 2**L - 1
    h = 1 / (N + 1)
    x = np.linspace(h, 1 - h, N)
    return h, np.pi**2 * np.sin(np.pi * x), np.sin(np.pi * x)


def _sine_2d(L: int):
    N = 2**L - 1
    h = 1 / (N + 1)
    x = np.linspace(h, 1 - h, N)
    X, Y = np.meshgrid(x, x, indexing="ij")
    u = np.sin(np.pi * X) * np.sin(2 * np.pi * Y)
    return h, (5 * np.pi**2 * u).ravel(), u.ravel()


def test_w_cycle_factor_is_at_most_the_v_cycle_factor() -> None:
    f1 = np.random.default_rng(80).standard_normal(255)
    f2 = np.random.default_rng(81).standard_normal(63 * 63)
    for nu in (1, 2):
        v1 = _factor(multigrid_1d(f1, nu=nu, tol=1e-12).residuals)
        w1 = _factor(multigrid_1d(f1, nu=nu, tol=1e-12, cycle="W").residuals)
        v2 = _factor(multigrid_2d(f2, nu=nu, tol=1e-12).residuals)
        w2 = _factor(multigrid_2d(f2, nu=nu, tol=1e-12, cycle="W").residuals)
        assert w1 < v1 and w2 <= v2 + 1e-3
    # in 1D the W-cycle with nu = 1 nearly reaches the two-grid factor 1/9
    w = _factor(multigrid_1d(f1, nu=1, tol=1e-12, cycle="W").residuals)
    assert w == pytest.approx(two_grid_factor(2 / 3, nu1=1, nu2=1), rel=0.1)


@pytest.mark.parametrize("L", [5, 7, 9])
def test_w_cycle_solves_and_needs_the_same_cycles_on_every_grid(L: int) -> None:
    h, f, _ = _sine_1d(L)
    res = multigrid_1d(f, tol=1e-10, cycle="W")
    assert res.converged and res.iterations <= 10
    off = -np.ones(len(f) - 1) / h**2
    ref = thomas(off, 2 * np.ones(len(f)) / h**2, off, f)
    np.testing.assert_allclose(res.x, ref, rtol=1e-8)
    N = 2 ** ((L + 1) // 2) - 1  # 2D on a coarser grid, against a dense solve
    b = np.random.default_rng(L).standard_normal(N * N)
    res2 = multigrid_2d(b, shift=3.0, tol=1e-11, cycle="W")
    x_ref = np.linalg.solve(poisson_2d(N, 3.0).to_dense(), b)
    np.testing.assert_allclose(res2.x, x_ref, rtol=1e-8, atol=1e-12)


def test_fmg_1d_reaches_the_discretisation_error_in_one_pass() -> None:
    hs, errs, alg, disc = [], [], [], []
    for L in range(5, 11):
        h, f, u = _sine_1d(L)
        res = full_multigrid_1d(f)
        assert res.iterations == 0
        off = -np.ones(len(f) - 1) / h**2
        u_h = thomas(off, 2 * np.ones(len(f)) / h**2, off, f)
        hs.append(h)
        errs.append(np.max(np.abs(res.x - u)))
        alg.append(np.max(np.abs(res.x - u_h)))
        disc.append(np.max(np.abs(u_h - u)))
    assert viz.empirical_order(hs, errs) == pytest.approx(2.0, abs=0.05)
    ratios = np.array(errs[:-1]) / np.array(errs[1:])
    assert np.all((ratios > 3.7) & (ratios < 4.3))
    # the algebraic error left after one pass is far below the O(h^2) error
    assert np.all(np.array(alg) < 0.1 * np.array(disc))


def test_fmg_2d_reaches_the_discretisation_error_in_one_pass() -> None:
    hs, errs = [], []
    for L in range(4, 8):
        h, f, u = _sine_2d(L)
        res = full_multigrid_2d(f)
        N = 2**L - 1
        # the discrete solution from an independent solver (DST-I, chapter 2)
        u_h = fast_poisson_2d(f.reshape(N, N), h).u.ravel()
        disc = np.max(np.abs(u_h - u))
        assert np.max(np.abs(res.x - u_h)) < disc  # one pass: below the h^2 error
        w = full_multigrid_2d(f, cycle="W").x
        assert np.max(np.abs(w - u_h)) < 0.3 * disc
        hs.append(h)
        errs.append(np.max(np.abs(res.x - u)))
    assert viz.empirical_order(hs, errs) == pytest.approx(2.0, abs=0.4)
    assert errs[-2] / errs[-1] == pytest.approx(4.0, rel=0.25)


def test_fmg_work_is_linear_and_w_cycle_work_is_n_log_n(monkeypatch) -> None:
    points = [0]
    laplace = mg._laplace_1d

    def counted(u, h):
        points[0] += len(u)
        return laplace(u, h)

    monkeypatch.setattr(mg, "_laplace_1d", counted)

    def work(run, L: int) -> float:
        points[0] = 0
        run(_sine_1d(L)[1])
        return points[0] / (2**L - 1)  # stencil applications per fine point

    levels = (8, 10, 12, 14)
    fmg = [work(full_multigrid_1d, L) for L in levels]
    assert max(fmg) / min(fmg) < 1.1  # O(N): bounded work per point
    one = {"tol": 0.0, "maxiter": 1}
    v = [work(lambda f: multigrid_1d(f, **one), L) for L in levels]
    w = [work(lambda f: multigrid_1d(f, cycle="W", **one), L) for L in levels]
    assert max(v) / min(v) < 1.1
    assert np.all(np.diff(w) > 0)  # O(N log N): grows linearly in L = log2 N
    assert np.diff(w) == pytest.approx(np.full(3, w[1] - w[0]), rel=0.05)
    assert fmg[-1] < 2.5 * v[-1]  # one FMG pass costs about two V-cycles


def test_fmg_extra_cycles_and_validation() -> None:
    _, f, _ = _sine_1d(6)
    res = full_multigrid_1d(f, tol=1e-10, maxiter=20)
    assert res.converged and res.iterations < multigrid_1d(f, tol=1e-10).iterations
    one_pass = full_multigrid_1d(f).residuals[0]
    assert full_multigrid_1d(f, cycles=2).residuals[0] < one_pass
    f2 = np.ones(15 * 15)
    f2_copy = f2.copy()
    full_multigrid_2d(f2, shift=2.0)
    np.testing.assert_array_equal(f2, f2_copy)
    with pytest.raises(ValueError, match="cycle"):
        multigrid_1d(f, cycle="F")
    with pytest.raises(ValueError, match="cycle"):
        multigrid_2d(f2, cycle="w")
    with pytest.raises(ValueError, match="cycles"):
        full_multigrid_1d(f, cycles=0)
    with pytest.raises(ValueError, match="cycles"):
        full_multigrid_2d(f2, cycles=0)
    with pytest.raises(ValueError):
        full_multigrid_1d(np.ones(10))
    with pytest.raises(ValueError):
        full_multigrid_2d(np.ones(16 * 16))
    with pytest.raises(ValueError):
        full_multigrid_2d(f2, shift=-1.0)


def test_smoothing_factor_of_damped_jacobi_matches_the_closed_form() -> None:
    assert smoothing_factor(2 / 3) == pytest.approx(1 / 3, abs=1e-14)
    assert smoothing_factor(0.8, d=2) == pytest.approx(3 / 5, abs=1e-14)
    for omega in (0.3, 0.5, 2 / 3, 0.9, 1.0):
        mu1 = max(abs(1 - omega), abs(1 - 2 * omega))  # theta = pi/2 and pi
        mu2 = max(abs(1 - omega / 2), abs(1 - 2 * omega))
        assert smoothing_factor(omega) == pytest.approx(mu1, abs=1e-14)
        assert smoothing_factor(omega, d=2) == pytest.approx(mu2, abs=1e-14)
    # omega = 2/3 is the best damping in 1D
    omegas = np.linspace(0.3, 1.2, 91)
    best = omegas[np.argmin([smoothing_factor(w) for w in omegas])]
    assert best == pytest.approx(2 / 3, abs=0.01)


def test_smoothing_factor_of_gauss_seidel() -> None:
    assert smoothing_factor(1.0, "gauss_seidel") == pytest.approx(1 / np.sqrt(5))
    assert smoothing_factor(1.0, "gauss_seidel", d=2) == pytest.approx(0.5, abs=1e-4)
    # Gauss-Seidel smooths better than the best damped Jacobi in 2D
    assert smoothing_factor(1.0, "gauss_seidel", d=2) < smoothing_factor(0.8, d=2)


def _dense_two_grid(N: int, d: int, omega: float, nu1: int, nu2: int) -> float:
    """Spectral radius of the damped-Jacobi two-grid matrix on the Dirichlet grid."""
    A = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    n = (N - 1) // 2
    R = np.zeros((n, N))
    for i in range(n):
        R[i, 2 * i : 2 * i + 3] = (0.25, 0.5, 0.25)
    P = 2 * R.T
    Ac = (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / 4
    if d == 2:
        Id, Ic = np.eye(N), np.eye(n)
        A = np.kron(A, Id) + np.kron(Id, A)
        Ac = np.kron(Ac, Ic) + np.kron(Ic, Ac)
        R, P = np.kron(R, R), np.kron(P, P)
    S = np.eye(len(A)) - omega * A / np.diag(A)[:, None]
    K = np.eye(len(A)) - P @ np.linalg.solve(Ac, R @ A)
    mp = np.linalg.matrix_power
    return float(np.max(np.abs(np.linalg.eigvals(mp(S, nu2) @ K @ mp(S, nu1)))))


@pytest.mark.parametrize(
    "d, omega, nu1, nu2, N, rtol",
    [(1, 2 / 3, 1, 1, 31, 1e-6), (1, 2 / 3, 2, 1, 63, 1e-6), (2, 0.8, 1, 1, 15, 0.03)],
)
def test_two_grid_factor_matches_the_dense_two_grid_matrix(d, omega, nu1, nu2, N, rtol):
    lfa = two_grid_factor(omega, d=d, nu1=nu1, nu2=nu2)
    assert lfa == pytest.approx(_dense_two_grid(N, d, omega, nu1, nu2), rel=rtol)


def test_two_grid_factor_is_about_mu_to_the_nu() -> None:
    # damped Jacobi in 1D: exactly mu^nu = (1/3)^nu for nu1 + nu2 = nu <= 2
    assert two_grid_factor(2 / 3, nu1=1, nu2=0) == pytest.approx(1 / 3)
    assert two_grid_factor(2 / 3, nu1=1, nu2=1) == pytest.approx(1 / 9)
    # with more sweeps the coarse-grid correction limits the factor: the
    # default cycle nu1 = nu2 = 2 gives 5/81, five times mu^4 = 1/81, and
    # the dense two-grid matrix on a fine grid agrees
    assert two_grid_factor(2 / 3, nu1=2, nu2=2) == pytest.approx(5 / 81, rel=1e-12)
    assert _dense_two_grid(127, 1, 2 / 3, 2, 2) == pytest.approx(5 / 81, rel=2e-3)
    for nu in (3, 4, 6):
        rho = two_grid_factor(2 / 3, nu1=(nu + 1) // 2, nu2=nu // 2)
        assert rho > 2 * (1 / 3) ** nu
    # 2D lexicographic Gauss-Seidel: the classical values 0.400, 0.193, 0.119
    # (Trottenberg, Oosterlee, Schuller, "Multigrid", Table 4.1)
    for nu, ref in ((1, 0.400), (2, 0.193), (3, 0.119)):
        rho = two_grid_factor(1.0, "gauss_seidel", d=2, nu1=(nu + 1) // 2, nu2=nu // 2)
        assert rho == pytest.approx(ref, abs=2e-3)
        assert rho <= smoothing_factor(1.0, "gauss_seidel", d=2) ** nu + 1e-3


def test_fourier_analysis_validation() -> None:
    with pytest.raises(ValueError, match="kind"):
        smoothing_factor(1.0, kind="sor")
    with pytest.raises(ValueError, match="omega"):
        smoothing_factor(0.0)
    with pytest.raises(ValueError, match="omega"):
        two_grid_factor(2.0, "gauss_seidel")
    with pytest.raises(ValueError, match="d must"):
        smoothing_factor(0.5, d=3)
    with pytest.raises(ValueError, match="n_theta"):
        smoothing_factor(0.5, n_theta=30)
    with pytest.raises(ValueError, match="nu1"):
        two_grid_factor(0.5, nu1=-1)


@pytest.mark.parametrize("n_theta", [44, 60, 88, 120, 164, 256])
def test_smoothing_factor_includes_pi_half_for_every_grid(n_theta: int) -> None:
    """theta = pi/2 belongs to the high frequencies; rounding dropped it."""
    assert smoothing_factor(0.5, n_theta=n_theta) == pytest.approx(0.5)
    assert smoothing_factor(0.5, d=2, n_theta=n_theta) == pytest.approx(0.75)


# --------------------------------------------------------------------------
# transfer operators and one coarse-grid correction, step by step
# --------------------------------------------------------------------------


def _laplace_matrix(n: int, h: float) -> np.ndarray:
    return (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h**2


def test_restriction_of_a_vector_by_hand() -> None:
    r = np.array([4.0, 8, 0, -4, 2, 6, 10])
    np.testing.assert_allclose(mg.restrict_1d(r), [5, -1.5, 6])
    np.testing.assert_allclose(mg.restrict_1d(r, "injection"), [8, -4, 6])


def test_restriction_keeps_smooth_vectors_and_full_weighting_is_half_p_transpose() -> (
    None
):
    n = 31
    x = np.arange(1, n + 1) / (n + 1)
    xc = x[1::2]
    for kind in ("full_weighting", "injection"):
        np.testing.assert_allclose(mg.restrict_1d(3 * x - 1, kind), 3 * xc - 1)
    # a smooth (quadratic) vector: full weighting is second order accurate
    q = x**2
    assert np.max(np.abs(mg.restrict_1d(q) - xc**2)) <= (1 / (n + 1)) ** 2 / 2 + 1e-15
    m = (n - 1) // 2
    P = np.column_stack([mg.prolong_1d(e) for e in np.eye(m)])
    R = np.column_stack([mg.restrict_1d(e) for e in np.eye(n)])
    np.testing.assert_allclose(R, P.T / 2)
    # full weighting removes the highest frequency, injection does not
    zigzag = (-1.0) ** np.arange(n)  # theta = pi, invisible on the coarse grid
    assert np.max(np.abs(mg.restrict_1d(zigzag))) < 1e-12
    assert np.max(np.abs(mg.restrict_1d(zigzag, "injection"))) > 0.5


def test_prolongation_is_exact_on_piecewise_linear_vectors_that_vanish_at_the_ends():
    m = 7
    xc = np.arange(1, m + 1) / (m + 1)
    xf = np.arange(1, 2 * m + 2) / (2 * m + 2)
    # zero boundary values: linear pieces through 0 at both ends
    e = np.minimum(xc, 1 - xc)  # piecewise linear with a kink on a coarse point
    np.testing.assert_allclose(mg.prolong_1d(e), np.minimum(xf, 1 - xf))
    np.testing.assert_allclose(mg.prolong_1d([2.0]), [1, 2, 1])


def test_prolongation_misses_a_linear_vector_with_a_nonzero_boundary_value() -> None:
    # x on the coarse points of h = 1/8; the right boundary value would be
    # 1, but interpolation uses 0 there: the last fine point gets 3/8, not 7/8
    xf = np.arange(1, 8) / 8
    expected = xf.copy()
    expected[-1] = 3 / 8
    np.testing.assert_array_equal(mg.prolong_1d([1 / 4, 1 / 2, 3 / 4]), expected)
    # full weighting, in contrast, keeps the linear vector at the coarse points
    np.testing.assert_allclose(mg.restrict_1d(xf), xf[1::2], rtol=1e-15)


def test_transfer_operators_check_their_arguments() -> None:
    with pytest.raises(ValueError, match="kind"):
        mg.restrict_1d(np.ones(7), "average")
    with pytest.raises(ValueError, match="r must"):
        mg.restrict_1d(np.ones(6))
    with pytest.raises(ValueError, match="n must"):
        mg.prolong_1d(np.ones(3), 8)
    with pytest.raises(ValueError, match="e_c"):
        mg.prolong_1d(np.ones((2, 2)))
    with pytest.raises(ValueError, match="u must"):
        mg.two_grid_step_1d(np.ones(4), np.ones(4))
    with pytest.raises(ValueError, match="f must"):
        mg.two_grid_step_1d(np.ones(7), np.ones(5))
    with pytest.raises(ValueError, match="omega"):
        mg.two_grid_step_1d(np.ones(7), np.ones(7), omega=1.5)
    with pytest.raises(ValueError, match="nu1"):
        mg.two_grid_step_1d(np.ones(7), np.ones(7), nu1=-1)


def test_two_grid_stages_follow_the_six_steps() -> None:
    n = 15
    h = 1 / (n + 1)
    A = _laplace_matrix(n, h)
    rng = np.random.default_rng(3)
    u0, f = rng.standard_normal(n), rng.standard_normal(n)
    st = mg.two_grid_step_1d(u0, f, nu1=1, nu2=2)
    w = 2 / 3
    u = u0 + w * (f - A @ u0) / np.diag(A)
    np.testing.assert_allclose(st.smoothed, u)
    np.testing.assert_allclose(st.residual, f - A @ u)
    np.testing.assert_allclose(st.coarse_residual, mg.restrict_1d(f - A @ u))
    Ac = _laplace_matrix(7, 2 * h)
    np.testing.assert_allclose(Ac @ st.coarse_error, st.coarse_residual, atol=1e-9)
    np.testing.assert_allclose(st.correction, mg.prolong_1d(st.coarse_error))
    np.testing.assert_allclose(st.corrected, u + st.correction)
    v = st.corrected
    for _ in range(2):
        v = v + w * (f - A @ v) / np.diag(A)
    np.testing.assert_allclose(st.result, v)
    # the inputs are not modified
    assert st.smoothed is not u0


@pytest.mark.parametrize("nu", [1, 2])
def test_two_grid_factor_is_measured_and_injection_is_slower(nu) -> None:
    n = 31
    rho = {}
    for kind in ("full_weighting", "injection"):
        G = np.column_stack(
            [
                mg.two_grid_step_1d(e, np.zeros(n), nu, nu, restriction=kind).result
                for e in np.eye(n)
            ]
        )
        rho[kind] = max(abs(np.linalg.eigvals(G)))
    assert rho["full_weighting"] < 0.2
    assert rho["full_weighting"] == pytest.approx(
        two_grid_factor(2 / 3, nu1=nu, nu2=nu), rel=0.02
    )
    assert rho["injection"] > 1.5 * rho["full_weighting"]


def test_injection_doubles_the_galerkin_operator_and_overcorrects() -> None:
    n = 31
    m, h = (n - 1) // 2, 1 / (n + 1)
    A, Ac = _laplace_matrix(n, h), _laplace_matrix(m, 2 * h)
    P = np.column_stack([mg.prolong_1d(e) for e in np.eye(m)])
    R_fw = np.column_stack([mg.restrict_1d(e) for e in np.eye(n)])
    R_inj = np.column_stack([mg.restrict_1d(e, "injection") for e in np.eye(n)])
    np.testing.assert_allclose(R_fw @ A @ P, Ac, atol=1e-9)  # Galerkin product
    np.testing.assert_allclose(R_inj @ A @ P, 2 * Ac, atol=1e-9)
    # one cycle on a rough start: full weighting shrinks it, injection blows it up
    x = np.arange(1, n + 1) / (n + 1)
    e0 = np.sin(2 * np.pi * x) + 0.4 * np.random.default_rng(6).standard_normal(n)
    zero = np.zeros(n)
    for nu in (0, 1, 2):
        fw = mg.two_grid_step_1d(e0, zero, nu, nu).result
        inj = mg.two_grid_step_1d(e0, zero, nu, nu, restriction="injection").result
        assert np.linalg.norm(fw) < 0.5 * np.linalg.norm(e0)
        assert np.linalg.norm(inj) > 2 * np.linalg.norm(e0)

    # transient growth: ||G_inj||_2 grows like n^2 while rho stays small
    def norm_and_rho(N, kind):
        G = np.column_stack(
            [
                mg.two_grid_step_1d(e, np.zeros(N), 2, 2, restriction=kind).result
                for e in np.eye(N)
            ]
        )
        return np.linalg.norm(G, 2), max(abs(np.linalg.eigvals(G)))

    (n31, rho31), (n63, _) = (
        norm_and_rho(31, "injection"),
        norm_and_rho(63, "injection"),
    )
    assert rho31 < 0.2 and n31 > 10
    assert n63 / n31 == pytest.approx(4, rel=0.1)
    assert norm_and_rho(31, "full_weighting")[0] < 0.2


def test_two_grid_correction_without_smoothing_kills_only_smooth_errors() -> None:
    n = 31
    x = np.arange(1, n + 1) / (n + 1)
    smooth, rough = np.sin(np.pi * x), np.sin(30 * np.pi * x)
    zero = np.zeros(n)
    after_smooth = mg.two_grid_step_1d(smooth, zero, 0, 0).result
    after_rough = mg.two_grid_step_1d(rough, zero, 0, 0).result
    assert np.linalg.norm(after_smooth) < 0.01 * np.linalg.norm(smooth)
    assert np.linalg.norm(after_rough) > 0.9 * np.linalg.norm(rough)


def test_cycles_use_the_public_transfer_operators() -> None:
    rng = np.random.default_rng(4)
    r = rng.standard_normal(15)
    np.testing.assert_array_equal(mg._restrict_1d(r), mg.restrict_1d(r))
    np.testing.assert_array_equal(mg._prolong_1d(r[:7], 15), mg.prolong_1d(r[:7]))
