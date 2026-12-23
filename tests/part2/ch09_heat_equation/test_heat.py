"""Tests for numprog.part2.ch09_heat_equation.heat (the heat equation capstone)."""

import numpy as np
import pytest

from numprog.part1.ch02_interpolation import fourier as ft
from numprog.part1.ch06_iterative_methods import iterative as it
from numprog.part2.ch09_heat_equation import heat as ht
from numprog.viz import empirical_order


def test_explicit_stability_limit_is_about_h_squared_over_four() -> None:
    # exactly 2 / lambda_max = h^2 / (4 cos^2(pi h / 2)), which tends to h^2 / 4
    for N in (7, 31, 63):
        h = 1 / (N + 1)
        exact = h**2 / (4 * np.cos(np.pi * h / 2) ** 2)
        assert ht.explicit_stability_limit(N) == pytest.approx(exact, rel=1e-12)
    h = 1 / 64
    assert ht.explicit_stability_limit(63) == pytest.approx(h**2 / 4, rel=0.001)


def test_spectrum_is_symmetric_and_starts_below_two_pi_squared() -> None:
    for N in (1, 3, 7, 63):
        lo, hi = it.poisson_2d(N).eigenvalue_bounds()
        assert lo < 2 * np.pi**2 and hi < 8 * (N + 1) ** 2
        assert lo + hi == pytest.approx(8 * (N + 1) ** 2, rel=1e-12)


def sine_coefficients(u: np.ndarray) -> np.ndarray:
    """Coefficients c[k-1, j-1] of u in the grid modes sin(j pi x) sin(k pi y)."""
    N = round(np.sqrt(u.size))
    k = np.arange(1, N + 1)
    S = np.sin(np.pi * np.outer(k, k) / (N + 1))
    return 4 / (N + 1) ** 2 * S @ u.reshape(N, N) @ S


def test_hot_square_contains_exactly_the_odd_modes() -> None:
    for N in (15, 30, 31):
        c = np.abs(sine_coefficients(ht.initial_hot_square(N)))
        assert np.all(c[::2, ::2] > 1e-6)
        c[::2, ::2] = 0.0
        assert np.max(c) < 1e-14


def test_blow_up_grows_from_the_checkerboard_in_the_start_value() -> None:
    N = 31
    limit = ht.explicit_stability_limit(N)
    dt, steps = 1.02 * limit, 201
    u0 = ht.initial_hot_square(N)
    start = sine_coefficients(u0)[-1, -1]
    assert 1e-3 < abs(start) < 3e-3  # far above rounding level
    end = sine_coefficients(ht.heat_explicit(N, u0, dt, steps).u)[-1, -1]
    assert end == pytest.approx(start * (1 - 2 * dt / limit) ** steps, rel=1e-6)
    # the smooth mode contains no checkerboard: only rounding errors feed it,
    # so the run cools down first and blows up much later
    run = ht.heat_explicit(N, ht.initial_mode(N), dt, 3000)
    lam = it.poisson_2d(N).eigenvalue_bounds()[0]
    assert run.max_norm[steps] == pytest.approx((1 - dt * lam) ** steps, rel=1e-6)
    assert run.max_norm[-1] > 1e6


def test_explicit_euler_blows_up_just_above_the_limit() -> None:
    N = 15
    u0 = ht.initial_hot_square(N)
    limit = ht.explicit_stability_limit(N)
    stable = ht.heat_explicit(N, u0, 0.95 * limit, 3000)
    assert stable.max_norm[-1] < stable.max_norm[0]  # the plate cools down
    unstable = ht.heat_explicit(N, u0, 1.05 * limit, 3000)
    assert unstable.max_norm[-1] > 1e50  # the fastest grid mode explodes
    assert len(unstable.max_norm) < 3001  # stopped early


@pytest.mark.parametrize("solver", ht.SOLVERS)
def test_implicit_solvers_match_the_exact_discrete_decay(solver: str) -> None:
    N, dt, steps = 15, 0.02, 10  # 20 times the explicit limit: still stable
    u0 = ht.initial_mode(N)
    res = ht.heat_implicit(N, u0, dt, steps, solver=solver)
    expected = ht.mode_decay_implicit(N, dt, steps) * u0
    np.testing.assert_allclose(res.u, expected, rtol=1e-7, atol=1e-12)
    assert res.t[-1] == pytest.approx(dt * steps)
    assert res.iterations.shape == (steps,)
    assert np.all(np.diff(res.max_norm) < 0)


def test_all_solvers_agree_on_the_hot_square() -> None:
    N = 15
    u0 = ht.initial_hot_square(N)
    runs = {s: ht.heat_implicit(N, u0, 0.005, 6, solver=s).u for s in ht.SOLVERS}
    for s in ht.SOLVERS:
        np.testing.assert_allclose(runs[s], runs["lu"], rtol=1e-7, atol=1e-10)


def test_implicit_euler_is_first_order_in_time() -> None:
    # fine grid, so the O(h^2) space error stays below the time error
    N, T = 63, 0.05
    dts = np.array([0.01, 0.005, 0.0025])
    errors = [
        abs(ht.mode_decay_implicit(N, dt, round(T / dt)) - ht.mode_decay(T))
        for dt in dts
    ]
    assert empirical_order(dts, errors) == pytest.approx(1.0, abs=0.1)


def test_space_error_is_second_order() -> None:
    # tiny dt, so the time error is negligible: the eigenvalue
    # (8/h^2) sin^2(pi h / 2) approaches 2 pi^2 like h^2
    T, dt = 0.05, 1e-6
    hs, errors = [], []
    for N in (7, 15, 31):
        hs.append(1 / (N + 1))
        errors.append(
            abs(ht.mode_decay_implicit(N, dt, round(T / dt)) - ht.mode_decay(T))
        )
    assert empirical_order(hs, errors) == pytest.approx(2.0, abs=0.1)


def test_multigrid_iterations_per_step_grow_far_slower_than_cg() -> None:
    # at tol 1e-10, multigrid needs about one more V-cycle per refinement,
    # CG twice as many iterations
    per_step = {}
    for N in (15, 31, 63):
        res = ht.heat_implicit(N, ht.initial_hot_square(N), 0.01, 3, solver="multigrid")
        per_step[N] = res.iterations.mean()
    assert max(per_step.values()) - min(per_step.values()) <= 3
    cg_15 = ht.heat_implicit(15, ht.initial_hot_square(15), 0.01, 3, solver="cg")
    cg_63 = ht.heat_implicit(63, ht.initial_hot_square(63), 0.01, 3, solver="cg")
    assert cg_63.iterations.mean() > 3 * cg_15.iterations.mean()


def test_ssor_slows_the_growth_of_the_cg_iterations() -> None:
    # CG alone doubles per refinement, with SSOR the count grows like sqrt(N)
    its = {}
    for solver in ("cg", "pcg_ssor"):
        for N in (31, 63):
            u0 = ht.initial_hot_square(N)
            res = ht.heat_implicit(N, u0, 0.01, 3, solver=solver, tol=1e-8)
            its[solver, N] = res.iterations.mean()
    assert its["cg", 63] / its["cg", 31] > 1.9
    assert its["pcg_ssor", 63] / its["pcg_ssor", 31] < 1.6


def test_only_multigrid_restricts_the_grid() -> None:
    for solver in ("multigrid", "pcg_mg"):
        for N in (1, 5):
            with pytest.raises(ValueError, match="2\\^L - 1"):
                ht.heat_implicit(N, np.ones(N * N), 0.1, 1, solver=solver)
    for solver in ("lu", "cg", "pcg_ssor"):
        u = ht.heat_implicit(1, [1.0], 0.1, 1, solver=solver).u
        assert u == pytest.approx([1 / (1 + 0.1 * 16)])  # A = 4 / h^2 = 16


def test_poisson_error_is_second_order_only_for_the_smooth_source() -> None:
    # the two sources of the notebook's section 4.6: a Gaussian and a patch
    # whose edges do not lie on grid lines
    def solve(N: int, patch: bool) -> np.ndarray:
        x = np.arange(1, N + 1) / (N + 1)
        X, Y = np.meshgrid(x, x)
        if patch:
            f = ((X > 0.2) & (X < 0.55) & (Y > 0.3) & (Y < 0.85)).astype(float)
        else:
            f = 5 * np.exp(-80 * ((X - 0.75) ** 2 + (Y - 0.25) ** 2))
        return ft.fast_poisson_2d(f, 1 / (N + 1)).u.reshape(N, N)

    Ns = (15, 31, 63, 127)
    order = {}
    for patch in (False, True):
        fine = solve(1023, patch)
        errors = []
        for N in Ns:
            q = 1024 // (N + 1)
            errors.append(
                np.max(np.abs(solve(N, patch) - fine[q - 1 :: q, q - 1 :: q]))
            )
        order[patch] = empirical_order([1 / (N + 1) for N in Ns], errors)
    assert order[False] == pytest.approx(2.0, abs=0.1)
    assert order[True] < 1.5


def test_heat_keeps_states_and_rejects_bad_input() -> None:
    N = 7
    res = ht.heat_implicit(N, ht.initial_mode(N), 0.01, 6, solver="cg", keep_every=2)
    assert res.states.shape == (4, N * N)  # steps 0, 2, 4, 6
    with pytest.raises(ValueError):
        ht.heat_implicit(N, np.ones(5), 0.01, 3)
    with pytest.raises(ValueError):
        ht.heat_implicit(N, ht.initial_mode(N), 0.01, 3, solver="gauss")
    with pytest.raises(ValueError):
        ht.heat_explicit(N, ht.initial_mode(N), -0.1, 3)
    with pytest.raises(ValueError):
        ht.initial_mode(0)


# --- Capstone II: the uncertain heat equation --------------------------------


def test_implicit_euler_reports_a_solver_that_does_not_converge() -> None:
    u0 = ht.initial_hot_square(15)
    # a relative residual of 1e-30 is out of reach in double precision
    with pytest.raises(RuntimeError, match="multigrid did not reach tol"):
        ht.heat_implicit(15, u0, 1e-2, 1, solver="multigrid", tol=1e-30)
