"""Tests for numprog.part2.ch14_time_integration.time_integration: order conditions,
zero-stability, stability regions, empirical orders of multistep and implicit RK
methods, matrix functions, splitting, exponential integrators, dispersion and
Parareal."""

from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm as scipy_expm

from numprog.exercises import pde
from numprog.exercises.core import _show
from numprog.part1.ch05_odes import ode
from numprog.part2.ch14_time_integration import time_integration as ti
from numprog.viz import empirical_order


def _f(t, y):
    return -y + np.sin(t)


def _exact(t):
    return 1.5 * np.exp(-t) + 0.5 * (np.sin(t) - np.cos(t))


# ---- multistep methods as data ----------------------------------------------------


@pytest.mark.parametrize(
    ("method", "order"),
    [(ti.AB1, 1), (ti.AB2, 2), (ti.AB3, 3), (ti.AB4, 4), (ti.AM1, 2), (ti.AM2, 3),
     (ti.AM3, 4)] + [(ti.bdf(k), k) for k in range(1, 8)],
)  # fmt: skip
def test_order_conditions(method, order) -> None:
    assert method.order == order
    C = method.order_conditions()
    assert all(c == 0 for c in C[: order + 1]) and C[order + 1] != 0


@pytest.mark.parametrize("k", [1, 2, 6, 7, 8, 9, 12])
def test_order_and_error_constant_of_long_bdf_methods(k: int) -> None:
    assert ti.bdf(k).order == k
    assert ti.error_constants(ti.bdf(k)) == Fraction(-1, k + 1)


def test_bdf_coefficients_are_derived_exactly() -> None:
    assert ti.BDF2.alpha == (Fraction(1, 3), Fraction(-4, 3), Fraction(1))
    assert ti.BDF2.beta[-1] == Fraction(2, 3)
    assert ti.BDF3.alpha[0] == Fraction(-2, 11)
    assert ti.error_constants(ti.AM1) == Fraction(-1, 12)  # trapezoid


def test_root_condition_holds_up_to_bdf6_and_fails_for_bdf7() -> None:
    for k in range(1, 7):
        assert ti.root_condition(ti.bdf(k))[0]
    ok, roots = ti.root_condition(ti.bdf(7))
    assert not ok and np.max(np.abs(roots)) > 1
    weak = ti._lmm("weak", [1, -2, 1], [0, 0, 1])  # double root at 1
    assert not ti.root_condition(weak)[0]


def test_stability_regions_and_dahlquist_barrier() -> None:
    left = np.array([-0.5 + 3j, -10.0, -1e3 + 1e3j, -1e-3 + 50j])
    # near the imaginary axis, where BDF3 and higher are not stable
    left = np.concatenate([left, -0.05 + 1j * np.linspace(0.2, 3, 15)])
    for m in (ti.BDF1, ti.BDF2, ti.AM1):  # A-stable, order <= 2
        assert np.all(ti.absolutely_stable(m, left))
    # BDF3: not A-stable (a sliver near the imaginary axis is missing)
    assert not ti.absolutely_stable(ti.BDF3, -0.05 + 1.5j)[0]
    # AB2's real interval is (-1, 0)
    assert ti.absolutely_stable(ti.AB2, -0.9)[0]
    assert not ti.absolutely_stable(ti.AB2, -1.1)[0]
    # every A-stable method in the library has order <= 2
    for m in ti.MULTISTEP.values():
        if np.all(ti.absolutely_stable(m, left)):
            assert m.order <= 2


def test_pole_of_an_implicit_method_is_not_stable() -> None:
    # at z = alpha_k / beta_k the new value drops out: 0 y_{n+1} = y_n
    for m in (ti.BDF1, ti.BDF2, ti.BDF3, ti.AM1, ti.AM2, ti.AM3):
        pole = float(m.alpha[-1] / m.beta[-1])
        assert not np.any(ti.absolutely_stable(m, [pole - 1e-3, pole, pole + 1e-3]))


def test_double_roots_on_the_unit_circle_are_not_stable() -> None:
    weak = ti._lmm("weak", [1, -2, 1], [0, 0, 1])  # y_n = n at z = 0
    assert not ti.absolutely_stable(weak, 0)[0]
    midpoint = ti._lmm("midpoint", [-1, 0, 1], [0, 2, 0])
    y = [1.0, 1.0 + 1j]
    for _ in range(1000):
        y.append(y[-2] + 2 * 1j * y[-1])
    assert abs(y[-1]) > 1000  # double root i at z = i: linear growth
    assert not ti.absolutely_stable(midpoint, 1j)[0]
    assert ti.absolutely_stable(midpoint, 0.9j)[0]
    for m in ti.MULTISTEP.values():  # zero-stable methods keep z = 0
        assert ti.absolutely_stable(m, 0)[0]


def test_bdf_wedges_and_adams_intervals() -> None:
    # angles of A(alpha)-stability as in the literature (Hairer and Wanner)
    angles = {3: 86.03, 4: 73.35, 5: 51.84, 6: 17.84}
    r = np.logspace(-2, 2, 200)
    for k, angle in angles.items():
        inside = -r * np.exp(1j * np.radians(angle - 0.1))
        outside = -r * np.exp(1j * np.radians(angle + 0.5))
        assert np.all(ti.absolutely_stable(ti.bdf(k), inside))
        assert not np.all(ti.absolutely_stable(ti.bdf(k), outside))
    assert np.all(ti.absolutely_stable(ti.AM1, [-1.0, -1e4]))
    for m, end in ((ti.AM2, 6.0), (ti.AM3, 3.0)):  # implicit, but bounded
        assert ti.absolutely_stable(m, -end + 0.01)[0]
        assert not ti.absolutely_stable(m, -end - 0.01)[0]


def test_boundary_locus_passes_through_zero() -> None:
    z = ti.boundary_locus(ti.BDF2)
    assert abs(z[0]) < 1e-12  # theta = 0: consistency, rho(1) = 0
    assert np.all(np.real(z) >= -1e-12)  # BDF2 locus in the right half plane


@pytest.mark.parametrize(
    ("method", "order"),
    [(ti.AB2, 2), (ti.AB3, 3), (ti.AM1, 2), (ti.AM2, 3), (ti.BDF2, 2), (ti.BDF3, 3),
     (ti.BDF4, 4)],
)  # fmt: skip
def test_empirical_orders(method, order) -> None:
    dts = [0.1, 0.05, 0.025, 0.0125]
    errs = [
        abs(ti.lmm_solve(method, _f, (0, 2), 1.0, dt)[1][-1, 0] - _exact(2))
        for dt in dts
    ]
    assert empirical_order(dts, errs) == pytest.approx(order, abs=0.25)


def test_bdf2_beats_explicit_methods_on_a_stiff_problem() -> None:
    def stiff(t, y):
        return -1000 * (y - np.cos(t)) - np.sin(t)

    t, Y = ti.lmm_solve(
        ti.BDF2, stiff, (0, 2), 1.0, 0.05, jac=lambda t, y: np.array([[-1000.0]])
    )
    assert np.max(np.abs(Y[:, 0] - np.cos(t))) < 1e-3
    adaptive = ode.adaptive_rk(
        ode.DORMAND_PRINCE, stiff, (0, 2), 1.0, rtol=1e-4, atol=1e-6
    )
    assert len(adaptive.t) > 10 * len(t)  # explicit: steps set by stability
    with np.errstate(over="ignore", invalid="ignore"):
        _, Ya = ti.lmm_solve(ti.AB2, stiff, (0, 2), 1.0, 0.05)
    assert not np.all(np.isfinite(Ya)) or np.max(np.abs(Ya)) > 1e6


# ---- implicit Runge-Kutta ----------------------------------------------------------


def _pendulum(t, y):
    return np.array([y[1], -np.sin(y[0])])


@pytest.mark.parametrize("method", list(ti.IMPLICIT_RK.values()), ids=lambda m: m.name)
def test_implicit_rk_orders(method) -> None:
    ref = solve_ivp(
        _pendulum, (0, 2), [1.0, 0.0], method="DOP853", rtol=1e-13, atol=1e-13
    ).y[:, -1]
    dts = [0.2, 0.1, 0.05]
    errs = [
        np.linalg.norm(
            ti.irk_solve(method, _pendulum, (0, 2), [1.0, 0.0], dt)[1][-1] - ref
        )
        for dt in dts
    ]
    assert empirical_order(dts, errs) == pytest.approx(method.order, abs=0.25)


def test_gauss_is_a_stable_and_radau_is_l_stable() -> None:
    iy = 1j * np.linspace(-50, 50, 11)
    for m in (ti.GAUSS1, ti.GAUSS2):
        np.testing.assert_allclose(
            np.abs(ti.irk_stability_function(m, iy)), 1.0, atol=1e-12
        )
    for m in (ti.RADAU_IIA2, ti.RADAU_IIA3):
        assert abs(ti.irk_stability_function(m, -1e8)[0]) < 1e-6
        assert np.all(np.abs(ti.irk_stability_function(m, iy)) <= 1 + 1e-12)
    # R(z) approximates e^z to the order of the method
    z = np.array([0.1, 0.05])
    err = np.abs(ti.irk_stability_function(ti.RADAU_IIA3, z) - np.exp(z))
    assert np.log2(err[0] / err[1]) == pytest.approx(6, abs=0.2)  # local order p + 1


def test_irk_on_van_der_pol_with_large_mu() -> None:
    mu = 1000.0

    def vdp(t, y):
        return np.array([y[1], mu * ((1 - y[0] ** 2) * y[1]) - y[0]])

    def jac(t, y):
        return np.array([[0.0, 1.0], [-2 * mu * y[0] * y[1] - 1, mu * (1 - y[0] ** 2)]])

    t, Y = ti.irk_solve(ti.RADAU_IIA3, vdp, (0, 1), [2.0, 0.0], 0.01, jac=jac)
    ref = solve_ivp(
        vdp, (0, 1), [2.0, 0.0], method="Radau", rtol=1e-10, atol=1e-10, jac=jac
    )
    assert abs(Y[-1, 0] - ref.y[0, -1]) < 1e-6


def test_newton_failure_reports_the_time_and_is_a_value_error() -> None:
    # y' = y^2 from y(0) = 1 blows up at t = 1. Implicit Euler solves
    # z - h z^2 = y_n, which has a real root only while 4 h y_n <= 1: with
    # h = 0.2 the first step gives y_1 = (1 - sqrt(0.2)) / 0.4 > 1.25, so the
    # step to t = 0.4 has no solution.
    def f(t, y):
        return y**2

    with np.errstate(all="ignore"), pytest.raises(ti.NewtonFailure) as info:
        ti.lmm_solve(ti.BDF1, f, (0, 1), [1.0], 0.2)
    assert isinstance(info.value, ValueError)
    assert info.value.t == pytest.approx(0.4)
    assert "t = 0.4" in str(info.value)

    # Radau IIA with h = 0.3: the step that starts at t = 0.6 fails
    with np.errstate(all="ignore"), pytest.raises(ValueError) as info:
        ti.irk_solve(
            ti.RADAU_IIA3, f, (0, 0.9), [1.0], 0.3, jac=lambda t, y: 2 * y[None, :]
        )
    assert isinstance(info.value, ti.NewtonFailure)
    assert info.value.t == pytest.approx(0.6)

    # Gauss 1 on y' = 4 y with h = 0.5: the Newton matrix 1 - (h / 2) 4 is 0
    with pytest.raises(ti.NewtonFailure) as info:
        ti.irk_solve(
            ti.GAUSS1,
            lambda t, y: 4 * y,
            (0, 0.5),
            [1.0],
            0.5,
            jac=lambda t, y: np.array([[4.0]]),
        )
    assert info.value.t == pytest.approx(0.0)
    assert "singular" in str(info.value)
    assert isinstance(info.value.__cause__, ValueError)


@pytest.mark.parametrize(("h", "t_fail"), [(0.5, 0.5), (0.25, 0.75), (0.1, 0.9)])
def test_overflowing_newton_iteration_is_a_failure(h: float, t_fail: float) -> None:
    # y' = y^2, y = 1 / (1 - t): the iteration of the last step before the
    # blow-up overflows, which must not pass for convergence
    with np.errstate(all="ignore"), pytest.raises(ti.NewtonFailure) as info:
        ti.irk_solve(ti.RADAU_IIA3, lambda t, y: y**2, (0, 1), [1.0], h)
    assert info.value.t == pytest.approx(t_fail)


@pytest.mark.parametrize("d", [1, 3])
def test_numerical_jacobian_costs_d_plus_one_evaluations(d: int) -> None:
    calls = [0]

    def f(t, y):
        calls[0] += 1
        return -y

    counts = []
    for jac in (None, lambda t, y: -np.eye(d)):
        calls[0] = 0
        ti.irk_solve(ti.RADAU_IIA3, f, (0, 0.1), np.ones(d), 0.1, jac=jac)
        counts.append(calls[0])
    assert counts[0] - counts[1] == d + 1


# ---- explicit SSP-RK3 ---------------------------------------------------------------


def test_ssp_rk3_stability_function_is_the_cubic_taylor_polynomial() -> None:
    # every 3-stage explicit method of order 3 has R(z) = 1 + z + z^2/2 + z^3/6
    rng = np.random.default_rng(0)
    z = rng.standard_normal(20) + 1j * rng.standard_normal(20)
    R = ode.stability_function(ti.SSP_RK3, z)
    np.testing.assert_allclose(R, 1 + z + z**2 / 2 + z**3 / 6, rtol=1e-13)
    assert ti.SSP_RK3.explicit and ti.SSP_RK3.order == 3


def test_ssp_rk3_has_order_three() -> None:
    step = ode.explicit_rk(ti.SSP_RK3)
    dts = [0.1, 0.05, 0.025, 0.0125]
    errs = [abs(ode.integrate(step, _f, (0, 2), 1.0, dt)[1][-1, 0] - _exact(2))
            for dt in dts]  # fmt: skip
    assert empirical_order(dts, errs) == pytest.approx(3.0, abs=0.2)


# ---- matrix functions ---------------------------------------------------------------


@pytest.mark.parametrize("scale", [0.1, 1.0, 30.0])
def test_expm_matches_scipy(scale: float) -> None:
    M = np.random.default_rng(1).standard_normal((6, 6)) * scale
    ref = scipy_expm(M)
    np.testing.assert_allclose(
        ti.expm(M), ref, rtol=1e-11, atol=1e-11 * np.abs(ref).max()
    )


def test_phi_functions_scalar_and_small_argument() -> None:
    for z in (2.0, -3.0, 1e-9):
        p = ti.phi_functions(z, 3)
        assert p[0] == pytest.approx(np.exp(z))
        assert p[1] == pytest.approx(np.expm1(z) / z if z != 0 else 1.0, rel=1e-13)
        if abs(z) > 1e-3:
            assert p[2] == pytest.approx((np.exp(z) - 1 - z) / z**2, rel=1e-12)
    assert ti.phi_functions(1e-9, 3)[3] == pytest.approx(1 / 6, rel=1e-8)


# ---- splitting and exponential integrators -------------------------------------------


def test_lie_is_first_and_strang_second_order() -> None:
    A = np.array([[0.0, 1.0], [-1.0, 0.0]])
    B = np.array([[-0.5, 0.0], [0.3, -1.0]])
    exact = scipy_expm(1.0 * (A + B)) @ np.array([1.0, 0.0])

    def flow(M):
        return lambda y, t, h: ti.expm(h * M) @ y

    dts = [0.1, 0.05, 0.025]
    lie = [
        np.linalg.norm(
            ti.lie_splitting(flow(A), flow(B), (0, 1), [1.0, 0.0], dt)[1][-1] - exact
        )
        for dt in dts
    ]
    strang = [
        np.linalg.norm(
            ti.strang_splitting(flow(A), flow(B), (0, 1), [1.0, 0.0], dt)[1][-1] - exact
        )
        for dt in dts
    ]
    assert empirical_order(dts, lie) == pytest.approx(1.0, abs=0.1)
    assert empirical_order(dts, strang) == pytest.approx(2.0, abs=0.1)


@pytest.mark.parametrize("swap", [False, True])
def test_splitting_orders_with_time_dependent_flows(swap: bool) -> None:
    # y' = -y + 3 t^2, split into y' = 3 t^2 and y' = -y (both exact flows)
    def forcing(y, t, h):
        return y + (t + h) ** 3 - t**3

    def decay(y, t, h):
        return y * np.exp(-h)

    flows = (decay, forcing) if swap else (forcing, decay)
    exact = 3 - 5 * np.exp(-1.0)  # 3 t^2 - 6 t + 6 + (y0 - 6) e^{-t}, y0 = 1
    dts = [0.1, 0.05, 0.025, 0.0125]
    for method, order in ((ti.lie_splitting, 1.0), (ti.strang_splitting, 2.0)):
        errs = [abs(method(*flows, (0, 1), [1.0], h)[1][-1, 0] - exact) for h in dts]
        assert empirical_order(dts, errs) == pytest.approx(order, abs=0.1)


def test_exponential_euler_is_exact_for_constant_forcing() -> None:
    L = np.array([[-1000.0, 1.0], [0.0, -2.0]])
    c = np.array([3.0, -1.0])
    t, Y = ti.exponential_euler(L, lambda t, y: c, (0, 1), [1.0, 1.0], 0.25)
    x_star = -np.linalg.solve(L, c)
    exact = x_star + scipy_expm(L) @ (np.array([1.0, 1.0]) - x_star)
    np.testing.assert_allclose(Y[-1], exact, rtol=1e-12)


def test_etd2_and_imex_orders_on_a_stiff_semilinear_problem() -> None:
    L = np.diag([-500.0, -1.0])

    def N(t, y):  # the slow part drives the fast one (no initial layer in N)
        return np.array([np.sin(y[1]), np.cos(t) - y[1] ** 3])

    def full(t, y):
        return L @ y + N(t, y)

    ref = solve_ivp(full, (0, 1), [1.0, 1.0], method="Radau", rtol=1e-12, atol=1e-12).y[
        :, -1
    ]
    dts = [0.1, 0.05, 0.025]
    e2 = [
        np.linalg.norm(ti.etd2(L, N, (0, 1), [1.0, 1.0], dt)[1][-1] - ref) for dt in dts
    ]
    e1 = [
        np.linalg.norm(ti.imex_euler(L, N, (0, 1), [1.0, 1.0], dt)[1][-1] - ref)
        for dt in dts
    ]
    assert empirical_order(dts, e2) == pytest.approx(2.0, abs=0.25)
    assert empirical_order(dts, e1) == pytest.approx(1.0, abs=0.2)


# ---- dispersion and Parareal ---------------------------------------------------


def test_semi_discrete_symbols() -> None:
    th = np.array([0.1, 0.05])
    for scheme, order in (("central2", 2), ("central4", 4)):
        err = np.abs(np.real(ti.semi_discrete_symbol(scheme, th)) / th - 1)
        assert np.log2(err[0] / err[1]) == pytest.approx(order, abs=0.05)
        assert np.all(np.imag(ti.semi_discrete_symbol(scheme, th)) == 0)
    assert np.all(np.imag(ti.semi_discrete_symbol("upwind1", th)) < 0)  # damping
    with pytest.raises(ValueError):
        ti.semi_discrete_symbol("magic", th)


@pytest.mark.parametrize("shift", [1, -1])
def test_sign_of_the_imaginary_symbol_damps_or_amplifies(shift: int) -> None:
    # u_t = -D u on a ring with the one-sided difference D: a mode is
    # multiplied by exp(Im(kappa) t / h), Im kappa < 0 for the upwind side
    n, k, t = 20, 3, 0.1
    h, theta = 1 / n, 2 * np.pi * k / n
    S = np.roll(np.eye(n), shift, axis=0)  # (S u)_j = u_{j - shift}
    D = shift * (np.eye(n) - S) / h
    u0 = np.exp(1j * theta * np.arange(n))
    factor = np.abs(scipy_expm(-t * D) @ u0)
    im = shift * np.imag(ti.semi_discrete_symbol("upwind1", theta))
    np.testing.assert_allclose(factor, np.exp(im * t / h), rtol=1e-10)
    assert (factor[0] < 1) == (im < 0)


def test_parareal_reaches_the_fine_solution() -> None:
    def prop(steps):
        def p(y, t0, t1):
            return ode.integrate(
                ode.explicit_rk(ode.RK4), _f, (t0, t1), y, (t1 - t0) / steps
            )[1][-1]

        return p

    coarse, fine = prop(1), prop(50)
    T, U = ti.parareal(coarse, fine, (0, 4), 1.0, N=8, K=8)
    serial = [np.array([1.0])]
    for n in range(8):
        serial.append(fine(serial[-1], T[n], T[n + 1]))
    serial = np.array(serial)
    errs = [np.max(np.abs(U[k] - serial)) for k in range(9)]
    assert errs[-1] < 1e-13
    assert all(b <= a + 1e-15 for a, b in zip(errs, errs[1:], strict=False))
    for k in range(9):  # the first k slices are already exact
        np.testing.assert_allclose(U[k, : k + 1], serial[: k + 1], atol=1e-13)
    assert ti.parareal_speedup(8, 2, 0.01) < 8 / 2


# ---- exercises -----------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_order_exercise_shows_the_constant_that_decides(seed: int) -> None:
    e = pde.lmm_order_exercise(seed)
    p = int(e.fields[-1].answer)
    m = next(m for m in (ti.AB2, ti.AM1, ti.BDF2, ti.AM2) if m.name in e.steps[-1])
    assert m.order == p
    assert _show(m.order_conditions(p + 1)[-1]) in " ".join(e.steps[1:])
