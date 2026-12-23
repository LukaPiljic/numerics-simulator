"""Tests for numprog.part1.ch05_odes.ode."""

import dataclasses
import warnings

import numpy as np
import pytest
from scipy.linalg import expm

from numprog import viz
from numprog.part1.ch05_odes import ode
from numprog.part1.ch05_odes.ode import (
    BOGACKI_SHAMPINE,
    DORMAND_PRINCE,
    EULER,
    HEUN,
    IMPLICIT_EULER,
    RK4,
    ButcherTableau,
    adams_bashforth2,
    adaptive_rk,
    explicit_rk,
    implicit_euler,
    integrate,
    midpoint_rule,
    stability_function,
    stability_function_full,
    stormer_verlet,
)
from numprog.viz import empirical_order


def decay(t, y):
    return -y


DTS = 1.0 / np.array([20, 40, 80, 160, 320])


def _final_errors(solve, dts=DTS):
    """Error at t = 1 of y' = -y, y(0) = 1, for each step size."""
    return [abs(solve(dt)[1][-1, 0] - np.exp(-1.0)) for dt in dts]


# --- time grid and state -----------------------------------------------------


def test_time_grid_has_both_endpoints():
    t, Y = integrate(explicit_rk(EULER), decay, (0.0, 1.0), 1.0, 0.1)
    assert t.shape == (11,) and Y.shape == (11, 1)
    assert t[0] == 0.0 and t[-1] == 1.0
    assert Y[0, 0] == 1.0


def test_time_grid_shifted_interval():
    t, _ = integrate(explicit_rk(EULER), decay, (2.0, 3.5), 1.0, 0.25)
    assert len(t) == 7 and t[-1] == 3.5
    np.testing.assert_allclose(np.diff(t), 0.25)


@pytest.mark.parametrize(
    ("t_span", "dt"),
    [((0, 1), 0.3), ((0, 1), 0.0), ((0, 1), -0.1), ((1, 0), 0.1), ((0, 0), 0.1)],
)
def test_time_grid_rejects_bad_input(t_span, dt):
    with pytest.raises(ValueError):
        integrate(explicit_rk(EULER), decay, t_span, 1.0, dt)


def test_scalar_and_integer_initial_value_become_float_vectors():
    _, Y = integrate(explicit_rk(HEUN), decay, (0, 1), 1, 0.5)
    assert Y.dtype == np.float64 and Y.shape == (3, 1)
    assert Y[1, 0] == pytest.approx(0.625)  # Heun: 1 - h + h^2/2 for h = 0.5


def test_initial_value_is_not_modified():
    y0 = np.array([1.0, 0.0])

    def oscillator(t, y):
        return np.array([y[1], -y[0]])

    integrate(explicit_rk(RK4), oscillator, (0, 1), y0, 0.1)
    np.testing.assert_array_equal(y0, [1.0, 0.0])


def test_wrong_rhs_shape_raises():
    with pytest.raises(ValueError):
        integrate(explicit_rk(EULER), lambda t, y: np.ones(3), (0, 1), [1.0, 2.0], 0.5)


def test_rhs_missing_a_component_raises():
    # a pendulum right-hand side that returns only one of its two components
    with pytest.raises(ValueError):
        integrate(explicit_rk(RK4), lambda t, y: np.array([y[1]]), (0, 1), [1, 0], 0.5)
    with pytest.raises(ValueError):
        integrate(explicit_rk(EULER), lambda t, y: 1.0, (0, 1), [1.0, 2.0], 0.5)


def test_tableaus_are_hashable_and_compared_by_identity():
    assert hash(RK4) != hash(HEUN)
    assert RK4 == RK4 and RK4 != HEUN


def test_scalar_rhs_for_one_dimensional_state():
    _, Y = integrate(explicit_rk(EULER), lambda t, y: 2.0, (0, 1), 0.0, 0.25)
    np.testing.assert_allclose(Y[:, 0], [0, 0.5, 1.0, 1.5, 2.0])


# --- Butcher tableaus --------------------------------------------------------


def test_tableau_is_frozen_and_read_only():
    with pytest.raises(dataclasses.FrozenInstanceError):
        RK4.name = "other"
    with pytest.raises(ValueError):
        RK4.A[1, 0] = 2.0


def test_tableau_properties():
    assert (RK4.stages, HEUN.stages, EULER.stages) == (4, 2, 1)
    assert RK4.explicit and not IMPLICIT_EULER.explicit


@pytest.mark.parametrize(
    ("A", "b", "c"),
    [
        ([[0, 0]], [1], [0]),  # A not square
        ([[0, 0], [1, 0]], [1], [0, 1]),  # b too short
        ([[0, 0], [1, 0]], [0.5, 0.4], [0, 1]),  # sum b != 1
        ([[0, 0], [1, 0]], [0.5, 0.5], [0, 0.5]),  # c != row sums of A
        ([[0, 1], [0, 0]], [0.5, 0.5], [1, 0]),  # entries above the diagonal
    ],
)
def test_tableau_validation(A, b, c):
    with pytest.raises(ValueError):
        ButcherTableau(A, b, c, name="bad", order=1)


def test_explicit_rk_rejects_implicit_tableau():
    with pytest.raises(ValueError, match="explicit"):
        explicit_rk(IMPLICIT_EULER)


# --- explicit Runge-Kutta ----------------------------------------------------


@pytest.mark.parametrize(
    ("tableau", "order", "dts"),
    [(EULER, 1, DTS), (HEUN, 2, DTS), (RK4, 4, DTS[:4] * 2)],
)
def test_rk_empirical_order(tableau, order, dts):
    step = explicit_rk(tableau)
    err = _final_errors(lambda dt: integrate(step, decay, (0, 1), 1.0, dt), dts)
    assert empirical_order(dts, err) == pytest.approx(order, abs=0.1)
    assert tableau.order == order


def test_rk4_exact_for_cubic_right_hand_side():
    # y' = p(t) is quadrature: RK4 is Simpson, exact up to degree 3. This test
    # fails if the stage times t + c_i dt are wrong (autonomous tests cannot see it).
    def p(t, y):
        return 1 + t - 3 * t**2 + 4 * t**3

    def antiderivative(t):
        return t + t**2 / 2 - t**3 + t**4

    t, Y = integrate(explicit_rk(RK4), p, (0.5, 2.0), 0.0, 0.5)
    np.testing.assert_allclose(Y[:, 0], antiderivative(t) - antiderivative(0.5))


def test_rk4_not_exact_for_quartic():
    _, Y = integrate(explicit_rk(RK4), lambda t, y: 5 * t**4, (0, 1), 0.0, 0.5)
    assert abs(Y[-1, 0] - 1.0) > 1e-4


def test_heun_exact_for_linear_right_hand_side():
    # integral of 3 - 2t over [1, 2] = 3 - (4 - 1) = 0
    _, Y = integrate(explicit_rk(HEUN), lambda t, y: 3 - 2 * t, (1, 2), 0.0, 0.25)
    assert Y[-1, 0] == pytest.approx(0.0, abs=1e-14)


def test_vector_state_harmonic_oscillator():
    def oscillator(t, y):
        return np.array([y[1], -y[0]])

    step = explicit_rk(RK4)
    _, Y = integrate(step, oscillator, (0, 2 * np.pi), [1.0, 0.0], np.pi / 200)
    np.testing.assert_allclose(Y[-1], [1.0, 0.0], atol=1e-8)


def test_custom_tableau_is_just_data():
    # explicit midpoint method (RK2 with c = 1/2), built only from its tableau
    rk2 = ButcherTableau([[0, 0], [0.5, 0]], [0, 1], [0, 0.5], name="RK2", order=2)
    step = explicit_rk(rk2)
    err = _final_errors(lambda dt: integrate(step, decay, (0, 1), 1.0, dt))
    assert empirical_order(DTS, err) == pytest.approx(2, abs=0.1)


# --- multistep methods -------------------------------------------------------


def test_ab2_order_two():
    err = _final_errors(lambda dt: adams_bashforth2(decay, (0, 1), 1.0, dt))
    assert empirical_order(DTS, err) == pytest.approx(2, abs=0.1)


def test_ab2_order_two_with_euler_starter():
    # the starter's local error O(dt^2) is made only once, so order 2 survives
    euler = explicit_rk(EULER)
    err = _final_errors(lambda dt: adams_bashforth2(decay, (0, 1), 1.0, dt, euler))
    assert empirical_order(DTS, err) == pytest.approx(2, abs=0.15)


def test_ab2_exact_for_linear_right_hand_side():
    # AB2 integrates the line through the last two slopes: exact for f linear in t
    _, Y = adams_bashforth2(lambda t, y: 1 + 2 * t, (0, 1), 0.0, 0.25)
    assert Y[-1, 0] == pytest.approx(2.0, abs=1e-14)


def test_midpoint_rule_order_two_on_short_interval():
    err = _final_errors(lambda dt: midpoint_rule(decay, (0, 1), 1.0, dt))
    assert empirical_order(DTS, err) == pytest.approx(2, abs=0.15)


def test_midpoint_rule_unstable_for_decay():
    # y' = -3y + 2: the parasitic root -(1 + 3 dt) gives an oscillation that grows
    # like e^{3t}, for every dt. AB2 (also two-step, also order 2) stays accurate.
    def f(t, y):
        return -3 * y + 2

    t, Y = midpoint_rule(f, (0, 10), 0.0, 0.01)
    err = Y[:, 0] - 2 * (1 - np.exp(-3 * t)) / 3
    assert np.abs(err[t <= 1]).max() < 1e-4
    assert abs(err[-1]) > 0.1
    assert np.all(err[-20:-1] * err[-19:] < 0)  # sign flips every step
    _, Y_ab2 = adams_bashforth2(f, (0, 10), 0.0, 0.01)
    assert abs(Y_ab2[-1, 0] - 2 * (1 - np.exp(-30)) / 3) < 1e-6


def test_multistep_single_step_is_the_starter():
    t, Y = adams_bashforth2(decay, (0, 1), 1.0, 1.0)
    assert len(t) == 2 and Y[1, 0] == pytest.approx(0.5)  # one Heun step


# --- implicit Euler and stiffness -------------------------------------------


def test_implicit_euler_order_one():
    err = _final_errors(lambda dt: implicit_euler(-1.0, (0, 1), 1.0, dt))
    assert empirical_order(DTS, err) == pytest.approx(1, abs=0.1)


def test_implicit_euler_one_step_formula():
    _, Y = implicit_euler(-4.0, (0, 1), 1.0, 0.5)
    np.testing.assert_allclose(Y[:, 0], [1, 1 / 3, 1 / 9])


def test_implicit_euler_matrix_system():
    A = np.array([[-2.0, 1.0], [1.0, -3.0]])
    y0 = np.array([1.0, -1.0])
    dts = 1.0 / np.array([40, 80, 160, 320])
    exact = expm(A) @ y0
    err = [
        np.linalg.norm(implicit_euler(A, (0, 1), y0, dt)[1][-1] - exact) for dt in dts
    ]
    assert empirical_order(dts, err) == pytest.approx(1, abs=0.1)


def test_implicit_euler_with_source_term():
    # y' = -y + 1 has the fixed point 1: implicit Euler stays on it exactly
    _, Y = implicit_euler(-1.0, (0, 1), 1.0, 0.1, g=lambda t: 1.0)
    np.testing.assert_allclose(Y[:, 0], 1.0)


def test_implicit_euler_does_not_modify_inputs():
    A = np.array([[-2.0, 1.0], [1.0, -3.0]])
    y0 = np.array([1.0, -1.0])
    implicit_euler(A, (0, 1), y0, 0.1)
    np.testing.assert_array_equal(A, [[-2.0, 1.0], [1.0, -3.0]])
    np.testing.assert_array_equal(y0, [1.0, -1.0])


def test_implicit_euler_rejects_wrong_matrix_shape():
    with pytest.raises(ValueError):
        implicit_euler(np.eye(3), (0, 1), [1.0, 2.0], 0.1)


LAM = 1000.0


def stiff(t, y):
    return -LAM * (y - np.cos(t))


@pytest.mark.parametrize(("factor", "bounded"), [(1.8, True), (2.2, False)])
def test_explicit_euler_stability_limit(factor, bounded):
    # explicit Euler multiplies the error by 1 - lambda dt per step, |.| < 1 iff
    # dt < 2 / lambda
    dt = 1.0 / round(LAM / factor)
    _, Y = integrate(explicit_rk(EULER), stiff, (0, 1), 0.0, dt)
    assert (np.abs(Y).max() < 2) == bounded


def test_implicit_euler_bounded_for_large_steps():
    _, Y = implicit_euler(-LAM, (0, 1), 0.0, 0.01, g=lambda t: LAM * np.cos(t))
    assert np.abs(Y).max() <= 1.0
    assert abs(Y[-1, 0] - np.cos(1.0)) < 1e-2  # follows the slow solution


# --- stability functions -----------------------------------------------------


Z = np.array([0.0, -1.0, -2.5 + 1j, 0.3j, 1.0 + 2.0j])


@pytest.mark.parametrize(("tableau", "terms"), [(EULER, 2), (HEUN, 3), (RK4, 5)])
def test_explicit_stability_function_is_truncated_exponential(tableau, terms):
    # s-stage explicit RK of order p = s <= 4: R(z) = 1 + z + ... + z^s / s!
    expected = sum(Z**k / np.prod(np.arange(1, k + 1)) for k in range(terms))
    np.testing.assert_allclose(stability_function(tableau, Z), expected, atol=1e-14)


def test_implicit_euler_stability_function():
    np.testing.assert_allclose(stability_function(IMPLICIT_EULER, Z), 1 / (1 - Z))


@pytest.mark.parametrize("tableau", [EULER, HEUN, RK4, IMPLICIT_EULER])
def test_full_stability_function_agrees_with_triangular(tableau):
    np.testing.assert_allclose(
        stability_function_full(tableau.A, tableau.b, Z),
        stability_function(tableau, Z),
        atol=1e-12,
    )


def test_stability_function_keeps_shape():
    assert stability_function(RK4, np.zeros((3, 4), dtype=complex)).shape == (3, 4)


def test_stability_interval_of_euler():
    # on the negative real axis |R(x)| <= 1 exactly for x in [-2, 0]
    x = np.array([-2.1, -2.0, -1.0, 0.0, 0.1])
    inside = np.abs(stability_function(EULER, x)) <= 1 + 1e-15
    assert inside.tolist() == [False, True, True, True, False]


# --- embedded Runge-Kutta pairs and step-size control -------------------------


def _order_conditions(A, b, c, p):
    """Residuals of the RK order conditions up to order p (p <= 5 subset)."""
    res = [b.sum() - 1]
    if p >= 2:
        res.append(b @ c - 1 / 2)
    if p >= 3:
        res += [b @ c**2 - 1 / 3, b @ A @ c - 1 / 6]
    if p >= 4:
        res += [
            b @ c**3 - 1 / 4,
            b @ (c * (A @ c)) - 1 / 8,
            b @ A @ c**2 - 1 / 12,
            b @ A @ A @ c - 1 / 24,
        ]
    if p >= 5:
        res += [
            b @ c**4 - 1 / 5,
            b @ (c**2 * (A @ c)) - 1 / 10,
            b @ ((A @ c) ** 2) - 1 / 20,
            b @ (c * (A @ c**2)) - 1 / 15,
            b @ A @ c**3 - 1 / 20,
            b @ (c * (A @ A @ c)) - 1 / 30,
            b @ A @ (c * (A @ c)) - 1 / 40,
            b @ A @ A @ c**2 - 1 / 60,
            b @ A @ A @ A @ c - 1 / 120,
        ]
    return np.abs(res)


@pytest.mark.parametrize("tableau", [BOGACKI_SHAMPINE, DORMAND_PRINCE])
def test_embedded_pairs_satisfy_order_conditions(tableau):
    A, c = tableau.A, tableau.c
    assert np.all(_order_conditions(A, tableau.b, c, tableau.order) < 1e-12)
    q = tableau.embedded_order
    assert np.all(_order_conditions(A, tableau.b_hat, c, q) < 1e-12)
    # the embedded weights really are of lower order (else no error estimate)
    assert np.any(_order_conditions(A, tableau.b_hat, c, q + 1) > 1e-6)


@pytest.mark.parametrize(
    ("tableau", "order", "dts"),
    [(BOGACKI_SHAMPINE, 3, DTS), (DORMAND_PRINCE, 5, 1.0 / np.array([5, 10, 20, 40]))],
)
def test_embedded_pairs_fixed_step_order(tableau, order, dts):
    errors = _final_errors(
        lambda dt: integrate(explicit_rk(tableau), decay, (0, 1), 1, dt), dts
    )
    assert empirical_order(dts, errors) == pytest.approx(order, abs=0.25)


def test_embedded_weights_validation():
    with pytest.raises(ValueError, match="b_hat"):
        ButcherTableau([[0, 0], [1, 0]], [0.5, 0.5], [0, 1], "x", 2, b_hat=[1.0])
    with pytest.raises(ValueError, match="b_hat"):
        ButcherTableau([[0, 0], [1, 0]], [0.5, 0.5], [0, 1], "x", 2, b_hat=[1, 1])
    with pytest.raises(ValueError, match="embedded_order"):
        ButcherTableau([[0, 0], [1, 0]], [0.5, 0.5], [0, 1], "x", 2, b_hat=[1, 0])
    assert BOGACKI_SHAMPINE.b_hat.flags.writeable is False
    assert RK4.b_hat is None and RK4.embedded_order is None


def test_adaptive_rk_rejects_tableau_without_estimate():
    with pytest.raises(ValueError, match="embedded"):
        adaptive_rk(RK4, decay, (0, 1), 1.0)


@pytest.mark.parametrize("tableau", [BOGACKI_SHAMPINE, DORMAND_PRINCE])
def test_adaptive_rk_meets_tolerance_and_ends_at_t1(tableau):
    sol = adaptive_rk(tableau, decay, (0, 2), 1.0, rtol=1e-6, atol=1e-10)
    assert sol.t[0] == 0 and sol.t[-1] == 2
    assert np.all(np.diff(sol.t) > 0)
    assert sol.Y.shape == (len(sol.t), 1)
    err = np.max(np.abs(sol.Y[:, 0] - np.exp(-sol.t)))
    assert err < 1e-5
    # + 1: the default first step evaluates f(t0, y0) once
    assert sol.n_evals == tableau.stages * (sol.n_accepted + sol.n_rejected) + 1
    assert sol.n_accepted == len(sol.t) - 1


def test_adaptive_rk_error_is_proportional_to_tolerance():
    rtols = np.array([1e-4, 1e-6, 1e-8, 1e-10])
    errs = []
    for rtol in rtols:
        sol = adaptive_rk(DORMAND_PRINCE, decay, (0, 5), 1.0, rtol=rtol, atol=1e-14)
        errs.append(abs(sol.Y[-1, 0] - np.exp(-5.0)))
    # the controller is not exact, but the error must follow the tolerance
    assert empirical_order(rtols, errs) == pytest.approx(1.0, abs=0.3)
    assert all(e < 50 * r for e, r in zip(errs, rtols, strict=True))


def test_adaptive_rk_matches_scipy_rk45_on_a_system():
    from scipy.integrate import solve_ivp

    def oscillator(t, y):
        return np.array([y[1], -y[0] - 0.1 * y[1]])

    ours = adaptive_rk(
        DORMAND_PRINCE, oscillator, (0, 10), [1.0, 0.0], rtol=1e-9, atol=1e-12
    )
    ref = solve_ivp(oscillator, (0, 10), [1.0, 0.0], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(ours.Y[-1], ref.y[:, -1], atol=1e-7)


def test_adaptive_rk_small_steps_only_at_the_front():
    # y = arctan(50 (t - 5)): flat, then a sharp front at t = 5, then flat
    def front(t, y):
        return 50.0 / (1.0 + 2500.0 * (t - 5.0) ** 2)

    sol = adaptive_rk(BOGACKI_SHAMPINE, front, (0, 10), np.arctan(-250.0), rtol=1e-6)
    dt = np.diff(sol.t)
    mid = 0.5 * (sol.t[1:] + sol.t[:-1])
    near = np.abs(mid - 5) < 0.2
    assert dt[near].max() < dt[~near].max() / 20
    err = np.max(np.abs(sol.Y[:, 0] - np.arctan(50 * (sol.t - 5))))
    assert err < 1e-4


def test_adaptive_rk_rejects_bad_arguments():
    for kwargs in ({"rtol": 0}, {"atol": -1}, {"dt0": -0.1}):
        with pytest.raises(ValueError):
            adaptive_rk(DORMAND_PRINCE, decay, (0, 1), 1.0, **kwargs)
    with pytest.raises(ValueError):
        adaptive_rk(DORMAND_PRINCE, decay, (1, 0), 1.0)


def test_adaptive_rk_gives_up_after_max_steps():
    with pytest.raises(RuntimeError, match="max_steps"):
        adaptive_rk(DORMAND_PRINCE, decay, (0, 100), 1.0, rtol=1e-12, max_steps=10)


def test_adaptive_explicit_method_on_stiff_problem_is_held_at_the_stability_limit():
    # y' = -lam (y - cos t): after the transient, accuracy would allow large
    # steps, but the controller keeps dt near the stability limit
    lam = 1000.0

    def stiff(t, y):
        return -lam * (y - np.cos(t))

    sol = adaptive_rk(BOGACKI_SHAMPINE, stiff, (0, 2), 0.0, rtol=1e-4)
    dt = np.diff(sol.t)
    # BS3's real stability interval is about [-2.5, 0]
    assert np.median(dt[len(dt) // 2 :]) == pytest.approx(2.5 / lam, rel=0.5)


def test_adaptive_rk_respects_max_step_and_can_skip_a_front_without_it():
    def front(t, y):
        return 50.0 / (1.0 + 2500.0 * (t - 5.0) ** 2)

    y0 = np.arctan(-250.0)
    # one step over everything: no stage of DP5 lands near t = 5, both
    # solutions agree, and the estimate cannot see what it never sampled
    blind = adaptive_rk(DORMAND_PRINCE, front, (0, 10), y0, rtol=1e-3, dt0=10.0)
    assert blind.n_accepted == 1
    assert abs(blind.Y[-1, 0] - np.arctan(250.0)) > 1.0

    sol = adaptive_rk(DORMAND_PRINCE, front, (0, 10), y0, rtol=1e-5, max_step=0.5)
    assert np.diff(sol.t).max() <= 0.5 + 1e-12
    assert abs(sol.Y[-1, 0] - np.arctan(250.0)) < 1e-3
    with pytest.raises(ValueError):
        adaptive_rk(DORMAND_PRINCE, front, (0, 10), y0, max_step=0)


def test_adaptive_rk_does_not_leave_a_sliver_before_t_end():
    # a step that lands within rounding distance of t_end must not leave a
    # remaining step so small that it counts as step size underflow
    sol = adaptive_rk(DORMAND_PRINCE, decay, (0, 1), 1.0, rtol=1e-2, dt0=1 - 1e-15)
    assert sol.t[-1] == 1.0
    assert np.all(np.diff(sol.t) > 1e-3)


# --------------------------------------------------------------------------
# Stormer-Verlet
# --------------------------------------------------------------------------


def _pendulum_accel(q: np.ndarray) -> np.ndarray:
    return -np.sin(q)


def _pendulum_energy(Y: np.ndarray) -> np.ndarray:
    return 0.5 * Y[:, 1] ** 2 - np.cos(Y[:, 0])


def test_stormer_verlet_has_order_two() -> None:
    # harmonic oscillator q'' = -q, q(0) = 1, v(0) = 0: q = cos t
    dts = np.array([0.1, 0.05, 0.025, 0.0125])
    errors = []
    for dt in dts:
        _, Y = stormer_verlet(lambda q: -q, (0, 10), 1.0, 0.0, dt)
        errors.append(np.hypot(Y[-1, 0] - np.cos(10), Y[-1, 1] + np.sin(10)))
    assert empirical_order(dts, errors) == pytest.approx(2.0, abs=0.05)


def test_stormer_verlet_conserves_modified_energy_of_oscillator_exactly() -> None:
    dt = 0.3
    _, Y = stormer_verlet(lambda q: -q, (0, 300), 1.0, 0.0, dt)
    invariant = Y[:, 1] ** 2 + (1 - dt**2 / 4) * Y[:, 0] ** 2
    assert np.ptp(invariant) < 1e-12


def test_stormer_verlet_energy_stays_bounded_while_rk4_drifts() -> None:
    # same work: Verlet needs one force evaluation per step, RK4 four
    _, Y = stormer_verlet(_pendulum_accel, (0, 1000), 2.0, 0.0, 0.1)
    err = np.abs(_pendulum_energy(Y) - _pendulum_energy(Y[:1]))
    tenth = len(err) // 10
    assert err.max() < 0.01  # O(dt^2), no growth
    assert err[-tenth:].max() < 1.1 * err[:tenth].max()

    def f(t: float, y: np.ndarray) -> np.ndarray:
        return np.array([y[1], -np.sin(y[0])])

    _, Y4 = integrate(explicit_rk(RK4), f, (0, 1000), [2.0, 0.0], 0.4)
    err4 = np.abs(_pendulum_energy(Y4) - _pendulum_energy(Y4[:1]))
    assert err4[-1] > 5 * err4[len(err4) // 10]  # grows about linearly
    assert err4[-1] > 10 * err.max()


def test_stormer_verlet_is_time_reversible() -> None:
    _, Y = stormer_verlet(_pendulum_accel, (0, 50), 2.0, 0.0, 0.1)
    _, Y_back = stormer_verlet(_pendulum_accel, (0, 50), Y[-1, 0], -Y[-1, 1], 0.1)
    np.testing.assert_allclose(Y_back[-1], [2.0, 0.0], atol=1e-12)


def test_stormer_verlet_step_preserves_area_and_rk4_does_not() -> None:
    def jacobian_det(step) -> float:
        z, d = np.array([1.0, 0.3]), 1e-6
        cols = [(step(z + d * e) - step(z - d * e)) / (2 * d) for e in np.eye(2)]
        return float(np.linalg.det(np.column_stack(cols)))

    def verlet_step(z: np.ndarray) -> np.ndarray:
        return stormer_verlet(_pendulum_accel, (0, 0.5), z[0], z[1], 0.5)[1][-1]

    def rk4_step(z: np.ndarray) -> np.ndarray:
        def f(t: float, y: np.ndarray) -> np.ndarray:
            return np.array([y[1], -np.sin(y[0])])

        return integrate(explicit_rk(RK4), f, (0, 0.5), z, 0.5)[1][-1]

    assert jacobian_det(verlet_step) == pytest.approx(1.0, abs=1e-9)
    assert abs(jacobian_det(rk4_step) - 1.0) > 1e-6  # about 1e-5 at dt = 0.5


def test_stormer_verlet_vector_state_matches_shape_convention() -> None:
    # Kepler problem in 2D: shape (N + 1, 4) and the angular momentum
    # q x v is conserved exactly (to rounding) for any central force
    def kepler(q: np.ndarray) -> np.ndarray:
        return -q / np.linalg.norm(q) ** 3

    t, Y = stormer_verlet(kepler, (0, 20), [0.4, 0.0], [0.0, 2.0], 0.01)
    assert t.shape == (2001,) and Y.shape == (2001, 4)
    momentum = Y[:, 0] * Y[:, 3] - Y[:, 1] * Y[:, 2]
    assert np.ptp(momentum) < 1e-12


def test_stormer_verlet_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        stormer_verlet(lambda q: -q, (0, 1), [1.0, 0.0], [0.0], 0.1)
    with pytest.raises(ValueError):
        stormer_verlet(lambda q: np.zeros(3), (0, 1), [1.0, 0.0], [0.0, 1.0], 0.1)
    with pytest.raises(ValueError):
        stormer_verlet(lambda q: -q, (0, 1), 1.0, 0.0, 0.3)


# ---- nonlinear implicit Euler with Newton (jac=) ---------------------------


def _logistic(t, y):
    return y * (1 - y)


def _logistic_exact(t, y0=0.1):
    return y0 * np.exp(t) / (1 - y0 + y0 * np.exp(t))


def test_numerical_jacobian_has_half_the_digits() -> None:
    def f(t, y):
        return np.array([y[0] ** 2 * y[1], np.sin(y[0]) + t * y[1]])

    y = np.array([1.3, -0.7])
    exact = np.array([[2 * y[0] * y[1], y[0] ** 2], [np.cos(y[0]), 0.5]])
    J = ode.numerical_jacobian(f, 0.5, y)
    np.testing.assert_allclose(J, exact, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("use_jac", [True, False])
def test_implicit_euler_newton_is_first_order(use_jac: bool) -> None:
    jac = (lambda t, y: np.array([[1 - 2 * y[0]]])) if use_jac else None
    errors = []
    dts = [0.1, 0.05, 0.025, 0.0125]
    for dt in dts:
        t, Y = ode.implicit_euler_newton(_logistic, (0, 2), 0.1, dt, jac=jac)
        errors.append(abs(Y[-1, 0] - _logistic_exact(2.0)))
    assert viz.empirical_order(dts, errors) == pytest.approx(1.0, abs=0.1)


def test_implicit_euler_newton_matches_linear_implicit_euler() -> None:
    A = np.array([[-2.0, 1.0], [1.0, -3.0]])
    t1, Y1 = ode.implicit_euler(A, (0, 1), [1.0, 0.5], 0.1)
    t2, Y2 = ode.implicit_euler_newton(
        lambda t, y: A @ y, (0, 1), [1.0, 0.5], 0.1, jac=lambda t, y: A
    )
    np.testing.assert_allclose(Y2, Y1, rtol=1e-10, atol=1e-12)


def test_implicit_euler_newton_is_stable_on_a_stiff_nonlinear_problem() -> None:
    # y' = -1000 (y - cos t) - y^3: explicit Euler explodes for dt > ~2e-3
    def f(t, y):
        return -1000 * (y - np.cos(t)) - y**3

    def jac(t, y):
        return np.array([[-1000 - 3 * y[0] ** 2]])

    t, Y = ode.implicit_euler_newton(f, (0, 2), 0.0, 0.05, jac=jac)
    assert np.all(np.isfinite(Y))
    # the solution follows the slow manifold y ~ cos t (shifted slightly by y^3)
    assert np.max(np.abs(Y[5:, 0] - np.cos(t[5:]))) < 0.05
    with np.errstate(over="ignore", invalid="ignore"):
        _, Ye = ode.integrate(ode.explicit_rk(ode.EULER), f, (0, 2), 0.0, 0.05)
    assert not np.all(np.isfinite(Ye)) or np.max(np.abs(Ye)) > 1e6


def test_implicit_euler_newton_rejects_bad_jacobian_and_reports_failure() -> None:
    with pytest.raises(ValueError, match="shape"):
        ode.implicit_euler_newton(
            _logistic, (0, 1), 0.1, 0.1, jac=lambda t, y: np.eye(2)
        )
    # z = y_k + dt z^2 has no real root for large dt: Newton must fail loudly
    with pytest.raises(ValueError, match="Newton"):
        ode.implicit_euler_newton(lambda t, y: y**2, (0, 1), 1.0, 0.5)


# --- regressions from the Part 1 audit ---


@pytest.mark.parametrize(("tableau", "order"), [(EULER, 1), (HEUN, 2), (RK4, 4)])
def test_classical_tableaus_satisfy_exactly_their_order_conditions(tableau, order):
    # R(z) and quadrature only see the "bushy" conditions; an order-3 tableau
    # can share RK4's R(z), so check all rooted-tree conditions
    A, b, c = tableau.A, tableau.b, tableau.c
    assert np.all(_order_conditions(A, b, c, order) < 1e-14)
    assert np.any(_order_conditions(A, b, c, order + 1) > 1e-6)


def test_implicit_euler_evaluates_a_time_dependent_source_at_the_new_time():
    A = np.array([[-2.0, 1.0], [0.5, -3.0]])

    def g(t):
        return np.array([np.sin(3 * t), t**2])

    t, Y = implicit_euler(A, (0, 1), [1.0, -1.0], 0.1, g=g)
    h = 0.1
    y = np.array([1.0, -1.0])
    for k in range(len(t) - 1):
        y = np.linalg.solve(np.eye(2) - h * A, y + h * g(t[k + 1]))
        np.testing.assert_allclose(Y[k + 1], y, rtol=1e-13, atol=1e-14)


def _counted(fun):
    def wrapper(*args):
        wrapper.calls += 1
        return fun(*args)

    wrapper.calls = 0
    return wrapper


@pytest.mark.parametrize("dt0", [None, 0.01])
@pytest.mark.parametrize("tableau", [BOGACKI_SHAMPINE, DORMAND_PRINCE])
def test_adaptive_rk_n_evals_counts_every_call_of_f(tableau, dt0):
    f = _counted(decay)
    sol = adaptive_rk(tableau, f, (0, 2), 1.0, dt0=dt0)
    assert sol.n_evals == f.calls


def test_stormer_verlet_makes_n_plus_one_force_evaluations():
    accel = _counted(lambda q: -q)
    t, _ = stormer_verlet(accel, (0, 1), 1.0, 0.0, 0.01)
    assert accel.calls == len(t) == 101


def test_adaptive_rk_last_step_does_not_exceed_max_step():
    sol = adaptive_rk(
        DORMAND_PRINCE, lambda t, y: 0.0, (0, 1.005), 1.0, dt0=0.5, max_step=0.5
    )
    assert sol.t[-1] == 1.005
    assert np.max(np.diff(sol.t)) <= 0.5


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"rtol": np.inf}, "rtol"),
        ({"atol": np.inf}, "atol"),
        ({"rtol": np.nan}, "rtol"),
        ({"max_steps": 0}, "max_steps"),
        ({"max_steps": -3}, "max_steps"),
        ({"max_steps": 2.5}, "max_steps"),
    ],
)
def test_adaptive_rk_rejects_infinite_tolerances_and_bad_max_steps(kwargs, name):
    with pytest.raises(ValueError, match=name):
        adaptive_rk(DORMAND_PRINCE, decay, (0, 1), 1.0, **kwargs)


def test_stability_function_at_a_pole_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R = stability_function(IMPLICIT_EULER, 1.0)
    assert not np.isfinite(R)


# --- k-step Adams-Bashforth ----------------------------------------------------


def _ab_reference_weights(k):
    """Integrate the Lagrange basis on s = 0, -1, ..., -(k-1) over [0, 1] in NumPy."""
    P = np.polynomial.polynomial
    nodes = -np.arange(k)
    out = []
    for j in range(k):
        others = np.delete(nodes, j)
        num = P.polyfromroots(others) if k > 1 else np.array([1.0])
        basis = num / np.prod(nodes[j] - others)
        integral = P.polyint(basis)
        out.append(P.polyval(1.0, integral) - P.polyval(0.0, integral))
    return np.array(out)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6])
def test_adams_bashforth_weights_match_integrated_lagrange_basis(k):
    beta = ode.adams_bashforth_coefficients(k)
    assert beta == pytest.approx(_ab_reference_weights(k), abs=1e-12)
    assert beta.sum() == pytest.approx(1.0, abs=1e-12)


def test_adams_bashforth_known_weights():
    assert ode.adams_bashforth_coefficients(1) == pytest.approx([1.0])
    assert ode.adams_bashforth_coefficients(2) == pytest.approx([1.5, -0.5])
    assert ode.adams_bashforth_coefficients(3) * 12 == pytest.approx([23, -16, 5])
    assert ode.adams_bashforth_coefficients(4) * 24 == pytest.approx([55, -59, 37, -9])


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_adams_bashforth_has_order_k(k):
    dts = 1.0 / np.array([20, 40, 80, 160])
    err = _final_errors(
        lambda dt: ode.adams_bashforth(decay, (0, 1), 1.0, dt, k=k), dts
    )
    assert empirical_order(dts, err) == pytest.approx(k, abs=0.15)


def test_adams_bashforth_k2_with_heun_starter_is_adams_bashforth2():
    def f(t, y):
        return -2 * y + np.sin(3 * t)

    _, Y1 = ode.adams_bashforth(f, (0, 2), 0.5, 0.1, k=2, starter=explicit_rk(HEUN))
    _, Y2 = adams_bashforth2(f, (0, 2), 0.5, 0.1)
    assert Y1 == pytest.approx(Y2, abs=1e-14)


def test_adams_bashforth_k_is_exact_for_polynomial_slopes_of_degree_below_k():
    # y' = p(t) with deg p = k - 1 is integrated exactly (interpolation is exact)
    p = np.polynomial.Polynomial([1.0, -2.0, 0.5, 3.0])  # degree 3 -> k = 4
    _, Y = ode.adams_bashforth(lambda t, y: p(t), (0, 1), 0.0, 0.125, k=4)
    assert Y[-1, 0] == pytest.approx(p.integ()(1.0) - p.integ()(0.0), abs=1e-13)


@pytest.mark.parametrize("k", [0, -1, 2.0, True])
def test_adams_bashforth_rejects_bad_k(k):
    with pytest.raises(ValueError, match="k must be"):
        ode.adams_bashforth_coefficients(k)


def test_adams_bashforth_rejects_too_short_grid():
    with pytest.raises(ValueError, match="fewer than k"):
        ode.adams_bashforth(decay, (0, 0.2), 1.0, 0.1, k=3)


# --- predictor-corrector -------------------------------------------------------


def test_trapezoid_predictor_corrector_with_one_correction_is_heun():
    def f(t, y):
        return np.array([y[1], -np.sin(y[0]) + 0.1 * t])

    _, Yh = integrate(explicit_rk(HEUN), f, (0, 3), [1.0, 0.0], 0.05)
    _, Yp = ode.predictor_corrector(f, (0, 3), [1.0, 0.0], 0.05)
    assert Yp == pytest.approx(Yh, abs=1e-14)


@pytest.mark.parametrize(
    ("corrector", "corrections", "order"),
    [("trapezoid", 1, 2), ("trapezoid", 3, 2), ("implicit_euler", 1, 1)],
)
def test_predictor_corrector_order(corrector, corrections, order):
    err = _final_errors(
        lambda dt: ode.predictor_corrector(
            decay, (0, 1), 1.0, dt, corrector, corrections
        )
    )
    assert empirical_order(DTS, err) == pytest.approx(order, abs=0.1)


def test_pc_stability_function_closed_forms():
    z = np.array([-0.5, -1.5 + 0.5j, 0.3j])
    assert ode.pc_stability_function(z) == pytest.approx(1 + z + z**2 / 2)
    assert ode.pc_stability_function(z, "implicit_euler", 1) == pytest.approx(
        1 + z + z**2
    )
    # one step of the method on y' = lambda y multiplies y by R(lambda dt)
    for corrector, m in (("trapezoid", 2), ("implicit_euler", 3)):
        _, Y = ode.predictor_corrector(
            lambda t, y: -1.5 * y, (0, 0.5), 1.0, 0.5, corrector, m
        )
        assert Y[1, 0] == pytest.approx(
            ode.pc_stability_function(-0.75, corrector, m).real, abs=1e-14
        )


def test_pc_converges_to_the_implicit_formula_only_inside_the_contraction_disc():
    inside, outside = -0.5, -3.0
    R_tr = ode.pc_stability_function(inside, "trapezoid", 60)
    assert R_tr == pytest.approx((1 + inside / 2) / (1 - inside / 2), abs=1e-12)
    R_ie = ode.pc_stability_function(inside, "implicit_euler", 60)
    assert R_ie == pytest.approx(1 / (1 - inside), abs=1e-12)
    # outside |z| < 1 the corrections diverge: the PC method is unstable
    # where implicit Euler (R = 1/4) is perfectly stable
    assert abs(ode.pc_stability_function(outside, "implicit_euler", 5)) > 100


def test_pc_loses_the_unbounded_stability_region_on_a_stiff_problem():
    lam = 50.0

    def f(t, y):
        return -lam * (y - np.cos(t))

    dt = 0.1  # lambda dt = 5, far outside every bounded region
    _, Yp = ode.predictor_corrector(f, (0, 2), 1.0, dt, "implicit_euler", 3)
    _, Yi = implicit_euler(-lam, (0, 2), 1.0, dt, g=lambda t: lam * np.cos(t))
    assert np.abs(Yi[:, 0] - np.cos(np.linspace(0, 2, 21))).max() < 0.05
    assert np.abs(Yp[:, 0]).max() > 1e6


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [({"corrector": "midpoint"}, "corrector"), ({"corrections": 0}, "corrections")],
)
def test_predictor_corrector_rejects_bad_arguments(kwargs, name):
    with pytest.raises(ValueError, match=name):
        ode.predictor_corrector(decay, (0, 1), 1.0, 0.1, **kwargs)
    with pytest.raises(ValueError, match=name):
        ode.pc_stability_function(-1.0, **kwargs)


# --- local and global error, condition -----------------------------------------


@pytest.mark.parametrize(("tableau", "p"), [(EULER, 1), (HEUN, 2), (RK4, 4)])
def test_local_error_has_order_p_plus_one(tableau, p):
    def flow(t, y, h):
        return y * np.exp(-h)

    dts = 1.0 / np.array([10, 20, 40, 80])
    loc = [
        ode.local_errors(explicit_rk(tableau), decay, (0, 1), 1.0, dt, flow)[0]
        for dt in dts
    ]
    assert empirical_order(dts, loc) == pytest.approx(p + 1, abs=0.1)


def test_local_error_of_euler_on_decay_is_the_taylor_remainder():
    # one step from y_k: exact y_k e^{-h}, Euler y_k (1 - h)
    t, Y = integrate(explicit_rk(EULER), decay, (0, 1), 1.0, 0.25)
    loc = ode.local_errors(explicit_rk(EULER), decay, (0, 1), 1.0, 0.25)
    assert loc == pytest.approx(np.abs(Y[:-1, 0] * (np.exp(-0.25) - 0.75)), rel=1e-9)


def test_local_errors_with_and_without_flow_agree_on_a_nonlinear_problem():
    def f(t, y):
        return -(y**2)

    def flow(t, y, h):
        return y / (1 + h * y)

    a = ode.local_errors(explicit_rk(HEUN), f, (0, 2), 1.0, 0.1, flow)
    b = ode.local_errors(explicit_rk(HEUN), f, (0, 2), 1.0, 0.1)
    assert b == pytest.approx(a, rel=1e-6)


def test_global_error_is_not_the_sum_of_local_errors_but_has_one_order_less():
    def flow(t, y, h):
        return y * np.exp(-h)

    dts = 1.0 / np.array([10, 20, 40, 80])
    glob = []
    for dt in dts:
        t, Y = integrate(explicit_rk(HEUN), decay, (0, 1), 1.0, dt)
        glob.append(ode.global_error(t, Y, lambda s: np.exp(-s)))
        loc = ode.local_errors(explicit_rk(HEUN), decay, (0, 1), 1.0, dt, flow)
        # on a decaying problem old local errors are damped: e <= sum of l_k
        assert glob[-1] <= loc.sum() * (1 + 1e-12)
    assert empirical_order(dts, glob) == pytest.approx(2, abs=0.1)


def test_global_error_max_and_end():
    t = np.linspace(0, 1, 5)
    Y = np.exp(-t)[:, None] + np.array([0, 0.3, -0.1, 0, 0.05])[:, None]
    assert ode.global_error(t, Y, lambda s: np.exp(-s)) == pytest.approx(0.3)
    assert ode.global_error(t, Y, lambda s: np.exp(-s), "end") == pytest.approx(0.05)
    assert ode.global_error(t, Y[:, 0], lambda s: np.exp(-s)) == pytest.approx(0.3)
    with pytest.raises(ValueError, match="kind"):
        ode.global_error(t, Y, np.exp, "mean")
    with pytest.raises(ValueError, match="rows"):
        ode.global_error(t[:-1], Y, np.exp)


def test_midpoint_rule_converges_on_a_fixed_interval_with_a_huge_constant():
    # fixed dt, k -> infinity: the iterates blow up ...
    def f(t, y):
        return -2 * y

    _, Y = midpoint_rule(f, (0, 40), 1.0, 0.1)
    assert abs(Y[-1, 0]) > 1e10
    # ... but on [0, T] the max error still falls like dt^2
    dts = np.array([1e-2, 5e-3, 2.5e-3, 1.25e-3])
    errs = [
        ode.global_error(*midpoint_rule(f, (0, 3), 1.0, dt), lambda s: np.exp(-2 * s))
        for dt in dts
    ]
    assert empirical_order(dts, errs) == pytest.approx(2, abs=0.1)


@pytest.mark.parametrize("a", [-2.0, -0.5, 0.5, 1.5])
def test_perturbation_growth_of_linear_problem_is_exponential(a):
    t, d = ode.perturbation_growth(
        explicit_rk(RK4), lambda t, y: a * y, (0, 2), 1.0, 0.01, eps=1e-4
    )
    assert d / 1e-4 == pytest.approx(np.exp(a * t), rel=1e-6)


def test_perturbation_growth_follows_a_time_dependent_rate():
    # y' = (1 - t) y: perturbations grow until t = 1, then shrink
    t, d = ode.perturbation_growth(
        explicit_rk(RK4), lambda t, y: (1 - t) * y, (0, 3), 2.0, 0.01, eps=1e-3
    )
    assert d / 1e-3 == pytest.approx(np.exp(t - t**2 / 2), rel=1e-6)
    assert np.argmax(d) == 100


def test_perturbation_growth_vector_direction_and_validation():
    def f(t, y):
        return np.array([y[0], -y[1]])  # one growing and one decaying component

    t, d = ode.perturbation_growth(
        explicit_rk(RK4), f, (0, 3), [0.0, 1.0], 0.01, 1e-6, direction=[1.0, 1.0]
    )
    assert d / 1e-6 == pytest.approx(np.exp(t), rel=1e-6)
    with pytest.raises(ValueError, match="eps"):
        ode.perturbation_growth(explicit_rk(RK4), f, (0, 1), [1.0, 0.0], 0.1, eps=0)
    with pytest.raises(ValueError, match="eps"):
        ode.perturbation_growth(explicit_rk(RK4), f, (0, 1), [1.0, 0.0], 0.1, eps="x")
    with pytest.raises(ValueError, match="direction"):
        ode.perturbation_growth(
            explicit_rk(RK4), f, (0, 1), [1.0, 0.0], 0.1, direction=[1.0]
        )


def test_local_errors_rejects_bad_arguments():
    with pytest.raises(ValueError, match="substeps"):
        ode.local_errors(explicit_rk(EULER), decay, (0, 1), 1.0, 0.1, substeps=0)
    with pytest.raises(ValueError, match="flow"):
        ode.local_errors(
            explicit_rk(EULER), decay, (0, 1), 1.0, 0.1, lambda t, y, h: np.ones(3)
        )


# --- adaptive_rk: the last step when max_step divides the interval ------------


def _oscillator(t, y):
    return np.array([y[1], -y[0]])


@pytest.mark.parametrize("tableau", [BOGACKI_SHAMPINE, DORMAND_PRINCE])
@pytest.mark.parametrize(
    ("t_end", "max_step"), [(1.0, 0.1), (3.0, 0.3), (10.0, 0.1), (100.0, 0.1)]
)
def test_adaptive_rk_with_max_step_dividing_the_interval_leaves_no_sliver(
    tableau, t_end, max_step
):
    # with dt pinned at max_step the steps add up to a few ulps short of
    # t_end; that remainder must not become a step of size 1e-16 (an
    # underflow error) or 1e-12 (a wasted, meaningless step)
    sol = adaptive_rk(
        tableau,
        _oscillator,
        (0, t_end),
        [1.0, 0.0],
        rtol=1e-3,
        dt0=max_step,
        max_step=max_step,
    )
    steps = np.diff(sol.t)
    assert sol.t[-1] == t_end
    assert steps.min() > 0.25 * max_step
    assert steps.max() <= max_step * (1 + 1e-12)
    np.testing.assert_allclose(sol.Y[-1], [np.cos(t_end), -np.sin(t_end)], atol=1e-2)


def test_adaptive_rk_takes_equal_steps_when_max_step_divides_a_short_interval():
    sol = adaptive_rk(
        DORMAND_PRINCE, _oscillator, (0, 1), [1.0, 0.0], dt0=0.1, max_step=0.1
    )
    assert sol.n_accepted == 10
    np.testing.assert_allclose(np.diff(sol.t), 0.1, rtol=1e-12)


# --- slopes are copies: an f that reuses one output buffer ----------------------


def _buffered(fun):
    """fun(t, y) written into one preallocated array, which is returned."""
    out = {}

    def f(t, y):
        value = np.asarray(fun(t, y), dtype=float)
        buf = out.setdefault("buf", np.empty_like(value))
        buf[...] = value
        return buf

    return f


def test_adams_bashforth2_keeps_order_two_with_a_buffer_reusing_rhs():
    # AB2 keeps f_{k-1} for the next step; if it were a view of f's buffer
    # it would turn into f_k and AB2 into an order-1 method
    f = _buffered(decay)
    errors = _final_errors(lambda dt: adams_bashforth2(f, (0, 1), 1.0, dt))
    assert empirical_order(DTS, errors) == pytest.approx(2, abs=0.1)


def test_trapezoid_predictor_corrector_keeps_order_two_with_a_buffer_reusing_rhs():
    f = _buffered(decay)
    errors = _final_errors(lambda dt: ode.predictor_corrector(f, (0, 1), 1.0, dt))
    assert empirical_order(DTS, errors) == pytest.approx(2, abs=0.1)


def test_numerical_jacobian_with_a_buffer_reusing_rhs():
    def fun(t, y):
        return np.array([-y[0], np.sin(y[0]) + y[1] ** 2])

    y = np.array([0.3, -0.7])
    exact = np.array([[-1.0, 0.0], [np.cos(0.3), -1.4]])
    J = ode.numerical_jacobian(_buffered(fun), 0.0, y)
    np.testing.assert_allclose(J, exact, atol=1e-6)


def test_stormer_verlet_with_a_buffer_reusing_force():
    accel = _buffered(lambda t, q: -q)
    t, Y = stormer_verlet(lambda q: accel(0.0, q), (0, 1), 1.0, 0.0, 0.01)
    _, Y_ref = stormer_verlet(lambda q: -q, (0, 1), 1.0, 0.0, 0.01)
    np.testing.assert_array_equal(Y, Y_ref)


# --- complex input is refused, not truncated to its real part -----------------

_EULER_STEP = explicit_rk(EULER)


@pytest.mark.parametrize(
    ("call", "name"),
    [
        (lambda: integrate(_EULER_STEP, lambda t, y: 1j * y, (0, 1), 1.0, 0.5), "f"),
        (lambda: integrate(_EULER_STEP, decay, (0, 1), 1 + 1j, 0.5), "y0"),
        (lambda: integrate(_EULER_STEP, decay, (0, 1), [1.0, 1j], 0.5), "y0"),
        (lambda: adaptive_rk(DORMAND_PRINCE, lambda t, y: 1j * y, (0, 1), 1.0), "f"),
        (lambda: adams_bashforth2(lambda t, y: 1j * y, (0, 1), 1.0, 0.5), "f"),
        (lambda: implicit_euler([[1j]], (0, 1), 1.0, 0.5), "A"),
        (lambda: implicit_euler(-1.0, (0, 1), 1.0, 0.5, g=lambda t: 1j), "g"),
        (
            lambda: ode.implicit_euler_newton(
                decay, (0, 1), 1.0, 0.5, jac=lambda t, y: [[-1 + 0j]]
            ),
            "jac",
        ),
        (lambda: ode.numerical_jacobian(lambda t, y: 1j * y, 0.0, [1.0]), "f"),
        (lambda: stormer_verlet(lambda q: 1j * q, (0, 1), 1.0, 0.0, 0.5), "accel"),
        (lambda: stormer_verlet(lambda q: -q, (0, 1), 1.0, 1j, 0.5), "v0"),
        (
            lambda: ode.local_errors(
                _EULER_STEP, decay, (0, 1), 1.0, 0.5, flow=lambda t, y, h: 1j * y
            ),
            "flow",
        ),
        (lambda: ode.global_error([0, 1], [1, 1j], np.exp), "Y"),
        (lambda: ode.global_error([0, 1], [1, 1], lambda s: np.exp(1j * s)), "exact"),
        (
            lambda: ode.perturbation_growth(
                _EULER_STEP, decay, (0, 1), [1.0, 1.0], 0.5, direction=[1j, 0]
            ),
            "direction",
        ),
        (lambda: stability_function_full([[1j]], [1.0], 0.5), "A"),
        (lambda: ButcherTableau([[0j]], [1.0], [0.0], name="c", order=1), "A"),
    ],
)
def test_complex_input_raises_and_names_the_remedy(call, name):
    # a float64 cast would keep Re only (with a mere ComplexWarning): y' = i y
    # with explicit Euler would come out as the constant 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=rf"^{name}.*complex.*real system"):
            call()


def test_complex_test_equation_as_a_real_system():
    # the remedy: y' = (a + i b) y for y = u + i v is u' = a u - b v,
    # v' = b u + a v; compare with exp((a + i b) t)
    a, b = -0.5, 3.0

    def f(t, y):
        return np.array([a * y[0] - b * y[1], b * y[0] + a * y[1]])

    t, Y = integrate(explicit_rk(RK4), f, (0, 2), [1.0, 0.0], 0.01)
    exact = np.exp((a + 1j * b) * t)
    np.testing.assert_allclose(Y[:, 0] + 1j * Y[:, 1], exact, atol=1e-8)


# --- adaptive_rk with atol = 0 (pure relative error control) ------------------


def test_adaptive_rk_with_atol_zero_and_a_zero_component():
    # a component that is exactly 0 has scale 0 in the error norm; its error
    # is exactly 0 as well and must count as met, not as 0/0 = nan
    sol = adaptive_rk(DORMAND_PRINCE, decay, (0, 1), [1.0, 0.0], rtol=1e-6, atol=0.0)
    assert sol.t[-1] == 1.0
    assert sol.Y[-1, 1] == 0.0
    assert abs(sol.Y[-1, 0] / np.exp(-1.0) - 1) < 1e-5


def test_adaptive_rk_with_atol_zero_from_a_zero_initial_value():
    # y' = 1, y(0) = 0: the default first step sees y0 = 0 with scale 0
    sol = adaptive_rk(DORMAND_PRINCE, lambda t, y: 1.0, (0, 1), 0.0, atol=0.0)
    assert sol.t[-1] == 1.0
    np.testing.assert_allclose(sol.Y[:, 0], sol.t, rtol=1e-14, atol=0)


# --- global_error: shapes are checked -----------------------------------------


def test_global_error_rejects_a_three_dimensional_history():
    t = np.linspace(0, 1, 11)
    Y = np.exp(t)[:, None, None]
    with pytest.raises(ValueError, match="Y must have shape"):
        ode.global_error(t, Y, np.exp)


def test_global_error_rejects_an_exact_solution_of_the_wrong_shape():
    t = np.linspace(0, 1, 11)
    Y = np.exp(t)[:, None]
    # an exact solution with more components than Y must not be broadcast
    with pytest.raises(ValueError, match="exact"):
        ode.global_error(t, Y, lambda s: np.array([np.exp(s), 5.0]))
    # nor a scalar exact solution for a vector history
    with pytest.raises(ValueError, match="exact"):
        ode.global_error(t, np.hstack([Y, Y]), np.exp)
    assert ode.global_error(t, Y, lambda s: [np.exp(s)]) == 0.0


# --- fully implicit tableaus: the upper triangle of A counts -------------------

SQRT3 = np.sqrt(3.0)
GAUSS2_A = np.array([[1 / 4, 1 / 4 - SQRT3 / 6], [1 / 4 + SQRT3 / 6, 1 / 4]])
GAUSS2_B = np.array([0.5, 0.5])
RADAU2_A = np.array([[5 / 12, -1 / 12], [3 / 4, 1 / 4]])
RADAU2_B = np.array([3 / 4, 1 / 4])


def test_stability_function_of_two_stage_gauss_is_the_pade_approximant():
    z = np.array([-1.0, -10.0, 0.5, -2.0 + 3.0j, 4.0j])
    pade = (1 + z / 2 + z**2 / 12) / (1 - z / 2 + z**2 / 12)
    np.testing.assert_allclose(stability_function_full(GAUSS2_A, GAUSS2_B, z), pade)
    # A-stable with no damping: |R| = 1 on the whole imaginary axis, R(-inf) = 1
    y = np.linspace(-50, 50, 101)
    R = stability_function_full(GAUSS2_A, GAUSS2_B, 1j * y)
    np.testing.assert_allclose(np.abs(R), 1.0, rtol=1e-12)
    R_inf = stability_function_full(GAUSS2_A, GAUSS2_B, -1e8)
    assert abs(R_inf - 1) < 1e-6


def test_stability_function_of_two_stage_radau_iia_is_l_stable():
    z = np.array([-1.0, -10.0, 0.5, -2.0 + 3.0j, 4.0j])
    exact = (1 + z / 3) / (1 - 2 * z / 3 + z**2 / 6)
    np.testing.assert_allclose(stability_function_full(RADAU2_A, RADAU2_B, z), exact)
    assert abs(stability_function_full(RADAU2_A, RADAU2_B, -1e8)) < 1e-6


def test_adaptive_rk_controls_the_local_not_the_global_error():
    # every accepted step meets rtol, but the local errors add up: on the
    # oscillator over [0, 10] the global error ends above the tolerance
    rtol = 1e-3
    sol = adaptive_rk(
        DORMAND_PRINCE, _oscillator, (0, 10), [1.0, 0.0], rtol=rtol, atol=rtol * 1e-3
    )
    exact = np.stack([np.cos(sol.t), -np.sin(sol.t)], axis=1)
    assert np.max(np.abs(sol.Y - exact)) > rtol
