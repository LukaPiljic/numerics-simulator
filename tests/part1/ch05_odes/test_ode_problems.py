"""Tests for numprog.part1.ch05_odes.ode_problems."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import ellipj, ellipk, ellipkm1

from numprog.part1.ch05_odes import ode
from numprog.part1.ch05_odes.ode_problems import (
    ODEProblem,
    jacobi_sn_cn,
    kepler,
    kepler_anomaly,
    pendulum,
    robertson,
    van_der_pol,
)
from numprog.viz import empirical_order

ALL = [robertson(), van_der_pol(50.0), kepler(0.6), pendulum(2.5)]


# --------------------------------------------------------------------------
# container, Jacobians, validation
# --------------------------------------------------------------------------


@pytest.mark.parametrize("problem", ALL, ids=lambda p: p.name)
def test_unpacks_as_five_tuple(problem):
    f, jac, y0, t_span, reference = problem
    assert isinstance(problem, ODEProblem)
    assert f is problem.f and jac is problem.jac and reference is problem.reference
    assert t_span[0] < t_span[1]
    assert np.asarray(f(t_span[0], y0)).shape == (problem.dim,)


@pytest.mark.parametrize("problem", ALL, ids=lambda p: p.name)
def test_y0_is_a_copy(problem):
    y0 = problem.y0
    y0[:] = 123.0
    assert not np.any(problem.y0 == 123.0)


STATES = {
    "Robertson": np.array([0.7, 2e-5, 0.3]),
    "van der Pol": np.array([1.7, -0.9]),
    "Kepler": np.array([0.4, -0.8, 0.9, 0.3]),
    "pendulum": np.array([1.3, -0.4]),
}


@pytest.mark.parametrize("problem", ALL, ids=lambda p: p.name)
def test_jacobian_matches_central_differences(problem):
    y = STATES[problem.name.split(" (")[0]]
    J = problem.jac(0.0, y)
    d = y.size
    J_fd = np.empty((d, d))
    for j in range(d):
        h = 1e-6 * max(1.0, abs(y[j])) if y[j] > 1e-3 else 1e-9
        e = np.zeros(d)
        e[j] = h
        J_fd[:, j] = (problem.f(0.0, y + e) - problem.f(0.0, y - e)) / (2 * h)
    scale = np.abs(J).max()
    np.testing.assert_allclose(J, J_fd, atol=1e-6 * scale)


@pytest.mark.parametrize(
    ("make", "kwargs"),
    [
        (robertson, {"t_end": 0.0}),
        (van_der_pol, {"mu": -1.0}),
        (van_der_pol, {"t_end": np.inf}),
        (kepler, {"e": 1.0}),
        (kepler, {"e": -0.1}),
        (kepler, {"periods": 0.0}),
        (pendulum, {"theta0": np.pi}),
        (pendulum, {"theta0": 0.0}),
        (pendulum, {"periods": -1.0}),
    ],
)
def test_invalid_parameters_raise(make, kwargs):
    with pytest.raises(ValueError):
        make(**kwargs)


def test_closed_form_helpers_validate():
    with pytest.raises(ValueError, match="e must"):
        kepler_anomaly(1.0, 1.0)
    with pytest.raises(ValueError, match="m must"):
        jacobi_sn_cn(1.0, 1.0)
    with pytest.raises(ValueError, match="last dimension"):
        kepler().invariants["energy"](np.zeros((3, 2)))


# --------------------------------------------------------------------------
# closed forms against SciPy
# --------------------------------------------------------------------------


@pytest.mark.parametrize("e", [0.0, 0.3, 0.9, 0.99])
def test_kepler_anomaly_solves_keplers_equation(e):
    M = np.linspace(-20.0, 20.0, 401)
    E = kepler_anomaly(M, e)
    np.testing.assert_allclose(E - e * np.sin(E), M, atol=1e-13)
    assert np.all(np.diff(E) > 0)  # E(M) is increasing


@pytest.mark.parametrize("m", [0.0, 0.2, 0.7, 0.99])
def test_jacobi_sn_cn_match_scipy(m):
    u = np.linspace(-7.0, 7.0, 141)
    sn, cn, K = jacobi_sn_cn(u, m)
    sn_ref, cn_ref, _, _ = ellipj(u, m)
    np.testing.assert_allclose(sn, sn_ref, atol=1e-13)
    np.testing.assert_allclose(cn, cn_ref, atol=1e-13)
    assert K == pytest.approx(ellipk(m), rel=1e-14)


@pytest.mark.parametrize("e", [0.0, 0.5, 0.8])
def test_kepler_reference_solves_the_ode(e):
    problem = kepler(e, periods=1.5)
    t = np.linspace(*problem.t_span, 31)
    sol = solve_ivp(
        problem.f,
        problem.t_span,
        problem.y0,
        method="DOP853",
        t_eval=t,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(problem.reference(t), sol.y.T, atol=1e-8)
    # closed orbit with period 2 pi, invariants -1/2 and sqrt(1 - e^2)
    np.testing.assert_allclose(problem.reference(2 * np.pi), problem.y0, atol=1e-13)
    Y = problem.reference(t)
    np.testing.assert_allclose(problem.invariants["energy"](Y), -0.5, atol=1e-13)
    np.testing.assert_allclose(
        problem.invariants["angular_momentum"](Y), np.sqrt(1 - e * e), atol=1e-13
    )


@pytest.mark.parametrize("theta0", [0.3, 2.0, 3.0])
def test_pendulum_reference_solves_the_ode(theta0):
    problem = pendulum(theta0, periods=1.25)
    t = np.linspace(*problem.t_span, 31)
    sol = solve_ivp(
        problem.f,
        problem.t_span,
        problem.y0,
        method="DOP853",
        t_eval=t,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(problem.reference(t), sol.y.T, atol=1e-8)
    # period 4 K(m), m = sin^2(theta0 / 2): 2 pi for small swings, longer for large
    period = problem.t_span[1] / 1.25
    assert period == pytest.approx(4 * ellipk(np.sin(theta0 / 2) ** 2), rel=1e-13)
    np.testing.assert_allclose(problem.reference(period), problem.y0, atol=1e-12)
    H = problem.invariants["energy"](problem.reference(t))
    np.testing.assert_allclose(H, -np.cos(theta0), atol=1e-13)


# --------------------------------------------------------------------------
# Robertson: stiff, explicit steps limited by stability
# --------------------------------------------------------------------------


def test_robertson_explicit_steps_grow_with_the_interval():
    # after the initial layer the solution is almost constant, yet an explicit
    # method needs steps below its stability limit (an eigenvalue near -2400,
    # dt ~ 1e-3): steps ~ t_end, against 400 implicit steps of 0.1 up to t = 40
    problem = robertson()
    t_ends = np.array([0.5, 1.0, 2.0])
    steps = [
        ode.adaptive_rk(
            ode.BOGACKI_SHAMPINE, problem.f, (0.0, T), problem.y0, rtol=1e-3, atol=1e-8
        ).n_accepted
        for T in t_ends
    ]
    assert steps[0] > 300
    assert 0.8 < empirical_order(t_ends, steps) < 1.2


# --------------------------------------------------------------------------
# van der Pol: explicit step count grows like mu
# --------------------------------------------------------------------------


def test_van_der_pol_explicit_steps_grow_like_mu_implicit_do_not():
    mus = np.array([300.0, 1000.0, 3000.0, 10000.0])
    explicit = []
    for mu in mus:
        problem = van_der_pol(mu, t_end=0.5)  # the slow (stiff) part of a cycle
        sol = ode.adaptive_rk(
            ode.DORMAND_PRINCE,
            problem.f,
            problem.t_span,
            problem.y0,
            rtol=1e-6,
            atol=1e-6,
        )
        explicit.append(sol.n_accepted + sol.n_rejected)
    assert 0.85 < empirical_order(mus, explicit) < 1.15
    assert explicit[-1] > 300 * 10  # an implicit method needs about 10 steps


def test_van_der_pol_default_covers_a_relaxation_cycle():
    problem = van_der_pol(1e3)
    sol = solve_ivp(
        problem.f,
        problem.t_span,
        problem.y0,
        method="Radau",
        rtol=1e-8,
        atol=1e-10,
        jac=problem.jac,
    )
    x = sol.y[0]
    # starts at 2, jumps to about -2 and back: period near 3 - 2 ln 2
    assert x.min() < -1.9 and x[-1] > 1.0
    crossings = sol.t[1:][np.diff(np.sign(x)) != 0]
    assert len(crossings) == 2
    half_period = (3 - 2 * np.log(2)) / 2
    assert crossings[1] - crossings[0] == pytest.approx(half_period, rel=0.2)


# --------------------------------------------------------------------------
# Kepler and pendulum: symplectic vs Runge-Kutta
# --------------------------------------------------------------------------


def _verlet(problem, periods, steps_per_period):
    d = problem.dim // 2
    T = problem.t_span[1] * periods
    y0 = problem.y0
    return ode.stormer_verlet(
        problem.accel, (0.0, T), y0[:d], y0[d:], T / (periods * steps_per_period)
    )


def test_kepler_verlet_energy_bounded_angular_momentum_to_round_off():
    problem = kepler(0.5)
    H, L = problem.invariants["energy"], problem.invariants["angular_momentum"]
    t, Y = _verlet(problem, periods=80, steps_per_period=200)
    dH = np.abs(H(Y) - H(problem.y0))
    k = len(t) // 8  # the first 10 of 80 orbits
    # bounded: the error after 80 orbits is no larger than after 10
    assert dH.max() < 1.2 * dH[: k + 1].max()
    assert dH.max() < 1e-2
    # central force: the kicks are parallel to q, so L changes only by rounding
    assert np.abs(L(Y) - L(problem.y0)).max() < 1e-12


def test_kepler_rk4_energy_drifts_linearly():
    problem = kepler(0.5)
    H, L = problem.invariants["energy"], problem.invariants["angular_momentum"]
    periods = np.array([10, 20, 40, 80])
    dt = 2 * np.pi / 150
    t, Y = ode.integrate(
        ode.explicit_rk(ode.RK4), problem.f, (0.0, 2 * np.pi * 80), problem.y0, dt
    )
    idx = periods * 150
    dH = np.abs(H(Y[idx]) - H(problem.y0))
    assert 0.9 < empirical_order(periods, dH) < 1.1
    # RK4 also loses angular momentum, far above round-off
    assert np.abs(L(Y[-1]) - L(problem.y0)) > 1e-8
    # same work (4 force evaluations per RK4 step): Verlet with dt / 4 wins
    tv, Yv = _verlet(problem, periods=80, steps_per_period=600)
    assert np.abs(H(Yv) - H(problem.y0)).max() < dH[-1]


def test_pendulum_verlet_energy_error_is_second_order_and_bounded():
    problem = pendulum(2.5)
    H = problem.invariants["energy"]
    steps = np.array([50, 100, 200, 400])
    err = []
    for n in steps:
        _, Y = _verlet(problem, periods=20, steps_per_period=n)
        err.append(np.abs(H(Y) - H(problem.y0)).max())
    assert 1.9 < empirical_order(1.0 / steps, err) < 2.1
    # and the orbit itself: after 20 swings Verlet is close to the exact state
    _, Y = _verlet(problem, periods=20, steps_per_period=400)
    exact = problem.reference(20 * problem.t_span[1])
    assert np.abs(Y[-1] - exact).max() < 0.05


# --- regressions from the Part 1 audit ---


def test_kepler_anomaly_converges_where_newton_stagnates_at_rounding_level():
    # the iterates of this entry alternate at |dE| ~ 1.5e-15 with residual 3e-17
    M, e = 0.0017673649733933594, 0.99
    E = kepler_anomaly(M, e)
    assert abs(E - e * np.sin(E) - M) < 1e-15
    M = np.random.default_rng(0).uniform(0.0, 2.0 * np.pi, 100_000)
    E = kepler_anomaly(M, e)
    np.testing.assert_allclose(E - e * np.sin(E), M, rtol=0, atol=1e-14)


@pytest.mark.parametrize(("e", "n"), [(0.99, 10001), (0.999, 100001)])
def test_kepler_reference_at_high_eccentricity_on_a_fine_grid(e, n):
    problem = kepler(e, periods=3 if e == 0.99 else 1)
    Y = problem.reference(np.linspace(*problem.t_span, n))
    assert Y.shape == (n, 4) and np.all(np.isfinite(Y))
    # H = |p|^2 / 2 - 1 / r cancels terms of size 1 / (1 - e) at the pericentre,
    # and 1 - e cos E loses digits: rounding in H grows like eps / (1 - e)^2
    H = problem.invariants["energy"](Y)
    np.testing.assert_allclose(H, -0.5, rtol=1e-15 / (1 - e) ** 2)
    np.testing.assert_allclose(
        problem.invariants["angular_momentum"](Y), np.sqrt(1 - e * e), rtol=1e-12
    )


@pytest.mark.parametrize("gap", [1e-3, 1e-6, 1e-7, 1e-8])
def test_pendulum_period_stays_accurate_near_the_top(gap):
    # K(m) with m = sin^2(theta0 / 2) near 1 from the complement 1 - m = cos^2
    theta0 = np.pi - gap
    problem = pendulum(theta0)
    K = ellipkm1(np.cos(theta0 / 2) ** 2)
    assert problem.t_span[1] == pytest.approx(4 * K, rel=1e-13)
    # theta(0) = theta0 and omega(0) = 0 still hold up to the k -> 1 rounding
    np.testing.assert_allclose(problem.reference(0.0), problem.y0, atol=1e-6)


def test_pendulum_rejects_theta0_outside_the_open_interval():
    for theta0 in (0.0, np.pi, 4.0, np.nan):
        with pytest.raises(ValueError, match="theta0"):
            pendulum(theta0)


def test_jacobi_sn_cn_complement_validation():
    with pytest.raises(ValueError, match="m1"):
        jacobi_sn_cn(0.0, 0.5, m1=0.0)
    with pytest.raises(ValueError, match="m1"):
        jacobi_sn_cn(0.0, 0.5, m1=0.7)
    _, _, K = jacobi_sn_cn(0.0, 0.5, m1=0.5)
    assert K == pytest.approx(ellipk(0.5), rel=1e-14)


# --------------------------------------------------------------------------
# Robertson's mass and Kepler at extreme eccentricity
# --------------------------------------------------------------------------


def test_robertson_right_hand_side_conserves_mass():
    # the rows of f add up to 0: (y1 + y2 + y3)' = 0 up to rounding
    f = robertson().f
    rng = np.random.default_rng(0)
    states = np.vstack(
        [[1.0, 0.0, 0.0], [0.9, 3.6e-5, 0.1], rng.uniform(0, 1, (20, 3)) * [1, 1e-4, 1]]
    )
    for y in states:
        value = f(0.0, y)
        assert abs(value.sum()) <= 8 * np.finfo(float).eps * np.abs(value).sum()


def test_robertson_mass_is_kept_along_an_implicit_run():
    # implicit Euler keeps every linear invariant: with the exact Jacobian
    # (rows add up to 0 too) each Newton iterate keeps 1^T z to rounding
    problem = robertson()
    t, Y = ode.implicit_euler_newton(
        problem.f, (0.0, 40.0), problem.y0, 0.1, jac=problem.jac
    )
    mass = problem.invariants["mass"](Y)
    assert np.max(np.abs(mass - 1.0)) < 1e-12
    assert Y[-1, 0] == pytest.approx(0.7158, abs=0.01)


def test_kepler_reference_and_momentum_at_eccentricity_near_one():
    # sqrt(1 - e^2) via 1 - e*e loses the digits of e that e*e cannot hold;
    # the reference at t = 0 must still be y0, and L = sqrt(1 - e^2)
    from decimal import Decimal, getcontext

    getcontext().prec = 50
    e = 1.0 - 1e-9
    E = Decimal(e)
    s = float((1 - E * E).sqrt())
    p2 = float(((1 + E) / (1 - E)).sqrt())
    problem = kepler(e)
    np.testing.assert_allclose(problem.y0, [1.0 - e, 0.0, 0.0, p2], rtol=1e-15)
    np.testing.assert_allclose(problem.reference(0.0), problem.y0, rtol=1e-14)
    L = problem.invariants["angular_momentum"](problem.reference(np.linspace(0, 6, 7)))
    np.testing.assert_allclose(L, s, rtol=1e-12)
