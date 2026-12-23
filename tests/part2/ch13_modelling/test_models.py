"""Tests for numprog.part2.ch13_modelling.models (chapter 13)."""

import re

import numpy as np
import pytest

from numprog.exercises import pde
from numprog.part1.ch05_odes import ode
from numprog.part2.ch13_modelling import models as md


def test_logistic_converges_to_capacity() -> None:
    f = md.logistic(0.8, 5.0)
    t, Y = ode.integrate(ode.explicit_rk(ode.RK4), f, (0, 20), [0.1], 0.05)
    np.testing.assert_allclose(Y[:, 0], md.logistic_exact(t, 0.1, 0.8, 5.0), atol=1e-6)
    assert Y[-1, 0] == pytest.approx(5.0, rel=1e-5)


def test_logistic_exact_without_population() -> None:
    np.testing.assert_array_equal(md.logistic_exact([0, 1, 2], 0.0, 1.0, 2.0), 0.0)


def test_lotka_volterra_invariant_with_symplectic_steps() -> None:
    a, b, c, d = 1.0, 0.5, 0.5, 1.0
    dt = 0.01
    z = md.lv_symplectic([3.0, 1.0], a, b, c, d, dt, int(100 * 2 * np.pi / dt))
    V = md.lv_invariant(z, a, b, c, d)
    assert np.abs(V - V[0]).max() < 1e-3  # 100 periods
    f = md.lotka_volterra(a, b, c, d)
    _, Ye = ode.integrate(ode.explicit_rk(ode.EULER), f, (0, 20), [3.0, 1.0], dt)
    Ve = md.lv_invariant(Ye, a, b, c, d)
    assert Ve[-1] - Ve[0] > 10 * np.abs(V - V[0]).max()  # Euler spirals out


def test_equilibrium_types() -> None:
    lv = md.lotka_volterra(1.0, 0.5, 0.5, 1.0)
    name, eig = md.classify_equilibrium(md.linearize(lv, [2.0, 2.0]))
    assert name == "centre"
    np.testing.assert_allclose(sorted(eig.imag), [-1, 1], atol=1e-5)
    assert md.classify_equilibrium(md.linearize(lv, [1e-12, 1e-12]))[0] == "saddle"
    cases = {
        "stable node": [[-2, 0], [0, -1]],
        "unstable node": [[2, 1], [0, 3]],
        "stable focus": [[-1, -2], [2, -1]],
        "unstable focus": [[1, -2], [2, 1]],
        "saddle": [[1, 0], [0, -1]],
        "centre": [[0, 1], [-4, 0]],
    }
    for name, J in cases.items():
        got, eig = md.classify_equilibrium(J)
        assert got == name
        np.testing.assert_allclose(sorted(eig, key=lambda z: (z.real, z.imag)),
                                   sorted(np.linalg.eigvals(J),
                                          key=lambda z: (z.real, z.imag)),
                                   atol=1e-12)  # fmt: skip


def test_equilibrium_type_does_not_depend_on_the_time_unit() -> None:
    # c J is the same system in another unit of time
    cases = {
        "stable node": [[-2, 0], [0, -1]],
        "unstable node": [[2, 1], [0, 3]],
        "stable focus": [[-1, -2], [2, -1]],
        "unstable focus": [[1, -2], [2, 1]],
        "saddle": [[1, 0], [0, -1]],
        "centre": [[0, 1], [-4, 0]],
        "degenerate": [[1, 2], [2, 4]],
    }
    for name, J in cases.items():
        for c in (1e-6, 1e-3, 1.0, 1e3, 1e6):
            assert md.classify_equilibrium(c * np.array(J, float))[0] == name
    # slow decay of a fast rotation is still decay
    assert md.classify_equilibrium([[-1, 1e5], [-1e5, -1]])[0] == "stable focus"


def test_linearized_logistic_equation_is_one_dimensional() -> None:
    J = md.linearize(md.logistic(1.0, 5.0), [5.0])
    assert J.shape == (1, 1)
    assert J[0, 0] == pytest.approx(-1.0, abs=1e-6)  # f'(K) = -r


def test_sir_conserves_population_and_peaks_when_r0_above_one() -> None:
    f = md.sir(0.3, 0.1)
    _, Y = ode.integrate(ode.explicit_rk(ode.RK4), f, (0, 200), [0.99, 0.01, 0], 0.1)
    np.testing.assert_allclose(Y.sum(axis=1), 1, atol=1e-12)
    assert md.sir_r0(0.3, 0.1) == pytest.approx(3)
    assert Y[:, 1].max() > 0.2 and Y[-1, 1] < 1e-3


def test_pid_tracks_setpoint_only_with_integral_action() -> None:
    p = md.pid_simulate(2.0, 0.0, T=20)
    assert p.y[-1] == pytest.approx(2 / 3, rel=1e-3)  # error 1 / (1 + Kp)
    pi = md.pid_simulate(2.0, 1.0, T=20)
    assert pi.y[-1] == pytest.approx(1.0, abs=1e-3)
    loose = md.pid_simulate(4.0, 2.0, 0.0, plant="second", T=30)
    damped = md.pid_simulate(4.0, 2.0, 0.5, plant="second", T=30)
    assert damped.overshoot() < loose.overshoot()
    assert damped.y[-1] == pytest.approx(1.0, abs=1e-2)


@pytest.mark.parametrize("Kd", [0.0, 0.5, 1.0, 2.0, 10.0])
def test_pid_derivative_on_a_first_order_plant(Kd: float) -> None:
    # (tau + Kd) y' = -(1 + Kp) y + Kp r: slower for larger Kd, never unstable
    Kp, tau = 2.0, 1.0
    p = md.pid_simulate(Kp, 0.0, Kd, plant="first", tau=tau, T=5, dt=1e-3)
    exact = Kp / (1 + Kp) * (1 - np.exp(-(1 + Kp) * p.t / (tau + Kd)))
    np.testing.assert_allclose(p.y, exact, atol=1e-3)


@pytest.mark.parametrize(("Kp", "Kd"), [(1.0, 0.0), (4.0, 0.0), (1.0, 0.5)])
def test_pid_integral_gain_has_a_stability_limit(Kp: float, Kd: float) -> None:
    # Routh-Hurwitz for the second-order plant
    zeta, omega = 0.2, 2.0
    limit = (2 * zeta * omega + omega**2 * Kd) * (1 + Kp)
    for factor, decays in ((0.85, True), (1.15, False)):
        r = md.pid_simulate(Kp, factor * limit, Kd, "second", T=60, dt=2e-4)
        e = np.abs(r.y - 1)
        early, late = e[r.t < 20].max(), e[r.t > 50].max()
        assert (late < early) if decays else (late > early)


@pytest.mark.parametrize("Kp", [1.0, 4.0])
def test_overshoot_of_a_negative_set_point(Kp: float) -> None:
    up = md.pid_simulate(Kp, plant="second", setpoint=1.0)
    down = md.pid_simulate(Kp, plant="second", setpoint=-1.0)
    assert down.overshoot(-1.0) == pytest.approx(up.overshoot(1.0), abs=1e-12)
    with pytest.raises(ValueError, match="set point"):
        up.overshoot(0.0)


def test_traffic_free_flow_and_jams() -> None:
    free = md.nagel_schreckenberg(200, 0.1, vmax=5, p_slow=0.0, steps=300, rng=0)
    assert free.flux[-50:].mean() == pytest.approx(0.1 * 5)  # density * vmax
    assert free.density == pytest.approx(0.1)
    dense = md.nagel_schreckenberg(200, 0.6, vmax=5, p_slow=0.3, steps=300, rng=0)
    cars = (dense.speeds >= 0).sum(axis=1)
    assert np.all(cars == cars[0])  # no car is lost
    fd = md.fundamental_diagram([0.05, 0.15, 0.6], steps=200, warmup=200, rng=1)
    assert fd[1] > fd[0] and fd[1] > fd[2]  # the flux has a maximum


def test_lwr_conserves_cars() -> None:
    x = (np.arange(200) + 0.5) / 200
    rho0 = 0.2 + 0.6 * np.exp(-200 * (x - 0.5) ** 2)
    res = md.lwr_simulate(rho0, 1.0, [0, 0.3])
    assert res.U[-1].sum() == pytest.approx(rho0.sum(), rel=1e-12)


def test_mm1_matches_queueing_theory() -> None:
    rho, L, W = md.mm1_theory(0.6, 1.0)
    assert (rho, L, W) == pytest.approx((0.6, 1.5, 2.5))
    means = [md.mm1_simulate(0.6, 1.0, 5000, rng=s).L for s in range(8)]
    mean, se = np.mean(means), np.std(means, ddof=1) / np.sqrt(len(means))
    assert abs(mean - L) < 3 * se + 0.05
    r = md.mm1_simulate(0.6, 1.0, 20000, rng=9)
    assert r.L == pytest.approx(0.6 * r.W, rel=0.05)  # Little's law
    assert r.utilization == pytest.approx(0.6, abs=0.03)
    with pytest.raises(ValueError, match="stable"):
        md.mm1_theory(1.0, 1.0)


@pytest.mark.parametrize("lam", [0.5, 0.9, 4.0])
def test_mm1_event_list_holds_at_most_two_events(lam, monkeypatch) -> None:
    lengths = []

    class Counting(md.EventQueue):
        def push(self, *args) -> None:
            super().push(*args)
            lengths.append(len(self))

    monkeypatch.setattr(md, "EventQueue", Counting)
    md.mm1_simulate(lam, 1.0, 2000, rng=1)
    assert max(lengths) == 2


def test_event_queue_orders_by_time_then_fifo() -> None:
    q = md.EventQueue()
    for t, k in ((2.0, "b"), (1.0, "a"), (2.0, "c")):
        q.push(t, k)
    assert [q.pop()[1] for _ in range(3)] == ["a", "b", "c"]


def test_spt_minimises_mean_completion_time() -> None:
    p = [4.0, 1.0, 3.0, 2.0]
    order, done, mean = md.scheduling_spt(p)
    assert list(order) == [1, 3, 2, 0] and mean == pytest.approx(5.0)
    import itertools

    best = min(np.mean(np.cumsum([p[i] for i in perm]))
               for perm in itertools.permutations(range(4)))  # fmt: skip
    assert mean == pytest.approx(best)


def test_decision_rules() -> None:
    payoff = [[100, 20, -50], [60, 40, 10], [30, 30, 30]]
    a, ev = md.expected_value_decision(payoff, [0.5, 0.3, 0.2])
    assert a == 0 and ev == pytest.approx([46, 44, 30])
    b, R = md.minimax_regret(payoff)
    np.testing.assert_allclose(R, [[0, 20, 80], [40, 0, 20], [70, 10, 0]])
    assert b == 1
    with pytest.raises(ValueError, match="probabilities"):
        md.expected_value_decision(payoff, [0.5, 0.5])


# --------------------------------------------------------------------------
# Crowd dynamics
# --------------------------------------------------------------------------


def _min_gap_ratio(run: md.CrowdRun) -> float:
    """Smallest d_ij / (r_i + r_j) over all recorded frames and walking pairs."""
    n = run.x.shape[1]
    D = np.linalg.norm(run.x[:, :, None, :] - run.x[:, None, :, :], axis=3)
    R = run.radii[:, None] + run.radii[None, :]
    both = run.active[:, :, None] & run.active[:, None, :]
    both[:, np.arange(n), np.arange(n)] = False
    return float((D / R)[both].min())


def test_single_agent_relaxes_to_desired_speed() -> None:
    p = md.SocialForceParams(v0=1.3, tau=0.5)
    dt, goal = 0.02, np.array([6.0, 8.0])  # 10 m away along (0.6, 0.8)
    run = md.social_force([[0.0, 0.0]], [[0.0, 0.0]], goal, None, p, dt, 600)
    walking = run.active[:, 0]
    t = run.t[walking]
    v = run.v[walking, 0]
    # v(t) = v0 e (1 - exp(-t / tau)) in closed form
    exact = p.v0 * (1 - np.exp(-t / p.tau))
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), exact, atol=1e-6)
    np.testing.assert_allclose(
        v[1:] / np.linalg.norm(v[1:], axis=1)[:, None],
        np.tile([0.6, 0.8], (len(t) - 1, 1)),
        atol=1e-12,
    )
    # |x(t)| = v0 (t - tau (1 - exp(-t / tau))) reaches 10 - goal_radius at
    # about (10 - goal_radius) / v0 + tau
    t_exit = (10 - p.goal_radius) / p.v0 + p.tau
    assert run.finished
    assert abs(run.exit_time[0] - t_exit) <= dt + 1e-3
    assert np.all(run.v[~walking, 0] == 0)


def test_agents_never_overlap_far_below_contact() -> None:
    p = md.SocialForceParams()
    for dt in (0.02, 0.01):
        run = md.evacuation(30, 1.0, params=p, dt=dt, t_max=15, record_every=1, rng=1)
        n = run.x.shape[1]
        # the repulsion alone balances a push F at d = r_ij - B ln(F / A); a
        # whole crowd pushing in one line gives at most F = n m v0 / tau
        F = n * p.mass * p.v0 / p.tau
        bound = 1 - p.B * np.log(F / p.A) / (2 * run.radii.min())
        ratio = _min_gap_ratio(run)
        assert bound < ratio
        # and nobody walks through the walls
        y = run.x[..., 1][run.active]
        x = run.x[..., 0][run.active]
        assert y.min() > 0 and y.max() < 6 and x.min() > 0


def test_agent_pushing_into_a_wall_equilibrium_and_rk4_limit() -> None:
    # goal behind a long wall at x = 1: the agent stops where the wall's
    # repulsion A exp((r - d) / B) equals its drive m v0 / tau
    p = md.SocialForceParams()
    wall = [[[1.0, -50.0], [1.0, 50.0]]]
    goal = [10.0, 0.0]
    d_star = p.radius + p.B * np.log(p.tau * p.A / (p.mass * p.v0))
    run = md.social_force([[0.0, 0.0]], [[0.0, 0.0]], goal, wall, p, 0.02, 1000)
    assert 1.0 - run.x[-1, 0, 0] == pytest.approx(d_star, abs=1e-9)
    # linearised there: e'' = -e' / tau - omega^2 e with omega^2 = v0 / (tau B)
    lam = -1 / (2 * p.tau) + 1j * np.sqrt(p.v0 / (p.tau * p.B) - 1 / (4 * p.tau**2))

    def growth(h: float) -> float:  # |R(h lam)|, R the RK4 stability polynomial
        z = h * lam
        return abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24)

    lo, hi = 0.01, 2.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if growth(mid) <= 1 else (lo, mid)
    x_star = 1.0 - d_star
    for factor, decays in ((0.9, True), (1.1, False)):
        h = factor * lo
        x0 = [[x_star - 1e-4, 0.0]]
        r = md.social_force(x0, [[0.0, 0.0]], goal, wall, p, h, 150)
        e = abs(r.x[-1, 0, 0] - x_star)
        assert (e < 1e-6) if decays else (e > 1e-3)


def test_two_agents_in_contact_are_a_spring_of_reduced_mass() -> None:
    # both ends move: omega^2 = 2 (A / (m B) + k / m) at contact, and half
    # of it for one agent at a wall
    p = md.SocialForceParams()
    s, far = 1e-5, 1e3  # overlap; goals far away in the y direction
    pair = np.array([[0.0, 0.0], [2 * p.radius - s, 0.0]])
    wall = [[[p.radius - s, -50.0], [p.radius - s, 50.0]]]

    def omega(x0, walls) -> float:
        n = len(x0)

        def f(t, z):
            x, v = z[: 2 * n].reshape(n, 2), z[2 * n :].reshape(n, 2)
            goals = x0 + np.array([0.0, far])
            a = md.social_force_accel(x, v, goals, walls, np.full(n, p.radius), p)
            return np.concatenate([v.ravel(), a.ravel()])

        z0, J = np.concatenate([x0.ravel(), np.zeros(2 * n)]), []
        for e in np.eye(4 * n) * 1e-7:  # central differences
            J.append((f(0.0, z0 + e) - f(0.0, z0 - e)) / 2e-7)
        return np.linalg.eigvals(np.array(J).T).imag.max()

    spring = p.A / (p.mass * p.B) + p.k / p.mass
    assert omega(pair, None) == pytest.approx(np.sqrt(2 * spring), rel=0.01)
    assert omega(pair[:1], wall) == pytest.approx(np.sqrt(spring), rel=0.01)


def test_walking_crowd_does_not_touch() -> None:
    run = md.evacuation(20, 1.6, rng=0, t_max=80.0, record_every=1)
    assert run.finished
    assert _min_gap_ratio(run) > 1


def test_pressed_crowd_stays_stable_with_contact_substeps() -> None:
    # v0 = 5 presses 50 agents so hard into each other that the friction of
    # the contacts makes RK4 with the fixed step 0.025 / v0 blow up at about
    # t = 1.1 s; the stiffness bound splits those steps and the run stays
    # bounded (speeds of the order v0)
    p = md.SocialForceParams(v0=5.0)
    run = md.evacuation(50, 1.0, params=p, rng=1, t_max=1.5, record_every=10)
    assert not run.diverged
    assert run.t[-1] == pytest.approx(1.5)
    assert np.all(np.isfinite(run.x)) and np.all(np.isfinite(run.v))
    assert np.linalg.norm(run.v, axis=2).max() < 2 * p.v0


def test_too_large_step_is_flagged_as_diverged() -> None:
    # an agent pressed against a wall is a damped spring; 0.8 s is beyond
    # RK4's stability limit (about 0.5 s, see the test above), so the
    # perturbation grows until the run is stopped and flagged
    p = md.SocialForceParams()
    wall = [[[1.0, -50.0], [1.0, 50.0]]]
    goal = [10.0, 0.0]
    x_star = 1.0 - p.radius - p.B * np.log(p.tau * p.A / (p.mass * p.v0))
    x0, v0 = [[x_star - 1e-4, 0.0]], [[0.0, 0.0]]
    bad = md.social_force(x0, v0, goal, wall, p, 0.8, 200)
    assert bad.diverged and not bad.finished
    assert np.isnan(bad.evacuation_time)
    assert bad.t[-1] < 200 * 0.8 and len(bad.t) == len(bad.x) == len(bad.active)
    # the same step with substeps from the stiffness bound settles at x_star
    good = md.social_force(x0, v0, goal, wall, p, 0.8, 200, adaptive=True)
    assert not good.diverged
    assert good.x[-1, 0, 0] == pytest.approx(x_star, abs=1e-9)


def test_evacuation_time_grows_with_crowd_and_shrinks_with_door() -> None:
    seeds = range(2)
    means = []
    for n in (3, 6, 10):
        times = [md.evacuation_time(n, 1.6, rng=s, t_max=40) for s in seeds]
        assert np.all(np.isfinite(times))
        means.append(np.mean(times))
    assert means[0] < means[1] < means[2]
    narrow = [md.evacuation_time(10, 1.2, rng=s, t_max=60) for s in seeds]
    assert np.all(np.isfinite(narrow))
    assert np.mean(narrow) > means[2]


def test_room_with_door_geometry() -> None:
    walls, ends = md.room_with_door(5.0, 4.0, 1.5)
    assert walls.shape == (5, 2, 2)
    np.testing.assert_array_equal(ends, [[5.0, 1.25], [5.0, 2.75]])
    # the gap is exactly the door width and the wall around it is closed
    right = walls[np.all(walls[:, :, 0] == 5.0, axis=1)]
    assert sum(np.ptp(right[:, :, 1], axis=1)) == pytest.approx(4.0 - 1.5)


def test_social_force_validation() -> None:
    x = np.zeros((2, 2))
    with pytest.raises(ValueError, match="v0"):
        md.SocialForceParams(v0=0.0)
    with pytest.raises(ValueError, match="walls"):
        md.social_force(x, x, [1, 1], walls=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="goals"):
        md.social_force(x, x, np.zeros((3, 2)))
    with pytest.raises(ValueError, match="dt"):
        md.social_force(x, x, [1, 1], dt=0.0)
    with pytest.raises(ValueError, match="radii"):
        md.social_force(x, x, [1, 1], radii=[0.2, -0.1])
    with pytest.raises(ValueError, match="door"):
        md.evacuation(5, door=0.5)
    with pytest.raises(ValueError, match="n_agents"):
        md.evacuation(1000)


# --------------------------------------------------------------------------
# Exercises
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(8))
def test_equilibrium_exercise_asks_about_a_linear_system(seed: int) -> None:
    # J alone does not decide a nonlinear centre
    assert "linear" in pde.equilibrium_type_exercise(seed).question


def test_exercises_stack_fractions_of_fractions() -> None:
    # a quotient of fractions reads as a/b over c/d, not as a/b / c/d
    assert r"\frac{3/2}{1/4} = 6" in pde.sir_threshold_exercise(0).steps[0]
    for seed in range(40):
        for step in (
            pde.sir_threshold_exercise(seed).steps[0],
            pde.mm1_metrics_exercise(seed).steps[1],
        ):
            assert not re.search(r"\d/\d+ ?/ ?\d", step), step
