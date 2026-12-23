"""Tests for numprog.part2.ch14_time_integration.wave: the CFL limit in 1D and
2D, exact conservation of the discrete energy, second-order convergence to
closed-form standing waves, the magic time step, the discrete dispersion
relation and d'Alembert's solution."""

from fractions import Fraction

import numpy as np
import pytest

from numprog.part2.ch14_time_integration import wave
from numprog.viz import empirical_order


def _standing(x, t, c):
    """Exact u for u0 = sin(pi x) + sin(3 pi x) / 2, v0 = 2 sin(2 pi x) on [0, 1]."""
    return (
        np.sin(np.pi * x) * np.cos(np.pi * c * t)
        + 0.5 * np.sin(3 * np.pi * x) * np.cos(3 * np.pi * c * t)
        + 2 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * c * t) / (2 * np.pi * c)
    )


def _u0(x):
    return np.sin(np.pi * x) + 0.5 * np.sin(3 * np.pi * x)


def _v0(x):
    return 2 * np.sin(2 * np.pi * x)


# ---- grid and CFL limit ------------------------------------------------------------


def test_cfl_limit_formula():
    assert wave.wave_cfl_limit(2.0, 0.1, 1) == pytest.approx(0.05)
    assert wave.wave_cfl_limit(1.0, 0.1, 2) == pytest.approx(0.1 / np.sqrt(2))
    assert wave.wave_cfl_limit(1.0, 0.3, 3) == pytest.approx(0.3 / np.sqrt(3))


def test_grid_spacing():
    x = wave.wave_grid(2.0, 9)
    assert x.shape == (9,)
    np.testing.assert_allclose(np.diff(x), 0.2)
    assert x[0] == pytest.approx(0.2) and x[-1] == pytest.approx(1.8)


def _rough_1d(N):
    return np.random.default_rng(1).standard_normal(N)


@pytest.mark.parametrize("factor", [0.5, 1.0])
def test_1d_stable_up_to_the_limit(factor):
    N, L, c = 60, 1.0, 1.5
    h = L / (N + 1)
    dt = factor * wave.wave_cfl_limit(c, h, 1)
    res = wave.wave_leapfrog_1d(c, L, N, _rough_1d(N), np.zeros(N), dt, 400)
    assert len(res.t) == 401
    # bounded: no mode grows (rough data has every mode at O(1))
    assert res.max_norm.max() < 20 * res.max_norm[0]


def test_1d_blows_up_just_above_the_limit():
    N, L, c = 60, 1.0, 1.5
    h = L / (N + 1)
    dt = 1.05 * wave.wave_cfl_limit(c, h, 1)
    res = wave.wave_leapfrog_1d(c, L, N, _rough_1d(N), np.zeros(N), dt, 300)
    assert res.max_norm[-1] > 1e6 * res.max_norm[0]


def test_1d_blowup_stops_early():
    N = 30
    h = 1.0 / (N + 1)
    res = wave.wave_leapfrog_1d(1.0, 1.0, N, _rough_1d(N), np.zeros(N), 1.5 * h, 5000)
    assert len(res.t) < 5001
    assert len(res.energy) == len(res.t) - 1 == len(res.max_norm) - 1


def _rough_2d(N):
    return np.random.default_rng(2).standard_normal((N, N))


def test_2d_stable_at_the_limit_and_unstable_above():
    N, L, c = 31, 2.0, 1.0
    h = L / (N + 1)
    lim = wave.wave_cfl_limit(c, h, 2)
    ok = wave.wave_leapfrog_2d(c, L, N, _rough_2d(N), np.zeros((N, N)), lim, 300)
    assert ok.max_norm.max() < 20 * ok.max_norm[0]
    bad = wave.wave_leapfrog_2d(
        c, L, N, _rough_2d(N), np.zeros((N, N)), 1.05 * lim, 300
    )
    assert bad.max_norm[-1] > 1e6 * bad.max_norm[0]
    # the 1D limit h / c is far too large in 2D
    worse = wave.wave_leapfrog_2d(c, L, N, _rough_2d(N), np.zeros((N, N)), h / c, 100)
    assert worse.max_norm[-1] > 1e10


# ---- discrete energy ----------------------------------------------------------------


def test_1d_energy_conserved_to_round_off():
    N, c = 80, 1.0
    h = 1.0 / (N + 1)
    rng = np.random.default_rng(3)
    res = wave.wave_leapfrog_1d(
        c, 1.0, N, rng.standard_normal(N), rng.standard_normal(N), 0.9 * h / c, 1000
    )
    E = res.energy
    assert E.shape == (1000,)
    assert np.all(E > 0)
    assert np.max(np.abs(E - E[0])) < 1e-11 * E[0]
    # the final pair reproduces the last stored energy
    assert wave.wave_energy(res.u_prev, res.u, c, h, 0.9 * h / c) == pytest.approx(
        E[-1]
    )


def test_2d_energy_conserved_to_round_off():
    N, L, c = 25, 1.0, 2.0
    h = L / (N + 1)
    dt = 0.95 * wave.wave_cfl_limit(c, h, 2)
    rng = np.random.default_rng(4)
    res = wave.wave_leapfrog_2d(
        c, L, N, rng.standard_normal((N, N)), rng.standard_normal((N, N)), dt, 500
    )
    E = res.energy
    assert np.all(E > 0)
    assert np.max(np.abs(E - E[0])) < 1e-11 * E[0]


def test_energy_approximates_the_continuous_energy():
    # u = sin(pi x), u_t = 0: E = c^2/2 * int pi^2 cos^2(pi x) dx = c^2 pi^2 / 4
    c = 1.3
    errs, hs = [], []
    for N in (20, 40, 80, 160):
        h = 1.0 / (N + 1)
        x = wave.wave_grid(1.0, N)
        u = np.sin(np.pi * x)
        E = wave.wave_energy(u, u, c, h, 0.5 * h / c)
        errs.append(abs(E - c**2 * np.pi**2 / 4))
        hs.append(h)
    assert empirical_order(hs, errs) == pytest.approx(2.0, abs=0.2)


def test_energy_is_not_positive_above_the_limit():
    # the top grid mode with u_prev = -u has negative energy at
    # c dt / h = 1.2, above the exact limit
    N, c = 20, 1.0
    h = 1.0 / (N + 1)
    u = (-1.0) ** np.arange(N)
    assert wave.wave_energy(-u, u, c, h, 1.2 * h) < 0
    assert wave.wave_energy(-u, u, c, h, 0.9 * h) > 0


@pytest.mark.parametrize("N", [1, 2, 3, 9, 19])
def test_energy_is_a_norm_up_to_the_exact_limit(N):
    # the energy as a quadratic form in (u_prev, u): positive definite iff
    # (c dt)^2 lambda_max < 4, i.e. nu < 1 / sin(N pi / (2 (N + 1)))
    h = 1.0 / (N + 1)
    nu_star = 1 / np.sin(N * np.pi / (2 * (N + 1)))
    assert nu_star > 1

    def smallest(nu):
        def E(z):
            return wave.wave_energy(z[:N], z[N:], 1.0, h, nu * h)

        unit = np.eye(2 * N)
        d = np.array([E(e) for e in unit])
        M = np.array([[(E(a + b) - da - db) / 2 for b, db in zip(unit, d, strict=True)]
                      for a, da in zip(unit, d, strict=True)])  # fmt: skip
        return np.linalg.eigvalsh(M)[0]

    assert smallest((1 + nu_star) / 2) > 0
    assert smallest(1.001 * nu_star) < 0


def test_energy_is_invariant_above_the_limit_too():
    # exact fractions at nu = 3/2: u grows, the energy does not change at all
    u_prev, u = [Fraction(v) for v in (1, -2, 3)], [Fraction(v) for v in (0, 1, 1)]
    nu2 = Fraction(9, 4)

    def energy(a, b):  # wave_energy with h = c = 1
        pa, pb = [0, *a, 0], [0, *b, 0]
        kin = sum((y - x) ** 2 for x, y in zip(a, b, strict=True)) / nu2
        pot = sum((pa[j + 1] - pa[j]) * (pb[j + 1] - pb[j]) for j in range(4))
        return (kin + pot) / 2

    E0 = energy(u_prev, u)
    assert float(E0) == pytest.approx(
        wave.wave_energy([1, -2, 3], [0, 1, 1], 1.0, 1.0, 1.5)
    )
    for _ in range(40):
        p = [0, *u, 0]
        new = [
            2 * p[j] - q + nu2 * (p[j - 1] - 2 * p[j] + p[j + 1])
            for j, q in zip(range(1, 4), u_prev, strict=True)
        ]
        u_prev, u = u, new
    assert max(abs(float(v)) for v in u) > 1e10
    assert energy(u_prev, u) == E0


# ---- accuracy -----------------------------------------------------------------------


def test_second_order_convergence_to_standing_waves():
    c, T, nu = 1.0, 0.75, 0.5
    hs, errs = [], []
    for N in (19, 39, 79, 159):
        h = 1.0 / (N + 1)
        steps = round(T / (nu * h / c))
        dt = T / steps
        res = wave.wave_leapfrog_1d(c, 1.0, N, _u0, _v0, dt, steps)
        assert res.t[-1] == pytest.approx(T)
        errs.append(np.max(np.abs(res.u - _standing(res.x, T, c))))
        hs.append(h)
    assert empirical_order(hs, errs) == pytest.approx(2.0, abs=0.2)


def test_taylor_start_step_has_third_order_local_error():
    # u^1 = u^0 + dt v^0 + (c dt)^2 / 2 Delta_h u^0 errs by O(dt^3); the plain
    # u^0 + dt v^0 would err by O(dt^2) and cost the scheme one order
    c, nu = 1.0, 0.5
    dts, errs = [], []
    for N in (39, 79, 159, 319):
        h = 1.0 / (N + 1)
        dt = nu * h / c
        res = wave.wave_leapfrog_1d(c, 1.0, N, _u0, _v0, dt, 1)
        errs.append(np.max(np.abs(res.u - _standing(res.x, dt, c))))
        dts.append(dt)
    assert empirical_order(dts, errs) > 2.8


def test_magic_time_step_is_exact_for_a_plucked_string():
    # nu = 1, v0 = 0: leapfrog is exact at the grid points
    L, c, N = 2.0, 3.0, 49
    h = L / (N + 1)

    def pluck(x):
        return np.where(x < 0.6, x / 0.6, (L - x) / (L - 0.6))

    res = wave.wave_leapfrog_1d(c, L, N, pluck, np.zeros(N), h / c, 137, keep_every=1)
    for k in (1, 2, 50, 137):
        exact = wave.dalembert(pluck, c, L, res.x, res.t[k])
        np.testing.assert_allclose(res.states[k], exact, atol=1e-12)


def test_magic_time_step_with_initial_velocity_keeps_the_start_error():
    # u0 = 0, v0 = pi sin(pi x), u = sin(pi x) sin(pi t): the start step
    # misses the O(dt^3) term of v0, an O(h^2) error of the whole run
    hs, errs = [], []
    for N in (23, 49, 99, 199):
        h = 1.0 / (N + 1)
        res = wave.wave_leapfrog_1d(
            1.0, 1.0, N, np.zeros(N), lambda x: np.pi * np.sin(np.pi * x), h,
            (N + 1) // 2,
        )  # fmt: skip
        errs.append(np.max(np.abs(res.u - np.sin(np.pi * res.x))))
        hs.append(h)
    assert errs[-1] > 1e-6
    assert empirical_order(hs, errs) == pytest.approx(2.0, abs=0.1)


def test_dalembert_matches_standing_waves():
    c, t = 1.7, 0.83
    x = np.linspace(0, 1, 41)

    def V0(x):  # antiderivative of v0 = 2 sin(2 pi x)
        return -np.cos(2 * np.pi * x) / np.pi

    u = wave.dalembert(_u0, c, 1.0, x, t, V0)
    np.testing.assert_allclose(u, _standing(x, t, c), atol=1e-13)


# ---- dispersion ---------------------------------------------------------------------


@pytest.mark.parametrize("nu", [0.3, 0.8, 1.0])
def test_single_mode_follows_the_discrete_dispersion_relation(nu):
    # sin(pi m x) is a grid eigenvector: u^n = cos(n w dt) u^0 with
    # w dt = nu theta * (c_num / c), exactly
    N, c, m, steps = 40, 1.0, 7, 60
    h = 1.0 / (N + 1)
    x = wave.wave_grid(1.0, N)
    u0 = np.sin(m * np.pi * x)
    res = wave.wave_leapfrog_1d(c, 1.0, N, u0, np.zeros(N), nu * h / c, steps)
    theta = m * np.pi * h
    wdt = nu * theta * wave.wave_phase_speed(nu, theta)
    np.testing.assert_allclose(res.u, np.cos(steps * wdt) * u0, atol=1e-11)


def test_2d_mode_oscillates_with_the_discrete_frequency():
    N, L, c, steps = 15, 1.0, 1.0, 40
    h = L / (N + 1)
    dt = 0.6 * wave.wave_cfl_limit(c, h, 2)
    res = wave.wave_leapfrog_2d(
        c,
        L,
        N,
        lambda X, Y: np.sin(np.pi * X) * np.sin(2 * np.pi * Y),
        np.zeros((N, N)),
        dt,
        steps,
    )
    X, Y = np.meshgrid(res.x, res.x, indexing="ij")
    u0 = np.sin(np.pi * X) * np.sin(2 * np.pi * Y)
    s = np.sin(np.pi * h / 2) ** 2 + np.sin(2 * np.pi * h / 2) ** 2
    wdt = 2 * np.arcsin(c * dt / h * np.sqrt(s))
    np.testing.assert_allclose(res.u, np.cos(steps * wdt) * u0, atol=1e-11)


def test_phase_speed_limits():
    theta = np.linspace(0.01, np.pi, 50)
    np.testing.assert_allclose(wave.wave_phase_speed(1.0, theta), 1.0, rtol=1e-12)
    r = wave.wave_phase_speed(0.5, theta)
    assert r[0] == pytest.approx(1.0, abs=1e-4)
    assert np.all(np.diff(r) < 0)  # shorter waves are slower
    # dt -> 0 leaves the spatial dispersion sin(theta/2) / (theta/2)
    np.testing.assert_allclose(
        wave.wave_phase_speed(1e-6, theta), np.sin(theta / 2) / (theta / 2), rtol=1e-8
    )


# ---- inputs -------------------------------------------------------------------------


def test_inputs_are_not_modified():
    u0 = np.linspace(0, 1, 10)
    v0 = np.ones(10)
    a, b = u0.copy(), v0.copy()
    wave.wave_leapfrog_1d(1.0, 1.0, 10, u0, v0, 0.05, 20)
    np.testing.assert_array_equal(u0, a)
    np.testing.assert_array_equal(v0, b)


def test_keep_every_stores_states():
    N = 10
    res = wave.wave_leapfrog_1d(1.0, 1.0, N, _u0, _v0, 0.05, 20, keep_every=5)
    assert res.states.shape == (5, N)
    np.testing.assert_allclose(res.states[0], _u0(res.x))
    np.testing.assert_array_equal(res.states[-1], res.u)
    res2 = wave.wave_leapfrog_2d(
        1.0, 1.0, 5, np.ones((5, 5)), np.zeros((5, 5)), 0.05, 4
    )
    assert res2.states is None and res2.u.shape == (5, 5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"c": 0.0}, "c"),
        ({"L": -1.0}, "L"),
        ({"N": 0}, "N"),
        ({"dt": 0.0}, "dt"),
        ({"steps": 0}, "steps"),
        ({"keep_every": -1}, "keep_every"),
        ({"u0": np.zeros(3)}, "u0"),
        ({"v0": np.full(5, np.nan)}, "v0"),
    ],
)
def test_bad_inputs_raise(kwargs, match):
    args = {
        "c": 1.0,
        "L": 1.0,
        "N": 5,
        "u0": np.zeros(5),
        "v0": np.zeros(5),
        "dt": 0.1,
        "steps": 3,
        "keep_every": 0,
    }
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        wave.wave_leapfrog_1d(**args)


def test_other_bad_inputs_raise():
    with pytest.raises(ValueError, match="u0"):
        wave.wave_leapfrog_2d(1.0, 1.0, 4, np.zeros(16), np.zeros((4, 4)), 0.1, 2)
    with pytest.raises(ValueError, match="d"):
        wave.wave_cfl_limit(1.0, 0.1, 0)
    with pytest.raises(ValueError, match="integer"):
        wave.wave_cfl_limit(1.0, 0.1, 1.5)
    assert wave.wave_cfl_limit(1.0, 0.1, np.int64(2)) == pytest.approx(0.1 / np.sqrt(2))
    with pytest.raises(ValueError, match="shape"):
        wave.wave_energy(np.zeros(3), np.zeros(4), 1.0, 0.1, 0.1)
    with pytest.raises(ValueError, match="courant"):
        wave.wave_phase_speed(1.1, 1.0)
    with pytest.raises(ValueError, match="theta"):
        wave.wave_phase_speed(0.5, 0.0)
    with pytest.raises(ValueError, match="c"):
        wave.dalembert(np.sin, 0.0, 1.0, 0.5, 0.1)
