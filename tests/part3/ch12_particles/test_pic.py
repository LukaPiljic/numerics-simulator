"""Tests for numprog.part3.ch12_particles.pic (chapter 12)."""

import numpy as np
import pytest

from numprog.part3.ch12_particles import pic


def test_cic_deposit_conserves_charge_and_weights() -> None:
    rng = np.random.default_rng(0)
    L, ng = 3.0, 32
    x = rng.uniform(-L, 2 * L, 5000)  # also outside [0, L): wrapped
    q = rng.uniform(-1, 1, 5000)
    rho = pic.deposit_cic(x, q, ng, L)
    assert rho.sum() * (L / ng) == pytest.approx(q.sum(), abs=1e-12 * np.abs(q).sum())
    # one particle a quarter of the way from node 2 to node 3
    dx = L / ng
    one = pic.deposit_cic([2.25 * dx], 1.0, ng, L)
    assert one[2] == pytest.approx(0.75 / dx) and one[3] == pytest.approx(0.25 / dx)
    assert np.count_nonzero(one) == 2
    # the last cell wraps to node 0
    last = pic.deposit_cic([L - 0.5 * dx], 1.0, ng, L)
    assert last[0] == pytest.approx(0.5 / dx) and last[-1] == pytest.approx(0.5 / dx)


def test_poisson_solver_closed_form() -> None:
    L, ng = 2 * np.pi, 64
    x = np.arange(ng) * L / ng
    rho = 3.0 + np.cos(2 * x) + 0.5 * np.sin(5 * x)  # the mean is the background
    phi, E = pic.solve_poisson_periodic(rho, L)
    np.testing.assert_allclose(
        phi, np.cos(2 * x) / 4 + 0.5 * np.sin(5 * x) / 25, atol=1e-12
    )
    np.testing.assert_allclose(
        E, np.sin(2 * x) / 2 - 0.5 * np.cos(5 * x) / 5, atol=1e-12
    )
    np.testing.assert_allclose(E, -np.gradient(phi, x[1], edge_order=2), atol=2e-2)


def test_gather_is_the_transpose_of_deposit() -> None:
    rng = np.random.default_rng(1)
    L, ng = 1.0, 16
    x, q, E = rng.uniform(0, L, 300), rng.uniform(-1, 1, 300), rng.normal(size=ng)
    # sum_p q_p E(x_p) = sum_k rho_k E_k dx, exactly the same weights
    lhs = q @ pic.gather_field(E, x, L)
    rhs = pic.deposit_cic(x, q, ng, L) @ E * (L / ng)
    assert lhs == pytest.approx(rhs, rel=1e-12)
    # linear interpolation reproduces a linear field between nodes
    xs = np.linspace(0.1, 0.8, 7)
    lin = np.arange(ng) * (L / ng)
    np.testing.assert_allclose(pic.gather_field(lin, xs, L), xs, atol=1e-12)


def test_a_single_particle_feels_no_force_from_itself() -> None:
    # equal weights and an antisymmetric field operator; a one-sided
    # difference of phi with the same weights does push the particle
    L, ng, x = 1.0, 16, [0.231]
    phi, E = pic.solve_poisson_periodic(pic.deposit_cic(x, 1.0, ng, L), L)
    assert abs(pic.gather_field(E, x, L)[0]) < 1e-14
    one_sided = -(np.roll(phi, -1) - phi) * ng / L
    assert abs(pic.gather_field(one_sided, x, L)[0]) > 0.1


def test_leapfrog_push() -> None:
    x, v = pic.leapfrog_push([0.9, 0.2], [1.0, -1.0], [2.0, 0.0], -1.0, 0.1, 1.0)
    np.testing.assert_allclose(v, [0.8, -1.0])
    np.testing.assert_allclose(x, [0.98, 0.1])
    # a plasma oscillation up to t = 2: leapfrog is second order
    errs = []
    for dt in (0.2, 0.1, 0.05):
        # a spring around x = 50: E = x - 50, so dv/dt = -(x - 50)
        xx, vv = np.array([50.1]), np.array([0.1 * np.sin(0.5 * dt)])  # v^{-1/2}
        n = int(round(2.0 / dt))
        for _ in range(n):
            xx, vv = pic.leapfrog_push(xx, vv, xx - 50.0, -1.0, dt, 100.0)
        errs.append(abs(xx[0] - 50.0 - 0.1 * np.cos(n * dt)))
    slope = np.polyfit(np.log([0.2, 0.1, 0.05]), np.log(errs), 1)[0]
    assert slope == pytest.approx(2.0, abs=0.3)


def test_two_stream_growth_rate_theory() -> None:
    k = np.linspace(0.01, 1.5, 300)
    g = pic.two_stream_growth_rate(k, 1.0)
    assert g[np.argmax(g)] == pytest.approx(1 / np.sqrt(8), rel=1e-4)
    assert k[np.argmax(g)] == pytest.approx(np.sqrt(3 / 8), abs=0.01)
    assert np.all(g[k >= 1.0] == 0)  # stable for k v0 >= omega_p
    # gamma solves the dispersion relation with omega = i gamma
    kk, gg = 0.5, float(pic.two_stream_growth_rate(0.5, 1.0))
    w = 1j * gg
    assert abs(0.5 * (1 / (w - kk) ** 2 + 1 / (w + kk) ** 2) - 1) < 1e-12


def test_fit_growth_rate_recovers_an_exponential() -> None:
    t = np.linspace(0, 40, 401)
    W = np.where(t < 25, 1e-8 * np.exp(0.6 * t), 1e-8 * np.exp(15 - 0.2 * (t - 25)))
    assert pic.fit_growth_rate(t, W) == pytest.approx(0.3, rel=1e-10)


def test_two_stream_beam_speed_moves_the_mode() -> None:
    # fixed default L: v0 = 1 is the optimum, faster beams are stable
    assert pic.two_stream(steps=1).gamma_theory == pytest.approx(1 / np.sqrt(8))
    stable = pic.two_stream(v0=2.0, steps=200)
    assert stable.gamma_theory == 0.0
    assert stable.field_energy.max() < 1e2 * stable.field_energy[:20].max()


def test_two_stream_away_from_the_fastest_mode() -> None:
    # k v0 = 0.98: still growing at the end, no electron has turned round
    slow = pic.two_stream(v0=1.6)
    assert slow.gamma_theory > 0
    assert np.argmax(slow.field_energy) == len(slow.t) - 1
    assert slow.v[:, : slow.v.shape[1] // 2].min() > 0
    # k v0 > 1: the seeded wave (energy ~ amplitude^2) only oscillates
    for amplitude in (1e-3, 1e-2):
        r = pic.two_stream(v0=2.0, amplitude=amplitude)
        k = 2 * np.pi / r.length
        assert r.field_energy[0] == pytest.approx(
            (amplitude / k) ** 2 * r.length / 4, rel=0.01
        )
        assert np.argmax(r.field_energy) == 0


@pytest.mark.parametrize("length", [None, 2 * np.pi / 0.8])
def test_two_stream_grows_at_the_linear_rate(length) -> None:
    r = pic.two_stream(n_particles=8192, ng=64, v0=1.0, length=length, steps=450)
    gamma = pic.fit_growth_rate(r.t, r.field_energy)
    assert gamma == pytest.approx(r.gamma_theory, rel=0.10)
    assert r.field_energy.max() > 1e4 * r.field_energy[0]  # then saturates
    assert r.field_energy[-1] < r.field_energy.max()


def test_two_stream_conserves_momentum_and_energy() -> None:
    r = pic.two_stream(n_particles=4096, ng=64, steps=400, vth=0.05, rng=3)
    # no self-force: total momentum stays at its initial value in round-off
    scale = r.kinetic_energy[0] / 1.0  # m sum |v| ~ 2 W_kin / v0
    np.testing.assert_allclose(r.momentum, r.momentum[0], atol=1e-12 * scale)
    # energy: the instability moves a large part of the kinetic energy into
    # the field, but the total is kept to well under a percent
    assert r.field_energy.max() > 0.1 * r.kinetic_energy[0]
    drift = np.abs(r.total_energy - r.total_energy[0]).max()
    assert drift < 0.01 * r.total_energy[0]
    assert r.x.shape == (8, 4096) and r.v.shape == (8, 4096)
    assert np.all((r.x >= 0) & (r.x < r.length))


def test_pic_validation() -> None:
    with pytest.raises(ValueError, match="ng"):
        pic.deposit_cic([0.1], 1.0, 30, 1.0)
    with pytest.raises(ValueError, match="q"):
        pic.deposit_cic([0.1, 0.2], [1.0, 2.0, 3.0], 16, 1.0)
    with pytest.raises(ValueError, match="length"):
        pic.solve_poisson_periodic(np.zeros(16), 0.0)
    with pytest.raises(ValueError, match="shape"):
        pic.leapfrog_push([0.1], [0.1, 0.2], [0.0], -1.0, 0.1, 1.0)
    with pytest.raises(ValueError, match="v0"):
        pic.two_stream_growth_rate(0.5, 0.0)
    with pytest.raises(ValueError, match="n_particles"):
        pic.two_stream(n_particles=33)
    with pytest.raises(ValueError, match="window"):
        pic.fit_growth_rate(np.arange(5.0), np.ones(5))
