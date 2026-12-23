"""Tests for numprog.part3.ch12_particles.particles (chapter 12)."""

import numpy as np
import pytest

from numprog.part3.ch12_particles import particles as pt


def _gas(n_side=10, box=12.0, jitter=0.05, seed=0):
    X = pt.lattice(n_side, box)
    return X + np.random.default_rng(seed).normal(0, jitter, X.shape)


def test_lj_pair_quantities() -> None:
    rmin = 2 ** (1 / 6)
    assert pt.lj_pair_force(rmin) == pytest.approx(0, abs=1e-12)
    assert pt.lj_pair_force(1.0) == pytest.approx(24.0)
    assert pt.lj_potential(3.0) == 0.0  # beyond the cut-off
    assert pt.lj_potential(pt.RC - 1e-12) == pytest.approx(0, abs=1e-9)  # shifted
    # the force is minus the derivative of the potential
    r, h = 1.3, 1e-6
    fd = -(pt.lj_potential(r + h) - pt.lj_potential(r - h)) / (2 * h)
    assert pt.lj_pair_force(r) == pytest.approx(fd, rel=1e-6)


def test_cells_and_verlet_list_equal_naive_forces() -> None:
    X = _gas()
    F0, U0, k0 = pt.lennard_jones_forces_naive(X, 12.0)
    F1, U1, k1 = pt.lennard_jones_forces_cells(X, 12.0)
    nl = pt.verlet_neighbor_list(X, 12.0, skin=0.3)
    F2, U2, k2 = pt.lennard_jones_forces_list(X, nl, 12.0)
    for F, U in ((F1, U1), (F2, U2)):
        np.testing.assert_allclose(F, F0, atol=1e-10)
        assert U == pytest.approx(U0, rel=1e-12)
    assert k2 < k1 < k0  # each method checks fewer pairs
    np.testing.assert_allclose(F0.sum(axis=0), 0, atol=1e-10)  # Newton's third law


def test_linked_cells_layout() -> None:
    X = np.array([[0.1, 0.1], [11.9, 0.1], [6.0, 6.0], [0.2, 11.8]])
    cl = pt.linked_cells(X, 12.0, 2.5)
    assert cl.m == 4  # 12 // 2.5 cells per side
    np.testing.assert_array_equal(cl.cell, [0, 3, 10, 12])
    assert sorted(cl.members[cl.members >= 0]) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="3 cells"):
        pt.linked_cells(X, 6.0, 2.5)


def test_pair_counts_scale_like_n_and_n_squared() -> None:
    sizes, naive, cells = [16, 24, 32], [], []
    for s in sizes:
        X = pt.lattice(s, 1.1 * s)  # fixed density
        naive.append(pt.lennard_jones_forces_naive(X, 1.1 * s)[2])
        cells.append(pt.lennard_jones_forces_cells(X, 1.1 * s)[2])
    n = np.array(sizes) ** 2
    assert np.polyfit(np.log(n), np.log(cells), 1)[0] == pytest.approx(1, abs=0.1)
    assert np.polyfit(np.log(n), np.log(naive), 1)[0] == pytest.approx(2, abs=0.05)


def test_cells_check_a_shrinking_fraction_of_the_pairs() -> None:
    # half of the 9 cells per particle: a fraction 9 / m^2 of all pairs
    n_side, box, m = 100, 120.0, 48
    X = _gas(n_side, box, jitter=0.15) % box
    k = pt.lennard_jones_forces_cells(X, box)[2]
    N = n_side**2
    assert k / (N * (N - 1) / 2) == pytest.approx(9 / m**2, abs=2e-4)


def test_barnes_hut_never_accepts_the_own_cell() -> None:
    # one body in a corner, the rest in the opposite one: the root's centre of
    # mass is more than one box side away, so the root passes size < theta dist
    rng = np.random.default_rng(3)
    X = np.vstack([[0.001, 0.001], 0.99 + 0.009 * rng.random((50, 2))])
    d = X[1:] - X[0]
    ref = (d / (np.sum(d * d, axis=1) + 1e-4)[:, None] ** 1.5).sum(axis=0)
    F, _ = pt.barnes_hut_forces(X, theta=1.0, eps=1e-2)
    np.testing.assert_allclose(F[0], ref, rtol=1e-3)


def test_barnes_hut_converges_to_direct_sum() -> None:
    X = np.random.default_rng(1).random((300, 2))
    m = np.random.default_rng(2).uniform(0.5, 2, 300)
    Fd, kd = pt.gravity_forces_direct(X, m)
    F0, k0 = pt.barnes_hut_forces(X, m, theta=0.0)
    np.testing.assert_allclose(F0, Fd, rtol=1e-10, atol=1e-10)
    assert k0 == kd
    errs, counts = [], []
    for theta in (0.25, 0.5, 1.0):
        F, k = pt.barnes_hut_forces(X, m, theta=theta)
        errs.append(np.linalg.norm(F - Fd) / np.linalg.norm(Fd))
        counts.append(k)
    assert errs[0] < errs[1] < errs[2] < 0.15 and errs[1] < 0.03
    assert counts[0] > counts[1] > counts[2] and counts[1] < kd / 3
    with pytest.raises(ValueError, match="0, 1"):
        pt.barnes_hut_tree(X * 2)


def test_barnes_hut_work_grows_like_n_log_n() -> None:
    sizes = [500, 1000, 2000, 4000]
    work = [pt.barnes_hut_forces(np.random.default_rng(n).random((n, 2)), theta=0.5)[1]
            for n in sizes]  # fmt: skip
    slope = np.polyfit(np.log(sizes), np.log(work), 1)[0]
    assert 1.0 < slope < 1.4  # far from the 2 of direct summation


def test_verlet_energy_stays_bounded_while_rk4_drifts() -> None:
    X = pt.lattice(6, 7.5)
    v = pt.maxwell_velocities(36, 0.5, rng=3)
    h = 0.004
    ver = pt.md_run(X, v, 7.5, h, 5000, "verlet", record_every=50)
    rk4 = pt.md_run(X, v, 7.5, 4 * h, 1250, "rk4", record_every=50)  # equal cost
    assert ver.force_calls == rk4.force_calls
    ev = np.abs(ver.total - ver.total[0])
    er = np.abs(rk4.total - rk4.total[0])
    half = len(ev) // 2
    assert ev[half:].max() < 3 * ev[:half].max() + 1e-3  # bounded, no trend
    assert er[-1] > 3 * ev.max()  # RK4 has drifted away


@pytest.mark.parametrize(("integrator", "calls"), [("verlet", 11), ("rk4", 41)])
def test_pair_evaluations_belong_to_the_counted_force_calls(integrator, calls) -> None:
    v = pt.maxwell_velocities(36, 0.5, rng=3)
    r = pt.md_run(pt.lattice(6, 7.5), v, 7.5, 0.004, 10, integrator, forces="naive")
    assert r.force_calls == calls
    assert r.pair_evaluations == calls * 36 * 35 // 2


def test_neighbor_list_runs_rebuild_rarely_and_agree() -> None:
    X = pt.lattice(8, 10.0)
    v = pt.maxwell_velocities(64, 0.8, rng=4)
    a = pt.md_run(X, v, 10.0, 0.004, 200, forces="cells", record_every=200)
    b = pt.md_run(X, v, 10.0, 0.004, 200, forces="list", record_every=200)
    np.testing.assert_allclose(b.positions[-1], a.positions[-1], atol=1e-8)
    assert 1 <= b.rebuilds < 50
    assert b.pair_evaluations < a.pair_evaluations


def test_thermostat_and_temperature() -> None:
    v = pt.maxwell_velocities(100, 2.0, rng=5)
    assert pt.kinetic_temperature(v) == pytest.approx(2.0)
    np.testing.assert_allclose(v.sum(axis=0), 0, atol=1e-12)
    X = pt.lattice(10, 12.0)
    run = pt.md_run(X, v, 12.0, 0.004, 1500, thermostat=(0.5, 0.1), record_every=100)
    T_end = run.kinetic[-1] * 2 / v.size
    assert T_end == pytest.approx(0.5, rel=0.15)
    with pytest.raises(ValueError, match="positive"):
        pt.berendsen_thermostat(v, 1.0, 0.0, 1.0)


# --------------------------------------------------------------------------
# SPH
# --------------------------------------------------------------------------


def test_cubic_spline_is_normalised_with_compact_support() -> None:
    h = 0.7
    r = np.linspace(0, 2 * h, 20001)
    # integral over the plane: int_0^2h W(r) 2 pi r dr = 1
    assert np.trapezoid(pt.cubic_spline_kernel(r, h) * 2 * np.pi * r, r) == (
        pytest.approx(1.0, abs=1e-8)
    )
    assert pt.cubic_spline_kernel(2 * h, h) == 0.0
    assert pt.cubic_spline_kernel(3 * h, h) == 0.0
    # the gradient is the derivative of the kernel (C^2 spline: smooth at q = 1)
    s, e = np.array([0.3, 0.9, 1.0, 1.4, 1.9]) * h, 1e-6
    fd = (pt.cubic_spline_kernel(s + e, h) - pt.cubic_spline_kernel(s - e, h)) / (2 * e)
    np.testing.assert_allclose(pt.cubic_spline_gradient(s, h), fd, rtol=1e-6)


def test_sph_density_of_uniform_lattice_is_rho0() -> None:
    dx, rho0 = 0.1, 1000.0
    X = pt.lattice(20, 2.0)
    rho = pt.sph_density(X, rho0 * dx * dx, 1.3 * dx, box=2.0)
    np.testing.assert_allclose(rho, rho0, rtol=1e-3)
    # an open domain gives the same density in the interior, less at the edge
    rho_open = pt.sph_density(X, rho0 * dx * dx, 1.3 * dx)
    centre = np.all(np.abs(X - 1.0) < 0.5, axis=1)
    np.testing.assert_allclose(rho_open[centre], rho[centre], rtol=1e-12)
    assert rho_open.min() < 0.65 * rho0  # the corners miss part of the kernel


def test_sph_density_matches_brute_force_sum() -> None:
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 3.0, (150, 2))
    m, h = rng.uniform(0.5, 1.5, 150), 0.2
    d = X[:, None] - X[None]
    d -= 3.0 * np.round(d / 3.0)
    r = np.sqrt((d**2).sum(-1))
    ref = (m[None] * pt.cubic_spline_kernel(r, h)).sum(1)
    np.testing.assert_allclose(pt.sph_density(X, m, h, box=3.0), ref, rtol=1e-12)


@pytest.mark.parametrize("periodic", [False, True])
def test_sph_density_on_the_smallest_domain(periodic) -> None:
    # exactly three cells per side: 3 (2h) / (2h) must not round down to 2
    for h in np.arange(1, 100) / 100:
        box = 6 * h if periodic else None
        X = np.random.default_rng(0).random((20, 2)) * (box or 0.01 * h)
        d = X[:, None] - X[None]
        if periodic:
            d -= box * np.round(d / box)
        ref = pt.cubic_spline_kernel(np.sqrt((d**2).sum(-1)), h).sum(1)
        np.testing.assert_allclose(pt.sph_density(X, 1.0, h, box=box), ref, rtol=1e-12)


def test_tait_pressure() -> None:
    assert pt.tait_pressure(1.0, 1.0, 10.0) == 0.0
    # c0 is the speed of sound: dp / drho = c0^2 at rho0
    e = 1e-6
    dp = (pt.tait_pressure(1 + e, 1.0, 10.0) - pt.tait_pressure(1 - e, 1.0, 10.0)) / (
        2 * e
    )
    assert dp == pytest.approx(100.0, rel=1e-6)


def test_sph_forces_conserve_momentum() -> None:
    rng = np.random.default_rng(2)
    X = pt.lattice(12, 1.2) + rng.normal(0, 0.01, (144, 2))
    V = rng.normal(0, 0.5, (144, 2))
    m = rng.uniform(0.008, 0.012, 144)
    A, rho, p = pt.sph_forces(X, V, m, 0.13, 1.0, 10.0, alpha=0.5, box=1.2)
    assert np.abs(A).max() > 1.0  # real forces ...
    np.testing.assert_allclose(m @ A, 0, atol=1e-12)  # ... that cancel in pairs
    # gravity only adds g; fixed particles do not move
    fixed = np.arange(144) < 10
    A2, _, _ = pt.sph_forces(X, V, m, 0.13, 1.0, 10.0, alpha=0.5, box=1.2,
                             gravity=(0.0, -1.0), fixed=fixed)  # fmt: skip
    np.testing.assert_allclose(A2[~fixed], A[~fixed] + [0, -1], atol=1e-12)
    assert np.all(A2[fixed] == 0)


def test_dam_break_stays_in_tank_and_spreads() -> None:
    r = pt.dam_break(nx=8, height=2.0, t_end=1.6)
    P = r.positions
    assert np.all(P[..., 0] > -0.05) and np.all(P[..., 0] < 4.05)
    assert np.all(P[..., 1] > -0.05)  # nothing leaks through the floor
    assert np.all(np.diff(r.front) > -1e-3)  # the front only advances
    # front speed of order sqrt(g H), below the Ritter bound 2 sqrt(g H)
    late = r.t > 0.8
    speed = np.polyfit(r.t[late], r.front[late], 1)[0]
    assert 0.5 * np.sqrt(2.0) < speed < 2.0 * np.sqrt(2.0)
    # weakly compressible: density changes of order Mach^2, a few percent
    assert r.max_compression.max() < 0.05
    # potential turns into kinetic energy; viscosity only removes energy
    total = r.kinetic + r.potential
    assert r.potential[-1] < r.potential[0] and r.kinetic[-1] > 0
    assert np.all(np.diff(total) < 1e-3 * total[0])


def test_sph_validation() -> None:
    X = pt.lattice(4, 1.0)
    with pytest.raises(ValueError, match="h"):
        pt.sph_density(X, 1.0, 0.0)
    with pytest.raises(ValueError, match="masses"):
        pt.sph_density(X, -1.0, 0.1)
    with pytest.raises(ValueError, match="box"):
        pt.sph_density(X, 1.0, 0.3, box=1.0)
    with pytest.raises(ValueError, match="alpha"):
        pt.sph_forces(X, np.zeros_like(X), 1.0, 0.1, 1.0, 10.0, alpha=-1)
    with pytest.raises(ValueError, match="masses"):
        pt.sph_density(X, np.ones(3), 0.1)
    with pytest.raises(ValueError, match="fixed"):
        pt.sph_forces(X, np.zeros_like(X), 1.0, 0.1, 1.0, 10.0, fixed=[True])
    with pytest.raises(ValueError):
        pt.dam_break(nx=2)
