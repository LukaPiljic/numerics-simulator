import numpy as np
import pytest

from numprog.part2.ch17_flow import flow as fl
from numprog.part2.ch17_flow import lbm

# --------------------------------------------------------------------------
# The lattice
# --------------------------------------------------------------------------


def test_d2q9_lattice_is_symmetric_and_isotropic() -> None:
    assert lbm.W.sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(lbm.E[lbm.OPPOSITE], -lbm.E)
    # first moment zero, second moment c_s^2 I, third moment zero
    np.testing.assert_allclose(lbm.W @ lbm.E, 0, atol=1e-15)
    M2 = np.einsum("i,ia,ib->ab", lbm.W, lbm.E, lbm.E)
    np.testing.assert_allclose(M2, np.eye(2) / 3, atol=1e-15)
    M3 = np.einsum("i,ia,ib,ic->abc", lbm.W, lbm.E, lbm.E, lbm.E)
    np.testing.assert_allclose(M3, 0, atol=1e-15)


def test_equilibrium_has_the_moments_of_a_maxwellian() -> None:
    rng = np.random.default_rng(0)
    rho = 1 + 0.1 * rng.random((4, 5))
    ux, uy = 0.1 * rng.normal(size=(2, 4, 5))
    f = lbm.equilibrium(rho, ux, uy)
    r, vx, vy = lbm.moments(f)
    np.testing.assert_allclose(r, rho, rtol=1e-14)
    np.testing.assert_allclose(vx, ux, atol=1e-14)
    np.testing.assert_allclose(vy, uy, atol=1e-14)
    # momentum flux sum e_a e_b f_i = rho / 3 delta_ab + rho u_a u_b
    Pxy = np.einsum("i,i...->...", (lbm.E[:, 0] * lbm.E[:, 1]).astype(float), f)
    Pxx = np.einsum("i,i...->...", (lbm.E[:, 0] ** 2).astype(float), f)
    np.testing.assert_allclose(Pxy, rho * ux * uy, atol=1e-14)
    np.testing.assert_allclose(Pxx, rho / 3 + rho * ux * ux, atol=1e-14)
    # third moment: c_s^2 rho (u_a delta_bc + ...), without rho u_a u_b u_c
    Qxxx = np.einsum("i,i...->...", (lbm.E[:, 0] ** 3).astype(float), f)
    Qxxy = np.einsum("i,i...->...", (lbm.E[:, 0] ** 2 * lbm.E[:, 1]).astype(float), f)
    np.testing.assert_allclose(Qxxx, rho * ux, atol=1e-14)
    np.testing.assert_allclose(Qxxy, rho * uy / 3, atol=1e-14)
    with pytest.raises(ValueError):
        lbm.equilibrium(rho, ux, uy[:2])


def test_collision_conserves_mass_and_momentum() -> None:
    rng = np.random.default_rng(1)
    f = lbm.equilibrium(np.ones((6, 6)), np.zeros((6, 6)), np.zeros((6, 6)))
    f = f * (1 + 0.05 * rng.normal(size=f.shape))  # away from equilibrium
    g = lbm.collide(f, 0.7)
    for a, b in zip(lbm.moments(f), lbm.moments(g), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-14)
    # tau = 1 jumps straight to the equilibrium
    np.testing.assert_allclose(lbm.collide(f, 1.0), lbm.equilibrium(*lbm.moments(f)))
    with pytest.raises(ValueError):
        lbm.collide(f, 0.5)


def test_units_round_trip() -> None:
    assert lbm.viscosity_from_tau(lbm.tau_from_viscosity(0.02)) == pytest.approx(0.02)
    # Re = U N / nu: U = 0.1, N = 32, Re = 100 gives nu = 0.032
    assert lbm.cavity_tau(100, 32, 0.1) == pytest.approx(3 * 0.032 + 0.5)
    with pytest.raises(ValueError):
        lbm.tau_from_viscosity(0.0)


# --------------------------------------------------------------------------
# Streaming and walls
# --------------------------------------------------------------------------


def test_periodic_streaming_moves_each_population_one_cell() -> None:
    f = np.zeros((9, 5, 6))
    f[:, 2, 3] = np.arange(1, 10)
    g = lbm.stream_periodic(f)
    for i, (ex, ey) in enumerate(lbm.E):
        assert g[i, (2 + ey) % 5, (3 + ex) % 6] == i + 1
    assert g.sum() == f.sum()


def test_bounce_back_at_rest_is_exact_and_lid_conserves_mass() -> None:
    rng = np.random.default_rng(2)
    rest = lbm.equilibrium(np.ones((8, 8)), np.zeros((8, 8)), np.zeros((8, 8)))
    # fluid at rest in a closed box stays exactly at rest
    np.testing.assert_allclose(lbm.stream_cavity(rest), rest, atol=1e-15)
    f = rest * (1 + 0.1 * rng.random(rest.shape))
    assert lbm.stream_cavity(f, lid=0.1).sum() == pytest.approx(f.sum(), rel=1e-14)


def test_shear_wave_decays_with_the_predicted_viscosity() -> None:
    for tau in (0.6, 0.8, 1.2):
        amps, nu = lbm.shear_wave_decay(32, tau, 300)
        # monotone decay after a short start-up: the equilibrium start lacks
        # the non-equilibrium part of the populations
        assert np.all(np.diff(amps[10:]) < 0)
        assert nu == pytest.approx(lbm.viscosity_from_tau(tau), rel=0.01)


def test_shear_wave_viscosity_error_is_second_order() -> None:
    # the measured viscosity converges to (tau - 1/2) / 3 like N^-2
    errs = []
    Ns = (8, 16, 32)
    for N in Ns:
        _, nu = lbm.shear_wave_decay(N, 0.9, int(N * N / 8))
        errs.append(abs(nu - lbm.viscosity_from_tau(0.9)))
    slope = np.polyfit(np.log(Ns), np.log(errs), 1)[0]
    assert slope < -1.7


# --------------------------------------------------------------------------
# The cavity
# --------------------------------------------------------------------------


def test_lbm_cavity_re100_matches_ghia_and_conserves_mass() -> None:
    res = lbm.lbm_cavity(100, N=32, T=30, steady_tol=1e-6)
    y, u = lbm.lbm_centerline_u(res)
    gy, gu = fl.GHIA_U[100]
    err = np.abs(np.interp(gy, y, u) - gu)
    assert err.max() < 0.02  # tighter than the projection solver at N = 32
    assert abs(y[np.argmin(u)] - 0.4531) < 0.1
    np.testing.assert_allclose(res.mass, 32 * 32, rtol=1e-12)
    assert res.max_mach < 0.2
    assert res.convective_times > 5  # it ran, and stopped once steady


def test_lbm_cavity_agrees_with_the_projection_solver() -> None:
    a = lbm.lbm_cavity(100, N=16, T=20, steady_tol=1e-6)
    b = fl.lid_driven_cavity(100, N=16, T=20, gamma=0.0, steady_tol=1e-4)
    ya, ua = lbm.lbm_centerline_u(a)
    yb, ub = fl.centerline_u(b.state)
    assert np.max(np.abs(np.interp(yb, ya, ua) - ub)) < 0.05


def test_lbm_cavity_input_checks() -> None:
    with pytest.raises(ValueError):
        lbm.lbm_cavity(100, U=0.5)
    with pytest.raises(ValueError):
        lbm.lbm_cavity(100, N=2)
    with pytest.raises(ValueError):
        lbm.lbm_cavity(1e5, N=8)  # tau = 0.50002: too close to 1/2, unstable


def test_stored_re1000_centerline_and_round_trip(tmp_path) -> None:
    st = lbm.load_centerline(1000)
    assert st.N == 64 and st.y[0] == 0 and st.y[-1] == 1
    gy, gu = fl.GHIA_U[1000]
    lbm_err = np.max(np.abs(np.interp(gy, st.y, st.u) - gu))
    proj = fl.load_cavity(1000)
    proj_err = np.max(np.abs(np.interp(gy, proj.y, proj.u) - gu))
    assert lbm_err < 0.05 and lbm_err < proj_err  # no upwinding in LBM
    res = lbm.lbm_cavity(100, N=8, T=1.0)
    path = tmp_path / "c.csv"
    lbm.write_centerline(res, path)
    assert path.read_text().startswith("# Re=100, N=8, U=0.1, steps=80")


def test_shear_wave_rejects_wave_numbers_the_grid_cannot_carry() -> None:
    for k in (0, 16, 31):  # on 32 nodes, k = 31 looks like k = 1
        with pytest.raises(ValueError, match="k < N/2"):
            lbm.shear_wave(32, 0.01, k)
    with pytest.raises(ValueError, match="k < N/2"):
        lbm.shear_wave_decay(32, 0.8, 20, k=31)
    assert lbm.shear_wave(32, 0.01, 15).shape == (9, 32, 32)
