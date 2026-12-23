"""Tests for numprog.part2.ch17_flow.flow (chapter 17)."""

import numpy as np
import pytest

from numprog.part2.ch17_flow import flow as fl
from numprog.viz import empirical_order

# --- MAC grid ----------------------------------------------------------------


def test_divergence_of_a_discrete_curl_is_zero() -> None:
    # velocities from a stream function on the corners are exactly
    # divergence-free on the MAC grid (the discrete div curl = 0)
    rng = np.random.default_rng(0)
    N = 9
    psi = rng.standard_normal((N + 1, N + 1))
    u = (psi[1:, :] - psi[:-1, :]) * N  # d psi / dy on vertical faces
    v = -(psi[:, 1:] - psi[:, :-1]) * N  # -d psi / dx on horizontal faces
    np.testing.assert_allclose(fl.divergence(u, v), 0, atol=1e-11)


def test_divergence_is_net_outflow() -> None:
    u = np.zeros((2, 3))
    v = np.zeros((3, 2))
    u[0, 1] = 1.0  # flow from cell (0, 0) into cell (0, 1)
    div = fl.divergence(u, v)
    np.testing.assert_allclose(div, [[2.0, -2.0], [0.0, 0.0]])  # times 1/h = 2
    with pytest.raises(ValueError, match="shape"):
        fl.divergence(np.zeros((2, 2)), v)


def test_stream_function_recovers_streamlines() -> None:
    rng = np.random.default_rng(1)
    N = 8
    psi = np.zeros((N + 1, N + 1))
    psi[1:-1, 1:-1] = rng.standard_normal((N - 1, N - 1))  # zero on the walls
    u = (psi[1:, :] - psi[:-1, :]) * N
    v = -(psi[:, 1:] - psi[:, :-1]) * N
    state = fl.FlowState(u, v, np.zeros((N, N)))
    np.testing.assert_allclose(fl.stream_function(state), psi, atol=1e-12)


def test_checkerboard_is_invisible_to_the_collocated_gradient() -> None:
    p = fl.checkerboard(8)
    gx, gy = fl.central_gradient(p)
    assert np.all(gx == 0) and np.all(gy == 0)
    mx, my = fl.mac_gradient(p)
    assert np.all(np.abs(mx) == 2 * 8) and np.all(np.abs(my) == 2 * 8)


def test_stable_dt_limits() -> None:
    assert fl.stable_dt(100, 0, 0, 0.1, tau=1) == pytest.approx(100 * 0.01 / 4)
    assert fl.stable_dt(1e6, 2.0, 0.5, 0.1, tau=0.5) == pytest.approx(0.5 * 0.05)
    with pytest.raises(ValueError, match="tau"):
        fl.stable_dt(100, 1, 1, 0.1, tau=1.5)


# --- pressure ----------------------------------------------------------------


def test_pressure_operator_is_symmetric_with_constant_null_space() -> None:
    A = fl.pressure_operator(6).to_dense()
    np.testing.assert_array_equal(A, A.T)
    np.testing.assert_allclose(A @ np.ones(36), 0, atol=1e-10)
    eig = np.linalg.eigvalsh(A)
    assert abs(eig[0]) < 1e-10 and eig[1] > 1  # exactly one zero eigenvalue
    np.testing.assert_allclose(np.diag(A), fl.pressure_operator(6).diagonal())


@pytest.mark.parametrize("solver", fl.PRESSURE_SOLVERS)
def test_solve_pressure_matches_dense_least_squares(solver) -> None:
    N = 16
    rng = np.random.default_rng(2)
    f = rng.standard_normal((N, N))
    p, _ = fl.solve_pressure(f, solver, tol=1e-10)
    A = fl.pressure_operator(N).to_dense()
    ref = np.linalg.lstsq(A, (f - f.mean()).ravel(), rcond=None)[0]
    ref -= ref.mean()  # minimum-norm solution has mean zero
    np.testing.assert_allclose(p.ravel(), ref, atol=1e-8 * np.abs(ref).max())
    assert abs(p.mean()) < 1e-12


def test_multigrid_iterations_do_not_grow_but_cg_does() -> None:
    its = {s: [] for s in fl.PRESSURE_SOLVERS}
    for N in (16, 32, 64):
        f = np.random.default_rng(N).standard_normal((N, N))
        for s in fl.PRESSURE_SOLVERS:
            its[s].append(fl.solve_pressure(f, s)[1])
    assert its["cg"][-1] > 3 * its["cg"][0]  # about 2x per refinement
    assert its["multigrid"][-1] <= its["multigrid"][0] + 2
    assert its["pcg_mg"][-1] <= its["pcg_mg"][0] + 1
    assert max(its["pcg_mg"]) <= 15


def test_multigrid_preconditioner_is_symmetric() -> None:
    N = 8
    M = fl.pressure_preconditioner(N)
    P = np.column_stack([M(e) for e in np.eye(N * N)])
    np.testing.assert_allclose(P, P.T, atol=1e-12 * np.abs(P).max())


def test_multigrid_needs_power_of_two() -> None:
    with pytest.raises(ValueError, match="2\\^L"):
        fl.solve_pressure(np.ones((6, 6)), "pcg_mg")
    fl.solve_pressure(np.ones((6, 6)), "cg")  # cg takes any N
    with pytest.raises(ValueError, match="solver"):
        fl.solve_pressure(np.ones((4, 4)), "lu")


@pytest.mark.parametrize("solver", fl.PRESSURE_SOLVERS)
@pytest.mark.parametrize("c", [0.0, 0.1, 0.3, 1.0])
def test_constant_rhs_gives_zero_pressure(solver, c) -> None:
    # the solvable part of a constant is zero, also when its mean is rounded
    p, _ = fl.solve_pressure(np.full((16, 16), c), solver)
    np.testing.assert_allclose(p, 0, atol=1e-14)
    start = np.random.default_rng(0).standard_normal((16, 16))
    p, _ = fl.solve_pressure(np.full((16, 16), c), solver, p0=start)
    assert np.abs(p).max() < 1e-6


def test_discrete_divergence_sums_to_the_net_boundary_flux() -> None:
    rng = np.random.default_rng(9)
    N = 6
    u, v = rng.standard_normal((N, N + 1)), rng.standard_normal((N + 1, N))
    flux = np.sum(u[:, -1] - u[:, 0]) + np.sum(v[-1] - v[0])
    assert fl.divergence(u, v).mean() == pytest.approx(flux / N)
    u[:, [0, -1]] = 0  # a closed box
    v[[0, -1]] = 0
    assert fl.divergence(u, v).mean() == pytest.approx(0, abs=1e-14)


# --- projection and cavity ---------------------------------------------------


@pytest.mark.parametrize("solver", fl.PRESSURE_SOLVERS)
def test_projection_makes_velocity_divergence_free(solver) -> None:
    rng = np.random.default_rng(3)
    N = 16
    state = fl.FlowState(
        np.pad(rng.standard_normal((N, N - 1)), ((0, 0), (1, 1))),  # walls: u = 0
        np.pad(rng.standard_normal((N - 1, N)), ((1, 1), (0, 0))),
        np.zeros((N, N)),
    )
    assert np.max(np.abs(fl.divergence(state.u, state.v))) > 1
    new, info = fl.chorin_projection_step(state, 1e-3, 100, solver=solver, tol=1e-10)
    scale = np.max(np.abs(fl.divergence(*fl.tentative_velocity(
        state.u, state.v, 1e-3, 100))))  # fmt: skip
    assert info.max_divergence <= 1e-8 * scale
    # wall normal velocities are untouched
    assert np.all(new.u[:, [0, -1]] == 0) and np.all(new.v[[0, -1], :] == 0)


def test_tentative_velocity_upwind_flux() -> None:
    # gamma = 1 with a uniform rightward flow and no viscosity effect on a
    # linear profile: donor cell gives the upwind difference u (u_i - u_{i-1}) / h
    N = 8
    x = np.arange(N + 1) / N
    u = np.tile(1 + 0.1 * x, (N, 1))
    u[:, [0, -1]] = 0
    v = np.zeros((N + 1, N))
    F, _ = fl.tentative_velocity(u, v, 1e-3, 1e12, gamma=1.0, lid=0.0)
    U = u[3]  # a row away from the walls in y has the same u above/below
    i = 4
    # flux at faces e, w with upwind (both speeds positive)
    flux_e = ((U[i] + U[i + 1]) / 2) * U[i]
    flux_w = ((U[i - 1] + U[i]) / 2) * U[i - 1]
    expected = U[i] - 1e-3 * (flux_e - flux_w) * N
    # the bottom/top rows see the walls through d(uv)/dy = 0 here (v = 0)
    assert F[3, i] == pytest.approx(expected, rel=1e-12)


def test_cavity_re100_matches_ghia() -> None:
    res = fl.lid_driven_cavity(100, N=32, T=20, steady_tol=1e-3)
    y, u = fl.centerline_u(res.state)
    gy, gu = fl.GHIA_U[100]
    err = np.abs(np.interp(gy, y, u) - gu)
    assert err.max() < 0.04  # a few percent of the lid speed
    assert abs(y[np.argmin(u)] - 0.4531) < 0.1  # height of the strongest return flow
    assert max(s.max_divergence for s in res.steps) < 1e-6
    assert res.kinetic_energy[-1] > 0
    assert 0 < res.pressure_share < 1


def test_safety_factor_one_overshoots_the_lid_speed() -> None:
    # diffusion and convection limits hold one by one, but the terms add up
    peak = {
        tau: max(
            np.abs(state.u).max()
            for _, state in fl.lid_driven_cavity(
                64, N=16, T=3, gamma=1.0, tau=tau, record_every=1
            ).snapshots
        )
        for tau in (0.5, 1.0)
    }
    assert peak[0.5] < 1 < peak[1.0]


def test_cavity_energy_grows_from_rest_then_settles() -> None:
    res = fl.lid_driven_cavity(100, N=16, T=6.0, record_every=50)
    ke = res.kinetic_energy
    assert ke[10] > ke[0] and ke[-1] > ke[len(ke) // 2] * 0.95
    assert len(res.snapshots) >= 2 and res.snapshots[-1][1] is res.state


# --- spectral 2D turbulence --------------------------------------------------


def test_fft2_matches_numpy() -> None:
    a = np.random.default_rng(4).standard_normal((16, 32))
    np.testing.assert_allclose(fl.fft2(a), np.fft.fft2(a), atol=1e-10)
    np.testing.assert_allclose(fl.ifft2(fl.fft2(a)).real, a, atol=1e-12)


def test_velocity_from_vorticity_is_divergence_free_and_consistent() -> None:
    w = fl.random_vorticity(32, 4, rng=5)
    u, v = fl.velocity_from_vorticity(fl.fft2(w))
    N = 32
    k = fl.wavenumbers(N)
    U, V = np.fft.fft2(u), np.fft.fft2(v)
    div = np.fft.ifft2(1j * k[None, :] * U + 1j * k[:, None] * V).real
    curl = np.fft.ifft2(1j * k[None, :] * V - 1j * k[:, None] * U).real
    np.testing.assert_allclose(div, 0, atol=1e-10)
    np.testing.assert_allclose(curl, w, atol=1e-10)
    assert 0.5 * np.mean(u**2 + v**2) == pytest.approx(fl.energy(w), rel=1e-12)


@pytest.mark.parametrize("method", ["rk4", "ifrk4"])
def test_taylor_green_decays_analytically(method) -> None:
    N, k, nu, dt, steps = 32, 2, 0.05, 0.01, 100
    w0 = fl.taylor_green_vorticity(N, k)
    run = fl.vorticity_spectral_run(
        w0, dt, steps, nu, record_every=steps, method=method
    )
    exact = w0 * np.exp(-2 * nu * k * k * dt * steps)
    np.testing.assert_allclose(run.omega[-1], exact, atol=1e-9)


def test_inviscid_run_conserves_energy_and_enstrophy() -> None:
    w = fl.random_vorticity(32, 4, rng=6)
    drift = []
    for dt in (0.04, 0.02):
        run = fl.vorticity_spectral_run(w, dt, round(1 / dt), 0.0, record_every=5)
        drift.append(abs(run.energy[-1] / run.energy[0] - 1))
        assert abs(run.enstrophy[-1] / run.enstrophy[0] - 1) < 1e-3
    assert drift[1] < 1e-5
    assert drift[1] < drift[0] / 8  # RK4: the drift is time-step error


def test_two_thirds_rule_removes_aliases() -> None:
    N = 32
    x = 2 * np.pi * np.arange(N) / N
    a = np.tile(np.cos(10 * x), (N, 1))  # |k| = 10 < N/3
    ah = fl.fft2(a)
    raw = fl.product_spectrum(ah, ah, dealias=False) / N**2
    clean = fl.product_spectrum(ah, ah, dealias=True) / N**2
    # cos^2(10x) = 1/2 + cos(20x)/2, and 20 folds back to 20 - 32 = -12
    assert abs(raw[0, 12]) == pytest.approx(0.25)
    np.testing.assert_allclose(np.abs(clean[0, 1:]), 0, atol=1e-14)
    assert clean[0, 0].real == pytest.approx(0.5)
    mask = fl.dealias_mask(N)
    assert mask[0, 10] and not mask[0, 11]


def test_energy_spectrum_sums_to_energy_and_cascade_fills_small_scales() -> None:
    w = fl.random_vorticity(64, 6, rng=7)
    k, E = fl.energy_spectrum(w)
    assert E.sum() == pytest.approx(fl.energy(w), rel=1e-12)  # all in the 2/3 band
    sel = (k >= 8) & (k <= 18)
    assert empirical_order(k[sel], E[sel]) < -10  # nearly empty small scales
    run = fl.vorticity_spectral_run(w, 0.02, 400, 5e-4, record_every=400)
    k, E = fl.energy_spectrum(run.omega[-1])
    slope = empirical_order(k[sel], E[sel])  # signed log-log slope
    assert -4.5 < slope < -2.5  # near Kraichnan's k^-3
    assert run.energy[-1] < run.energy[0]


def test_random_vorticity_has_its_energy_peak_at_half_k_peak() -> None:
    # E(k) ~ k exp(-2 (k / k_peak)^2), averaged over seeds, peaks at k_peak / 2
    E = sum(
        fl.energy_spectrum(fl.random_vorticity(64, 12, rng=s))[1] for s in range(40)
    )
    k = np.arange(1, E.size + 1)

    def share(lo, hi):  # energy in the shells lo..hi
        return E[(k >= lo) & (k <= hi)].sum() / E.sum()

    # integral of the curve from 0 to K: 1 - exp(-2 (K / k_peak)^2)
    for K in (4, 6, 9, 12):
        assert share(1, K) == pytest.approx(
            1 - np.exp(-2 * ((K + 0.5) / 12) ** 2), abs=0.04
        )
    assert share(5, 7) > share(1, 3) and share(5, 7) > 1.4 * share(11, 13)


def test_dealiased_run_starts_from_the_truncated_field() -> None:
    w = fl.taylor_green_vorticity(32, 12)  # 12 > 32 / 3
    run = fl.vorticity_spectral_run(w, 0.01, 1, 0.0)
    np.testing.assert_allclose(run.omega[0], 0, atol=1e-10)
    run = fl.vorticity_spectral_run(w, 0.01, 1, 0.0, dealias=False)
    np.testing.assert_allclose(run.omega[0], w, atol=1e-10)


def test_smagorinsky_viscosity_and_damping() -> None:
    w = fl.random_vorticity(32, 4, rng=8)
    wh = fl.fft2(w)
    nut = fl.smagorinsky_viscosity(wh, 0.17)
    assert np.all(nut >= 0) and nut.max() > 0
    np.testing.assert_allclose(fl.smagorinsky_viscosity(wh, 0.0), 0)
    plain = fl.vorticity_spectral_run(w, 0.02, 50, 0.0, record_every=50)
    les = fl.vorticity_spectral_run(w, 0.02, 50, 0.0, record_every=50, Cs=0.2)
    assert les.enstrophy[-1] < plain.enstrophy[-1] * 0.99  # the model dissipates
    with pytest.raises(ValueError, match="Cs"):
        fl.smagorinsky_viscosity(wh, -1)


def test_number_of_ffts(monkeypatch) -> None:
    wh = fl.fft2(fl.random_vorticity(16, 4, rng=0))
    calls = []
    # count the 2D transforms, replaced by those of numpy
    monkeypatch.setattr(fl, "fft2", lambda a: calls.append(1) or np.fft.fft2(a))
    monkeypatch.setattr(fl, "ifft2", lambda a: calls.append(1) or np.fft.ifft2(a))
    for call, expected in (
        (lambda: fl.smagorinsky_viscosity(wh), 3),
        (lambda: fl.vorticity_rhs(wh), 5),
        (lambda: fl.vorticity_rhs(wh, Cs=0.17), 10),
    ):
        calls.clear()
        call()
        assert len(calls) == expected


def test_spectral_input_checks() -> None:
    with pytest.raises(ValueError, match="power of two"):
        fl.taylor_green_vorticity(12)
    with pytest.raises(ValueError, match="method"):
        fl.vorticity_spectral_step(np.zeros((8, 8)), 0.1, 0.1, method="euler")
    with pytest.raises(ValueError, match="dt"):
        fl.vorticity_spectral_step(np.zeros((8, 8)), 0.0, 0.1)
    with pytest.raises(ValueError, match="Cs"):
        fl.vorticity_rhs(np.zeros((8, 8)), Cs=-1.0)
    with pytest.raises(ValueError, match="Cs"):
        fl.vorticity_spectral_run(np.zeros((8, 8)), 0.1, 1, 0.1, Cs=-1.0)


def test_stored_re1000_cavity_and_round_trip(tmp_path) -> None:
    stored = fl.load_cavity(1000)
    assert stored.N == 64 and stored.psi.shape == (65, 65)
    gy, gu = fl.GHIA_U[1000]
    assert np.max(np.abs(np.interp(gy, stored.y, stored.u) - gu)) < 0.08
    # psi is zero on the bottom wall (by construction) and nearly so at the lid
    assert np.max(np.abs(stored.psi[[0, -1], :])) < 1e-3
    res = fl.lid_driven_cavity(100, N=8, T=0.5)
    path = tmp_path / "cavity.csv"
    fl.write_cavity(res, 100, 0.9, path)
    text = path.read_text()
    assert text.startswith("# Re=100, N=8, gamma=0.9")
    assert len(text.splitlines()) == 1 + 10 + 9


def test_centerline_ends_with_the_given_lid_speed() -> None:
    state = fl.lid_driven_cavity(10.0, 8, T=0.05, lid=2.0).state
    y, u = fl.centerline_u(state, lid=2.0)
    assert (y[-1], u[-1]) == (1.0, 2.0)
    assert fl.centerline_u(state)[1][-1] == 1.0
