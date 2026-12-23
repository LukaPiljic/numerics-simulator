"""Tests for numprog.part2.ch30_dg_spectral.dg: the Legendre element matrices, the
SSP Runge-Kutta schemes, the order O(h^(p+1)), the energy balance of the upwind and
central fluxes, mass conservation, the CFL limit and the limited Burgers solver."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.polynomial import legendre as npleg

from numprog.part1.ch05_odes import ode
from numprog.part2.ch14_time_integration.time_integration import SSP_RK3
from numprog.part2.ch15_finite_volumes import conservation as cl
from numprog.part2.ch30_dg_spectral import dg
from numprog.viz import empirical_order


def _shifted_sine(t, a=1.0):
    return lambda x: np.sin(2 * np.pi * (x - a * t))


# --------------------------------------------------------------------------
# basis and element matrices
# --------------------------------------------------------------------------


@pytest.mark.parametrize("p", [0, 1, 3, 6])
def test_legendre_basis_matches_numpy(p):
    xi = np.linspace(-1, 1, 11)
    V, dV = dg.legendre_basis(p, xi)
    for j in range(p + 1):
        c = np.zeros(j + 1)
        c[j] = 1
        np.testing.assert_allclose(V[:, j], npleg.legval(xi, c), atol=1e-13)
        np.testing.assert_allclose(
            dV[:, j], npleg.legval(xi, npleg.legder(c)), atol=1e-12
        )


@pytest.mark.parametrize("p", [0, 1, 2, 5])
def test_mass_matrix_is_diagonal_two_over_two_j_plus_one(p):
    expected = np.diag(2.0 / (2 * np.arange(p + 1) + 1))
    np.testing.assert_allclose(dg.dg_mass(p), expected, atol=1e-13)


def test_mass_matrix_p1_entries():
    np.testing.assert_allclose(dg.dg_mass(1), [[2, 0], [0, 2 / 3]], atol=1e-14)


@pytest.mark.parametrize("p", [1, 2, 4])
def test_stiffness_matches_closed_form_and_integration_by_parts(p):
    S = dg.dg_stiffness(p)
    # reference: integrate P_i' P_j exactly with numpy's Legendre series
    ref = np.zeros((p + 1, p + 1))
    for i in range(p + 1):
        for j in range(p + 1):
            ci = np.zeros(i + 1)
            ci[i] = 1
            cj = np.zeros(j + 1)
            cj[j] = 1
            anti = npleg.legint(npleg.legmul(npleg.legder(ci), cj))
            ref[i, j] = npleg.legval(1.0, anti) - npleg.legval(-1.0, anti)
    np.testing.assert_allclose(S, ref, atol=1e-13)
    e = np.ones(p + 1)
    s = (-1.0) ** np.arange(p + 1)
    np.testing.assert_allclose(S + S.T, np.outer(e, e) - np.outer(s, s), atol=1e-13)


def test_invalid_degree_and_K():
    with pytest.raises(ValueError, match="p"):
        dg.dg_mass(-1)
    with pytest.raises(ValueError, match="p"):
        dg.dg_mass(1.5)
    with pytest.raises(ValueError, match="K"):
        dg.dg_advection_1d(1, 1)
    with pytest.raises(ValueError, match="flux"):
        dg.dg_advection_1d(1, 8, flux="nope")
    with pytest.raises(ValueError, match="domain"):
        dg.dg_advection_1d(1, 8, domain=(1, 0))
    with pytest.raises(ValueError, match="cfl"):
        dg.dg_advection_1d(1, 8, cfl=0)
    with pytest.raises(ValueError, match="a must"):
        dg.dg_advection_1d(1, 8, a=0.0)


@pytest.mark.parametrize("solver", [dg.dg_advection_1d, dg.dg_burgers_1d])
@pytest.mark.parametrize("name", ["cfl", "dt"])
@pytest.mark.parametrize("value", [np.inf, np.nan, 0.0, -1.0])
def test_time_step_arguments_must_be_finite_and_positive(solver, name, value):
    with pytest.raises(ValueError, match=name):
        solver(1, 4, **{name: value})


@pytest.mark.parametrize(("numflux", "per_face"), [("rusanov", 2), ("godunov", 3)])
@pytest.mark.parametrize("p", [0, 1, 2, 3])
def test_rhs_evaluates_f_as_often_as_documented(p, numflux, per_face):
    points = []

    def f(u):
        points.append(np.size(u))
        return 0.5 * u**2

    flux = replace(cl.burgers(), f=f)
    K = 6
    dg.dg_rhs(np.ones((K, p + 1)), flux, numflux, 1.0 / K)
    assert sum(points) == K * (p + 1 + (p + 1) // 2 + per_face)


# --------------------------------------------------------------------------
# SSP Runge-Kutta
# --------------------------------------------------------------------------


def test_ssp3_butcher_form_is_the_tableau_of_chapter_14():
    B = dg.SSP3.to_butcher()
    np.testing.assert_allclose(B.A, SSP_RK3.A, atol=1e-15)
    np.testing.assert_allclose(B.b, SSP_RK3.b, atol=1e-15)
    np.testing.assert_allclose(B.c, SSP_RK3.c, atol=1e-15)
    np.testing.assert_allclose(dg.SSP2.to_butcher().A, ode.HEUN.A)


def test_ssp_rk3_stability_function_is_the_cubic_taylor_polynomial():
    z = np.array([-2.5, -1.0 + 1.0j, 1.7j, 0.3])
    expected = 1 + z + z**2 / 2 + z**3 / 6
    np.testing.assert_allclose(ode.stability_function(SSP_RK3, z), expected, atol=1e-14)


def test_shu_osher_step_equals_butcher_step_without_limiter():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((5, 5))
    y = rng.standard_normal(5)
    step = ode.explicit_rk(SSP_RK3)
    for scheme in (dg.SSP1, dg.SSP2, dg.SSP3):
        so = dg.ssp_rk_step(lambda u: A @ u, y, 0.1, scheme)
        bt = ode.explicit_rk(scheme.to_butcher())(lambda t, u: A @ u, 0.0, y, 0.1)
        np.testing.assert_allclose(so, bt, atol=1e-14)
    np.testing.assert_allclose(
        dg.ssp_rk_step(lambda u: A @ u, y, 0.1),
        step(lambda t, u: A @ u, 0.0, y, 0.1),
        atol=1e-14,
    )


@pytest.mark.parametrize("scheme", [dg.SSP1, dg.SSP2, dg.SSP3])
def test_ssp_orders_on_a_linear_ode(scheme):
    errs, hs = [], []
    for n in (20, 40, 80):
        dt = 1.0 / n
        y = np.array([1.0])
        for _ in range(n):
            y = dg.ssp_rk_step(lambda u: -u, y, dt, scheme)
        errs.append(abs(y[0] - np.exp(-1.0)))
        hs.append(dt)
    assert empirical_order(hs, errs) == pytest.approx(scheme.order, abs=0.15)


def test_shu_osher_rejects_non_convex_coefficients():
    with pytest.raises(ValueError, match="sum to 1"):
        dg.ShuOsher([[0.5]], [[1.0]], "bad", 1)
    with pytest.raises(ValueError, match="non-negative"):
        dg.ShuOsher([[1, 0], [1.5, -0.5]], [[1, 0], [0, 1]], "bad", 1)


# --------------------------------------------------------------------------
# advection: order, energy, mass, stability
# --------------------------------------------------------------------------


@pytest.mark.parametrize("p", [0, 1, 2, 3])
def test_upwind_dg_converges_with_order_p_plus_one(p):
    Ks = (32, 64, 128, 256) if p == 0 else (8, 16, 32, 64)
    hs, errs = [], []
    for K in Ks:
        h = 1.0 / K
        # RK3 is third order in time; for p = 3 take dt ~ h^(4/3)
        dt = 0.1 * h ** (4 / 3) if p == 3 else None
        r = dg.dg_advection_1d(p, K, flux="upwind", t_end=0.5, dt=dt)
        hs.append(h)
        errs.append(r.l2_error(_shifted_sine(0.5)))
    assert empirical_order(hs, errs) == pytest.approx(p + 1, abs=0.25)


@pytest.mark.parametrize(("t", "central_order"), [(0.25, 2), (0.5, 2), (0.6, 1)])
def test_central_p1_order_depends_on_the_end_time(t, central_order):
    # the spurious wave of speed -3 is in phase with the solution when 4t is
    # an integer; otherwise it costs one order, which the upwind flux keeps
    Ks = np.array([8, 16, 32, 64])
    for flux, order in (("central", central_order), ("upwind", 2)):
        errs = [
            dg.dg_advection_1d(1, int(K), flux, t_end=t).l2_error(_shifted_sine(t))
            for K in Ks
        ]
        assert empirical_order(1 / Ks, errs) == pytest.approx(order, abs=0.2)


@pytest.mark.parametrize("p", [0, 1, 2])
def test_upwind_operator_is_normal_only_for_p0(p):
    A = dg.dg_advection_operator(p, 8)
    s = np.sqrt(np.kron(np.ones(8), np.diag(dg.dg_mass(p))))
    B = s[:, None] * A / s[None, :]  # the operator in the energy inner product
    commutator = np.linalg.norm(B @ B.T - B.T @ B) / np.linalg.norm(B) ** 2
    assert commutator < 1e-12 if p == 0 else commutator > 0.05


@pytest.mark.parametrize("p", [0, 1, 2, 3])
def test_central_flux_operator_is_skew_in_the_mass_inner_product(p):
    K = 8
    A = dg.dg_advection_operator(p, K, 1.0, "central")
    W = np.kron(np.eye(K), 0.5 / K * dg.dg_mass(p))
    WA = W @ A
    np.testing.assert_allclose(WA + WA.T, 0.0, atol=1e-11 * np.abs(WA).max())


@pytest.mark.parametrize("p", [0, 1, 2, 3])
def test_upwind_flux_operator_is_dissipative(p):
    K = 8
    A = dg.dg_advection_operator(p, K, 1.0, "upwind")
    W = np.kron(np.eye(K), 0.5 / K * dg.dg_mass(p))
    sym = W @ A + (W @ A).T
    ev = np.linalg.eigvalsh(sym)
    assert ev.max() < 1e-10 * np.abs(ev).max()
    assert ev.min() < -1e-3  # strictly dissipative on the jumps


def test_operator_eigenvalues_match_energy_behaviour():
    lam_c = np.linalg.eigvals(dg.dg_advection_operator(2, 12, 1.0, "central"))
    lam_u = np.linalg.eigvals(dg.dg_advection_operator(2, 12, 1.0, "upwind"))
    assert np.max(np.abs(lam_c.real)) < 1e-9 * np.max(np.abs(lam_c))
    assert lam_u.real.max() < 1e-9 and lam_u.real.min() < -1.0


def test_central_energy_drift_comes_only_from_the_time_stepper():
    # semi-discretely conserved: the drift falls like dt^3 (RK3 on the
    # imaginary axis loses |R|^2 - 1 ~ -(dt lambda)^4 / 12 per step)
    drifts, dts = [], []
    for cfl in (0.2, 0.1, 0.05):
        r = dg.dg_advection_1d(1, 8, flux="central", t_end=1.0, cfl=cfl)
        drifts.append(abs(r.energy[-1] - r.energy[0]) / r.energy[0])
        dts.append(r.dt)
    assert empirical_order(dts, drifts) == pytest.approx(3.0, abs=0.4)
    up = dg.dg_advection_1d(1, 8, flux="upwind", t_end=1.0, cfl=0.05)
    loss_up = (up.energy[0] - up.energy[-1]) / up.energy[0]
    assert loss_up > 100 * drifts[-1]


@pytest.mark.parametrize("flux", ["upwind", "central"])
def test_mass_is_conserved_to_round_off(flux):
    def u0(x):
        return np.where((x > 0.2) & (x < 0.5), 1.0, 0.0) + np.sin(2 * np.pi * x) ** 3

    r = dg.dg_advection_1d(3, 20, flux=flux, u0=u0, t_end=0.7)
    assert np.max(np.abs(r.mass - r.mass[0])) < 1e-13


def test_exact_mass_of_the_projection():
    r = dg.dg_advection_1d(2, 10, u0=lambda x: x**2, t_end=0.0)
    assert r.mass[0] == pytest.approx(1 / 3, abs=1e-14)
    assert r.steps == 0


@pytest.mark.parametrize("p", [0, 1, 2, 3])
def test_rule_of_thumb_cfl_is_close_to_the_measured_limit(p):
    limit = dg.dg_cfl_limit(p)
    assert dg.dg_cfl(p) == pytest.approx(1 / (2 * p + 1))
    assert 0.75 < limit / dg.dg_cfl(p) < 1.35
    assert (dg.dg_cfl(p) < limit) == (p <= 2)  # 10 % too large at p = 3
    if p > 0:
        assert dg.dg_cfl_limit(p) < dg.dg_cfl_limit(p - 1)


def test_p0_limit_is_the_rk3_limit_of_first_order_upwind():
    # eigenvalues nu (e^{-i theta} - 1) on a circle; SSP-RK3 stays stable
    # up to nu ~ 1.2563 (computed on a fine circle independent of DG)
    z = np.exp(-1j * np.linspace(0, 2 * np.pi, 20001)) - 1
    lo, hi = 1.0, 1.5
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        R = ode.stability_function(SSP_RK3, mid * z)
        lo, hi = (mid, hi) if np.max(np.abs(R)) <= 1 + 1e-12 else (lo, mid)
    ref = lo
    assert dg.dg_cfl_limit(0, K=48) == pytest.approx(ref, abs=2e-3)


@pytest.mark.parametrize("p", [1, 2, 3])
def test_stable_below_and_unstable_above_the_cfl_limit(p):
    limit = dg.dg_cfl_limit(p)
    stable = dg.dg_advection_1d(p, 16, cfl=0.9 * limit, t_end=3.0)
    # the operator is not normal, so a tiny transient growth is allowed
    assert stable.energy.max() <= 1.001 * stable.energy[0]
    assert stable.energy[-1] < stable.energy[0]
    unstable = dg.dg_advection_1d(p, 16, cfl=1.25 * limit, t_end=3.0)
    assert unstable.energy[-1] > 1e6 * unstable.energy[0]


def test_growth_of_the_spectrum_and_fall_of_the_limit():
    ps = np.arange(1, dg._MAX_DEGREE + 1)
    for flux in ("upwind", "central"):
        radius = [
            np.abs(np.linalg.eigvals(dg.dg_advection_operator(p, 8, 1.0, flux, (0, 8))))
            .max()
            for p in ps
        ]  # fmt: skip
        assert np.all(radius <= 2.0 * (ps + 1) ** 2)
        if flux == "upwind":
            growth = np.polyfit(np.log(ps + 1), np.log(radius), 1)[0]
            assert growth == pytest.approx(1.7, abs=0.05)
    limits = [dg.dg_cfl_limit(p) for p in ps]
    assert -1.75 < np.polyfit(np.log(ps + 1), np.log(limits), 1)[0] < -1.6


@pytest.mark.parametrize("flux", ["upwind", "central"])
@pytest.mark.parametrize("p", [0, 1, 2, 3])
def test_limit_with_24_elements_is_slightly_above_the_fine_grid_limit(p, flux):
    fine = dg.dg_cfl_limit(p, flux, K=96)  # its wavenumbers contain those of 24
    assert fine * (1 - 2e-6) <= dg.dg_cfl_limit(p, flux) <= 1.003 * fine


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_a_complex_pair_leaves_the_stability_region_first(p):
    lam = np.linalg.eigvals(dg.dg_advection_operator(p, 16, 1.0, "upwind", (0, 16)))
    z = 1.001 * dg.dg_cfl_limit(p, K=16) * lam
    R = np.abs(ode.stability_function(SSP_RK3, z))
    assert R.max() > 1 + 1e-9
    assert np.all(np.abs(z[R > 1 + 1e-9].imag) > 0.1)
    assert R[np.argmin(z.real)] < 1


def test_the_slack_decides_the_limit_of_ssp2_but_not_of_ssp3():
    lam = np.linalg.eigvals(dg.dg_advection_operator(3, 48, 1.0, "upwind", (0, 48)))

    def limit(scheme, slack):
        lo, hi = 0.0, 1.0
        while hi - lo > 1e-6 * hi:
            mid = 0.5 * (lo + hi)
            R = ode.stability_function(scheme.to_butcher(), mid * lam)
            lo, hi = (mid, hi) if np.abs(R).max() <= 1 + slack else (lo, mid)
        return lo

    assert limit(dg.SSP2, 1e-9) > 2 * limit(dg.SSP2, 1e-12)
    assert limit(dg.SSP3, 1e-9) == pytest.approx(limit(dg.SSP3, 1e-12), rel=1e-4)


def test_rule_of_thumb_is_unstable_for_high_degree():
    # the limit falls roughly like (p + 1)^-1.7, the rule of thumb like 1/(2p)
    assert 0.8 * dg.dg_cfl(5) > dg.dg_cfl_limit(5)
    assert 0.8 * dg.dg_cfl(4) > dg.dg_cfl_limit(4, "central")
    assert 0.8 * dg.dg_cfl(2) > dg.dg_cfl_limit(2, tableau=dg.SSP2.to_butcher())


@pytest.mark.parametrize(
    ("scheme", "flux"),
    [(dg.SSP3, "upwind"), (dg.SSP3, "central"), (dg.SSP2, "upwind")],
)
def test_default_cfl_stays_below_the_measured_limit(scheme, flux):
    K = 4
    for p in range(dg._MAX_DEGREE + 1):
        limit = dg.dg_cfl_limit(p, flux, scheme.to_butcher())
        r = dg.dg_advection_1d(p, K, flux, t_end=0.5, scheme=scheme)
        assert r.dt * K < 0.8 * limit * (1 + 1e-12)


@pytest.mark.parametrize(
    ("scheme", "flux", "p"),
    [
        (dg.SSP1, "upwind", 1),
        (dg.SSP1, "upwind", 6),
        (dg.SSP1, "central", 0),
        (dg.SSP2, "central", 0),
        (dg.SSP2, "central", 3),
    ],
)
def test_default_cfl_raises_without_a_stable_step(scheme, flux, p):
    # forward Euler on the DG spectrum and Heun on the imaginary axis are
    # unstable for every dt, so there is no default to give
    with pytest.raises(ValueError, match="no stable time step"):
        dg.dg_advection_1d(p, 8, flux, t_end=0.1, scheme=scheme)
    with pytest.raises(ValueError, match="no stable time step"):
        dg.dg_burgers_1d(p, 8, flux=flux, t_end=0.1, scheme=scheme)
    # an explicit step is the caller's choice
    r = dg.dg_advection_1d(p, 8, flux, t_end=0.01, scheme=scheme, cfl=1e-3)
    assert r.steps > 0


def test_ssp1_default_for_p0_is_first_order_upwind():
    r = dg.dg_advection_1d(0, 16, t_end=0.5, scheme=dg.SSP1)
    assert r.dt * 16 == pytest.approx(0.8, rel=1e-2)
    assert np.all(np.diff(r.energy) <= 1e-14)


@pytest.mark.parametrize(("scheme", "p"), [(dg.SSP3, 5), (dg.SSP2, 2)])
def test_default_cfl_is_stable_where_the_rule_of_thumb_is_not(scheme, p):
    r = dg.dg_advection_1d(p, 8, t_end=2.0, scheme=scheme)
    assert r.energy.max() <= r.energy[0] * (1 + 1e-12)
    assert r.energy[-1] < r.energy[0]


def test_result_evaluate_and_sample_agree():
    r = dg.dg_advection_1d(2, 8, t_end=0.25)
    x, u = r.sample(5)
    np.testing.assert_allclose(r.evaluate(x[:, 1:4]), u[:, 1:4], atol=1e-13)
    assert r.cell_means.shape == (8,)
    assert np.max(np.abs(r.evaluate(x) - _shifted_sine(0.25)(x))) < 2e-2


def test_inputs_are_not_modified():
    U = dg.dg_project(np.cos, 2, 6)
    before = U.copy()
    dg.minmod_limiter(U)
    dg.dg_rhs(U, cl.burgers(), "rusanov", 0.1)
    dg.ssp_rk_step(lambda v: -v, U, 0.1, limiter=dg.minmod_limiter)
    np.testing.assert_array_equal(U, before)


# --------------------------------------------------------------------------
# limiter and Burgers
# --------------------------------------------------------------------------


def test_limiter_keeps_smooth_monotone_data_and_means():
    U = dg.dg_project(lambda x: x, 2, 10)  # a monotone ramp (one jump at the wrap)
    L = dg.minmod_limiter(U)
    np.testing.assert_array_equal(L[:, 0], U[:, 0])
    np.testing.assert_allclose(L[2:-2], U[2:-2], atol=1e-15)


def test_limiter_flattens_a_local_extremum():
    U = np.zeros((5, 3))
    U[:, 0] = [0, 0, 1, 0, 0]
    U[2, 1:] = [0.4, -0.2]
    L = dg.minmod_limiter(U)
    assert L[2, 1] == 0 and L[2, 2] == 0
    assert L[2, 0] == 1


@pytest.mark.parametrize("p", [1, 2])
def test_limited_burgers_conserves_mass_and_keeps_means_tvd(p):
    r0 = dg.dg_burgers_1d(p, 64, t_end=0.0)
    lo, hi = r0.cell_means.min(), r0.cell_means.max()
    tv = [cl.total_variation(r0.cell_means)]
    for t in (0.2, 0.4, 0.6):  # the shock forms at t = 1/pi
        r = dg.dg_burgers_1d(p, 64, t_end=t)
        assert np.max(np.abs(r.mass - r.mass[0])) < 1e-13
        assert r.cell_means.min() >= lo - 1e-12
        assert r.cell_means.max() <= hi + 1e-12
        tv.append(cl.total_variation(r.cell_means))
    assert np.all(np.diff(tv) <= 1e-12)


@pytest.mark.parametrize("p", [1, 2, 3])
def test_limited_means_need_a_monotone_flux(p):
    lo, hi = -0.25, 0.75  # range of the default u0
    for flux in ("rusanov", "godunov"):
        m = dg.dg_burgers_1d(p, 20, flux=flux).cell_means
        assert m.min() >= lo - 1e-12 and m.max() <= hi + 1e-12
    m = dg.dg_burgers_1d(p, 20, flux="central").cell_means
    assert m.min() < lo - 0.01 or m.max() > hi + 0.01


def test_unlimited_burgers_oscillates_after_the_shock():
    lim = dg.dg_burgers_1d(2, 64, t_end=0.6)
    raw = dg.dg_burgers_1d(2, 64, t_end=0.6, limiter=False)
    _, u_lim = lim.sample(9)
    _, u_raw = raw.sample(9)
    assert u_raw.max() - u_lim.max() > 0.05


def test_burgers_shock_converges_to_the_riemann_solution():
    # u = 1 on (0.25, 0.5), 0 elsewhere: shock from x = 0.5 with speed 1/2,
    # fan from x = 0.25; exact as long as the two do not interact
    def u0(x):
        return np.where((x > 0.25) & (x < 0.5), 1.0, 0.0)

    t = 0.2

    def exact(x):
        fan = cl.burgers_riemann(0.0, 1.0, x, t, x0=0.25)
        shock = cl.burgers_riemann(1.0, 0.0, x, t, x0=0.5)
        return np.where(x < 0.5, fan, shock)

    errs, hs = [], []
    for K in (32, 64, 128):
        r = dg.dg_burgers_1d(1, K, u0=u0, t_end=t)
        x = (np.arange(4000) + 0.5) / 4000
        errs.append(np.mean(np.abs(r.evaluate(x) - exact(x))))
        hs.append(1 / K)
    assert errs[-1] < errs[0] / 2
    assert 0.5 < empirical_order(hs, errs) < 1.5  # first order at a shock (L1)
