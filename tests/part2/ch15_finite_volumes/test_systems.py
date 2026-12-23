"""Tests for numprog.part2.ch15_finite_volumes.systems: conservation for systems,
eigenvalues, the exact shallow water and Euler Riemann solutions (against SciPy root
finding, Rankine-Hugoniot and Riemann invariants), L1 convergence to them and
positivity of HLL on a dry bed."""

import numpy as np
import pytest
from scipy.optimize import brentq

from numprog.part2.ch15_finite_volumes import conservation as cl
from numprog.part2.ch15_finite_volumes import systems as sy
from numprog.viz import empirical_order

G = 9.81


# --------------------------------------------------------------------------
# Fluxes, eigenvalues, numerical fluxes
# --------------------------------------------------------------------------


def _fd_jacobian(f, U, eps=1e-7):
    m = len(U)
    J = np.empty((m, m))
    for k in range(m):
        e = np.zeros(m)
        e[k] = eps * max(1.0, abs(U[k]))
        J[:, k] = (f((U + e)[:, None])[:, 0] - f((U - e)[:, None])[:, 0]) / (2 * e[k])
    return J


@pytest.mark.parametrize(
    ("flux", "U"),
    [
        (sy.shallow_water(G), np.array([1.7, 0.9])),
        (sy.shallow_water(G), np.array([0.3, -1.1])),
        (sy.euler_gas(1.4), sy.euler_conserved(1.2, 0.4, 2.0)),
        (sy.euler_gas(5 / 3), sy.euler_conserved(0.5, -1.0, 0.3, 5 / 3)),
    ],
)
def test_eigenvalues_match_the_jacobian(flux, U) -> None:
    lam = np.sort(np.linalg.eigvals(_fd_jacobian(flux.f, U)).real)
    np.testing.assert_allclose(flux.eigen(U[:, None])[:, 0], lam, rtol=1e-6, atol=1e-6)
    assert flux.max_speed(U[:, None])[0] == pytest.approx(np.max(np.abs(lam)), rel=1e-6)


def test_shallow_water_speeds_are_u_pm_sqrt_gh() -> None:
    h, u = 2.0, 0.5
    lam = sy.shallow_water(G).eigen(np.array([[h], [h * u]]))[:, 0]
    np.testing.assert_allclose(lam, [u - np.sqrt(G * h), u + np.sqrt(G * h)])


@pytest.mark.parametrize("name", ["Lax-Friedrichs", "Rusanov", "HLL", "Lax-Wendroff"])
def test_numerical_fluxes_are_consistent(name) -> None:
    fl = sy.shallow_water(G)
    U = np.array([[1.0, 2.0, 0.5], [0.3, -1.0, 2.0]])
    F = sy.SYSTEM_FLUXES[name](U, U, fl, 0.01)
    np.testing.assert_allclose(F, fl.f(U), rtol=1e-14, atol=1e-14)


def test_hll_is_upwind_for_supersonic_flow() -> None:
    fl = sy.shallow_water(G)
    UL = np.array([[1.0], [10.0]])  # u = 10 > sqrt(g)
    UR = np.array([[0.8], [8.0]])
    np.testing.assert_array_equal(sy.hll(UL, UR, fl, 0.1), fl.f(UL))
    VL, VR = np.array([[0.8], [-8.0]]), np.array([[1.0], [-10.0]])  # mirrored
    np.testing.assert_array_equal(sy.hll(VL, VR, fl, 0.1), fl.f(VR))


def test_muscl_faces_on_a_system_equals_rowwise() -> None:
    rng = np.random.default_rng(0)
    U = rng.standard_normal((3, 17))
    for boundary in ("periodic", "outflow"):
        L, R = cl.muscl_faces(U, cl.minmod, boundary)
        for k in range(3):
            lk, rk = cl.muscl_faces(U[k], cl.minmod, boundary)
            np.testing.assert_array_equal(L[k], lk)
            np.testing.assert_array_equal(R[k], rk)


# --------------------------------------------------------------------------
# Conservation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("numflux", "limiter"),
    [("HLL", None), ("Rusanov", None), ("Lax-Friedrichs", None), ("HLL", "minmod")],
)
def test_shallow_water_conserves_mass_and_momentum(numflux, limiter) -> None:
    x, dx = cl.cell_centers(0, 1, 120)
    h = 1 + 0.3 * np.exp(-100 * (x - 0.4) ** 2)
    U0 = np.stack([h, 0.2 * np.sin(2 * np.pi * x)])
    r = sy.fv_solve_system(
        U0, dx, [0.05, 0.2], sy.shallow_water(G), numflux, limiter, boundary="periodic"
    )
    for U in r.U:
        np.testing.assert_allclose(
            U.sum(axis=1) * dx, U0.sum(axis=1) * dx, rtol=1e-13, atol=1e-14
        )
    assert r.U.shape == (2, 2, 120)


def test_euler_conserves_mass_momentum_energy() -> None:
    x, dx = cl.cell_centers(0, 1, 100)
    U0 = sy.euler_conserved(
        1 + 0.2 * np.sin(2 * np.pi * x), 0.3, 1 + 0.1 * np.cos(2 * np.pi * x)
    )
    r = sy.fv_solve_system(
        U0, dx, [0.3], sy.euler_gas(), "HLL", "van Leer", boundary="periodic"
    )
    np.testing.assert_allclose(r.U[-1].sum(axis=1), U0.sum(axis=1), rtol=1e-13)


# --------------------------------------------------------------------------
# Exact shallow water Riemann solution
# --------------------------------------------------------------------------


def _sw_phi(h, hl, hr, du):
    def f(h, hK):
        if h <= hK:
            return 2 * (np.sqrt(G * h) - np.sqrt(G * hK))
        return (h - hK) * np.sqrt(0.5 * G * (h + hK) / (h * hK))

    return f(h, hl) + f(h, hr) + du


@pytest.mark.parametrize(("hl", "hr"), [(2.0, 1.0), (1.0, 0.1), (3.0, 2.9)])
def test_dam_break_star_depth_and_shock_jump(hl, hr) -> None:
    hs_ref = brentq(_sw_phi, 1e-9, 10, args=(hl, hr, 0.0), xtol=1e-14)
    us_ref = 2 * (np.sqrt(G * hl) - np.sqrt(G * hs_ref))  # left Riemann invariant
    t = 0.4
    W = sy.dam_break_exact(hl, hr, np.array([us_ref * t]), t)  # inside the star state
    hs, us = W[0, 0], W[1, 0] / W[0, 0]
    assert hs == pytest.approx(hs_ref, rel=1e-12)
    assert us == pytest.approx(us_ref, rel=1e-12)
    # Rankine-Hugoniot across the right shock: s [h] = [hu], s [hu] = [hu^2 + g h^2/2]
    s = hs * us / (hs - hr)
    assert s * hs * us == pytest.approx(
        hs * us**2 + 0.5 * G * (hs**2 - hr**2), rel=1e-10
    )
    # and the shock sits at s t
    W2 = sy.dam_break_exact(hl, hr, np.array([s * t - 1e-9, s * t + 1e-9]), t)
    np.testing.assert_allclose(W2[0], [hs, hr], rtol=1e-12)


def test_dam_break_rarefaction_keeps_left_invariant() -> None:
    hl, hr, t = 2.0, 0.5, 0.3
    x = np.linspace(-0.9 * np.sqrt(G * hl) * t, 0, 200)  # inside the left fan / star
    W = sy.dam_break_exact(hl, hr, x, t)
    u = W[1] / W[0]
    np.testing.assert_allclose(
        u + 2 * np.sqrt(G * W[0]), 2 * np.sqrt(G * hl), rtol=1e-12
    )


def test_dam_break_conserves_mass_and_reduces_to_ritter() -> None:
    hl, t = 1.5, 0.5
    x = np.linspace(-5, 5, 200001)
    for hr in (0.0, 0.4):
        h = sy.dam_break_exact(hl, hr, x, t)[0]
        mass = np.trapezoid(h, x)
        # the trapezoidal rule loses up to dx * jump / 2 at the shock
        assert mass == pytest.approx(5 * hl + 5 * hr, rel=1e-5)
    # Ritter: h = (2 sqrt(g hl) - x/t)^2 / (9 g) for -sqrt(g hl) t < x < 2 sqrt(g hl) t
    c = np.sqrt(G * hl)
    xf = np.linspace(-c * t, 2 * c * t, 50)
    np.testing.assert_allclose(
        sy.dam_break_exact(hl, 0.0, xf, t)[0],
        (2 * c - xf / t) ** 2 / (9 * G),
        atol=1e-13,
    )
    assert sy.dam_break_exact(hl, 0.0, [2.01 * c * t], t)[0, 0] == 0.0


def test_dry_middle_from_receding_flows() -> None:
    h = sy.dam_break_exact(1.0, 1.0, [-1.0, 0.0, 1.0], 0.1, ul=-10.0, ur=10.0)[0]
    assert h[1] == 0.0 and h[0] > 0 and h[2] > 0


# --------------------------------------------------------------------------
# Exact Euler Riemann solution
# --------------------------------------------------------------------------


def test_sod_star_state_matches_root_and_jump_conditions() -> None:
    gam = 1.4
    (rL, uL, pL), (rR, uR, pR) = sy.SOD_LEFT, sy.SOD_RIGHT

    def f(p, r, pK):
        c = np.sqrt(gam * pK / r)
        if p > pK:
            return (p - pK) * np.sqrt(
                2 / ((gam + 1) * r) / (p + (gam - 1) / (gam + 1) * pK)
            )
        return 2 * c / (gam - 1) * ((p / pK) ** ((gam - 1) / (2 * gam)) - 1)

    ps_ref = brentq(
        lambda p: f(p, rL, pL) + f(p, rR, pR) + uR - uL, 1e-6, 1, xtol=1e-15
    )
    t = 0.2
    rho, u, p = sy.euler_primitive(
        sy.euler_riemann_exact(sy.SOD_LEFT, sy.SOD_RIGHT, [0.05, 0.25], t)
    )
    assert p[0] == pytest.approx(ps_ref, rel=1e-12) and p[1] == pytest.approx(
        ps_ref, rel=1e-12
    )
    assert u[0] == pytest.approx(u[1], rel=1e-14)  # u is continuous across the contact
    assert rho[0] > rho[1]  # the density jumps
    # Rankine-Hugoniot across the right shock (mass, momentum, energy)
    W = sy.euler_conserved([rho[1], rR], [u[1], uR], [p[1], pR], gam)
    F = sy.euler_gas(gam).f(W)
    s = (F[0, 0] - F[0, 1]) / (W[0, 0] - W[0, 1])
    np.testing.assert_allclose(s * (W[:, 0] - W[:, 1]), F[:, 0] - F[:, 1], rtol=1e-10)


def test_euler_left_rarefaction_is_isentropic() -> None:
    gam, t = 1.4, 0.2
    x = np.linspace(-0.23, -0.01, 100)  # Sod's left fan runs from -cL t to about -0.014
    rho, u, p = sy.euler_primitive(
        sy.euler_riemann_exact(sy.SOD_LEFT, sy.SOD_RIGHT, x, t)
    )
    np.testing.assert_allclose(p / rho**gam, 1.0, rtol=1e-12)
    c = np.sqrt(gam * p / rho)
    np.testing.assert_allclose(
        u + 2 * c / (gam - 1), 2 * np.sqrt(gam) / (gam - 1), rtol=1e-12
    )


def test_sw_mirrored_dam_break_left_shock_right_fan() -> None:
    hl, hr, t = 0.1, 1.0, 0.4
    hs_ref = brentq(_sw_phi, 1e-9, 10, args=(hl, hr, 0.0), xtol=1e-14)
    us_ref = -2 * (np.sqrt(G * hr) - np.sqrt(G * hs_ref))  # right Riemann invariant
    W = sy.dam_break_exact(hl, hr, np.array([us_ref * t]), t)
    assert W[0, 0] == pytest.approx(hs_ref, rel=1e-12)
    assert W[1, 0] / W[0, 0] == pytest.approx(us_ref, rel=1e-12)
    # Rankine-Hugoniot across the left shock
    s = (hs_ref * us_ref) / (hs_ref - hl)
    assert s * hs_ref * us_ref == pytest.approx(
        hs_ref * us_ref**2 + 0.5 * G * (hs_ref**2 - hl**2), rel=1e-10
    )
    W2 = sy.dam_break_exact(hl, hr, np.array([s * t - 1e-9, s * t + 1e-9]), t)
    np.testing.assert_allclose(W2[0], [hl, hs_ref], rtol=1e-12)
    # u - 2c = -2 sqrt(g hr) through the right fan
    x = np.linspace(0, 0.9 * np.sqrt(G * hr) * t, 100)
    Wf = sy.dam_break_exact(hl, hr, x, t)
    fan = Wf[0] < hr - 1e-12
    assert fan.sum() > 10
    u = Wf[1, fan] / Wf[0, fan]
    np.testing.assert_allclose(
        u - 2 * np.sqrt(G * Wf[0, fan]), -2 * np.sqrt(G * hr), rtol=1e-12
    )


def test_mirrored_sod_right_fan_and_left_shock() -> None:
    gam, t = 1.4, 0.2
    ref = sy.euler_primitive(
        sy.euler_riemann_exact(sy.SOD_LEFT, sy.SOD_RIGHT, [0.05, 0.25], t)
    )
    rho, u, p = sy.euler_primitive(
        sy.euler_riemann_exact(sy.SOD_RIGHT, sy.SOD_LEFT, [-0.25, -0.05], t)
    )
    # the mirror image x -> -x, u -> -u of Sod's solution
    np.testing.assert_allclose(p, ref[2][::-1], rtol=1e-12)
    np.testing.assert_allclose(rho, ref[0][::-1], rtol=1e-12)
    np.testing.assert_allclose(u, -ref[1][::-1], rtol=1e-12)
    x = np.linspace(0.01, 0.23, 100)
    rho, u, p = sy.euler_primitive(
        sy.euler_riemann_exact(sy.SOD_RIGHT, sy.SOD_LEFT, x, t)
    )
    np.testing.assert_allclose(p / rho**gam, 1.0, rtol=1e-12)
    c = np.sqrt(gam * p / rho)
    np.testing.assert_allclose(
        u - 2 * c / (gam - 1), -2 * np.sqrt(gam) / (gam - 1), rtol=1e-12
    )


def test_euler_vacuum_raises() -> None:
    with pytest.raises(ValueError, match="vacuum"):
        sy.euler_riemann_exact((1, -10, 1), (1, 10, 1), [0.0], 0.1)


# --------------------------------------------------------------------------
# Convergence and positivity
# --------------------------------------------------------------------------


def _dam_break_errors(hl, hr, limiter, Ns=(100, 200, 400, 800)):
    hs, errs = [], []
    for N in Ns:
        x, dx = cl.cell_centers(-5, 5, N)
        r = sy.fv_solve_system(
            sy.dam_break_exact(hl, hr, x, 0.0),
            dx,
            [0.5],
            sy.shallow_water(G),
            "HLL",
            limiter,
            cfl=0.45,
            x=x,
        )
        errs.append(cl.l1_error(r.U[-1, 0], sy.dam_break_exact(hl, hr, x, 0.5)[0], dx))
        hs.append(dx)
    return np.array(hs), np.array(errs)


@pytest.mark.parametrize(("hl", "hr"), [(2.0, 1.0), (1.0, 0.1)])
def test_dam_break_l1_convergence(hl, hr) -> None:
    hs, e1 = _dam_break_errors(hl, hr, None)
    _, e2 = _dam_break_errors(hl, hr, "minmod")
    p1, p2 = empirical_order(hs, e1), empirical_order(hs, e2)
    assert 0.6 < p1 < 1.2  # first order (corners of the fan cost a little)
    assert 0.85 < p2 < 1.3 and p2 > p1  # the shock caps MUSCL at about 1
    assert np.all(e2 < 0.6 * e1)


def test_sod_l1_convergence() -> None:
    fe = sy.euler_gas()
    out = {}
    for lim in (None, "van Leer"):
        hs, errs = [], []
        for N in (100, 200, 400, 800):
            x, dx = cl.cell_centers(0, 1, N)
            r = sy.fv_solve_system(
                sy.sod_initial(x), dx, [0.2], fe, "HLL", lim, cfl=0.45, x=x
            )
            exact = sy.euler_riemann_exact(sy.SOD_LEFT, sy.SOD_RIGHT, x, 0.2, x0=0.5)
            errs.append(cl.l1_error(r.U[-1, 0], exact[0], dx))
            hs.append(dx)
        out[lim] = (empirical_order(hs, errs), np.array(errs))
    (p1, e1), (p2, e2) = out[None], out["van Leer"]
    assert 0.5 < p1 < 0.9  # the contact discontinuity drags first order below 1
    assert p2 > p1 and np.all(e2 < 0.5 * e1)


@pytest.mark.parametrize("limiter", [None, "minmod"])
def test_hll_keeps_depth_non_negative_on_dry_bed(limiter) -> None:
    x, dx = cl.cell_centers(-5, 5, 200)
    U0 = sy.dam_break_exact(1.0, 0.0, x, 0.0)
    times = np.linspace(0.05, 0.6, 12)
    r = sy.fv_solve_system(
        U0, dx, times, sy.shallow_water(G), "HLL", limiter, cfl=0.45, x=x
    )
    assert np.all(np.isfinite(r.U))
    assert r.U[:, 0].min() >= -1e-14
    np.testing.assert_allclose(r.U[:, 0].sum(axis=1) * dx, U0[0].sum() * dx, rtol=1e-13)
    # the water front has moved out of the initial dam
    assert np.any(r.U[-1, 0, x > 1.0] > 1e-3)


def test_muscl_leaves_no_film_ahead_of_a_dry_front() -> None:
    # limiting h and hu separately put tiny depths next to finite discharges
    # at the front; hu/h exploded and HLL's dry-front speed u + 2c carried a
    # film of water far ahead (to x = 4.7 at t = 0.3, exact front 1.9).
    # Reconstructing (h, u) keeps |u| bounded by its neighbours.
    x, dx = cl.cell_centers(-5, 5, 200)
    U0 = sy.dam_break_exact(1.0, 0.0, x, 0.0)
    times = np.linspace(0.3, 0.6, 7)
    r = sy.fv_solve_system(U0, dx, times, sy.shallow_water(G), "HLL", "minmod", x=x)
    c0 = np.sqrt(G * 1.0)
    for k, t in enumerate(times):
        h, hu = r.U[k]
        # Ritter's front sits at x = 2 c0 t; beyond it the bed stays dry
        assert np.all(h[x > 2 * c0 * t + 3 * dx] <= 1e-10)
        assert h.min() >= 0.0
        wet = h > 1e-10
        assert np.all(np.abs(hu[wet] / h[wet]) <= 2 * c0)  # exact max speed
    np.testing.assert_allclose(r.U[:, 0].sum(axis=1) * dx, U0[0].sum() * dx, rtol=1e-13)


def test_no_sliver_step_from_the_rounding_of_the_time() -> None:
    x, dx = cl.cell_centers(0, 1, 400)
    U0 = np.stack([np.where(x < 0.5, 1.2, 1.0), np.zeros_like(x)])
    r = sy.fv_solve_system(U0, dx, [1.0], sy.shallow_water(1.0), "Lax-Friedrichs",
                           dt=1 / 800, boundary="periodic")  # fmt: skip
    assert r.steps == 800


def test_fixed_dt_and_errors() -> None:
    fl = sy.shallow_water(G)
    U0 = np.ones((2, 10))
    with pytest.raises(ValueError, match="shape"):
        sy.fv_solve_system(np.ones((3, 10)), 0.1, [0.1], fl)
    with pytest.raises(ValueError, match="numerical_flux"):
        sy.fv_solve_system(U0, 0.1, [0.1], fl, "Godunov")
    with pytest.raises(ValueError, match="limiter"):
        sy.fv_solve_system(U0, 0.1, [0.1], fl, limiter="nope")
    with pytest.raises(ValueError, match="boundary"):
        sy.fv_solve_system(U0, 0.1, [0.1], fl, boundary="wall")
    with pytest.raises(ValueError, match="times"):
        sy.fv_solve_system(U0, 0.1, [0.2, 0.1], fl)
    with pytest.raises(ValueError, match="hl"):
        sy.dam_break_exact(0.0, 0.0, [0.0], 0.1)
    with pytest.raises(ValueError, match="g must"):
        sy.shallow_water(-1.0)
    with pytest.raises(ValueError, match="gamma"):
        sy.euler_gas(1.0)
    r = sy.fv_solve_system(U0, 0.1, [0.0, 0.1], fl, dt=0.01)
    assert r.steps == 10
    np.testing.assert_allclose(r.U[-1], U0)  # a lake at rest stays at rest
