"""Tests for numprog.part2.ch15_finite_volumes.conservation: conservation, orders of
accuracy, the TVD property, exact Riemann solutions, the CFL limit and the modified
equation."""

import numpy as np
import pytest

from numprog.part2.ch15_finite_volumes import conservation as cl
from numprog.viz import empirical_order


def _sine(x):
    return np.sin(2 * np.pi * x)


def _advection_errors(numflux, limiter=None, Ns=(50, 100, 200, 400)):
    fl = cl.advection(1.0)
    errs, hs = [], []
    for N in Ns:
        x, dx = cl.cell_centers(0, 1, N)
        U = cl.cell_averages(_sine, 0, 1, N)
        r = cl.fv_solve(U, dx, [1.0], fl, numflux, limiter=limiter, cfl=0.5, x=x)
        exact = cl.cell_averages(lambda y: _sine(np.mod(y - 1.0, 1)), 0, 1, N)
        errs.append(cl.l1_error(r.U[-1], exact, dx))
        hs.append(dx)
    return hs, errs


@pytest.mark.parametrize(
    ("numflux", "limiter", "order"),
    [
        ("upwind", None, 1.0),
        ("Lax-Friedrichs", None, 1.0),
        ("Lax-Wendroff", None, 2.0),
        ("Rusanov", "van Leer", 2.0),
        ("Godunov", "minmod", 2.0),
    ],
)
def test_orders_on_smooth_data(numflux, limiter, order) -> None:
    hs, errs = _advection_errors(numflux, limiter)
    assert empirical_order(hs, errs) == pytest.approx(order, abs=0.2)


@pytest.mark.parametrize("numflux", list(cl.NUMERICAL_FLUXES))
@pytest.mark.parametrize("flux", [cl.advection(-0.7), cl.burgers(), cl.lwr_traffic()])
def test_mass_is_conserved_with_periodic_boundaries(numflux, flux) -> None:
    x, dx = cl.cell_centers(0, 1, 64)
    u0 = 0.3 + 0.2 * np.sin(2 * np.pi * x) + np.where(x < 0.4, 0.2, 0.0)
    r = cl.fv_solve(u0, dx, [0.2, 0.5], flux, numflux, cfl=0.8)
    np.testing.assert_allclose(r.U.sum(axis=1) * dx, u0.sum() * dx, rtol=1e-13)


def test_upwind_with_cfl_one_is_an_exact_shift_and_beyond_explodes() -> None:
    fl = cl.advection(1.0)
    x, dx = cl.cell_centers(0, 1, 40)
    U = np.where(x < 0.5, 1.0, 0.0)
    r = cl.fv_solve(U, dx, [10 * dx], fl, "upwind", dt=dx)
    np.testing.assert_array_equal(r.U[-1], np.roll(U, 10))
    noisy = U + 1e-3 * np.cos(np.pi * np.arange(40))
    bad = cl.fv_solve(noisy, dx, [100 * 1.2 * dx], fl, "upwind", dt=1.2 * dx)
    assert np.max(np.abs(bad.U[-1])) > 10


def test_no_sliver_step_from_the_rounding_of_the_time() -> None:
    # Lax-Friedrichs averages the neighbours in any step, however small, so one
    # extra step of rounding size would smear the exact shift at CFL 1
    N = 400
    x, dx = cl.cell_centers(0, 1, N)
    sq = np.where((x > 0.2) & (x < 0.5), 1.0, 0.0)
    r = cl.fv_solve(sq, dx, [1.0], cl.advection(1.0), "Lax-Friedrichs", cfl=1.0)
    assert r.steps == N
    np.testing.assert_allclose(r.U[-1], sq, atol=1e-9)
    # an output time between two steps is still hit: 2.5 steps are 3 steps
    r = cl.fv_solve(sq, dx, [2.5 * dx], cl.advection(1.0), "upwind", dt=dx)
    assert r.steps == 3
    centre = lambda u: float(np.sum(x * u) / np.sum(u))  # noqa: E731
    assert centre(r.U[-1]) - centre(sq) == pytest.approx(2.5 * dx, rel=1e-10)


def test_tvd_schemes_do_not_raise_the_variation_and_lax_wendroff_does() -> None:
    fl = cl.advection(1.0)
    x, dx = cl.cell_centers(0, 1, 100)
    sq = np.where((x > 0.2) & (x < 0.5), 1.0, 0.0)
    tv0 = cl.total_variation(sq)
    cases = [("upwind", None), ("Lax-Friedrichs", None)]
    cases += [("Godunov", "minmod"), ("Godunov", "superbee")]
    for numflux, limiter in cases:
        r = cl.fv_solve(sq, dx, [0.1, 0.3], fl, numflux, limiter=limiter, cfl=0.8)
        for u in r.U:
            assert cl.total_variation(u) <= tv0 + 1e-10
            assert u.min() >= -1e-12 and u.max() <= 1 + 1e-12
    lw = cl.fv_solve(sq, dx, [0.3], fl, "Lax-Wendroff", cfl=0.8)
    assert cl.total_variation(lw.U[-1]) > 1.2 * tv0
    assert lw.U[-1].min() < -0.05


@pytest.mark.parametrize(
    ("uL", "uR"), [(1.0, 0.0), (0.0, 1.0), (-0.5, 1.0), (1.0, -0.5)]
)
def test_godunov_converges_to_the_burgers_riemann_solution(uL, uR) -> None:
    errs = []
    for N in (100, 200, 400, 800):
        x, dx = cl.cell_centers(-1, 1, N)
        U = np.where(x < 0, uL, uR)
        r = cl.fv_solve(U, dx, [0.5], cl.burgers(), "Godunov", boundary="outflow", x=x)
        errs.append(cl.l1_error(r.U[-1], cl.burgers_riemann(uL, uR, x, 0.5), dx))
    assert all(b < a for a, b in zip(errs, errs[1:], strict=False))
    assert errs[-1] < 0.01


def test_transonic_rarefaction_has_no_entropy_glitch_with_godunov() -> None:
    # uL < 0 < uR: the fan contains the sonic point u = 0
    x, dx = cl.cell_centers(-1, 1, 400)
    U = np.where(x < 0, -0.5, 1.0)
    r = cl.fv_solve(U, dx, [0.5], cl.burgers(), "Godunov", boundary="outflow", x=x)
    exact = cl.burgers_riemann(-0.5, 1.0, x, 0.5)
    assert np.max(np.abs(r.U[-1] - exact)) < 0.1


def test_burgers_riemann_exact_solution() -> None:
    x = np.linspace(-1, 1, 9)
    shock = cl.burgers_riemann(2.0, 0.0, x, 0.5)  # speed 1: jump at x = 0.5
    np.testing.assert_array_equal(shock, np.where(x < 0.5, 2.0, 0.0))
    fan = cl.burgers_riemann(0.0, 1.0, x, 1.0)
    np.testing.assert_allclose(fan, np.clip(x, 0, 1))


def test_traffic_jam_travels_backwards() -> None:
    # free road (rho = 0.2) running into a queue at a red light (rho = 1)
    x, dx = cl.cell_centers(0, 2, 400)
    rho = np.where(x < 1.0, 0.2, 1.0)
    fl = cl.lwr_traffic()
    r = cl.fv_solve(rho, dx, [0.0, 0.5], fl, "Godunov", boundary="outflow", x=x)
    front0 = x[np.argmax(r.U[0] > 0.6)]
    front1 = x[np.argmax(r.U[1] > 0.6)]
    s = (fl.f(1.0) - fl.f(0.2)) / (1.0 - 0.2)  # Rankine-Hugoniot speed = -0.2
    assert front1 < front0
    assert (front1 - front0) / 0.5 == pytest.approx(s, abs=0.03)


def test_modified_equation_predicts_upwind_damping() -> None:
    a, N, cfl, T = 1.0, 100, 0.5, 1.0
    x, dx = cl.cell_centers(0, 1, N)
    k = 2 * np.pi
    U = cl.cell_averages(_sine, 0, 1, N)
    r = cl.fv_solve(U, dx, [T], cl.advection(a), "upwind", dt=cfl * dx / a, x=x)
    D, _ = cl.modified_equation("upwind", a, dx, cfl * dx / a)
    amp = np.max(np.abs(r.U[-1])) / np.max(np.abs(U))
    assert amp == pytest.approx(np.exp(-D * k * k * T), rel=0.02)
    assert cl.modified_equation("Lax-Wendroff", a, dx, cfl * dx)[1] < 0
    with pytest.raises(ValueError):
        cl.modified_equation("magic", a, dx, dx)


@pytest.mark.parametrize("numflux", ["upwind", "Godunov", "Rusanov"])
@pytest.mark.parametrize(
    ("limiter", "cfl"), [("minmod", 2 / 3), ("superbee", 0.5), ("van Leer", 0.5)]
)
def test_muscl_is_tvd_up_to_the_documented_cfl(numflux, limiter, cfl) -> None:
    x, dx = cl.cell_centers(0, 1, 200)
    u = np.where((x > 0.25) & (x < 0.5), 1.0, 0.0)
    times = cfl * dx * np.arange(201)
    r = cl.fv_solve(u, dx, times, cl.advection(1.0), numflux, limiter, dt=cfl * dx)
    assert r.steps == 200
    assert np.diff([cl.total_variation(v) for v in r.U]).max() < 1e-12


def test_superbee_at_the_default_cfl_creates_oscillations() -> None:
    x, dx = cl.cell_centers(0, 1, 200)
    u = np.where((x > 0.25) & (x < 0.5), 1.0, 0.0)
    times = 0.9 * dx * np.arange(201)
    r = cl.fv_solve(u, dx, times, cl.advection(1.0), limiter="superbee")
    assert max(cl.total_variation(v) for v in r.U) > cl.total_variation(u) + 0.1


def test_limiters() -> None:
    a = np.array([1.0, -1.0, 2.0, 1.0])
    b = np.array([3.0, 1.0, 1.0, 0.0])
    np.testing.assert_array_equal(cl.minmod(a, b), [1.0, 0.0, 1.0, 0.0])
    np.testing.assert_array_equal(cl.superbee(a, b), [2.0, 0.0, 2.0, 0.0])
    np.testing.assert_allclose(cl.van_leer(a, b), [1.5, 0.0, 4 / 3, 0.0])


def test_bad_arguments() -> None:
    with pytest.raises(ValueError):
        cl.fv_solve(np.ones(4), 0.25, [0.5, 0.1], cl.burgers())
    with pytest.raises(ValueError):
        cl.fv_solve(np.ones(4), 0.25, [0.1], cl.burgers(), boundary="wall")
    with pytest.raises(ValueError):
        cl.cell_centers(0, 1, 0)
    with pytest.raises(ValueError, match="numerical_flux"):
        cl.fv_solve(np.ones(4), 0.25, [0.1], cl.burgers(), "nope")
    with pytest.raises(ValueError, match="limiter"):
        cl.fv_solve(np.ones(4), 0.25, [0.1], cl.burgers(), limiter="nope")


def test_average_speed_upwind_keeps_an_entropy_violating_expansion_shock() -> None:
    x, dx = cl.cell_centers(-1, 1, 200)
    U = np.where(x < 0, -1.0, 1.0)
    exact = cl.burgers_riemann(-1.0, 1.0, x, 0.4)  # a fan from -0.4 to 0.4
    up = cl.fv_solve(U, dx, [0.4], cl.burgers(), "upwind", boundary="outflow", x=x)
    np.testing.assert_array_equal(up.U[-1], U)  # nothing moves: wrong solution
    god = cl.fv_solve(U, dx, [0.4], cl.burgers(), "Godunov", boundary="outflow", x=x)
    assert cl.l1_error(god.U[-1], exact, dx) < 0.05 < cl.l1_error(up.U[-1], exact, dx)
