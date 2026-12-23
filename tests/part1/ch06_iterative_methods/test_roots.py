"""Tests for numprog.part1.ch06_iterative_methods.roots."""

import math

import numpy as np
import pytest
from scipy.optimize import fsolve

from numprog.part1.ch06_iterative_methods import iterative as itm
from numprog.part1.ch06_iterative_methods import roots as rtm
from numprog.part1.ch06_iterative_methods.roots import (
    bisection,
    broyden,
    estimated_order,
    fixed_point,
    newton,
    newton_fractal,
    newton_system,
    regula_falsi,
    secant,
)

SQRT2 = np.sqrt(2.0)


def f(x):
    return x**2 - 2.0


def df(x):
    return 2 * x


# --- scalar equations ----------------------------------------------------------


def test_all_find_sqrt2() -> None:
    assert bisection(f, 0.0, 2.0).x == pytest.approx(SQRT2, abs=1e-12)
    assert newton(f, df, 1.0).x == pytest.approx(SQRT2, abs=1e-14)
    assert secant(f, 1.0, 2.0).x == pytest.approx(SQRT2, abs=1e-14)


def test_bisection_needs_sign_change() -> None:
    with pytest.raises(ValueError):
        bisection(f, 2.0, 3.0)


@pytest.mark.parametrize("c", [3e13, 7e13, 2e16])
def test_bisection_stops_at_the_float_resolution_of_a_large_root(c) -> None:
    # tol = 1e-12 is below the float spacing at the root (3.6e-12 for 3e13):
    # the bracket ends as two neighbouring floats, which is all one can ask
    root = np.cbrt(c)
    res = bisection(lambda x: x**3 - c, 0.0, 1e6)
    assert res.converged
    assert abs(res.x - root) <= 2 * np.spacing(root)
    # about log2((b - a) / ulp(root)) halvings, not maxiter = 200
    assert len(res.iterates) <= np.ceil(np.log2(1e6 / np.spacing(root))) + 2


def test_bisection_with_zero_tolerance_converges_to_one_ulp() -> None:
    res = bisection(f, 1.0, 2.0, tol=0.0)
    assert res.converged
    assert abs(res.x - SQRT2) <= np.spacing(SQRT2)
    assert len(res.iterates) <= 54  # 52 mantissa bits below [1, 2] plus slack


def _sqrt_or_nan(x):
    return math.sqrt(x) - 0.5 if x >= 0 else math.nan


def test_bisection_rejects_a_nan_endpoint() -> None:
    # f(-1) is NaN: np.sign(nan) != np.sign(f(1)) looked like a sign change
    with pytest.raises(ValueError, match="finite"):
        bisection(_sqrt_or_nan, -1.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        bisection(lambda x: x - 0.25 if x < 1 else math.inf, 0.0, 1.0)


def test_bisection_reports_a_nan_inside_the_bracket_as_failure() -> None:
    # finite at both ends (f(-1) = -1.25, f(1) = 0.75), NaN on (-0.6, 0.1)
    def g(x):
        return math.nan if -0.6 < x < 0.1 else x - 0.25

    res = bisection(g, -1.0, 1.0)
    assert not res.converged
    np.testing.assert_array_equal(res.iterates, [0.0])  # the first midpoint


def test_orders() -> None:
    e_newton = np.abs(newton(f, df, 3.0).iterates - SQRT2)
    e_secant = np.abs(secant(f, 3.0, 2.5).iterates - SQRT2)
    e_bisect = np.abs(bisection(f, 0.0, 3.0).iterates - SQRT2)
    assert estimated_order(e_newton) == pytest.approx(2.0, abs=0.1)
    assert estimated_order(e_secant) == pytest.approx((1 + np.sqrt(5)) / 2, abs=0.15)
    # bisection: the error *bound* halves; the errors themselves are erratic
    widths = 3.0 / 2.0 ** np.arange(1, len(e_bisect) + 1)
    assert (e_bisect <= widths + 1e-15).all()


def test_estimated_order_synthetic() -> None:
    assert estimated_order(10.0 ** -(2.0 ** np.arange(5))) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        estimated_order([1e-1, 1e-2])


def test_fixed_point_linear_rate() -> None:
    res = fixed_point(np.cos, 1.0)
    assert res.converged
    x_star = res.x
    e = np.abs(res.iterates[:-1] - x_star)
    rate = np.median(e[11:30] / e[10:29])
    assert rate == pytest.approx(abs(np.sin(x_star)), abs=0.01)  # |g'(x*)| ~ 0.674


def test_newton_zero_derivative() -> None:
    with pytest.raises(ValueError, match="derivative"):
        newton(f, df, 0.0)


def test_newton_divergence_reported() -> None:
    res = newton(np.arctan, lambda x: 1 / (1 + x**2), 2.0)  # |x0| > 1.39 diverges
    assert not res.converged
    assert np.isfinite(res.iterates[:-1]).all()


@pytest.mark.parametrize(
    "g, dg, x0",
    [
        (math.atan, lambda x: 1 / (1 + x * x), 3.0),
        (np.arctan, lambda x: 1 / (1 + x * x), 3.0),
        (np.tanh, lambda x: 1 / np.cosh(x) ** 2, 1.2),
    ],
)
def test_newton_reports_divergence_when_the_derivative_underflows(g, dg, x0) -> None:
    # far out f' underflows to exactly 0: the step is infinite, the
    # iteration diverges, and that is reported, not raised
    with np.errstate(over="ignore"):
        res = newton(g, dg, x0)
    assert not res.converged
    assert not np.isfinite(res.iterates[-1])
    x = np.abs(res.iterates[1:-1])
    assert np.isfinite(x).all() and np.all(np.diff(x) > 0)  # |x_k| keeps growing


def test_newton_reports_a_horizontal_tangent_after_the_start_as_divergence() -> None:
    # f = x^3 - 3x + 3 from 0: x_1 = 1 exactly, where f' = 0 and f = 1, so
    # the tangent never meets the axis and the next iterate is -inf
    res = newton(lambda x: x**3 - 3 * x + 3, lambda x: 3 * x**2 - 3, 0.0)
    assert not res.converged
    np.testing.assert_array_equal(res.iterates, [0.0, 1.0, -np.inf])
    # at the start itself there is no step at all: that is an input error
    with pytest.raises(ValueError, match="x0"):
        newton(lambda x: x**3 - 3 * x + 3, lambda x: 3 * x**2 - 3, 1.0)


def test_newton_accepts_a_start_on_a_root_with_zero_derivative() -> None:
    # f(x0) = 0 is a root, whatever f'(x0) is (here a double root)
    res = newton(lambda x: x * x, lambda x: 2 * x, 0.0)
    assert res.converged and res.x == 0.0


def test_secant_equal_values() -> None:
    with pytest.raises(ValueError, match="start points"):
        secant(f, -1.0, 1.0)  # f(-1) == f(1)


def test_secant_reports_a_horizontal_secant_after_the_start_as_divergence() -> None:
    # g = (x - 1)(x - 3) from 3.25 and 0: x_2 = 4 exactly, and g(4) = g(0) = 3,
    # so the secant through x_1 and x_2 is horizontal: the next iterate is inf
    def g(x):
        return (x - 1) * (x - 3)

    res = secant(g, 3.25, 0.0)
    assert not res.converged
    np.testing.assert_array_equal(res.iterates[:3], [3.25, 0.0, 4.0])
    assert len(res.iterates) == 4 and not np.isfinite(res.iterates[-1])


@pytest.mark.parametrize("x0, x1", [(2.0, 3.0), (3.0, 4.0), (5.0, 6.0)])
def test_secant_reports_divergence_when_arctan_saturates(x0, x1) -> None:
    # far out arctan rounds to +-pi/2 at two consecutive iterates: reported
    res = secant(math.atan, x0, x1)
    assert not res.converged
    assert not np.isfinite(res.iterates[-1])
    x = np.abs(res.iterates[2:-1])
    assert np.isfinite(x).all() and x.max() > 1e15  # it ran far out first


# --- regula falsi ---------------------------------------------------------------

RF_PROBLEMS = [
    (lambda x: x**3 - 2.0, 0.0, 2.0, 2.0 ** (1 / 3)),
    (lambda x: np.exp(x) - 2.0, -1.0, 3.0, np.log(2.0)),
    (f, 0.0, 3.0, SQRT2),
]


@pytest.mark.parametrize("g, a, b, root", RF_PROBLEMS)
def test_regula_falsi_plain_is_linear_with_a_stuck_endpoint(g, a, b, root) -> None:
    res = regula_falsi(g, a, b)
    assert res.converged
    assert res.x == pytest.approx(root, abs=1e-11)
    e = np.abs(res.iterates - root)
    assert estimated_order(e) == pytest.approx(1.0, abs=0.05)
    # convex and increasing: every chord cuts below the root, b never moves
    assert np.all(res.iterates < root)


@pytest.mark.parametrize("g, a, b, root", RF_PROBLEMS)
def test_regula_falsi_illinois_has_order_cube_root_of_three(g, a, b, root) -> None:
    res = regula_falsi(g, a, b, variant="illinois")
    assert res.converged
    assert res.x == pytest.approx(root, abs=1e-12)
    e = np.abs(res.iterates - root)
    # a cycle of three steps has order 3: measure it on every third iterate
    per_step = [estimated_order(e[p::3]) ** (1 / 3) for p in range(3)]
    assert np.mean(per_step) == pytest.approx(3 ** (1 / 3), abs=0.1)
    assert len(res.iterates) < len(regula_falsi(g, a, b).iterates) / 2


def test_regula_falsi_rejects_a_nan_endpoint() -> None:
    with pytest.raises(ValueError, match="finite"):
        regula_falsi(_sqrt_or_nan, -1.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        regula_falsi(lambda x: x - 0.25 if x < 1 else math.inf, 0.0, 1.0)


@pytest.mark.parametrize("variant", ["plain", "illinois"])
def test_regula_falsi_reports_a_nan_at_a_new_point_as_failure(variant) -> None:
    # finite at the ends (f(-1) = -1.1, f(1) = 0.9); the first cut is
    # c = 1 - 0.9 * 2 / 2 = 0.1, inside the NaN region (-0.6, 0.5)
    def g(x):
        return math.nan if -0.6 < x < 0.5 else x**3 - 0.1

    res = regula_falsi(g, -1.0, 1.0, variant=variant)
    assert not res.converged
    np.testing.assert_allclose(res.iterates, [0.1], rtol=1e-15)


def test_regula_falsi_validation() -> None:
    with pytest.raises(ValueError, match="opposite"):
        regula_falsi(f, 2.0, 3.0)
    with pytest.raises(ValueError, match="variant"):
        regula_falsi(f, 0.0, 2.0, variant="pegasus")
    assert regula_falsi(f, SQRT2 - 1, 2.0).x == pytest.approx(SQRT2)
    assert regula_falsi(lambda x: x, 0.0, 1.0).x == 0.0


# --- systems -------------------------------------------------------------------


def test_newton_system_circle_and_line() -> None:
    def F(v):
        x, y = v
        return np.array([x**2 + y**2 - 4.0, x - y])

    def J(v):
        x, y = v
        return np.array([[2 * x, 2 * y], [1.0, -1.0]])

    res = newton_system(F, J, np.array([1.0, 0.5]))
    assert res.converged
    np.testing.assert_allclose(res.x, [SQRT2, SQRT2], atol=1e-14)
    errors = np.linalg.norm(res.iterates - SQRT2, axis=1)
    assert estimated_order(errors) == pytest.approx(2.0, abs=0.2)


# --- Newton fractal ------------------------------------------------------------

W = np.exp(2j * np.pi / 3)
CUBE_ROOTS = np.array([1.0, W, np.conj(W)])  # exactly conjugate-symmetric


def test_fractal_points_near_roots() -> None:
    basin, its = newton_fractal(CUBE_ROOTS, extent=(0.9, 1.1, -0.1, 0.1), resolution=5)
    assert (basin == 0).all()
    assert (its <= 5).all()


def test_fractal_conjugation_symmetry() -> None:
    # conj(z) runs into conj(root): rows flip (imag axis symmetric), roots 1 <-> 2
    basin, _ = newton_fractal(CUBE_ROOTS, resolution=61)
    perm = np.array([0, 2, 1])
    hit = basin >= 0
    assert hit.mean() > 0.99
    np.testing.assert_array_equal(basin[::-1][hit], perm[basin[hit]])


def test_fractal_handles_zero_derivative() -> None:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        basin, _ = newton_fractal(CUBE_ROOTS, extent=(-1, 1, -1, 1), resolution=3)
    assert basin[1, 1] == -1  # z = 0: p'(0) = 0


# --- damped Newton and Broyden ---------------------------------------------------


def _arctan_system():
    return (
        lambda v: np.arctan(v),
        lambda v: np.array([[1.0 / (1.0 + v[0] ** 2)]]),
    )


def test_damped_newton_converges_where_plain_newton_diverges() -> None:
    F, J = _arctan_system()
    plain = newton_system(F, J, [2.0])
    damped = newton_system(F, J, [2.0], damping="armijo")
    assert not plain.converged
    assert damped.converged
    assert damped.x[0] == pytest.approx(0.0, abs=1e-14)
    # ||F|| decreases monotonically along the damped iterates
    assert np.all(np.diff(np.abs(np.arctan(damped.iterates[:, 0]))) < 0)
    # near the root full steps are accepted: quadratic (here even cubic, since
    # arctan'' (0) = 0) convergence survives
    assert estimated_order(np.abs(damped.iterates[:, 0])) > 1.9


def test_damped_newton_matches_plain_newton_near_the_root() -> None:
    F, J = _arctan_system()
    plain = newton_system(F, J, [0.5])
    damped = newton_system(F, J, [0.5], damping="armijo")
    np.testing.assert_array_equal(plain.iterates, damped.iterates)
    with pytest.raises(ValueError, match="damping"):
        newton_system(F, J, [0.5], damping="wolfe")


@pytest.mark.parametrize("c", [0.0, 0.5, -0.1, 1.0])
def test_newton_system_rejects_armijo_constant_outside_open_half_interval(
    c: float,
) -> None:
    F, J = _arctan_system()
    with pytest.raises(ValueError, match="c must"):
        newton_system(F, J, [0.5], damping="armijo", c=c)


def test_newton_system_rejects_negative_max_halvings() -> None:
    F, J = _arctan_system()
    with pytest.raises(ValueError, match="max_halvings"):
        newton_system(F, J, [0.5], damping="armijo", max_halvings=-1)
    # zero halvings is allowed: then only the full step is tried
    newton_system(F, J, [0.5], damping="armijo", max_halvings=0)


def _circle_line(v):
    x, y = v
    return np.array([x**2 + y**2 - 4.0, x - y])


def test_broyden_is_superlinear() -> None:
    res = broyden(_circle_line, np.array([1.0, 0.5]))
    assert res.converged
    np.testing.assert_allclose(res.x, [SQRT2, SQRT2], atol=1e-14)
    e = np.linalg.norm(res.iterates - SQRT2, axis=1)
    e = e[e > 1e-13]
    ratios = e[1:] / e[:-1]
    assert np.all(np.diff(ratios[-4:]) < 0)  # the contraction factor shrinks
    assert ratios[-1] < 1e-2
    # slower than Newton, faster than linear
    assert 1.2 < estimated_order(e) < 2.0


def test_broyden_with_exact_initial_jacobian_and_linear_systems() -> None:
    rng = np.random.default_rng(1)
    A = rng.standard_normal((4, 4)) + 4 * np.eye(4)
    b = rng.standard_normal(4)
    x_ref = np.linalg.solve(A, b)
    # exact Jacobian of a linear map: Broyden is Newton, one step
    res = broyden(lambda x: A @ x - b, np.zeros(4), J0=A)
    np.testing.assert_allclose(res.iterates[1], x_ref, atol=1e-12)
    # a poor start (identity): Gay's theorem, exact after at most 2d steps
    res = broyden(lambda x: A @ x - b, np.zeros(4), J0=np.eye(4), tol=1e-13)
    assert res.converged
    np.testing.assert_allclose(res.x, x_ref, atol=1e-10)
    assert np.linalg.norm(res.iterates[2 * 4] - x_ref) < 1e-9
    with pytest.raises(ValueError, match="J0"):
        broyden(lambda x: A @ x - b, np.zeros(4), J0=np.eye(3))


def test_bisection_accepts_a_reversed_bracket() -> None:
    res = bisection(lambda x: x * x - 2, 2.0, 0.0)
    assert res.converged
    assert res.x == pytest.approx(np.sqrt(2), abs=1e-10)


def test_armijo_returns_only_tested_steps() -> None:
    """With no acceptable step left, the last *tested* step is returned."""
    from numprog.part1.ch06_iterative_methods.roots import _armijo_halving

    F = lambda x: np.arctan(x)  # noqa: E731
    x = np.array([10.0])
    s = -np.arctan(x) * (1 + x * x)  # Newton step, overshoots far
    for m in (0, 1, 2):
        x_new = _armijo_halving(F, x, F(x), s, 1e-4, m)
        assert x_new[0] == pytest.approx(x[0] + s[0] / 2**m)


# --------------------------------------------------------------------------
# cheaper Newton variants, Banach's conditions, the chaos game
# --------------------------------------------------------------------------


def _ellipse_cubic(v):
    x, y = v
    return np.array([x**2 + 4 * y**2 - 5, y - x**3 + 1])


def _ellipse_cubic_jac(v):
    x, y = v
    return np.array([[2 * x, 8 * y], [-3 * x**2, 1.0]])


ROOT = fsolve(_ellipse_cubic, [1.2, 0.8], xtol=1e-14)
X0 = np.array([1.5, 1.2])


def _errors(res):
    return np.linalg.norm(res.iterates - ROOT, axis=1)


def _counted_jacobian():
    calls = [0]

    def jac(v):
        calls[0] += 1
        return _ellipse_cubic_jac(v)

    return jac, calls


def test_newton_chord_and_shamanskii_reach_the_same_root() -> None:
    assert np.allclose(_ellipse_cubic(ROOT), 0, atol=1e-12)
    for every in (1, 2, 3, None):
        res = newton_system(
            _ellipse_cubic, _ellipse_cubic_jac, X0, jacobian_every=every
        )
        assert res.converged, every
        np.testing.assert_allclose(res.x, ROOT, atol=1e-10)


def test_jacobian_reuse_counts_and_orders() -> None:
    runs = {}
    for every in (1, 3, None):
        jac, calls = _counted_jacobian()
        res = newton_system(
            _ellipse_cubic, jac, X0, tol=1e-14, maxiter=200, jacobian_every=every
        )
        runs[every] = (res, calls[0])
    steps = {k: len(r.iterates) - 1 for k, (r, _) in runs.items()}
    assert runs[1][1] == steps[1]  # one Jacobian per Newton step
    assert runs[None][1] == 1  # the chord method evaluates J once
    assert runs[3][1] == -(-steps[3] // 3)  # every third step
    assert estimated_order(_errors(runs[1][0])) == pytest.approx(2, abs=0.25)
    assert estimated_order(_errors(runs[None][0])) == pytest.approx(1, abs=0.15)
    assert steps[None] > steps[3] > steps[1]
    assert runs[3][1] < runs[1][1]  # fewer Jacobians than Newton


def test_chord_converges_linearly_with_the_predicted_factor() -> None:
    # the chord iteration's error matrix is I - J(x0)^-1 J(x*)
    res = newton_system(
        _ellipse_cubic,
        _ellipse_cubic_jac,
        X0,
        tol=1e-15,
        maxiter=200,
        jacobian_every=None,
    )
    G = np.eye(2) - np.linalg.solve(_ellipse_cubic_jac(X0), _ellipse_cubic_jac(ROOT))
    e = _errors(res)
    k = int(np.argmax(e < 1e-6))
    ratio = (e[k + 6] / e[k]) ** (1 / 6)
    assert ratio == pytest.approx(itm.spectral_radius(G), rel=0.1)


def test_newton_system_checks_the_reuse_argument() -> None:
    with pytest.raises(ValueError, match="jacobian_every"):
        newton_system(_ellipse_cubic, _ellipse_cubic_jac, X0, jacobian_every=0)
    with pytest.raises(ValueError, match="armijo"):
        newton_system(
            _ellipse_cubic, _ellipse_cubic_jac, X0, damping="armijo", jacobian_every=2
        )


@pytest.mark.parametrize("forcing", [0.5, 0.1, 1e-3])
def test_inexact_newton_finds_the_root_for_every_forcing_term(forcing) -> None:
    res = rtm.inexact_newton(_ellipse_cubic, _ellipse_cubic_jac, X0, forcing=forcing)
    assert res.converged
    np.testing.assert_allclose(res.x, ROOT, atol=1e-10)


# -u'' + u^3 = 1 on (0, 1), n = 200: a tridiagonal Jacobian, applied matrix-free
N_SPARSE = 200
H_SPARSE = 1 / (N_SPARSE + 1)


def _F_sparse(u):
    p = np.pad(u, 1)
    return (2 * u - p[:-2] - p[2:]) / H_SPARSE**2 + u**3 - 1


def _J_sparse(u):
    def matvec(v):
        p = np.pad(v, 1)
        return (2 * v - p[:-2] - p[2:]) / H_SPARSE**2 + 3 * u**2 * v

    return itm.LinearOperator(matvec, N_SPARSE, symmetric=True)


def test_inexact_newton_converges_linearly_with_the_forcing_term_as_factor() -> None:
    # GMRES stops at ||J s + F|| <= eta ||F||, so ||F(x_k+1)|| / ||F(x_k)||
    # is about eta (a little less), as long as rounding does not dominate;
    # the 2 x 2 system above cannot show this: GMRES is exact in 2 steps
    steps = {}
    for eta in (0.5, 0.1, 1e-3):
        res = rtm.inexact_newton(
            _F_sparse, _J_sparse, np.zeros(N_SPARSE), forcing=eta, maxiter=100
        )
        assert res.converged
        norms = np.array([np.linalg.norm(_F_sparse(x)) for x in res.iterates])
        above_rounding = norms[1:] > 1e-8 * norms[0]
        ratios = (norms[1:] / norms[:-1])[above_rounding]
        assert len(ratios) >= 2
        assert np.all(ratios <= 1.2 * eta)
        assert 0.5 * eta <= np.median(ratios)  # not faster: the rate is eta's
        steps[eta] = len(res.iterates) - 1
    assert steps[0.5] > steps[0.1] > steps[1e-3]


def test_inexact_newton_on_a_large_sparse_system() -> None:
    n, h = N_SPARSE, H_SPARSE

    def J_dense(u):
        A = (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h**2
        return A + np.diag(3 * u**2)

    res = rtm.inexact_newton(_F_sparse, _J_sparse, np.zeros(n), forcing=1e-6)
    ref = newton_system(_F_sparse, J_dense, np.zeros(n))
    assert res.converged
    np.testing.assert_allclose(res.x, ref.x, atol=1e-9)
    with pytest.raises(ValueError, match="forcing"):
        rtm.inexact_newton(_F_sparse, _J_sparse, np.zeros(n), forcing=1.0)


_X0_COMPLEX = np.array([1.0 + 1e-3j, 0.5])


@pytest.mark.parametrize(
    "call, name",
    [
        (lambda: newton_system(_ellipse_cubic, _ellipse_cubic_jac, _X0_COMPLEX), "x0"),
        (lambda: broyden(_ellipse_cubic, _X0_COMPLEX), "x0"),
        (lambda: broyden(_ellipse_cubic, X0, J0=np.eye(2) * 1j), "J0"),
        (
            lambda: rtm.inexact_newton(_ellipse_cubic, _ellipse_cubic_jac, _X0_COMPLEX),
            "x0",
        ),
    ],
)
def test_systems_solvers_refuse_complex_input(call, name) -> None:
    with pytest.raises(ValueError, match=f"{name} must be real"):
        call()


def test_broyden_inverse_update_gives_the_same_iterates() -> None:
    B0 = _ellipse_cubic_jac(X0)
    a = broyden(_ellipse_cubic, X0, J0=B0)
    b = broyden(_ellipse_cubic, X0, J0=B0, inverse_update=True)
    assert a.converged and b.converged
    k = min(len(a.iterates), len(b.iterates), 6)
    np.testing.assert_allclose(a.iterates[:k], b.iterates[:k], rtol=1e-9)
    np.testing.assert_allclose(b.x, ROOT, atol=1e-10)


def test_sherman_morrison_update_inverts_the_rank_one_update() -> None:
    rng = np.random.default_rng(0)
    B = rng.standard_normal((4, 4)) + 4 * np.eye(4)
    s, y = rng.standard_normal(4), rng.standard_normal(4)
    B1 = B + np.outer(y - B @ s, s) / (s @ s)
    H = np.linalg.inv(B)
    H1 = H + np.outer(s - H @ y, s @ H) / (s @ H @ y)
    np.testing.assert_allclose(H1, np.linalg.inv(B1), atol=1e-10)
    # B1 satisfies the secant equation B1 s = y
    assert np.allclose(B1 @ s, y)


def test_newton_on_a_linear_function_takes_one_step() -> None:
    res = newton(lambda x: 3 * x - 7, lambda x: 3.0, 100.0)
    assert res.iterates[1] == pytest.approx(7 / 3, rel=1e-15)
    A = np.array([[4.0, 1], [2, 3]])
    b = np.array([1.0, 2])
    res2 = newton_system(lambda x: A @ x - b, lambda x: A, [50.0, -20.0])
    np.testing.assert_allclose(res2.iterates[1], np.linalg.solve(A, b), atol=1e-12)


def test_contraction_check_on_an_interval() -> None:
    # g(x) = cos x maps [0, 1] into [cos 1, 1] and |g'| <= sin 1 < 1 there
    chk = rtm.contraction_check(np.cos, 0.0, 1.0, dg=lambda x: -np.sin(x))
    assert chk.self_map and chk.contraction
    assert chk.lipschitz == pytest.approx(np.sin(1.0), rel=1e-12)
    assert chk.image == pytest.approx((np.cos(1.0), 1.0))
    run = fixed_point(np.cos, 1.0, tol=1e-15)
    x_star = run.x
    step0 = run.iterates[1] - run.iterates[0]
    for k in range(1, 15):
        assert abs(run.iterates[k] - x_star) <= chk.a_priori_bound(k, step0) + 1e-15
    # without the derivative: the largest difference quotient
    est = rtm.contraction_check(np.cos, 0.0, 1.0, n=20001)
    assert est.lipschitz == pytest.approx(np.sin(1.0), rel=1e-3)


def test_contraction_check_finds_a_failing_self_map() -> None:
    # g(x) = x^2 / 2 + 1/4: |g'| <= 1/2 on [-1/2, 1/2], but g(0) = 1/4 and
    # g(+-1/2) = 3/8 stay inside, while on [0, 1.5] g(1.5) = 1.375 is
    # inside too but |g'(1.5)| = 1.5 > 1
    def g(x):
        return x**2 / 2 + 0.25

    ok = rtm.contraction_check(g, -0.5, 0.5, dg=lambda x: x)
    assert ok.contraction and ok.lipschitz == pytest.approx(0.5)
    steep = rtm.contraction_check(g, 0.0, 1.5, dg=lambda x: x)
    assert steep.self_map and not steep.contraction
    # a contraction that leaves the interval: g(x) = x / 2 + 1 on [0, 1]
    shifted = rtm.contraction_check(lambda x: x / 2 + 1, 0.0, 1.0, dg=lambda x: 0.5)
    assert shifted.lipschitz == 0.5 and not shifted.self_map
    with pytest.raises(ValueError, match="contraction"):
        shifted.a_priori_bound(3, 1.0)
    with pytest.raises(ValueError, match="a < b"):
        rtm.contraction_check(g, 1.0, 0.0)
    with pytest.raises(ValueError, match="n must"):
        rtm.contraction_check(g, 0.0, 1.0, n=1)


SIERPINSKI = np.array(
    [
        [[0.5, 0, 0], [0, 0.5, 0]],
        [[0.5, 0, 0.5], [0, 0.5, 0]],
        [[0.5, 0, 0.25], [0, 0.5, 0.5]],
    ]
)


def test_chaos_game_lands_on_the_attractor() -> None:
    pts = rtm.chaos_game(SIERPINSKI, n_points=5000, rng=1)
    assert pts.shape == (5000, 2)
    x, y = pts.T
    # inside the big triangle (0, 0), (1, 0), (1/2, 1) ...
    assert np.all(y >= -1e-12) and np.all(y <= 2 * x + 1e-12)
    assert np.all(y <= 2 * (1 - x) + 1e-12)
    # ... but never in the removed middle triangle (1/4, 1/2), (3/4, 1/2), (1/2, 0)
    middle = (y < 0.5 - 1e-9) & (y > 2 * (0.5 - x) + 1e-9) & (y > 2 * (x - 0.5) + 1e-9)
    assert not middle.any()
    # every map is used: points in all three corner copies
    assert (x < 0.5).sum() > 1000 and (x > 0.5).sum() > 1000 and (y > 0.5).sum() > 1000
    np.testing.assert_array_equal(pts, rtm.chaos_game(SIERPINSKI, 5000, rng=1))


def test_chaos_game_default_weights_follow_the_floored_determinants() -> None:
    # w_1 = x / 2 (det 1/4) lands in [0, 5.3], w_2 = x / 20 + (10, 0)
    # (det 1/400, floored to 0.01) in [10, 10.6]: the share of points
    # beyond x = 7 is the probability of w_2, 0.01 / (0.25 + 0.01)
    maps = [[[0.5, 0, 0], [0, 0.5, 0]], [[0.05, 0, 10], [0, 0.05, 0]]]
    n = 20_000
    pts = rtm.chaos_game(maps, n_points=n, rng=3)
    p = 0.01 / 0.26
    share = np.mean(pts[:, 0] > 7)
    assert abs(share - p) <= 3 * np.sqrt(p * (1 - p) / n)


def test_chaos_game_checks_its_maps() -> None:
    with pytest.raises(ValueError, match="shape"):
        rtm.chaos_game(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="contraction"):
        rtm.chaos_game(np.array([[[1.0, 0, 0], [0, 0.5, 0]]]))
    with pytest.raises(ValueError, match="weights"):
        rtm.chaos_game(SIERPINSKI, weights=[1, 1])
    with pytest.raises(ValueError, match="n_points"):
        rtm.chaos_game(SIERPINSKI, n_points=0)
    with pytest.raises(ValueError, match="burn_in"):
        rtm.chaos_game(SIERPINSKI, burn_in=-1)
