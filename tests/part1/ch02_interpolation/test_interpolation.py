"""Tests for numprog.part1.ch02_interpolation.interpolation."""

import numpy as np
import pytest
from scipy.interpolate import BSpline, CubicSpline

from numprog.part1.ch02_interpolation.interpolation import (
    aitken_neville,
    barycentric_eval,
    barycentric_weights,
    bezier_curve,
    bspline_basis,
    bspline_eval,
    chebyshev_coefficients,
    chebyshev_eval,
    chebyshev_extrema,
    chebyshev_nodes,
    chebyshev_polynomials,
    cubic_hermite,
    cubic_hermite_basis,
    cubic_spline,
    de_casteljau,
    divided_differences,
    hermite_eval,
    hermite_interp,
    interpolation_error_bound,
    lagrange_eval,
    lebesgue_constant,
    lebesgue_function,
    monomial_eval,
    natural_cubic_spline,
    newton_eval,
    node_polynomial,
    piecewise_linear,
    spline_slopes,
    vandermonde_interp,
    vandermonde_matrix,
)
from numprog.viz import empirical_order

# --- monomial basis ------------------------------------------------------------


def test_vandermonde_matrix_values() -> None:
    V = vandermonde_matrix([2.0, 3.0], degree=2)
    np.testing.assert_array_equal(V, [[1, 2, 4], [1, 3, 9]])
    assert vandermonde_matrix(np.arange(5.0)).shape == (5, 5)


def test_vandermonde_interp_recovers_polynomial() -> None:
    c_true = np.array([1.0, -2.0, 0.5, 3.0])  # 1 - 2x + 0.5x^2 + 3x^3
    x = np.array([-1.0, 0.0, 0.5, 2.0])
    y = monomial_eval(c_true, x)
    np.testing.assert_allclose(vandermonde_interp(x, y), c_true, atol=1e-12)


def test_monomial_eval_horner_matches_numpy() -> None:
    c = np.random.default_rng(10).standard_normal(6)
    x = np.linspace(-2, 2, 11)
    np.testing.assert_allclose(
        monomial_eval(c, x), np.polynomial.polynomial.polyval(x, c)
    )


# --- Lagrange and Newton -------------------------------------------------------


def test_divided_differences_by_hand() -> None:
    # p(x) = x^2 through 0, 1, 3: f[0] = 0, f[0,1] = 1, f[0,1,3] = 1
    np.testing.assert_allclose(
        divided_differences([0.0, 1.0, 3.0], [0.0, 1.0, 9.0]), [0, 1, 1]
    )


def test_all_bases_give_the_same_polynomial() -> None:
    rng = np.random.default_rng(11)
    xn = np.sort(rng.uniform(-1, 1, 8))
    yn = rng.standard_normal(8)
    x = np.linspace(-1, 1, 50)
    p_mono = monomial_eval(vandermonde_interp(xn, yn), x)
    p_lag = lagrange_eval(xn, yn, x)
    p_new = newton_eval(xn, divided_differences(xn, yn), x)
    np.testing.assert_allclose(p_lag, p_mono, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(p_new, p_mono, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("which", ["lagrange", "newton"])
def test_interpolant_hits_nodes(which: str) -> None:
    xn = np.array([-2.0, -0.5, 1.0, 4.0])
    yn = np.array([3.0, -1.0, 2.0, 0.5])
    if which == "lagrange":
        p = lagrange_eval(xn, yn, xn)
    else:
        p = newton_eval(xn, divided_differences(xn, yn), xn)
    np.testing.assert_allclose(p, yn, atol=1e-13)


def test_duplicate_nodes_rejected() -> None:
    calls = [
        lambda: vandermonde_interp([0, 1, 1], [1, 2, 3]),
        lambda: lagrange_eval([0, 1, 1], [1, 2, 3], 0.5),
        lambda: divided_differences([0, 1, 1], [1, 2, 3]),
    ]
    for call in calls:
        with pytest.raises(ValueError):
            call()


def test_evaluators_keep_shape() -> None:
    xn, yn = [0.0, 1.0, 2.0], [1.0, 3.0, 2.0]
    c = divided_differences(xn, yn)
    assert newton_eval(xn, c, 0.5).shape == ()
    assert lagrange_eval(xn, yn, np.zeros((2, 3))).shape == (2, 3)


def test_single_node_is_constant() -> None:
    c = divided_differences([2.0], [7.0])
    np.testing.assert_allclose(newton_eval([2.0], c, [0.0, 5.0]), [7, 7])


# --- Aitken-Neville and Chebyshev nodes ---------------------------------------


def test_neville_equals_lagrange() -> None:
    xn = np.array([0.0, 1.0, 2.5, 4.0])
    yn = np.sin(xn)
    table = aitken_neville(xn, yn, 1.7)
    assert table.shape == (4, 4)
    np.testing.assert_allclose(table[:, 0], yn)
    assert np.isnan(table[0, 1]) and np.isnan(table[1, 3])
    assert table[3, 3] == pytest.approx(float(lagrange_eval(xn, yn, 1.7)), rel=1e-13)
    # column 1 = linear interpolant of neighbouring nodes
    assert table[1, 1] == pytest.approx(yn[0] + (yn[1] - yn[0]) * 1.7)


def test_chebyshev_nodes_are_roots_of_T_n() -> None:
    x = chebyshev_nodes(7)
    assert x.shape == (7,) and np.all(np.diff(x) > 0)
    np.testing.assert_allclose(np.cos(7 * np.arccos(x)), 0, atol=1e-14)
    np.testing.assert_allclose(x, -x[::-1], atol=1e-15)  # symmetric


def test_chebyshev_nodes_interval() -> None:
    x = chebyshev_nodes(5, 2.0, 6.0)
    assert np.all((x > 2) & (x < 6))
    with pytest.raises(ValueError):
        chebyshev_nodes(0)
    with pytest.raises(ValueError):
        chebyshev_nodes(3, 1.0, 1.0)


# --- natural cubic spline ------------------------------------------------------


def _spline_data() -> tuple[np.ndarray, np.ndarray]:
    x = np.array([0.0, 0.5, 1.5, 2.0, 3.5])
    return x, np.cos(x)


def test_spline_hits_nodes_and_is_natural() -> None:
    x, y = _spline_data()
    s = natural_cubic_spline(x, y)
    np.testing.assert_allclose(s(x), y, atol=1e-14)
    np.testing.assert_allclose(s(x[[0, -1]], derivative=2), 0, atol=1e-12)


def test_spline_c2_continuity_at_interior_nodes() -> None:
    x, y = _spline_data()
    s = natural_cubic_spline(x, y)
    a, b, c, d = s.coeffs.T
    h = np.diff(x)[:-1]
    left = [
        a[:-1] + b[:-1] * h + c[:-1] * h**2 + d[:-1] * h**3,
        b[:-1] + 2 * c[:-1] * h + 3 * d[:-1] * h**2,
        2 * c[:-1] + 6 * d[:-1] * h,
    ]
    right = [a[1:], b[1:], 2 * c[1:]]
    for lhs, rhs in zip(left, right, strict=True):
        np.testing.assert_allclose(lhs, rhs, atol=1e-12)


def test_spline_matches_scipy() -> None:
    x, y = _spline_data()
    t = np.linspace(0, 3.5, 101)
    np.testing.assert_allclose(
        natural_cubic_spline(x, y)(t),
        CubicSpline(x, y, bc_type="natural")(t),
        atol=1e-12,
    )


def test_spline_fourth_order_when_f_second_derivative_vanishes_at_ends() -> None:
    # sin(pi x) on [0, 1] has f'' = 0 at both ends, so the natural boundary
    # conditions are exact and the error is O(h^4)
    ns = np.array([8, 16, 32, 64, 128])
    t = np.linspace(0, 1, 2001)
    err = []
    for n in ns:
        xn = np.linspace(0, 1, n + 1)
        s = natural_cubic_spline(xn, np.sin(np.pi * xn))
        err.append(np.max(np.abs(s(t) - np.sin(np.pi * t))))
    assert empirical_order(1.0 / ns, err) == pytest.approx(4.0, abs=0.2)


def test_spline_at_last_node_and_outside() -> None:
    x, y = _spline_data()
    s = natural_cubic_spline(x, y)
    assert float(s(3.5)) == pytest.approx(y[-1], abs=1e-14)
    ref = CubicSpline(x, y, bc_type="natural")
    np.testing.assert_allclose(s([-0.5, 4.0]), ref([-0.5, 4.0]), atol=1e-12)


def test_spline_input_validation() -> None:
    with pytest.raises(ValueError):
        natural_cubic_spline([0.0, 2.0, 1.0], [1, 2, 3])  # not increasing
    with pytest.raises(ValueError):
        natural_cubic_spline([0.0], [1.0])
    with pytest.raises(ValueError):
        natural_cubic_spline([0.0, 1.0], [1.0, 2.0])(0.5, derivative=3)


# --- barycentric form ------------------------------------------------------------


def test_barycentric_matches_lagrange_and_hits_nodes():
    rng = np.random.default_rng(20)
    xn = np.sort(rng.uniform(-1, 1, 9))
    yn = rng.standard_normal(9)
    x = np.linspace(-1, 1, 101)
    np.testing.assert_allclose(
        barycentric_eval(xn, yn, x), lagrange_eval(xn, yn, x), atol=1e-9
    )
    np.testing.assert_array_equal(barycentric_eval(xn, yn, xn), yn)  # exact at nodes
    assert barycentric_eval(xn, yn, 0.3).shape == ()


def test_barycentric_weights_formula():
    xn = np.array([0.0, 1.0, 3.0])
    w = barycentric_weights(xn)
    expected = 1 / np.array([(0 - 1) * (0 - 3), (1 - 0) * (1 - 3), (3 - 0) * (3 - 1)])
    np.testing.assert_allclose(w / w[0], expected / expected[0])
    with pytest.raises(ValueError):
        barycentric_weights([1.0, 1.0])


def test_barycentric_is_stable_for_many_chebyshev_nodes():
    def runge(x):
        return 1 / (1 + 25 * x**2)

    xn = chebyshev_nodes(201)
    x = np.linspace(-1, 1, 1001)
    err = np.max(np.abs(barycentric_eval(xn, runge(xn), x) - runge(x)))
    assert err < 1e-12
    # the weights of 201 nodes would under/overflow without rescaling
    assert np.all(np.isfinite(barycentric_weights(xn)))


def test_barycentric_reuses_weights():
    xn = chebyshev_nodes(7)
    w = barycentric_weights(xn)
    np.testing.assert_allclose(
        barycentric_eval(xn, np.cos(xn), 0.1, weights=w),
        barycentric_eval(xn, np.cos(xn), 0.1),
    )
    with pytest.raises(ValueError):
        barycentric_eval(xn, np.cos(xn), 0.1, weights=w[:-1])


# --- Hermite interpolation ---------------------------------------------------------


def test_hermite_cubic_is_exact():
    # two nodes with value and slope determine a cubic
    def f(x):
        return x**3 - 2 * x

    def df(x):
        return 3 * x**2 - 2

    z, c = hermite_interp([0.0, 2.0], [[f(0), df(0)], [f(2), df(2)]])
    np.testing.assert_array_equal(z, [0, 0, 2, 2])
    x = np.linspace(-1, 3, 50)
    np.testing.assert_allclose(hermite_eval(z, c, x), f(x), atol=1e-12)


def test_hermite_matches_derivatives():
    xn = [0.0, 0.5, 1.0]
    values = [[np.exp(t)] * 3 for t in xn]  # f, f', f'' of exp
    z, c = hermite_interp(xn, values)
    h = 1e-4

    def p(s):
        return float(hermite_eval(z, c, s))

    for t in xn:
        assert p(t) == pytest.approx(np.exp(t), rel=1e-12)
        assert (p(t + h) - p(t - h)) / (2 * h) == pytest.approx(np.exp(t), rel=1e-6)
        second = (p(t + h) - 2 * p(t) + p(t - h)) / h**2
        assert second == pytest.approx(np.exp(t), rel=1e-4)
    # degree 8 polynomial: close to exp on the interval
    x = np.linspace(0, 1, 50)
    assert np.max(np.abs(hermite_eval(z, c, x) - np.exp(x))) < 1e-9


def test_hermite_without_derivatives_is_newton_and_single_node_is_taylor():
    xn = np.array([0.0, 1.0, 2.5, 4.0])
    yn = np.array([1.0, -2.0, 0.5, 3.0])
    z, c = hermite_interp(xn, [[v] for v in yn])
    np.testing.assert_allclose(c, divided_differences(xn, yn))
    # one node with f, f', f'', f''' of sin at 0: Taylor polynomial x - x^3/6
    z, c = hermite_interp([0.0], [[0.0, 1.0, 0.0, -1.0]])
    np.testing.assert_allclose(c, [0, 1, 0, -1 / 6])


def test_hermite_rejects_bad_input():
    with pytest.raises(ValueError):
        hermite_interp([0.0, 0.0], [[1.0], [1.0]])
    with pytest.raises(ValueError):
        hermite_interp([0.0, 1.0], [[1.0]])
    with pytest.raises(ValueError):
        hermite_interp([0.0], [[]])


# --- Bezier curves --------------------------------------------------------------


P_BEZ = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 3.0], [4.0, 0.0]])


def test_bezier_endpoints_and_bernstein_form():
    from math import comb

    t = np.linspace(0, 1, 21)
    curve = bezier_curve(P_BEZ, t)
    np.testing.assert_allclose(curve[0], P_BEZ[0])
    np.testing.assert_allclose(curve[-1], P_BEZ[-1])
    n = len(P_BEZ) - 1
    B = np.array(
        [[comb(n, k) * s**k * (1 - s) ** (n - k) for k in range(n + 1)] for s in t]
    )
    np.testing.assert_allclose(curve, B @ P_BEZ, atol=1e-14)


def test_bezier_tangent_and_convex_hull():
    h = 1e-6
    d0 = (bezier_curve(P_BEZ, [h])[0] - bezier_curve(P_BEZ, [0.0])[0]) / h
    np.testing.assert_allclose(d0, 3 * (P_BEZ[1] - P_BEZ[0]), rtol=1e-4)
    curve = bezier_curve(P_BEZ, np.linspace(0, 1, 200))
    assert np.all(curve >= P_BEZ.min(axis=0) - 1e-12)
    assert np.all(curve <= P_BEZ.max(axis=0) + 1e-12)


def test_de_casteljau_levels():
    levels = de_casteljau(P_BEZ, 0.25)
    assert [len(lv) for lv in levels] == [4, 3, 2, 1]
    np.testing.assert_allclose(levels[0], P_BEZ)
    np.testing.assert_allclose(levels[1][0], 0.75 * P_BEZ[0] + 0.25 * P_BEZ[1])
    np.testing.assert_allclose(levels[-1][0], bezier_curve(P_BEZ, [0.25])[0])
    with pytest.raises(ValueError):
        de_casteljau(np.zeros((0, 2)), 0.5)


# --- spline boundary conditions ------------------------------------------------

_SCIPY_BC = {
    "natural": "natural",
    "clamped": ((1, 0.3), (1, -0.5)),
    "not-a-knot": "not-a-knot",
}


@pytest.mark.parametrize("bc", list(_SCIPY_BC))
def test_cubic_spline_matches_scipy_for_every_bc(bc: str) -> None:
    x = np.sort(np.random.default_rng(1).uniform(0.0, 3.0, 9))
    y = np.cos(2 * x)
    s = cubic_spline(x, y, bc=bc, dydx=(0.3, -0.5))
    ref = CubicSpline(x, y, bc_type=_SCIPY_BC[bc])
    t = np.linspace(-0.2, 3.2, 300)
    for d in range(3):
        np.testing.assert_allclose(s(t, d), ref(t, d), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("m", [2, 3, 4])
def test_not_a_knot_few_nodes_matches_scipy(m: int) -> None:
    x = np.array([0.0, 0.4, 1.5, 2.0])[:m]
    y = np.array([1.0, -1.0, 2.0, 0.5])[:m]
    t = np.linspace(-0.5, 2.5, 50)
    np.testing.assert_allclose(
        cubic_spline(x, y, bc="not-a-knot")(t), CubicSpline(x, y)(t), atol=1e-12
    )


def test_clamped_spline_has_the_prescribed_end_slopes() -> None:
    x = np.array([0.0, 0.5, 1.7, 2.0, 3.0])
    s = cubic_spline(x, x**2, bc="clamped", dydx=(-1.0, 4.0))
    np.testing.assert_allclose(s(x[[0, -1]], 1), [-1.0, 4.0], atol=1e-13)
    np.testing.assert_allclose(s(x), x**2, atol=1e-13)


def test_not_a_knot_reproduces_cubics_exactly() -> None:
    x = np.array([-1.0, -0.3, 0.2, 0.9, 1.4, 2.5])
    c = np.array([0.5, -1.0, 2.0, 0.75])
    s = cubic_spline(x, monomial_eval(c, x), bc="not-a-knot")
    t = np.linspace(-1.5, 3.0, 200)
    np.testing.assert_allclose(s(t), monomial_eval(c, t), atol=1e-11)
    # third derivative 6 d3 is the same on the first two and last two pieces
    d3 = s.coeffs[:, 3]
    assert d3[0] == pytest.approx(d3[1]) and d3[-1] == pytest.approx(d3[-2])


def test_clamped_with_exact_slopes_reproduces_cubics() -> None:
    x = np.linspace(0.0, 2.0, 5)
    c = np.array([1.0, 0.0, -2.0, 1.0])  # p'(x) = -4x + 3x^2
    s = cubic_spline(x, monomial_eval(c, x), bc="clamped", dydx=(0.0, 4.0))
    t = np.linspace(0.0, 2.0, 101)
    np.testing.assert_allclose(s(t), monomial_eval(c, t), atol=1e-12)


@pytest.mark.parametrize(
    ("bc", "order"), [("natural", 2), ("clamped", 4), ("not-a-knot", 4)]
)
def test_spline_orders_by_boundary_condition(bc: str, order: int) -> None:
    # exp has f'' != 0 at both ends, so the natural condition is wrong there
    hs, errs = [], []
    t = np.linspace(0.0, 1.0, 4001)
    for n in (8, 16, 32, 64):
        xn = np.linspace(0.0, 1.0, n + 1)
        s = cubic_spline(xn, np.exp(xn), bc=bc, dydx=(1.0, np.e))
        hs.append(1 / n)
        errs.append(np.max(np.abs(s(t) - np.exp(t))))
    assert empirical_order(hs, errs) == pytest.approx(order, abs=0.2)


def test_natural_error_is_largest_near_the_boundary() -> None:
    xn = np.linspace(0.0, 1.0, 33)
    s = cubic_spline(xn, np.exp(xn))
    t = np.linspace(0.0, 1.0, 2001)
    err = np.abs(s(t) - np.exp(t))
    middle = (t > 0.25) & (t < 0.75)
    assert err[~middle].max() > 100 * err[middle].max()


def test_natural_cubic_spline_is_the_natural_bc() -> None:
    x, y = _spline_data()
    np.testing.assert_array_equal(
        natural_cubic_spline(x, y).coeffs, cubic_spline(x, y).coeffs
    )


def test_cubic_spline_input_validation() -> None:
    with pytest.raises(ValueError, match="bc"):
        cubic_spline([0.0, 1.0], [0.0, 1.0], bc="cyclic")
    with pytest.raises(ValueError, match="y_n == y_0"):
        cubic_spline([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], bc="periodic")
    with pytest.raises(ValueError, match="dydx"):
        cubic_spline([0.0, 1.0], [0.0, 1.0], bc="clamped")
    with pytest.raises(ValueError, match="dydx"):
        cubic_spline([0.0, 1.0], [0.0, 1.0], bc="clamped", dydx=(1.0,))
    with pytest.raises(ValueError, match="increasing"):
        cubic_spline([0.0, 2.0, 1.0], [0.0, 1.0, 2.0], bc="not-a-knot")


def test_cubic_spline_does_not_mutate_inputs() -> None:
    x = np.linspace(0.0, 1.0, 6)
    y = np.sin(x)
    x0, y0 = x.copy(), y.copy()
    for bc in _SCIPY_BC:
        cubic_spline(x, y, bc=bc, dydx=(1.0, 0.5))
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(y, y0)


# --- B-splines -----------------------------------------------------------------

_KNOTS = np.array([0.0, 0.0, 0.0, 0.0, 0.3, 0.5, 0.5, 0.8, 1.0, 1.0, 1.0, 1.0])


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_bspline_eval_matches_scipy(k: int) -> None:
    knots = _KNOTS[3 - k : len(_KNOTS) - 3 + k]  # clamped knots of degree k
    c = np.random.default_rng(k).normal(size=len(knots) - k - 1)
    t = np.linspace(0.0, 1.0, 301)[:-1]
    np.testing.assert_allclose(
        bspline_eval(knots, c, k, t), BSpline(knots, c, k)(t), atol=1e-13
    )


def test_bspline_partition_of_unity_and_non_negativity() -> None:
    t = np.linspace(0.0, 1.0, 501)  # includes the right end
    for k in range(4):
        knots = _KNOTS[3 - k : len(_KNOTS) - 3 + k]
        B = bspline_basis(knots, k, t)
        assert B.shape == (len(t), len(knots) - k - 1)
        np.testing.assert_allclose(B.sum(axis=1), 1.0, atol=1e-14)
        assert B.min() >= 0.0


def test_bspline_support_and_uniform_cubic_values() -> None:
    knots = np.arange(8.0)  # uniform, 4 cubic B-splines
    B = bspline_basis(knots, 3, np.array([1.0, 2.0, 3.0, 4.0, 5.5]))
    # B_{0,3} on [0, 4] has the values 1/6, 2/3, 1/6 at 1, 2, 3
    np.testing.assert_allclose(B[:3, 0], [1 / 6, 2 / 3, 1 / 6], atol=1e-15)
    assert B[3, 0] == 0.0 and B[4, 0] == 0.0 and B[4, 1] == 0.0
    # partition of unity only on the base interval [t_3, t_4]
    np.testing.assert_allclose(
        bspline_basis(knots, 3, np.linspace(3, 4, 7)).sum(1), 1.0
    )


def test_bspline_keeps_shape_and_validates() -> None:
    assert bspline_basis(_KNOTS, 3, 0.4).shape == (8,)
    assert bspline_eval(_KNOTS, np.ones(8), 3, np.zeros((2, 3))).shape == (2, 3)
    with pytest.raises(ValueError, match="coeffs"):
        bspline_eval(_KNOTS, np.ones(7), 3, 0.5)
    with pytest.raises(ValueError, match="non-decreasing"):
        bspline_basis([0.0, 1.0, 0.5, 2.0], 1, 0.5)
    with pytest.raises(ValueError, match="degree"):
        bspline_basis(_KNOTS, -1, 0.5)
    for bad in (3.0, 2.5, True, "3"):
        with pytest.raises(ValueError, match="degree"):
            bspline_basis(_KNOTS, bad, 0.5)
    with pytest.raises(ValueError, match="degree"):
        bspline_eval(_KNOTS, np.ones(8), 3.0, 0.5)
    # NumPy integers are integers
    np.testing.assert_array_equal(
        bspline_basis(_KNOTS, np.int64(3), 0.4), bspline_basis(_KNOTS, 3, 0.4)
    )
    with pytest.raises(ValueError, match="knots"):
        bspline_basis([0.0, 1.0, 2.0], 3, 0.5)


# --- Lebesgue function and constant --------------------------------------------


def test_lebesgue_function_is_sum_of_abs_lagrange_basis() -> None:
    nodes = np.array([-1.0, -0.2, 0.3, 1.0])
    t = np.linspace(-1.0, 1.0, 41)
    eye = np.eye(len(nodes))
    ref = sum(np.abs(lagrange_eval(nodes, eye[j], t)) for j in range(len(nodes)))
    np.testing.assert_allclose(lebesgue_function(nodes, t), ref, rtol=1e-12)
    np.testing.assert_array_equal(lebesgue_function(nodes, nodes), 1.0)


def test_lebesgue_constant_of_two_nodes_is_one_and_validates() -> None:
    assert lebesgue_constant([0.0, 1.0]) == pytest.approx(1.0)
    # three equispaced nodes on [-1, 1]: max of |L_0| + |L_1| + |L_2| is 5/4
    assert lebesgue_constant([-1.0, 0.0, 1.0]) == pytest.approx(1.25, rel=1e-4)
    with pytest.raises(ValueError, match="interval"):
        lebesgue_constant([0.0, 2.0], interval=(0.0, 1.0))
    with pytest.raises(ValueError, match="samples_per_gap"):
        lebesgue_constant([0.0, 1.0], samples_per_gap=1)


def test_lebesgue_constant_grows_exponentially_for_equispaced_nodes() -> None:
    # Lambda_n ~ 2^(n+1) / (e n log n): log(Lambda_n n log n) has slope log 2
    ns = np.arange(10, 41, 5)
    lam = np.array([lebesgue_constant(np.linspace(-1.0, 1.0, n + 1)) for n in ns])
    slope = np.polyfit(ns, np.log(lam * ns * np.log(ns)), 1)[0]
    assert slope == pytest.approx(np.log(2), rel=0.02)
    ratio = lam / (2.0 ** (ns + 1) / (np.e * ns * np.log(ns)))
    assert np.all((ratio > 0.7) & (ratio < 1.2))


def test_lebesgue_constant_grows_logarithmically_for_chebyshev_nodes() -> None:
    # Lambda_n ~ (2/pi) log n + const
    ns = np.array([8, 16, 32, 64, 128, 256])
    lam = [lebesgue_constant(chebyshev_nodes(n + 1), interval=(-1.0, 1.0)) for n in ns]
    slope = np.polyfit(np.log(ns), lam, 1)[0]
    assert slope == pytest.approx(2 / np.pi, rel=0.05)
    assert max(lam) < 5.0


# --- regressions from the Part 1 audit ---


def test_chebyshev_nodes_map_to_interval_exactly() -> None:
    # affine image of the first-kind points: midpoint + half-length * t_j
    expected = 4.0 + 2.0 * np.polynomial.chebyshev.chebpts1(5)
    np.testing.assert_allclose(chebyshev_nodes(5, 2.0, 6.0), expected, atol=1e-14)


@pytest.mark.parametrize("n", [10, 1500, 3000])
def test_barycentric_weights_many_chebyshev_nodes(n: int) -> None:
    x = chebyshev_nodes(n)  # ascending, x_j = -cos((2j + 1) pi / (2n))
    j = np.arange(n)
    # closed form for first-kind points: w_j ~ (-1)^j sin((2j + 1) pi / (2n))
    ref = (-1.0) ** j * np.sin((2 * j + 1) * np.pi / (2 * n))
    with np.errstate(all="raise"):
        w = barycentric_weights(x)
    np.testing.assert_allclose(w / w[0], ref / ref[0], rtol=1e-9, atol=1e-12)
    # a quintic is reproduced exactly, so only roundoff remains
    p = barycentric_eval(x, x**5 - 2 * x, 0.3)
    assert p == pytest.approx(0.3**5 - 0.6, abs=1e-12)


def test_cubic_spline_does_not_alias_inputs() -> None:
    x = np.linspace(0.0, 1.0, 5)
    y = x**3
    ref = CubicSpline(x.copy(), y.copy(), bc_type="natural")(0.3)
    s, s_nat = cubic_spline(x, y), natural_cubic_spline(x, y)
    x += 10.0
    y *= -1.0
    assert s(0.3) == pytest.approx(ref, rel=1e-12)
    assert s_nat(0.3) == pytest.approx(ref, rel=1e-12)


def test_de_casteljau_does_not_alias_control_points() -> None:
    P = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]])
    levels = de_casteljau(P, 0.5)
    levels[0][0, 0] = 99.0
    np.testing.assert_array_equal(P[0], [0.0, 0.0])


# --------------------------------------------------------------------------
# Node polynomial, error bound, Chebyshev extrema
# --------------------------------------------------------------------------


def test_chebyshev_roots_minimise_the_node_polynomial() -> None:
    # omega = T_{n+1} / 2^n for the n + 1 roots of T_{n+1}: max |omega| = 2^-n,
    # far below the equidistant value
    t = np.linspace(-1.0, 1.0, 20001)
    for n_points in (4, 8, 12):
        cheb = np.abs(node_polynomial(chebyshev_nodes(n_points), t)).max()
        equi = np.abs(node_polynomial(np.linspace(-1, 1, n_points), t)).max()
        assert cheb == pytest.approx(2.0 ** (1 - n_points), rel=1e-6)
        assert equi > cheb


def test_error_bound_holds_and_is_attained_for_a_polynomial() -> None:
    nodes = np.array([0.0, 0.4, 1.1, 1.5])
    t = np.linspace(0.0, 1.5, 301)
    # f = sin: every derivative is bounded by 1
    p = lagrange_eval(nodes, np.sin(nodes), t)
    bound = interpolation_error_bound(nodes, t, 1.0)
    assert np.all(np.abs(np.sin(t) - p) <= bound + 1e-15)
    # f = x^4: f'''' = 24 is constant, so the error formula is an equality
    p4 = lagrange_eval(nodes, nodes**4, t)
    np.testing.assert_allclose(
        np.abs(t**4 - p4), interpolation_error_bound(nodes, t, 24.0), atol=1e-12
    )


def test_error_bound_rejects_negative_bound() -> None:
    with pytest.raises(ValueError, match="derivative_bound"):
        interpolation_error_bound([0.0, 1.0], 0.5, -1.0)
    with pytest.raises(ValueError, match="x_nodes"):
        node_polynomial([], 0.5)


def test_chebyshev_extrema_are_where_T_n_is_plus_minus_one() -> None:
    for n_points in (2, 5, 9):
        x = chebyshev_extrema(n_points)
        assert x[0] == -1.0 and x[-1] == 1.0
        assert np.all(np.diff(x) > 0)
        T = np.polynomial.chebyshev.Chebyshev.basis(n_points - 1)(x)
        np.testing.assert_allclose(np.abs(T), 1.0, atol=1e-12)
    y = chebyshev_extrema(7, 2.0, 5.0)
    assert y[0] == 2.0 and y[-1] == 5.0
    with pytest.raises(ValueError, match="n_points"):
        chebyshev_extrema(1)


def test_barycentric_weights_of_chebyshev_extrema_alternate() -> None:
    # closed form: w_j proportional to (-1)^j, halved at both ends
    x = chebyshev_extrema(9)
    w = barycentric_weights(x)
    expected = (-1.0) ** np.arange(9)
    expected[[0, -1]] /= 2
    ratio = w / expected
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-10)


# --------------------------------------------------------------------------
# Chebyshev polynomials and approximation
# --------------------------------------------------------------------------


def test_chebyshev_polynomials_match_numpy_and_cosines() -> None:
    x = np.linspace(-1.0, 1.0, 50)
    T = chebyshev_polynomials(7, x)
    for k in range(8):
        np.testing.assert_allclose(
            T[k], np.polynomial.chebyshev.Chebyshev.basis(k)(x), atol=1e-12
        )
    theta = np.linspace(0.0, np.pi, 9)
    np.testing.assert_allclose(
        chebyshev_polynomials(5, np.cos(theta))[5], np.cos(5 * theta), atol=1e-12
    )
    assert chebyshev_polynomials(0, x).shape == (1, 50)


def test_chebyshev_coefficients_match_numpy_chebinterpolate() -> None:
    c = chebyshev_coefficients(np.exp, 9)
    ref = np.polynomial.chebyshev.chebinterpolate(np.exp, 9)
    np.testing.assert_allclose(c, ref, atol=1e-13)


def test_chebyshev_series_converges_geometrically_and_beats_taylor() -> None:
    # f = 1 / (2 - x): analytic on [-1, 1], Taylor radius 2 around 0
    f = lambda x: 1.0 / (2.0 - x)  # noqa: E731
    t = np.linspace(-1.0, 1.0, 2001)
    errs = []
    for n in (4, 8, 12, 16):
        c = chebyshev_coefficients(f, n)
        errs.append(np.abs(chebyshev_eval(c, t) - f(t)).max())
        taylor = sum(t**k / 2.0 ** (k + 1) for k in range(n + 1))
        assert errs[-1] < np.abs(taylor - f(t)).max()
    # error ratio per degree about 1 / (2 + sqrt 3), the Bernstein ellipse
    rate = (errs[-1] / errs[0]) ** (1 / 12)
    assert rate == pytest.approx(1 / (2 + np.sqrt(3)), rel=0.1)


def test_chebyshev_eval_on_an_interval_and_clenshaw_against_numpy() -> None:
    c = np.array([0.5, -1.0, 0.25, 2.0])
    x = np.linspace(3.0, 7.0, 13)
    t = (2 * x - 10.0) / 4.0
    np.testing.assert_allclose(
        chebyshev_eval(c, x, 3.0, 7.0), np.polynomial.chebyshev.chebval(t, c)
    )
    g = chebyshev_coefficients(np.cos, 12, 3.0, 7.0)
    np.testing.assert_allclose(chebyshev_eval(g, x, 3.0, 7.0), np.cos(x), atol=1e-11)
    with pytest.raises(ValueError, match="coeffs"):
        chebyshev_eval([], 0.0)


# --------------------------------------------------------------------------
# Piecewise interpolation
# --------------------------------------------------------------------------


def test_piecewise_linear_matches_numpy_interp_and_is_second_order() -> None:
    xn = np.sort(np.random.default_rng(3).uniform(0, 4, 12))
    yn = np.cos(xn)
    t = np.linspace(xn[0], xn[-1], 400)
    np.testing.assert_allclose(piecewise_linear(xn, yn, t), np.interp(t, xn, yn))
    hs, errs = [], []
    for n in (8, 16, 32, 64):
        nodes = np.linspace(0.0, 2.0, n + 1)
        tt = np.linspace(0.0, 2.0, 4001)
        errs.append(
            np.abs(piecewise_linear(nodes, np.exp(nodes), tt) - np.exp(tt)).max()
        )
        hs.append(2.0 / n)
    assert empirical_order(np.array(hs), np.array(errs)) == pytest.approx(2.0, abs=0.1)


def test_cubic_hermite_basis_conditions() -> None:
    H = cubic_hermite_basis([0.0, 1.0])
    dt = 1e-6
    dH = (cubic_hermite_basis([dt, 1.0]) - cubic_hermite_basis([0.0, 1.0 - dt])) / dt
    np.testing.assert_allclose(H, [[1, 0], [0, 0], [0, 1], [0, 0]], atol=1e-15)
    np.testing.assert_allclose(dH, [[0, 0], [1, 0], [0, 0], [0, 1]], atol=1e-5)
    # H_0 + H_2 = 1: the constant function
    t = np.linspace(0, 1, 11)
    np.testing.assert_allclose(cubic_hermite_basis(t)[[0, 2]].sum(axis=0), 1.0)


def test_cubic_hermite_reproduces_values_and_slopes() -> None:
    xn = np.array([-1.0, 0.5, 1.0, 2.5])
    s = cubic_hermite(xn, np.sin(xn), np.cos(xn))
    np.testing.assert_allclose(s(xn), np.sin(xn), atol=1e-14)
    np.testing.assert_allclose(s(xn, 1), np.cos(xn), atol=1e-13)
    # a cubic is reproduced exactly
    p = lambda x: 2 * x**3 - x + 1  # noqa: E731
    c = cubic_hermite(xn, p(xn), 6 * xn**2 - 1)
    t = np.linspace(-1, 2.5, 57)
    np.testing.assert_allclose(c(t), p(t), atol=1e-12)
    with pytest.raises(ValueError, match="slopes"):
        cubic_hermite(xn, p(xn), [1.0, 2.0])


# --------------------------------------------------------------------------
# Slope form of the spline, periodic splines
# --------------------------------------------------------------------------


def _uneven_nodes(n: int, seed: int = 0) -> np.ndarray:
    gaps = np.random.default_rng(seed).uniform(0.3, 1.0, n)
    return np.concatenate([[0.0], np.cumsum(gaps)])


@pytest.mark.parametrize("bc", ["natural", "clamped", "periodic"])
def test_slope_form_is_the_same_spline_as_the_moment_form(bc) -> None:
    x = _uneven_nodes(7)
    y = np.sin(2 * np.pi * x / x[-1]) if bc == "periodic" else np.exp(np.sin(x))
    if bc == "periodic":
        y[-1] = y[0]
    dydx = (0.3, -1.2) if bc == "clamped" else None
    from_slopes = cubic_hermite(x, y, spline_slopes(x, y, bc, dydx))
    from_moments = cubic_spline(x, y, bc, dydx)
    t = np.linspace(x[0], x[-1], 501)
    for d in (0, 1, 2):
        np.testing.assert_allclose(from_slopes(t, d), from_moments(t, d), atol=1e-11)


@pytest.mark.parametrize("n_intervals", [1, 2, 3, 4, 9])
def test_periodic_spline_matches_scipy(n_intervals) -> None:
    x = _uneven_nodes(n_intervals, seed=n_intervals)
    y = np.cos(3 * x)
    y[-1] = y[0]
    t = np.linspace(x[0], x[-1], 301)
    ref = CubicSpline(x, y, bc_type="periodic") if n_intervals > 1 else None
    s = cubic_spline(x, y, bc="periodic")
    if ref is None:  # two equal values: the constant
        np.testing.assert_allclose(s(t), y[0])
        return
    for d in (0, 1, 2):
        np.testing.assert_allclose(s(t, d), ref(t, d), atol=1e-10)


def test_periodic_spline_joins_smoothly_and_is_fourth_order() -> None:
    errs, hs = [], []
    for n in (8, 16, 32, 64):
        x = np.linspace(0.0, 2 * np.pi, n + 1)
        y = np.sin(x) + 0.5 * np.cos(2 * x)
        y[-1] = y[0]
        s = cubic_spline(x, y, bc="periodic")
        for d in (0, 1, 2):
            assert s(x[0], d) == pytest.approx(s(x[-1] - 1e-12, d), abs=1e-6)
        t = np.linspace(0, 2 * np.pi, 3001)
        errs.append(np.abs(s(t) - np.sin(t) - 0.5 * np.cos(2 * t)).max())
        hs.append(2 * np.pi / n)
    assert empirical_order(np.array(hs), np.array(errs)) == pytest.approx(4.0, abs=0.2)


def test_equidistant_clamped_slopes_solve_the_one_four_one_system() -> None:
    h = 0.5
    x = np.arange(6) * h
    y = np.array([1.0, -2.0, 0.5, 3.0, 2.0, -1.0])
    s = spline_slopes(x, y, "clamped", (2.0, -3.0))
    lhs = s[:-2] + 4 * s[1:-1] + s[2:]
    np.testing.assert_allclose(lhs, 3 * (y[2:] - y[:-2]) / h)
    assert (s[0], s[-1]) == (2.0, -3.0)


def test_spline_slopes_validation() -> None:
    with pytest.raises(ValueError, match="bc"):
        spline_slopes([0.0, 1.0, 2.0], [0.0, 1.0, 0.0], "not-a-knot")
    with pytest.raises(ValueError, match="dydx"):
        spline_slopes([0.0, 1.0, 2.0], [0.0, 1.0, 0.0], "clamped")
    with pytest.raises(ValueError, match="y_n == y_0"):
        spline_slopes([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], "periodic")
    with pytest.raises(ValueError, match="increasing"):
        spline_slopes([0.0, 2.0, 1.0], [0.0, 1.0, 0.0])


def test_periodic_accepts_rounding_in_closing_value() -> None:
    # sin(2 pi) is about -2.4e-16, not 0: the period still closes
    x = np.linspace(0.0, 1.0, 7)
    y = np.sin(2 * np.pi * x)
    y_before = y.copy()
    s = cubic_spline(x, y, bc="periodic")
    t = np.array([0.0, 1.0])
    for k in range(3):
        a, b = s(t, derivative=k)
        assert a == pytest.approx(b, abs=1e-12)
    np.testing.assert_allclose(spline_slopes(x, y, "periodic")[[0, -1]], s(t, 1))
    np.testing.assert_array_equal(y, y_before)  # inputs are not modified


# --- regressions from the public-release audit -----------------------------------

_COMPLEX_CALLS = {
    "barycentric_eval": lambda: barycentric_eval([0, 1], np.array([0, 1 + 1j]), 0.5),
    "lagrange_eval": lambda: lagrange_eval([0, 1], [0, 1], np.array(0.5j)),
    "newton_eval": lambda: newton_eval([0, 1], [0, 1j], 0.5),
    "vandermonde_interp": lambda: vandermonde_interp([0, 1j], [1, 2]),
    "monomial_eval": lambda: monomial_eval([0, 0, 1], np.array(1j)),
    "monomial_eval coeffs": lambda: monomial_eval([0, 1j], 2.0),
    "chebyshev_eval": lambda: chebyshev_eval([1, 1j], 0.5),
    "cubic_spline": lambda: cubic_spline([0, 1, 2], np.array([0, 1j, 0])),
    "cubic_hermite": lambda: cubic_hermite([0, 1], [0, 1], [0, 1j]),
    "spline evaluation": lambda: cubic_spline([0, 1, 2], [0, 1, 0])(1j),
    "hermite_interp": lambda: hermite_interp([0.0], [[1.0, 1j]]),
    "bspline_eval": lambda: bspline_eval([0, 0, 1, 1], [1, 1j], 1, 0.5),
    "bezier_curve": lambda: bezier_curve([[0, 0], [1j, 1]], [0.5]),
}


@pytest.mark.parametrize("name", list(_COMPLEX_CALLS))
def test_complex_input_is_rejected_not_truncated(name: str) -> None:
    """A float64 cast keeps only Re: barycentric_eval gave 0.5 for 0.5 + 0.5j."""
    with pytest.raises(ValueError, match="must be real"):
        _COMPLEX_CALLS[name]()


def test_periodic_check_is_relative_to_the_data() -> None:
    y = np.array([0.0, 2e-13, -1e-13, 5e-13])  # y_3 != y_0 on the scale of y
    for scale in (1.0, 1e9, 1e-200):
        with pytest.raises(ValueError, match="periodic"):
            cubic_spline([0, 1, 2, 3], scale * y, bc="periodic")
        with pytest.raises(ValueError, match="periodic"):
            spline_slopes([0, 1, 2, 3], scale * y, bc="periodic")
    # all-zero data and rounding of tiny periodic data still close
    s = cubic_spline([0, 1, 2, 3], np.zeros(4), bc="periodic")
    assert s(1.5) == 0
    x = np.linspace(0.0, 1.0, 9)
    s = cubic_spline(x, 1e-13 * np.sin(2 * np.pi * x), bc="periodic")
    assert s(0.25) == pytest.approx(1e-13, rel=1e-2)
