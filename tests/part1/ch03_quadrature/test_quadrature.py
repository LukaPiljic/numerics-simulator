"""Tests for numprog.part1.ch03_quadrature.quadrature."""

import math

import numpy as np
import pytest
from scipy.integrate import simpson as scipy_simpson
from scipy.stats import chi2

from numprog.part1.ch03_quadrature import quadrature as qd
from numprog.part1.ch03_quadrature.quadrature import (
    CountedFunction,
    adaptive_simpson,
    composite_simpson,
    composite_trapezoid,
    gauss_legendre,
    gauss_quad,
    legendre_jacobi_matrix,
    monte_carlo,
    romberg,
    simpson,
    tensor_trapezoid,
    trapezoid,
)
from numprog.viz import empirical_order


def _monomial_exact(k: int, a: float = -0.5, b: float = 2.0) -> float:
    return (b ** (k + 1) - a ** (k + 1)) / (k + 1)


# --- Newton-Cotes rules --------------------------------------------------------


@pytest.mark.parametrize(("rule", "degree"), [(trapezoid, 1), (simpson, 3)])
def test_degree_of_exactness(rule, degree: int) -> None:
    a, b = -0.5, 2.0
    for k in range(degree + 1):
        value = rule(lambda x, k=k: x**k, a, b)
        assert value == pytest.approx(_monomial_exact(k), abs=1e-13)
    bad = degree + 1
    assert abs(rule(lambda x: x**bad, a, b) - _monomial_exact(bad)) > 1e-3


@pytest.mark.parametrize(
    ("rule", "order"), [(composite_trapezoid, 2), (composite_simpson, 4)]
)
def test_empirical_order(rule, order: int) -> None:
    ns = np.array([8, 16, 32, 64, 128])
    err = [abs(rule(np.exp, 0.0, 1.0, int(n)) - (np.e - 1)) for n in ns]
    assert empirical_order(1.0 / ns, err) == pytest.approx(order, abs=0.05)


def test_leading_error_terms() -> None:
    # Euler-Maclaurin: I - T_h ~ -h^2/12 (f'(b) - f'(a)),
    #                  I - S_h ~ -h^4/180 (f'''(b) - f'''(a))
    # for f = exp on [0, 1] every derivative difference is e - 1
    n, h, d = 32, 1 / 32, np.e - 1
    trap = (d - composite_trapezoid(np.exp, 0, 1, n)) / h**2
    simp = (d - composite_simpson(np.exp, 0, 1, n)) / h**4
    assert trap == pytest.approx(-d / 12, rel=1e-3)
    assert simp == pytest.approx(-d / 180, rel=1e-3)


def test_simpson_matches_scipy() -> None:
    x = np.linspace(0.3, 2.1, 11)
    ours = composite_simpson(np.sin, 0.3, 2.1, 10)
    assert ours == pytest.approx(scipy_simpson(np.sin(x), x=x), abs=1e-14)


def test_trapezoid_periodic_converges_spectrally() -> None:
    # one full period of a smooth periodic function: exponential, not O(h^2)
    exact = 2 * np.pi * np.i0(1.0)

    def g(x):
        return np.exp(np.cos(x))

    assert abs(composite_trapezoid(g, 0, 2 * np.pi, 16) - exact) < 1e-13
    # Simpson is *worse* here: its uneven weights break the symmetry
    assert abs(composite_simpson(g, 0, 2 * np.pi, 16) - exact) > 1e-8


def test_evaluation_count() -> None:
    f = CountedFunction(np.cos)
    composite_simpson(f, 0, 1, 10)
    assert f.evaluations == 11


def test_simpson_rejects_odd_n() -> None:
    with pytest.raises(ValueError, match="even"):
        composite_simpson(np.sin, 0, 1, 5)


def test_scalar_returning_integrand() -> None:
    assert composite_trapezoid(lambda x: 3.0, 1, 2, 4) == pytest.approx(3.0)
    assert composite_simpson(lambda x: 3.0, 1, 2, 4) == pytest.approx(3.0)


def test_reversed_and_empty_interval() -> None:
    for rule in (composite_trapezoid, composite_simpson):
        assert rule(np.exp, 1, 0, 8) == pytest.approx(-rule(np.exp, 0, 1, 8))
        assert rule(np.exp, 0.5, 0.5, 8) == 0.0


@pytest.mark.parametrize("n", [0, -2, 2.5, True])
def test_invalid_n(n) -> None:
    with pytest.raises(ValueError):
        composite_trapezoid(np.sin, 0, 1, n)


# --- Romberg -------------------------------------------------------------------


def test_romberg_first_column_is_trapezoid_second_is_simpson() -> None:
    R = romberg(np.exp, 0.0, 1.0, 5)
    for k in range(5):
        ref = composite_trapezoid(np.exp, 0, 1, 2**k)
        assert R[k, 0] == pytest.approx(ref, abs=1e-15)
    for k in range(1, 5):
        ref = composite_simpson(np.exp, 0, 1, 2**k)
        assert R[k, 1] == pytest.approx(ref, abs=1e-14)


def test_romberg_shape_and_upper_triangle() -> None:
    R = romberg(np.cos, 0.0, 1.0, 4)
    assert R.shape == (4, 4)
    assert np.isnan(R[np.triu_indices(4, k=1)]).all()
    assert not np.isnan(R[np.tril_indices(4)]).any()


def test_romberg_converges_fast_for_smooth_f() -> None:
    R = romberg(np.exp, 0.0, 1.0, 6)
    assert abs(R[-1, -1] - (np.e - 1)) < 1e-14


def test_romberg_reuses_evaluations() -> None:
    f = CountedFunction(np.exp)
    romberg(f, 0.0, 1.0, 6)
    assert f.evaluations == 2**5 + 1


@pytest.mark.parametrize("levels", [0, -1, 1.5])
def test_romberg_invalid_levels(levels) -> None:
    with pytest.raises(ValueError):
        romberg(np.exp, 0, 1, levels)


# --- Gauss-Legendre ------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 5, 10, 20, 40, 80])
def test_gauss_matches_leggauss(n: int) -> None:
    x, w = gauss_legendre(n)
    x_ref, w_ref = np.polynomial.legendre.leggauss(n)
    np.testing.assert_allclose(x, x_ref, atol=1e-14)
    np.testing.assert_allclose(w, w_ref, atol=1e-14)


def test_gauss_one_node() -> None:
    x, w = gauss_legendre(1)
    np.testing.assert_allclose(x, [0.0], atol=1e-15)
    np.testing.assert_allclose(w, [2.0])


def test_gauss_weights_positive_sum_two() -> None:
    _, w = gauss_legendre(15)
    assert (w > 0).all()
    assert w.sum() == pytest.approx(2.0, abs=1e-14)


@pytest.mark.parametrize("n", [1, 2, 4, 7])
def test_gauss_degree_of_exactness(n: int) -> None:
    a, b = -0.5, 2.0
    for k in range(2 * n):
        value = gauss_quad(lambda x, k=k: x**k, a, b, n)
        assert value == pytest.approx(_monomial_exact(k), rel=1e-13, abs=1e-13)
    miss = gauss_quad(lambda x: x ** (2 * n), a, b, n) - _monomial_exact(2 * n)
    assert abs(miss) > 1e-6


def test_jacobi_matrix_structure() -> None:
    J = legendre_jacobi_matrix(4)
    np.testing.assert_allclose(J, J.T)
    np.testing.assert_allclose(np.diag(J), 0)
    beta = [1 / np.sqrt(3), 2 / np.sqrt(15), 3 / np.sqrt(35)]
    np.testing.assert_allclose(np.diag(J, 1), beta)


def test_gauss_quad_smooth_and_count() -> None:
    f = CountedFunction(lambda x: np.exp(x) * np.cos(x))
    exact = (np.exp(np.pi / 2) - 1) / 2
    assert abs(gauss_quad(f, 0, np.pi / 2, 10) - exact) < 1e-14
    assert f.evaluations == 10


def test_gauss_quad_reversed_interval() -> None:
    assert gauss_quad(np.exp, 1, 0, 5) == pytest.approx(-gauss_quad(np.exp, 0, 1, 5))
    assert gauss_quad(np.exp, 0.5, 0.5, 5) == 0.0


@pytest.mark.parametrize("n", [0, -1, 2.5])
def test_gauss_invalid_n(n) -> None:
    with pytest.raises(ValueError):
        gauss_legendre(n)


def test_gauss_legendre_uses_own_qr_iteration(monkeypatch) -> None:
    def _forbidden(*args, **kwargs):
        raise AssertionError("np.linalg.eigh must not be used any more")

    monkeypatch.setattr(np.linalg, "eigh", _forbidden)
    x, w = gauss_legendre(20)
    # leggauss itself does not call eigh
    x_ref, w_ref = np.polynomial.legendre.leggauss(20)
    np.testing.assert_allclose(x, x_ref, atol=1e-14)
    np.testing.assert_allclose(w, w_ref, atol=1e-14)


# --- adaptive Simpson ------------------------------------------------------------


def test_adaptive_simpson_exact_for_cubics():
    res = adaptive_simpson(lambda x: x**3 - x + 2, 0.0, 2.0, tol=1e-12)
    assert res.value == pytest.approx(4 - 2 + 4, abs=1e-13)
    assert res.converged
    assert res.evaluations == 5  # one subdivision confirms the estimate


def test_adaptive_simpson_meets_tolerance_on_sqrt_with_few_evaluations():
    tol = 1e-8
    res = adaptive_simpson(np.sqrt, 0.0, 1.0, tol=tol)
    assert abs(res.value - 2 / 3) < tol
    assert res.converged
    # composite Simpson needs far more points for the same accuracy
    n = 2
    while abs(composite_simpson(np.sqrt, 0.0, 1.0, n) - 2 / 3) > tol:
        n *= 2
    assert res.evaluations < (n + 1) / 10
    # the nodes cluster at the singularity of the derivative
    assert np.median(res.nodes) < 0.1
    assert np.all(np.diff(res.nodes) > 0)
    assert len(res.nodes) == res.evaluations


def test_adaptive_simpson_narrow_peak_and_orientation():
    def peak(x):
        return 1 / (1e-4 + (x - 0.3) ** 2)

    exact = 100 * (np.arctan(0.7 / 1e-2) + np.arctan(0.3 / 1e-2))
    res = adaptive_simpson(peak, 0.0, 1.0, tol=1e-6)
    assert res.value == pytest.approx(exact, rel=1e-8)
    assert adaptive_simpson(peak, 1.0, 0.0, tol=1e-6).value == pytest.approx(
        -exact, rel=1e-8
    )
    assert adaptive_simpson(peak, 0.5, 0.5).value == 0.0


def test_adaptive_simpson_reports_depth_limit_and_rejects_bad_tol():
    res = adaptive_simpson(np.sqrt, 0.0, 1.0, tol=1e-15, max_depth=5)
    assert not res.converged
    with pytest.raises(ValueError):
        adaptive_simpson(np.sqrt, 0.0, 1.0, tol=0.0)


# --- Monte Carlo and tensor-product rules ------------------------------------------


def test_monte_carlo_is_unbiased_and_reproducible():
    def f(x):
        return np.sum(x**2, axis=1)

    d = 6
    res = monte_carlo(f, np.zeros(d), np.ones(d), 20_000, seed=1)
    assert abs(res.value - d / 3) < 4 * res.std_error
    assert res.std_error < 0.02
    again = monte_carlo(f, np.zeros(d), np.ones(d), 20_000, seed=1)
    assert again.value == res.value


def test_monte_carlo_error_shrinks_like_inverse_sqrt_n():
    # f = x1 + x2 on [0, 2] x [-1, 2]: vol = 6, integral 9, Var f = 4/12 + 9/12,
    # so the true standard error of vol * mean(f) is 6 sqrt(13/12) / sqrt(n).
    # Over R independent seeds sum(err^2) / se^2 is chi-square with R degrees
    # of freedom (the mean of n >= 1000 uniforms is Gaussian to high
    # accuracy); each chi-square bound fails with probability 1e-7.
    def f(x):
        return x[:, 0] + x[:, 1]

    a, b, exact, reps = [0.0, -1.0], [2.0, 2.0], 9.0, 200
    lo, hi = chi2.ppf(1e-7, reps), chi2.isf(1e-7, reps)
    for n in (1_000, 16_000):
        se = 6 * math.sqrt(13 / 12) / math.sqrt(n)
        runs = [monte_carlo(f, a, b, n, seed=s) for s in range(reps)]
        err = np.array([r.value - exact for r in runs])
        assert lo < np.sum(err**2) / se**2 < hi  # actual error ~ se ~ n^(-1/2)
        assert abs(err.mean()) < 5 * se / math.sqrt(reps)  # unbiased, p ~ 6e-7
        # the reported error estimate tracks the true one: the relative
        # spread of one estimate is below 1/sqrt(2 n), of the mean of 200
        # below 0.0016, so 2 % is more than 10 standard deviations
        reported = np.mean([r.std_error for r in runs])
        assert reported == pytest.approx(se, rel=0.02)


def test_monte_carlo_scales_with_the_box_volume():
    res = monte_carlo(lambda x: np.ones(len(x)), [0.0, -1.0], [2.0, 2.0], 10, seed=0)
    assert res.value == pytest.approx(6.0) and res.std_error == 0.0

    # the same seed draws the same uniform points U, mapped to X = 2 U, 3 U;
    # g(X) = f(X / (2, 3)) has the same values, so both the integral and its
    # standard error are 6 times those on the unit square
    def f(u):
        return np.exp(-np.sum(u**2, axis=1))

    unit = monte_carlo(f, [0.0, 0.0], [1.0, 1.0], 5_000, seed=4)
    big = monte_carlo(
        lambda x: f(x / [2.0, 3.0]), [0.0, 0.0], [2.0, 3.0], 5_000, seed=4
    )
    assert unit.std_error > 0
    assert big.value == pytest.approx(6 * unit.value, rel=1e-12)
    assert big.std_error == pytest.approx(6 * unit.std_error, rel=1e-12)


def test_tensor_trapezoid_exact_for_multilinear_and_order_two():
    def prod(x):
        return np.prod(x, axis=1)

    assert tensor_trapezoid(prod, np.zeros(3), np.ones(3), 2) == pytest.approx(1 / 8)

    def g(x):
        return np.exp(x[:, 0] + x[:, 1])

    exact = (np.e - 1) ** 2
    ms = np.array([5, 9, 17, 33])
    err = [abs(tensor_trapezoid(g, [0, 0], [1, 1], int(m)) - exact) for m in ms]
    assert empirical_order(1 / (ms - 1), err) == pytest.approx(2.0, abs=0.1)


def test_tensor_trapezoid_on_boxes_with_unequal_sides():
    # the weights carry the side lengths b_i - a_i: box [0, 2] x [-1, 2]
    def ones(x):
        return np.ones(len(x))

    assert tensor_trapezoid(ones, [0, -1], [2, 2], 3) == pytest.approx(6.0)

    # multilinear, exact with m = 2: int x1 x2 = (2^2 / 2) ((2^2 - 1) / 2) = 3
    def prod(x):
        return x[:, 0] * x[:, 1]

    assert tensor_trapezoid(prod, [0, -1], [2, 2], 2) == pytest.approx(3.0)
    # 3-D box of sides 1, 3, 1/2: int x1 x2 x3 = (-1/2)(15/2)(3/8)
    box_a, box_b = [-1, 1, 0.5], [0, 4, 1.0]
    exact3 = (-0.5) * 7.5 * 0.375
    assert tensor_trapezoid(
        lambda x: np.prod(x, axis=1), box_a, box_b, 2
    ) == pytest.approx(exact3)

    # order 2 in h on [0, 2] x [-1, 1]: int exp(x1 + x2) = (e^2 - 1)(e - 1/e)
    def g(x):
        return np.exp(x[:, 0] + x[:, 1])

    exact = (np.e**2 - 1) * (np.e - 1 / np.e)
    ms = np.array([5, 9, 17, 33])
    err = [abs(tensor_trapezoid(g, [0, -1], [2, 1], int(m)) - exact) for m in ms]
    assert empirical_order(2 / (ms - 1), err) == pytest.approx(2.0, abs=0.1)
    assert err[-1] < 1e-2 * exact


def test_mc_and_tensor_reject_bad_boxes():
    with pytest.raises(ValueError):
        monte_carlo(lambda x: x[:, 0], [0.0], [1.0, 2.0], 10)
    with pytest.raises(ValueError):
        monte_carlo(lambda x: x[:, 0], [0.0], [1.0], 0)
    with pytest.raises(ValueError):
        tensor_trapezoid(lambda x: x[:, 0], [0.0], [1.0], 1)


# ---- quasi-Monte Carlo -----------------------------------------------------


def test_van_der_corput_mirrors_the_digits() -> None:
    np.testing.assert_array_equal(
        qd.van_der_corput(7, base=2),
        [1 / 2, 1 / 4, 3 / 4, 1 / 8, 5 / 8, 3 / 8, 7 / 8],
    )
    np.testing.assert_allclose(
        qd.van_der_corput(4, base=3, start=0), [0, 1 / 3, 2 / 3, 1 / 9]
    )


def test_van_der_corput_fills_every_dyadic_interval_once() -> None:
    # the first 2^m points put exactly one point into every [j/2^m, (j+1)/2^m)
    x = qd.van_der_corput(64, base=2, start=0)
    counts = np.bincount((x * 64).astype(int), minlength=64)
    np.testing.assert_array_equal(counts, np.ones(64))


def test_halton_matches_scipy_unscrambled() -> None:
    from scipy.stats import qmc

    ref = qmc.Halton(d=5, scramble=False).random(101)  # starts with the point 0
    np.testing.assert_allclose(qd.halton(100, 5), ref[1:], rtol=0, atol=1e-15)
    np.testing.assert_allclose(qd.halton(101, 5, skip=0), ref, rtol=0, atol=1e-15)


def test_halton_has_64_prime_bases_and_matches_scipy_in_high_dimensions() -> None:
    assert qd.HALTON_MAX_DIM == 64
    assert qd._PRIMES[:10] == (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)
    assert qd._PRIMES[-1] == 311  # the 64th prime
    from scipy.stats import qmc

    ref = qmc.Halton(d=64, scramble=False).random(257)
    np.testing.assert_allclose(qd.halton(256, 64), ref[1:], rtol=0, atol=1e-15)


def test_quasi_monte_carlo_converges_almost_like_one_over_n() -> None:
    def f(X):
        return np.exp(-np.sum(X**2, axis=1))

    exact = (math.sqrt(math.pi) / 2 * math.erf(1.0)) ** 2
    Ns = np.array([2**k for k in range(6, 15)])
    errors = [abs(qd.quasi_monte_carlo(f, [0, 0], [1, 1], int(N)) - exact) for N in Ns]
    slope = np.polyfit(np.log(Ns), np.log(errors), 1)[0]
    assert slope < -0.85  # Monte Carlo would give -0.5
    mc = abs(qd.monte_carlo(f, [0, 0], [1, 1], int(Ns[-1])).value - exact)
    assert errors[-1] < mc / 10


def test_quasi_monte_carlo_is_exact_for_constants_and_rejects_bad_input() -> None:
    assert qd.quasi_monte_carlo(lambda X: 3.0, [0, 0, 0], [1, 2, 1], 10) == 6.0
    with pytest.raises(ValueError):
        qd.halton(10, qd.HALTON_MAX_DIM + 1)
    with pytest.raises(ValueError):
        qd.van_der_corput(5, base=1)


# --- regressions from the Part 1 audit ------------------------------------------


def test_adaptive_simpson_rejects_a_non_finite_integrand() -> None:
    """A NaN never passes |S2 - S1| <= 15 tol; it used to be refined down to
    max_depth (2^51 evaluations) and then reported as converged."""
    with pytest.raises(ValueError, match="not finite"):
        adaptive_simpson(np.sqrt, -2.0, -1.0)
    with pytest.raises(ValueError, match="not finite"):
        adaptive_simpson(lambda x: np.sin(x) / x, -1.0, 1.0)


def test_adaptive_simpson_estimate_bounds_the_error_on_a_smooth_integrand() -> None:
    res = adaptive_simpson(np.exp, 0.0, 1.0, tol=1e-6)
    err = abs(res.value - (np.e - 1))
    assert err <= res.error_estimate <= 1e-6
    assert res.converged
    assert res == res and res != adaptive_simpson(np.exp, 0.0, 1.0, tol=1e-6)


def test_monte_carlo_std_error_is_positive_for_a_reversed_box() -> None:
    fwd = monte_carlo(lambda X: X[:, 0] ** 2, [0.0], [1.0], 1000, seed=3)
    rev = monte_carlo(lambda X: X[:, 0] ** 2, [1.0], [0.0], 1000, seed=3)
    assert rev.std_error > 0
    assert rev.std_error == pytest.approx(fwd.std_error, rel=0.1)  # other points
    assert rev.value == pytest.approx(-1 / 3, abs=4 * rev.std_error)


# --- midpoint rule -------------------------------------------------------------


def test_midpoint_degree_of_exactness_and_open_nodes() -> None:
    a, b = -0.5, 2.0
    for k in range(2):
        assert qd.midpoint(lambda x, k=k: x**k, a, b) == pytest.approx(
            _monomial_exact(k), abs=1e-13
        )
    assert abs(qd.midpoint(lambda x: x**2, a, b) - _monomial_exact(2)) > 1e-3
    seen = []
    qd.composite_midpoint(lambda x: seen.extend(np.atleast_1d(x)) or x, a, b, 5)
    assert len(seen) == 5 and min(seen) > a and max(seen) < b


def test_simple_rule_remainders_in_both_sign_conventions() -> None:
    # f = x^2 and x^4 on [0, H]: f'' = 2, f'''' = 24 are constant, so the
    # remainder formulas hold with equality
    for H in (0.5, 1.0, 3.0):
        exact2, exact4 = H**3 / 3, H**5 / 5
        mid = qd.midpoint(lambda x: x**2, 0, H)
        trap = qd.trapezoid(lambda x: x**2, 0, H)
        simp = qd.simpson(lambda x: x**4, 0, H)
        # I - Q, the package convention
        assert exact2 - mid == pytest.approx(+(H**3) / 24 * 2)
        assert exact2 - trap == pytest.approx(-(H**3) / 12 * 2)
        assert exact4 - simp == pytest.approx(-(H**5) / 2880 * 24)
        # R = Q - I, the other common convention, flips every sign
        assert mid - exact2 == pytest.approx(-(H**3) / 24 * 2)
        assert simp - exact4 == pytest.approx((H / 2) ** 5 / 90 * 24)


def test_local_order_is_one_more_than_the_global_order() -> None:
    # one step on [0, H]: error ~ H^3 (midpoint, trapezoid), H^5 (Simpson)
    Hs = 0.5 ** np.arange(2, 7)
    for rule, order in [(qd.midpoint, 3), (trapezoid, 3), (simpson, 5)]:
        err = [abs(rule(np.exp, 0.0, H) - (np.exp(H) - 1)) for H in Hs]
        assert empirical_order(Hs, err) == pytest.approx(order, abs=0.05)


def test_composite_midpoint_order_and_error_constant() -> None:
    ns = np.array([8, 16, 32, 64, 128])
    err = [
        abs(qd.composite_midpoint(np.exp, 0.0, 1.0, int(n)) - (np.e - 1)) for n in ns
    ]
    assert empirical_order(1.0 / ns, err) == pytest.approx(2, abs=0.05)
    # leading terms: I - M_h ~ +h^2/24 (f'(b) - f'(a)), I - T_h ~ -h^2/12 (...)
    n = 64
    mid = (np.e - 1) - qd.composite_midpoint(np.exp, 0, 1, n)
    trap = (np.e - 1) - composite_trapezoid(np.exp, 0, 1, n)
    assert mid / trap == pytest.approx(-0.5, rel=1e-3)
    # their weighted mean (2 M + T) / 3 is Simpson on the doubled grid
    assert (
        2 * qd.composite_midpoint(np.sin, 0, 2, 4)
        + composite_trapezoid(np.sin, 0, 2, 4)
    ) / 3 == pytest.approx(composite_simpson(np.sin, 0, 2, 8), abs=1e-14)


def test_composite_midpoint_count_and_invalid_n() -> None:
    f = CountedFunction(np.cos)
    qd.composite_midpoint(f, 0, 1, 7)
    assert f.evaluations == 7
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="n must be"):
            qd.composite_midpoint(np.cos, 0, 1, bad)


# --- tabulated data ------------------------------------------------------------


def test_trapezoid_data_matches_numpy_on_a_nonuniform_grid() -> None:
    rng = np.random.default_rng(3)
    x = np.sort(rng.random(17)) * 4 - 1
    y = np.sin(3 * x) + x**2
    assert qd.trapezoid_data(x, y) == pytest.approx(np.trapezoid(y, x), abs=1e-14)
    # on an equidistant grid it is the composite trapezoid rule
    xs = np.linspace(0.2, 1.4, 9)
    assert qd.trapezoid_data(xs, np.exp(xs)) == pytest.approx(
        composite_trapezoid(np.exp, 0.2, 1.4, 8), abs=1e-14
    )


def test_simpson_data_on_pairs_of_different_widths() -> None:
    # pairs of width 2 * 0.25, 2 * 0.5 and 2 * 0.125
    x = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 1.625, 1.75])
    y = np.cos(x)
    expected = sum(
        composite_simpson(np.cos, x[i], x[i + 2], 2) for i in range(0, len(x) - 1, 2)
    )
    assert qd.simpson_data(x, y) == pytest.approx(expected, abs=1e-14)
    # exact for cubics on every pair; SciPy's simpson agrees on one pair
    p = np.polynomial.Polynomial([1.0, -2.0, 0.5, 3.0])
    assert qd.simpson_data(x, p(x)) == pytest.approx(
        p.integ()(1.75) - p.integ()(0.0), abs=1e-13
    )
    xs = np.linspace(0.0, 2.0, 5)
    assert qd.simpson_data(xs, np.exp(xs)) == pytest.approx(
        scipy_simpson(np.exp(xs), x=xs), abs=1e-14
    )


def test_data_rules_validate_their_input() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        qd.trapezoid_data([0, 2, 1], [1, 1, 1])
    with pytest.raises(ValueError, match="equal length"):
        qd.trapezoid_data([0, 1, 2], [1, 1])
    with pytest.raises(ValueError, match="at least 2"):
        qd.trapezoid_data([0], [1])
    with pytest.raises(ValueError, match="odd number"):
        qd.simpson_data([0, 1, 2, 3], [1, 1, 1, 1])
    with pytest.raises(ValueError, match="equal width"):
        qd.simpson_data([0, 1, 3], [1, 1, 1])
    with pytest.raises(ValueError, match="finite"):
        qd.simpson_data([0, 1, 2], [1, np.nan, 1])


def test_parabola_weights_turn_negative_off_the_midpoint() -> None:
    # nodes 0, c, 1: the right end weight is (2 - 3c) / (6 (1 - c))
    for c in (0.3, 0.5, 0.6, 2 / 3, 0.75, 0.9):
        w = qd.interpolatory_weights([0.0, c, 1.0], 0.0, 1.0)
        assert w[2] == pytest.approx((2 - 3 * c) / (6 * (1 - c)), abs=1e-14)
        assert (w[2] < 0) == (c > 2 / 3 + 1e-12)


# --- interpolatory rules, conditioning -------------------------------------------


def test_newton_cotes_small_rules_are_exact_fractions() -> None:
    from fractions import Fraction

    expected = {
        1: [Fraction(1, 2)] * 2,
        2: [Fraction(1, 6), Fraction(4, 6), Fraction(1, 6)],
        3: [Fraction(1, 8), Fraction(3, 8), Fraction(3, 8), Fraction(1, 8)],
        4: [Fraction(k, 90) for k in (7, 32, 12, 32, 7)],
    }
    for n, weights in expected.items():
        x, w = qd.newton_cotes(n)
        assert np.allclose(x, np.linspace(0, 1, n + 1))
        got = [Fraction(float(v)).limit_denominator(1000) for v in w]
        assert got == weights
        assert np.allclose(w, [float(v) for v in weights], atol=1e-15)


@pytest.mark.parametrize("n", range(1, 15))
def test_newton_cotes_matches_scipy_and_weights_sum_to_the_length(n: int) -> None:
    from scipy.integrate import newton_cotes as scipy_newton_cotes

    a, b = -0.5, 2.5
    x, w = qd.newton_cotes(n, a, b)
    ref, _ = scipy_newton_cotes(n, 1)
    # scipy's weights are for the step dx = 1, i.e. the interval [0, n]
    assert w == pytest.approx(ref * (b - a) / n, abs=1e-12)
    assert np.sum(w) == pytest.approx(b - a, rel=1e-13)
    degree = n if n % 2 else n + 1
    assert qd.degree_of_exactness(x, w, a, b) == degree


def test_newton_cotes_negative_weights_from_n_8_and_from_n_10_on() -> None:
    negative = [n for n in range(1, 21) if qd.newton_cotes(n)[1].min() < 0]
    assert negative[:3] == [8, 10, 11] and negative == [8, *range(10, 21)]
    kappa = [qd.weight_condition(qd.newton_cotes(n)[1]) for n in range(1, 21)]
    assert all(k == pytest.approx(1.0) for k in kappa[:7])
    assert kappa[19] > 100 * kappa[9]  # grows rapidly with n


def test_clenshaw_curtis_positive_weights_and_degree() -> None:
    from numprog.part1.ch02_interpolation import interpolation as ip

    for n in (1, 2, 3, 4, 7, 8, 16, 33, 64):
        x, w = qd.clenshaw_curtis(n, 1.0, 3.0)
        assert np.allclose(x, ip.chebyshev_extrema(n + 1, 1.0, 3.0))
        assert np.all(w > 0)
        assert np.sum(w) == pytest.approx(2.0, rel=1e-13)
        assert qd.weight_condition(w) == pytest.approx(1.0)
        degree = n + 1 if n % 2 == 0 else n
        assert qd.degree_of_exactness(x, w, 1.0, 3.0, max_degree=80) == degree


def test_clenshaw_curtis_matches_the_closed_cosine_formula() -> None:
    # w_j = c_j / n (1 - sum_{k=1}^{n/2} b_k / (4 k^2 - 1) cos(2 k j pi / n))
    # on [-1, 1], n even; c_j = 1 at the ends and 2 inside, b_k = 1 for
    # k = n/2 and 2 otherwise (Trefethen's clencurt)
    for n in (4, 8, 12, 20):
        _, w = qd.clenshaw_curtis(n)
        theta = np.arange(n + 1) * np.pi / n
        ref = np.ones(n + 1)
        for k in range(1, n // 2 + 1):
            bk = 1.0 if k == n // 2 else 2.0
            ref -= bk * np.cos(2 * k * theta) / (4 * k * k - 1)
        c = np.full(n + 1, 2.0)
        c[[0, -1]] = 1.0
        ref *= c / n
        # chebyshev_extrema sorts ascending, the cosine formula descends
        assert w == pytest.approx(ref[::-1], abs=1e-14)


def test_gauss_weights_are_integrals_of_the_lagrange_basis() -> None:
    for n in (1, 2, 5, 9, 14):
        x, w = gauss_legendre(n)
        assert qd.interpolatory_weights(x, -1, 1) == pytest.approx(w, abs=1e-13)


def test_weight_condition_bounds_the_effect_of_data_errors() -> None:
    rng = np.random.default_rng(0)
    eps = 1e-6
    for n in (4, 10, 14):
        x, w = qd.newton_cotes(n, 0.0, 2.0)
        kappa = qd.weight_condition(w)
        worst = abs(np.dot(w, eps * np.sign(w)))  # the worst perturbation
        assert worst == pytest.approx(eps * 2.0 * kappa)
        for _ in range(20):
            u = rng.uniform(-1, 1, len(w))
            assert abs(np.dot(w, eps * u)) <= eps * 2.0 * kappa * (1 + 1e-12)
    with pytest.raises(ValueError, match="zero"):
        qd.weight_condition([1.0, -1.0])
    with pytest.raises(ValueError, match="weights"):
        qd.weight_condition([])


def test_degree_of_exactness_of_known_rules() -> None:
    a, b = 2.0, 7.0
    for rule_nodes, degree in [((0.5,), 1), ((0.0, 1.0), 1), ((0.0, 0.5, 1.0), 3)]:
        x = a + (b - a) * np.array(rule_nodes)
        w = qd.interpolatory_weights(x, a, b)
        assert qd.degree_of_exactness(x, w, a, b) == degree
    for n in (1, 3, 6, 12):
        t, w = gauss_legendre(n)
        x, w = (b - a) / 2 * t + (a + b) / 2, (b - a) / 2 * w
        assert qd.degree_of_exactness(x, w, a, b, max_degree=60) == 2 * n - 1
    # wrong weights fail already at degree 0
    assert qd.degree_of_exactness([3.0], [1.0], a, b) == -1
    assert qd.degree_of_exactness([3.0, 6.0], [2.5, 2.5], a, b, max_degree=0) == 0


def test_interpolatory_rules_validate_their_input() -> None:
    with pytest.raises(ValueError, match="distinct"):
        qd.interpolatory_weights([0.0, 0.5, 0.5], 0, 1)
    with pytest.raises(ValueError, match="a < b"):
        qd.interpolatory_weights([0.0, 1.0], 1, 0)
    with pytest.raises(ValueError, match="nodes"):
        qd.interpolatory_weights([], 0, 1)
    with pytest.raises(ValueError, match="n must be"):
        qd.newton_cotes(0)
    with pytest.raises(ValueError, match="n must be"):
        qd.clenshaw_curtis(-2)
    with pytest.raises(ValueError, match="nodes and weights"):
        qd.degree_of_exactness([0.0, 1.0], [1.0], 0, 1)


# --- Romberg: degree of the diagonal, Neville, other step sequences ---------------


def test_romberg_diagonal_is_exact_up_to_degree_2k_plus_1() -> None:
    for k in range(1, 5):
        good = romberg(lambda x, k=k: x ** (2 * k + 1), 0.0, 1.0, k + 1)
        bad = romberg(lambda x, k=k: x ** (2 * k + 2), 0.0, 1.0, k + 1)
        assert good[k, k] == pytest.approx(1 / (2 * k + 2), abs=1e-14)
        assert abs(bad[k, k] - 1 / (2 * k + 3)) > 1e-8


def test_romberg_is_neville_extrapolation_to_h_squared_zero() -> None:
    from numprog.part1.ch02_interpolation import interpolation as ip

    for f, a, b in [(np.exp, 0.0, 1.0), (np.cos, -1.0, 2.0)]:
        R = romberg(f, a, b, 6)
        h = (b - a) / 2.0 ** np.arange(6)
        table = ip.aitken_neville(h**2, R[:, 0], 0.0)
        assert np.allclose(table[np.tril_indices(6)], R[np.tril_indices(6)])


def test_romberg_with_a_general_step_sequence() -> None:
    from numprog.part1.ch02_interpolation import interpolation as ip

    ns = [1, 2, 3, 4, 6, 8, 12]
    f = CountedFunction(np.exp)
    R = romberg(f, 0.0, 1.0, len(ns), ns=ns)
    # first column: trapezoid sums; the tableau: Neville at h^2 = 0
    for k, n in enumerate(ns):
        assert R[k, 0] == pytest.approx(composite_trapezoid(np.exp, 0, 1, n))
    h2 = (1.0 / np.array(ns)) ** 2
    table = ip.aitken_neville(h2, R[:, 0], 0.0)
    assert np.allclose(table[np.tril_indices(7)], R[np.tril_indices(7)], atol=1e-14)
    assert abs(R[-1, -1] - (np.e - 1)) < 1e-14
    # shared points are evaluated once: the grids of 12 contain those of
    # 1, 2, 3, 4, 6 and the grid of 8 adds the odd eighths
    assert f.evaluations == 13 + 4
    # bisection given explicitly is the default tableau
    assert np.allclose(
        romberg(np.sin, 0, 3, 5, ns=[1, 2, 4, 8, 16]),
        romberg(np.sin, 0, 3, 5),
        equal_nan=True,
    )


def test_romberg_error_follows_the_product_of_the_squared_steps() -> None:
    # R[k, j] uses the steps h_{k-j}, ..., h_k, and its error is about
    # C_j h_{k-j}^2 ... h_k^2: one row down halves all j + 1 steps, so the
    # error of column j falls by 4^(j + 1)
    R = romberg(np.exp, 0.0, 1.0, 7)
    err = np.abs(R - (np.e - 1))
    for j in range(3):
        assert err[6, j] / err[5, j] == pytest.approx(4.0 ** -(j + 1), rel=0.02)


def test_romberg_rejects_bad_step_sequences() -> None:
    with pytest.raises(ValueError, match="ns must have"):
        romberg(np.exp, 0, 1, 3, ns=[1, 2])
    with pytest.raises(ValueError, match="strictly increasing"):
        romberg(np.exp, 0, 1, 3, ns=[1, 3, 2])
    with pytest.raises(ValueError, match="ns must be a positive"):
        romberg(np.exp, 0, 1, 2, ns=[0, 2])


# --- Archimedes ----------------------------------------------------------------


@pytest.mark.parametrize("levels", [0, 1, 2, 5, 8])
def test_archimedes_equals_the_trapezoid_sum_on_the_same_grid(levels: int) -> None:
    f = CountedFunction(np.exp)
    res = qd.archimedes(f, 0.0, 1.0, levels)
    assert res.value == pytest.approx(
        composite_trapezoid(np.exp, 0.0, 1.0, 2**levels), abs=1e-14
    )
    assert f.evaluations == 2**levels + 1 == len(res.nodes)
    assert np.allclose(res.nodes, np.linspace(0, 1, 2**levels + 1))
    assert len(res.contributions) == levels + 1
    assert [len(s) for s in res.surpluses] == [
        2 ** (lv - 1) for lv in range(1, levels + 1)
    ]


def test_archimedes_parabola_contributions_shrink_by_exactly_four() -> None:
    # f = 5 + x - 2 x^2 on [-1, 3]: every surplus on level l is 2 h_l^2
    res = qd.archimedes(lambda x: 5 + x - 2 * x**2, -1.0, 3.0, 6)
    c = res.contributions
    assert np.allclose(c[2:] / c[1:-1], 0.25)
    for level, s in enumerate(res.surpluses, start=1):
        assert np.allclose(s, 2 * (4.0 / 2**level) ** 2)
    # the geometric series 1 + 1/4 + ... = 4/3 of the first triangle
    exact = 5 * 4 + (9 - 1) / 2 - 2 * (27 + 1) / 3
    assert c[0] + c[1] * 4 / 3 == pytest.approx(exact)


def test_archimedes_smooth_contributions_approach_a_quarter() -> None:
    res = qd.archimedes(np.cos, 0.0, 1.5, 8)
    ratios = res.contributions[2:] / res.contributions[1:-1]
    assert ratios[-1] == pytest.approx(0.25, abs=1e-4)


def test_archimedes_rejects_bad_levels() -> None:
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match="levels"):
            qd.archimedes(np.exp, 0, 1, bad)


# --- argument handling ---------------------------------------------------------


@pytest.mark.parametrize(
    "rule",
    [
        lambda a, b: qd.composite_midpoint(np.exp, a, b, 4000),
        lambda a, b: composite_trapezoid(np.exp, a, b, 4000),
        lambda a, b: composite_simpson(np.exp, a, b, 400),
        lambda a, b: romberg(np.exp, a, b, 8)[-1, -1],
        lambda a, b: qd.archimedes(np.exp, a, b, 8).value,
        lambda a, b: gauss_quad(np.exp, a, b, 10),
        lambda a, b: adaptive_simpson(np.exp, a, b, tol=1e-12).value,
    ],
)
def test_single_precision_bounds_do_not_round_the_nodes(rule) -> None:
    a, b = np.float32(0.1), np.float32(1.3)
    assert rule(a, b) == rule(float(a), float(b))


def test_complex_integrands_are_rejected() -> None:
    def wave(x):
        return np.exp(1j * x)

    for call in (
        lambda: composite_trapezoid(wave, 0, 1, 10),
        lambda: gauss_quad(wave, 0, 1, 4),
        lambda: adaptive_simpson(wave, 0, 1),
        lambda: monte_carlo(lambda X: 1j * X[:, 0], [0], [1], 10),
        lambda: qd.quasi_monte_carlo(lambda X: 1j * X[:, 0], [0], [1], 10),
        lambda: tensor_trapezoid(lambda X: 1j * X[:, 0], [0], [1], 5),
    ):
        with pytest.raises(ValueError, match="complex"):
            call()
    with pytest.raises(ValueError, match="real"):
        qd.trapezoid_data([0, 1], [1j, 1j])


def test_counted_function_counts_points_not_coordinates() -> None:
    f = CountedFunction(lambda X: np.sum(X, axis=1))
    monte_carlo(f, [0, 0, 0], [1, 1, 1], 1000)
    assert f.evaluations == 1000
    f = CountedFunction(lambda X: np.sum(X, axis=1))
    tensor_trapezoid(f, [0, 0, 0], [1, 1, 1], 5)
    assert f.evaluations == 5**3


def test_adaptive_simpson_cost_formula() -> None:
    # accepted at once: the first test alone
    assert adaptive_simpson(lambda x: x**2, 0, 1).evaluations == 5
    # every split adds two quarter points in each half
    for tol in (1e-4, 1e-8):
        res = adaptive_simpson(np.exp, 0, 2, tol=tol)
        assert res.evaluations > 5 and (res.evaluations - 5) % 4 == 0


def test_van_der_corput_rejects_non_integers() -> None:
    for bad in ({"base": 2.5}, {"base": 1}, {"start": -1}, {"start": 0.5}):
        with pytest.raises(ValueError, match="integer"):
            qd.van_der_corput(4, **bad)
