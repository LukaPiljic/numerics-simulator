"""Tests for numprog.part2.ch30_dg_spectral.spectral_collocation: exactness of the
differentiation matrices, geometric (spectral) convergence of Chebyshev collocation
for derivatives and Poisson problems, and the Fourier matrix against the FFT."""

import numpy as np
import pytest
from numpy.polynomial import chebyshev as npcheb
from scipy.linalg import solve_banded

from numprog.part2.ch30_dg_spectral import spectral_collocation as sc
from numprog.viz import empirical_order

RHO = 1 + np.sqrt(2)  # Bernstein ellipse of 1/(1 + x^2): poles at +-i


def _semilog_fit(ns, errs):
    """Slope and R^2 of log(err) against n."""
    ns, le = np.asarray(ns, float), np.log(errs)
    slope, icept = np.polyfit(ns, le, 1)
    resid = le - (slope * ns + icept)
    r2 = 1 - np.sum(resid**2) / np.sum((le - le.mean()) ** 2)
    return slope, r2


def test_cheb_points_for_n4():
    s = np.sqrt(2) / 2
    np.testing.assert_allclose(sc.cheb_points(4), [1, s, 0, -s, -1], atol=1e-15)
    x = sc.cheb_points(7)
    np.testing.assert_array_equal(x, -x[::-1])


def test_cheb_points_are_the_extrema_of_T_n():
    n = 9
    x = sc.cheb_points(n)
    c = np.zeros(n + 1)
    c[n] = 1
    np.testing.assert_allclose(np.abs(npcheb.chebval(x, c)), 1.0, atol=1e-13)
    np.testing.assert_allclose(
        npcheb.chebval(x[1:-1], npcheb.chebder(c)), 0, atol=1e-11
    )


def test_cheb_diff_matrix_n1_and_corner_entry():
    np.testing.assert_allclose(sc.cheb_diff_matrix(1), [[0.5, -0.5], [0.5, -0.5]])
    for n in (4, 10):
        D = sc.cheb_diff_matrix(n)
        assert D[0, 0] == pytest.approx((2 * n * n + 1) / 6, rel=1e-12)
        assert D[-1, -1] == pytest.approx(-(2 * n * n + 1) / 6, rel=1e-12)


@pytest.mark.parametrize("n", [3, 8, 16])
def test_cheb_diff_is_exact_for_polynomials_up_to_degree_n(n):
    rng = np.random.default_rng(n)
    c = rng.standard_normal(n + 1)
    x = sc.cheb_points(n)
    D = sc.cheb_diff_matrix(n)
    np.testing.assert_allclose(
        D @ npcheb.chebval(x, c),
        npcheb.chebval(x, npcheb.chebder(c)),
        atol=1e-10 * n**2,
    )
    np.testing.assert_allclose(D @ np.ones(n + 1), 0.0, atol=1e-12)
    if n <= 8:  # nilpotent: n + 1 derivatives of a degree-n polynomial vanish
        Dn = np.linalg.matrix_power(D, n + 1)
        assert np.max(np.abs(Dn)) < 1e-6 * np.max(np.abs(np.linalg.matrix_power(D, n)))


def test_cheb_derivative_converges_geometrically():
    def f(x):
        return 1 / (1 + x**2)

    def df(x):
        return -2 * x / (1 + x**2) ** 2

    ns = np.arange(6, 31, 2)
    errs = []
    for n in ns:
        x = sc.cheb_points(n)
        errs.append(np.max(np.abs(sc.cheb_diff_matrix(n) @ f(x) - df(x))))
    slope, r2 = _semilog_fit(ns, errs)
    assert r2 > 0.99  # a straight line on semilog-y: exponential convergence
    assert -1.1 * np.log(RHO) < slope < -0.7 * np.log(RHO)
    # algebraic convergence would be a straight line on log-log instead
    assert empirical_order(1 / ns[: len(ns) // 2], errs[: len(ns) // 2]) < (
        empirical_order(1 / ns[len(ns) // 2 :], errs[len(ns) // 2 :])
    )


def test_cheb_interp_reproduces_function():
    n = 40
    x = sc.cheb_points(n)
    xx = np.linspace(-1, 1, 101)
    np.testing.assert_allclose(sc.cheb_interp(np.exp(x), xx), np.exp(xx), atol=1e-13)


def _u(x):
    return 1 / (1 + x**2) - 0.5


def _f(x):  # -u''
    return (2 - 6 * x**2) / (1 + x**2) ** 3


def test_cheb_poisson_1d_spectral_convergence_beats_finite_differences():
    ns = np.arange(4, 29, 2)
    errs = [
        np.max(np.abs(sc.cheb_poisson_1d(_f, n).u - _u(sc.cheb_points(n)))) for n in ns
    ]
    slope, r2 = _semilog_fit(ns, errs)
    assert r2 > 0.98
    assert -1.2 * np.log(RHO) < slope < -0.7 * np.log(RHO)
    assert errs[-1] < 1e-11
    # second-order finite differences with the same number of points
    n = ns[-1]
    xf = np.linspace(-1, 1, n + 1)
    h = xf[1] - xf[0]
    A = (2 * np.eye(n - 1) - np.eye(n - 1, k=1) - np.eye(n - 1, k=-1)) / h**2
    ufd = np.linalg.solve(A, _f(xf[1:-1]))
    assert np.max(np.abs(ufd - _u(xf[1:-1]))) > 1e6 * errs[-1]


def test_nearby_poles_slow_collocation_and_fd_stays_far_above_rounding():
    def u(x):
        return 1 / (1 + 16 * x**2)  # poles at +-i/4

    def f(x):  # -u''
        return (32 - 1536 * x**2) / (1 + 16 * x**2) ** 3

    def err(n):
        r = sc.cheb_poisson_1d(f, n, (u(-1.0), u(1.0)))
        return np.max(np.abs(r.u - u(r.x)))

    assert err(40) > 1e-6 and err(130) < 1e-12
    n = 10**4  # second-order finite differences
    x = np.linspace(-1, 1, n + 1)
    b = (2 / n) ** 2 * f(x[1:-1])
    b[[0, -1]] += u(1.0)
    ab = np.array([-np.ones(n - 1), 2 * np.ones(n - 1), -np.ones(n - 1)])
    fd = np.max(np.abs(solve_banded((1, 1), ab, b) - u(x[1:-1])))
    assert 1e-8 < fd < 1e-6


def test_cheb_poisson_1d_boundary_values_and_polynomial_exactness():
    # u = x^3 + 2: -u'' = -6x, u(-1) = 1, u(1) = 3; degree 3 <= n is exact
    r = sc.cheb_poisson_1d(lambda x: -6 * x, 6, bc=(1.0, 3.0))
    np.testing.assert_allclose(r.u, r.x**3 + 2, atol=1e-12)
    assert r.u[0] == 3.0 and r.u[-1] == 1.0
    np.testing.assert_allclose(r.evaluate([0.3]), [0.3**3 + 2], atol=1e-12)


def test_cheb_poisson_2d_against_closed_form():
    def f(X, Y):
        return 2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)

    ns = [6, 8, 10, 12, 14]
    errs = []
    for n in ns:
        r = sc.cheb_poisson_2d(f, n)
        X, Y = np.meshgrid(r.x, r.y)
        errs.append(np.max(np.abs(r.u - np.sin(np.pi * X) * np.sin(np.pi * Y))))
        assert np.all(r.u[0] == 0) and np.all(r.u[:, -1] == 0)
    slope, r2 = _semilog_fit(ns, errs)
    assert slope < -1.0 and r2 > 0.97  # entire function: faster than geometric
    assert errs[-1] < 1e-9


def test_cheb_poisson_2d_is_only_algebraic_with_corner_singularities():
    # -Laplace(u) = 1: f is as smooth as possible, but u is singular at the
    # corners. Reference: the 1D parabola plus its Fourier correction.
    def exact(X, Y):
        k = np.arange(1, 400, 2)[:, None, None] * np.pi / 2
        sign = np.sin(k)  # (-1)^((m - 1) / 2)
        a = np.abs(Y)
        cosh_ratio = (np.exp(k * (a - 1)) + np.exp(-k * (a + 1))) / (1 + np.exp(-2 * k))
        return (1 - X**2) / 2 - np.sum(
            2 * sign / k**3 * cosh_ratio * np.cos(k * X), axis=0
        )

    ns = [6, 8, 12, 16]
    errs = []
    for n in ns:
        r = sc.cheb_poisson_2d(lambda X, Y: 1.0, n)
        X, Y = np.meshgrid(r.x, r.y)
        errs.append(np.max(np.abs(r.u - exact(X, Y))))
    assert errs[1] / errs[2] < 8 and errs[1] / errs[3] < 30
    assert -5.5 < np.polyfit(np.log(ns), np.log(errs), 1)[0] < -3


def test_cheb_poisson_2d_matrix_couples_only_rows_and_columns():
    for n in (6, 12):
        D = sc.cheb_diff_matrix(n)
        D2 = (D @ D)[1:-1, 1:-1]
        A = np.kron(np.eye(n - 1), D2) + np.kron(D2, np.eye(n - 1))
        assert np.all(np.count_nonzero(A, axis=1) == 2 * n - 3)


def test_cheb_poisson_2d_orientation():
    # u = (1 - x^2)(1 - y^2) y: not symmetric in x and y
    def u(X, Y):
        return (1 - X**2) * (1 - Y**2) * Y

    def f(X, Y):
        return 2 * Y * (1 - Y**2) + (1 - X**2) * 6 * Y

    r = sc.cheb_poisson_2d(f, 8)
    X, Y = np.meshgrid(r.x, r.y)
    np.testing.assert_allclose(r.u, u(X, Y), atol=1e-12)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="n"):
        sc.cheb_points(0)
    with pytest.raises(ValueError, match="n"):
        sc.cheb_poisson_1d(np.sin, 1)
    with pytest.raises(ValueError, match="f"), np.errstate(divide="ignore"):
        sc.cheb_poisson_1d(lambda x: 1 / x, 4)
    for bc in ((0.0, np.nan), (0.0, 1.0, 2.0), (0.0,), "ab", (0.0, None)):
        with pytest.raises(ValueError, match="bc"):
            sc.cheb_poisson_1d(np.sin, 4, bc=bc)
    with pytest.raises(ValueError, match="length"):
        sc.fourier_diff_matrix(8, length=0)
    with pytest.raises(ValueError, match="power of two"):
        sc.fourier_derivative(np.ones(6))
    with pytest.raises(ValueError, match="order"):
        sc.fourier_derivative(np.ones(8), order=-1)


# --------------------------------------------------------------------------
# Fourier
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [8, 9, 16])
def test_fourier_matrix_is_skew_and_exact_for_resolved_modes(n):
    D = sc.fourier_diff_matrix(n)
    np.testing.assert_allclose(D, -D.T, atol=1e-13)
    x = sc.fourier_points(n)
    for k in range(1, (n - 1) // 2 + 1):
        np.testing.assert_allclose(D @ np.sin(k * x), k * np.cos(k * x), atol=1e-11)
    # eigenvalues are i k (k = 0, +-1, ..., and 0 for the Nyquist mode)
    ev = np.sort(np.linalg.eigvals(D).imag)
    k = np.fft.fftfreq(n, 1 / n)
    if n % 2 == 0:
        k[n // 2] = 0
    np.testing.assert_allclose(ev, np.sort(k), atol=1e-10)


def test_fourier_matrix_annihilates_nyquist_and_scales_with_length():
    n = 8
    x = sc.fourier_points(n)
    np.testing.assert_allclose(sc.fourier_diff_matrix(n) @ np.cos(4 * x), 0, atol=1e-13)
    L = 3.0
    y = sc.fourier_points(n, L)
    v = np.sin(2 * np.pi * y / L)
    np.testing.assert_allclose(
        sc.fourier_diff_matrix(n, L) @ v,
        2 * np.pi / L * np.cos(2 * np.pi * y / L),
        atol=1e-12,
    )


@pytest.mark.parametrize("order", [1, 2, 3])
def test_fft_derivative_matches_numpy_and_the_matrix(order):
    n = 32
    x = sc.fourier_points(n)
    v = np.exp(np.sin(x))
    k = np.fft.fftfreq(n, 1 / n)
    k[n // 2] = 0
    ref = np.real(np.fft.ifft((1j * k) ** order * np.fft.fft(v)))
    np.testing.assert_allclose(sc.fourier_derivative(v, order), ref, atol=1e-11)
    Dk = np.linalg.matrix_power(sc.fourier_diff_matrix(n), order)
    np.testing.assert_allclose(sc.fourier_derivative(v, order), Dk @ v, atol=1e-9)


def test_fourier_derivative_converges_geometrically():
    ns = [4, 8, 12, 16, 20, 24]
    errs = []
    for n in ns:
        x = sc.fourier_points(n)
        v = 1 / (2 + np.cos(x))
        exact = np.sin(x) / (2 + np.cos(x)) ** 2
        errs.append(np.max(np.abs(sc.fourier_diff_matrix(n) @ v - exact)))
    slope, r2 = _semilog_fit(ns, errs)
    # poles where cos x = -2, |Im x| = arccosh 2: the coefficients decay
    # like exp(-arccosh(2) |k|), and n points resolve |k| < n/2
    assert r2 > 0.98
    assert slope == pytest.approx(-np.arccosh(2.0) / 2, rel=0.25)
