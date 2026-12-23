"""Chapter 3: numerical quadrature.

An integral becomes a weighted sum of function values. Newton-Cotes rules
integrate the interpolant on fixed nodes, composite rules shrink the step h,
Romberg extrapolates the trapezoid sum to h -> 0, and Gauss also chooses the
nodes, which makes n nodes exact for polynomials up to degree 2n - 1. The
weights of any interpolatory rule are the integrals of the Lagrange basis;
their absolute sum decides how much the rule amplifies errors in the data,
which is why equidistant rules of high degree (negative weights) are avoided.
Archimedes' hierarchical sum builds the trapezoid sum level by level from
the surpluses at the new midpoints.

Contents:
    Newton-Cotes        midpoint, trapezoid, simpson, composite_midpoint,
                        composite_trapezoid, composite_simpson
    tabulated data      trapezoid_data, simpson_data
    interpolatory rules interpolatory_weights, newton_cotes, clenshaw_curtis,
                        weight_condition, degree_of_exactness
    extrapolation       romberg (returns the full tableau; bisection or any
                        step sequence)
    hierarchical        HierarchicalResult, archimedes
    Gauss               legendre_jacobi_matrix, gauss_legendre, gauss_quad
    adaptive            AdaptiveResult, adaptive_simpson
    many dimensions     MonteCarloResult, monte_carlo, tensor_trapezoid
    quasi-Monte Carlo   van_der_corput, halton, quasi_monte_carlo
    cost accounting     CountedFunction

Conventions:
    - Errors are written as I - Q (exact minus rule), e.g.
      I - T_h = -(b - a) h^2 / 12 f''(xi). Many texts write the remainder the
      other way round, R = Q - I; then every error term flips its sign
      (R_T = +(b - a) h^2 / 12 f''(xi)) and nothing else changes.
    - Integrands are vectorised: f(x) takes an array of points. Each rule calls
      f once per batch of new points. A constant f may return a scalar.
    - For composite rules n is the number of subintervals; they cost n + 1
      evaluations of f (the midpoint rule: n).
    - H = b - a is the width of one simple rule, h the step of a composite
      rule.
    - For Gauss rules n is the number of nodes; they cost n evaluations.
    - gauss_legendre uses Golub-Welsch with chapter 7's own QR iteration
      (eigen.qr_iteration), not np.linalg.eigh.
    - Results are Python floats. a > b gives the negative integral, a == b
      gives 0.
    - Integrands and data are real; complex values raise a ValueError (split
      a complex f into its real and imaginary part).
    - The d-dimensional rules take f(X) with X of shape (points, d) and
      integrate over the box [a_1, b_1] x ... x [a_d, b_d].
"""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch02_interpolation.interpolation import (
    chebyshev_extrema,
    chebyshev_polynomials,
)
from numprog.part1.ch07_eigenvalues.eigen import qr_iteration

Integrand = Callable[[NDArray[np.float64]], ArrayLike]


@dataclass
class CountedFunction:
    """Wrap an integrand and count how many points it was evaluated at.

    Used to compare rules by their real cost (evaluations of f), not by the
    number of subintervals. An array of shape (points, d), as the
    d-dimensional rules pass it, counts as `points` evaluations.
    """

    f: Integrand
    evaluations: int = 0

    def __call__(self, x: NDArray[np.float64]) -> ArrayLike:
        shape = np.shape(x)
        self.evaluations += int(shape[0] if len(shape) == 2 else np.size(x))
        return self.f(x)


def _sample(f: Integrand, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate f at x, broadcasting a scalar result (constant f) to x.shape."""
    return _real_values(f(x), x.shape)


def _real_values(values: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.float64]:
    """values as float64, broadcast to shape; complex values are rejected."""
    if np.iscomplexobj(values):
        raise ValueError("f returned complex values; integrate Re f and Im f")
    return np.broadcast_to(np.asarray(values, dtype=np.float64), shape)


def _check_n(n: int, name: str = "n") -> int:
    """Require a positive integer (NumPy integers allowed, bool rejected)."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError(f"{name} must be a positive integer, got {n!r}")
    return int(n)


# --------------------------------------------------------------------------
# Newton-Cotes rules
# --------------------------------------------------------------------------


def composite_midpoint(f: Integrand, a: float, b: float, n: int) -> float:
    """Composite midpoint (rectangle) rule with n subintervals of width h.

    M_h = h * (f(a + h/2) + f(a + 3h/2) + ... + f(b - h/2)), h = (b - a) / n.
    Error: I - M_h = +(b - a) h^2 / 24 * f''(xi), order 2, half the
    trapezoid constant with the opposite sign (with R = Q - I:
    R_M = -(b - a) h^2 / 24 * f''(xi)). Exact for degree <= 1: the
    interpolant is a constant, but for a line the error left of the midpoint
    cancels the error right of it. An open rule: f(a) and f(b) are never
    evaluated.

    Raises:
        ValueError: if n is not a positive integer.

    Cost: n evaluations of f.
    """
    n = _check_n(n)
    a, b = float(a), float(b)  # float32 bounds would round the nodes
    h = (b - a) / n
    x = a + h * (np.arange(n) + 0.5)
    return float(h * np.sum(_sample(f, x)))


def composite_trapezoid(f: Integrand, a: float, b: float, n: int) -> float:
    """Composite trapezoid rule with n subintervals of width h = (b - a) / n.

    Error: I - T_h = -(b - a) h^2 / 12 * f''(xi), i.e. order 2 (with the
    remainder R = Q - I: R_T = +(b - a) h^2 / 12 * f''(xi)). Exact for
    degree <= 1. All weights (h/2, h, ..., h, h/2) are positive.

    Raises:
        ValueError: if n is not a positive integer.

    Cost: n + 1 evaluations of f.
    """
    n = _check_n(n)
    a, b = float(a), float(b)
    x = np.linspace(a, b, n + 1)
    y = _sample(f, x)
    h = (b - a) / n
    return float(h * (np.sum(y) - 0.5 * (y[0] + y[-1])))


def composite_simpson(f: Integrand, a: float, b: float, n: int) -> float:
    """Composite Simpson rule with n subintervals (n even), h = (b - a) / n.

    Weights h/3 * (1, 4, 2, 4, ..., 2, 4, 1), all positive: one parabola per
    pair of subintervals. Error: I - S_h = -(b - a) h^4 / 180 * f''''(xi),
    i.e. order 4 (with R = Q - I: R_S = +(b - a) h^4 / 180 * f''''(xi)).
    Exact for degree <= 3.

    Raises:
        ValueError: if n is not a positive even integer.

    Cost: n + 1 evaluations of f.
    """
    n = _check_n(n)
    if n % 2:
        raise ValueError(f"Simpson needs an even number of subintervals, got {n}")
    a, b = float(a), float(b)
    x = np.linspace(a, b, n + 1)
    y = _sample(f, x)
    h = (b - a) / n
    return float(h / 3 * (y[0] + y[-1] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-1:2])))


def midpoint(f: Integrand, a: float, b: float) -> float:
    """Simple midpoint (rectangle) rule H * f((a + b) / 2), H = b - a.

    Error of one step: I - M = +H^3 / 24 * f''(xi) (R = Q - I = -H^3/24 f'').
    Degree of exactness 1, local order 3.

    Cost: 1 evaluation of f.
    """
    return composite_midpoint(f, a, b, 1)


def trapezoid(f: Integrand, a: float, b: float) -> float:
    """Simple trapezoid rule (b - a) / 2 * (f(a) + f(b)).

    Error of one step: I - T = -H^3 / 12 * f''(xi), H = b - a
    (R = Q - I = +H^3/12 f''). Degree of exactness 1, local order 3; the
    composite rule sums (b - a)/h such terms and loses one order.

    Cost: 2 evaluations of f.
    """
    return composite_trapezoid(f, a, b, 1)


def simpson(f: Integrand, a: float, b: float) -> float:
    """Simple Simpson rule (Kepler's barrel rule) (b - a)/6 (f(a) + 4 f(m) + f(b)).

    Error of one step: I - S = -H^5 / 2880 * f''''(xi) with H = b - a, the
    same as -h^5 / 90 * f''''(xi) with the half width h = H/2
    (R = Q - I = +H^5/2880 f''''). Degree of exactness 3, local order 5;
    the composite rule has order 4.

    Cost: 3 evaluations of f.
    """
    return composite_simpson(f, a, b, 2)


# --------------------------------------------------------------------------
# Tabulated data: rules on given (x, y) pairs
# --------------------------------------------------------------------------


def _check_data(x: ArrayLike, y: ArrayLike, least: int) -> tuple[NDArray, NDArray]:
    """Copy (x, y) as float arrays: 1-D, equal length, finite, x increasing."""
    if np.iscomplexobj(x) or np.iscomplexobj(y):
        raise ValueError("x and y must be real")
    x = np.array(x, dtype=np.float64)
    y = np.array(y, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError(
            f"x and y must be 1-D of equal length, got {x.shape}, {y.shape}"
        )
    if len(x) < least:
        raise ValueError(f"x needs at least {least} points, got {len(x)}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("x and y must be finite")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x must be strictly increasing")
    return x, y


def trapezoid_data(x: ArrayLike, y: ArrayLike) -> float:
    """Trapezoid sum through tabulated points (x_i, y_i), any spacing.

    sum_i (x_{i+1} - x_i) (y_i + y_{i+1}) / 2: the integral of the broken
    line through the data. Works on any increasing grid, also a
    non-equidistant one.

    Raises:
        ValueError: if x and y are not 1-D of equal length >= 2, not finite,
            or x is not strictly increasing.

    Cost: O(len(x)) operations, no evaluations of f.
    """
    x, y = _check_data(x, y, 2)
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2))


def simpson_data(x: ArrayLike, y: ArrayLike, rtol: float = 1e-9) -> float:
    """Simpson sum through tabulated points, one parabola per pair of intervals.

    The pairs (x_0, x_1, x_2), (x_2, x_3, x_4), ... must each consist of two
    intervals of equal width; different pairs may have different widths.
    Each pair contributes (width of the pair)/6 * (y_0 + 4 y_1 + y_2).

    Equal halves are required on purpose: for a parabola through
    nodes 0 < c < 1 on [0, 1] the weight of the right end is
    (2 - 3c) / (6 (1 - c)), negative as soon as the middle node lies beyond
    2/3 (see interpolatory_weights). Data with an odd number of intervals or
    unequal halves is better split: Simpson where the pairs are equal, the
    trapezoid rule on the leftover interval.

    Raises:
        ValueError: if len(x) is not odd and >= 3, x is not strictly
            increasing, or the two halves of a pair differ (relative rtol).

    Cost: O(len(x)) operations, no evaluations of f.
    """
    x, y = _check_data(x, y, 3)
    if len(x) % 2 == 0:
        raise ValueError(
            f"x needs an odd number of points (pairs of intervals), got {len(x)}"
        )
    d = np.diff(x)
    left, right = d[0::2], d[1::2]
    if np.any(np.abs(left - right) > rtol * np.maximum(left, right)):
        raise ValueError("x: the two intervals of each pair must have equal width")
    width = left + right
    return float(np.sum(width / 6 * (y[0:-1:2] + 4 * y[1::2] + y[2::2])))


# --------------------------------------------------------------------------
# Interpolatory rules: weights from the nodes
# --------------------------------------------------------------------------


def _check_interval(a: float, b: float) -> tuple[float, float]:
    a, b = float(a), float(b)
    if not (np.isfinite(a) and np.isfinite(b) and a < b):
        raise ValueError(f"need finite a < b, got a = {a}, b = {b}")
    return a, b


def _chebyshev_moments(degree: int) -> NDArray[np.float64]:
    """int_{-1}^{1} T_k(t) dt for k = 0 .. degree: 2/(1 - k^2) for even k, 0 for odd."""
    k = np.arange(degree + 1)
    moments = np.zeros(degree + 1)
    even = k[k % 2 == 0]
    moments[even] = 2.0 / (1.0 - even.astype(np.float64) ** 2)
    return moments


def interpolatory_weights(nodes: ArrayLike, a: float, b: float) -> NDArray[np.float64]:
    """Weights g_i of the interpolatory rule on [a, b] with the given nodes.

    Integrating the interpolation polynomial through (x_i, f(x_i)) gives
    Q(f) = sum_i g_i f(x_i) with g_i = int_a^b L_i(x) dx, the integral of
    the i-th Lagrange basis polynomial. The weights depend only on the
    nodes, never on f, and they are the unique numbers that make the rule
    exact for every polynomial of degree <= m - 1 (m nodes): the moment
    equations sum_i g_i x_i^k = int_a^b x^k dx, k = 0 .. m - 1 (the method
    of undetermined coefficients). The equation for k = 0 says that the
    weights add up to b - a.

    The moment equations are solved in the Chebyshev basis T_k on the
    reference interval [-1, 1] instead of the monomials: the same solution,
    but a far better conditioned matrix than the Vandermonde matrix.

    Args:
        nodes: 1-D array of m >= 1 distinct finite nodes (usually in [a, b]).
        a, b: interval, a < b.

    Returns:
        The weights, in the order of the nodes.

    Raises:
        ValueError: if the nodes are not 1-D, finite and distinct, or if
            a >= b.

    Cost: O(m^3) for one dense m x m solve; no evaluations of f.
    """
    a, b = _check_interval(a, b)
    x = np.array(nodes, dtype=np.float64)
    if x.ndim != 1 or len(x) < 1:
        raise ValueError(f"nodes must be a non-empty 1-D array, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("nodes must be finite")
    if len(np.unique(x)) != len(x):
        raise ValueError("nodes must be distinct")
    t = (2 * x - (a + b)) / (b - a)
    C = chebyshev_polynomials(len(x) - 1, t)  # C[k, i] = T_k(t_i)
    return (b - a) / 2 * np.linalg.solve(C, _chebyshev_moments(len(x) - 1))


def newton_cotes(
    n: int, a: float = 0.0, b: float = 1.0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Nodes and weights of the closed Newton-Cotes rule with n subintervals.

    Equidistant nodes x_i = a + i (b - a) / n, i = 0 .. n, weights
    g_i = int L_i. n = 1 is the trapezoid rule (1/2, 1/2) * (b - a), n = 2
    Simpson's rule (1/6, 4/6, 1/6) * (b - a). Exact for degree n (n odd) or
    n + 1 (n even, by symmetry). For n = 8 and for every n >= 10 some
    weights are negative (n = 9 happens to escape): weight_condition grows
    and the rule amplifies errors in the data, which is why composite rules
    are used instead.

    Raises:
        ValueError: if n is not a positive integer or a >= b.

    Cost: O(n^3) for the weights; no evaluations of f.
    """
    n = _check_n(n)
    a, b = _check_interval(a, b)
    x = np.linspace(a, b, n + 1)
    return x, interpolatory_weights(x, a, b)


def clenshaw_curtis(
    n: int, a: float = -1.0, b: float = 1.0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Nodes and weights of the Clenshaw-Curtis rule with n + 1 nodes.

    The interpolatory rule on chapter 2's chebyshev_extrema,
    x_i = a + (b - a) (1 - cos(i pi / n)) / 2. On [-1, 1] substitute
    x = cos(theta): f(cos theta) is smooth, even and 2 pi-periodic, so it
    has a cosine series, and integrating that series against sin(theta)
    term by term gives the weights in closed form. They are positive for
    every n, so data errors are never amplified, unlike Newton-Cotes with
    n = 8 or n >= 10. Exact for degree n
    (n + 1 for even n).

    Returns:
        (nodes, weights), nodes in ascending order.

    Raises:
        ValueError: if n is not a positive integer or a >= b.

    Cost: O(n^3) for the weights; no evaluations of f.
    """
    n = _check_n(n)
    a, b = _check_interval(a, b)
    x = chebyshev_extrema(n + 1, a, b)
    return x, interpolatory_weights(x, a, b)


def weight_condition(weights: ArrayLike) -> float:
    """Amplification of data errors by a rule: sum |g_i| / |sum g_i|.

    If every value f(x_i) is disturbed by at most eps, the rule's value
    moves by at most eps * sum |g_i| = eps * (b - a) * weight_condition.
    The ratio is 1 exactly when all weights have the same sign (trapezoid,
    Simpson, Gauss, Clenshaw-Curtis), and grows quickly once some weights
    are negative (Newton-Cotes of high degree).

    Raises:
        ValueError: if weights is empty, not finite, or sums to zero.
    """
    w = np.array(weights, dtype=np.float64).ravel()
    if w.size == 0 or not np.all(np.isfinite(w)):
        raise ValueError("weights must be a non-empty array of finite numbers")
    total = float(np.sum(w))
    if total == 0.0:
        raise ValueError("weights must not sum to zero")
    return float(np.sum(np.abs(w)) / abs(total))


def degree_of_exactness(
    nodes: ArrayLike,
    weights: ArrayLike,
    a: float,
    b: float,
    max_degree: int = 40,
    tol: float = 1e-10,
) -> int:
    """Largest d such that the rule integrates every polynomial of degree <= d.

    Tests T_0, T_1, ... (Chebyshev polynomials mapped to [a, b], which span
    the same spaces as the monomials but do not suffer from cancellation)
    until the first one whose error exceeds tol * sum |g_i|.

    Meant for simple rules with few nodes. The test is numerical: an error
    below the threshold counts as exact, so a composite rule with a very
    small step (Simpson from about 1000 subintervals on) is reported with
    too high a degree.

    Returns:
        d (-1 if even constants fail); max_degree if no degree up to
        max_degree fails (the true degree is then at least that).

    Raises:
        ValueError: if nodes and weights differ in shape, a >= b or
            max_degree < 0.

    Cost: O(len(nodes) * max_degree); no evaluations of f.
    """
    a, b = _check_interval(a, b)
    x = np.array(nodes, dtype=np.float64).ravel()
    w = np.array(weights, dtype=np.float64).ravel()
    if x.shape != w.shape or x.size == 0:
        raise ValueError(f"nodes and weights must match, got {x.shape}, {w.shape}")
    if max_degree < 0:
        raise ValueError(f"max_degree must be >= 0, got {max_degree}")
    t = (2 * x - (a + b)) / (b - a)
    rule = chebyshev_polynomials(max_degree, t) @ w
    exact = (b - a) / 2 * _chebyshev_moments(max_degree)
    bad = np.abs(rule - exact) > tol * max(float(np.sum(np.abs(w))), 1e-300)
    return int(np.argmax(bad)) - 1 if np.any(bad) else int(max_degree)


# --------------------------------------------------------------------------
# Romberg extrapolation
# --------------------------------------------------------------------------


def romberg(
    f: Integrand, a: float, b: float, levels: int, ns: ArrayLike | None = None
) -> NDArray[np.float64]:
    """Romberg tableau: Richardson extrapolation of the trapezoid sum.

    The error of the composite trapezoid rule is a series in h^2
    (Euler-Maclaurin), so combining two step sizes removes one term per
    column:

        R[k, 0] = T(h_k),  h_k = (b - a) / 2**k
        R[k, j] = R[k, j-1] + (R[k, j-1] - R[k-1, j-1]) / (4**j - 1)

    Column 1 equals composite Simpson, column 2 Boole's rule. Each row only
    samples the new midpoints, T(h/2) = T(h)/2 + h/2 * sum f(midpoints), so
    no point is evaluated twice. R[k, k] combines k + 1 trapezoid sums and
    is exact for polynomials up to degree 2k + 1.

    Each R[k, j] is the value at h^2 = 0 of the polynomial in h^2 through
    the points (h_i^2, T(h_i)), i = k - j .. k: the tableau is Neville's
    scheme (Chapter 2, aitken_neville) evaluated at 0. That view allows any
    decreasing step sequence h_i = (b - a) / n_i (argument ns), for example
    the slower 1, 2, 3, 4, 6, 8, 12, ...; the divisor 4**j - 1 becomes
    (n_k / n_{k-j})^2 - 1. The error of R[k, k] is of the order of
    h_0^2 h_1^2 ... h_k^2 for a smooth f.

    Args:
        f: vectorised integrand.
        a, b: interval.
        levels: number of rows (>= 1).
        ns: optional strictly increasing positive integers, the numbers of
            subintervals of the rows (len(ns) == levels). Default: bisection
            1, 2, 4, ..., 2**(levels - 1).

    Returns:
        Array of shape (levels, levels), lower triangle filled, upper
        triangle nan. The best estimate is R[-1, -1].

    Raises:
        ValueError: if levels is not a positive integer, or ns is not a
            strictly increasing sequence of levels positive integers.

    Cost: 2**(levels - 1) + 1 evaluations of f; with ns, one evaluation per
    distinct point of all the grids (every shared point is sampled once).
    """
    levels = _check_n(levels, "levels")
    a, b = float(a), float(b)
    if ns is not None:
        return _romberg_steps(f, a, b, levels, ns)
    R = np.full((levels, levels), np.nan)
    ends = _sample(f, np.array([a, b], dtype=np.float64))
    h = b - a
    R[0, 0] = h / 2 * (ends[0] + ends[1])
    for k in range(1, levels):
        mid = a + h * (np.arange(2 ** (k - 1)) + 0.5)
        R[k, 0] = R[k - 1, 0] / 2 + h / 2 * np.sum(_sample(f, mid))
        h /= 2
        for j in range(1, k + 1):
            R[k, j] = R[k, j - 1] + (R[k, j - 1] - R[k - 1, j - 1]) / (4**j - 1)
    return R


def _romberg_steps(
    f: Integrand, a: float, b: float, levels: int, ns: ArrayLike
) -> NDArray[np.float64]:
    """Romberg tableau for the step sequence h_i = (b - a) / ns[i]."""
    raw = list(np.ravel(np.asarray(ns)))
    if len(raw) != levels:
        raise ValueError(f"ns must have levels = {levels} entries, got {len(raw)}")
    steps = [_check_n(n, "ns") for n in raw]
    if any(m <= n for n, m in zip(steps, steps[1:], strict=False)):
        raise ValueError(f"ns must be strictly increasing, got {steps}")
    # every grid point is a + (b - a) * j / n; equal fractions are one point
    points = sorted({Fraction(j, n) for n in steps for j in range(n + 1)})
    index = {p: i for i, p in enumerate(points)}
    t = np.array([float(p) for p in points])
    values = _sample(f, a + (b - a) * t)
    R = np.full((levels, levels), np.nan)
    for k, n in enumerate(steps):
        y = values[[index[Fraction(j, n)] for j in range(n + 1)]]
        R[k, 0] = (b - a) / n * (np.sum(y) - 0.5 * (y[0] + y[-1]))
        for j in range(1, k + 1):
            ratio = (steps[k] / steps[k - j]) ** 2 - 1
            R[k, j] = R[k, j - 1] + (R[k, j - 1] - R[k - 1, j - 1]) / ratio
    return R


# --------------------------------------------------------------------------
# Archimedes: hierarchical (incremental) trapezoid sums
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class HierarchicalResult:
    """Result of archimedes.

    Attributes:
        value: the integral, the sum of all contributions.
        contributions: array of length levels + 1. Entry 0 is the trapezoid
            on [a, b]; entry l is the area of the triangles added on level l.
        surpluses: one array per level l = 1 .. levels with the 2**(l-1)
            hierarchical surpluses f(mid) - (f(left) + f(right)) / 2.
        nodes: all points where f was evaluated, sorted.
    """

    value: float
    contributions: NDArray[np.float64]
    surpluses: tuple[NDArray[np.float64], ...]
    nodes: NDArray[np.float64]


def archimedes(f: Integrand, a: float, b: float, levels: int) -> HierarchicalResult:
    """Archimedes' hierarchical quadrature: refine without discarding anything.

    Start with the trapezoid under the chord from (a, f(a)) to (b, f(b)).
    Level l halves every interval: at each new midpoint the surplus
    s = f(mid) - (f(left) + f(right)) / 2 is how far f lies above the chord,
    and the triangle with that height over the interval of width 2 h_l,
    h_l = (b - a) / 2**l, adds the area s * h_l. After L levels the sum
    equals the composite trapezoid sum with 2**L subintervals, but it was
    built incrementally: stopping, continuing, or refining only where the
    surpluses are large (adaptivity) needs no value twice. For a smooth f
    each level contributes about a quarter of the previous one (exactly a
    quarter for a parabola), Archimedes' geometric series 1 + 1/4 + 1/16 +
    ... = 4/3 for the area of a parabolic segment.

    Args:
        f: vectorised integrand.
        a, b: interval.
        levels: number of refinement levels L >= 0.

    Raises:
        ValueError: if levels is not an integer >= 0.

    Cost: 2**levels + 1 evaluations of f, every old value reused.
    """
    if isinstance(levels, bool) or not isinstance(levels, Integral) or levels < 0:
        raise ValueError(f"levels must be an integer >= 0, got {levels!r}")
    levels = int(levels)
    a, b = float(a), float(b)
    x = np.array([a, b], dtype=np.float64)
    y = _sample(f, x).copy()
    contributions = [(b - a) / 2 * float(y[0] + y[1])]
    surpluses = []
    for level in range(1, levels + 1):
        h = (b - a) / 2**level
        mid = a + h * (2 * np.arange(2 ** (level - 1)) + 1)
        f_mid = _sample(f, mid)
        s = f_mid - (y[:-1] + y[1:]) / 2
        surpluses.append(np.array(s))
        contributions.append(h * float(np.sum(s)))
        # interleave the new points with the old ones
        x_new, y_new = np.empty(2 * len(x) - 1), np.empty(2 * len(x) - 1)
        x_new[0::2], x_new[1::2] = x, mid
        y_new[0::2], y_new[1::2] = y, f_mid
        x, y = x_new, y_new
    contrib = np.array(contributions)
    return HierarchicalResult(
        value=float(np.sum(contrib)),
        contributions=contrib,
        surpluses=tuple(surpluses),
        nodes=np.sort(x),
    )


# --------------------------------------------------------------------------
# Gauss-Legendre via Golub-Welsch
# --------------------------------------------------------------------------


def legendre_jacobi_matrix(n: int) -> NDArray[np.float64]:
    """Jacobi matrix of the Legendre polynomials, size n x n.

    The three-term recurrence of the normalised Legendre polynomials,
    x p_k = beta_k p_{k-1} + beta_{k+1} p_{k+1}, written as a matrix: zero
    diagonal, off-diagonal beta_k = k / sqrt(4 k^2 - 1) for k = 1 .. n - 1.
    Its eigenvalues are the zeros of P_n, i.e. the Gauss nodes.

    Raises:
        ValueError: if n is not a positive integer.

    Cost: O(n^2) memory for the dense matrix, no evaluations of f.
    """
    n = _check_n(n)
    k = np.arange(1, n, dtype=np.float64)
    beta = k / np.sqrt(4 * k * k - 1)
    return np.diag(beta, 1) + np.diag(beta, -1)


def gauss_legendre(n: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Nodes and weights of the n-point Gauss-Legendre rule on [-1, 1].

    Golub-Welsch (Math. Comp. 23, 1969): the nodes are the eigenvalues of the
    Jacobi matrix, the weights are 2 * v[0]**2 with v the normalised
    eigenvectors (2 = integral of 1 over [-1, 1]). Exact for polynomials up
    to degree 2n - 1, and no n-point rule does better: the polynomial
    (x - x_1)^2 ... (x - x_n)^2 of degree 2n is positive, but the rule gives
    it 0. Like every interpolatory rule the weights are g_i = int L_i, and
    since L_i^2 (degree 2n - 2) is integrated exactly, g_i = int L_i^2 > 0.

    Returns:
        (nodes, weights), nodes in ascending order.

    Raises:
        ValueError: if n is not a positive integer.

    The eigenproblem is solved by chapter 7's QR iteration with Wilkinson
    shift. J is tridiagonal, so each step costs only O(n) rotations.

    Cost: O(n^2) per QR step, about 2n steps, so O(n^3) with the
    eigenvectors; no evaluations of f.
    """
    J = legendre_jacobi_matrix(n)
    res = qr_iteration(J, shift=True, compute_vectors=True)
    # qr_iteration returns ascending eigenvalues and matching columns
    return res.eigenvalues, 2.0 * res.eigenvectors[0, :] ** 2


def gauss_quad(f: Integrand, a: float, b: float, n: int) -> float:
    """Integrate f over [a, b] with the n-point Gauss-Legendre rule.

    Maps the nodes affinely, x = (b - a)/2 * t + (a + b)/2.

    Raises:
        ValueError: if n is not a positive integer.

    Cost: n evaluations of f (plus O(n^3) for the nodes).
    """
    t, w = gauss_legendre(n)
    a, b = float(a), float(b)
    half = (b - a) / 2
    return float(half * np.dot(w, _sample(f, half * t + (a + b) / 2)))


# --------------------------------------------------------------------------
# Adaptive Simpson
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class AdaptiveResult:
    """Result of adaptive_simpson.

    Attributes:
        value: the integral.
        error_estimate: sum of the local estimates |S2 - S1| / 15.
        evaluations: number of evaluations of f (= len(nodes)).
        nodes: all points where f was evaluated, sorted.
        converged: False if some interval hit max_depth before its local
            tolerance was met.
    """

    value: float
    error_estimate: float
    evaluations: int
    nodes: NDArray[np.float64]
    converged: bool


def adaptive_simpson(
    f: Integrand, a: float, b: float, tol: float = 1e-8, max_depth: int = 50
) -> AdaptiveResult:
    """Adaptive Simpson rule: subdivide only where the integrand needs it.

    On [a, b] compare one Simpson step S1 with two half steps S2. Both have
    an error ~ h^5 f^(4); halving h divides it by 16, so
    S2 - S1 ~ 15 * (error of S2): if |S2 - S1| <= 15 tol the interval is
    accepted with the extrapolated value S2 + (S2 - S1) / 15 (one Romberg
    step, Boole's rule). Otherwise both halves are treated recursively with
    tol / 2 each, so the local tolerances add up to tol.

    The estimate is a heuristic: the factor 15 assumes a smooth f (a
    continuous f''''), and the first five samples must already see the
    features of f. An oscillation that falls between them, or an interval
    touching a singularity such as that of sqrt(x) at 0, can make it accept
    a value whose true error exceeds tol.

    Every function value is reused: an interval passes f(left), f(mid),
    f(right) on, and testing it costs only the two new quarter points.
    The nodes end up dense where f has a singular derivative or a narrow
    peak and sparse where it is smooth.

    Raises:
        ValueError: if tol <= 0 or max_depth < 1, or if f returns a value
            that is not finite (it would otherwise never pass the test and
            be refined down to max_depth).

    Cost: 5 + 4 * (number of intervals that were split) evaluations of f:
    the first test takes 5 points, each split adds two new quarter points in
    both halves.
    """
    if not tol > 0:
        raise ValueError(f"tol must be positive, got {tol}")
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")
    a, b = float(a), float(b)
    if a == b:
        return AdaptiveResult(0.0, 0.0, 0, np.empty(0), True)
    sign = 1.0
    if a > b:
        a, b, sign = b, a, -1.0

    nodes: list[float] = []
    state = {"converged": True, "error": 0.0}

    def evaluate(*xs: float) -> NDArray[np.float64]:
        nodes.extend(xs)
        values = _sample(f, np.array(xs, dtype=np.float64))
        if not np.all(np.isfinite(values)):
            bad = xs[int(np.argmin(np.isfinite(values)))]
            raise ValueError(f"f is not finite at x = {bad}")
        return values

    def recurse(lo, hi, f_lo, f_mid, f_hi, whole, tol_here, depth):
        mid = (lo + hi) / 2
        f_q1, f_q3 = evaluate((lo + mid) / 2, (mid + hi) / 2)
        left = (mid - lo) / 6 * (f_lo + 4 * f_q1 + f_mid)
        right = (hi - mid) / 6 * (f_mid + 4 * f_q3 + f_hi)
        diff = left + right - whole
        if abs(diff) <= 15 * tol_here or depth >= max_depth:
            if abs(diff) > 15 * tol_here:
                state["converged"] = False
            state["error"] += abs(diff) / 15
            return left + right + diff / 15
        half = tol_here / 2
        return recurse(lo, mid, f_lo, f_q1, f_mid, left, half, depth + 1) + recurse(
            mid, hi, f_mid, f_q3, f_hi, right, half, depth + 1
        )

    f_a, f_m, f_b = evaluate(a, (a + b) / 2, b)
    whole = (b - a) / 6 * (f_a + 4 * f_m + f_b)
    value = recurse(a, b, f_a, f_m, f_b, whole, tol, 1)
    return AdaptiveResult(
        value=sign * float(value),
        error_estimate=float(state["error"]),
        evaluations=len(nodes),
        nodes=np.sort(np.array(nodes)),
        converged=bool(state["converged"]),
    )


# --------------------------------------------------------------------------
# Many dimensions: Monte Carlo vs. tensor-product rules
# --------------------------------------------------------------------------


def _box(a: ArrayLike, b: ArrayLike) -> tuple[NDArray, NDArray]:
    a = np.atleast_1d(np.asarray(a, dtype=np.float64))
    b = np.atleast_1d(np.asarray(b, dtype=np.float64))
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError(
            f"a and b must be 1-D of equal length, got {a.shape}, {b.shape}"
        )
    return a, b


@dataclass(frozen=True)
class MonteCarloResult:
    """Monte Carlo estimate and its standard error (one standard deviation)."""

    value: float
    std_error: float


def monte_carlo(
    f: Callable[[NDArray[np.float64]], ArrayLike],
    a: ArrayLike,
    b: ArrayLike,
    n: int,
    seed: int = 0,
) -> MonteCarloResult:
    """Plain Monte Carlo integration over a d-dimensional box.

    Draw n uniform points X_k in the box; the integral is
    vol * mean(f(X_k)). By the central limit theorem the error is about
    vol * std(f) / sqrt(n): order 1/2 in n, *independent of the dimension*.
    The standard error is estimated from the same samples.

    A tensor-product rule with m points per axis costs N = m^d evaluations
    and has error h^2 ~ N^(-2/d) (trapezoid); for d > 4 Monte Carlo's
    N^(-1/2) wins, which is why high-dimensional integrals (statistical
    physics, Bayesian inference, rendering) are sampled.

    Args:
        f: integrand, takes an array of shape (n, d).
        a, b: lower and upper corner of the box, length d.
        n: number of samples.
        seed: seed of np.random.default_rng. The default makes every call
            return the same estimate; pass different seeds for independent
            repetitions.

    Raises:
        ValueError: for a malformed box or n < 1.

    Cost: n evaluations of f.
    """
    a, b = _box(a, b)
    n = _check_n(n)
    rng = np.random.default_rng(seed)
    X = a + (b - a) * rng.random((n, len(a)))
    values = _real_values(f(X), (n,))
    volume = float(np.prod(b - a))
    std = float(np.std(values, ddof=1)) if n > 1 else np.inf
    return MonteCarloResult(
        value=volume * float(np.mean(values)),
        std_error=float(abs(volume) * std / np.sqrt(n)),
    )


def tensor_trapezoid(
    f: Callable[[NDArray[np.float64]], ArrayLike],
    a: ArrayLike,
    b: ArrayLike,
    m: int,
) -> float:
    """Tensor-product trapezoid rule with m points per axis on a d-dim box.

    The weights are products of the 1D trapezoid weights. Exact for
    functions linear in each variable; error O(h^2) with
    h = (b_i - a_i) / (m - 1), but the cost m^d explodes with the dimension
    (curse of dimensionality).

    Raises:
        ValueError: for a malformed box or m < 2.

    Cost: m^d evaluations of f (in one call).
    """
    a, b = _box(a, b)
    if _check_n(m, "m") < 2:
        raise ValueError(f"need m >= 2 points per axis, got {m}")
    axes = [np.linspace(lo, hi, m) for lo, hi in zip(a, b, strict=True)]
    w1 = np.ones(m)
    w1[[0, -1]] = 0.5
    grids = np.meshgrid(*axes, indexing="ij")
    X = np.stack([g.ravel() for g in grids], axis=1)
    W = np.ones(1)
    for lo, hi in zip(a, b, strict=True):
        W = np.multiply.outer(W, w1 * (hi - lo) / (m - 1)).ravel()
    values = _real_values(f(X), (len(X),))
    return float(W @ values)


# --------------------------------------------------------------------------
# Quasi-Monte Carlo: low-discrepancy points instead of random ones
# --------------------------------------------------------------------------


def _first_primes(count: int) -> tuple[int, ...]:
    """The first `count` primes by trial division (count is small)."""
    primes: list[int] = []
    k = 2
    while len(primes) < count:
        if all(k % p for p in primes if p * p <= k):
            primes.append(k)
        k += 1
    return tuple(primes)


#: bases of the Halton coordinates: the first 64 primes (2 .. 311)
_PRIMES = _first_primes(64)
HALTON_MAX_DIM = len(_PRIMES)


def van_der_corput(n: int, base: int = 2, start: int = 1) -> NDArray[np.float64]:
    """The points phi_b(k), k = start .. start + n - 1, of the van der Corput sequence.

    phi_b(k) mirrors the base-b digits of k at the radix point:
    k = 6 = 110_2 gives 0.011_2 = 3/8. Each new point lands in the largest
    remaining gap, so every prefix of length N fills [0, 1) with gaps of
    size about 1/N, more evenly than N random points.

    Raises:
        ValueError: if n < 1, base is not an integer >= 2 or start is not an
            integer >= 0.

    Cost: O(n log_b(start + n)), vectorised.
    """
    n = _check_n(n)
    if isinstance(base, bool) or not isinstance(base, Integral) or base < 2:
        raise ValueError(f"base must be an integer >= 2, got {base!r}")
    if isinstance(start, bool) or not isinstance(start, Integral) or start < 0:
        raise ValueError(f"start must be an integer >= 0, got {start!r}")
    k = np.arange(start, start + n, dtype=np.int64)
    x = np.zeros(n)
    scale = 1.0 / base
    while np.any(k > 0):
        k, digit = np.divmod(k, base)
        x += digit * scale
        scale /= base
    return x


def halton(n: int, d: int, skip: int = 1) -> NDArray[np.float64]:
    """The first n points of the d-dimensional Halton sequence, shape (n, d).

    Coordinate j is the van der Corput sequence in the j-th prime base
    (2, 3, 5, ...). Different bases keep the coordinates from repeating each
    other's pattern. skip = 1 drops the point 0 (the corner of the cube).
    Large bases need many points before they fill [0, 1]: in high dimensions
    pairs of neighbouring coordinates are strongly correlated for small n,
    which is why Sobol points (base 2 everywhere) behave better there.

    Raises:
        ValueError: if n < 1, d < 1, d > HALTON_MAX_DIM (64) or skip < 0.

    Cost: O(n d log n).
    """
    n = _check_n(n)
    if not 1 <= d <= len(_PRIMES):
        raise ValueError(f"d must lie in 1..{len(_PRIMES)}, got {d}")
    return np.column_stack([van_der_corput(n, p, start=skip) for p in _PRIMES[:d]])


def quasi_monte_carlo(
    f: Callable[[NDArray[np.float64]], ArrayLike],
    a: ArrayLike,
    b: ArrayLike,
    n: int,
) -> float:
    """Integrate over a d-dimensional box with n Halton points instead of random ones.

    The estimate is vol * mean(f(X_k)) as in monte_carlo, but the points are
    deterministic and evenly spread. The Koksma-Hlawka inequality bounds the
    error by (variation of f) * (discrepancy of the points), and the
    discrepancy of Halton points is O((log N)^d / N): almost order 1 instead
    of Monte Carlo's 1/2. The (log N)^d factor means the advantage shows up
    later in high dimensions. There is no free error estimate (randomised
    QMC, i.e. several randomly shifted copies of the points, adds one).

    Raises:
        ValueError: for a malformed box, n < 1 or more than HALTON_MAX_DIM (64)
            dimensions.

    Cost: n evaluations of f.
    """
    a, b = _box(a, b)
    X = a + (b - a) * halton(n, len(a))
    values = _real_values(f(X), (len(X),))
    return float(np.prod(b - a)) * float(np.mean(values))
