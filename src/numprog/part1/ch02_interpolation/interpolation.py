"""Chapter 2a: polynomial interpolation and splines.

Through n + 1 points with distinct nodes there is exactly one polynomial of
degree <= n. The basis it is written in changes cost and stability, not the
polynomial itself.

Contents:
    monomial basis      vandermonde_matrix, vandermonde_interp, monomial_eval
    Lagrange basis      lagrange_eval, barycentric_weights, barycentric_eval
    Newton basis        divided_differences, newton_eval
    Hermite             hermite_interp, hermite_eval (repeated nodes)
    Neville scheme      aitken_neville
    node choice         chebyshev_nodes (roots), chebyshev_extrema
    error               node_polynomial, interpolation_error_bound
    Chebyshev series    chebyshev_polynomials, chebyshev_coefficients,
                        chebyshev_eval (Clenshaw)
    piecewise           piecewise_linear, cubic_hermite_basis, cubic_hermite
    splines             CubicSpline, cubic_spline (natural, clamped,
                        not-a-knot, periodic; moments), spline_slopes
                        (slope form), NaturalCubicSpline, natural_cubic_spline
    B-splines           bspline_basis, bspline_eval (Cox-de Boor)
    Lebesgue constant   lebesgue_function, lebesgue_constant
    Bezier curves       de_casteljau, bezier_curve

Conventions:
    - Polynomial coefficients are in ascending order: c[k] multiplies x**k.
    - Evaluation functions accept a scalar or an array x and return an array
      of the same shape (0-d for scalar input).
    - All data is real. Complex nodes, values, coefficients or points raise
      ValueError instead of losing their imaginary part in the float64
      copy; interpolate Re and Im separately.
"""

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from math import factorial

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch04_direct_solvers.linear_direct import thomas


def _real(values: ArrayLike, name: str, copy: bool = False) -> NDArray[np.float64]:
    """values as a float64 array (a new one if copy); complex is refused.

    A float64 cast of a complex array keeps only the real part (with a
    mere ComplexWarning), so a complex input would silently give the
    interpolant of Re y.

    Raises:
        ValueError: if values is complex.
    """
    if np.iscomplexobj(values):
        raise ValueError(
            f"{name} must be real (a float64 copy would drop the imaginary "
            "part); treat Re and Im separately"
        )
    if copy:
        return np.array(values, dtype=np.float64)
    return np.asarray(values, dtype=np.float64)


def _check_nodes(x: ArrayLike, y: ArrayLike) -> tuple[NDArray, NDArray]:
    """Validate interpolation data and return it as float arrays (copies).

    Raises:
        ValueError: if x or y is complex or not 1-D, the lengths differ,
            there is no node at all, or two nodes coincide.
    """
    x = _real(x, "nodes", copy=True)
    y = _real(y, "values", copy=True)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("nodes and values must be 1-D arrays")
    if len(x) != len(y):
        raise ValueError(f"{len(x)} nodes but {len(y)} values")
    if len(x) == 0:
        raise ValueError("at least one node is required")
    if len(np.unique(x)) != len(x):
        raise ValueError("nodes must be distinct")
    return x, y


# --------------------------------------------------------------------------
# Monomial basis
# --------------------------------------------------------------------------


def vandermonde_matrix(x: ArrayLike, degree: int | None = None) -> NDArray:
    """Vandermonde matrix V with V[i, k] = x_i**k.

    Args:
        x: 1-D array of points.
        degree: highest power; defaults to len(x) - 1 (square matrix, the
            interpolation case). A smaller degree gives the tall matrix of a
            least squares polynomial fit.

    Returns:
        Array of shape (len(x), degree + 1).

    Cost: O(len(x) * degree).
    """
    x = _real(x, "x")
    if degree is None:
        degree = len(x) - 1
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")
    # each column is the previous one times x, no explicit powers needed
    V = np.empty((len(x), degree + 1))
    V[:, 0] = 1.0
    for k in range(1, degree + 1):
        V[:, k] = V[:, k - 1] * x
    return V


def vandermonde_interp(x: ArrayLike, y: ArrayLike) -> NDArray:
    """Coefficients of the interpolation polynomial in the monomial basis.

    Solves V c = y with the square Vandermonde matrix. Simple, but V becomes
    extremely ill-conditioned as the number of nodes grows (see notebook 02).

    Returns:
        Coefficients c in ascending order, p(x) = sum_k c[k] x**k.

    Raises:
        ValueError: see _check_nodes.

    Cost: O(n^3) for n nodes (dense solve).
    """
    x, y = _check_nodes(x, y)
    return np.linalg.solve(vandermonde_matrix(x), y)


def monomial_eval(coeffs: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Evaluate p(x) = sum_k coeffs[k] x**k with Horner's scheme.

    p(x) = c0 + x (c1 + x (c2 + ... + x c_n)): start with the highest
    coefficient, then repeatedly multiply by x and add the next one.

    Raises:
        ValueError: if coeffs or x is complex.

    Cost: O(n) per point, n multiplications and n additions.
    """
    coeffs = _real(coeffs, "coeffs")
    x = _real(x, "x")
    result = np.zeros_like(x)
    for c in coeffs[::-1]:
        result = result * x + c
    return result


# --------------------------------------------------------------------------
# Lagrange basis
# --------------------------------------------------------------------------


def lagrange_eval(
    x_nodes: ArrayLike, y_nodes: ArrayLike, x: ArrayLike
) -> NDArray[np.float64]:
    """Evaluate the interpolation polynomial in Lagrange form.

    p(x) = sum_j y_j L_j(x) with the basis polynomials
    L_j(x) = prod_{m != j} (x - x_m) / (x_j - x_m), which are 1 at x_j and 0
    at every other node. No coefficients have to be computed, but every
    evaluation redoes all products.

    Raises:
        ValueError: see _check_nodes.

    Cost: O(n^2) per point.
    """
    x_nodes, y_nodes = _check_nodes(x_nodes, y_nodes)
    x = _real(x, "x")
    result = np.zeros_like(x)
    for j, (xj, yj) in enumerate(zip(x_nodes, y_nodes, strict=True)):
        basis = np.ones_like(x)
        for m, xm in enumerate(x_nodes):
            if m != j:
                basis *= (x - xm) / (xj - xm)
        result += yj * basis
    return result


def barycentric_weights(x_nodes: ArrayLike) -> NDArray[np.float64]:
    """Weights w_j = 1 / prod_{m != j} (x_j - x_m) of the barycentric form.

    They depend only on the nodes, so they are computed once (O(n^2)) and
    every evaluation afterwards costs O(n). The raw products underflow or
    overflow for a few hundred nodes, so they are accumulated as sums of
    logarithms, log|w_j| = -sum_m log|x_j - x_m|, with the sign counted
    separately; the largest log is subtracted before exponentiating. The
    barycentric form is invariant to a common factor, so the weights are
    returned scaled to max |w_j| = 1 (for thousands of Chebyshev nodes as
    well).

    Raises:
        ValueError: if the nodes are not 1-D, empty or not distinct.

    Cost: O(n^2).
    """
    x, _ = _check_nodes(x_nodes, np.zeros(np.size(x_nodes)))
    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    log_w = -np.sum(np.log(np.abs(diff)), axis=1)
    negative = np.count_nonzero(diff < 0, axis=1)
    sign = 1.0 - 2.0 * (negative % 2)
    return sign * np.exp(log_w - log_w.max())


def barycentric_eval(
    x_nodes: ArrayLike,
    y_nodes: ArrayLike,
    x: ArrayLike,
    weights: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Evaluate the interpolation polynomial in the (second) barycentric form.

        p(x) = sum_j w_j y_j / (x - x_j)  /  sum_j w_j / (x - x_j).

    It is the Lagrange form divided by the interpolant of the constant 1
    (which is 1), so the common factor prod (x - x_m) cancels. O(n) per
    point, and numerically stable for well-distributed nodes such as
    Chebyshev nodes, even for hundreds of them (Berrut and Trefethen 2004).
    At a node the formula is 0/0, so there y_j is returned directly.

    Args:
        weights: output of barycentric_weights, to reuse them for new values
            y; computed if None.

    Raises:
        ValueError: see _check_nodes, or weights of the wrong length.

    Cost: O(n) per point (+ O(n^2) once for the weights).
    """
    x_nodes, y_nodes = _check_nodes(x_nodes, y_nodes)
    w = barycentric_weights(x_nodes) if weights is None else _real(weights, "weights")
    if w.shape != x_nodes.shape:
        raise ValueError(f"{len(w)} weights for {len(x_nodes)} nodes")
    x = _real(x, "x")
    diff = x[..., None] - x_nodes
    exact = diff == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = w / diff
        result = (terms @ y_nodes) / terms.sum(axis=-1)
    hit = exact.any(axis=-1)
    if np.any(hit):
        result = np.where(hit, (exact * y_nodes).sum(axis=-1), result)
    return result


# --------------------------------------------------------------------------
# Newton basis
# --------------------------------------------------------------------------


def divided_differences(x_nodes: ArrayLike, y_nodes: ArrayLike) -> NDArray:
    """Coefficients of the Newton form via divided differences.

    Newton form: p(x) = c_0 + c_1 (x - x_0) + c_2 (x - x_0)(x - x_1) + ...
    with c_k = f[x_0, ..., x_k]. The divided differences satisfy
        f[x_i] = y_i,
        f[x_i, ..., x_{i+k}] = (f[x_{i+1}, ..., x_{i+k}] - f[x_i, ..., x_{i+k-1}])
                               / (x_{i+k} - x_i).
    Only the top diagonal of the triangular table is needed, so one vector is
    updated in place: after step k, entry i (i >= k) holds f[x_{i-k}, ..., x_i].
    Adding a node later only needs one more step (unlike the monomial basis).

    Returns:
        Array c of length n + 1.

    Raises:
        ValueError: see _check_nodes.

    Cost: O(n^2).
    """
    x_nodes, coeffs = _check_nodes(x_nodes, y_nodes)
    coeffs = coeffs.copy()
    for k in range(1, len(x_nodes)):
        # the right-hand side is evaluated before the assignment, so it still
        # uses the differences of order k - 1
        coeffs[k:] = (coeffs[k:] - coeffs[k - 1 : -1]) / (x_nodes[k:] - x_nodes[:-k])
    return coeffs


def newton_eval(
    x_nodes: ArrayLike, coeffs: ArrayLike, x: ArrayLike
) -> NDArray[np.float64]:
    """Evaluate the Newton form with a Horner-like scheme.

    p(x) = c_0 + (x - x_0)(c_1 + (x - x_1)(c_2 + ... + (x - x_{n-1}) c_n)).

    Args:
        x_nodes: the nodes used in divided_differences.
        coeffs: output of divided_differences, same length as x_nodes.
        x: evaluation points, scalar or array.

    Raises:
        ValueError: if x_nodes and coeffs have different lengths.

    Cost: O(n) per point.
    """
    x_nodes, coeffs = _check_nodes(x_nodes, coeffs)
    x = _real(x, "x")
    result = np.full_like(x, coeffs[-1])
    for k in range(len(x_nodes) - 2, -1, -1):
        result = result * (x - x_nodes[k]) + coeffs[k]
    return result


# --------------------------------------------------------------------------
# Hermite interpolation
# --------------------------------------------------------------------------


def hermite_interp(
    x_nodes: ArrayLike, values: Sequence[Sequence[float]]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Newton coefficients of the Hermite interpolant (values and derivatives).

    values[i] = [f(x_i), f'(x_i), ..., f^(m_i - 1)(x_i)]: node i is
    prescribed m_i conditions, and the polynomial has degree
    sum(m_i) - 1. Divided differences still work if node x_i is repeated
    m_i times, with the limit of a difference quotient on equal nodes:

        f[x_i, ..., x_i] (k + 1 equal nodes) = f^(k)(x_i) / k!.

    All other entries use the usual recursion. Without derivatives this is
    exactly divided_differences; with one node it is the Taylor polynomial.

    Returns:
        (z, c): the repeated nodes and the Newton coefficients, for
        hermite_eval(z, c, x).

    Raises:
        ValueError: for repeated x_nodes, a length mismatch, or a node
            without any condition.

    Cost: O(N^2) for N = sum(m_i) conditions.
    """
    x_nodes = _real(x_nodes, "x_nodes")
    if x_nodes.ndim != 1 or len(x_nodes) != len(values) or len(x_nodes) == 0:
        raise ValueError("need one list of values per node")
    if len(np.unique(x_nodes)) != len(x_nodes):
        raise ValueError("nodes must be distinct (repeat derivatives instead)")
    if any(len(v) == 0 for v in values):
        raise ValueError("every node needs at least the function value")
    z = np.repeat(x_nodes, [len(v) for v in values])
    derivs = [_real(v, "values") for v in values]
    first = np.concatenate([np.full(len(v), v[0]) for v in derivs])
    node_of = np.repeat(np.arange(len(x_nodes)), [len(v) for v in values])
    table = first.copy()  # entry j: f[z_j, ..., z_{j+k}] after step k
    coeffs = [table[0]]
    for k in range(1, len(z)):
        new = np.empty(len(z) - k)
        for i in range(k, len(z)):
            if z[i] == z[i - k]:  # k + 1 equal nodes: k-th derivative / k!
                new[i - k] = derivs[node_of[i]][k] / factorial(k)
            else:
                new[i - k] = (table[i - k + 1] - table[i - k]) / (z[i] - z[i - k])
        table = new
        coeffs.append(table[0])
    return z, np.array(coeffs)


def hermite_eval(z: ArrayLike, coeffs: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Evaluate the Newton form on repeated nodes z (output of hermite_interp).

    The same Horner-like scheme as newton_eval, which requires distinct
    nodes and would reject z.

    Cost: O(N) per point.
    """
    z = _real(z, "z")
    coeffs = _real(coeffs, "coeffs")
    if z.shape != coeffs.shape or z.ndim != 1 or len(z) == 0:
        raise ValueError("z and coeffs must be 1-D of the same length")
    x = _real(x, "x")
    result = np.full_like(x, coeffs[-1])
    for k in range(len(z) - 2, -1, -1):
        result = result * (x - z[k]) + coeffs[k]
    return result


# --------------------------------------------------------------------------
# Aitken-Neville scheme
# --------------------------------------------------------------------------


def aitken_neville(x_nodes: ArrayLike, y_nodes: ArrayLike, x: float) -> NDArray:
    """Value of the interpolation polynomial at x, with the full Neville scheme.

    P[i, k] denotes the polynomial through the k + 1 nodes x_{i-k}, ..., x_i,
    evaluated at x. Start with P[i, 0] = y_i and combine two neighbours:
        P[i, k] = ((x - x_{i-k}) P[i, k-1] - (x - x_i) P[i-1, k-1])
                  / (x_i - x_{i-k}).
    Both polynomials on the right agree on the shared nodes x_{i-k+1..i-1};
    the weights make the result also hit x_{i-k} and x_i.

    Returns:
        Table of shape (n + 1, n + 1); entries with k > i are nan. The value
        p(x) is table[n, n]. Returning the whole scheme makes the recursion
        visible (see notebook 02).

    Raises:
        ValueError: see _check_nodes.

    Cost: O(n^2) for one point x.
    """
    x_nodes, y_nodes = _check_nodes(x_nodes, y_nodes)
    n = len(x_nodes)
    table = np.full((n, n), np.nan)
    table[:, 0] = y_nodes
    for k in range(1, n):
        for i in range(k, n):
            table[i, k] = (
                (x - x_nodes[i - k]) * table[i, k - 1]
                - (x - x_nodes[i]) * table[i - 1, k - 1]
            ) / (x_nodes[i] - x_nodes[i - k])
    return table


# --------------------------------------------------------------------------
# Node choice
# --------------------------------------------------------------------------


def chebyshev_nodes(n_points: int, a: float = -1.0, b: float = 1.0) -> NDArray:
    """Chebyshev nodes: roots of T_n mapped from [-1, 1] to [a, b].

    x_k = (a + b)/2 + (b - a)/2 * cos((2k + 1) pi / (2 n_points)),
    k = 0, ..., n_points - 1. They cluster towards the interval ends, which
    minimises max |(x - x_0) ... (x - x_n)| over the interval and avoids the
    Runge oscillations of equidistant nodes.

    Returns:
        Sorted (ascending) 1-D array of n_points nodes, all inside (a, b).

    Raises:
        ValueError: if n_points < 1 or a >= b.

    Cost: O(n_points).
    """
    if n_points < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points}")
    if a >= b:
        raise ValueError(f"need a < b, got a = {a}, b = {b}")
    k = np.arange(n_points)
    t = np.cos((2 * k + 1) * np.pi / (2 * n_points))[::-1]  # cos is decreasing
    return (a + b) / 2 + (b - a) / 2 * t


def chebyshev_extrema(n_points: int, a: float = -1.0, b: float = 1.0) -> NDArray:
    """Chebyshev extrema (Chebyshev-Lobatto points) mapped to [a, b].

    x_j = (a + b)/2 + (b - a)/2 * cos(j pi / n), j = 0, ..., n = n_points - 1:
    the points where T_n reaches +-1, both interval ends included. Like the
    roots (chebyshev_nodes) they cluster towards the ends; including the ends
    is handy for splines and for joining pieces.

    Returns:
        Sorted (ascending) 1-D array of n_points nodes, the first equal to a
        and the last equal to b.

    Raises:
        ValueError: if n_points < 2 or a >= b.

    Cost: O(n_points).
    """
    if n_points < 2:
        raise ValueError(f"n_points must be >= 2, got {n_points}")
    if a >= b:
        raise ValueError(f"need a < b, got a = {a}, b = {b}")
    j = np.arange(n_points)
    t = np.cos(j * np.pi / (n_points - 1))[::-1]
    t[0], t[-1] = -1.0, 1.0  # exact ends (cos(pi) is exact, cos(0) too)
    return (a + b) / 2 + (b - a) / 2 * t


# --------------------------------------------------------------------------
# Interpolation error
# --------------------------------------------------------------------------


def node_polynomial(x_nodes: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """The node polynomial omega(x) = (x - x_0)(x - x_1) ... (x - x_n).

    It is the only part of the interpolation error that the choice of nodes
    controls (see interpolation_error_bound). Chebyshev roots make
    max |omega| on [-1, 1] as small as possible: 2^(-n) for n + 1 nodes.

    Raises:
        ValueError: if x_nodes is empty or not one-dimensional.

    Cost: O(n) per point.
    """
    nodes = _real(x_nodes, "x_nodes")
    if nodes.ndim != 1 or len(nodes) == 0:
        raise ValueError("x_nodes must be a non-empty 1-D array")
    x = _real(x, "x")
    out = np.ones_like(x)
    for xi in nodes:
        out = out * (x - xi)
    return out


def interpolation_error_bound(
    x_nodes: ArrayLike, x: ArrayLike, derivative_bound: float
) -> NDArray[np.float64]:
    """Bound on |f(x) - p(x)| for the interpolant p of f in n + 1 nodes.

    The error of polynomial interpolation is
        f(x) - p(x) = f^(n+1)(xi) / (n+1)! * omega(x)
    for some xi in the smallest interval holding x and all nodes. With
    |f^(n+1)| <= derivative_bound there:
        |f(x) - p(x)| <= derivative_bound / (n+1)! * |omega(x)|.

    Args:
        x_nodes: the n + 1 interpolation nodes.
        x: point(s) where the bound is wanted.
        derivative_bound: an upper bound M >= 0 of |f^(n+1)|.

    Raises:
        ValueError: if derivative_bound < 0 or x_nodes is empty.

    Cost: O(n) per point.
    """
    if derivative_bound < 0:
        raise ValueError(f"derivative_bound must be >= 0, got {derivative_bound}")
    omega = node_polynomial(x_nodes, x)
    n_points = len(np.asarray(x_nodes))
    return derivative_bound / factorial(n_points) * np.abs(omega)


# --------------------------------------------------------------------------
# Chebyshev polynomials and approximation
# --------------------------------------------------------------------------


def _to_reference(x: ArrayLike, a: float, b: float) -> NDArray[np.float64]:
    """Map [a, b] affinely onto [-1, 1]."""
    if a >= b:
        raise ValueError(f"need a < b, got a = {a}, b = {b}")
    return (2 * _real(x, "x") - (a + b)) / (b - a)


def chebyshev_polynomials(degree: int, x: ArrayLike) -> NDArray[np.float64]:
    """T_0(x), ..., T_degree(x) from the three-term recurrence.

    T_0 = 1, T_1 = x, T_{k+1}(x) = 2 x T_k(x) - T_{k-1}(x). On [-1, 1],
    T_k(cos t) = cos(k t), so |T_k| <= 1 there.

    Returns:
        Array of shape (degree + 1, *np.shape(x)); row k holds T_k(x).

    Raises:
        ValueError: if degree < 0.

    Cost: O(degree) per point.
    """
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")
    x = _real(x, "x")
    T = np.empty((degree + 1, *x.shape))
    T[0] = 1.0
    if degree >= 1:
        T[1] = x
    for k in range(1, degree):
        T[k + 1] = 2 * x * T[k] - T[k - 1]
    return T


def chebyshev_coefficients(
    f, degree: int, a: float = -1.0, b: float = 1.0
) -> NDArray[np.float64]:
    """Coefficients c_0..c_n of p = sum c_k T_k interpolating f at Chebyshev roots.

    With the n + 1 roots t_j of T_{n+1} the T_k are discretely orthogonal,
    so the interpolant needs no linear system:
        c_k = 2/(n+1) * sum_j f(x_j) T_k(t_j),   c_0 with 1/(n+1) instead.
    The c_k approximate the coefficients of the Chebyshev series of f; for a
    smooth f they decay geometrically, which is why a few terms suffice.

    Args:
        f: vectorised function on [a, b].
        degree: n >= 0.
        a, b: the interval (mapped to [-1, 1]).

    Raises:
        ValueError: if degree < 0, a >= b or f does not return n + 1 values.

    Cost: n + 1 evaluations of f and O(n^2) flops.
    """
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")
    if a >= b:
        raise ValueError(f"need a < b, got a = {a}, b = {b}")
    n1 = degree + 1
    t = np.cos((2 * np.arange(n1) + 1) * np.pi / (2 * n1))
    fx = _real(f((a + b) / 2 + (b - a) / 2 * t), "f(x)")
    if fx.shape != (n1,):
        raise ValueError(f"f must return {n1} values for {n1} points")
    c = 2.0 / n1 * chebyshev_polynomials(degree, t) @ fx
    c[0] /= 2
    return c


def chebyshev_eval(
    coeffs: ArrayLike, x: ArrayLike, a: float = -1.0, b: float = 1.0
) -> NDArray[np.float64]:
    """Evaluate sum_k c_k T_k(t) at t = x mapped from [a, b] (Clenshaw).

    Clenshaw's recurrence b_k = c_k + 2 t b_{k+1} - b_{k+2} is the Chebyshev
    analogue of Horner's scheme and just as stable.

    Raises:
        ValueError: if coeffs is empty, coeffs or x is complex, or a >= b.

    Cost: O(n) per point.
    """
    c = _real(coeffs, "coeffs")
    if c.ndim != 1 or len(c) == 0:
        raise ValueError("coeffs must be a non-empty 1-D array")
    t = _to_reference(x, a, b)
    b1 = np.zeros_like(t)
    b2 = np.zeros_like(t)
    for ck in c[:0:-1]:
        b1, b2 = ck + 2 * t * b1 - b2, b1
    return c[0] + t * b1 - b2


# --------------------------------------------------------------------------
# Piecewise interpolation
# --------------------------------------------------------------------------


def _check_increasing(
    x_nodes: ArrayLike, y_nodes: ArrayLike
) -> tuple[NDArray, NDArray]:
    """Nodes and values as float arrays; at least 2 strictly increasing nodes."""
    x, y = _check_nodes(x_nodes, y_nodes)
    if len(x) < 2:
        raise ValueError("need at least 2 nodes")
    if np.any(np.diff(x) <= 0):
        raise ValueError("nodes must be strictly increasing")
    return x, y


def piecewise_linear(
    x_nodes: ArrayLike, y_nodes: ArrayLike, x: ArrayLike
) -> NDArray[np.float64]:
    """The broken line through the points: on [x_i, x_{i+1}] the chord.

    A spline of degree 1: continuous, not differentiable at the nodes. Its
    error is at most h^2/8 max |f''|, so it converges like O(h^2) for any
    node distribution, with no Runge effect. Outside [x_0, x_n] the first or
    last chord is extended.

    Raises:
        ValueError: if there are fewer than 2 nodes or they are not strictly
            increasing.

    Cost: O(log n) per point (binary search for the interval).
    """
    xn, yn = _check_increasing(x_nodes, y_nodes)
    x = _real(x, "x")
    i = np.clip(np.searchsorted(xn, x, side="right") - 1, 0, len(xn) - 2)
    w = (x - xn[i]) / (xn[i + 1] - xn[i])
    return (1 - w) * yn[i] + w * yn[i + 1]


def cubic_hermite_basis(t: ArrayLike) -> NDArray[np.float64]:
    """The four cubic Hermite basis polynomials on [0, 1].

        H_0(t) = 1 - 3t^2 + 2t^3    value 1 at t = 0
        H_1(t) = t - 2t^2 + t^3     slope 1 at t = 0
        H_2(t) = 3t^2 - 2t^3        value 1 at t = 1
        H_3(t) = -t^2 + t^3         slope 1 at t = 1
    Each has value or slope 1 in exactly one of the four conditions and 0 in
    the other three. On [x_i, x_{i+1}] with t = (x - x_i)/h the cubic with
    values y_i, y_{i+1} and slopes s_i, s_{i+1} is
        y_i H_0(t) + h s_i H_1(t) + y_{i+1} H_2(t) + h s_{i+1} H_3(t):
    the slopes carry a factor h because dt/dx = 1/h.

    Returns:
        Array of shape (4, *np.shape(t)).

    Cost: O(1) per point.
    """
    t = _real(t, "t")
    t2 = t * t
    t3 = t2 * t
    return np.stack([1 - 3 * t2 + 2 * t3, t - 2 * t2 + t3, 3 * t2 - 2 * t3, t3 - t2])


# --------------------------------------------------------------------------
# Cubic splines
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CubicSpline:
    """A cubic polynomial on every interval [x_i, x_{i+1}].

    The splines of cubic_spline are C^2 overall; the piecewise Hermite
    cubics of cubic_hermite are only C^1. On interval i, with d = t - x_i:
        s(t) = a_i + b_i d + c_i d^2 + d3_i d^3,   coeffs[i] = (a_i, b_i, c_i, d3_i).

    Attributes:
        x: nodes, strictly increasing, length n + 1.
        coeffs: array of shape (n, 4).
    """

    x: NDArray
    coeffs: NDArray

    def __call__(self, t: ArrayLike, derivative: int = 0) -> NDArray[np.float64]:
        """Evaluate s, s' or s'' at t (scalar or array, shape is kept).

        Points left of x_0 use the first piece, points at or right of x_n the
        last piece (cubic extrapolation).

        Raises:
            ValueError: if derivative is not 0, 1 or 2.

        Cost: O(log n) per point (binary search for the interval).
        """
        if derivative not in (0, 1, 2):
            raise ValueError(f"derivative must be 0, 1 or 2, got {derivative}")
        t = _real(t, "t")
        n = len(self.coeffs)
        i = np.clip(np.searchsorted(self.x, t, side="right") - 1, 0, n - 1)
        a, b, c, d3 = (self.coeffs[i, k] for k in range(4))
        d = t - self.x[i]
        if derivative == 0:
            return a + d * (b + d * (c + d * d3))
        if derivative == 1:
            return b + d * (2 * c + 3 * d * d3)
        return 2 * c + 6 * d * d3


@dataclass(frozen=True, eq=False)
class NaturalCubicSpline(CubicSpline):
    """A CubicSpline with s'' = 0 at both ends (see natural_cubic_spline)."""


_SPLINE_BCS = ("natural", "clamped", "not-a-knot", "periodic")


def _close_period(y: NDArray[np.float64]) -> None:
    """Check y_n = y_0 up to rounding (sin(2 pi) is not 0) and set it exactly.

    The tolerance is 1e-12 max |y_i|, relative to the data and without an
    absolute floor, so data of size 1e-13 is checked as strictly as data of
    size 1. Modifies the (already copied) array y in place.
    """
    if abs(y[-1] - y[0]) > 1e-12 * float(np.max(np.abs(y))):
        raise ValueError(f"bc='periodic' needs y_n == y_0, got {y[0]} and {y[-1]}")
    y[-1] = y[0]


def _solve_cyclic(
    sub: NDArray, diag: NDArray, sup: NDArray, rhs: NDArray
) -> NDArray[np.float64]:
    """Solve a cyclic tridiagonal system: row i has sub[i] x_{i-1} + diag[i] x_i
    + sup[i] x_{i+1}, indices modulo n (so sub[0] and sup[n-1] are the corners).

    For n >= 3 the corners are a rank-one change of a tridiagonal matrix T,
    A = T + u v^T, and Sherman-Morrison needs two Thomas solves:
        x = y - (v.y) / (1 + v.z) z,   T y = rhs,  T z = u.
    For n <= 2 the corners fall onto the band; the tiny system is solved
    directly.
    """
    n = len(diag)
    if n <= 2:
        A = np.zeros((n, n))
        for i in range(n):
            A[i, i] += diag[i]
            A[i, (i - 1) % n] += sub[i]
            A[i, (i + 1) % n] += sup[i]
        return np.linalg.solve(A, rhs)
    corner_lo, corner_hi = sub[0], sup[-1]  # A[0, n-1] and A[n-1, 0]
    gamma = -diag[0]
    d = diag.astype(np.float64)
    d[0] -= gamma
    d[-1] -= corner_lo * corner_hi / gamma
    lower, upper = sub[1:], sup[:-1]
    u = np.zeros(n)
    u[0], u[-1] = gamma, corner_hi
    y = thomas(lower, d, upper, rhs)
    z = thomas(lower, d, upper, u)
    v_y = y[0] + corner_lo / gamma * y[-1]
    v_z = z[0] + corner_lo / gamma * z[-1]
    return y - v_y / (1 + v_z) * z


def _not_a_knot_moments(h: NDArray, r: NDArray) -> NDArray:
    """Moments M_0..M_n of the not-a-knot spline (needs n >= 3 intervals).

    Not-a-knot at x_1 means s''' is continuous there:
        (M_1 - M_0) / h_0 = (M_2 - M_1) / h_1,
    so M_0 = ((h_0 + h_1) M_1 - h_0 M_2) / h_1. This row has three entries,
    one too many for a tridiagonal matrix. Substituting M_0 into the first
    interior equation removes M_0 from the system and gives

        (h_0 + 2 h_1) M_1 + (h_1 - h_0) M_2 = h_1 r_1 / (h_0 + h_1),

    still strictly diagonally dominant. The right end is the mirror image.
    The remaining unknowns M_1..M_{n-1} form a tridiagonal system for thomas.
    """
    n = len(h)
    diag = 2 * (h[:-1] + h[1:])
    lower = h[1:-1].copy()  # A[i + 1, i] of the interior system
    upper = h[1:-1].copy()  # A[i, i + 1]
    rhs = r.copy()
    h0, h1, hl, hm = h[0], h[1], h[-1], h[-2]
    diag[0] = h0 + 2 * h1
    upper[0] = h1 - h0
    rhs[0] = h1 * r[0] / (h0 + h1)
    diag[-1] = hl + 2 * hm
    lower[-1] = hm - hl
    rhs[-1] = hm * r[-1] / (hm + hl)
    M = np.empty(n + 1)
    M[1:-1] = thomas(lower, diag, upper, rhs)
    M[0] = ((h0 + h1) * M[1] - h0 * M[2]) / h1
    M[-1] = ((hm + hl) * M[-2] - hl * M[-3]) / hm
    return M


def cubic_spline(
    x_nodes: ArrayLike,
    y_nodes: ArrayLike,
    bc: str = "natural",
    dydx: tuple[float, float] | None = None,
) -> CubicSpline:
    """Interpolating cubic spline with a choice of boundary conditions.

    Unknowns are the moments M_i = s''(x_i). Continuity of s' at every
    interior node gives, with h_i = x_{i+1} - x_i and r_i the right-hand side,
        h_{i-1} M_{i-1} + 2 (h_{i-1} + h_i) M_i + h_i M_{i+1}
            = r_i = 6 ((y_{i+1} - y_i) / h_i - (y_i - y_{i-1}) / h_{i-1}).
    That is n - 1 equations for n + 1 moments; the boundary conditions add
    the last two:

        natural     M_0 = M_n = 0 (the bending energy is minimal).
        clamped     s'(x_0) = dydx[0], s'(x_n) = dydx[1]:
                        2 h_0 M_0 + h_0 M_1 = 6 ((y_1 - y_0) / h_0 - dydx[0]),
                        h_{n-1} M_{n-1} + 2 h_{n-1} M_n
                            = 6 (dydx[1] - (y_n - y_{n-1}) / h_{n-1}).
        not-a-knot  s''' continuous at x_1 and x_{n-1}, so the first two and
                    the last two pieces are one cubic each. The two rows
                    break the tridiagonal pattern; they are eliminated by
                    hand (see _not_a_knot_moments).
        periodic    for periodic data (y_n = y_0): s, s', s'' agree at x_0
                    and x_n, so M_n = M_0 and the equation at x_0 wraps
                    around to the last interval. The matrix becomes cyclic
                    tridiagonal (corner entries h_{n-1}), solved by
                    Sherman-Morrison with two Thomas sweeps.

    From the moments:
        a_i = y_i,  c_i = M_i / 2,  d3_i = (M_{i+1} - M_i) / (6 h_i),
        b_i = (y_{i+1} - y_i) / h_i - h_i (2 M_i + M_{i+1}) / 6.

    Accuracy for smooth f: clamped (with the exact slopes) and not-a-knot
    are O(h^4) everywhere. Natural is O(h^4) only if f'' vanishes at both
    ends; otherwise the error near the ends is O(h^2).

    Not-a-knot with 3 nodes gives the interpolating parabola and with 2
    nodes the straight line (as scipy.interpolate.CubicSpline does).

    Args:
        x_nodes: strictly increasing nodes, at least 2.
        y_nodes: values at the nodes.
        bc: "natural", "clamped", "not-a-knot" or "periodic".
        dydx: end slopes (s'(x_0), s'(x_n)); required for "clamped" only.

    Raises:
        ValueError: for an unknown bc, missing or malformed dydx with
            "clamped", y_n != y_0 with "periodic", fewer than 2 nodes or
            nodes that are not strictly increasing (see also _check_nodes).

    Cost: O(n); every tridiagonal system is solved with the Thomas algorithm
    from chapter 4.
    """
    if bc not in _SPLINE_BCS:
        raise ValueError(f"bc must be one of {_SPLINE_BCS}, got {bc!r}")
    x, y = _check_nodes(x_nodes, y_nodes)
    if len(x) < 2:
        raise ValueError("a spline needs at least 2 nodes")
    h = np.diff(x)
    if np.any(h <= 0):
        raise ValueError("nodes must be strictly increasing")
    if bc == "clamped":
        if dydx is None or np.shape(dydx) != (2,):
            raise ValueError("bc='clamped' needs dydx=(slope at x_0, slope at x_n)")
        da, db = (float(v) for v in dydx)
    if bc == "periodic":
        _close_period(y)

    n = len(x) - 1  # number of intervals
    slopes = np.diff(y) / h
    r = 6 * np.diff(slopes)  # right-hand sides of the interior equations
    M = np.zeros(n + 1)
    if bc == "periodic":
        h_prev = np.roll(h, 1)  # h_{i-1}, wrapping h_{-1} = h_{n-1}
        rhs = 6 * (slopes - np.roll(slopes, 1))
        M[:-1] = _solve_cyclic(h_prev, 2 * (h_prev + h), h, rhs)
        M[-1] = M[0]
    elif bc == "natural":
        if n > 1:
            M[1:-1] = thomas(h[1:-1], 2 * (h[:-1] + h[1:]), h[1:-1], r)
    elif bc == "clamped":
        diag = np.concatenate([[2 * h[0]], 2 * (h[:-1] + h[1:]), [2 * h[-1]]])
        rhs = np.concatenate([[6 * (slopes[0] - da)], r, [6 * (db - slopes[-1])]])
        M = thomas(h, diag, h, rhs)
    elif n >= 3:
        M = _not_a_knot_moments(h, r)
    elif n == 2:  # one parabola: constant second derivative 2 f[x0, x1, x2]
        M[:] = 2 * (slopes[1] - slopes[0]) / (x[2] - x[0])
    # n == 1 with not-a-knot: the straight line, M = 0

    coeffs = np.column_stack(
        [
            y[:-1],
            slopes - h * (2 * M[:-1] + M[1:]) / 6,
            M[:-1] / 2,
            np.diff(M) / (6 * h),
        ]
    )
    return CubicSpline(x, coeffs)


def natural_cubic_spline(x_nodes: ArrayLike, y_nodes: ArrayLike) -> NaturalCubicSpline:
    """Interpolating cubic spline with natural boundary conditions s'' = 0.

    A thin wrapper around cubic_spline(x_nodes, y_nodes, bc="natural"): the
    moments M_1..M_{n-1} solve a symmetric, strictly diagonally dominant
    tridiagonal system, M_0 = M_n = 0.

    Accuracy: O(h^4) if f'' really vanishes at both ends. Otherwise the wrong
    boundary condition limits the error near the ends to O(h^2).

    Raises:
        ValueError: if there are fewer than 2 nodes or they are not strictly
            increasing (see also _check_nodes).

    Cost: O(n) (Thomas algorithm from chapter 4).
    """
    s = cubic_spline(x_nodes, y_nodes, bc="natural")
    return NaturalCubicSpline(s.x, s.coeffs)


def cubic_hermite(
    x_nodes: ArrayLike, y_nodes: ArrayLike, slopes: ArrayLike
) -> CubicSpline:
    """Piecewise cubic Hermite interpolant: values and slopes at every node.

    On [x_i, x_{i+1}] the cubic of cubic_hermite_basis with the values
    y_i, y_{i+1} and slopes s_i, s_{i+1}. Neighbouring pieces share the value
    and the slope at their common node, so the result is C^1. It is C^2 only
    for special slopes: those of spline_slopes, which turn it into the cubic
    spline.

    Raises:
        ValueError: if there are fewer than 2 nodes, they are not strictly
            increasing, slopes has the wrong length, or the data is complex.

    Cost: O(n) to set up, O(log n) per evaluation.
    """
    x, y = _check_increasing(x_nodes, y_nodes)
    s = _real(slopes, "slopes", copy=True)
    if s.shape != x.shape:
        raise ValueError(f"slopes must have shape {x.shape}, got {s.shape}")
    h = np.diff(x)
    delta = np.diff(y) / h
    coeffs = np.column_stack(
        [
            y[:-1],
            s[:-1],
            (3 * delta - 2 * s[:-1] - s[1:]) / h,
            (s[:-1] + s[1:] - 2 * delta) / h**2,
        ]
    )
    return CubicSpline(x, coeffs)


_SLOPE_BCS = ("natural", "clamped", "periodic")


def spline_slopes(
    x_nodes: ArrayLike,
    y_nodes: ArrayLike,
    bc: str = "natural",
    dydx: tuple[float, float] | None = None,
) -> NDArray[np.float64]:
    """Slopes s_i = s'(x_i) of the interpolating cubic spline.

    The second way to compute a cubic spline: write every piece in the cubic
    Hermite basis (cubic_hermite) and choose the unknown slopes so that s''
    is continuous at the interior nodes. With h_i = x_{i+1} - x_i and
    delta_i = (y_{i+1} - y_i)/h_i this gives, for i = 1, ..., n-1,

        h_i s_{i-1} + 2 (h_{i-1} + h_i) s_i + h_{i-1} s_{i+1}
            = 3 (h_i delta_{i-1} + h_{i-1} delta_i);

    on equidistant nodes s_{i-1} + 4 s_i + s_{i+1} = 3 (y_{i+1} - y_{i-1})/h.
    The ends:
        natural    s'' = 0:  2 s_0 + s_1 = 3 delta_0,
                             s_{n-1} + 2 s_n = 3 delta_{n-1};
        clamped    s_0, s_n given by dydx (n - 1 unknowns remain);
        periodic   s_n = s_0 and the equation at x_0 wraps around to the
                   last interval (cyclic tridiagonal, needs y_n = y_0).

    cubic_hermite(x, y, spline_slopes(x, y, bc)) is the same spline as
    cubic_spline(x, y, bc): the moments and the slopes are two coordinate
    systems for one function.

    Raises:
        ValueError: for an unknown bc (not-a-knot is only available in
            cubic_spline), missing dydx with "clamped", y_n != y_0 with
            "periodic", fewer than 2 nodes or nodes that are not strictly
            increasing.

    Cost: O(n) (Thomas algorithm, two sweeps more for "periodic").
    """
    if bc not in _SLOPE_BCS:
        raise ValueError(f"bc must be one of {_SLOPE_BCS}, got {bc!r}")
    x, y = _check_increasing(x_nodes, y_nodes)
    h = np.diff(x)
    delta = np.diff(y) / h
    n = len(h)
    if bc == "clamped":
        if dydx is None or np.shape(dydx) != (2,):
            raise ValueError("bc='clamped' needs dydx=(slope at x_0, slope at x_n)")
        s = np.empty(n + 1)
        s[0], s[-1] = (float(v) for v in dydx)
        if n > 1:
            rhs = 3 * (h[1:] * delta[:-1] + h[:-1] * delta[1:])
            rhs[0] -= h[1] * s[0]
            rhs[-1] -= h[-2] * s[-1]
            s[1:-1] = thomas(h[2:], 2 * (h[:-1] + h[1:]), h[:-2], rhs)
        return s
    if bc == "periodic":
        _close_period(y)
        h_prev = np.roll(h, 1)
        delta_prev = np.roll(delta, 1)
        s = np.empty(n + 1)
        s[:-1] = _solve_cyclic(
            h, 2 * (h_prev + h), h_prev, 3 * (h * delta_prev + h_prev * delta)
        )
        s[-1] = s[0]
        return s
    # natural: n + 1 unknowns, tridiagonal
    diag = np.concatenate([[2.0], 2 * (h[:-1] + h[1:]), [2.0]])
    lower = np.concatenate([h[1:], [1.0]])  # A[i + 1, i]
    upper = np.concatenate([[1.0], h[:-1]])  # A[i, i + 1]
    rhs = np.concatenate(
        [[3 * delta[0]], 3 * (h[1:] * delta[:-1] + h[:-1] * delta[1:]), [3 * delta[-1]]]
    )
    return thomas(lower, diag, upper, rhs)


# --------------------------------------------------------------------------
# B-splines
# --------------------------------------------------------------------------


def _check_degree(k: int) -> int:
    """k as a Python int, or ValueError unless it is an integer >= 0 (not a float)."""
    if isinstance(k, bool | np.bool_):
        raise ValueError(f"degree k must be an integer >= 0, got {k!r}")
    try:
        k = operator.index(k)
    except TypeError:
        raise ValueError(f"degree k must be an integer >= 0, got {k!r}") from None
    if k < 0:
        raise ValueError(f"degree k must be an integer >= 0, got {k}")
    return k


def _check_knots(knots: ArrayLike, k: int, n_coeffs: int | None = None) -> NDArray:
    t = _real(knots, "knots")
    k = _check_degree(k)
    if t.ndim != 1:
        raise ValueError("knots must be a 1-D array")
    if len(t) < k + 2:
        raise ValueError(f"degree {k} needs at least {k + 2} knots, got {len(t)}")
    if np.any(np.diff(t) < 0):
        raise ValueError("knots must be non-decreasing")
    if t[k] == t[-k - 1]:
        raise ValueError("the base interval [knots[k], knots[-k-1]] is empty")
    if n_coeffs is not None and n_coeffs != len(t) - k - 1:
        raise ValueError(
            f"{len(t)} knots of degree {k} need {len(t) - k - 1} coeffs, got {n_coeffs}"
        )
    return t


def bspline_basis(knots: ArrayLike, k: int, x: ArrayLike) -> NDArray[np.float64]:
    """All B-splines B_{j,k} of degree k on the knots, evaluated at x.

    Cox-de Boor recursion: degree 0 is the indicator of a knot interval,
        B_{j,0}(x) = 1 if t_j <= x < t_{j+1}, else 0,
    and every higher degree blends two neighbours of the degree below,
        B_{j,k}(x) = (x - t_j) / (t_{j+k} - t_j) B_{j,k-1}(x)
                   + (t_{j+k+1} - x) / (t_{j+k+1} - t_{j+1}) B_{j+1,k-1}(x),
    with 0/0 = 0 for repeated knots. B_{j,k} is a piecewise polynomial of
    degree k, non-negative, supported on [t_j, t_{j+k+1}], and on the base
    interval [t_k, t_{m-k}] (m + 1 knots) the B-splines sum to 1 (partition
    of unity). x equal to the last knot is assigned to the last non-empty
    interval, so the basis is continuous from the left there.

    Args:
        knots: non-decreasing knot vector t_0, ..., t_m.
        k: polynomial degree (k = 3 for cubic B-splines).
        x: evaluation points, scalar or array.

    Returns:
        Array of shape x.shape + (m - k,): entry [..., j] is B_{j,k}(x).

    Raises:
        ValueError: if k is not a non-negative integer (a float such as 3.0
            is rejected too), there are fewer than
            k + 2 knots, the knots decrease, or the base interval is empty.

    Cost: O(k m) per point (the full table of the recursion).
    """
    t = _check_knots(knots, k)
    k = _check_degree(k)
    x = _real(x, "x")
    m = len(t) - 1
    xs = x[..., None]
    B = ((t[:-1] <= xs) & (xs < t[1:])).astype(np.float64)  # degree 0, m columns
    # the last non-empty interval also takes its right end point
    last = int(np.flatnonzero(t[:-1] < t[1:])[-1])
    B[..., last] = np.where(x == t[last + 1], 1.0, B[..., last])
    for p in range(1, k + 1):
        # m - p functions of degree p
        left_den = t[p:m] - t[: m - p]
        right_den = t[p + 1 : m + 1] - t[1 : m - p + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            left = np.where(left_den > 0, (xs - t[: m - p]) / left_den, 0.0)
            right = np.where(right_den > 0, (t[p + 1 : m + 1] - xs) / right_den, 0.0)
        B = left * B[..., :-1] + right * B[..., 1:]
    return B


def bspline_eval(
    knots: ArrayLike, coeffs: ArrayLike, k: int, x: ArrayLike
) -> NDArray[np.float64]:
    """Evaluate the spline s(x) = sum_j coeffs[j] B_{j,k}(x).

    Every spline of degree k with these knots has exactly one such
    representation; the coefficients are the de Boor control points.

    Args:
        knots: non-decreasing knot vector of length m + 1.
        coeffs: m - k coefficients.
        k: polynomial degree.
        x: evaluation points, scalar or array (shape is kept).

    Raises:
        ValueError: see bspline_basis, or the wrong number of coefficients.

    Cost: O(k m) per point (via bspline_basis).
    """
    c = _real(coeffs, "coeffs")
    if c.ndim != 1:
        raise ValueError("coeffs must be a 1-D array")
    _check_knots(knots, k, len(c))
    return bspline_basis(knots, k, x) @ c


# --------------------------------------------------------------------------
# Lebesgue function and constant
# --------------------------------------------------------------------------


def lebesgue_function(nodes: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Lebesgue function lambda(x) = sum_j |L_j(x)| of the nodes.

    It bounds how much the interpolant can amplify errors in the data at x:
    |p(x) - p~(x)| <= lambda(x) max_j |y_j - y~_j|. In barycentric form
    L_j(x) = (w_j / (x - x_j)) / sum_m w_m / (x - x_m), so
        lambda(x) = sum_j |w_j / (x - x_j)| / |sum_j w_j / (x - x_j)|,
    and lambda(x_j) = 1 at every node.

    Raises:
        ValueError: if the nodes are not 1-D, empty or not distinct.

    Cost: O(n) per point (+ O(n^2) once for the barycentric weights).
    """
    xn, _ = _check_nodes(nodes, np.zeros(np.size(nodes)))
    w = barycentric_weights(xn)
    x = _real(x, "x")
    diff = x[..., None] - xn
    hit = (diff == 0).any(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = w / diff
        lam = np.abs(terms).sum(axis=-1) / np.abs(terms.sum(axis=-1))
    return np.where(hit, 1.0, lam)


def lebesgue_constant(
    nodes: ArrayLike,
    interval: tuple[float, float] | None = None,
    samples_per_gap: int = 200,
) -> float:
    """Lebesgue constant Lambda = max over the interval of lebesgue_function.

    ||f - p||_inf <= (1 + Lambda) ||f - p*||_inf, where p* is the best
    polynomial approximation of the same degree: Lambda measures how far
    interpolation in these nodes can be from the best possible. For n + 1
    equispaced nodes Lambda_n ~ 2^(n+1) / (e n log n) (exponential growth,
    the Runge phenomenon); for Chebyshev nodes
    Lambda_n ~ (2/pi) log(n + 1) + 0.9625, close to the optimum.

    The maximum is taken over samples: samples_per_gap points in every gap
    between consecutive nodes and between the nodes and the interval ends.
    lambda is smooth inside a gap, so the sampled maximum has a relative
    error of about (1 / samples_per_gap)^2.

    Args:
        nodes: distinct nodes.
        interval: (a, b); defaults to (min(nodes), max(nodes)). Chebyshev
            roots lie strictly inside [-1, 1], so pass (-1, 1) for them.
        samples_per_gap: sample points per gap, at least 2.

    Raises:
        ValueError: for invalid nodes, a < b violated, nodes outside the
            interval, or samples_per_gap < 2.

    Cost: O(n^2 samples_per_gap).
    """
    xn, _ = _check_nodes(nodes, np.zeros(np.size(nodes)))
    if samples_per_gap < 2:
        raise ValueError(f"samples_per_gap must be >= 2, got {samples_per_gap}")
    a, b = (xn.min(), xn.max()) if interval is None else interval
    if len(xn) == 1 and interval is None:
        return 1.0
    if not a < b:
        raise ValueError(f"interval needs a < b, got ({a}, {b})")
    if xn.min() < a or xn.max() > b:
        raise ValueError("all nodes must lie in the interval")
    breaks = np.unique(np.concatenate([[a], xn, [b]]))
    s = np.linspace(0.0, 1.0, samples_per_gap)
    x = (breaks[:-1, None] + s * np.diff(breaks)[:, None]).ravel()
    return float(np.max(lebesgue_function(xn, x)))


# --------------------------------------------------------------------------
# Bezier curves
# --------------------------------------------------------------------------


def _control_points(points: ArrayLike) -> NDArray[np.float64]:
    P = _real(points, "points")
    if P.ndim != 2 or len(P) == 0:
        raise ValueError(f"control points must have shape (n + 1, dim), got {P.shape}")
    return P


def de_casteljau(points: ArrayLike, t: float) -> list[NDArray[np.float64]]:
    """All levels of de Casteljau's algorithm at parameter t.

    Level 0 are the control points P_0, ..., P_n. Each next level
    interpolates linearly between neighbours, (1 - t) P_i + t P_{i+1}, so it
    has one point less; the single point of level n is the curve point
    B(t). The repeated linear interpolation is numerically stable (only
    convex combinations for t in [0, 1]) and draws the classic construction.

    Unlike interpolation, a Bezier curve passes only through P_0 and P_n;
    the inner points pull the curve towards them (it stays in their convex
    hull), which makes it the standard tool for fonts and vector graphics.

    Raises:
        ValueError: if points is not a non-empty (n + 1, dim) array.

    Cost: O(n^2 dim).
    """
    P = _control_points(points)
    levels = [P.copy()]
    while len(levels[-1]) > 1:
        Q = levels[-1]
        levels.append((1 - t) * Q[:-1] + t * Q[1:])
    return levels


def bezier_curve(points: ArrayLike, ts: ArrayLike) -> NDArray[np.float64]:
    """Points B(t) of the Bezier curve for many parameters at once.

    Same recursion as de_casteljau, vectorised over t. Equal to the
    Bernstein form sum_k C(n, k) t^k (1 - t)^(n-k) P_k.

    Returns:
        Array of shape (len(ts), dim).

    Cost: O(n^2 dim) per parameter.
    """
    P = _control_points(points)
    t = _real(ts, "ts").reshape(-1, 1, 1)
    Q = np.broadcast_to(P, (t.shape[0], *P.shape))
    while Q.shape[1] > 1:
        Q = (1 - t) * Q[:, :-1] + t * Q[:, 1:]
    return Q[:, 0]
