"""Chapter 2.7: spectral collocation with Chebyshev and Fourier points.

A finite difference stencil uses a few neighbours and has a fixed order:
the error falls like h^2 or h^4. Spectral collocation uses all points at
once. It interpolates the data by one global polynomial (or trigonometric
polynomial) and differentiates the interpolant exactly. Differentiation
becomes a dense matrix D, and for smooth functions the error falls faster
than any power of 1/n: like rho^(-n) for a function that is analytic in an
ellipse with parameter rho around [-1, 1].

On a bounded interval the points must cluster at the ends, otherwise the
interpolant suffers from Runge's phenomenon (chapter 2). The Chebyshev
extreme points x_j = cos(j pi / n) do this, and Trefethen's formulas give
the matrix D explicitly. Boundary conditions are imposed by deleting the
boundary rows and columns of D^2. On a periodic interval equispaced points
are already optimal, and the Fourier matrix is a circulant cotangent
matrix; applying it is a multiplication by i k after an FFT (chapter 2).

Contents:
    Chebyshev       cheb_points, cheb_diff_matrix, cheb_interp
    boundary values CollocationResult, cheb_poisson_1d, cheb_poisson_2d
    Fourier         fourier_points, fourier_diff_matrix, fourier_derivative

Conventions:
    - cheb_points(n) are the n + 1 Chebyshev extreme points
      x_j = cos(j pi / n), j = 0..n, in DESCENDING order (x_0 = 1,
      x_n = -1), as in Trefethen's "Spectral Methods in MATLAB". Chapter 2's
      chebyshev_nodes are the n roots of T_n instead (no end points).
    - Poisson problems are -u'' = f and -Laplace(u) = f, as in chapters 2.1
      and 2.5. 2D arrays are indexed [i, j] = (y_i, x_j).
    - fourier_points(n) are x_j = j L / n, j = 0..n-1, on the periodic
      interval [0, L), default L = 2 pi.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch02_interpolation.fourier import fft, ifft
from numprog.part1.ch02_interpolation.interpolation import barycentric_eval

Array = NDArray[np.float64]

# --------------------------------------------------------------------------
# Chebyshev collocation
# --------------------------------------------------------------------------


def _check_n(n: int, low: int = 1) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < low:
        raise ValueError(f"n must be an integer >= {low}, got {n!r}")
    return int(n)


def cheb_points(n: int) -> Array:
    """The n + 1 Chebyshev extreme points cos(j pi / n), j = 0..n, descending.

    Computed as sin(pi (n - 2j) / (2n)), which is the same number but
    exactly antisymmetric (x_{n-j} = -x_j) in floating point.

    Raises:
        ValueError: if n is not an integer >= 1.

    Cost: O(n).
    """
    n = _check_n(n)
    return np.sin(np.pi * (n - 2.0 * np.arange(n + 1)) / (2 * n))


def cheb_diff_matrix(n: int) -> Array:
    """Chebyshev differentiation matrix D of size (n + 1) x (n + 1).

    (D v)_i is the derivative at x_i of the polynomial of degree n that
    interpolates v at cheb_points(n). Off the diagonal (Trefethen, 2000)

        D_ij = (c_i / c_j) (-1)^(i + j) / (x_i - x_j),
        c_0 = c_n = 2, c_j = 1 otherwise,

    and the diagonal is minus the row sum, so that D maps constants to 0
    up to rounding (more accurate than the closed-form diagonal). D is exact for
    polynomials of degree <= n and nilpotent: D^(n+1) = 0.

    Raises:
        ValueError: if n is not an integer >= 1.

    Cost: O(n^2) flops and memory.
    """
    n = _check_n(n)
    x = cheb_points(n)
    c = np.ones(n + 1)
    c[0] = c[-1] = 2.0
    c *= (-1.0) ** np.arange(n + 1)
    dX = x[:, None] - x[None, :]
    D = np.outer(c, 1.0 / c) / (dX + np.eye(n + 1))
    D -= np.diag(D.sum(axis=1))
    return D


def cheb_interp(values: ArrayLike, x: ArrayLike) -> Array:
    """Evaluate the interpolant of values at cheb_points(n) at the points x.

    The barycentric formula of chapter 2 with the explicit Chebyshev
    weights w_j = (-1)^j (halved at both ends), which avoid the O(n^2)
    weight computation and are stable for any n.

    Raises:
        ValueError: if values is not 1-D with at least 2 entries.

    Cost: O(n) per point.
    """
    v = np.array(values, dtype=np.float64)
    if v.ndim != 1 or v.size < 2:
        raise ValueError(f"values must be 1-D with >= 2 entries, got shape {v.shape}")
    n = v.size - 1
    w = (-1.0) ** np.arange(n + 1)
    w[0] *= 0.5
    w[-1] *= 0.5
    return barycentric_eval(cheb_points(n), v, x, weights=w)


@dataclass(frozen=True, eq=False)
class CollocationResult:
    """A collocation solution on the Chebyshev grid.

    Attributes:
        x: the points cheb_points(n) (1D) or the x coordinates (2D).
        y: the y coordinates in 2D (the same points), None in 1D.
        u: values at the points; 1D shape (n + 1,), 2D shape (n + 1, n + 1)
            with u[i, j] = u(x_j, y_i), boundary values included.
        n: polynomial degree.
    """

    x: Array
    y: Array | None
    u: Array
    n: int

    def evaluate(self, x: ArrayLike) -> Array:
        """The 1D interpolant at the points x (cheb_interp).

        Raises:
            ValueError: for a 2D result.
        """
        if self.y is not None:
            raise ValueError("evaluate is only defined for 1D results")
        return cheb_interp(self.u, x)


def _check_f(f: Callable[..., ArrayLike], *grids: Array) -> Array:
    vals = np.asarray(f(*grids), dtype=np.float64) * np.ones_like(grids[0])
    if not np.all(np.isfinite(vals)):
        raise ValueError("f returned non-finite values at the collocation points")
    return vals


def cheb_poisson_1d(
    f: Callable[[Array], ArrayLike], n: int, bc: tuple[float, float] = (0.0, 0.0)
) -> CollocationResult:
    """Solve -u'' = f on [-1, 1], u(-1) = bc[0], u(1) = bc[1], by collocation.

    The equation is enforced at the n - 1 interior Chebyshev points:
    -(D^2)[1:-1, 1:-1] u_int = f(x_int) + (D^2)[1:-1, boundary] u_boundary.
    For analytic f the error decays geometrically in n until it reaches
    rounding level: near n = 20 for the entire solution e^x sin(pi x), but
    only above n = 100 when a pole is close to [-1, 1], as for
    1/(1 + 16 x^2). Second-order finite differences still have an error near
    1e-7 at n = 10^4 on these two examples.

    Args:
        f: right-hand side, vectorised.
        n: polynomial degree, >= 2.
        bc: Dirichlet values (u(-1), u(1)).

    Returns:
        CollocationResult with x = cheb_points(n) (descending) and u.

    Raises:
        ValueError: if n < 2, bc is not a pair of finite numbers or f is
            not finite at the points.

    Cost: O(n^3) flops (D^2 and one dense solve), O(n^2) memory.
    """
    n = _check_n(n, 2)
    try:
        values = np.array(bc, dtype=np.float64)
    except (TypeError, ValueError) as err:
        raise ValueError(f"bc must be a pair of finite numbers, got {bc!r}") from err
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise ValueError(f"bc must be a pair of finite numbers, got {bc!r}")
    left, right = float(values[0]), float(values[1])
    x = cheb_points(n)
    D = cheb_diff_matrix(n)
    D2 = D @ D
    rhs = _check_f(f, x[1:-1]) + D2[1:-1, 0] * right + D2[1:-1, -1] * left
    u = np.empty(n + 1)
    u[0], u[-1] = right, left
    u[1:-1] = np.linalg.solve(-D2[1:-1, 1:-1], rhs)
    return CollocationResult(x, None, u, n)


def cheb_poisson_2d(
    f: Callable[[Array, Array], ArrayLike], n: int
) -> CollocationResult:
    """Solve -Laplace(u) = f on [-1, 1]^2 with u = 0 on the boundary.

    Tensor-product collocation: with the interior part D2 of D^2 the
    discrete Laplacian on the (n - 1)^2 interior points is
    kron(I, D2) + kron(D2, I) (x varies fastest along a row). The matrix is
    stored and solved as a dense one, so this direct solve is for n up to
    about 30. The error decays geometrically in n if the solution u is
    analytic up to the boundary. A smooth f is not enough: for f = 1 the
    corners make u singular and the decay is algebraic.

    Args:
        f: right-hand side f(x, y), vectorised over 2D arrays.
        n: polynomial degree in each direction, >= 2.

    Returns:
        CollocationResult with x = y = cheb_points(n) and u of shape
        (n + 1, n + 1), u[i, j] = u(x_j, y_i).

    Raises:
        ValueError: if n < 2 or f is not finite at the points.

    Cost: O(n^6) flops for the dense solve of size (n - 1)^2, O(n^4) memory.
    """
    n = _check_n(n, 2)
    x = cheb_points(n)
    D = cheb_diff_matrix(n)
    D2 = (D @ D)[1:-1, 1:-1]
    eye = np.eye(n - 1)
    lap = np.kron(eye, D2) + np.kron(D2, eye)
    X, Y = np.meshgrid(x[1:-1], x[1:-1])
    rhs = _check_f(f, X, Y).ravel()
    u = np.zeros((n + 1, n + 1))
    u[1:-1, 1:-1] = np.linalg.solve(-lap, rhs).reshape(n - 1, n - 1)
    return CollocationResult(x, x.copy(), u, n)


# --------------------------------------------------------------------------
# Fourier collocation on a periodic interval
# --------------------------------------------------------------------------


def _check_length(length: float) -> float:
    length = float(length)
    if not (np.isfinite(length) and length > 0):
        raise ValueError(f"length must be > 0, got {length}")
    return length


def fourier_points(n: int, length: float = 2 * np.pi) -> Array:
    """The n equispaced points j length / n, j = 0..n-1, of [0, length).

    Raises:
        ValueError: if n < 1 or length <= 0.

    Cost: O(n).
    """
    n = _check_n(n)
    return _check_length(length) * np.arange(n) / n


def fourier_diff_matrix(n: int, length: float = 2 * np.pi) -> Array:
    """Fourier differentiation matrix on n periodic points of [0, length).

    It differentiates the trigonometric interpolant. On [0, 2 pi) with
    h = 2 pi / n, for i != j and m = i - j,

        n even:  D_ij = (-1)^m / 2 * cot(m h / 2),
        n odd:   D_ij = (-1)^m / 2 * csc(m h / 2),

    and D_ii = 0; other lengths scale D by 2 pi / length. D is a
    skew-symmetric circulant matrix: its eigenvalues are i k for the
    wavenumbers k, so it is exact for every trigonometric polynomial the
    grid resolves (for even n the Nyquist mode cos(n x / 2) is mapped to 0).

    Raises:
        ValueError: if n < 2 or length <= 0.

    Cost: O(n^2) flops and memory.
    """
    n = _check_n(n, 2)
    scale = 2 * np.pi / _check_length(length)
    h = 2 * np.pi / n
    m = np.arange(1, n)
    half = 0.5 * m * h
    trig = 1.0 / np.tan(half) if n % 2 == 0 else 1.0 / np.sin(half)
    col = np.concatenate([[0.0], 0.5 * (-1.0) ** m * trig])  # column 0: D[m, 0]
    idx = (np.arange(n)[:, None] - np.arange(n)[None, :]) % n
    return scale * col[idx]


def fourier_derivative(
    v: ArrayLike, order: int = 1, length: float = 2 * np.pi
) -> Array:
    """Derivative of a periodic sample vector by FFT: multiply by (i k)^order.

    Uses chapter 2's radix-2 fft/ifft, so len(v) must be a power of two.
    For order >= 1 the Nyquist coefficient is set to zero (for odd orders
    its derivative is not real on the grid); then the result equals
    matrix_power(fourier_diff_matrix(n, length), order) @ v.

    Args:
        v: real samples at fourier_points(n, length), n a power of two.
        order: derivative order, >= 0.
        length: period.

    Raises:
        ValueError: if v is not 1-D, len(v) is not a power of two, order < 0
            or length <= 0.

    Cost: two FFTs, O(n log n).
    """
    v = np.array(v, dtype=np.float64)
    if v.ndim != 1 or v.size < 2:
        raise ValueError(f"v must be 1-D with >= 2 entries, got shape {v.shape}")
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError(f"order must be an integer >= 0, got {order!r}")
    length = _check_length(length)
    n = v.size
    k = np.concatenate([np.arange(n // 2 + 1), np.arange(-(n // 2) + 1, 0)])
    if order >= 1:
        k[n // 2] = 0
    symbol = (1j * (2 * np.pi / length) * k) ** order
    return np.real(ifft(symbol * fft(v)))
