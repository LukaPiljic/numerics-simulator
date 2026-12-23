"""Chapter 2c: trigonometric interpolation (DFT, FFT, DCT) and image compression.

The DFT of y_0, ..., y_{n-1} is Y_k = sum_j y_j exp(-2 pi i j k / n). It is a
change of basis: Y_k says how much of the frequency k is in the data.

Normalisation: all transforms here follow NumPy. dft and fft carry no
factor, ifft carries 1 / n. The coefficients c_k of the trigonometric
interpolant (with y_j = sum_k c_k exp(2 pi i j k / n)) are therefore
fft(y) / n.

All transforms act on the last axis; leading axes are a batch.

Contents:
    1D transforms       dft (matrix form), fft (recursive radix-2), ifft,
                        fft_iterative (bit reversal + vectorised stages),
                        bit_reversal_permutation
    2D transforms       fft2, ifft2
    interpolation       trig_interpolant, TrigInterpolant (aliasing)
    convolution         convolve_circular, convolve (zero padding)
    cosine transform    dct, idct (orthonormal DCT-II / DCT-III via fft), dct2, idct2
    sine transform      dst1, idst1 (DST-I via the odd extension and fft)
    fast Poisson        fast_poisson_2d (Dirichlet problem by 2D DST-I),
                        FastPoissonResult
    compression         compress, psnr, sample_image
"""

import math
import operator
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _as_signal(x: ArrayLike, power_of_two: bool) -> NDArray[np.complex128]:
    """Return x as a complex array (a copy), checking the last-axis length."""
    x = np.array(x, dtype=np.complex128)
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("need at least one sample along the last axis")
    n = x.shape[-1]
    if power_of_two and n & (n - 1):
        raise ValueError(f"length {n} is not a power of two; pad with zeros")
    return x


# --------------------------------------------------------------------------
# 1D transforms
# --------------------------------------------------------------------------


def dft(x: ArrayLike) -> NDArray[np.complex128]:
    """Discrete Fourier transform as a matrix-vector product, any length.

    Builds the Fourier matrix F[j, k] = w^{jk} with w = exp(-2 pi i / n)
    and returns F x. Simple and exact in structure, but quadratic. The
    exponent jk is reduced mod n first (w^n = 1): the angle 2 pi jk / n of
    an unreduced jk up to n^2 would carry a rounding error growing like
    n eps, the reduced one stays below 2 pi.

    Raises:
        ValueError: if the last axis is empty.

    Cost: O(n^2) time and memory.
    """
    x = _as_signal(x, power_of_two=False)
    n = x.shape[-1]
    j = np.arange(n)
    F = np.exp(-2j * np.pi * (np.outer(j, j) % n) / n)
    return x @ F.T


def _fft_rec(
    x: NDArray[np.complex128], count: list[int] | None = None
) -> NDArray[np.complex128]:
    """Radix-2 recursion on the last axis (length is a power of two).

    If count is a one-element list, the real flops of the butterflies are
    added to count[0] as they are executed: per row of length n, n/2 complex
    multiplications (6 flops) and n complex additions (2 flops), so 5 n.
    """
    n = x.shape[-1]
    if n == 1:
        return x
    even = _fft_rec(x[..., 0::2], count)
    odd = _fft_rec(x[..., 1::2], count)
    if count is not None:
        count[0] += 5 * x.size
    # butterfly: Y_k = E_k + w^k O_k and Y_{k + n/2} = E_k - w^k O_k
    t = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + t, even - t], axis=-1)


def fft(x: ArrayLike) -> NDArray[np.complex128]:
    """Fast Fourier transform, recursive radix-2 (Cooley-Tukey).

    Split the samples into even and odd indices. Each half is a DFT of
    length n / 2, and with w = exp(-2 pi i / n)
        Y_k       = E_k + w^k O_k,
        Y_{k+n/2} = E_k - w^k O_k,      k = 0, ..., n/2 - 1
    (the butterfly), because w^{n/2} = -1. So T(n) = 2 T(n/2) + O(n).
    Leading axes are processed together, so the number of Python calls
    depends only on n, not on the batch size.

    Returns:
        Same result as np.fft.fft(x, axis=-1).

    Raises:
        ValueError: if the length of the last axis is not a power of two
            (pad with zeros) or zero.

    Cost: O(n log n).
    """
    return _fft_rec(_as_signal(x, power_of_two=True))


def bit_reversal_permutation(n: int) -> NDArray[np.intp]:
    """Indices 0..n-1 with their log2(n) binary digits reversed.

    Unrolling the radix-2 recursion shows where every sample ends up: the
    even/odd split on the lowest bit, then on the next bit, and so on, so
    sample j lands at position rev(j). For n = 8: [0, 4, 2, 6, 1, 5, 3, 7].
    The permutation is its own inverse.

    Raises:
        ValueError: unless n is an integer (Python or NumPy) and a power of
            two >= 1.

    Cost: O(n log n) integer operations (vectorised, one pass per bit).
    """
    try:
        n = operator.index(n)  # np.int64 -> int; 8.0 is refused
    except TypeError:
        raise ValueError(f"n must be an integer, got {n!r}") from None
    if n < 1 or n & (n - 1):
        raise ValueError(f"n must be a power of two >= 1, got {n}")
    bits = n.bit_length() - 1
    j = np.arange(n)
    rev = np.zeros(n, dtype=np.intp)
    for b in range(bits):
        rev |= ((j >> b) & 1) << (bits - 1 - b)
    return rev


def fft_iterative(x: ArrayLike) -> NDArray[np.complex128]:
    """Fast Fourier transform without recursion (iterative radix-2).

    The same butterflies as fft, bottom-up: reorder the samples with
    bit_reversal_permutation, then combine neighbouring blocks of length
    1, 2, 4, ..., n/2 into blocks twice as long. Each of the log2(n) stages
    is one vectorised pass over the whole array (all blocks and the batch
    at once), so the Python overhead is log2(n) operations instead of the
    2n function calls of the recursion. Nothing is done in place: the bit
    reversal copies, and every stage builds a new array. The gain over fft
    is fewer Python calls, not cache behaviour: each stage streams through
    the whole array, while a divide-and-conquer order (the cache-oblivious
    pattern of chapter 8) would keep small blocks in cache.

    Returns:
        Same result as np.fft.fft(x, axis=-1).

    Raises:
        ValueError: if the length of the last axis is not a power of two
            (pad with zeros) or zero.

    Cost: O(n log n), log2(n) vectorised stages, O(n) extra memory per
    stage.
    """
    x = _as_signal(x, power_of_two=True)
    n = x.shape[-1]
    batch = x.shape[:-1]
    y = x[..., bit_reversal_permutation(n)]
    m = 1  # current half block length
    while m < n:
        w = np.exp(-2j * np.pi * np.arange(m) / (2 * m))
        blocks = y.reshape(*batch, n // (2 * m), 2, m)
        even = blocks[..., 0, :]
        t = w * blocks[..., 1, :]
        y = np.concatenate([even + t, even - t], axis=-1).reshape(*batch, n)
        m *= 2
    return y


def ifft(X: ArrayLike) -> NDArray[np.complex128]:
    """Inverse FFT: x = conj(fft(conj(X))) / n.

    The inverse Fourier matrix is the complex conjugate of F divided by n,
    so the forward FFT can be reused.

    Raises:
        ValueError: as for fft.

    Cost: O(n log n).
    """
    X = _as_signal(X, power_of_two=True)
    return np.conj(_fft_rec(np.conj(X))) / X.shape[-1]


# --------------------------------------------------------------------------
# 2D transforms
# --------------------------------------------------------------------------


def fft2(a: ArrayLike) -> NDArray[np.complex128]:
    """2D FFT over the last two axes: transform rows, then columns.

    The 2D Fourier basis is a product of 1D bases, so the transform
    separates into 1D transforms along each axis.

    Raises:
        ValueError: if a has fewer than 2 dimensions or a size along the
            last two axes is not a power of two.

    Cost: O(N log N) for N = rows * columns.
    """
    a = np.asarray(a)
    if a.ndim < 2:
        raise ValueError("fft2 needs at least a 2-D array")
    return np.swapaxes(fft(np.swapaxes(fft(a), -1, -2)), -1, -2)


def ifft2(A: ArrayLike) -> NDArray[np.complex128]:
    """Inverse of fft2.

    Raises:
        ValueError: as for fft2.

    Cost: O(N log N).
    """
    A = np.asarray(A)
    if A.ndim < 2:
        raise ValueError("ifft2 needs at least a 2-D array")
    return np.swapaxes(ifft(np.swapaxes(ifft(A), -1, -2)), -1, -2)


# --------------------------------------------------------------------------
# Trigonometric interpolation and convolution
# --------------------------------------------------------------------------


def _forward(x: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """fft for powers of two, the matrix DFT otherwise."""
    n = x.shape[-1]
    return _fft_rec(x) if n & (n - 1) == 0 else dft(x)


@dataclass(frozen=True, eq=False)
class TrigInterpolant:
    """The trigonometric polynomial through n equidistant samples.

    With tau = (t - start) / period it is
        p(t) = sum_k c_k exp(2 pi i k tau),
        k = -floor((n-1)/2), ..., floor(n/2)   (n = 4: k = -1, 0, 1, 2),
    the frequencies taken as small as possible (|k| <= n/2). For even n the
    highest frequency n/2 enters as c_{n/2} cos(pi n tau), so real samples
    give a real interpolant.

    Attributes:
        coeffs: c_0, ..., c_{n-1} = fft(y) / n (index k and k - n are the
            same frequency on the grid).
        period: length of one period.
        start: position of the first sample.
        real: True if the samples were real (the value is then real).
    """

    coeffs: NDArray[np.complex128]
    period: float
    start: float
    real: bool

    @property
    def frequencies(self) -> NDArray[np.int64]:
        """Frequency of each coefficient: 0, 1, ..., then the negative ones."""
        n = len(self.coeffs)
        k = np.arange(n)
        return np.where(k > n // 2, k - n, k)

    def __call__(self, t: ArrayLike) -> NDArray:
        """Evaluate at t (scalar or array, shape is kept).

        Cost: O(n) per point.
        """
        tau = (np.asarray(t, dtype=np.float64) - self.start) / self.period
        n = len(self.coeffs)
        k = self.frequencies
        nyquist = n % 2 == 0
        regular = k != n // 2 if nyquist else np.ones(n, dtype=bool)
        phase = np.exp(2j * np.pi * np.multiply.outer(tau, k[regular]))
        value = phase @ self.coeffs[regular]
        if nyquist:
            value = value + self.coeffs[n // 2] * np.cos(np.pi * n * tau)
        return value.real if self.real else value


def trig_interpolant(
    y: ArrayLike, period: float = 1.0, start: float = 0.0
) -> TrigInterpolant:
    """Interpolate samples y_j taken at t_j = start + j * period / n.

    The conditions p(t_j) = y_j for the basis exp(2 pi i k t / period) are
    the inverse DFT, so the coefficients are c = fft(y) / n: no linear
    system is needed. A frequency above n/2 cannot be told apart from a
    lower one on the grid (aliasing): exp(2 pi i (k + n) t_j / period) and
    exp(2 pi i k t_j / period) agree at every sample.

    Raises:
        ValueError: if y is empty or not one-dimensional, or period <= 0.

    Cost: O(n log n) for n a power of two (fft), O(n^2) otherwise (dft).
    """
    if period <= 0:
        raise ValueError(f"period must be > 0, got {period}")
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError("y must be one-dimensional")
    is_real = not np.iscomplexobj(y_arr)
    x = _as_signal(y_arr, power_of_two=False)
    return TrigInterpolant(
        _forward(x) / x.shape[-1], float(period), float(start), is_real
    )


def convolve_circular(a: ArrayLike, b: ArrayLike) -> NDArray:
    """Circular convolution (a * b)_j = sum_m a_m b_{(j - m) mod n}.

    By the convolution theorem the DFT turns it into a pointwise product:
    a * b = ifft(fft(a) fft(b)). A kernel b = e_s (a single 1 at index s)
    shifts a by s; a kernel 1 at 0 plus d at s adds an echo d a shifted by s.

    Raises:
        ValueError: if a and b are empty or have different lengths.

    Cost: O(n log n) for n a power of two, O(n^2) otherwise; the direct sum
    is O(n^2) always.
    """
    real = not (np.iscomplexobj(a) or np.iscomplexobj(b))
    xa = _as_signal(a, power_of_two=False)
    xb = _as_signal(b, power_of_two=False)
    if xa.shape != xb.shape or xa.ndim != 1:
        raise ValueError(
            f"a and b must be 1-D of equal length, got {xa.shape}, {xb.shape}"
        )
    n = len(xa)
    prod = _forward(xa) * _forward(xb)
    out = np.conj(_forward(np.conj(prod))) / n
    return out.real if real else out


def convolve(a: ArrayLike, b: ArrayLike) -> NDArray:
    """Linear convolution (a * b)_j = sum_m a_m b_{j - m}, length len a + len b - 1.

    Pad both with zeros to a power of two N >= len a + len b - 1: then no
    product wraps around, and the circular convolution of the padded
    vectors, computed with the FFT, is the linear one.

    Raises:
        ValueError: if a or b is empty or not one-dimensional.

    Cost: O(N log N) with N < 2 (len a + len b).
    """
    xa, xb = np.asarray(a), np.asarray(b)
    if xa.ndim != 1 or xb.ndim != 1 or len(xa) == 0 or len(xb) == 0:
        raise ValueError("a and b must be non-empty 1-D arrays")
    m = len(xa) + len(xb) - 1
    big = 1 << (m - 1).bit_length()
    pad_a = np.zeros(big, dtype=np.result_type(xa, xb, np.float64))
    pad_b = np.zeros_like(pad_a)
    pad_a[: len(xa)] = xa
    pad_b[: len(xb)] = xb
    return convolve_circular(pad_a, pad_b)[:m]


# --------------------------------------------------------------------------
# Discrete cosine transform
# --------------------------------------------------------------------------


def _reject_complex(x: ArrayLike, name: str) -> None:
    """Raise ValueError if x is complex (a float cast would drop Im x)."""
    if np.iscomplexobj(x):
        raise ValueError(f"{name} must be real; transform Re and Im separately")


def _check_real_length(x: ArrayLike, name: str) -> NDArray[np.float64]:
    """Return x as a real float array (a copy), length a power of two."""
    _reject_complex(x, name)
    x = np.array(x, dtype=np.float64)
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("need at least one sample along the last axis")
    n = x.shape[-1]
    if n & (n - 1):
        raise ValueError(f"length {n} is not a power of two; pad with zeros")
    return x


def _dct_scale(n: int) -> NDArray[np.float64]:
    """Factors that make the DCT orthonormal: sqrt(1/n) for k = 0, else sqrt(2/n)."""
    scale = np.full(n, math.sqrt(2 / n))
    scale[0] = math.sqrt(1 / n)
    return scale


def dct(x: ArrayLike) -> NDArray[np.float64]:
    """Orthonormal DCT-II along the last axis, computed with one complex FFT.

        X_k = s_k sum_j x_j cos(pi k (2j + 1) / (2n)),
        s_0 = sqrt(1/n), s_k = sqrt(2/n),

    the same as scipy.fft.dct(x, norm="ortho"). The DCT is the DFT of the
    even (mirrored) extension of x. The FFT sees x as periodic, so it has a
    jump wherever x[-1] != x[0]; the mirrored extension has none, so its
    coefficients decay faster. That is why JPEG uses the DCT.

    Algorithm (Makhoul 1980): reorder v = (x_0, x_2, x_4, ..., x_5, x_3, x_1),
    then X_k = s_k Re(exp(-i pi k / (2n)) V_k) with V = fft(v). No padding to
    length 2n is needed.

    Raises:
        ValueError: if x is complex, or the length of the last axis is not
            a power of two (pad with zeros) or zero.

    Cost: O(n log n).
    """
    x = _check_real_length(x, "x")
    n = x.shape[-1]
    v = np.concatenate([x[..., 0::2], x[..., 1::2][..., ::-1]], axis=-1)
    V = _fft_rec(v.astype(np.complex128))
    twiddle = np.exp(-1j * np.pi * np.arange(n) / (2 * n))
    return _dct_scale(n) * (twiddle * V).real


def idct(X: ArrayLike) -> NDArray[np.float64]:
    """Inverse of dct (the orthonormal DCT-III), also with one complex FFT.

    Undo the scaling to get Y_k = 2 Re(w_k V_k) with w_k = exp(-i pi k / (2n)).
    Because v is real, V_{n-k} = conj(V_k), and that gives
    Y_{n-k} = -2 Im(w_k V_k). So w_k V_k = (Y_k - i Y_{n-k}) / 2 (Y_n := 0),
    v = ifft(V), and the reordering of dct is undone.

    Raises:
        ValueError: as for dct.

    Cost: O(n log n).
    """
    X = _check_real_length(X, "X")
    n = X.shape[-1]
    Y = 2 * X / _dct_scale(n)
    Y_rev = np.concatenate([np.zeros_like(Y[..., :1]), Y[..., :0:-1]], axis=-1)
    V = np.exp(1j * np.pi * np.arange(n) / (2 * n)) * (Y - 1j * Y_rev) / 2
    v = np.conj(_fft_rec(np.conj(V))).real / n  # ifft
    half = (n + 1) // 2
    x = np.empty_like(v)
    x[..., 0::2] = v[..., :half]
    x[..., 1::2] = v[..., half:][..., ::-1]
    return x


def dct2(a: ArrayLike) -> NDArray[np.float64]:
    """2D orthonormal DCT-II over the last two axes (rows, then columns).

    Raises:
        ValueError: if a is complex, has fewer than 2 dimensions or a size
            along the last two axes is not a power of two.

    Cost: O(N log N) for N = rows * columns.
    """
    _reject_complex(a, "a")
    a = np.asarray(a)
    if a.ndim < 2:
        raise ValueError("dct2 needs at least a 2-D array")
    return np.swapaxes(dct(np.swapaxes(dct(a), -1, -2)), -1, -2)


def idct2(A: ArrayLike) -> NDArray[np.float64]:
    """Inverse of dct2.

    Raises:
        ValueError: as for dct2.

    Cost: O(N log N).
    """
    _reject_complex(A, "A")
    A = np.asarray(A)
    if A.ndim < 2:
        raise ValueError("idct2 needs at least a 2-D array")
    return np.swapaxes(idct(np.swapaxes(idct(A), -1, -2)), -1, -2)


# --------------------------------------------------------------------------
# Discrete sine transform (DST-I) and the fast Poisson solver
# --------------------------------------------------------------------------


def _dst1_counted(
    x: NDArray[np.float64], count: list[int] | None
) -> NDArray[np.float64]:
    """DST-I along the last axis (n + 1 a power of two), counting FFT flops."""
    n = x.shape[-1]
    zero = np.zeros_like(x[..., :1])
    # odd extension of length 2(n + 1): (0, x_0, ..., x_{n-1}, 0, -x_{n-1}, ..., -x_0)
    y = np.concatenate([zero, x, zero, -x[..., ::-1]], axis=-1)
    Y = _fft_rec(y.astype(np.complex128), count)
    # Y_k = -2i sum_j x_j sin(pi (j + 1) k / (n + 1)), so -Im(Y_k) is the DST-I
    return -Y[..., 1 : n + 1].imag


def _check_dst_length(x: ArrayLike, name: str) -> NDArray[np.float64]:
    """Return x as a real float array (a copy) with n + 1 a power of two."""
    _reject_complex(x, name)
    x = np.array(x, dtype=np.float64)
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("need at least one sample along the last axis")
    n = x.shape[-1]
    if (n + 1) & n:
        raise ValueError(f"length {n}: n + 1 must be a power of two (n = 2^m - 1)")
    return x


def dst1(x: ArrayLike) -> NDArray[np.float64]:
    """Discrete sine transform of type I along the last axis.

        X_k = 2 sum_{j=0}^{n-1} x_j sin(pi (j + 1)(k + 1) / (n + 1)),

    the same as scipy.fft.dst(x, type=1). Think of x as the interior values
    of a grid function with zeros at both ends: the sine modes are exactly
    the functions that vanish there, which is why DST-I diagonalises the
    second-difference matrix with Dirichlet boundary conditions.

    Algorithm: extend x to the odd sequence (0, x, 0, -reversed x) of length
    2(n + 1). Its FFT is purely imaginary, Y_0 = 0 and Y_{k+1} = -i X_k for
    k = 0, ..., n-1, so one complex FFT of twice the length gives the
    transform. (Tricks that save the factor 2
    exist, the point here is the idea.)

    Raises:
        ValueError: if x is complex, the last axis is empty or n + 1 is not
            a power of two.

    Cost: one complex FFT of length 2(n + 1), O(n log n).
    """
    return _dst1_counted(_check_dst_length(x, "x"), None)


def idst1(X: ArrayLike) -> NDArray[np.float64]:
    """Inverse of dst1: x = dst1(X) / (2 (n + 1)).

    The DST-I matrix S is symmetric and S^2 = 2 (n + 1) I, so the transform
    is its own inverse up to the factor. Same as scipy.fft.idst(X, type=1).

    Raises:
        ValueError: as for dst1.

    Cost: O(n log n).
    """
    X = _check_dst_length(X, "X")
    return _dst1_counted(X, None) / (2 * (X.shape[-1] + 1))


def _dst1_2d(a: NDArray[np.float64], count: list[int] | None) -> NDArray[np.float64]:
    """DST-I over the last two axes (rows, then columns)."""
    a = _dst1_counted(a, count)
    return np.swapaxes(_dst1_counted(np.swapaxes(a, -1, -2), count), -1, -2)


@dataclass(frozen=True, eq=False)
class FastPoissonResult:
    """Solution of the discrete Poisson problem by fast_poisson_2d.

    Attributes:
        u: the N x N interior values (row i is y_i, column j is x_j).
        flops: real floating-point operations actually executed: the FFT
            butterflies (counted as they run), the eigenvalue division and
            the boundary correction. Counted, not taken from a formula, so
            it can be checked against the cost model 5 n log2(n) per FFT of
            length n (about 40 N^2 log2(2 (N + 1)) in total).
    """

    u: NDArray[np.float64]
    flops: int


def fast_poisson_2d(
    f: ArrayLike, h: float, boundary: ArrayLike | None = None
) -> FastPoissonResult:
    """Solve -Laplace(u) = f with Dirichlet values directly, by 2D DST-I.

    The 5-point Laplacian on an N x N interior grid with mesh width h is
    T x I + I x T with T = tridiag(-1, 2, -1) / h^2. The sine vectors
    s_k(j) = sin(pi j k / (N + 1)) are eigenvectors of T with eigenvalues
        lambda_k = 4 sin^2(pi k / (2 (N + 1))) / h^2,
    so the 2D sine modes diagonalise the whole matrix with eigenvalues
    lambda_k + lambda_l. The solver is three lines:
        F = DST(f),  U = F / (lambda_k + lambda_l),  u = DST^{-1}(U).
    No iteration, exact up to rounding, and the cost is that of two 2D
    FFTs. The catch: it needs a constant-coefficient operator on a
    rectangle; variable coefficients or curved domains break the
    diagonalisation, and then multigrid or preconditioned CG take over.

    Nonzero boundary values g enter the stencil of the points next to the
    boundary; they are moved to the right-hand side (f + g-terms / h^2), and
    the problem with zero boundary is solved.

    Args:
        f: (N, N) right-hand side at the interior points, row index = y,
            N + 1 a power of two. A flat array of N^2 values (the
            lexicographic order of Poisson2D) is reshaped.
        h: mesh width > 0 (h = 1 / (N + 1) for the unit square).
        boundary: optional (N + 2, N + 2) array whose outer ring holds the
            Dirichlet values (the interior entries are ignored). Default 0.

    Returns:
        FastPoissonResult with u of shape (N, N) and the counted flops.

    Raises:
        ValueError: if f or boundary is complex, f is not square (or a flat
            square), N + 1 is not a power of two, h <= 0, or boundary has
            the wrong shape.

    Cost: two 2D DST-I = 4 N batched complex FFTs of length 2 (N + 1),
        about 40 N^2 log2(2 (N + 1)) flops; O(N^2 log N) total.
    """
    _reject_complex(f, "f")
    _reject_complex(boundary, "boundary")
    f = np.array(f, dtype=np.float64)
    if f.ndim == 1:
        N = int(np.sqrt(f.size) + 0.5)
        if N * N != f.size:
            raise ValueError("f must be (N, N) or a flat array of N^2 values")
        f = f.reshape(N, N)
    if f.ndim != 2 or f.shape[0] != f.shape[1] or f.shape[0] == 0:
        raise ValueError(f"f must be a square (N, N) array, got shape {f.shape}")
    N = f.shape[0]
    if (N + 1) & N:
        raise ValueError(f"f has N = {N}: N + 1 must be a power of two")
    if not h > 0:
        raise ValueError(f"h must be positive, got {h}")
    h = float(h)
    flops = 0
    if boundary is not None:
        g = np.array(boundary, dtype=np.float64)
        if g.shape != (N + 2, N + 2):
            raise ValueError(
                f"boundary must have shape {(N + 2, N + 2)}, got {g.shape}"
            )
        rhs = np.zeros((N, N))
        rhs[0, :] += g[0, 1:-1]
        rhs[-1, :] += g[-1, 1:-1]
        rhs[:, 0] += g[1:-1, 0]
        rhs[:, -1] += g[1:-1, -1]
        f += rhs / h**2
        flops += 4 * N + 2 * N * N  # edge additions, scale and add
    count = [0]
    F = _dst1_2d(f, count)
    lam = 4 * np.sin(np.pi * np.arange(1, N + 1) / (2 * (N + 1))) ** 2 / h**2
    U = F / (lam[:, None] + lam[None, :])
    u = _dst1_2d(U, count) / (2 * (N + 1)) ** 2
    flops += count[0] + 3 * N * N  # FFTs, eigenvalue sum and division, scaling
    return FastPoissonResult(u, flops)


# --------------------------------------------------------------------------
# Image compression
# --------------------------------------------------------------------------


def compress(
    image: ArrayLike,
    keep_fraction: float,
    transform: Literal["fft", "dct"] = "fft",
) -> NDArray[np.float64]:
    """Lossy compression: keep only the largest transform coefficients.

    Transform with fft2 or dct2, keep the k = max(1, round(keep_fraction *
    size)) coefficients of largest magnitude (ties at the threshold are all
    kept), set the rest to zero and transform back. Natural images have most
    of their energy in few, mostly low, frequencies, so a small k already
    looks good; sharp edges and fine texture need the high frequencies.
    The DCT does not see the jumps at the image border that the periodic FFT
    sees, so it needs fewer coefficients for the same quality.

    Note: an FFT coefficient is complex (two real numbers, and the
    coefficients come in conjugate pairs), a DCT coefficient is one real
    number. Both are counted as one coefficient here.

    Returns:
        The reconstruction (real part), same shape as image.

    Raises:
        ValueError: unless 0 < keep_fraction <= 1, for an unknown transform,
            for a complex image with transform "dct", or as for fft2 / dct2.

    Cost: O(N log N) for N pixels (np.partition is O(N)).
    """
    if not 0 < keep_fraction <= 1:
        raise ValueError(f"keep_fraction must be in (0, 1], got {keep_fraction}")
    if transform == "fft":
        forward, inverse = fft2, ifft2
    elif transform == "dct":
        _reject_complex(image, "image")
        forward, inverse = dct2, idct2
    else:
        raise ValueError(f"transform must be 'fft' or 'dct', got {transform!r}")
    coeffs = forward(image)
    mag = np.abs(coeffs)
    size = mag.size
    k = max(1, round(keep_fraction * size))
    threshold = np.partition(mag.ravel(), size - k)[size - k]  # k-th largest
    coeffs[mag < threshold] = 0
    return np.real(inverse(coeffs))


def psnr(reference: ArrayLike, approx: ArrayLike, peak: float = 1.0) -> float:
    """Peak signal-to-noise ratio in dB: 10 log10(peak^2 / MSE).

    Higher is better; every 10 dB means 10 times smaller mean squared error.
    Returns math.inf for identical images.

    Cost: O(N).
    """
    diff = np.asarray(reference, dtype=np.float64) - np.asarray(approx, np.float64)
    mse = float(np.mean(diff**2))
    if mse == 0:
        return math.inf
    return 10 * math.log10(peak**2 / mse)


def sample_image(n: int = 256) -> NDArray[np.float64]:
    """Deterministic synthetic grayscale test image with values in [0, 1].

    Contains a smooth diagonal gradient and a soft blob, a disk and a
    rectangle with sharp edges, and a patch of fine diagonal stripes. The
    stripes are a single (high) frequency and therefore cheap in Fourier
    space; the sharp edges and the gradient, which is not periodic and jumps
    where the image wraps around, are expensive. No image files needed, so
    it also works offline in the browser.

    Raises:
        ValueError: if n is not a power of two >= 8.

    Cost: O(n^2).
    """
    if n < 8 or n & (n - 1):
        raise ValueError(f"n must be a power of two >= 8, got {n}")
    v, u = np.mgrid[0:n, 0:n] / n  # v: row (down), u: column (right)

    img = 0.25 + 0.3 * (u + v) / 2  # smooth gradient
    img += 0.25 * np.exp(-((u - 0.75) ** 2 + (v - 0.25) ** 2) / 0.01)  # soft blob
    img[(u - 0.3) ** 2 + (v - 0.32) ** 2 < 0.18**2] = 0.92  # disk
    img[(u > 0.12) & (u < 0.45) & (v > 0.62) & (v < 0.88)] = 0.08  # rectangle
    stripes = (u > 0.55) & (u < 0.9) & (v > 0.55) & (v < 0.9)
    img[stripes] = 0.5 + 0.4 * np.sin(2 * np.pi * (u + v)[stripes] * n / 8)
    return np.clip(img, 0.0, 1.0)
