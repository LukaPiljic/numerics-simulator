"""Tests for numprog.part1.ch02_interpolation.fourier."""

import math

import numpy as np
import pytest
import scipy.fft

from numprog import viz
from numprog.part1.ch02_interpolation.fourier import (
    bit_reversal_permutation,
    compress,
    convolve,
    convolve_circular,
    dct,
    dct2,
    dft,
    dst1,
    fast_poisson_2d,
    fft,
    fft2,
    fft_iterative,
    idct,
    idct2,
    idst1,
    ifft,
    ifft2,
    psnr,
    sample_image,
    trig_interpolant,
)
from numprog.part1.ch06_iterative_methods.iterative import cg, poisson_2d
from numprog.part1.ch06_iterative_methods.multigrid import multigrid_2d

# --- DFT, FFT, IFFT ------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 8, 64, 1024])
def test_fft_matches_numpy(n) -> None:
    rng = np.random.default_rng(n)
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    np.testing.assert_allclose(fft(x), np.fft.fft(x), atol=1e-10 * max(1, n))


@pytest.mark.parametrize("n", [1, 2, 8, 64, 1024])
def test_fft_iterative_matches_numpy(n) -> None:
    rng = np.random.default_rng(100 + n)
    x = rng.standard_normal((3, n)) + 1j * rng.standard_normal((3, n))
    np.testing.assert_allclose(
        fft_iterative(x), np.fft.fft(x, axis=-1), atol=1e-10 * max(1, n)
    )


def test_bit_reversal_permutation() -> None:
    np.testing.assert_array_equal(bit_reversal_permutation(8), [0, 4, 2, 6, 1, 5, 3, 7])
    p = bit_reversal_permutation(256)
    np.testing.assert_array_equal(p[p], np.arange(256))  # an involution
    with pytest.raises(ValueError, match="power of two"):
        bit_reversal_permutation(12)
    with pytest.raises(ValueError, match="power of two"):
        fft_iterative(np.ones(6))


@pytest.mark.parametrize("n", [1, 5, 12, 32])
def test_dft_matches_numpy_for_any_length(n) -> None:
    x = np.random.default_rng(30 + n).standard_normal(n)
    np.testing.assert_allclose(dft(x), np.fft.fft(x), atol=1e-10)


def test_ifft_inverts_fft() -> None:
    x = np.random.default_rng(31).standard_normal(256)
    np.testing.assert_allclose(ifft(fft(x)), x, atol=1e-13)
    np.testing.assert_allclose(ifft(x), np.fft.ifft(x), atol=1e-13)


def test_parseval() -> None:
    x = np.random.default_rng(32).standard_normal(128)
    energy = np.sum(np.abs(fft(x)) ** 2) / 128
    assert np.sum(np.abs(x) ** 2) == pytest.approx(energy, rel=1e-12)


def test_lecture_normalisation() -> None:
    # lecture: y_j = sum_k c_k w^{jk} with w = exp(2 pi i / n) and c = DFT(y) / n
    y = np.random.default_rng(33).standard_normal(16)
    c = fft(y) / 16
    j = np.arange(16)
    np.testing.assert_allclose(
        np.exp(2j * np.pi * np.outer(j, j) / 16) @ c, y, atol=1e-13
    )


def test_fft_batches_over_leading_axes() -> None:
    X = np.random.default_rng(34).standard_normal((3, 4, 32))
    np.testing.assert_allclose(fft(X), np.fft.fft(X, axis=-1), atol=1e-11)
    np.testing.assert_allclose(dft(X), np.fft.fft(X, axis=-1), atol=1e-11)


def test_fft_accepts_int_and_real() -> None:
    out = fft(np.arange(8))
    assert out.dtype == np.complex128
    np.testing.assert_allclose(out, np.fft.fft(np.arange(8)), atol=1e-12)


def test_fft_rejects_non_power_of_two() -> None:
    with pytest.raises(ValueError, match="pad"):
        fft(np.ones(12))
    with pytest.raises(ValueError, match="pad"):
        ifft(np.ones(12))
    with pytest.raises(ValueError):
        fft(np.ones(0))


def test_fft_does_not_modify_input() -> None:
    x = np.arange(8.0)
    fft(x)
    np.testing.assert_array_equal(x, np.arange(8.0))


# --- 2D transform and image compression ----------------------------------------


def test_fft2_matches_numpy() -> None:
    a = np.random.default_rng(40).standard_normal((16, 32))
    np.testing.assert_allclose(fft2(a), np.fft.fft2(a), atol=1e-10)
    np.testing.assert_allclose(ifft2(fft2(a)).real, a, atol=1e-13)


def test_sample_image_properties() -> None:
    img = sample_image(64)
    assert img.shape == (64, 64) and img.min() >= 0 and img.max() <= 1
    np.testing.assert_array_equal(img, sample_image(64))  # deterministic
    for n in (100, 4):
        with pytest.raises(ValueError):
            sample_image(n)


def test_compress_full_is_lossless_and_quality_grows() -> None:
    img = sample_image(64)
    np.testing.assert_allclose(compress(img, 1.0), img, atol=1e-12)
    p = [psnr(img, compress(img, k)) for k in (0.01, 0.05, 0.2)]
    assert p[0] < p[1] < p[2]


def test_compress_keeps_requested_count() -> None:
    img = sample_image(32)
    kept = np.count_nonzero(np.abs(fft2(compress(img, 0.1))) > 1e-9)
    assert kept == pytest.approx(round(0.1 * img.size), abs=2)  # ties may add a few


def test_compress_rejects_bad_fraction() -> None:
    for k in (0.0, 1.5):
        with pytest.raises(ValueError):
            compress(sample_image(8), k)


def test_psnr() -> None:
    a = np.zeros((4, 4))
    assert psnr(a, a) == math.inf
    assert psnr(a, a + 0.1) == pytest.approx(20.0)


# --- DCT -------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 8, 64, 512])
def test_dct_matches_scipy_ortho(n) -> None:
    x = np.random.default_rng(50 + n).standard_normal(n)
    np.testing.assert_allclose(
        dct(x), scipy.fft.dct(x, norm="ortho"), atol=1e-12 * max(1, n)
    )


@pytest.mark.parametrize("n", [1, 2, 16, 256])
def test_idct_inverts_dct(n) -> None:
    x = np.random.default_rng(60 + n).standard_normal(n)
    np.testing.assert_allclose(idct(dct(x)), x, atol=1e-13 * max(1, n))
    np.testing.assert_allclose(idct(x), scipy.fft.idct(x, norm="ortho"), atol=1e-12)


def test_dct_is_orthogonal() -> None:
    # orthonormal: the DCT matrix C satisfies C C^T = I, so energy is preserved
    C = dct(np.eye(16))  # row j = DCT of e_j, i.e. C^T
    np.testing.assert_allclose(C @ C.T, np.eye(16), atol=1e-13)
    assert dct(C[0]).dtype == np.float64


def test_dct_batches_and_rejects_bad_lengths() -> None:
    X = np.random.default_rng(70).standard_normal((3, 32))
    np.testing.assert_allclose(dct(X), scipy.fft.dct(X, norm="ortho"), atol=1e-12)
    with pytest.raises(ValueError, match="pad"):
        dct(np.ones(12))
    with pytest.raises(ValueError, match="pad"):
        idct(np.ones(12))


def test_dct_of_a_ramp_decays_faster_than_fft() -> None:
    # the FFT sees the periodic extension (a jump at the end), the DCT the
    # even extension (continuous), so the DCT needs far fewer coefficients
    x = np.linspace(0.0, 1.0, 64)
    tail_dct = np.sum(dct(x)[8:] ** 2)
    F = np.abs(fft(x)) ** 2 / 64  # same energy scale as the orthonormal DCT
    tail_fft = np.sum(np.sort(F)[::-1][8:])
    assert tail_dct < tail_fft / 100


def test_dct2_matches_scipy_and_inverts() -> None:
    a = np.random.default_rng(71).standard_normal((16, 32))
    np.testing.assert_allclose(dct2(a), scipy.fft.dctn(a, norm="ortho"), atol=1e-12)
    np.testing.assert_allclose(idct2(dct2(a)), a, atol=1e-13)
    with pytest.raises(ValueError):
        dct2(np.ones(8))


def test_compress_dct_lossless_and_beats_fft() -> None:
    img = sample_image(64)
    np.testing.assert_allclose(compress(img, 1.0, transform="dct"), img, atol=1e-12)
    for k in (0.01, 0.05, 0.2):
        assert psnr(img, compress(img, k, transform="dct")) > psnr(
            img, compress(img, k)
        )
    with pytest.raises(ValueError, match="transform"):
        compress(img, 0.1, transform="wavelet")


# --- DST-I and the fast Poisson solver -------------------------------------------


@pytest.mark.parametrize("n", [1, 3, 7, 63, 511])
def test_dst1_matches_scipy(n) -> None:
    x = np.random.default_rng(80 + n).standard_normal((2, n))
    np.testing.assert_allclose(dst1(x), scipy.fft.dst(x, type=1), atol=1e-12 * (n + 1))
    np.testing.assert_allclose(idst1(x), scipy.fft.idst(x, type=1), atol=1e-12)


def test_idst1_inverts_and_dst1_is_symmetric() -> None:
    x = np.random.default_rng(90).standard_normal(31)
    np.testing.assert_allclose(idst1(dst1(x)), x, atol=1e-13)
    S = dst1(np.eye(15))  # rows are the transforms of e_j
    np.testing.assert_allclose(S, S.T, atol=1e-12)
    np.testing.assert_allclose(S @ S, 2 * 16 * np.eye(15), atol=1e-11)


def test_dst1_rejects_bad_lengths_and_keeps_input() -> None:
    for bad in (np.ones(8), np.ones(0)):
        with pytest.raises(ValueError):
            dst1(bad)
    with pytest.raises(ValueError, match="power of two"):
        idst1(np.ones(6))
    x = np.arange(7.0)
    dst1(x)
    np.testing.assert_array_equal(x, np.arange(7.0))


def _rhs(N: int) -> np.ndarray:
    x = np.arange(1, N + 1) / (N + 1)
    X, Y = np.meshgrid(x, x)
    return (
        np.exp(X) * np.cos(3 * Y)
        + 1
        + 0.1 * np.random.default_rng(N).standard_normal((N, N))
    )


def test_fast_poisson_solves_the_5_point_system() -> None:
    N = 31
    f = _rhs(N)
    u = fast_poisson_2d(f, 1 / (N + 1)).u
    A = poisson_2d(N)
    np.testing.assert_allclose(
        A(u.ravel()), f.ravel(), rtol=0, atol=1e-9 * np.abs(f).max()
    )
    dense = np.linalg.solve(A.to_dense(), f.ravel())
    np.testing.assert_allclose(u.ravel(), dense, atol=1e-12 * np.abs(dense).max())


def test_fast_poisson_agrees_with_multigrid_and_cg() -> None:
    N = 63
    f = _rhs(N).ravel()
    u = fast_poisson_2d(f, 1 / (N + 1)).u.ravel()  # flat input is accepted
    scale = np.abs(u).max()
    mg = multigrid_2d(f, tol=1e-13, maxiter=100)
    assert mg.converged
    np.testing.assert_allclose(mg.x, u, atol=1e-10 * scale)
    # the true residual of this 3969-unknown system stalls near 1e-12 in
    # floating point (cg checks b - A x, not the drifting recursive residual)
    res = cg(poisson_2d(N), f, tol=1e-12)
    assert res.converged
    np.testing.assert_allclose(res.x, u, atol=1e-10 * scale)


def test_fast_poisson_eigenmode_is_exact() -> None:
    # sin(k pi x) sin(m pi y) is an eigenvector of the 5-point Laplacian
    N, k, m = 15, 2, 5
    h = 1 / (N + 1)
    x = np.arange(1, N + 1) * h
    X, Y = np.meshgrid(x, x)
    mode = np.sin(k * np.pi * X) * np.sin(m * np.pi * Y)
    lam = 4 / h**2 * (np.sin(k * np.pi * h / 2) ** 2 + np.sin(m * np.pi * h / 2) ** 2)
    np.testing.assert_allclose(fast_poisson_2d(lam * mode, h).u, mode, atol=1e-13)


def test_fast_poisson_boundary_values_cubic_is_exact() -> None:
    # the 5-point stencil is exact for cubics: u = x^3 + x y^2 + y, -Lap u = -8x
    N = 15
    h = 1 / (N + 1)
    t = np.arange(N + 2) * h
    X, Y = np.meshgrid(t, t)
    exact = X**3 + X * Y**2 + Y
    g = exact.copy()
    g[1:-1, 1:-1] = 123.0  # interior of the boundary array is ignored
    u = fast_poisson_2d(-8 * X[1:-1, 1:-1], h, boundary=g).u
    np.testing.assert_allclose(u, exact[1:-1, 1:-1], atol=1e-12)


def test_fast_poisson_second_order_on_a_rectangle_of_side_2() -> None:
    hs, errs = [], []
    for N in (7, 15, 31, 63):
        h = 2 / (N + 1)  # domain [0, 2]^2
        t = np.arange(N + 2) * h
        X, Y = np.meshgrid(t, t)
        exact = np.exp(X) * np.sin(Y) + np.sin(X * Y)
        f = (X**2 + Y**2) * np.sin(X * Y)  # -Lap(e^x sin y) = 0
        u = fast_poisson_2d(f[1:-1, 1:-1], h, boundary=exact).u
        hs.append(h)
        errs.append(np.abs(u - exact[1:-1, 1:-1]).max())
    assert viz.empirical_order(hs, errs) == pytest.approx(2.0, abs=0.15)


def test_fast_poisson_cost_is_n2_log_n() -> None:
    Ns = np.array([15, 31, 63, 127, 255])
    n = Ns**2  # unknowns
    flops = np.array([fast_poisson_2d(np.ones((N, N)), 1 / (N + 1)).flops for N in Ns])
    # counted flops ~ n log n: slope 1 against n log n, clearly above 1 against n
    assert viz.empirical_order(n * np.log2(n), flops) == pytest.approx(1.0, abs=0.05)
    assert viz.empirical_order(n, flops) > 1.05


def test_fast_poisson_validates_and_keeps_input() -> None:
    f = np.ones((7, 7))
    fast_poisson_2d(f, 0.125, boundary=np.ones((9, 9)))
    np.testing.assert_array_equal(f, np.ones((7, 7)))
    with pytest.raises(ValueError, match="power of two"):
        fast_poisson_2d(np.ones((8, 8)), 0.1)
    with pytest.raises(ValueError, match="square"):
        fast_poisson_2d(np.ones((7, 3)), 0.1)
    with pytest.raises(ValueError, match="h must"):
        fast_poisson_2d(f, 0.0)
    with pytest.raises(ValueError, match="boundary"):
        fast_poisson_2d(f, 0.125, boundary=np.ones((7, 7)))
    with pytest.raises(ValueError):
        fast_poisson_2d(np.ones(10), 0.1)


# --- regressions from the Part 1 audit ---


def test_compress_dct_keeps_exactly_requested_count() -> None:
    img = sample_image(32)
    k = round(0.1 * img.size)
    coeffs = scipy.fft.dctn(compress(img, 0.1, transform="dct"), norm="ortho")
    assert np.count_nonzero(np.abs(coeffs) > 1e-9) == k


@pytest.mark.parametrize(
    ("func", "name", "shape"),
    [
        (dct, "x", (4,)),
        (idct, "X", (4,)),
        (dst1, "x", (3,)),
        (idst1, "X", (3,)),
        (dct2, "a", (4, 4)),
        (idct2, "A", (4, 4)),
    ],
)
def test_real_transforms_reject_complex_input(func, name: str, shape) -> None:
    z = np.ones(shape) + 1j * np.ones(shape)
    with pytest.raises(ValueError, match=f"^{name} must be real"):
        func(z)


def test_compress_dct_rejects_complex_image() -> None:
    img = sample_image(8) + 1j
    with pytest.raises(ValueError, match="image must be real"):
        compress(img, 0.5, transform="dct")


# --------------------------------------------------------------------------
# Trigonometric interpolation and convolution
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [5, 8, 12, 16])
def test_trig_interpolant_hits_the_samples(n) -> None:
    rng = np.random.default_rng(n)
    y = rng.normal(size=n)
    p = trig_interpolant(y, period=3.0, start=-1.0)
    t = -1.0 + 3.0 * np.arange(n) / n
    np.testing.assert_allclose(p(t), y, atol=1e-12)
    assert np.isrealobj(p(0.3))
    yc = y + 1j * rng.normal(size=n)
    np.testing.assert_allclose(trig_interpolant(yc)(np.arange(n) / n), yc, atol=1e-12)


def test_trig_interpolant_reproduces_a_trigonometric_polynomial() -> None:
    f = lambda t: 1.5 - np.cos(2 * np.pi * t) + 0.25 * np.sin(6 * np.pi * t)  # noqa: E731
    for n in (7, 8, 16):
        p = trig_interpolant(f(np.arange(n) / n))
        t = np.linspace(0.0, 1.0, 301)
        np.testing.assert_allclose(p(t), f(t), atol=1e-12)


def test_trig_interpolant_aliases_high_frequencies() -> None:
    # sampled with n = 8, frequency 9 looks exactly like frequency 1
    n = 8
    tj = np.arange(n) / n
    p = trig_interpolant(np.cos(2 * np.pi * 9 * tj))
    t = np.linspace(0, 1, 101)
    np.testing.assert_allclose(p(t), np.cos(2 * np.pi * t), atol=1e-12)
    assert p.frequencies.tolist() == [0, 1, 2, 3, 4, -3, -2, -1]


def test_trig_interpolant_coefficients_follow_numpy() -> None:
    y = np.random.default_rng(2).normal(size=6)
    np.testing.assert_allclose(trig_interpolant(y).coeffs, np.fft.fft(y) / 6)
    with pytest.raises(ValueError, match="period"):
        trig_interpolant(y, period=0.0)
    with pytest.raises(ValueError, match="one-dimensional"):
        trig_interpolant(np.ones((2, 2)))


@pytest.mark.parametrize("n", [3, 8, 10])
def test_circular_convolution_matches_the_direct_sum(n) -> None:
    rng = np.random.default_rng(n)
    a, b = rng.normal(size=n), rng.normal(size=n)
    direct = np.array([sum(a[m] * b[(j - m) % n] for m in range(n)) for j in range(n)])
    np.testing.assert_allclose(convolve_circular(a, b), direct, atol=1e-12)


def test_delta_kernel_shifts_and_echo_adds_a_copy() -> None:
    a = np.arange(1.0, 9.0)
    shift = np.zeros(8)
    shift[3] = 1.0
    np.testing.assert_allclose(convolve_circular(a, shift), np.roll(a, 3), atol=1e-12)
    echo = shift * 0.5
    echo[0] = 1.0
    np.testing.assert_allclose(
        convolve_circular(a, echo), a + 0.5 * np.roll(a, 3), atol=1e-12
    )


@pytest.mark.parametrize("la, lb", [(1, 1), (5, 3), (17, 9), (64, 64)])
def test_linear_convolution_matches_numpy(la, lb) -> None:
    rng = np.random.default_rng(la + lb)
    a, b = rng.normal(size=la), rng.normal(size=lb)
    np.testing.assert_allclose(convolve(a, b), np.convolve(a, b), atol=1e-11)


def test_convolution_validation() -> None:
    with pytest.raises(ValueError, match="equal length"):
        convolve_circular([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="non-empty"):
        convolve([], [1.0])


# --- regressions from the public-release audit -----------------------------------


def test_dft_reduces_the_phase_mod_n() -> None:
    """Angles from j k up to n^2 lose accuracy like n eps (1.5e-13 at n = 1000)."""
    n = 1000
    x = np.random.default_rng(7).standard_normal(n)
    reference = np.fft.fft(x)
    error = np.linalg.norm(dft(x) - reference) / np.linalg.norm(reference)
    assert error < 20 * np.finfo(np.float64).eps


def test_bit_reversal_permutation_accepts_numpy_integers() -> None:
    expected = [0, 4, 2, 6, 1, 5, 3, 7]
    assert bit_reversal_permutation(np.int64(8)).tolist() == expected
    assert bit_reversal_permutation(np.uint8(8)).tolist() == expected
    for bad in (8.0, "8", None):
        with pytest.raises(ValueError, match="integer"):
            bit_reversal_permutation(bad)


def test_trig_interpolant_frequency_range() -> None:
    """k = -floor((n-1)/2), ..., floor(n/2): -1..2 for n = 4, -2..2 for n = 5."""
    assert sorted(trig_interpolant(np.ones(4)).frequencies) == [-1, 0, 1, 2]
    assert sorted(trig_interpolant(np.ones(5)).frequencies) == [-2, -1, 0, 1, 2]


def test_dst1_is_minus_i_times_the_shifted_fft_of_the_odd_extension() -> None:
    x = np.array([1.0, 2.0, 3.0])
    Y = np.fft.fft(np.concatenate([[0.0], x, [0.0], -x[::-1]]))
    assert abs(Y[0]) < 1e-14
    np.testing.assert_allclose(Y[1:4], -1j * dst1(x), atol=1e-13)


def test_fast_poisson_flop_count_matches_the_fft_cost_model() -> None:
    """5 n log2 n per FFT of length n = 2 (N + 1), 4 N batched FFTs."""
    for N in (15, 63, 255):
        flops = fast_poisson_2d(np.ones((N, N)), 1 / (N + 1)).flops
        assert flops == pytest.approx(40 * N**2 * math.log2(2 * (N + 1)), rel=0.1)


def test_fast_poisson_rejects_complex_input() -> None:
    with pytest.raises(ValueError, match="must be real"):
        fast_poisson_2d(1j * np.ones((1, 1)), 0.5)
    with pytest.raises(ValueError, match="must be real"):
        fast_poisson_2d(np.ones((1, 1)), 0.5, boundary=1j * np.ones((3, 3)))
