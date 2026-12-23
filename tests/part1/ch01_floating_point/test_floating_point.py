"""Tests for numprog.part1.ch01_floating_point.floating_point."""

import dataclasses
import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from numprog import viz
from numprog.part1.ch01_floating_point.floating_point import (
    FloatParts,
    Interval,
    classify,
    compose,
    cumsum_in_precision,
    decompose,
    exp_series,
    exp_series_stable,
    forward_difference,
    interval_sum,
    machine_epsilon,
    machine_epsilon_of,
    one_minus_cos_naive,
    one_minus_cos_stable,
    quadratic_roots_naive,
    quadratic_roots_stable,
    relative_condition,
    round_stochastic,
    round_to_bits,
    round_to_format,
    sum_in_precision,
    sum_kahan,
    sum_naive,
    sum_pairwise,
    toy_number_system,
    unit_roundoff,
)


def test_machine_epsilon_matches_numpy() -> None:
    # Exact comparison is fine: both are exact powers of two.
    assert machine_epsilon() == np.finfo(float).eps


def test_machine_epsilon_is_power_of_two() -> None:
    assert machine_epsilon() == 2.0**-52


def test_machine_epsilon_is_gap_after_one() -> None:
    eps = machine_epsilon()
    assert 1.0 + eps > 1.0
    assert 1.0 + eps / 2 == 1.0
    assert np.nextafter(1.0, 2.0) - 1.0 == eps


# --- FloatParts -------------------------------------------------------------


def test_floatparts_accepts_max_values() -> None:
    FloatParts(1, 2**11 - 1, 2**52 - 1)  # must not raise


@pytest.mark.parametrize(
    ("sign", "exp", "mant"),
    [(2, 0, 0), (-1, 0, 0), (0, 2**11, 0), (0, -1, 0), (0, 0, 2**52)],
)
def test_floatparts_rejects_out_of_range(sign: int, exp: int, mant: int) -> None:
    with pytest.raises(ValueError):
        FloatParts(sign, exp, mant)


def test_floatparts_is_frozen() -> None:
    parts = FloatParts(0, 1023, 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        parts.sign = 1  # type: ignore[misc]


def test_floatparts_unbiased_exponent() -> None:
    assert FloatParts(0, 1023, 0).unbiased_exponent == 0  # 1.0
    assert FloatParts(0, 1024, 0).unbiased_exponent == 1  # 2.0


def test_floatparts_bitstring() -> None:
    s = FloatParts(1, 1023, 1).bitstring
    sign, exp, mant = s.split(" | ")
    assert (len(sign), len(exp), len(mant)) == (1, 11, 52)
    assert sign == "1"
    assert exp == "01111111111"
    assert mant == "0" * 51 + "1"


# --- decompose / compose -----------------------------------------------------

ROUNDTRIP_VALUES = [
    1.0,
    -2.5,
    0.1,
    1e308,
    5e-324,  # smallest subnormal
    1e-310,  # subnormal
    2.2250738585072014e-308,  # smallest normal
    math.inf,
    -math.inf,
    0.0,
]


@pytest.mark.parametrize("x", ROUNDTRIP_VALUES)
def test_roundtrip(x: float) -> None:
    assert compose(decompose(x)) == x


def test_roundtrip_random() -> None:
    rng = np.random.default_rng(0)
    xs = rng.standard_normal(1000) * 10.0 ** rng.integers(-300, 300, 1000)
    for x in xs:
        assert compose(decompose(float(x))) == x


def test_negative_zero_keeps_sign() -> None:
    parts = decompose(-0.0)
    assert parts == FloatParts(1, 0, 0)
    # -0.0 == 0.0 is True, so check the sign explicitly
    assert math.copysign(1.0, compose(parts)) == -1.0


def test_nan_roundtrip() -> None:
    parts = decompose(math.nan)
    assert parts.exponent_bits == 2**11 - 1
    assert parts.mantissa_bits != 0
    assert math.isnan(compose(parts))


@pytest.mark.parametrize(
    ("x", "sign", "exponent", "mantissa"),
    [
        (1.0, 0, 0, 0),
        (-1.0, 1, 0, 0),
        (2.0, 0, 1, 0),
        (0.5, 0, -1, 0),
        (1.5, 0, 0, 1 << 51),  # 1.1 in binary: highest mantissa bit set
        (-6.0, 1, 2, 1 << 51),  # -1.5 * 2^2
    ],
)
def test_decompose_known_values(
    x: float, sign: int, exponent: int, mantissa: int
) -> None:
    parts = decompose(x)
    assert parts.sign == sign
    assert parts.unbiased_exponent == exponent
    assert parts.mantissa_bits == mantissa


def test_one_plus_eps_has_lowest_mantissa_bit() -> None:
    assert decompose(1.0 + machine_epsilon()).mantissa_bits == 1


def test_special_values() -> None:
    assert decompose(math.inf) == FloatParts(0, 2**11 - 1, 0)
    assert decompose(5e-324) == FloatParts(0, 0, 1)  # smallest subnormal


def test_compose_matches_numpy_bits() -> None:
    # Independent reference: reinterpret the bits with NumPy
    x = 0.1
    raw = int(np.array(x, dtype=np.float64).view(np.uint64))
    assert decompose(x) == FloatParts(raw >> 63, (raw >> 52) & 0x7FF, raw & (2**52 - 1))


# --- classify ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (0.0, "zero"),
        (-0.0, "zero"),
        (5e-324, "subnormal"),  # smallest subnormal
        (-1e-310, "subnormal"),
        (2.2250738585072014e-308, "normal"),  # smallest normal
        (1.0, "normal"),
        (-1e308, "normal"),
        (math.inf, "inf"),
        (-math.inf, "inf"),
        (math.nan, "nan"),
    ],
)
def test_classify(x: float, expected: str) -> None:
    assert classify(decompose(x)) == expected


def test_classify_largest_exponent_below_special_is_normal() -> None:
    # exponent 0x7FE is the largest normal exponent, 0x7FF is inf/NaN
    assert classify(FloatParts(0, 0x7FE, 0)) == "normal"
    assert classify(FloatParts(0, 0x7FF, 1)) == "nan"


# --- round_to_bits / unit_roundoff ------------------------------------------


def test_round_to_bits_t53_is_identity() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal(1000) * 10.0 ** rng.integers(-100, 100, 1000)
    np.testing.assert_array_equal(round_to_bits(x, 53), x)


def test_round_to_bits_zero_stays_zero() -> None:
    assert round_to_bits(0.0, 3) == 0.0


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        # t = 3: representable numbers in [1, 2) are 1.0, 1.25, 1.5, 1.75
        (1.1, 1.0),
        (1.3, 1.25),
        (-1.3, -1.25),
        (1.9, 2.0),  # rounds up into the next binade
        (1.125, 1.0),  # tie between 1.0 and 1.25 -> even mantissa (1.0)
        (1.375, 1.5),  # tie between 1.25 and 1.5 -> even mantissa (1.5)
        (0.3, 0.3125),  # 0.3 = 0.6 * 2^-1, 0.6 * 8 = 4.8 -> 5
    ],
)
def test_round_to_bits_t3_by_hand(x: float, expected: float) -> None:
    assert round_to_bits(x, 3) == expected


@pytest.mark.parametrize("t", [1, 3, 8, 11, 24])
def test_round_to_bits_error_bound(t: int) -> None:
    rng = np.random.default_rng(t)
    x = rng.standard_normal(10_000) * 10.0 ** rng.integers(-20, 20, 10_000)
    relative_error = np.abs(round_to_bits(x, t) - x) / np.abs(x)
    assert np.all(relative_error <= unit_roundoff(t))


def test_round_to_bits_is_idempotent() -> None:
    x = np.linspace(-10, 10, 101)
    once = round_to_bits(x, 5)
    np.testing.assert_array_equal(round_to_bits(once, 5), once)


def test_round_to_bits_keeps_shape() -> None:
    x = np.ones((3, 4)) * 0.1
    assert round_to_bits(x, 8).shape == (3, 4)


def test_round_to_bits_rejects_t_below_one() -> None:
    with pytest.raises(ValueError):
        round_to_bits(1.0, 0)


def test_unit_roundoff() -> None:
    assert unit_roundoff(53) == machine_epsilon() / 2
    assert unit_roundoff(3) == 0.125
    with pytest.raises(ValueError):
        unit_roundoff(0)


# --- relative_condition --------------------------------------------------------


@pytest.mark.parametrize(
    ("f", "x", "expected"),
    [
        (np.sqrt, 7.0, 0.5),  # kappa = 1/2 for every x
        (np.exp, 3.0, 3.0),  # kappa = |x|
        (lambda x: x**3, -2.0, 3.0),  # kappa = |n| for x^n
        (np.log, 1.0001, 1 / math.log(1.0001)),  # kappa = 1 / |ln x|, huge near 1
        (lambda x: x - 1, 1 + 1e-6, (1 + 1e-6) / ((1 + 1e-6) - 1)),  # cancellation
    ],
)
def test_relative_condition(f, x: float, expected: float) -> None:
    assert relative_condition(f, x) == pytest.approx(expected, rel=1e-6)


def test_relative_condition_explicit_h() -> None:
    assert relative_condition(np.exp, 2.0, h=1e-5) == pytest.approx(2.0, rel=1e-8)


def test_relative_condition_rejects_root() -> None:
    with pytest.raises(ValueError):
        relative_condition(np.sin, 0.0)


# --- quadratic roots -----------------------------------------------------------


def _quadratic_roots_reference(a: float, b: float, c: float) -> tuple[float, float]:
    """Roots with 50 significant digits via decimal (independent reference)."""
    with localcontext() as ctx:
        ctx.prec = 50
        da, db, dc = Decimal(a), Decimal(b), Decimal(c)
        root_d = (db * db - 4 * da * dc).sqrt()
        x1 = (-db - root_d) / (2 * da)
        x2 = (-db + root_d) / (2 * da)
        return (float(min(x1, x2)), float(max(x1, x2)))


@pytest.mark.parametrize("solver", [quadratic_roots_naive, quadratic_roots_stable])
@pytest.mark.parametrize(
    ("a", "b", "c", "expected"),
    [
        (1.0, -5.0, 6.0, (2.0, 3.0)),
        (2.0, 0.0, -8.0, (-2.0, 2.0)),  # b = 0
        (1.0, 4.0, 4.0, (-2.0, -2.0)),  # double root
        (1.0, 0.0, 0.0, (0.0, 0.0)),  # double root at 0
        (-1.0, 1.0, 12.0, (-3.0, 4.0)),  # negative a
    ],
)
def test_quadratic_roots_easy_cases(solver, a, b, c, expected) -> None:
    assert solver(a, b, c) == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("b", [1e6, 1e8, -1e8])
def test_quadratic_roots_stable_is_accurate(b: float) -> None:
    reference = _quadratic_roots_reference(1.0, b, 1.0)
    roots = quadratic_roots_stable(1.0, b, 1.0)
    assert roots == pytest.approx(reference, rel=1e-14)


def test_quadratic_roots_naive_suffers_from_cancellation() -> None:
    small_ref = _quadratic_roots_reference(1.0, 1e8, 1.0)[1]  # about -1e-8
    small_naive = quadratic_roots_naive(1.0, 1e8, 1.0)[1]
    assert abs(small_naive - small_ref) / abs(small_ref) > 1e-3


@pytest.mark.parametrize("solver", [quadratic_roots_naive, quadratic_roots_stable])
def test_quadratic_roots_invalid_input(solver) -> None:
    with pytest.raises(ValueError):
        solver(0.0, 1.0, 1.0)  # not quadratic
    with pytest.raises(ValueError):
        solver(1.0, 0.0, 1.0)  # no real roots


# --- (1 - cos x) / x^2 ---------------------------------------------------------


def _one_minus_cos_reference(x: float) -> float:
    """Taylor series sum_k (-1)^(k+1) x^(2k-2) / (2k)! in 50-digit decimal."""
    with localcontext() as ctx:
        ctx.prec = 50
        dx2 = Decimal(x) ** 2
        total, term, k = Decimal(0), Decimal(1) / 2, 1  # term for k = 1: 1/2!
        while abs(term) > Decimal(10) ** -45:
            total += term
            term = -term * dx2 / ((2 * k + 1) * (2 * k + 2))
            k += 1
        return float(total)


def test_one_minus_cos_stable_is_accurate() -> None:
    xs = np.logspace(-10, 0, 50)
    reference = np.array([_one_minus_cos_reference(x) for x in xs])
    np.testing.assert_allclose(one_minus_cos_stable(xs), reference, rtol=1e-14)


def test_one_minus_cos_variants_agree_for_large_x() -> None:
    xs = np.linspace(0.5, 3.0, 20)
    np.testing.assert_allclose(one_minus_cos_naive(xs), one_minus_cos_stable(xs))


def test_one_minus_cos_naive_cancels_to_zero() -> None:
    # cos(1e-8) rounds to exactly 1.0, so the naive numerator is 0
    assert one_minus_cos_naive(1e-8) == 0.0
    assert one_minus_cos_stable(1e-8) == pytest.approx(0.5, rel=1e-14)


# --- summation -----------------------------------------------------------------

SUMS = [sum_naive, sum_pairwise, sum_kahan]


@pytest.mark.parametrize("summer", SUMS)
def test_sums_match_fsum_on_small_input(summer) -> None:
    xs = np.random.default_rng(2).standard_normal(100)
    assert summer(xs) == pytest.approx(math.fsum(xs), rel=1e-13)


@pytest.mark.parametrize("summer", SUMS)
def test_sums_empty_and_single(summer) -> None:
    assert summer([]) == 0.0
    assert summer([3.5]) == 3.5


@pytest.mark.parametrize("summer", SUMS)
def test_sums_accept_lists_and_arrays(summer) -> None:
    assert summer([1.0, 2.0, 3.0]) == summer(np.array([1.0, 2.0, 3.0])) == 6.0


def test_many_tiny_terms() -> None:
    # 1e-16 < eps/2, so every single 1.0 + 1e-16 rounds back to 1.0
    xs = [1.0] + [1e-16] * 1_000_000
    exact = math.fsum(xs)  # 1.0000000001
    assert sum_naive(xs) == 1.0
    assert sum_kahan(xs) == pytest.approx(exact, rel=1e-15)
    assert sum_pairwise(xs) == pytest.approx(exact, rel=1e-15)


def test_error_ordering_on_random_data() -> None:
    xs = np.random.default_rng(3).random(100_000)
    exact = math.fsum(xs)
    err_naive = abs(sum_naive(xs) - exact)
    err_pairwise = abs(sum_pairwise(xs) - exact)
    err_kahan = abs(sum_kahan(xs) - exact)
    assert err_kahan <= err_pairwise <= err_naive
    assert err_kahan <= 2 * machine_epsilon() * exact


def test_sum_pairwise_block_sizes_agree() -> None:
    xs = np.arange(1.0, 101.0)  # exact in floating point
    for block in [1, 2, 8, 1000]:
        assert sum_pairwise(xs, block=block) == 5050.0
    with pytest.raises(ValueError):
        sum_pairwise(xs, block=0)


# --- forward difference --------------------------------------------------------


def test_forward_difference_accuracy_near_optimal_h() -> None:
    assert abs(forward_difference(np.sin, 1.0, 1e-8) - math.cos(1.0)) < 1e-7


def test_forward_difference_truncation_error_is_first_order() -> None:
    # error ~ |f''(x)| / 2 * h = sin(1) / 2 * h for f = sin
    h = 1e-4
    error = abs(forward_difference(np.sin, 1.0, h) - math.cos(1.0))
    assert error == pytest.approx(math.sin(1.0) / 2 * h, rel=1e-3)


def test_forward_difference_v_shape() -> None:
    h = np.array([1e-2, 1e-8, 1e-14])
    errors = np.abs(forward_difference(np.sin, 1.0, h) - math.cos(1.0))
    assert errors.shape == (3,)
    assert errors[1] < errors[0]  # smaller h helps ...
    assert errors[1] < errors[2]  # ... until rounding error dominates


# --- toy_number_system ---------------------------------------------------------


@pytest.mark.parametrize(("t", "e_min", "e_max"), [(1, 0, 0), (3, -1, 2), (6, -3, 3)])
def test_toy_number_system_count_and_order(t: int, e_min: int, e_max: int) -> None:
    nums = toy_number_system(t, e_min, e_max)
    assert len(nums) == 2 ** (t - 1) * (e_max - e_min + 1)
    assert np.all(np.diff(nums) > 0)
    assert nums[0] == 2.0 ** (e_min - 1)
    assert nums[-1] < 2.0**e_max


def test_toy_number_system_t3_by_hand() -> None:
    # mantissas 0.100, 0.101, 0.110, 0.111 (binary) times 2^1
    np.testing.assert_array_equal(toy_number_system(3, 1, 1), [1.0, 1.25, 1.5, 1.75])


def test_toy_number_system_elements_are_machine_numbers() -> None:
    nums = toy_number_system(5, -2, 3)
    np.testing.assert_array_equal(round_to_bits(nums, 5), nums)


def test_toy_number_system_gap_doubles_per_binade() -> None:
    t = 4
    nums = toy_number_system(t, 0, 3)
    for e in range(0, 3):
        inside = nums[(nums >= 2.0 ** (e - 1)) & (nums < 2.0**e)]
        gaps = np.diff(inside)
        np.testing.assert_allclose(gaps, 2.0 ** (e - t))  # constant inside a binade


def test_toy_number_system_relative_gap_bounds() -> None:
    t = 5
    nums = toy_number_system(t, -2, 2)
    relative_gap = np.diff(nums) / nums[:-1]
    assert np.all(relative_gap <= 2.0 ** (1 - t))
    assert np.all(relative_gap > 2.0**-t)


def test_toy_number_system_invalid_input() -> None:
    with pytest.raises(ValueError):
        toy_number_system(0, 0, 1)
    with pytest.raises(ValueError):
        toy_number_system(3, 2, 1)


# --- other formats: float16, bfloat16, float32 -----------------------------------


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [(np.float16, 2.0**-10), (np.float32, 2.0**-23), (np.float64, 2.0**-52)],
)
def test_machine_epsilon_of(dtype, expected) -> None:
    eps = machine_epsilon_of(dtype)
    assert eps == expected == np.finfo(dtype).eps
    assert type(eps) is dtype


def test_machine_epsilon_of_rejects_integers() -> None:
    with pytest.raises(ValueError):
        machine_epsilon_of(np.int32)


def test_round_to_format_float32_is_bit_exact() -> None:
    x = np.random.default_rng(10).standard_normal(1000) * 10.0 ** np.arange(
        -5, 5
    ).repeat(100)
    np.testing.assert_array_equal(round_to_format(x, "float32"), x.astype(np.float32))


def test_round_to_format_float16_is_bit_exact_in_normal_range() -> None:
    x = np.random.default_rng(11).uniform(-6e4, 6e4, 1000)
    x = x[np.abs(x) > 6.2e-5]
    np.testing.assert_array_equal(round_to_format(x, "float16"), x.astype(np.float16))


def test_round_to_format_bfloat16() -> None:
    assert round_to_format(1 / 3, "bfloat16") == 0.333984375  # 0x3EAB
    x = np.random.default_rng(12).standard_normal(500)
    r = round_to_format(x, "bfloat16")
    np.testing.assert_array_equal(round_to_bits(r, 8), r)  # only 8 bits left
    assert np.max(np.abs(r - x) / np.abs(x)) <= 2.0**-8
    with pytest.raises(ValueError, match="format"):
        round_to_format(1.0, "float8")


# --- single precision bit fields --------------------------------------------------


@pytest.mark.parametrize(
    ("x", "sign", "exp", "mant", "hexword"),
    [
        (1.0, 0, 127, 0, "0x3F800000"),
        (-13.625, 1, 130, 5898240, "0xC15A0000"),
        (0.1, 0, 123, 5033165, "0x3DCCCCCD"),
        (-0.0, 1, 0, 0, "0x80000000"),
    ],
)
def test_decompose_single(x, sign, exp, mant, hexword) -> None:
    parts = decompose(x, precision="single")
    assert (parts.sign, parts.exponent_bits, parts.mantissa_bits) == (sign, exp, mant)
    assert parts.hex == hexword
    assert compose(parts) == np.float32(x)


def test_single_precision_widths_and_classes() -> None:
    parts = decompose(1.0, precision="single")
    assert parts.bitstring == "0 | 01111111 | " + "0" * 23
    assert parts.unbiased_exponent == 0
    assert classify(decompose(1e-45, precision="single")) == "subnormal"
    assert classify(decompose(1e39, precision="single")) == "inf"  # overflow
    assert classify(decompose(float("nan"), precision="single")) == "nan"
    with pytest.raises(ValueError):
        FloatParts(0, 256, 0, precision="single")
    with pytest.raises(ValueError):
        decompose(1.0, precision="half")
    assert decompose(1.0).hex == "0x3FF0000000000000"


# --- summation in low precision ---------------------------------------------------


def test_sum_in_precision_53_bits_is_double() -> None:
    xs = np.random.default_rng(13).standard_normal(200)
    assert sum_in_precision(xs, 53, "naive") == sum_naive(xs)
    assert sum_in_precision(xs, 53, "kahan") == sum_kahan(xs)
    assert sum_in_precision(xs, 53, "pairwise") == sum_pairwise(xs)


def test_sum_in_bfloat16_naive_stagnates_kahan_does_not() -> None:
    xs = np.full(10_000, 0.01)
    exact = float(np.sum(round_to_format(xs, "bfloat16")))  # same inputs
    err = {
        m: abs(sum_in_precision(xs, 8, m) - exact) / exact
        for m in ("naive", "pairwise", "kahan")
    }
    assert err["naive"] > 0.5  # the running sum stops growing
    # both stay within a few units of 2^-8; Kahan's bound has an n u^2 term,
    # which is no longer negligible for u = 2^-8 and n = 10^4
    assert err["pairwise"] < 0.01
    assert err["kahan"] < 0.02


def test_sum_in_precision_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        sum_in_precision([1.0], 0, "naive")
    with pytest.raises(ValueError):
        sum_in_precision([1.0], 8, "fast")


# --------------------------------------------------------------------------
# Stochastic rounding
# --------------------------------------------------------------------------


def test_round_stochastic_keeps_numbers_with_t_bits() -> None:
    x = round_to_bits(np.random.default_rng(0).standard_normal(1000), 8)
    np.testing.assert_array_equal(round_stochastic(x, 8, np.random.default_rng(1)), x)


def test_round_stochastic_returns_one_of_the_two_neighbours() -> None:
    x = np.random.default_rng(2).uniform(-50, 50, 5000)
    r = round_stochastic(x, 8, np.random.default_rng(3))
    np.testing.assert_array_equal(round_to_bits(r, 8), r)  # r has 8 bits
    spacing = np.ldexp(1.0, np.frexp(x)[1] - 8)  # spacing of the binade of x
    assert np.all(np.abs(r - x) < spacing)  # so r is a neighbour of x
    # both directions occur, it is not just truncation
    assert np.any(r > x) and np.any(r < x)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_round_stochastic_rounds_up_with_probability_distance(sign: float) -> None:
    # 1 + 1/4 of the spacing 2^-7: away from zero with probability 1/4
    x = sign * (1.0 + 0.25 * 2.0**-7)
    n = 100_000
    r = round_stochastic(np.full(n, x), 8, np.random.default_rng(4))
    away = np.mean(np.abs(r) > abs(x))
    assert abs(away - 0.25) < 0.01  # binomial std is 0.0014
    # unbiased: the mean is x up to the sampling error of the mean
    sampling_std = 2.0**-7 * math.sqrt(0.25 * 0.75 / n)
    assert abs(np.mean(r) - x) < 5 * sampling_std


def test_round_stochastic_special_values_and_seed() -> None:
    x = np.array([0.0, -0.0, np.inf, -np.inf, np.nan])
    r = round_stochastic(x, 8, np.random.default_rng(5))
    np.testing.assert_array_equal(r, x)  # NaN == NaN for assert_array_equal
    assert math.copysign(1.0, r[1]) == -1.0  # -0 stays -0
    y = np.random.default_rng(6).random(100)
    np.testing.assert_array_equal(
        round_stochastic(y, 5, np.random.default_rng(7)),
        round_stochastic(y, 5, np.random.default_rng(7)),
    )
    with pytest.raises(ValueError):
        round_stochastic(1.0, 0)


def test_sum_in_bfloat16_stochastic_rounding_does_not_stall() -> None:
    xs = np.full(10_000, 0.01)
    exact = float(np.sum(round_to_format(xs, "bfloat16")))
    nearest = sum_in_precision(xs, 8, "naive")
    runs = [
        sum_in_precision(xs, 8, "naive", "stochastic", np.random.default_rng(s))
        for s in range(30)
    ]
    rel = (np.array(runs) - exact) / exact
    assert (nearest - exact) / exact < -0.9  # round to nearest stalls
    assert np.all(np.abs(rel) < 0.3)  # every stochastic run keeps growing
    # unbiased: one run scatters by about 6 %, the mean of 30 by about 1 %
    assert abs(np.mean(rel)) < 0.04


def test_sum_in_precision_stochastic_methods_and_bad_rounding() -> None:
    xs = np.random.default_rng(8).random(2000)
    exact = math.fsum(round_to_format(xs, "bfloat16"))
    for method in ("pairwise", "kahan"):
        s = sum_in_precision(xs, 8, method, "stochastic", np.random.default_rng(9))
        assert abs(s - exact) / exact < 0.02
    with pytest.raises(ValueError):
        sum_in_precision(xs, 8, "naive", "truncate")


def test_cumsum_in_precision_matches_sum_in_precision() -> None:
    xs = np.random.default_rng(10).random(500)
    for t in (8, 53):
        c = cumsum_in_precision(xs, t)
        assert c.shape == (500,)
        assert c[-1] == sum_in_precision(xs, t, "naive")
    np.testing.assert_array_equal(cumsum_in_precision(xs, 53), np.cumsum(xs))
    # same seed, same random numbers: the stochastic loops agree as well
    c = cumsum_in_precision(xs, 8, "stochastic", np.random.default_rng(11))
    s = sum_in_precision(xs, 8, "naive", "stochastic", np.random.default_rng(11))
    assert c[-1] == s


def test_small_updates_vanish_with_nearest_but_not_stochastic() -> None:
    # w = 1, then 10^4 updates of 2^-13, smaller than half the spacing 2^-7
    # of bfloat16 at 1: round to nearest never moves w, stochastic rounding
    # reaches the exact 1 + 10^4 * 2^-13 on average
    updates = np.concatenate([[1.0], np.full(10_000, 2.0**-13)])
    exact = 1.0 + 10_000 * 2.0**-13
    np.testing.assert_array_equal(cumsum_in_precision(updates, 8)[1:], 1.0)
    finals = [
        cumsum_in_precision(updates, 8, "stochastic", np.random.default_rng(s))[-1]
        for s in range(50)
    ]
    assert abs(np.mean(finals) - exact) < 0.05  # one run: std about 0.09


def test_correlated_random_numbers_can_stall_stochastic_rounding() -> None:
    # The coin flips must be independent of the data. With the data's own
    # seed, u_k equals the k-th summand (up to rounding), the round-up
    # probability x_k / spacing is smaller than u_k once the spacing exceeds
    # 1, and the sum stalls exactly like round to nearest.
    xs = np.random.default_rng(1).random(10_000)
    stalled = sum_in_precision(xs, 8, "naive", "stochastic", np.random.default_rng(1))
    independent = sum_in_precision(
        xs, 8, "naive", "stochastic", np.random.default_rng(12345)
    )
    exact = math.fsum(round_to_format(xs, "bfloat16"))
    assert stalled == sum_in_precision(xs, 8, "naive")
    assert abs(independent - exact) / exact < 0.3


# --- directed rounding modes --------------------------------------------------

_MODES = ["nearest", "zero", "up", "down"]


def _random_doubles(seed: int, n: int = 10_000) -> np.ndarray:
    """Signed doubles spread over ten decades, inside the float32 normal range."""
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, 1.0], n) * 10.0 ** rng.uniform(-4, 4, n)


def _hardware_directed(x: np.ndarray, dtype: type) -> dict[str, np.ndarray]:
    """Directed roundings from a NumPy cast (round to nearest) and nextafter."""
    n = x.astype(dtype)
    down = np.where(n <= x, n, np.nextafter(n, dtype(-np.inf))).astype(np.float64)
    up = np.where(n >= x, n, np.nextafter(n, dtype(np.inf))).astype(np.float64)
    return {
        "nearest": n.astype(np.float64),
        "down": down,
        "up": up,
        "zero": np.where(x > 0, down, up),
    }


@pytest.mark.parametrize("mode", _MODES)
def test_directed_rounding_matches_float32_hardware(mode: str) -> None:
    x = _random_doubles(20)
    ref = _hardware_directed(x, np.float32)[mode]
    np.testing.assert_array_equal(round_to_format(x, "float32", mode), ref)


@pytest.mark.parametrize("mode", _MODES)
def test_directed_rounding_matches_float16_hardware(mode: str) -> None:
    rng = np.random.default_rng(21)
    x = rng.choice([-1.0, 1.0], 10_000) * 10.0 ** rng.uniform(-4, 4.7, 10_000)
    ref = _hardware_directed(x, np.float16)[mode]
    np.testing.assert_array_equal(round_to_format(x, "float16", mode), ref)


@pytest.mark.parametrize("fmt", ["float16", "bfloat16", "float32"])
def test_down_nearest_up_are_ordered_and_one_ulp_apart(fmt: str) -> None:
    x = _random_doubles(22)
    t = {"float16": 11, "bfloat16": 8, "float32": 24}[fmt]
    down, near, up = (round_to_format(x, fmt, m) for m in ("down", "nearest", "up"))
    assert np.all(down <= x) and np.all(x <= up)
    assert np.all(down <= near) and np.all(near <= up)
    # ulp of the binade of x: x = m 2^e with 0.5 <= |m| < 1, spacing 2^(e - t)
    ulp = np.ldexp(1.0, np.frexp(x)[1] - t)
    gap = up - down
    on_grid = gap == 0
    np.testing.assert_array_equal(gap[~on_grid], ulp[~on_grid])
    assert not np.any(on_grid)  # random doubles are almost never on a t-bit grid


@pytest.mark.parametrize("t", [3, 8, 11])
def test_directed_modes_agree_with_trunc_floor_ceil_on_the_grid(t: int) -> None:
    # In [2^(t-1), 2^t) the t-bit numbers are the integers (spacing 1), so the
    # modes must be np.trunc, np.floor and np.ceil, after any scaling by 2^k.
    rng = np.random.default_rng(23)
    y = rng.choice([-1.0, 1.0], 2000) * rng.uniform(2.0 ** (t - 1), 2.0**t, 2000)
    for k in (-7, 0, 5):
        x = np.ldexp(y, k)
        for mode, ref in [("zero", np.trunc), ("down", np.floor), ("up", np.ceil)]:
            np.testing.assert_array_equal(
                round_to_bits(x, t, mode), np.ldexp(ref(y), k), err_msg=mode
            )


@pytest.mark.parametrize("mode", _MODES)
def test_every_mode_keeps_grid_points_and_zero(mode: str) -> None:
    grid = toy_number_system(4, -3, 3)
    grid = np.concatenate([grid, -grid])
    np.testing.assert_array_equal(round_to_bits(grid, 4, mode), grid)
    assert round_to_bits(0.0, 4, mode) == 0.0
    assert np.isinf(round_to_bits(np.inf, 4, mode))


def test_directed_modes_by_hand_in_a_4_bit_system() -> None:
    # 4 bits: neighbours of 1.3 are 1.25 = 10/8 and 1.375 = 11/8
    x = np.array([1.3, -1.3, 1.3125])  # 1.3125 is the midpoint 21/16
    assert list(round_to_bits(x, 4, "down")) == [1.25, -1.375, 1.25]
    assert list(round_to_bits(x, 4, "up")) == [1.375, -1.25, 1.375]
    assert list(round_to_bits(x, 4, "zero")) == [1.25, -1.25, 1.25]
    assert list(round_to_bits(x, 4, "nearest")) == [1.25, -1.25, 1.25]  # half even
    assert round_to_bits(1.9, 4, "up") == 2.0  # carry into the next binade


def test_directed_rounding_symmetries() -> None:
    x = _random_doubles(24, 2000)
    np.testing.assert_array_equal(
        round_to_bits(-x, 7, "up"), -round_to_bits(x, 7, "down")
    )
    np.testing.assert_array_equal(
        round_to_bits(-x, 7, "zero"), -round_to_bits(x, 7, "zero")
    )


def test_round_to_bits_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="mode"):
        round_to_bits(1.0, 4, "stochastic")
    with pytest.raises(ValueError, match="mode"):
        round_to_format(1.0, "float16", "away")


# --- interval_sum -------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["float16", "bfloat16", "float32"])
def test_interval_sum_encloses_exact_and_nearest_sum(fmt: str) -> None:
    xs = np.random.default_rng(25).standard_normal(500)
    box = interval_sum(xs, fmt)
    assert isinstance(box, Interval)
    exact = sum(Fraction(float(v)) for v in xs)
    assert Fraction(box.lower) <= exact <= Fraction(box.upper)
    assert math.fsum(xs) in box
    t = {"float16": 11, "bfloat16": 8, "float32": 24}[fmt]
    assert sum_in_precision(xs, t, "naive") in box
    # each of the 2n roundings moves a bound by at most 2^(1-t) times a
    # partial sum, and every partial sum is at most sum|x| (plus rounding)
    assert 0 < box.width <= 2 * len(xs) * 2.0 ** (1 - t) * 1.01 * np.sum(np.abs(xs))


def test_interval_sum_is_exact_when_no_rounding_happens() -> None:
    xs = [0.5, 0.25, -1.0, 3.0]  # all sums have few bits
    box = interval_sum(xs, "bfloat16")
    assert box.lower == box.upper == 2.75 and box.width == 0.0


def test_interval_sum_survives_inexact_double_addition() -> None:
    # 1 - 2^-60 is not a double: fl(1 - 2^-60) = 1. Rounding that down would
    # give lower = 1 > exact sum; the bound must step to the next grid point.
    box = interval_sum([1.0, -(2.0**-60)], "float32")
    assert box.lower == 1.0 - 2.0**-24 and box.upper == 1.0
    box = interval_sum([1.0, 2.0**-60], "float32")
    assert box.lower == 1.0 and box.upper == 1.0 + 2.0**-23


def test_interval_sum_relative_width_grows_linearly_in_n() -> None:
    # Positive summands: each addition adds about one ulp of the partial sum,
    # so the width relative to the sum grows like n * 2^-t.
    xs = np.random.default_rng(26).random(16_000)
    ns = np.array([250, 500, 1000, 2000, 4000, 8000, 16_000])
    rel = [interval_sum(xs[:n], "float32").width / np.sum(xs[:n]) for n in ns]
    assert 0.8 < viz.empirical_order(ns, rel) < 1.2


def test_interval_sum_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="format"):
        interval_sum([1.0], "float8")
    with pytest.raises(ValueError, match="finite"):
        interval_sum([1.0, np.nan], "float32")


# --- regressions from the Part 1 audit ------------------------------------------


def test_one_minus_cos_stable_survives_tiny_x() -> None:
    """x**2 underflows below about 1e-154; the result must stay 1/2."""
    for x in (1e-160, 1e-162, 1e-200, 5e-324):
        assert one_minus_cos_stable(x) == pytest.approx(0.5, rel=1e-14)


@pytest.mark.parametrize("t", [27, 30, 40, 52])
def test_sum_in_precision_rounds_the_exact_sum_once(t: int) -> None:
    """1 + (2^-t + 2^-(2t-1)) lies just above a tie of the t-bit grid. Rounding
    the double sum first (to the tie) and then to t bits would round down."""
    small = 2.0**-t + 2.0 ** -(2 * t - 1)
    assert _round_to_t(small, t) == small  # the summand itself has t bits
    assert sum_in_precision([1.0, small], t, "naive") == 1.0 + 2.0 ** (1 - t)


def _round_to_t(x: float, t: int) -> float:
    return float(round_to_bits(x, t))


@pytest.mark.parametrize("x", [1e-5, 1e-3, 0.1, 3.0, 1e8])
def test_relative_condition_default_step_scales_with_x(x: float) -> None:
    assert relative_condition(np.sqrt, x) == pytest.approx(0.5, rel=1e-6)
    assert relative_condition(lambda v: v**3, x) == pytest.approx(3.0, rel=1e-6)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_quadratic_roots_survive_huge_and_tiny_coefficients(scale: float) -> None:
    """Scaling all coefficients does not change the roots (here -2 and -1/2)."""
    for solver in (quadratic_roots_naive, quadratic_roots_stable):
        roots = solver(2 * scale, 5 * scale, 2 * scale)
        np.testing.assert_allclose(roots, (-2.0, -0.5), rtol=1e-15)
    x1, x2 = quadratic_roots_stable(1.0, 1e200, 1.0)
    assert x1 == pytest.approx(-1e200, rel=1e-15)
    assert x2 == pytest.approx(-1e-200, rel=1e-15)


def test_stochastic_rounding_accepts_an_integer_seed() -> None:
    a = round_stochastic(np.full(50, 1 / 3), 4, 7)
    b = round_stochastic(np.full(50, 1 / 3), 4, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)
    s = sum_in_precision([0.1] * 300, 8, "naive", "stochastic", 7)
    assert s == sum_in_precision(
        [0.1] * 300, 8, "naive", "stochastic", np.random.default_rng(7)
    )


def test_exp_series_is_accurate_for_positive_x() -> None:
    for x in (0.0, 0.5, 3.0, 20.0, 40.0):
        assert exp_series(x) == pytest.approx(math.exp(x), rel=1e-14)


def test_alternating_exp_series_cancels_and_the_stable_variant_does_not() -> None:
    errors = {}
    for x in (5.0, 10.0, 15.0, 20.0, 25.0):
        exact = math.exp(-x)
        errors[x] = abs(exp_series(-x) - exact) / exact
        assert abs(exp_series_stable(-x) - exact) / exact < 1e-14
    # the error grows roughly like eps e^(2x): many digits lost by x = 20
    assert errors[20.0] > 1e-3 and errors[25.0] > 1
    assert errors[5.0] < errors[15.0] < errors[25.0]


def test_exp_series_validation() -> None:
    with pytest.raises(ValueError, match="finite"):
        exp_series(math.inf)
    with pytest.raises(ValueError, match="settled"):
        exp_series(50.0, max_terms=5)


# --- regressions from the public-release audit -----------------------------------

EPS = np.finfo(np.float64).eps


def _decimal_pi(digits: int) -> Decimal:
    """pi by Machin's formula 16 atan(1/5) - 4 atan(1/239), in Decimal."""

    def atan_inv(k: int) -> Decimal:
        x, total, n = Decimal(1) / k, Decimal(0), 0
        term = x
        while term > Decimal(10) ** -(digits + 5):
            total += term / (2 * n + 1) * (-1) ** n
            term *= x * x
            n += 1
        return total

    with localcontext() as ctx:
        ctx.prec = digits + 10
        return +(16 * atan_inv(5) - 4 * atan_inv(239))


_PI_60 = _decimal_pi(60)


def _decimal_sin(h: float) -> Decimal:
    """sin(h) of the exact double h, to about 40 digits (reduce mod 2 pi)."""
    with localcontext() as ctx:
        ctx.prec = 60
        dh = Decimal(h)
        r = dh - 2 * _PI_60 * (dh / (2 * _PI_60)).to_integral_value()
        total, term, k = Decimal(0), r, 1
        while term != 0 and abs(term) > Decimal(10) ** -50 * abs(total):
            total += term
            term = -term * r * r / ((2 * k) * (2 * k + 1))
            k += 1
        return total


def test_one_minus_cos_stable_is_accurate_near_the_zeros_of_one_minus_cos() -> None:
    """np.sinc(x / 2 pi) rounded x / 2 pi: up to 1e6 eps near x = 2 pi k."""
    rng = np.random.default_rng(5)
    k = np.unique(np.round(np.geomspace(1, 1.5e5, 60)))
    xs = np.concatenate(
        [
            2 * np.pi * k + rng.uniform(-1e-3, 1e-3, k.size),
            [6.4, 31.4159, 3.3e6, -31.4159],
            rng.uniform(6.0, 6.5, 40),
        ]
    )
    for x in xs:
        s = _decimal_sin(float(x) / 2)
        with localcontext() as ctx:
            ctx.prec = 40
            exact = float(2 * s * s / Decimal(float(x)) ** 2)
        # about 2 eps here; the old np.sinc form was at 67 eps and more
        assert abs(float(one_minus_cos_stable(x)) - exact) <= 8 * EPS * exact


def test_one_minus_cos_stable_masks_zero_and_keeps_tiny_x() -> None:
    out = one_minus_cos_stable(np.array([0.0, 5e-324, -5e-324, 1e-9, -2e-8]))
    assert np.isnan(out[0])
    np.testing.assert_allclose(out[1:], 0.5, rtol=1e-15)


def _decimal_roots(a: float, b: float, c: float) -> tuple[float, float]:
    """Both roots from 60-digit Decimal arithmetic, without cancellation."""
    with localcontext() as ctx:
        ctx.prec = 60
        da, db, dc = Decimal(a), Decimal(b), Decimal(c)
        root = (db * db - 4 * da * dc).sqrt()
        q = -(db + root) / 2 if db >= 0 else -(db - root) / 2
        roots = (float(q / da), float(dc / q))
    return (min(roots), max(roots))


@pytest.mark.parametrize(
    ("a", "b", "c"),
    [
        (1e-300, -3e-100, 2e100),  # 4ac underflows to 0 after one common scaling
        (1e-200, 1e10, 1e200),
        (1e-170, 1.0, 1e150),  # the small coefficient became subnormal
        (1e160, 1e10, 1e-160),
        (1.0, 1e300, 1e-300),
        (1e300, 1e300, -1e300),
        (-1e-300, 1e-300, 1e-300),
    ],
)
def test_quadratic_roots_stable_spans_the_whole_double_range(a, b, c) -> None:
    np.testing.assert_allclose(
        quadratic_roots_stable(a, b, c), _decimal_roots(a, b, c), rtol=4 * EPS
    )


def test_quadratic_roots_extreme_coefficients_edge_cases() -> None:
    # the large root -1e400 is beyond the double range: -inf, not an error
    x1, x2 = quadratic_roots_stable(1e-200, 1e200, 1.0)
    assert x1 == -math.inf and x2 == pytest.approx(-1e-200, rel=4 * EPS)
    # D = 1e-340 - 4 < 0 although b^2 underflows: no real roots
    for solver in (quadratic_roots_naive, quadratic_roots_stable):
        with pytest.raises(ValueError, match="no real roots"):
            solver(1e-200, 1e-170, 1e200)
        with pytest.raises(ValueError, match="finite"):
            solver(1.0, math.inf, 1.0)
    # the naive formula is scaled as well: its large root is accurate here
    assert quadratic_roots_naive(1e-200, 1e10, 1e200)[0] == pytest.approx(
        -1e210, rel=4 * EPS
    )


def test_quadratic_scaling_changes_no_rounding_of_the_naive_formula() -> None:
    """Powers of two only move exponents: the cancellation demo is unchanged."""
    for b in np.logspace(1, 9, 80):
        root_d = math.sqrt(b * b - 4.0)
        assert quadratic_roots_naive(1.0, b, 1.0) == (
            (-b - root_d) / 2,
            (-b + root_d) / 2,
        )


@pytest.mark.parametrize(("lo", "hi", "bound"), [(0, 30, 10), (200, 700, 40)])
def test_exp_series_error_grows_slowly_as_documented(lo, hi, bound) -> None:
    rng = np.random.default_rng(6)
    for x in rng.uniform(lo, hi, 60):
        with localcontext() as ctx:
            ctx.prec = 40
            exact = Decimal(float(x)).exp()
            exact_neg = Decimal(-float(x)).exp()
        error = abs(Decimal(exp_series(float(x))) - exact) / exact
        error_neg = abs(Decimal(exp_series_stable(-float(x))) - exact_neg) / exact_neg
        assert float(error) <= bound * EPS and float(error_neg) <= bound * EPS


@pytest.mark.parametrize("x", [1e-8, 1e-10, 1e-12, 1e-14])
def test_relative_condition_default_step_has_an_absolute_error_floor(x) -> None:
    """kappa = x for exp; the default step resolves it only to eps^(2/3)."""
    assert abs(relative_condition(math.exp, x) - x) <= EPS ** (2 / 3)
    # a step on the scale of exp (1) recovers kappa to many digits
    h = EPS ** (1 / 3)
    assert relative_condition(math.exp, x, h=h) == pytest.approx(x, rel=1e-8)
    assert relative_condition(math.exp, 1e-12) < 1e-12 / 2  # lost, as documented


def test_rounding_to_more_than_53_bits_changes_nothing() -> None:
    x = np.array([1.3, -2.7e-300, 1.7976931348623157e308, 0.1])
    for t in (53, 54, 1024, 1025, 1100):
        np.testing.assert_array_equal(round_to_bits(x, t), x)
        np.testing.assert_array_equal(round_stochastic(x, t, 0), x)
    xs = [0.1, 0.2, 0.3, 1e-3]
    for method in ("naive", "pairwise", "kahan"):
        assert sum_in_precision(xs, 1100, method) == sum_in_precision(xs, 53, method)
    assert cumsum_in_precision(xs, 1100)[-1] == sum_naive(xs)


def test_rounding_beyond_the_double_range_gives_inf() -> None:
    big = 1.7976931348623157e308  # (1 - 2^-53) 2^1024 rounds up to 2^1024
    with np.errstate(over="raise"):  # no overflow warning escapes
        assert round_to_bits(big, 3) == math.inf
        assert round_to_bits(-big, 3) == -math.inf
        assert round_to_bits(big, 3, "down") == 0.875 * 2.0**1023 * 2
    assert sum_in_precision([big], 3, "naive") == math.inf
    assert interval_sum([big], "bfloat16").upper == math.inf


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (np.dtype("float32"), 2.0**-23),
        ("float64", 2.0**-52),
        (np.dtype(np.float16), 2.0**-10),
    ],
)
def test_machine_epsilon_of_accepts_dtype_objects_and_strings(dtype, expected) -> None:
    eps = machine_epsilon_of(dtype)
    assert eps == expected and eps.dtype == np.dtype(dtype)
