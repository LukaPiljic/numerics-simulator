"""Tests for numprog.part1.ch01_floating_point.formats."""

import math
from fractions import Fraction

import numpy as np
import pytest

from numprog.part1.ch01_floating_point.floating_point import (
    ROUNDING_MODES,
    round_to_bits,
    toy_number_system,
)
from numprog.part1.ch01_floating_point.formats import (
    FLOAT16,
    FLOAT32,
    BinaryFormat,
    FixedPoint,
    FloatSystem,
    expansion,
    round_integer,
    to_digits,
)

MODES = list(ROUNDING_MODES)


# --------------------------------------------------------------------------
# Digits
# --------------------------------------------------------------------------


def test_to_digits_agrees_with_python_formatting() -> None:
    for n in [0, 1, 7, 19, 255, 1000, 65535, 123456789]:
        assert to_digits(n, 2) == format(n, "b")
        assert to_digits(n, 16) == format(n, "X")
        assert to_digits(n, 8) == format(n, "o")
        assert int(to_digits(n, 7), 7) == n
    assert to_digits(-10, 2) == "-1010"


def test_expansion_reproduces_the_fraction() -> None:
    # value = integer + preperiod / B^p + period / (B^p (B^q - 1))
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = int(rng.integers(1, 60))
        x = Fraction(int(rng.integers(-500, 500)), q)
        for base in (2, 3, 10, 16):
            e = expansion(x, base)
            p, r = len(e.preperiod), len(e.period)
            value = Fraction(int(e.integer, base))
            if p:
                value += Fraction(int(e.preperiod, base), base**p)
            if r:
                value += Fraction(int(e.period, base), base**p * (base**r - 1))
            assert (-value if e.negative else value) == x


def test_expansion_terminates_exactly_for_powers_of_the_base() -> None:
    assert expansion(Fraction(13, 8)).period == ""
    assert str(expansion(Fraction(13, 8))) == "1.101"
    assert str(expansion(Fraction(5, 6))) == "0.1(10)"
    assert str(expansion(Fraction(-1, 3))) == "-0.(01)"
    assert expansion(Fraction(1, 5), 10).period == ""
    # in base 2 every odd factor of the denominator makes it periodic
    for q in (3, 5, 7, 9, 11, 13):
        assert expansion(Fraction(1, q)).period
    assert expansion(Fraction(1, 3)).digits_after_point(7) == "0101010"


def test_round_integer_modes() -> None:
    cases = {  # x: nearest, zero, up, down
        Fraction(5, 2): (2, 2, 3, 2),
        Fraction(7, 2): (4, 3, 4, 3),
        Fraction(-5, 2): (-2, -2, -2, -3),
        Fraction(13, 5): (3, 2, 3, 2),
        Fraction(-13, 5): (-3, -2, -2, -3),
        Fraction(4): (4, 4, 4, 4),
    }
    for x, expected in cases.items():
        assert tuple(round_integer(x, m) for m in MODES) == expected


# --------------------------------------------------------------------------
# FloatSystem F(B, t, alpha, beta)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("t", "e_min", "e_max"), [(2, -1, 2), (3, -2, 1), (4, 0, 3)])
def test_base_2_system_is_the_toy_system_of_floating_point(t, e_min, e_max) -> None:
    # M * 2^E with 2^(t-1) <= M < 2^t is m * 2^e with m in [1/2, 1), e = E + t
    system = FloatSystem(2, t, e_min - t, e_max - t)
    ours = [float(v) for v in system.numbers()]
    np.testing.assert_array_equal(ours, toy_number_system(t, e_min, e_max))
    assert len(ours) == system.count
    assert system.smallest == Fraction(ours[0]) and system.largest == Fraction(ours[-1])


def test_base_2_rounding_agrees_with_round_to_bits() -> None:
    system = FloatSystem(2, 5, -40, 40)
    rng = np.random.default_rng(1)
    for x in rng.uniform(-50, 50, 300):
        for mode in MODES:
            assert system.round(x, mode) == Fraction(float(round_to_bits(x, 5, mode)))


@pytest.mark.parametrize("base", [2, 3, 10])
def test_rounding_properties_and_error_bounds(base) -> None:
    """Monotone, idempotent, onto; error <= rho/2 (nearest), < rho (directed)."""
    system = FloatSystem(base, 3, -4, 1)
    numbers = system.numbers()
    rng = np.random.default_rng(base)
    xs = sorted(
        Fraction(v).limit_denominator(10**6)
        for v in rng.uniform(float(system.smallest), float(system.largest), 400)
    )
    for mode in MODES:
        rounded = [system.round(x, mode) for x in xs]
        assert rounded == sorted(rounded)  # monotone
        assert all(system.round(r, mode) == r for r in rounded)  # idempotent
        assert all(system.round(f, mode) == f for f in numbers)  # onto
        worst = max(abs(r - x) / x for r, x in zip(rounded, xs, strict=True))
        if mode == "nearest":
            assert worst <= system.resolution / 2
        else:
            assert worst < system.resolution


def test_decimal_system_rounds_like_written_digits() -> None:
    system = FloatSystem(10, 4, -10, 10)
    assert system.round(Fraction(314159, 100000)) == Fraction(3142, 1000)
    assert system.round(Fraction(1, 3)) == Fraction(3333, 10000)
    assert system.round(Fraction(2, 3), "zero") == Fraction(6666, 10000)
    assert system.round(Fraction(2, 3)) == Fraction(6667, 10000)
    assert system.round(Fraction(99995, 10)) == 10000  # carries into 1000 * 10^1
    assert system.resolution == Fraction(1, 1000)


def test_underflow_rounds_to_zero_or_sigma_and_overflow_raises() -> None:
    system = FloatSystem(10, 2, -1, 1)
    sigma = system.smallest  # 10 * 10^-1 = 1
    assert sigma == 1 and system.largest == 990
    assert system.round(Fraction(3, 10)) == 0
    assert system.round(Fraction(7, 10)) == sigma
    assert system.round(Fraction(3, 10), "up") == sigma
    assert system.round(Fraction(-3, 10), "down") == -sigma
    with pytest.raises(OverflowError):
        system.round(996)
    assert system.round(996, "zero") == 990


def test_float_system_validation() -> None:
    with pytest.raises(ValueError, match="base"):
        FloatSystem(1, 3, 0, 1)
    with pytest.raises(ValueError, match="t must"):
        FloatSystem(2, 0, 0, 1)
    with pytest.raises(ValueError, match="e_min"):
        FloatSystem(2, 3, 2, 1)
    with pytest.raises(ValueError, match="mode"):
        FloatSystem(2, 3, 0, 1).round(1, "sideways")
    with pytest.raises(ValueError, match="finite"):
        FloatSystem(2, 3, 0, 1).round(math.inf)


# --------------------------------------------------------------------------
# BinaryFormat (IEEE 754 rules)
# --------------------------------------------------------------------------


def _bits_of(x: float, dtype) -> int:
    uint = {np.float16: np.uint16, np.float32: np.uint32}[dtype]
    return int(np.array(x, dtype=dtype).view(uint))


@pytest.mark.parametrize(
    ("fmt", "dtype"), [(FLOAT16, np.float16), (FLOAT32, np.float32)]
)
def test_encode_agrees_with_numpy_casts(fmt, dtype) -> None:
    """Every double (an exact binary fraction) rounds as NumPy's cast does."""
    rng = np.random.default_rng(2)
    tiny = float(fmt.min_subnormal)
    huge = float(fmt.max_finite)
    xs = np.concatenate(
        [
            rng.uniform(-4, 4, 300),
            np.exp(rng.uniform(np.log(tiny / 4), np.log(huge * 1.2), 600)),
            [0.0, -0.0, tiny / 2, tiny * 0.75, huge, huge * 1.0001, math.inf],
        ]
    )
    for x in xs:
        x = float(x)
        e = fmt.encode(x)
        word = int(e.bits.replace(" | ", ""), 2)
        if x == 0:
            continue  # NumPy keeps the sign of -0.0, Fraction cannot
        with np.errstate(over="ignore"):
            assert word == _bits_of(x, dtype), (x, e.bits)
        assert fmt.decode(e.sign, e.exponent_field, e.mantissa_field).value == e.value


def test_encode_single_precision_of_a_periodic_fraction() -> None:
    # 1/3 = 0.(01)_2 = 1.(01)_2 * 2^-2: the 23 stored bits 0101...010 are
    # followed by 1010..., more than half a unit, so the last bit rounds up
    e = FLOAT32.encode(Fraction(1, 3))
    assert e.bits == "0 | 01111101 | 01010101010101010101011"
    assert e.hex == "0x3EAAAAAB" == f"0x{_bits_of(1 / 3, np.float32):08X}"
    assert abs(e.value - Fraction(1, 3)) / Fraction(1, 3) <= FLOAT32.unit_roundoff


def test_eight_bit_format_ranges() -> None:
    fmt = BinaryFormat(4, 3)  # bias 7
    assert fmt.bias == 7
    assert fmt.max_finite == 240  # 1.111_2 * 2^7
    assert fmt.min_normal == Fraction(1, 64)
    assert fmt.min_subnormal == Fraction(1, 512)
    assert fmt.epsilon == Fraction(1, 8) and fmt.unit_roundoff == Fraction(1, 16)
    values = fmt.finite_values()
    assert len(values) == 15 * 8 and values == sorted(values) and values[0] == 0
    # u = max{x : rd(1 + x) = 1}
    assert fmt.encode(1 + fmt.unit_roundoff).value == 1
    assert fmt.encode(1 + fmt.unit_roundoff + Fraction(1, 1000)).value > 1


def test_overflow_follows_the_rounding_mode() -> None:
    fmt = BinaryFormat(4, 3)
    big = Fraction(250)
    assert fmt.encode(big).value == math.inf
    assert fmt.encode(big, "zero").value == 240
    assert fmt.encode(big, "down").value == 240
    assert fmt.encode(-big, "up").value == -240
    assert fmt.encode(-big, "down").value == -math.inf
    assert math.isnan(fmt.encode(math.nan).value)
    assert fmt.encode(-math.inf).bits == "1 | 1111 | 000"


def test_relative_error_of_normal_numbers_is_at_most_u() -> None:
    fmt = BinaryFormat(5, 4)
    rng = np.random.default_rng(3)
    for _ in range(300):
        x = Fraction(int(rng.integers(1, 10**6)), int(rng.integers(1, 10**4)))
        if not fmt.min_normal <= x <= fmt.max_finite:
            continue
        assert abs(fmt.encode(x).value - x) / x <= fmt.unit_roundoff
        assert abs(fmt.encode(x, "zero").value - x) / x < fmt.epsilon


def test_binary_format_validation() -> None:
    with pytest.raises(ValueError, match="exponent_bits"):
        BinaryFormat(1, 3)
    with pytest.raises(ValueError, match="mantissa_bits"):
        BinaryFormat(4, 0)
    with pytest.raises(ValueError, match="fit"):
        BinaryFormat(4, 3).decode(0, 16, 0)
    with pytest.raises(ValueError, match="too many"):
        FLOAT32.finite_values()


# --------------------------------------------------------------------------
# Fixed point
# --------------------------------------------------------------------------


def test_fixed_point_is_evenly_spaced_and_symmetric() -> None:
    fmt = FixedPoint(4, 3)
    numbers = fmt.numbers()
    assert len(numbers) == fmt.count == 255
    assert set(np.diff([float(v) for v in numbers])) == {0.125}
    assert numbers[-1] == fmt.largest == Fraction(127, 8) == -numbers[0]


def test_fixed_point_absolute_error_is_constant_relative_is_not() -> None:
    fmt = FixedPoint(4, 3)
    rng = np.random.default_rng(4)
    xs = [Fraction(v).limit_denominator(10**6) for v in rng.uniform(0.01, 15, 300)]
    errors = [abs(fmt.round(x) - x) for x in xs]
    assert max(errors) <= fmt.step / 2
    # near zero the relative error is large (0.01 rounds to 0: 100 %)
    assert fmt.round(Fraction(1, 100)) == 0
    with pytest.raises(OverflowError):
        fmt.round(16)
    with pytest.raises(ValueError):
        FixedPoint(0, 0)


# --------------------------------------------------------------------------
# Regressions from the public-release audit
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fmt", "dtype", "uint"),
    [(FLOAT16, np.float16, np.uint16), (FLOAT32, np.float32, np.uint32)],
)
def test_encode_keeps_the_sign_of_negative_zero(fmt, dtype, uint) -> None:
    hardware = int(np.array(-0.0, dtype=dtype).view(uint))  # 0x8000 for float16
    enc = fmt.encode(-0.0)
    assert enc.sign == 1 and enc.value == 0
    assert int(enc.hex, 16) == hardware
    assert fmt.encode(0.0).sign == 0
    assert fmt.encode(-1e-60).sign == 1  # underflows to -0
    assert BinaryFormat(4, 3).encode(-0.0).bits == "1 | 0000 | 000"


def test_directed_rounding_beyond_the_largest_number_follows_ieee() -> None:
    system = FloatSystem(10, 3, -5, 5)
    largest = system.largest
    assert largest == 99_900_000
    for x in (99_999_999, 100_000_000, 10**20):
        assert system.round(x, "down") == largest
        assert system.round(x, "zero") == largest
        assert system.round(-x, "up") == -largest
        assert system.round(-x, "zero") == -largest
        for mode, sign in (("up", 1), ("down", -1), ("nearest", 1)):
            with pytest.raises(OverflowError):
                system.round(sign * x, mode)
    # the same rule as BinaryFormat.encode
    assert (
        BinaryFormat(4, 3).encode(1000, "down").value == BinaryFormat(4, 3).max_finite
    )


def test_finite_values_limit_counts_non_negative_patterns() -> None:
    assert len(BinaryFormat(5, 11).finite_values()) == 31 * 2**11  # 16 bits + sign
    with pytest.raises(ValueError, match="non-negative bit patterns"):
        BinaryFormat(6, 11).finite_values()


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        # x * 2^3 = -10.29: nearest -10, toward zero -10, up -10, down -11
        (Fraction(-9, 7), {"nearest": -10, "zero": -10, "up": -10, "down": -11}),
        # x * 2^3 = 10.29: nearest 10, toward zero 10, up 11, down 10
        (Fraction(9, 7), {"nearest": 10, "zero": 10, "up": 11, "down": 10}),
        # x * 2^3 = 10.5, a tie: nearest goes to the even 10
        (Fraction(21, 16), {"nearest": 10, "zero": 10, "up": 11, "down": 10}),
    ],
)
def test_fixed_point_rounding_modes_by_hand(x, expected) -> None:
    fmt = FixedPoint(4, 3)
    for mode, k in expected.items():
        assert fmt.round(x, mode) == Fraction(k, 8)
