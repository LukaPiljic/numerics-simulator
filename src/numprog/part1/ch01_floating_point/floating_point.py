"""Chapter 1: floating point (IEEE 754), rounding, cancellation, condition, stability.

Contents:
    IEEE 754 bits       FloatParts, decompose, compose, classify (double and
                        single precision)
    machine epsilon     machine_epsilon, machine_epsilon_of (any float dtype)
    toy float system    round_to_bits, unit_roundoff, toy_number_system
    rounding modes      ROUNDING_MODES: to nearest (half to even), toward zero,
                        up (toward +inf), down (toward -inf)
    stochastic rounding round_stochastic
    other formats       FORMAT_BITS, round_to_format (float16, bfloat16, float32)
    interval arithmetic Interval, interval_sum (lower and upper sums by
                        rounding down and up)
    condition           relative_condition
    stability pairs     quadratic_roots_naive / quadratic_roots_stable
                        one_minus_cos_naive / one_minus_cos_stable
                        exp_series / exp_series_stable (alternating series)
                        sum_naive / sum_pairwise / sum_kahan
                        sum_in_precision (the same sums in t-bit arithmetic,
                        round to nearest or stochastic)
                        cumsum_in_precision (running sums of the naive loop)
    differentiation     forward_difference
"""

import math
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

SIGN_BITS = 1
EXPONENT_BITS = 11
MANTISSA_BITS = 52
EXPONENT_BIAS = 2 ** (EXPONENT_BITS - 1) - 1  # 1023

Precision = Literal["double", "single"]
# (exponent bits, stored mantissa bits) of the IEEE 754 binary formats
_WIDTHS: dict[str, tuple[int, int]] = {
    "double": (EXPONENT_BITS, MANTISSA_BITS),
    "single": (8, 23),
}


def _widths(precision: str) -> tuple[int, int]:
    if precision not in _WIDTHS:
        raise ValueError(f"precision must be 'double' or 'single', got {precision!r}")
    return _WIDTHS[precision]


@dataclass(frozen=True)
class FloatParts:
    """The three bit fields of an IEEE 754 double (or single) precision number.

    Attributes:
        sign: 1 bit, 0 = positive, 1 = negative.
        exponent_bits: 11 bits (single: 8), stored with a bias of 1023
            (single: 127).
        mantissa_bits: 52 bits (single: 23), the fraction without the hidden
            leading 1.
        precision: "double" (default) or "single".
    """

    sign: int
    exponent_bits: int
    mantissa_bits: int
    precision: Precision = "double"

    def __post_init__(self) -> None:
        """Check that every field fits into its bit width."""
        exp_width, mant_width = _widths(self.precision)
        for name, width in [
            ("sign", SIGN_BITS),
            ("exponent_bits", exp_width),
            ("mantissa_bits", mant_width),
        ]:
            value = getattr(self, name)
            if not 0 <= value < (1 << width):
                raise ValueError(f"{name}={value} does not fit into {width} bits")

    @property
    def bias(self) -> int:
        """Exponent bias 2^(w-1) - 1: 1023 for double, 127 for single."""
        return 2 ** (_widths(self.precision)[0] - 1) - 1

    @property
    def unbiased_exponent(self) -> int:
        """The true exponent e in x = (-1)^s * 1.m * 2^e (for normal numbers)."""
        return self.exponent_bits - self.bias

    @property
    def bitstring(self) -> str:
        """All bits as 'sign | exponent | mantissa'."""
        exp_width, mant_width = _widths(self.precision)
        return (
            f"{self.sign:0{SIGN_BITS}b} | "
            f"{self.exponent_bits:0{exp_width}b} | "
            f"{self.mantissa_bits:0{mant_width}b}"
        )

    @property
    def hex(self) -> str:
        """The whole bit pattern as a hex word, e.g. '0x3F800000' for 1.0f."""
        exp_width, mant_width = _widths(self.precision)
        word = (
            (self.sign << (exp_width + mant_width))
            | (self.exponent_bits << mant_width)
            | self.mantissa_bits
        )
        digits = (1 + exp_width + mant_width) // 4
        return f"0x{word:0{digits}X}"


def machine_epsilon() -> float:
    """Return the machine epsilon of IEEE 754 double precision.

    Machine epsilon is the gap between 1.0 and the next larger float. Start at
    1.0 and keep halving as long as adding *half* of the candidate still changes
    1.0. The loop tests ``epsilon / 2`` so that it stops while ``epsilon`` itself
    is still distinguishable from 0 relative to 1.0, i.e. 1.0 + epsilon > 1.0.

    Returns:
        2**-52 (about 2.22e-16) for float64.

    Cost: O(t) iterations, where t = 52 is the number of fraction bits.
    """
    epsilon = 1.0
    while 1.0 + (epsilon / 2) > 1.0:
        epsilon /= 2
    return epsilon


def machine_epsilon_of(dtype: type) -> np.floating:
    """Machine epsilon of any NumPy float type by the same halving loop.

    Every intermediate value is a scalar of `dtype`, so each comparison
    1 + eps/2 > 1 is rounded in that format: float16 gives 2^-10, float32
    2^-23, float64 2^-52.

    Args:
        dtype: a NumPy float type such as np.float32, or anything np.dtype
            accepts for one (np.dtype("float16"), "float64").

    Returns:
        eps as a scalar of `dtype`.

    Raises:
        ValueError: if dtype is not a floating point type.

    Cost: O(t) iterations for t fraction bits.
    """
    if not np.issubdtype(dtype, np.floating):
        raise ValueError(f"need a floating point dtype, got {dtype!r}")
    dtype = np.dtype(dtype).type  # the scalar type, also for dtypes and strings
    one, two = dtype(1), dtype(2)
    epsilon = dtype(1)
    while one + epsilon / two > one:
        epsilon = epsilon / two
    return epsilon


def _to_bytes(x: float, precision: str) -> bytes:
    """x as big-endian IEEE bytes; single precision rounds to nearest even."""
    if precision == "double":
        return struct.pack(">d", x)
    with np.errstate(over="ignore"):  # too large for single: inf, as in IEEE
        return np.array(x, dtype=">f4").tobytes()


def decompose(x: float, precision: Precision = "double") -> FloatParts:
    """Split a float into its IEEE 754 bit fields.

    The 64 bits of a double are laid out as::

        bit 63      bits 62..52        bits 51..0
        sign (1)    exponent (11)      mantissa (52)

    and the 32 bits of a single as 1 | 8 | 23 bits (bias 127).

    Steps: pack the float into 8 (or 4) bytes (big-endian, so the sign bit
    comes first), read those bytes as one unsigned integer, then cut out the
    three fields with shifts and masks. For single precision x is first
    rounded to the nearest float32 (overflow gives inf).

    Works for every value, including 0.0, -0.0, subnormals, inf and NaN.

    Raises:
        ValueError: for an unknown precision.

    Cost: O(1).
    """
    exp_width, mant_width = _widths(precision)
    bits = int.from_bytes(_to_bytes(x, precision), "big")

    sign = bits >> (exp_width + mant_width)
    exponent_bits = (bits >> mant_width) & ((1 << exp_width) - 1)
    mantissa_bits = bits & ((1 << mant_width) - 1)

    return FloatParts(sign, exponent_bits, mantissa_bits, precision)


def compose(parts: FloatParts) -> float:
    """Inverse of decompose: build the float from its bit fields.

    Shift every field back to its position, combine them with bitwise OR into
    one integer, and reinterpret those 8 (or 4) bytes as a double (single).

    Cost: O(1).
    """
    exp_width, mant_width = _widths(parts.precision)
    bits = (
        (parts.sign << (exp_width + mant_width))
        | (parts.exponent_bits << mant_width)
        | parts.mantissa_bits
    )
    if parts.precision == "double":
        return struct.unpack(">d", bits.to_bytes(8, "big"))[0]
    return struct.unpack(">f", bits.to_bytes(4, "big"))[0]


# --------------------------------------------------------------------------
# IEEE 754 special values
# --------------------------------------------------------------------------

FloatClass = Literal["zero", "subnormal", "normal", "inf", "nan"]


def classify(parts: FloatParts) -> FloatClass:
    """Classify a double by its bit fields.

    Rules:
        exponent all zeros, mantissa == 0  -> "zero"
        exponent all zeros, mantissa != 0  -> "subnormal"
        exponent all ones,  mantissa == 0  -> "inf"
        exponent all ones,  mantissa != 0  -> "nan"
        anything else                      -> "normal"

    The sign does not matter (-0.0 is "zero", -inf is "inf"). Works for
    double and single precision.

    Cost: O(1).
    """

    exponent_all_ones = (1 << _widths(parts.precision)[0]) - 1  # 0x7FF for double

    match parts.exponent_bits, parts.mantissa_bits:
        case 0, 0:
            return "zero"
        case 0, _:
            return "subnormal"
        case e, 0 if e == exponent_all_ones:
            return "inf"
        case e, _ if e == exponent_all_ones:
            return "nan"
        case _:
            return "normal"


# --------------------------------------------------------------------------
# Toy floating-point system
# --------------------------------------------------------------------------


RoundingMode = Literal["nearest", "zero", "up", "down"]

_DOUBLE_BITS = MANTISSA_BITS + 1  # 53: t of a double, hidden bit included

# The four IEEE 754 rounding modes as data: each one rounds the scaled
# mantissa m * 2^t to an integer, and only that integer rounding differs.
ROUNDING_MODES: dict[str, Callable[[NDArray[np.float64]], NDArray[np.float64]]] = {
    "nearest": np.round,  # half to even, the IEEE default
    "zero": np.trunc,  # chop the extra bits
    "up": np.ceil,  # toward +inf
    "down": np.floor,  # toward -inf
}


def _check_mode(mode: str) -> None:
    if mode not in ROUNDING_MODES:
        raise ValueError(f"mode must be one of {list(ROUNDING_MODES)}, got {mode!r}")


def round_to_bits(
    x: ArrayLike, t: int, mode: RoundingMode = "nearest"
) -> NDArray[np.float64]:
    """Round x to a number with t mantissa bits, in one of four rounding modes.

    Convention: t counts ALL mantissa bits including the leading 1, so IEEE
    double has t = 53, and every t >= 53 returns the doubles unchanged. The
    exponent range of the t-bit format is ignored (no overflow or underflow
    at its limits); the result is still a double, so only a value that
    rounds beyond the largest double becomes +-inf.

    Idea: write x = m * 2^e with 0.5 <= |m| < 1 (np.frexp). Then m * 2^t lies
    in [2^(t-1), 2^t), so rounding it to an integer keeps exactly t bits.
    Rebuild with np.ldexp. Zero stays zero because np.frexp(0) = (0, 0).

    The mode picks the integer, and with it one of the two neighbours of x:
        "nearest"  np.round, half to even: the closer neighbour (IEEE default)
        "zero"     np.trunc: the neighbour of smaller magnitude (chopping)
        "up"       np.ceil: the larger neighbour (toward +inf)
        "down"     np.floor: the smaller neighbour (toward -inf)
    The mantissa m carries the sign of x, so floor and ceil move toward -inf
    and +inf for negative x too. The directed modes "up" and "down" bound
    the exact value from both sides: down(x) <= x <= up(x), and the two
    differ by one unit in the last place unless x already has t bits.
    Rounding up may carry into the next binade (m * 2^t = 2^t), which ldexp
    handles. Since the format's own range is ignored, "down" of a huge
    number stays huge; IEEE hardware would return the format's largest
    finite number instead. The carry can leave the double range: the
    largest double rounded to nearest with t < 53 bits is 2^1024 = inf.

    Args:
        x: scalar or array.
        t: number of mantissa bits, t >= 1 (t >= 53 changes nothing).
        mode: "nearest" (default), "zero", "up" or "down".

    Returns:
        Array of the same shape as x (0-d array for scalar input).

    Raises:
        ValueError: if t < 1 or the mode is unknown.

    Cost: O(n) for n elements.
    """
    if t < 1:
        raise ValueError(f"t must be >= 1, got {t}")
    _check_mode(mode)
    t = min(t, _DOUBLE_BITS)  # a double has no more bits to round away
    x = np.asarray(x, dtype=np.float64)
    mantissa, exponent = np.frexp(x)
    integer_mantissa = ROUNDING_MODES[mode](np.ldexp(mantissa, t))  # m * 2^t
    with np.errstate(over="ignore"):  # beyond the double range: inf
        return np.ldexp(integer_mantissa, exponent - t)


def round_stochastic(
    x: ArrayLike, t: int, rng: np.random.Generator | int | None = None
) -> NDArray[np.float64]:
    """Round x to t mantissa bits, up or down at random (stochastic rounding).

    x lies between two neighbours with t bits, lower and upper. Round up with
    probability p = (x - lower) / (upper - lower), the distance to the lower
    neighbour in units of the spacing, else round down. Then the expected
    value is exactly x: E = lower + p * (upper - lower) = x. Round to nearest
    has a bias whenever the same small number is added again and again;
    stochastic rounding replaces it by zero-mean noise. Numbers that already
    have t bits stay unchanged (p = 0).

    Same convention as round_to_bits: t counts all mantissa bits including
    the leading 1 (t >= 53 changes nothing), the format's exponent limits
    are ignored, and only results beyond the double range become +-inf.

    Args:
        x: scalar or array.
        t: number of mantissa bits, t >= 1.
        rng: source of the uniform random numbers; a fresh unseeded generator
            if None. Keep it independent of the data: a generator with the
            same seed as random summands correlates the coin flips with the
            summands, and a sum can stall again.

    Returns:
        Array of the same shape as x.

    Raises:
        ValueError: if t < 1.

    Cost: O(n) for n elements, plus n uniform random numbers.
    """
    if t < 1:
        raise ValueError(f"t must be >= 1, got {t}")
    t = min(t, _DOUBLE_BITS)
    rng = np.random.default_rng(rng)  # None, a seed or a Generator
    x = np.asarray(x, dtype=np.float64)
    mantissa, exponent = np.frexp(x)
    scaled = np.ldexp(mantissa, t)  # in [2^(t-1), 2^t), lower neighbour = floor
    lower = np.floor(scaled)
    with np.errstate(invalid="ignore"):  # inf - inf for x = +-inf; stays inf
        round_up = rng.random(x.shape) < scaled - lower
    # np.where, not lower + round_up: -0 + 0 would turn -0 into +0
    with np.errstate(over="ignore"):  # beyond the double range: inf
        return np.ldexp(np.where(round_up, lower + 1, lower), exponent - t)


def unit_roundoff(t: int) -> float:
    """Maximal relative rounding error u = 2^-t of round_to_bits(., t).

    The rounded mantissa m * 2^t is off by at most 1/2, and m * 2^t >= 2^(t-1),
    so the relative error is at most (1/2) / 2^(t-1) = 2^-t.
    For t = 53 this is eps / 2 = 2^-53.

    Raises:
        ValueError: if t < 1.
    """
    if t < 1:
        raise ValueError(f"t must be >= 1, got {t}")
    return 2.0**-t


def toy_number_system(t: int, e_min: int, e_max: int) -> NDArray[np.float64]:
    """All positive normalized numbers of a binary toy system.

    For every exponent e in [e_min, e_max] and every integer mantissa k with
    2^(t-1) <= k < 2^t, the number is k / 2^t * 2^e. Same convention as
    round_to_bits: the mantissa k / 2^t lies in [0.5, 1).

    Args:
        t: number of mantissa bits, t >= 1.
        e_min, e_max: exponent range, e_min <= e_max.

    Returns:
        Sorted 1-D array with 2^(t-1) * (e_max - e_min + 1) elements, covering
        [2^(e_min - 1), 2^e_max).

    Raises:
        ValueError: if t < 1 or e_min > e_max.

    Cost: O(2^t * (e_max - e_min + 1)).
    """
    if t < 1:
        raise ValueError(f"t must be >= 1, got {t}")
    if e_min > e_max:
        raise ValueError(f"e_min = {e_min} must be <= e_max = {e_max}")
    mantissas = np.arange(2 ** (t - 1), 2**t) / 2.0**t
    exponents = np.arange(e_min, e_max + 1)
    # outer product: one row per exponent, rows are already in increasing order
    return np.ldexp(mantissas[np.newaxis, :], exponents[:, np.newaxis]).ravel()


# --------------------------------------------------------------------------
# Other formats: float16, bfloat16, float32
# --------------------------------------------------------------------------

# mantissa bits t including the hidden bit (round_to_bits convention)
FORMAT_BITS: dict[str, int] = {"float16": 11, "bfloat16": 8, "float32": 24}


def round_to_format(
    x: ArrayLike, fmt: str, mode: RoundingMode = "nearest"
) -> NDArray[np.float64]:
    """Round x to the precision of float16, bfloat16 or float32.

    The formats differ in the number of mantissa bits t (with the hidden
    bit): float16 11, bfloat16 8, float32 24. bfloat16 is float32 with the
    lower 16 bits cut off: the exponent range of float32 (no overflow at
    65504 like float16), but only 8 bits, about 2 to 3 decimal digits. Deep
    learning uses it because gradients need range more than digits.

    Only the precision is simulated (round_to_bits), not the exponent range:
    results agree bit for bit with a real conversion as long as x is a
    normal number of the format (no overflow, no subnormals).

    mode selects the rounding as in round_to_bits: "nearest" (half to even,
    what a NumPy cast does), "zero", "up" or "down".

    Raises:
        ValueError: for an unknown format or mode.

    Cost: O(n).
    """
    _check_format(fmt)
    return round_to_bits(x, FORMAT_BITS[fmt], mode)


def _check_format(fmt: str) -> None:
    if fmt not in FORMAT_BITS:
        raise ValueError(f"unknown format {fmt!r}, use one of {list(FORMAT_BITS)}")


def _ldexp(m: float, e: int) -> float:
    """math.ldexp(m, e), but +-inf beyond the double range (as np.ldexp)."""
    try:
        return math.ldexp(m, e)
    except OverflowError:
        return math.copysign(math.inf, m)


def _round_scalar_directed(x: float, t: int, up: bool) -> float:
    """round_to_bits(x, t, "up" or "down") for one Python float."""
    if x == 0 or not math.isfinite(x):
        return x
    t = min(t, _DOUBLE_BITS)
    mantissa, exponent = math.frexp(x)
    scaled = math.ldexp(mantissa, t)
    return _ldexp(math.ceil(scaled) if up else math.floor(scaled), exponent - t)


def _add_directed(a: float, b: float, t: int, up: bool) -> float:
    """a + b rounded up or down to t < 53 bits, from the exact sum.

    The double sum s = fl(a + b) may itself be rounded (to nearest), and
    rounding it again could step past the exact value. TwoSum gives the
    exact error e = (a + b) - s. If s is not on the t-bit grid, e is too
    small to cross a grid point, so rounding s is right. If s is on the
    grid, the exact sum lies just above (e > 0) or below (e < 0) it, and
    rounding down (up) has to go to the neighbouring grid point.
    """
    s = a + b
    bb = s - a  # TwoSum (Knuth): e is exact in binary floating point
    e = (a - (s - bb)) + (b - bb)
    r = _round_scalar_directed(s, t, up)
    if r == s and ((e < 0 and not up) or (e > 0 and up)):
        r = _round_scalar_directed(
            math.nextafter(s, math.inf if up else -math.inf), t, up
        )
    return r


@dataclass(frozen=True)
class Interval:
    """A closed interval [lower, upper] that contains an exact value.

    Attributes:
        lower: lower bound, computed with rounding down.
        upper: upper bound, computed with rounding up.
    """

    lower: float
    upper: float

    @property
    def width(self) -> float:
        """upper - lower: how much the rounding errors can add up to."""
        return self.upper - self.lower

    @property
    def midpoint(self) -> float:
        """(lower + upper) / 2."""
        return 0.5 * (self.lower + self.upper)

    def __contains__(self, value: float) -> bool:
        """True if lower <= value <= upper."""
        return self.lower <= value <= self.upper


def interval_sum(xs: Sequence[float] | NDArray[np.float64], fmt: str) -> Interval:
    """Enclose the exact sum of xs by two sums in a low-precision format.

    A tiny piece of interval arithmetic. The lower sum rounds every input
    and every partial sum down (toward -inf), the upper sum rounds them all
    up. Each rounding down can only make a number smaller and each addition
    is monotone, so by induction lower <= sum(xs) <= upper for the exact
    sum of the given doubles, whatever the rounding errors are. The width
    upper - lower is a guaranteed error bound that the computer works out
    itself; the round-to-nearest sum lies inside the interval. Each addition
    is rounded from its exact value (TwoSum), so the bounds hold even when
    the double sum of two format numbers is inexact. The width
    grows with the number of terms, at most about 2 * n * 2^(1-t) * sum|x|
    for t mantissa bits.

    Like round_to_format, only the precision of the format is simulated,
    not its exponent range.

    Args:
        xs: the summands (doubles, not yet rounded to the format).
        fmt: "float16", "bfloat16" or "float32".

    Returns:
        Interval(lower, upper).

    Raises:
        ValueError: for an unknown format or a non-finite summand.

    Cost: O(n) scalar additions, two per term.
    """
    _check_format(fmt)
    t = FORMAT_BITS[fmt]
    values = [float(v) for v in xs]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("xs must be finite")
    lower = upper = 0.0
    for v in values:
        lower = _add_directed(lower, _round_scalar_directed(v, t, up=False), t, False)
        upper = _add_directed(upper, _round_scalar_directed(v, t, up=True), t, True)
    return Interval(lower, upper)


# --------------------------------------------------------------------------
# Condition
# --------------------------------------------------------------------------


def relative_condition(
    f: Callable[[float], float], x: float, h: float | None = None
) -> float:
    """Estimate the relative condition number kappa(x) = |x * f'(x) / f(x)|.

    f'(x) is approximated by the central difference (f(x+h) - f(x-h)) / (2h).
    Default step h = eps^(1/3) * |x| (eps^(1/3) at x = 0). It keeps x +- h
    on the same side of 0 as x, and it balances the O(h^2) truncation error
    against the eps/h rounding error when f changes on the scale |x| (powers
    of x, sqrt, log). The rounding of f(x +- h) then costs an absolute error
    of about eps |x| / h = eps^(2/3), roughly 4e-11, in kappa, so a smaller
    kappa is not resolved: for exp at x = 1e-12 (kappa = 1e-12) both values
    round to the same number and the estimate is 0. If f changes on a scale
    L much larger than |x| (exp, 1 + x near 0), pass h = eps^(1/3) * L.

    Args:
        f: scalar function.
        x: evaluation point.
        h: step size; if None, the default above is used.

    Raises:
        ValueError: if f(x) == 0 (relative condition undefined).
    """
    fx = f(x)
    if fx == 0:
        raise ValueError(f"f({x}) = 0, relative condition is undefined")
    if h is None:
        h = machine_epsilon() ** (1 / 3) * (abs(x) if x != 0 else 1.0)
    derivative = (f(x + h) - f(x - h)) / (2 * h)
    return float(abs(x * derivative / fx))


# --------------------------------------------------------------------------
# Stability: unstable vs. stable variants of the same computation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Scaled:
    """The pieces of a quadratic, written as (mantissa, exponent) pairs.

    b = b_s 2^k and sqrt(D) = root_s 2^k with |b_s|, root_s <= 3, and
    a = m_a 2^e_a, c = m_c 2^e_c with 1/2 <= |m| < 1 (math.frexp).
    """

    b_s: float
    root_s: float
    k: int
    m_a: float
    e_a: int
    m_c: float
    e_c: int


def _scaled_discriminant(a: float, b: float, c: float) -> _Scaled:
    """sqrt(b^2 - 4ac) without overflow or underflow, plus the input checks.

    b^2 and 4ac can over- or underflow even when the roots are ordinary
    numbers (a = 1e-200, b = 1e10, c = 1e200). Split every coefficient
    into mantissa and exponent, m 2^e (math.frexp). Then b^2 = m_b^2 2^(2 e_b)
    and 4ac = 4 m_a m_c 2^(e_a + e_c); divide both by 2^(2k), with 2k the
    larger exponent rounded up to even. The larger term lies in [1/8, 4],
    and a smaller term that underflows is below eps times the larger one.
    Scaling by 2^k only moves exponents (Chapter 1), so without underflow
    every rounding is the same as in the unscaled formula.
    """
    if a == 0:
        raise ValueError("a must not be 0 (not a quadratic equation)")
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        raise ValueError(f"coefficients must be finite, got {a}, {b}, {c}")
    m_a, e_a = math.frexp(a)
    m_b, e_b = math.frexp(b)
    m_c, e_c = math.frexp(c)
    exponents = [2 * e_b] if b != 0 else []
    if c != 0:
        exponents.append(e_a + e_c)
    k = (max(exponents) + 1) // 2 if exponents else 0  # 2k >= every exponent
    b_s = math.ldexp(m_b, e_b - k)
    four_ac_s = 4 * math.ldexp(m_a * m_c, e_a + e_c - 2 * k)
    discriminant = b_s * b_s - four_ac_s
    if discriminant < 0:
        raise ValueError("no real roots, the discriminant b^2 - 4ac is negative")
    return _Scaled(b_s, math.sqrt(discriminant), k, m_a, e_a, m_c, e_c)


def quadratic_roots_naive(a: float, b: float, c: float) -> tuple[float, float]:
    """Roots of a x^2 + b x + c = 0 via (-b +- sqrt(D)) / (2a).

    Unstable: if b^2 >> |4ac|, then sqrt(D) is almost |b| and one of the two
    numerators -b +- sqrt(D) cancels catastrophically.

    D is formed from scaled coefficients (_scaled_discriminant), so huge or
    tiny coefficients do not overflow; the cancellation is untouched, since
    scaling by powers of two changes no rounding.

    Returns:
        (x1, x2) with x1 <= x2; a root beyond the double range is +-inf.

    Raises:
        ValueError: if a == 0, a coefficient is not finite, or
            D = b^2 - 4ac < 0.

    Cost: O(1), about 10 flops and one square root.
    """
    p = _scaled_discriminant(a, b, c)
    # x = (-b -+ sqrt(D)) / (2a) = (-b_s -+ root_s) / (2 m_a) * 2^(k - e_a)
    x1 = _ldexp((-p.b_s - p.root_s) / (2 * p.m_a), p.k - p.e_a)
    x2 = _ldexp((-p.b_s + p.root_s) / (2 * p.m_a), p.k - p.e_a)
    return (min(x1, x2), max(x1, x2))


def quadratic_roots_stable(a: float, b: float, c: float) -> tuple[float, float]:
    """Roots of a x^2 + b x + c = 0 without cancellation in -b +- sqrt(D).

    q = -(b + sign(b) * sqrt(D)) / 2 adds two numbers of the same sign, so
    nothing cancels there (the discriminant D itself can still cancel for
    nearly equal roots). Then x1 = q / a and, by Vieta (x1 * x2 = c / a),
    x2 = c / q. math.copysign is used so that b = 0 works.

    b, sqrt(D) and q are carried as mantissa times 2^k
    (_scaled_discriminant), and the quotients q / a and c / q are formed
    from mantissas before the exponents are put back. So coefficients that
    span the whole double range, such as (1e-200, 1e10, 1e200), give both
    roots to full accuracy, and nothing turns a != 0 into 0.

    Returns:
        (x1, x2) with x1 <= x2; a root beyond the double range is +-inf.

    Raises:
        ValueError: if a == 0, a coefficient is not finite, or D < 0.

    Cost: O(1), about 10 flops and one square root.
    """
    p = _scaled_discriminant(a, b, c)
    q_s = -(p.b_s + math.copysign(p.root_s, p.b_s)) / 2  # q = q_s 2^k
    if q_s == 0:  # only if b = 0 and D = 0, i.e. c = 0: double root at 0
        return (0.0, 0.0)
    x1 = _ldexp(q_s / p.m_a, p.k - p.e_a)  # q / a
    x2 = _ldexp(p.m_c / q_s, p.e_c - p.k)  # c / q
    return (min(x1, x2), max(x1, x2))


def one_minus_cos_naive(x: ArrayLike) -> NDArray[np.float64]:
    """(1 - cos x) / x^2, computed directly.

    For small |x|, cos x is so close to 1 that 1 - cos x cancels: for
    |x| < about 1e-8 the result is exactly 0 instead of about 1/2.
    Undefined (nan) at x = 0.
    """
    x = np.asarray(x, dtype=np.float64)
    return (1.0 - np.cos(x)) / x**2


def one_minus_cos_stable(x: ArrayLike) -> NDArray[np.float64]:
    """(1 - cos x) / x^2 via the identity 1 - cos x = 2 sin^2(x/2).

    No subtraction of nearly equal numbers. Written as (1/2) (sin(h) / h)^2
    with h = x/2: halving is exact, so the error is that of np.sin(h) (a
    relative error near one unit in the last place, also near the zeros of
    sin where 1 - cos x is tiny) plus one division, one square and an exact
    halving. Measured against a 60-digit reference it stays at about 2 eps
    wherever the result is a normal number, which needs |x| < about 1e154:
    (1 - cos x) / x^2 <= 2 / x^2 underflows beyond. No x^2 is formed, so
    tiny x cannot underflow to 0/0; for |h| < 1e-8, sin(h)/h rounds to 1 and
    is set to 1 directly (h = x/2 itself is 0 for x = 5e-324). Undefined
    (nan) at x = 0.

    (np.sinc(x / (2 pi)) would give the same ratio, but it rounds x / (2 pi)
    and multiplies by pi again: an absolute error of eps |x| in the
    argument, which near a zero of sin(x/2) costs up to 1e6 eps.)

    Cost: O(n), one sine per element.
    """
    x = np.asarray(x, dtype=np.float64)
    h = x / 2
    with np.errstate(invalid="ignore", divide="ignore"):  # h = 0 is masked
        ratio = np.where(np.abs(h) < 1e-8, 1.0, np.sin(h) / h)
    return np.where(x == 0, np.nan, 0.5 * ratio**2)


def exp_series(x: float, max_terms: int = 2000) -> float:
    """e^x by adding Taylor terms x^k / k! until the sum stops changing.

    For x < 0 the terms alternate in sign and the largest one is about
    e^|x| / sqrt(2 pi |x|), far larger than the result e^-|x|: each term
    carries a rounding error of about eps times its size, and the sum
    cancels down to the small result, so the relative error grows like
    eps * e^(2|x|). For x >= 0 all terms are positive and the sum is
    accurate: each term x^k / k! picks up one rounding per factor x / k, so
    the relative error grows only slowly with x (measured on 10,000 points
    per range against a 40-digit reference: below 10 eps for x <= 30, below
    40 eps up to x = 700).

    Raises:
        ValueError: if x is not finite or the sum has not settled after
            max_terms terms.

    Cost: O(|x| + log(1/eps)) terms, three flops each (x / k, the product,
    the sum).
    """
    if not math.isfinite(x):
        raise ValueError(f"x must be finite, got {x}")
    total, term = 1.0, 1.0
    for k in range(1, max_terms + 1):
        term *= x / k
        new = total + term
        if new == total:
            return total
        total = new
    raise ValueError(f"the series has not settled after {max_terms} terms")


def exp_series_stable(x: float, max_terms: int = 2000) -> float:
    """e^x as exp_series, but e^-|x| = 1 / e^|x| for negative x.

    The sum for |x| has only positive terms, and dividing 1 by it costs one
    more rounding, so the relative error is about that of exp_series(|x|):
    below 10 eps for |x| <= 30, growing slowly to below 40 eps at |x| = 700.
    Far from the eps e^(2|x|) of the alternating sum.

    Raises:
        ValueError: as exp_series.

    Cost: as exp_series.
    """
    if x < 0:
        return 1.0 / exp_series(-x, max_terms)
    return exp_series(x, max_terms)


def sum_naive(xs: Sequence[float] | NDArray[np.float64]) -> float:
    """Left-to-right summation with a plain Python loop.

    Do NOT use np.sum: NumPy already sums pairwise internally.
    Error bound grows like O(n * eps).

    Cost: O(n).
    """
    total = 0.0
    for value in xs:
        total += float(value)
    return total


def sum_pairwise(xs: Sequence[float] | NDArray[np.float64], block: int = 8) -> float:
    """Recursive pairwise summation.

    Split in half, sum both halves recursively, add the results. At or below
    ``block`` elements, use a plain loop. Every element takes part in only
    about log2(n) additions, so the error bound grows like O(log n * eps).

    Works on index ranges instead of slices, so no sub-lists are copied.

    Raises:
        ValueError: if block < 1.

    Cost: O(n).
    """
    if block < 1:
        raise ValueError(f"block must be >= 1, got {block}")

    def _sum(lo: int, hi: int) -> float:
        if hi - lo <= block:
            total = 0.0
            for k in range(lo, hi):
                total += float(xs[k])
            return total
        mid = (lo + hi) // 2
        return _sum(lo, mid) + _sum(mid, hi)

    return _sum(0, len(xs))


def sum_kahan(xs: Sequence[float] | NDArray[np.float64]) -> float:
    """Compensated (Kahan) summation.

    Keeps a running compensation c for the low-order bits lost in each
    addition: (t - total) is the part of y that actually arrived in t, so
    (t - total) - y is minus the part that was rounded away. It is
    subtracted from the next summand. Error bound is about 2u * sum|x_i| to
    first order (u = eps / 2), independent of n.

    Cost: O(n), about 4 flops per element.
    """
    total = 0.0
    compensation = 0.0
    for value in xs:
        y = float(value) - compensation
        t = total + y
        compensation = (t - total) - y
        total = t
    return total


def _round_scalar(x: float, t: int) -> float:
    """round_to_bits for one Python float, without NumPy overhead."""
    if x == 0 or not math.isfinite(x):
        return x
    t = min(t, _DOUBLE_BITS)
    mantissa, exponent = math.frexp(x)
    return _ldexp(round(math.ldexp(mantissa, t)), exponent - t)  # half even


def _add_nearest(a: float, b: float, t: int) -> float:
    """a + b rounded to nearest t-bit number, from the exact sum.

    For t < 53 the double sum s = fl(a + b) is already rounded once, and
    rounding s again can go the wrong way (double rounding): if s lands
    exactly on a tie of the t-bit grid although the exact sum lies just
    beside it. TwoSum gives the exact error e = (a + b) - s, and in that
    case its sign decides. Otherwise rounding s is right.
    """
    s = a + b
    if t >= 53 or not math.isfinite(s):
        return _round_scalar(s, t)
    bb = s - a  # TwoSum (Knuth): e is exact in binary floating point
    e = (a - (s - bb)) + (b - bb)
    if e != 0 and s != 0:
        scaled = math.ldexp(math.frexp(s)[0], t)
        if scaled - math.floor(scaled) == 0.5:  # s is a tie of the t-bit grid
            return _round_scalar_directed(s, t, up=e > 0)
    return _round_scalar(s, t)


def _round_scalar_stochastic(x: float, t: int, u: float) -> float:
    """round_stochastic for one Python float, with the uniform number u given."""
    if x == 0 or not math.isfinite(x):
        return x
    t = min(t, _DOUBLE_BITS)
    mantissa, exponent = math.frexp(x)
    scaled = math.ldexp(mantissa, t)
    lower = math.floor(scaled)
    return _ldexp(lower + (u < scaled - lower), exponent - t)


Rounding = Literal["nearest", "stochastic"]


def _rounder(
    t: int, rounding: str, rng: np.random.Generator | None, n_ops: int
) -> Callable[[float, float], float]:
    """add(a, b): the t-bit sum of a and b, rounded as requested."""
    if t < 1:
        raise ValueError(f"t must be >= 1, got {t}")
    if rounding == "nearest":
        return lambda a, b: _add_nearest(a, b, t)
    if rounding == "stochastic":
        rng = np.random.default_rng(rng)  # None, a seed or a Generator
        # one uniform number per operation, drawn in one batch
        uniforms = iter(rng.random(n_ops).tolist())
        return lambda a, b: _round_scalar_stochastic(a + b, t, next(uniforms))
    raise ValueError(f"rounding must be 'nearest' or 'stochastic', got {rounding!r}")


def sum_in_precision(
    xs: Sequence[float] | NDArray[np.float64],
    t: int,
    method: Literal["naive", "pairwise", "kahan"],
    rounding: Rounding = "nearest",
    rng: np.random.Generator | int | None = None,
) -> float:
    """Sum xs in simulated t-bit arithmetic (exponent range unlimited).

    The inputs are rounded to t bits first (to nearest: they are numbers
    stored in the format), and the result of every single addition and
    subtraction is rounded to t bits again, as on hardware with a t-bit
    format (t = 8: bfloat16, t = 11: float16, t = 24: float32). t = 53 with
    rounding to nearest reproduces sum_naive, sum_pairwise (block 8) and
    sum_kahan.

    With few bits, naive summation stagnates: once the running sum is
    about 2^t times larger than the summands (a summand below half the gap
    of the sum, 2^-t times the sum), each addition rounds back to the
    old sum. Pairwise summation adds numbers of similar size; Kahan
    summation carries the lost low bits along. Stochastic rounding of every
    operation (round_stochastic) removes the stall in a different way: each
    addition is exact on average, so the expected sum is right, but a single
    run is off by random noise.

    Args:
        xs: the summands.
        t: number of mantissa bits, t >= 1.
        method: "naive", "pairwise" or "kahan".
        rounding: "nearest" (half to even, as IEEE) or "stochastic".
        rng: random numbers for stochastic rounding; ignored for "nearest".

    Raises:
        ValueError: if t < 1, or the method or rounding is unknown.

    Cost: O(n) scalar operations.
    """
    add = _rounder(t, rounding, rng, 4 * len(xs))  # Kahan: 4 operations per term
    xs = [_round_scalar(float(v), t) for v in xs]

    if method == "naive":
        total = 0.0
        for v in xs:
            total = add(total, v)
        return total
    if method == "kahan":
        total = compensation = 0.0
        for v in xs:
            y = add(v, -compensation)
            s = add(total, y)
            compensation = add(add(s, -total), -y)
            total = s
        return total
    if method == "pairwise":

        def _sum(lo: int, hi: int) -> float:
            if hi - lo <= 8:
                total = 0.0
                for k in range(lo, hi):
                    total = add(total, xs[k])
                return total
            mid = (lo + hi) // 2
            return add(_sum(lo, mid), _sum(mid, hi))

        return _sum(0, len(xs))
    raise ValueError(f"method must be 'naive', 'pairwise' or 'kahan', got {method!r}")


def cumsum_in_precision(
    xs: Sequence[float] | NDArray[np.float64],
    t: int,
    rounding: Rounding = "nearest",
    rng: np.random.Generator | int | None = None,
) -> NDArray[np.float64]:
    """All running sums of the naive loop in simulated t-bit arithmetic.

    Element k is the value of total after the k-th step of
    total = fl(total + x_k), so the last element equals
    sum_in_precision(xs, t, "naive", rounding, rng) for the same random
    numbers. Use it to watch a sum (or a weight w = w + update) stall under
    rounding to nearest and keep moving under stochastic rounding.

    Raises:
        ValueError: if t < 1 or the rounding is unknown.

    Cost: O(n) scalar operations, O(n) memory.
    """
    add = _rounder(t, rounding, rng, len(xs))
    out = np.empty(len(xs))
    total = 0.0
    for k, v in enumerate(xs):
        total = add(total, _round_scalar(float(v), t))
        out[k] = total
    return out


# --------------------------------------------------------------------------
# Numerical differentiation (truncation vs. rounding error)
# --------------------------------------------------------------------------


def forward_difference(
    f: Callable[[ArrayLike], ArrayLike], x: float, h: ArrayLike
) -> NDArray[np.float64]:
    """Forward difference quotient (f(x + h) - f(x)) / h.

    h may be an array, so the error can be plotted over many step sizes.
    Total error ~ C1 * h (truncation) + C2 * eps / h (rounding), optimal
    h ~ sqrt(eps).
    """
    h = np.asarray(h, dtype=np.float64)
    return (np.asarray(f(x + h)) - np.asarray(f(x))) / h
