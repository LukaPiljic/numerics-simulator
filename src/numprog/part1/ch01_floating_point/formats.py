"""Chapter 1: number formats on paper: digits, fixed point, floating point systems.

The routines in floating_point work on Python floats, which are binary
numbers already. To round 1/3 or 7/10 to a format, or to work in base 10, a
float is the wrong starting point: it has been rounded once before the
format sees it. This module computes with Fractions instead, so every
result is exact, the way an exercise on paper rounds: write the number in
the base of the format, keep the digits that fit, round the rest.

Three kinds of formats share the same rounding rules:

* a floating point system F(B, t, alpha, beta): x = M * B^E with an integer
  mantissa B^(t-1) <= |M| < B^t and alpha <= E <= beta (any base B >= 2);
* a small binary format with IEEE 754 rules: sign bit, biased exponent,
  hidden leading 1, subnormal numbers, infinity and NaN (float16 has 5
  exponent and 10 mantissa bits, float32 8 and 23, the 8-bit formats of
  machine learning 4 and 3 or 5 and 2);
* fixed point: a sign bit, k integer bits and f fraction bits, so every
  number is a multiple of 2^-f.

Contents:
    digits            to_digits (integers in any base), Expansion,
                      expansion (digits of a fraction, with the period)
    rounding          round_integer (a fraction to an integer in one of
                      the four modes of floating_point.ROUNDING_MODES)
    float systems     FloatSystem: resolution, smallest, largest, count,
                      numbers, round
    binary formats    BinaryFormat (IEEE 754 rules), Encoding; encode,
                      decode, finite_values; FLOAT16, FLOAT32
    fixed point       FixedPoint: largest, step, count, numbers, round

Conventions:
    Inputs are ints, Fractions or floats (a float is converted exactly);
    results are Fractions, except +-inf and nan of BinaryFormat, which are
    floats. "nearest" breaks ties to an even last digit, as IEEE 754 does.
    FloatSystem follows the integer-mantissa form M * B^E; its base-2
    numbers are the same as floating_point.toy_number_system(t, E + t ...)
    with the mantissa in [1/2, 1).
"""

import math
from dataclasses import dataclass
from fractions import Fraction

from numprog.part1.ch01_floating_point.floating_point import (
    ROUNDING_MODES,
    RoundingMode,
)

Number = int | float | Fraction
_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _exact(x: Number, name: str = "x") -> Fraction:
    """x as an exact Fraction; a float keeps its exact binary value."""
    if isinstance(x, float) and not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {x}")
    return Fraction(x)


def _check_base(base: int) -> None:
    if not isinstance(base, int) or not 2 <= base <= len(_DIGITS):
        raise ValueError(f"base must be an integer in [2, 36], got {base!r}")


def _check_mode(mode: str) -> None:
    if mode not in ROUNDING_MODES:
        raise ValueError(f"mode must be one of {list(ROUNDING_MODES)}, got {mode!r}")


# --------------------------------------------------------------------------
# Digits
# --------------------------------------------------------------------------


def to_digits(n: int, base: int = 2) -> str:
    """The digits of an integer in a base from 2 to 36 (hex digits upper case).

    Repeated division: the remainders of n, n // B, n // B^2, ... are the
    digits from the last to the first.

    Raises:
        ValueError: if base is not in [2, 36].
    """
    _check_base(base)
    if n < 0:
        return "-" + to_digits(-n, base)
    digits = ""
    while True:
        n, r = divmod(n, base)
        digits = _DIGITS[r] + digits
        if n == 0:
            return digits


@dataclass(frozen=True)
class Expansion:
    """The digits of a fraction: integer part, then a preperiod and a period.

    |x| = integer.preperiod(period)(period)... in the given base; period is
    "" when the expansion terminates. Example: 5/6 in base 2 is
    0.1(10), so integer "0", preperiod "1", period "10".
    """

    negative: bool
    integer: str
    preperiod: str
    period: str
    base: int

    def __str__(self) -> str:
        """'-0.1(10)': the period in parentheses."""
        sign = "-" if self.negative else ""
        fraction = self.preperiod + (f"({self.period})" if self.period else "")
        return sign + self.integer + ("." + fraction if fraction else "")

    def digits_after_point(self, n: int) -> str:
        """The first n digits after the point (the period repeated as needed)."""
        out = self.preperiod
        while len(out) < n and self.period:
            out += self.period
        return (out + "0" * n)[:n]


def expansion(x: Number, base: int = 2) -> Expansion:
    """Digits of x in a base, with the period of a non-terminating fraction.

    Long division: multiply the remainder r / q by B; the integer part is
    the next digit, the rest the next remainder. There are fewer than q
    remainders, so one repeats after at most q - 1 steps, and from its
    first occurrence on, the digits repeat: that stretch is the period.
    The expansion terminates exactly if q has no prime factor outside B
    (in base 2: if q is a power of two).

    Raises:
        ValueError: if base is not in [2, 36] or x is not finite.

    Cost: O(q) steps for a denominator q.
    """
    _check_base(base)
    x = _exact(x)
    negative = x < 0
    x = abs(x)
    whole, remainder = divmod(x.numerator, x.denominator)
    q = x.denominator
    seen: dict[int, int] = {}
    digits = []
    while remainder and remainder not in seen:
        seen[remainder] = len(digits)
        digit, remainder = divmod(remainder * base, q)
        digits.append(_DIGITS[digit])
    start = seen[remainder] if remainder else len(digits)
    return Expansion(
        negative,
        to_digits(whole, base),
        "".join(digits[:start]),
        "".join(digits[start:]),
        base,
    )


# --------------------------------------------------------------------------
# Rounding a fraction to an integer
# --------------------------------------------------------------------------


def round_integer(x: Number, mode: RoundingMode = "nearest") -> int:
    """Round x to an integer: to nearest (ties to even), toward zero, up, down.

    Every format below rounds by scaling x so that its last kept digit is
    the units digit and calling this function.

    Raises:
        ValueError: if the mode is unknown.
    """
    _check_mode(mode)
    x = _exact(x)
    down = math.floor(x)
    if x == down:
        return down
    if mode == "down":
        return down
    if mode == "up":
        return down + 1
    if mode == "zero":
        return down if x > 0 else down + 1
    rest = x - down
    if rest != Fraction(1, 2):
        return down if rest < Fraction(1, 2) else down + 1
    return down if down % 2 == 0 else down + 1


# --------------------------------------------------------------------------
# Floating point systems F(B, t, alpha, beta)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FloatSystem:
    """The normalized floating point numbers M * B^E of base B with t digits.

    The mantissa M is an integer with B^(t-1) <= |M| < B^t (normalized: no
    leading zero) and the exponent satisfies alpha <= E <= beta. Zero is
    added separately. Example: B = 10, t = 3 gives 123 * 10^-2 = 1.23.

    Attributes:
        base: B >= 2.
        t: number of digits of the mantissa, t >= 1.
        e_min, e_max: the exponent range [alpha, beta].
    """

    base: int
    t: int
    e_min: int
    e_max: int

    def __post_init__(self) -> None:
        """Check the parameters."""
        _check_base(self.base)
        if self.t < 1:
            raise ValueError(f"t must be >= 1, got {self.t}")
        if self.e_min > self.e_max:
            raise ValueError(f"e_min = {self.e_min} must be <= e_max = {self.e_max}")

    @property
    def resolution(self) -> Fraction:
        """Largest relative gap B^(1-t) between two neighbouring numbers.

        From M * B^E to (M + 1) * B^E the relative step is 1 / M, largest
        for the smallest mantissa M = B^(t-1). Rounding to nearest has a
        relative error of at most half of it, a directed rounding less
        than all of it.
        """
        return Fraction(self.base) ** (1 - self.t)

    @property
    def smallest(self) -> Fraction:
        """Smallest positive number B^(t-1) * B^alpha."""
        return Fraction(self.base) ** (self.t - 1 + self.e_min)

    @property
    def largest(self) -> Fraction:
        """Largest number (B^t - 1) * B^beta."""
        return (self.base**self.t - 1) * Fraction(self.base) ** self.e_max

    @property
    def count(self) -> int:
        """Number of positive numbers: (B^t - B^(t-1)) mantissas per exponent."""
        mantissas = self.base**self.t - self.base ** (self.t - 1)
        return mantissas * (self.e_max - self.e_min + 1)

    def numbers(self) -> list[Fraction]:
        """All positive numbers in increasing order.

        Raises:
            ValueError: if there are more than 100,000 of them.

        Cost: O(count).
        """
        if self.count > 100_000:
            raise ValueError(f"{self.count} numbers are too many to list")
        low = self.base ** (self.t - 1)
        return [
            m * Fraction(self.base) ** e
            for e in range(self.e_min, self.e_max + 1)
            for m in range(low, self.base**self.t)
        ]

    def round(self, x: Number, mode: RoundingMode = "nearest") -> Fraction:
        """rd(x): the number of the system that x rounds to.

        Choose the exponent E that puts |x| / B^E into [B^(t-1), B^t),
        round M = x / B^E to an integer and return M * B^E. Rounding up
        can give |M| = B^t, which is B^(t-1) * B^(E+1), the first number
        of the next exponent. Below the smallest number sigma, the two
        neighbours of x are 0 and +-sigma (no subnormals here).

        Beyond the largest number L the rule of IEEE 754 applies (as in
        BinaryFormat.encode): a mode that rounds toward zero for the sign
        of x ("zero", "down" for x > 0, "up" for x < 0) returns +-L however
        large x is; the other modes overflow.

        Raises:
            ValueError: if the mode is unknown or x is not finite.
            OverflowError: if the rounded value is larger than the largest
                number (the exponent would exceed beta) and the mode rounds
                away from zero or to nearest.
        """
        _check_mode(mode)
        x = _exact(x)
        if x == 0:
            return Fraction(0)
        b = Fraction(self.base)
        e = _exponent_of(abs(x), self.base) - (
            self.t - 1
        )  # |x| / B^e in [B^(t-1), B^t)
        if e < self.e_min:  # between 0 and sigma: two neighbours 0 and +-sigma
            step = self.smallest
            k = round_integer(x / step, mode)
            return k * step  # k in {-1, 0, 1}
        value = round_integer(x / b**e, mode) * b**e
        if abs(value) > self.largest:
            if mode == "zero" or mode == ("down" if x > 0 else "up"):
                return self.largest if x > 0 else -self.largest
            raise OverflowError(f"|rd({x})| exceeds the largest number {self.largest}")
        return value


def _exponent_of(x: Fraction, base: int) -> int:
    """The integer k with base^k <= x < base^(k+1), for x > 0."""
    k = math.floor(math.log(x.numerator, base) - math.log(x.denominator, base))
    while Fraction(base) ** k > x:  # repair the floating point estimate
        k -= 1
    while Fraction(base) ** (k + 1) <= x:
        k += 1
    return k


# --------------------------------------------------------------------------
# Small binary formats with IEEE 754 rules
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Encoding:
    """A number stored in a BinaryFormat: three bit fields and the value.

    value is the rounded number as a Fraction, or a float for +-inf and
    nan. bits writes the fields as 'sign | exponent | mantissa'.
    """

    sign: int
    exponent_field: int
    mantissa_field: int
    value: Fraction | float
    exponent_bits: int
    mantissa_bits: int

    @property
    def bits(self) -> str:
        """'s | eeee | mmm' with the field widths of the format."""
        return (
            f"{self.sign} | {self.exponent_field:0{self.exponent_bits}b} | "
            f"{self.mantissa_field:0{self.mantissa_bits}b}"
        )

    @property
    def hex(self) -> str:
        """The bit pattern as a hex word, e.g. '0x3E00' for 1.5 in float16."""
        width = 1 + self.exponent_bits + self.mantissa_bits
        word = int(self.bits.replace(" | ", ""), 2)
        return f"0x{word:0{-(-width // 4)}X}"


@dataclass(frozen=True)
class BinaryFormat:
    """A binary floating point format with the rules of IEEE 754.

    Bits: 1 sign bit s, an exponent field E of `exponent_bits` bits and a
    mantissa field m of `mantissa_bits` bits. With the bias b:

    * 0 < E < 2^k - 1: normal, x = (-1)^s * 1.m * 2^(E - b) (hidden 1);
    * E = 0: zero (m = 0) or subnormal, x = (-1)^s * 0.m * 2^(1 - b);
    * E = 2^k - 1: infinity (m = 0) or NaN (m != 0).

    float16 = BinaryFormat(5, 10), float32 = BinaryFormat(8, 23). The 8-bit
    formats of machine learning are close to BinaryFormat(4, 3) and
    BinaryFormat(5, 2); E4M3 of the OCP standard spends the all-ones
    exponent on more finite numbers instead, so its range differs.

    Attributes:
        exponent_bits: k >= 2.
        mantissa_bits: number of stored mantissa bits, >= 1 (t - 1 when t
            counts the hidden bit).
        bias: exponent bias; default 2^(k-1) - 1 (7 for k = 4, 127 for 8).
    """

    exponent_bits: int
    mantissa_bits: int
    bias: int | None = None

    def __post_init__(self) -> None:
        """Check the widths and fill in the default bias."""
        if self.exponent_bits < 2:
            raise ValueError(f"exponent_bits must be >= 2, got {self.exponent_bits}")
        if self.mantissa_bits < 1:
            raise ValueError(f"mantissa_bits must be >= 1, got {self.mantissa_bits}")
        if self.bias is None:
            object.__setattr__(self, "bias", 2 ** (self.exponent_bits - 1) - 1)

    @property
    def _emax(self) -> int:
        return 2**self.exponent_bits - 2 - self.bias  # largest unbiased exponent

    @property
    def _emin(self) -> int:
        return 1 - self.bias  # exponent of the smallest normal number

    @property
    def epsilon(self) -> Fraction:
        """Gap between 1 and the next number, 2^-(mantissa bits)."""
        return Fraction(1, 2**self.mantissa_bits)

    @property
    def unit_roundoff(self) -> Fraction:
        """u = epsilon / 2 = max{x : rd(1 + x) = 1} for rounding to nearest.

        1 + u lies exactly between 1 and 1 + epsilon and rounds to the even
        neighbour 1; anything larger rounds up. It bounds the relative
        rounding error of every normal number.
        """
        return self.epsilon / 2

    @property
    def max_finite(self) -> Fraction:
        """Largest finite number (2 - 2^-m) * 2^emax."""
        return (2 - self.epsilon) * Fraction(2) ** self._emax

    @property
    def min_normal(self) -> Fraction:
        """Smallest positive normal number 2^(1 - bias)."""
        return Fraction(2) ** self._emin

    @property
    def min_subnormal(self) -> Fraction:
        """Smallest positive subnormal number 2^(1 - bias - m)."""
        return Fraction(2) ** (self._emin - self.mantissa_bits)

    def encode(self, x: Number, mode: RoundingMode = "nearest") -> Encoding:
        """Round x into the format and return the bit fields.

        The spacing of the numbers near x is 2^(e - m) for 2^e <= |x| <
        2^(e+1), but never finer than the subnormal spacing 2^(emin - m).
        Round x / spacing to an integer (round_integer), which may carry
        into the next binade; that is still a correct encoding. A result
        beyond the largest finite number overflows as IEEE 754 prescribes:
        to infinity when rounding to nearest or away from the largest
        number, otherwise to the largest finite number.

        The sign bit is that of x, also for -0.0 and for a negative x that
        underflows to zero (IEEE 754 keeps -0).

        Args:
            x: a finite number, or a float inf / nan.
            mode: one of floating_point.ROUNDING_MODES.

        Raises:
            ValueError: if the mode is unknown.

        Cost: O(1) Fraction operations.
        """
        _check_mode(mode)
        if isinstance(x, float) and math.isnan(x):
            return self._fields(0, 2**self.exponent_bits - 1, 1, math.nan)
        if isinstance(x, float) and math.isinf(x):
            return self._infinity(int(x < 0))
        # Fraction(-0.0) == 0 has no sign: read it from the float itself
        sign = int(x < 0) if x != 0 else int(math.copysign(1.0, x) < 0)
        x = _exact(x)
        if x == 0:
            return self._fields(sign, 0, 0, Fraction(0))
        e = max(_exponent_of(abs(x), 2), self._emin)
        spacing = Fraction(2) ** (e - self.mantissa_bits)
        value = round_integer(x / spacing, mode) * spacing
        if abs(value) > self.max_finite:
            to_inf = mode == "nearest" or mode == ("up" if x > 0 else "down")
            if to_inf:
                return self._infinity(sign)
            value = self.max_finite if x > 0 else -self.max_finite
        return self._pack(sign, value)

    def _infinity(self, sign: int) -> Encoding:
        inf = -math.inf if sign else math.inf
        return self._fields(sign, 2**self.exponent_bits - 1, 0, inf)

    def _fields(self, sign: int, e: int, m: int, value: Fraction | float) -> Encoding:
        return Encoding(sign, e, m, value, self.exponent_bits, self.mantissa_bits)

    def _pack(self, sign: int, value: Fraction) -> Encoding:
        """Bit fields of a number that is already in the format."""
        a = abs(value)
        if a == 0:
            return self._fields(sign, 0, 0, value)
        if a < self.min_normal:  # subnormal: 0.m * 2^emin
            return self._fields(sign, 0, int(a / self.min_subnormal), value)
        e = _exponent_of(a, 2)
        m = int((a / Fraction(2) ** e - 1) * 2**self.mantissa_bits)
        return self._fields(sign, e + self.bias, m, value)

    def decode(self, sign: int, exponent_field: int, mantissa_field: int) -> Encoding:
        """The number with the given bit fields (inverse of encode).

        Raises:
            ValueError: if a field does not fit into its width.
        """
        for name, value, width in [
            ("sign", sign, 1),
            ("exponent_field", exponent_field, self.exponent_bits),
            ("mantissa_field", mantissa_field, self.mantissa_bits),
        ]:
            if not 0 <= value < 2**width:
                raise ValueError(f"{name}={value} does not fit into {width} bits")
        if exponent_field == 2**self.exponent_bits - 1:
            value = math.nan if mantissa_field else (-math.inf if sign else math.inf)
            return self._fields(sign, exponent_field, mantissa_field, value)
        fraction = Fraction(mantissa_field, 2**self.mantissa_bits)
        if exponent_field == 0:
            magnitude = fraction * self.min_normal
        else:
            magnitude = (1 + fraction) * Fraction(2) ** (exponent_field - self.bias)
        value = -magnitude if sign else magnitude
        return self._fields(sign, exponent_field, mantissa_field, value)

    def finite_values(self) -> list[Fraction]:
        """All non-negative finite numbers in increasing order (zero first).

        Raises:
            ValueError: for formats with more than 2^16 non-negative bit
                patterns (exponent_bits + mantissa_bits > 16).

        Cost: O(2^(exponent bits + mantissa bits)).
        """
        if self.exponent_bits + self.mantissa_bits > 16:
            raise ValueError(
                "too many numbers to list (more than 2^16 non-negative bit "
                "patterns, exponent_bits + mantissa_bits > 16)"
            )
        return [
            self.decode(0, e, m).value
            for e in range(2**self.exponent_bits - 1)
            for m in range(2**self.mantissa_bits)
        ]


FLOAT16 = BinaryFormat(5, 10)
FLOAT32 = BinaryFormat(8, 23)


# --------------------------------------------------------------------------
# Fixed point
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FixedPoint:
    """Sign and magnitude with a fixed binary point: +-(i bits).(f bits).

    Every number is k * 2^-f with |k| < 2^(i+f), so the numbers are evenly
    spaced over [-largest, largest], unlike a floating point format, whose
    spacing grows with the magnitude. f = 0 gives the integers of a
    sign-and-magnitude format (two's complement has one negative number
    more and no -0).

    Attributes:
        integer_bits: i >= 0.
        fraction_bits: f >= 0, i + f >= 1.
    """

    integer_bits: int
    fraction_bits: int

    def __post_init__(self) -> None:
        """Check the widths."""
        if self.integer_bits < 0 or self.fraction_bits < 0:
            raise ValueError("integer_bits and fraction_bits must be >= 0")
        if self.integer_bits + self.fraction_bits < 1:
            raise ValueError("the format needs at least one magnitude bit")

    @property
    def step(self) -> Fraction:
        """Distance 2^-f between neighbours, everywhere."""
        return Fraction(1, 2**self.fraction_bits)

    @property
    def largest(self) -> Fraction:
        """Largest number (2^(i+f) - 1) * 2^-f."""
        return (2 ** (self.integer_bits + self.fraction_bits) - 1) * self.step

    @property
    def count(self) -> int:
        """Number of distinct values; +0 and -0 count once."""
        return 2 ** (self.integer_bits + self.fraction_bits + 1) - 1

    def numbers(self) -> list[Fraction]:
        """All values in increasing order.

        Raises:
            ValueError: if there are more than 100,000 of them.

        Cost: O(count).
        """
        if self.count > 100_000:
            raise ValueError(f"{self.count} numbers are too many to list")
        n = 2 ** (self.integer_bits + self.fraction_bits)
        return [k * self.step for k in range(-n + 1, n)]

    def round(self, x: Number, mode: RoundingMode = "nearest") -> Fraction:
        """rd(x) = round(x * 2^f) * 2^-f.

        The absolute error is at most step / 2 (to nearest) everywhere, so
        the relative error grows without bound as x approaches 0.

        Raises:
            ValueError: if the mode is unknown or x is not finite.
            OverflowError: if the rounded value exceeds the largest number.
        """
        value = round_integer(_exact(x) / self.step, mode) * self.step
        if abs(value) > self.largest:
            raise OverflowError(f"|rd({x})| exceeds the largest number {self.largest}")
        return value
