"""Exercise data types, answer parsing and checking, and shared formatting.

Contents:
    data types      Field, Exercise, FieldKind
    checking        parse_number, parse_vector, check_field
                    (Field.diagnose matches typical mistakes and returns their
                    hint)
    formatting      small internal helpers the generator modules share
                    (_frac, _show, _vec, _mat; and _pr, _tup, _tex_mat,
                    _tex_vec, _coef, _pick for exact Fractions and seeded
                    choices)
"""

import dataclasses
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

import numpy as np

FieldKind = Literal[
    "number", "complex", "vector", "bits", "hex", "permutation", "choice"
]
_ALIASES = {"inf": "infinity", "∞": "infinity", "y": "yes", "n": "no"}
MAX_DENOMINATOR = 10_000


@dataclass(frozen=True)
class Field:
    """One answer box.

    Attributes:
        name: key in the responses mapping.
        label: what the box asks for (Markdown, short).
        answer: the correct answer: a Fraction (number), a complex number,
            a tuple of Fractions (vector), a bit string, a hex string, a
            tuple of row indices (permutation) or one of `options` (choice).
        kind: how a response is parsed and compared.
        mistakes: typical wrong answers with a hint each, as
            (wrong answer, hint) pairs. A wrong response that matches one
            of them gets its hint (diagnose). Wrong answers that happen to
            equal the right one for these numbers are dropped.
        options: the allowed words of a choice field.
    """

    name: str
    label: str
    answer: object
    kind: FieldKind = "number"
    mistakes: tuple[tuple[object, str], ...] = ()
    options: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "answer", self._exact(self.answer))
        kept = []
        for value, hint in self.mistakes:
            value = self._exact(value)
            typed = self._typed(value)
            if check_field(self._with(self.answer), typed):
                continue  # equals the right answer for these numbers
            if any(check_field(self._with(v), typed) for v, _ in kept):
                continue  # two mistakes with the same value: the first hint wins
            kept.append((value, hint))
        object.__setattr__(self, "mistakes", tuple(kept))

    def _exact(self, value: object) -> object:
        """Numbers and vectors as exact Fractions, everything else unchanged."""
        if self.kind == "number" and not isinstance(value, Fraction):
            return _frac(value)
        if self.kind == "vector":
            return tuple(v if isinstance(v, Fraction) else _frac(v) for v in value)
        return value

    def _with(self, answer: object) -> "Field":
        return dataclasses.replace(self, answer=answer, mistakes=())

    def _typed(self, answer: object) -> str:
        """How a student would type `answer` into this box."""
        if self.kind in ("number", "complex"):
            return _show(answer)
        if self.kind == "vector":
            return ", ".join(_show(v) for v in answer)
        if self.kind == "permutation":
            return " ".join(str(i) for i in answer)
        return str(answer)

    @property
    def display(self) -> str:
        """The answer as it appears in the solution."""
        return self._typed(self.answer)

    def diagnose(self, response: str) -> str | None:
        """The hint of the typical mistake a wrong response matches, if any."""
        if check_field(self, response) is not False:
            return None
        for value, hint in self.mistakes:
            if check_field(self._with(value), response):
                return hint
        return None


def _display_math(text: str, indent: int = 0) -> str:
    """Put every $$...$$ of a text into a paragraph of its own.

    Markdown sets display math only there; inside a sentence the page would
    show the dollar signs. `indent` keeps the paragraphs in a list item.
    """
    gap = "\n\n" + " " * indent
    parts = re.split(r"\s*(\$\$.+?\$\$)\s*", text, flags=re.DOTALL)
    return gap.join(part for part in parts if part)


@dataclass(frozen=True)
class Exercise:
    """A generated exercise: question, answer fields and worked solution."""

    kind: str
    title: str
    question: str
    fields: tuple[Field, ...]
    steps: tuple[str, ...]
    seed: int = 0
    data: dict = field(default_factory=dict, compare=False, repr=False)

    def check(self, responses: Mapping[str, str]) -> dict[str, bool | None]:
        """Per field: True (right), False (wrong) or None (left empty)."""
        return {f.name: check_field(f, responses.get(f.name, "")) for f in self.fields}

    def hints(self, responses: Mapping[str, str]) -> dict[str, str]:
        """Hints for the wrong answers that match a typical mistake."""
        out = {}
        for f in self.fields:
            hint = f.diagnose(responses.get(f.name, ""))
            if hint:
                out[f.name] = hint
        return out

    def feedback_markdown(self, responses: Mapping[str, str]) -> str:
        """A short Markdown summary of what is right so far."""
        result = self.check(responses)
        hints = self.hints(responses)
        done = [r for r in result.values() if r is not None]
        if not done:
            return "*Type your answers into the boxes; they are checked as you type.*"
        lines = []
        for f in self.fields:
            mark = {True: "✅", False: "❌", None: "⬜"}[result[f.name]]
            hint = f" — 💡 {hints[f.name]}" if f.name in hints else ""
            lines.append(f"- {mark} {f.label}{hint}")
        right = sum(1 for r in done if r)
        head = (
            "**All correct.** Try new numbers."
            if right == len(self.fields)
            else f"**{right} of {len(self.fields)} correct.**"
        )
        return head + "\n\n" + "\n".join(lines)

    def question_markdown(self) -> str:
        """Title and question, with every $$...$$ as a paragraph of its own."""
        stop = "" if self.title.endswith("?") else "."
        return _display_math(f"**{self.title}{stop}** {self.question}")

    def solution_markdown(self) -> str:
        """The worked solution, one numbered step per paragraph, then answers."""
        body = "\n\n".join(
            f"{i}. {_display_math(s, indent=4)}"
            for i, s in enumerate(self.steps, start=1)
        )
        answers = "\n".join(
            f"- {f.label}{'' if f.label.endswith('?') else ':'} **{f.display}**"
            for f in self.fields
        )
        return f"{body}\n\n**Answers**\n\n{answers}"


def _frac(x: float) -> Fraction:
    """A float that is an exact small fraction (answers from the library)."""
    return Fraction(float(x)).limit_denominator(MAX_DENOMINATOR)


def _show(x: object) -> str:
    """Fractions as 'p/q', complex numbers as 'a + bi'."""
    if isinstance(x, complex):
        re_, im = _frac(x.real), _frac(x.imag)
        if im == 0:
            return _show(re_)
        sign = "-" if im < 0 else "+"
        return f"{_show(re_)} {sign} {_show(abs(im))}i"
    f = Fraction(x) if not isinstance(x, Fraction) else x
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


_NUMBER = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?(/[+-]?\d+)?$")


def parse_number(text: str) -> Fraction | float | None:
    """'3/4' and '0.75' as exact Fractions, '1e-3' as a Fraction too.

    Returns None for text that is not a real number. A unicode minus and
    a decimal comma are accepted.
    """
    s = text.strip().replace("−", "-").replace(",", ".").replace(" ", "")
    if not s or not _NUMBER.match(s):
        return None
    try:
        if "/" in s:
            num, den = s.split("/")
            return Fraction(Fraction(num), Fraction(den))
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def parse_vector(text: str) -> list[Fraction | float] | None:
    """'1, 0, -1', '1 0 -1', '[1/2; 3/4]' as a list of exact numbers.

    Entries are separated by commas, semicolons or spaces (so a decimal
    comma is not accepted here, unlike in parse_number); brackets are
    ignored. Returns None if an entry is not a number or there is none.
    """
    s = text.strip().replace("−", "-").strip("()[]{} ")
    if not s:
        return None
    entries = [parse_number(t) for t in re.split(r"[\s,;]+", s) if t]
    if not entries or any(x is None for x in entries):
        return None
    return entries


def _parse_complex(text: str) -> complex | None:
    s = text.strip().replace("−", "-").replace(" ", "").replace("j", "i")
    if not s:
        return None
    real = parse_number(s)
    if real is not None:
        return complex(float(real), 0.0)
    m = re.match(r"^([+-]?[\d./eE]*?)([+-][\d./eE]*)?i$", s)
    if not m:
        return None
    a, b = m.group(1), m.group(2)
    if b is None:  # pure imaginary: 'bi'
        a, b = "0", a
    if b in ("", "+", "-"):
        b += "1"
    ra, rb = parse_number(a or "0"), parse_number(b)
    if ra is None or rb is None:
        return None
    return complex(float(ra), float(rb))


def _close(x: Fraction | float, answer: Fraction | float) -> bool:
    if isinstance(x, Fraction) and isinstance(answer, Fraction) and x == answer:
        return True
    return abs(float(x) - float(answer)) <= 1e-3 * max(abs(float(answer)), 1e-3)


def check_field(f: Field, response: str) -> bool | None:
    """Compare one response with the field's answer (None if empty)."""
    if not response or not response.strip():
        return None
    if f.kind == "number":
        x = parse_number(response)
        return x is not None and _close(x, f.answer)
    if f.kind == "complex":
        z = _parse_complex(response)
        if z is None:
            return False
        a = complex(f.answer)
        return _close(z.real, a.real) and _close(z.imag, a.imag)
    if f.kind == "vector":
        xs = parse_vector(response)
        return (
            xs is not None
            and len(xs) == len(f.answer)
            and all(_close(x, a) for x, a in zip(xs, f.answer, strict=True))
        )
    if f.kind == "bits":
        return re.sub(r"[\s_|]", "", response) == f.answer
    if f.kind == "hex":
        s = response.strip().lower().removeprefix("0x")
        return s == str(f.answer).lower().removeprefix("0x")
    if f.kind == "permutation":
        try:
            return tuple(
                int(t) for t in re.split(r"[\s,]+", response.strip())
            ) == tuple(f.answer)
        except ValueError:
            return False
    if f.kind == "choice":
        word = response.strip().lower()
        return _ALIASES.get(word, word) == str(f.answer).lower()
    raise ValueError(f"unknown field kind {f.kind!r}")


def _vec(v) -> str:
    return "(" + ", ".join(_show(_frac(x)) for x in v) + ")"


def _mat(M) -> str:
    rows = [" & ".join(_show(_frac(x)) for x in row) for row in np.asarray(M)]
    return r"$\begin{pmatrix}" + r" \\ ".join(rows) + r"\end{pmatrix}$"


def _pr(x: object) -> str:
    """_show with parentheses around fractions and negative numbers."""
    text = _show(x)
    return f"({text})" if "/" in text or text.startswith("-") else text


def _tup(v) -> str:
    """A vector as '(a, b, c)' with exact entries."""
    return "(" + ", ".join(_show(x) for x in v) + ")"


def _tex_mat(rows) -> str:
    """A small matrix of Fractions in LaTeX (without the dollars)."""
    body = r" \\ ".join(" & ".join(_show(x) for x in row) for row in rows)
    return r"\begin{pmatrix}" + body + r"\end{pmatrix}"


def _tex_vec(v) -> str:
    return _tex_mat([[x] for x in v])


def _ftex(x: object) -> str:
    """A number in LaTeX (without the dollars): a stacked fraction or an integer."""
    text = _show(x)
    if "/" not in text:
        return text
    num, den = text.lstrip("-").split("/")
    return ("-" if text.startswith("-") else "") + rf"\frac{{{num}}}{{{den}}}"


def _coef(x: Fraction) -> str:
    """A coefficient in front of a symbol: '' for 1, '-' for -1."""
    if x in (1, -1):
        return "" if x == 1 else "-"
    return _show(x) + r"\,"


def _pick(rng: np.random.Generator, options):
    return options[int(rng.integers(0, len(options)))]
