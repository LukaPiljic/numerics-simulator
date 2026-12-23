"""Formulas for the PDF worksheets: LaTeX math set with matplotlib's mathtext.

A formula is hard to read when it is squeezed into the line: fractions with
tiny numerals, sums that push the lines apart, a chain of equalities that runs
into the margin. This module sets formulas the way a book does. Fractions in a
displayed formula are full size, brackets grow with what they enclose, and a
formula that is too wide is broken before a relation sign, or else before a
plus or minus outside all brackets, with the continuation lines aligned under
the first relation. Shrinking is the last resort and never goes below
MIN_SCALE.

mathtext knows most of LaTeX math but no matrix environments and a few macros
less (\\tfrac, \\le, \\lVert, ...). Those macros are rewritten to their
mathtext spelling, and matrices are typeset here: cells as mathtext, centred
columns, and delimiters drawn as curves scaled to the matrix height and
centred on the math axis. A piece that still does not parse is printed as raw
TeX in a monospace font and reported; nothing raises.

Contents:
    boxes       Piece, text_piece, measure, charmap, font, width_of
    formulas    formula (one line of math), display (a formula on lines of its
                own, broken if too wide), fragments (an inline formula cut
                after its relations, for the line breaker)
    analysis    breakpoints (where a formula may be broken, with a penalty),
                fractions (the size of every fraction), glyph_sizes
    context     typesetting (matplotlib's defaults, restored afterwards)

Conventions:
    Lengths are PostScript points (1/72 inch), y grows upwards from the
    baseline inside a formula. Everything here must run inside the
    typesetting() context. Problems (raw TeX, a shrunk formula, a missing
    glyph) are appended to the list the caller passes in.
"""

import contextlib
import functools
import logging
import re
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
from matplotlib.path import Path
from matplotlib.textpath import TextToPath

from numprog.viz import THEMES

PAPER = THEMES["light"]["SURFACE"]  # white pages, also under a dark notebook theme
MIN_SCALE = 0.85  # a formula wider than the text shrinks at most this far

_SERIF = ["DejaVu Serif", "DejaVu Sans"]  # Sans has the few glyphs Serif lacks
_MONO = ["DejaVu Sans Mono", "DejaVu Sans"]
_MATH_FONTSET = "dejavuserif"  # mathtext in the face of the body text

_RC = {
    "pdf.fonttype": 42,
    "pdf.compression": 6,
    "text.usetex": False,
    "mathtext.fontset": _MATH_FONTSET,
    "mathtext.fallback": "cm",
    "axes.unicode_minus": True,
    "figure.facecolor": PAPER,
    "figure.edgecolor": PAPER,
    "savefig.facecolor": PAPER,
    "savefig.edgecolor": PAPER,
    "savefig.transparent": False,
}


class _Records(logging.Handler):
    """Collects the messages of a logger."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@contextlib.contextmanager
def _mathtext_messages() -> Iterator[list[str]]:
    """mathtext reports an unknown glyph only to its logger: collect it."""
    log = logging.getLogger("matplotlib.mathtext")
    handler, propagate = _Records(), log.propagate
    log.addHandler(handler)
    log.propagate = False
    try:
        yield handler.messages
    finally:
        log.removeHandler(handler)
        log.propagate = propagate


@contextlib.contextmanager
def typesetting() -> Iterator[None]:
    """matplotlib's default rcParams plus _RC, restored afterwards, so a
    style set by a notebook (a dark theme, transparent figures, other fonts)
    cannot change the layout or the bytes. A missing glyph is reported in
    Typeset.problems, so matplotlib's own messages about it are muted."""
    with mpl.rc_context(), warnings.catch_warnings(), _mathtext_messages():
        mpl.rcdefaults()
        mpl.rcParams.update(_RC)
        warnings.filterwarnings("ignore", r"Glyph \d+ .*missing from", UserWarning)
        yield


# --- fonts and measuring ---------------------------------------------------


@functools.cache
def font(style: str, size: float) -> font_manager.FontProperties:
    """The font of a style: 'serif', 'bold', 'italic' or 'mono'."""
    return font_manager.FontProperties(
        family=_MONO if style == "mono" else _SERIF,
        weight="bold" if style == "bold" else "normal",
        style="italic" if style == "italic" else "normal",
        size=size,
        math_fontfamily=_MATH_FONTSET,
    )


_T2P = TextToPath()


@dataclass(frozen=True)
class _MathBox:
    """What mathtext makes of a formula. It rounds the box up to whole points
    and lets the formula hang from the top of the box, so the baseline ends
    up to one point too high: lift is that error."""

    width: float
    ascent: float
    descent: float
    lift: float
    messages: tuple[str, ...]  # about missing glyphs


@functools.cache
def _measure_math(tex: str, size: float) -> _MathBox:
    """The box of one mathtext run."""
    parser, face = _T2P.mathtext_parser, font("serif", size)
    with _mathtext_messages() as messages:
        w, h, d, *_ = parser.parse(f"${tex}$", 72, face)
        lift = 0.0
        try:  # a full stop after the formula shows where it really ends
            stop = parser.parse(f"${{{tex}}}.$", 72, face)
        except ValueError:
            pass
        else:
            *_, x, y = stop[3][-1]  # the glyph of the full stop
            if stop[1] - stop[2] == h - d and 0 <= y <= 1 and w - 1.5 <= x <= w + 0.5:
                w, lift = float(x), float(y)
    bad = tuple(m for m in messages if "dummy" in m or "No TeX" in m)
    return _MathBox(float(w), float(h - d) - lift, float(d), lift, bad)


@functools.cache
def measure(text: str, style: str, size: float, math: bool) -> tuple[float, ...]:
    """(width, ascent, descent) in points; math is the content of $...$.

    Raises:
        ValueError: (from mathtext) if the math does not parse.
    """
    if math:
        box = _measure_math(text, size)
        return box.width, box.ascent, box.descent
    w, h, d = _T2P.get_text_width_height_descent(text, font(style, size), ismath=False)
    return w, h - d, d


def glyph_sizes(tex: str, size: float) -> list[tuple[int, float]]:
    """(glyph index, font size in points) of every glyph of one mathtext run:
    what a reader has to make out."""
    parsed = _T2P.mathtext_parser.parse(f"${tex}$", 72, font("serif", size))
    return [(glyph[2], glyph[1]) for glyph in parsed.glyphs]


@functools.cache
def charmap(style: str) -> frozenset[int]:
    """Code points some font of the style's fallback list can draw."""
    codes: set[int] = set()
    for name in _MONO if style == "mono" else _SERIF:
        try:
            path = font_manager.findfont(
                font_manager.FontProperties(family=name), fallback_to_default=False
            )
        except ValueError:  # font not installed: its glyphs count as missing
            continue
        codes |= set(FT2Font(path).get_charmap())
    return frozenset(codes)


@functools.cache
def _axis_height(size: float) -> float:
    """Height of the math axis (the middle of the minus sign) above the
    baseline; matrices are centred on it as in TeX."""
    face = FT2Font(font_manager.findfont(font("serif", size)))
    face.set_size(1000.0, 72)  # large, so hinting does not shift the outline
    _, ymin, _, ymax = face.load_char(0x2212).bbox
    return (ymin + ymax) / 2 / 64 * size / 1000.0


# --- LaTeX -> mathtext ------------------------------------------------------

_W = r"(?![A-Za-z])"
_TOKEN = re.compile(r"\\[A-Za-z]+\*?|\\.|\s+|.", re.S)
# an argument of one token, which TeX lets go without braces
_TOK = r"(\\[A-Za-z]+(?![A-Za-z])|[0-9A-Za-z])"
_ARG = r"(\{(?:[^{}]|\{[^{}]*\})*\}|" + _TOK[1:]  # braced or one token
_RELATIONS = (
    r"\\(?:leq?q?|geq?q?|neq?|ll|gg|approx|equiv|simeq|sim|cong|propto|to|mapsto|"
    r"rightarrow|Rightarrow|Longrightarrow|leftarrow|Leftrightarrow|iff|implies|"
    r"in|notin|subset|subseteq|coloneqq)(?![A-Za-z])|:=|[=<>≤≥≈≠→⇒∈]"
)
_REWRITES = [
    (re.compile(r"\\sqrt\s*" + _TOK), r"\\sqrt{\1}"),
    (re.compile(r"\\le" + _W), r"\\leq"),
    (re.compile(r"\\ge" + _W), r"\\geq"),
    (re.compile(r"\\ne" + _W), r"\\neq"),
    (re.compile(r"\\[lr]Vert" + _W), r"\\Vert"),
    (re.compile(r"\\[lr]vert" + _W), "|"),
    (re.compile(r"\\bmod" + _W), r"\\,\\mathrm{mod}\\,"),
    (re.compile(r"\\pmod\{([^{}]*)\}"), r"\\ (\\mathrm{mod}\\ \1)"),
    (re.compile(r"\\operatorname\*?\{([^{}]*)\}"), r"\\mathrm{\1}"),
    (re.compile(r"\\(?:textbf|boldsymbol|bm)\{"), r"\\mathbf{"),
    (re.compile(r"\\(?:textit|emph)\{"), r"\\mathit{"),
    (re.compile(r"\\(?:textrm|textup|mbox)\{"), r"\\text{"),
    (re.compile(r"\\(?:big|Big|bigg|Bigg)[lrm]?" + _W), ""),
    (re.compile(r"\\(?:displaystyle|textstyle|scriptstyle|limits|nolimits)" + _W), ""),
    (re.compile(r"\\land" + _W), r"\\wedge"),
    (re.compile(r"\\lor" + _W), r"\\vee"),
    (re.compile(r"\\iff" + _W), r"\\Leftrightarrow"),
    (re.compile(r"\\implies" + _W), r"\\Rightarrow"),
    (re.compile(r"\\impliedby" + _W), r"\\Leftarrow"),
    (re.compile(r"\\ldotp" + _W), "."),
    (re.compile(r"\\cdotp" + _W), r"\\cdot"),
    # a brace with a label: the label set under (over) the braced part
    (re.compile(r"\\underbrace\{([^{}]*)\}\s*_\s*" + _ARG), r"\\underset{\2}{\1}"),
    (re.compile(r"\\overbrace\{([^{}]*)\}\s*\^\s*" + _ARG), r"\\overset{\2}{\1}"),
    (re.compile(r"\\(?:under|over)brace\{([^{}]*)\}"), r"\1"),
    (re.compile(r"\\&"), "&"),
    # a minus right after an opening bracket, comma, relation or operator is a sign
    (re.compile(r"([,;(\[{=<>+]\s*)-"), r"\1{-}"),
    (
        re.compile(
            r"(\\(?:leq|geq|neq|approx|equiv|sim|to|in|cdot|times|pm|Rightarrow)\s*)-"
        ),
        r"\1{-}",
    ),
]
_FRACTIONS = (r"\frac", r"\dfrac", r"\tfrac", r"\cfrac")
_VERBATIM = (r"\text", r"\mathrm", r"\operatorname", r"\textrm", r"\mbox")
# an argument that is not readable at 70 % of the size: scripts, nesting, sums
_NOT_SIMPLE = re.compile(r"[\^_]|\\[dtc]?frac|\\sqrt|\\sum|\\int|\\prod|[^\s{(]\s*[-+]")


def _argument(tex: str, pos: int) -> tuple[str, int] | None:
    """(content, end) of the macro argument at pos: a braced group or a
    single token; None if there is none."""
    while pos < len(tex) and tex[pos].isspace():
        pos += 1
    if pos >= len(tex) or tex[pos] == "}":
        return None
    if tex[pos] != "{":
        token = _TOKEN.match(tex, pos)
        return token.group(), token.end()
    depth, k = 0, pos
    while k < len(tex):
        if tex[k] == "\\":
            k += 2
            continue
        depth += {"{": 1, "}": -1}.get(tex[k], 0)
        if depth == 0:
            return tex[pos + 1 : k], k + 1
        k += 1
    return None


# a denominator that needs no brackets after a slash: a number or one symbol
_ONE_SYMBOL = re.compile(
    r"\s*(?:\d+|[A-Za-z]|\\[A-Za-z]+)(?:[_^](?:\{[^{}]*\}|[0-9A-Za-z]))*\s*"
)


def _slashed(num: str, den: str) -> str:
    """A fraction inside a script, written with a slash so that it does not
    shrink further; brackets keep its meaning."""
    if re.search(r"[-+/]", num.strip()[1:]):
        num = f"({num})"
    if not _ONE_SYMBOL.fullmatch(den):
        den = f"({den})"
    return f"{num}/{den}"


def fractions(tex: str, roomy: bool, nested: bool = False, script: bool = False) -> str:
    """Choose the size of every fraction so that no numeral is tiny.

    mathtext sets the parts of \\frac at 70 % and those of \\dfrac at full
    size. In a roomy place (a displayed formula) the outer fractions are full
    size. A fraction whose parts hold scripts, roots, sums or fractions is full
    size everywhere, so nothing is ever reduced twice. Inside a script a
    fraction is written with a slash.
    """
    out: list[str] = []
    pos = 0
    while pos < len(tex):
        token = _TOKEN.match(tex, pos)
        word, end = token.group(), token.end()
        if word in _FRACTIONS:
            num = _argument(tex, end)
            den = _argument(tex, num[1]) if num else None
            if den:
                n, d = num[0], den[0]
                if script:
                    n = fractions(n, False, True, True)
                    d = fractions(d, False, True, True)
                    out.append("{" + _slashed(n, d) + "}")
                else:
                    full = (roomy and not nested) or bool(_NOT_SIMPLE.search(n + d))
                    n, d = fractions(n, roomy, True), fractions(d, roomy, True)
                    out.append(rf"\{'dfrac' if full else 'frac'}{{{n}}}{{{d}}}")
                pos = den[1]
                continue
        elif word in ("^", "_") or word in _VERBATIM:
            arg = _argument(tex, end)
            if arg:
                verbatim = word in _VERBATIM
                body = arg[0] if verbatim else fractions(arg[0], False, True, True)
                out.append(word + "{" + body + "}")
                pos = arg[1]
                continue
        out.append(word)
        pos = end
    return "".join(out)


def _stretch(tex: str) -> str:
    """Brackets around a full-size fraction grow with it (\\left, \\right)."""
    if r"\dfrac" not in tex:
        return tex
    opened: list[tuple[int, int, int]] = []  # (position, end, brace level)
    insert: dict[int, str] = {}
    level, previous = 0, ""
    for token in _TOKEN.finditer(tex):
        word = token.group()
        if word == "{":
            level += 1
        elif word == "}":
            level -= 1
            opened = [o for o in opened if o[2] <= level]
        elif word in ("(", "[") and previous != r"\left":
            opened.append((token.start(), token.end(), level))
        elif word in (")", "]") and previous != r"\right":
            if opened and opened[-1][2] == level:
                start, end, _ = opened.pop()
                if r"\dfrac" in tex[end : token.start()]:
                    insert[start], insert[token.start()] = r"\left", r"\right"
        if not word.isspace():
            previous = word
    return "".join(insert.get(k, "") + c for k, c in enumerate(tex))


# what a thin space separates from a fraction or a big operator: letters,
# digits, brackets and macros that are neither operators nor spaces
_ORDINARY = (
    r"(?=[0-9A-Za-z(\[|]|\\(?!(?:cdot|times|pm|mp|quad|qquad|right|leq|geq|neq|"
    r"approx|to|in|Rightarrow|sim|equiv)(?![A-Za-z]))[A-Za-z])"
)
_BRACED = r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}"
_AIR = [
    (re.compile(rf"(\\d?frac{_BRACED}{_BRACED})\s*" + _ORDINARY), r"\1\\,"),
    # a macro in front is left alone: it may be an operator
    (re.compile(r"(\\[A-Za-z]+\s*|[0-9A-Za-z)}])(\s*)(?=\\d?frac\{)"), None),
    (
        re.compile(rf"(\\(?:sum|prod)(?:[_^]{_BRACED})*)\s*" + _ORDINARY),
        r"\1\\,",
    ),
]


def _air(tex: str) -> str:
    """The thin spaces TeX puts beside a fraction and after a sum."""
    for pattern, repl in _AIR:
        if repl is None:
            tex = pattern.sub(
                lambda m: m[0] if m[1].startswith("\\") else m[1] + r"\,", tex
            )
        else:
            tex = pattern.sub(repl, tex)
    return tex


def _rewrite(tex: str, roomy: bool = False) -> str:
    """LaTeX math -> the mathtext spelling of the same symbols."""
    tex = fractions(tex, roomy)
    for pattern, repl in _REWRITES:
        tex = pattern.sub(repl, tex)
    if r"\dfrac" not in tex:  # mathtext would shrink norm bars to their content
        tex = re.sub(r"\\(?:left|right)\s*(\\\||\\Vert(?![A-Za-z]))", r"\1", tex)
    return _stretch(_air(tex))


# --- boxes ------------------------------------------------------------------

# environment -> (left delimiter, right delimiter, column alignment, column
# gap in em)
_ENVS = {
    "pmatrix": ("(", ")", "c", 0.95),
    "bmatrix": ("[", "]", "c", 0.95),
    "Bmatrix": ("{", "}", "c", 0.95),
    "vmatrix": ("|", "|", "c", 0.95),
    "Vmatrix": ("||", "||", "c", 0.95),
    "matrix": ("", "", "c", 0.95),
    "smallmatrix": ("", "", "c", 0.6),
    "array": ("", "", "c", 0.95),
    "cases": ("{", "", "l", 1.0),
    "aligned": ("", "", "rl", 0.0),
    "align*": ("", "", "rl", 0.0),
}
_ENV = re.compile(r"\\begin\{([A-Za-z*]+)\}(\{[^{}]*\})?(.*?)\\end\{\1\}", re.S)
_ROW_SEP = re.compile(r"\\\\(?:\[[^\]]*\])?")
_CELL_SEP = re.compile(r"(?<!\\)&")
_RELATION_END = re.compile(rf"(?:{_RELATIONS})$")
_RELATION_START = re.compile(rf"\s*(?:{_RELATIONS})")


@dataclass(frozen=True)
class Piece:
    """A box drawn at (x, baseline): kind 'text', 'math', 'mono', 'group'
    (a matrix: children and delimiter paths relative to its origin) or
    'rule' (an answer line)."""

    kind: str
    text: str
    style: str
    size: float
    width: float
    ascent: float
    descent: float
    children: tuple = ()  # ((dx, dy_up, Piece), ...)
    paths: tuple = ()  # ((vertices, codes, filled, linewidth), ...)
    lift: float = 0.0  # how much too high mathtext would draw it


def text_piece(text: str, style: str, size: float, problems: list) -> Piece:
    """Plain text in one font; a character no font has is a problem."""
    missing = sorted({c for c in text if ord(c) not in charmap(style)})
    if missing:
        problems.append(f"no glyph for {''.join(missing)!r} in {text!r}")
    w, a, d = measure(text, style, size, False)
    kind = "mono" if style == "mono" else "text"
    return Piece(kind, text, style, size, w, a, d)


def _raw_piece(tex: str, size: float, why: str, problems: list) -> Piece:
    """Fallback: the TeX source in monospace, recorded as a problem."""
    problems.append(f"math drawn as raw TeX ({why}): {tex}")
    return text_piece(tex, "mono", 0.9 * size, [])


def _math_piece(tex: str, size: float, problems: list) -> Piece:
    """One mathtext formula (no environments), or the raw fallback."""
    tex = tex.strip()
    if tex[:1] in "^_":  # a script after a matrix: give it an empty base
        tex = "{}" + tex
    try:
        w, a, d = measure(tex, "serif", size, True)
    except Exception as err:  # mathtext raises ValueError or pyparsing errors
        reason = str(err).strip().splitlines()[-1] if str(err).strip() else "error"
        return _raw_piece(tex, size, reason[:80], problems)
    problems += [f"math: {m} in {tex}" for m in _measure_math(tex, size).messages]
    lift = _measure_math(tex, size).lift
    return Piece("math", tex, "serif", size, w, a, d, lift=lift)


def _delimiter(
    kind: str, x: float, top: float, bottom: float, size: float, right: bool
):
    """Paths of one delimiter in a box [x, x + width] between bottom and top
    (y upwards); returns (paths, width)."""
    height = top - bottom
    kind = {")": "(", "]": "[", "}": "{"}.get(kind, kind)
    if kind == "":
        return (), 0.0
    if kind == "(":
        width = 0.3 * size + 0.055 * height
        thick = 0.09 * size + 0.012 * height  # stroke at the middle
        end = 0.4 * thick  # stroke at the tips
        x0, x1 = x, x + width  # outer curve: bulge at x0, tips at x1 - end
        a_out = (4 * x0 - (x1 - end)) / 3  # makes the bulge reach x0
        a_in = (4 * (x0 + thick) - x1) / 3
        s = height / 3  # evenly spaced controls: a parabolic arc
        verts = [
            (x1 - end, top),
            (a_out, top - s),
            (a_out, bottom + s),
            (x1 - end, bottom),
            (x1, bottom),
            (a_in, bottom + s),
            (a_in, top - s),
            (x1, top),
            (x1 - end, top),
        ]
        codes = [Path.MOVETO] + [Path.CURVE4] * 3 + [Path.LINETO]
        codes += [Path.CURVE4] * 3 + [Path.CLOSEPOLY]
        if right:
            verts = [(2 * x + width - vx, vy) for vx, vy in verts]
        return ((tuple(verts), tuple(codes), True, 0.0),), width
    lw = 0.06 * size + 0.005 * height
    if kind == "[":
        width = 0.3 * size
        xs, xe = (x + lw / 2, x + width) if not right else (x + width - lw / 2, x)
        verts = [(xe, top), (xs, top), (xs, bottom), (xe, bottom)]
        codes = [Path.MOVETO] + [Path.LINETO] * 3
        return ((tuple(verts), tuple(codes), False, lw),), width
    if kind in ("|", "||"):
        bars = 1 if kind == "|" else 2
        width = 0.15 * size + (bars - 1) * 0.18 * size
        paths = []
        for k in range(bars):
            bx = x + 0.075 * size + k * 0.18 * size
            paths.append(
                (((bx, top), (bx, bottom)), (Path.MOVETO, Path.LINETO), False, lw)
            )
        return tuple(paths), width
    if kind == "{":
        width = 0.45 * size + 0.02 * height
        xm, xe = (x, x + width) if not right else (x + width, x)
        xc = (xm + xe) / 2
        mid = (top + bottom) / 2
        r = min(0.25 * height, 0.6 * size)
        verts = [
            (xe, top),
            (xc, top),
            (xc, top - r),
            (xc, mid + r),
            (xc, mid),
            (xm, mid),
            (xc, mid),
            (xc, mid - r),
            (xc, bottom + r),
            (xc, bottom),
            (xe, bottom),
        ]
        codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO]
        codes += [Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CURVE3]
        codes += [Path.LINETO, Path.CURVE3, Path.CURVE3]
        return ((tuple(verts), tuple(codes), False, lw),), width
    return (), 0.0


def _matrix_piece(env: str, body: str, size: float, problems: list) -> Piece:
    """A matrix environment typeset from mathtext cells and drawn delimiters."""
    left, right, align, gap_em = _ENVS[env]
    roomy = env.startswith("align")  # its cells are formulas, not entries
    rows = [r for r in _ROW_SEP.split(body)]
    if rows and not rows[-1].strip():
        rows.pop()
    grid = [
        [
            _math_piece(_rewrite(c, roomy), size, problems) if c.strip() else None
            for c in _CELL_SEP.split(r)
        ]
        for r in rows
    ]
    ncol = max((len(r) for r in grid), default=0)
    col_w = [
        max((r[j].width for r in grid if j < len(r) and r[j]), default=0.0)
        for j in range(ncol)
    ]
    strut_a, strut_d = 0.74 * size, 0.06 * size
    row_a = [max([strut_a] + [c.ascent for c in r if c]) for r in grid]
    row_d = [max([strut_d] + [c.descent for c in r if c]) for r in grid]
    row_gap, col_gap = 0.5 * size, gap_em * size
    if env == "cases" or roomy:
        row_gap = 0.6 * size  # rows of formulas, not of numbers
    total_h = sum(row_a) + sum(row_d) + row_gap * max(len(grid) - 1, 0)
    axis = _axis_height(size)
    top = axis + total_h / 2
    ext = 0.12 * size  # delimiters reach a little past the cells
    pad = 0.3 * size
    bearing = 0.08 * size  # white space outside a delimiter, as glyphs have
    paths: list = []
    lx = bearing if left else 0.0
    lp, lw_ = _delimiter(left, lx, top + ext, top - total_h - ext, size, False)
    paths += lp
    x0 = lx + lw_ + (pad if left else 0.0)
    children = []
    y = top
    for r, a, d in zip(grid, row_a, row_d, strict=True):
        y -= a
        x = x0
        for j, c in enumerate(r):
            if c is not None:
                mode = align[j % len(align)]
                if mode == "c":
                    dx = x + (col_w[j] - c.width) / 2
                elif mode == "r":
                    dx = x + col_w[j] - c.width
                else:
                    dx = x
                children.append((dx, y, c))
            x += col_w[j] + (col_gap if j < ncol - 1 else 0.0)
        y -= d + row_gap
    content_w = sum(col_w) + col_gap * max(ncol - 1, 0)
    x = x0 + content_w + (pad if right else 0.0)
    rp, rw = _delimiter(right, x, top + ext, top - total_h - ext, size, True)
    paths += rp
    return Piece(
        "group",
        env,
        "serif",
        size,
        x + rw + (bearing if right else 0.0),
        top + ext,
        total_h - top + ext,
        tuple(children),
        tuple(paths),
    )


_SCRIPT = re.compile(r"\s*([\^_])\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\\[A-Za-z]+|[^\s{}\\])")


@functools.cache
def _script_shift(size: float) -> tuple[float, float]:
    """How far mathtext raises a superscript and lowers a subscript of an
    empty base (baseline to baseline)."""
    plain = measure("x", "serif", 0.7 * size, True)
    up = measure("{}^{x}", "serif", size, True)[1] - plain[1]
    down = measure("{}_{x}", "serif", size, True)[2] - plain[2]
    return up, down


def _attached_scripts(
    scripts: list[str], base: Piece, size: float, problems: list
) -> Piece:
    """The ^ and _ scripts after a matrix, placed as TeX places them on a
    boxed base: a superscript's baseline a little below the top of the
    matrix, a subscript just under its bottom, one above the other."""
    up, down = _script_shift(size)
    children = []
    for script in scripts:
        m = _math_piece(_rewrite("{}" + script), size, problems)
        if script.startswith("^"):
            shift = max(base.ascent - 0.3 * size - up, 0.0)
        else:
            shift = -max(base.descent + 0.035 * size - down, 0.0)
        children.append((0.0, shift if m.kind == "math" else 0.0, m))
    return Piece(
        "group",
        "".join(scripts),
        "serif",
        size,
        max(c.width for _, _, c in children),
        max(max(c.ascent + dy for _, dy, c in children), 0.0),
        max(max(c.descent - dy for _, dy, c in children), 0.0),
        tuple(children),
    )


def formula(
    tex: str, size: float, problems: list, roomy: bool = False, carried: bool = False
) -> list[Piece]:
    """The pieces of one formula on one line: mathtext runs and typeset
    matrices, with the spacing TeX would put around a relation. roomy sets
    the fractions full size; carried means the line continues another one,
    so a leading plus or minus is an operator and not a sign."""
    if carried and re.match(r"\s*(?:[-+]|\\(?:pm|mp|cdot|times)(?![A-Za-z]))", tex):
        tex = "{}" + tex
    pieces: list[tuple[str, Piece]] = []

    def run(src: str) -> None:
        """Math between (or after) matrices; a script right after a matrix
        is attached to it."""
        if pieces and pieces[-1][1].text in _ENVS:
            scripts: list[str] = []
            m = _SCRIPT.match(src)
            # at most one superscript and one subscript, in either order
            while m and m.group(1) not in [sc[0] for sc in scripts]:
                scripts.append(m.group(1) + m.group(2))
                src = src[m.end() :]
                m = _SCRIPT.match(src)
            if scripts:
                base = pieces[-1][1]
                script = "".join(scripts)
                pieces.append(
                    (script, _attached_scripts(scripts, base, size, problems))
                )
        if src.strip():
            if "\\begin" in src or "\\end" in src:
                pieces.append(
                    (src, _raw_piece(src, size, "unmatched environment", problems))
                )
            else:
                math = _math_piece(_rewrite(src, roomy), size, problems)
                pieces.append((src, math))

    pos = 0
    for m in _ENV.finditer(tex):
        run(tex[pos : m.start()])
        env = m.group(1)
        if env in _ENVS and "\\begin" not in m.group(3):
            pieces.append(("", _matrix_piece(env, m.group(3), size, problems)))
        else:
            pieces.append(
                ("", _raw_piece(m.group(0), size, f"environment {env}", problems))
            )
        pos = m.end()
    run(tex[pos:])
    if not pieces:
        pieces.append((tex, _math_piece(_rewrite(tex, roomy), size, problems)))
    out = []
    for k, (src, p) in enumerate(pieces):
        if k > 0:
            prev_src, prev = pieces[k - 1]
            matrix_before, matrix_after = prev.text in _ENVS, p.text in _ENVS
            if prev.kind == "group" or p.kind == "group":
                if src[:1] in "^_" or src.lstrip()[:1] in ",.;":
                    glue = 0.03 * size
                elif matrix_before and matrix_after:
                    glue = 0.2 * size
                elif _RELATION_END.search(prev_src.rstrip()) or _RELATION_START.match(
                    src
                ):
                    # mathtext already puts about 0.19 em around a relation;
                    # this tops it up to TeX's thick space (5/18 em)
                    glue = 0.08 * size
                elif not (matrix_before or matrix_after):
                    glue = 0.0  # after a script: ordinary atoms touch
                else:
                    glue = 0.1 * size
                out.append(Piece("space", "", "serif", size, glue, 0.0, 0.0))
        out.append(p)
    return out


def width_of(pieces: Sequence[Piece]) -> float:
    """Total width of pieces set side by side."""
    return sum(p.width for p in pieces)


# --- breaking a formula -----------------------------------------------------

_AT_RELATION, _AT_SUM, _AT_COMMA, _AT_PRODUCT, _IN_BRACKETS = 0, 30, 35, 60, 120
_OPENING = {"(", "[", r"\{", r"\lbrace", r"\langle", r"\lfloor", r"\lceil"}
_CLOSING = {")", "]", r"\}", r"\rbrace", r"\rangle", r"\rfloor", r"\rceil"}
_SPACES = {r"\,", r"\;", r"\:", r"\!", r"\ ", "~"}
_IS_RELATION = re.compile(_RELATIONS)


def breakpoints(tex: str) -> list[tuple[int, int, str]]:
    """Where a formula may be broken: (position, penalty, kind) in order.

    kind is 'relation' or 'sum' or 'product' (the new line starts with that
    sign) or 'comma' (the new line starts after it). Penalty 0 is a relation
    outside all brackets, then come sums, commas and products; the same
    places inside round or square brackets cost _IN_BRACKETS more. Inside
    braces, scripts, \\left...\\right, |...| and environments there is none.
    """
    out: list[tuple[int, int, str]] = []
    soft = hard = 0  # open brackets that may, may not be broken
    bar = False
    previous = "open"  # what the last atom was: open, operator or ordinary
    pos = 0
    while pos < len(tex):
        env = _ENV.match(tex, pos)
        if env:
            pos, previous = env.end(), "ordinary"
            continue
        relation = _IS_RELATION.match(tex, pos)
        token = relation or _TOKEN.match(tex, pos)
        word, start, pos = token.group(), pos, token.end()
        extra = _IN_BRACKETS if soft else 0
        if word.isspace() or word in _SPACES:
            continue
        if relation:
            if not hard and previous != "open":
                out.append((start, _AT_RELATION + extra, "relation"))
            previous = "operator"
        elif word in (r"\quad", r"\qquad"):
            if not hard and not soft and start > 0:
                out.append((pos, _AT_RELATION, "comma"))
            previous = "open"
        elif word == "{":
            group = _argument(tex, start)
            if group is None:  # unbalanced: mathtext will complain
                return []
            pos, previous = group[1], "ordinary"
        elif word in ("^", "_"):
            group = _argument(tex, pos)
            pos = group[1] if group else pos
            previous = "ordinary"
        elif word in (r"\left", r"\right"):
            delimiter = _TOKEN.match(tex, pos)
            pos = delimiter.end() if delimiter else pos
            hard += 1 if word == r"\left" else -1
            previous = "open" if word == r"\left" else "ordinary"
        elif word in ("|", r"\|", r"\Vert", r"\vert"):
            bar = not bar
            hard += 1 if bar else -1
            previous = "open" if bar else "ordinary"
        elif word in (r"\lvert", r"\lVert", r"\rvert", r"\rVert"):
            hard += 1 if word[1] == "l" else -1
            previous = "open" if word[1] == "l" else "ordinary"
        elif word in _OPENING:
            soft += 1
            previous = "open"
        elif word in _CLOSING:
            soft = max(soft - 1, 0)
            previous = "ordinary"
        elif word in ("+", "-", "−", r"\pm", r"\mp"):
            if previous == "ordinary" and not hard:
                out.append((start, _AT_SUM + extra, "sum"))
            previous = "operator"
        elif word in (r"\cdot", r"\times", "·", "×"):
            if not hard:
                out.append((start, _AT_PRODUCT + extra, "product"))
            previous = "operator"
        elif word in (",", ";"):
            if not hard:
                out.append((pos, _AT_COMMA + extra, "comma"))
            previous = "open"
        else:
            previous = "operator" if word == "/" else "ordinary"
    return [b for b in out if tex[: b[0]].strip() and tex[b[0] :].strip()]


def _break_into_lines(
    widths: list[float], starts: list[float], penalties: list[int], avail: float
) -> list[int] | None:
    """The chunks that start a line, for the fewest lines and the best
    places; None if some chunk fits no line."""
    n = len(widths)
    best: list[tuple[float, int]] = [(0.0, -1)] + [(float("inf"), -1)] * n
    for end in range(1, n + 1):
        width = 0.0
        for first in range(end - 1, -1, -1):
            width += widths[first]
            if starts[first] + width > avail:
                if width > avail:
                    break
                continue
            cost = best[first][0] + 100 + penalties[first]
            if cost < best[end][0]:
                best[end] = (cost, first)
    if best[n][1] < 0:
        return None
    lines, end = [], n
    while end > 0:
        end = best[end][1]
        lines.append(end)
    return lines[::-1]


def display(
    tex: str, size: float, avail: float, problems: list
) -> list[tuple[float, list[Piece]]]:
    """A formula on lines of its own: [(x, pieces), ...], one entry per line.

    One line if it fits into avail. Otherwise it is broken before a relation,
    or failing that before + and - outside brackets, then at commas and
    products, and only then inside brackets; relations are aligned under the
    first one if the left-hand side is short, other continuation lines are
    indented past it. A formula with no such place shrinks to at most
    MIN_SCALE, which is a problem, as is one that is still too wide.
    """
    tex = tex.strip()
    scratch: list[str] = []
    pieces = formula(tex, size, scratch, roomy=True)
    if width_of(pieces) <= avail:
        problems += scratch
        return [(0.0, pieces)]
    breaks = breakpoints(tex)
    edges = [0, *(b[0] for b in breaks), len(tex)]
    chunks = [tex[a:b] for a, b in zip(edges, edges[1:], strict=False)]
    penalties = [0, *(b[1] for b in breaks)]

    def line(first: int, stop: int, at: float) -> list[Piece]:
        source = "".join(chunks[first:stop])
        return formula(source, at, scratch, roomy=True, carried=first > 0)

    result = []
    for scale in (1.0, 0.95, 0.9, MIN_SCALE):
        at = size * scale
        scratch.clear()
        widths = [width_of(line(k, k + 1, at)) + 0.02 * at for k in range(len(chunks))]
        relations = [k for k, b in enumerate(breaks, 1) if b[1] == _AT_RELATION]
        left = sum(widths[: relations[0]]) if relations else 0.0
        aligned = left if 0 < left <= 0.35 * avail else 2.0 * at
        for hang in dict.fromkeys((aligned, 2.0 * at)):
            starts = [0.0] + [
                hang + (0.0 if b[1] == _AT_RELATION else 1.4 * at) for b in breaks
            ]
            firsts = _break_into_lines(widths, starts, penalties, avail)
            if firsts is None and scale == MIN_SCALE and hang == 2.0 * at:
                firsts = list(range(len(chunks)))  # as good as it gets
            if firsts is None:
                continue
            scratch.clear()
            for first, stop in zip(firsts, [*firsts[1:], len(chunks)], strict=True):
                result.append((starts[first], line(first, stop, at)))
            break
        if result:
            break
    if scale < 1.0:
        problems.append(f"formula shrunk to {scale:.0%}: {tex[:120]}")
    over = max(x + width_of(p) for x, p in result) - avail
    if over > 0.01:
        problems.append(f"too wide by {over:.1f} pt: {tex[:120]}")
    problems += scratch
    return result


def fragments(tex: str) -> list[str]:
    """An inline formula cut after its relations outside brackets: where a
    line may end if it must. Set side by side the parts look like the whole."""
    cuts = [0]
    for pos, penalty, kind in breakpoints(tex):
        if kind == "relation" and penalty == _AT_RELATION:
            cuts.append(_RELATION_START.match(tex, pos).end())
    cuts = [c for k, c in enumerate(cuts) if k == 0 or tex[c:].strip()]
    return [tex[a:b] for a, b in zip(cuts, [*cuts[1:], len(tex)], strict=True)]


def ends_in_relation(tex: str) -> bool:
    """Whether a formula stops at a relation ('A =', continued in the text)."""
    return bool(_RELATION_END.search(tex.rstrip()))


_BIG = re.compile(r"\\(?:sum|prod|i?i?int|oint|begin|bigcup|bigcap)(?![A-Za-z])")
_SMALL_ENV = re.compile(r"\\begin\{smallmatrix\}")


_NUMERIC_FRACTION = re.compile(r"\\d?frac\{\s*\d+\s*\}\{\s*\d+\s*\}")


def wants_own_line(tex: str) -> bool:
    """Whether a formula is hard to read inside a line of text: it holds a
    sum, product, integral or matrix, a fraction with scripts or fractions
    in it, or it relates something to a fraction of symbols."""
    if _BIG.search(_SMALL_ENV.sub("", tex)):
        return True
    sized = fractions(tex, roomy=False)
    if r"\dfrac" in sized:
        return True
    symbolic = r"\frac" in _NUMERIC_FRACTION.sub("", sized)
    return symbolic and any(b[2] == "relation" for b in breakpoints(tex))


def has_fraction(tex: str) -> bool:
    """Whether the formula holds a stacked fraction."""
    return any(f in tex for f in _FRACTIONS)
