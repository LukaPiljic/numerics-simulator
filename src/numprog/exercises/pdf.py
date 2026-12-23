"""Printable worksheets as PDF, typeset with matplotlib alone.

The HTML worksheet needs KaTeX from a CDN and a print dialog. This module
writes the same sheet straight to PDF bytes with nothing but matplotlib, so it
is meant to work in the browser (Pyodide) too, where there is no LaTeX, no
subprocess and no network. A small layout engine reads the worksheet Markdown
(headings, paragraphs, bullet and numbered lists, **bold**, *italic*, `code`,
$...$ and $$...$$ math) and fills A4 pages: answer blanks become ruled lines,
the solutions start on a new page, and every page carries its number.

Formulas come first. $$...$$ stands centred on its own line, and so does a
$...$ that would be hard to read inside the text: a sum, an integral, a
matrix, a fraction of more than two short numbers, or anything wider than
OWN_LINE of the text. The module formula sets it and breaks it if it is too
wide. The lines of a paragraph are chosen together (as in TeX, not greedily),
with a price on every bad break: the worked solutions hold formulas as plain
Unicode text, and "δt ≤ h²/4 = 1/400" may end a line after a relation, but
hardly before one or inside a bracket. In such text X_(i+1) and h^(p+1) are
set as real scripts and a hyphen in front of a number as a minus sign.

Contents:
    worksheet_pdf       the sheet of worksheet() as PDF bytes
    typeset_markdown    worksheet Markdown -> Typeset (PDF bytes, page count
                        and the problems met: fallbacks, overflows, shrunk
                        formulas, missing glyphs)
    Typeset             result of typeset_markdown

Conventions:
    Lengths are PostScript points (1/72 inch). During layout y grows
    downwards from the top of the page; the drawing step converts to
    matplotlib's figure coordinates. Text is measured with
    matplotlib.textpath (independent of any renderer) and drawn with
    Figure.text at the baseline, so measuring and drawing agree. The
    output is deterministic: the same Markdown gives the same bytes,
    whatever style or theme is active (formula.typesetting). Pages are white
    and the ink is that of the light theme.
"""

import io
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from numprog.exercises import formula as fm
from numprog.exercises.formula import MIN_SCALE, PAPER, Piece, measure, width_of
from numprog.exercises.worksheet import _worksheet_markdown
from numprog.viz import THEMES

# --- page geometry and type ------------------------------------------------

PAGE_W, PAGE_H = 595.276, 841.89  # A4 in points
MARGIN = 56.69  # 2 cm
TEXT_W = PAGE_W - 2 * MARGIN
TOP, BOTTOM = MARGIN, PAGE_H - MARGIN
FOOTER_Y = PAGE_H - 0.55 * MARGIN

BODY = 11.0  # mathtext sets scripts and small fractions at 70 %: 7.7 pt
SIZES = {"h1": 17.0, "h2": 13.0, "h3": 11.5, "footer": 8.5}
SKIP = 1.45  # baseline skip in units of the font size
ANSWER_SKIP = 25.0  # baseline skip of ruled answer lines (room to write)
MIN_GAP = 3.5  # least white space between two lines with tall content
DISPLAY_GAP = 7.0  # white space above and below a displayed formula
KEEP_BLANK = 0.35  # a section moves to a new page if this leaves at most
# this share of the page empty; otherwise it is split
OWN_LINE = 0.6  # an inline formula wider than this share of the text, or
SHORT = 0.25  # one with fractions wider than this, is displayed

_INK = THEMES["light"]
INK, MUTED = _INK["TEXT"], _INK["TEXT_SECONDARY"]
RULE, FAINT = _INK["guide"], _INK["faint"]


@dataclass(frozen=True)
class Typeset:
    """A typeset document: the PDF (None if not rendered), its page count
    and the problems met on the way (a formula printed as raw TeX or shrunk,
    a line wider than the text, a character no font has). An empty problems
    tuple means every formula was typeset as math at full size and
    everything fits."""

    pdf: bytes | None
    pages: int
    problems: tuple[str, ...]


# --- Markdown -> words -------------------------------------------------------

_GREEK = "\u0370-\u03ff"
_SCRIPT = (
    r"(?:\((?:[^()\s]|\s[-+−]\s)*\)|\{[^{}]*\}"
    rf"|[-+−]?(?:[A-Za-z{_GREEK}]+|∞|[0-9]+(?:\.[0-9]+)?))"
)
_ENDS = rf"(?![A-Za-z0-9_^{_GREEK}]|\.[0-9])"  # else "x^1.7" could end at the 1
_INLINE = re.compile(
    r"(\$\$.+?\$\$|\$[^$]+\$|`[^`]+`|\*\*"
    r"|(?<![\w*])\*(?![\s*])[^*]+?(?<!\s)\*(?![\w*])"
    # one letter (or δt, ∇u) with _ or ^ scripts, or a ^ script after anything
    # else; names such as lbm_cavity and MPI_Cart_shift are left alone
    rf"|(?<![A-Za-z0-9_{_GREEK}])[δΔ∂∇]?[A-Za-z{_GREEK}](?:[_^]{_SCRIPT})+{_ENDS}"
    rf"|(?<=[\w)\]|])\^{_SCRIPT}{_ENDS})",
    re.S,
)
_MINUS_SIGN = re.compile(rf"(?<![\w)\]|*-])-(?=[\d.(√|∞]|[A-Za-z{_GREEK}](?![A-Za-z]))")
_MINUS_BETWEEN = re.compile(r"(?<=[\d)\]]) - (?=[\d(\[])")
# "J = $\begin{pmatrix}...": the left-hand side belongs to the formula
_SPLIT_LHS = re.compile(rf"(?<![\w$])([A-Za-z{_GREEK}])\s*=\s*\$(?=\s*\\begin)")


@dataclass
class _Word:
    """A run without spaces: pieces side by side, or a displayed formula."""

    segments: list  # (kind, text, style): kind 'text', 'math', 'code', 'display'
    space_after: bool = False
    penalty: float = 0.0  # price of ending the line after this word

    @property
    def plain(self) -> str:
        """The word as text, a formula standing for one symbol."""
        return "".join("x" if s[0] == "math" else s[1] for s in self.segments)


def _script_tex(token: str) -> str | None:
    """'x_(i+1)^2' as upright mathtext, matching the text around it; None if
    it holds something other than letters, digits and simple signs."""
    parts = re.findall(rf"[_^]{_SCRIPT}", token)
    base = token[: token.index(parts[0])]
    tex = rf"\mathrm{{{base}}}" if base else "{}"
    for part in parts:
        body = part[1:]
        if body[0] in "({" and body[-1] in ")}":
            body = body[1:-1]
        if not body.strip() or re.search(r"[\\_^$%#&{}~]", body):
            return None
        tex += part[0] + r"{\mathrm{" + body.replace(" ", "") + "}}"
    return tex


def _words(text: str, style: str = "serif") -> list[_Word]:
    """Inline Markdown -> words (a formula and the punctuation glued to it
    stay one word)."""
    words: list[_Word] = []
    current: list = []
    bold = style == "bold"

    def finish(space: bool) -> None:
        nonlocal current
        if current:
            words.append(_Word(current, space_after=space))
            current = []
        elif words and space:
            words[-1].space_after = True

    def add(kind: str, content: str, face: str) -> None:
        for part in re.split(r"(\s+)", content):
            if part.isspace():
                finish(True)
            elif part:
                current.append((kind, part, face))

    text = _SPLIT_LHS.sub(r"$\1 = ", text)
    for k, token in enumerate(_INLINE.split(text)):
        face = "bold" if bold else "serif"
        if not token:
            continue
        if k % 2 == 0:  # between the special tokens
            token = _MINUS_BETWEEN.sub(" − ", _MINUS_SIGN.sub("−", token))
            add("text", token.replace("?:", "?"), face)
        elif token == "**":
            bold = not bold
        elif token.startswith("$$"):
            if current:  # text glued to the front stays on the line before
                finish(True)
            current.append(("display", token[2:-2].strip(), "serif"))
        elif token.startswith("$"):
            current.append(("math", token[1:-1].strip(), "serif"))
        elif token.startswith("`"):
            add("code", token[1:-1], "mono")
        elif token.startswith("*"):
            add("text", token[1:-1], "italic")
        else:
            tex = None if bold else _script_tex(token)
            if tex:
                current.append(("math", tex, "serif"))
            else:
                add("text", token, face)
    finish(False)
    return words


# --- where a line of text may end --------------------------------------------

_SIGNS = re.compile(r"[=<>≤≥≈≠∈→⇒↦←≪≫]|:=|iff$")
_OPERATORS = set("+-−·×±∓/")
_LETTERS = re.compile(r"[A-Za-z]{2,}")
_UNITS = {"µs", "ms", "ns", "s", "bytes", "KiB", "MiB", "GiB", "GB", "MB", "ns/byte"}
_BEFORE_RELATION, _AFTER_RELATION, _AFTER_OPERATOR = 400.0, 60.0, 150.0
_IN_FORMULA_BRACKETS, _BETWEEN_FACTORS, _NAME_AND_NUMBER = 300.0, 250.0, 60.0
_AFTER_INLINE_RELATION = 200.0  # inside a $...$ that is set in the line
_SPLITS_FORMULA = 60.0  # from this price on a page break may not follow


def _is_math(word: _Word) -> bool:
    """Whether a word reads as part of a formula: a number, a symbol or an
    operator, not a word of the sentence."""
    if any(s[0] == "code" for s in word.segments):
        return False
    text = word.plain.strip("()[]{}.,;:?!…")
    if not text:
        return False
    if text in _OPERATORS or _SIGNS.fullmatch(text):
        return True
    if text in ("a", "A", "I") and word.segments[0][0] != "math":
        return False
    return not _LETTERS.search(
        re.sub(r"(?:cos|sin|tan|max|min|log|div|mod|Re|CFL)", "", text)
    )


def _bracket_spans(words: Sequence[_Word]) -> list[tuple[int, int]]:
    """Brackets that hold a formula (not a remark): (first, last) word."""
    spans, opened = [], []
    for k, word in enumerate(words):
        for c in word.plain:
            if c in "([{":
                opened.append(k)
            elif c in ")]}" and opened:
                first = opened.pop()
                # "diag(1," counts from the bracket on
                inside = [
                    _Word([("text", re.sub(r"^.*?[(\[{]", "", words[first].plain), "")])
                ]
                inside += words[first + 1 : k + 1]
                if first < k and sum(map(_is_math, inside)) >= 0.7 * len(inside):
                    spans.append((first, k))
    return spans


def _price_breaks(words: list[_Word]) -> None:
    """Set the penalty for ending a line after each word."""
    for a, b in zip(words, words[1:], strict=False):
        if not a.space_after:
            a.penalty = max(a.penalty, _BEFORE_RELATION)
            continue
        left, right = a.plain, b.plain
        lhs, rhs = left.strip("()[]"), right.strip("()[]")
        price = 0.0
        if a.segments[-1][0] == "math" and fm.ends_in_relation(a.segments[-1][1]):
            price = _BEFORE_RELATION
        elif _SIGNS.fullmatch(lhs):
            price = _AFTER_RELATION
        elif _SIGNS.match(rhs):
            price = _BEFORE_RELATION
        elif lhs in _OPERATORS:
            price = _AFTER_OPERATOR
        elif rhs in _OPERATORS:
            price = _BEFORE_RELATION
        elif left[-1] in ".,;:?!":
            price = 0.0
        elif rhs.strip(".,;:?!)") in _UNITS and _is_math(a):
            price = _IN_FORMULA_BRACKETS
        elif _is_math(a) and _is_math(b):
            price = _BETWEEN_FACTORS
        elif rhs[:1].isdigit() and _is_math(b):
            price = _NAME_AND_NUMBER - 1.0  # "chapter 4": prose, not a formula
        elif _is_math(b):
            price = 0.5 * _NAME_AND_NUMBER  # "node j"
        a.penalty = max(a.penalty, price)
    for first, last in _bracket_spans(words):
        for word in words[first:last]:
            word.penalty = max(word.penalty, 0.0) + _IN_FORMULA_BRACKETS


def _choose_lines(
    widths: list[float], gaps: list[float], penalties: list[float], avail: float
) -> list[int]:
    """The words that start a line, minimising the sum over the lines of the
    squared white space at the right and the penalties of the breaks."""
    n = len(widths)
    best: list[tuple[float, int]] = [(0.0, -1)] + [(float("inf"), 0)] * n
    for end in range(1, n + 1):
        width = 0.0
        for first in range(end - 1, -1, -1):
            width += widths[first] + (gaps[first] if first < end - 1 else 0.0)
            if width > avail + 0.01 and first < end - 1:
                break
            short = max(avail - width, 0.0) / avail
            if end == n:  # the last line may be short, but not one word
                white = 25.0 if first == end - 1 and first > 0 else 0.0
            else:
                white = 800.0 * short * short + penalties[end - 1]
            cost = best[first][0] + white + 1.0
            if cost < best[end][0]:
                best[end] = (cost, first)
    lines, end = [], n
    while end > 0:
        end = best[end][1]
        lines.append(end)
    return lines[::-1]


# --- lines ------------------------------------------------------------------


@dataclass
class _Line:
    """One line: pieces at x offsets, its extent around the baseline and how
    it joins the line before (baseline skip, extra space) and after."""

    items: list  # (x, Piece) with x from the left margin
    ascent: float
    descent: float
    skip: float  # wanted baseline-to-baseline distance from the line before
    space_before: float = 0.0  # extra space, dropped at the top of a page
    gap: float = MIN_GAP  # least white space above
    glue_next: bool = False  # never break the page after this line
    kind: str = "text"  # 'text', 'heading', 'display' or 'answer'
    section: int = 0
    rules: list = field(default_factory=list)  # (x0, x1, dy, colour, lw)

    @property
    def heading(self) -> bool:
        return self.kind == "heading"


def _build(
    word: _Word, size: float, problems: list, roomy: bool = False
) -> list[Piece]:
    """The pieces of one word."""
    pieces: list[Piece] = []
    for kind, text, style in word.segments:
        if kind in ("math", "display"):
            pieces += fm.formula(text, size, problems, roomy)
        elif kind == "code":
            pieces.append(fm.text_piece(text, "mono", 0.9 * size, problems))
        elif pieces and pieces[-1].kind == "text" and pieces[-1].style == style:
            merged = pieces.pop().text + text
            pieces.append(fm.text_piece(merged, style, size, problems))
        else:
            pieces.append(fm.text_piece(text, style, size, problems))
    return pieces


def _fit(word: _Word, size: float, avail: float, problems: list) -> list[Piece]:
    """A word's pieces, shrunk if wider than the line (down to MIN_SCALE)."""
    scratch: list = []
    pieces = _build(word, size, scratch)
    width = width_of(pieces)
    if width > avail + 0.01:
        text = " ".join(s[1] for s in word.segments)[:120]
        scale = max(MIN_SCALE, 0.995 * avail / width)
        scratch.append(f"shrunk to {scale:.0%}: {text}")
        pieces = _build(word, size * scale, scratch)
        over = width_of(pieces) - avail
        if over > 0.01:
            scratch.append(f"too wide by {over:.1f} pt: {text}")
    problems += scratch
    return pieces


def _loosen(words: list[_Word], size: float) -> list[_Word]:
    """Cut the long formulas of a paragraph after their relations, so that a
    line may end there."""
    out: list[_Word] = []
    for word in words:
        maths = [k for k, s in enumerate(word.segments) if s[0] == "math"]
        if len(maths) == 1:
            k = maths[0]
            parts = fm.fragments(word.segments[k][1])
            if len(parts) > 1:
                sizes = [width_of(fm.formula(p, size, [])) for p in parts]
                # no crumbs: join a part to its neighbour until both are long
                merged, widths = [parts[0]], [sizes[0]]
                for part, w in zip(parts[1:], sizes[1:], strict=True):
                    if widths[-1] < 4 * size or w < 4 * size:
                        merged[-1] += part
                        widths[-1] += w
                    else:
                        merged.append(part)
                        widths.append(w)
                parts = merged
            if len(parts) > 1 and sum(sizes) > SHORT * TEXT_W:
                before, after = word.segments[:k], word.segments[k + 1 :]
                pieces = [_Word([("math", p, "serif")]) for p in parts]
                pieces[0].segments[:0] = before
                pieces[-1].segments += after
                pieces[-1].space_after = word.space_after
                for piece in pieces[:-1]:
                    piece.penalty = _AFTER_INLINE_RELATION
                out += pieces
                continue
        out.append(word)
    return out


def _set_lines(
    words: list[_Word],
    size: float,
    indent: float,
    avail: float,
    problems: list,
    skip: float | None = None,
) -> list[_Line]:
    """Words -> lines (no displays), all breaks of the paragraph chosen
    together."""
    skip = SKIP * size if skip is None else skip
    space = {
        s: measure(" ", s, size, False)[0] for s in ("serif", "bold", "italic")
    } | {"mono": measure(" ", "mono", 0.9 * size, False)[0]}
    words = _loosen(words, size)
    # a space between two code words is a code space, any other a text space
    gaps = []
    for k, w in enumerate(words):
        style = w.segments[-1][2]
        after = words[k + 1].segments[0][2] if k + 1 < len(words) else ""
        style = "serif" if style == "mono" and after != "mono" else style
        gaps.append(space[style] if w.space_after else 0.0)
    for word in words:
        if not word.space_after and word.penalty == 0.0:
            word.penalty = _BEFORE_RELATION
    _price_breaks(words)
    built = [_fit(w, size, avail, problems) for w in words]
    starts = _choose_lines(
        [width_of(b) for b in built], gaps, [w.penalty for w in words], avail
    )
    out = []
    for first, stop in zip(starts, [*starts[1:], len(words)], strict=True):
        x, items = indent, []
        for k in range(first, stop):
            for p in built[k]:
                if p.kind != "space":
                    items.append((x, p))
                x += p.width
            x += gaps[k]
        line = _line(items, size, skip)
        line.glue_next = stop < len(words) and (
            words[stop - 1].penalty >= _SPLITS_FORMULA
        )
        out.append(line)
    return out


def _line(items: list, size: float, skip: float) -> _Line:
    ascent = max([0.78 * size] + [p.ascent for _, p in items])
    descent = max([0.24 * size] + [p.descent for _, p in items])
    return _Line(_merge(items), ascent, descent, skip)


def _merge(items: list) -> list:
    """Join neighbouring text pieces of one font into one string (fewer
    text objects in the PDF; the gap between them is a space)."""
    out: list = []
    for x, p in items:
        if out and p.kind in ("text", "mono"):
            px, prev = out[-1]
            space = measure(" ", p.style, p.size, False)[0]
            if (
                prev.kind == p.kind
                and prev.style == p.style
                and prev.size == p.size
                and abs(px + prev.width + space - x) < 0.01
            ):
                text = prev.text + " " + p.text
                width = x + p.width - px
                top, low = max(prev.ascent, p.ascent), max(prev.descent, p.descent)
                out[-1] = (px, Piece(p.kind, text, p.style, p.size, width, top, low))
                continue
        out.append((x, p))
    return out


# --- displayed formulas -------------------------------------------------------

_PUNCTUATION = re.compile(r"[.,;:!?]*")


def _own_line(word: _Word, depth: int) -> bool:
    """Whether a word of the text is a formula that goes on its own line:
    it stands alone in the sentence (only punctuation glued to it), is not
    part of a remark in brackets, and is hard to read inline or wide."""
    kinds = [s[0] for s in word.segments]
    if "display" in kinds:
        return True
    if kinds.count("math") != 1:
        return False
    k = kinds.index("math")
    tex = word.segments[k][1]
    width = width_of(fm.formula(tex, BODY, []))
    if width > 0.98 * TEXT_W - 2 * BODY:  # fits no line of a list item
        return True
    tail = "".join(s[1] for s in word.segments[1:])
    if k != 0 or not _PUNCTUATION.fullmatch(tail):
        return False
    if width > OWN_LINE * TEXT_W:
        return True
    if depth > 0:
        return False
    if fm.wants_own_line(tex):
        return True
    return fm.has_fraction(tex) and width > SHORT * TEXT_W


def _joins(shown: _Word, word: _Word, depth: int) -> bool:
    """Whether a formula goes on the line of the displayed formula before
    it: "K_1j = ..., j = 1, 2, 3." or "A = (...), b = (...)" (a comma between
    them, a relation in the second one, and room for both)."""
    kinds = [s[0] for s in word.segments]
    if kinds not in (["math"], ["math", "text"]) or shown.segments[-1][1] != ",":
        return False
    tail = "".join(s[1] for s in word.segments[1:])
    if not (tail in (".", ";", ",") or (not tail and _own_line(word, depth))):
        return False
    related = any(b[2] == "relation" for b in fm.breakpoints(word.segments[0][1]))
    return related and _shown_width(shown) + _shown_width(word) < 0.85 * TEXT_W


def _shown_width(word: _Word) -> float:
    """Width of a word whose formulas are set as a display on one line."""
    return sum(
        width_of(fm.formula(text, BODY, [], roomy=True))
        for kind, text, _ in word.segments
        if kind != "text"
    )


def _split_displays(words: list[_Word]) -> list[list[_Word]]:
    """A paragraph cut into runs of text and displayed formulas (a run of one
    word whose first segment has kind 'display')."""
    runs: list[list[_Word]] = [[]]
    depth = 0
    for word in words:
        shown = runs[-2][0] if len(runs) > 1 and not runs[-1] else None
        if shown and _joins(shown, word, depth):
            (_, tex, style), *tail = word.segments
            shown.segments += [("math", r"\quad " + tex, style), *tail]
        elif _own_line(word, depth):
            k = next(i for i, s in enumerate(word.segments) if s[0] != "text")
            if k > 0:  # text glued to the front: it ends the line before
                runs[-1].append(_Word(word.segments[:k], True))
            _, tex, style = word.segments[k]
            new = _Word([("display", tex, style), *word.segments[k + 1 :]])
            link = runs[-1][0].plain if len(runs[-1]) == 1 and len(runs) > 1 else ""
            if link in ("and", "or") and (
                _shown_width(runs[-2][0]) + _shown_width(new) < 0.8 * TEXT_W
            ):  # "A = (...) and b = (...)" on one line
                runs.pop()
                joint = rf"\quad\text{{{link}}}\quad {tex}"
                runs[-1][0].segments += [("math", joint, style), *new.segments[1:]]
                runs.append([])
            else:
                runs += [[new], []]
        else:
            runs[-1].append(word)
        for kind, text, _ in word.segments:
            if kind == "text":
                depth = max(depth + text.count("(") - text.count(")"), 0)
    return [run for run in runs if run]


def _is_display(run: list[_Word]) -> bool:
    return len(run) == 1 and run[0].segments[0][0] == "display"


def _display_lines(
    word: _Word, indent: float, avail: float, problems: list
) -> list[_Line]:
    """A displayed formula with its punctuation, centred in the column."""
    (_, tex, _), *rest = word.segments
    tail = _build(_Word(rest), BODY, problems, roomy=True) if rest else []
    lines = fm.display(tex, BODY, avail - width_of(tail), problems)
    lines[-1] = (lines[-1][0], [*lines[-1][1], *tail])
    shift = indent + (avail - max(x + width_of(p) for x, p in lines)) / 2
    out = []
    for x, pieces in lines:
        at, items = shift + x, []
        for p in pieces:
            if p.kind != "space":
                items.append((at, p))
            at += p.width
        line = _line(items, BODY, SKIP * BODY)
        line.kind, line.glue_next = "display", True
        line.gap = 0.8 * DISPLAY_GAP
        out.append(line)
    out[0].gap = DISPLAY_GAP
    return out


def _flow(text: str, indent: float, avail: float, problems: list) -> list[_Line]:
    """A paragraph: lines of text with its displayed formulas between them.
    A display keeps the line before and the line after on its page."""
    out: list[_Line] = []
    for run in _split_displays(_words(text)):
        if _is_display(run):
            if out:
                out[-1].glue_next = True
            out += _display_lines(run[0], indent, avail, problems)
        else:
            lines = _set_lines(run, BODY, indent, avail, problems)
            if out:  # below a display
                lines[0].gap = DISPLAY_GAP
            out += lines
    if out:
        out[-1].glue_next = False
    # no page break after the first or before the last line of a block
    if len(out) >= 2:
        out[0].glue_next = out[-2].glue_next = True
    return out


# --- blocks -----------------------------------------------------------------

_ANSWER = re.compile(r"^(.*?)\s*:?\s*_{3,}\s*$")


def _logical_lines(markdown: str) -> list[str]:
    """The lines, with a $$...$$ over several lines joined into one (so that
    '- 2 x' inside it is not read as a list)."""
    out: list[str] = []
    open_since: int | None = None
    for raw in markdown.splitlines():
        if open_since is not None and raw.strip():
            out[-1] += " " + raw.strip()
        else:  # an empty line ends a display that was never closed
            out.append(raw)
            open_since = None
        if out[-1].count("$$") % 2:
            open_since = len(out)
        else:
            open_since = None
    return out


def _blocks(markdown: str) -> list[tuple[str, str]]:
    """Markdown -> (kind, text): h1/h2/h3, para, bullet, number (text starts
    with 'k. '), more (a further paragraph of the list item before it),
    answer (a blank to fill in) and pagebreak."""
    blocks: list[tuple[str, str]] = []
    para: list[str] = []
    kind_of_para = "para"

    def flush() -> None:
        if para:
            blocks.append((kind_of_para, " ".join(para)))
            para.clear()

    for raw in _logical_lines(markdown):
        line = raw.strip()
        if not line:
            flush()
            continue
        if "page-break" in line and line.startswith("<"):
            flush()
            blocks.append(("pagebreak", ""))
            continue
        head = re.match(r"^(#{1,3})\s+(.*)$", line)
        item = re.match(r"^[-*+]\s+(.*)$", line)
        number = re.match(r"^(\d+)[.)]\s+(.*)$", line)
        if head:
            flush()
            blocks.append((f"h{len(head.group(1))}", head.group(2)))
        elif item:
            flush()
            answer = _ANSWER.match(item.group(1))
            blocks.append(
                ("answer", answer.group(1)) if answer else ("bullet", item.group(1))
            )
        elif number:
            flush()
            blocks.append(("number", line))
        elif para:
            para.append(line)
        else:
            in_item = blocks and blocks[-1][0] in ("bullet", "number", "more")
            inside = raw[:1].isspace() and in_item
            kind_of_para = "more" if inside else "para"
            para.append(line)
    flush()
    return blocks


def _block_lines(blocks: list[tuple[str, str]], problems: list) -> list[_Line | None]:
    """Blocks -> lines; None marks a page break."""
    out: list[_Line | None] = []
    em = BODY
    k = 0
    item_indent = 0.0  # of the last list item
    while k < len(blocks):
        kind, text = blocks[k]
        k += 1
        if kind == "pagebreak":
            out.append(None)
        elif kind in ("h1", "h2", "h3"):
            size = SIZES[kind]
            lines = _set_lines(_words(text, "bold"), size, 0.0, TEXT_W, problems)
            for ln in lines:
                ln.kind, ln.glue_next = "heading", True
                ln.skip = 1.25 * size
            lines[0].space_before = {"h1": 0.0, "h2": 14.0, "h3": 8.0}[kind]
            if kind == "h1":
                last = lines[-1]
                last.rules.append((0.0, TEXT_W, last.descent + 2.5, FAINT, 0.8))
                last.descent += 7.0
            out += lines
        elif kind == "answer":
            # a run of blanks: the labels, then rules that start in one column
            run = [text]
            while k < len(blocks) and blocks[k][0] == "answer":
                run.append(blocks[k][1])
                k += 1
            indent = 1.0 * em
            sets = [
                _set_lines(_words(t + ":"), BODY, indent, 0.5 * TEXT_W, problems)
                for t in run
            ]
            ends = [max(x + p.width for x, p in s[-1].items) for s in sets]
            column = max(ends) + 0.8 * em
            for n, (lines, end) in enumerate(zip(sets, ends, strict=True)):
                start = column if column <= 0.55 * TEXT_W else end + 0.8 * em
                stop = min(TEXT_W, start + 0.5 * TEXT_W)
                lines[-1].rules.append((start, stop, 2.0, RULE, 0.6))
                lines[0].skip = ANSWER_SKIP
                lines[0].space_before = 5.0 if n == 0 else 0.0
                for ln in lines:
                    ln.kind, ln.glue_next = "answer", True
                if n == len(sets) - 1:
                    lines[-1].glue_next = False
                if n == 0 and out and out[-1] is not None:
                    out[-1].glue_next = True  # the question stays with its blanks
                out += lines
        elif kind == "bullet":
            item_indent = indent = 1.6 * em
            lines = _flow(text, indent, TEXT_W - indent, problems)
            bullet = fm.text_piece("•", "serif", BODY, problems)
            lines[0].items.insert(0, (0.6 * em, bullet))
            lines[0].space_before = 1.0
            out += lines
        elif kind == "number":
            label, body = re.match(r"^(\S+)\s+(.*)$", text).groups()
            mark = fm.text_piece(label, "serif", BODY, problems)
            # room for "10."
            item_indent = indent = max(1.8 * em, mark.width + 0.45 * em)
            lines = _flow(body, indent, TEXT_W - indent, problems)
            lines[0].items.insert(0, (indent - 0.45 * em - mark.width, mark))
            lines[0].space_before = 4.0
            out += lines
        else:  # a paragraph; one that is all bold is a run-in heading
            indent = item_indent if kind == "more" else 0.0
            lines = _flow(text, indent, TEXT_W - indent, problems)
            run_in = text.startswith("**") and text.endswith("**")
            run_in = run_in and text.count("**") == 2
            shown = lines[0].kind == "display"
            lines[0].space_before = 0.0 if shown else 6.0
            if shown and out and out[-1] is not None:
                out[-1].glue_next = True
            if run_in:
                lines[-1].glue_next = True
            out += lines
    return out


def _keep_sections(lines: list[_Line | None]) -> None:
    """Number the sections (a heading and what follows it, up to the next
    heading or page break) and keep each heading with the next two lines."""
    section = 0
    k = 0
    while k < len(lines):
        if lines[k] is None:
            section += 1
            k += 1
            continue
        first = k == 0 or lines[k - 1] is None or not lines[k - 1].heading
        if lines[k].heading and first:
            section += 1
            j = k
            while j < len(lines) and lines[j] is not None and lines[j].heading:
                j += 1
            # the heading, its first line and (glued to that) its second
            for ln in lines[k : j + 1]:
                if ln is not None:
                    ln.glue_next = True
        lines[k].section = section
        k += 1


def _advance(prev: _Line, line: _Line) -> float:
    """Baseline-to-baseline distance from prev to line on one page."""
    return line.space_before + max(line.skip, prev.descent + line.ascent + line.gap)


# --- pages ------------------------------------------------------------------


def _place(lines: Sequence[_Line], page: list) -> list | None:
    """page plus lines set below it, or None if they do not fit."""
    out = list(page)
    for ln in lines:
        y = TOP + ln.ascent if not out else out[-1][0] + _advance(out[-1][1], ln)
        out.append((y, ln))
    return out if out[-1][0] + lines[-1].descent <= BOTTOM else None


def _paginate(
    lines: list[_Line | None], problems: list
) -> list[list[tuple[float, _Line]]]:
    """Lines -> pages of (baseline y, line).

    A section that does not fit on the rest of the page starts a new page
    if that leaves at most KEEP_BLANK of the page empty; otherwise it is
    split, but never after a line marked glue_next (unless a glued run is
    taller than a page).
    """
    pages: list[list[tuple[float, _Line]]] = [[]]
    sections: list[list[list[_Line]] | None] = []  # section -> glued runs
    run: list[_Line] = []
    for ln in lines:
        if ln is None:
            if run:
                sections[-1].append(run)
                run = []
            sections.append(None)
            continue
        if not run and (
            not sections
            or sections[-1] is None
            or sections[-1][-1][-1].section != ln.section
        ):
            sections.append([])
        run.append(ln)
        if not ln.glue_next:
            sections[-1].append(run)
            run = []
    if run:
        sections[-1].append(run)

    for section in sections:
        if section is None:
            if pages[-1]:
                pages.append([])
            continue
        whole = [ln for chunk in section for ln in chunk]
        if pages[-1]:
            placed = _place(whole, pages[-1])
            if placed is not None:
                pages[-1] = placed
                continue
            used = pages[-1][-1][0] + pages[-1][-1][1].descent
            if BOTTOM - used <= KEEP_BLANK * (BOTTOM - TOP) and _place(whole, []):
                pages.append(_place(whole, []))
                continue
        for chunk in section:
            placed = _place(chunk, pages[-1])
            if placed is None and pages[-1]:
                pages.append([])
                placed = _place(chunk, [])
            if placed is not None:
                pages[-1] = placed
                continue
            for ln in chunk:  # a glued run taller than a page
                placed = _place([ln], pages[-1])
                if placed is None and pages[-1]:
                    pages.append([])
                    placed = _place([ln], [])
                if placed is None:
                    problems.append("a line is taller than the page")
                    placed = pages[-1] + [(TOP + ln.ascent, ln)]
                pages[-1] = placed
    if not pages[-1] and len(pages) > 1:
        pages.pop()
    return pages


# --- drawing ----------------------------------------------------------------


def _fig_xy(x: float, y: float) -> tuple[float, float]:
    """Page point (y down) -> figure fraction."""
    return x / PAGE_W, 1.0 - y / PAGE_H


def _draw_piece(fig: Figure, x: float, y: float, p: Piece, color: str) -> None:
    if p.kind in ("text", "mono", "math"):
        s = f"${p.text}$" if p.kind == "math" else p.text
        fig.text(
            *_fig_xy(x, y + p.lift),
            s,
            fontproperties=fm.font(p.style, p.size),
            color=color,
            va="baseline",
            ha="left",
            parse_math=p.kind == "math",
        )
    elif p.kind == "group":
        for dx, dy, child in p.children:
            _draw_piece(fig, x + dx, y - dy, child, color)
        for verts, codes, filled, lw in p.paths:
            pts = [_fig_xy(x + vx, y - vy) for vx, vy in verts]
            patch = PathPatch(
                Path(pts, codes),
                transform=fig.transFigure,
                facecolor=color if filled else "none",
                edgecolor="none" if filled else color,
                linewidth=lw,
                capstyle="butt",
                joinstyle="miter",
            )
            fig.add_artist(patch)


def _hline(fig: Figure, x0: float, x1: float, y: float, color: str, lw: float) -> None:
    (a, b), (c, d) = _fig_xy(x0, y), _fig_xy(x1, y)
    fig.add_artist(
        Line2D([a, c], [b, d], transform=fig.transFigure, color=color, linewidth=lw)
    )


def _render(pages: list, title: str) -> bytes:
    from matplotlib.backends.backend_pdf import PdfPages

    buf = io.BytesIO()
    # fontTools warns about the zero timestamps of the embedded font subsets
    font_log = logging.getLogger("fontTools")
    level = font_log.level
    font_log.setLevel(logging.ERROR)
    try:
        metadata = {"Title": title, "Creator": "numprog", "CreationDate": None}
        with fm.typesetting(), PdfPages(buf, metadata=metadata) as pdf:
            total = len(pages)
            for n, page in enumerate(pages, start=1):
                fig = Figure(
                    figsize=(PAGE_W / 72, PAGE_H / 72),
                    dpi=72,
                    facecolor=PAPER,
                    edgecolor=PAPER,
                )
                for y, ln in page:
                    for x, p in ln.items:
                        _draw_piece(fig, MARGIN + x, y, p, INK)
                    for x0, x1, dy, color, lw in ln.rules:
                        _hline(fig, MARGIN + x0, MARGIN + x1, y + dy, color, lw)
                label = f"{n} / {total}"
                w = measure(label, "serif", SIZES["footer"], False)[0]
                fig.text(
                    *_fig_xy((PAGE_W - w) / 2, FOOTER_Y),
                    label,
                    fontproperties=fm.font("serif", SIZES["footer"]),
                    color=MUTED,
                    va="baseline",
                    parse_math=False,
                )
                pdf.savefig(fig)
    finally:
        font_log.setLevel(level)
    return buf.getvalue()


def typeset_markdown(markdown: str, *, render: bool = True) -> Typeset:
    """Typeset worksheet Markdown on A4 pages.

    Understands what the worksheets use: '#', '##' and '###' headings,
    paragraphs, '- ' bullets, '1. ' numbered steps (indented paragraphs below
    them belong to them), '- label: ____' answer blanks (drawn as rules),
    **bold**, *italic*, `code`, $...$ and $$...$$ math (with matrix
    environments) and the page-break div. With render=False only the
    layout runs (pages and problems, pdf=None), which is much faster.

    Never raises on unusual input: what cannot be typeset is drawn as
    raw text and listed in Typeset.problems.

    Cost: one text measurement per word and formula (cached), one
    matplotlib figure per page when rendering.
    """
    problems: list[str] = []
    with fm.typesetting():
        lines = _block_lines(_blocks(markdown), problems)
        _keep_sections(lines)
        pages = _paginate(lines, problems)
        for page in pages:
            for _, ln in page:
                right = max((x + p.width for x, p in ln.items), default=0.0)
                left = min((x for x, _ in ln.items), default=0.0)
                if right > TEXT_W + 0.5:
                    problems.append(f"line {right - TEXT_W:.1f} pt beyond the margin")
                if left < -0.5:
                    problems.append(f"line starts {-left:.1f} pt left of the margin")
    title = next((t for k, t in _blocks(markdown) if k == "h1"), "Worksheet")
    pdf = _render(pages, re.sub(r"[$*`]", "", title)) if render else None
    return Typeset(pdf, len(pages), tuple(dict.fromkeys(problems)))


def worksheet_pdf(chapters: Sequence[int], count: int = 6, seed: int = 0) -> bytes:
    """The worksheet of worksheet(chapters, count, seed) as PDF bytes.

    The same exercises in the same order: the questions with ruled answer
    lines, then the worked solutions on a new page, typeset on A4 with
    matplotlib alone (no LaTeX, no subprocess, no network), so that it can
    also run in the browser. The same arguments always give the same bytes,
    whatever matplotlib style is active.

    Raises:
        ValueError: for an unknown chapter, no chapter, or count < 1.

    Cost: well under a second for a sheet of six exercises.
    """
    chapters = list(chapters)  # once: an iterator would be used up
    return typeset_markdown(_worksheet_markdown(chapters, count, seed)).pdf
