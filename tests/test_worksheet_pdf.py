"""Tests for numprog.exercises.pdf and .formula (worksheets typeset as PDF).

The renderer must cope with every exercise the generators produce, so the
main check lays out each generator's exercise alone over many seeds and asks
for no problems at all: no formula printed as raw TeX or shrunk, nothing wider
than the text, no character without a glyph. The other tests look at the
layout itself: where formulas stand, where they are broken, how large their
smallest parts are, and what a page break may separate.
"""

import re
import subprocess
import sys
import time
import warnings
from collections.abc import Iterator
from pathlib import Path

import matplotlib as mpl
import pytest

from numprog import exercises as ex
from numprog import viz
from numprog.exercises import formula as fm
from numprog.exercises import pdf
from numprog.exercises.worksheet import _PAGE_BREAK, _worksheet_markdown

ALL = [
    (name, gen) for chapter in ex.GENERATORS.values() for name, gen in chapter.items()
]
CHAPTERS = list(ex.GENERATORS)
SEEDS = range(20)
READABLE = 7.5  # points; smaller print is hard to read on paper


def _pages(data: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page\b", data))


def _alone(e: ex.Exercise) -> str:
    """One exercise as a worksheet section: question, blanks, solution."""
    blanks = "\n".join(f"- {f.label}: ______________" for f in e.fields)
    return (
        f"## Exercise 1: {e.title}\n\n{e.question}\n\n{blanks}\n\n"
        f"{e.solution_markdown()}\n"
    )


def _layout(markdown: str) -> list[list[tuple[float, pdf._Line]]]:
    """The pages of a text: (baseline, line) from top to bottom."""
    problems: list[str] = []
    with fm.typesetting():
        lines = pdf._block_lines(pdf._blocks(markdown), problems)
        pdf._keep_sections(lines)
        pages = pdf._paginate(lines, problems)
    assert problems == []
    return pages


def _lines(markdown: str) -> list[pdf._Line]:
    return [line for page in _layout(markdown) for _, line in page]


def _text(line: pdf._Line) -> str:
    """The source of a line: text as it stands, formulas as mathtext."""
    return " ".join(p.text for _, p in line.items)


def _runs(pieces) -> Iterator[fm.Piece]:
    """All pieces, those inside matrices included."""
    for p in pieces:
        yield p
        yield from _runs(child for _, _, child in p.children)


def _extent(line: pdf._Line) -> tuple[float, float]:
    return line.items[0][0], max(x + p.width for x, p in line.items)


# --- whole documents ----------------------------------------------------------


def test_worksheet_pdf_is_a_deterministic_pdf_with_a_solution_page() -> None:
    chapters = CHAPTERS[:2]
    data = pdf.worksheet_pdf(chapters, count=6, seed=1)
    assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")
    assert _pages(data) >= 2
    assert data == pdf.worksheet_pdf(chapters, count=6, seed=1)
    assert data != pdf.worksheet_pdf(chapters, count=6, seed=2)
    assert b"CreationDate" not in data
    typeset = pdf.typeset_markdown(_worksheet_markdown(chapters, 6, 1))
    assert typeset.pdf == data and typeset.pages == _pages(data)
    assert typeset.problems == ()


def test_solutions_start_on_a_new_page() -> None:
    markdown = _worksheet_markdown([14, 16], 6, 3)
    head, tail = markdown.split(_PAGE_BREAK)
    pages = [
        pdf.typeset_markdown(m, render=False).pages for m in (markdown, head, tail)
    ]
    assert pages[0] == pages[1] + pages[2]
    first = _layout(markdown)[pages[1]][0][1]
    assert first.heading and _text(first) == "Solutions"


def test_worksheet_pdf_validates_like_worksheet() -> None:
    with pytest.raises(ValueError, match="chapter"):
        pdf.worksheet_pdf([99])
    with pytest.raises(ValueError, match="count"):
        pdf.worksheet_pdf(CHAPTERS[:1], count=0)


def test_chapters_may_be_any_iterable() -> None:
    data = pdf.worksheet_pdf(iter([9, 14]), count=2, seed=3)
    assert data == pdf.worksheet_pdf([9, 14], count=2, seed=3)


def test_the_notebook_theme_does_not_change_the_pdf() -> None:
    reference = pdf.worksheet_pdf([14], count=2, seed=0)
    with mpl.rc_context():
        try:
            for theme in ("dark", "auto"):
                viz.setup_style(theme)
                assert pdf.worksheet_pdf([14], count=2, seed=0) == reference, theme
        finally:
            viz.setup_style("light")


def test_rc_params_are_left_alone() -> None:
    keys = ("pdf.fonttype", "mathtext.fontset", "figure.facecolor", "font.family")
    before = {k: mpl.rcParams[k] for k in keys}
    pdf.worksheet_pdf([14], count=2, seed=0)
    assert {k: mpl.rcParams[k] for k in before} == before


def test_a_six_exercise_sheet_does_not_take_minutes() -> None:
    # about 1 to 2 s alone; on a machine that runs the whole suite in parallel
    # it can be several times that, so the bound only catches a blow-up
    pdf.worksheet_pdf([15], count=6, seed=11)  # warm the font caches
    start = time.process_time()  # CPU time: robust against a busy machine
    pdf.worksheet_pdf([14, 16], count=6, seed=12)
    assert time.process_time() - start < 15.0


def test_nothing_that_the_browser_lacks_is_imported() -> None:
    """Pyodide has no threads, no subprocesses and no files to write."""
    for module in (pdf, fm):
        imported = re.findall(
            r"^\s*(?:import|from) (\w+)", Path(module.__file__).read_text(), re.M
        )
        assert set(imported) <= {
            "collections", "contextlib", "dataclasses", "functools", "io",
            "logging", "matplotlib", "numprog", "re", "warnings",
        }  # fmt: skip


# --- every exercise -----------------------------------------------------------


@pytest.mark.parametrize(("name", "gen"), ALL, ids=[n for n, _ in ALL])
def test_every_generator_typesets_without_problems(name, gen) -> None:
    for seed in SEEDS:
        result = pdf.typeset_markdown(_alone(gen(seed)), render=False)
        assert result.problems == (), (name, seed, result.problems)
        assert result.pdf is None and result.pages >= 1


@pytest.mark.parametrize("chapter", CHAPTERS)
def test_full_worksheets_of_every_chapter(chapter) -> None:
    for seed in (0, 5, 19):
        markdown = _worksheet_markdown([chapter], 10, seed)
        result = pdf.typeset_markdown(markdown, render=False)
        assert result.problems == (), (chapter, seed, result.problems)
        assert result.pages >= 2


@pytest.mark.parametrize("chapter", CHAPTERS)
def test_no_formula_of_a_chapter_is_in_tiny_print(chapter) -> None:
    for name, gen in ex.GENERATORS[chapter].items():
        for seed in range(3):
            for line in _lines(_alone(gen(seed))):
                for p in _runs(p for _, p in line.items):
                    if p.kind == "math":
                        with fm.typesetting():
                            # mathtext scales the root sign itself to its
                            # radicand, whose own glyphs are checked
                            sizes = [
                                s
                                for glyph, s in fm.glyph_sizes(p.text, p.size)
                                if glyph != 0x221A
                            ]
                        assert min(sizes) >= READABLE, (name, seed, p.text)


def test_bold_text_has_no_modifier_letters() -> None:
    """DejaVu Serif Bold draws the superscript letter ᵀ (U+1D40) as an S, so
    a heading 'LDLᵀ' prints as 'LDLˢ'. Bold text (exercise titles in the
    headings, **...** in the texts) writes such scripts as $^T$ instead."""
    modifier = re.compile("[\u1d2c-\u1d6a]")
    bold = re.compile(r"\*\*(.+?)\*\*")
    for name, gen in ALL:
        for seed in range(3):
            e = gen(seed)
            assert not modifier.search(e.title), (name, e.title)
            for text in (e.question, *e.steps, e.solution_markdown()):
                for span in bold.findall(text):
                    assert not modifier.search(span), (name, seed, span)


# --- what cannot be typeset ---------------------------------------------------


def test_a_missing_glyph_is_reported_without_a_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = pdf.typeset_markdown("A sign \u4e2d with no glyph, and $x$.")
        in_math = pdf.typeset_markdown("A sign $x + \u4e2d$ inside a formula.")
    assert result.pdf.startswith(b"%PDF-") and in_math.pdf.startswith(b"%PDF-")
    assert any("no glyph" in problem for problem in result.problems)
    assert any("glyph" in problem for problem in in_math.problems)


def test_math_fallbacks_and_overflow_are_reported_not_raised() -> None:
    markdown = (
        "# Title\n\nBroken $\\frac{1}{$ and $\\begin{tabular}{c}x\\end{tabular}$.\n\n"
        "Wide $" + "x" * 150 + "$ and $$\\frac{" + "y" * 150 + "}{2}$$\n\n"
        "$$ never closed\n\nThe next paragraph.\n"
    )
    result = pdf.typeset_markdown(markdown)
    assert result.pdf.startswith(b"%PDF-")
    text = " ".join(result.problems)
    assert "raw TeX" in text and "tabular" in text
    assert text.count("too wide") >= 2 and "shrunk to 85%" in text


def test_numbered_steps_stay_inside_the_margins() -> None:
    steps = "\n\n".join(f"{k}. Step number {k} of a long list." for k in range(1, 13))
    assert pdf.typeset_markdown(steps, render=False).problems == ()


# --- macros and matrices ------------------------------------------------------


def test_unsupported_macros_and_matrices_become_mathtext() -> None:
    markdown = (
        "Here $A = \\begin{pmatrix}\\tfrac12 & -1 \\\\ 0 & 2\\end{pmatrix}"
        "\\begin{bmatrix}1 \\\\ 2\\end{bmatrix}^T$, $x \\le \\lVert y \\rVert$, "
        "$\\operatorname{sign}(a) \\ge 0$, $(k - m) \\bmod 4$ and "
        "$f = \\begin{cases} 1 & x \\ge 0 \\\\ 0 & x < 0 \\end{cases}$.\n\n"
        "$$\\begin{aligned} a &= b \\\\ &= \\frac{c}{d} \\end{aligned}$$\n"
    )
    assert pdf.typeset_markdown(markdown).problems == ()


def test_unbraced_arguments_and_labelled_braces_become_mathtext() -> None:
    markdown = (
        "$\\frac\\pi2 + \\frac\\alpha{x} + \\frac{a}b + \\sqrt\\pi$, "
        "$\\underbrace{a + \\dots + a}_{n} = \\overbrace{b + b}^2$.\n"
    )
    assert pdf.typeset_markdown(markdown, render=False).problems == ()


def test_scripts_after_a_matrix_sit_at_its_corners() -> None:
    size = pdf.BODY
    with fm.typesetting():
        pieces = fm.formula(
            "\\begin{pmatrix}1 \\\\ 2 \\\\ 3\\end{pmatrix}^T_k x", size, []
        )
    matrix, glue, scripts = pieces[:3]
    assert matrix.text == "pmatrix" and glue.kind == "space"
    (_, up, sup), (_, down, sub) = scripts.children
    # the superscript reaches a little above the matrix, as in TeX; the
    # subscript hangs just below it
    assert matrix.ascent < up + sup.ascent < matrix.ascent + 0.5 * size
    assert matrix.descent <= sub.descent - down < matrix.descent + 0.5 * size
    assert scripts.width < size


def test_a_relation_after_a_matrix_gets_no_extra_gap() -> None:
    size = pdf.BODY
    with fm.typesetting():
        pieces = fm.formula(
            "\\begin{vmatrix}1 & 2 \\\\ 3 & 4\\end{vmatrix} = -2", size, []
        )
    gaps = [p.width for p in pieces if p.kind == "space"]
    assert len(gaps) == 1 and gaps[0] < 0.1 * size  # mathtext spaces the '='


@pytest.mark.parametrize("tex", ["x", "C_4", "q = 0", "\\dfrac{1}{2}", "y^{n+1}"])
def test_formulas_stand_on_the_baseline_of_the_text(tex) -> None:
    """mathtext hangs a formula from a box rounded up to whole points; lift
    must undo exactly that, or formulas float above the words beside them."""
    with fm.typesetting():
        (piece,) = fm.formula(tex, pdf.BODY, [])
        glyphs = fm._T2P.mathtext_parser.parse(
            f"${piece.text}$", 72, fm.font("serif", pdf.BODY)
        ).glyphs
    assert 0 <= piece.lift < 1
    heights = [float(g[-1]) for g in glyphs]
    if "frac" in tex:  # numerator above, denominator below
        assert max(heights) - piece.lift > 3 and min(heights) - piece.lift < -3
    else:
        assert heights[0] == pytest.approx(piece.lift, abs=1e-6)


# --- the size of fractions ----------------------------------------------------


@pytest.mark.parametrize(
    "markdown",
    [
        "Half: $\\frac12$ and $\\tfrac{3}{4}$, a symbol $\\frac{h}{2}$.",
        "Scripts ($\\frac{h^2}{x_i}$ in a remark) and $\\frac{1}{1 + \\frac{1}{2}}$.",
        "$$\\frac{1}{1 + \\frac{a}{b}} + e^{\\frac{x}{2}} + \\sqrt{\\frac{a}{b}}$$",
        "$\\begin{pmatrix} \\frac12 & \\frac{h^2}{4} \\end{pmatrix}$",
        "$$\\left(\\frac{\\frac{a}{b}}{\\frac{c}{d}}\\right)^2 = "
        "\\sum_{k=0}^{n} \\frac{1}{k!}$$",
    ],
)
def test_fractions_are_never_smaller_than_readable(markdown) -> None:
    for line in _lines(markdown):
        for p in _runs(p for _, p in line.items):
            if p.kind == "math":
                with fm.typesetting():
                    sizes = [size for _, size in fm.glyph_sizes(p.text, p.size)]
                assert min(sizes) >= READABLE, (p.text, sizes)


@pytest.mark.parametrize(
    ("tex", "expected"),
    [
        ("e^{-\\frac{x^2}{2}}", "e^{-{x^{2}/2}}"),
        ("e^{\\frac{x}{2h}}", "e^{{x/(2h)}}"),
        ("2^{\\frac{a+b}{\\sigma_i}}", "2^{{(a+b)/\\sigma_{i}}}"),
    ],
)
def test_a_fraction_in_a_script_keeps_its_meaning_with_a_slash(tex, expected) -> None:
    assert fm.fractions(tex, roomy=True) == expected


def test_displayed_fractions_are_full_size_and_brackets_grow() -> None:
    with fm.typesetting():
        (small,) = fm.formula("(\\frac{a}{b})", pdf.BODY, [])
        (large,) = fm.formula("(\\frac{a}{b})", pdf.BODY, [], roomy=True)
        sizes = {size for _, size in fm.glyph_sizes(large.text, pdf.BODY)}
    assert "\\left(" in large.text and "\\right)" in large.text
    assert "\\left" not in small.text
    assert pdf.BODY in sizes and large.ascent > 1.2 * small.ascent


# --- displayed formulas -------------------------------------------------------


def test_a_display_stands_centred_on_its_own_line_with_air() -> None:
    for markdown in (
        "Text before $$a = \\sum_{k=1}^{n} \\frac{b_k}{2}$$ and after.",
        "Text before\n\n$$\na\n= \\sum_{k=1}^{n} \\frac{b_k}{2}\n$$\n\nand after.",
    ):
        ((y0, before), (y1, shown), (y2, after)) = _layout(markdown)[0]
        assert [ln.kind for ln in (before, shown, after)] == ["text", "display", "text"]
        left, right = _extent(shown)
        assert left == pytest.approx(pdf.TEXT_W - right, abs=0.01) and left > 100
        assert y1 - y0 - before.descent - shown.ascent >= pdf.DISPLAY_GAP - 0.01
        assert y2 - y1 - shown.descent - after.ascent >= pdf.DISPLAY_GAP - 0.01


def test_a_line_of_a_display_is_not_read_as_a_list() -> None:
    lines = _lines("Sum\n\n$$\na = b\n+ c\n- d\n$$\n\nEnd.")
    assert [ln.kind for ln in lines] == ["text", "display", "text"]
    assert "•" not in " ".join(map(_text, lines))


@pytest.mark.parametrize(
    "tex",
    [
        "x = \\sum_i a_i",
        "F = \\int_0^1 f\\,dx",
        "\\lambda = 1 + \\frac{\\delta t}{\\tau}",
        "A = \\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}",
        "y_{n+2} - \\tfrac43 y_{n+1} + \\tfrac13 y_n = \\tfrac23 h f(t_{n+2}, y_{n+2})",
        "a_1 + a_2 + a_3 + a_4 + a_5 + a_6 + a_7 + a_8 + a_9 + b_1 + b_2 + b_3 + b_4",
    ],
)
def test_formulas_that_are_hard_to_read_inline_are_displayed(tex) -> None:
    lines = _lines(f"Compute ${tex}$, where the rest is known.")
    assert [ln.kind for ln in lines] == ["text", "display", "text"]
    assert lines[1].items[-1][1].text == ","  # its punctuation goes with it
    assert _text(lines[2]) == "where the rest is known."


def test_short_formulas_and_remarks_stay_in_the_line() -> None:
    for text in (
        "The rule $y' = \\frac12 y$ is short.",
        "Compute it ($C_0 = \\sum \\alpha_j$) and go on.",
        "Take $h = 1/4$ and $\\frac{h}{2}$.",
        "An $\\begin{smallmatrix} 1 & 0 \\end{smallmatrix}$ row.",
    ):
        (line,) = _lines(text)
        assert line.kind == "text"


def test_a_left_hand_side_outside_the_dollars_joins_its_matrix() -> None:
    lines = _lines(r"It is J = $\begin{pmatrix}1 & 0 \\ 0 & 1\end{pmatrix}$. Next.")
    assert [_text(ln) for ln in (lines[0], lines[2])] == ["It is", "Next."]
    assert _text(lines[1]).startswith("J =")


def test_a_condition_and_a_second_matrix_share_the_line() -> None:
    lines = _lines("With $K_j = \\int_T f_j\\,dx$, $j = 1, 2, 3$. Then go on.")
    assert [ln.kind for ln in lines] == ["text", "display", "text"]
    assert "j = 1, 2, 3" in _text(lines[1])
    matrix = "\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}"
    lines = _lines(f"Take $a = {matrix}$ and $b = {matrix}$ here.")
    assert [ln.kind for ln in lines] == ["text", "display", "text"]


def test_an_indented_paragraph_belongs_to_its_step() -> None:
    lines = _lines("1. A step\n\n   $$a = \\frac{b}{c}$$\n\n   goes on here.\n")
    start = lines[0].items[1][0]  # after the "1."
    assert lines[1].kind == "display"
    assert lines[2].items[0][0] == pytest.approx(start)


# --- breaking formulas --------------------------------------------------------


def _broken(tex: str, avail: float) -> tuple[list[tuple[float, str]], list[str]]:
    problems: list[str] = []
    with fm.typesetting():
        lines = fm.display(tex, pdf.BODY, avail, problems)
        for x, pieces in lines:
            if not any("too wide" in p for p in problems):
                assert x + fm.width_of(pieces) <= avail + 0.01
    return [(x, "".join(p.text for p in pieces)) for x, pieces in lines], problems


def test_a_wide_formula_breaks_before_a_relation_and_aligns() -> None:
    lines, problems = _broken(
        "x = a_1 + a_2 + a_3 + a_4 = b_1 + b_2 + b_3 + b_4 \\approx c_1 + c_2", 130.0
    )
    assert problems == [] and len(lines) == 3
    assert [t.lstrip()[:2] for _, t in lines[1:]] == ["= ", "\\a"]
    assert lines[1][0] == lines[2][0] > 0  # under the first relation
    with fm.typesetting():
        assert lines[1][0] == pytest.approx(
            fm.width_of(fm.formula("x ", pdf.BODY, [])), abs=0.5
        )


def test_without_a_relation_it_breaks_before_a_sum_outside_brackets() -> None:
    lines, problems = _broken("(a + b + c + d) + (e + f + g + h) - (i + j + k)", 130.0)
    assert problems == [] and len(lines) >= 2
    for _, text in lines[1:]:
        assert re.match(r"\{\}\s*[-+]", text)  # an operator, not a sign
        assert text.count("(") == text.count(")")


def test_brackets_are_broken_before_anything_shrinks() -> None:
    inside = ", ".join(f"x_{{{k}}}" for k in range(30))
    lines, problems = _broken(f"f({inside})", 200.0)
    assert problems == [] and len(lines) >= 3


def test_shrinking_is_the_last_resort_and_reported() -> None:
    with fm.typesetting():
        width = fm.width_of(fm.formula("x" * 40, pdf.BODY, []))
    lines, problems = _broken("x" * 40, 0.92 * width)
    assert len(lines) == 1 and problems and "shrunk to 90%" in problems[0]
    lines, problems = _broken("x" * 40, 0.5 * width)
    text = " ".join(problems)
    assert "shrunk to 85%" in text and "too wide" in text


@pytest.mark.parametrize(
    ("tex", "expected"),
    [
        ("a = b + c", ["= b", "+ c"]),
        ("a = -b", ["= -b"]),  # a sign is no place to break
        ("a_{i=1} + \\frac{b + c}{d}", ["+ \\frac"]),
        ("\\left(a + b\\right) - |c + d|", ["- |c"]),
        ("\\begin{pmatrix} a = b \\end{pmatrix} \\le c", ["\\le c"]),
    ],
)
def test_breakpoints_are_outside_braces_bars_and_environments(tex, expected) -> None:
    found = [tex[pos:] for pos, _, _ in fm.breakpoints(tex)]
    assert len(found) == len(expected)
    for rest, start in zip(found, expected, strict=True):
        assert rest.startswith(start)


# --- formulas in plain text ---------------------------------------------------


@pytest.mark.parametrize("filler", range(0, 60, 3))
def test_plain_text_formulas_break_only_in_good_places(filler) -> None:
    """The break moves through the formula as the text before it grows."""
    formula = "Δt = (1/(2p + 1)) h/|a| = 1/7 · (1/40)/(1/2) = 1/140"
    text = "It is " + "so " * filler + formula + " for every element of the mesh."
    lines = [_text(ln) for ln in _lines(text)]
    for a, b in zip(lines, lines[1:], strict=False):
        assert a.count("(") == a.count(")"), (a, b)  # not inside a bracket
        assert not re.match(r"[=·+/]", b), (a, b)  # a sign ends a line
        assert not a.endswith(("Δt", "1)) ")), (a, b)


def test_units_stay_with_their_numbers() -> None:
    for filler in range(0, 40):
        text = "a " + "so " * filler + "message takes 125 µs and costs 8 bytes."
        lines = [_text(ln) for ln in _lines(text)]
        assert not any(b.startswith(("µs", "bytes")) for b in lines[1:])


def test_plain_scripts_are_set_as_scripts_and_names_left_alone() -> None:
    (line,) = _lines("The y_(n+1) and λ_max, h^(p+1) with T_∞ and δt_max².")
    math = [p.text for _, p in line.items if p.kind == "math"]
    assert len(math) == 5 and all("_{" in t or "^{" in t for t in math)
    (line,) = _lines("Call MPI_Cart_shift or lbm_cavity with dg_cfl_limit.")
    assert [p.kind for _, p in line.items] == ["text"]


@pytest.mark.parametrize(
    ("text", "script"),
    [
        ("like (p + 1)^1.7/h here", "1.7"),
        ("like (p + 1)^-1.7 here.", "-1.7"),
        ("like n^2/3 here", "2"),
        ("ends in n^2.", "2"),
        ("the 4^12 cells", "12"),
    ],
)
def test_a_plain_exponent_is_taken_whole_and_no_further(text, script) -> None:
    (line,) = _lines(text)
    (math,) = [p.text for _, p in line.items if p.kind == "math"]
    assert math.replace("{-}", "-").endswith(f"^{{\\mathrm{{{script}}}}}")


@pytest.mark.parametrize("text", ["x^2y", "a_b_c1.", "K_1j", "f_i.5"])
def test_ambiguous_plain_scripts_are_left_as_they_are(text) -> None:
    (line,) = _lines(f"Here {text} stands.")
    assert not any(p.kind == "math" and "1" in p.text for _, p in line.items)
    shown = re.sub(r"\\mathrm|[{} ]", "", _text(line))
    assert text in shown


def test_a_hyphen_before_a_number_is_a_minus_sign() -> None:
    (line,) = _lines("The range -2 to (-1, -x) of a 5-point stencil, x-axis: -1/4.")
    assert _text(line) == "The range −2 to (−1, −x) of a 5-point stencil, x-axis: −1/4."


# --- page breaks --------------------------------------------------------------

_EXERCISE = """## Exercise 1: A title

A question with the formula $x = \\sum_{k=1}^{n} \\frac{a_k}{k!}$, which goes on for
a while so that the text below the formula fills more than one line of the
page, and then asks for the answer.

- first answer: ______________
- second answer: ______________

1. A step with a long formula $$p = a_1 + a_2 + a_3 + a_4 + a_5 + a_6 + a_7 + a_8 + a_9
= b_1 + b_2 + b_3 + b_4 + b_5 + b_6 + b_7 + b_8 + b_9 + b_{10} = 1$$ on two lines.

**Answers**

- first answer: **1**
"""


@pytest.mark.parametrize("start", range(5))
def test_page_breaks_keep_together_what_belongs_together(start) -> None:
    """The exercise slides down the page line by line, so the page boundary
    meets every place in it."""
    met = set()
    for n in range(start, 45, 5):
        filler = "\n\n".join(["Filler."] * n)
        pages = _layout(filler + "\n\n" + _EXERCISE)
        for page, following in zip(pages, pages[1:], strict=False):
            last, first = page[-1][1], following[0][1]
            met.add((last.kind, first.kind))
            assert not last.heading  # a heading keeps its first lines
            assert "display" not in (last.kind, first.kind)
            assert first.kind != "answer"  # nor the blanks of a question
            assert _text(last) != "Answers"
    assert met  # some page did end inside or before the exercise


@pytest.mark.parametrize("chapter", CHAPTERS)
def test_page_breaks_of_real_sheets(chapter) -> None:
    for seed in range(4):
        pages = _layout(_worksheet_markdown([chapter], 12, seed))
        assert len(pages) >= 2
        for page, following in zip(pages, pages[1:], strict=False):
            last, first = page[-1][1], following[0][1]
            assert not last.heading and not last.glue_next
            assert first.kind != "answer" and first.kind != "display"


def test_importing_the_exercises_does_not_load_matplotlib() -> None:
    code = (
        "import sys, numprog.exercises as ex; "
        "print('matplotlib' in sys.modules, callable(ex.worksheet_pdf), "
        "'matplotlib' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["False", "True", "True"]


def test_command_line_writes_a_pdf(tmp_path) -> None:
    target = tmp_path / "sheet.pdf"
    cmd = [sys.executable, "-m", "numprog.exercises", "--chapter", "9"]
    subprocess.run(
        [*cmd, "--count", "3", "--format", "pdf", "-o", str(target)], check=True
    )
    data = target.read_bytes()
    assert data.startswith(b"%PDF-") and _pages(data) >= 2
    assert data == ex.worksheet_pdf([9], count=3, seed=0)
    missing = subprocess.run([*cmd, "--format", "pdf"], capture_output=True, text=True)
    assert missing.returncode != 0 and "-o" in missing.stderr


def test_command_line_reports_an_unwritable_file(tmp_path) -> None:
    cmd = [sys.executable, "-m", "numprog.exercises", "--chapter", "9"]
    for fmt in ("pdf", "markdown"):
        target = tmp_path / "missing" / "sheet.out"
        proc = subprocess.run(
            [*cmd, "--format", fmt, "-o", str(target)], capture_output=True, text=True
        )
        assert proc.returncode == 1, fmt
        assert proc.stderr.startswith("python -m numprog.exercises: cannot write")


def test_worksheet_points_to_the_pdf_function() -> None:
    with pytest.raises(ValueError, match="worksheet_pdf"):
        ex.worksheet([9], fmt="pdf")
