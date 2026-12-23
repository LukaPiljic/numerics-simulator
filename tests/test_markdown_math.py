"""Math in the notebooks' Markdown must survive marimo's Markdown renderer.

A formula that the renderer does not recognise is shown as raw text with its
dollar signs, which looks broken but raises no error, so nothing else catches
it. The three ways it happened before:

1. A ``$$`` display block over several lines glued to the paragraph around
   it. It needs a blank line before and after, otherwise it is rendered
   inline with stray ``$``. (A one-line ``$$...$$`` inside a paragraph is
   fine.)
2. A line inside a ``$$`` block that starts with ``- `` or ``+ ``: Markdown
   reads it as a list item and the formula falls apart.
3. Inline math that starts or ends with a space, e.g. ``$A = $`` followed by
   an interpolated matrix: the closing ``$`` must follow a non-space.

The check reads the Markdown statically: every ``mo.md(...)`` string in the
notebooks and every string in the exercise generators (their questions are
shown with ``mo.md``). In f-strings each ``{...}`` counts as plain text.
"""

import ast
import re
import textwrap
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted((ROOT / "notebooks").glob("part[0-9]/[0-9]*.py"))
EXERCISES = sorted((ROOT / "src" / "numprog" / "exercises").glob("*.py"))

PLACEHOLDER = "X"  # stands in for each {...} of an f-string
FENCE = re.compile(r"^```.*?^```", re.M | re.S)
INLINE_CODE = re.compile(r"`[^`\n]*`")
LIST_MARKER = re.compile(r"^([-+*>]\s|\d+[.)]\s|#)")
SINGLE_DOLLAR = re.compile(r"(?<![\\$])\$(?!\$)")


def _string_value(node: ast.expr) -> str | None:
    """Text of a string literal or f-string, with PLACEHOLDER for each field."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            part.value if isinstance(part, ast.Constant) else PLACEHOLDER
            for part in node.values
        )
    return None


def _markdown_strings(path: Path, *, only_mo_md: bool) -> Iterator[tuple[int, str]]:
    """(line, text) of each Markdown string in a file."""
    tree = ast.parse(path.read_text(), filename=str(path))
    in_fstring = {
        id(part)
        for node in ast.walk(tree)
        if isinstance(node, ast.JoinedStr)
        for part in node.values
    }
    for node in ast.walk(tree):
        if only_mo_md:
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "md"
                and node.args
            ):
                continue
            node = node.args[0]
        elif id(node) in in_fstring:
            continue  # already checked as part of its f-string
        text = _string_value(node)
        if text is not None and "$" in text:
            yield node.lineno, textwrap.dedent(text)


def _blank_out(match: re.Match[str]) -> str:
    """Replace code by spaces, keeping the line breaks (and so line numbers)."""
    return re.sub(r"[^\n]", " ", match.group())


def math_problems(markdown: str) -> list[tuple[int, str]]:
    """(line index, description) of every formula that will not render."""
    text = INLINE_CODE.sub(_blank_out, FENCE.sub(_blank_out, markdown))
    lines = text.split("\n")
    problems = []
    outside = list(lines)  # display blocks blanked out, for the inline check
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped.startswith("$$"):
            i += 1
            continue
        # a display block runs from this line to the one ending in $$
        start = i
        if not (stripped.endswith("$$") and len(stripped) >= 4):
            i += 1
            while i < len(lines) and not lines[i].rstrip().endswith("$$"):
                i += 1
        end = min(i, len(lines) - 1)
        formula = stripped[:40]
        if end > start and start > 0 and lines[start - 1].strip():
            problems.append((start, f"no blank line before $$ block: {formula}"))
        if end > start and end + 1 < len(lines) and lines[end + 1].strip():
            problems.append((end, f"no blank line after $$ block: {formula}"))
        for k in range(start + 1, end + 1):
            if LIST_MARKER.match(lines[k].strip()):
                problems.append(
                    (k, f"line in $$ block starts like a list item: {lines[k].strip()}")
                )
        outside[start : end + 1] = [""] * (end + 1 - start)
        i = end + 1
    joined = "\n".join(outside)
    for paragraph in re.finditer(r"(?:[^\n]|\n(?!\s*\n))+", joined):
        cut = [m.start() for m in SINGLE_DOLLAR.finditer(paragraph.group())]
        for a, b in zip(cut[::2], cut[1::2], strict=False):
            inner = paragraph.group()[a + 1 : b]
            if inner != inner.strip():
                line = joined.count("\n", 0, paragraph.start() + a)
                problems.append(
                    (line, f"inline math starts or ends with a space: ${inner}$")
                )
    return problems


@pytest.mark.parametrize("path", NOTEBOOKS + EXERCISES, ids=lambda p: p.stem)
def test_markdown_math_renders(path: Path) -> None:
    found = [
        f"{path.name}:{line + offset}: {problem}"
        for line, text in _markdown_strings(path, only_mo_md=path in NOTEBOOKS)
        for offset, problem in math_problems(text)
    ]
    assert not found, "\n".join(found)


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        ("Text\n\n$$x\n  = 1$$\n\nmore", 0),
        ("Text:\n$$x\n  = 1$$\n\nmore", 1),  # glued above
        ("Text\n\n$$x\n  = 1$$\nmore", 1),  # glued below
        ("Text:\n$$x = 1$$\nmore", 0),  # one line inside a paragraph is fine
        ("Text\n\n$$a\n  - b$$\n\nmore", 1),  # list item inside
        ("Text\n\n$$a -\n  b$$\n\nmore", 0),
        ("for $A = $ X and $b = X$", 1),
        ("for $A =$ X and $b = X$", 0),
        ("costs $5 and $6", 1),  # reads as math "5 and ", worth a look
        ("code `$ uv run` and $x$", 0),
    ],
)
def test_math_problems_detects_known_failures(markdown: str, expected: int) -> None:
    assert len(math_problems(markdown)) == expected
