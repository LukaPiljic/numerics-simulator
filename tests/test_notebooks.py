"""Consistency checks between notebooks and the package build."""

import os
import re
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import marimo
import pytest

ROOT = Path(__file__).resolve().parent.parent
WHEEL_PATTERN = re.compile(r"numprog-([\w.]+)-py3-none-any\.whl")
NOTEBOOKS = sorted((ROOT / "notebooks").glob("part[0-9]/[0-9]*.py"))


def test_notebook_wheel_names_match_package_version() -> None:
    # The browser version installs numprog from a wheel with a hard-coded name;
    # after a version bump in pyproject.toml the notebooks must be updated too.
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    # (the landing page gets its wheel name from numprog.__version__ when it is
    # rendered, see scripts/build_landing.py)
    for path in NOTEBOOKS:
        for found in WHEEL_PATTERN.findall(path.read_text()):
            assert found == version, f"{path.name}: wheel {found} != {version}"


def test_package_version_matches_pyproject() -> None:
    import numprog

    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert numprog.__version__ == version


def test_every_chapter_loads_the_theme_and_the_page_chrome() -> None:
    # CONVENTIONS.md: App(css_file="../numerics.css",
    # html_head_file="../chrome.html"); marimo only logs a missing file, so
    # the back link and the contents would silently disappear from the site
    assert len(NOTEBOOKS) == 13
    for nb in NOTEBOOKS:
        app_call = re.search(r"app = marimo\.App\((.*?)\n\)", nb.read_text(), re.S)
        assert app_call, nb.name
        args = app_call.group(1)
        assert 'css_file="../numerics.css"' in args, nb.name
        assert 'html_head_file="../chrome.html"' in args, nb.name
    chrome = (ROOT / "notebooks" / "chrome.html").read_text()
    assert 'class="nx-back" href="../"' in chrome  # site/<name>/ -> site/
    assert "MutationObserver" in chrome and "localStorage" in chrome
    # links to the chapters of earlier projects and to the next project
    assert "data.earlier" in chrome and "siteHref(part.next.href)" in chrome
    # the number on a chapter link is the reading position, not the file's
    assert 'c.label.replace("Chapter ", "")' in chrome


def test_every_chapter_opens_with_its_contents() -> None:
    # CONVENTIONS.md, notebook rule 2: title, intro, "In this chapter"
    for nb in NOTEBOOKS:
        text = nb.read_text()
        start = text.index("    # Chapter ")
        # everything before section 1; a figure may split the text into cells
        intro = text[start : re.search(r"^    ## 1\. ", text, re.M).start()]
        assert intro.count("**In this chapter**") == 1, nb.name
        points = re.findall(r"^    - ", intro, re.M)
        assert 4 <= len(points) <= 5, nb.name
        assert "    - practice exercises with checked answers at the end." in intro
        assert "*Move the sliders and change the inputs, all plots" in intro, nb.name


def test_every_chapter_shows_its_code_in_an_implementation_section() -> None:
    for nb in NOTEBOOKS:
        text = nb.read_text()
        assert len(re.findall(r"^    ## \d+\. Implementation$", text, re.M)) == 1, (
            nb.name
        )
        cell = text[text.index(". Implementation\n") :].split("@app.cell")[0]
        assert "mo.accordion(" in cell and "inspect.getsource" in cell, nb.name
        assert "All algorithms are implemented from scratch" in cell, nb.name
        # the folders it names exist, the chapter's own first
        folders = re.findall(r"`((?:src|tests)/[^`]+/)`", cell)
        assert folders[0].split("/")[-2].startswith(f"ch{nb.stem[:2]}_"), nb.name
        assert all((ROOT / folder).is_dir() for folder in folders), nb.name
        assert "mo.ui.tabs(" not in text, nb.name
        # the sections count up without a gap or a repeat
        numbers = [int(n) for n in re.findall(r'(?:^    |")## (\d+)\. ', text, re.M)]
        assert numbers == list(range(1, len(numbers) + 1)), nb.name


def _estimated_lines(paragraph: str) -> int:
    """Roughly how many lines a paragraph takes on the page (about 66
    characters each; a computed number counts as five)."""
    text = re.sub(r"\]\([^)]*\)", "]", " ".join(paragraph.split()))
    text = re.sub(r"\{[^{}]*\}", "12345", text)
    text = re.sub(r"\\[a-zA-Z]+", "x", text)
    return len(textwrap.wrap(re.sub(r"[${}*`]", "", text), 66))


def test_paragraphs_stay_short() -> None:
    # CONVENTIONS.md: at most 8 lines on the page. The estimate from the
    # source is off by a line or two, so this only catches clear cases.
    long = []
    for nb in NOTEBOOKS:
        for block in re.findall(r'"""(.*?)"""', nb.read_text(), re.S):
            for paragraph in re.split(r"\n\s*\n|\n\s*(?:[-*]|\d+\.) ", block):
                if re.match(r"\s*(#|\||\$\$|```|<)", paragraph):
                    continue
                if _estimated_lines(paragraph) > 8:
                    long.append(f"{nb.name}: {' '.join(paragraph.split())[:60]}")
    assert not long, long


@pytest.mark.notebooks
@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_runs_as_script(notebook: Path) -> None:
    # Running a marimo notebook as a script executes every cell and exits with
    # an error if one of them raises, so an API change in src/ cannot silently
    # break a notebook. Slow, hence opt-in; CI runs it in parallel with
    # pytest-xdist (pytest -m notebooks -n auto).
    # NUMPROG_FAST=1 (set in CI) lets heavy notebooks shrink their runs
    env = {**os.environ, "MPLBACKEND": "Agg"}
    result = subprocess.run(
        [sys.executable, str(notebook)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-3000:]


def test_every_chapter_has_a_pdf_worksheet_button_that_can_read_the_seed() -> None:
    # marimo refuses to read practice_new.value on the click if the button is
    # made in the cell that makes practice_new, so it needs its own cell
    for nb in NOTEBOOKS:
        cells = nb.read_text().split("@app.cell")
        buttons = [c for c in cells if "exercises.worksheet_pdf(" in c]
        assert len(buttons) == 1, nb.name
        assert f"worksheet_pdf([{int(nb.name[:2])}]," in buttons[0], nb.name
        assert "practice_new = " not in buttons[0], nb.name


def test_chapters_of_the_follow_up_project_are_named_as_such() -> None:
    """Chapters 21 to 29 are not in this repository: a reader must not look
    for them here."""
    for nb in NOTEBOOKS:
        text = " ".join(nb.read_text().split())
        for ref in re.finditer(r"[Cc]h(?:apters?|\.) (2[1-9])\b", text):
            around = text[max(ref.start() - 60, 0) : ref.end() + 60]
            assert "follow-up project" in around, f"{nb.name}: {ref.group()}"


def test_the_pdf_waits_for_the_chapter_and_keeps_punctuation_with_formulas() -> None:
    chrome = (ROOT / "notebooks" / "chrome.html").read_text()
    assert "large-spinner" in chrome and "loading-indicator" in chrome
    assert "joinFormulas(document)" in chrome
    # both marks are marimo's: fail here if an update renames them
    bundle = Path(marimo.__file__).parent / "_static" / "assets"
    code = "".join(p.read_text(errors="ignore") for p in bundle.glob("*.js"))
    assert "large-spinner" in code and "loading-indicator" in code
