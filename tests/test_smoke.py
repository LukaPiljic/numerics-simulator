"""Every module of the package imports, and every topic module has tests.

The topic modules live in one package per chapter,
numprog.part<P>.ch<NN_name>.<module>, and their tests in the mirrored folder
tests/part<P>/ch<NN_name>/test_<module>.py.

The last tests check what the package and site ship beyond the code: the
disclaimer of `numprog list` and the self-hosted fonts.
"""

import importlib
import pkgutil
import re
from pathlib import Path

import pytest

import numprog
from numprog import chapters as chs
from numprog import cli

TESTS = Path(__file__).resolve().parent
MODULES = sorted(
    m.name
    for m in pkgutil.walk_packages(numprog.__path__, prefix="numprog.")
    if m.name != "numprog.__main__" and not m.name.endswith(".__main__")
)
# topic modules: numprog.part<P>.ch<NN_name>.<module>, private ones excluded
TOPIC_MODULES = [
    m
    for m in MODULES
    if m.startswith("numprog.part")
    and m.count(".") == 3
    and not m.rsplit(".", 1)[1].startswith("_")
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)


def test_every_chapter_has_its_package_and_nothing_else_is_there() -> None:
    for part in chs.PARTS:
        package = importlib.import_module(f"numprog.part{part}")
        found = {m.name for m in pkgutil.iter_modules(package.__path__)}
        expected = {f"ch{c.slug}" for c in chs.by_part(part)}
        assert found == expected, part
        assert package.__all__ == sorted(expected), part


@pytest.mark.parametrize("name", TOPIC_MODULES)
def test_topic_module_has_a_test_file_in_the_mirrored_folder(name: str) -> None:
    _, part, chapter, module = name.split(".")
    assert (TESTS / part / chapter / f"test_{module}.py").is_file()


def test_tests_mirror_the_package() -> None:
    # no test file without a module next to it in the package
    for test in TESTS.glob("part[0-9]/ch*/test_*.py"):
        module = test.stem.removeprefix("test_")
        source = Path(numprog.__file__).parent / test.relative_to(TESTS).parent
        assert (source / f"{module}.py").is_file(), test


def test_chapter_packages_list_exactly_their_modules() -> None:
    for c in chs.CHAPTERS:
        package = importlib.import_module(f"numprog.{c.package}")
        found = {
            m.name
            for m in pkgutil.iter_modules(package.__path__)
            if not m.name.startswith("_")
        }
        assert set(package.__all__) == found, c.slug
        # every module of a chapter's package is one of the chapter's topics
        assert {f"{c.package}.{m}" for m in found} <= set(c.modules), c.slug


def test_numprog_list_says_what_the_course_numbers_are(capsys) -> None:
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "[IN" in out  # course numbers in brackets
    assert (
        "In brackets: TUM courses with overlapping topics (unofficial project)" in out
    )
    assert cli.main(["info", "17"]) == 0
    assert "(TUM module numbers)" in capsys.readouterr().out


@pytest.mark.skipif(chs.repo_root() is None, reason="needs web/ and notebooks/")
def test_fonts_are_served_with_the_site_not_from_a_font_service() -> None:
    root = chs.repo_root()
    sources = [
        root / "notebooks" / "numerics.css",
        root / "notebooks" / "chrome.html",
        *sorted((root / "web").glob("*.html")),
        *sorted((root / "web").glob("*.css")),
        *sorted((root / "web").glob("*.js")),
    ]
    for path in sources:
        text = path.read_text()
        assert "fonts.googleapis" not in text and "fonts.gstatic" not in text, path
    # every face the notebook theme and the site load is there, for each part
    # (marimo copies the public/ folder next to a notebook into its export)
    theme = (root / "notebooks" / "numerics.css").read_text()
    faces = re.findall(r'url\("public/(fonts/[^"]+\.woff2)"\)', theme)
    site = re.findall(
        r'url\("(fonts/[^"]+\.woff2)"\)', (root / "web/fonts.css").read_text()
    )
    assert faces and sorted(faces) == sorted(site)
    for part in chs.PARTS:
        public = root / "notebooks" / f"part{part}" / "public"
        for face in faces:
            assert (public / face).is_file(), (part, face)
        # each font ships with its licence
        assert len(list((public / "fonts").glob("OFL-*.txt"))) == 3, part
    for page in ("index.html", "part.html"):
        assert 'href="fonts.css"' in (root / "web" / page).read_text(), page
