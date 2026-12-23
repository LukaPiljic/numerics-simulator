"""This project is self-contained: docs/COPIED.md lists every module copied from
an earlier project, and nothing imports a module that is not here."""

import ast
import re
from pathlib import Path

from numprog import chapters as chs

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "numprog"


def _listed() -> list[str]:
    """The modules named in the table of docs/COPIED.md, e.g.
    "part1/ch05_odes/ode.py"."""
    text = (ROOT / "docs" / "COPIED.md").read_text()
    return re.findall(r"^\| `(part\d/ch\d\d_\w+/\w+\.py)` \|", text, re.M)


def test_copied_modules_are_exactly_the_listed_ones() -> None:
    found = [
        str(p.relative_to(PACKAGE))
        for p in PACKAGE.glob("part*/ch*/*.py")
        if int(p.parts[-3][4:]) not in chs.PARTS and p.name != "__init__.py"
    ]
    assert found and sorted(found) == sorted(_listed())


def _numprog_imports(path: Path) -> set[str]:
    """Dotted names of numprog.part<P> packages and modules a file imports."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            base = node.module
            names.add(base)
            if base.count(".") < 3:  # from <part or chapter package> import <name>
                names |= {f"{base}.{a.name}" for a in node.names}
    return {n for n in names if re.match(r"numprog\.part\d", n)}


def test_every_import_resolves_inside_this_repository() -> None:
    files = [
        p
        for folder in ("src", "notebooks", "tests", "scripts", "benchmarks")
        for p in (ROOT / folder).rglob("*.py")
    ]
    checked = 0
    for path in files:
        for name in _numprog_imports(path):
            target = ROOT / "src" / Path(*name.split("."))
            assert (
                target.with_suffix(".py").is_file()
                or (target / "__init__.py").is_file()
            ), f"{path.relative_to(ROOT)} imports {name}"
            checked += 1
    assert checked > 100
