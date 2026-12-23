"""The `numprog` command: find, open, test and practise a chapter.

    numprog list                 all chapters, grouped by part and section
    numprog list --part 3        only part 3
    numprog info 17              modules, tests, exercises, notebook, website
    numprog open 17              open the notebook in marimo (editable)
    numprog open 17 --app        open it as an app, code hidden
    numprog test 17              run the chapter's tests (and --notebook)
    numprog worksheet 17 9 -n 6  printable practice sheet (Markdown or HTML)
    numprog coverage             catalogue topic codes and the chapters covering them

Run it with `uv run numprog ...` in the repository (or `python -m numprog`).
`open` and `test` need a repository checkout with the dev dependencies
(marimo, pytest); the other commands work from an installed wheel too.
"""

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence

from numprog import chapters as chs

# what the chapter arguments accept
_NUMBER = "2.6, or the number of its file (17)"


def _number(text: str) -> int:
    try:
        return chs.parse_number(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"no chapter {text} (numprog list shows them)"
        ) from None


def _chapter(number: int) -> chs.Chapter:
    try:
        return chs.get(number)
    except KeyError as err:
        raise SystemExit(f"numprog: {err.args[0]}") from None


def _exercise_names(number: int) -> list[str]:
    from numprog import exercises

    return exercises.names(number) if number in exercises.GENERATORS else []


def cmd_list(args: argparse.Namespace) -> int:
    """numprog list: the chapters by part and section, with course numbers."""
    parts = [args.part] if args.part else list(chs.PARTS)
    for part in parts:
        print(f"\n{chs.PARTS[part]}")
        chapters = chs.by_part(part)
        # a part with one section is named after it: no heading
        several = len({ch.section for ch in chapters}) > 1
        section = None
        for ch in chapters:
            if several and ch.section != section:
                section = ch.section
                print(f"  {section}")
            courses = f"  [{', '.join(ch.courses)}]" if ch.courses else ""
            print(f"    {chs.position(ch)}  {ch.title}{courses}")
    if any(ch.courses for part in parts for ch in chs.by_part(part)):
        print("\nIn brackets: TUM courses with overlapping topics (unofficial project)")
    print("\nOpen one with: numprog open <number>   (or numprog info <number>)")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    """numprog info N: modules, tests, practice, notebook and web link of chapter N."""
    ch = _chapter(args.chapter)
    print(f"Chapter {chs.position(ch)}: {ch.title}")
    part = chs.PARTS[ch.part]
    named = part.endswith(ch.section)  # the section is the part's theme
    print(f"  part      {part}" + ("" if named else f" / {ch.section}"))
    print(f"  notebook  {ch.notebook}")
    print(f"  website   {ch.url}")
    print(f"  modules   {', '.join('numprog.' + m for m in ch.modules)}")
    if ch.courses:
        print(f"  courses   {', '.join(ch.courses)}  (TUM module numbers)")
    if chs.repo_root() is not None:
        tests = [str(p.relative_to(chs.repo_root())) for p in chs.chapter_tests(ch)]
        print(f"  tests     {', '.join(tests) or '(shared test files)'}")
    names = _exercise_names(ch.number)
    if names:
        print("  practice  " + "\n            ".join(names))
    return 0


def _run(cmd: list[str]) -> int:
    print("$ " + " ".join(cmd), flush=True)
    try:
        return subprocess.call(cmd, cwd=chs.repo_root())
    except FileNotFoundError as err:  # pragma: no cover - interpreter missing
        raise SystemExit(f"numprog: {err}") from None


def cmd_open(args: argparse.Namespace) -> int:
    """numprog open N: open chapter N's notebook in marimo (edit or app mode)."""
    ch = _chapter(args.chapter)
    try:
        path = chs.notebook_path(ch)
    except FileNotFoundError as err:
        raise SystemExit(f"numprog: {err}") from None
    mode = "run" if args.app else "edit"
    cmd = [sys.executable, "-m", "marimo", mode, str(path)]
    if args.dry_run:
        print(" ".join(cmd))
        return 0
    return _run(cmd)


def cmd_test(args: argparse.Namespace) -> int:
    """numprog test N: run the tests of chapter N's modules (and its notebook)."""
    ch = _chapter(args.chapter)
    try:
        tests = [str(p) for p in chs.chapter_tests(ch)]
    except FileNotFoundError as err:
        raise SystemExit(f"numprog: {err}") from None
    cmds = [[sys.executable, "-m", "pytest", "-q", *tests]]
    if args.notebook:
        nb_test = str(chs.repo_root() / "tests" / "test_notebooks.py")
        cmds.append(
            [sys.executable, "-m", "pytest", "-q", "-m", "notebooks", nb_test,
             "-k", ch.slug]
        )  # fmt: skip
    if args.dry_run:
        for cmd in cmds:
            print(" ".join(cmd))
        return 0
    return max(_run(cmd) for cmd in cmds)


def cmd_worksheet(args: argparse.Namespace) -> int:
    """numprog worksheet N ...: print a practice sheet (see numprog.exercises)."""
    from numprog import exercises

    argv = []
    for number in args.chapters:
        argv += ["--chapter", str(_chapter(number).number)]
    argv += ["--count", str(args.count), "--seed", str(args.seed)]
    argv += ["--format", args.fmt]
    if args.output:
        argv += ["-o", args.output]
    exercises.main(argv)
    return 0


def cmd_coverage(args: argparse.Namespace) -> int:
    """numprog coverage: every catalogue code with its chapters, then the gaps."""
    cov = chs.coverage()
    print("Catalogue topic codes and the chapters that cover them\n")
    for code, numbers in cov.items():
        if numbers:
            where = ", ".join(chs.position(chs.get(n)) for n in numbers)
        elif code in chs.ELSEWHERE:
            where = f"- (in {chs.ELSEWHERE[code]})"
        elif code in chs.OPEN:
            where = f"- (open, task {chs.OPEN[code]})"
        else:
            where = "- (not planned)"
        print(f"  {code:<4} {where}")
    covered = sum(1 for numbers in cov.values() if numbers)
    print(f"\n{covered} of {len(cov)} codes covered here.")
    print(f"\nOpen ({len(chs.OPEN)}): codes nobody covers yet")
    for code, task in chs.OPEN.items():
        print(f"  {code:<4} task {task}")
    print(f"\nNot planned ({len(chs.NOT_PLANNED)}):")
    for code, reason in chs.NOT_PLANNED.items():
        print(f"  {code:<4} {reason}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The argument parser with one subcommand per cmd_* function."""
    parser = argparse.ArgumentParser(
        prog="numprog",
        description="Numerics Simulator: list, open, test and practise the chapters.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="list the chapters by part")
    p.add_argument("--part", type=int, choices=tuple(chs.PARTS))
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("info", help="what a chapter contains and where it lives")
    p.add_argument("chapter", type=_number, help=_NUMBER)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("open", help="open a chapter's notebook in marimo")
    p.add_argument("chapter", type=_number, help=_NUMBER)
    p.add_argument("--app", action="store_true", help="app mode, code hidden")
    p.add_argument("--dry-run", action="store_true", help="only print the command")
    p.set_defaults(func=cmd_open)

    p = sub.add_parser("test", help="run the tests of a chapter's modules")
    p.add_argument("chapter", type=_number, help=_NUMBER)
    p.add_argument(
        "--notebook", action="store_true", help="also run the notebook as a script"
    )
    p.add_argument("--dry-run", action="store_true", help="only print the command")
    p.set_defaults(func=cmd_test)

    p = sub.add_parser("worksheet", help="print a practice worksheet")
    p.add_argument("chapters", type=_number, nargs="+", help=_NUMBER)
    p.add_argument("-n", "--count", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--format",
        choices=("markdown", "html", "pdf"),
        default="markdown",
        dest="fmt",
        help="pdf needs -o",
    )
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_worksheet)

    p = sub.add_parser("coverage", help="which chapters cover each catalogue code")
    p.set_defaults(func=cmd_coverage)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse argv (default sys.argv[1:]), run the subcommand, return its exit code."""
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except BrokenPipeError:
        # The reader closed the pipe early (`numprog list | head`): stop
        # quietly. Point stdout at devnull so the interpreter's final flush
        # does not raise again (see the Python docs on SIGPIPE).
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1


if __name__ == "__main__":
    sys.exit(main())
