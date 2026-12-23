"""The table of contents: every chapter, its part, notebook, modules and tests.

Parts 2 and 3 of the numerics course: simulating PDEs, and the trees,
particles and parallel machines that make large simulations fast.
numerics-explorer (Part 1, chapters 1-8) comes before it, and
numerics-predictor (Parts 4 and 5) after it.

    Part 2   simulating PDEs: Capstone I (9), then 14, 15, 13, 16, 17, 30
    Part 3   trees, particles and parallel machines: 11, 12, 31, 19, 18, 20

These file numbers are shared by all projects of the course and never change
(they are the URLs). Readers see the position on the learning path instead,
2.1 to 2.7 and 3.1 to 3.6 (position). The learning path is the order of CHAPTERS: a
chapter comes after every chapter it imports, in its own part or an earlier
one, which tests/test_chapters.py checks.

The chapters of the earlier projects are listed in EARLIER, so that the
website and the command line can name them and link to them. Their modules
that this project needs are copied into numprog.part1
(docs/COPIED.md); there is no dependency on another repository.

This module is the single source of truth for the command line
(`numprog list`, `numprog open 17`, see numprog.cli) and for the tests that
keep the README, the website and the notebook folders consistent.

Contents:
    data        Chapter, CHAPTERS, PARTS, PART_INTROS, SECTIONS
    projects    EarlierChapter, EARLIER, PROJECTS, NEXT_PROJECT
    coverage    CATALOGUE_CODES, ELSEWHERE, NOT_PLANNED, OPEN, coverage
    lookup      get, find, by_part, position, parse_number, repo_root,
                notebook_path, chapter_tests

Conventions:
    - A chapter's slug is the notebook file name without .py, which is also
      its URL on the website: SITE_URL + slug + "/".
    - Notebooks live in notebooks/part2/ and notebooks/part3/, the code in
      numprog.part2 and numprog.part3, the tests in tests/part2/ and tests/part3/.
    - courses lists TUM course numbers only; the project is unofficial and
      contains no course material.
    - codes lists the topic codes of the curriculum catalogue (A1 ... Q11)
      that a chapter covers fully or in part. Every
      catalogue code is covered here, covered by another project of the
      course (ELSEWHERE), OPEN (planned) or NOT_PLANNED
      (with a reason); tests/test_chapters.py checks this.
"""

from dataclasses import dataclass
from pathlib import Path

SITE_URL = "https://lukapiljic.github.io/numerics-simulator/"

PARTS = {
    2: "Part 2 · Simulating PDEs",
    3: "Part 3 · Trees, particles and parallel machines",
}
# what each part is for (on its page and on the landing page)
PART_INTROS = {
    2: "Part 1's integrators, linear solvers and quadrature rules turn into "
    "methods for problems that evolve in time, conserve a quantity or settle "
    "into an equilibrium.",
    3: "The data structures and machine models that keep a large simulation "
    "local, fast and spread over many processors.",
}
# the sections in display order; a part with more than one section (one with a
# capstone) shows them as headings
SECTIONS = (
    "Capstone I",
    "Simulating PDEs",
    "Trees, particles and parallel machines",
)


@dataclass(frozen=True)
class Chapter:
    """One chapter = one notebook.

    Attributes:
        number: chapter number, unique across the projects of the course.
        slug: notebook name without .py, e.g. "17_flow".
        title: short title.
        part: a key of PARTS.
        section: one of SECTIONS (the theme of the part or a capstone).
        topics: the modules the chapter is about. A plain name ("flow") is a
            module of the chapter's own package (numprog.part2.ch17_flow.flow);
            "ch06_iterative_methods.sparse" is a module that another chapter
            introduced and this one builds on. Each module has its tests in
            the mirrored folder (tests/part2/ch17_flow/test_flow.py) or in a
            shared file.
        courses: TUM course numbers whose topics the chapter covers.
        codes: catalogue topic codes (see CATALOGUE_CODES) that the chapter
            covers, fully or in part.
    """

    number: int
    slug: str
    title: str
    part: int
    section: str
    topics: tuple[str, ...]
    courses: tuple[str, ...] = ()
    codes: tuple[str, ...] = ()

    @property
    def url(self) -> str:
        return f"{SITE_URL}{self.slug}/"

    @property
    def notebook(self) -> str:
        """Path of the notebook relative to the repository root."""
        return f"notebooks/part{self.part}/{self.slug}.py"

    @property
    def package(self) -> str:
        """The chapter's package relative to numprog, e.g. "part2.ch17_flow"."""
        return f"part{self.part}.ch{self.slug}"

    @property
    def modules(self) -> tuple[str, ...]:
        """The topics as module paths relative to numprog.

        "ch06_iterative_methods.sparse" in chapter 18 becomes
        "part1.ch06_iterative_methods.sparse".
        """
        paths = []
        for topic in self.topics:
            if "." in topic:
                package, name = topic.split(".")
                owner = find(int(package[2:4]))
                assert package == f"ch{owner.slug}", topic
                paths.append(f"{owner.package}.{name}")
            else:
                paths.append(f"{self.package}.{topic}")
        return tuple(paths)


@dataclass(frozen=True)
class EarlierChapter:
    """A chapter of an earlier project that this one builds on.

    Its notebook lives in that project; only the modules needed here are
    copied into this package (docs/COPIED.md).
    """

    number: int
    slug: str
    title: str
    part: int
    project: str

    @property
    def url(self) -> str:
        return f"{PROJECTS[self.project]}{self.slug}/"

    @property
    def package(self) -> str:
        return f"part{self.part}.ch{self.slug}"


# the earlier projects of the course and their websites
PROJECTS = {
    "numerics-explorer": "https://lukapiljic.github.io/numerics-explorer/",
}
# the project that continues after the last part (name, address), if any: the
# button under "Where next?" on the landing page, the link after Part 3 and
# after its last chapter. None until the next project is public.
NEXT_PROJECT: tuple[str, str] | None = None

_X = "numerics-explorer"

EARLIER: tuple[EarlierChapter, ...] = (
    EarlierChapter(1, "01_floating_point",
                   "Floating point, condition, stability", 1, _X),
    EarlierChapter(2, "02_interpolation",
                   "Interpolation, least squares, FFT", 1, _X),
    EarlierChapter(3, "03_quadrature",
                   "Quadrature", 1, _X),
    EarlierChapter(4, "04_direct_solvers",
                   "Direct solvers", 1, _X),
    EarlierChapter(5, "05_odes",
                   "Ordinary differential equations", 1, _X),
    EarlierChapter(6, "06_iterative_methods",
                   "Iterative methods", 1, _X),
    EarlierChapter(7, "07_eigenvalues",
                   "Symmetric eigenvalue problem", 1, _X),
    EarlierChapter(8, "08_hardware",
                   "Hardware-aware numerics", 1, _X),
)  # fmt: skip

_CAP, _PDE, _MACHINES = SECTIONS

CHAPTERS: tuple[Chapter, ...] = (
    # number, slug, title,
    #     part, section, modules (see Chapter.topics), courses,
    #     codes (catalogue topic codes, see CATALOGUE_CODES)
    # The order is the learning path (by_part follows it): within a
    # part, a chapter comes after the chapters it imports.
    # Part 2 · Simulating PDEs
    Chapter(9, "09_heat_equation", "Capstone: the heat equation",
            2, _CAP, ("heat",),
            ("IN0019", "IN2005", "IN2182"),
            ("G3", "J1", "J2")),
    Chapter(14, "14_time_integration", "Time integration II",
            2, _PDE, ("time_integration", "wave"),
            ("IN2387", "IN2182", "MA3306"),
            ("I2", "I3", "I5", "J1", "J2")),
    Chapter(15, "15_finite_volumes", "Conservation laws and finite volumes",
            2, _PDE, ("conservation", "systems"),
            ("IN2387", "IN2311", "IN2010", "MA3306"),
            ("J2", "J4")),
    Chapter(13, "13_modelling", "Modelling and simulation",
            2, _PDE, ("models",),
            ("IN2010",),
            ("I6",)),
    Chapter(16, "16_finite_elements", "Finite elements",
            2, _PDE, ("fem", "fem_p2", "elasticity"),
            ("IN2001", "IN2002", "IN2398", "MA3306", "MA3303"),
            ("J3",)),
    Chapter(17, "17_flow", "Incompressible flow and turbulence",
            2, _PDE, ("flow", "lbm"),
            ("IN2311", "IN2398", "IN2182", "IN2298"),
            ("G3", "J6", "J7")),
    Chapter(30, "30_dg_spectral",
            "Discontinuous Galerkin and spectral collocation",
            2, _PDE,
            ("dg", "spectral_collocation", "ch15_finite_volumes.conservation"),
            ("MA5343", "IN4280", "MW2453", "IN2387", "MA5090"),
            ("J5", "J6")),
    # Part 3 · Trees, particles and parallel machines
    Chapter(11, "11_space_filling_curves",
            "Space-filling curves, trees and partitioning",
            3, _MACHINES, ("ch08_hardware.sfc", "partition", "sierpinski"),
            ("IN2001", "IN2398"),
            ("K1", "K2", "K3")),
    Chapter(12, "12_particles", "Particles: molecular dynamics and N-body",
            3, _MACHINES, ("particles", "pic"),
            ("IN2002", "IN2398", "IN2141"),
            ("G4", "J8")),
    Chapter(31, "31_fast_summation",
            "Fast summation: FMM and hierarchical matrices",
            3, _MACHINES, ("fast_summation", "ch12_particles.particles"),
            ("IN2141", "IN2398", "IN2388", "IN2001"),
            ("G4", "G5")),
    Chapter(19, "19_parallel_algorithms",
            "Parallel algorithms and performance models",
            3, _MACHINES, ("parallel", "comm"),
            ("IN2147", "IN2310", "IN2398", "IN2365"),
            ("K4", "L1", "L3", "M1", "M5")),
    Chapter(18, "18_sparse_hpc_linalg", "Sparse and HPC linear algebra",
            3, _MACHINES, ("hpc_linalg", "dense_blocked",
                       "ch06_iterative_methods.sparse"),
            ("IN2398", "IN2002", "IN2147", "IN2310", "IN2141"),
            ("A4", "D3", "D4", "E4", "E5", "K4")),
    Chapter(20, "20_shared_memory",
            "Shared memory and GPUs: races, schedules, SIMT",
            3, _MACHINES, ("concurrency", "gpu"),
            ("IN2365", "IN2147"),
            ("L2", "L4", "L5")),
)  # fmt: skip

# The topic codes of the curriculum catalogue: letter -> number of codes
# (A1-A4 floating point, B interpolation, ..., Q machine learning).
_CATALOGUE = {
    "A": 4, "B": 6, "C": 6, "D": 4, "E": 5, "F": 4, "G": 5, "H": 5, "I": 6,
    "J": 8, "K": 4, "L": 5, "M": 5, "N": 5, "O": 3, "P": 3, "Q": 11,
}  # fmt: skip
CATALOGUE_CODES: tuple[str, ...] = tuple(
    f"{letter}{i}" for letter, n in _CATALOGUE.items() for i in range(1, n + 1)
)

# Codes that will stay uncovered on purpose, with the reason.
NOT_PLANNED: dict[str, str] = {
    "M4": "no hardware counters or tracing in Pyodide; local benchmarks with "
    "stored CSVs cover measurement",
}

# Codes that another project of the course covers and no chapter here does.
_ELSEWHERE = {
    "numerics-explorer": (
        "A1",
        "A2",
        "A3",
        "B1",
        "B2",
        "B3",
        "B4",
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "D1",
        "D2",
        "E1",
        "E2",
        "E3",
        "F1",
        "F2",
        "F3",
        "F4",
        "G1",
        "G2",
        "H1",
        "H2",
        "I1",
        "I4",
        "M2",
        "M3",
        "O1",
    ),
    "numerics-predictor": (
        "B5",
        "B6",
        "C6",
        "H3",
        "H4",
        "H5",
        "N1",
        "N2",
        "N3",
        "N4",
        "N5",
        "O2",
        "O3",
        "P1",
        "P2",
        "P3",
        "Q1",
        "Q2",
        "Q3",
        "Q4",
        "Q5",
        "Q6",
        "Q7",
        "Q8",
        "Q9",
        "Q10",
        "Q11",
    ),
}
ELSEWHERE: dict[str, str] = {
    code: project for project, codes in _ELSEWHERE.items() for code in codes
}

# Codes that no chapter covers yet, with the task that will close
# the gap. Finishing a task means adding the code to a chapter's codes and
# removing it here (tests/test_chapters.py fails until both are done).
OPEN: dict[str, str] = {}


def coverage() -> dict[str, tuple[int, ...]]:
    """For every catalogue code, the numbers of the chapters that cover it.

    Codes no chapter here covers map to an empty tuple; they must be in
    ELSEWHERE, OPEN or NOT_PLANNED.
    """
    return {
        code: tuple(sorted(c.number for c in CHAPTERS if code in c.codes))
        for code in CATALOGUE_CODES
    }


def get(number: int) -> Chapter:
    """The chapter with this number.

    Raises:
        KeyError: if there is no such chapter (yet).
    """
    for ch in CHAPTERS:
        if ch.number == number:
            return ch
    for old in EARLIER:
        if old.number == number:
            raise KeyError(f"chapter {number} is part of {old.project}: {old.url}")
    known = ", ".join(position(c) for c in CHAPTERS)
    raise KeyError(f"no chapter {number}; available: {known}")


def find(number: int) -> Chapter | EarlierChapter:
    """The chapter with this number, here or in an earlier project.

    Raises:
        KeyError: if there is no such chapter.
    """
    for ch in EARLIER:
        if ch.number == number:
            return ch
    return get(number)


def by_part(part: int) -> tuple[Chapter, ...]:
    """The chapters of one part, in display order: by section (the order
    of SECTIONS), then in the order of CHAPTERS.

    Raises:
        ValueError: for a part that is not a key of PARTS.
    """
    if part not in PARTS:
        raise ValueError(f"part must be one of {list(PARTS)}, got {part}")
    chosen = [c for c in CHAPTERS if c.part == part]
    # sorted() is stable: within a section the chapters keep the order of
    # CHAPTERS, which is the learning path, not the order of their numbers
    return tuple(sorted(chosen, key=lambda c: SECTIONS.index(c.section)))


def position(ch: Chapter | EarlierChapter) -> str:
    """The number a reader sees: "2.3" for the third chapter of Part 2.

    It counts along the learning path, so it runs without gaps and follows
    the order of CHAPTERS. A chapter of Part 1 keeps its plain number ("6"),
    under which numerics-explorer shows it.
    """
    if isinstance(ch, EarlierChapter):
        return str(ch.number)
    return f"{ch.part}.{by_part(ch.part).index(ch) + 1}"


def parse_number(text: str) -> int:
    """The number of a chapter given as a reader sees it ("2.3") or by its
    file number ("15").

    Raises:
        ValueError: if the text is neither (argparse reports it), or no
            chapter has this position.
    """
    if "." not in text:
        return int(text)
    for ch in CHAPTERS:
        if position(ch) == text:
            return ch.number
    raise ValueError(f"no chapter {text}")


def repo_root() -> Path | None:
    """The repository checkout this package was imported from, if any.

    An editable install (uv sync) imports src/numprog from the checkout, so
    the notebooks are two levels up. A wheel install has no notebooks; then
    the website is the way to open them.
    """
    root = Path(__file__).resolve().parents[2]
    return root if (root / "notebooks").is_dir() else None


def notebook_path(chapter: Chapter) -> Path:
    """Absolute path of a chapter's notebook.

    Raises:
        FileNotFoundError: outside a repository checkout.
    """
    root = repo_root()
    if root is None:
        raise FileNotFoundError(
            f"notebooks are not installed with the package; open {chapter.url} "
            "or clone the repository"
        )
    return root / chapter.notebook


def chapter_tests(chapter: Chapter) -> list[Path]:
    """Existing test files of the chapter's modules.

    The tests mirror the package: numprog/part2/ch17_flow/lbm.py is tested
    in tests/part2/ch17_flow/test_lbm.py.

    Raises:
        FileNotFoundError: outside a repository checkout.
    """
    root = repo_root()
    if root is None:
        raise FileNotFoundError("tests are only available in a repository checkout")
    paths = []
    for module in dict.fromkeys(chapter.modules):
        package, _, name = module.rpartition(".")
        path = root / "tests" / package.replace(".", "/") / f"test_{name}.py"
        if path.is_file() and path not in paths:
            paths.append(path)
    return paths
