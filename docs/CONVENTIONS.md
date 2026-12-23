# Conventions

The rules every module, test and notebook follows. New chapters are
checked against this list.

## Algorithms (`src/numprog/`)

1. **NumPy only.** The package depends on NumPy and matplotlib. SciPy appears
   only in `tests/` (as the reference) and as clearly labelled baselines in
   notebooks.
2. **One module per topic, one package per chapter.** The package follows
   the course: `numprog.part2` and `numprog.part3` hold one package per
   chapter, named `ch` + the notebook's file name (`part2/ch17_flow/` for
   `notebooks/part2/17_flow.py`). A topic module lives in the package of the
   chapter that introduces it, and later chapters import it from there:
   `from numprog.part1.ch06_iterative_methods import iterative as it`. Modules
   of earlier projects are copied, not installed ([COPIED.md](COPIED.md)). A new
   module is added to its chapter package's `__all__` and docstring list and
   to the chapter's `topics` in `chapters.py` (`tests/test_smoke.py` checks
   all three). Shared helpers (`viz`), the practice
   generators (`exercises/`), the table of contents (`chapters`) and the
   command line (`cli`) stay at the top level. Imports inside the package
   are absolute.
3. **Module docstrings** follow the form `part2/ch09_heat_equation/heat.py`
   and `part1/ch06_iterative_methods/sparse.py` use: a short story, then `Contents:` and
   `Conventions:`. Split a module before it passes about 1,300 lines.
4. **Docstrings state the cost.** Every public routine that does numerical
   work (solvers, transforms, kernels, simulators, samplers) ends with
   `Cost: ...` (flops, evaluations or memory), and every public function
   lists what it raises. Closed-form formulas, test problems and small data
   helpers may leave the cost out. Older modules are being filled in;
   `time_integration.py` (chapter 14) is complete.
5. **Validate, then copy.** Inputs are checked (`ValueError` with a message
   that names the argument) and copied, never modified. Result types are
   frozen dataclasses. Use `eq=False` when a dataclass holds arrays.
6. **Methods as data.** If methods differ only by coefficients (Butcher
   tableaus, quadrature rules, multistep coefficients, communication
   schedules), store the coefficients and write one tested driver.
7. **Operators.** Anything the iterative solvers accept is either a square
   ndarray or an object with `__call__(x)` (the matvec), `n`, `diagonal()`
   and `to_dense()`: `Poisson2D`, `ConvectionDiffusion2D` and
   `sparse.CSRMatrix`. New operators follow the same interface and are added
   to `iterative._MATRIX_FREE`.
8. **Jacobians.** Implicit ODE methods take an optional `jac(t, y)`. Without
   it they use `ode.numerical_jacobian`, forward differences with the
   √eps step from chapter 1.
9. **Numba-ready kernels.** Kernels that are benchmarked use only range
   loops, scalar arithmetic, basic slicing and `np.empty`, so that
   `numba.njit` compiles them unchanged (`hardware.py` of chapter 8,
   `sparse.csr_spmv_kernel` of chapter 6). The package never imports Numba.
10. **Randomness.** Every function that samples takes a seed or generator
   and passes it to `np.random.default_rng(...)`. Use
   `rng: np.random.Generator | int = 0` in new code; the older `seed: int = 0`
   is equivalent. There is no global random state, so every result is
   reproducible.

## Tests (`tests/`)

The layout mirrors the package: `numprog/part<P>/ch<NN_name>/<module>.py`
is tested in `tests/part<P>/ch<NN_name>/test_<module>.py`, and the tests of the
top-level modules (`chapters`, `cli`, `exercises`, `viz`, notebooks) sit
directly in `tests/`. `numprog test <chapter>` finds a chapter's tests this
way.

1. **Behaviour, not only values.** Each method gets at least one test of
   what the theory predicts:
   - an empirical order (`viz.empirical_order` on a log-log slope);
   - a stability limit;
   - an iteration count that grows like N or stays bounded;
   - a conserved quantity;
   - a complexity exponent;
   - exact equality where the arithmetic is exact.
2. **References** are SciPy, NumPy or closed-form solutions, never the
   function itself.
3. **Stochastic tests** use fixed seeds and bounds of about 3σ, or
   slopes. They never compare a random result to a hard-coded number.
4. **Every exercise generator** is covered by the many-seed tests in
   `test_exercises.py`. Its answers must be exact small fractions. A new
   generator goes into the module that holds its chapter
   (`exercises/scientific_computing.py` for chapters 9, 11 and 12,
   `exercises/pde.py` for 13–17, `exercises/hpc.py` for 18–20,
   `exercises/further.py` for 30 and 31;
   one chapter never spans two modules), into that module's `GENERATORS`
   and into the re-exports of `exercises/__init__.py`. Every chapter has at least three
   (`test_every_chapter_has_at_least_three_exercises`). Lists of numbers
   (CSR arrays, sample counts) use the `"vector"` answer kind,
   `"permutation"` is only for row orders.

## Notebooks (`notebooks/part<P>/NN_name.py`, P = 2 or 3)

1. **marimo, browser first.** The first cell installs the wheel under
   Pyodide (copy it from an existing notebook). There are no threads,
   subprocesses, Numba or files outside `numprog/data`. Default parameters
   keep a slider move to about a second.
2. **Structure:**
   1. the question;
   2. the method;
   3. an interactive figure;
   4. a "What to notice" paragraph;
   5. three takeaways;
   6. practice (exercise generators of the chapter). The PDF button
      (`mo.download` with `exercises.worksheet_pdf`) has a cell of its own:
      made in the cell that makes `practice_new`, it fails on the click.
   An interactive figure and its "What to notice" form one card,
   `viz.experiment([controls...], fig, mo.md(note), readout=(label, value))`,
   returned by the cell that reads the controls. The cell that defines the
   controls returns them without displaying them (otherwise they appear
   twice). The note starts without a "What to notice:" prefix; the card adds
   the heading. The App loads the theme and the page chrome:
   `css_file="../numerics.css"` and `html_head_file="../chrome.html"` (the
   "All chapters" back link and the table of contents on the left, built
   from the h1/h2/h3 headings; marimo adds it in run mode and in the WASM
   export, not in the editor).

   **Reading rhythm** (chapter 1 of numerics-explorer is the template). The theme sets running
   text to about 70 characters per line; keep the main path short on top:
   - the title cell: one or a few short paragraphs on the problem, then
     **In this chapter** with 4-5 bullets (the last one: practice
     exercises with checked answers at the end), then "Move the sliders
     and change the inputs, all plots update live.", with the exceptions
     (stored measurements), if any;
   - paragraphs of 2-4 sentences, never more than 8 lines on the page at
     desktop width; enumerations become lists;
   - an **Implementation** section (section 3, or just before the
     takeaways): the sentence "All algorithms are implemented from scratch
     in the package `numprog` (`src/...`) and tested in `tests/...`.", then
     4-6 functions of the chapter in one `mo.accordion`, labelled
     `module.function`. What the tests check does not belong there, and how
     a method works belongs in its own section;
   - at each key result a one-line callout,
     `mo.callout(mo.md("**Key idea.** ..."), kind="info")`, placed after
     the figure or paragraph it sums up (a few per chapter, not one per
     section);
   - secondary material (how data is simulated, derivations, historical or
     hardware notes, long asides) goes into
     `mo.accordion({"Short title": mo.md(...)})` right after the text it
     belongs to;
   - a note under a figure starts with "**What to notice:**" until the
     experiment is a `viz.experiment` card.

   Combine the parts of one cell with `mo.vstack([...])`.
   **Formulas.** A sum, an integral, a matrix, a larger fraction or a formula
   of more than about 35 characters stands on its own line (`$$...$$` with
   blank lines around it); a longer one is split at `=` or `+` with
   `aligned`. Inline stay short ones such as `$h^2/4$`. In an exercise write
   `$$...$$` inside the sentence: `question_markdown` and
   `solution_markdown` give it a paragraph of its own.
3. **Numbers in text are computed.** Measured slopes, counts and times go
   into f-strings, so the prose cannot disagree with the plot.
4. **Colors by role** from `viz.COLORS`. Add a role there instead of a
   literal color (the neutral roles `guide`, `faint`, `shade` and
   `highlight` cover axes, context and backgrounds). `tests/test_viz.py`
   rejects hex color literals in notebooks and scripts.
5. **Numbering and parts.** Part 2 is simulating PDEs (with Capstone I, 09),
   Part 3 trees, particles and parallel machines. The site URL is the file
   name without the folder, so numbers never change. The numbers are shared
   with the other projects of the course: a new chapter takes the next number
   that none of them uses (35 at the time of the split).
   **Readers see these file numbers only in file names and URLs.** The
   website, the notebooks, the README and the command line show the position
   on the learning path, 2.1, 2.2, ... and 3.1, 3.2, ...
   (`chapters.position`), so the numbering runs without gaps. Notebook titles are `# Chapter 2.3 · ...` with
   `app_title="2.3 - ..."`, and prose refers to "chapter 2.3"; chapters of
   Part 1 keep their plain number ("chapter 6"). Inserting or moving a
   chapter shifts the positions after it:
   `test_notebooks_show_reading_positions` names what to update. The
   docstrings and comments of Parts 2 and 3 use positions as well, because
   the notebooks show them; tests keep the file numbers.
6. **Register the chapter** in `src/numprog/chapters.py` (part, section,
   topics: `"<module>"` for its own modules, `"ch<NN_name>.<module>"` for one
   it borrows; courses), create `src/numprog/part<P>/ch<NN_name>/` and
   `tests/part<P>/ch<NN_name>/`, add its card to `web/chapters.json` (the
   website renders it on its part's page, see
   `scripts/build_landing.py`) and its row to the README section of its
   part.
   `tests/test_chapters.py` fails until all three agree.
   The position of the entry in `CHAPTERS` is the chapter's place on the
   learning path (`by_part` and the website follow it, not the number):
   put it in its part and section after every chapter it imports, in its
   own part or an earlier one. `test_chapters_import_only_earlier_chapters`
   checks this. The website's "Builds on" and "Leads to" links come from
   the same imports (`scripts/build_landing.py`, `connections`); a new import
   of an earlier part's chapter also changes what that part's card on the
   landing page and the README's table of the parts say it builds on
   (`tests/test_chapters.py` checks the README).
7. **Fast mode.** A notebook that trains or simulates for more than a few
   seconds reads `viz.fast_mode()` and shrinks its runs when CI sets
   `NUMPROG_FAST=1`.

## Benchmarks (`benchmarks/`)

1. **Local only, with Numba**, on a pinned core where possible. Results go
   to `src/numprog/data/<name>.csv` with the hardware header written by
   `hardware.write_results`.
2. **Notebooks only plot stored data** (`hardware.load_results`), also in
   the browser, and say which machine measured it.

## Content

All examples, data and exercises are original. Nothing is taken from
lecture slides, exercise sheets, solutions or exams (see "About" in
the README).
