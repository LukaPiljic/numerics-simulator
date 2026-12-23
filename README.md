# Numerics Simulator

> How do you simulate heat, traffic, a flow or a million particles, and keep the
> simulation fast? Thirteen interactive notebooks, every algorithm written from
> scratch, all of it running in your browser.

[![Open in browser](https://img.shields.io/badge/open_in-browser-2a78d6)](https://lukapiljic.github.io/numerics-simulator/)
[![CI](https://github.com/LukaPiljic/numerics-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/LukaPiljic/numerics-simulator/actions/workflows/ci.yml)

![Streamlines of the lid-driven cavity at Re = 1000 with its corner eddies; the centre-line velocity of the projection method and of lattice Boltzmann against the Ghia table; the vorticity of decaying 2D turbulence; and its energy spectrum next to a k^-3 line](assets/ch17_flow.png)

*From chapter 2.6: a lid drags a fluid around a box, the result checked
against a published table, and two-dimensional turbulence as it decays.*

## Start here

**In the browser:** open the [website](https://lukapiljic.github.io/numerics-simulator/) and pick a chapter.
There is nothing to install; the first start takes a few seconds.

**On your machine** (needs [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/LukaPiljic/numerics-simulator.git
cd numerics-simulator
uv sync                      # Python, NumPy, marimo and the test tools
uv run numprog list          # all chapters
uv run numprog open 2.6      # chapter 2.6, code included and editable
```

## The chapters

Read in order and every chapter has what it needs. To start in the middle,
read first what the part builds on:

| Part | Theme | Builds on |
|------|-------|-----------|
| 2 | Simulating PDEs | Part 1 ([numerics-explorer](https://github.com/LukaPiljic/numerics-explorer)) |
| 3 | Trees, particles and parallel machines | Part 1 and chapter 2.5 (Part 2) |

A number without a dot is a chapter of another project of the course: 1 to 8,
such as "chapter 6", are the chapters of Part 1, higher ones belong to other
parts.

## Part 2 · Simulating PDEs

From one heated plate to flows, shocks and meshes of any shape.

| # | Chapter | The question it answers | In the browser |
|---|---|---|---|
| 2.1 | [Capstone: the heat equation](notebooks/part2/09_heat_equation.py) | Why does a slightly larger time step blow up? | [open](https://lukapiljic.github.io/numerics-simulator/09_heat_equation/) |
| 2.2 | [Time integration II](notebooks/part2/14_time_integration.py) | Which methods take large steps and stay stable? | [open](https://lukapiljic.github.io/numerics-simulator/14_time_integration/) |
| 2.3 | [Conservation laws and finite volumes](notebooks/part2/15_finite_volumes.py) | How do you move a shock without smearing it? | [open](https://lukapiljic.github.io/numerics-simulator/15_finite_volumes/) |
| 2.4 | [Modelling and simulation](notebooks/part2/13_modelling.py) | How do traffic, epidemics and queues become equations? | [open](https://lukapiljic.github.io/numerics-simulator/13_modelling/) |
| 2.5 | [Finite elements](notebooks/part2/16_finite_elements.py) | What if the domain is not a square? | [open](https://lukapiljic.github.io/numerics-simulator/16_finite_elements/) |
| 2.6 | [Incompressible flow and turbulence](notebooks/part2/17_flow.py) | How do you compute a flow that cannot be compressed? | [open](https://lukapiljic.github.io/numerics-simulator/17_flow/) |
| 2.7 | [Discontinuous Galerkin and spectral collocation](notebooks/part2/30_dg_spectral.py) | How much accuracy can few unknowns buy? | [open](https://lukapiljic.github.io/numerics-simulator/30_dg_spectral/) |

## Part 3 · Trees, particles and parallel machines

How a large simulation stays local, fast and spread over many processors.

| # | Chapter | The question it answers | In the browser |
|---|---|---|---|
| 3.1 | [Space-filling curves, trees and partitioning](notebooks/part3/11_space_filling_curves.py) | How do you cut a mesh into equal, compact pieces? | [open](https://lukapiljic.github.io/numerics-simulator/11_space_filling_curves/) |
| 3.2 | [Particles: molecular dynamics and N-body](notebooks/part3/12_particles.py) | Must every particle look at every other one? | [open](https://lukapiljic.github.io/numerics-simulator/12_particles/) |
| 3.3 | [Fast summation: FMM and hierarchical matrices](notebooks/part3/31_fast_summation.py) | Can N² interactions be summed in about N operations? | [open](https://lukapiljic.github.io/numerics-simulator/31_fast_summation/) |
| 3.4 | [Parallel algorithms and performance models](notebooks/part3/19_parallel_algorithms.py) | Why do more processors stop helping? | [open](https://lukapiljic.github.io/numerics-simulator/19_parallel_algorithms/) |
| 3.5 | [Sparse and HPC linear algebra](notebooks/part3/18_sparse_hpc_linalg.py) | Why does memory, not arithmetic, limit a sparse solver? | [open](https://lukapiljic.github.io/numerics-simulator/18_sparse_hpc_linalg/) |
| 3.6 | [Shared memory and GPUs: races, schedules, SIMT](notebooks/part3/20_shared_memory.py) | How can two correct threads give a wrong result? | [open](https://lukapiljic.github.io/numerics-simulator/20_shared_memory/) |

Every chapter ends with **practice**: at least three hand-calculation
exercises with fresh numbers on demand, answers checked as you type and a
worked solution. Every chapter page has a button for a printable PDF sheet;
the command line makes one for any chapters:

```bash
uv run numprog worksheet 2.1 2.6 -n 6 --format pdf -o sheet.pdf
```

## Gallery

<table>
<tr>
<td width="50%" valign="top"><a href="assets/capstone_heat.png"><img src="assets/capstone_heat.png" alt="The heat equation capstone: cooling plate, explicit vs. implicit Euler, solver iterations per step"></a><br>2.1 · Just above its stability limit, explicit Euler blows up</td>
<td width="50%" valign="top"><a href="assets/ch14_time_integration.png"><img src="assets/ch14_time_integration.png" alt="BDF stability regions and a stiff transient: trapezoid oscillates, Radau IIA damps"></a><br>2.2 · A stiff transient: one method oscillates, one damps</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="assets/ch15_finite_volumes.png"><img src="assets/ch15_finite_volumes.png" alt="Finite volume schemes on a square wave and a Gaussian; a traffic jam growing backwards"></a><br>2.3 · Schemes that smear, wiggle or keep an edge sharp</td>
<td width="50%" valign="top"><a href="assets/ch13_modelling.png"><img src="assets/ch13_modelling.png" alt="Space-time diagram of a traffic cellular automaton with jams moving backwards, the fundamental diagram with and without dawdling, and the M/M/1 queue length against utilisation"></a><br>2.4 · Traffic jams that travel backwards, and a queue near full load</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="assets/ch16_finite_elements.png"><img src="assets/ch16_finite_elements.png" alt="An adaptive mesh on an L-shaped domain, refined towards the re-entrant corner; error against unknowns for uniform and adaptive refinement"></a><br>2.5 · A mesh that refines itself towards a corner</td>
<td width="50%" valign="top"><a href="assets/ch30_dg_spectral.png"><img src="assets/ch30_dg_spectral.png" alt="A Burgers shock with discontinuous Galerkin with and without a limiter, and Chebyshev against finite-difference error for a Poisson problem"></a><br>2.7 · A shock with and without a limiter</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="assets/ch11_partitioning.png"><img src="assets/ch11_partitioning.png" alt="A quadtree refined around a circular front, cut into 8 pieces along the Hilbert curve; edge cut against the number of processes for strips, curves and spectral bisection"></a><br>3.1 · An adaptive mesh, cut into 8 pieces along a curve</td>
<td width="50%" valign="top"><a href="assets/ch12_particles.png"><img src="assets/ch12_particles.png" alt="Energy error of Störmer-Verlet and RK4 at equal cost for 36 Lennard-Jones atoms, and the Barnes-Hut force error against the work relative to direct summation"></a><br>3.2 · Energy over a long run, and Barnes–Hut's error against work</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="assets/ch31_fast_summation.png"><img src="assets/ch31_fast_summation.png" alt="A quadtree box with its near field and interaction list, and the block-rank structure of an H-matrix"></a><br>3.3 · The boxes the fast multipole method summarises</td>
<td width="50%" valign="top"><a href="assets/ch19_parallel.png"><img src="assets/ch19_parallel.png" alt="Allreduce algorithms against message size, and strong scaling of Jacobi and CG in the simulator"></a><br>3.4 · Three ways to sum over all processes, and where scaling stops</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="assets/ch18_sparse_hpc.png"><img src="assets/ch18_sparse_hpc.png" alt="CG iterations against problem size with ILU, two-level Schwarz and AMG preconditioners; residual against matrix-vector products for CG and s-step CG with monomial and Chebyshev bases"></a><br>3.5 · Preconditioners on growing meshes</td>
<td width="50%" valign="top"><a href="assets/ch20_shared_memory.png"><img src="assets/ch20_shared_memory.png" alt="Invalidations of two cores incrementing counters at increasing distance, zero from 64 bytes on, and the speedup of work stealing on a fork-join tree against Brent's bound for greedy schedules"></a><br>3.6 · False sharing disappears at 64 bytes</td>
</tr>
</table>

## Where next

- **Before this project:** Part 1 in
  [numerics-explorer](https://github.com/LukaPiljic/numerics-explorer), from
  floating point to linear solvers, ODEs and eigenvalues.
- **After it:** a follow-up project with uncertainty and learning, inverse
  problems and data-driven models is in the works.

## About

**What it is.** An interactive textbook on simulation. It follows one
question from start to end: how does a law of nature become equations a
computer can solve, and how does the solver stay fast when the problem and the
machine grow?

**Who it is for.** Anyone who has met linear solvers, ODEs and basic Python and
wants to see what comes next. Part 1 has all of that, if it was long ago.

**What makes it different.**

- *From scratch.* Every method is written in plain NumPy, and each notebook
  shows the source of some of its central functions.
- *Tested against the theory.* The tests measure what the text claims:
  convergence orders, stability limits, iteration counts, conserved mass.
- *Live.* Move a slider and the simulation runs again, in the browser tab and
  without a server.
- *Honest about failure.* You see methods blow up, smear and deadlock, and
  why.

**Who made it.** Luka Piljic, as a personal project. It is unofficial and not
affiliated with or endorsed by the Technical University of Munich (TUM), its
chairs or any lecture, and contains no lecture slides, exercise sheets,
solutions or exams.

## For developers

| Command | What it does |
|---|---|
| `uv run numprog info 2.6` | modules, tests, exercises, notebook and web link of a chapter |
| `uv run numprog open 2.6 [--app]` | open the notebook (`--app`: code hidden) |
| `uv run numprog test 2.6 [--notebook]` | the chapter's tests (and its notebook as a script) |
| `uv run pytest -n auto` | all unit tests |
| `NUMPROG_FAST=1 uv run pytest -m notebooks -n auto` | every notebook as a script, shortened as in CI |
| `uv run ruff check . && uv run ruff format .` | lint and format |
| `bash scripts/build_site.sh` | build the website into `site/` |

- [docs/DESIGN.md](docs/DESIGN.md): how the repository is laid out, how to use
  the package in your own code, and why things are built this way
- [docs/CONVENTIONS.md](docs/CONVENTIONS.md): how chapters, tests and notebooks
  are written
- [docs/COPIED.md](docs/COPIED.md): the modules copied from Part 1

## License

- Code, including docstrings and the exercise generators: [MIT](LICENSE)
- Notebook prose, documentation, website texts and figures:
  [CC BY 4.0](LICENSE-docs)
- Fonts in `notebooks/part2/public/fonts/` and `notebooks/part3/public/fonts/`:
  SIL Open Font License (texts next to the files)
