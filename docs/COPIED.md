# Modules copied from earlier projects

The chapters of this project build on code of earlier parts. That code is
**copied** into `numprog.part1`, so this repository needs no
other one: a change in numerics-explorer cannot break it, and nothing
here changes until you copy a newer version yourself.

- Only the modules that something here imports are copied, with their tests
  (`tests/part1/`). Their notebooks and exercises stay in the
  project that owns them.
- The import paths are the same everywhere
  (`from numprog.part1.ch06_iterative_methods import iterative`), so code moves
  between the projects without edits.
- The copies started from numerics-explorer 0.6.0. `ode_problems.py`,
  `iterative.py` and `sparse.py` are newer: `cg` and `pcg` restart from the
  true residual, and `from_coo` uses 64-bit positions.
- The stored measurements that `hardware.py` and its tests read travel with
  it: `src/numprog/data/{fft,matmul_blocks,matmul_sizes,memory,parallel}.csv`
  are copies too. This project's own tables sit next to them (`spmv.csv`,
  `parallel_scaling.csv`); data that is not a benchmark table goes in a
  subfolder (`data/flow/`), because the copied test rewrites every
  `data/*.csv` with `hardware.write_results` and compares the bytes.
- `tests/test_copied.py` checks that this table and the files agree and that
  no file imports a module that is not in this repository.

| Module (in `src/numprog/`) | Owned by |
|---|---|
| `part1/ch01_floating_point/floating_point.py` | numerics-explorer |
| `part1/ch01_floating_point/formats.py` | numerics-explorer |
| `part1/ch02_interpolation/fourier.py` | numerics-explorer |
| `part1/ch02_interpolation/interpolation.py` | numerics-explorer |
| `part1/ch02_interpolation/least_squares.py` | numerics-explorer |
| `part1/ch03_quadrature/quadrature.py` | numerics-explorer |
| `part1/ch04_direct_solvers/linear_direct.py` | numerics-explorer |
| `part1/ch05_odes/ode.py` | numerics-explorer |
| `part1/ch05_odes/ode_problems.py` | numerics-explorer |
| `part1/ch06_iterative_methods/iterative.py` | numerics-explorer |
| `part1/ch06_iterative_methods/multigrid.py` | numerics-explorer |
| `part1/ch06_iterative_methods/roots.py` | numerics-explorer |
| `part1/ch06_iterative_methods/sparse.py` | numerics-explorer |
| `part1/ch07_eigenvalues/eigen.py` | numerics-explorer |
| `part1/ch07_eigenvalues/nonsymmetric.py` | numerics-explorer |
| `part1/ch08_hardware/hardware.py` | numerics-explorer |
| `part1/ch08_hardware/sfc.py` | numerics-explorer |

## Taking over a newer version

1. See what changed, with
   [numerics-explorer](https://github.com/LukaPiljic/numerics-explorer)
   checked out next to this repository:

   ```bash
   diff -r -x __pycache__ ../numerics-explorer/src/numprog/part1 src/numprog/part1
   diff -r -x __pycache__ ../numerics-explorer/tests/part1 tests/part1
   ```

   ("Only in" lines are modules this project does not need. The chapter
   `__init__.py` files differ on purpose: they list only the copied
   modules.)
2. Copy the module **and** its test file. If the module now imports a Part 1
   module that is not here yet, copy that one too (see below). If
   `hardware.py` changed, compare the benchmark tables in
   `src/numprog/data/` and the benchmark scripts as well: the copied
   `test_hardware.py` runs `benchmarks/bench_matmul.py`, `bench_memory.py`,
   `bench_fft.py` and `bench_parallel.py` (CI job `numba-kernels`). The first
   three are copies of Part 1's scripts; `bench_parallel.py` is this
   project's own, because it adds the chapter 19 scaling experiment
   (`--experiment scaling`). Run
   `uv run --group bench pytest tests/part1/ch08_hardware/test_hardware.py -k "numba or bench_"`.
3. Run `uv run pytest -q -n auto` and
   `NUMPROG_FAST=1 uv run pytest -m notebooks -n auto`. The notebooks matter:
   a renamed function that only a notebook uses does not show up in the unit
   tests.

A fix that belongs to a copied module is best made in the project that owns
it and then copied here.

`viz.py` (plotting helpers), `exercises/core.py`, `exercises/worksheet.py`,
`cli.py`, the website and the page chrome also started as copies, but each
project develops its own.

## Needing one more module

Copy it with its test file into the same path, add it to the `__all__` and
the docstring of its package, and add a row to the table above.
