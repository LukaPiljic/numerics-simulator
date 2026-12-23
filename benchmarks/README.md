# Benchmarks

Scripts in this folder run locally with Numba, which does not run in the
browser. They write their measurements as CSV into `src/numprog/data/`, which
is part of the package: the notebooks (locally and in the browser) only plot
these stored results.

## Running

```bash
uv sync --group bench                                         # installs numba
uv run --group bench python benchmarks/bench_matmul.py --cpu 2  # ~15 min
uv run --group bench python benchmarks/bench_matmul.py --quick  # smoke test
uv run --group bench python benchmarks/bench_parallel.py        # ~2 min
uv run --group bench python benchmarks/bench_parallel.py --experiment scaling  # ~1 min
uv run --group bench python benchmarks/bench_spmv.py --cpu 2    # ~1 min
uv run --group bench python benchmarks/bench_memory.py          # bandwidth over array size
uv run --group bench python benchmarks/bench_fft.py             # FFT variants over n
```

Every script has `--quick` for a smoke run (with Numba installed, the test
suite uses it) and `--out-dir` to write somewhere else than
`src/numprog/data/`. Without `--out-dir`, a quick run writes to a temporary
folder.

`bench_parallel.py` (about two minutes) measures one relaxation sweep for the
2D Poisson problem on N x N grids (N = 256, 1024, 4096): Jacobi and red-black
Gauss-Seidel compiled with `numba.njit(parallel=True)` on 1 to all threads,
and lexicographic Gauss-Seidel on one thread. It is *not* pinned to one core.
It writes `parallel.csv`. The committed `parallel.csv` is provisional: it was
measured on battery in power-saver mode (the power profile is recorded in
its header) with an IDE indexing in the background, so rerun it under the
protocol below.

`bench_parallel.py --experiment scaling` (chapter 19) runs the parallel
Jacobi sweep as a scaling study and writes `parallel_scaling.csv`: strong
scaling on a fixed 2048 x 2048 grid, and weak scaling with N = 1024 sqrt(p),
so every thread keeps 1024^2 points. Not pinned, like the sweeps above.

`bench_spmv.py` (chapter 18) compiles `sparse.csr_spmv_kernel` and
`sparse.ell_spmv_kernel` with Numba and times one product with the 5-point
Poisson matrix on N x N grids, N = 16 ... 2048 (32-bit indices). The notebook
divides `sparse.spmv_bytes` by the time: effective bandwidth. Pinned to one
core. Writes `spmv.csv`.

`bench_matmul.py` measures the matmul kernels of `numprog.part1.ch08_hardware.hardware`
(compiled unchanged with `numba.njit`) and single-threaded BLAS. It writes
`matmul_blocks.csv` (block and leaf sizes at n = 1000) and then
`matmul_sizes.csv` (all variants over n, blocked and recursive at the best
block and leaf size found before). The other scripts import its helpers. The
stored `matmul_sizes.csv` is used by chapter 9; the block experiment is
explained in chapter 8 (numerics-explorer).

`bench_memory.py` (writes `memory.csv`, used by chapter 9) and
`bench_fft.py` (writes `fft.csv`) are copies of Part 1's scripts, like
`bench_matmul.py`; the copied tests of `numprog.part1.ch08_hardware` run them
(see `docs/COPIED.md`).

## Protocol

- Laptop on AC power, `powerprofilesctl set performance`, browser and IDE
  indexing closed.
- The scripts, except `bench_parallel.py`, pin themselves to one core
  (default: the first P-core on hybrid Intel CPUs). `bench_matmul.py` and
  `bench_memory.py` also set `OPENBLAS_NUM_THREADS=1` before importing NumPy.
- Every kernel is warmed up on the real arrays (compilation), then timed as
  the median of several samples of about 20 ms or more: 5 in
  `bench_matmul.py` and `bench_memory.py` (3 if one run takes longer than
  1 s), 7 in the other scripts. The variants are interleaved per n, so drift
  hits all of them equally. `bench_matmul.py` and `bench_memory.py` also keep
  the core busy for 1 s before each n.
- Run the sizes experiment twice and compare: the medians should agree
  within 10 %.

## Hardware of the stored results

`fft.csv`, `spmv.csv` and `parallel_scaling.csv` were measured in a shared
cloud VM (Intel Xeon @ 2.10 GHz, recorded in their headers; 4 vCPUs), not on
the laptop below. Repeated scaling runs there scatter by tens of percent;
rerun the scripts locally under the protocol to replace them.


Every CSV starts with `# key: value` lines: CPU, pinned core, cache sizes
from sysfs, governor and power profile, BLAS, library versions, date and
commit. The other committed results come from an Intel Core Ultra 7 255H
(L1d 48 KiB 12-way, L2 3 MiB, L3 24 MiB): the matmul and memory tables pinned
to P-core 2, with OpenBLAS on one thread, and `parallel.csv` on all cores.
