"""Measure parallel relaxation sweeps: Jacobi and red-black vs. Gauss-Seidel.

    uv run --group bench python benchmarks/bench_parallel.py
    uv run --group bench python benchmarks/bench_parallel.py --quick

One sweep for the 2D Poisson problem on an N x N grid, compiled with Numba:

    jacobi         jacobi_sweep_kernel, rows in parallel (prange)
    red_black      red_black_sweep_kernel, each colour in parallel (prange)
    gauss_seidel   gauss_seidel_sweep_kernel, lexicographic, sequential

With --experiment scaling it instead runs the parallel Jacobi sweep as a
scaling study and writes parallel_scaling.csv:

    strong   fixed N (default 2048) on 1, 2, 4, ... threads
    weak     N grows like sqrt(threads) from N0 (default 1024), so every
             thread keeps the same number of grid points

For --experiment sweeps (the default):
The parallel kernels run with 1, 2, 4, ... threads (numba.set_num_threads)
up to all cores; Gauss-Seidel only with one. Each record stores n = N,
block = number of threads and the median time of one sweep. Unlike the
matmul benchmark the process is not pinned to one core. On a hybrid CPU
the threads land on performance and efficiency cores, which the notebook
discusses. The result goes to src/numprog/data/parallel.csv with the same
machine header as bench_matmul.py (plus threads_available).
"""

import argparse
import math
import sys
import tempfile
import time
from pathlib import Path

import numba
import numpy as np

from numprog.part1.ch08_hardware import hardware as hw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_matmul import REPO, default_cpu, machine_info  # noqa: E402

# the kernels loop over hw.prange; it must be numba.prange at compile time
hw.prange = numba.prange
JACOBI = numba.njit(parallel=True)(hw.jacobi_sweep_kernel)
RED_BLACK = numba.njit(parallel=True)(hw.red_black_sweep_kernel)
GAUSS_SEIDEL = numba.njit(hw.gauss_seidel_sweep_kernel)
MIN_SAMPLE_S = 0.02


def thread_counts(available: int) -> list[int]:
    """1, 2, 4, 6, 8, 12, 16, ... up to `available` (always included)."""
    counts = [t for t in (1, 2, 4, 6, 8, 12, 16, 24, 32) if t < available]
    return [*counts, available]


def measure(kernel, args: tuple, repeats: int) -> tuple[float, float]:
    """(median, min) seconds of kernel(*args); warm-up first, samples >= 20 ms."""

    def call() -> None:
        kernel(*args)

    call()
    start = time.perf_counter()
    call()
    single = time.perf_counter() - start
    number = max(1, math.ceil(MIN_SAMPLE_S / max(single, 1e-9)))
    samples = [
        hw.median_time(call, repeats=1, warmup=0, number=number) for _ in range(repeats)
    ]
    return float(np.median(samples)), float(min(samples))


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="where the CSV goes (default src/numprog/data; with --quick a "
        "temporary folder, so a smoke run never replaces the stored data)",
    )
    parser.add_argument("--quick", action="store_true", help="tiny smoke run")
    parser.add_argument("--experiment", choices=["sweeps", "scaling"],
                        default="sweeps")  # fmt: skip
    parser.add_argument("--strong-n", type=int, default=2048)
    parser.add_argument("--weak-n0", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.out_dir is None:
        args.out_dir = (
            Path(tempfile.mkdtemp(prefix="numprog-bench-"))
            if args.quick
            else REPO / "src/numprog/data"
        )
        if args.quick:
            print(f"--quick: writing to {args.out_dir}")
    available = numba.config.NUMBA_NUM_THREADS
    threads = thread_counts(available)
    if args.experiment == "scaling":
        scaling(args, threads, available)
        return
    if args.quick:
        args.sizes, args.repeats, threads = [32], 2, [1, min(2, available)]

    records = []
    for N in args.sizes:
        rng = np.random.default_rng(N)
        u = np.zeros((N + 2, N + 2))
        u[1:-1, 1:-1] = rng.standard_normal((N, N))
        f = np.zeros_like(u)
        f[1:-1, 1:-1] = rng.standard_normal((N, N))
        out = np.zeros_like(u)
        h2 = (1.0 / (N + 1)) ** 2

        numba.set_num_threads(1)
        med, mn = measure(GAUSS_SEIDEL, (u, f, h2), args.repeats)
        records.append(hw.BenchmarkRecord("gauss_seidel", N, 1, args.repeats, med, mn))
        _log(f"N={N:5d} gauss_seidel  t= 1 {N * N / med / 1e6:8.1f} Mupd/s")
        for t in dict.fromkeys(threads):
            numba.set_num_threads(t)
            for name, kernel, kernel_args in (
                ("jacobi", JACOBI, (u, f, h2, out)),
                ("red_black", RED_BLACK, (u, f, h2)),
            ):
                med, mn = measure(kernel, kernel_args, args.repeats)
                records.append(hw.BenchmarkRecord(name, N, t, args.repeats, med, mn))
                _log(f"N={N:5d} {name:13s} t={t:2d} {N * N / med / 1e6:8.1f} Mupd/s")

    meta = machine_info(default_cpu())
    meta["pinned_cpu"] = "none (all cores)"
    meta["threads_available"] = str(available)
    meta["blas_threads"] = "not used"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hw.write_results(args.out_dir / "parallel.csv", records, meta)
    _log(f"wrote {args.out_dir / 'parallel.csv'}")


def _grid(N: int):
    rng = np.random.default_rng(N)
    u = np.zeros((N + 2, N + 2))
    u[1:-1, 1:-1] = rng.standard_normal((N, N))
    f = np.zeros_like(u)
    f[1:-1, 1:-1] = rng.standard_normal((N, N))
    return u, f, np.zeros_like(u), (1.0 / (N + 1)) ** 2


def scaling(args, threads: list[int], available: int) -> None:
    """Strong and weak scaling of the parallel Jacobi sweep (chapter 19)."""
    strong_n, weak_n0 = args.strong_n, args.weak_n0
    if args.quick:
        strong_n, weak_n0, args.repeats = 64, 32, 2
        threads = [1, min(2, available)]
    records = []
    u, f, out, h2 = _grid(strong_n)
    for t in dict.fromkeys(threads):
        numba.set_num_threads(t)
        med, mn = measure(JACOBI, (u, f, h2, out), args.repeats)
        records.append(hw.BenchmarkRecord("strong", strong_n, t, args.repeats, med, mn))
        _log(f"strong N={strong_n} t={t:2d} {med * 1e3:9.3f} ms")
    for t in dict.fromkeys(threads):
        N = int(round(weak_n0 * math.sqrt(t)))
        u, f, out, h2 = _grid(N)
        numba.set_num_threads(t)
        med, mn = measure(JACOBI, (u, f, h2, out), args.repeats)
        records.append(hw.BenchmarkRecord("weak", N, t, args.repeats, med, mn))
        _log(f"weak   N={N} t={t:2d} {med * 1e3:9.3f} ms")
    meta = machine_info(default_cpu())
    meta["pinned_cpu"] = "none (all cores)"
    meta["threads_available"] = str(available)
    meta["blas_threads"] = "not used"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hw.write_results(args.out_dir / "parallel_scaling.csv", records, meta)
    _log(f"wrote {args.out_dir / 'parallel_scaling.csv'}")


if __name__ == "__main__":
    main()
