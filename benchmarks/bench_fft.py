"""Measure the FFTs of chapter 2: recursive, iterative and np.fft (one core).

    uv run --group bench python benchmarks/bench_fft.py --cpu 2
    uv run --group bench python benchmarks/bench_fft.py --quick

    recursive   numprog.part1.ch02_interpolation.fourier.fft (radix-2
                recursion, one NumPy call tree)
    iterative   numprog.part1.ch02_interpolation.fourier.fft_iterative (bit
                reversal, log2 n stages)
    numpy       np.fft.fft (compiled pocketfft), the baseline

No Numba here: the point is how much the *structure* of a pure NumPy
implementation costs, which the notebook also measures live in the
browser. Lengths n = 2^4 ... 2^20; each record stores n, block = 0 and the
median time of one transform. The process is pinned to one core.
Writes src/numprog/data/fft.csv.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from numprog.part1.ch02_interpolation import fourier as ft
from numprog.part1.ch08_hardware import hardware as hw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_matmul import REPO, default_cpu, machine_info  # noqa: E402
from bench_parallel import measure  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-exp", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--cpu", type=int, default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="where the CSV goes (default src/numprog/data; with --quick a "
        "temporary folder, so a smoke run never replaces the stored data)",
    )
    parser.add_argument("--quick", action="store_true", help="tiny smoke run")
    args = parser.parse_args(argv)
    if args.out_dir is None:
        args.out_dir = (
            Path(tempfile.mkdtemp(prefix="numprog-bench-"))
            if args.quick
            else REPO / "src/numprog/data"
        )
        if args.quick:
            print(f"--quick: writing to {args.out_dir}")
    if args.quick:
        args.max_exp, args.repeats = 6, 2
    cpu = default_cpu() if args.cpu is None else args.cpu
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    records = []
    for e in range(4, args.max_exp + 1):
        n = 2**e
        x = np.random.default_rng(e).standard_normal(n) + 0j
        for name, f in (("recursive", ft.fft), ("iterative", ft.fft_iterative),
                        ("numpy", np.fft.fft)):  # fmt: skip
            med, mn = measure(f, (x,), args.repeats)
            records.append(hw.BenchmarkRecord(name, n, 0, args.repeats, med, mn))
            print(f"n=2^{e:2d} {name:9s} {med * 1e6:12.1f} us", file=sys.stderr,
                  flush=True)  # fmt: skip
    meta = machine_info(cpu)
    meta["numba"] = "not used"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hw.write_results(args.out_dir / "fft.csv", records, meta)
    print(f"wrote {args.out_dir / 'fft.csv'}", file=sys.stderr)


if __name__ == "__main__":
    main()
