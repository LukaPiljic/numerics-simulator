"""Measure the memory hierarchy: latency and bandwidth over the array size.

    uv run --group bench python benchmarks/bench_memory.py --cpu 2
    uv run --group bench python benchmarks/bench_memory.py --quick

Three Numba-compiled kernels from numprog.part1.ch08_hardware.hardware run on arrays
from 4 KiB to 256 MiB (factor sqrt(2)):

    chase     pointer_chase_kernel on random_cycle: one full tour of n / 8
              dependent loads (latency; nothing can be prefetched)
    stride1   strided_sum_kernel with stride 1 (sequential bandwidth)
    stride8   strided_sum_kernel with stride 8 (one access per cache line)

Each record stores n = array size in bytes and the median time of one call;
divide by the number of loads (n / 8, or n / 64 for stride8) for the time per
access. The result goes to src/numprog/data/memory.csv with the same machine
header as bench_matmul.py.
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numba  # noqa: E402
import numpy as np  # noqa: E402

from numprog.part1.ch08_hardware import hardware as hw  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_matmul import REPO, default_cpu, machine_info, spin  # noqa: E402

MIN_SAMPLE_S = 0.02
CHASE = numba.njit(hw.pointer_chase_kernel)
SUM = numba.njit(hw.strided_sum_kernel)


def sizes(lo: int, hi: int) -> list[int]:
    """Byte sizes from lo to hi, factor sqrt(2), multiples of 64 bytes."""
    out, k = [], 0
    while (b := int(lo * 2 ** (k / 2)) // 64 * 64) <= hi:
        out.append(b)
        k += 1
    return out


def measure(call, repeats: int) -> tuple[float, float, int]:
    """(median, min) seconds of one call and the number of samples taken
    (3 instead of repeats when one call takes more than a second); warm-up
    first, samples >= 20 ms."""
    call()
    start = time.perf_counter()
    call()
    single = time.perf_counter() - start
    number = max(1, math.ceil(MIN_SAMPLE_S / max(single, 1e-9)))
    if single > 1.0:
        repeats = min(repeats, 3)
    samples = [
        hw.median_time(call, repeats=1, warmup=0, number=number) for _ in range(repeats)
    ]
    return float(np.median(samples)), float(min(samples)), len(samples)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--min-bytes", type=int, default=4 * 1024)
    parser.add_argument("--max-bytes", type=int, default=256 * 1024**2)
    parser.add_argument("--repeats", type=int, default=5)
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
    spin_s = 1.0
    if args.quick:
        args.max_bytes, args.repeats, spin_s = 64 * 1024, 2, 0.05

    cpu = default_cpu() if args.cpu is None else args.cpu
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    meta = machine_info(cpu)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    out_f = np.zeros(1)
    out_i = np.zeros(1, dtype=np.int64)
    for nbytes in sizes(args.min_bytes, args.max_bytes):
        n = nbytes // 8
        x = np.ones(n)
        nxt = hw.random_cycle(n, seed=n)
        spin(spin_s)
        calls = {
            "chase": lambda nxt=nxt, n=n: CHASE(nxt, n, out_i),
            "stride1": lambda x=x: SUM(x, 1, out_f),
            "stride8": lambda x=x: SUM(x, 8, out_f),
        }
        for name, call in calls.items():
            med, mn, taken = measure(call, args.repeats)
            records.append(hw.BenchmarkRecord(name, nbytes, 0, taken, med, mn))
        per_load = records[-3].median_s / n * 1e9
        gbs = nbytes / records[-2].median_s / 1e9
        print(
            f"{nbytes / 1024:10.0f} KiB  chase {per_load:7.2f} ns  "
            f"stride1 {gbs:6.1f} GB/s",
            file=sys.stderr,
            flush=True,
        )
    hw.write_results(args.out_dir / "memory.csv", records, meta)
    print(f"wrote {args.out_dir / 'memory.csv'}", file=sys.stderr)


if __name__ == "__main__":
    main()
