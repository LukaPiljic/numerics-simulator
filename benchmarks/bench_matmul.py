"""Benchmark the chapter 8 matmul kernels, compiled with Numba, against BLAS.

Run locally, on AC power and with little background load:

    uv run --group bench python benchmarks/bench_matmul.py              # all
    uv run --group bench python benchmarks/bench_matmul.py --quick      # smoke

The script pins itself to one core (a P-core on hybrid Intel CPUs), limits
BLAS to one thread, compiles every kernel of
numprog.part1.ch08_hardware.hardware.VARIANTS with numba.njit and writes two CSVs
(default: src/numprog/data/, shipped with the package so the browser notebook can plot
them):

    matmul_blocks.csv   blocked and recursive over the block / leaf size
    matmul_sizes.csv    all variants plus BLAS over the matrix size n

Every file starts with `# key: value` lines describing the machine.
"""

import os

# BLAS threads must be fixed before NumPy is imported
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import datetime  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numba  # noqa: E402
import numpy as np  # noqa: E402

from numprog.part1.ch08_hardware import hardware as hw  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SIZES = [32, 48, 64, 96, 128, 192, 256, 384, 500, 512, 768, 1000, 1024, 1536, 2048]
BLOCKS = [4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]
MIN_SAMPLE_S = 0.02  # one timed sample runs at least this long


# --------------------------------------------------------------------------
# Machine description
# --------------------------------------------------------------------------


def _read(path: str | Path) -> str:
    return Path(path).read_text().strip()


def _first_cpu(spec: str) -> int:
    """First CPU of a sysfs list such as '0-5' or '0,2,4-7'."""
    return int(spec.split(",")[0].split("-")[0])


def default_cpu() -> int:
    """First P-core on hybrid Intel CPUs, else the first CPU we may run on."""
    try:
        return _first_cpu(_read("/sys/devices/cpu_core/cpus"))
    except (OSError, ValueError):
        pass
    if hasattr(os, "sched_getaffinity"):
        return min(os.sched_getaffinity(0))
    return 0


def _cache_bytes(size: str) -> str:
    """'48K' -> '49152', '3072K' -> '3145728'."""
    factor = {"K": 1024, "M": 1024**2, "G": 1024**3}
    if size[-1] in factor:
        return str(int(size[:-1]) * factor[size[-1]])
    return str(int(size))


def _cache_info(cpu: int) -> dict[str, str]:
    info: dict[str, str] = {}
    base = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache")
    for index in sorted(base.glob("index*")):
        try:
            level = _read(index / "level")
            kind = _read(index / "type")
            size = _cache_bytes(_read(index / "size"))
        except (OSError, ValueError):
            continue
        if level == "1" and kind == "Data":
            info["l1d_bytes"] = size
            try:
                info["l1d_ways"] = str(int(_read(index / "ways_of_associativity")))
                info["line_bytes"] = str(int(_read(index / "coherency_line_size")))
            except (OSError, ValueError):
                pass
        elif level in ("2", "3") and kind == "Unified":
            info[f"l{level}_bytes"] = size
    return info


def _try(fn, default: str = "unknown") -> str:
    try:
        value = str(fn()).strip()
    except Exception:  # every key falls back instead of raising
        return default
    return value or default


def _cpu_model() -> str:
    for line in _read("/proc/cpuinfo").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def _blas() -> str:
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    return f"{blas['name']} {blas.get('version', '')}".strip()


def _run(*cmd: str) -> str:
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=REPO)
    return out.stdout


def machine_info(cpu: int) -> dict[str, str]:
    """All keys of hw.REQUIRED_META (plus epp); 'unknown' where unavailable."""
    freq = f"/sys/devices/system/cpu/cpu{cpu}/cpufreq"
    meta = {key: "unknown" for key in hw.REQUIRED_META}
    meta.update(
        cpu=_try(_cpu_model),
        pinned_cpu=str(cpu),
        governor=_try(lambda: _read(f"{freq}/scaling_governor")),
        epp=_try(lambda: _read(f"{freq}/energy_performance_preference")),
        power_profile=_try(lambda: _run("powerprofilesctl", "get")),
        blas=_try(_blas),
        blas_threads=os.environ.get("OPENBLAS_NUM_THREADS", "unknown"),
        numpy=np.__version__,
        numba=numba.__version__,
        python=platform.python_version(),
        date=datetime.date.today().isoformat(),
        commit=_try(lambda: _run("git", "rev-parse", "--short", "HEAD")),
    )
    meta.update(_try_dict(lambda: _cache_info(cpu)))
    return meta


def _try_dict(fn) -> dict[str, str]:
    try:
        return fn()
    except Exception:
        return {}


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------

KERNELS = {name: numba.njit(kernel) for name, kernel in hw.VARIANTS.items()}


def _blas_kernel(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> None:
    np.matmul(A, B, out=C)


def spin(seconds: float) -> None:
    """Keep the pinned core busy so it reaches a steady clock frequency."""
    A = np.ones((128, 128))
    C = np.zeros((128, 128))
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        KERNELS["ikj"](A, A, C)


def measure(
    kernel, A: np.ndarray, B: np.ndarray, C: np.ndarray, args: tuple, repeats: int
) -> tuple[float, float, float, int]:
    """(median, min, single-run time) in seconds of kernel(A, B, C, *args),
    and the number of samples taken (3 instead of repeats when one run takes
    more than a second)."""

    def call() -> None:
        kernel(A, B, C, *args)

    call()  # warm-up on the real arrays: compiles for this dtype/layout
    C.fill(0.0)
    start = time.perf_counter()
    call()
    single = time.perf_counter() - start
    number = max(1, math.ceil(MIN_SAMPLE_S / max(single, 1e-9)))
    if single > 1.0:
        repeats = min(repeats, 3)
    samples = [
        hw.median_time(
            call, repeats=1, warmup=0, setup=lambda: C.fill(0.0), number=number
        )
        for _ in range(repeats)
    ]
    return float(np.median(samples)), float(min(samples)), single, len(samples)


def _matrices(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(n)
    return rng.standard_normal((n, n)), rng.standard_normal((n, n)), np.zeros((n, n))


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def run_blocks(
    n: int, blocks: list[int], repeats: int, spin_s: float
) -> tuple[list[hw.BenchmarkRecord], int, int]:
    """Blocked and recursive at size n over block / leaf sizes."""
    A, B, C = _matrices(n)
    records = []
    best = {"blocked": (0.0, 0), "recursive": (0.0, 0)}
    spin(spin_s)
    for b in blocks:
        for name in ("blocked", "recursive"):
            med, mn, _, taken = measure(KERNELS[name], A, B, C, (b,), repeats)
            records.append(hw.BenchmarkRecord(name, n, b, taken, med, mn))
            g = hw.gflops(n, n, n, med)
            best[name] = max(best[name], (g, b))
            _log(f"blocks n={n} {name:9s} b={b:4d} {g:6.2f} GFLOP/s")
    return records, best["blocked"][1], best["recursive"][1]


def run_sizes(
    sizes: list[int],
    block: int,
    leaf: int,
    repeats: int,
    max_seconds: float,
    spin_s: float,
) -> list[hw.BenchmarkRecord]:
    """All variants plus BLAS over n, interleaved per n."""
    variants: dict[str, tuple] = {
        "ijk": (KERNELS["ijk"], ()),
        "ikj": (KERNELS["ikj"], ()),
        "jki": (KERNELS["jki"], ()),
        "blocked": (KERNELS["blocked"], (block,)),
        "recursive": (KERNELS["recursive"], (leaf,)),
        "blas": (_blas_kernel, ()),
    }
    sizes_of = {"blocked": block, "recursive": leaf}
    active = list(variants)
    records = []
    for n in sizes:
        A, B, C = _matrices(n)
        spin(spin_s)
        for name in list(active):
            kernel, args = variants[name]
            med, mn, single, taken = measure(kernel, A, B, C, args, repeats)
            records.append(
                hw.BenchmarkRecord(name, n, sizes_of.get(name, 0), taken, med, mn)
            )
            _log(f"sizes n={n:5d} {name:9s} {hw.gflops(n, n, n, med):6.2f} GFLOP/s")
            if single > max_seconds:
                active.remove(name)
                _log(f"  {name} took {single:.1f} s, dropped for larger n")
    return records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--experiment", choices=["sizes", "blocks", "all"], default="all"
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--blocks", type=int, nargs="+", default=BLOCKS)
    parser.add_argument("--block-n", type=int, default=1000)
    parser.add_argument(
        "--block",
        type=int,
        help="sizes alone: block size (default: best_block of matmul_blocks.csv)",
    )
    parser.add_argument(
        "--leaf",
        type=int,
        help="sizes alone: leaf size (default: best_leaf of matmul_blocks.csv)",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cpu", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=5.0)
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
        args.sizes, args.blocks, args.block_n = [32, 64], [8, 16, 32], 64
        args.repeats, args.max_seconds, spin_s = 2, 1.0, 0.05

    cpu = default_cpu() if args.cpu is None else args.cpu
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    meta = machine_info(cpu)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _log(f"pinned to cpu {cpu}: {meta['cpu']}, BLAS threads {meta['blas_threads']}")

    block, leaf = args.block, args.leaf
    if args.experiment == "sizes" and (block is None or leaf is None):
        # sizes alone: use the sizes the blocks experiment found, not a guess
        stored = args.out_dir / "matmul_blocks.csv"
        found = hw.read_results(stored).meta if stored.exists() else {}
        block = block or int(found.get("best_block", 64))
        leaf = leaf or int(found.get("best_leaf", 256))
        _log(f"block {block}, leaf {leaf} (from {stored.name} if it exists)")
    if args.experiment in ("blocks", "all"):
        records, block, leaf = run_blocks(
            args.block_n, args.blocks, args.repeats, spin_s
        )
        meta.update(best_block=str(block), best_leaf=str(leaf))
        hw.write_results(args.out_dir / "matmul_blocks.csv", records, meta)
    if args.experiment in ("sizes", "all"):
        meta.update(best_block=str(block), best_leaf=str(leaf))
        records = run_sizes(
            args.sizes, block, leaf, args.repeats, args.max_seconds, spin_s
        )
        hw.write_results(args.out_dir / "matmul_sizes.csv", records, meta)
    _log(f"wrote results to {args.out_dir}")


if __name__ == "__main__":
    main()
