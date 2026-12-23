"""Measure sparse matrix-vector products: CSR against ELL (chapter 18).

    uv run --group bench python benchmarks/bench_spmv.py --cpu 2
    uv run --group bench python benchmarks/bench_spmv.py --quick

y = A x for the 5-point Poisson matrix on N x N grids (n = N^2 rows, about
5 non-zeros per row), with the two loop kernels of
numprog.part1.ch06_iterative_methods.sparse compiled unchanged by numba.njit:

    csr   csr_spmv_kernel: indptr, column indices and values
    ell   ell_spmv_kernel: n x 5 arrays of indices and values, no indptr

Each record stores n = N, block = 0 and the median time of one product.
The notebook turns the times into effective bandwidth with sparse.spmv_bytes:
SpMV does 2 flops per 12 bytes, so it runs at memory speed, and the grid
sizes sweep the matrix from L1 to far beyond L3. The process is pinned to
one core like bench_matmul.py. Writes src/numprog/data/spmv.csv.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numba
import numpy as np

from numprog.part1.ch06_iterative_methods import sparse as spm
from numprog.part1.ch08_hardware import hardware as hw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_matmul import REPO, default_cpu, machine_info  # noqa: E402
from bench_parallel import measure  # noqa: E402

CSR = numba.njit(spm.csr_spmv_kernel)
ELL = numba.njit(spm.ell_spmv_kernel)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+",
                        default=[16, 32, 64, 128, 256, 512, 1024, 2048])  # fmt: skip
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
        args.sizes, args.repeats = [8, 16], 2
    cpu = default_cpu() if args.cpu is None else args.cpu
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    records = []
    for N in args.sizes:
        A = spm.poisson_2d_csr(N)
        E = spm.ELLMatrix.from_csr(A)
        indptr, indices = A.indptr.astype(np.int32), A.indices.astype(np.int32)
        ell_idx = E.indices.astype(np.int32)
        x = np.random.default_rng(N).standard_normal(N * N)
        y = np.empty(N * N)
        for name, kernel, kargs in (
            ("csr", CSR, (indptr, indices, A.data, x, y)),
            ("ell", ELL, (ell_idx, E.data, x, y)),
        ):
            med, mn = measure(kernel, kargs, args.repeats)
            records.append(hw.BenchmarkRecord(name, N, 0, args.repeats, med, mn))
            gbs = spm.spmv_bytes(A if name == "csr" else E) / med / 1e9
            print(f"N={N:5d} {name}: {med * 1e6:10.1f} us  {gbs:6.2f} GB/s",
                  file=sys.stderr, flush=True)  # fmt: skip
    meta = machine_info(cpu)
    meta["blas_threads"] = "not used"
    meta["index_bytes"] = "4"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hw.write_results(args.out_dir / "spmv.csv", records, meta)
    print(f"wrote {args.out_dir / 'spmv.csv'}", file=sys.stderr)


if __name__ == "__main__":
    main()
