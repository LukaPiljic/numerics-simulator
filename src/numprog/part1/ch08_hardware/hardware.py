"""Chapter 8: hardware-aware numerics.

Every matrix product below performs the same 2 n m p flops. What differs is
the order in which memory is touched, and on a real machine that order, not
the flop count, decides the speed: a cache line holds 8 doubles, and a loop
that walks a row-major matrix down a column uses one of them per line.

Contents:
    loop orders         matmul_ijk, matmul_ikj, matmul_jki
    cache blocking      matmul_blocked (tiles of b x b), matmul_recursive
                        (quadrant splitting, cache-oblivious),
                        recursive_leaf_order, matmul_peano (3 x 3 x 3
                        splitting along the 3D Peano curve)
    kernels             ijk_kernel, ikj_kernel, jki_kernel, blocked_kernel,
                        recursive_kernel, peano_kernel, VARIANTS
    memory hierarchy    strided_sum_kernel (bandwidth), pointer_chase_kernel
                        (latency), random_cycle
    parallel sweeps     jacobi_sweep_kernel, red_black_sweep_kernel (prange),
                        gauss_seidel_sweep_kernel (sequential), prange
    2D orders           hilbert_curve, moore_curve, morton_curve,
                        row_major_curve, peano_curve, peano_curve_3d,
                        visit_index, blocks_touched, neighbor_distances,
                        ... (defined in numprog.part1.ch08_hardware.sfc,
                        re-exported here)
    roofline            kernel_counts, arithmetic_intensity, roofline,
                        ridge_intensity, bandwidth_gbs
    speedup models      amdahl_speedup, gustafson_speedup, karp_flatt,
                        fit_amdahl
    cache simulator     TracedMatrix, trace_matmul (address stream of a real
                        kernel, matrices stored row-major or along the
                        Peano curve), stencil_trace (grid stored and swept along
                        a 2D order), CacheStats, simulate_cache
                        (set-associative LRU, pure Python: runs in the browser)
    measurements        median_time, gflops, BenchmarkRecord, BenchmarkTable,
                        write_results, read_results, load_results,
                        REQUIRED_META

Conventions:
    - Kernels have the signature kernel(A, B, C, ...) -> None and accumulate
      C += A @ B in place. They use only range loops, scalar arithmetic,
      basic slicing, min and np.empty, so numba.njit(kernel) compiles them
      unchanged. This module never imports numba: it also runs in the
      browser (Pyodide), where the kernels run as plain, slow Python.
    - The public matmul_* wrappers validate their input, copy it to
      C-contiguous float64 (the caller's arrays are never written to),
      allocate C and call the kernel.
    - Benchmarks run locally (benchmarks/bench_matmul.py, with Numba) and
      store their measurements in numprog/data/*.csv, which ships with the
      package; the notebook only plots them (load_results), also in the
      browser.
    - A 2D order of level L is an array of shape (4^L, 2) holding the
      (row, col) cells of an N x N grid, N = 2^L, in visit order, i.e. in the
      order they would be laid out in memory (peano_curve: 9^L cells on a
      grid of side N = 3^L).
"""

import csv
import importlib.resources
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

# The space-filling curves moved to numprog.part1.ch08_hardware.sfc; re-exported for
# chapter 8.
from numprog.part1.ch08_hardware.sfc import (  # noqa: F401
    PEANO_TYPES,
    blocks_touched,
    hilbert_coords,
    hilbert_curve,
    hilbert_index,
    hilbert_point,
    moore_curve,
    morton_coords,
    morton_curve,
    morton_index,
    neighbor_distances,
    peano_block_type,
    peano_curve,
    peano_curve_3d,
    peano_point,
    peano_product_type,
    row_major_curve,
    visit_index,
)

# --------------------------------------------------------------------------
# Kernels (Numba-ready: self-contained, no Python containers, no f-strings)
# --------------------------------------------------------------------------


def ijk_kernel(A: NDArray, B: NDArray, C: NDArray) -> None:
    """C += A @ B, inner loop over k (dot product of a row of A and a column of B).

    Memory: A is read along a row (stride 1), B down a column (stride p),
    so every step of the inner loop loads a new cache line of B.
    Cost: 2 n m p flops.
    """
    n, m = A.shape
    p = B.shape[1]
    for i in range(n):
        for j in range(p):
            s = 0.0
            for k in range(m):
                s += A[i, k] * B[k, j]
            C[i, j] += s


def ikj_kernel(A: NDArray, B: NDArray, C: NDArray) -> None:
    """C += A @ B, inner loop over j (a scalar times a row of B into a row of C).

    Memory: B and C are both walked along rows (stride 1), the best case for
    row-major storage; the inner loop vectorises.
    Cost: 2 n m p flops.
    """
    n, m = A.shape
    p = B.shape[1]
    for i in range(n):
        for k in range(m):
            a = A[i, k]
            for j in range(p):
                C[i, j] += a * B[k, j]


def jki_kernel(A: NDArray, B: NDArray, C: NDArray) -> None:
    """C += A @ B, inner loop over i (a scalar times a column of A into C).

    Memory: A and C are both walked down columns (stride m and p), the worst
    case for row-major storage.
    Cost: 2 n m p flops.
    """
    n, m = A.shape
    p = B.shape[1]
    for j in range(p):
        for k in range(m):
            b = B[k, j]
            for i in range(n):
                C[i, j] += A[i, k] * b


def blocked_kernel(A: NDArray, B: NDArray, C: NDArray, b: int) -> None:
    """C += A @ B in tiles of b x b (loops ii, kk, jj), ikj inside each tile.

    Memory: three b x b tiles (3 b^2 * 8 bytes) are reused b times while
    they stay in cache. The innermost loop runs from 0 over row views, which
    lets the compiler vectorise it (a loop range(jj, je) does not).
    Cost: 2 n m p flops.
    """
    n, m = A.shape
    p = B.shape[1]
    for ii in range(0, n, b):
        ie = min(ii + b, n)
        for kk in range(0, m, b):
            ke = min(kk + b, m)
            for jj in range(0, p, b):
                je = min(jj + b, p)
                w = je - jj
                for i in range(ii, ie):
                    Ci = C[i, jj:je]
                    for k in range(kk, ke):
                        a = A[i, k]
                        Bk = B[k, jj:je]
                        for j in range(w):
                            Ci[j] += a * Bk[j]


def recursive_kernel(A: NDArray, B: NDArray, C: NDArray, leaf: int) -> None:
    """C += A @ B by quadrant splitting until every dimension is <= leaf.

    Each range (i0, i1, k0, k1, j0, j1) longer than leaf in some dimension is
    split at (lo + hi + 1) // 2 in that dimension and its children are
    visited depth-first: C quadrants row-major, and for each quadrant the
    first k half before the second (C11 += A11 B11, C11 += A12 B21,
    C12 += ...). An explicit int64 stack replaces Python recursion. At every
    size some subproblem fits into each cache level, without a tuning
    parameter for the cache size (cache-oblivious). Leaves use the same
    vectorisable ikj loop over row views as blocked_kernel.
    Memory: O(log(n / leaf)) stack rows.
    Cost: 2 n m p flops.
    """
    n, m = A.shape
    p = B.shape[1]
    stack = np.empty((8 * 64, 6), dtype=np.int64)
    stack[0, 0] = 0
    stack[0, 1] = n
    stack[0, 2] = 0
    stack[0, 3] = m
    stack[0, 4] = 0
    stack[0, 5] = p
    top = 1
    while top > 0:
        top -= 1
        i0 = stack[top, 0]
        i1 = stack[top, 1]
        k0 = stack[top, 2]
        k1 = stack[top, 3]
        j0 = stack[top, 4]
        j1 = stack[top, 5]
        if i1 - i0 <= leaf and k1 - k0 <= leaf and j1 - j0 <= leaf:
            w = j1 - j0
            for i in range(i0, i1):
                Ci = C[i, j0:j1]
                for k in range(k0, k1):
                    a = A[i, k]
                    Bk = B[k, j0:j1]
                    for j in range(w):
                        Ci[j] += a * Bk[j]
            continue
        im = (i0 + i1 + 1) // 2 if i1 - i0 > leaf else i1
        km = (k0 + k1 + 1) // 2 if k1 - k0 > leaf else k1
        jm = (j0 + j1 + 1) // 2 if j1 - j0 > leaf else j1
        # push in reverse visit order, so the first child pops first
        for ia in range(1, -1, -1):
            a0 = i0 if ia == 0 else im
            a1 = im if ia == 0 else i1
            if a1 <= a0:
                continue
            for ja in range(1, -1, -1):
                c0 = j0 if ja == 0 else jm
                c1 = jm if ja == 0 else j1
                if c1 <= c0:
                    continue
                for ka in range(1, -1, -1):
                    b0 = k0 if ka == 0 else km
                    b1 = km if ka == 0 else k1
                    if b1 <= b0:
                        continue
                    stack[top, 0] = a0
                    stack[top, 1] = a1
                    stack[top, 2] = b0
                    stack[top, 3] = b1
                    stack[top, 4] = c0
                    stack[top, 5] = c1
                    top += 1


def peano_kernel(A: NDArray, B: NDArray, C: NDArray, leaf: int) -> None:
    """C += A @ B by 3 x 3 x 3 splitting, children in 3D Peano order.

    The Peano matrix product of M. Bader and C. Zenger, "Cache oblivious
    matrix multiplication using an element ordering based on a Peano curve",
    Linear Algebra and its Applications 417 (2006), 301-313.

    Each range (i0, i1, k0, k1, j0, j1) longer than leaf in some dimension
    is cut into thirds in that dimension (a dimension no longer than leaf
    stays whole), and the 27 children are visited along the 3D Peano
    curve (peano_curve_3d): a serpentine with j slowest and i fastest, in
    which each child runs its three axes forwards or backwards (flags
    fi, fk, fj on the stack) so that it starts next to where the child
    before it ended. For n = leaf * 3^L the leaves are done exactly in the
    order peano_curve_3d(L): a step changes one block index, so
    consecutive leaf products share one of their three blocks and the
    other two move to a neighbouring block. Like recursive_kernel
    it is cache-oblivious. With the matrices also stored along the Peano
    curve (trace_matmul(..., layout="peano")) and leaf 1, every access is
    next to the one before. With larger leaves this holds between leaves:
    each leaf block is one contiguous stretch of memory, and consecutive
    leaves use, in each matrix, the same block or the one just before or
    after it in memory. Inside a leaf the vectorisable ikj loop over row
    views jumps within that stretch.
    Memory: 26 * O(log_3(n / leaf)) stack rows.
    Cost: 2 n m p flops.
    """
    n, m = A.shape
    p = B.shape[1]
    stack = np.empty((27 * 64, 9), dtype=np.int64)
    stack[0, 0] = 0
    stack[0, 1] = n
    stack[0, 2] = 0
    stack[0, 3] = m
    stack[0, 4] = 0
    stack[0, 5] = p
    stack[0, 6] = 0
    stack[0, 7] = 0
    stack[0, 8] = 0
    top = 1
    while top > 0:
        top -= 1
        i0 = stack[top, 0]
        i1 = stack[top, 1]
        k0 = stack[top, 2]
        k1 = stack[top, 3]
        j0 = stack[top, 4]
        j1 = stack[top, 5]
        fi = stack[top, 6]
        fk = stack[top, 7]
        fj = stack[top, 8]
        if i1 - i0 <= leaf and k1 - k0 <= leaf and j1 - j0 <= leaf:
            w = j1 - j0
            for i in range(i0, i1):
                Ci = C[i, j0:j1]
                for k in range(k0, k1):
                    a = A[i, k]
                    Bk = B[k, j0:j1]
                    for j in range(w):
                        Ci[j] += a * Bk[j]
            continue
        # push the 27 children in reverse visit order, so the first pops first
        for t in range(26, -1, -1):
            bj = t // 9
            bk = (t // 3) % 3
            if bj % 2 == 1:
                bk = 2 - bk
            bi = t % 3
            if (bk + bj) % 2 == 1:
                bi = 2 - bi
            # position of the child in the parent, after the parent's flips
            pi = 2 - bi if fi == 1 else bi
            pk = 2 - bk if fk == 1 else bk
            pj = 2 - bj if fj == 1 else bj
            if i1 - i0 > leaf:
                a0 = i0 + (i1 - i0) * pi // 3
                a1 = i0 + (i1 - i0) * (pi + 1) // 3
            else:
                a0 = i0 if pi == 0 else i1
                a1 = i1
            if k1 - k0 > leaf:
                b0 = k0 + (k1 - k0) * pk // 3
                b1 = k0 + (k1 - k0) * (pk + 1) // 3
            else:
                b0 = k0 if pk == 0 else k1
                b1 = k1
            if j1 - j0 > leaf:
                c0 = j0 + (j1 - j0) * pj // 3
                c1 = j0 + (j1 - j0) * (pj + 1) // 3
            else:
                c0 = j0 if pj == 0 else j1
                c1 = j1
            if a1 <= a0 or b1 <= b0 or c1 <= c0:
                continue
            stack[top, 0] = a0
            stack[top, 1] = a1
            stack[top, 2] = b0
            stack[top, 3] = b1
            stack[top, 4] = c0
            stack[top, 5] = c1
            stack[top, 6] = fi ^ ((bk + bj) % 2)
            stack[top, 7] = fk ^ ((bi + bj) % 2)
            stack[top, 8] = fj ^ ((bi + bk) % 2)
            top += 1


def strided_sum_kernel(x: NDArray, stride: int, out: NDArray) -> None:
    """out[0] = sum of x[::stride], as a plain loop (streaming reads; one
    chain of dependent additions, so stride 1 stays below what memory can
    deliver).

    Memory: one pass over x; with stride 8 every access lands in a new
    cache line. The hardware prefetcher recognises the constant stride and
    loads ahead, so this measures bandwidth, not latency.
    Cost: len(x) / stride additions.
    """
    s = 0.0
    for i in range(0, x.shape[0], stride):
        s += x[i]
    out[0] = s


def pointer_chase_kernel(nxt: NDArray, steps: int, out: NDArray) -> None:
    """Follow j <- nxt[j] from j = 0 for `steps` steps; out[0] = final j.

    Every load needs the result of the previous one, so nothing can be
    prefetched or overlapped: the time per step is the latency of the
    memory level that holds nxt (with nxt from random_cycle).
    Cost: `steps` dependent loads.
    """
    j = 0
    for _ in range(steps):
        j = nxt[j]
    out[0] = j


# Relaxation sweeps for -Laplace(u) = f on a padded (N + 2) x (N + 2) grid
# (boundary rows and columns are 0 and never written). Loops written with
# prange may run in parallel: prange is the builtin range here, and
# benchmarks/bench_parallel.py rebinds numprog.part1.ch08_hardware.hardware.prange to
# numba.prange before compiling with numba.njit(parallel=True).
prange = range


def jacobi_sweep_kernel(u: NDArray, f: NDArray, h2: float, out: NDArray) -> None:
    """One Jacobi sweep: out = neighbour average of the *old* u plus h^2 f / 4.

    Every point only reads u and only writes out, so all rows are
    independent: the outer loop is a prange and can run on all cores.
    Cost: 6 flops and 5 loads (4 neighbours of u, 1 of f) per interior point.
    """
    n = u.shape[0] - 1
    for i in prange(1, n):
        for j in range(1, n):
            out[i, j] = 0.25 * (
                u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1] + h2 * f[i, j]
            )


def gauss_seidel_sweep_kernel(u: NDArray, f: NDArray, h2: float) -> None:
    """One lexicographic Gauss-Seidel sweep, in place.

    Point (i, j) uses the new values of (i - 1, j) and (i, j - 1), so the
    loop carries a dependency from one point to the next: it is inherently
    sequential (a wavefront could still run each anti-diagonal in parallel).
    Cost: 6 flops per interior point, one pass over memory.
    """
    n = u.shape[0] - 1
    for i in range(1, n):
        for j in range(1, n):
            u[i, j] = 0.25 * (
                u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1] + h2 * f[i, j]
            )


def red_black_sweep_kernel(u: NDArray, f: NDArray, h2: float) -> None:
    """One red-black Gauss-Seidel sweep, in place: red points, then black.

    A red point ((i + j) even) only has black neighbours and vice versa, so
    each half sweep is as parallel as Jacobi (prange over rows) while
    converging like Gauss-Seidel. Each half sweep touches every row with
    stride 2, so it moves through memory twice.
    Cost: 6 flops per interior point, two passes over memory.
    """
    n = u.shape[0] - 1
    for color in range(2):
        for i in prange(1, n):
            start = 1 + (i + 1 + color) % 2  # first j with (i + j) % 2 == color
            for j in range(start, n, 2):
                u[i, j] = 0.25 * (
                    u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1] + h2 * f[i, j]
                )


VARIANTS: dict[str, Callable[..., None]] = {
    "ijk": ijk_kernel,
    "ikj": ikj_kernel,
    "jki": jki_kernel,
    "blocked": blocked_kernel,
    "recursive": recursive_kernel,
    "peano": peano_kernel,
}


# --------------------------------------------------------------------------
# Public wrappers
# --------------------------------------------------------------------------


def _prepare(
    A: ArrayLike, B: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Validate a product A @ B; return contiguous float64 A, B and C = 0."""
    if np.iscomplexobj(A) or np.iscomplexobj(B):
        raise ValueError("complex matrices are not supported (real only)")
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"need 2-D matrices, got shapes {A.shape} and {B.shape}")
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"inner dimensions differ: {A.shape} @ {B.shape}")
    return A, B, np.zeros((A.shape[0], B.shape[1]))


def _check_size(value: int, name: str) -> int:
    """Return value if it is an integer >= 1, else raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return int(value)


def matmul_ijk(A: ArrayLike, B: ArrayLike) -> NDArray[np.float64]:
    """A @ B with loop order i, j, k: inner loop walks down a column of B.

    Raises:
        ValueError: for complex, non-2-D or non-matching inputs.

    Cost: 2 n m p flops; one new cache line of B per inner step.
    """
    A, B, C = _prepare(A, B)
    ijk_kernel(A, B, C)
    return C


def matmul_ikj(A: ArrayLike, B: ArrayLike) -> NDArray[np.float64]:
    """A @ B with loop order i, k, j: inner loop walks along rows of B and C.

    Raises:
        ValueError: for complex, non-2-D or non-matching inputs.

    Cost: 2 n m p flops; stride-1 access, 8 doubles per cache line used.
    """
    A, B, C = _prepare(A, B)
    ikj_kernel(A, B, C)
    return C


def matmul_jki(A: ArrayLike, B: ArrayLike) -> NDArray[np.float64]:
    """A @ B with loop order j, k, i: inner loop walks down columns of A and C.

    Raises:
        ValueError: for complex, non-2-D or non-matching inputs.

    Cost: 2 n m p flops; two new cache lines per inner step (worst case).
    """
    A, B, C = _prepare(A, B)
    jki_kernel(A, B, C)
    return C


def matmul_blocked(A: ArrayLike, B: ArrayLike, b: int = 64) -> NDArray[np.float64]:
    """A @ B in b x b tiles; sizes need not be multiples of b.

    Raises:
        ValueError: for complex, non-2-D or non-matching inputs, or
            a block size b that is not an integer >= 1.

    Cost: 2 n m p flops; each tile of B is reused for b rows of A while the
    three tiles (3 b^2 * 8 bytes) stay in cache.
    """
    b = _check_size(b, "block size b")
    A, B, C = _prepare(A, B)
    blocked_kernel(A, B, C, b)
    return C


def matmul_recursive(A: ArrayLike, B: ArrayLike, leaf: int = 32) -> NDArray[np.float64]:
    """A @ B by recursive quadrant splitting down to leaf x leaf blocks.

    Raises:
        ValueError: for complex, non-2-D or non-matching inputs, or
            a leaf size that is not an integer >= 1.

    Cost: 2 n m p flops; cache-oblivious blocking (every cache level sees
    subproblems that fit), O(log(n / leaf)) extra memory.
    """
    leaf = _check_size(leaf, "leaf size")
    A, B, C = _prepare(A, B)
    recursive_kernel(A, B, C, leaf)
    return C


def matmul_peano(A: ArrayLike, B: ArrayLike, leaf: int = 27) -> NDArray[np.float64]:
    """A @ B by 3 x 3 x 3 splitting in 3D Peano order down to leaf blocks.

    Sizes need not be powers of 3: a range is cut into thirds of nearly
    equal length (some may be empty). See peano_kernel.

    Raises:
        ValueError: for complex, non-2-D or non-matching inputs, or a leaf
            size that is not an integer >= 1.

    Cost: 2 n m p flops; cache-oblivious like matmul_recursive,
    O(log_3(n / leaf)) extra memory.
    """
    leaf = _check_size(leaf, "leaf size")
    A, B, C = _prepare(A, B)
    peano_kernel(A, B, C, leaf)
    return C


def recursive_leaf_order(n: int, leaf: int) -> NDArray[np.intp]:
    """Starts (i0, k0, j0) of the leaves of matmul_recursive for n x n inputs.

    Same split rule and visit order as recursive_kernel, in pure Python, for
    drawing the order in the notebook. Shape (number of leaves, 3).
    Raises ValueError if n // leaf > 64 (the figure would be unreadable).
    Cost: O((n / leaf)^3).
    """
    leaf = _check_size(leaf, "leaf size")
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if n // leaf > 64:
        raise ValueError(f"n // leaf must be <= 64, got {n // leaf}")
    starts: list[tuple[int, int, int]] = []
    stack = [(0, n, 0, n, 0, n)]
    while stack:
        i0, i1, k0, k1, j0, j1 = stack.pop()
        if i1 - i0 <= leaf and k1 - k0 <= leaf and j1 - j0 <= leaf:
            starts.append((i0, k0, j0))
            continue
        halves = []
        for lo, hi in ((i0, i1), (k0, k1), (j0, j1)):
            mid = (lo + hi + 1) // 2 if hi - lo > leaf else hi
            halves.append([(a, b) for a, b in ((lo, mid), (mid, hi)) if b > a])
        children = [
            (*ri, *rk, *rj) for ri in halves[0] for rj in halves[2] for rk in halves[1]
        ]
        stack.extend(reversed(children))
    return np.array(starts, dtype=np.intp).reshape(-1, 3)


def random_cycle(n: int, seed: int = 0) -> NDArray[np.int64]:
    """Successor array of one random cycle through all n slots.

    Following j <- nxt[j] from any start visits every slot exactly once
    before returning, in an order the prefetcher cannot predict: the input
    for pointer_chase_kernel.
    Cost: O(n).
    """
    n = _check_size(n, "n")
    order = np.random.default_rng(seed).permutation(n)
    nxt = np.empty(n, dtype=np.int64)
    nxt[order] = np.roll(order, -1)
    return nxt


# --------------------------------------------------------------------------
# Timing and stored benchmark results
# --------------------------------------------------------------------------

REQUIRED_META = (
    "cpu",
    "pinned_cpu",
    "l1d_bytes",
    "l1d_ways",
    "line_bytes",
    "l2_bytes",
    "l3_bytes",
    "governor",
    "power_profile",
    "blas",
    "blas_threads",
    "numpy",
    "numba",
    "python",
    "date",
    "commit",
)
_COLUMNS = ("variant", "n", "block", "repeats", "median_s", "min_s")


def median_time(
    fn: Callable[[], object],
    repeats: int = 5,
    warmup: int = 1,
    setup: Callable[[], object] | None = None,
    number: int = 1,
) -> float:
    """Median wall time of one call of fn, in seconds.

    Runs fn `warmup` times untimed (compilation, caches), then takes
    `repeats` samples. Each sample calls setup() untimed and then fn()
    `number` times under time.perf_counter; the result is the median sample
    divided by `number`. The median ignores outliers from interrupts.

    Raises:
        ValueError: if repeats or number is < 1.

    Cost: (warmup + repeats * number) calls of fn.
    """
    if repeats < 1 or number < 1:
        raise ValueError(f"repeats and number must be >= 1, got {repeats}, {number}")
    for _ in range(warmup):
        fn()
    samples = np.empty(repeats)
    for r in range(repeats):
        if setup is not None:
            setup()
        start = time.perf_counter()
        for _ in range(number):
            fn()
        samples[r] = time.perf_counter() - start
    return float(np.median(samples)) / number


def gflops(n: int, m: int, p: int, seconds: float) -> float:
    """GFLOP/s of an (n x m) @ (m x p) product that took `seconds`.

    Cost: O(1).
    """
    return 2.0 * n * m * p / seconds / 1e9


# --------------------------------------------------------------------------
# Roofline model
# --------------------------------------------------------------------------


def kernel_counts(kernel: str, n: int) -> tuple[float, float]:
    """(flops, bytes) of one call of a kernel, with ideal cache reuse.

    The bytes are the compulsory traffic: every input element is loaded
    once and every output element stored once, as if the cache were large
    enough to keep everything that is reused. Real loop orders can move
    much more (chapter 8's whole point); the model gives the best case.

        "sum"     sum of n doubles: n adds, 8n bytes
        "jacobi"  one sweep on an n x n grid: 6 flops per point (3 adds to
                  sum the four neighbours, the product h^2 f, the add that
                  includes it and the factor 1/4, as in
                  jacobi_sweep_kernel), u read once (its neighbours
                  come from the cache), f read, out written: 24 bytes per
                  point. Write-allocate caches also read out first (32).
        "matmul"  n x n times n x n: 2n^3 flops, A and B read and C
                  written once: 24 n^2 bytes
        "matvec"  n x n times a vector: 2n^2 flops, A and x read and y
                  written once: 8 n^2 + 16 n bytes. Every element of A
                  is used once, so no loop order or blocking can raise
                  the intensity above 1/4.

    Raises:
        ValueError: for an unknown kernel or n < 1.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if kernel == "sum":
        return float(n), 8.0 * n
    if kernel == "jacobi":
        return 6.0 * n * n, 24.0 * n * n
    if kernel == "matmul":
        return 2.0 * n**3, 24.0 * n * n
    if kernel == "matvec":
        return 2.0 * n * n, 8.0 * n * n + 16.0 * n
    raise ValueError(
        f"unknown kernel {kernel!r}, use 'sum', 'jacobi', 'matmul' or 'matvec'"
    )


def arithmetic_intensity(kernel: str, n: int) -> float:
    """Flops per byte of memory traffic (ideal reuse, see kernel_counts).

    sum 1/8 and jacobi 1/4 whatever n is, matvec just below 1/4; matmul
    n/12 grows with n, which is why, of these four kernels, only the matrix
    product can reach the compute peak.

    This counts the compulsory traffic of a whole product, including the
    store of C (24 n^2 bytes). The tile view of cache blocking counts
    differently: one b x b tile update with the C tile kept in cache loads
    only the A and B tiles, 2b^3 flops on 16 b^2 bytes = b/8. Both grow
    linearly in the size; the factor 3/2 between them is the C traffic.
    """
    flops, moved = kernel_counts(kernel, n)
    return flops / moved


def roofline(
    intensity: ArrayLike, peak_gflops: float, bandwidth_gbs: float
) -> NDArray[np.float64]:
    """Attainable GFLOP/s = min(peak, intensity * bandwidth).

    A kernel with I flops per byte cannot run faster than the memory can
    feed it (I * bandwidth) nor faster than the cores can compute (peak).
    On log-log axes this is a slanted line (memory-bound) that meets a
    horizontal line (compute-bound) at the ridge point.

    Raises:
        ValueError: if peak or bandwidth is not positive.
    """
    if peak_gflops <= 0 or bandwidth_gbs <= 0:
        raise ValueError("peak and bandwidth must be positive")
    intensity = np.asarray(intensity, dtype=np.float64)
    return np.minimum(peak_gflops, intensity * bandwidth_gbs)


def ridge_intensity(peak_gflops: float, bandwidth_gbs: float) -> float:
    """Intensity where the roofs meet: kernels below it are memory-bound.

    Raises:
        ValueError: if peak or bandwidth is not positive.
    """
    if peak_gflops <= 0 or bandwidth_gbs <= 0:
        raise ValueError("peak and bandwidth must be positive")
    return peak_gflops / bandwidth_gbs


def _check_threads(p: ArrayLike) -> NDArray[np.float64]:
    p = np.asarray(p, dtype=np.float64)
    if np.any(p < 1):
        raise ValueError("the number of processors p must be >= 1")
    return p


def _check_fraction(f: float) -> float:
    if not 0.0 <= f <= 1.0:
        raise ValueError(f"the serial fraction must lie in [0, 1], got {f}")
    return float(f)


def amdahl_speedup(serial_fraction: float, p: ArrayLike) -> NDArray[np.float64]:
    """Amdahl's law: S(p) = 1 / (f + (1 - f) / p) for a fixed problem size.

    A fraction f of the one-thread run time cannot be parallelised, so no
    number of processors gets the speedup above 1 / f: with f = 5 % at most
    20, however many cores. This is strong scaling: the same problem, more
    processors.

    Raises:
        ValueError: if f is outside [0, 1] or some p < 1.
    """
    f = _check_fraction(serial_fraction)
    p = _check_threads(p)
    return 1.0 / (f + (1.0 - f) / p)


def gustafson_speedup(serial_fraction: float, p: ArrayLike) -> NDArray[np.float64]:
    """Gustafson's law: S(p) = f + (1 - f) p when the problem grows with p.

    Here f is the serial fraction of the *parallel* run. If every processor
    keeps the same amount of work (weak scaling), the parallel part grows
    with p and the speedup grows without bound. Amdahl and Gustafson do not
    contradict each other; they answer different questions.

    Raises:
        ValueError: if f is outside [0, 1] or some p < 1.
    """
    f = _check_fraction(serial_fraction)
    p = _check_threads(p)
    return f + (1.0 - f) * p


def karp_flatt(speedup: ArrayLike, p: ArrayLike) -> NDArray[np.float64]:
    """Experimentally determined serial fraction e = (1/S - 1/p) / (1 - 1/p).

    Amdahl's law solved for f, one value per measurement (p > 1). If the
    code really had a fixed serial part, e would be the same for every p. An
    e that grows with p points to overhead that grows with the processor
    count instead: synchronisation, load imbalance, or a shared resource
    such as memory bandwidth that saturates.

    Raises:
        ValueError: if some p <= 1 or some speedup is not positive.
    """
    S = np.asarray(speedup, dtype=np.float64)
    p = _check_threads(p)
    if np.any(p <= 1):
        raise ValueError("karp_flatt needs p > 1")
    if np.any(S <= 0):
        raise ValueError("speedups must be positive")
    return (1.0 / S - 1.0 / p) / (1.0 - 1.0 / p)


def fit_amdahl(p: ArrayLike, speedup: ArrayLike) -> float:
    """Serial fraction f of the Amdahl curve that best fits measured speedups.

    1/S = f + (1 - f)/p is linear in f: with x = 1 - 1/p and y = 1/S - 1/p
    it reads y = f x, so the least-squares f is (x . y) / (x . x), clipped
    to [0, 1]. Points with p = 1 carry no information (x = 0).

    Raises:
        ValueError: if the arrays differ in length, no p > 1 is given, or a
            speedup is not positive.
    """
    p = _check_threads(p)
    S = np.asarray(speedup, dtype=np.float64)
    if p.shape != S.shape:
        raise ValueError("p and speedup must have the same shape")
    if np.any(S <= 0):
        raise ValueError("speedups must be positive")
    x, y = 1.0 - 1.0 / p, 1.0 / S - 1.0 / p
    if not np.any(x > 0):
        raise ValueError("need at least one measurement with p > 1")
    return float(np.clip((x @ y) / (x @ x), 0.0, 1.0))


def bandwidth_gbs(n_bytes: float, seconds: float) -> float:
    """Bandwidth in GB/s (10^9 bytes per second) of moving n_bytes.

    Raises:
        ValueError: if seconds is not positive.
    """
    if seconds <= 0:
        raise ValueError(f"seconds must be positive, got {seconds}")
    return n_bytes / seconds / 1e9


# --------------------------------------------------------------------------
# Cache simulator: replay the address stream of a kernel through an LRU cache
# --------------------------------------------------------------------------


class _TracedRow:
    """A row view C[i, j0:j1] of a TracedMatrix; element accesses are logged."""

    def __init__(self, matrix: "TracedMatrix", i: int, j0: int) -> None:
        self._m, self._i, self._j0 = matrix, i, j0

    def __getitem__(self, j: int) -> float:
        return self._m[self._i, self._j0 + j]

    def __setitem__(self, j: int, value: float) -> None:
        self._m[self._i, self._j0 + j] = value


class TracedMatrix:
    """A float64 matrix that logs the address of every element access.

    Supports exactly what the matmul kernels use: .shape, M[i, j] reads and
    writes, and row views M[i, j0:j1]. Every access appends
    base + 8 * position(i, j) to the shared `log` list (and `tag` to
    `tags`), so running a kernel on TracedMatrix inputs records its true
    memory access stream while it still computes the right result. The
    position is i * cols + j (row-major), or index[i, j] for another
    layout, e.g. index = visit_index(peano_curve(L)) for a matrix stored
    along the Peano curve.
    Pure Python: about a microsecond per access.
    """

    def __init__(
        self,
        values: ArrayLike,
        base: int,
        log: list[int],
        tags: list[int],
        tag: int,
        index: ArrayLike | None = None,
    ) -> None:
        self.values = np.array(values, dtype=np.float64)
        if self.values.ndim != 2:
            raise ValueError("TracedMatrix needs a 2-D array")
        self.shape = self.values.shape
        self.base = int(base)
        self._log, self._tags, self._tag = log, tags, tag
        self._index = None
        if index is not None:
            index = np.asarray(index)
            size = self.values.size
            if (
                not np.issubdtype(index.dtype, np.integer)
                or index.shape != self.shape
                or not np.array_equal(np.sort(index.ravel()), np.arange(size))
            ):
                raise ValueError(
                    "index must be an integer permutation of 0 .. size - 1 "
                    "of the matrix's shape"
                )
            self._index = index.tolist()

    def _address(self, i: int, j: int) -> int:
        self._tags.append(self._tag)
        if self._index is None:
            position = i * self.shape[1] + j
        else:
            position = self._index[i][j]
        address = self.base + 8 * position
        self._log.append(address)
        return address

    def __getitem__(self, index: tuple) -> object:
        i, j = index
        if isinstance(j, slice):
            return _TracedRow(self, int(i), j.start or 0)
        self._address(i, j)
        return float(self.values[i, j])

    def __setitem__(self, index: tuple, value: float) -> None:
        i, j = index
        self._address(i, j)
        self.values[i, j] = value


def trace_matmul(
    variant: str,
    n: int,
    block: int = 8,
    seed: int = 0,
    layout: Literal["row_major", "peano"] = "row_major",
) -> tuple[NDArray[np.int64], NDArray[np.int8], NDArray[np.float64]]:
    """Run a matmul kernel on n x n traced matrices and return its accesses.

    A, B and C lie one after the other in memory (A at address 0), as three
    separate allocations would. `block` is the tile size of "blocked" and
    the leaf size of "recursive" and "peano". With layout="peano" each
    matrix is stored along peano_curve (n must be a power of 3): element
    (i, j) sits at position visit_index(peano_curve(L))[i, j] of its matrix.

    Returns:
        (addresses, tags, C): byte address of every element access in
        program order, which matrix it belongs to (0 = A, 1 = B, 2 = C),
        and the computed product (to check the trace did not change it).

    Raises:
        ValueError: for an unknown variant or layout, n < 1, block < 1, or
            layout="peano" with n not a power of 3.

    Cost: one Python-level access per load or store, from 2 n^3 + 2 n^2
    (ijk) up to 4 n^3 (blocked, recursive and peano with block 1).
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, use one of {list(VARIANTS)}")
    n, block = _check_size(n, "n"), _check_size(block, "block")
    index = None
    if layout == "peano":
        level = round(np.log(n) / np.log(3))
        if 3**level != n:
            raise ValueError(f"layout 'peano' needs n = 3^L, got n = {n}")
        index = visit_index(peano_curve(level))
    elif layout != "row_major":
        raise ValueError(f"layout must be 'row_major' or 'peano', got {layout!r}")
    rng = np.random.default_rng(seed)
    log: list[int] = []
    tags: list[int] = []
    size = 8 * n * n
    A = TracedMatrix(rng.standard_normal((n, n)), 0, log, tags, 0, index)
    B = TracedMatrix(rng.standard_normal((n, n)), size, log, tags, 1, index)
    C = TracedMatrix(np.zeros((n, n)), 2 * size, log, tags, 2, index)
    if variant in ("blocked", "recursive", "peano"):
        VARIANTS[variant](A, B, C, block)
    else:
        VARIANTS[variant](A, B, C)
    return np.array(log, dtype=np.int64), np.array(tags, dtype=np.int8), C.values


def stencil_trace(curve: ArrayLike) -> NDArray[np.int64]:
    """Address stream of a 5-point stencil sweep over a grid stored along a curve.

    The N x N grid of doubles is laid out in memory in the order of `curve`
    (cell c has address 8 * visit_index(curve)[c]) and swept in the same
    order; at every cell the sweep reads the cell and its up, down, left
    and right neighbours (those inside the grid), as a Jacobi or
    Gauss-Seidel sweep does.

    Raises:
        ValueError: as visit_index.

    Cost: O(N^2), vectorised.
    """
    cells = np.asarray(curve)
    index = visit_index(cells)
    N = index.shape[0]
    offsets = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    nb = cells[:, None, :] + offsets[None, :, :]
    inside = np.all((nb >= 0) & (nb < N), axis=-1)
    nb = np.clip(nb, 0, N - 1)
    addresses = np.where(inside, 8 * index[nb[..., 0], nb[..., 1]], -1).ravel()
    return addresses[addresses >= 0].astype(np.int64)


@dataclass(frozen=True)
class CacheStats:
    """Outcome of simulate_cache.

    Attributes:
        accesses: number of accesses replayed.
        misses: accesses whose cache line was not in the cache.
        misses_by_tag: misses per tag value (e.g. per matrix), if tags given.
    """

    accesses: int
    misses: int
    misses_by_tag: dict[int, int]

    @property
    def miss_rate(self) -> float:
        return self.misses / self.accesses if self.accesses else 0.0


def simulate_cache(
    addresses: ArrayLike,
    cache_bytes: int,
    line_bytes: int = 64,
    ways: int = 8,
    tags: ArrayLike | None = None,
) -> CacheStats:
    """Replay byte addresses through a set-associative LRU cache.

    The cache holds cache_bytes / line_bytes lines in sets of `ways` lines.
    Address a belongs to line a // line_bytes, which may only live in set
    line % n_sets. A hit moves the line to the most-recently-used end of
    its set; a miss loads it and, if the set is full, evicts the least
    recently used line. ways = number of lines gives a fully associative
    cache, ways = 1 a direct-mapped one. Reads and writes are treated alike
    (write-allocate), and there is a single level: misses are lines that
    must come from further away.

    Raises:
        ValueError: unless line_bytes and the number of sets are powers of
            two and cache_bytes is a multiple of line_bytes * ways.

    Cost: O(len(addresses) * ways), pure Python.
    """
    if line_bytes < 1 or line_bytes & (line_bytes - 1):
        raise ValueError(f"line_bytes must be a power of two, got {line_bytes}")
    if ways < 1 or cache_bytes < line_bytes * ways or cache_bytes % (line_bytes * ways):
        raise ValueError("cache_bytes must be a positive multiple of line_bytes * ways")
    n_sets = cache_bytes // (line_bytes * ways)
    if n_sets & (n_sets - 1):
        raise ValueError(f"the number of sets must be a power of two, got {n_sets}")
    lines = np.asarray(addresses, dtype=np.int64) // line_bytes
    set_index = (lines % n_sets).tolist()
    line_tags = (lines // n_sets).tolist()
    owner = [0] * len(set_index) if tags is None else np.asarray(tags).tolist()
    sets: list[list[int]] = [[] for _ in range(n_sets)]
    misses_by_tag: dict[int, int] = {}
    misses = 0
    for s, t, who in zip(set_index, line_tags, owner, strict=True):
        cached = sets[s]
        if t in cached:
            if cached[-1] != t:  # move to the most-recently-used end
                cached.remove(t)
                cached.append(t)
            continue
        misses += 1
        misses_by_tag[who] = misses_by_tag.get(who, 0) + 1
        if len(cached) == ways:
            del cached[0]  # least recently used
        cached.append(t)
    return CacheStats(len(set_index), misses, misses_by_tag if tags is not None else {})


@dataclass(frozen=True, eq=False)
class BenchmarkRecord:
    """One measured point: `variant` at size n (block size, 0 if none)."""

    variant: str
    n: int
    block: int
    repeats: int
    median_s: float
    min_s: float


@dataclass(frozen=True, eq=False)
class BenchmarkTable:
    """A benchmark CSV: machine description `meta` plus the records."""

    meta: dict[str, str]
    records: tuple[BenchmarkRecord, ...]

    def variants(self) -> list[str]:
        """Variant names in order of first appearance."""
        return list(dict.fromkeys(r.variant for r in self.records))

    def series(
        self, variant: str, x: Literal["n", "block"] = "n"
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """(x, GFLOP/s) of one variant, sorted by x, for square n x n products.

        Raises KeyError for a variant that is not in the table.
        """
        recs = [r for r in self.records if r.variant == variant]
        if not recs:
            raise KeyError(f"no variant {variant!r}, have {self.variants()}")
        recs.sort(key=lambda r: getattr(r, x))
        xs = np.array([getattr(r, x) for r in recs], dtype=np.int64)
        g = np.array([gflops(r.n, r.n, r.n, r.median_s) for r in recs])
        return xs, g


def write_results(
    path: Path, records: Sequence[BenchmarkRecord], meta: Mapping[str, str]
) -> None:
    """Write records as CSV with `# key: value` header lines for meta.

    Sizes are written as integers and times as repr(float(t)), so NumPy
    scalars are accepted too and every time reads back exactly.

    Raises:
        ValueError: if a meta key contains ':' or a meta entry spans more
            than one line.
    """
    for key, value in meta.items():
        if "\n" in f"{key}{value}" or ":" in key:
            raise ValueError(f"meta entry {key!r} must be one line without ':'")
    with open(path, "w", newline="") as fh:
        for key, value in meta.items():
            fh.write(f"# {key}: {value}\n")
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(_COLUMNS)
        for r in records:
            writer.writerow(
                [
                    r.variant,
                    int(r.n),
                    int(r.block),
                    int(r.repeats),
                    repr(float(r.median_s)),
                    repr(float(r.min_s)),
                ]
            )


def read_results(path: Path) -> BenchmarkTable:
    """Read a CSV written by write_results."""
    return _parse_results(Path(path).read_text())


def _parse_results(text: str) -> BenchmarkTable:
    meta: dict[str, str] = {}
    body = []
    for line in text.splitlines():
        if line.startswith("# "):
            key, _, value = line[2:].partition(": ")
            meta[key] = value
        elif line:
            body.append(line)
    rows = csv.reader(body)
    if tuple(next(rows, ())) != _COLUMNS:
        raise ValueError(f"expected the header row {','.join(_COLUMNS)}")
    records = tuple(
        BenchmarkRecord(v, int(n), int(b), int(rep), float(med), float(mn))
        for v, n, b, rep, med, mn in rows
    )
    return BenchmarkTable(meta, records)


def load_results(name: str) -> BenchmarkTable:
    """Load the stored measurements numprog/data/<name>.csv shipped with the package.

    Works from the source tree and from the installed wheel (the browser).
    Raises FileNotFoundError if the file does not exist.
    """
    resource = importlib.resources.files("numprog") / "data" / f"{name}.csv"
    if not resource.is_file():
        raise FileNotFoundError(
            f"no stored results {name!r}; run benchmarks/bench_matmul.py"
        )
    return _parse_results(resource.read_text())
