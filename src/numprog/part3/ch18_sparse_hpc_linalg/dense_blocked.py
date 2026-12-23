"""Chapter 3.5: dense factorisations that move less data.

Gaussian elimination does (2/3) n^3 flops whichever way the loops run, but
the time is set by how often each number travels between slow and fast
memory, or between processes. The textbook right-looking LU of chapter 4
sweeps the whole trailing matrix once per column: about n^3 / 3 words
loaded and n^3 / 3 stored for (2/3) n^3 flops, one word per flop, so it
runs at memory speed.

Blocking regroups the same operations. Factor a panel of b columns (with
partial pivoting inside the panel), solve a small triangular system for the
block row to its right (TRSM), and update the trailing matrix with one
matrix-matrix product (GEMM) of inner dimension b. The GEMM uses every
loaded word b times, so the traffic falls like n^3 / b, as long as the
tiles of the product fit in fast memory. Past that point the cache thrashes
and the traffic goes back up: that block size is the cache.

Between processes the same idea is called communication avoiding. A tall
and skinny matrix (m >> n) distributed by rows can be QR-factorised column
by column, but every Householder reflection needs a global norm and a
global dot product: about 2 n reductions, each log2 p messages deep. TSQR
instead factors every local block at once and then combines the small R
factors pairwise along a reduction tree: log2 p messages deep in total,
the minimum possible, and for a matrix of full column rank the R is the
same up to the signs of its rows.

Contents:
    blocked LU          BlockedLU, lu_blocked, blocked_lu_counts
    cache replay        blocked_lu_trace, blocked_lu_cache_misses
    tall-skinny QR      ParallelQRResult, tsqr, householder_qr_parallel,
                        qr_comm_cost

Conventions:
    - LU follows chapter 4: P A = L R with L unit lower triangular and R
      upper triangular; in exact arithmetic lu_blocked chooses the pivots of
      linear_direct.lu_partial_pivot (the panel sees fully updated columns).
      Rounding can break a tie between two candidates differently.
    - "Words moved" counts float64 numbers loaded from or stored to slow
      memory. blocked_lu_counts is the ideal tile model (every kernel call
      loads its operands and stores its results once);
      blocked_lu_cache_misses replays the access stream through chapter 8's
      LRU cache simulator with one word per line, so misses are the words
      loaded (writing modified words back is not counted).
    - The parallel QRs run in chapter 3.4's SPMD simulator. The matrix is
      already distributed by rows (rank r owns block_ranges(m, p)[r]), so
      distributing it costs no messages. Every rank needs at least n rows.
    - With alpha = 1, beta = gamma = 0 the simulated time is the number of
      messages on the critical path (the latency count).
"""

from dataclasses import dataclass
from math import ceil, log2

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch02_interpolation.least_squares import qr_householder
from numprog.part1.ch04_direct_solvers.linear_direct import (
    check_square_system,
    default_pivot_tol,
    unpack_lu,
)
from numprog.part1.ch08_hardware.hardware import CacheStats, simulate_cache
from numprog.part3.ch19_parallel_algorithms import comm as cm
from numprog.part3.ch19_parallel_algorithms import parallel as par

Array = NDArray[np.float64]


def _check_block(b: object) -> int:
    if isinstance(b, bool) or not isinstance(b, int | np.integer) or b < 1:
        raise ValueError(f"b must be a positive integer, got {b!r}")
    return int(b)


def _check_n(n: object) -> int:
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    return int(n)


def _tiles(start: int, stop: int, b: int) -> list[tuple[int, int]]:
    return [(s, min(s + b, stop)) for s in range(start, stop, b)]


# --------------------------------------------------------------------------
# Blocked LU
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class BlockedLU:
    """Outcome of lu_blocked.

    Attributes:
        P: permutation matrix with P A = L R.
        L: unit lower triangular factor.
        R: upper triangular factor.
        perm: the row order as an index vector (P = eye(n)[perm]).
        b: block size (panel width).
        flops: floating-point operations performed (independent of b).
        words_moved: words between slow and fast memory in the tile model
            (blocked_lu_counts).
    """

    P: Array
    L: Array
    R: Array
    perm: NDArray[np.intp]
    b: int
    flops: int
    words_moved: int


def blocked_lu_counts(n: int, b: int) -> tuple[int, int]:
    """Flops and words moved of right-looking blocked LU (tile model).

    Step k factors the panel A[k:, k:k+w], w = min(b, n - k), then
    computes the block row U12 = L11^-1 A12 tile by tile and updates the
    trailing matrix A22 -= L21 U12 in b x b tiles. The model assumes the
    operands of every kernel call fit in fast memory and counts
        panel   read and write the m x w panel           2 m w
        TRSM    per column tile (width c): L11 + tile     w^2 + 2 w c
        GEMM    per tile (r x c): C in and out, L, U      2 r c + r w + w c
    with m = n - k. The GEMM term dominates: about 4 n^3 / (3 b) words,
    falling like 1 / b. The flops are those of unblocked elimination,
    n (n - 1) / 2 + (n - 1) n (2 n - 1) / 3, for every b.

    Raises:
        ValueError: unless n and b are positive integers.

    Cost: O(n) integer operations.
    """
    n, b = _check_n(n), _check_block(b)
    flops = words = 0
    for k in range(0, n, b):
        e = min(k + b, n)
        w, m, t = e - k, n - k, n - e
        for j in range(k, e):  # unblocked LU of the panel
            flops += (n - j - 1) + 2 * (n - j - 1) * (e - j - 1)
        flops += w * (w - 1) * t + 2 * w * t * t  # TRSM and GEMM
        words += 2 * m * w
        nt = -(-t // b)  # tiles per trailing row or column
        # summed over the tiles: sum c = sum r = t, sum r c = t^2
        words += nt * w * w + 2 * w * t  # TRSM
        words += 2 * t * t + 2 * w * t * nt  # GEMM
    return flops, words


def lu_blocked(A: ArrayLike, b: int = 32, tol: float | None = None) -> BlockedLU:
    """Right-looking blocked LU with partial pivoting: P A = L R.

    For k = 0, b, 2b, ... with panel columns k..e-1 (e = min(k + b, n)):
        1. panel: unblocked LU with partial pivoting of A[k:, k:e]; the
           pivot search runs over the whole column below the diagonal and
           swaps complete rows, so the pivots are those of unblocked LU,
           up to ties broken by rounding;
        2. TRSM:  A[k:e, e:] <- L11^-1 A[k:e, e:]  (L11 unit lower);
        3. GEMM:  A[e:, e:]  <- A[e:, e:] - A[e:, k:e] A[k:e, e:].
    b = 1 and b >= n are both plain elimination; in between, the same
    flops are regrouped so that most of them are a matrix product.

    Args:
        A: square matrix (not modified).
        b: block size (panel width), a positive integer.
        tol: pivots with |pivot| <= tol count as zero; default as in
            lu_partial_pivot (n * eps * max|A|).

    Raises:
        ValueError: if A is not square and non-empty, b is not a positive
            integer, or A is singular to working precision.

    Cost: (2/3) n^3 flops, about (4/3) n^3 / b words moved (tile model).
    """
    b = _check_block(b)
    F, _ = check_square_system(A)
    n = F.shape[0]
    tol = default_pivot_tol(F) if tol is None else float(tol)
    perm = np.arange(n)
    for k in range(0, n, b):
        e = min(k + b, n)
        for j in range(k, e):  # panel
            p = j + int(np.argmax(np.abs(F[j:, j])))
            if abs(F[p, j]) <= tol:
                raise ValueError("A is singular to working precision")
            if p != j:
                F[[j, p]] = F[[p, j]]
                perm[[j, p]] = perm[[p, j]]
            F[j + 1 :, j] /= F[j, j]
            F[j + 1 :, j + 1 : e] -= np.outer(F[j + 1 :, j], F[j, j + 1 : e])
        if e < n:
            for i in range(k + 1, e):  # TRSM, row by row
                F[i, e:] -= F[i, k:i] @ F[k:i, e:]
            F[e:, e:] -= F[e:, k:e] @ F[k:e, e:]  # GEMM
    L, R = unpack_lu(F)
    flops, words = blocked_lu_counts(n, b)
    return BlockedLU(np.eye(n)[perm], L, R, perm, b, flops, words)


# --------------------------------------------------------------------------
# Cache replay of the blocked LU access stream
# --------------------------------------------------------------------------


def _update_stream(
    n: int, rows: NDArray, ts: NDArray, cols: NDArray
) -> NDArray[np.int64]:
    """Addresses of `for i in rows: for t in ts: l = A[i, t];
    for j in cols: A[i, j] -= l * A[t, j]` (row-major, 8-byte words)."""
    Ri, T = rows[:, None, None], ts[None, :, None]
    lead = 8 * (Ri * n + T)
    if len(cols) == 0:
        return lead.ravel().astype(np.int64)
    J = cols[None, None, :]
    shape = (len(rows), len(ts), len(cols))
    u = np.broadcast_to(8 * (T * n + J), shape)
    c = np.broadcast_to(8 * (Ri * n + J), shape)
    inter = np.stack([u, c], axis=-1).reshape(len(rows), len(ts), 2 * len(cols))
    lead = np.broadcast_to(lead, (len(rows), len(ts), 1))
    return np.concatenate([lead, inter], axis=-1).ravel().astype(np.int64)


def blocked_lu_trace(n: int, b: int) -> NDArray[np.int64]:
    """Byte addresses touched by blocked LU on a row-major n x n matrix.

    The loop order is that of lu_blocked written out element by element:
    the panel column by column (pivot search reads the column, then the
    rank-1 update of the panel), TRSM per column tile of width b, and the
    GEMM per b x b tile of the trailing matrix in the order
    i (tile rows), t (panel columns), j (tile columns). Row swaps are left
    out (they depend on the data and move O(n^2) words in total).

    Raises:
        ValueError: unless n and b are positive integers.

    Cost: about (2/3 + 1 / (3 b)) n^3 addresses, built with NumPy per tile.
    """
    n, b = _check_n(n), _check_block(b)
    parts: list[NDArray[np.int64]] = []
    ar = np.arange(n)
    for k in range(0, n, b):
        e = min(k + b, n)
        for j in range(k, e):
            parts.append(8 * (ar[j:] * n + j))  # pivot search
            parts.append(_update_stream(n, ar[j + 1 :], ar[j : j + 1], ar[j + 1 : e]))
        for c0, c1 in _tiles(e, n, b):
            for i in range(k + 1, e):
                parts.append(_update_stream(n, ar[i : i + 1], ar[k:i], ar[c0:c1]))
        for r0, r1 in _tiles(e, n, b):
            for c0, c1 in _tiles(e, n, b):
                parts.append(_update_stream(n, ar[r0:r1], ar[k:e], ar[c0:c1]))
    return np.concatenate(parts).astype(np.int64)


def blocked_lu_cache_misses(n: int, b: int, cache_words: int) -> CacheStats:
    """Words loaded by blocked LU through a fully associative LRU cache.

    Replays blocked_lu_trace(n, b) through hardware.simulate_cache with
    8-byte lines (one word per line, so misses are words loaded) and
    cache_words lines. The misses fall with b, more slowly than the 1 / b of
    the tile model (the panel is still swept column by column), as long as
    the U tile and a few rows of the C and L tiles (about b^2 + 3 b words)
    fit. Once they do not, the misses jump back towards the b = 1 level.

    Raises:
        ValueError: unless n and b are positive integers and cache_words is
            a power of two.

    Cost: O(n^3 * cache_words) in pure Python; keep n and the cache small.
    """
    if isinstance(cache_words, bool) or not isinstance(cache_words, int | np.integer):
        raise ValueError(f"cache_words must be an integer, got {cache_words!r}")
    if cache_words < 1 or cache_words & (cache_words - 1):
        raise ValueError(f"cache_words must be a power of two, got {cache_words}")
    trace = blocked_lu_trace(n, b)
    return simulate_cache(
        trace, 8 * int(cache_words), line_bytes=8, ways=int(cache_words)
    )


# --------------------------------------------------------------------------
# Tall-skinny QR in the SPMD simulator
# --------------------------------------------------------------------------

_TAG_TSQR = 1800


@dataclass(frozen=True, eq=False)
class ParallelQRResult:
    """Outcome of tsqr and householder_qr_parallel.

    Attributes:
        R: the n x n upper triangular factor (A = Q R).
        messages: total number of messages sent.
        bytes_sent: total payload in bytes.
        time: simulated run time; with alpha = 1, beta = gamma = 0 the
            number of messages on the critical path.
        tree: for tsqr the reduction tree as (level, receiver, sender)
            triples; empty for householder_qr_parallel.
        spmd: the full simulator result (timeline in spmd.events).
    """

    R: Array
    messages: int
    bytes_sent: int
    time: float
    tree: tuple[tuple[int, int, int], ...]
    spmd: cm.SPMDResult


def _check_tall_parallel(A: ArrayLike, p: object) -> tuple[Array, int]:
    A = np.array(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[1] < 1:
        raise ValueError(
            f"A must be a 2-D array with at least one column, got {A.shape}"
        )
    if isinstance(p, bool) or not isinstance(p, int | np.integer) or p < 1:
        raise ValueError(f"p must be a positive integer, got {p!r}")
    m, n = A.shape
    if m < int(p) * n:
        raise ValueError(f"A needs at least p * n = {int(p) * n} rows, got m = {m}")
    return A, int(p)


def _qr_flops(m: int, n: int) -> float:
    return 2.0 * m * n * n - 2.0 * n**3 / 3.0


def _tsqr_tree(p: int) -> tuple[tuple[int, int, int], ...]:
    tree = []
    level, mask = 0, 1
    while mask < p:
        for r in range(0, p, 2 * mask):
            if r + mask < p:
                tree.append((level, r, r + mask))
        level, mask = level + 1, mask << 1
    return tuple(tree)


def _tsqr_rank(comm: cm.Comm, A: Array, ranges: list) -> cm.Collective:
    r, p = comm.rank, comm.size
    n = A.shape[1]
    r0, r1 = ranges[r]
    yield comm.compute(_qr_flops(r1 - r0, n), "local QR")
    _, R = qr_householder(A[r0:r1])
    iu = np.triu_indices(n)
    mask = 1
    while mask < p:
        if r & mask:
            yield comm.send(r - mask, R[iu], _TAG_TSQR)
            return None
        if r + mask < p:
            packed = yield comm.recv(r + mask, _TAG_TSQR)
            other = np.zeros((n, n))
            other[iu] = packed
            yield comm.compute(_qr_flops(2 * n, n), "combine QR")
            _, R = qr_householder(np.vstack([R, other]))
        mask <<= 1
    return R


def tsqr(
    A: ArrayLike, p: int, alpha: float = 1e-6, beta: float = 1e-9, gamma: float = 0.0
) -> ParallelQRResult:
    """Tall-skinny QR: local QRs, then a binary reduction tree of R factors.

    Rank r factors its row block A_r = Q_r R_r (Householder, chapter 2).
    In round l, every rank whose bit l is set sends its R (the upper
    triangle, n (n + 1) / 2 numbers) to the rank 2^l below and drops out;
    the receiver factors the stacked 2n x n matrix [R_mine; R_received].
    After ceil(log2 p) rounds rank 0 holds R with A^T A = R^T R. Only R is
    formed (Q stays implicit in the tree).

    Args:
        A: m x n matrix with m >= p n (not modified).
        p: number of simulated ranks.
        alpha, beta, gamma: cost model of run_spmd.

    Raises:
        ValueError: if A is not 2-D, p is not a positive integer or
            m < p n; as run_spmd for a negative cost parameter.

    Cost: p - 1 messages, ceil(log2 p) on the critical path; 2 m n^2 / p
    + O(n^3 log2 p) flops on the critical path.
    """
    A, p = _check_tall_parallel(A, p)
    ranges = par.block_ranges(A.shape[0], p)
    res = cm.run_spmd(_tsqr_rank, p, A, ranges, alpha=alpha, beta=beta, gamma=gamma)
    return ParallelQRResult(
        res.values[0], res.messages, res.bytes_sent, res.time, _tsqr_tree(p), res
    )


def _householder_rank(comm: cm.Comm, A: Array, ranges: list) -> cm.Collective:
    r = comm.rank
    n = A.shape[1]
    r0, r1 = ranges[r]
    W = A[r0:r1].copy()
    for k in range(n):
        lo = min(max(k - r0, 0), r1 - r0)  # first local row with global index >= k
        x = W[lo:, k]
        owner = r0 <= k < r1
        local = np.array([x @ x, W[k - r0, k] if owner else 0.0])
        yield comm.compute(2 * len(x), "norm")
        total = yield from par.allreduce_recursive_doubling(comm, local)
        norm, x0 = float(np.sqrt(total[0])), float(total[1])
        if norm == 0.0:
            continue
        alpha = -np.copysign(norm, x0)
        v = x.copy()
        if owner:
            v[0] -= alpha
        v /= np.sqrt(2.0 * (norm * norm + abs(x0) * norm))
        W[lo:, k] = 0.0
        if owner:
            W[k - r0, k] = alpha
        if k < n - 1:
            yield comm.compute(2 * len(v) * (n - k - 1), "dot")
            w = yield from par.allreduce_recursive_doubling(comm, v @ W[lo:, k + 1 :])
            yield comm.compute(2 * len(v) * (n - k - 1), "update")
            W[lo:, k + 1 :] -= 2.0 * np.outer(v, w)
    return W


def householder_qr_parallel(
    A: ArrayLike, p: int, alpha: float = 1e-6, beta: float = 1e-9, gamma: float = 0.0
) -> ParallelQRResult:
    """Householder QR column by column on a row-distributed matrix.

    For every column k the ranks need ||A[k:, k]|| and the pivot entry
    A[k, k] (one allreduce of two numbers), build the reflection
    v = (x - alpha e_k) / ||...|| locally, and then need w = v^T A[:, k+1:]
    (one allreduce of n - k - 1 numbers) to apply it. That is 2 n - 1
    allreduces (recursive doubling, log2 p rounds each) one after the
    other: about 2 n log2 p messages on the critical path against
    log2 p for tsqr. The rows of R are collected from their owners after
    the run (not counted).

    Args:
        A: m x n matrix with m >= p n (not modified).
        p: number of simulated ranks, a power of two.
        alpha, beta, gamma: cost model of run_spmd.

    Raises:
        ValueError: as tsqr, or if p is not a power of two.

    Cost: (2 n - 1) p log2 p messages, (2 n - 1) log2 p on the critical
    path; about 2 m n^2 / p flops per rank ((2/3) n^3 fewer on rank 0, which
    owns the first n rows).
    """
    A, p = _check_tall_parallel(A, p)
    if p & (p - 1):
        raise ValueError(f"p must be a power of two, got {p}")
    n = A.shape[1]
    ranges = par.block_ranges(A.shape[0], p)
    res = cm.run_spmd(
        _householder_rank, p, A, ranges, alpha=alpha, beta=beta, gamma=gamma
    )
    R = np.zeros((n, n))
    for (r0, r1), W in zip(ranges, res.values, strict=True):
        for i in range(r0, min(r1, n)):
            R[i, i:] = W[i - r0, i:]
    return ParallelQRResult(R, res.messages, res.bytes_sent, res.time, (), res)


def qr_comm_cost(
    method: str, n: int, p: int, alpha: float, beta: float
) -> tuple[int, float]:
    """Closed-form messages and critical-path time of the parallel QRs.

    With L = ceil(log2 p) (= log2 p for householder):
        "tsqr"         p - 1 messages; L (alpha + 4 n (n + 1) beta)
        "householder"  (2 n - 1) p L messages;
                       n L (alpha + 16 beta) + sum over k < n - 1 of
                       L (alpha + 8 (n - k - 1) beta)
    Computation (gamma) is left out.

    Raises:
        ValueError: for an unknown method, n < 1 or p < 1, or p not a
            power of two for householder.
    """
    n = _check_n(n)
    if isinstance(p, bool) or not isinstance(p, int | np.integer) or p < 1:
        raise ValueError(f"p must be a positive integer, got {p!r}")
    L = ceil(log2(p)) if p > 1 else 0
    if method == "tsqr":
        return p - 1, L * (alpha + 8 * (n * (n + 1) // 2) * beta)
    if method == "householder":
        if p & (p - 1):
            raise ValueError(f"householder needs p a power of two, got {p}")
        t = L * n * (alpha + 16 * beta)
        t += sum(L * (alpha + 8 * (n - k - 1) * beta) for k in range(n - 1))
        return (2 * n - 1) * p * L, float(t)
    raise ValueError(f"unknown method {method!r}; use 'tsqr' or 'householder'")
