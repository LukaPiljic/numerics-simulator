"""Chapter 3.6: data-parallel hardware: SIMD lanes and SIMT warps.

Threads on a multicore share memory but run independent instruction
streams. Vector units and GPUs go further: one instruction drives many
lanes at once. A CPU SIMD register holds 4 to 16 numbers; a GPU warp is 32
threads that issue the same instruction together. The arithmetic is cheap,
so performance is decided by how well the data and the control flow fit
the lockstep:

- branches: a CPU vector loop runs both sides of an if and blends the
  results under a mask (if-conversion); a GPU warp runs every side that at
  least one of its threads takes, one after another (divergence);
- layout: an array of structures drags unused fields through the cache,
  a structure of arrays streams only what the loop reads;
- coalescing: the 32 addresses of a warp become as many memory
  transactions as distinct segments they touch;
- occupancy: registers and shared memory per block decide how many warps
  an SM keeps in flight to hide memory latency;
- reductions: a block sums its values in shared memory with a tree of
  halving strides, one barrier per level.

Everything is a counting model, so it runs anywhere (no GPU needed).

Contents:
    simd        SIMDResult, simd_lanes
    layout      LayoutResult, aos_vs_soa
    simt        WarpDivergence, simt_warp_divergence
    memory      strided_addresses, coalescing
    occupancy   GPULimits, Occupancy, occupancy
    reduction   GPUReduction, gpu_reduction_steps

Conventions:
    - Thread i belongs to warp i // warp_size; a partial last warp counts
      only its real threads.
    - Addresses are in bytes. A memory transaction moves one aligned
      segment of `segment` bytes.
    - Costs are counts (operations, passes, transactions, lines), not
      seconds: the models compare variants, they do not predict a clock.
"""

from dataclasses import dataclass
from math import ceil, log2

import numpy as np
from numpy.typing import ArrayLike

from numprog.part1.ch08_hardware.hardware import simulate_cache


def _positive_int(value: int, name: str) -> int:
    if int(value) != value or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return int(value)


# --------------------------------------------------------------------------
# SIMD lanes with masking
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SIMDResult:
    """Outcome of simd_lanes.

    Attributes:
        scalar_ops: operations of the scalar loop (each element runs only
            its own branch).
        vector_ops: vector instructions of the SIMD loop (every vector runs
            both branches, the tail is one masked vector).
        speedup: scalar_ops / vector_ops.
        efficiency: speedup / width, the fraction of lanes doing useful work.
    """

    scalar_ops: float
    vector_ops: float
    speedup: float
    efficiency: float


def simd_lanes(
    op_counts: float | tuple[float, float],
    width: int,
    mask_fraction: float = 1.0,
    n: int | None = None,
) -> SIMDResult:
    """Speedup of a vectorised loop with an if/else over n elements.

    op_counts = (a, b): an element whose condition holds costs a
    operations, the others b (a single number means b = 0: an if without
    else). A fraction mask_fraction = f of the elements takes the a-branch.
    The scalar loop costs n (f a + (1 - f) b). The SIMD loop uses
    if-conversion, as compilers do for short branches: every vector of
    `width` lanes computes both branches and blends them under the mask, so
    it costs ceil(n / width) (a + b), whatever the mask. Hence

        speedup = width (f a + (1 - f) b) / (a + b)    (n a multiple of width)

    e.g. width f for an if without else: masked-off lanes are wasted. A GPU
    warp (simt_warp_divergence) differs: it skips a branch no thread takes.
    n = None gives the per-element limit n -> infinity (no tail).

    Raises:
        ValueError: for negative or all-zero op counts, width or n < 1, or
            mask_fraction outside [0, 1].

    Cost: O(1).
    """
    a, b = (float(op_counts), 0.0) if np.ndim(op_counts) == 0 else map(float, op_counts)
    if a < 0 or b < 0 or a + b == 0:
        raise ValueError("op_counts must be >= 0 and not all zero")
    width = _positive_int(width, "width")
    if not 0.0 <= mask_fraction <= 1.0:
        raise ValueError(f"mask_fraction must lie in [0, 1], got {mask_fraction}")
    f = float(mask_fraction)
    if n is None:
        scalar, vectors = f * a + (1 - f) * b, 1.0 / width
    else:
        n = _positive_int(n, "n")
        scalar, vectors = n * (f * a + (1 - f) * b), float(ceil(n / width))
    vector = vectors * (a + b)
    speedup = scalar / vector
    return SIMDResult(scalar, vector, speedup, speedup / width)


# --------------------------------------------------------------------------
# Array of structures vs. structure of arrays
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LayoutResult:
    """Outcome of aos_vs_soa: cache misses of one pass for both layouts.

    Attributes:
        aos_misses: lines loaded with the array of structures.
        soa_misses: lines loaded with the structure of arrays.
        useful_bytes: bytes the loop actually reads, n * used * field_bytes.
        line_bytes: the cache line size.
    """

    aos_misses: int
    soa_misses: int
    useful_bytes: int
    line_bytes: int

    @property
    def aos_efficiency(self) -> float:
        """Useful fraction of the bytes moved with AoS."""
        return self.useful_bytes / (self.aos_misses * self.line_bytes)

    @property
    def soa_efficiency(self) -> float:
        """Useful fraction of the bytes moved with SoA."""
        return self.useful_bytes / (self.soa_misses * self.line_bytes)


def _layout_addresses(
    n: int, fields: int, used: int, field_bytes: int
) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(n)[:, None]
    f = np.arange(used)[None, :]
    aos = (i * fields + f) * field_bytes
    soa = (f * n + i) * field_bytes
    return aos.ravel(), soa.ravel()


def aos_vs_soa(
    n: int,
    fields: int,
    used: int,
    field_bytes: int = 8,
    line_bytes: int = 64,
    cache_bytes: int = 32 * 1024,
    ways: int = 8,
) -> LayoutResult:
    """Cache lines one loop touches when it reads `used` of `fields` fields.

    The loop is `for i in range(n): read fields 0 .. used - 1 of record i`.
    With an array of structures (AoS) record i occupies bytes
    [i fields field_bytes, (i + 1) fields field_bytes), so the unused fields
    share the lines and are loaded too: about n fields field_bytes /
    line_bytes misses. With a structure of arrays (SoA) field f is its own
    array, so only the used ones are streamed: used n field_bytes /
    line_bytes misses, a factor fields / used fewer. Both hold while the
    unused bytes between two records, (fields - used) field_bytes, are fewer
    than line_bytes; with larger records the AoS loop skips whole lines and
    the factor is smaller. SoA is also the layout whose consecutive elements
    fill a SIMD register or a coalesced warp load. Both traces are replayed
    through chapter 8's simulate_cache.

    The SoA arrays sit n field_bytes apart; when that is a multiple of the
    cache's set stride and used > ways, the streams evict one another
    (conflict misses), which the simulation shows.

    Raises:
        ValueError: unless 1 <= used <= fields and n, field_bytes >= 1, or if
            simulate_cache rejects the cache geometry.

    Cost: O(n used ways) for the two cache simulations.
    """
    n = _positive_int(n, "n")
    fields = _positive_int(fields, "fields")
    used = _positive_int(used, "used")
    field_bytes = _positive_int(field_bytes, "field_bytes")
    if used > fields:
        raise ValueError(f"used must be <= fields, got {used} > {fields}")
    aos, soa = _layout_addresses(n, fields, used, field_bytes)
    a = simulate_cache(aos, cache_bytes, line_bytes, ways)
    s = simulate_cache(soa, cache_bytes, line_bytes, ways)
    return LayoutResult(a.misses, s.misses, n * used * field_bytes, line_bytes)


# --------------------------------------------------------------------------
# SIMT: warp divergence
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class WarpDivergence:
    """Outcome of simt_warp_divergence.

    Attributes:
        passes: serialised passes per warp, shape (n_warps,): the number of
            distinct branch targets among the warp's threads.
        threads: real threads per warp (warp_size, the last may be fewer).
        warp_size: lanes per warp.
    """

    passes: np.ndarray
    threads: np.ndarray
    warp_size: int

    @property
    def total_passes(self) -> int:
        return int(self.passes.sum())

    @property
    def efficiency(self) -> float:
        """Active lane-slots / issued lane-slots.

        1 without divergence if every warp is full; the empty lanes of a
        partial last warp count as issued but idle.
        """
        return float(self.threads.sum() / (self.warp_size * self.passes.sum()))


def simt_warp_divergence(
    branch_pattern: ArrayLike, warp_size: int = 32
) -> WarpDivergence:
    """Passes per warp when the threads of a warp take different branches.

    branch_pattern[i] is the branch (any integer label) thread i takes. A
    warp issues one instruction for all its threads, so it runs the code of
    every branch that at least one of its threads takes, one after another,
    with the other threads masked off. A warp whose threads all agree needs
    one pass; `if (i % 2)` needs two in every warp, `if (i / 32 % 2)` only
    one. Unlike CPU if-conversion (simd_lanes), a branch no thread takes is
    skipped. Each branch body is taken to cost one pass.

    Raises:
        ValueError: for an empty pattern or warp_size < 1.

    Cost: O(n log warp_size) (one sort per warp).
    """
    labels = np.array(branch_pattern).ravel()
    if labels.size == 0:
        raise ValueError("branch_pattern must not be empty")
    warp_size = _positive_int(warp_size, "warp_size")
    n_warps = ceil(labels.size / warp_size)
    passes = np.array(
        [
            len(np.unique(labels[w * warp_size : (w + 1) * warp_size]))
            for w in range(n_warps)
        ]
    )
    threads = np.minimum(warp_size, labels.size - warp_size * np.arange(n_warps))
    return WarpDivergence(passes, threads, warp_size)


# --------------------------------------------------------------------------
# Coalescing
# --------------------------------------------------------------------------


def strided_addresses(
    n_threads: int, stride: int, elem_bytes: int = 4, offset: int = 0
) -> np.ndarray:
    """Byte address thread i reads in `x[offset + i * stride]`, x aligned at 0.

    Raises:
        ValueError: for n_threads, elem_bytes < 1, stride < 0 or offset < 0.
    """
    n_threads = _positive_int(n_threads, "n_threads")
    elem_bytes = _positive_int(elem_bytes, "elem_bytes")
    if int(stride) != stride or stride < 0:
        raise ValueError(f"stride must be an integer >= 0, got {stride}")
    if int(offset) != offset or offset < 0:
        raise ValueError(f"offset must be an integer >= 0, got {offset}")
    return (
        int(offset) + np.arange(n_threads, dtype=np.int64) * int(stride)
    ) * elem_bytes


def coalescing(
    addresses: ArrayLike, warp_size: int = 32, segment: int = 128
) -> np.ndarray:
    """Memory transactions per warp: distinct aligned segments it touches.

    The memory system serves a warp's load in whole segments of `segment`
    bytes. 32 consecutive 4-byte floats from an aligned start fill exactly
    one 128-byte segment (1 transaction); a stride of 2 needs 2, a stride
    of 32 or more needs 32 (one per thread, almost all bytes wasted); a
    misaligned start splits the warp over 2 segments. Random addresses
    behave like a large stride.

    Raises:
        ValueError: for empty or negative addresses, warp_size < 1 or a
            segment that is not a positive power of two.

    Cost: O(n log warp_size).
    """
    addr = np.array(addresses, dtype=np.int64).ravel()
    if addr.size == 0 or np.any(addr < 0):
        raise ValueError("addresses must be a non-empty array of integers >= 0")
    warp_size = _positive_int(warp_size, "warp_size")
    segment = _positive_int(segment, "segment")
    if segment & (segment - 1):
        raise ValueError(f"segment must be a power of two, got {segment}")
    seg = addr // segment
    n_warps = ceil(addr.size / warp_size)
    return np.array(
        [
            len(np.unique(seg[w * warp_size : (w + 1) * warp_size]))
            for w in range(n_warps)
        ]
    )


# --------------------------------------------------------------------------
# Occupancy
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GPULimits:
    """Per-SM resources of a GPU (defaults: a recent data-centre GPU).

    Registers are handed out per warp in units of reg_alloc_unit, shared
    memory per block in units of smem_alloc_unit bytes.
    """

    warp_size: int = 32
    max_threads_per_block: int = 1024
    max_threads_per_sm: int = 2048
    max_blocks_per_sm: int = 32
    regs_per_sm: int = 65536
    max_regs_per_thread: int = 255
    reg_alloc_unit: int = 256
    smem_per_sm: int = 164 * 1024
    smem_alloc_unit: int = 128


@dataclass(frozen=True)
class Occupancy:
    """Outcome of occupancy.

    Attributes:
        blocks_per_sm: resident blocks per SM, the minimum over the limits.
        active_warps: blocks_per_sm * warps per block.
        max_warps: max_threads_per_sm / warp_size.
        occupancy: active_warps / max_warps.
        limiter: which resource set blocks_per_sm ('threads', 'blocks',
            'registers' or 'shared memory'; the first in this order on a tie).
        blocks_by_limit: blocks each resource alone would allow.
    """

    blocks_per_sm: int
    active_warps: int
    max_warps: int
    occupancy: float
    limiter: str
    blocks_by_limit: dict[str, int]


def occupancy(
    threads_per_block: int,
    regs_per_thread: int = 0,
    smem_per_block: int = 0,
    limits: GPULimits | None = None,
) -> Occupancy:
    """How many warps an SM keeps resident for a kernel launch configuration.

    A block is placed on an SM only as a whole, so each resource gives a cap
    on the blocks per SM:

        threads    max_threads_per_sm // (warps per block * warp_size)
        blocks     max_blocks_per_sm
        registers  regs_per_sm // (warps per block * regs per warp), with
                   regs per warp rounded up to reg_alloc_unit
        shared     smem_per_sm // smem_per_block rounded up to smem_alloc_unit

    and the smallest wins. A block of 256 threads with 32 registers each
    reaches full occupancy; with 64 registers the register file allows half.
    regs_per_thread = 0 or smem_per_block = 0 means that resource imposes no
    limit. This is a simplified model of the vendor occupancy calculators.

    Raises:
        ValueError: for threads_per_block outside [1, max_threads_per_block],
            regs_per_thread outside [0, max_regs_per_thread], or
            smem_per_block < 0 or larger than smem_per_sm.

    Cost: O(1).
    """
    lim = GPULimits() if limits is None else limits
    tpb = _positive_int(threads_per_block, "threads_per_block")
    if tpb > lim.max_threads_per_block:
        raise ValueError(
            f"threads_per_block must be <= {lim.max_threads_per_block}, got {tpb}"
        )
    if int(regs_per_thread) != regs_per_thread or not (
        0 <= regs_per_thread <= lim.max_regs_per_thread
    ):
        raise ValueError(
            f"regs_per_thread must lie in [0, {lim.max_regs_per_thread}], "
            f"got {regs_per_thread}"
        )
    if (
        int(smem_per_block) != smem_per_block
        or not 0 <= smem_per_block <= lim.smem_per_sm
    ):
        raise ValueError(
            f"smem_per_block must lie in [0, {lim.smem_per_sm}], got {smem_per_block}"
        )
    warps = ceil(tpb / lim.warp_size)
    max_warps = lim.max_threads_per_sm // lim.warp_size
    big = lim.max_blocks_per_sm
    by: dict[str, int] = {
        "threads": max_warps // warps,
        "blocks": lim.max_blocks_per_sm,
    }
    if regs_per_thread:
        regs_warp = ceil(regs_per_thread * lim.warp_size / lim.reg_alloc_unit)
        by["registers"] = lim.regs_per_sm // (warps * regs_warp * lim.reg_alloc_unit)
    else:
        by["registers"] = big
    if smem_per_block:
        smem = ceil(smem_per_block / lim.smem_alloc_unit) * lim.smem_alloc_unit
        by["shared memory"] = lim.smem_per_sm // smem
    else:
        by["shared memory"] = big
    blocks = min(by.values())
    limiter = next(k for k, v in by.items() if v == blocks)
    active = blocks * warps
    return Occupancy(blocks, active, max_warps, active / max_warps, limiter, by)


# --------------------------------------------------------------------------
# Tree reduction in shared memory
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class GPUReduction:
    """Outcome of gpu_reduction_steps.

    Attributes:
        launches: kernel launches until one value is left.
        blocks: blocks of each launch.
        active: active threads (summed over blocks) in every tree level of
            every launch, in order; one barrier per level.
        barriers: __syncthreads() calls per block summed over launches.
        adds: additions done by the hardware (padding zeros included).
        total: the reduced value if values were given, else None.
    """

    launches: int
    blocks: tuple[int, ...]
    active: tuple[int, ...]
    barriers: int
    adds: int
    total: float | None


def gpu_reduction_steps(
    n: int, block: int = 256, values: ArrayLike | None = None
) -> GPUReduction:
    """A shared-memory tree reduction, launched until one value is left.

    Each launch splits the m values into ceil(m / block) blocks (the last
    one padded with zeros). A block loads its values into shared memory
    and, for stride = block/2, block/4, ..., 1, lets threads t < stride
    add s[t + stride] into s[t], with a barrier after each level
    (sequential addressing: active threads stay contiguous, so warps retire
    whole and no shared-memory bank conflicts arise). Thread 0 writes the
    block's sum, and the partial sums are the input of the next launch.
    That is max(1, ceil(log_block n)) launches of log2(block) levels each:
    the depth is log2 n rounded up to whole launches, the work the n - 1
    additions of the sum plus fewer than block padding zeros per launch. If
    values (length n) are given, the sum is computed in exactly this order.

    Raises:
        ValueError: for n < 1, block not a power of two >= 2, or values of
            the wrong length.

    Cost: O(n + block) additions; the barrier levels are log2 n rounded up
    to a multiple of log2(block), at least one launch.
    """
    n = _positive_int(n, "n")
    block = _positive_int(block, "block")
    if block < 2 or block & (block - 1):
        raise ValueError(f"block must be a power of two >= 2, got {block}")
    data = None
    if values is not None:
        data = np.array(values, dtype=np.float64).ravel()
        if data.size != n:
            raise ValueError(f"values must have length n = {n}, got {data.size}")
    levels = int(log2(block))
    m, blocks, active, barriers, adds = n, [], [], 0, 0
    while True:
        nb = ceil(m / block)
        blocks.append(nb)
        barriers += levels
        adds += nb * (block - 1)
        active.extend(nb * (block >> (k + 1)) for k in range(levels))
        if data is not None:
            s = np.zeros(nb * block)
            s[:m] = data
            s = s.reshape(nb, block)
            stride = block // 2
            while stride:
                s[:, :stride] += s[:, stride : 2 * stride]
                stride //= 2
            data = s[:, 0].copy()
        m = nb
        if m == 1:
            break
    total = None if data is None else float(data[0])
    return GPUReduction(
        len(blocks), tuple(blocks), tuple(active), barriers, adds, total
    )
