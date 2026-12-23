"""Tests for numprog.part3.ch20_shared_memory.gpu (chapter 20)."""

from math import ceil, log

import numpy as np
import pytest

from numprog.part3.ch20_shared_memory import gpu

# --------------------------------------------------------------------------
# SIMD
# --------------------------------------------------------------------------


def test_simd_full_lanes_give_the_width_and_masking_scales_it() -> None:
    for w in (4, 8, 16):
        assert gpu.simd_lanes(3.0, w, 1.0, n=64 * w).speedup == w
        # an if without else: masked-off lanes are wasted, speedup = w f
        assert gpu.simd_lanes(3.0, w, 0.25).speedup == pytest.approx(w / 4)
    # if/else: both sides always run, speedup = w (f a + (1-f) b) / (a + b)
    r = gpu.simd_lanes((6.0, 2.0), 8, 0.5)
    assert r.speedup == pytest.approx(8 * (3 + 1) / 8)
    assert r.efficiency == pytest.approx(r.speedup / 8)


def test_simd_matches_an_explicit_lane_simulation_with_a_tail() -> None:
    a, b, w, n = 5.0, 1.0, 8, 37
    mask = np.arange(n) % 4 == 0  # one element in four takes the a-branch
    scalar = np.where(mask, a, b).sum()
    vectors = [mask[k : k + w] for k in range(0, n, w)]
    vector = sum(a + b for _ in vectors)  # if-conversion: both sides per vector
    r = gpu.simd_lanes((a, b), w, mask.mean(), n=n)
    assert r.scalar_ops == pytest.approx(scalar)
    assert r.vector_ops == vector == ceil(n / w) * (a + b)
    # the tail: w + 1 elements need two vectors
    assert gpu.simd_lanes(1.0, w, 1.0, n=w + 1).speedup == pytest.approx((w + 1) / 2)


def test_simd_validates() -> None:
    with pytest.raises(ValueError, match="mask_fraction"):
        gpu.simd_lanes(1.0, 4, 1.5)
    with pytest.raises(ValueError, match="width"):
        gpu.simd_lanes(1.0, 0)
    with pytest.raises(ValueError, match="op_counts"):
        gpu.simd_lanes((0.0, 0.0), 4)


# --------------------------------------------------------------------------
# AoS vs SoA
# --------------------------------------------------------------------------


def test_soa_moves_fields_over_used_fewer_lines() -> None:
    n, fields, fb, line = 4096, 8, 8, 64
    for used in (1, 2, 4):
        r = gpu.aos_vs_soa(n, fields, used, fb, line)
        assert r.aos_misses == n * fields * fb // line  # every line of the array
        assert r.soa_misses == used * n * fb // line  # only the used streams
        assert r.aos_misses / r.soa_misses == fields / used
        assert r.soa_efficiency == 1.0
        assert r.aos_efficiency == pytest.approx(used / fields)
    same = gpu.aos_vs_soa(n, 4, 4)
    assert same.aos_misses == same.soa_misses  # all fields used: no difference


def test_soa_streams_alias_when_they_outnumber_the_ways() -> None:
    # 12 streams 32 KiB apart all map to the same set of a 2-way cache
    n = 4096
    conflict = gpu.aos_vs_soa(n, 12, 12, cache_bytes=32 * 1024, ways=2)
    assert conflict.soa_misses > 4 * (12 * n * 8 // 64)
    with pytest.raises(ValueError, match="used"):
        gpu.aos_vs_soa(10, 2, 3)


# --------------------------------------------------------------------------
# SIMT divergence
# --------------------------------------------------------------------------


def test_divergence_passes_count_distinct_targets() -> None:
    tid = np.arange(256)
    assert np.all(gpu.simt_warp_divergence(tid % 2).passes == 2)
    uniform = gpu.simt_warp_divergence(tid // 32 % 2)
    assert np.all(uniform.passes == 1) and uniform.efficiency == 1.0
    assert np.all(gpu.simt_warp_divergence(tid % 5).passes == 5)
    rng = np.random.default_rng(4)
    labels = rng.integers(0, 6, 300)
    r = gpu.simt_warp_divergence(labels, warp_size=32)
    expected = [len(set(labels[k : k + 32].tolist())) for k in range(0, 300, 32)]
    np.testing.assert_array_equal(r.passes, expected)
    assert r.threads[-1] == 300 - 9 * 32
    assert r.efficiency == pytest.approx(300 / (32 * sum(expected)))
    # one thread per warp taking a different branch halves the efficiency
    odd = (tid % 32 == 0).astype(int)
    assert gpu.simt_warp_divergence(odd).efficiency == pytest.approx(0.5)


# --------------------------------------------------------------------------
# Coalescing
# --------------------------------------------------------------------------


def test_coalescing_unit_stride_one_transaction_stride_32_thirty_two() -> None:
    nt = 128
    for stride, expected in ((1, 1), (2, 2), (4, 4), (32, 32), (100, 32)):
        t = gpu.coalescing(gpu.strided_addresses(nt, stride, elem_bytes=4))
        assert np.all(t == expected), stride
    # a misaligned start straddles two segments
    shifted = gpu.coalescing(gpu.strided_addresses(nt, 1, elem_bytes=4, offset=1))
    assert np.all(shifted == 2)
    # 8-byte doubles need two segments even at stride 1
    assert np.all(gpu.coalescing(gpu.strided_addresses(nt, 1, elem_bytes=8)) == 2)
    # random gathers from a large array behave like a large stride
    rng = np.random.default_rng(0)
    rand = gpu.coalescing(4 * rng.integers(0, 1 << 22, 32 * 50))
    assert rand.mean() > 31
    # partial last warp
    assert gpu.coalescing(gpu.strided_addresses(40, 32)).tolist() == [32, 8]


def test_coalescing_validates() -> None:
    with pytest.raises(ValueError, match="segment"):
        gpu.coalescing([0, 4], segment=100)
    with pytest.raises(ValueError, match="addresses"):
        gpu.coalescing([])
    with pytest.raises(ValueError, match="stride"):
        gpu.strided_addresses(4, -1)


# --------------------------------------------------------------------------
# Occupancy
# --------------------------------------------------------------------------


def test_occupancy_hand_computed_cases() -> None:
    full = gpu.occupancy(256, 32)
    assert (full.blocks_per_sm, full.active_warps, full.occupancy) == (8, 64, 1.0)
    regs = gpu.occupancy(256, 64)
    assert (regs.blocks_per_sm, regs.occupancy, regs.limiter) == (4, 0.5, "registers")
    # 48 KiB of shared memory per block: 164 // 48 = 3 blocks of 8 warps
    smem = gpu.occupancy(256, 32, 48 * 1024)
    assert (smem.blocks_per_sm, smem.limiter) == (3, "shared memory")
    assert smem.occupancy == pytest.approx(24 / 64)
    # tiny blocks hit the block limit: 32 blocks of 1 warp = half the warps
    tiny = gpu.occupancy(32)
    assert (tiny.blocks_per_sm, tiny.occupancy, tiny.limiter) == (32, 0.5, "blocks")
    # 1024-thread blocks: two fit by threads
    big = gpu.occupancy(1024)
    assert (big.blocks_per_sm, big.limiter, big.occupancy) == (2, "threads", 1.0)
    # 33 threads still occupy two warps; 40 regs round up to 1280 per warp
    odd = gpu.occupancy(33, 40)
    assert odd.blocks_by_limit["registers"] == 65536 // (2 * 1280)
    # a smaller GPU
    small = gpu.GPULimits(max_threads_per_sm=1024, regs_per_sm=32768)
    assert gpu.occupancy(256, 32, limits=small).blocks_per_sm == 4


def test_occupancy_validates() -> None:
    with pytest.raises(ValueError, match="threads_per_block"):
        gpu.occupancy(2048)
    with pytest.raises(ValueError, match="regs_per_thread"):
        gpu.occupancy(128, 300)
    with pytest.raises(ValueError, match="smem_per_block"):
        gpu.occupancy(128, 32, -1)


# --------------------------------------------------------------------------
# Tree reduction
# --------------------------------------------------------------------------


def test_gpu_reduction_sums_and_takes_log_block_launches() -> None:
    rng = np.random.default_rng(1)
    for n, block in ((1, 32), (1000, 32), (4096, 64), (100_000, 256), (70_000, 2)):
        x = rng.integers(-50, 50, n).astype(float)  # exact in any order
        r = gpu.gpu_reduction_steps(n, block, x)
        assert r.total == x.sum()
        assert r.launches == max(1, ceil(log(n) / log(block) - 1e-12))
        assert r.barriers == r.launches * int(np.log2(block))
        assert r.blocks[-1] == 1
    # n = block^k: no padding, exactly n - 1 additions in log2 n levels
    r = gpu.gpu_reduction_steps(32**3, 32)
    assert r.adds == 32**3 - 1
    assert r.barriers == 15 and r.blocks == (1024, 32, 1)
    # the active threads halve at every level of a launch
    assert r.active[:5] == (1024 * 16, 1024 * 8, 1024 * 4, 1024 * 2, 1024)
    assert r.total is None
    with pytest.raises(ValueError, match="block"):
        gpu.gpu_reduction_steps(10, 48)
    with pytest.raises(ValueError, match="values"):
        gpu.gpu_reduction_steps(10, 4, np.ones(9))
