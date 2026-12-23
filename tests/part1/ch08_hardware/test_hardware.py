"""Tests for numprog.part1.ch08_hardware.hardware."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import numprog
from numprog.part1.ch08_hardware import hardware as hw

BENCHMARKS = Path(__file__).resolve().parents[3] / "benchmarks"

PUBLIC = [
    hw.matmul_ijk,
    hw.matmul_ikj,
    hw.matmul_jki,
    lambda A, B: hw.matmul_blocked(A, B, b=4),
    lambda A, B: hw.matmul_recursive(A, B, leaf=3),
    lambda A, B: hw.matmul_peano(A, B, leaf=3),
]


def _int_mats(n, m, p, seed=0):
    rng = np.random.default_rng(seed)
    return (
        rng.integers(-3, 4, (n, m)).astype(float),
        rng.integers(-3, 4, (m, p)).astype(float),
    )


# --------------------------------------------------------------------------
# Matrix multiplication
# --------------------------------------------------------------------------


@pytest.mark.parametrize("mm", PUBLIC)
def test_matmul_matches_numpy_exactly(mm) -> None:
    A, B = _int_mats(33, 33, 33)
    np.testing.assert_array_equal(mm(A, B), A @ B)


@pytest.mark.parametrize("mm", PUBLIC)
@pytest.mark.parametrize("shape", [(13, 9, 11), (1, 7, 1), (37, 23, 41), (5, 1, 6)])
def test_matmul_odd_shapes(mm, shape) -> None:
    A, B = _int_mats(*shape)
    np.testing.assert_array_equal(mm(A, B), A @ B)


@pytest.mark.parametrize("b", [1, 2, 7, 64, 1000])  # b > n included
def test_block_and_leaf_sizes(b) -> None:
    A, B = _int_mats(20, 17, 19)
    np.testing.assert_array_equal(hw.matmul_blocked(A, B, b=b), A @ B)
    np.testing.assert_array_equal(hw.matmul_recursive(A, B, leaf=b), A @ B)
    np.testing.assert_array_equal(hw.matmul_peano(A, B, leaf=b), A @ B)


@pytest.mark.parametrize("mm", PUBLIC)
def test_matmul_empty(mm) -> None:
    assert mm(np.zeros((0, 3)), np.zeros((3, 2))).shape == (0, 2)
    np.testing.assert_array_equal(
        mm(np.zeros((2, 0)), np.zeros((0, 3))), np.zeros((2, 3))
    )


@pytest.mark.parametrize("mm", PUBLIC)
def test_matmul_non_contiguous_and_inputs_untouched(mm) -> None:
    A, B = _int_mats(30, 20, 20)
    A0, B0 = A.copy(), B.copy()
    np.testing.assert_array_equal(mm(A[::2], B.T), A[::2] @ B.T)
    np.testing.assert_array_equal(A, A0)
    np.testing.assert_array_equal(B, B0)


def test_matmul_validation() -> None:
    A, B = _int_mats(3, 4, 5)
    with pytest.raises(ValueError):
        hw.matmul_ikj(A, A)  # inner dims 4 != 3
    with pytest.raises(ValueError):
        hw.matmul_ikj(np.ones(3), B)
    for bad in (0, -1):
        with pytest.raises(ValueError):
            hw.matmul_blocked(A, B, b=bad)
        with pytest.raises(ValueError):
            hw.matmul_recursive(A, B, leaf=bad)
        with pytest.raises(ValueError, match="leaf"):
            hw.matmul_peano(A, B, leaf=bad)


def test_recursive_leaf_order_partitions_and_starts_in_quadrant() -> None:
    order = hw.recursive_leaf_order(8, 2)  # 4 x 4 x 4 leaves
    assert order.shape == (64, 3)
    assert len({tuple(r) for r in order}) == 64
    assert (order[:8] < 4).all()  # first 8 leaves: C11 += A11 B11
    np.testing.assert_array_equal(order[:2], [[0, 0, 0], [0, 2, 0]])  # k halves


def test_variants_registry() -> None:
    assert list(hw.VARIANTS) == [
        "ijk",
        "ikj",
        "jki",
        "blocked",
        "recursive",
        "peano",
    ]


def test_hardware_does_not_import_numba() -> None:
    code = (
        "import sys, numprog.part1.ch08_hardware.hardware; "
        "print('numba' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


# --------------------------------------------------------------------------
# Space-filling curves and locality
# --------------------------------------------------------------------------

CURVES = [hw.hilbert_curve, hw.row_major_curve, hw.morton_curve]


@pytest.mark.parametrize("curve", CURVES)
@pytest.mark.parametrize("level", [0, 1, 3, 5])
def test_curve_visits_every_cell_once(curve, level) -> None:
    c = curve(level)
    N = 2**level
    assert c.shape == (N * N, 2)
    assert len({tuple(r) for r in c}) == N * N
    assert c.min() >= 0 and c.max() <= N - 1


@pytest.mark.parametrize("level", [1, 2, 5, 7])
def test_hilbert_is_continuous_and_self_similar(level) -> None:
    c = hw.hilbert_curve(level)
    assert (np.abs(np.diff(c, axis=0)).sum(axis=1) == 1).all()
    for k in range(level + 1):  # every aligned run of 4^k cells fills a 2^k square
        chunks = c.reshape(-1, 4**k, 2)
        np.testing.assert_array_equal(chunks.max(1) - chunks.min(1) + 1, 2**k)
    np.testing.assert_array_equal(c[[0, -1]], [[0, 0], [0, 2**level - 1]])


def test_hilbert_level_zero() -> None:
    np.testing.assert_array_equal(hw.hilbert_curve(0), [[0, 0]])


def test_morton_jumps() -> None:
    steps = np.abs(np.diff(hw.morton_curve(3), axis=0)).sum(axis=1)
    # the discrete Z-order jumps (Lebesgue's limit curve is still continuous)
    assert steps.max() > 1


def test_curve_validation() -> None:
    with pytest.raises(ValueError):
        hw.hilbert_curve(-1)
    with pytest.raises(ValueError):
        hw.visit_index(np.array([[0, 0], [0, 0]]))


def test_locality_numbers() -> None:  # values from the prototype
    rm = hw.visit_index(hw.row_major_curve(6))
    hil = hw.visit_index(hw.hilbert_curve(6))
    assert hw.blocks_touched(rm, window=8, block=64) == pytest.approx(8.0)
    assert hw.blocks_touched(hil, window=8, block=64) < 4.0  # ~3.46
    d = hw.neighbor_distances(hil)
    assert np.median(d) == 1 and d.max() > 1000  # mostly near, rarely very far
    np.testing.assert_array_equal(np.unique(hw.neighbor_distances(rm)), [1, 64])


# --------------------------------------------------------------------------
# Timing and stored results
# --------------------------------------------------------------------------


def test_median_time_counts_calls_and_skips_setup() -> None:
    calls = {"fn": 0, "setup": 0}
    t = hw.median_time(
        lambda: calls.__setitem__("fn", calls["fn"] + 1),
        repeats=3,
        warmup=2,
        setup=lambda: calls.__setitem__("setup", calls["setup"] + 1),
        number=4,
    )
    assert calls == {"fn": 2 + 3 * 4, "setup": 3} and t >= 0.0


def test_median_time_validation() -> None:
    for kwargs in ({"repeats": 0}, {"number": 0}):
        with pytest.raises(ValueError):
            hw.median_time(lambda: None, **kwargs)


def test_gflops() -> None:
    assert hw.gflops(1000, 1000, 1000, 2.0) == pytest.approx(1.0)


def test_results_round_trip(tmp_path: Path) -> None:
    recs = [
        hw.BenchmarkRecord("ikj", 64, 0, 5, 1e-4, 9e-5),
        hw.BenchmarkRecord("ikj", 32, 0, 5, 1e-5, 1e-5),
        hw.BenchmarkRecord("blocked", 64, 16, 5, 2e-4, 2e-4),
    ]
    meta = {k: "x" for k in hw.REQUIRED_META}
    hw.write_results(tmp_path / "r.csv", recs, meta)
    table = hw.read_results(tmp_path / "r.csv")
    assert table.meta == meta and table.variants() == ["ikj", "blocked"]
    fields = ("variant", "n", "block", "repeats", "median_s", "min_s")
    assert [[getattr(r, f) for f in fields] for r in table.records] == [
        [getattr(r, f) for f in fields] for r in recs
    ]  # floats survive exactly (repr)
    n, g = table.series("ikj")
    np.testing.assert_array_equal(n, [32, 64])  # sorted
    assert g[1] == pytest.approx(2 * 64**3 / 1e-4 / 1e9)
    b, _ = table.series("blocked", x="block")
    np.testing.assert_array_equal(b, [16])
    with pytest.raises(KeyError):
        table.series("nope")


def test_results_round_trip_numpy_scalars(tmp_path: Path) -> None:
    """Under NumPy 2, repr(np.float64(x)) is 'np.float64(x)', which read_results
    could not parse; the writer must store plain numbers."""
    rec = hw.BenchmarkRecord(
        "ikj", np.int64(64), np.int64(0), np.int32(5), np.float64(0.1), np.float64(1e-5)
    )
    hw.write_results(tmp_path / "r.csv", [rec], {"cpu": "x"})
    text = (tmp_path / "r.csv").read_text()
    assert "np." not in text and "ikj,64,0,5,0.1,1e-05" in text
    (back,) = hw.read_results(tmp_path / "r.csv").records
    assert (back.n, back.block, back.repeats) == (64, 0, 5)
    assert (back.median_s, back.min_s) == (0.1, 1e-5)  # exact
    assert type(back.median_s) is float


@pytest.mark.parametrize(
    "name",
    sorted(p.stem for p in (Path(numprog.__file__).parent / "data").glob("*.csv")),
)
def test_stored_tables_rewrite_byte_for_byte(name: str, tmp_path: Path) -> None:
    """Reading a stored table and writing it again reproduces the file."""
    table = hw.load_results(name)
    hw.write_results(tmp_path / "t.csv", table.records, table.meta)
    stored = Path(numprog.__file__).parent / "data" / f"{name}.csv"
    assert (tmp_path / "t.csv").read_bytes() == stored.read_bytes()


def test_load_results_missing() -> None:
    with pytest.raises(FileNotFoundError, match="bench_matmul"):
        hw.load_results("does_not_exist")


# --------------------------------------------------------------------------
# Numba (only with the bench group: uv run --group bench pytest)
# --------------------------------------------------------------------------


def test_kernels_compile_with_numba() -> None:
    numba = pytest.importorskip("numba")
    rng = np.random.default_rng(3)
    A, B = rng.standard_normal((70, 45)), rng.standard_normal((45, 53))
    params = {"blocked": (16,), "recursive": (8,), "peano": (8,)}
    for name, kernel in hw.VARIANTS.items():
        C = np.zeros((70, 53))
        numba.njit(kernel)(A, B, C, *params.get(name, ()))
        np.testing.assert_allclose(C, A @ B, rtol=1e-12, atol=1e-12)


def test_bench_script_quick(tmp_path) -> None:
    pytest.importorskip("numba")
    script = BENCHMARKS / "bench_matmul.py"
    subprocess.run(
        [sys.executable, str(script), "--quick", "--out-dir", str(tmp_path)],
        check=True,
    )
    table = hw.read_results(tmp_path / "matmul_sizes.csv")
    assert set(table.variants()) == {
        "ijk",
        "ikj",
        "jki",
        "blocked",
        "recursive",
        "blas",
    }
    assert set(hw.REQUIRED_META) <= set(table.meta)
    assert all(r.median_s > 0 for r in table.records)
    blocks = hw.read_results(tmp_path / "matmul_blocks.csv")
    assert set(blocks.variants()) == {"blocked", "recursive"}


# --------------------------------------------------------------------------
# The stored measurements (src/numprog/data, shipped with the package)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name, x", [("matmul_sizes", "n"), ("matmul_blocks", "block")])
def test_results_contract(name, x) -> None:
    table = hw.load_results(name)
    assert set(hw.REQUIRED_META) <= set(table.meta)
    expected = (
        {"ijk", "ikj", "jki", "blocked", "recursive", "blas"}
        if x == "n"
        else {"blocked", "recursive"}
    )
    assert expected <= set(table.variants())
    for v in table.variants():
        xs, g = table.series(v, x=x)
        assert len(xs) >= 3 and (g > 0).all() and np.isfinite(g).all()
    # the committed files come from the real machine, so the cache info is known
    l1, l2, l3 = (int(table.meta[f"{c}_bytes"]) for c in ("l1d", "l2", "l3"))
    assert l1 < l2 < l3
    assert int(table.meta["l1d_ways"]) > 0 and int(table.meta["line_bytes"]) == 64


def test_results_use_unix_line_endings(tmp_path: Path) -> None:
    meta = {k: "x" for k in hw.REQUIRED_META}
    hw.write_results(
        tmp_path / "r.csv", [hw.BenchmarkRecord("ikj", 8, 0, 1, 1.0, 1.0)], meta
    )
    assert b"\r" not in (tmp_path / "r.csv").read_bytes()
    for name in ("matmul_sizes", "matmul_blocks"):  # the committed files too
        path = Path(numprog.__file__).parent / "data" / f"{name}.csv"
        assert b"\r" not in path.read_bytes()


# --------------------------------------------------------------------------
# Memory hierarchy kernels
# --------------------------------------------------------------------------


@pytest.mark.parametrize("stride", [1, 3, 8, 100])
def test_strided_sum_kernel_exact(stride) -> None:
    x = np.random.default_rng(5).integers(-9, 10, 1001).astype(float)
    out = np.zeros(1)
    hw.strided_sum_kernel(x, stride, out)
    assert out[0] == x[::stride].sum()


def test_random_cycle_is_one_cycle() -> None:
    nxt = hw.random_cycle(500, seed=1)
    assert nxt.dtype == np.int64 and sorted(nxt) == list(range(500))
    j, seen = 0, set()
    for _ in range(500):
        seen.add(j)
        j = nxt[j]
    assert j == 0 and len(seen) == 500  # back at the start after exactly n steps
    with pytest.raises(ValueError):
        hw.random_cycle(0)


def test_pointer_chase_kernel() -> None:
    nxt = hw.random_cycle(64, seed=2)
    out = np.zeros(1, dtype=np.int64)
    hw.pointer_chase_kernel(nxt, 64, out)
    assert out[0] == 0
    hw.pointer_chase_kernel(nxt, 1, out)
    assert out[0] == nxt[0]


def test_memory_kernels_compile_with_numba() -> None:
    numba = pytest.importorskip("numba")
    x = np.arange(100.0)
    out = np.zeros(1)
    numba.njit(hw.strided_sum_kernel)(x, 8, out)
    assert out[0] == x[::8].sum()
    nxt = hw.random_cycle(100, seed=3)
    iout = np.zeros(1, dtype=np.int64)
    numba.njit(hw.pointer_chase_kernel)(nxt, 100, iout)
    assert iout[0] == 0


def test_bench_memory_quick(tmp_path) -> None:
    pytest.importorskip("numba")
    script = BENCHMARKS / "bench_memory.py"
    subprocess.run(
        [sys.executable, str(script), "--quick", "--out-dir", str(tmp_path)],
        check=True,
    )
    table = hw.read_results(tmp_path / "memory.csv")
    assert set(table.variants()) == {"chase", "stride1", "stride8"}
    assert set(hw.REQUIRED_META) <= set(table.meta)
    assert all(r.median_s > 0 and r.block == 0 for r in table.records)


def test_memory_results_contract() -> None:
    table = hw.load_results("memory")
    assert set(hw.REQUIRED_META) <= set(table.meta)
    assert set(table.variants()) == {"chase", "stride1", "stride8"}
    chase = sorted(
        (r.n, r.median_s / (r.n / 8)) for r in table.records if r.variant == "chase"
    )
    assert len(chase) >= 20 and all(r.median_s > 0 for r in table.records)
    assert chase[-1][1] > 10 * chase[0][1]  # main memory far slower than L1


# --------------------------------------------------------------------------
# Peano curve (side 3^level)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_peano_visits_every_cell_once(level) -> None:
    c = hw.peano_curve(level)
    N = 3**level
    assert c.shape == (N * N, 2)
    assert len({tuple(r) for r in c}) == N * N
    assert c.min() >= 0 and c.max() <= N - 1


@pytest.mark.parametrize("level", [1, 2, 4])
def test_peano_is_continuous_and_self_similar(level) -> None:
    c = hw.peano_curve(level)
    assert (np.abs(np.diff(c, axis=0)).sum(axis=1) == 1).all()
    for k in range(level + 1):  # every aligned run of 9^k cells fills a 3^k square
        chunks = c.reshape(-1, 9**k, 2)
        np.testing.assert_array_equal(chunks.max(1) - chunks.min(1) + 1, 3**k)
    np.testing.assert_array_equal(c[[0, -1]], [[0, 0], [3**level - 1] * 2])


def test_peano_level_zero_and_validation() -> None:
    np.testing.assert_array_equal(hw.peano_curve(0), [[0, 0]])
    with pytest.raises(ValueError):
        hw.peano_curve(-1)


def test_locality_metrics_accept_side_three() -> None:
    index = hw.visit_index(hw.peano_curve(2))  # 9 x 9 grid
    assert index.shape == (9, 9)
    assert hw.blocks_touched(index, window=3, block=9) >= 1.0
    assert (hw.neighbor_distances(index) >= 1).all()


# --------------------------------------------------------------------------
# Parallel relaxation sweeps (Jacobi vs. Gauss-Seidel)
# --------------------------------------------------------------------------


def _padded_problem(N: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    u = np.zeros((N + 2, N + 2))
    u[1:-1, 1:-1] = rng.standard_normal((N, N))
    f = np.zeros((N + 2, N + 2))
    f[1:-1, 1:-1] = rng.standard_normal((N, N))
    return u, f, (1.0 / (N + 1)) ** 2


def test_jacobi_sweep_kernel_is_one_jacobi_step() -> None:
    from numprog.part1.ch06_iterative_methods.iterative import poisson_2d

    N = 6
    u, f, h2 = _padded_problem(N)
    out = np.zeros_like(u)
    hw.jacobi_sweep_kernel(u, f, h2, out)
    P = poisson_2d(N)
    x, b = u[1:-1, 1:-1].ravel(), f[1:-1, 1:-1].ravel()
    expected = x + (b - P(x)) / P.diagonal()
    np.testing.assert_allclose(out[1:-1, 1:-1].ravel(), expected, rtol=1e-12)
    assert np.all(out[0] == 0) and np.all(out[:, -1] == 0)  # boundary untouched


def test_gauss_seidel_sweep_kernel_is_lexicographic() -> None:
    from numprog.part1.ch06_iterative_methods.iterative import poisson_2d

    N = 5
    u, f, h2 = _padded_problem(N, seed=1)
    x, b = u[1:-1, 1:-1].ravel().copy(), f[1:-1, 1:-1].ravel()
    hw.gauss_seidel_sweep_kernel(u, f, h2)
    D = poisson_2d(N).to_dense()
    lower = np.tril(D)  # (D + L) x_new = b - U x_old
    expected = np.linalg.solve(lower, b - np.triu(D, 1) @ x)
    np.testing.assert_allclose(u[1:-1, 1:-1].ravel(), expected, rtol=1e-10)


def test_red_black_sweep_kernel_matches_poisson_sor_sweep() -> None:
    from numprog.part1.ch06_iterative_methods.iterative import poisson_2d

    N = 7
    u, f, h2 = _padded_problem(N, seed=2)
    x = u[1:-1, 1:-1].ravel().copy()
    hw.red_black_sweep_kernel(u, f, h2)
    poisson_2d(N).sor_sweep(x, f[1:-1, 1:-1].ravel(), 1.0)
    np.testing.assert_allclose(u[1:-1, 1:-1].ravel(), x, rtol=1e-12)


def test_sweep_kernels_compile_in_parallel_with_numba(monkeypatch) -> None:
    numba = pytest.importorskip("numba")
    monkeypatch.setattr(hw, "prange", numba.prange)
    N = 33
    u, f, h2 = _padded_problem(N, seed=3)
    out = np.zeros_like(u)
    numba.njit(parallel=True)(hw.jacobi_sweep_kernel)(u, f, h2, out)
    ref = np.zeros_like(u)
    hw.jacobi_sweep_kernel(u, f, h2, ref)
    np.testing.assert_allclose(out, ref, rtol=1e-14)
    v, w = u.copy(), u.copy()
    numba.njit(parallel=True)(hw.red_black_sweep_kernel)(v, f, h2)
    hw.red_black_sweep_kernel(w, f, h2)
    np.testing.assert_allclose(v, w, rtol=1e-14)
    numba.njit(hw.gauss_seidel_sweep_kernel)(u, f, h2)


def test_bench_parallel_quick(tmp_path) -> None:
    pytest.importorskip("numba")
    script = BENCHMARKS / "bench_parallel.py"
    subprocess.run(
        [sys.executable, str(script), "--quick", "--out-dir", str(tmp_path)],
        check=True,
    )
    table = hw.read_results(tmp_path / "parallel.csv")
    assert set(table.variants()) == {"jacobi", "red_black", "gauss_seidel"}
    assert set(hw.REQUIRED_META) <= set(table.meta)
    assert all(r.median_s > 0 and r.block >= 1 for r in table.records)
    # Gauss-Seidel (lexicographic) is sequential: measured with one thread only
    assert {r.block for r in table.records if r.variant == "gauss_seidel"} == {1}


def test_parallel_results_contract() -> None:
    table = hw.load_results("parallel")
    assert set(hw.REQUIRED_META) <= set(table.meta)
    assert set(table.variants()) == {"jacobi", "red_black", "gauss_seidel"}
    assert "threads_available" in table.meta


# --------------------------------------------------------------------------
# Roofline model
# --------------------------------------------------------------------------


def test_kernel_counts_and_intensities() -> None:
    assert hw.kernel_counts("matmul", 10) == (2000.0, 2400.0)
    assert hw.arithmetic_intensity("matmul", 1200) == pytest.approx(100.0)  # n / 12
    assert hw.arithmetic_intensity("sum", 10**6) == 0.125
    assert hw.arithmetic_intensity("jacobi", 512) == 0.25
    # matmul flops grow like n^3, the traffic like n^2: intensity linear in n
    assert hw.arithmetic_intensity("matmul", 2000) == pytest.approx(
        2 * hw.arithmetic_intensity("matmul", 1000)
    )
    with pytest.raises(ValueError):
        hw.kernel_counts("fft", 8)
    with pytest.raises(ValueError):
        hw.kernel_counts("sum", 0)


def test_matvec_intensity_stays_below_one_quarter() -> None:
    # y = A x: 2n^2 flops; A (n^2), x and y (n each) move once, 8 bytes each
    for n in (1, 10, 1000, 10**5):
        flops, moved = hw.kernel_counts("matvec", n)
        assert (flops, moved) == (2.0 * n * n, 8.0 * (n * n + 2 * n))
        assert hw.arithmetic_intensity("matvec", n) < 0.25
    # it approaches 1/4 from below, while matmul's grows without bound
    assert hw.arithmetic_intensity("matvec", 10**6) == pytest.approx(0.25, rel=1e-5)
    assert hw.arithmetic_intensity("matmul", 30) > hw.arithmetic_intensity(
        "matvec", 10**6
    )


def test_roofline_is_the_minimum_of_two_roofs() -> None:
    peak, bw = 50.0, 20.0
    ridge = hw.ridge_intensity(peak, bw)
    assert ridge == 2.5
    intensity = np.array([0.1, 1.0, ridge, 10.0, 100.0])
    np.testing.assert_allclose(
        hw.roofline(intensity, peak, bw), [2.0, 20.0, 50.0, 50.0, 50.0]
    )
    assert hw.bandwidth_gbs(4e9, 2.0) == 2.0
    with pytest.raises(ValueError):
        hw.roofline(1.0, 0.0, bw)
    with pytest.raises(ValueError):
        hw.ridge_intensity(peak, -1.0)
    with pytest.raises(ValueError):
        hw.bandwidth_gbs(1.0, 0.0)


def test_stored_measurements_lie_under_their_roofline() -> None:
    # Peak = best BLAS GFLOP/s, bandwidth = stride-8 sum over the largest
    # array (every cache line is transferred). No kernel may beat the roof.
    sizes = hw.load_results("matmul_sizes").records
    peak = max(
        hw.gflops(r.n, r.n, r.n, r.median_s) for r in sizes if r.variant == "blas"
    )
    memory = hw.load_results("memory").records
    big = max(r.n for r in memory)
    stride8 = next(r for r in memory if r.variant == "stride8" and r.n == big)
    bw = hw.bandwidth_gbs(big, stride8.median_s)
    assert 5 < bw < 200 and 10 < peak < 500  # plausible for one core
    for r in sizes:
        perf = hw.gflops(r.n, r.n, r.n, r.median_s)
        roof = hw.roofline(hw.arithmetic_intensity("matmul", r.n), peak, bw)
        assert perf <= roof * 1.001
    stride1 = next(r for r in memory if r.variant == "stride1" and r.n == big)
    perf_sum = (big / 8) / stride1.median_s / 1e9
    assert perf_sum <= hw.roofline(0.125, peak, bw)


# --------------------------------------------------------------------------
# Cache simulator
# --------------------------------------------------------------------------


def _reference_lru(addresses, cache_bytes, line_bytes, ways) -> int:
    """Independent LRU model: one OrderedDict per set."""
    from collections import OrderedDict

    n_sets = cache_bytes // (line_bytes * ways)
    sets = [OrderedDict() for _ in range(n_sets)]
    misses = 0
    for a in addresses:
        line = a // line_bytes
        s = sets[line % n_sets]
        if line in s:
            s.move_to_end(line)
        else:
            misses += 1
            s[line] = None
            if len(s) > ways:
                s.popitem(last=False)
    return misses


@pytest.mark.parametrize("ways", [1, 2, 8])
def test_simulate_cache_matches_reference_lru(ways: int) -> None:
    rng = np.random.default_rng(60)
    # a mix of locality and jumps
    addresses = np.cumsum(rng.choice([8, 8, 8, 64, 4096, -2048], 5000)) % 65536
    stats = hw.simulate_cache(addresses, 2048, 64, ways)
    assert stats.accesses == 5000
    assert stats.misses == _reference_lru(addresses.tolist(), 2048, 64, ways)


def test_simulate_cache_textbook_cases() -> None:
    # a sequential stream: one miss per line (8 doubles per 64-byte line)
    stream = 8 * np.arange(512)
    assert hw.simulate_cache(stream, 8192).misses == 64
    # the same stream twice, it fits: the second pass only hits
    assert hw.simulate_cache(np.tile(stream, 2), 8192).misses == 64
    # cycling through one line more than a fully associative cache holds:
    # LRU always evicts the line that is needed next, every access misses
    cycle = np.tile(64 * np.arange(9), 5)
    assert hw.simulate_cache(cycle, 512, 64, ways=8).misses == 45
    # direct mapped: two lines 512 bytes apart share a set and evict each other
    ping = np.tile([0, 512], 10)
    assert hw.simulate_cache(ping, 512, 64, ways=1).misses == 20
    assert hw.simulate_cache(ping, 512, 64, ways=2).misses == 2


def test_simulate_cache_rejects_bad_geometry() -> None:
    with pytest.raises(ValueError):
        hw.simulate_cache([0], 4096, line_bytes=48)
    with pytest.raises(ValueError):
        hw.simulate_cache([0], 100, 64, 1)
    with pytest.raises(ValueError):
        hw.simulate_cache([0], 64 * 3, 64, 1)  # 3 sets


@pytest.mark.parametrize("variant", list(hw.VARIANTS))
def test_traced_kernels_still_compute_the_product(variant: str) -> None:
    addresses, tags, C = hw.trace_matmul(variant, 10, block=4, seed=3)
    rng = np.random.default_rng(3)
    A, B = rng.standard_normal((10, 10)), rng.standard_normal((10, 10))
    np.testing.assert_allclose(C, A @ B, rtol=1e-12, atol=1e-12)
    assert addresses.shape == tags.shape
    assert set(np.unique(tags)) == {0, 1, 2}
    # every address lies inside its own matrix
    size = 8 * 100
    assert np.all(addresses // size == tags)


def test_trace_counts_match_the_loops() -> None:
    n = 6
    ijk, _, _ = hw.trace_matmul("ijk", n)
    ikj, _, _ = hw.trace_matmul("ikj", n)
    assert len(ijk) == 2 * n**3 + 2 * n**2  # A, B per step; C read + write per (i, j)
    assert len(ikj) == 3 * n**3 + n**2  # B, C read, C write per step; A per (i, k)
    # blocked, recursive and peano with block 1 load A, B and C and store C
    # once per multiply-add: the longest trace, 4 n^3
    for variant in ("blocked", "recursive", "peano"):
        assert len(hw.trace_matmul(variant, n, block=1)[0]) == 4 * n**3
    with pytest.raises(ValueError):
        hw.trace_matmul("strassen", n)


def test_simulated_misses_rank_the_loop_orders_like_the_measurements() -> None:
    # 32 x 32 matrices (8 KiB each) through a 4 KiB cache: the order of the
    # miss counts is the order of the measured GFLOP/s, reversed
    misses = {}
    for variant in hw.VARIANTS:
        addresses, tags, _ = hw.trace_matmul(variant, 32, block=8)
        misses[variant] = hw.simulate_cache(addresses, 4096, 64, 8, tags).misses
    assert misses["jki"] > misses["ijk"] > misses["ikj"] > misses["blocked"]
    assert misses["recursive"] < misses["ikj"] / 2
    # ijk misses come from the column walk through B
    addresses, tags, _ = hw.trace_matmul("ijk", 32)
    by = hw.simulate_cache(addresses, 4096, 64, 8, tags).misses_by_tag
    assert by[1] > 10 * (by[0] + by[2])


def test_stencil_trace_reads_every_in_grid_neighbour() -> None:
    N = 16
    for make in (hw.row_major_curve, hw.hilbert_curve, hw.morton_curve):
        addresses = hw.stencil_trace(make(4))
        assert len(addresses) == 5 * N * N - 4 * N  # boundary cells have fewer
        assert set(np.unique(addresses) // 8) == set(range(N * N))
    # row-major: the first cell (0, 0) reads itself, (1, 0) and (0, 1)
    np.testing.assert_array_equal(
        hw.stencil_trace(hw.row_major_curve(4))[:3], [0, 128, 8]
    )


def test_space_filling_curves_win_only_when_three_rows_do_not_fit() -> None:
    # 128 x 128 grid, rows of 1 KiB: a row-major sweep needs about three
    # rows in cache. Below that it loads every line three times and the
    # Hilbert layout wins; above it row-major is optimal
    traces = {
        name: hw.stencil_trace(make(7))
        for name, make in (("row", hw.row_major_curve), ("hilbert", hw.hilbert_curve))
    }
    compulsory = 128 * 128 * 8 // 64

    def misses(name: str, kib: int) -> int:
        return hw.simulate_cache(traces[name], kib * 1024, 64, 8).misses

    assert misses("row", 2) > 2.5 * compulsory
    assert misses("hilbert", 2) < 0.6 * misses("row", 2)
    assert misses("row", 8) == compulsory
    assert compulsory < misses("hilbert", 8) < 1.5 * compulsory


# ---- speedup models --------------------------------------------------------


def test_amdahl_bounds_and_limits() -> None:
    p = np.array([1, 2, 4, 1024])
    np.testing.assert_allclose(hw.amdahl_speedup(0.0, p), p)
    np.testing.assert_allclose(hw.amdahl_speedup(1.0, p), 1.0)
    S = hw.amdahl_speedup(0.05, p)
    assert S[0] == 1.0
    assert np.all(np.diff(S) > 0) and S[-1] < 20.0  # never above 1/f
    assert hw.amdahl_speedup(0.05, 1e12) == pytest.approx(20.0, rel=1e-9)


def test_gustafson_is_linear_and_above_amdahl() -> None:
    p = np.arange(1, 65)
    S = hw.gustafson_speedup(0.1, p)
    np.testing.assert_allclose(np.diff(S), 0.9)
    assert np.all(S >= hw.amdahl_speedup(0.1, p) - 1e-12)


def test_karp_flatt_and_fit_recover_the_serial_fraction() -> None:
    p = np.array([2, 4, 8, 16, 32])
    S = hw.amdahl_speedup(0.07, p)
    np.testing.assert_allclose(hw.karp_flatt(S, p), 0.07, rtol=1e-12)
    assert hw.fit_amdahl(np.r_[1, p], np.r_[1.0, S]) == pytest.approx(0.07)
    # noisy measurements: the fit stays close
    rng = np.random.default_rng(0)
    noisy = S * (1 + 0.02 * rng.standard_normal(len(S)))
    assert hw.fit_amdahl(p, noisy) == pytest.approx(0.07, abs=0.01)


def test_karp_flatt_grows_when_overhead_grows_with_p() -> None:
    # time T(p) = T1 ((1 - f)/p + f) + c (p - 1): overhead linear in p
    p = np.array([2.0, 4.0, 8.0, 16.0])
    T = (0.95 / p + 0.05) + 0.01 * (p - 1)
    e = hw.karp_flatt(1.0 / T, p)
    assert np.all(np.diff(e) > 0)


def test_speedup_models_reject_bad_input() -> None:
    with pytest.raises(ValueError):
        hw.amdahl_speedup(1.5, 4)
    with pytest.raises(ValueError):
        hw.gustafson_speedup(0.1, 0)
    with pytest.raises(ValueError):
        hw.karp_flatt([2.0], [1])
    with pytest.raises(ValueError):
        hw.fit_amdahl([1, 1], [1.0, 1.0])
    with pytest.raises(ValueError):
        hw.fit_amdahl([2, 4], [1.0])


def test_amdahl_fit_on_stored_parallel_measurements() -> None:
    table = hw.load_results("parallel")
    recs = sorted(
        (r for r in table.records if r.variant == "jacobi" and r.n == 4096),
        key=lambda r: r.block,
    )
    p = np.array([r.block for r in recs])
    S = recs[0].median_s / np.array([r.median_s for r in recs])
    f = hw.fit_amdahl(p, S)
    assert 0.0 < f < 1.0


@pytest.mark.parametrize(
    ("script", "extra", "csv", "variants"),
    [
        ("bench_fft.py", [], "fft.csv", {"recursive", "iterative", "numpy"}),
    ],
)  # fmt: skip
def test_new_bench_scripts_quick(tmp_path, script, extra, csv, variants) -> None:
    pytest.importorskip("numba")
    path = BENCHMARKS / script
    subprocess.run(
        [sys.executable, str(path), "--quick", "--out-dir", str(tmp_path), *extra],
        check=True,
    )
    table = hw.read_results(tmp_path / csv)
    assert set(table.variants()) == variants
    assert set(hw.REQUIRED_META) <= set(table.meta)
    assert all(r.median_s > 0 for r in table.records)


@pytest.mark.parametrize("name", ["fft"])
def test_stored_benchmark_tables_load(name) -> None:
    table = hw.load_results(name)
    assert table.records and "cpu" in table.meta


def test_matmul_rejects_complex_input() -> None:
    from numprog.part1.ch08_hardware import hardware as hw

    A = np.array([[1.0, 1j], [0.0, 1.0]])
    for name in ("matmul_ijk", "matmul_ikj", "matmul_jki"):
        with pytest.raises(ValueError, match="complex"):
            getattr(hw, name)(A, np.eye(2))


# --------------------------------------------------------------------------
# The Peano matrix product
# --------------------------------------------------------------------------


@pytest.mark.parametrize("level", [1, 2])
def test_peano_kernel_does_the_updates_in_3d_peano_order(level) -> None:
    """With leaf 1 and n = 3^L, the A reads follow peano_curve_3d(L) exactly."""
    n = 3**level
    addresses, tags, C = hw.trace_matmul("peano", n, block=1)
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    np.testing.assert_allclose(C, A @ B, rtol=1e-12, atol=1e-12)
    a = addresses[tags == 0] // 8  # one read of A per update, row-major
    order = hw.peano_curve_3d(level)
    np.testing.assert_array_equal(a, order[:, 0] * n + order[:, 1])
    b = addresses[tags == 1] // 8 - n * n
    np.testing.assert_array_equal(b, order[:, 1] * n + order[:, 2])


@pytest.mark.parametrize("level", [1, 2, 3])
def test_peano_layout_makes_every_access_a_neighbour(level) -> None:
    """Stored along the Peano curve, each matrix is read in steps of -1, 0, 1."""
    n = 3**level
    addresses, tags, _ = hw.trace_matmul("peano", n, block=1, layout="peano")
    for tag in range(3):
        steps = np.diff(addresses[tags == tag] // 8)
        assert set(np.unique(steps)) <= {-1, 0, 1}
    # row-major storage of the same order jumps by a whole row
    addresses, tags, _ = hw.trace_matmul("peano", n, block=1)
    assert np.abs(np.diff(addresses[tags == 0] // 8)).max() == n


@pytest.mark.parametrize(("n", "leaf"), [(9, 3), (27, 3), (27, 9)])
def test_peano_layout_with_larger_leaves_steps_between_neighbour_blocks(
    n, leaf
) -> None:
    """Leaf > 1: elements jump inside a leaf, leaf blocks still step by 1."""
    addresses, tags, _ = hw.trace_matmul("peano", n, block=leaf, layout="peano")
    for tag in range(3):
        elements = addresses[tags == tag] // 8
        assert np.abs(np.diff(elements)).max() > 1  # the ikj leaf loop jumps
        blocks = elements // leaf**2  # each leaf block is contiguous
        assert set(np.unique(np.diff(blocks))) <= {-1, 0, 1}


def test_peano_layout_and_order_miss_least() -> None:
    """27 x 27 matrices through a 2 KiB cache: order and layout both count."""

    def misses(variant, layout):
        addresses, tags, _ = hw.trace_matmul(variant, 27, block=3, layout=layout)
        return hw.simulate_cache(addresses, 2048, 64, 8, tags).misses

    compulsory = 3 * 27 * 27 * 8 // 64
    best = misses("peano", "peano")
    assert compulsory <= best < 3 * compulsory
    assert best < misses("peano", "row_major") / 2
    assert best < misses("ikj", "row_major") / 2
    assert misses("ikj", "peano") > misses("ikj", "row_major")  # layout alone fails


def test_trace_matmul_layout_validation() -> None:
    with pytest.raises(ValueError, match="3\\^L"):
        hw.trace_matmul("ikj", 10, layout="peano")
    with pytest.raises(ValueError, match="layout"):
        hw.trace_matmul("ikj", 9, layout="hilbert")
    log: list[int] = []
    with pytest.raises(ValueError, match="index"):
        hw.TracedMatrix(np.zeros((2, 2)), 0, log, [], 0, index=[[0, 0], [1, 2]])
    with pytest.raises(ValueError, match="integer"):  # addresses stay integers
        hw.TracedMatrix(np.zeros((2, 2)), 0, log, [], 0, index=[[0.0, 1], [2, 3]])
