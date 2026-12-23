"""Tests for numprog.part3.ch11_space_filling_curves.partition and the index maps of
numprog.part1.ch08_hardware.sfc (chapter 11)."""

import numpy as np
import pytest

from numprog.part1.ch08_hardware import sfc
from numprog.part3.ch11_space_filling_curves import partition as pt

# --------------------------------------------------------------------------
# Index <-> cell
# --------------------------------------------------------------------------


@pytest.mark.parametrize("level", range(0, 7))
def test_index_maps_round_trip_and_match_the_curves(level) -> None:
    d = np.arange(4**level)
    np.testing.assert_array_equal(
        sfc.hilbert_coords(d, level), sfc.hilbert_curve(level)
    )
    np.testing.assert_array_equal(sfc.morton_coords(d, level), sfc.morton_curve(level))
    c = sfc.hilbert_curve(level)
    np.testing.assert_array_equal(sfc.hilbert_index(c[:, 0], c[:, 1], level), d)
    c = sfc.morton_curve(level)
    np.testing.assert_array_equal(sfc.morton_index(c[:, 0], c[:, 1], level), d)


def test_hilbert_steps_are_face_neighbours_and_morton_jumps() -> None:
    level = 5
    h = sfc.hilbert_coords(np.arange(4**level), level)
    assert np.all(np.abs(np.diff(h, axis=0)).sum(axis=1) == 1)
    # Morton jumps at every second step
    m = sfc.morton_coords(np.arange(4**level), level)
    steps = np.abs(np.diff(m, axis=0)).sum(axis=1)
    assert np.all(steps[::2] == 1) and np.all(steps[1::2] >= 2)


def test_morton_index_is_bit_interleaving() -> None:
    # row 0b101 = 5, col 0b011 = 3 -> bits r2 c2 r1 c1 r0 c0 = 1 0 0 1 1 1
    assert int(sfc.morton_index(5, 3, 3)) == 0b100111
    with pytest.raises(ValueError):
        sfc.morton_index(8, 0, 3)
    with pytest.raises(ValueError):
        sfc.hilbert_coords(64, 3)


def test_hilbert_is_hoelder_continuous_with_exponent_one_half() -> None:
    level = 6
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, 4**level, (2, 5000))
    di = np.abs(i - j)
    keep = di > 0
    dx = np.linalg.norm(
        sfc.hilbert_coords(i, level) - sfc.hilbert_coords(j, level), axis=-1
    )
    ratio = dx[keep] / np.sqrt(di[keep])
    assert ratio.max() <= np.sqrt(6) + 1e-9  # the known constant for Hilbert


# --------------------------------------------------------------------------
# Partitions
# --------------------------------------------------------------------------


def test_sfc_partition_balance_bound() -> None:
    rng = np.random.default_rng(1)
    for p in (2, 3, 7, 16):
        w = rng.uniform(0, 3, 500)
        parts = pt.sfc_partition(w, p)
        assert np.all(np.diff(parts) >= 0)  # consecutive pieces
        assert set(parts) == set(range(p))
        load = np.bincount(parts, weights=w)
        assert load.max() <= w.sum() / p + w.max() + 1e-12
    with pytest.raises(ValueError):
        pt.sfc_partition([1.0, -1.0], 2)


def test_sfc_partition_leaves_a_part_empty_only_for_a_heavy_node() -> None:
    assert set(pt.sfc_partition([1, 5, 5, 1, 1, 1, 1, 1], 4)) == {0, 2, 3}
    rng = np.random.default_rng(4)
    light = 0
    for _ in range(2000):
        p, n = int(rng.integers(2, 6)), int(rng.integers(5, 12))
        w = rng.integers(1, 9, n)
        if p * w.max() <= w.sum():
            light += 1
            assert set(pt.sfc_partition(w, p)) == set(range(p))
    assert light > 100


def test_strips_blocks_and_curves_have_the_textbook_edge_cuts() -> None:
    N, level = 32, 5
    E = pt.grid_edges(N)
    assert len(E) == 2 * N * (N - 1)
    for p in (4, 16, 64):
        q = int(np.sqrt(p))
        strips = pt.partition_quality(pt.strip_partition(N, p), E).edge_cut
        blocks = pt.partition_quality(pt.block_partition(N, q, q), E).edge_cut
        if p <= N:
            assert strips == (p - 1) * N
        assert blocks == 2 * (q - 1) * N
        hilbert = pt.partition_quality(pt.curve_partition(level, p), E).edge_cut
        row = pt.partition_quality(pt.curve_partition(level, p, "row_major"), E)
        assert hilbert <= row.edge_cut
        # for p = 4^k the Hilbert pieces are exactly square blocks
        assert hilbert == blocks
    # strips cut (p - 1) N edges, curve pieces about 2 (sqrt(p) - 1) N: for small p
    # strips can win, from p ~ 8 on the curve does for any p
    cuts = {}
    for p in (3, 12, 24, 32):
        hilbert = pt.partition_quality(pt.curve_partition(level, p), E).edge_cut
        strips = pt.partition_quality(pt.strip_partition(N, p), E).edge_cut
        cuts[p] = (hilbert, strips)
    assert cuts[3][0] > cuts[3][1]
    assert all(h < s for p, (h, s) in cuts.items() if p >= 12)


def test_strips_against_curves_on_the_16_x_16_grid() -> None:
    E = pt.grid_edges(16)

    def cuts(p: int) -> list[int]:
        parts = (
            pt.strip_partition(16, p),
            pt.curve_partition(4, p, "morton"),
            pt.curve_partition(4, p, "hilbert"),
            pt.recursive_spectral_bisection(E, 256, p),
        )
        return [pt.partition_quality(q, E).edge_cut for q in parts]

    strips, morton, hilbert, _ = cuts(2)
    assert strips == morton == hilbert == 16
    strips, morton, hilbert, _ = cuts(3)
    assert strips < min(morton, hilbert)
    for p in (2, 4, 8, 16, 32, 64):
        strips, morton, hilbert, spectral = cuts(p)
        assert spectral > max(morton, hilbert)
        assert p == 2 or strips > max(morton, hilbert)
        assert strips == (min(p, 16) - 1) * 16  # only 16 rows to give away


def test_partition_quality_fields() -> None:
    E = pt.grid_edges(4)
    q = pt.partition_quality(pt.strip_partition(4, 2), E)
    assert q == pt.PartitionQuality(1.0, 4, 4, 0.5)
    q = pt.partition_quality(
        pt.strip_partition(4, 2), E, weights=np.r_[np.ones(8), 3 * np.ones(8)]
    )
    assert q.imbalance == pytest.approx(1.5)


def test_coordinate_bisection_is_balanced() -> None:
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, (999, 2)) * [3, 1]
    parts = pt.recursive_coordinate_bisection(X, 8)
    counts = np.bincount(parts)
    assert counts.max() - counts.min() <= 1
    # the first cut is along the long x axis
    first = parts < 4
    assert X[first, 0].max() <= X[~first, 0].min() + 1e-12


def test_spectral_bisection_finds_components_and_straight_cuts() -> None:
    # two disconnected 6 x 6 grids
    E1 = pt.grid_edges(6)
    E = np.concatenate([E1, E1 + 36])
    parts = pt.recursive_spectral_bisection(E, 72, 2)
    assert pt.partition_quality(parts, E).edge_cut == 0
    # a 16 x 8 rectangle is cut across its long side: 8 edges
    r, c = np.divmod(np.arange(128), 16)
    idx = (r * 16 + c).reshape(8, 16)
    Er = np.concatenate([
        np.column_stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()]),
        np.column_stack([idx[:-1].ravel(), idx[1:].ravel()]),
    ])  # fmt: skip
    q = pt.partition_quality(pt.recursive_spectral_bisection(Er, 128, 2), Er)
    assert q.edge_cut == 8 and q.imbalance == 1.0


def test_sparse_fiedler_vector_matches_numpy() -> None:
    E = pt.grid_edges(5)
    lam, v = pt.sparse_fiedler_vector(E, 25, tol=1e-10)
    L = pt.laplacian_csr(E, 25).to_dense()
    w = np.linalg.eigvalsh(L)
    assert lam == pytest.approx(w[1], rel=1e-8)
    np.testing.assert_allclose(L @ v, lam * v, atol=1e-6)
    np.testing.assert_allclose(L, np.diag((pt.edges_to_adjacency(E, 25)).sum(1))
                               - pt.edges_to_adjacency(E, 25))  # fmt: skip


def test_spectral_beats_the_curve_on_an_irregular_mesh() -> None:
    q = pt.quadtree(pt.front_criterion(0.1), 6, 2)
    A = q.adjacency()
    spectral = pt.partition_quality(
        pt.recursive_spectral_bisection(A, q.n_leaves, 4), A
    )
    curve = pt.partition_quality(pt.sfc_partition(np.ones(q.n_leaves), 4), A)
    assert spectral.edge_cut < curve.edge_cut
    assert spectral.imbalance <= 1.01 and curve.imbalance <= 1.01


def test_coordinate_bisection_beats_spectral_bisection_on_four_parts() -> None:
    # the leaf centres alone can be enough, without looking at the edges
    q = pt.quadtree(pt.front_criterion(0.1), 7, 2)
    A = q.adjacency()
    for p in (4, 16):
        curve = pt.sfc_partition(np.ones(q.n_leaves), p)
        rcb = pt.recursive_coordinate_bisection(q.centers, p)
        spectral = pt.recursive_spectral_bisection(A, q.n_leaves, p)
        cut_curve, cut_rcb, cut_spectral = (
            pt.partition_quality(parts, A).edge_cut for parts in (curve, rcb, spectral)
        )
        assert max(cut_rcb, cut_spectral) < cut_curve
        assert (cut_rcb < cut_spectral) == (p == 4)


# --------------------------------------------------------------------------
# Quadtrees
# --------------------------------------------------------------------------


@pytest.mark.parametrize("curve", ["hilbert", "morton"])
def test_quadtree_tiles_the_square_in_curve_order(curve) -> None:
    q = pt.quadtree(pt.front_criterion(0.3), 7, 2, curve=curve)
    assert (q.size**2).sum() == pytest.approx(1.0)
    grid = q.label_grid()
    assert set(np.unique(grid)) == set(range(q.n_leaves))
    # each leaf is a contiguous run of the fine curve
    lv = q.max_level
    coords = (sfc.hilbert_coords if curve == "hilbert" else sfc.morton_coords)(
        np.arange(4**lv), lv
    )
    along = grid[coords[:, 0], coords[:, 1]]
    assert np.all(np.diff(along) >= 0)
    assert q.level.min() >= 2 and q.level.max() == 7


def test_consecutive_hilbert_leaves_share_an_edge() -> None:
    q = pt.quadtree(pt.front_criterion(0.6), 7, 2)
    edges = {tuple(e) for e in q.adjacency()}
    assert all((k, k + 1) in edges for k in range(q.n_leaves - 1))


def test_refinement_follows_the_front() -> None:
    q = pt.quadtree(pt.front_criterion(0.0, radius=0.3), 7, 2)
    c = q.centers
    r = np.hypot(c[:, 0] - 0.75, c[:, 1] - 0.5)
    fine = q.level == 7
    assert np.all(np.abs(r[fine] - 0.3) < 0.05)
    with pytest.raises(ValueError):
        pt.quadtree(pt.front_criterion(0.0), 3, 4)


def test_front_criterion_flags_every_leaf_the_circle_crosses() -> None:
    n, t = 64, 0.1
    h = 1 / n
    x = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(x, x)
    centers = np.column_stack([X.ravel(), Y.ravel()])
    flagged = pt.front_criterion(t)(centers, np.full(n * n, h))
    # the circle crosses a square iff its nearest point is inside the circle
    # and its farthest corner outside
    d = np.abs(centers - 0.5 - 0.25 * np.array([np.cos(0.2 * np.pi),
                                                np.sin(0.2 * np.pi)]))  # fmt: skip
    near = np.linalg.norm(np.maximum(d - h / 2, 0), axis=1)
    far = np.linalg.norm(d + h / 2, axis=1)
    crossed = (near < 0.3) & (far > 0.3)
    assert np.all(flagged[crossed])
    assert flagged.sum() > 2 * crossed.sum()  # and a margin around the front


def test_zero_tridiagonal_matrix_has_a_unit_eigenvector() -> None:
    for k in (1, 2, 3):
        lam, y = pt.smallest_tridiagonal_eigenpair(np.zeros(k), np.zeros(k - 1))
        assert lam == 0.0 and np.linalg.norm(y) == pytest.approx(1.0)


def test_smallest_tridiagonal_eigenpair_matches_numpy() -> None:
    rng = np.random.default_rng(3)
    for k in (1, 2, 7, 60):
        a, b = rng.normal(size=k), rng.normal(size=k - 1)
        T = np.diag(a) + np.diag(b, 1) + np.diag(b, -1)
        lam, y = pt.smallest_tridiagonal_eigenpair(a, b)
        assert lam == pytest.approx(np.linalg.eigvalsh(T)[0], abs=1e-12)
        np.testing.assert_allclose(T @ y, lam * y, atol=1e-9)


def test_partition_quality_counts_empty_parts_when_p_is_given() -> None:
    E = pt.grid_edges(16)
    for p in (32, 64):  # only 16 rows: the other processes stay empty
        q = pt.partition_quality(pt.strip_partition(16, p), E, p=p)
        assert q.imbalance == pytest.approx(p / 16)
    parts = pt.strip_partition(16, 4)
    assert pt.partition_quality(parts, E, p=4) == pt.partition_quality(parts, E)
    with pytest.raises(ValueError, match="part 3 does not exist"):
        pt.partition_quality(parts, E, p=3)
