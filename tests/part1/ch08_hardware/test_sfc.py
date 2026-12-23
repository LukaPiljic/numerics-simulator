"""Tests for numprog.part1.ch08_hardware.sfc. The curve properties themselves are tested
in test_hardware.py (chapter 8 uses them); here: the module split keeps the
chapter 8 names working."""

import numpy as np
import pytest

from numprog.part1.ch08_hardware import hardware as hw
from numprog.part1.ch08_hardware import sfc


def test_hardware_reexports_the_same_functions() -> None:
    for name in sfc.__all__:
        assert getattr(hw, name) is getattr(sfc, name)


def test_every_curve_is_a_permutation_of_the_grid() -> None:
    for make in (sfc.hilbert_curve, sfc.morton_curve, sfc.row_major_curve):
        index = sfc.visit_index(make(4))
        np.testing.assert_array_equal(np.sort(index.ravel()), np.arange(256))
    index = sfc.visit_index(sfc.peano_curve(2))
    np.testing.assert_array_equal(np.sort(index.ravel()), np.arange(81))


def test_index_functions_refuse_levels_whose_positions_overflow() -> None:
    """At level 32 the positions reach 4^32 = 2^64 and wrapped to negatives."""
    from numprog.part1.ch08_hardware import sfc

    n = 2**31 - 1
    assert sfc.morton_index(n, n, 31) == 4**31 - 1
    assert 0 <= sfc.hilbert_index(n, n, 31) < 4**31
    for f in (sfc.hilbert_index, sfc.morton_index):
        with pytest.raises(ValueError, match="level"):
            f(2**32 - 1, 2**32 - 1, 32)
    for f in (sfc.hilbert_coords, sfc.morton_coords):
        with pytest.raises(ValueError, match="level"):
            f(0, 32)


# --------------------------------------------------------------------------
# Index <-> cell maps
# --------------------------------------------------------------------------


@pytest.mark.parametrize("level", range(7))
def test_index_and_coords_invert_the_curves(level) -> None:
    n = 4**level
    for curve, index, coords in (
        (sfc.hilbert_curve, sfc.hilbert_index, sfc.hilbert_coords),
        (sfc.morton_curve, sfc.morton_index, sfc.morton_coords),
    ):
        c = curve(level)
        np.testing.assert_array_equal(index(c[:, 0], c[:, 1], level), np.arange(n))
        np.testing.assert_array_equal(coords(np.arange(n), level), c)


def test_index_functions_reject_non_integer_input() -> None:
    """Floats were cast with truncation: (0.9, 1.9) became cell (0, 1) and
    -0.5 became 0, which passed the range check."""
    for f in (sfc.hilbert_index, sfc.morton_index):
        for row, col in ((0.9, 1.9), (-0.5, 0), (1.0, 0), (np.array([0.0, 1.0]), 0)):
            with pytest.raises(ValueError, match="integer"):
                f(row, col, 1)
        with pytest.raises(ValueError, match="integer"):
            f(True, 0, 1)
    for f in (sfc.hilbert_coords, sfc.morton_coords):
        for d in (2.9, -0.5, np.array([0.0, 3.0])):
            with pytest.raises(ValueError, match="integer"):
                f(d, 1)
    # empty input (float64 by default) stays empty
    assert sfc.hilbert_index([], [], 2).shape == (0,)
    assert sfc.morton_coords([], 2).shape == (0, 2)
    # any integer dtype is fine, and gives the int64 result
    r = np.array([0, 1, 1, 0], dtype=np.uint8)
    c = np.array([0, 0, 1, 1], dtype=np.int16)
    np.testing.assert_array_equal(sfc.hilbert_index(r, c, 1), [0, 1, 2, 3])
    np.testing.assert_array_equal(
        sfc.hilbert_coords(np.arange(4, dtype=np.uint32), 1), np.stack([r, c], -1)
    )


# --------------------------------------------------------------------------
# The limit map: nested squares, Hoelder continuity
# --------------------------------------------------------------------------


def test_points_of_nested_intervals_lie_in_nested_squares() -> None:
    t = np.random.default_rng(1).random(500)
    for point, base in ((sfc.hilbert_point, 2), (sfc.peano_point, 3)):
        for level in range(1, 5):
            coarse = np.floor(point(t, level) * base**level)
            fine = np.floor(point(t, level + 1) * base ** (level + 1))
            np.testing.assert_array_equal(fine // base, coarse)


def test_hilbert_points_are_hoelder_continuous_with_exponent_one_half() -> None:
    """|f(s) - f(t)| <= sqrt(6) |s - t|^(1/2) for the limit curve (Euclidean).

    The level-L centre is within sqrt(2) / 2^(L+1) of f(t); for
    |s - t| >= 4^-L the two centres add at most sqrt(2) |s - t|^(1/2),
    so the iterates satisfy the bound with sqrt(6) + sqrt(2).
    """
    rng = np.random.default_rng(2)
    level = 7
    s, t = rng.random(4000), rng.random(4000)
    near = t + rng.random(4000) * 4.0 ** (-np.arange(4000) % level - 1)
    keep = near <= 1
    for a, b in ((s, t), (t[keep], near[keep])):
        gap = np.abs(a - b)
        ok = gap >= 4.0**-level
        dist = np.linalg.norm(
            sfc.hilbert_point(a[ok], level) - sfc.hilbert_point(b[ok], level), axis=1
        )
        assert np.all(dist <= (6**0.5 + 2**0.5) * gap[ok] ** 0.5)


def test_points_fill_the_square_and_validate() -> None:
    t = (np.arange(4**5) + 0.5) / 4**5
    cells = np.floor(sfc.hilbert_point(t, 5) * 32).astype(int)
    assert len({tuple(c) for c in cells}) == 4**5  # every cell is hit
    np.testing.assert_allclose(
        sfc.peano_point([0.0, 1.0], 2), [[1 / 18] * 2, [17 / 18] * 2]
    )
    for bad in (-0.1, 1.5, np.nan):
        with pytest.raises(ValueError, match="t must"):
            sfc.hilbert_point(bad, 3)
    with pytest.raises(ValueError, match="level"):
        sfc.peano_point(0.5, 9)
    with pytest.raises(ValueError, match="level"):
        sfc.peano_curve_3d(6)  # 27^6 rows would not fit comfortably
    with pytest.raises(ValueError, match="level"):
        sfc.moore_curve(-1)


# --------------------------------------------------------------------------
# Moore's curve
# --------------------------------------------------------------------------


@pytest.mark.parametrize("level", [1, 2, 3, 5])
def test_moore_curve_is_a_closed_hilbert_like_loop(level) -> None:
    c = sfc.moore_curve(level)
    N = 2**level
    index = sfc.visit_index(c)  # a permutation of the grid
    assert index.shape == (N, N)
    assert (np.abs(np.diff(c, axis=0)).sum(axis=1) == 1).all()
    assert np.abs(c[0] - c[-1]).sum() == 1  # closed: the end touches the start
    for k in range(level):  # aligned runs of 4^k cells fill 2^k squares
        chunks = c.reshape(-1, 4**k, 2)
        np.testing.assert_array_equal(chunks.max(1) - chunks.min(1) + 1, 2**k)
    # the Hilbert curve is open: its ends are a whole side apart
    h = sfc.hilbert_curve(level)
    assert np.abs(h[0] - h[-1]).sum() == N - 1


def test_moore_level_zero() -> None:
    np.testing.assert_array_equal(sfc.moore_curve(0), [[0, 0]])


# --------------------------------------------------------------------------
# The 3D Peano order and the block types of the Peano product
# --------------------------------------------------------------------------


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_peano_3d_is_a_unit_step_walk_through_the_cube(level) -> None:
    c = sfc.peano_curve_3d(level)
    N = 3**level
    assert c.shape == (N**3, 3)
    assert len({tuple(r) for r in c}) == N**3
    steps = np.abs(np.diff(c, axis=0))
    assert (steps.sum(axis=1) == 1).all() and (steps.max(axis=1) == 1).all()
    if level:
        np.testing.assert_array_equal(c[[0, -1]], [[0, 0, 0], [N - 1] * 3])
    for k in range(level + 1):  # aligned runs of 27^k triples fill 3^k cubes
        chunks = c.reshape(-1, 27**k, 3)
        np.testing.assert_array_equal(chunks.max(1) - chunks.min(1) + 1, 3**k)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_peano_3d_projects_onto_the_2d_peano_curve(level) -> None:
    """The (i, k), (k, j), (i, j) cells, in order of first visit, are the
    2D Peano curve or its reversal, and their Peano numbers move by -1, 0, 1."""
    c = sfc.peano_curve_3d(level)
    curve = sfc.peano_curve(level)
    index = sfc.visit_index(curve)
    for rows, cols in ((0, 1), (1, 2), (0, 2)):
        pos = index[c[:, rows], c[:, cols]]
        assert set(np.unique(np.diff(pos))) <= {-1, 0, 1}
        _, first = np.unique(pos, return_index=True)
        cells = np.column_stack([c[np.sort(first), rows], c[np.sort(first), cols]])
        assert np.array_equal(cells, curve) or np.array_equal(cells, curve[::-1])


def test_peano_block_types_follow_the_2d_curve() -> None:
    curve = sfc.peano_curve(2)
    for t in range(9):
        block = curve[9 * t : 9 * t + 9]
        br, bc = block[0] // 3
        local = block - 3 * np.array([br, bc])
        flips = tuple(bool(x) for x in local[0] == 2)  # starts in a far corner
        assert sfc.PEANO_TYPES[sfc.peano_block_type(int(br), int(bc))] == flips


def _stored_type(curve, rows, cols) -> str:
    """Type of the stored block of 3 x 3 sub-blocks at cells rows x cols."""
    pos = sfc.visit_index(curve)[np.ix_(rows, cols)]
    first = np.unravel_index(np.argmin(pos), pos.shape)  # start corner
    flips = (bool(first[0] == 2), bool(first[1] == 2))
    return {v: k for k, v in sfc.PEANO_TYPES.items()}[flips]


@pytest.mark.parametrize("level", [1, 2])
def test_peano_product_types_match_the_stored_blocks(level) -> None:
    """Cut A, B, C (stored along peano_curve(level + 1)) into blocks of
    side 3: each block update along peano_curve_3d(level) combines stored
    types as peano_product_type says, and all eight rules occur."""
    curve = sfc.peano_curve(level + 1)
    seen = set()
    for bi, bk, bj in sfc.peano_curve_3d(level):

        def cells(b):
            return np.arange(3 * b, 3 * b + 3)

        a = _stored_type(curve, cells(bi), cells(bk))
        b = _stored_type(curve, cells(bk), cells(bj))
        c = _stored_type(curve, cells(bi), cells(bj))
        assert sfc.peano_product_type(a, b) == c
        seen.add(a + b + c)
    rules = {"PPP", "QPQ", "RQP", "SQQ", "PRR", "RSR", "QRS", "SSS"}
    assert seen == rules  # all eight rules occur, nothing else
    for a in "PQRS":
        for b in "PQRS":
            if a + b not in {r[:2] for r in rules}:
                with pytest.raises(ValueError, match="never meet"):
                    sfc.peano_product_type(a, b)
    with pytest.raises(ValueError, match="a_type"):
        sfc.peano_product_type("T", "P")
    with pytest.raises(ValueError, match="block_row"):
        sfc.peano_block_type(3, 0)
