"""Space-filling curves: orders of the cells of a 2D grid, and their locality.

A space-filling curve is a continuous map f from the unit interval onto
the unit square. It is built by refinement: cut [0, 1] into 4 (Hilbert) or
9 (Peano) equal subintervals and the square into as many subsquares, send
the k-th subinterval to the k-th subsquare so that neighbouring
subintervals land on neighbouring subsquares, and repeat inside every
piece. The nested intervals around a parameter t then map to nested
squares, which shrink to the single point f(t). The limit is continuous
and covers every point of the square (the curve has positive area); the
computer only ever uses the discrete iterates: the order in which level L
visits the cells of an N x N grid.

Such an order turns the grid into a line: the order in which the cells are
stored in memory, or cut into pieces for parallel processes. A good curve
keeps cells that are neighbours in the plane close on the line. Chapter 8
uses these orders for cache locality (stencil sweeps, the cache simulator,
the Peano matrix product); the follow-up project, Numerics-Further,
partitions grids along them and sorts particles by Morton code for
Barnes-Hut.

The Peano matrix product, whose update order is peano_curve_3d, is due to
M. Bader and C. Zenger, "Cache oblivious matrix multiplication using an
element ordering based on a Peano curve", Linear Algebra and its
Applications 417 (2006), doi:10.1016/j.laa.2006.03.018.

Contents:
    2D orders           hilbert_curve, moore_curve (the closed variant),
                        morton_curve (Lebesgue / Z-order),
                        row_major_curve, peano_curve (side 3^level)
    3D order            peano_curve_3d (the update order of the Peano
                        matrix product), PEANO_TYPES, peano_block_type,
                        peano_product_type
    index <-> cell      hilbert_index, hilbert_coords, morton_index,
                        morton_coords (O(level) bit algorithms, vectorised)
    the limit map       hilbert_point, peano_point (the square of level L
                        that contains f(t))
    locality            visit_index, blocks_touched, neighbor_distances

Conventions:
    - A 2D order of level L is an array of shape (4^L, 2) holding the
      (row, col) cells of an N x N grid, N = 2^L, in visit order, i.e. in the
      order they would be laid out in memory (peano_curve: 9^L cells on a
      grid of side N = 3^L).
    - peano_curve_3d holds (i, k, j) triples: the index triples of the
      updates c_ij += a_ik b_kj. Matrices stored along peano_curve use
      (i, k) for A, (k, j) for B and (i, j) for C as (row, col).
    - Points of the limit map are (row, col) / N in the unit square, rows
      counted downwards like the cells.
    - numprog.part1.ch08_hardware.hardware re-exports every public name, so
      hw.hilbert_curve keeps working.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "PEANO_TYPES",
    "blocks_touched",
    "hilbert_coords",
    "hilbert_curve",
    "hilbert_index",
    "hilbert_point",
    "moore_curve",
    "morton_coords",
    "morton_curve",
    "morton_index",
    "neighbor_distances",
    "peano_block_type",
    "peano_curve",
    "peano_curve_3d",
    "peano_point",
    "peano_product_type",
    "row_major_curve",
    "visit_index",
]


def _check_size(value: int, name: str) -> int:
    """Return value if it is an integer >= 1, else raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return int(value)


# --------------------------------------------------------------------------
# Space-filling curves: orders of a 2^L x 2^L grid
# --------------------------------------------------------------------------


def _check_level(level: int) -> int:
    """Return level if it is an integer >= 0, else raise ValueError."""
    if isinstance(level, bool) or not isinstance(level, int | np.integer):
        raise ValueError(f"level must be an integer, got {level!r}")
    if level < 0:
        raise ValueError(f"level must be >= 0, got {level}")
    return int(level)


def hilbert_curve(level: int) -> NDArray[np.intp]:
    """Hilbert order of the 2^level x 2^level grid, shape (4^level, 2).

    Starts at (0, 0), ends at (0, N - 1), and every step moves to an
    adjacent cell. Built by doubling: the curve of side s is placed in the
    four quadrants (transposed in the first, shifted in the next two, and
    transposed and mirrored in the last) so that the ends meet. Every
    aligned run of 4^k cells fills a 2^k x 2^k square.
    Cost: O(4^level), vectorised.
    """
    level = _check_level(level)
    c = np.zeros((1, 2), dtype=np.intp)
    for s in 2 ** np.arange(level):
        t = c[:, ::-1]
        c = np.vstack([t, c + (s, 0), c + (s, s), (s - 1 - t) + (0, s)])
    return c


def peano_curve(level: int) -> NDArray[np.intp]:
    """Peano order of the 3^level x 3^level grid, shape (9^level, 2).

    Starts at (0, 0), ends at (N - 1, N - 1), every step moves to an
    adjacent cell. The 3 x 3 blocks are visited in a serpentine down the
    first column of blocks, up the second and down the third; each block
    holds a copy of the previous level, mirrored so that its start touches
    the end of the block before. Every aligned run of 9^k cells fills a
    3^k x 3^k square.

    Block types: a block is a copy of the level below with its rows
    reversed or not and its columns reversed or not, four types P, Q, R, S
    (PEANO_TYPES, peano_block_type). This is the serpentine type of Peano
    curve: it only mirrors its sub-blocks. Other variants orient the
    sub-blocks differently, and the meander type visits the nine
    sub-blocks in a different 3 x 3 pattern.
    Cost: O(9^level), vectorised.
    """
    level = _check_level(level)
    # (block row, block col, flip rows, flip cols) in visit order
    blocks = [
        (0, 0, False, False),
        (1, 0, False, True),
        (2, 0, False, False),
        (2, 1, True, False),
        (1, 1, True, True),
        (0, 1, True, False),
        (0, 2, False, False),
        (1, 2, False, True),
        (2, 2, False, False),
    ]
    c = np.zeros((1, 2), dtype=np.intp)
    for s in 3 ** np.arange(level):
        parts = []
        for br, bc, flip_r, flip_c in blocks:
            r = s - 1 - c[:, 0] if flip_r else c[:, 0]
            q = s - 1 - c[:, 1] if flip_c else c[:, 1]
            parts.append(np.column_stack([r + br * s, q + bc * s]))
        c = np.vstack(parts)
    return c


def morton_curve(level: int) -> NDArray[np.intp]:
    """Morton order (Z-order) of the 2^level x 2^level grid, shape (4^level, 2).

    The discrete iterate of Lebesgue's space-filling curve. The position t
    has the column in its even bits and the row in its odd bits, so the
    quadrants are visited row-major at every scale: the order in which
    matmul_recursive visits the blocks of C. The quadrants are copied
    without rotation, which makes the index plain bit interleaving and is
    also why the order jumps between quadrants, unlike the Hilbert curve.
    Lebesgue's continuous curve is still continuous and onto: it is
    defined on the Cantor set by the same digit interleaving and filled in
    linearly across the gaps, so the jumps live on those gaps, not in the
    limit.
    Cost: O(4^level * level), vectorised.
    """
    level = _check_level(level)
    t = np.arange(4**level, dtype=np.intp)
    row = np.zeros_like(t)
    col = np.zeros_like(t)
    for bit in range(level):
        col |= ((t >> (2 * bit)) & 1) << bit
        row |= ((t >> (2 * bit + 1)) & 1) << bit
    return np.column_stack([row, col])


def row_major_curve(level: int) -> NDArray[np.intp]:
    """Row-major order (row by row) of the 2^level x 2^level grid.

    Cost: O(4^level).
    """
    level = _check_level(level)
    row, col = np.divmod(np.arange(4**level, dtype=np.intp), 2**level)
    return np.column_stack([row, col])


def moore_curve(level: int) -> NDArray[np.intp]:
    """Moore's closed variant of the Hilbert curve, shape (4^level, 2).

    Four Hilbert curves of level - 1 fill the quadrants in a U (top left,
    bottom left, bottom right, top right); the two top ones are turned by
    180 degrees, so the curve starts and ends in neighbouring cells on the
    middle of the grid and closes into a loop. Every step moves to an
    adjacent cell, and every aligned run of 4^k cells, k < level, fills a
    2^k x 2^k square. It is the best-known sibling of the Hilbert curve
    among curves built from four quadrant copies; the closed loop suits
    periodic domains and rings of processes.

    Raises:
        ValueError: if level is not an integer >= 0.

    Cost: O(4^level), vectorised.
    """
    level = _check_level(level)
    if level == 0:
        return np.zeros((1, 2), dtype=np.intp)
    h = hilbert_curve(level - 1)
    s = 2 ** (level - 1)
    turned = s - 1 - h  # rotated by 180 degrees
    return np.vstack([turned, h + (s, 0), h + (s, s), turned + (0, s)])


# (block i, block k, block j, flip i, flip k, flip j) of the 27 sub-cubes of
# the 3D Peano curve, in visit order: j is the slowest axis, i the fastest,
# and every axis runs backwards when the sum of the slower block indices is
# odd (a serpentine in 3D). A sub-cube reverses an axis when the sum of the
# other two block indices is odd, so that it starts next to where the sub-cube
# before it ended.
def _peano_3d_blocks() -> list[tuple[int, int, int, bool, bool, bool]]:
    out = []
    for t in range(27):
        bj = t // 9
        bk = (t // 3) % 3 if bj % 2 == 0 else 2 - (t // 3) % 3
        bi = t % 3 if (bk + bj) % 2 == 0 else 2 - t % 3
        out.append(
            (bi, bk, bj, (bk + bj) % 2 == 1, (bi + bj) % 2 == 1, (bi + bk) % 2 == 1)
        )
    return out


_PEANO_3D_BLOCKS = _peano_3d_blocks()


def peano_curve_3d(level: int) -> NDArray[np.intp]:
    """3D Peano order of the 3^level cube, shape (27^level, 3), as (i, k, j).

    The update order of the Peano matrix product of Bader and Zenger (see
    the module docstring; hardware.peano_kernel):
    the t-th triple (i, k, j) is the update c_ij += a_ik b_kj done in step
    t. The 27 sub-cubes are visited in a 3D serpentine (j slowest, i
    fastest), each holding a mirrored copy of the level below. Every step
    changes exactly one index by 1. Projected onto the (i, k), (k, j) and
    (i, j) planes, the walk runs back and forth along the 2D Peano curve
    peano_curve(level), pausing while the other index moves: with A, B and
    C stored in that order, every update reads its three operands at most
    one element away from those of the update before.

    Raises:
        ValueError: if level is not an integer in 0 .. 5 (the order is
            built in memory, 27^level rows).

    Cost: O(27^level), vectorised.
    """
    level = _check_level(level)
    if level > 5:
        raise ValueError(f"level must be <= 5, got {level}")
    c = np.zeros((1, 3), dtype=np.intp)
    for s in 3 ** np.arange(level):
        parts = []
        for bi, bk, bj, fi, fk, fj in _PEANO_3D_BLOCKS:
            i = s - 1 - c[:, 0] if fi else c[:, 0]
            k = s - 1 - c[:, 1] if fk else c[:, 1]
            j = s - 1 - c[:, 2] if fj else c[:, 2]
            parts.append(np.column_stack([i + bi * s, k + bk * s, j + bj * s]))
        c = np.vstack(parts)
    return c


# Block types of the Peano order: (rows reversed, columns reversed) of a block
# stored along a copy of the curve, relative to peano_curve itself.
PEANO_TYPES: dict[str, tuple[bool, bool]] = {
    "P": (False, False),
    "Q": (False, True),
    "R": (True, False),
    "S": (True, True),
}


def peano_block_type(block_row: int, block_col: int) -> str:
    """Type of the sub-block at (block_row, block_col) of the 3 x 3 scheme.

    In peano_curve a sub-block reverses its rows when its block column is
    odd and its columns when its block row is odd: P, Q, P down the first
    block column, R, S, R up the second, P, Q, P down the third. Inside a
    block of type X the pattern repeats with X's reversals applied on top.

    Raises:
        ValueError: unless both indices are 0, 1 or 2.
    """
    for name, value in (("block_row", block_row), ("block_col", block_col)):
        if isinstance(value, bool) or value not in (0, 1, 2):
            raise ValueError(f"{name} must be 0, 1 or 2, got {value!r}")
    flips = (block_col % 2 == 1, block_row % 2 == 1)
    return next(k for k, v in PEANO_TYPES.items() if v == flips)


def peano_product_type(a_type: str, b_type: str) -> str:
    """Block type of C in a block update C += A B of the Peano product.

    With A, B and C stored along the Peano curve, cut each into 3 x 3
    blocks. A's block (bi, bk) reverses its rows iff bk is odd and its
    columns iff bi is odd (peano_block_type), B's block (bk, bj) its rows
    iff bj is odd and its columns iff bk is odd, C's block (bi, bj) its
    rows iff bj is odd and its columns iff bi is odd. So in every block
    update A's row reversal equals B's column reversal (both are the
    parity of bk), C reverses its rows like B and its columns like A. The
    eight admissible pairs give PP -> P, QP -> Q, RQ -> P, SQ -> Q,
    PR -> R, RS -> R, QR -> S, SS -> S. The same holds inside every block
    at every level, so a block update of any types is the basic scheme
    PP -> P with some of its index ranges run backwards.

    Raises:
        ValueError: for an unknown type, or a pair whose k parities differ
            (such blocks never meet in the product).
    """
    for name, value in (("a_type", a_type), ("b_type", b_type)):
        if value not in PEANO_TYPES:
            raise ValueError(f"{name} must be one of P, Q, R, S, got {value!r}")
    a_rows, a_cols = PEANO_TYPES[a_type]
    b_rows, b_cols = PEANO_TYPES[b_type]
    if a_rows != b_cols:
        raise ValueError(
            f"a_type {a_type} and b_type {b_type} disagree on the k blocks "
            "(A's rows vs. B's columns); they never meet in the Peano product"
        )
    return next(k for k, v in PEANO_TYPES.items() if v == (b_rows, a_cols))


# --------------------------------------------------------------------------
# Index <-> cell without building the whole curve
# --------------------------------------------------------------------------


# Positions are int64: 4^31 = 2^62 still fits, 4^32 = 2^64 wraps around.
MAX_INDEX_LEVEL = 31


def _check_index_level(level: int) -> int:
    level = _check_level(level)
    if level > MAX_INDEX_LEVEL:
        raise ValueError(
            f"level must be <= {MAX_INDEX_LEVEL} (positions are int64), got {level}"
        )
    return level


def _integers(x: ArrayLike, name: str) -> NDArray:
    """x as an integer array, without casting; ValueError for other dtypes."""
    a = np.asarray(x)
    if a.size == 0:  # np.asarray([]) is float64; nothing to truncate
        return a.astype(np.int64)
    if a.dtype == np.bool_ or not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{name} must be integers, got dtype {a.dtype}")
    return a


def _cells(row: ArrayLike, col: ArrayLike, level: int):
    level = _check_index_level(level)
    r, c = _integers(row, "row"), _integers(col, "col")
    n = 2**level
    if np.any(r < 0) or np.any(c < 0) or np.any(r >= n) or np.any(c >= n):
        raise ValueError(f"cells must lie in the {n} x {n} grid")
    return r.astype(np.int64), c.astype(np.int64), level


def _indices(d: ArrayLike, level: int):
    level = _check_index_level(level)
    t = _integers(d, "d")
    if np.any(t < 0) or np.any(t >= 4**level):
        raise ValueError(f"index must lie in 0 .. {4**level - 1}")
    return t.astype(np.int64), level


# The Hilbert curve as a table. In the basic orientation the quadrants (row
# half, column half) are visited in the order below. Each holds the curve of
# the level below in an orientation of its own: bit 0 of _HILBERT_TURN swaps
# rows and columns, bit 1 mirrors both. These are the four pieces hilbert_curve
# stacks. Swap and mirror commute, so orientations compose by XOR.
_HILBERT_QUADRANT = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.int64)
_HILBERT_TURN = np.array([1, 0, 0, 3], dtype=np.int64)
_HILBERT_VISIT = np.array([[0, 3], [1, 2]], dtype=np.int64)  # inverse of _QUADRANT


def _oriented(r, c, turn):
    """The quadrant (r, c) seen in the orientation `turn` (its own inverse)."""
    mirror, swap = turn >> 1, (turn & 1).astype(bool)
    r, c = r ^ mirror, c ^ mirror
    return np.where(swap, c, r), np.where(swap, r, c)


def hilbert_index(row: ArrayLike, col: ArrayLike, level: int) -> NDArray[np.int64]:
    """Position of cell (row, col) on the Hilbert curve of level `level`.

    The curve is a grammar: every square is visited quadrant by quadrant in
    a U shape: the first quadrant holds a transposed copy of the curve, the
    middle two plain copies, and the last a transposed and mirrored copy, so
    that the pieces join. Walking from the coarsest
    bit to the finest, each pair (row bit, column bit) names a quadrant. Its
    place in the visiting order is the next base-4 digit of the index, and
    the orientation for the next pair follows from a table with four
    entries. Equal to the position in hilbert_curve(level).

    Raises:
        ValueError: for non-integer cells, cells outside the
            2^level x 2^level grid, or level > MAX_INDEX_LEVEL (31).

    Cost: O(level) per cell, vectorised.
    """
    row, col, level = _cells(row, col, level)
    d = np.zeros(np.broadcast(row, col).shape, dtype=np.int64)
    turn = np.zeros_like(d)
    for bit in reversed(range(level)):
        r, c = _oriented((row >> bit) & 1, (col >> bit) & 1, turn)
        digit = _HILBERT_VISIT[r, c]
        d = 4 * d + digit
        turn = turn ^ _HILBERT_TURN[digit]
    return d


def hilbert_coords(d: ArrayLike, level: int) -> NDArray[np.int64]:
    """Cell (row, col) at position d of the Hilbert curve: the inverse of
    hilbert_index, reading the base-4 digits of d from the coarsest on.

    Returns:
        Array of shape d.shape + (2,).

    Raises:
        ValueError: for non-integer d, d outside 0 .. 4^level - 1, or
            level > MAX_INDEX_LEVEL.

    Cost: O(level) per index, vectorised.
    """
    t, level = _indices(d, level)
    row = np.zeros_like(t)
    col = np.zeros_like(t)
    turn = np.zeros_like(t)
    for bit in reversed(range(level)):
        digit = (t >> (2 * bit)) & 3
        quadrant = _HILBERT_QUADRANT[digit]
        r, c = _oriented(quadrant[..., 0], quadrant[..., 1], turn)
        row = 2 * row + r
        col = 2 * col + c
        turn = turn ^ _HILBERT_TURN[digit]
    return np.stack([row, col], axis=-1)


def morton_index(row: ArrayLike, col: ArrayLike, level: int) -> NDArray[np.int64]:
    """Position of cell (row, col) on the Morton (Z) curve: interleave the
    bits, column bits in the even and row bits in the odd positions. Equal
    to the position in morton_curve(level).

    Raises:
        ValueError: for non-integer cells, cells outside the grid, or
            level > MAX_INDEX_LEVEL.

    Cost: O(level) per cell, vectorised.
    """
    r, c, level = _cells(row, col, level)
    d = np.zeros(np.broadcast(r, c).shape, dtype=np.int64)
    for bit in range(level):
        d |= ((c >> bit) & 1) << (2 * bit)
        d |= ((r >> bit) & 1) << (2 * bit + 1)
    return d


def morton_coords(d: ArrayLike, level: int) -> NDArray[np.int64]:
    """Cell (row, col) at position d of the Morton curve (de-interleave).

    Raises:
        ValueError: for non-integer d, d outside 0 .. 4^level - 1, or
            level > MAX_INDEX_LEVEL.
    """
    t, level = _indices(d, level)
    r = np.zeros_like(t)
    c = np.zeros_like(t)
    for bit in range(level):
        c |= ((t >> (2 * bit)) & 1) << bit
        r |= ((t >> (2 * bit + 1)) & 1) << bit
    return np.stack([r, c], axis=-1)


# --------------------------------------------------------------------------
# The limit map f: [0, 1] -> [0, 1]^2, seen through its iterates
# --------------------------------------------------------------------------


def _parameter(t: ArrayLike, cells: int) -> NDArray[np.int64]:
    """Index of the subinterval of length 1 / cells that holds t (t = 1: last)."""
    t = np.asarray(t, dtype=np.float64)
    if not np.all(np.isfinite(t)) or np.any(t < 0) or np.any(t > 1):
        raise ValueError("t must lie in [0, 1]")
    return np.minimum(np.floor(t * cells), cells - 1).astype(np.int64)


def hilbert_point(t: ArrayLike, level: int) -> NDArray[np.float64]:
    """Centre of the level-L square that contains f(t), f the Hilbert curve.

    The t-th of the 4^level equal subintervals of [0, 1] is mapped onto the
    cell hilbert_coords(t) of the 2^level grid, so f(t) lies in that
    square, and the squares of t shrink and nest as the level grows. The
    centre is therefore within sqrt(2) / 2^(level + 1) of f(t). Points are
    (row, col) / 2^level, shape t.shape + (2,).

    Raises:
        ValueError: for t outside [0, 1], or level outside 0 .. 31.

    Cost: O(level) per parameter, vectorised.
    """
    level = _check_index_level(level)
    d = _parameter(t, 4**level)
    return (hilbert_coords(d, level) + 0.5) / 2**level


def peano_point(t: ArrayLike, level: int) -> NDArray[np.float64]:
    """Centre of the level-L square that contains f(t), f the Peano curve.

    As hilbert_point with 9^level subintervals and the 3^level grid of
    peano_curve(level). Points are (row, col) / 3^level, shape
    t.shape + (2,).

    Raises:
        ValueError: for t outside [0, 1], or level > 8 (the order is built
            in memory, 9^level cells).

    Cost: O(9^level) to build the order, then O(1) per parameter.
    """
    level = _check_level(level)
    if level > 8:
        raise ValueError(f"level must be <= 8, got {level}")
    d = _parameter(t, 9**level)
    return (peano_curve(level)[d] + 0.5) / 3**level


# --------------------------------------------------------------------------
# Locality metrics
# --------------------------------------------------------------------------


def visit_index(curve: ArrayLike) -> NDArray[np.intp]:
    """N x N grid holding each cell's position in the order (its address).

    Raises ValueError unless curve is a permutation of the cells of an
    N x N grid, given as an array of shape (N^2, 2).
    Cost: O(N^2).
    """
    c = np.asarray(curve)
    if c.ndim != 2 or c.shape[1] != 2 or not np.issubdtype(c.dtype, np.integer):
        raise ValueError(f"curve must be an integer array (K, 2), got {c.shape}")
    N = int(np.sqrt(len(c)) + 0.5)
    if N * N != len(c) or N == 0 or c.min() < 0 or c.max() >= N:
        raise ValueError("curve does not cover an N x N grid")
    index = np.full((N, N), -1, dtype=np.intp)
    index[c[:, 0], c[:, 1]] = np.arange(N * N)
    if (index < 0).any():
        raise ValueError("curve visits a cell twice")
    return index


def blocks_touched(index: ArrayLike, window: int, block: int) -> float:
    """Mean number of memory blocks a window x window tile touches.

    A block is `block` consecutive addresses (a cache line or a page); a
    cell with address a lies in block a // block. The mean runs over all
    tile positions with stride 1.
    Cost: O(N^2 window^2 log window).
    """
    index = np.asarray(index)
    if index.ndim != 2 or index.shape[0] != index.shape[1]:
        raise ValueError(f"index must be a square grid, got {index.shape}")
    window = _check_size(window, "window")
    block = _check_size(block, "block")
    if window > index.shape[0]:
        raise ValueError(f"window {window} is larger than the grid")
    tiles = np.lib.stride_tricks.sliding_window_view(index // block, (window,) * 2)
    tiles = np.sort(tiles.reshape(-1, window * window), axis=1)
    return float(np.mean(1 + np.count_nonzero(np.diff(tiles, axis=1), axis=1)))


def neighbor_distances(index: ArrayLike) -> NDArray[np.intp]:
    """Address distances |a - b| of all horizontally and vertically adjacent cells.

    Cost: O(N^2).
    """
    index = np.asarray(index, dtype=np.intp)
    return np.concatenate(
        [np.abs(np.diff(index, axis=0)).ravel(), np.abs(np.diff(index, axis=1)).ravel()]
    )
