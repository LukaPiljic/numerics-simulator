"""Chapter 3.3: fast summation with the fast multipole method and H-matrices.

A sum u_i = sum_j q_j G(x_i, x_j) over N sources and N targets costs N^2
kernel evaluations, and so does a product with the dense kernel matrix. Both
become cheap for the same reason: seen from far away, a cluster of sources
produces a smooth field that a few numbers describe to any accuracy.

- Barnes-Hut (chapter 3.2) keeps one term per cell, the total mass placed at
  the centre of mass, and pays O(N log N) because every particle walks the tree.
- The fast multipole method keeps p + 1 numbers per cell, the coefficients
  of a multipole expansion, and also expands the *field* inside a target cell
  (the local expansion). Translations between expansions move information
  up the tree (M2M), across between well-separated cells of the same size
  (M2L, at most 27 per cell) and down again (L2L). Every cell does a bounded
  amount of work, so for roughly evenly spread points the cost is O(N p^2)
  with an error of about c^p.
- The same idea in matrix form: a block of the kernel matrix whose row and
  column points are separated has low numerical rank. Adaptive cross
  approximation (ACA) finds a rank-k factorisation from about k rows and k
  columns of a smooth block. A HODLR matrix compresses every off-diagonal block of a
  recursive 2 x 2 partition; an H-matrix compresses only the blocks that
  satisfy the admissibility condition min(diam) <= eta dist, which keeps the
  ranks bounded in 2D as well.

For the 2D Laplace kernel log|x - y| the complex variable z = x + iy makes the
expansions short: log|z - z_j| = Re log(z - z_j), and log(z - z_j) expands in
powers of 1/(z - z_c) (multipole) or (z - z_c) (local).

Contents:
    FMM               fmm_potential (FMMResult), default_levels,
                      interaction_list, near_neighbors, log_potential_direct
    translations      p2m_coefficients, m2m_matrix, m2l_matrix, l2l_matrix
    low rank          aca (LowRankBlock), log_kernel
    hierarchical      hodlr, h_matrix (HMatrix), cluster_order

Conventions:
    - Points lie in the unit square [0, 1)^2, shape (N, 2); charges q are
      real and may have either sign.
    - The FMM tree is the uniform Morton quadtree of chapter 3.2's Barnes-Hut
      code (barnes_hut_tree); level l has 2^l x 2^l boxes of side h = 2^-l,
      box (row, col) covers [col h, (col + 1) h) x [row h, (row + 1) h).
    - Expansion coefficients are scaled by the box side: the multipole
      expansion of a box with centre z_c is
      a_0 log(z - z_c) + sum_k a_k (h / (z - z_c))^k and the local one is
      sum_k b_k ((z - z_c) / h)^k, so translation matrices depend only on
      the relative position of two boxes and never on the level.
    - The potential is u_i = sum_{j != i} q_j log|x_i - x_j| (self term
      left out, and also pairs at the same position); log_kernel uses the
      same convention (0 where x_i = y_j).
    - Low-rank blocks are A ~ U V^T. Operation counts are reported next to
      results, so complexity is measured by counting, not by a stopwatch.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import comb

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch06_iterative_methods.iterative import LinearOperator
from numprog.part1.ch08_hardware import sfc
from numprog.part3.ch12_particles.particles import barnes_hut_tree

Array = NDArray[np.float64]
CArray = NDArray[np.complex128]
IntArray = NDArray[np.int64]

MAX_LEVELS = 10


# --------------------------------------------------------------------------
# Input checks and the direct sum
# --------------------------------------------------------------------------


def _points(x: ArrayLike) -> Array:
    X = np.array(x, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 2 or len(X) < 2:
        raise ValueError(f"x must have shape (N, 2) with N >= 2, got {X.shape}")
    if not np.all(np.isfinite(X)) or np.any(X < 0) or np.any(X >= 1):
        raise ValueError("x must lie in the unit square [0, 1)^2")
    return X


def _charges(q: ArrayLike, n: int) -> Array:
    Q = np.array(q, dtype=np.float64)
    if Q.shape != (n,) or not np.all(np.isfinite(Q)):
        raise ValueError(f"q must be finite with shape ({n},), got {Q.shape}")
    return Q


def log_potential_direct(x: ArrayLike, q: ArrayLike) -> Array:
    """u_i = sum_{j != i} q_j log|x_i - x_j| by direct summation.

    Pairs at the same position contribute 0.

    Raises:
        ValueError: for x not of shape (N, 2) in [0, 1)^2, or q of the wrong
            shape.

    Cost: N (N - 1) kernel evaluations, O(N^2) memory.
    """
    X = _points(x)
    Q = _charges(q, len(X))
    return log_kernel(X, X) @ Q


def log_kernel(X: ArrayLike, Y: ArrayLike) -> Array:
    """The matrix log|x_i - y_j|, with 0 where x_i = y_j (the self term).

    Accepts points of shape (n, d) or (n,) (1D), so that it plugs into aca,
    hodlr and h_matrix like the Kernel objects of chapter 24 (not in this
    project).

    Raises:
        nothing itself; the points are not validated. Dimensions such as 3
        and 2 give NumPy's broadcasting error, but 1D points against (m, d)
        points broadcast silently to a meaningless matrix.

    Cost: n m kernel evaluations.
    """
    Xa = np.asarray(X, dtype=np.float64)
    Ya = np.asarray(Y, dtype=np.float64)
    Xa = Xa[:, None] if Xa.ndim == 1 else Xa
    Ya = Ya[:, None] if Ya.ndim == 1 else Ya
    d = Xa[:, None, :] - Ya[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", d, d)
    out = np.zeros_like(r2)
    pos = r2 > 0
    out[pos] = 0.5 * np.log(r2[pos])
    return out


# --------------------------------------------------------------------------
# Expansions and translations (scaled by the box side)
# --------------------------------------------------------------------------


def _check_p(p_order: int) -> int:
    if isinstance(p_order, bool) or not isinstance(p_order, int | np.integer):
        raise ValueError(f"p_order must be an integer, got {p_order!r}")
    if not 1 <= p_order <= 40:
        raise ValueError(f"p_order must lie in 1..40, got {p_order}")
    return int(p_order)


def p2m_coefficients(dz: ArrayLike, q: ArrayLike, p_order: int) -> CArray:
    """Scaled multipole coefficients of charges at offsets dz = (z_j - z_c) / h.

    log(z - z_j) = log(z - z_c) - sum_k (1/k) ((z_j - z_c) / (z - z_c))^k,
    so a_0 = sum q_j and a_k = -sum_j q_j dz_j^k / k.

    Raises:
        ValueError: if p_order is not in 1..40 or dz and q differ in length.

    Cost: O(n p) for n charges.
    """
    p = _check_p(p_order)
    w = np.asarray(dz, dtype=np.complex128).ravel()
    Q = np.asarray(q, dtype=np.float64).ravel()
    if w.shape != Q.shape:
        raise ValueError("dz and q must have the same length")
    k = np.arange(1, p + 1)
    a = np.empty(p + 1, dtype=np.complex128)
    a[0] = Q.sum()
    a[1:] = -(Q[:, None] * w[:, None] ** k).sum(axis=0) / k
    return a


def m2m_matrix(z0: complex, p_order: int, ratio: float = 0.5) -> CArray:
    """Matrix T with b = T a: a multipole expansion about a child centre at
    offset z0 (in parent box sides) shifted to the parent centre.

    Unscaled, b_l = -a_0 z0^l / l + sum_{k=1}^{l} a_k z0^(l-k) C(l-1, k-1)
    (exact for l <= p, since b_l needs only a_0 .. a_l; the shifted expansion
    itself is infinite and is cut off at order p). ratio is
    h_child / h_parent.

    Raises:
        ValueError: if p_order is not in 1..40.

    Cost: O(p^2).
    """
    p = _check_p(p_order)
    T = np.zeros((p + 1, p + 1), dtype=np.complex128)
    T[0, 0] = 1.0
    for ll in range(1, p + 1):
        T[ll, 0] = -(z0**ll) / ll
        for k in range(1, ll + 1):
            T[ll, k] = ratio**k * z0 ** (ll - k) * comb(ll - 1, k - 1)
    return T


def m2l_matrix(z0: complex, p_order: int, log_h: float = 0.0) -> CArray:
    """Matrix T with b = T a: the multipole expansion of a source box at
    offset z0 (in box sides, |z0| >= 2) turned into a local expansion about
    the target centre.

    Unscaled, b_0 = a_0 log(-z0) + sum_k (-1)^k a_k / z0^k and
    b_l = -a_0 / (l z0^l) + z0^-l sum_k (-1)^k a_k C(l + k - 1, k - 1) / z0^k.
    For boxes from the interaction list (|z0| >= 2, both expansions valid
    in discs of radius sqrt(2)/2 box sides) the truncation error is at most
    1.3 c^p sum |q_j| with c = sqrt(2) / (4 - sqrt(2)), about 0.55 (relative
    to the field it can be larger when charges cancel); for random charges
    the measured error falls by a factor of about 3 per order.
    log_h = log(h) restores the unscaled constant a_0 log(h).

    Raises:
        ValueError: if p_order is not in 1..40 or z0 = 0.

    Cost: O(p^2).
    """
    p = _check_p(p_order)
    if z0 == 0:
        raise ValueError("z0 must be nonzero")
    T = np.zeros((p + 1, p + 1), dtype=np.complex128)
    k = np.arange(1, p + 1)
    sign = (-1.0) ** k
    T[0, 0] = np.log(-z0) + log_h
    T[0, 1:] = sign / z0**k
    for ll in range(1, p + 1):
        T[ll, 0] = -1.0 / (ll * z0**ll)
        binom = np.array([comb(ll + kk - 1, kk - 1) for kk in k], dtype=np.float64)
        T[ll, 1:] = sign * binom / z0 ** (k + ll)
    return T


def l2l_matrix(z0: complex, p_order: int, ratio: float = 2.0) -> CArray:
    """Matrix T with b = T a: a local expansion about a parent centre moved
    to a child centre; z0 = parent centre - child centre in parent box sides.

    Unscaled, b_l = sum_{k >= l} a_k C(k, l) (-z0)^(k - l) (Taylor shift,
    exact). ratio is h_parent / h_child.

    Raises:
        ValueError: if p_order is not in 1..40.

    Cost: O(p^2).
    """
    p = _check_p(p_order)
    T = np.zeros((p + 1, p + 1), dtype=np.complex128)
    for ll in range(p + 1):
        for k in range(ll, p + 1):
            T[ll, k] = comb(k, ll) * (-z0) ** (k - ll) / ratio**ll
    return T


def _quadrant_offset(qd: int) -> complex:
    """Child centre - parent centre in parent sides for Morton quadrant qd
    (bit 0: column, bit 1: row)."""
    return complex((qd & 1) - 0.5, (qd >> 1) - 0.5) / 2


# --------------------------------------------------------------------------
# Box lists on the uniform quadtree
# --------------------------------------------------------------------------


def _check_box(row: int, col: int, level: int) -> None:
    if not 0 <= level <= MAX_LEVELS:
        raise ValueError(f"level must lie in 0..{MAX_LEVELS}, got {level}")
    n = 2**level
    if not (0 <= row < n and 0 <= col < n):
        raise ValueError(f"box ({row}, {col}) lies outside the {n} x {n} grid")


def _interaction_pairs(
    r: IntArray, c: IntArray, level: int
) -> tuple[IntArray, IntArray, IntArray, IntArray]:
    """For boxes (r, c): (box index, source row, source col, offset key)
    of every box in their interaction lists (children of the parent's
    neighbours that are not neighbours themselves)."""
    n = 2**level
    idx, sr_all, sc_all = [], [], []
    for a in range(-2, 4):
        for b in range(-2, 4):
            sr = 2 * (r // 2) + a
            sc = 2 * (c // 2) + b
            ok = (sr >= 0) & (sr < n) & (sc >= 0) & (sc < n)
            ok &= np.maximum(np.abs(sr - r), np.abs(sc - c)) >= 2
            idx.append(np.flatnonzero(ok))
            sr_all.append(sr[ok])
            sc_all.append(sc[ok])
    i = np.concatenate(idx)
    sr, sc = np.concatenate(sr_all), np.concatenate(sc_all)
    key = (sr - r[i] + 3) * 7 + (sc - c[i] + 3)
    return i, sr, sc, key


def interaction_list(row: int, col: int, level: int) -> IntArray:
    """The boxes (row, col) whose multipole expansions the box (row, col) of
    the given level receives through M2L: children of its parent's
    neighbours (and of its parent) that do not touch it. At most 27
    (reached on level >= 3 by every box whose parent does not touch the
    border); empty on levels 0 and 1.

    Raises:
        ValueError: for a box outside the grid or a level outside 0..10.
    """
    _check_box(row, col, level)
    if level < 2:
        return np.zeros((0, 2), dtype=np.int64)
    _, sr, sc, _ = _interaction_pairs(
        np.array([row], dtype=np.int64), np.array([col], dtype=np.int64), level
    )
    return np.column_stack([sr, sc]).astype(np.int64)


def near_neighbors(row: int, col: int, level: int) -> IntArray:
    """The box itself and the boxes that touch it (at most 9): the leaves
    whose particles interact with it directly (P2P).

    Raises:
        ValueError: for a box outside the grid or a level outside 0..10.
    """
    _check_box(row, col, level)
    n = 2**level
    out = [
        (row + a, col + b)
        for a in (-1, 0, 1)
        for b in (-1, 0, 1)
        if 0 <= row + a < n and 0 <= col + b < n
    ]
    return np.array(out, dtype=np.int64)


# --------------------------------------------------------------------------
# The fast multipole method
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FMMResult:
    """Potential and operation counts of one FMM evaluation.

    Attributes:
        potential: u_i = sum_{j != i} q_j log|x_i - x_j|, shape (N,).
        p_order, levels: expansion order and number of the leaf level.
        p2p: particle pairs summed directly (near field).
        p2m, l2p: particles put into / evaluated from leaf expansions.
        m2m, l2l: expansion translations up / down the tree.
        m2l: multipole-to-local translations (interaction lists).
    """

    potential: Array
    p_order: int
    levels: int
    p2p: int
    p2m: int
    m2m: int
    m2l: int
    l2l: int
    l2p: int

    @property
    def translations(self) -> int:
        """All expansion-to-expansion translations, each O(p^2)."""
        return self.m2m + self.m2l + self.l2l

    @property
    def work(self) -> int:
        """Flop-like work: pairs + (p+1) per particle-expansion term +
        (p+1)^2 per translation."""
        p1 = self.p_order + 1
        return self.p2p + p1 * (self.p2m + self.l2p) + p1 * p1 * self.translations


def default_levels(n: int, per_leaf: int = 16) -> int:
    """Leaf level with about per_leaf particles per leaf for n uniform
    points: round(log4(n / per_leaf)), clipped to 2..10.

    Raises:
        ValueError: if n < 1 or per_leaf < 1.
    """
    if n < 1 or per_leaf < 1:
        raise ValueError("n and per_leaf must be >= 1")
    lev = int(round(np.log(n / per_leaf) / np.log(4))) if n > per_leaf else 2
    return int(min(MAX_LEVELS, max(2, lev)))


def _expand_ranges(lo: IntArray, hi: IntArray) -> tuple[IntArray, IntArray]:
    """(owner, j): for each range [lo_k, hi_k) the index k repeated and the
    entries lo_k .. hi_k - 1."""
    # np.repeat takes only the platform's index type, 32 bits in the browser
    k = (hi - lo).astype(np.intp)
    owner = np.repeat(np.arange(len(lo)), k)
    j = np.repeat(lo, k) + (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k))
    return owner, j


def fmm_potential(
    x: ArrayLike, q: ArrayLike, p_order: int = 10, levels: int | None = None
) -> FMMResult:
    """The 2D logarithmic potential u_i = sum_{j != i} q_j log|x_i - x_j|
    with the fast multipole method on a uniform quadtree.

    1. Tree: sort the particles in Morton order (chapter 3.2's Barnes-Hut
       tree with depth = levels); the leaves are the 4^levels boxes.
    2. Upward pass: P2M forms the multipole expansion of every leaf, M2M
       shifts the four children into their parent, level by level.
    3. Downward pass, levels 2 .. leaves: every box gets the local
       expansion of its parent (L2L) plus the M2L translations of the
       multipole expansions in its interaction list.
    4. Leaves: evaluate the local expansion at each particle (L2P) and add
       the near field directly (P2P, the box and its <= 8 neighbours).

    Each box receives at most 27 M2L translations whose source centre lies
    at least 2 box sides away, so the error falls at least like
    (sqrt2/(4 - sqrt2))^p, about 0.55^p; for random charges it is measured to
    fall by a factor of about 3 per order. With levels ~ log4(N / s) and
    evenly spread points the work is O(N (9 s + 27 p^2 / s)) = O(N): linear
    in N, unlike Barnes-Hut's O(N log N) and the O(N^2) direct sum.

    Pairs at the same position contribute 0, as in log_potential_direct.

    Args:
        x: positions in [0, 1)^2, shape (N, 2).
        q: real charges, shape (N,).
        p_order: number of expansion terms after the log term (1..40).
        levels: leaf level (2..10); default ~ log4(N / 16).

    Returns:
        FMMResult with the potential and the operation counts.

    Raises:
        ValueError: for invalid x, q, p_order or levels.

    Cost for roughly evenly spread points:
    O(N p + 4^levels 27 p^2 + 9 N^2 / 4^levels) operations, O(N) for
    levels ~ log4(N / s). Points clustered in a few leaves make the near
    field O(N^2) on this uniform tree.
    """
    X = _points(x)
    N = len(X)
    Q = _charges(q, N)
    p = _check_p(p_order)
    L = default_levels(N) if levels is None else levels
    if isinstance(L, bool) or not isinstance(L, int | np.integer) or not 2 <= L <= 10:
        raise ValueError(f"levels must be an integer in 2..{MAX_LEVELS}, got {levels}")
    L = int(L)
    tree = barnes_hut_tree(X, None, depth=L)  # Morton order and occupied boxes
    order = tree.order
    Z = X[order, 0] + 1j * X[order, 1]
    Qs = Q[order]

    def centers(codes: IntArray, lev: int) -> CArray:
        rc = sfc.morton_coords(codes, lev)
        h = 2.0**-lev
        return (rc[:, 1] + 0.5) * h + 1j * (rc[:, 0] + 0.5) * h

    # --- P2M on the occupied leaves -------------------------------------
    h_leaf = 2.0**-L
    leaf_codes = tree.codes[L]
    start = tree.first[L]
    box_of = np.repeat(np.arange(len(leaf_codes)), tree.last[L] - start)
    dz = (Z - centers(leaf_codes, L)[box_of]) / h_leaf
    k = np.arange(1, p + 1)
    terms = np.empty((N, p + 1), dtype=np.complex128)
    terms[:, 0] = Qs
    terms[:, 1:] = -Qs[:, None] * dz[:, None] ** k / k
    M = [np.zeros((4**lev, p + 1), dtype=np.complex128) for lev in range(L + 1)]
    M[L][leaf_codes] = np.add.reduceat(terms, start, axis=0)
    counts = {"p2p": 0, "p2m": N, "m2m": 0, "m2l": 0, "l2l": 0, "l2p": N}

    # --- upward pass: M2M ----------------------------------------------
    up = [m2m_matrix(_quadrant_offset(qd), p) for qd in range(4)]
    for lev in range(L, 2, -1):
        child = M[lev].reshape(4 ** (lev - 1), 4, p + 1)
        M[lev - 1] = sum(child[:, qd, :] @ up[qd].T for qd in range(4))
        counts["m2m"] += len(tree.codes[lev])

    # --- downward pass: L2L + M2L --------------------------------------
    down = [l2l_matrix(-_quadrant_offset(qd), p) for qd in range(4)]
    Lc = np.zeros((4, p + 1), dtype=np.complex128)  # level 1: no far field
    for lev in range(2, L + 1):
        parent = Lc
        Lc = np.zeros((4**lev, p + 1), dtype=np.complex128)
        view = Lc.reshape(4 ** (lev - 1), 4, p + 1)
        for qd in range(4):
            view[:, qd, :] = parent @ down[qd].T
        codes = tree.codes[lev]
        if lev > 2:
            counts["l2l"] += len(codes)
        rc = sfc.morton_coords(codes, lev)
        i, sr, sc, key = _interaction_pairs(rc[:, 0], rc[:, 1], lev)
        scode = sfc.morton_index(sr, sc, lev)
        pos = np.minimum(np.searchsorted(codes, scode), len(codes) - 1)
        occupied = codes[pos] == scode
        i, scode, key = i[occupied], scode[occupied], key[occupied]
        tcode = codes[i]
        counts["m2l"] += len(i)
        log_h = float(np.log(2.0**-lev))
        for kk in np.unique(key):
            sel = key == kk
            z0 = complex(kk % 7 - 3, kk // 7 - 3)
            T = m2l_matrix(z0, p, log_h)
            # one source per (target, offset): no repeated targets in sel
            Lc[tcode[sel]] += M[lev][scode[sel]] @ T.T

    # --- L2P -------------------------------------------------------------
    powers = np.ones((N, p + 1), dtype=np.complex128)
    powers[:, 1:] = dz[:, None] ** k
    u = np.real(np.einsum("ij,ij->i", powers, Lc[leaf_codes][box_of]))

    # --- P2P with the near neighbours -----------------------------------
    n = 2**L
    first = np.zeros(4**L, dtype=np.int64)
    last = np.zeros(4**L, dtype=np.int64)
    first[leaf_codes], last[leaf_codes] = start, tree.last[L]
    rc = sfc.morton_coords(leaf_codes, L)[box_of]  # leaf of every particle
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            r, c = rc[:, 0] + a, rc[:, 1] + b
            ok = np.flatnonzero((r >= 0) & (r < n) & (c >= 0) & (c < n))
            ncode = sfc.morton_index(r[ok], c[ok], L)
            owner, j = _expand_ranges(first[ncode], last[ncode])
            i = ok[owner]
            keep = i != j
            i, j = i[keep], j[keep]
            d = Z[i] - Z[j]
            r2 = d.real**2 + d.imag**2
            r2[r2 == 0] = 1.0  # same position: log 1 = 0, as in log_kernel
            np.add.at(u, i, Qs[j] * 0.5 * np.log(r2))
            counts["p2p"] += len(i)

    potential = np.empty(N)
    potential[order] = u
    return FMMResult(potential, p, L, **counts)


# --------------------------------------------------------------------------
# Adaptive cross approximation
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LowRankBlock:
    """A ~ U V^T, with U of shape (m, k) and V of shape (n, k).

    Two factors because a far-field block is rectangular and not symmetric.
    The kernels.LowRank of chapter 24 (not in this project) stores one
    factor, K ~ F F^T, for a symmetric positive semidefinite kernel matrix
    (pivoted Cholesky, Nystroem); the two are not interchangeable.

    Attributes:
        U, V: the factors.
        evaluations: kernel entries evaluated to build them.
    """

    U: Array
    V: Array
    evaluations: int

    @property
    def rank(self) -> int:
        return self.U.shape[1]

    @property
    def storage(self) -> int:
        """Numbers stored: k (m + n) instead of m n."""
        return self.U.size + self.V.size

    def to_dense(self) -> Array:
        return self.U @ self.V.T

    def matvec(self, x: ArrayLike) -> Array:
        """A x ~ U (V^T x). Cost: O(k (m + n))."""
        return self.U @ (self.V.T @ np.asarray(x, dtype=np.float64))


def _accessor(
    kernel: ArrayLike | Callable[[Array, Array], ArrayLike],
    rows: ArrayLike | None,
    cols: ArrayLike | None,
) -> tuple[Callable[[int], Array], Callable[[int], Array], int, int]:
    """(row(i), col(j), m, n) for a dense matrix with index sets or for a
    kernel with point sets."""
    if callable(kernel):
        if rows is None or cols is None:
            raise ValueError("rows and cols (points) are required with a kernel")
        R = np.array(rows, dtype=np.float64)
        C = np.array(cols, dtype=np.float64)
        if R.ndim not in (1, 2) or C.ndim != R.ndim or len(R) == 0 or len(C) == 0:
            raise ValueError("rows and cols must be non-empty point arrays")

        def row(i: int) -> Array:
            return np.asarray(kernel(R[i : i + 1], C), dtype=np.float64).ravel()

        def col(j: int) -> Array:
            return np.asarray(kernel(R, C[j : j + 1]), dtype=np.float64).ravel()

        return row, col, len(R), len(C)
    A = np.asarray(kernel, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError(f"kernel must be callable or a 2-D array, got {A.shape}")
    ri = np.arange(A.shape[0]) if rows is None else np.asarray(rows, dtype=np.int64)
    cj = np.arange(A.shape[1]) if cols is None else np.asarray(cols, dtype=np.int64)
    if ri.ndim != 1 or cj.ndim != 1 or len(ri) == 0 or len(cj) == 0:
        raise ValueError("rows and cols must be non-empty index arrays")
    return (lambda i: A[ri[i], cj]), (lambda j: A[ri, cj[j]]), len(ri), len(cj)


def aca(
    kernel: ArrayLike | Callable[[Array, Array], ArrayLike],
    rows: ArrayLike | None = None,
    cols: ArrayLike | None = None,
    tol: float = 1e-6,
    max_rank: int | None = None,
) -> LowRankBlock:
    """Adaptive cross approximation with partial pivoting: A ~ U V^T from a
    few rows and columns of A.

    Step k takes the residual of row i_k, picks its largest entry j_k as
    pivot, takes the residual of column j_k, and adds the cross
    u v^T = (column) (row / pivot)^T; the next row is the one where u is
    largest. Each cross costs one row and one column of A. A row that is
    already reproduced is skipped and the next unused one is tried, so a
    block of exactly low rank is read completely before ACA stops.

    It stops when |u_k| |v_k| <= tol |U V^T|_F (the Frobenius norm is
    updated incrementally), so for a smooth kernel and separated points the
    relative error is about tol. This is an estimate, not a bound: the last
    cross says nothing about rows and columns that were never read, and the
    true error can be much larger.

    For separated points and the log kernel in 2D (or an analytic kernel in
    1D) the singular values decay geometrically and the rank grows like
    log(1/tol); other smooth kernels in 2D can need up to about
    log(1/tol)^2.

    Args:
        kernel: a callable kernel(X, Y) -> matrix (e.g. log_kernel or a
            Kernel of chapter 24, not in this project) with rows / cols
            point arrays, or a dense 2-D array with rows / cols index
            arrays (default: all).
        tol: stopping tolerance (target relative accuracy), > 0.
        max_rank: cap on the rank (default min(m, n)).

    Raises:
        ValueError: for tol <= 0, max_rank < 1 or malformed rows / cols.

    Cost: O(k (m + n)) kernel entries and O(k^2 (m + n)) flops for rank k if
    the tol test stops it; every skipped row adds n entries and O(k n) flops.
    """
    if not tol > 0:
        raise ValueError(f"tol must be > 0, got {tol}")
    row, col, m, n = _accessor(kernel, rows, cols)
    kmax = min(m, n) if max_rank is None else max_rank
    if kmax < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")
    kmax = min(kmax, m, n)
    U = np.zeros((m, kmax))
    V = np.zeros((n, kmax))
    used = np.zeros(m, dtype=bool)
    rank, evals, norm2 = 0, 0, 0.0
    i = 0
    while rank < kmax:
        r = row(i) - U[i, :rank] @ V[:, :rank].T
        evals += n
        used[i] = True
        j = int(np.argmax(np.abs(r)))
        if abs(r[j]) <= 1e-14 * np.sqrt(max(norm2, 0.0)):
            # this row is already reproduced: try another one
            free = np.flatnonzero(~used)
            if len(free) == 0:
                break
            i = int(free[0])
            continue
        v = r / r[j]
        u = col(j) - U[:, :rank] @ V[j, :rank]
        evals += m
        uu, vv = float(u @ u), float(v @ v)
        cross = (U[:, :rank].T @ u) @ (V[:, :rank].T @ v)
        norm2 += uu * vv + 2.0 * float(cross)
        U[:, rank], V[:, rank] = u, v
        rank += 1
        if np.sqrt(uu * vv) <= tol * np.sqrt(max(norm2, 0.0)):
            break
        score = np.abs(u)
        score[used] = -1.0
        i = int(np.argmax(score))
        if score[i] < 0:
            break
    return LowRankBlock(U[:, :rank].copy(), V[:, :rank].copy(), evals)


# --------------------------------------------------------------------------
# Hierarchical matrices
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class HMatrix:
    """A hierarchical matrix: dense near-field blocks and low-rank far-field
    blocks of the permuted matrix A[perm][:, perm].

    Attributes:
        n: matrix size.
        perm: the cluster order; block (r0, c0) refers to the permuted rows
            and columns perm[r0:], perm[c0:].
        dense: tuple of (r0, c0, D) dense blocks.
        lowrank: tuple of (r0, c0, U, V) blocks equal to U V^T.
        evaluations: kernel entries evaluated to build it.

    Follows the operator interface of chapter 6 (__call__, n, diagonal(),
    to_dense()); as_operator() wraps it for the Krylov solvers.
    """

    n: int
    perm: IntArray
    dense: tuple[tuple[int, int, Array], ...]
    lowrank: tuple[tuple[int, int, Array, Array], ...]
    evaluations: int

    @property
    def storage(self) -> int:
        """Numbers stored: entries of the dense blocks plus k (m + n) per
        low-rank block (dense storage would be n^2)."""
        return sum(D.size for _, _, D in self.dense) + sum(
            U.size + V.size for _, _, U, V in self.lowrank
        )

    @property
    def max_rank(self) -> int:
        return max((U.shape[1] for _, _, U, _ in self.lowrank), default=0)

    def blocks(self) -> IntArray:
        """One row (r0, r1, c0, c1, rank, is_dense) per block, in permuted
        indices: the block-rank picture of the matrix."""
        out = [(r0, r0 + D.shape[0], c0, c0 + D.shape[1], min(D.shape), 1)
               for r0, c0, D in self.dense]  # fmt: skip
        out += [(r0, r0 + U.shape[0], c0, c0 + V.shape[0], U.shape[1], 0)
                for r0, c0, U, V in self.lowrank]  # fmt: skip
        return np.array(out, dtype=np.int64).reshape(-1, 6)

    def __call__(self, x: ArrayLike) -> Array:
        """A x with the blocks.

        Raises:
            ValueError: if x does not have shape (n,).

        Cost: O(storage).
        """
        X = np.asarray(x, dtype=np.float64)
        if X.shape != (self.n,):
            raise ValueError(f"x must have shape ({self.n},), got {X.shape}")
        xp = X[self.perm]
        y = np.zeros(self.n)
        for r0, c0, D in self.dense:
            y[r0 : r0 + D.shape[0]] += D @ xp[c0 : c0 + D.shape[1]]
        for r0, c0, U, V in self.lowrank:
            y[r0 : r0 + U.shape[0]] += U @ (V.T @ xp[c0 : c0 + V.shape[0]])
        out = np.empty(self.n)
        out[self.perm] = y
        return out

    matvec = __call__

    def diagonal(self) -> Array:
        dp = np.zeros(self.n)
        for r0, c0, D in self.dense:
            if r0 == c0:
                dp[r0 : r0 + len(D)] = np.diag(D)
        out = np.empty(self.n)
        out[self.perm] = dp
        return out

    def to_dense(self) -> Array:
        """The n x n matrix in the original order.

        Cost: O(k n^2) operations for largest rank k, O(n^2) memory.
        """
        Ap = np.zeros((self.n, self.n))
        for r0, c0, D in self.dense:
            Ap[r0 : r0 + D.shape[0], c0 : c0 + D.shape[1]] = D
        for r0, c0, U, V in self.lowrank:
            Ap[r0 : r0 + U.shape[0], c0 : c0 + V.shape[0]] = U @ V.T
        A = np.empty_like(Ap)
        A[np.ix_(self.perm, self.perm)] = Ap
        return A

    def as_operator(self, symmetric: bool = True) -> LinearOperator:
        """Chapter 6's LinearOperator for cg / gmres; symmetric is the
        caller's promise."""
        return LinearOperator(self, self.n, symmetric, self.diagonal())


def cluster_order(points: ArrayLike) -> IntArray:
    """Order points so that index ranges are compact clusters: sorted for
    1D points, along the Hilbert curve (chapter 8) on a 2^10 grid over the
    bounding box for 2D points.

    Raises:
        ValueError: for points that are not of shape (n,), (n, 1) or (n, 2).
    """
    P = np.asarray(points, dtype=np.float64)
    if P.ndim == 2 and P.shape[1] == 1:
        P = P[:, 0]
    if P.ndim == 1:
        return np.argsort(P, kind="stable").astype(np.int64)
    if P.ndim != 2 or P.shape[1] != 2:
        raise ValueError(
            f"points must have shape (n,), (n, 1) or (n, 2), got {P.shape}"
        )
    lo, hi = P.min(axis=0), P.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    cells = np.minimum((P - lo) / span * 1024, 1023).astype(np.int64)
    d = sfc.hilbert_index(cells[:, 1], cells[:, 0], 10)
    return np.argsort(d, kind="stable").astype(np.int64)


def _build(
    entries: Callable[[slice, slice], Array],
    lowrank: Callable[[slice, slice], LowRankBlock],
    n: int,
    leaf: int,
    admissible: Callable[[slice, slice], bool],
    perm: IntArray,
) -> HMatrix:
    """The one driver behind hodlr and h_matrix: split the block (t, s)
    into 2 x 2 children until it is admissible (compress it) or a leaf
    (store it dense)."""
    dense, lr = [], []
    evals = 0
    stack = [(slice(0, n), slice(0, n))]
    while stack:
        t, s = stack.pop()
        mt, ms = t.stop - t.start, s.stop - s.start
        if admissible(t, s):
            B = lowrank(t, s)
            evals += B.evaluations
            if B.storage < mt * ms:
                lr.append((t.start, s.start, B.U, B.V))
                continue
        if min(mt, ms) <= leaf or admissible(t, s):
            dense.append((t.start, s.start, entries(t, s)))
            evals += mt * ms
            continue
        tm, sm = (t.start + t.stop) // 2, (s.start + s.stop) // 2
        for ti in (slice(t.start, tm), slice(tm, t.stop)):
            for si in (slice(s.start, sm), slice(sm, s.stop)):
                stack.append((ti, si))
    return HMatrix(n, perm, tuple(dense), tuple(lr), evals)


def _source(
    A_or_kernel: ArrayLike | Callable[[Array, Array], ArrayLike],
    points: ArrayLike | None,
) -> tuple[Callable[[slice, slice], Array], Callable, int, IntArray, Array | None]:
    """(entries(t, s), aca arguments(t, s), n, perm, permuted points)."""
    if callable(A_or_kernel):
        if points is None:
            raise ValueError("points are required with a kernel")
        P = np.array(points, dtype=np.float64)
        if P.ndim not in (1, 2) or len(P) < 2:
            raise ValueError(
                f"points must have shape (n,), (n, 1) or (n, 2), got {P.shape}"
            )
        perm = cluster_order(P)
        P = P[perm]

        def entries(t: slice, s: slice) -> Array:
            return np.asarray(A_or_kernel(P[t], P[s]), dtype=np.float64)

        return entries, (lambda t, s: (A_or_kernel, P[t], P[s])), len(P), perm, P
    A = np.array(A_or_kernel, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or len(A) < 2:
        raise ValueError(f"A must be a square 2-D array, got {A.shape}")
    if points is not None:
        perm = cluster_order(points)
        if len(perm) != len(A):
            raise ValueError("points must have one entry per row of A")
        A = A[np.ix_(perm, perm)]
    else:
        perm = np.arange(len(A), dtype=np.int64)

    def dense_entries(t: slice, s: slice) -> Array:
        return A[t, s].copy()

    def aca_args(t: slice, s: slice):
        return A, np.arange(t.start, t.stop), np.arange(s.start, s.stop)

    return dense_entries, aca_args, len(A), perm, None


def _check_leaf_tol(leaf: int, tol: float) -> None:
    if isinstance(leaf, bool) or not isinstance(leaf, int | np.integer) or leaf < 1:
        raise ValueError(f"leaf must be an integer >= 1, got {leaf!r}")
    if not tol > 0:
        raise ValueError(f"tol must be > 0, got {tol}")


def hodlr(
    A_or_kernel: ArrayLike | Callable[[Array, Array], ArrayLike],
    leaf: int = 32,
    tol: float = 1e-8,
    points: ArrayLike | None = None,
) -> HMatrix:
    """Hierarchically off-diagonal low-rank (HODLR) approximation.

    Split the index range in halves, compress both off-diagonal blocks with
    aca, recurse into the two diagonal blocks, and store the diagonal
    blocks of at most leaf rows dense. An off-diagonal block whose factors
    would not save storage is kept dense as well. With off-diagonal ranks k the
    storage is n leaf + 2 k n log2(n / leaf): O(n log n). The ranks stay
    small when the halves are separated except at one point (1D problems);
    in 2D the interface between two halves is a curve and the ranks grow
    like sqrt(n), which h_matrix avoids.

    Args:
        A_or_kernel: a dense square matrix, or a kernel(X, Y) together with
            points (shape (n,), (n, 1) or (n, 2)).
        leaf: largest dense diagonal block.
        tol: stopping tolerance of aca (target relative accuracy) for every
            low-rank block.
        points: the points (required with a kernel); they are put in
            cluster order (cluster_order), recorded in perm.

    Raises:
        ValueError: for a non-square A, a kernel without points, points of any
            other shape, leaf < 1 or tol <= 0.

    Cost: O(k n log(n / leaf)) kernel entries and storage; a matvec costs
    as much as the storage.
    """
    _check_leaf_tol(leaf, tol)
    entries, args, n, perm, _ = _source(A_or_kernel, points)

    def admissible(t: slice, s: slice) -> bool:
        return t.stop <= s.start or s.stop <= t.start

    return _build(
        entries, lambda t, s: aca(*args(t, s), tol=tol), n, leaf, admissible, perm
    )


def h_matrix(
    kernel: Callable[[Array, Array], ArrayLike],
    points: ArrayLike,
    leaf: int = 32,
    eta: float = 1.0,
    tol: float = 1e-8,
) -> HMatrix:
    """H-matrix with the standard admissibility condition.

    Clusters are index ranges of the points in cluster order (halved
    recursively). A block (t, s) is compressed with aca when
    min(diam t, diam s) <= eta dist(t, s) (bounding boxes); otherwise it
    is split into 2 x 2 until it is small enough to store dense. Admissible
    blocks see a smooth kernel, so their ranks stay bounded in any
    dimension, at the price of more blocks near the diagonal.

    Raises:
        ValueError: for points that are not of shape (n,), (n, 1) or (n, 2),
            leaf < 1, eta <= 0 or tol <= 0.

    Cost: O(k n log n) kernel entries and storage for bounded ranks k.
    """
    _check_leaf_tol(leaf, tol)
    if not eta > 0:
        raise ValueError(f"eta must be > 0, got {eta}")
    if not callable(kernel):
        raise ValueError("kernel must be callable")
    entries, args, n, perm, P = _source(kernel, points)
    Pc = P[:, None] if P.ndim == 1 else P
    boxes: dict[tuple[int, int], tuple[Array, Array]] = {}

    def box(t: slice) -> tuple[Array, Array]:
        key = (t.start, t.stop)
        if key not in boxes:
            boxes[key] = (Pc[t].min(axis=0), Pc[t].max(axis=0))
        return boxes[key]

    def admissible(t: slice, s: slice) -> bool:
        (lt, ht), (ls, hs) = box(t), box(s)
        diam = min(np.linalg.norm(ht - lt), np.linalg.norm(hs - ls))
        gap = np.maximum(0.0, np.maximum(ls - ht, lt - hs))
        return bool(diam <= eta * np.linalg.norm(gap)) and np.any(gap > 0)

    return _build(
        entries, lambda t, s: aca(*args(t, s), tol=tol), n, leaf, admissible, perm
    )
