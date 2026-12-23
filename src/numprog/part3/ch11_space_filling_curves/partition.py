"""Chapter 3.1: trees and partitioning.

A parallel simulation cuts its mesh into p pieces, one per process. Two
things matter: every piece should carry the same work (load balance), and
few mesh edges should cross between pieces, because every crossing edge is
communication (chapter 3.4's halo exchange). Finding the best cut is
NP-hard; three classical answers trade quality for cost:

- a space-filling curve (chapter 8, numprog.part1.ch08_hardware.sfc) turns the 2D mesh
  into a 1D line; cutting the line into p pieces of equal weight is a prefix
  sum, O(n), and on the Hilbert curve the pieces are compact, because cells
  close on the line are close in the plane (m consecutive cells lie within
  O(sqrt(m)) of each other);
- recursive coordinate bisection cuts along the longer axis at the median;
- recursive spectral bisection cuts at the median of the Fiedler vector
  (chapter 7), which solves a relaxation of the minimum cut (often a good
  cut, but without a guarantee), at the price of an eigenvalue problem per
  cut.

Adaptive meshes make the question dynamic: a quadtree refined around a
moving front changes every step, so the partition must be cheap enough to
redo every time. An eigenvalue problem per cut is not; a sort and a prefix
sum along the curve is the cheapest.

Contents:
    graphs              grid_edges, edges_to_adjacency, laplacian_csr,
                        smallest_tridiagonal_eigenpair (Sturm bisection),
                        sparse_fiedler_vector, cut_edges
    partitions          sfc_partition, curve_partition, strip_partition,
                        block_partition, recursive_coordinate_bisection,
                        recursive_spectral_bisection
    quality             PartitionQuality, partition_quality
    quadtrees           Quadtree, quadtree, front_criterion

Conventions:
    - A graph on n nodes is an (e, 2) array of undirected edges (i < j).
    - The cells of an N x N grid are numbered row-major, cell = row N + col.
    - A partition is an integer array: the part (process) of every node,
      0 .. p - 1.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch04_direct_solvers.linear_direct import thomas
from numprog.part1.ch06_iterative_methods.sparse import COOMatrix, CSRMatrix
from numprog.part1.ch07_eigenvalues.eigen import lanczos
from numprog.part1.ch08_hardware import sfc

IntArray = NDArray[np.int64]


def _check_p(p: int) -> int:
    if isinstance(p, bool) or int(p) != p or p < 1:
        raise ValueError(f"p must be a positive integer, got {p!r}")
    return int(p)


# --------------------------------------------------------------------------
# Graphs
# --------------------------------------------------------------------------


def grid_edges(N: int) -> IntArray:
    """Edges of the N x N grid graph (4 neighbours), cells numbered row-major.

    Raises:
        ValueError: if N < 1.
    """
    if N < 1:
        raise ValueError(f"N must be at least 1, got {N}")
    idx = np.arange(N * N).reshape(N, N)
    horizontal = np.column_stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()])
    vertical = np.column_stack([idx[:-1, :].ravel(), idx[1:, :].ravel()])
    return np.concatenate([horizontal, vertical]).astype(np.int64)


def edges_to_adjacency(edges: ArrayLike, n: int) -> NDArray[np.float64]:
    """Dense 0/1 adjacency matrix (for the spectral methods of chapter 7)."""
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    W = np.zeros((n, n))
    W[E[:, 0], E[:, 1]] = 1.0
    W[E[:, 1], E[:, 0]] = 1.0
    return W


def laplacian_csr(edges: ArrayLike, n: int) -> CSRMatrix:
    """Graph Laplacian L = D - A of an unweighted graph, in CSR form."""
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    deg = np.bincount(E.ravel(), minlength=n).astype(np.float64)
    rows = np.concatenate([E[:, 0], E[:, 1], np.arange(n)])
    cols = np.concatenate([E[:, 1], E[:, 0], np.arange(n)])
    vals = np.concatenate([-np.ones(2 * len(E)), deg])
    return COOMatrix(rows, cols, vals, (n, n)).to_csr()


def _sturm_count(alpha: NDArray, beta2: NDArray, x: float) -> int:
    """Number of eigenvalues of the symmetric tridiagonal (alpha, beta) below x:
    the negative pivots of T - x I (Sylvester's law of inertia)."""
    count, d = 0, 1.0
    for i in range(len(alpha)):
        d = alpha[i] - x - (beta2[i - 1] / d if i > 0 else 0.0)
        if d == 0.0:
            d = 1e-300
        count += d < 0
    return count


def smallest_tridiagonal_eigenpair(
    alpha: ArrayLike, beta: ArrayLike
) -> tuple[float, NDArray[np.float64]]:
    """Smallest eigenvalue and unit eigenvector of a symmetric tridiagonal matrix.

    Bisection on the Sturm count brackets the eigenvalue to rounding level
    (O(k) per step, usually about 60 steps), then three steps of inverse
    iteration with the Thomas algorithm give its eigenvector. The stopping
    test is relative, so an eigenvalue that is 0 or tiny compared with the
    matrix takes more steps, at most 200. Far cheaper than computing the
    whole spectrum when only one eigenpair is wanted.

    Cost: O(k) per bisection step, O(k) for the vector.
    """
    a = np.asarray(alpha, dtype=np.float64)
    b = np.asarray(beta, dtype=np.float64)
    k = len(a)
    if k == 1:
        return float(a[0]), np.ones(1)
    if not (a.any() or b.any()):  # the zero matrix: any vector will do
        return 0.0, np.eye(k)[0]
    r = np.abs(np.concatenate([[0.0], b])) + np.abs(np.concatenate([b, [0.0]]))
    lo, hi = float(np.min(a - r)), float(np.max(a + r))  # Gershgorin
    b2 = b * b
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _sturm_count(a, b2, mid) >= 1:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 4 * np.finfo(float).eps * max(abs(lo), abs(hi), 1e-300):
            break
    lam = 0.5 * (lo + hi)
    shift = lam - 1e-10 * max(abs(lam), float(np.max(np.abs(a))), 1e-300)
    y = np.ones(k) / np.sqrt(k)
    for _ in range(3):
        y = thomas(b, a - shift, b, y)
        y /= np.linalg.norm(y)
    return lam, y


def sparse_fiedler_vector(
    edges: ArrayLike, n: int, tol: float = 1e-5, seed: int = 0
) -> tuple[float, NDArray[np.float64]]:
    """Second smallest eigenpair of the graph Laplacian, matrix-free.

    Lanczos started orthogonal to the constant vector, steps doubled until
    the residual is below tol ||L||_F. L is a CSRMatrix, so one
    matrix-vector product costs O(edges) instead of O(n^2); the
    reorthogonalisation adds O(n j) in step j. The constant vector is shifted
    to the top of the spectrum instead of relying on orthogonality, which
    rounding destroys.

    Raises:
        ValueError: for fewer than 3 nodes.
    """
    if n < 3:
        raise ValueError("need at least 3 nodes")
    L = laplacian_csr(edges, n)
    # Rounding brings the constant vector (eigenvalue 0) back into the Krylov
    # space; shifting it above lambda_max <= 2 max degree keeps it out of the
    # way: A = L + s 1 1^T / n has the same other eigenpairs.
    s = 4.0 * float(L.diagonal().max()) + 1.0

    def op(v: NDArray[np.float64]) -> NDArray[np.float64]:
        return L(v) + s * v.mean()

    x0 = np.random.default_rng(seed).standard_normal(n)
    x0 -= x0.mean()
    norm = float(np.sqrt(np.sum(L.data**2)))
    k = min(n - 1, 25)
    while True:
        res = lanczos(op, k, x0, n=n)
        lam, y = smallest_tridiagonal_eigenpair(res.alpha, res.beta)
        v = res.Q.T @ y
        v /= np.linalg.norm(v)
        if np.linalg.norm(L(v) - lam * v) <= tol * norm or k == n - 1:
            return lam, v
        k = min(n - 1, 2 * k)


def cut_edges(parts: ArrayLike, edges: ArrayLike) -> NDArray[np.bool_]:
    """True for every edge whose two ends lie in different parts."""
    P = np.asarray(parts)
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    return P[E[:, 0]] != P[E[:, 1]]


# --------------------------------------------------------------------------
# Partitions
# --------------------------------------------------------------------------


def sfc_partition(weights: ArrayLike, p: int) -> IntArray:
    """Cut a sequence of weights (in curve order) into p consecutive pieces of
    about equal total weight.

    Node k goes to part floor(p * (W_k - w_k / 2) / W), where W_k is the
    prefix sum up to and including node k and W the total: the part in
    which the midpoint of its weight interval falls. So every part holds
    at most W / p + max w, a load imbalance of at most 1 + p max w / W.
    A part can stay empty, but only if some node weighs more than W / p
    (always the case for p > n).

    Raises:
        ValueError: for p < 1 or negative weights.

    Cost: O(n), one prefix sum.
    """
    p = _check_p(p)
    w = np.asarray(weights, dtype=np.float64).ravel()
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    mid = np.cumsum(w) - w / 2
    return np.minimum((p * mid / w.sum()).astype(np.int64), p - 1)


CURVES = ("hilbert", "morton", "row_major")


def curve_partition(level: int, p: int, curve: str = "hilbert") -> IntArray:
    """Partition the 2^level x 2^level grid into p parts along a curve
    (unit weights). Returns the part of every cell in row-major numbering.

    Raises:
        ValueError: for an unknown curve or p < 1.
    """
    if curve not in CURVES:
        raise ValueError(f"unknown curve {curve!r}, use one of {CURVES}")
    N = 2**level
    if curve == "hilbert":
        cells = sfc.hilbert_curve(level)
    elif curve == "morton":
        cells = sfc.morton_curve(level)
    else:
        cells = sfc.row_major_curve(level)
    order = cells[:, 0] * N + cells[:, 1]
    parts = np.empty(N * N, dtype=np.int64)
    parts[order] = sfc_partition(np.ones(N * N), p)
    return parts


def strip_partition(N: int, p: int) -> IntArray:
    """p horizontal strips of the N x N grid (1D decomposition)."""
    p = _check_p(p)
    rows = np.repeat(np.arange(N), N)
    return np.minimum(rows * p // N, p - 1).astype(np.int64)


def block_partition(N: int, px: int, py: int) -> IntArray:
    """px x py rectangular blocks of the N x N grid (2D decomposition),
    part = block row * px + block column."""
    px, py = _check_p(px), _check_p(py)
    r, c = np.divmod(np.arange(N * N), N)
    return (
        np.minimum(r * py // N, py - 1) * px + np.minimum(c * px // N, px - 1)
    ).astype(np.int64)


def _bisect_recursively(
    nodes: IntArray, p: int, split: Callable[[IntArray, int], NDArray[np.bool_]]
) -> list[IntArray]:
    """Split `nodes` into p groups; split(nodes, k) returns the mask of the
    first part, which should get k / p of the nodes."""
    if p == 1:
        return [nodes]
    p_left = p // 2
    mask = split(nodes, p_left * len(nodes) // p)
    return _bisect_recursively(nodes[mask], p_left, split) + _bisect_recursively(
        nodes[~mask], p - p_left, split
    )


def _labels(groups: list[IntArray], n: int) -> IntArray:
    parts = np.empty(n, dtype=np.int64)
    for k, g in enumerate(groups):
        parts[g] = k
    return parts


def recursive_coordinate_bisection(points: ArrayLike, p: int) -> IntArray:
    """Cut along the longer side of the bounding box at the median of the
    points, recursively. Cheap (sorting) and balanced, blind to the mesh edges.

    A piece that still has to become an odd number q of parts is cut at the
    fraction floor(q / 2) / q of its points instead of the median.

    Cost: O(n log n log p).
    """
    p = _check_p(p)
    X = np.asarray(points, dtype=np.float64)

    def split(nodes: IntArray, k: int) -> NDArray[np.bool_]:
        P = X[nodes]
        axis = int(np.argmax(np.ptp(P, axis=0)))
        order = np.argsort(P[:, axis], kind="stable")
        mask = np.zeros(len(nodes), dtype=bool)
        mask[order[:k]] = True
        return mask

    return _labels(_bisect_recursively(np.arange(len(X)), p, split), len(X))


def recursive_spectral_bisection(
    edges: ArrayLike, n: int, p: int, tol: float = 1e-5
) -> IntArray:
    """Cut each piece at the median of its Fiedler vector, recursively (for an
    odd number q of parts at the fraction floor(q / 2) / q).

    The Fiedler vector minimises x^T L x = sum over edges (x_i - x_j)^2 over
    unit vectors orthogonal to 1: a relaxation of "minimise the number of
    cut edges with equal halves", so its median split often crosses few
    edges, but nothing guarantees it.
    Each cut is a sparse eigenvalue problem (chapter 7's Lanczos on a CSR
    Laplacian, sparse_fiedler_vector).
    tol is sparse_fiedler_vector's residual tolerance (relative to ||L||_F): far
    tighter than needed for a median split slows Lanczos down a lot, far
    looser stops before lambda_2 has converged and gives a poor cut.

    Raises:
        ValueError: if p < 1.

    Cost: one sparse Fiedler vector per cut, O(edges k + n k^2) for k
    Lanczos steps.
    """
    p = _check_p(p)
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)

    def split(nodes: IntArray, k: int) -> NDArray[np.bool_]:
        if len(nodes) < 3:
            mask = np.zeros(len(nodes), dtype=bool)
            mask[:k] = True
            return mask
        local = np.full(n, -1, dtype=np.int64)
        local[nodes] = np.arange(len(nodes))
        sub = local[E]
        sub = sub[(sub >= 0).all(axis=1)]
        _, v = sparse_fiedler_vector(sub, len(nodes), tol=tol)
        order = np.argsort(v, kind="stable")
        mask = np.zeros(len(nodes), dtype=bool)
        mask[order[:k]] = True
        return mask

    return _labels(_bisect_recursively(np.arange(n), p, split), n)


# --------------------------------------------------------------------------
# Quality
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PartitionQuality:
    """How good a partition is for a parallel run.

    Attributes:
        imbalance: largest part weight / mean part weight (1 is perfect);
            the parallel run waits for the slowest process.
        edge_cut: number of edges between different parts (an estimate of
            the total communication: a cell with several edges into the same
            part is sent only once).
        max_boundary: largest number of cut edges at one part (the same
            estimate for the busiest process).
        surface_to_volume: max over parts of cut edges / nodes in the part.
    """

    imbalance: float
    edge_cut: int
    max_boundary: int
    surface_to_volume: float


def partition_quality(
    parts: ArrayLike,
    edges: ArrayLike,
    weights: ArrayLike | None = None,
    p: int | None = None,
) -> PartitionQuality:
    """Load balance and communication of a partition into p parts.

    By default p is the largest label + 1, which misses empty parts at the
    end; give p to count them in the imbalance.

    Raises:
        ValueError: if p is not a positive integer or a label is >= p.

    Cost: O(n + e).
    """
    P = np.asarray(parts, dtype=np.int64)
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    w = np.ones(len(P)) if weights is None else np.asarray(weights, dtype=np.float64)
    p = int(P.max()) + 1 if p is None else _check_p(p)
    if P.max() >= p:
        raise ValueError(f"part {P.max()} does not exist for p = {p}")
    load = np.bincount(P, weights=w, minlength=p)
    count = np.bincount(P, minlength=p)
    cut = cut_edges(P, E)
    boundary = np.bincount(P[E[cut, 0]], minlength=p) + np.bincount(
        P[E[cut, 1]], minlength=p
    )
    ratio = boundary / np.maximum(count, 1)
    return PartitionQuality(
        imbalance=float(load.max() / load.mean()),
        edge_cut=int(cut.sum()),
        max_boundary=int(boundary.max()),
        surface_to_volume=float(ratio.max()),
    )


# --------------------------------------------------------------------------
# Adaptive quadtrees
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Quadtree:
    """The leaves of an adaptive quadtree on [0, 1]^2, in curve order.

    Attributes:
        row, col: lower-left cell of each leaf on the finest grid
            (2^max_level cells per side).
        level: refinement level of each leaf (side 2^-level).
        max_level: depth of the finest possible leaf.
        curve: "hilbert" or "morton", the order of the leaves.
    """

    row: IntArray
    col: IntArray
    level: IntArray
    max_level: int
    curve: str

    @property
    def n_leaves(self) -> int:
        return len(self.level)

    @property
    def size(self) -> NDArray[np.float64]:
        """Side length 2^-level of each leaf."""
        return 2.0 ** -self.level.astype(np.float64)

    @property
    def centers(self) -> NDArray[np.float64]:
        """Leaf centres (x, y) in [0, 1]^2 (x = column, y = row direction)."""
        h = 2.0**-self.max_level
        return np.column_stack(
            [self.col * h + self.size / 2, self.row * h + self.size / 2]
        )

    def label_grid(self) -> IntArray:
        """The finest grid with the leaf number (curve position) of each cell."""
        n = 2**self.max_level
        grid = np.empty((n, n), dtype=np.int64)
        cells = 2 ** (self.max_level - self.level)
        for k in range(self.n_leaves):
            r, c, s = self.row[k], self.col[k], cells[k]
            grid[r : r + s, c : c + s] = k
        return grid

    def adjacency(self) -> IntArray:
        """Edges (i < j) between leaves that share a piece of boundary,
        found by comparing neighbouring cells of the label grid."""
        g = self.label_grid()
        pairs = np.concatenate([
            np.column_stack([g[:, :-1].ravel(), g[:, 1:].ravel()]),
            np.column_stack([g[:-1, :].ravel(), g[1:, :].ravel()]),
        ])  # fmt: skip
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        return np.unique(np.sort(pairs, axis=1), axis=0)


def front_criterion(t: float, radius: float = 0.3, width: float = 0.02):
    """Refine the leaves near a circle of the given radius, centred at a point
    that moves with time t: the typical "moving front" of a flame, a shock or
    a phase boundary.

    The criterion is True if the centre of a leaf is within 0.75 size + width
    of the circle. That holds for every leaf the circle crosses (its centre
    is within size / sqrt(2)); width sets a safety margin around the front.
    """
    cx, cy = 0.5 + 0.25 * np.cos(2 * np.pi * t), 0.5 + 0.25 * np.sin(2 * np.pi * t)

    def criterion(centers: NDArray[np.float64], size: NDArray[np.float64]):
        r = np.hypot(centers[:, 0] - cx, centers[:, 1] - cy)
        return np.abs(r - radius) < size * 0.75 + width

    return criterion


def quadtree(
    criterion: Callable[[NDArray[np.float64], NDArray[np.float64]], ArrayLike],
    max_level: int,
    min_level: int = 1,
    curve: str = "hilbert",
) -> Quadtree:
    """Refine the unit square level by level where criterion(centers, sizes)
    is True, then order the leaves along a space-filling curve.

    Every leaf covers an aligned block of the finest grid, and on the
    Hilbert or Morton curve such a block is one contiguous run of
    positions. Sorting the leaves by the curve position of any of their
    cells (here the lower-left one) therefore lists them in curve order,
    and cutting that list into pieces gives the partition. With the Hilbert
    curve consecutive leaves always share an edge and the parts are compact;
    with the Morton curve a part can fall apart.

    Raises:
        ValueError: for an unknown curve or levels out of order.

    Cost: O(leaves * max_level).
    """
    if curve not in ("hilbert", "morton"):
        raise ValueError("curve must be 'hilbert' or 'morton'")
    if not 0 <= min_level <= max_level <= 12:
        raise ValueError("need 0 <= min_level <= max_level <= 12")
    rows, cols, levels = [np.zeros(1, dtype=np.int64) for _ in range(3)]
    done_r, done_c, done_l = [], [], []
    for lev in range(max_level + 1):
        side = 2 ** (max_level - lev)  # cells of the finest grid per leaf side
        size = np.full(len(rows), 2.0**-lev)
        centers = np.column_stack([(cols + side / 2) * 2.0**-max_level,
                                   (rows + side / 2) * 2.0**-max_level])  # fmt: skip
        refine = np.asarray(criterion(centers, size), dtype=bool) | (lev < min_level)
        if lev == max_level:
            refine[:] = False
        done_r.append(rows[~refine])
        done_c.append(cols[~refine])
        done_l.append(np.full((~refine).sum(), lev))
        r, c = rows[refine], cols[refine]
        half = side // 2
        rows = np.concatenate([r, r, r + half, r + half])
        cols = np.concatenate([c, c + half, c, c + half])
        if len(rows) == 0:
            break
    row, col, level = (
        np.concatenate(a).astype(np.int64) for a in (done_r, done_c, done_l)
    )
    index = (sfc.hilbert_index if curve == "hilbert" else sfc.morton_index)(
        row, col, max_level
    )
    order = np.argsort(index)
    return Quadtree(row[order], col[order], level[order], max_level, curve)
