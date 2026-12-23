"""Chapter 3.1: the Sierpinski curve on newest vertex bisection meshes.

The Hilbert curve orders the cells of a quadtree; its relative for
triangles is the Sierpinski curve, and it comes for free with the adaptive
meshes of chapter 2.5. Newest vertex bisection (fem.refine_marked) cuts a
triangle (v0, v1, v2) at the midpoint m of its refinement edge v1 - v2
into the children (m, v0, v1) and (m, v2, v0). Every mesh it produces is
the set of leaves of a binary forest, one tree per coarse triangle.

Let the curve run through every triangle from one end of its refinement
edge to the other. If it enters at v1, it passes through the child that
holds v1, leaves it at v0, and runs through the other child to v2;
entering at v2 visits the children the other way round. Depth-first
traversal of the forest with this rule visits the leaves along a
continuous curve. It is better than continuous: two consecutive triangles
always share an edge. Both touch the passing vertex v0 and lie along the
bisection edge m - v0 there. A bisection cuts only the angle at the newest
vertex. In both children that is m, while v0 is an end of the refinement
edge and stays one in every descendant that contains it, so its angle is
not cut again. So exactly one leaf on each side holds the start of that
edge at v0, and since the mesh is conforming, both leaves hold the same
piece of it.

Between coarse triangles the same must hold, which constrains the coarse
mesh: the exit of one root must be the entry of the next, at an end of
both refinement edges, along an edge they share. The fem L-shape, with
all its diagonals parallel, does not chain; l_shape_macro puts every
diagonal through the re-entrant corner, and then it does.

Cutting the curve into p pieces of equal weight (partition.sfc_partition)
partitions the mesh. After every adaptive step the forest changes and the
curve is redone in O(m), which is why adaptive codes like it.

Contents:
    coarse meshes       square_macro, l_shape_macro, root_entries
    traversal           SierpinskiCurve, sierpinski_order
    partitioning        dual_edges, sierpinski_partition

Conventions:
    - Meshes are fem.Mesh objects: v1 - v2 is the refinement edge, v0 the
      newest vertex. The fine mesh must come from the coarse one by
      fem.refine_marked only (red refinement destroys the bisection tree).
    - The coarse triangles are the roots, visited in their stored order.
    - The fine mesh is matched to the coarse one by coordinates: refined
      nodes are edge midpoints 0.5 (a + b), computed here with the same
      formula as in fem.refine_marked. It is symmetric in a and b also in
      floating point, so both give the same bits.
    - A partition is the part of every fine triangle, 0 .. p - 1.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part2.ch16_finite_elements.fem import Mesh, square_mesh
from numprog.part3.ch11_space_filling_curves import partition as pt

IntArray = NDArray[np.int64]

_MAX_DEPTH = 200  # a bisection tree deeper than this is not from refine_marked


def _check_mesh(mesh: Mesh, name: str) -> Mesh:
    if not isinstance(mesh, Mesh):
        raise ValueError(f"{name} must be a fem.Mesh, got {type(mesh).__name__}")
    return mesh


# --------------------------------------------------------------------------
# Coarse meshes
# --------------------------------------------------------------------------


def square_macro() -> Mesh:
    """The unit square as two right isosceles triangles sharing the diagonal
    (0, 0) - (1, 1) as refinement edge. The curve passes from the first
    triangle into the second at (0, 0) and returns to its start (1, 1):
    the classical closed Sierpinski curve. It is fem.square_mesh(1)."""
    return square_mesh(1)


def l_shape_macro() -> Mesh:
    """The L-shape (-1, 1)^2 without [0, 1] x [-1, 0] as six right isosceles
    triangles whose hypotenuses (refinement edges) all end at the
    re-entrant corner (0, 0). Root order NE, NE, NW, NW, SW, SW; the curve
    enters and leaves each square at the corner.

    Same domain as fem.l_shape_mesh(1), whose parallel diagonals admit no
    edge-connected root chain.
    """
    points = np.array([
        [0.0, 0.0],                              # 0: re-entrant corner
        [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],      # 1-3
        [-1.0, 1.0], [-1.0, 0.0], [-1.0, -1.0],  # 4-6
        [0.0, -1.0],                             # 7
    ])  # fmt: skip
    # (right-angle vertex, hypotenuse end, hypotenuse end), counterclockwise
    tris = np.array([
        [1, 2, 0], [3, 0, 2],  # NE square, diagonal 0 - 2
        [3, 4, 0], [5, 0, 4],  # NW square, diagonal 0 - 4
        [5, 6, 0], [7, 0, 6],  # SW square, diagonal 0 - 6
    ], dtype=np.int64)  # fmt: skip
    return Mesh(points, tris)


def root_entries(coarse: Mesh) -> IntArray:
    """Entry node of every coarse triangle such that the roots, in their
    stored order, form one edge-connected curve.

    Root k + 1 must share an edge with root k, and the curve passes from
    one to the next at a node that is an end of the shared edge and of
    both refinement edges; each root is entered and left at the two ends
    of its refinement edge. The passing nodes are chosen by a forward
    sweep over the feasible candidates (at most two per junction).

    Raises:
        ValueError: if coarse is not a Mesh, or no such chain exists in the
            stored order (e.g. fem.l_shape_mesh(1)).

    Cost: O(m).
    """
    coarse = _check_mesh(coarse, "coarse")
    T, TE = coarse.triangles, coarse.triangle_edges
    m = len(T)
    if m == 1:
        return T[:, 1].copy()
    cand: list[list[int]] = []
    for k in range(m - 1):
        shared = set(TE[k].tolist()) & set(TE[k + 1].tolist())
        if not shared:
            raise ValueError(f"coarse triangles {k} and {k + 1} share no edge")
        ends = set(coarse.edges[shared.pop()].tolist())
        c = ends & {int(T[k, 1]), int(T[k, 2])} & {int(T[k + 1, 1]), int(T[k + 1, 2])}
        cand.append(sorted(c))
    feasible: list[list[int]] = [cand[0]]
    for k in range(1, m - 1):  # root k is entered at j' and left at j != j'
        f = [j for j in cand[k] if any(jp != j for jp in feasible[-1])]
        if not f:
            raise ValueError(f"the coarse curve cannot pass through triangle {k}")
        feasible.append(f)
    if not feasible[0]:
        raise ValueError("coarse triangles 0 and 1 have no common passing node")
    junction = [0] * (m - 1)
    junction[-1] = feasible[-1][0]
    for k in range(m - 3, -1, -1):
        junction[k] = next(j for j in feasible[k] if j != junction[k + 1])
    entries = np.empty(m, dtype=np.int64)
    a, b = int(T[0, 1]), int(T[0, 2])
    entries[0] = b if junction[0] == a else a
    entries[1:] = junction
    return entries


# --------------------------------------------------------------------------
# Traversal
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SierpinskiCurve:
    """The leaves of a bisection forest in Sierpinski order.

    Attributes:
        order: fine triangle indices in curve order (a permutation).
        level: bisection depth of each visited triangle (0 = coarse).
        entry: node at which the curve enters each visited triangle.
        exit: node at which it leaves; exit[k] == entry[k + 1].
        points: the polyline through the triangle centroids, (m, 2), for
            plotting.
    """

    order: IntArray
    level: IntArray
    entry: IntArray
    exit: IntArray
    points: NDArray[np.float64]

    @property
    def rank(self) -> IntArray:
        """Position of every fine triangle along the curve (inverse of order)."""
        r = np.empty_like(self.order)
        r[self.order] = np.arange(len(self.order))
        return r


def sierpinski_order(mesh: Mesh, coarse: Mesh) -> SierpinskiCurve:
    """Traverse the newest vertex bisection forest that turns coarse into
    mesh, depth first, along the Sierpinski curve.

    A tree node (v0, v1, v2) entered at v1 visits (m, v0, v1) entered at v1
    and then (m, v2, v0) entered at v0; entered at v2 it visits (m, v2, v0)
    entered at v2 and then (m, v0, v1) entered at v0. A node is bisected
    iff the midpoint m of v1 - v2 is a node of mesh (mesh is conforming);
    otherwise it is a leaf, a triangle of mesh. Consecutive leaves share an
    edge (see the module docstring).

    The midpoint is looked up by its exact coordinates: m = 0.5 * (P[v1] +
    P[v2]) here must be bit-for-bit the point fem.refine_marked created,
    which holds because refine_marked computes it with the same formula
    0.5 * (a + b) (floating point addition is commutative, so the order of
    the two ends does not matter). A mesh whose midpoints were computed
    differently (e.g. a + 0.5 * (b - a)) or moved afterwards is reported as
    not a bisection refinement.

    Raises:
        ValueError: if mesh or coarse is not a Mesh, the roots do not chain
            (root_entries), or mesh is not a newest vertex bisection
            refinement of coarse.

    Cost: O(m) dictionary lookups for m fine triangles (tree size 2m - m0).
    """
    mesh = _check_mesh(mesh, "mesh")
    entries = root_entries(coarse)
    P = mesh.points
    node = {(float(x), float(y)): i for i, (x, y) in enumerate(P.tolist())}
    leaf = {tuple(sorted(t)): k for k, t in enumerate(mesh.triangles.tolist())}

    def find(xy: NDArray[np.float64]) -> int:
        return node.get((float(xy[0]), float(xy[1])), -1)

    roots = []
    for t, e in zip(coarse.triangles, entries, strict=True):
        ids = [find(coarse.points[v]) for v in t]
        if min(ids) < 0:
            raise ValueError("mesh does not contain the coarse nodes")
        roots.append((ids, find(coarse.points[e])))

    order, level, entry, exit_ = [], [], [], []
    for ids, e in roots:
        stack = [(ids[0], ids[1], ids[2], e, 0)]
        while stack:
            v0, v1, v2, e, d = stack.pop()
            if d > _MAX_DEPTH:
                raise ValueError("mesh is not a bisection refinement of coarse")
            m = find(0.5 * (P[v1] + P[v2]))
            if m < 0:
                k = leaf.get(tuple(sorted((v0, v1, v2))))
                if k is None:
                    raise ValueError("mesh is not a bisection refinement of coarse")
                order.append(k)
                level.append(d)
                entry.append(e)
                exit_.append(v2 if e == v1 else v1)
            elif e == v1:  # visit (m, v0, v1) first: push it last
                stack.append((m, v2, v0, v0, d + 1))
                stack.append((m, v0, v1, v1, d + 1))
            else:
                stack.append((m, v0, v1, v0, d + 1))
                stack.append((m, v2, v0, v2, d + 1))
    order_a = np.array(order, dtype=np.int64)
    if len(order_a) != mesh.n_triangles or len(np.unique(order_a)) != len(order_a):
        raise ValueError("mesh is not a bisection refinement of coarse")
    centroids = P[mesh.triangles[order_a]].mean(axis=1)
    return SierpinskiCurve(
        order=order_a,
        level=np.array(level, dtype=np.int64),
        entry=np.array(entry, dtype=np.int64),
        exit=np.array(exit_, dtype=np.int64),
        points=centroids,
    )


# --------------------------------------------------------------------------
# Partitioning
# --------------------------------------------------------------------------


def dual_edges(mesh: Mesh) -> IntArray:
    """The dual graph: pairs (s, t), s < t, of triangles that share an edge,
    shape (e_interior, 2). Its edge cut under a partition counts the mesh
    edges between parts (partition.partition_quality).

    Raises:
        ValueError: if mesh is not a Mesh.

    Cost: O(m log m), one sort.
    """
    mesh = _check_mesh(mesh, "mesh")
    TE = mesh.triangle_edges.ravel()
    tri = np.repeat(np.arange(mesh.n_triangles, dtype=np.int64), 3)
    keep = ~mesh.boundary_edge[TE]
    TE, tri = TE[keep], tri[keep]
    s = np.lexsort((tri, TE))
    pairs = tri[s].reshape(-1, 2)  # each interior edge appears exactly twice
    return np.sort(pairs, axis=1)


def sierpinski_partition(
    mesh: Mesh, coarse: Mesh, p: int, weights: ArrayLike | None = None
) -> IntArray:
    """Partition the triangles of mesh into p parts by cutting its
    Sierpinski curve into p consecutive pieces of about equal weight.

    Every part is a contiguous stretch of an edge-connected curve, so it is
    connected in the dual graph; its boundary stays short because the curve
    is local (O(sqrt(m / p)) cut edges per part on quasi-uniform meshes).

    Args:
        mesh: the fine mesh, a bisection refinement of coarse.
        coarse: the coarse mesh whose triangles are the roots.
        p: number of parts.
        weights: work per fine triangle (default 1), in mesh numbering.

    Raises:
        ValueError: as sierpinski_order, for p < 1, or for weights of the
            wrong length, negative or summing to zero.

    Cost: O(m) on top of sierpinski_order.
    """
    curve = sierpinski_order(mesh, coarse)
    m = mesh.n_triangles
    if weights is None:
        w = np.ones(m)
    else:
        w = np.array(weights, dtype=np.float64).ravel()
        if len(w) != m:
            raise ValueError(f"weights must have length {m}, got {len(w)}")
    parts = np.empty(m, dtype=np.int64)
    parts[curve.order] = pt.sfc_partition(w[curve.order], p)
    return parts
