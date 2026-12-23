"""Chapter 2.5: finite elements.

Finite differences ask the PDE -div(grad u) = f to hold at grid points.
The finite element method asks for less and gets more: multiply by any test
function v that vanishes on the boundary, integrate by parts, and require

    integral grad u . grad v dx = integral f v dx      for all v    (weak form)

only for v in a finite-dimensional space V_h, with u in the same space
(Galerkin). With piecewise linear "hat" functions on a triangulation, V_h is
spanned by one hat per node, and the weak form becomes a sparse SPD system
K u = F with K_ij = integral grad phi_j . grad phi_i. On a uniform 1D grid
this is the finite difference matrix times h; on triangles it works for any
mesh, and the error theory comes for free: Cea's lemma says u_h is the best
approximation of u in the energy norm, so for smooth u the error is O(h) in
H^1; on convex domains a duality argument (Aubin-Nitsche) adds one order in
L^2, O(h^2). Corner singularities spoil that, and adaptive
refinement driven by an a posteriori error estimator wins it back.

Contents:
    1D                  mesh_1d, fem_matrices_1d, load_vector_1d,
                        solve_poisson_1d, hat_1d
    meshes              Mesh, label_longest_edge, square_mesh, l_shape_mesh,
                        refine_uniform
    elements            p1_gradients, p1_local_stiffness, p1_local_mass,
                        TRIANGLE_RULES, quadrature_points
    assembly            assemble, stiffness_matrix, mass_matrix,
                        load_vector
    solving             FEMResult, solve_poisson (Dirichlet data, CG)
    errors              evaluate, gradients, l2_error, h1_error
    adaptivity          residual_estimator, dorfler_marking,
                        refine_marked (newest vertex bisection),
                        adaptive_poisson
    exact solutions     sine_solution, l_shape_solution

Conventions:
    - A mesh is (points (n, 2), triangles (m, 3) int). The vertex order of
      each triangle names its refinement edge: v1 - v2, opposite the
      "newest vertex" v0. The constructors put the longest edge there.
    - Boundary nodes are found from the topology: the endpoints of edges
      that belong to only one triangle.
    - Nodal vectors have one entry per mesh node, boundary nodes included;
      the linear systems contain the free (interior) nodes only.
    - Functions f(X) are vectorised over points X of shape (k, 2).
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch04_direct_solvers.linear_direct import thomas
from numprog.part1.ch06_iterative_methods import iterative as it
from numprog.part1.ch06_iterative_methods.sparse import COOMatrix, CSRMatrix

Array = NDArray[np.float64]
Function = Callable[[Array], ArrayLike]


def _values(f: Function, X: Array) -> Array:
    return np.broadcast_to(np.asarray(f(X), dtype=np.float64), X.shape[:-1]).copy()


# --------------------------------------------------------------------------
# One dimension: hats on an interval
# --------------------------------------------------------------------------


def mesh_1d(n: int, grading: float = 1.0) -> Array:
    """Nodes x_i = (i / n)^grading, i = 0 .. n, of a mesh of [0, 1].

    grading = 1 is uniform; grading > 1 clusters the nodes at 0, where a
    solution like sqrt(x) needs them.

    Raises:
        ValueError: if n < 1 or grading <= 0.
    """
    if n < 1 or not grading > 0:
        raise ValueError("need n >= 1 and grading > 0")
    return (np.arange(n + 1) / n) ** grading


def hat_1d(x_nodes: ArrayLike, i: int, x: ArrayLike) -> Array:
    """The hat function of node i: 1 at x_i, 0 at all other nodes, linear between."""
    xn = np.asarray(x_nodes, dtype=np.float64)
    e = np.zeros(len(xn))
    e[i] = 1.0
    return np.interp(np.asarray(x, dtype=np.float64), xn, e)


def _check_nodes(x: ArrayLike) -> Array:
    xn = np.asarray(x, dtype=np.float64).ravel()
    if len(xn) < 2 or np.any(np.diff(xn) <= 0):
        raise ValueError("nodes must be at least two strictly increasing numbers")
    return xn


def fem_matrices_1d(x: ArrayLike) -> tuple[CSRMatrix, CSRMatrix]:
    """Stiffness and mass matrix of P1 elements on the nodes x (boundary included).

    Element [x_k, x_k+1] of length h_k contributes (1/h_k) [[1, -1], [-1, 1]]
    to K and (h_k/6) [[2, 1], [1, 2]] to M. On a uniform grid the interior
    rows of K are (1/h) (-1, 2, -1): the finite difference matrix times h.

    Raises:
        ValueError: if x is not strictly increasing.

    Cost: O(n).
    """
    xn = _check_nodes(x)
    h = np.diff(xn)
    k = np.arange(len(h))
    rows = np.concatenate([k, k, k + 1, k + 1])
    cols = np.concatenate([k, k + 1, k, k + 1])
    n = len(xn)
    K = COOMatrix(rows, cols, np.concatenate([1 / h, -1 / h, -1 / h, 1 / h]), (n, n))
    M = COOMatrix(rows, cols, np.concatenate([h / 3, h / 6, h / 6, h / 3]), (n, n))
    return K.to_csr(), M.to_csr()


def load_vector_1d(x: ArrayLike, f: Callable[[Array], ArrayLike]) -> Array:
    """F_i = integral f phi_i dx with 4-point Gauss-Legendre per element
    (exact for f of degree <= 6)."""
    xn = _check_nodes(x)
    t = np.array([-0.8611363115940526, -0.3399810435848563,
                  0.3399810435848563, 0.8611363115940526])  # fmt: skip
    w = np.array([0.3478548451374538, 0.6521451548625461,
                  0.6521451548625461, 0.3478548451374538])  # fmt: skip
    a, b = xn[:-1, None], xn[1:, None]
    s = (1 + t) / 2  # local coordinate in [0, 1]
    X = a + (b - a) * s
    fx = np.broadcast_to(np.asarray(f(X), dtype=np.float64), X.shape)
    hw = (b - a) / 2 * w
    F = np.zeros(len(xn))
    F[:-1] += np.sum(hw * fx * (1 - s), axis=1)
    F[1:] += np.sum(hw * fx * s, axis=1)
    return F


def solve_poisson_1d(
    x: ArrayLike, f: Callable[[Array], ArrayLike], g0: float = 0.0, g1: float = 0.0
) -> Array:
    """P1 Galerkin solution of -u'' = f, u(0) = g0, u(1) = g1, at the nodes.

    Remarkable fact (and a test): in 1D the nodal values are exact, for any
    mesh, if the load is integrated exactly, because the Green's function
    of a node is itself in V_h.

    Cost: O(n) with the Thomas algorithm.
    """
    xn = _check_nodes(x)
    if len(xn) < 3:
        raise ValueError("need at least one interior node")
    h = np.diff(xn)
    F = load_vector_1d(xn, f)
    u = np.zeros(len(xn))
    u[0], u[-1] = g0, g1
    rhs = F[1:-1].copy()
    rhs[0] += g0 / h[0]  # the boundary values move to the right-hand side
    rhs[-1] += g1 / h[-1]
    diag = 1 / h[:-1] + 1 / h[1:]
    off = -1 / h[1:-1]
    u[1:-1] = thomas(off, diag, off, rhs)
    return u


# --------------------------------------------------------------------------
# Triangle meshes
# --------------------------------------------------------------------------


def label_longest_edge(points: ArrayLike, tris: ArrayLike) -> NDArray[np.int64]:
    """Rotate each triangle (keeping its orientation) so that its longest
    edge is v1 - v2 (the refinement edge, opposite v0). Ties go to the
    first longest edge in vertex order. The mesh constructors of fem,
    fem_p2 and elasticity call it before building a Mesh.

    Returns:
        A new (m, 3) int array; the input is not modified.

    Raises:
        ValueError: if points is not (n, 2) or tris is not (m, 3) with
            indices in range.
    """
    points = np.asarray(points, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points must have shape (n, 2), got {points.shape}")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError(f"tris must have shape (m, 3), got {tris.shape}")
    if tris.size and (tris.min() < 0 or tris.max() >= len(points)):
        raise ValueError(f"tris must index the {len(points)} points")
    P = points[tris]  # (m, 3, 2)
    opp = np.stack([np.sum((P[:, (i + 1) % 3] - P[:, (i + 2) % 3]) ** 2, axis=1)
                    for i in range(3)], axis=1)  # fmt: skip
    tie = 1e-12 * opp.max(axis=1, keepdims=True) * np.arange(3)
    k = np.argmax(opp - tie, axis=1)  # ties: the first
    idx = (k[:, None] + np.arange(3)) % 3
    return np.take_along_axis(tris, idx, axis=1)


@dataclass(frozen=True, eq=False)
class Mesh:
    """A conforming triangulation.

    Attributes:
        points: node coordinates, shape (n, 2).
        triangles: vertex indices, shape (m, 3); v1 - v2 is the refinement edge.
        edges: unique edges as sorted node pairs, shape (e, 2) (derived).
        triangle_edges: edge index opposite each vertex, shape (m, 3) (derived).
        boundary_edge: True for edges with one neighbouring triangle (derived).
        boundary: True for boundary nodes, shape (n,) (derived).

    Raises:
        ValueError: on malformed arrays, unused nodes or degenerate triangles.
    """

    points: Array
    triangles: NDArray[np.int64]
    edges: NDArray[np.int64] = field(init=False, repr=False)
    triangle_edges: NDArray[np.int64] = field(init=False, repr=False)
    boundary_edge: NDArray[np.bool_] = field(init=False, repr=False)
    boundary: NDArray[np.bool_] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        P = np.array(self.points, dtype=np.float64)
        T = np.array(self.triangles, dtype=np.int64)
        if P.ndim != 2 or P.shape[1] != 2 or T.ndim != 2 or T.shape[1] != 3:
            raise ValueError("points must be (n, 2) and triangles (m, 3)")
        if T.min() < 0 or T.max() >= len(P):
            raise ValueError("triangle index out of range")
        if len(np.unique(T)) != len(P):
            raise ValueError("every node must belong to a triangle")
        E = np.sort(T[:, [[1, 2], [2, 0], [0, 1]]], axis=2).reshape(-1, 2)
        edges, inverse, counts = np.unique(
            E, axis=0, return_inverse=True, return_counts=True
        )
        if counts.max() > 2:
            raise ValueError("an edge belongs to more than two triangles")
        bedge = counts == 1
        boundary = np.zeros(len(P), dtype=bool)
        boundary[edges[bedge].ravel()] = True
        for name, value in (
            ("points", P),
            ("triangles", T),
            ("edges", edges),
            ("triangle_edges", inverse.reshape(-1, 3)),
            ("boundary_edge", bedge),
            ("boundary", boundary),
        ):
            object.__setattr__(self, name, value)
        if np.any(self.areas <= 1e-14 * float(np.ptp(P)) ** 2):
            raise ValueError("degenerate triangle")

    @property
    def n_nodes(self) -> int:
        return len(self.points)

    @property
    def n_triangles(self) -> int:
        return len(self.triangles)

    @property
    def free(self) -> NDArray[np.int64]:
        """Indices of the interior nodes: the unknowns of a Dirichlet problem."""
        return np.flatnonzero(~self.boundary)

    @property
    def areas(self) -> Array:
        P = self.points[self.triangles]
        d1, d2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
        return 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])

    @property
    def diameters(self) -> Array:
        """Longest edge of every triangle (h_T)."""
        P = self.points[self.triangles]
        return np.max([np.linalg.norm(P[:, i] - P[:, (i + 1) % 3], axis=1)
                       for i in range(3)], axis=0)  # fmt: skip

    @property
    def h(self) -> float:
        """Mesh width: the longest edge."""
        return float(self.diameters.max())


def square_mesh(n: int) -> Mesh:
    """The unit square cut into n x n squares, each split along its diagonal
    into two right isosceles triangles: (n + 1)^2 nodes, 2 n^2 triangles.

    Raises:
        ValueError: if n < 1.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    g = np.linspace(0.0, 1.0, n + 1)
    X, Y = np.meshgrid(g, g)  # node (i, j) at index i (n + 1) + j: x_j, y_i
    points = np.column_stack([X.ravel(), Y.ravel()])
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    v00 = (i * (n + 1) + j).ravel()
    v10, v01, v11 = v00 + 1, v00 + n + 1, v00 + n + 2
    tris = np.concatenate([np.column_stack([v00, v10, v11]),
                           np.column_stack([v00, v11, v01])])  # fmt: skip
    return Mesh(points, label_longest_edge(points, tris))


def l_shape_mesh(n: int) -> Mesh:
    """The L-shaped domain (-1, 1)^2 without the quadrant [0, 1] x [-1, 0],
    with n cells per unit length: 6 n^2 triangles.

    The re-entrant corner at the origin (inner angle 3 pi / 2) makes the
    solution singular there: its gradient blows up like r^(-1/3).

    Raises:
        ValueError: if n < 1.
    """
    sq = square_mesh(2 * n)
    pts = np.round(2 * n * sq.points - n) / n  # x = 0 and y = 0 are exact
    c = pts[sq.triangles].mean(axis=1)
    tris = sq.triangles[~((c[:, 0] > 0) & (c[:, 1] < 0))]
    used = np.unique(tris)
    new = np.full(len(pts), -1, dtype=np.int64)
    new[used] = np.arange(len(used))
    return Mesh(pts[used], new[tris])


def refine_uniform(mesh: Mesh) -> Mesh:
    """Red refinement: connect the edge midpoints, every triangle becomes four
    similar ones and h halves.

    Cost: O(m).
    """
    T, TE = mesh.triangles, mesh.triangle_edges
    n = mesh.n_nodes
    mids = 0.5 * (mesh.points[mesh.edges[:, 0]] + mesh.points[mesh.edges[:, 1]])
    points = np.concatenate([mesh.points, mids])
    m0, m1, m2 = (n + TE[:, k] for k in range(3))  # midpoints opposite v0, v1, v2
    v0, v1, v2 = T[:, 0], T[:, 1], T[:, 2]
    tris = np.concatenate([
        np.column_stack([v0, m2, m1]),
        np.column_stack([m2, v1, m0]),
        np.column_stack([m1, m0, v2]),
        np.column_stack([m0, m1, m2]),
    ])  # fmt: skip
    return Mesh(points, label_longest_edge(points, tris))


# --------------------------------------------------------------------------
# P1 elements
# --------------------------------------------------------------------------


def p1_gradients(points: ArrayLike, triangles: ArrayLike) -> tuple[Array, Array]:
    """Gradients of the three barycentric coordinates on every triangle.

    For vertices (x_i, y_i): grad lambda_i = (y_(i+1) - y_(i+2),
    x_(i+2) - x_(i+1)) / (2 A_signed). They are constant on the triangle
    and sum to zero.

    Returns:
        (G, area): G of shape (m, 3, 2), area of shape (m,).
    """
    P = np.asarray(points, dtype=np.float64)[np.asarray(triangles)]
    x, y = P[..., 0], P[..., 1]
    b = np.roll(y, -1, axis=1) - np.roll(y, -2, axis=1)  # y_(i+1) - y_(i+2)
    c = np.roll(x, -2, axis=1) - np.roll(x, -1, axis=1)  # x_(i+2) - x_(i+1)
    det = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (
        y[:, 1] - y[:, 0]
    )
    G = np.stack([b, c], axis=2) / det[:, None, None]
    return G, 0.5 * np.abs(det)


def p1_local_stiffness(vertices: ArrayLike) -> Array:
    """3 x 3 stiffness matrix of one triangle: K_ij = A grad lambda_i . grad lambda_j.

    Equivalently K_ij = -cot(theta_k) / 2 for i != j, with theta_k the angle
    opposite the edge ij: an obtuse angle gives a positive off-diagonal
    entry, and the matrix stops being an M-matrix. Rows sum to zero
    (constants have zero gradient).

    Raises:
        ValueError: for a degenerate triangle or a wrong shape.
    """
    V = np.asarray(vertices, dtype=np.float64)
    if V.shape != (3, 2):
        raise ValueError(f"vertices must have shape (3, 2), got {V.shape}")
    G, area = p1_gradients(V, np.array([[0, 1, 2]]))
    if not area[0] > 0:
        raise ValueError("degenerate triangle")
    return area[0] * G[0] @ G[0].T


def p1_local_mass(vertices: ArrayLike) -> Array:
    """3 x 3 mass matrix of one triangle: (A / 12) [[2, 1, 1], [1, 2, 1], [1, 1, 2]]."""
    V = np.asarray(vertices, dtype=np.float64)
    if V.shape != (3, 2):
        raise ValueError(f"vertices must have shape (3, 2), got {V.shape}")
    _, area = p1_gradients(V, np.array([[0, 1, 2]]))
    return area[0] / 12 * (np.ones((3, 3)) + np.eye(3))


# Quadrature on triangles: barycentric points and weights (summing to 1),
# exact for polynomials up to the given degree. Degree 4 is Dunavant's
# 6-point rule.
_A4, _B4 = 0.445948490915965, 0.091576213509771
TRIANGLE_RULES: dict[int, tuple[Array, Array]] = {
    1: (np.array([[1 / 3, 1 / 3, 1 / 3]]), np.array([1.0])),
    2: (
        np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]]),
        np.full(3, 1 / 3),
    ),
    4: (
        np.array(
            [
                [_A4, _A4, 1 - 2 * _A4],
                [_A4, 1 - 2 * _A4, _A4],
                [1 - 2 * _A4, _A4, _A4],
                [_B4, _B4, 1 - 2 * _B4],
                [_B4, 1 - 2 * _B4, _B4],
                [1 - 2 * _B4, _B4, _B4],
            ]
        ),  # fmt: skip
        np.array([0.223381589678011] * 3 + [0.109951743655322] * 3),
    ),
}


def quadrature_points(mesh: Mesh, degree: int = 4) -> tuple[Array, Array, Array]:
    """Quadrature points of every triangle: (X (m, q, 2), weights (m, q)
    including the area, barycentric coordinates (q, 3)).

    Raises:
        ValueError: for a degree without a rule (use 1, 2 or 4).
    """
    if degree not in TRIANGLE_RULES:
        raise ValueError(f"degree must be one of {sorted(TRIANGLE_RULES)}")
    bary, w = TRIANGLE_RULES[degree]
    P = mesh.points[mesh.triangles]  # (m, 3, 2)
    X = np.einsum("qk,mkd->mqd", bary, P)
    return X, mesh.areas[:, None] * w[None, :], bary


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def assemble(
    mesh: Mesh,
    local: ArrayLike,
    dofs: ArrayLike | None = None,
    n_dofs: int | None = None,
) -> CSRMatrix:
    """Global matrix from local k x k matrices (shape (m, k, k)).

    Every triangle scatters its k^2 entries into the rows and columns of its
    k degrees of freedom; COO keeps all k^2 m triplets and the conversion to
    CSR sums the duplicates. Nobody looks up existing entries, which is why
    assembly is simple and parallel (each element is independent).

    Args:
        dofs: global dof indices of every element, shape (m, k); default
            the triangle vertices (P1, k = 3). P2 elements (fem_p2) pass six
            nodes per triangle, vector P1 (elasticity) six interleaved dofs.
        n_dofs: size of the global matrix; default mesh.n_nodes.

    Raises:
        ValueError: if dofs is not 2-D (m, k), local does not have shape
            (m, k, k), or a dof index lies outside 0 .. n_dofs - 1.

    Cost: O(m k^2 log(m k^2)).
    """
    L = np.asarray(local, dtype=np.float64)
    T = mesh.triangles if dofs is None else np.asarray(dofs, dtype=np.int64)
    if T.ndim != 2:
        raise ValueError(
            f"dofs must have shape (m, k), one row per element, got {T.shape}"
        )
    m, k = T.shape
    if L.shape != (m, k, k) or m != mesh.n_triangles:
        raise ValueError(
            f"local must have shape ({mesh.n_triangles}, {k}, {k}), got {L.shape}"
        )
    n = mesh.n_nodes if n_dofs is None else int(n_dofs)
    if T.size and (T.min() < 0 or T.max() >= n):
        raise ValueError(
            f"dofs must lie in 0 .. n_dofs - 1 = {n - 1}, got {T.min()} .. {T.max()}"
        )
    rows = np.repeat(T, k, axis=1).ravel()
    cols = np.tile(T, (1, k)).ravel()
    return COOMatrix(rows, cols, L.ravel(), (n, n)).to_csr()


def stiffness_matrix(mesh: Mesh, kappa: Function | None = None) -> CSRMatrix:
    """K_ij = integral kappa grad phi_j . grad phi_i (kappa = 1 by default;
    a coefficient is evaluated at the centroid, exact for piecewise constants).

    Cost: O(m log m).
    """
    G, area = p1_gradients(mesh.points, mesh.triangles)
    w = area
    if kappa is not None:
        centroids = mesh.points[mesh.triangles].mean(axis=1)
        w = area * _values(kappa, centroids)
    return assemble(mesh, w[:, None, None] * G @ G.transpose(0, 2, 1))


def mass_matrix(mesh: Mesh) -> CSRMatrix:
    """M_ij = integral phi_j phi_i: the Gram matrix of the hats. Its entries
    sum to the area of the domain."""
    local = mesh.areas[:, None, None] / 12 * (np.ones((3, 3)) + np.eye(3))
    return assemble(mesh, local)


def load_vector(mesh: Mesh, f: Function, degree: int = 4) -> Array:
    """F_i = integral f phi_i, by a triangle quadrature rule of the given degree."""
    X, w, bary = quadrature_points(mesh, degree)
    fx = _values(f, X.reshape(-1, 2)).reshape(w.shape)  # (m, q)
    local = np.einsum("mq,qk->mk", w * fx, bary)  # (m, 3)
    return np.bincount(mesh.triangles.ravel(), weights=local.ravel(),
                       minlength=mesh.n_nodes)  # fmt: skip


# --------------------------------------------------------------------------
# Solving
# --------------------------------------------------------------------------

SOLVERS = ("cg", "pcg_jacobi", "dense")


@dataclass(frozen=True, eq=False)
class FEMResult:
    """A finite element solution.

    Attributes:
        mesh: the mesh.
        u: nodal values, boundary included, shape (n,).
        K: the system matrix on the free nodes (CSR).
        iterations: CG iterations (0 for "dense").
        converged: False if CG stopped at its iteration limit before the
            relative residual reached tol (always True for "dense").
    """

    mesh: Mesh
    u: Array
    K: CSRMatrix
    iterations: int
    converged: bool = True

    @property
    def dofs(self) -> int:
        """Number of unknowns (free nodes)."""
        return self.K.n


def solve_poisson(
    mesh: Mesh,
    f: Function,
    g: Function | None = None,
    kappa: Function | None = None,
    solver: str = "cg",
    tol: float = 1e-10,
    maxiter: int | None = None,
) -> FEMResult:
    """P1 finite elements for -div(kappa grad u) = f with u = g on the boundary.

    Assemble K and F on all nodes, set the boundary values u_b = g(x_b), move
    them to the right-hand side (F - K u_b) and solve K_ff u_f = ... for the
    free nodes. K_ff is symmetric positive definite with condition number
    O(h^-2), so CG needs O(1/h) iterations (chapter 6); "pcg_jacobi" adds the
    diagonal preconditioner, which matters on graded meshes, and "dense" uses
    Gaussian elimination for small checks. A CG run that hits its
    iteration limit (maxiter, default 10 n) returns its last iterate with
    converged = False.

    Raises:
        ValueError: for an unknown solver or a mesh without interior nodes.

    Cost: O(m log m) assembly plus the solver.
    """
    if solver not in SOLVERS:
        raise ValueError(f"unknown solver {solver!r}, use one of {SOLVERS}")
    free = mesh.free
    if len(free) == 0:
        raise ValueError("the mesh has no interior node")
    K = stiffness_matrix(mesh, kappa)
    F = load_vector(mesh, f)
    u = np.zeros(mesh.n_nodes)
    if g is not None:
        b = mesh.boundary
        u[b] = _values(g, mesh.points[b])
    rhs = (F - K(u))[free]
    Kff = K.submatrix(free)
    if solver == "dense":
        from numprog.part1.ch04_direct_solvers.linear_direct import gauss_solve

        u[free], its, ok = gauss_solve(Kff.to_dense(), rhs), 0, True
    else:
        if solver == "cg":
            res = it.cg(Kff, rhs, tol=tol, maxiter=maxiter)
        else:
            M = it.jacobi_preconditioner(Kff)
            res = it.pcg(Kff, rhs, M, tol=tol, maxiter=maxiter)
        u[free], its, ok = res.x, res.iterations, bool(res.converged)
    return FEMResult(mesh, u, Kff, its, ok)


# --------------------------------------------------------------------------
# Evaluation and errors
# --------------------------------------------------------------------------


def evaluate(mesh: Mesh, u: ArrayLike, degree: int = 4) -> tuple[Array, Array]:
    """u_h at the quadrature points: (values (m, q), points (m, q, 2))."""
    X, _, bary = quadrature_points(mesh, degree)
    U = np.asarray(u, dtype=np.float64)[mesh.triangles]  # (m, 3)
    return U @ bary.T, X


def gradients(mesh: Mesh, u: ArrayLike) -> Array:
    """grad u_h on every triangle (constant for P1), shape (m, 2)."""
    G, _ = p1_gradients(mesh.points, mesh.triangles)
    U = np.asarray(u, dtype=np.float64)[mesh.triangles]
    return np.einsum("mk,mkd->md", U, G)


def l2_error(mesh: Mesh, u: ArrayLike, exact: Function) -> float:
    """||u_h - u||_L2 with the degree-4 rule on every triangle."""
    uh, X = evaluate(mesh, u)
    _, w, _ = quadrature_points(mesh)
    ue = _values(exact, X.reshape(-1, 2)).reshape(uh.shape)
    return float(np.sqrt(np.sum(w * (uh - ue) ** 2)))


def h1_error(
    mesh: Mesh, u: ArrayLike, grad_exact: Callable[[Array], ArrayLike]
) -> float:
    """|u_h - u|_H1 = ||grad u_h - grad u||_L2 (grad_exact returns (k, 2))."""
    X, w, _ = quadrature_points(mesh)
    ge = np.asarray(grad_exact(X.reshape(-1, 2)), dtype=np.float64).reshape(*w.shape, 2)
    gh = gradients(mesh, u)[:, None, :]
    return float(np.sqrt(np.sum(w * np.sum((gh - ge) ** 2, axis=2))))


# --------------------------------------------------------------------------
# A posteriori error estimation and adaptive refinement
# --------------------------------------------------------------------------


def residual_estimator(mesh: Mesh, u: ArrayLike, f: Function) -> Array:
    """Residual error indicators eta_T, shape (m,).

    eta_T^2 = h_T^2 ||f||_T^2 + 1/2 sum over the interior edges e of T of
    h_e ||[grad u_h . n]||_e^2. For P1 the Laplacian of u_h vanishes inside
    each triangle, so the residual lives in f and in the jumps of the
    normal derivative across edges. The sum of eta_T^2 bounds the
    squared energy error from above up to a constant (reliability), and from
    below up to a constant and the data oscillation h_T ||f - f_T||_T, with
    f_T the mean of f on T (efficiency). It is computable without knowing u.

    Cost: O(m).
    """
    grad = gradients(mesh, u)
    X, w, _ = quadrature_points(mesh)
    fx = _values(f, X.reshape(-1, 2)).reshape(w.shape)
    hT = mesh.diameters
    eta2 = hT**2 * np.sum(w * fx**2, axis=1)
    # the two triangles of each interior edge
    flat = mesh.triangle_edges.ravel()
    tri_of = np.repeat(np.arange(mesh.n_triangles), 3)
    order = np.argsort(flat, kind="stable")
    e_sorted, t_sorted = flat[order], tri_of[order]
    pair = e_sorted[1:] == e_sorted[:-1]
    e_int = e_sorted[1:][pair]
    t1, t2 = t_sorted[:-1][pair], t_sorted[1:][pair]
    a, b = mesh.points[mesh.edges[e_int, 0]], mesh.points[mesh.edges[e_int, 1]]
    tangent = b - a
    he = np.linalg.norm(tangent, axis=1)
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]]) / he[:, None]
    jump = np.sum((grad[t1] - grad[t2]) * normal, axis=1)
    contrib = he * (jump**2 * he)  # h_e ||[d_n u]||_e^2 (the jump is constant)
    np.add.at(eta2, t1, 0.5 * contrib)
    np.add.at(eta2, t2, 0.5 * contrib)
    return np.sqrt(eta2)


def dorfler_marking(eta: ArrayLike, theta: float = 0.5) -> NDArray[np.int64]:
    """The fewest triangles whose indicators carry the fraction theta of
    sum eta^2 (bulk criterion): the largest indicators are taken first.
    Returns their indices in increasing order.

    Raises:
        ValueError: if theta is not in (0, 1].
    """
    if not 0 < theta <= 1:
        raise ValueError(f"theta must lie in (0, 1], got {theta}")
    e2 = np.asarray(eta, dtype=np.float64) ** 2
    order = np.argsort(e2)[::-1]
    k = int(np.searchsorted(np.cumsum(e2[order]), theta * e2.sum() * (1 - 1e-12)))
    return np.sort(order[: k + 1])


def refine_marked(mesh: Mesh, marked: ArrayLike) -> Mesh:
    """Newest vertex bisection of the marked triangles, plus the closure that
    keeps the mesh conforming.

    A triangle (v0, v1, v2) is bisected at the midpoint m of its refinement
    edge v1 - v2 into (m, v0, v1) and (m, v2, v0); the new vertex m is the
    newest vertex of both children, whose refinement edges are the old
    edges v0 - v1 and v2 - v0. Closure: an edge that is split must be split
    in both neighbours, and a triangle can only split a non-refinement edge
    after its own refinement edge, so splitting propagates until stable.
    The angles stay bounded: the descendants of each initial triangle fall
    into at most four similarity classes.

    Raises:
        ValueError: for triangle indices out of range.

    Cost: O(m) per closure sweep (Python loops; fine for ~10^4 triangles).
    """
    marked = np.asarray(marked, dtype=np.int64).ravel()
    if len(marked) and (marked.min() < 0 or marked.max() >= mesh.n_triangles):
        raise ValueError("marked triangle index out of range")
    T = mesh.triangles
    TE = mesh.triangle_edges  # edge opposite v0 = refinement edge
    split = np.zeros(len(mesh.edges), dtype=bool)
    split[TE[marked, 0]] = True
    while True:  # closure
        need = (split[TE[:, 1]] | split[TE[:, 2]]) & ~split[TE[:, 0]]
        if not need.any():
            break
        split[TE[need, 0]] = True
    points = [mesh.points]
    mid_index = np.full(len(mesh.edges), -1, dtype=np.int64)
    se = np.flatnonzero(split)
    mid_index[se] = mesh.n_nodes + np.arange(len(se))
    points.append(
        0.5 * (mesh.points[mesh.edges[se, 0]] + mesh.points[mesh.edges[se, 1]])
    )
    lookup = {(int(a), int(b)): int(mid_index[k]) for k, (a, b) in
              zip(se, mesh.edges[se], strict=True)}  # fmt: skip
    out = []
    stack = [tuple(t) for t in T.tolist()]
    while stack:
        v0, v1, v2 = stack.pop()
        m = lookup.get((v1, v2) if v1 < v2 else (v2, v1))
        if m is None:
            out.append((v0, v1, v2))
        else:
            stack.append((m, v0, v1))
            stack.append((m, v2, v0))
    return Mesh(np.concatenate(points), np.array(out, dtype=np.int64))


@dataclass(frozen=True, eq=False)
class AdaptiveStep:
    """One step of the adaptive loop: the solution, its indicators, the marks."""

    result: FEMResult
    eta: Array
    marked: NDArray[np.int64]

    @property
    def estimate(self) -> float:
        """sqrt(sum eta_T^2), the computable error bound."""
        return float(np.sqrt(np.sum(self.eta**2)))


def adaptive_poisson(
    mesh: Mesh,
    f: Function,
    g: Function | None = None,
    steps: int = 8,
    theta: float = 0.5,
    tol: float = 1e-10,
) -> list[AdaptiveStep]:
    """SOLVE -> ESTIMATE -> MARK -> REFINE, `steps` times.

    The estimator puts the error where it is (around singularities), Dorfler
    marking refines just enough there, and newest vertex bisection keeps
    the mesh conforming and shape regular. For a corner singularity the
    energy error falls like N^(-1/2) in the number of unknowns, as for a
    smooth solution, while uniform refinement only reaches N^(-1/3) on the
    L-shape.

    Cost: steps solves, each O(N) per CG iteration.
    """
    out = []
    for k in range(steps):
        res = solve_poisson(mesh, f, g, tol=tol)
        eta = residual_estimator(mesh, res.u, f)
        marked = dorfler_marking(eta, theta)
        out.append(AdaptiveStep(res, eta, marked))
        if k < steps - 1:
            mesh = refine_marked(mesh, marked)
    return out


# --------------------------------------------------------------------------
# Exact solutions for tests and plots
# --------------------------------------------------------------------------


def sine_solution() -> tuple[Function, Function, Callable[[Array], Array]]:
    """u = sin(pi x) sin(pi y) on the unit square: (u, f = 2 pi^2 u, grad u)."""

    def u(X):
        return np.sin(np.pi * X[..., 0]) * np.sin(np.pi * X[..., 1])

    def f(X):
        return 2 * np.pi**2 * u(X)

    def grad(X):
        x, y = X[..., 0], X[..., 1]
        gx = np.cos(np.pi * x) * np.sin(np.pi * y)
        gy = np.sin(np.pi * x) * np.cos(np.pi * y)
        return np.pi * np.stack([gx, gy], axis=-1)

    return u, f, grad


def l_shape_solution() -> tuple[Function, Callable[[Array], Array]]:
    """u = r^(2/3) sin(2 theta / 3) on the L-shape: harmonic (f = 0), zero on
    the two edges at the re-entrant corner, singular gradient at the origin.

    Returns:
        (u, grad u), with theta = atan2(y, x) taken in [0, 2 pi).
    """

    def polar(X):
        r = np.hypot(X[..., 0], X[..., 1])
        th = np.mod(np.arctan2(X[..., 1], X[..., 0]), 2 * np.pi)
        return r, th

    def u(X):
        r, th = polar(X)
        return r ** (2 / 3) * np.sin(2 * th / 3)

    def grad(X):
        r, th = polar(X)
        with np.errstate(divide="ignore", invalid="ignore"):
            ur = (2 / 3) * r ** (-1 / 3) * np.sin(2 * th / 3)
            ut = (2 / 3) * r ** (-1 / 3) * np.cos(2 * th / 3)
        gx = ur * np.cos(th) - ut * np.sin(th)
        gy = ur * np.sin(th) + ut * np.cos(th)
        return np.stack([gx, gy], axis=-1)

    return u, grad
