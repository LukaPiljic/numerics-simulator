"""Chapter 2.5: quadratic (P2) elements and the isoparametric map.

Hats are piecewise linear, so their best approximation of a smooth u is
O(h) in H^1 and O(h^2) in L^2, no matter how cleverly we solve. One degree
more buys one order more: P2 elements use the quadratic polynomials on each
triangle, fixed by six nodes, the three vertices and the three edge
midpoints. In barycentric coordinates lambda_i the shape functions are

    vertex i:            lambda_i (2 lambda_i - 1)
    midpoint of edge jk: 4 lambda_j lambda_k

and for smooth u Cea's lemma gives O(h^2) in H^1, a duality argument O(h^3)
in L^2 (on convex domains). A second reward comes at curved boundaries.
A straight-sided mesh of a disk misses a sliver of area O(h^3) per boundary
edge, O(h^2) in total, which caps every method at second order. Moving the
boundary midpoints onto the curve and mapping the reference triangle with the
same quadratic shape functions,

    x(xi) = sum_a N_a(xi) x_a        (isoparametric map),

bends the edges into parabolas through three points of the curve. The area
under such a parabola is Simpson's rule applied to the arc over its chord,
with an error of O(h^5) per edge, and the domain is captured to O(h^4). Every
integral is then done on the reference triangle with the Jacobian J = dx/dxi
of the map: dx = |det J| dxi, grad_x = J^-T grad_xi.

Contents:
    reference element   p2_shape, p2_shape_gradients
    isoparametric map   isoparametric_jacobian, isoparametric_points
    meshes              P2Mesh, p2_mesh, quarter_disk_mesh,
                        project_to_unit_circle
    elements            p2_local_stiffness, p2_local_mass
    assembly            p2_stiffness_matrix, p2_mass_matrix, p2_load_vector,
                        p2_area
    solving             P2Result, solve_poisson_p2
    errors              p2_evaluate, p2_l2_error, p2_h1_error

Conventions:
    - A P2 element lists six nodes (v0, v1, v2, e0, e1, e2); e_k is the
      midpoint of the edge opposite v_k, between v_(k+1) and v_(k+2).
    - P2 node numbering: the mesh vertices first (same indices as in the
      P1 mesh), then one node per edge, in the order of mesh.edges.
    - The reference triangle has vertices (0, 0), (1, 0), (0, 1); points on
      it are given as barycentric coordinates (q, 3), so the quadrature
      rules fem.TRIANGLE_RULES apply directly.
    - Meshes, quadrature rules and the scatter step come from fem; functions
      f(X) are vectorised over points X of shape (k, 2).
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch06_iterative_methods import iterative as it
from numprog.part1.ch06_iterative_methods.sparse import CSRMatrix
from numprog.part2.ch16_finite_elements import fem

Array = NDArray[np.float64]
Function = Callable[[Array], ArrayLike]

# d lambda / d xi on the reference triangle: lambda_0 = 1 - xi_1 - xi_2
_DLAMBDA = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
_NEXT = np.array([1, 2, 0])
_PREV = np.array([2, 0, 1])


def _bary(bary: ArrayLike) -> Array:
    L = np.atleast_2d(np.asarray(bary, dtype=np.float64))
    if L.ndim != 2 or L.shape[1] != 3:
        raise ValueError(f"bary must have shape (q, 3), got {L.shape}")
    if not np.allclose(L.sum(axis=1), 1.0, atol=1e-12):
        raise ValueError("barycentric coordinates must sum to 1")
    return L


def _rule(degree: int) -> tuple[Array, Array]:
    if degree not in fem.TRIANGLE_RULES:
        raise ValueError(f"degree must be one of {sorted(fem.TRIANGLE_RULES)}")
    return fem.TRIANGLE_RULES[degree]


# --------------------------------------------------------------------------
# Reference element
# --------------------------------------------------------------------------


def p2_shape(bary: ArrayLike) -> Array:
    """The six P2 shape functions at barycentric points, shape (q, 6).

    N_i = lambda_i (2 lambda_i - 1) at the vertices, N_(3+k) = 4 lambda_(k+1)
    lambda_(k+2) at the edge midpoints. Each is 1 at its own node and 0 at the
    other five; they sum to 1 everywhere.

    Raises:
        ValueError: if bary is not (q, 3) or does not sum to 1.
    """
    L = _bary(bary)
    vert = L * (2 * L - 1)
    edge = 4 * L[:, _NEXT] * L[:, _PREV]
    return np.concatenate([vert, edge], axis=1)


def p2_shape_gradients(bary: ArrayLike) -> Array:
    """Gradients of the six shape functions with respect to the reference
    coordinates (xi_1, xi_2), shape (q, 6, 2).

    Raises:
        ValueError: if bary is not (q, 3) or does not sum to 1.
    """
    L = _bary(bary)
    q = len(L)
    dN = np.zeros((q, 6, 3))  # d N_a / d lambda_j
    for i in range(3):
        dN[:, i, i] = 4 * L[:, i] - 1
        j, k = _NEXT[i], _PREV[i]
        dN[:, 3 + i, j] = 4 * L[:, k]
        dN[:, 3 + i, k] = 4 * L[:, j]
    return dN @ _DLAMBDA


# --------------------------------------------------------------------------
# Isoparametric map
# --------------------------------------------------------------------------


def _nodes(nodes: ArrayLike) -> Array:
    X = np.asarray(nodes, dtype=np.float64)
    if X.ndim == 2:
        X = X[None]
    if X.ndim != 3 or X.shape[1:] != (6, 2):
        raise ValueError(f"nodes must have shape (6, 2) or (m, 6, 2), got {X.shape}")
    return X


def isoparametric_jacobian(nodes: ArrayLike, bary: ArrayLike) -> Array:
    """Jacobian J = dx/dxi of the quadratic map x(xi) = sum_a N_a(xi) x_a.

    For a straight-sided triangle (midpoints exactly halfway) J is the
    constant matrix [v1 - v0, v2 - v0] of the affine map; moving a midpoint
    off the edge bends that edge into a parabola and makes J vary, with
    det J a polynomial of degree 2. det J > 0 everywhere means the map is
    invertible (the element is not folded).

    Args:
        nodes: the six nodes (v0, v1, v2, e0, e1, e2), shape (6, 2) or
            (m, 6, 2).
        bary: reference points as barycentric coordinates, shape (q, 3).

    Returns:
        J of shape (m, q, 2, 2) with J[..., a, b] = d x_a / d xi_b.

    Raises:
        ValueError: on wrong shapes.

    Cost: O(m q).
    """
    X = _nodes(nodes)
    dN = p2_shape_gradients(bary)  # (q, 6, 2)
    return np.einsum("mka,qkb->mqab", X, dN)


def isoparametric_points(nodes: ArrayLike, bary: ArrayLike) -> Array:
    """Images x(xi) of reference points under the map, shape (m, q, 2).

    Raises:
        ValueError: on wrong shapes.
    """
    return np.einsum("qk,mka->mqa", p2_shape(bary), _nodes(nodes))


def _geometry(nodes: Array, degree: int) -> tuple[Array, Array, Array]:
    """Quadrature points (m, q, 2), weights * |det J| (m, q) and physical
    shape gradients (m, q, 6, 2) of every element."""
    bary, w = _rule(degree)
    J = isoparametric_jacobian(nodes, bary)
    det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    if np.any(det <= 0):
        raise ValueError("isoparametric map is not invertible (det J <= 0)")
    Jinv = np.linalg.inv(J)
    G = np.einsum("qkb,mqba->mqka", p2_shape_gradients(bary), Jinv)
    # reference triangle has area 1/2; the rule's weights sum to 1
    return isoparametric_points(nodes, bary), 0.5 * w[None, :] * det, G


# --------------------------------------------------------------------------
# P2 meshes
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class P2Mesh:
    """A triangle mesh with P2 nodes.

    Attributes:
        mesh: the underlying P1 mesh (fem.Mesh).
        points: P2 node coordinates, vertices first, then one node per edge
            (on the edge, or moved onto a curved boundary), shape (n, 2).
        elements: the six nodes of every triangle, shape (m, 6).
        boundary: True for nodes on the boundary, shape (n,) (derived).
    """

    mesh: fem.Mesh
    points: Array
    elements: NDArray[np.int64]
    boundary: NDArray[np.bool_] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        bnd = np.concatenate([self.mesh.boundary, self.mesh.boundary_edge])
        object.__setattr__(self, "boundary", bnd)

    @property
    def n_dofs(self) -> int:
        return len(self.points)

    @property
    def free(self) -> NDArray[np.int64]:
        """Indices of the interior P2 nodes."""
        return np.flatnonzero(~self.boundary)

    @property
    def element_nodes(self) -> Array:
        """Coordinates of the six nodes of every element, shape (m, 6, 2)."""
        return self.points[self.elements]

    @property
    def h(self) -> float:
        return self.mesh.h


def p2_mesh(
    mesh: fem.Mesh, boundary_map: Callable[[Array], ArrayLike] | None = None
) -> P2Mesh:
    """Add the edge midpoints of a mesh as P2 nodes.

    Args:
        mesh: a P1 mesh.
        boundary_map: optional projection applied to the midpoints of the
            boundary edges (shape (k, 2) -> (k, 2)) to put them on a curved
            boundary; it must leave midpoints of straight boundary pieces
            where they are. With it, the elements touching the boundary
            become isoparametric (curved) elements.

    Raises:
        ValueError: if boundary_map returns the wrong shape.

    Cost: O(m).
    """
    P, E = mesh.points, mesh.edges
    mids = 0.5 * (P[E[:, 0]] + P[E[:, 1]])
    if boundary_map is not None:
        b = mesh.boundary_edge
        moved = np.asarray(boundary_map(mids[b].copy()), dtype=np.float64)
        if moved.shape != mids[b].shape:
            raise ValueError(f"boundary_map must return shape {mids[b].shape}")
        mids[b] = moved
    elements = np.concatenate(
        [mesh.triangles, mesh.n_nodes + mesh.triangle_edges], axis=1
    )
    return P2Mesh(mesh, np.concatenate([P, mids]), elements)


def project_to_unit_circle(X: ArrayLike) -> Array:
    """Push points with x > 0 and y > 0 radially onto the unit circle; points
    on the axes stay. The boundary_map of the quarter disk."""
    Y = np.array(X, dtype=np.float64)
    arc = (Y[:, 0] > 1e-14) & (Y[:, 1] > 1e-14)
    Y[arc] /= np.linalg.norm(Y[arc], axis=1, keepdims=True)
    return Y


def quarter_disk_mesh(n: int) -> fem.Mesh:
    """A mesh of the quarter disk {x, y >= 0, x^2 + y^2 <= 1}.

    The unit square mesh fem.square_mesh(n) is mapped by p -> p max(x, y) / |p|,
    which sends the square's level sets max(x, y) = r to circles of radius r:
    the sides x = 1 and y = 1 land exactly on the arc, and the kink of the
    map on the diagonal follows mesh edges. The boundary vertices are on the
    circle; the edges between them are chords.

    Raises:
        ValueError: if n < 1.
    """
    sq = fem.square_mesh(n)
    P = sq.points.copy()
    r = np.linalg.norm(P, axis=1)
    s = np.max(P, axis=1)
    nz = r > 0
    P[nz] *= (s[nz] / r[nz])[:, None]
    return fem.Mesh(P, fem.label_longest_edge(P, sq.triangles))


# --------------------------------------------------------------------------
# Element matrices
# --------------------------------------------------------------------------


def _element_nodes(nodes: ArrayLike) -> Array:
    """(3, 2) vertices -> (6, 2) straight-sided P2 nodes; (6, 2) unchanged."""
    V = np.asarray(nodes, dtype=np.float64)
    if V.shape == (3, 2):
        V = np.concatenate([V, 0.5 * (V[_NEXT] + V[_PREV])])
    if V.shape != (6, 2):
        raise ValueError(f"nodes must have shape (3, 2) or (6, 2), got {V.shape}")
    return V


def p2_local_stiffness(nodes: ArrayLike, degree: int = 4) -> Array:
    """6 x 6 P2 stiffness matrix K_ab = integral grad N_a . grad N_b of one element.

    Args:
        nodes: three vertices (3, 2) for a straight-sided triangle, or the
            six nodes (6, 2) of a curved (isoparametric) one.
        degree: quadrature degree. For straight sides the integrand is a
            quadratic and degree 2 is exact; curved elements have a
            rational integrand and degree 4 is an approximation.

    On the reference triangle (0, 0), (1, 0), (0, 1) it is 1/6 times

        [[ 6,  1,  1,   0, -4, -4],
         [ 1,  3,  0,   0,  0, -4],
         [ 1,  0,  3,   0, -4,  0],
         [ 0,  0,  0,  16, -8, -8],
         [-4,  0, -4,  -8, 16,  0],
         [-4, -4,  0,  -8,  0, 16]]

    A vertex does not couple to the midpoint of its opposite edge, and the
    right angle at v0 decouples v1 from v2 as in P1. Rows sum to zero
    (constants have zero gradient).

    Raises:
        ValueError: on wrong shapes, unknown degree or a folded element.

    Cost: O(36 q).
    """
    _, w, G = _geometry(_element_nodes(nodes)[None], degree)
    return np.einsum("mq,mqka,mqla->mkl", w, G, G)[0]


def p2_local_mass(nodes: ArrayLike, degree: int = 4) -> Array:
    """6 x 6 P2 mass matrix M_ab = integral N_a N_b of one element.

    For a straight triangle of area A it is A / 180 times

        [[ 6, -1, -1, -4,  0,  0],
         [-1,  6, -1,  0, -4,  0],
         [-1, -1,  6,  0,  0, -4],
         [-4,  0,  0, 32, 16, 16],
         [ 0, -4,  0, 16, 32, 16],
         [ 0,  0, -4, 16, 16, 32]]

    and degree 4 integrates it exactly. The vertex functions integrate to 0
    and the midpoint functions to A / 3, so the entries sum to A.

    Raises:
        ValueError: on wrong shapes, unknown degree or a folded element.

    Cost: O(36 q).
    """
    bary, _ = _rule(degree)
    _, w, _ = _geometry(_element_nodes(nodes)[None], degree)
    N = p2_shape(bary)
    return np.einsum("q,qk,ql->kl", w[0], N, N)


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def _check_p2(p2: P2Mesh) -> P2Mesh:
    if not isinstance(p2, P2Mesh):
        raise ValueError("p2 must be a P2Mesh (use p2_mesh(mesh))")
    return p2


def p2_stiffness_matrix(p2: P2Mesh, degree: int = 4) -> CSRMatrix:
    """Global P2 stiffness matrix (all nodes), via fem.assemble with six
    dofs per element.

    Raises:
        ValueError: for a folded element or an unknown degree.

    Cost: O(36 m q) for the local matrices plus O(36 m log m) assembly.
    """
    _check_p2(p2)
    _, w, G = _geometry(p2.element_nodes, degree)
    local = np.einsum("mq,mqka,mqla->mkl", w, G, G)
    return fem.assemble(p2.mesh, local, dofs=p2.elements, n_dofs=p2.n_dofs)


def p2_mass_matrix(p2: P2Mesh, degree: int = 4) -> CSRMatrix:
    """Global P2 mass matrix; its entries sum to the area of the (mapped) domain.

    Raises:
        ValueError: for a folded element or an unknown degree.

    Cost: O(36 m q) plus O(36 m log m) assembly.
    """
    _check_p2(p2)
    bary, _ = _rule(degree)
    _, w, _ = _geometry(p2.element_nodes, degree)
    N = p2_shape(bary)
    local = np.einsum("mq,qk,ql->mkl", w, N, N)
    return fem.assemble(p2.mesh, local, dofs=p2.elements, n_dofs=p2.n_dofs)


def p2_load_vector(p2: P2Mesh, f: Function, degree: int = 4) -> Array:
    """F_a = integral f N_a over the mapped elements.

    Raises:
        ValueError: for a folded element or an unknown degree.

    Cost: O(6 m q) plus m q evaluations of f.
    """
    _check_p2(p2)
    bary, _ = _rule(degree)
    X, w, _ = _geometry(p2.element_nodes, degree)
    fx = fem._values(f, X.reshape(-1, 2)).reshape(w.shape)
    local = np.einsum("mq,qk->mk", w * fx, p2_shape(bary))
    return np.bincount(p2.elements.ravel(), weights=local.ravel(), minlength=p2.n_dofs)


def p2_area(p2: P2Mesh, degree: int = 4) -> float:
    """Area of the domain as the elements see it: the sum of integral |det J|.

    With straight sides this is the polygon's area; with boundary midpoints
    on a curve it is the area enclosed by the parabolic edges.

    Raises:
        ValueError: for a folded element or an unknown degree.

    Cost: O(m q).
    """
    _, w, _ = _geometry(_check_p2(p2).element_nodes, degree)
    return float(w.sum())


# --------------------------------------------------------------------------
# Solving
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class P2Result:
    """A P2 finite element solution.

    Attributes:
        p2: the P2 mesh.
        u: nodal values at all P2 nodes, boundary included, shape (n,).
        K: the system matrix on the free nodes (CSR).
        iterations: CG iterations (0 for "dense").
        converged: False if CG stopped at its iteration limit before the
            relative residual reached tol (always True for "dense").
    """

    p2: P2Mesh
    u: Array
    K: CSRMatrix
    iterations: int
    converged: bool = True

    @property
    def dofs(self) -> int:
        """Number of unknowns (free P2 nodes)."""
        return self.K.n


def solve_poisson_p2(
    mesh: fem.Mesh | P2Mesh,
    f: Function,
    g: Function | None = None,
    solver: str = "cg",
    tol: float = 1e-10,
    maxiter: int | None = None,
) -> P2Result:
    """P2 finite elements for -div(grad u) = f with u = g on the boundary.

    Same steps as fem.solve_poisson, with six nodes per triangle: assemble,
    interpolate g at the boundary nodes (vertices and edge midpoints), move
    them to the right-hand side and solve for the free nodes. The matrix
    has about four times as many unknowns as P1 on the same mesh and about
    11.5 stored entries per row instead of 7 (19 in a vertex row, 9 in an
    edge row), still SPD with condition number O(h^-2). Passing a P2Mesh
    built with a boundary_map solves on curved (isoparametric) elements. A CG
    run that hits its iteration limit (maxiter, default 10 n) returns its last
    iterate with converged = False.

    Raises:
        ValueError: for an unknown solver or a mesh without interior nodes.

    Cost: O(m log m) assembly plus the solver.
    """
    if solver not in fem.SOLVERS:
        raise ValueError(f"unknown solver {solver!r}, use one of {fem.SOLVERS}")
    p2 = mesh if isinstance(mesh, P2Mesh) else p2_mesh(mesh)
    free = p2.free
    if len(free) == 0:
        raise ValueError("the mesh has no interior node")
    K = p2_stiffness_matrix(p2)
    F = p2_load_vector(p2, f)
    u = np.zeros(p2.n_dofs)
    if g is not None:
        b = p2.boundary
        u[b] = fem._values(g, p2.points[b])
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
    return P2Result(p2, u, Kff, its, ok)


# --------------------------------------------------------------------------
# Evaluation and errors
# --------------------------------------------------------------------------


def p2_evaluate(p2: P2Mesh, u: ArrayLike, degree: int = 4) -> tuple[Array, Array]:
    """u_h at the quadrature points of every element: (values (m, q),
    points (m, q, 2)).

    Raises:
        ValueError: if u does not have one value per P2 node.
    """
    _check_p2(p2)
    U = np.asarray(u, dtype=np.float64)
    if U.shape != (p2.n_dofs,):
        raise ValueError(f"u must have shape ({p2.n_dofs},), got {U.shape}")
    bary, _ = _rule(degree)
    X = isoparametric_points(p2.element_nodes, bary)
    return U[p2.elements] @ p2_shape(bary).T, X


def p2_l2_error(p2: P2Mesh, u: ArrayLike, exact: Function, degree: int = 4) -> float:
    """||u_h - u||_L2 over the mapped elements.

    Raises:
        ValueError: if u does not have one value per P2 node.

    Cost: O(6 m q) plus m q evaluations of exact.
    """
    uh, X = p2_evaluate(p2, u, degree)
    _, w, _ = _geometry(p2.element_nodes, degree)
    ue = fem._values(exact, X.reshape(-1, 2)).reshape(uh.shape)
    return float(np.sqrt(np.sum(w * (uh - ue) ** 2)))


def p2_h1_error(
    p2: P2Mesh, u: ArrayLike, grad_exact: Callable[[Array], ArrayLike], degree: int = 4
) -> float:
    """|u_h - u|_H1 = ||grad u_h - grad u||_L2 (grad_exact returns (k, 2)).

    Raises:
        ValueError: if u does not have one value per P2 node.

    Cost: O(12 m q) plus m q evaluations of grad_exact.
    """
    _check_p2(p2)
    U = np.asarray(u, dtype=np.float64)
    if U.shape != (p2.n_dofs,):
        raise ValueError(f"u must have shape ({p2.n_dofs},), got {U.shape}")
    X, w, G = _geometry(p2.element_nodes, degree)
    gh = np.einsum("mk,mqka->mqa", U[p2.elements], G)
    ge = np.asarray(grad_exact(X.reshape(-1, 2)), dtype=np.float64).reshape(gh.shape)
    return float(np.sqrt(np.sum(w * np.sum((gh - ge) ** 2, axis=2))))
