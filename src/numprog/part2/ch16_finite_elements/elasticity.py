"""Chapter 2.5: linear elasticity with vector-valued P1 elements.

A loaded solid moves every point by a displacement u = (u_x, u_y). Its
strain is the symmetric gradient eps(u) = (grad u + grad u^T) / 2, Hooke's
law turns strain into stress, sigma = 2 mu eps + lambda tr(eps) I, and
equilibrium -div sigma = f has the weak form

    integral sigma(u) : eps(v) dx = integral f . v dx     for all v.

It is the Poisson problem with two unknowns per node and a 3 x 3 material
matrix D between the strains: in Voigt notation (eps_xx, eps_yy, gamma_xy),
the element stiffness is A B^T D B, where B (3 x 6) holds the constant
gradients of the three hats. Plane strain (a long body, eps_zz = 0) gives

    D = E / ((1 + nu)(1 - 2 nu)) [[1 - nu, nu, 0], [nu, 1 - nu, 0],
                                  [0, 0, (1 - 2 nu) / 2]].

Two facts frame the chapter. Rigid motions (two translations, one
rotation) have zero strain, so before any support is applied the
stiffness matrix has exactly three zero eigenvalues: clamping removes
them. And P1 triangles lock: they cannot bend without stretching, and as
nu -> 1/2 they cannot deform without changing volume either, so the
computed beam is far too stiff unless the mesh is very fine. Euler-
Bernoulli (plus Timoshenko's shear term) beam theory is the reference.

Contents:
    material        plane_strain_matrix, lame_parameters
    meshes          rectangle_mesh
    assembly        strain_displacement, elasticity_stiffness,
                    elasticity_load, rigid_body_modes
    solving         ElasticityResult, elasticity_2d
    cantilever      cantilever, beam_tip_deflection

Conventions:
    - Dofs are interleaved: node i carries u_x at 2 i and u_y at 2 i + 1.
    - Displacements are returned as (n, 2) arrays.
    - Lengths, loads and moduli are in consistent units (per unit thickness).
    - Meshes, the scatter step and the load quadrature come from fem.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch06_iterative_methods import iterative as it
from numprog.part1.ch06_iterative_methods.sparse import CSRMatrix
from numprog.part2.ch16_finite_elements import fem

Array = NDArray[np.float64]
VectorFunction = Callable[[Array], ArrayLike]


def _check_material(E: float, nu: float) -> tuple[float, float]:
    if not E > 0:
        raise ValueError(f"E must be positive, got {E}")
    if not -1 < nu < 0.5:
        raise ValueError(f"nu must lie in (-1, 1/2), got {nu}")
    return float(E), float(nu)


# --------------------------------------------------------------------------
# Material
# --------------------------------------------------------------------------


def lame_parameters(E: float, nu: float) -> tuple[float, float]:
    """(lambda, mu) from Young's modulus and Poisson's ratio:
    mu = E / (2 (1 + nu)), lambda = E nu / ((1 + nu)(1 - 2 nu)).
    lambda blows up as nu -> 1/2 (incompressibility).

    Raises:
        ValueError: if E <= 0 or nu is not in (-1, 1/2).
    """
    E, nu = _check_material(E, nu)
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


def plane_strain_matrix(E: float, nu: float) -> Array:
    """The 3 x 3 plane-strain material matrix D (Voigt order xx, yy, xy with
    engineering shear gamma_xy = 2 eps_xy): D = lambda 1 1^T + mu diag(2, 2, 1).

    Raises:
        ValueError: if E <= 0 or nu is not in (-1, 1/2).
    """
    lam, mu = lame_parameters(E, nu)
    D = np.zeros((3, 3))
    D[:2, :2] = lam
    D += mu * np.diag([2.0, 2.0, 1.0])
    return D


# --------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------


def rectangle_mesh(
    nx: int, ny: int, length: float = 1.0, height: float = 1.0
) -> fem.Mesh:
    """[0, length] x [0, height] cut into nx x ny rectangles, each split along
    its diagonal: (nx + 1)(ny + 1) nodes, 2 nx ny triangles. The vertex
    order makes the longest edge the refinement edge v1 - v2, so
    fem.refine_marked applies.

    Raises:
        ValueError: if nx, ny < 1 or a side length is not positive.
    """
    if nx < 1 or ny < 1:
        raise ValueError(f"nx and ny must be at least 1, got {nx}, {ny}")
    if not (length > 0 and height > 0):
        raise ValueError("length and height must be positive")
    X, Y = np.meshgrid(np.linspace(0, length, nx + 1), np.linspace(0, height, ny + 1))
    points = np.column_stack([X.ravel(), Y.ravel()])  # node (i, j) at i (nx + 1) + j
    i, j = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    v00 = (i * (nx + 1) + j).ravel()
    v10, v01, v11 = v00 + 1, v00 + nx + 1, v00 + nx + 2
    tris = np.concatenate([np.column_stack([v00, v10, v11]),
                           np.column_stack([v00, v11, v01])])  # fmt: skip
    return fem.Mesh(points, fem.label_longest_edge(points, tris))


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def _dofs(mesh: fem.Mesh) -> NDArray[np.int64]:
    """Interleaved dofs of every triangle, shape (m, 6): (2 v0, 2 v0 + 1, ...)."""
    T = mesh.triangles
    return np.stack([2 * T, 2 * T + 1], axis=2).reshape(-1, 6)


def strain_displacement(mesh: fem.Mesh) -> tuple[Array, Array]:
    """The constant B matrices (m, 3, 6) mapping the six element dofs to
    (eps_xx, eps_yy, gamma_xy), and the triangle areas (m,).

    Cost: O(m).
    """
    G, area = fem.p1_gradients(mesh.points, mesh.triangles)  # (m, 3, 2)
    B = np.zeros((mesh.n_triangles, 3, 6))
    B[:, 0, 0::2] = G[:, :, 0]
    B[:, 1, 1::2] = G[:, :, 1]
    B[:, 2, 0::2] = G[:, :, 1]
    B[:, 2, 1::2] = G[:, :, 0]
    return B, area


def elasticity_stiffness(mesh: fem.Mesh, E: float, nu: float) -> CSRMatrix:
    """Global stiffness matrix (2 n x 2 n) of plane-strain P1 elasticity, with
    element matrices A B^T D B scattered by fem.assemble.

    Symmetric positive semidefinite; its kernel is spanned by the three
    rigid body modes (rigid_body_modes).

    Raises:
        ValueError: if E <= 0 or nu is not in (-1, 1/2).

    Cost: O(m) local matrices plus O(36 m log m) assembly.
    """
    D = plane_strain_matrix(E, nu)
    B, area = strain_displacement(mesh)
    local = area[:, None, None] * np.einsum("mik,ij,mjl->mkl", B, D, B)
    return fem.assemble(mesh, local, dofs=_dofs(mesh), n_dofs=2 * mesh.n_nodes)


def _force(f: VectorFunction | ArrayLike) -> VectorFunction:
    if callable(f):
        return f
    c = np.asarray(f, dtype=np.float64)
    if c.shape != (2,):
        raise ValueError(f"f must be a callable or a 2-vector, got shape {c.shape}")
    return lambda X: np.broadcast_to(c, (len(X), 2))


def elasticity_load(mesh: fem.Mesh, f: VectorFunction | ArrayLike) -> Array:
    """Interleaved load vector F = integral f . phi of a body force f, either
    a constant 2-vector or a callable X (k, 2) -> (k, 2); each component is
    integrated with fem.load_vector.

    Raises:
        ValueError: if f is neither a callable nor a 2-vector.

    Cost: O(m) plus 12 m evaluations of f (6 quadrature points per triangle,
    once for each component).
    """
    fun = _force(f)

    def component(c: int) -> VectorFunction:
        return lambda X: np.asarray(fun(X), dtype=np.float64).reshape(len(X), 2)[:, c]

    F = np.empty(2 * mesh.n_nodes)
    F[0::2] = fem.load_vector(mesh, component(0))
    F[1::2] = fem.load_vector(mesh, component(1))
    return F


def rigid_body_modes(mesh: fem.Mesh) -> Array:
    """The three rigid motions as interleaved dof vectors, shape (3, 2 n):
    translation in x, translation in y, rotation (-y, x) about the origin.
    They have zero strain, so K r = 0 for each."""
    x, y = mesh.points[:, 0], mesh.points[:, 1]
    R = np.zeros((3, 2 * mesh.n_nodes))
    R[0, 0::2] = 1.0
    R[1, 1::2] = 1.0
    R[2, 0::2], R[2, 1::2] = -y, x
    return R


# --------------------------------------------------------------------------
# Solving
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ElasticityResult:
    """A plane-strain elasticity solution.

    Attributes:
        mesh: the mesh.
        u: displacements of all nodes, shape (n, 2) (zero where clamped).
        K: the stiffness matrix on the free dofs (CSR).
        iterations: CG iterations (0 for "dense").
        E, nu: the material.
        converged: False if CG stopped at its iteration limit before the
            relative residual reached tol (always True for "dense").
    """

    mesh: fem.Mesh
    u: Array
    K: CSRMatrix
    iterations: int
    E: float
    nu: float
    converged: bool = True

    @property
    def dofs(self) -> int:
        """Number of unknowns (free dofs)."""
        return self.K.n

    def deformed_points(self, scale: float = 1.0) -> Array:
        """Node positions x + scale u, for plotting the deformed mesh."""
        return self.mesh.points + scale * self.u

    def stress(self) -> Array:
        """Stress (sigma_xx, sigma_yy, sigma_xy) on every triangle, shape (m, 3)."""
        B, _ = strain_displacement(self.mesh)
        eps = np.einsum("mik,mk->mi", B, self.u.ravel()[_dofs(self.mesh)])
        return eps @ plane_strain_matrix(self.E, self.nu).T


def elasticity_2d(
    mesh: fem.Mesh,
    E: float,
    nu: float,
    f: VectorFunction | ArrayLike,
    clamped: Callable[[Array], ArrayLike] | ArrayLike | None = None,
    solver: str = "cg",
    tol: float = 1e-8,
    maxiter: int | None = None,
) -> ElasticityResult:
    """Plane-strain linear elasticity with vector P1 elements, -div sigma = f.

    The clamped nodes get u = 0 (both components); every other boundary
    piece is traction free. Without clamping the problem is singular (the
    three rigid body modes), so at least two nodes must be clamped.

    Args:
        mesh: the triangulation.
        E, nu: Young's modulus and Poisson's ratio (nu < 1/2).
        f: body force, a constant 2-vector or a callable (k, 2) -> (k, 2).
        clamped: a boolean mask over the nodes, or a callable X (n, 2) ->
            bool mask; default all boundary nodes.
        solver: "cg", "pcg_jacobi" or "dense" as in fem.solve_poisson.
        tol: relative residual at which CG stops.
        maxiter: CG iteration limit (default 20 n for "cg", 10 n for
            "pcg_jacobi"); a run that hits it returns its last iterate with
            converged = False.

    Raises:
        ValueError: for invalid material, solver or clamping.

    Cost: O(m log m) assembly plus the solver; CG needs O(1/h) iterations
    times a factor that grows as nu -> 1/2 (the condition number scales
    with lambda / mu).
    """
    E, nu = _check_material(E, nu)
    if solver not in fem.SOLVERS:
        raise ValueError(f"unknown solver {solver!r}, use one of {fem.SOLVERS}")
    if clamped is None:
        fixed = mesh.boundary.copy()
    elif callable(clamped):
        fixed = np.asarray(clamped(mesh.points.copy()), dtype=bool).ravel()
    else:
        fixed = np.asarray(clamped, dtype=bool).ravel()
    if fixed.shape != (mesh.n_nodes,):
        raise ValueError(f"clamped must select among {mesh.n_nodes} nodes")
    if fixed.sum() < 2:
        raise ValueError("clamp at least two nodes to remove the rigid body modes")
    if fixed.all():
        raise ValueError("every node is clamped: nothing to solve")
    free = np.flatnonzero(np.repeat(~fixed, 2))
    K = elasticity_stiffness(mesh, E, nu)
    F = elasticity_load(mesh, f)
    Kff = K.submatrix(free)
    rhs = F[free]
    U = np.zeros(2 * mesh.n_nodes)
    if solver == "dense":
        from numprog.part1.ch04_direct_solvers.linear_direct import gauss_solve

        U[free], its, ok = gauss_solve(Kff.to_dense(), rhs), 0, True
    else:
        if solver == "cg":
            cap = 20 * len(free) if maxiter is None else maxiter
            res = it.cg(Kff, rhs, tol=tol, maxiter=cap)
        else:
            M = it.jacobi_preconditioner(Kff)
            res = it.pcg(Kff, rhs, M, tol=tol, maxiter=maxiter)
        U[free], its, ok = res.x, res.iterations, bool(res.converged)
    return ElasticityResult(mesh, U.reshape(-1, 2), Kff, its, E, nu, ok)


# --------------------------------------------------------------------------
# Cantilever benchmark
# --------------------------------------------------------------------------


def beam_tip_deflection(
    length: float, height: float, E: float, nu: float, q: float, shear: bool = True
) -> float:
    """Tip deflection of a clamped beam under a uniform body force q (per area).

    The load per unit length is w = q h. Euler-Bernoulli bending with the
    plane-strain modulus E' = E / (1 - nu^2) and I = h^3 / 12 gives
    w L^4 / (8 E' I); Timoshenko's shear term adds w L^2 / (2 kappa G h)
    with kappa = 5/6 and G = E / (2 (1 + nu)). Slender beams (L >> h) make
    the shear term negligible.

    Raises:
        ValueError: for non-positive lengths or invalid material.
    """
    E, nu = _check_material(E, nu)
    if not (length > 0 and height > 0):
        raise ValueError("length and height must be positive")
    w = q * height
    Ep = E / (1 - nu**2)
    delta = w * length**4 / (8 * Ep * height**3 / 12)
    if shear:
        G = E / (2 * (1 + nu))
        delta += w * length**2 / (2 * (5 / 6) * G * height)
    return float(delta)


def cantilever(
    nx: int,
    ny: int,
    length: float = 8.0,
    height: float = 1.0,
    E: float = 1.0,
    nu: float = 0.3,
    q: float = 1e-3,
    solver: str = "cg",
) -> tuple[ElasticityResult, float]:
    """A cantilever clamped at x = 0, loaded by the body force (0, -q).

    Returns:
        (result, tip deflection): the deflection is minus the mean vertical
        displacement of the nodes at x = length, positive for a downward bend.

    Raises:
        ValueError: as rectangle_mesh and elasticity_2d.

    Cost: one elasticity_2d solve on 2 nx ny triangles.
    """
    mesh = rectangle_mesh(nx, ny, length, height)
    x = mesh.points[:, 0]
    res = elasticity_2d(
        mesh, E, nu, (0.0, -q), clamped=x < 1e-12 * length, solver=solver
    )
    tip = np.abs(x - length) < 1e-12 * length
    return res, float(-res.u[tip, 1].mean())
