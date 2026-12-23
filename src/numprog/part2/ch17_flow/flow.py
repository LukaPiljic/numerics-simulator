"""Chapter 2.6: incompressible flow and turbulence.

The incompressible Navier-Stokes equations in two lines,

    u_t + (u . grad) u = -grad p + (1/Re) Laplace(u),     div u = 0,

have no equation for the pressure. It is a Lagrange multiplier: whatever
the momentum equation does, p adjusts so that the velocity stays
divergence-free. Chorin's projection method makes that literal. Take a
step without pressure to get a tentative velocity F, then subtract the
gradient of the p that makes the result divergence-free; that p solves a
Poisson equation. Every time step is one Poisson solve, so the multigrid of
chapter 6 decides the speed of the whole simulation.

Part one is the lid-driven cavity on a staggered (MAC) grid, compared with
the classical centre-line table of Ghia, Ghia and Shin (1982). Part two is
decaying 2D turbulence on a periodic box with a pseudo-spectral vorticity
solver (own iterative FFT from chapter 2, 2/3 dealiasing, RK4 with an
integrating factor for the viscous term), whose energy spectrum shows the
k^-3 enstrophy cascade. The same cavity without any Poisson solve, by the
lattice Boltzmann method, is in lbm.py.

Contents:
    MAC grid            FlowState, cavity_state, divergence, mac_gradient,
                        cell_centre_velocity, stream_function
    collocated grids    checkerboard, central_gradient (why MAC is needed)
    time step           stable_dt (diffusion and CFL limits of Griebel et al.)
    pressure            pressure_operator (Neumann Laplacian), pressure_vcycle,
                        pressure_multigrid, pressure_preconditioner,
                        solve_pressure ("cg", "multigrid", "pcg_mg")
    projection          tentative_velocity (donor-cell/central blending),
                        chorin_projection_step, StepInfo
    cavity              lid_driven_cavity, CavityResult, centerline_u, GHIA_U,
                        StoredCavity, write_cavity, load_cavity (Re = 1000)
    spectral 2D         wavenumbers, fft2, ifft2, dealias_mask, product_spectrum,
                        velocity_from_vorticity, vorticity_rhs,
                        vorticity_spectral_step, vorticity_spectral_run,
                        SpectralRun
    initial fields      taylor_green_vorticity, random_vorticity
    diagnostics         energy, enstrophy, energy_spectrum
    turbulence model    smagorinsky_viscosity (LES eddy viscosity)

Conventions:
    - Cavity: unit square, N x N cells, h = 1/N. Arrays are indexed
      [row, column] = [y, x] so they plot directly with imshow(origin=
      "lower"). u has shape (N, N + 1) on vertical faces (x = i h,
      y = (j + 1/2) h), v has shape (N + 1, N) on horizontal faces, p has
      shape (N, N) at cell centres. Walls are no-slip; the lid at y = 1
      moves with speed `lid`.
    - Periodic box: [0, 2 pi)^2 with N x N points (N a power of two),
      arrays indexed [y, x], integer wavenumbers. Spectral fields use the
      unnormalised transform of chapter 2: mean(f^2) = sum |F|^2 / N^4.
    - Pressure is defined up to a constant; it is returned with mean zero.
"""

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch02_interpolation.fourier import fft_iterative
from numprog.part1.ch06_iterative_methods import iterative as it

Array = NDArray[np.float64]
PressureSolver = Literal["cg", "multigrid", "pcg_mg"]
PRESSURE_SOLVERS = ("cg", "multigrid", "pcg_mg")

# --------------------------------------------------------------------------
# MAC grid
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FlowState:
    """Velocity and pressure on the staggered grid at time t.

    Attributes:
        u: horizontal velocity on vertical faces, shape (N, N + 1).
        v: vertical velocity on horizontal faces, shape (N + 1, N).
        p: pressure at cell centres, shape (N, N), mean zero.
        t: time.
    """

    u: Array
    v: Array
    p: Array
    t: float = 0.0

    @property
    def N(self) -> int:
        return self.p.shape[0]

    @property
    def h(self) -> float:
        return 1.0 / self.N


def _check_state(u: ArrayLike, v: ArrayLike) -> tuple[Array, Array, int]:
    u = np.array(u, dtype=np.float64)
    v = np.array(v, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] != u.shape[0] + 1:
        raise ValueError(f"u must have shape (N, N + 1), got {u.shape}")
    N = u.shape[0]
    if v.shape != (N + 1, N):
        raise ValueError(f"v must have shape ({N + 1}, {N}), got {v.shape}")
    return u, v, N


def cavity_state(N: int) -> FlowState:
    """Fluid at rest in an N x N cavity (the lid starts moving at t = 0).

    Raises:
        ValueError: if N < 2.

    Cost: O(N^2) memory.
    """
    if N < 2:
        raise ValueError(f"N must be at least 2, got {N}")
    return FlowState(np.zeros((N, N + 1)), np.zeros((N + 1, N)), np.zeros((N, N)))


def divergence(u: ArrayLike, v: ArrayLike) -> Array:
    """Discrete divergence per cell, (u_e - u_w + v_n - v_s) / h.

    On the MAC grid every cell owns exactly the four normal velocities on
    its faces, so this is the net outflow of the cell divided by its area:
    a finite-volume statement of mass conservation.

    Raises:
        ValueError: if the shapes do not fit a MAC grid.

    Cost: O(N^2).
    """
    u, v, N = _check_state(u, v)
    return ((u[:, 1:] - u[:, :-1]) + (v[1:, :] - v[:-1, :])) * N


def mac_gradient(p: ArrayLike) -> tuple[Array, Array]:
    """Pressure gradient on the interior faces: (p_E - p_W) / h, (p_N - p_S) / h.

    Returns:
        (dp/dx on the N x (N - 1) interior vertical faces,
         dp/dy on the (N - 1) x N interior horizontal faces).

    Raises:
        ValueError: unless p is square with N >= 2.

    Cost: O(N^2).
    """
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or p.shape[0] < 2:
        raise ValueError(f"p must be N x N with N >= 2, got {p.shape}")
    N = p.shape[0]
    return (p[:, 1:] - p[:, :-1]) * N, (p[1:, :] - p[:-1, :]) * N


def cell_centre_velocity(state: FlowState) -> tuple[Array, Array]:
    """u and v averaged to the cell centres (for arrows and streamplot).

    Cost: O(N^2).
    """
    return (state.u[:, :-1] + state.u[:, 1:]) / 2, (
        state.v[:-1, :] + state.v[1:, :]
    ) / 2


def stream_function(state: FlowState) -> Array:
    """Stream function psi at the (N + 1)^2 cell corners, psi = 0 on the walls.

    u = d psi / dy, so psi is u integrated upwards from the bottom wall,
    column by column through the vertical faces. For a divergence-free
    field the result does not depend on the path, and its contour lines are
    the streamlines.

    Cost: O(N^2).
    """
    N, h = state.N, state.h
    psi = np.zeros((N + 1, N + 1))
    psi[1:, :] = np.cumsum(state.u * h, axis=0)
    return psi


# --------------------------------------------------------------------------
# Collocated grids: the checkerboard
# --------------------------------------------------------------------------


def checkerboard(N: int) -> Array:
    """p_ij = (-1)^(i + j), invisible to central differences on a collocated grid.

    Raises:
        ValueError: if N < 1.
    """
    if N < 1:
        raise ValueError(f"N must be at least 1, got {N}")
    i, j = np.indices((N, N))
    return np.where((i + j) % 2 == 0, 1.0, -1.0)


def central_gradient(p: ArrayLike, h: float = 1.0) -> tuple[Array, Array]:
    """Central differences (p_{i+1} - p_{i-1}) / 2h at the interior points.

    This is the gradient of a collocated grid, where u, v and p share the
    same points. It skips the neighbour in between, so the checkerboard has
    zero gradient everywhere: it never feels a force and is never removed.
    The MAC gradient differences direct neighbours and sees it.

    Returns:
        (dp/dx, dp/dy) at the (N - 2) x (N - 2) interior points.

    Raises:
        ValueError: unless p is square with N >= 3.

    Cost: O(N^2).
    """
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or p.shape[0] < 3:
        raise ValueError(f"p must be N x N with N >= 3, got {p.shape}")
    dx = (p[1:-1, 2:] - p[1:-1, :-2]) / (2 * h)
    dy = (p[2:, 1:-1] - p[:-2, 1:-1]) / (2 * h)
    return dx, dy


# --------------------------------------------------------------------------
# Time step
# --------------------------------------------------------------------------


def stable_dt(Re: float, umax: float, vmax: float, h: float, tau: float = 0.5) -> float:
    """Step of the explicit projection scheme from its diffusion and CFL limits.

        dt = tau * min( Re h^2 / 4,  h / |u|_max,  h / |v|_max )

    The first limit is explicit diffusion (chapter 2.1: dt <= h^2 / 4 for the
    5-point Laplacian, here with viscosity 1/Re), the other two are the CFL
    conditions of convection: a particle may not cross more than one cell
    per step. Each limit belongs to one term alone. In one explicit step the
    terms add up, so tau = 1 can be unstable: tau in (0, 1] is a safety
    factor. Central convection (gamma = 0) also needs dt <= 2 / (Re |u|^2),
    which is not checked here.

    Raises:
        ValueError: unless Re > 0, h > 0 and 0 < tau <= 1.

    Cost: O(1).
    """
    if Re <= 0 or h <= 0:
        raise ValueError(f"Re and h must be positive, got Re={Re}, h={h}")
    if not 0 < tau <= 1:
        raise ValueError(f"tau must be in (0, 1], got {tau}")
    limits = [Re * h * h / 4]
    for vel in (abs(umax), abs(vmax)):
        if vel > 0:
            limits.append(h / vel)
    return tau * min(limits)


# --------------------------------------------------------------------------
# Pressure Poisson equation (cell centred, Neumann boundary)
# --------------------------------------------------------------------------


def _neg_laplace_neumann(P: Array, h: float) -> Array:
    """-Laplace(P) at cell centres with zero normal derivative (mirrored ghosts)."""
    E = np.pad(P, 1, mode="edge")
    return (4 * P - E[:-2, 1:-1] - E[2:, 1:-1] - E[1:-1, :-2] - E[1:-1, 2:]) / (h * h)


def _neumann_diagonal(N: int, h: float) -> Array:
    """Diagonal of the Neumann matrix: 4/h^2 inside, 3/h^2 on edges, 2/h^2 corners."""
    d = np.full((N, N), 4.0)
    d[0, :] -= 1
    d[-1, :] -= 1
    d[:, 0] -= 1
    d[:, -1] -= 1
    return d / (h * h)


def pressure_operator(N: int) -> it.LinearOperator:
    """-Laplace with homogeneous Neumann conditions on N x N cells, matrix-free.

    The pressure of the projection method has no boundary values of its
    own: the normal velocity on a wall is already prescribed, so the wall
    faces get no pressure correction, which is the condition dp/dn = 0.
    The matrix is symmetric positive *semi*-definite; its null space is the
    constant vector (pressure is only defined up to a constant). CG still
    works as long as the right-hand side has mean zero (it then lies in
    the range). A discrete divergence has mean zero when no net flow crosses
    the boundary, as in the closed cavity.

    Returns:
        A LinearOperator on flat vectors of length N^2 (row by row), with its
        diagonal, accepted by cg, pcg and jacobi.

    Raises:
        ValueError: if N < 1.

    Cost: O(N^2) per product.
    """
    if N < 1:
        raise ValueError(f"N must be at least 1, got {N}")
    h = 1.0 / N

    def matvec(x: Array) -> Array:
        return _neg_laplace_neumann(x.reshape(N, N), h).ravel()

    return it.LinearOperator(matvec, N * N, True, _neumann_diagonal(N, h).ravel())


def _prolong(Ec: Array) -> Array:
    """Bilinear interpolation from cell centres of a coarse grid to the fine one.

    Each fine cell takes 9/16 of its coarse parent, 3/16 of the two coarse
    neighbours on its side and 1/16 of the diagonal one; mirrored ghost
    cells keep the Neumann condition.
    """
    n = Ec.shape[0]
    G = np.pad(Ec, 1, mode="edge")
    F = np.empty((2 * n, 2 * n))
    c = slice(1, -1)
    for a, sa in ((0, -1), (1, 1)):
        rows = slice(1 + sa, n + 1 + sa)
        for b, sb in ((0, -1), (1, 1)):
            cols = slice(1 + sb, n + 1 + sb)
            F[a::2, b::2] = (
                9 * G[c, c] + 3 * G[rows, c] + 3 * G[c, cols] + G[rows, cols]
            ) / 16
    return F


def _restrict(R: Array) -> Array:
    """Transpose of _prolong divided by 4 (so a constant stays the same constant).

    With restriction = prolongation^T (up to the factor), the V-cycle is a
    symmetric operator and can precondition CG.
    """
    n = R.shape[0] // 2
    A = np.zeros((n + 2, n + 2))
    c = slice(1, -1)
    for a, sa in ((0, -1), (1, 1)):
        rows = slice(1 + sa, n + 1 + sa)
        for b, sb in ((0, -1), (1, 1)):
            cols = slice(1 + sb, n + 1 + sb)
            f = R[a::2, b::2] / 16
            A[c, c] += 9 * f
            A[rows, c] += 3 * f
            A[c, cols] += 3 * f
            A[rows, cols] += f
    # the mirrored ghost cells are copies of the boundary cells: fold back
    A[1, :] += A[0, :]
    A[-2, :] += A[-1, :]
    A[:, 1] += A[:, 0]
    A[:, -2] += A[:, -1]
    return A[1:-1, 1:-1] / 4


def pressure_vcycle(P: Array, F: Array, h: float, nu: int = 2) -> Array:
    """One V-cycle for -Laplace(p) = f, Neumann, on 2^L x 2^L cells.

    Damped Jacobi (omega = 4/5) with the variable diagonal of the Neumann
    stencil, the restriction and bilinear prolongation of cell-centred
    multigrid, and the same operator rediscretised with mesh width 2h on
    each coarser grid, down to one cell, where the only mode is the
    constant (the null space) and the correction is zero.

    Cost: O(N^2).
    """
    N = P.shape[0]
    if N == 1:
        return np.zeros_like(P)
    d = _neumann_diagonal(N, h)
    omega = 0.8
    for _ in range(nu):
        P = P + omega * (F - _neg_laplace_neumann(P, h)) / d
    Rc = _restrict(F - _neg_laplace_neumann(P, h))
    P = P + _prolong(pressure_vcycle(np.zeros_like(Rc), Rc, 2 * h, nu))
    for _ in range(nu):
        P = P + omega * (F - _neg_laplace_neumann(P, h)) / d
    return P


def _check_pressure_rhs(rhs: ArrayLike, power_of_two: bool) -> tuple[Array, int]:
    f = np.array(rhs, dtype=np.float64)
    if f.ndim != 2 or f.shape[0] != f.shape[1] or f.shape[0] < 2:
        raise ValueError(f"rhs must be N x N with N >= 2, got {f.shape}")
    N = f.shape[0]
    if power_of_two and N & (N - 1):
        raise ValueError(f"multigrid needs N = 2^L cells per side, got {N}")
    g = f - f.mean()  # project onto the range of the singular operator
    if np.max(np.abs(g)) <= 8 * np.finfo(np.float64).eps * np.max(np.abs(f)):
        g[:] = 0.0  # a constant right-hand side: only rounding is left
    return g, N


def pressure_multigrid(
    rhs: ArrayLike,
    p0: ArrayLike | None = None,
    nu: int = 2,
    tol: float = 1e-8,
    maxiter: int = 50,
) -> it.IterResult:
    """Solve -Laplace(p) = rhs (Neumann, unit square) with V-cycles.

    The mean of rhs is removed first (the solvable part), and the mean of p
    after every cycle (the constant is free). The number of cycles does not
    grow with N.

    Args:
        rhs: N x N cell values, N = 2^L >= 2.
        p0: start (e.g. the pressure of the previous time step).

    Returns:
        IterResult with x the flat pressure (mean zero).

    Raises:
        ValueError: unless rhs is 2^L x 2^L with L >= 1.

    Cost: O(N^2) per V-cycle.
    """
    F, N = _check_pressure_rhs(rhs, power_of_two=True)
    A = pressure_operator(N)
    b, x = it._check_rhs(F.ravel(), A.n, None if p0 is None else np.ravel(p0))
    h = 1.0 / N

    def step(x: Array, r: Array) -> Array:
        P = pressure_vcycle(x.reshape(N, N), F, h, nu)
        return (P - P.mean()).ravel()

    return it._iterate(step, A, b, x - x.mean(), tol, maxiter, False)


def pressure_preconditioner(N: int, nu: int = 1) -> it.Preconditioner:
    """One V-cycle from zero as M^{-1} r for pcg (multigrid-preconditioned CG).

    Raises:
        ValueError: unless N = 2^L >= 2.

    Cost: one V-cycle, O(N^2).
    """
    if N < 2 or N & (N - 1):
        raise ValueError(f"multigrid needs N = 2^L cells per side, got {N}")
    h = 1.0 / N

    def apply(r: Array) -> Array:
        R = np.asarray(r, dtype=np.float64).reshape(N, N)
        P = pressure_vcycle(np.zeros((N, N)), R - R.mean(), h, nu)
        return (P - P.mean()).ravel()

    return apply


def solve_pressure(
    rhs: ArrayLike,
    solver: PressureSolver = "pcg_mg",
    p0: ArrayLike | None = None,
    tol: float = 1e-8,
) -> tuple[Array, int]:
    """Pressure of the projection step with one of three solvers.

    "cg" needs O(N) iterations (the condition number grows like N^2),
    "multigrid" and "pcg_mg" a number independent of N.

    Returns:
        (p as N x N with mean zero, iterations).

    Raises:
        ValueError: for an unknown solver or a bad grid (multigrid solvers
            need N = 2^L).

    Cost: O(N^3) for cg, O(N^2) for the multigrid solvers.
    """
    if solver not in PRESSURE_SOLVERS:
        raise ValueError(f"solver must be one of {PRESSURE_SOLVERS}, got {solver!r}")
    F, N = _check_pressure_rhs(rhs, power_of_two=solver != "cg")
    x0 = None if p0 is None else np.ravel(p0)
    if solver == "multigrid":
        res = pressure_multigrid(F, p0, tol=tol)
    else:
        A = pressure_operator(N)
        if solver == "cg":
            res = it.cg(A, F.ravel(), x0, tol=tol)
        else:
            res = it.pcg(A, F.ravel(), pressure_preconditioner(N), x0, tol=tol)
    p = res.x.reshape(N, N)
    return p - p.mean(), res.iterations


# --------------------------------------------------------------------------
# Projection method
# --------------------------------------------------------------------------


def tentative_velocity(
    u: ArrayLike,
    v: ArrayLike,
    dt: float,
    Re: float,
    gamma: float = 0.9,
    lid: float = 1.0,
) -> tuple[Array, Array]:
    """One explicit Euler step of momentum without pressure: F and G.

        F = u + dt ( (1/Re) Laplace(u) - d(u^2)/dx - d(uv)/dy )
        G = v + dt ( (1/Re) Laplace(v) - d(uv)/dx - d(v^2)/dy )

    in conservative form on the MAC grid, as in the classical scheme of
    Griebel, Dornseifer and Neunhoeffer. Convective fluxes blend central
    differences (second order, but oscillate for large cell Reynolds
    numbers) with donor cell (upwind, first order, stable) through gamma in
    [0, 1]: the flux through a face is the central one plus
    gamma a (u_upwind_side - u_downwind_side) / 2, which for gamma = 1 is
    exactly the upwind flux. No-slip walls and the moving lid enter through
    ghost values: u_ghost = 2 u_wall - u_inside.

    Returns:
        (F, G) with the shapes of u and v; the wall faces keep u and v.

    Raises:
        ValueError: on bad shapes, dt <= 0, Re <= 0 or gamma outside [0, 1].

    Cost: O(N^2).
    """
    u, v, N = _check_state(u, v)
    if dt <= 0 or Re <= 0:
        raise ValueError(f"dt and Re must be positive, got dt={dt}, Re={Re}")
    if not 0 <= gamma <= 1:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    h = 1.0 / N

    # ---- u on the interior vertical faces i = 1 .. N - 1 ----
    U = np.empty((N + 2, N + 1))
    U[1:-1] = u
    U[0] = -u[0]  # bottom wall at rest
    U[-1] = 2 * lid - u[-1]  # moving lid
    Uc = U[1:-1, 1:-1]
    Ue, Uw = U[1:-1, 2:], U[1:-1, :-2]
    Un, Us = U[2:, 1:-1], U[:-2, 1:-1]
    a_e, a_w = (Uc + Ue) / 2, (Uw + Uc) / 2
    du2dx = (a_e**2 - a_w**2) / h + gamma / h * (
        np.abs(a_e) * (Uc - Ue) / 2 - np.abs(a_w) * (Uw - Uc) / 2
    )
    vn = (v[1:, :-1] + v[1:, 1:]) / 2  # v at the top corners of the u-cell
    vs = (v[:-1, :-1] + v[:-1, 1:]) / 2
    duvdy = (vn * (Uc + Un) / 2 - vs * (Us + Uc) / 2) / h + gamma / h * (
        np.abs(vn) * (Uc - Un) / 2 - np.abs(vs) * (Us - Uc) / 2
    )
    lap_u = (Ue + Uw + Un + Us - 4 * Uc) / (h * h)
    F = u.copy()
    F[:, 1:-1] = Uc + dt * (lap_u / Re - du2dx - duvdy)

    # ---- v on the interior horizontal faces j = 1 .. N - 1 ----
    V = np.empty((N + 1, N + 2))
    V[:, 1:-1] = v
    V[:, 0] = -v[:, 0]  # left wall
    V[:, -1] = -v[:, -1]  # right wall
    Vc = V[1:-1, 1:-1]
    Vn, Vs = V[2:, 1:-1], V[:-2, 1:-1]
    Ve, Vw = V[1:-1, 2:], V[1:-1, :-2]
    b_n, b_s = (Vc + Vn) / 2, (Vs + Vc) / 2
    dv2dy = (b_n**2 - b_s**2) / h + gamma / h * (
        np.abs(b_n) * (Vc - Vn) / 2 - np.abs(b_s) * (Vs - Vc) / 2
    )
    ue = (u[:-1, 1:] + u[1:, 1:]) / 2  # u at the right corners of the v-cell
    uw = (u[:-1, :-1] + u[1:, :-1]) / 2
    duvdx = (ue * (Vc + Ve) / 2 - uw * (Vw + Vc) / 2) / h + gamma / h * (
        np.abs(ue) * (Vc - Ve) / 2 - np.abs(uw) * (Vw - Vc) / 2
    )
    lap_v = (Ve + Vw + Vn + Vs - 4 * Vc) / (h * h)
    G = v.copy()
    G[1:-1, :] = Vc + dt * (lap_v / Re - duvdx - dv2dy)
    return F, G


@dataclass(frozen=True)
class StepInfo:
    """What one projection step cost.

    Attributes:
        dt: the step taken.
        iterations: iterations of the pressure solver.
        pressure_time: seconds spent in the pressure solve.
        total_time: seconds for the whole step.
        max_divergence: max |div u| after the projection.
    """

    dt: float
    iterations: int
    pressure_time: float
    total_time: float
    max_divergence: float


def chorin_projection_step(
    state: FlowState,
    dt: float,
    Re: float,
    gamma: float = 0.9,
    lid: float = 1.0,
    solver: PressureSolver = "pcg_mg",
    tol: float = 1e-8,
) -> tuple[FlowState, StepInfo]:
    """One step of Chorin's projection method.

    1. Tentative velocity F, G without pressure (tentative_velocity).
    2. Pressure Poisson equation: Laplace(p) = div(F, G) / dt with
       dp/dn = 0, solved from the previous pressure (solve_pressure).
    3. Projection: u = F - dt dp/dx, v = G - dt dp/dy on interior faces.

    Step 3 removes exactly the gradient part of (F, G), so the new velocity
    is divergence-free up to the solver tolerance: div u = div F -
    dt Laplace(p) = 0.

    Raises:
        ValueError: as for tentative_velocity and solve_pressure.

    Cost: O(N^2) plus the pressure solve.
    """
    t0 = time.perf_counter()
    F, G = tentative_velocity(state.u, state.v, dt, Re, gamma, lid)
    rhs = -divergence(F, G) / dt  # -Laplace(p) = -div(F, G) / dt
    t1 = time.perf_counter()
    p, iters = solve_pressure(rhs, solver, state.p, tol)
    t2 = time.perf_counter()
    dpdx, dpdy = mac_gradient(p)
    u, v = F, G
    u[:, 1:-1] -= dt * dpdx
    v[1:-1, :] -= dt * dpdy
    t3 = time.perf_counter()
    div = float(np.max(np.abs(divergence(u, v))))
    info = StepInfo(dt, iters, t2 - t1, t3 - t0, div)
    return FlowState(u, v, p, state.t + dt), info


# --------------------------------------------------------------------------
# Lid-driven cavity
# --------------------------------------------------------------------------

# Ghia, Ghia and Shin (1982), J. Comput. Phys. 48, 387-411, Table I:
# u along the vertical centre line x = 1/2 (y, Re = 100, Re = 1000).
_GHIA_Y = (
    1.0, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5,
    0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0,
)  # fmt: skip
GHIA_U: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = {
    100: (
        np.array(_GHIA_Y),
        np.array([
            1.0, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332,
            -0.13641, -0.20581, -0.21090, -0.15662, -0.10150, -0.06434,
            -0.04775, -0.04192, -0.03717, 0.0,
        ]),
    ),
    1000: (
        np.array(_GHIA_Y),
        np.array([
            1.0, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719,
            0.05702, -0.06080, -0.10648, -0.27805, -0.38289, -0.29730,
            -0.22220, -0.20196, -0.18109, 0.0,
        ]),
    ),
}  # fmt: skip


@dataclass(frozen=True, eq=False)
class CavityResult:
    """A lid-driven cavity run.

    Attributes:
        state: final FlowState.
        times: time of every step (after the step).
        kinetic_energy: 1/2 integral of |u|^2 after every step.
        steps: StepInfo of every step.
        snapshots: (t, FlowState) every record_every steps, plus the last.
    """

    state: FlowState
    times: Array
    kinetic_energy: Array
    steps: tuple[StepInfo, ...]
    snapshots: tuple[tuple[float, FlowState], ...]

    @property
    def pressure_share(self) -> float:
        """Fraction of the run time spent in the pressure solve."""
        total = sum(s.total_time for s in self.steps)
        return sum(s.pressure_time for s in self.steps) / total if total else 0.0

    @property
    def mean_iterations(self) -> float:
        return float(np.mean([s.iterations for s in self.steps]))


def _kinetic_energy(state: FlowState) -> float:
    h = state.h
    return 0.5 * h * h * (float(np.sum(state.u**2)) + float(np.sum(state.v**2)))


def lid_driven_cavity(
    Re: float,
    N: int = 32,
    T: float = 10.0,
    tau: float = 0.5,
    gamma: float = 0.9,
    solver: PressureSolver = "pcg_mg",
    tol: float = 1e-8,
    record_every: int = 0,
    lid: float = 1.0,
    state: FlowState | None = None,
    steady_tol: float | None = None,
) -> CavityResult:
    """Flow in a square box whose lid slides to the right, from rest to time T.

    The classical benchmark of incompressible solvers: one main vortex,
    corner eddies that appear and grow with Re, and a steady state that
    Ghia, Ghia and Shin (1982) tabulated for Re up to 10,000. Each step
    uses stable_dt from the current velocity.

    Args:
        state: start (default: fluid at rest).
        record_every: keep a snapshot every this many steps (0: only the end).
        steady_tol: stop early once max |u_new - u| / dt drops below this.

    Raises:
        ValueError: as for chorin_projection_step, or if T <= 0.

    Cost: O(T / dt) steps of O(N^2) (multigrid) or O(N^3) (cg).
    """
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    state = cavity_state(N) if state is None else state
    h = state.h
    times, energy, infos, snaps = [], [], [], []
    k = 0
    while state.t < T - 1e-12:
        umax = max(float(np.max(np.abs(state.u))), abs(lid))
        vmax = float(np.max(np.abs(state.v)))
        dt = min(stable_dt(Re, umax, vmax, h, tau), T - state.t)
        new, info = chorin_projection_step(state, dt, Re, gamma, lid, solver, tol)
        k += 1
        change = float(np.max(np.abs(new.u - state.u))) / dt
        state = new
        times.append(state.t)
        energy.append(_kinetic_energy(state))
        infos.append(info)
        if record_every and k % record_every == 0:
            snaps.append((state.t, state))
        if steady_tol is not None and change < steady_tol:
            break
    if not snaps or snaps[-1][1] is not state:
        snaps.append((state.t, state))
    return CavityResult(
        state, np.array(times), np.array(energy), tuple(infos), tuple(snaps)
    )


def centerline_u(state: FlowState, lid: float = 1.0) -> tuple[Array, Array]:
    """u along the vertical centre line x = 1/2, including both walls.

    For even N the faces i = N/2 lie exactly on x = 1/2; for odd N the two
    neighbouring face columns are averaged.

    Returns:
        (y from 0 to 1, u), with u = 0 at the bottom and `lid` at the top
        (FlowState does not store the lid speed: pass it if it is not 1).

    Cost: O(N).
    """
    N = state.N
    col = (
        state.u[:, N // 2]
        if N % 2 == 0
        else (state.u[:, N // 2] + state.u[:, N // 2 + 1]) / 2
    )
    y = np.concatenate([[0.0], (np.arange(N) + 0.5) / N, [1.0]])
    return y, np.concatenate([[0.0], col, [lid]])


@dataclass(frozen=True, eq=False)
class StoredCavity:
    """A cavity solution precomputed by scripts/make_flow_data.py.

    Attributes:
        Re, N, gamma, t: parameters of the run and its final time.
        psi: stream function at the (N + 1)^2 corners.
        y, u: centre-line profile as returned by centerline_u.
    """

    Re: float
    N: int
    gamma: float
    t: float
    psi: Array
    y: Array
    u: Array


def write_cavity(result: CavityResult, Re: float, gamma: float, path) -> None:
    """Store the stream function and centre line of a run as CSV (one file).

    The first line is a '# Re=..., N=..., gamma=..., t=...' header, then
    the centre-line rows 'y,u' (N + 2 of them), then the N + 1 rows of psi.

    Cost: O(N^2).
    """
    state = result.state
    y, u = centerline_u(state)
    psi = stream_function(state)
    with open(path, "w") as fh:
        fh.write(f"# Re={Re:g}, N={state.N}, gamma={gamma:g}, t={state.t:.4f}\n")
        np.savetxt(fh, np.column_stack([y, u]), fmt="%.6g", delimiter=",")
        np.savetxt(fh, psi, fmt="%.5g", delimiter=",")


def load_cavity(Re: int = 1000) -> StoredCavity:
    """Load the stored cavity solution for this Re (numprog/data/flow).

    Raises:
        FileNotFoundError: if no solution for this Re is stored.

    Cost: O(N^2).
    """
    import importlib.resources

    resource = (
        importlib.resources.files("numprog") / "data" / "flow" / f"cavity_re{Re}.csv"
    )
    lines = resource.read_text().splitlines()
    meta = dict(item.split("=") for item in lines[0].lstrip("# ").split(", "))
    N = int(meta["N"])
    rows = [np.array(line.split(","), dtype=float) for line in lines[1:]]
    prof = np.array(rows[: N + 2])
    psi = np.array(rows[N + 2 :])
    return StoredCavity(
        float(meta["Re"]),
        N,
        float(meta["gamma"]),
        float(meta["t"]),
        psi,
        prof[:, 0],
        prof[:, 1],
    )


# --------------------------------------------------------------------------
# Pseudo-spectral 2D turbulence on the periodic box [0, 2 pi)^2
# --------------------------------------------------------------------------


def _check_box(N: int) -> None:
    if N < 4 or N & (N - 1):
        raise ValueError(f"N must be a power of two >= 4, got {N}")


def wavenumbers(N: int) -> Array:
    """Integer wavenumbers in FFT order: 0, 1, ..., N/2 - 1, -N/2, ..., -1.

    Raises:
        ValueError: unless N is a power of two >= 4.
    """
    _check_box(N)
    return np.concatenate([np.arange(N // 2), np.arange(-N // 2, 0)]).astype(float)


def fft2(a: ArrayLike) -> NDArray[np.complex128]:
    """2D FFT over the last two axes with the iterative radix-2 FFT of chapter 2.

    Cost: O(N^2 log N) for an N x N array.
    """
    a = np.asarray(a)
    return np.swapaxes(fft_iterative(np.swapaxes(fft_iterative(a), -1, -2)), -1, -2)


def ifft2(A: ArrayLike) -> NDArray[np.complex128]:
    """Inverse of fft2: conj(fft2(conj(A))) / N^2.

    Cost: O(N^2 log N).
    """
    A = np.asarray(A, dtype=np.complex128)
    return np.conj(fft2(np.conj(A))) / (A.shape[-1] * A.shape[-2])


def dealias_mask(N: int) -> NDArray[np.bool_]:
    """Orszag's 2/3 rule: keep the modes with |k_x|, |k_y| < N/3.

    A product of two fields with |k| < N/3 contains |k| < 2N/3. On an
    N-point grid a mode k > N/2 shows up as k - N, which then has
    |k - N| > N/3, outside the kept band. So truncating the product to the
    band removes every alias: the result is exactly the Galerkin-truncated
    product, as if the grid were 3/2 times finer.

    Raises:
        ValueError: unless N is a power of two >= 4.
    """
    k = np.abs(wavenumbers(N))
    keep = k < N / 3
    return keep[:, None] & keep[None, :]


def product_spectrum(
    a_hat: ArrayLike, b_hat: ArrayLike, dealias: bool = True
) -> NDArray[np.complex128]:
    """Transform of the product a b, computed pointwise on the grid.

    Without dealiasing, frequencies above N/2 fold back onto low modes and
    contaminate them. With dealias=True both factors and the product are
    truncated to the 2/3 band, which is alias-free.

    Raises:
        ValueError: on shape mismatch or a bad N.

    Cost: three 2D FFTs, O(N^2 log N).
    """
    a_hat = np.asarray(a_hat, dtype=np.complex128)
    b_hat = np.asarray(b_hat, dtype=np.complex128)
    if a_hat.shape != b_hat.shape or a_hat.ndim != 2:
        raise ValueError("a_hat and b_hat must be N x N arrays of the same shape")
    N = a_hat.shape[0]
    if dealias:
        m = dealias_mask(N)
        a_hat, b_hat = a_hat * m, b_hat * m
    prod = fft2(ifft2(a_hat).real * ifft2(b_hat).real)
    return prod * dealias_mask(N) if dealias else prod


def _derivative_wavenumbers(N: int) -> tuple[Array, Array]:
    """kx, ky for first derivatives, with the Nyquist mode set to 0."""
    k = wavenumbers(N)
    k[N // 2] = 0.0  # i k at Nyquist would make a real field complex
    return k[None, :], k[:, None]


def _inverse_laplacian_symbol(N: int) -> Array:
    """1 / |k|^2 with 0 for k = 0 (the mean of psi is free)."""
    k = wavenumbers(N)
    k2 = k[None, :] ** 2 + k[:, None] ** 2
    with np.errstate(divide="ignore"):
        inv = np.where(k2 > 0, 1.0 / np.where(k2 > 0, k2, 1.0), 0.0)
    return inv


def velocity_from_vorticity(omega_hat: ArrayLike) -> tuple[Array, Array]:
    """u = d psi / dy, v = -d psi / dx with Laplace(psi) = -omega.

    In Fourier space the Poisson equation is just a division:
    psi_hat = omega_hat / |k|^2.

    Returns:
        (u, v) on the grid.

    Raises:
        ValueError: unless omega_hat is N x N with N a power of two >= 4.

    Cost: two inverse 2D FFTs.
    """
    w = np.asarray(omega_hat, dtype=np.complex128)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError(f"omega_hat must be N x N, got {w.shape}")
    N = w.shape[0]
    _check_box(N)
    kx, ky = _derivative_wavenumbers(N)
    psi = w * _inverse_laplacian_symbol(N)
    return ifft2(1j * ky * psi).real, ifft2(-1j * kx * psi).real


def smagorinsky_viscosity(omega_hat: ArrayLike, Cs: float = 0.17) -> Array:
    """Eddy viscosity nu_t = (Cs Delta)^2 |S| of the Smagorinsky model.

    Large-eddy simulation resolves only the large scales; the small ones,
    which would drain energy, are replaced by an extra viscosity that is
    large where the resolved flow is strongly strained:
    |S| = sqrt(2 S_ij S_ij), S_ij = (du_i/dx_j + du_j/dx_i) / 2, and the
    filter width Delta is the grid spacing 2 pi / N.

    Raises:
        ValueError: if Cs < 0, or as for velocity_from_vorticity.

    Cost: three inverse 2D FFTs.
    """
    if Cs < 0:
        raise ValueError(f"Cs must be >= 0, got {Cs}")
    w = np.asarray(omega_hat, dtype=np.complex128)
    N = w.shape[0]
    _check_box(N)
    kx, ky = _derivative_wavenumbers(N)
    psi = w * _inverse_laplacian_symbol(N)
    ux = ifft2(-kx * ky * psi).real  # d/dx of u = psi_y
    uy = ifft2(-ky * ky * psi).real
    vx = ifft2(kx * kx * psi).real  # d/dx of v = -psi_x
    S = np.sqrt(2 * (2 * ux**2 + 2 * ((uy + vx) / 2) ** 2))  # v_y = -u_x
    return (Cs * 2 * np.pi / N) ** 2 * S


def vorticity_rhs(
    omega_hat: ArrayLike, dealias: bool = True, Cs: float = 0.0
) -> NDArray[np.complex128]:
    """Non-linear part of the vorticity equation in Fourier space.

    In 2D the vorticity omega = v_x - u_y is only carried along by the flow
    and diffused: omega_t + u omega_x + v omega_y = nu Laplace(omega). This
    returns the transform of -(u omega_x + v omega_y) (plus the eddy-viscosity
    term div(nu_t grad omega) with Smagorinsky's nu_t when Cs > 0; the curl
    of the full Smagorinsky stress has further terms with derivatives of
    nu_t); the viscous part -nu |k|^2 is linear and handled by the time
    stepper. Derivatives are exact multiplications by i k; products are taken
    on the grid (pseudo-spectral).

    Raises:
        ValueError: as for velocity_from_vorticity, or Cs < 0.

    Cost: five 2D FFTs, ten with the Smagorinsky term; O(N^2 log N).
    """
    if Cs < 0:
        raise ValueError(f"Cs must be >= 0, got {Cs}")
    w = np.asarray(omega_hat, dtype=np.complex128)
    N = w.shape[0]
    _check_box(N)
    mask = dealias_mask(N) if dealias else np.ones((N, N), dtype=bool)
    w = w * mask
    kx, ky = _derivative_wavenumbers(N)
    u, v = velocity_from_vorticity(w)
    wx = ifft2(1j * kx * w).real
    wy = ifft2(1j * ky * w).real
    out = -fft2(u * wx + v * wy)
    if Cs > 0:
        nut = smagorinsky_viscosity(w, Cs)
        out = out + 1j * kx * fft2(nut * wx) + 1j * ky * fft2(nut * wy)
    return out * mask


def vorticity_spectral_step(
    omega_hat: ArrayLike,
    dt: float,
    nu: float,
    method: Literal["ifrk4", "rk4"] = "ifrk4",
    dealias: bool = True,
    Cs: float = 0.0,
) -> NDArray[np.complex128]:
    """One RK4 step of the 2D vorticity equation in Fourier space.

    "rk4" is classical RK4 on omega_hat' = N(omega_hat) - nu |k|^2 omega_hat;
    its viscous term limits dt like an explicit heat equation. "ifrk4" uses
    the integrating factor exp(-nu |k|^2 t) (chapter 2.2's exponential
    integrators): the linear part is solved exactly, RK4 only sees the
    non-linear term, and dt is limited by convection alone.

    Raises:
        ValueError: for dt <= 0, nu < 0, Cs < 0 or an unknown method.

    Cost: four evaluations of vorticity_rhs.
    """
    if dt <= 0 or nu < 0:
        raise ValueError(f"need dt > 0 and nu >= 0, got dt={dt}, nu={nu}")
    w = np.asarray(omega_hat, dtype=np.complex128)
    N = w.shape[0]
    k = wavenumbers(N)
    L = -nu * (k[None, :] ** 2 + k[:, None] ** 2)

    def rhs(x: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return vorticity_rhs(x, dealias, Cs)

    if method == "rk4":

        def f(x: NDArray[np.complex128]) -> NDArray[np.complex128]:
            return rhs(x) + L * x

        k1 = f(w)
        k2 = f(w + dt / 2 * k1)
        k3 = f(w + dt / 2 * k2)
        k4 = f(w + dt * k3)
        return w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    if method == "ifrk4":
        E = np.exp(L * dt / 2)
        E2 = E * E
        a = dt * rhs(w)
        b = dt * rhs(E * (w + a / 2))
        c = dt * rhs(E * w + b / 2)
        d = dt * rhs(E2 * w + E * c)
        return E2 * w + (E2 * a + 2 * E * (b + c) + d) / 6
    raise ValueError(f"method must be 'ifrk4' or 'rk4', got {method!r}")


@dataclass(frozen=True, eq=False)
class SpectralRun:
    """Snapshots of a spectral vorticity run.

    Attributes:
        times: snapshot times.
        omega: vorticity on the grid at those times, shape (len(times), N, N).
        energy, enstrophy: diagnostics at those times.
    """

    times: Array
    omega: Array
    energy: Array
    enstrophy: Array


def vorticity_spectral_run(
    omega0: ArrayLike,
    dt: float,
    steps: int,
    nu: float,
    record_every: int = 1,
    method: Literal["ifrk4", "rk4"] = "ifrk4",
    dealias: bool = True,
    Cs: float = 0.0,
) -> SpectralRun:
    """Integrate the vorticity equation from omega0 and record snapshots.

    With dealias=True the run starts from omega0 truncated to |k_x|, |k_y| <
    N/3 (dealias_mask), and the first snapshot is this truncated field.

    Raises:
        ValueError: if steps < 0 or record_every < 1, or as for the step.

    Cost: steps x one vorticity_spectral_step.
    """
    if steps < 0 or record_every < 1:
        raise ValueError("need steps >= 0 and record_every >= 1")
    w0 = np.asarray(omega0, dtype=np.float64)
    if w0.ndim != 2 or w0.shape[0] != w0.shape[1]:
        raise ValueError(f"omega0 must be N x N, got {w0.shape}")
    _check_box(w0.shape[0])
    w = fft2(w0)
    if dealias:
        w = w * dealias_mask(w0.shape[0])
    times, fields = [0.0], [ifft2(w).real]
    for n in range(1, steps + 1):
        w = vorticity_spectral_step(w, dt, nu, method, dealias, Cs)
        if n % record_every == 0 or n == steps:
            times.append(n * dt)
            fields.append(ifft2(w).real)
    om = np.array(fields)
    return SpectralRun(
        np.array(times),
        om,
        np.array([energy(f) for f in om]),
        np.array([enstrophy(f) for f in om]),
    )


def taylor_green_vorticity(N: int, k: int = 1) -> Array:
    """omega = 2 k^2 sin(k x) sin(k y), the Taylor-Green vortex array.

    Its stream function sin(kx) sin(ky) is proportional to omega, so the
    non-linear term u . grad omega vanishes identically and the vortices
    only decay: omega(t) = omega(0) exp(-2 nu k^2 t), an exact solution of
    the full Navier-Stokes equations.

    Raises:
        ValueError: unless N is a power of two >= 4 and 1 <= k < N/2.
    """
    _check_box(N)
    if not 1 <= k < N // 2:
        raise ValueError(f"k must be in [1, N/2), got {k}")
    x = 2 * np.pi * np.arange(N) / N
    return 2 * k * k * np.outer(np.sin(k * x), np.sin(k * x))


def random_vorticity(
    N: int, k_peak: float = 6.0, rng: np.random.Generator | int = 0
) -> Array:
    """Random vorticity whose energy spectrum peaks at k_peak / 2, energy 1/2.

    Random phases with the amplitude |omega_hat| ~ |k| exp(-(|k|/k_peak)^2),
    which gives the energy spectrum E(k) ~ k exp(-2 (k/k_peak)^2),
    restricted to the dealiased band. The start of decaying turbulence.

    Raises:
        ValueError: unless N is a power of two >= 4 and k_peak > 0.

    Cost: O(N^2 log N).
    """
    _check_box(N)
    if k_peak <= 0:
        raise ValueError(f"k_peak must be positive, got {k_peak}")
    gen = np.random.default_rng(rng)
    k = wavenumbers(N)
    kk = np.sqrt(k[None, :] ** 2 + k[:, None] ** 2)
    noise = gen.standard_normal((N, N)) + 1j * gen.standard_normal((N, N))
    w_hat = noise * kk * np.exp(-((kk / k_peak) ** 2)) * dealias_mask(N)
    w = ifft2(w_hat).real  # the real part keeps a Hermitian spectrum
    w -= w.mean()
    return w * np.sqrt(0.5 / energy(w))


def energy(omega: ArrayLike) -> float:
    """Kinetic energy 1/2 mean(u^2 + v^2) = 1/2 sum |omega_hat|^2 / |k|^2 / N^4.

    Raises:
        ValueError: unless omega is N x N with N a power of two >= 4.
    """
    w = np.asarray(omega, dtype=np.float64)
    N = w.shape[0]
    _check_box(N)
    w_hat = fft2(w)
    return float(0.5 * np.sum(np.abs(w_hat) ** 2 * _inverse_laplacian_symbol(N)) / N**4)


def enstrophy(omega: ArrayLike) -> float:
    """Enstrophy 1/2 mean(omega^2).

    In 2D both energy and enstrophy are conserved without viscosity. That
    is why energy flows to large scales and enstrophy to small ones (the
    dual cascade), unlike in 3D.
    """
    w = np.asarray(omega, dtype=np.float64)
    return float(0.5 * np.mean(w * w))


def energy_spectrum(omega: ArrayLike) -> tuple[Array, Array]:
    """Shell-summed energy spectrum E(k), k = 1 .. N/2.

    E(k) adds the energy of all modes with round(|k|) = k, so sum E(k)
    equals energy(omega) up to the corner modes beyond N/2. Kraichnan's
    theory predicts E(k) ~ k^-3 in the enstrophy-cascade range of 2D
    turbulence.

    Returns:
        (k, E).

    Raises:
        ValueError: unless omega is N x N with N a power of two >= 4.

    Cost: one 2D FFT plus O(N^2).
    """
    w = np.asarray(omega, dtype=np.float64)
    N = w.shape[0]
    _check_box(N)
    k = wavenumbers(N)
    kk = np.sqrt(k[None, :] ** 2 + k[:, None] ** 2)
    e = 0.5 * np.abs(fft2(w)) ** 2 * _inverse_laplacian_symbol(N) / N**4
    shells = np.rint(kk).astype(int)
    E = np.bincount(shells.ravel(), weights=e.ravel(), minlength=N)
    ks = np.arange(1, N // 2 + 1)
    return ks.astype(float), E[1 : N // 2 + 1]
