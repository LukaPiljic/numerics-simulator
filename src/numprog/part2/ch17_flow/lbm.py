"""Chapter 2.6: the lattice Boltzmann method.

Chorin's projection (flow.py) discretises the Navier-Stokes equations
directly and pays for incompressibility with a Poisson solve per step. The
lattice Boltzmann method (LBM) starts one level lower, from a gas of
fictitious particles. On every node live nine populations f_i, the amount
of fluid moving with one of nine lattice velocities e_i (D2Q9: rest, four
axis and four diagonal neighbours). A time step has two parts:

    collide   f_i <- f_i - (f_i - f_i^eq(rho, u)) / tau   (relax to equilibrium)
    stream    f_i(x + e_i, t + 1) <- f_i(x, t)             (move one cell)

The density and velocity are moments, rho = sum f_i and rho u = sum e_i f_i,
and f^eq is a second-order expansion of the Maxwell distribution. A
Chapman-Enskog expansion shows that the moments obey the Navier-Stokes
equations with kinematic viscosity nu = (tau - 1/2) / 3 in lattice units,
up to errors O(Ma^2) in the Mach number u / c_s (c_s = 1/sqrt(3)). There
is no pressure equation: the pressure is p = rho / 3, and the fluid is
slightly compressible, which is the price for a purely local update.

Collision is local, streaming touches only nearest neighbours, so every
step is embarrassingly parallel (chapter 3.4) and memory bound (chapter 8):
LBM codes are classic GPU and supercomputer workloads. The catch is the
time step: it is tied to the grid (one cell per step for particles at
speed 1), and keeping Ma small means many steps for a convective time.

Walls use halfway bounce-back: a population that would leave the fluid
through a wall comes back reversed in the same step, which puts the wall
half a cell outside the last node (second-order accurate). A moving wall
adds the momentum correction 6 w_i rho_w (e_i . u_w) of Ladd (1994).

Contents:
    lattice             E, W, OPPOSITE (D2Q9 as data), CS2, equilibrium, moments
    units               viscosity_from_tau, tau_from_viscosity, cavity_tau,
                        TAU_MIN
    one step            collide, stream_periodic, stream_cavity
    runs                LBMState, LBMCavityResult, lbm_cavity, lbm_centerline_u,
                        shear_wave, shear_wave_decay
    stored run          StoredCenterline, write_centerline, load_centerline

Conventions:
    - Arrays f have shape (9, ny, nx) and are indexed [i, row, column] =
      [i, y, x], like the cavity arrays of flow.py.
    - Lattice units: grid spacing 1, time step 1. The cavity has N x N nodes
      at cell centres of the unit square (h = 1/N); the lid moves with speed
      U in lattice units, so one convective time L / U is N / U steps.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]

# --------------------------------------------------------------------------
# The D2Q9 lattice as data
# --------------------------------------------------------------------------

#: lattice velocities e_i = (e_x, e_y): rest, axes, diagonals
E = np.array(
    [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]],
    dtype=np.int64,
)
#: weights w_i of the equilibrium (sum 1, second moment 1/3 I)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
#: index of -e_i for every i
OPPOSITE = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
CS2 = 1.0 / 3.0  # speed of sound squared in lattice units
#: smallest relaxation time lbm_cavity accepts: BGK loses stability as
#: tau -> 1/2 (Re = 1000 on 64 nodes with U = 0.1 needs tau = 0.519)
TAU_MIN = 0.505


def equilibrium(rho: ArrayLike, ux: ArrayLike, uy: ArrayLike) -> Array:
    """D2Q9 equilibrium f_i^eq = w_i rho (1 + 3 e.u + 9/2 (e.u)^2 - 3/2 u.u).

    Its moments are exactly rho, rho u and rho/3 I + rho u u^T, those of a
    Maxwell distribution. The third moment, which gives the viscous stress
    of Navier-Stokes, is right to first order in u; the missing rho u u u is
    the O(Ma^2) error of the method.

    Raises:
        ValueError: if rho, ux and uy have different shapes.

    Cost: O(9 n) for n nodes.
    """
    rho, ux, uy = (np.asarray(a, dtype=np.float64) for a in (rho, ux, uy))
    if not (rho.shape == ux.shape == uy.shape):
        raise ValueError(f"shapes differ: {rho.shape}, {ux.shape}, {uy.shape}")
    eu = (
        E[:, 0].reshape((9,) + (1,) * rho.ndim) * ux
        + E[:, 1].reshape((9,) + (1,) * rho.ndim) * uy
    )
    usq = ux * ux + uy * uy
    w = W.reshape((9,) + (1,) * rho.ndim)
    return w * rho * (1 + 3 * eu + 4.5 * eu * eu - 1.5 * usq)


def moments(f: ArrayLike) -> tuple[Array, Array, Array]:
    """Density and velocity (rho, ux, uy) of populations f of shape (9, ...).

    Raises:
        ValueError: if the first axis does not have length 9.

    Cost: O(9 n).
    """
    f = np.asarray(f, dtype=np.float64)
    if f.ndim < 1 or f.shape[0] != 9:
        raise ValueError(f"f must have shape (9, ...), got {f.shape}")
    rho = f.sum(axis=0)
    ux = np.tensordot(E[:, 0].astype(np.float64), f, axes=(0, 0)) / rho
    uy = np.tensordot(E[:, 1].astype(np.float64), f, axes=(0, 0)) / rho
    return rho, ux, uy


# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------


def viscosity_from_tau(tau: float) -> float:
    """nu = (tau - 1/2) / 3 in lattice units (Chapman-Enskog).

    Raises:
        ValueError: for tau <= 1/2 (zero or negative viscosity: unstable).

    Cost: O(1).
    """
    if tau <= 0.5:
        raise ValueError(f"tau must exceed 1/2, got {tau}")
    return (tau - 0.5) / 3


def tau_from_viscosity(nu: float) -> float:
    """tau = 3 nu + 1/2, the inverse of viscosity_from_tau.

    Raises:
        ValueError: for nu <= 0.

    Cost: O(1).
    """
    if nu <= 0:
        raise ValueError(f"nu must be positive, got {nu}")
    return 3 * nu + 0.5


def cavity_tau(Re: float, N: int, U: float) -> float:
    """Relaxation time for a cavity of N nodes at Reynolds number Re = U N / nu.

    Raises:
        ValueError: for Re, N or U not positive.

    Cost: O(1).
    """
    if Re <= 0 or N < 2 or U <= 0:
        raise ValueError("need Re > 0, N >= 2 and U > 0")
    return tau_from_viscosity(U * N / Re)


# --------------------------------------------------------------------------
# One step
# --------------------------------------------------------------------------


def collide(f: ArrayLike, tau: float) -> Array:
    """BGK collision: relax every population towards the local equilibrium,
    f <- f - (f - f^eq) / tau. Conserves mass and momentum exactly.

    Raises:
        ValueError: for tau <= 1/2 or f without a leading axis of 9.

    Cost: O(9 n), entirely local.
    """
    viscosity_from_tau(tau)  # validates tau
    f = np.asarray(f, dtype=np.float64)
    rho, ux, uy = moments(f)
    return f - (f - equilibrium(rho, ux, uy)) / tau


def stream_periodic(f: ArrayLike) -> Array:
    """Move every population one node along its velocity on a periodic box.

    Raises:
        ValueError: if f does not have shape (9, ny, nx).

    Cost: O(9 n) copies.
    """
    f = np.asarray(f, dtype=np.float64)
    if f.ndim != 3 or f.shape[0] != 9:
        raise ValueError(f"f must have shape (9, ny, nx), got {f.shape}")
    out = np.empty_like(f)
    for i, (ex, ey) in enumerate(E):
        out[i] = np.roll(f[i], (int(ey), int(ex)), axis=(0, 1))
    return out


def stream_cavity(f: ArrayLike, lid: float = 0.0) -> Array:
    """Streaming in a closed box with halfway bounce-back on all four walls
    and a lid at the top moving to the right with speed `lid`.

    A population i arriving at node x would come from x - e_i. If that
    source is outside the box, the population is instead the reversed one
    that left x towards the wall in this step, f_opp(i)(x), plus Ladd's
    momentum term 6 w_i (e_i . u_w) for the moving lid (wall density 1).
    The lid term sums to zero over the three populations entering from the
    top, so the total mass is conserved exactly.

    Raises:
        ValueError: if f does not have shape (9, ny, nx) with ny, nx >= 2.

    Cost: O(9 n) copies.
    """
    f = np.asarray(f, dtype=np.float64)
    if f.ndim != 3 or f.shape[0] != 9 or min(f.shape[1:]) < 2:
        raise ValueError(f"f must have shape (9, ny, nx), ny, nx >= 2, got {f.shape}")
    ny, nx = f.shape[1:]
    out = np.empty_like(f)
    for i, (ex, ey) in enumerate(E):
        ex, ey = int(ex), int(ey)
        g = f[OPPOSITE[i]].copy()  # bounce-back everywhere first
        if ey == -1:  # entering through the top: the source is above the lid
            g[-1, :] += 6 * W[i] * ex * lid
        ys = slice(max(ey, 0), ny + min(ey, 0))
        xs = slice(max(ex, 0), nx + min(ex, 0))
        ys_src = slice(max(-ey, 0), ny + min(-ey, 0))
        xs_src = slice(max(-ex, 0), nx + min(-ex, 0))
        g[ys, xs] = f[i][ys_src, xs_src]  # interior: plain streaming
        out[i] = g
    return out


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LBMState:
    """Populations f of shape (9, ny, nx) after `step` steps with relaxation
    time tau (viscosity nu = (tau - 1/2) / 3)."""

    f: Array
    tau: float
    step: int = 0

    @property
    def nu(self) -> float:
        return viscosity_from_tau(self.tau)

    def macroscopic(self) -> tuple[Array, Array, Array]:
        return moments(self.f)


@dataclass(frozen=True, eq=False)
class LBMCavityResult:
    """A lattice Boltzmann cavity run.

    Attributes:
        state: final populations.
        Re, U: Reynolds number and lid speed (lattice units).
        steps: number of steps taken.
        convective_times: steps * U / N, comparable with flow.py's time T.
        kinetic_energy: 1/2 sum |u|^2 h^2 / U^2 every record_every steps
            (in units of the lid speed, comparable with flow.py).
        mass: total mass at the same steps (exactly conserved).
        max_mach: largest |u| / c_s over the recorded steps.
    """

    state: LBMState
    Re: float
    U: float
    steps: int
    convective_times: float
    kinetic_energy: Array
    mass: Array
    max_mach: float

    @property
    def N(self) -> int:
        return int(self.state.f.shape[1])


def lbm_cavity(
    Re: float,
    N: int = 32,
    T: float = 20.0,
    U: float = 0.1,
    record_every: int = 50,
    steady_tol: float | None = None,
    state: LBMState | None = None,
) -> LBMCavityResult:
    """The lid-driven cavity of flow.lid_driven_cavity, by lattice Boltzmann.

    Starts from fluid at rest (rho = 1, u = 0) and runs T convective times,
    i.e. round(T N / U) steps. The lid speed U in lattice units sets the
    Mach number Ma = U sqrt(3): U = 0.1 gives Ma = 0.17 and compressibility
    errors of about Ma^2 = 3 %; halving U cuts this error to a quarter but
    doubles the number of steps. Velocities are reported divided by U.

    Args:
        record_every: record energy and mass every this many steps.
        steady_tol: stop early once max |u_new - u| / U over record_every
            steps, per step, drops below this.
        state: continue from this state instead of starting at rest.

    Raises:
        ValueError: for Re, T or U not positive, U > 0.3 (too compressible),
            N < 4 or a resulting tau below TAU_MIN (BGK becomes unstable as
            tau approaches 1/2; refine the grid instead).
        FloatingPointError: once the density is no longer finite at a
            recorded step. A run that ends earlier in a blow-up is returned;
            a max_mach far above U sqrt(3) shows it.

    Cost: round(T N / U) steps of O(9 N^2): no linear solve at all.
    """
    if T <= 0 or not 0 < U <= 0.3 or N < 4:
        raise ValueError("need T > 0, 0 < U <= 0.3 and N >= 4")
    tau = cavity_tau(Re, N, U)
    if tau < TAU_MIN:
        raise ValueError(
            f"tau = {tau:.5f} < {TAU_MIN} for Re = {Re:g} on N = {N}: use a finer grid"
        )
    if state is None:
        f = equilibrium(np.ones((N, N)), np.zeros((N, N)), np.zeros((N, N)))
        start = 0
    else:
        f, start = state.f.copy(), state.step
    n_steps = max(1, round(T * N / U))
    record_every = max(1, int(record_every))
    energy, mass, mach = [], [], 0.0
    ux_old = None
    k = 0
    for k in range(1, n_steps + 1):
        f = stream_cavity(collide(f, tau), U)
        if k % record_every == 0 or k == n_steps:
            rho, ux, uy = moments(f)
            if not np.all(np.isfinite(rho)):
                raise FloatingPointError(f"the run blew up after {k} steps")
            speed2 = ux * ux + uy * uy
            mach = max(mach, float(np.sqrt(speed2.max() / CS2)))
            energy.append(0.5 * float(speed2.sum()) / (N * N * U * U))
            mass.append(float(rho.sum()))
            if steady_tol is not None and ux_old is not None:
                change = float(np.max(np.abs(ux - ux_old))) / U / record_every
                if change < steady_tol:
                    break
            ux_old = ux
    final = LBMState(f, tau, start + k)
    return LBMCavityResult(
        final, Re, U, k, k * U / N, np.array(energy), np.array(mass), mach
    )


def lbm_centerline_u(result: LBMCavityResult) -> tuple[Array, Array]:
    """u / U along the vertical centre line x = 1/2, including both walls.

    Nodes sit at cell centres (j + 1/2) / N; for even N the two columns
    around x = 1/2 are averaged. The walls are appended with u = 0 at y = 0
    and u = 1 at y = 1; halfway bounce-back holds these values there up to an
    O(h^2) slip that depends on tau.

    Returns:
        (y from 0 to 1, u / U), the format of flow.centerline_u.

    Cost: O(N^2) for the moments.
    """
    _, ux, _ = result.state.macroscopic()
    N = ux.shape[1]
    col = ux[:, N // 2] if N % 2 else 0.5 * (ux[:, N // 2 - 1] + ux[:, N // 2])
    y = (np.arange(N) + 0.5) / N
    return (
        np.concatenate([[0.0], y, [1.0]]),
        np.concatenate([[0.0], col / result.U, [1.0]]),
    )


def shear_wave(N: int, amplitude: float = 0.01, k: int = 1) -> Array:
    """Equilibrium populations of the shear wave u_x = A sin(2 pi k y / N),
    u_y = 0, rho = 1 on a periodic N x N box.

    Raises:
        ValueError: for N < 4, k outside 1 <= k < N/2 (N nodes cannot tell a
            shorter wave from a longer one) or |amplitude| >= 0.3.

    Cost: O(9 N^2).
    """
    if N < 4 or not 1 <= k < N / 2 or abs(amplitude) >= 0.3:
        raise ValueError("need N >= 4, 1 <= k < N/2 and |amplitude| < 0.3")
    y = np.arange(N)[:, None] * np.ones((1, N))
    ux = amplitude * np.sin(2 * np.pi * k * y / N)
    return equilibrium(np.ones((N, N)), ux, np.zeros((N, N)))


def shear_wave_decay(N: int, tau: float, steps: int, k: int = 1) -> tuple[Array, float]:
    """Run the periodic shear wave and measure the viscosity it decays with.

    The Navier-Stokes solution is u_x = A exp(-nu q^2 t) sin(q y) with
    q = 2 pi k / N: the amplitude decays exponentially, and the measured
    rate gives the viscosity of the scheme, to compare with (tau - 1/2) / 3.
    The fit is meaningful only for well-resolved waves (k much smaller than
    N/2) and while the amplitude stays far above rounding (nu q^2 steps up to
    about 20).

    Returns:
        (amplitude after every step, measured nu from a log-linear fit).

    Raises:
        ValueError: for steps < 2, tau <= 1/2 or a k outside 1 <= k < N/2.

    Cost: steps * O(9 N^2).
    """
    if steps < 2:
        raise ValueError(f"steps must be >= 2, got {steps}")
    viscosity_from_tau(tau)
    f = shear_wave(N, 0.01, k)
    y = np.arange(N)
    s = np.sin(2 * np.pi * k * y / N)
    amps = np.empty(steps)
    for t in range(steps):
        f = stream_periodic(collide(f, tau))
        _, ux, _ = moments(f)
        amps[t] = float(ux.mean(axis=1) @ s) / float(s @ s)
    q2 = (2 * np.pi * k / N) ** 2
    t = np.arange(1, steps + 1)
    slope = np.polyfit(t, np.log(amps), 1)[0]
    return amps, float(-slope / q2)


# --------------------------------------------------------------------------
# Stored run (the browser cannot afford the Re = 1000 steps)
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class StoredCenterline:
    """A centre-line profile precomputed by scripts/make_flow_data.py."""

    Re: float
    N: int
    U: float
    steps: int
    y: Array
    u: Array


def write_centerline(result: LBMCavityResult, path) -> None:
    """Store the centre line of a run as CSV: a '# Re=..., N=..., U=...,
    steps=...' header and the rows 'y,u' of lbm_centerline_u.

    Cost: O(N^2).
    """
    y, u = lbm_centerline_u(result)
    with open(path, "w") as fh:
        fh.write(
            f"# Re={result.Re:g}, N={result.N}, U={result.U:g}, steps={result.steps}\n"
        )
        np.savetxt(fh, np.column_stack([y, u]), fmt="%.6g", delimiter=",")


def load_centerline(Re: int = 1000) -> StoredCenterline:
    """Load the stored lattice Boltzmann centre line for this Re.

    Raises:
        FileNotFoundError: if none is stored.

    Cost: O(N).
    """
    import importlib.resources

    res = (
        importlib.resources.files("numprog")
        / "data"
        / "flow"
        / f"lbm_cavity_re{Re}.csv"
    )
    lines = res.read_text().splitlines()
    meta = dict(item.split("=") for item in lines[0].lstrip("# ").split(", "))
    rows = np.array([line.split(",") for line in lines[1:]], dtype=float)
    return StoredCenterline(
        float(meta["Re"]), int(meta["N"]), float(meta["U"]), int(meta["steps"]),
        rows[:, 0], rows[:, 1],
    )  # fmt: skip
