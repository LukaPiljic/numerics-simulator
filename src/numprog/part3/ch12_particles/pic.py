"""Chapter 3.2: particle-in-cell (PIC), a 1D electrostatic plasma.

A plasma has far too many particles, and every pair interacts through the
long-range Coulomb force. PIC does not sum pairs at all: it lets the
particles talk to each other through a grid.

1. deposit: spread every particle's charge onto the two nearest grid
   nodes (cloud in cell, linear weights);
2. solve: compute the electric field on the grid from Poisson's equation,
   here with the FFT of chapter 2 (periodic domain);
3. gather: interpolate the field back to the particles with the same
   weights;
4. push: move the particles with leapfrog (chapter 5).

Each step costs O(N + n_g log n_g) instead of O(N^2). Because deposit and
gather use the same weights and the discrete field operator is
antisymmetric, a particle exerts no force on itself and total momentum is
conserved in round-off.

The classic test is the two-stream instability: two cold, opposite beams
of electrons are unstable to waves with k v0 < omega_p, and the field
energy of the fastest mode grows like exp(2 gamma t) with gamma from the
linear dispersion relation until the beams trap each other in phase-space
vortices.

Contents:
    grid operations     deposit_cic, solve_poisson_periodic, gather_field
    particles           leapfrog_push
    two-stream          two_stream_growth_rate (linear theory),
                        PICResult, two_stream, fit_growth_rate

Conventions:
    - Periodic domain [0, L) with n_g nodes x_k = k dx, dx = L / n_g; n_g
      is a power of two (the chapter 2 FFT is radix 2).
    - Normalised units: epsilon_0 = 1, plasma frequency omega_p = 1. The
      electrons have q/m = -1 and the immobile ions are a uniform
      neutralising background, so Poisson's equation is
      -phi'' = rho - mean(rho), E = -phi'.
    - Charge densities are charge per unit length; field energy is
      1/2 sum_k E_k^2 dx.
    - Velocities live at half steps (leapfrog): v^{n-1/2} -> v^{n+1/2}.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch02_interpolation import fourier

Array = NDArray[np.float64]


def _check_grid(ng: int, length: float) -> None:
    if ng < 4 or ng & (ng - 1):
        raise ValueError(f"ng must be a power of two >= 4, got {ng}")
    if length <= 0:
        raise ValueError(f"length L must be positive, got {length}")


def _cic(x: Array, ng: int, length: float) -> tuple[NDArray[np.int64], Array]:
    """Left node index and weight of the right node for every particle."""
    s = (x % length) / (length / ng)
    j = np.floor(s)
    return j.astype(np.int64) % ng, s - j


def deposit_cic(x: ArrayLike, q: ArrayLike, ng: int, length: float) -> Array:
    """Charge density on the grid by cloud-in-cell weighting.

    A particle at x between nodes j and j + 1 (weight w = (x - x_j) / dx)
    gives q (1 - w) / dx to node j and q w / dx to node j + 1. The weights
    add up to one, so sum_k rho_k dx equals the total charge exactly, up
    to round-off.

    q is one charge for all particles or one per particle.

    Raises:
        ValueError: on a bad grid, a non-1D x, or q of the wrong length.

    Cost: O(N + n_g).
    """
    _check_grid(ng, length)
    X = np.array(x, dtype=np.float64)
    if X.ndim != 1:
        raise ValueError(f"positions x must be 1D, got shape {X.shape}")
    Q = np.asarray(q, dtype=np.float64)
    if Q.ndim > 1 or (Q.ndim == 1 and Q.shape != X.shape):
        raise ValueError("q must be a scalar or one charge per particle")
    Q = np.broadcast_to(Q, X.shape)
    j, w = _cic(X, ng, length)
    dx = length / ng
    rho = np.bincount(j, Q * (1.0 - w), minlength=ng)
    rho += np.bincount((j + 1) % ng, Q * w, minlength=ng)
    return rho / dx


def solve_poisson_periodic(rho: ArrayLike, length: float) -> tuple[Array, Array]:
    """Potential and field of -phi'' = rho - mean(rho) on a periodic grid.

    In Fourier space (chapter 2's fft) phi_k = rho_k / k^2 and
    E_k = -i k phi_k. The mean (k = 0) is the neutralising background and
    is dropped; the Nyquist mode of E is set to zero so that the discrete
    derivative stays antisymmetric (no self-force).

    Returns:
        (phi, E) at the grid nodes, phi with zero mean.

    Raises:
        ValueError: if rho is not 1D of power-of-two length >= 4, or
            length <= 0.

    Cost: O(n_g log n_g) (three FFTs: one forward, two inverse).
    """
    R = np.array(rho, dtype=np.float64)
    if R.ndim != 1:
        raise ValueError(f"rho must be 1D, got shape {R.shape}")
    ng = len(R)
    _check_grid(ng, length)
    k = 2.0 * np.pi / length * np.fft.fftfreq(ng, d=1.0 / ng)
    Rk = fourier.fft(R)
    k2 = np.where(k == 0, 1.0, k * k)
    phik = np.where(k == 0, 0.0, Rk / k2)
    Ek = -1j * k * phik
    Ek[ng // 2] = 0.0
    return np.real(fourier.ifft(phik)), np.real(fourier.ifft(Ek))


def gather_field(E: ArrayLike, x: ArrayLike, length: float) -> Array:
    """Field at the particles, interpolated with the cloud-in-cell weights.

    The weights are the transpose of deposit_cic's; together with the
    antisymmetric field operator of solve_poisson_periodic this makes the
    scheme free of self-forces.

    Raises:
        ValueError: on a bad grid or a non-1D x.

    Cost: O(N).
    """
    F = np.array(E, dtype=np.float64)
    if F.ndim != 1:
        raise ValueError(f"E must be 1D, got shape {F.shape}")
    ng = len(F)
    _check_grid(ng, length)
    X = np.array(x, dtype=np.float64)
    if X.ndim != 1:
        raise ValueError(f"positions x must be 1D, got shape {X.shape}")
    j, w = _cic(X, ng, length)
    return (1.0 - w) * F[j] + w * F[(j + 1) % ng]


def leapfrog_push(
    x: ArrayLike, v: ArrayLike, E_p: ArrayLike, qm: float, dt: float, length: float
) -> tuple[Array, Array]:
    """One leapfrog step: v^{n+1/2} = v^{n-1/2} + dt (q/m) E(x^n), then
    x^{n+1} = x^n + dt v^{n+1/2}, wrapped into [0, L).

    Second order and symplectic; the plasma oscillation is stable for
    omega_p dt < 2 (the leapfrog stability limit) and accurate only well
    below it (0.2: the frequency is off by 0.2 %).

    Returns:
        (x^{n+1}, v^{n+1/2}), new arrays.

    Raises:
        ValueError: if x, v, E_p differ in shape, or dt or length <= 0.

    Cost: O(N).
    """
    X = np.array(x, dtype=np.float64)
    V = np.array(v, dtype=np.float64)
    Ep = np.asarray(E_p, dtype=np.float64)
    if V.shape != X.shape or Ep.shape != X.shape:
        raise ValueError("x, v and E_p must have the same shape")
    if dt <= 0 or length <= 0:
        raise ValueError("dt and length must be positive")
    V += dt * qm * Ep
    return (X + dt * V) % length, V


# --------------------------------------------------------------------------
# Two-stream instability
# --------------------------------------------------------------------------


def two_stream_growth_rate(k: ArrayLike, v0: float) -> NDArray:
    """Linear growth rate gamma(k) of two cold beams at +-v0 (omega_p = 1).

    Each beam carries half the density, so the dispersion relation is
        1 = 1/2 [1 / (omega - k v0)^2 + 1 / (omega + k v0)^2].
    With b = (k v0)^2 it is a quadratic in omega^2,
        omega^2 = (2b + 1 - sqrt(8b + 1)) / 2,
    which is negative (gamma = sqrt(-omega^2) > 0) for 0 < k v0 < 1. The
    maximum gamma = 1 / sqrt(8) ~ 0.354 is at k v0 = sqrt(3/8).

    Raises:
        ValueError: if v0 <= 0.
    """
    if v0 <= 0:
        raise ValueError(f"beam speed v0 must be positive, got {v0}")
    b = (np.asarray(k, dtype=np.float64) * v0) ** 2
    w2 = 0.5 * (2.0 * b + 1.0 - np.sqrt(8.0 * b + 1.0))
    return np.sqrt(np.maximum(-w2, 0.0))


@dataclass(frozen=True, eq=False)
class PICResult:
    """A 1D electrostatic PIC run.

    Attributes:
        t: times of the energy records (every step).
        field_energy: 1/2 sum E_k^2 dx at those times.
        kinetic_energy: 1/2 m sum v^{n-1/2} v^{n+1/2} (the time-centred
            leapfrog value) at those times.
        momentum: total momentum m sum v at those times (half steps).
        t_snap: times of the phase-space snapshots.
        x, v: particle positions and velocities at t_snap, shape
            (len(t_snap), N).
        length, ng, dt: domain, grid and step.
        gamma_theory: linear growth rate of the seeded mode.
    """

    t: Array
    field_energy: Array
    kinetic_energy: Array
    momentum: Array
    t_snap: Array
    x: Array
    v: Array
    length: float
    ng: int
    dt: float
    gamma_theory: float

    @property
    def total_energy(self) -> Array:
        return self.field_energy + self.kinetic_energy


def two_stream(
    n_particles: int = 8192,
    ng: int = 64,
    v0: float = 1.0,
    length: float | None = None,
    vth: float = 0.0,
    amplitude: float = 1e-3,
    mode: int = 1,
    dt: float = 0.1,
    steps: int = 400,
    snapshots: int = 8,
    rng: np.random.Generator | int = 0,
) -> PICResult:
    """Two-stream instability of two electron beams at +-v0.

    Each beam has n_particles / 2 electrons on a quiet start (evenly
    spaced), displaced by amplitude cos(k x) / k with k = 2 pi mode / L,
    which seeds a density perturbation of relative size amplitude. vth
    adds a Gaussian thermal spread. The default length L = 2 pi / sqrt(3/8)
    puts mode 1 at the fastest growing k v0 = sqrt(3/8) for v0 = 1; at
    fixed L, faster beams move the mode towards k v0 >= 1, where it is
    stable (gamma_theory = 0). In the default 400 steps the seeded wave then
    only oscillates; in much longer runs grid aliasing makes short waves of
    cold beams grow numerically.

    Raises:
        ValueError: if n_particles is odd or < 2 ng, v0 <= 0, vth < 0,
            dt <= 0, steps < 1, snapshots < 1, mode < 1, or on a bad grid.

    Cost: steps (O(N) deposit, gather and push + O(n_g log n_g) solve).
    """
    if v0 <= 0 or vth < 0 or dt <= 0 or steps < 1 or snapshots < 1 or mode < 1:
        raise ValueError("need v0 > 0, vth >= 0, dt > 0, steps, snapshots, mode >= 1")
    if n_particles % 2 or n_particles < 2 * ng:
        raise ValueError("n_particles must be even and at least 2 ng")
    L = 2.0 * np.pi / np.sqrt(3.0 / 8.0) if length is None else float(length)
    _check_grid(ng, L)
    gen = np.random.default_rng(rng)
    half = n_particles // 2
    k = 2.0 * np.pi * mode / L
    x0 = (np.arange(half) + 0.5) * (L / half)
    x = np.concatenate([x0, x0]) + amplitude * np.cos(k * np.concatenate([x0, x0])) / k
    x %= L
    v = np.concatenate([np.full(half, v0), np.full(half, -v0)])
    if vth > 0:
        v += vth * gen.standard_normal(n_particles)
    qm = -1.0
    q = -L / n_particles  # omega_p^2 = n0 q^2 / m = 1
    m = q / qm
    dx = L / ng

    def field(xp: Array) -> tuple[Array, Array]:
        _, E = solve_poisson_periodic(deposit_cic(xp, q, ng, L), L)
        return E, gather_field(E, xp, L)

    snap_steps = set(np.linspace(0, steps, snapshots).round().astype(int).tolist())
    E, Ep = field(x)
    v_old = v - 0.5 * dt * qm * Ep  # v^{-1/2}
    t, We, Wk, P, ts, xs, vs = [], [], [], [], [], [], []
    for n in range(steps + 1):
        if n in snap_steps:
            ts.append(n * dt)
            xs.append(x.copy())
            vs.append(v_old + 0.5 * dt * qm * Ep)  # v^n, centred
        x_new, v_new = leapfrog_push(x, v_old, Ep, qm, dt, L)
        t.append(n * dt)
        We.append(0.5 * float(np.sum(E * E)) * dx)
        Wk.append(0.5 * m * float(np.sum(v_old * v_new)))
        P.append(m * float(np.sum(v_new)))
        x, v_old = x_new, v_new
        E, Ep = field(x)
    return PICResult(np.array(t), np.array(We), np.array(Wk), np.array(P),
                     np.array(ts), np.array(xs), np.array(vs), L, ng, dt,
                     float(two_stream_growth_rate(k, v0)))  # fmt: skip


def fit_growth_rate(
    t: ArrayLike, energy: ArrayLike, lo: float = 0.2, hi: float = 0.7
) -> float:
    """Growth rate gamma from the exponential phase of a field energy curve.

    The field energy of a growing mode is ~ exp(2 gamma t). The fit uses
    the times before the largest value of energy where log(energy) lies
    between the fractions lo and hi of the way from its initial value to
    that maximum, and returns half the least-squares slope of log(energy).
    Cut the curve off after the first saturation if a later peak is higher.

    Raises:
        ValueError: if t and energy differ in length, energy is not
            positive, 0 <= lo < hi <= 1 fails, or the window holds fewer
            than 3 points.
    """
    T = np.asarray(t, dtype=np.float64)
    W = np.asarray(energy, dtype=np.float64)
    if T.shape != W.shape or T.ndim != 1:
        raise ValueError("t and energy must be 1D arrays of the same length")
    if np.any(W <= 0):
        raise ValueError("energy must be positive")
    if not 0 <= lo < hi <= 1:
        raise ValueError(f"need 0 <= lo < hi <= 1, got lo={lo}, hi={hi}")
    y = np.log(W)
    top = int(np.argmax(y))
    a, b = y[0] + lo * (y[top] - y[0]), y[0] + hi * (y[top] - y[0])
    sel = np.arange(len(y)) <= top
    sel &= (y >= a) & (y <= b)
    if sel.sum() < 3:
        raise ValueError("fewer than 3 points in the fit window")
    return 0.5 * float(np.polyfit(T[sel], y[sel], 1)[0])
