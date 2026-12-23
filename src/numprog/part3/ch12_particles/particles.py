"""Chapter 3.2: particles, molecular dynamics and N-body simulation.

N particles that interact in pairs need N(N - 1)/2 force evaluations per
step. Each one is cheap; getting rid of most of them is the algorithm.

- Short-range forces (Lennard-Jones, cut off at r_c): only particles in the
  same or a neighbouring cell of side >= r_c can interact. Linked cells
  make a force evaluation O(N); a Verlet neighbour list with a skin reuses
  the candidate pairs for many steps.
- Long-range forces (gravity): far-away groups act like one particle at
  their centre of mass. The Barnes-Hut tree accepts a cell when its size
  divided by its distance is below theta: O(N log N) work with an error
  that theta controls; theta = 0 is direct summation.
- The integrator must be symplectic (Stormer-Verlet, chapter 5), or the
  energy of a long run drifts.
- Smoothed particle hydrodynamics turns the particles into a fluid: each
  one carries mass, and density, pressure and forces are kernel-weighted
  sums over the neighbours within 2h, found with the same linked cells.
  A stiff equation of state (weakly compressible SPH) keeps the density
  nearly constant with explicit time steps.

Contents:
    initial states      lattice, maxwell_velocities
    Lennard-Jones       lj_potential, lj_pair_force, lennard_jones_forces_naive,
                        linked_cells, lennard_jones_forces_cells,
                        verlet_neighbor_list, lennard_jones_forces_list
    gravity             gravity_forces_direct, barnes_hut_tree (BHTree),
                        barnes_hut_forces
    dynamics            kinetic_energy, kinetic_temperature,
                        berendsen_thermostat, MDResult, md_run
    SPH                 cubic_spline_kernel, cubic_spline_gradient, sph_density,
                        tait_pressure, sph_forces, DamBreakResult, dam_break

Conventions:
    - 2D throughout. Positions and forces have shape (N, 2); all masses
      are 1 unless stated otherwise, and sigma = epsilon = k_B = 1 (reduced
      Lennard-Jones units).
    - Lennard-Jones runs in a periodic square box [0, L)^2 with the minimum
      image convention; the potential is cut off at r_c and shifted so that
      it is continuous there.
    - Gravity lives in the unit square (positions in [0, 1)^2), G = 1, with
      a softening length eps: the force of j on i is
      m_i m_j r / (|r|^2 + eps^2)^(3/2), r = x_j - x_i; masses may differ.
    - The Lennard-Jones force functions return (forces, potential energy,
      pair distance evaluations), the gravity functions (forces,
      interactions); the counter makes the complexity measurable without a
      stopwatch.
    - SPH is 2D with the cubic spline kernel of support 2h, in a periodic
      box [0, box)^2 or an open domain (box=None); masses may differ.
      The dam break uses units with column width 1, g = 1 and rho0 = 1.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch08_hardware import sfc

Array = NDArray[np.float64]
RC = 2.5  # the usual Lennard-Jones cut-off radius


def _positions(x: ArrayLike) -> Array:
    X = np.array(x, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 2 or len(X) < 2:
        raise ValueError(f"positions must have shape (N, 2) with N >= 2, got {X.shape}")
    return X


# --------------------------------------------------------------------------
# Initial states
# --------------------------------------------------------------------------


def lattice(n_side: int, box: float) -> Array:
    """n_side^2 particles on a square lattice filling the box (cell centres).

    Raises:
        ValueError: if n_side < 2 or box <= 0.
    """
    if n_side < 2 or box <= 0:
        raise ValueError("need n_side >= 2 and box > 0")
    a = box / n_side
    g = (np.arange(n_side) + 0.5) * a
    X, Y = np.meshgrid(g, g)
    return np.column_stack([X.ravel(), Y.ravel()])


def maxwell_velocities(
    n: int, temperature: float, rng: np.random.Generator | int = 0
) -> Array:
    """Random velocities with zero total momentum and exactly this temperature.

    Raises:
        ValueError: if n < 2 or temperature < 0.
    """
    if n < 2 or temperature < 0:
        raise ValueError("need n >= 2 and temperature >= 0")
    v = np.random.default_rng(rng).standard_normal((n, 2))
    v -= v.mean(axis=0)
    t = kinetic_temperature(v)
    return v * np.sqrt(temperature / t) if t > 0 else v


# --------------------------------------------------------------------------
# Lennard-Jones
# --------------------------------------------------------------------------


def lj_potential(r: ArrayLike, rc: float = RC) -> NDArray:
    """U(r) = 4 (r^-12 - r^-6) - U(r_c) for r < r_c, else 0 (shifted)."""
    r = np.asarray(r, dtype=np.float64)

    def u(s):
        s6 = s**-6.0
        return 4.0 * (s6 * s6 - s6)

    return np.where(r < rc, u(np.minimum(r, rc)) - u(rc), 0.0)


def lj_pair_force(r: ArrayLike, rc: float = RC) -> NDArray:
    """Magnitude -dU/dr = 24 (2 r^-13 - r^-7) for r < r_c, else 0.

    Positive means repulsion. Zero at the minimum r = 2^(1/6) ~ 1.12.
    """
    r = np.asarray(r, dtype=np.float64)
    s = np.maximum(r, 1e-12)
    return np.where(r < rc, 24.0 * (2.0 * s**-13.0 - s**-7.0), 0.0)


def _pair_terms(
    X: Array, i: NDArray, j: NDArray, box: float, rc: float
) -> tuple[Array, float]:
    """Forces and energy of the pairs (i, j) under the minimum image rule."""
    d = X[i] - X[j]
    d -= box * np.round(d / box)
    r2 = np.einsum("ij,ij->i", d, d)
    inside = r2 < rc * rc
    d, r2, i, j = d[inside], r2[inside], i[inside], j[inside]
    r = np.sqrt(r2)
    fmag = lj_pair_force(r, rc) / r  # F_i = fmag * (x_i - x_j)
    f = fmag[:, None] * d
    F = np.zeros_like(X)
    np.add.at(F, i, f)
    np.add.at(F, j, -f)  # Newton's third law
    return F, float(np.sum(lj_potential(r, rc)))


def _check_box(X: Array, box: float, rc: float) -> None:
    if box <= 0 or rc <= 0:
        raise ValueError("box and cut-off must be positive")
    if box < 2 * rc:
        raise ValueError(f"the box ({box}) must be at least twice the cut-off ({rc})")


def lennard_jones_forces_naive(
    positions: ArrayLike, box: float, rc: float = RC
) -> tuple[Array, float, int]:
    """Lennard-Jones forces from all N(N - 1)/2 pairs (minimum image).

    Returns:
        (forces (N, 2), potential energy, pair distance evaluations).

    Raises:
        ValueError: on bad shapes or a box smaller than 2 r_c.

    Cost: O(N^2).
    """
    X = _positions(positions)
    _check_box(X, box, rc)
    i, j = np.triu_indices(len(X), k=1)
    F, U = _pair_terms(X, i, j, box, rc)
    return F, U, len(i)


@dataclass(frozen=True, eq=False)
class CellList:
    """Particles sorted into an m x m grid of cells of side box / m >= r_c.

    Attributes:
        m: cells per side.
        cell: cell number (row * m + col) of every particle.
        members: (m^2, capacity) particle indices per cell, -1 padded.
    """

    m: int
    cell: NDArray[np.int64]
    members: NDArray[np.int64]


def linked_cells(positions: ArrayLike, box: float, cutoff: float = RC) -> CellList:
    """Sort the particles into cells of side at least the cut-off.

    Then every interaction partner of a particle lies in its own cell or one
    of the 8 neighbours, so a particle checks a bounded number of others,
    whatever N is (at fixed density).

    Raises:
        ValueError: if the box holds fewer than 3 cells per side.

    Cost: one sort, O(N log N) comparisons (a counting sort would make it
    O(N)), plus the (m^2, capacity) table, which is O(N) at fixed density.
    """
    X = _positions(positions)
    # the factor keeps an exact multiple of the cut-off from rounding down
    m = int(box / cutoff * (1.0 + 1e-12))
    if m < 3:
        raise ValueError(f"need at least 3 cells per side, got {m} (box / cutoff)")
    ij = np.floor((X % box) / (box / m)).astype(np.int64) % m
    cell = ij[:, 1] * m + ij[:, 0]  # row from y, column from x
    order = np.argsort(cell, kind="stable")
    counts = np.bincount(cell, minlength=m * m)
    cap = max(int(counts.max()), 1)
    members = -np.ones((m * m, cap), dtype=np.int64)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    slot = np.arange(len(X)) - np.repeat(start, counts)
    members[cell[order], slot] = order
    return CellList(m, cell, members)


# half of the 8 neighbours plus the cell itself: every pair is visited once
_HALF_SHELL = ((0, 0), (0, 1), (1, -1), (1, 0), (1, 1))


def _cell_pairs(cl: CellList) -> tuple[NDArray, NDArray]:
    """Candidate pairs (i, j) from each cell and its half shell, vectorised."""
    m, M = cl.m, cl.members
    rows, cols = np.divmod(np.arange(m * m), m)
    I_all, J_all = [], []
    for dr, dc in _HALF_SHELL:
        other = ((rows + dr) % m) * m + (cols + dc) % m
        A = M[:, :, None]  # (cells, cap, 1)
        B = M[other][:, None, :]  # (cells, 1, cap)
        valid = (A >= 0) & (B >= 0)
        if (dr, dc) == (0, 0):  # inside one cell: each pair once
            cap = M.shape[1]
            valid &= np.arange(cap)[:, None] < np.arange(cap)[None, :]
        I_all.append(np.broadcast_to(A, valid.shape)[valid])
        J_all.append(np.broadcast_to(B, valid.shape)[valid])
    return np.concatenate(I_all), np.concatenate(J_all)


def lennard_jones_forces_cells(
    positions: ArrayLike, box: float, rc: float = RC
) -> tuple[Array, float, int]:
    """Lennard-Jones forces with linked cells: same result as the naive sum.

    Raises:
        ValueError: as for linked_cells.

    Cost: O(N) distance evaluations at fixed density (counting each pair
    once, the particles in about 4.5 cells per particle instead of
    (N - 1)/2), plus the sort of linked_cells.
    """
    X = _positions(positions)
    _check_box(X, box, rc)
    i, j = _cell_pairs(linked_cells(X, box, rc))
    F, U = _pair_terms(X, i, j, box, rc)
    return F, U, len(i)


@dataclass(frozen=True, eq=False)
class NeighborList:
    """Pairs closer than r_c + skin when the list was built.

    Valid as long as no particle has moved more than skin / 2: until then
    no pair outside the list can have come closer than r_c.
    """

    i: NDArray[np.int64]
    j: NDArray[np.int64]
    reference: Array
    skin: float

    def needs_rebuild(self, positions: ArrayLike, box: float) -> bool:
        d = np.asarray(positions) - self.reference
        d -= box * np.round(d / box)
        return bool(np.max(np.einsum("ij,ij->i", d, d)) > (self.skin / 2) ** 2)


def verlet_neighbor_list(
    positions: ArrayLike, box: float, rc: float = RC, skin: float = 0.3
) -> NeighborList:
    """Build a Verlet list with linked cells of side r_c + skin.

    Raises:
        ValueError: if skin < 0, or as for linked_cells.

    Cost: O(N) distance evaluations at fixed density, plus the sort of
    linked_cells.
    """
    if skin < 0:
        raise ValueError(f"skin must be >= 0, got {skin}")
    X = _positions(positions)
    reach = rc + skin
    i, j = _cell_pairs(linked_cells(X, box, reach))
    d = X[i] - X[j]
    d -= box * np.round(d / box)
    keep = np.einsum("ij,ij->i", d, d) < reach * reach
    return NeighborList(i[keep], j[keep], X.copy(), skin)


def lennard_jones_forces_list(
    positions: ArrayLike, nlist: NeighborList, box: float, rc: float = RC
) -> tuple[Array, float, int]:
    """Lennard-Jones forces from the pairs of a Verlet list.

    Cost: O(list length), no cell search at all.
    """
    X = _positions(positions)
    F, U = _pair_terms(X, nlist.i, nlist.j, box, rc)
    return F, U, len(nlist.i)


# --------------------------------------------------------------------------
# Gravity: direct sum and Barnes-Hut
# --------------------------------------------------------------------------


def _check_masses(X: Array, masses: ArrayLike | None) -> Array:
    m = np.ones(len(X)) if masses is None else np.asarray(masses, dtype=np.float64)
    if m.shape != (len(X),) or np.any(m <= 0):
        raise ValueError("masses must be positive, one per particle")
    return m


def gravity_forces_direct(
    positions: ArrayLike, masses: ArrayLike | None = None, eps: float = 1e-2
) -> tuple[Array, int]:
    """Softened gravity on every particle by direct summation.

    Returns:
        (forces m_i a_i of shape (N, 2), pair interactions N(N - 1)).

    Cost: O(N^2).
    """
    X = _positions(positions)
    m = _check_masses(X, masses)
    d = X[None, :, :] - X[:, None, :]  # x_j - x_i
    r2 = np.einsum("ijk,ijk->ij", d, d) + eps * eps
    np.fill_diagonal(r2, np.inf)
    w = m[None, :] * r2**-1.5
    return m[:, None] * np.einsum("ij,ijk->ik", w, d), len(X) * (len(X) - 1)


@dataclass(frozen=True, eq=False)
class BHTree:
    """A Barnes-Hut quadtree, stored level by level (vectorised).

    Particles are sorted by their Morton index on a 2^depth grid (chapter
    3.1's bit interleaving), so the particles of any cell are one contiguous
    run, and a cell's parent is its code shifted right by two bits.

    Attributes:
        depth: number of the finest level.
        order: particle indices in Morton order.
        codes: per level, the Morton codes of the occupied cells (sorted).
        mass, com: per level, total mass and centre of mass of each cell.
        first, last: per level, the run [first, last) of each cell in order.
    """

    depth: int
    order: NDArray[np.int64]
    codes: list[NDArray[np.int64]]
    mass: list[Array]
    com: list[Array]
    first: list[NDArray[np.int64]]
    last: list[NDArray[np.int64]]


def barnes_hut_tree(
    positions: ArrayLike, masses: ArrayLike | None = None, depth: int | None = None
) -> BHTree:
    """Build the Barnes-Hut tree for particles in the unit square.

    depth defaults to about log4(N) + 1 (at most 12), so that for evenly
    spread particles an occupied finest cell holds about one of them.

    Raises:
        ValueError: for positions outside [0, 1)^2.

    Cost: O(N depth).
    """
    X = _positions(positions)
    if np.any(X < 0) or np.any(X >= 1):
        raise ValueError("Barnes-Hut positions must lie in [0, 1)^2")
    m = _check_masses(X, masses)
    if depth is None:
        depth = int(min(12, np.ceil(np.log(len(X)) / np.log(4)) + 1))
    n = 2**depth
    rc = np.floor(X * n).astype(np.int64)
    code = sfc.morton_index(rc[:, 1], rc[:, 0], depth)
    order = np.argsort(code, kind="stable")
    code, Xs, ms = code[order], X[order], m[order]
    codes, mass, com, first, last = [], [], [], [], []
    for lev in range(depth + 1):
        c = code >> (2 * (depth - lev))
        u, start = np.unique(c, return_index=True)
        stop = np.append(start[1:], len(c))
        cm = np.add.reduceat(ms, start)
        cx = np.add.reduceat(ms[:, None] * Xs, start, axis=0) / cm[:, None]
        codes.append(u)
        mass.append(cm)
        com.append(cx)
        first.append(start)
        last.append(stop)
    return BHTree(depth, order, codes, mass, com, first, last)


def barnes_hut_forces(
    positions: ArrayLike,
    masses: ArrayLike | None = None,
    theta: float = 0.5,
    eps: float = 1e-2,
    tree: BHTree | None = None,
) -> tuple[Array, int]:
    """Softened gravity with the Barnes-Hut approximation.

    Walk the tree from the root for all particles at once: a cell of side s
    at distance d from a particle is accepted as one pseudo-particle (its
    mass at its centre of mass) when s / d < theta and the particle is not
    in it; otherwise it is opened and its children are tested on the next
    level. Cells still open on the finest level are summed particle by
    particle. theta = 0 accepts
    nothing and reproduces direct summation; theta ~ 0.5 is the classical
    choice, with errors of about a percent.

    Returns:
        (forces of shape (N, 2), interactions computed).

    Raises:
        ValueError: if theta < 0, or as for barnes_hut_tree.

    Cost: O(N log N) for theta > 0 and roughly evenly spread particles; the
    depth is fixed, so a cluster inside a few finest cells is summed
    directly, up to O(N^2).
    """
    if theta < 0:
        raise ValueError(f"theta must be >= 0, got {theta}")
    X = _positions(positions)
    m = _check_masses(X, masses)
    T = barnes_hut_tree(X, m) if tree is None else tree
    N = len(X)
    rank = np.empty(N, dtype=np.int64)  # place of every particle in T.order
    rank[T.order] = np.arange(N)
    acc = np.zeros((N, 2))
    count = 0
    # (particle, cell) pairs still to examine, starting at the root
    p = np.arange(N)
    c = np.zeros(N, dtype=np.int64)
    for lev in range(T.depth + 1):
        com, mass = T.com[lev][c], T.mass[lev][c]
        d = com - X[p]
        dist = np.sqrt(np.einsum("ij,ij->i", d, d))
        size = 2.0**-lev
        with np.errstate(divide="ignore"):
            accept = size < theta * dist
        # never the particle's own cell: for theta > 1 / sqrt(2) its centre of
        # mass can be far enough away to pass the test
        accept &= (rank[p] < T.first[lev][c]) | (rank[p] >= T.last[lev][c])
        if np.any(accept):
            r2 = dist[accept] ** 2 + eps * eps
            np.add.at(acc, p[accept], (mass[accept] * r2**-1.5)[:, None] * d[accept])
            count += int(accept.sum())
        p, c = p[~accept], c[~accept]
        if lev == T.depth:
            break
        # open: replace each cell by its occupied children
        child_codes = T.codes[lev + 1]
        lo = np.searchsorted(child_codes, T.codes[lev][c] << 2)
        hi = np.searchsorted(child_codes, (T.codes[lev][c] << 2) + 4)
        k = hi - lo
        p = np.repeat(p, k)
        c = np.repeat(lo, k) + (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k))
    # leaves that stayed open: direct sums with their particles
    lo, hi = T.first[T.depth][c], T.last[T.depth][c]
    k = hi - lo
    pp = np.repeat(p, k)
    q = T.order[
        np.repeat(lo, k) + (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k))
    ]
    keep = pp != q
    pp, q = pp[keep], q[keep]
    d = X[q] - X[pp]
    r2 = np.einsum("ij,ij->i", d, d) + eps * eps
    np.add.at(acc, pp, (m[q] * r2**-1.5)[:, None] * d)
    count += len(pp)
    return m[:, None] * acc, count


# --------------------------------------------------------------------------
# Dynamics
# --------------------------------------------------------------------------


def kinetic_energy(v: ArrayLike) -> float:
    """1/2 sum |v_i|^2 (unit masses)."""
    v = np.asarray(v, dtype=np.float64)
    return 0.5 * float(np.sum(v * v))


def kinetic_temperature(v: ArrayLike) -> float:
    """T = sum |v_i|^2 / (d N) for N particles in d dimensions (unit masses,
    k_B = 1): equipartition, T / 2 per degree of freedom."""
    v = np.asarray(v, dtype=np.float64)
    return float(np.sum(v * v) / v.size)


def berendsen_thermostat(v: ArrayLike, target: float, dt: float, tau: float) -> Array:
    """Rescale velocities by lambda = sqrt(1 + dt/tau (T0/T - 1)).

    Pulls the temperature towards T0 with relaxation time tau (dt much
    smaller than tau). Simple, and stable for dt <= tau (a larger dt
    overshoots and can stop all particles), but it does not produce the
    canonical distribution (the fluctuations are too small); good for
    equilibrating, not for sampling.

    Raises:
        ValueError: if dt, tau or target is not positive.
    """
    if dt <= 0 or tau <= 0 or target <= 0:
        raise ValueError("dt, tau and target must be positive")
    v = np.asarray(v, dtype=np.float64)
    T = kinetic_temperature(v)
    lam = np.sqrt(max(1.0 + dt / tau * (target / T - 1.0), 0.0)) if T > 0 else 1.0
    return v * lam


@dataclass(frozen=True, eq=False)
class MDResult:
    """A molecular dynamics run.

    Attributes:
        t: recorded times.
        positions: positions at those times, shape (len(t), N, 2).
        kinetic, potential: energies at those times.
        force_calls: force evaluations of the whole run.
        pair_evaluations: pair distances computed by those calls.
        rebuilds: neighbour-list builds (0 without a list).
    """

    t: Array
    positions: Array
    kinetic: Array
    potential: Array
    force_calls: int
    pair_evaluations: int
    rebuilds: int

    @property
    def total(self) -> Array:
        return self.kinetic + self.potential


def md_run(
    positions: ArrayLike,
    velocities: ArrayLike,
    box: float,
    dt: float,
    steps: int,
    integrator: Literal["verlet", "rk4"] = "verlet",
    forces: Literal["cells", "naive", "list"] = "cells",
    rc: float = RC,
    skin: float = 0.3,
    record_every: int = 10,
    thermostat: tuple[float, float] | None = None,
) -> MDResult:
    """Lennard-Jones molecular dynamics in a periodic box.

    "verlet" is the velocity form of Stormer-Verlet (one force call per
    step, symplectic); "rk4" is classical Runge-Kutta on (x, v) (four
    calls, not symplectic: its energy drifts). thermostat = (T0, tau)
    applies berendsen_thermostat after every step.

    Raises:
        ValueError: on bad shapes, dt <= 0, steps < 1, or an unknown option.

    Cost: steps force evaluations (verlet) or 4 steps (rk4).
    """
    X = _positions(positions) % box
    V = np.array(velocities, dtype=np.float64)
    if V.shape != X.shape:
        raise ValueError("velocities must have the shape of positions")
    if dt <= 0 or steps < 1 or record_every < 1:
        raise ValueError("need dt > 0, steps >= 1 and record_every >= 1")
    if integrator not in ("verlet", "rk4") or forces not in ("cells", "naive", "list"):
        raise ValueError("unknown integrator or force method")
    calls = pairs = rebuilds = 0
    nlist = None

    def force(Y: Array) -> tuple[Array, float]:
        nonlocal calls, pairs, rebuilds, nlist
        calls += 1
        if forces == "naive":
            F, U, k = lennard_jones_forces_naive(Y, box, rc)
        elif forces == "cells":
            F, U, k = lennard_jones_forces_cells(Y, box, rc)
        else:
            if nlist is None or nlist.needs_rebuild(Y, box):
                nlist = verlet_neighbor_list(Y, box, rc, skin)
                rebuilds += 1
            F, U, k = lennard_jones_forces_list(Y, nlist, box, rc)
        pairs += k
        return F, U

    F, U = force(X)
    ts, xs, ke, pe = [0.0], [X.copy()], [kinetic_energy(V)], [U]
    for n in range(1, steps + 1):
        if integrator == "verlet":
            V = V + 0.5 * dt * F
            X = (X + dt * V) % box
            F, U = force(X)
            V = V + 0.5 * dt * F
        else:
            k1x, (k1v, _) = V, force(X)
            k2x, (k2v, _) = V + 0.5 * dt * k1v, force((X + 0.5 * dt * k1x) % box)
            k3x, (k3v, _) = V + 0.5 * dt * k2v, force((X + 0.5 * dt * k2x) % box)
            k4x, (k4v, _) = V + dt * k3v, force((X + dt * k3x) % box)
            X = (X + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)) % box
            V = V + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            counted = calls, pairs
            F, U = force(X)
            calls, pairs = counted  # the energy is bookkeeping, not a stage
        if thermostat is not None:
            V = berendsen_thermostat(V, thermostat[0], dt, thermostat[1])
        if n % record_every == 0 or n == steps:
            ts.append(n * dt)
            xs.append(X.copy())
            ke.append(kinetic_energy(V))
            pe.append(U)
    return MDResult(np.array(ts), np.array(xs), np.array(ke), np.array(pe),
                    calls, pairs, rebuilds)  # fmt: skip


# --------------------------------------------------------------------------
# Smoothed particle hydrodynamics (SPH)
# --------------------------------------------------------------------------


def _sph_sigma(h: float) -> float:
    return 10.0 / (7.0 * np.pi * h * h)  # 2D normalisation of the cubic spline


def cubic_spline_kernel(r: ArrayLike, h: float) -> NDArray:
    """The 2D cubic spline kernel W(r, h), supported on r < 2h.

    With q = r / h and sigma = 10 / (7 pi h^2):
        W = sigma (1 - 3/2 q^2 + 3/4 q^3)   for 0 <= q < 1,
        W = sigma / 4 (2 - q)^3             for 1 <= q < 2,
        W = 0                               otherwise,
    so that the integral of W over the plane is 1 and W tends to a delta
    function as h -> 0.

    Raises:
        ValueError: if h <= 0.
    """
    if h <= 0:
        raise ValueError(f"smoothing length h must be positive, got {h}")
    q = np.abs(np.asarray(r, dtype=np.float64)) / h
    inner = 1.0 - 1.5 * q**2 + 0.75 * q**3
    outer = 0.25 * np.maximum(2.0 - q, 0.0) ** 3
    return _sph_sigma(h) * np.where(q < 1.0, inner, outer)


def cubic_spline_gradient(r: ArrayLike, h: float) -> NDArray:
    """dW/dr of the cubic spline kernel (<= 0); the gradient with respect to
    x_i is dW/dr (x_i - x_j) / r.

    Raises:
        ValueError: if h <= 0.
    """
    if h <= 0:
        raise ValueError(f"smoothing length h must be positive, got {h}")
    q = np.abs(np.asarray(r, dtype=np.float64)) / h
    inner = -3.0 * q + 2.25 * q**2
    outer = -0.75 * np.maximum(2.0 - q, 0.0) ** 2
    return _sph_sigma(h) / h * np.where(q < 1.0, inner, outer)


def _sph_pairs(
    X: Array, h: float, box: float | None
) -> tuple[NDArray, NDArray, Array, Array]:
    """All pairs i < j closer than 2h: (i, j, x_i - x_j, r), via linked cells.

    With a box the domain is periodic (minimum image). Without one the
    particles are shifted into a cell box with room to spare and the raw
    distances are used, so the periodic wrap of the cell grid only produces
    candidates that are discarded.
    """
    reach = 2.0 * h
    if box is None:
        Y = X - X.min(axis=0)
        cbox = max(float(Y.max()) + 1.01 * reach, 3.0 * reach)
        i, j = _cell_pairs(linked_cells(Y, cbox, reach))
        d = X[i] - X[j]
    else:
        if box < 3.0 * reach:
            raise ValueError(f"the box ({box}) must hold at least 3 kernel supports")
        i, j = _cell_pairs(linked_cells(X, box, reach))
        d = X[i] - X[j]
        d -= box * np.round(d / box)
    r = np.sqrt(np.einsum("ij,ij->i", d, d))
    keep = r < reach
    return i[keep], j[keep], d[keep], r[keep]


def _sph_masses(X: Array, m: ArrayLike) -> Array:
    M = np.asarray(m, dtype=np.float64)
    if M.ndim > 1 or (M.ndim == 1 and M.shape != (len(X),)):
        raise ValueError("masses m must be a scalar or one per particle")
    M = np.broadcast_to(M, (len(X),)).copy()
    if np.any(M <= 0):
        raise ValueError("masses m must be positive")
    return M


def sph_density(
    x: ArrayLike, m: ArrayLike, h: float, box: float | None = None
) -> Array:
    """Summation density rho_i = sum_j m_j W(|x_i - x_j|, h), self included.

    m is one mass for all particles or one per particle. With box the
    domain is the periodic square [0, box)^2; without, it is open.

    Raises:
        ValueError: on bad shapes, h <= 0, non-positive masses, or a
            periodic box narrower than 3 kernel supports (6h).

    Cost: O(N) at fixed particles per kernel support (linked cells).
    """
    X = _positions(x)
    if h <= 0:
        raise ValueError(f"smoothing length h must be positive, got {h}")
    M = _sph_masses(X, m)
    i, j, _, r = _sph_pairs(X, h, box)
    w = cubic_spline_kernel(r, h)
    rho = M * cubic_spline_kernel(0.0, h)
    rho += np.bincount(i, M[j] * w, minlength=len(X))
    rho += np.bincount(j, M[i] * w, minlength=len(X))
    return rho


def tait_pressure(
    rho: ArrayLike, rho0: float, c0: float, gamma: float = 7.0
) -> NDArray:
    """Weakly compressible equation of state p = B ((rho / rho0)^gamma - 1).

    B = rho0 c0^2 / gamma makes c0 the speed of sound at rest. Choosing c0
    about ten times the fastest flow speed keeps density changes near 1 %
    (they scale like Mach^2): nearly incompressible, with explicit steps.

    Raises:
        ValueError: if rho0, c0 or gamma is not positive.
    """
    if rho0 <= 0 or c0 <= 0 or gamma <= 0:
        raise ValueError("rho0, c0 and gamma must be positive")
    rho = np.asarray(rho, dtype=np.float64)
    return rho0 * c0 * c0 / gamma * ((rho / rho0) ** gamma - 1.0)


def sph_forces(
    x: ArrayLike,
    v: ArrayLike,
    m: ArrayLike,
    h: float,
    rho0: float,
    c0: float,
    alpha: float = 0.1,
    gravity: tuple[float, float] = (0.0, 0.0),
    box: float | None = None,
    fixed: ArrayLike | None = None,
    clip_pressure: bool = False,
) -> tuple[Array, Array, Array]:
    """Accelerations of a weakly compressible SPH fluid.

    Density by summation, pressure by tait_pressure, and the symmetric
    momentum equation with Monaghan's artificial viscosity:

        dv_i/dt = - sum_j m_j (p_i/rho_i^2 + p_j/rho_j^2 + Pi_ij) grad_i W_ij + g,
        Pi_ij   = - alpha c0 mu_ij / rho_ij   if v_ij . x_ij < 0, else 0,
        mu_ij   = h v_ij . x_ij / (|x_ij|^2 + 0.01 h^2),

    rho_ij the mean density. Each pair term is antisymmetric, so the
    internal forces conserve total momentum exactly (in round-off).
    Particles marked in fixed (walls) take part in density and pressure
    but get zero acceleration. clip_pressure sets negative pressures to 0,
    which stops the density deficit at a free surface from pulling
    particles together.

    Returns:
        (accelerations (N, 2), densities (N,), pressures (N,)).

    Raises:
        ValueError: on bad shapes (x, v, m or fixed), alpha < 0, or as for
            sph_density and tait_pressure.

    Cost: O(N) at fixed particles per kernel support.
    """
    X = _positions(x)
    V = np.array(v, dtype=np.float64)
    if V.shape != X.shape:
        raise ValueError("velocities v must have the shape of positions x")
    if h <= 0:
        raise ValueError(f"smoothing length h must be positive, got {h}")
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    mask = None
    if fixed is not None:
        mask = np.array(fixed, dtype=bool)
        if mask.shape != (len(X),):
            raise ValueError("fixed must be a boolean mask with one entry per particle")
    M = _sph_masses(X, m)
    i, j, d, r = _sph_pairs(X, h, box)
    w = cubic_spline_kernel(r, h)
    rho = M * cubic_spline_kernel(0.0, h)
    rho += np.bincount(i, M[j] * w, minlength=len(X))
    rho += np.bincount(j, M[i] * w, minlength=len(X))
    p = tait_pressure(rho, rho0, c0)
    if clip_pressure:
        p = np.maximum(p, 0.0)
    vd = np.einsum("ij,ij->i", V[i] - V[j], d)
    mu = h * vd / (r * r + 0.01 * h * h)
    visc = np.where(vd < 0, -alpha * c0 * mu / (0.5 * (rho[i] + rho[j])), 0.0)
    s = p[i] / rho[i] ** 2 + p[j] / rho[j] ** 2 + visc
    gw = cubic_spline_gradient(r, h) / np.maximum(r, 1e-12 * h)
    f = (s * gw)[:, None] * d  # pair term without the masses
    A = np.zeros_like(X)
    for k in range(2):
        A[:, k] -= np.bincount(i, M[j] * f[:, k], minlength=len(X))
        A[:, k] += np.bincount(j, M[i] * f[:, k], minlength=len(X))
    A += np.asarray(gravity, dtype=np.float64)
    if mask is not None:
        A[mask] = 0.0
    return A, rho, p


@dataclass(frozen=True, eq=False)
class DamBreakResult:
    """A 2D SPH dam break (units: column width a = 1, g = 1, rho0 = 1).

    Attributes:
        t: recorded times.
        positions: fluid positions at those times, shape (len(t), N, 2).
        walls: positions of the fixed wall particles, shape (Nw, 2).
        front: leading edge (largest x) of the fluid at those times.
        kinetic, potential: kinetic and gravitational energy of the fluid.
        max_compression: max(rho) / rho0 - 1 over the fluid per recorded
            time (weak compressibility keeps it near Mach^2, about 1 %;
            the density deficit at free surfaces is not counted).
        h, dt: smoothing length and time step.
    """

    t: Array
    positions: Array
    walls: Array
    front: Array
    kinetic: Array
    potential: Array
    max_compression: Array
    h: float
    dt: float


def dam_break(
    nx: int = 10,
    height: float = 2.0,
    tank: float = 4.0,
    t_end: float = 2.0,
    alpha: float = 0.1,
    record_every: int = 20,
) -> DamBreakResult:
    """Collapse of a water column of width 1 and the given height in a tank.

    The column fills [0, 1] x [0, height] at the left of an open tank of
    the given width, with three layers of fixed wall particles on the
    bottom and on both sides (nx fluid particles per unit length, h = 1.3
    dx). The fluid is weakly compressible with c0 = 10 sqrt(g height),
    integrated with velocity Verlet at dt = 0.2 h / c0 and clipped
    negative pressures. The front then runs along the floor at a speed of
    order sqrt(g height), below the shallow-water (Ritter) bound
    2 sqrt(g height).

    Raises:
        ValueError: if nx < 4, height <= 0, tank <= 1, t_end <= 0 or
            record_every < 1.

    Cost: t_end / dt SPH force evaluations, each O(N) with N about
    nx^2 height fluid particles.
    """
    if nx < 4 or height <= 0 or tank <= 1 or t_end <= 0 or record_every < 1:
        raise ValueError(
            "need nx >= 4, height > 0, tank > 1, t_end > 0, record_every >= 1"
        )
    g = 1.0
    dx = 1.0 / nx
    h = 1.3 * dx
    ny = max(int(round(height * nx)), 1)
    gx, gy = np.meshgrid((np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dx)
    fluid = np.column_stack([gx.ravel(), gy.ravel()])
    # three layers of wall particles: floor, left and right walls
    n_tank = int(round(tank / dx))
    wall_top = 1.5 * height
    layers = (np.arange(3) + 0.5) * dx
    xs = (np.arange(-3, n_tank + 3) + 0.5) * dx
    floor = np.array([[xx, -yy] for yy in layers for xx in xs])
    ys = (np.arange(int(round(wall_top / dx))) + 0.5) * dx
    left = np.array([[-xx, yy] for xx in layers for yy in ys])
    right = np.array([[tank + xx, yy] for xx in layers for yy in ys])
    walls = np.vstack([floor, left, right])
    X = np.vstack([fluid, walls])
    nf = len(fluid)
    fixed = np.arange(len(X)) >= nf
    V = np.zeros_like(X)
    m = dx * dx  # rho0 = 1
    c0 = 10.0 * np.sqrt(g * height)
    dt = 0.2 * h / c0
    steps = int(np.ceil(t_end / dt))

    def acc(Y: Array, U: Array) -> tuple[Array, Array]:
        A, rho, _ = sph_forces(Y, U, m, h, 1.0, c0, alpha, (0.0, -g),
                               fixed=fixed, clip_pressure=True)  # fmt: skip
        return A, rho

    def record(n: int, rho: Array) -> None:
        F, U = X[:nf], V[:nf]
        ts.append(n * dt)
        xs_rec.append(F.copy())
        front.append(float(F[:, 0].max()))
        ke.append(0.5 * m * float(np.sum(U * U)))
        pe.append(m * g * float(F[:, 1].sum()))
        rerr.append(float(rho[:nf].max()) - 1.0)

    ts, xs_rec, front, ke, pe, rerr = [], [], [], [], [], []
    A, rho = acc(X, V)
    record(0, rho)
    for n in range(1, steps + 1):
        V = V + 0.5 * dt * A
        X = X + dt * V
        A, rho = acc(X, V)
        V = V + 0.5 * dt * A
        if n % record_every == 0 or n == steps:
            record(n, rho)
    return DamBreakResult(
        np.array(ts), np.array(xs_rec), walls, np.array(front),
        np.array(ke), np.array(pe), np.array(rerr), h, dt,
    )  # fmt: skip
