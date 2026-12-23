"""Chapter 2.4: modelling and simulation.

A model is a set of assumptions you can test. The same question can be put
to very different models: how traffic jams form is a question for a
cellular automaton (cars as cells), a PDE (cars as a density, chapter 2.3)
or a queue (cars waiting at a light), and each answers a different part of
it. This module collects small, classical models of each kind:

- continuous models (ODEs): logistic growth, predator and prey, epidemics,
  with the stability of their equilibria from the Jacobian;
- control: a PID controller closing the loop around a plant;
- traffic: the Nagel-Schreckenberg automaton and its fundamental diagram,
  next to the macroscopic LWR model of chapter 2.3;
- discrete events: an event queue and the M/M/1 queue, checked against
  queueing theory, and shortest-processing-time scheduling;
- decisions under uncertainty: expected value and minimax regret;
- crowds: the Helbing social force model, pedestrians as particles that
  want to reach a goal and repel each other and the walls, and the
  evacuation of a room through a door.

Contents:
    population models   logistic, logistic_exact, lotka_volterra,
                        lv_invariant, lv_symplectic, sir, sir_r0
    equilibria          linearize, classify_equilibrium
    control             pid_simulate, PIDResult
    traffic             nagel_schreckenberg, TrafficRun, fundamental_diagram,
                        lwr_simulate
    discrete events     EventQueue, mm1_simulate, MM1Result, mm1_theory,
                        scheduling_spt
    decisions           expected_value_decision, minimax_regret
    crowds              SocialForceParams, social_force_accel, social_force,
                        CrowdRun, room_with_door, evacuation, evacuation_time

Conventions:
    - Right-hand sides have the signature f(t, y) of numprog.part1.ch05_odes.ode.
    - Every function that samples takes rng: np.random.Generator | int = 0.
    - Crowds use SI units (m, s, kg, N); positions and velocities are
      (n, 2) arrays, walls are (m, 2, 2) line segments.
"""

import heapq
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch05_odes import ode
from numprog.part2.ch15_finite_volumes import conservation as cl

Array = NDArray[np.float64]
RHS = Callable[[float, Array], Array]


# --------------------------------------------------------------------------
# Population models
# --------------------------------------------------------------------------


def logistic(r: float, K: float) -> RHS:
    """y' = r y (1 - y / K): growth rate r, carrying capacity K.

    Raises:
        ValueError: unless K > 0.
    """
    if K <= 0:
        raise ValueError(f"K must be positive, got {K}")
    return lambda t, y: r * y * (1 - y / K)


def logistic_exact(t: ArrayLike, y0: float, r: float, K: float) -> Array:
    """Closed-form solution K y0 / (y0 + (K - y0) exp(-r t))."""
    t = np.asarray(t, dtype=np.float64)
    return K * y0 / (y0 + (K - y0) * np.exp(-r * t))


def lotka_volterra(a: float, b: float, c: float, d: float) -> RHS:
    """Prey x and predators y: x' = a x - b x y, y' = c x y - d y.

    Prey grow without predators (a), are eaten (b x y); predators starve
    without prey (d) and grow by eating (c x y). For a, b, c, d > 0 the
    equilibrium with both species is (d / c, a / b), and every other orbit
    with x, y > 0 is closed (lv_invariant is constant). The origin is a
    second equilibrium, a saddle.
    """
    return lambda t, z: np.array(
        [a * z[0] - b * z[0] * z[1], c * z[0] * z[1] - d * z[1]]
    )


def lv_invariant(z: ArrayLike, a: float, b: float, c: float, d: float) -> Array:
    """V = c x - d ln x + b y - a ln y, conserved along Lotka-Volterra orbits.

    z has shape (..., 2); the result has the leading shape.
    """
    z = np.asarray(z, dtype=np.float64)
    x, y = z[..., 0], z[..., 1]
    return c * x - d * np.log(x) + b * y - a * np.log(y)


def lv_symplectic(
    z0: ArrayLike, a: float, b: float, c: float, d: float, dt: float, steps: int
) -> Array:
    """Lotka-Volterra with a symplectic (Stormer-Verlet type) splitting.

    In logarithms u = ln x, v = ln y the system is Hamiltonian with the
    separable H(u, v) = c e^u - d u + b e^v - a v (u' = -dH/dv,
    v' = dH/du), so the leapfrog of chapter 5 applies: half a step in u,
    a full step in v, half a step in u. If dt is small enough for the orbit,
    lv_invariant does not drift but oscillates in a narrow band of width
    O(dt^2), so the orbit stays closed to that accuracy, where explicit Euler
    spirals outwards. Large steps on large orbits still blow up.

    Returns:
        states (x, y), shape (steps + 1, 2).

    Raises:
        ValueError: unless x0, y0 > 0, dt > 0 and steps >= 1.
    """
    z0 = np.asarray(z0, dtype=np.float64)
    if np.any(z0 <= 0) or dt <= 0 or steps < 1:
        raise ValueError("need positive populations, dt > 0 and steps >= 1")
    u, v = np.log(z0)
    out = np.empty((steps + 1, 2))
    out[0] = z0
    for n in range(1, steps + 1):
        u += 0.5 * dt * (a - b * math.exp(v))
        v += dt * (c * math.exp(u) - d)
        u += 0.5 * dt * (a - b * math.exp(v))
        out[n] = (math.exp(u), math.exp(v))
    return out


def sir(beta: float, gamma: float) -> RHS:
    """Susceptible, infected, recovered fractions: S' = -beta S I,
    I' = beta S I - gamma I, R' = gamma I. S + I + R stays 1."""
    return lambda t, z: np.array(
        [-beta * z[0] * z[1], beta * z[0] * z[1] - gamma * z[1], gamma * z[1]]
    )


def sir_r0(beta: float, gamma: float) -> float:
    """Basic reproduction number R0 = beta / gamma: an epidemic grows iff
    R0 S(0) > 1 (each case infects more than one other)."""
    return beta / gamma


# --------------------------------------------------------------------------
# Equilibria
# --------------------------------------------------------------------------


def linearize(f: RHS, y_star: ArrayLike) -> Array:
    """Jacobian of f at an equilibrium y*, with chapter 5's numerical_jacobian.

    Near y*, the deviation e = y - y* follows e' = J e to first order: the
    eigenvalues of J decide whether the equilibrium attracts or repels,
    unless one of them has zero real part (a centre of the linear model can
    be stable or unstable in the full system).
    """
    return ode.numerical_jacobian(f, 0.0, np.asarray(y_star, dtype=np.float64))


def classify_equilibrium(J: ArrayLike, tol: float = 1e-9) -> tuple[str, NDArray]:
    """Type of a planar equilibrium from its 2 x 2 Jacobian.

    With trace tau and determinant delta the eigenvalues are
    (tau +- sqrt(tau^2 - 4 delta)) / 2:

        delta < 0                    saddle (real, opposite signs)
        tau^2 >= 4 delta, delta > 0  node, stable if tau < 0
        tau^2 <  4 delta, tau != 0   focus (spiral), stable if tau < 0
        tau = 0, delta > 0           centre (closed orbits in the linear model)
        delta = 0                    degenerate (an eigenvalue is 0)

    "= 0" means below tol relative to the entries of J, so the type does not
    depend on the unit of time.

    Returns:
        (name, eigenvalues).

    Raises:
        ValueError: unless J is 2 x 2.
    """
    J = np.asarray(J, dtype=np.float64)
    if J.shape != (2, 2):
        raise ValueError(f"J must be 2 x 2, got {J.shape}")
    tau, delta = J[0, 0] + J[1, 1], J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
    disc = tau * tau - 4 * delta
    root = np.sqrt(complex(disc))
    eig = np.array([(tau + root) / 2, (tau - root) / 2])
    scale = float(np.abs(J).max())
    if abs(delta) <= tol * scale**2:
        return "degenerate", eig
    if delta < 0:
        return "saddle", eig
    if disc >= -tol * scale**2:
        return ("stable node" if tau < 0 else "unstable node"), eig
    if abs(tau) <= tol * scale:
        return "centre", eig
    return ("stable focus" if tau < 0 else "unstable focus"), eig


# --------------------------------------------------------------------------
# Control
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PIDResult:
    """A closed-loop run: time, plant output y, control input u."""

    t: Array
    y: Array
    u: Array

    def overshoot(self, setpoint: float = 1.0) -> float:
        """Largest excess over the set point, relative to it.

        Raises:
            ValueError: if setpoint is 0.
        """
        if setpoint == 0:
            raise ValueError("the set point must not be 0 for a relative overshoot")
        return max(0.0, float(((self.y - setpoint) / setpoint).max()))

    def settling_time(self, setpoint: float = 1.0, band: float = 0.02) -> float:
        """First time after which |y - r| stays within band |r|."""
        outside = np.abs(self.y - setpoint) > band * abs(setpoint)
        idx = np.nonzero(outside)[0]
        if len(idx) == 0:
            return 0.0
        return float(self.t[idx[-1] + 1]) if idx[-1] + 1 < len(self.t) else math.inf


def pid_simulate(
    Kp: float,
    Ki: float = 0.0,
    Kd: float = 0.0,
    plant: Literal["first", "second"] = "first",
    setpoint: float = 1.0,
    T: float = 10.0,
    dt: float = 1e-3,
    tau: float = 1.0,
    zeta: float = 0.2,
    omega: float = 2.0,
) -> PIDResult:
    """Close a PID loop around a first- or second-order plant.

        first order    tau y' = -y + u
        second order   y'' + 2 zeta omega y' + omega^2 y = omega^2 u

    with u = Kp e + Ki integral(e) + Kd de/dt, e = setpoint - y. The
    derivative acts on -y instead of e, so a jump of the set point causes no
    spike ("derivative on measurement"). Proportional control alone leaves
    a steady-state error (1 / (1 + Kp) of the set point); the integral term
    removes it as long as the loop stays stable (always for the first-order
    plant with Ki > 0, for the second-order one if
    Ki < (2 zeta omega + omega^2 Kd) (1 + Kp)); the derivative term damps
    oscillations.

    Steps of size dt update the integral first, then y' (second-order
    plant), then y, each from the newest values (semi-implicit Euler). For
    the first-order plant u contains y' itself: the two equations are solved
    for y', and without integral term the step is explicit Euler.

    Raises:
        ValueError: for an unknown plant or dt <= 0, T <= 0.

    Cost: T / dt steps.
    """
    if plant not in ("first", "second") or dt <= 0 or T <= 0:
        raise ValueError("unknown plant, or dt / T not positive")
    n = int(round(T / dt))
    t = np.arange(n + 1) * dt
    y = np.zeros(n + 1)
    u = np.zeros(n + 1)
    integral, yd = 0.0, 0.0  # yd = y' for the second-order plant
    for k in range(n):
        e = setpoint - y[k]
        integral += e * dt
        pi = Kp * e + Ki * integral
        # first order: tau y' = -y + pi - Kd y' solved for y'
        dy = yd if plant == "second" else (pi - y[k]) / (tau + Kd)
        u[k] = pi - Kd * dy
        if plant == "first":
            y[k + 1] = y[k] + dt * (-y[k] + u[k]) / tau
        else:
            yd += dt * (omega**2 * (u[k] - y[k]) - 2 * zeta * omega * yd)
            y[k + 1] = y[k] + dt * yd
    u[n] = u[n - 1]
    return PIDResult(t, y, u)


# --------------------------------------------------------------------------
# Traffic
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TrafficRun:
    """Space-time record of the Nagel-Schreckenberg automaton.

    Attributes:
        speeds: (steps + 1, L) speed in each cell, -1 where it is empty.
        flux: cars passing a point per time step, averaged over the road,
            for every step.
    """

    speeds: NDArray[np.int64]
    flux: Array

    @property
    def density(self) -> float:
        return float(np.mean(self.speeds[0] >= 0))


def nagel_schreckenberg(
    L: int,
    density: float,
    vmax: int = 5,
    p_slow: float = 0.3,
    steps: int = 200,
    rng: np.random.Generator | int = 0,
) -> TrafficRun:
    """The Nagel-Schreckenberg cellular automaton on a ring road of L cells.

    Every car, all at once each step: (1) accelerate by 1 up to vmax,
    (2) brake to the gap to the car ahead, (3) with probability p_slow slow
    down by 1 (dawdling), (4) move. Rule 3 alone creates the jams that
    appear "from nowhere" and travel backwards.

    Raises:
        ValueError: unless 0 < density <= 1, vmax >= 1, 0 <= p_slow <= 1.

    Cost: O(steps * (L + n log n)) time for n = density * L cars, which are
    sorted again in every step, and O(steps * L) memory for the record.
    """
    if not 0 < density <= 1 or vmax < 1 or not 0 <= p_slow <= 1 or L < 2:
        raise ValueError("need 0 < density <= 1, vmax >= 1, 0 <= p_slow <= 1, L >= 2")
    g = np.random.default_rng(rng)
    n = max(1, int(round(density * L)))
    x = np.sort(g.choice(L, n, replace=False))
    v = np.zeros(n, dtype=np.int64)
    speeds = -np.ones((steps + 1, L), dtype=np.int64)
    speeds[0, x] = v
    flux = np.zeros(steps)
    for s in range(steps):
        gap = (np.roll(x, -1) - x - 1) % L
        if n == 1:
            gap = np.array([L - 1])
        v = np.minimum(v + 1, vmax)
        v = np.minimum(v, gap)
        dawdle = g.random(n) < p_slow
        v = np.where(dawdle, np.maximum(v - 1, 0), v)
        x = (x + v) % L
        order = np.argsort(x)
        x, v = x[order], v[order]
        speeds[s + 1, x] = v
        flux[s] = v.sum() / L
    return TrafficRun(speeds, flux)


def fundamental_diagram(
    densities: ArrayLike,
    L: int = 400,
    vmax: int = 5,
    p_slow: float = 0.3,
    steps: int = 400,
    warmup: int = 200,
    rng: np.random.Generator | int = 0,
) -> Array:
    """Mean flux (cars per step) against density, after a warm-up.

    Cost: one automaton run per density.
    """
    g = np.random.default_rng(rng)
    out = []
    for rho in np.asarray(densities, dtype=np.float64):
        run = nagel_schreckenberg(L, float(rho), vmax, p_slow, steps + warmup, g)
        out.append(run.flux[warmup:].mean())
    return np.array(out)


def lwr_simulate(
    rho0: ArrayLike, length: float, times: ArrayLike, v_max: float = 1.0
) -> cl.FVResult:
    """The macroscopic LWR model on a ring road: chapter 2.3's Godunov scheme.

    Density instead of cars, f = v_max rho (1 - rho): the continuum view of
    the same road, deterministic, with jams as shocks.
    """
    rho0 = np.asarray(rho0, dtype=np.float64)
    dx = length / len(rho0)
    return cl.fv_solve(rho0, dx, list(np.asarray(times, float)), cl.lwr_traffic(v_max))


# --------------------------------------------------------------------------
# Discrete-event simulation
# --------------------------------------------------------------------------


@dataclass(order=True)
class _Event:
    time: float
    seq: int
    kind: str = field(compare=False)
    data: object = field(compare=False, default=None)


class EventQueue:
    """A future-event list: a binary heap ordered by time (ties: FIFO).

    Discrete-event simulation jumps from event to event instead of
    stepping time: nothing happens in between, so nothing is computed.
    push and pop cost O(log n).
    """

    def __init__(self) -> None:
        self._heap: list[_Event] = []
        self._seq = 0

    def push(self, time: float, kind: str, data: object = None) -> None:
        heapq.heappush(self._heap, _Event(time, self._seq, kind, data))
        self._seq += 1

    def pop(self) -> tuple[float, str, object]:
        e = heapq.heappop(self._heap)
        return e.time, e.kind, e.data

    def __len__(self) -> int:
        return len(self._heap)


@dataclass(frozen=True)
class MM1Result:
    """Measured M/M/1 statistics.

    Attributes:
        L: time-average number of customers in the system.
        W: mean time a customer spends in the system.
        utilization: fraction of time the server is busy.
        served: customers served.
    """

    L: float
    W: float
    utilization: float
    served: int


def mm1_theory(lam: float, mu: float) -> tuple[float, float, float]:
    """(rho, L, W) of the M/M/1 queue: rho = lam/mu, L = rho/(1 - rho),
    W = L / lam (Little's law).

    Raises:
        ValueError: unless 0 < lam < mu (else the queue grows forever).
    """
    if not 0 < lam < mu:
        raise ValueError("need 0 < lam < mu for a stable queue")
    rho = lam / mu
    L = rho / (1 - rho)
    return rho, L, L / lam


def mm1_simulate(
    lam: float, mu: float, n: int = 10_000, rng: np.random.Generator | int = 0
) -> MM1Result:
    """Simulate a single-server queue with Poisson arrivals and exponential service.

    Two event kinds, arrival and departure, on an EventQueue; the area
    under the number-in-system curve gives L, the sojourn times give W.

    Raises:
        ValueError: unless lam, mu > 0 and n >= 1.

    Cost: O(n max(1, lam / mu)) on average: the event heap never holds more
    than two events.
    """
    if lam <= 0 or mu <= 0 or n < 1:
        raise ValueError("need lam, mu > 0 and n >= 1")
    g = np.random.default_rng(rng)
    q = EventQueue()
    q.push(g.exponential(1 / lam), "arrival")
    waiting: deque[float] = deque()  # arrival times of customers in the system
    t_last = area = busy = 0.0
    served, sojourn, arrivals = 0, 0.0, 0
    while served < n:
        t, kind, _ = q.pop()
        area += len(waiting) * (t - t_last)
        if waiting:
            busy += t - t_last
        t_last = t
        if kind == "arrival":
            waiting.append(t)
            arrivals += 1
            if len(waiting) == 1:
                q.push(t + g.exponential(1 / mu), "departure")
            q.push(t + g.exponential(1 / lam), "arrival")
        else:
            sojourn += t - waiting.popleft()
            served += 1
            if waiting:
                q.push(t + g.exponential(1 / mu), "departure")
    return MM1Result(area / t_last, sojourn / served, busy / t_last, served)


def scheduling_spt(processing_times: ArrayLike) -> tuple[NDArray, Array, float]:
    """Shortest processing time first on one machine.

    Ordering jobs by duration minimises the mean completion (flow) time:
    every job delays all jobs behind it, so the short ones go first
    (an exchange argument).

    Returns:
        (order, completion times in that order, mean completion time).
    """
    p = np.asarray(processing_times, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    done = np.cumsum(p[order])
    return order, done, float(done.mean())


# --------------------------------------------------------------------------
# Decisions under uncertainty
# --------------------------------------------------------------------------


def _payoff(payoff: ArrayLike) -> Array:
    P = np.asarray(payoff, dtype=np.float64)
    if P.ndim != 2 or min(P.shape) < 1:
        raise ValueError("payoff must be an (actions x states) matrix")
    return P


def expected_value_decision(
    payoff: ArrayLike, probabilities: ArrayLike
) -> tuple[int, Array]:
    """Choose the action with the largest expected payoff.

    Returns:
        (best action, expected payoff of every action).

    Raises:
        ValueError: if the probabilities do not fit or do not sum to 1.
    """
    P = _payoff(payoff)
    q = np.asarray(probabilities, dtype=np.float64)
    if q.shape != (P.shape[1],) or np.any(q < 0) or abs(q.sum() - 1) > 1e-12:
        raise ValueError("probabilities must be one per state, >= 0, summing to 1")
    ev = P @ q
    return int(np.argmax(ev)), ev


def minimax_regret(payoff: ArrayLike) -> tuple[int, Array]:
    """Choose the action whose worst regret is smallest (Savage).

    Regret = best payoff possible in that state minus what the action
    gets. Needs no probabilities: it is a decision rule for when nobody can
    say how likely the states are.

    Returns:
        (best action, regret matrix).
    """
    P = _payoff(payoff)
    R = P.max(axis=0) - P
    return int(np.argmin(R.max(axis=1))), R


# --------------------------------------------------------------------------
# Crowd dynamics: the social force model
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SocialForceParams:
    """Parameters of the Helbing social force model (SI units).

    Each pedestrian of mass m wants to walk at speed v0 towards its goal and
    adapts its velocity within the relaxation time tau. Others and walls
    push it away by A exp((r - d) / B) (personal space, range B). Once two
    bodies touch (overlap r - d > 0) a body force k (r - d) and a sliding
    friction kappa (r - d) dv_t act as well.

    Attributes:
        v0: desired speed [m/s]. Raising it models panic ("faster is
            slower" at a narrow door).
        tau: relaxation time [s].
        mass: m [kg].
        radius: body radius r_i [m] when social_force gets no radii.
        A: strength of the social repulsion [N].
        B: its range [m].
        k: body compression constant [kg/s^2].
        kappa: sliding friction constant [kg/(m s)].
        goal_radius: an agent within this distance of its goal leaves [m].
    """

    v0: float = 1.2
    tau: float = 0.5
    mass: float = 80.0
    radius: float = 0.25
    A: float = 2000.0
    B: float = 0.08
    k: float = 1.2e5
    kappa: float = 2.4e5
    goal_radius: float = 0.2

    def __post_init__(self) -> None:
        for name in ("v0", "tau", "mass", "radius", "B", "goal_radius"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        for name in ("A", "k", "kappa"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")


@dataclass(frozen=True, eq=False)
class CrowdRun:
    """Record of a social force simulation (every record_every steps).

    Attributes:
        t: (F,) recorded times.
        x: (F, n, 2) positions; an agent that left stays where it left.
        v: (F, n, 2) velocities, zero after leaving.
        active: (F, n) True while the agent is still walking.
        exit_time: (n,) time each agent left, inf if it never did.
        radii: (n,) body radii.
        walls: (m, 2, 2) wall segments [[x0, y0], [x1, y1]].
        diverged: True if the integration blew up (a non-finite state or a
            speed above 5 times the largest of v0 and the initial speeds);
            the record then ends at that step.
    """

    t: Array
    x: Array
    v: Array
    active: NDArray[np.bool_]
    exit_time: Array
    radii: Array
    walls: Array
    diverged: bool = False

    @property
    def finished(self) -> bool:
        """True if every agent left before the end of the run."""
        return not self.diverged and bool(np.all(np.isfinite(self.exit_time)))

    @property
    def evacuation_time(self) -> float:
        """Time the last agent left: inf if some never did, nan if the run
        diverged (so a blow-up cannot pass for a slow evacuation)."""
        if self.diverged:
            return math.nan
        return float(self.exit_time.max()) if self.exit_time.size else 0.0


Goals = ArrayLike | Callable[[Array], Array]


def _walls(walls: ArrayLike | None) -> Array:
    if walls is None or np.size(walls) == 0:
        return np.zeros((0, 2, 2))
    W = np.array(walls, dtype=np.float64)
    if W.ndim != 3 or W.shape[1:] != (2, 2) or not np.all(np.isfinite(W)):
        raise ValueError("walls must be finite segments of shape (m, 2, 2)")
    if np.any(np.linalg.norm(W[:, 1] - W[:, 0], axis=1) == 0):
        raise ValueError("walls must not contain zero-length segments")
    return W


def _tangent(n: Array) -> Array:
    return np.stack([-n[..., 1], n[..., 0]], axis=-1)


def social_force_accel(
    x: ArrayLike,
    v: ArrayLike,
    targets: ArrayLike,
    walls: ArrayLike | None,
    radii: ArrayLike,
    params: SocialForceParams,
) -> Array:
    """Acceleration dv/dt of every agent in the social force model.

    a_i = (v0 e_i - v_i) / tau + sum_j f_ij / m + sum_W f_iW / m, where e_i
    is the unit vector towards targets[i]. With d_ij the centre distance,
    n_ij the unit vector from j to i, t_ij its normal and r_ij = r_i + r_j,

        f_ij = (A exp((r_ij - d_ij) / B) + k g(r_ij - d_ij)) n_ij
               + kappa g(r_ij - d_ij) ((v_j - v_i) . t_ij) t_ij,

    with g(s) = max(s, 0); walls act the same way through the closest point
    of each segment (with v_j = 0). The pair forces are computed for all
    pairs at once from (n, n, 2) difference arrays.

    Raises:
        ValueError: if the shapes do not fit.

    Cost: O(n^2 + n m) flops and memory for n agents and m walls.
    """
    x = np.asarray(x, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    g = np.asarray(targets, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)
    n = len(x)
    if x.shape != (n, 2) or v.shape != (n, 2) or g.shape != (n, 2) or r.shape != (n,):
        raise ValueError("x, v, targets must be (n, 2) and radii (n,)")
    W = _walls(walls)
    p = params
    e = g - x
    dist_goal = np.linalg.norm(e, axis=1, keepdims=True)
    e = np.divide(e, dist_goal, out=np.zeros_like(e), where=dist_goal > 0)
    acc = (p.v0 * e - v) / p.tau
    if n > 1:
        dx = x[:, None, :] - x[None, :, :]
        d = np.linalg.norm(dx, axis=2)
        np.fill_diagonal(d, np.inf)
        nij = dx / np.maximum(d, 1e-12)[:, :, None]
        rij = r[:, None] + r[None, :]
        overlap = np.maximum(rij - d, 0.0)
        push = p.A * np.exp((rij - d) / p.B) + p.k * overlap
        tij = _tangent(nij)
        dvt = np.einsum("ijk,ijk->ij", v[None, :, :] - v[:, None, :], tij)
        f = push[:, :, None] * nij + (p.kappa * overlap * dvt)[:, :, None] * tij
        acc += f.sum(axis=1) / p.mass
    if len(W):
        a, b = W[:, 0], W[:, 1]
        ab = b - a
        s = np.einsum("imk,mk->im", x[:, None, :] - a[None], ab) / np.sum(ab * ab, 1)
        q = a[None] + np.clip(s, 0.0, 1.0)[:, :, None] * ab[None]
        dw = x[:, None, :] - q
        d = np.linalg.norm(dw, axis=2)
        nw = dw / np.maximum(d, 1e-12)[:, :, None]
        overlap = np.maximum(r[:, None] - d, 0.0)
        push = p.A * np.exp((r[:, None] - d) / p.B) + p.k * overlap
        tw = _tangent(nw)
        vt = np.einsum("ik,imk->im", v, tw)
        f = push[:, :, None] * nw - (p.kappa * overlap * vt)[:, :, None] * tw
        acc += f.sum(axis=1) / p.mass
    return acc


_STABLE_H_RHO = 2.0
"""dt * rho kept below this by social_force(adaptive=True); RK4 is stable on
the negative real axis to -2.79 and on the imaginary axis to 2.83."""


def _stiffness_bound(x: Array, W: Array, r: Array, p: SocialForceParams) -> float:
    """Estimate rho of the spectral radius of the social force Jacobian, from
    its springs and dampers.

    Per agent, Omega_i sums the spring constants (A e^{s/B} / B + k [s > 0]
    + push / d) / m of its contacts and C_i = 1/tau + sum kappa g(s) / m the
    damping rates of the friction; pair terms count twice (both agents move,
    as in Gershgorin's theorem). A damped oscillator with these constants
    has |lambda| <= sqrt(Omega) + C, and rho is the largest over agents.
    Not included are the change of direction of the drive, v0 / (tau |g - x|)
    per agent, which matters only close to a goal, and the derivative of the
    friction with respect to the positions.
    """
    n = len(x)
    om = np.zeros(n)
    c = np.full(n, 1.0 / p.tau)
    if n > 1:
        d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        s = r[:, None] + r[None, :] - d
        rep = p.A * np.exp(s / p.B)
        spring = rep / p.B + p.k * (s > 0) + (rep + p.k * np.maximum(s, 0.0)) / d
        om += 2 * spring.sum(axis=1) / p.mass
        c += 2 * p.kappa * np.maximum(s, 0.0).sum(axis=1) / p.mass
    if len(W):
        a, b = W[:, 0], W[:, 1]
        ab = b - a
        t = np.einsum("imk,mk->im", x[:, None, :] - a[None], ab) / np.sum(ab * ab, 1)
        q = a[None] + np.clip(t, 0.0, 1.0)[:, :, None] * ab[None]
        d = np.maximum(np.linalg.norm(x[:, None, :] - q, axis=2), 1e-12)
        s = r[:, None] - d
        rep = p.A * np.exp(s / p.B)
        spring = rep / p.B + p.k * (s > 0) + (rep + p.k * np.maximum(s, 0.0)) / d
        om += spring.sum(axis=1) / p.mass
        c += p.kappa * np.maximum(s, 0.0).sum(axis=1) / p.mass
    return float(np.max(np.sqrt(om) + c))


def social_force(
    x: ArrayLike,
    v: ArrayLike,
    goals: Goals,
    walls: ArrayLike | None = None,
    params: SocialForceParams | None = None,
    dt: float = 0.02,
    steps: int = 1000,
    *,
    radii: ArrayLike | None = None,
    leave: Callable[[Array], NDArray[np.bool_]] | None = None,
    method: ode.ButcherTableau = ode.RK4,
    record_every: int = 1,
    adaptive: bool = False,
) -> CrowdRun:
    """Simulate pedestrians with the Helbing social force model.

    The state (positions, velocities) of the walking agents is advanced
    with an explicit Runge-Kutta method of chapter 5 (RK4 by default);
    the accelerations come from social_force_accel. After every step,
    agents that reached their goal (or satisfy leave) are taken out: they
    stop, exert no force and get an exit time.

    Args:
        x, v: (n, 2) initial positions and velocities (copied).
        goals: a point (2,), one point per agent (n, 2), or a function
            goals(x) -> (n, 2) of the current positions (e.g. the nearest
            point of a door).
        walls: (m, 2, 2) wall segments, or None for open space.
        params: model parameters, SocialForceParams() by default.
        dt: time step. Two agents pressed together by s = r_ij - d_ij
            form a spring with omega^2 = 2 (A e^{s/B} / (m B) + k / m) (the
            curvature of the repulsion plus the body force) and, once
            they overlap, a tangential damper of rate 2 kappa s / m. The
            factor 2 is there because both move; against a wall it is 1.
            At contact (s = 0) RK4 is stable for dt below about 2.8 / omega,
            0.047 s for the defaults; a crowd pressed together has larger
            s and many contacts, and the friction rate then limits dt
            first. The default 0.02 is enough for walking speeds
            v0 ~ 1.2 m/s; use adaptive=True when the crowd pushes hard.
        steps: number of time steps.
        radii: (n,) body radii, params.radius for all by default.
        leave: optional mask function leave(x) -> (n,) bool; by default an
            agent leaves within params.goal_radius of its goal.
        method: explicit Butcher tableau, e.g. ode.RK4, ode.HEUN.
        record_every: store every k-th step (and the last one).
        adaptive: split every step into ceil(dt rho / 2) equal substeps,
            with rho an estimate of the spectral radius of the Jacobian
            (from the springs and friction of the contacts, see dt), so that
            dt rho <= 2 stays inside the RK4 stability region. The time
            grid, exits and records stay on multiples of dt.

    A run that blows up (non-finite state, or a speed above 5 times the
    largest of v0 and the initial speeds) stops there and returns a record
    with diverged = True.

    Raises:
        ValueError: for bad shapes, dt <= 0, steps < 0, record_every < 1,
            non-positive radii or an implicit method.

    Cost: steps * s evaluations of social_force_accel, i.e.
        O(steps * s * (n^2 + n m)) flops for an s-stage method; with
        adaptive=True one O(n^2 + n m) stiffness estimate per step plus the
        substeps it asks for.
    """
    p = SocialForceParams() if params is None else params
    x0 = np.array(x, dtype=np.float64)
    v0 = np.array(v, dtype=np.float64)
    n = len(x0)
    if x0.shape != (n, 2) or v0.shape != (n, 2):
        raise ValueError("x and v must both have shape (n, 2)")
    if not dt > 0 or steps < 0 or record_every < 1:
        raise ValueError("need dt > 0, steps >= 0 and record_every >= 1")
    r = np.full(n, p.radius) if radii is None else np.array(radii, dtype=np.float64)
    if r.shape != (n,) or np.any(r <= 0):
        raise ValueError("radii must be (n,) and positive")
    W = _walls(walls)
    if callable(goals):
        goal_of = goals
    else:
        G = np.array(goals, dtype=np.float64)
        if G.shape == (2,):
            G = np.tile(G, (n, 1))
        if G.shape != (n, 2):
            raise ValueError("goals must be (2,), (n, 2) or a function of x")
        goal_of = lambda X: G  # noqa: E731
    step = ode.explicit_rk(method)

    def done(X: Array, targets: Array) -> NDArray[np.bool_]:
        if leave is not None:
            return np.asarray(leave(X), dtype=bool)
        return np.linalg.norm(targets - X, axis=1) < p.goal_radius

    X, V = x0.copy(), v0.copy()
    v_cap = 5.0 * max(p.v0, float(np.max(np.linalg.norm(v0, axis=1), initial=0.0)))
    diverged = False
    active = np.ones(n, dtype=bool)
    exit_time = np.full(n, np.inf)
    frames = [k for k in range(0, steps + 1, record_every)]
    if frames[-1] != steps:
        frames.append(steps)
    F = len(frames)
    T, Xs, Vs = np.empty(F), np.empty((F, n, 2)), np.empty((F, n, 2))
    As = np.empty((F, n), dtype=bool)
    T[0], Xs[0], Vs[0], As[0] = 0.0, X, V, active
    rec = 1
    for k in range(1, steps + 1):
        idx = np.flatnonzero(active)
        if idx.size:
            m = idx.size
            r_a = r[idx]

            def rhs(
                t: float, y: Array, idx: NDArray = idx, m: int = m, r_a: Array = r_a
            ) -> Array:
                xa, va = y[: 2 * m].reshape(m, 2), y[2 * m :].reshape(m, 2)
                tg = np.asarray(goal_of(_put(X, idx, xa)), dtype=np.float64)[idx]
                acc = social_force_accel(xa, va, tg, W, r_a, p)
                return np.concatenate([va.ravel(), acc.ravel()])

            y = np.concatenate([X[idx].ravel(), V[idx].ravel()])
            subs = 1
            if adaptive:
                rho = _stiffness_bound(X[idx], W, r_a, p)
                subs = max(1, math.ceil(dt * rho / _STABLE_H_RHO))
            h = dt / subs
            with np.errstate(over="ignore", invalid="ignore"):
                for j in range(subs):
                    y = step(rhs, (k - 1) * dt + j * h, y, h)
            X[idx] = y[: 2 * m].reshape(m, 2)
            V[idx] = y[2 * m :].reshape(m, 2)
            speed = np.linalg.norm(V[idx], axis=1)
            if not (np.all(np.isfinite(y)) and np.all(speed <= v_cap)):
                diverged = True
                T[rec], Xs[rec], Vs[rec], As[rec] = k * dt, X, V, active
                T, Xs, Vs, As = (a[: rec + 1] for a in (T, Xs, Vs, As))
                break
            out = done(X, np.asarray(goal_of(X), dtype=np.float64)) & active
            exit_time[out] = k * dt
            V[out] = 0.0
            active &= ~out
        if rec < F and frames[rec] == k:
            T[rec], Xs[rec], Vs[rec], As[rec] = k * dt, X, V, active
            rec += 1
        if not active.any() and rec < F:
            T[rec:] = np.array(frames[rec:]) * dt
            Xs[rec:], Vs[rec:], As[rec:] = X, V, active
            break
    return CrowdRun(T, Xs, Vs, As, exit_time, r, W, diverged)


def _put(X: Array, idx: NDArray, xa: Array) -> Array:
    Y = X.copy()
    Y[idx] = xa
    return Y


def room_with_door(
    width: float = 6.0, height: float = 6.0, door: float = 1.0
) -> tuple[Array, Array]:
    """Walls of a rectangular room [0, width] x [0, height] with one door.

    The door is a gap of the given width in the middle of the right wall
    (x = width).

    Returns:
        (walls, door_ends): walls (5, 2, 2) segments, door_ends (2, 2)
        the lower and upper end of the gap.

    Raises:
        ValueError: unless width, height > 0 and 0 < door < height.
    """
    if not (width > 0 and height > 0 and 0 < door < height):
        raise ValueError("need width, height > 0 and 0 < door < height")
    lo, hi = (height - door) / 2, (height + door) / 2
    walls = np.array(
        [
            [[0, 0], [width, 0]],
            [[0, height], [width, height]],
            [[0, 0], [0, height]],
            [[width, 0], [width, lo]],
            [[width, hi], [width, height]],
        ],
        dtype=np.float64,
    )
    return walls, np.array([[width, lo], [width, hi]])


def evacuation(
    n_agents: int = 50,
    door: float = 1.0,
    width: float = 6.0,
    height: float = 6.0,
    params: SocialForceParams | None = None,
    dt: float | None = None,
    t_max: float = 120.0,
    radius_range: tuple[float, float] = (0.25, 0.3),
    rng: np.random.Generator | int = 0,
    record_every: int = 5,
) -> CrowdRun:
    """Evacuate n agents from room_with_door through its door.

    Agents start at rest on random cells of a grid of spacing 2 r_max + 0.1
    inside the room, with radii uniform in radius_range (unequal sizes keep
    the arches at the door from locking for ever). Inside the room each one
    heads for the nearest point of the door (kept r_max from its edges),
    pushed 1 m outside; an agent leaves once it is 0.5 m past the wall.

    A higher desired speed presses the crowd deeper into the stiff contact
    forces. The default step is dt = min(0.02, 0.025 / v0), and every step
    is split further where the contacts need it (social_force with
    adaptive=True), so pressed crowds stay stable; a run that blows up
    anyway is flagged (CrowdRun.diverged, evacuation_time nan).

    Raises:
        ValueError: for n_agents < 1, more agents than grid cells, a door
            narrower than 2 r_max, or a bad radius_range or room.

    Cost: one social_force run of about t_max / dt RK4 steps (more where
        the contacts force substeps), each O(n^2) flops; it stops as soon
        as the room is empty.
    """
    p = SocialForceParams() if params is None else params
    walls, ends = room_with_door(width, height, door)
    r_min, r_max = radius_range
    if not 0 < r_min <= r_max:
        raise ValueError("radius_range must satisfy 0 < r_min <= r_max")
    if door <= 2 * r_max:
        raise ValueError(f"door must be wider than 2 r_max = {2 * r_max}, got {door}")
    if n_agents < 1:
        raise ValueError(f"n_agents must be >= 1, got {n_agents}")
    h = 2 * r_max + 0.1
    cx = np.arange(h / 2 + 0.05, width - h / 2, h)
    cy = np.arange(h / 2 + 0.05, height - h / 2, h)
    cells = np.array([(a, b) for a in cx for b in cy])
    if n_agents > len(cells):
        raise ValueError(f"at most {len(cells)} agents fit, got n_agents={n_agents}")
    g = np.random.default_rng(rng)
    x = cells[g.choice(len(cells), n_agents, replace=False)]
    x = x + g.uniform(-0.04, 0.04, x.shape)
    radii = g.uniform(r_min, r_max, n_agents)
    lo, hi = ends[0, 1] + r_max, ends[1, 1] - r_max

    def goals(X: Array) -> Array:
        return np.column_stack([np.full(len(X), width + 1.0), np.clip(X[:, 1], lo, hi)])

    if dt is None:
        dt = min(0.02, 0.025 / p.v0)
    steps = int(math.ceil(t_max / dt))
    return social_force(
        x,
        np.zeros_like(x),
        goals,
        walls,
        p,
        dt,
        steps,
        radii=radii,
        leave=lambda X: X[:, 0] > width + 0.5,
        record_every=record_every,
        adaptive=True,
    )


def evacuation_time(n_agents: int = 50, door: float = 1.0, **kwargs) -> float:
    """Time until the last of n_agents has left the room: inf if not by
    t_max, nan if the simulation diverged.

    Takes the keyword arguments of evacuation (width, height, params, dt,
    t_max, radius_range, rng).

    Raises:
        ValueError: as evacuation.

    Cost: as evacuation.
    """
    kwargs.setdefault("record_every", 10**9)
    return evacuation(n_agents, door, **kwargs).evacuation_time
