"""Chapter 5: named test problems for ODE solvers.

A new integrator is judged on a handful of classic problems, each chosen
because it breaks a particular kind of method.

- Robertson's chemical kinetics has rate constants from 0.04 to 3e7: the
  textbook stiff problem. An explicit method needs steps of about 1e-3 for
  ever, an implicit one walks to t = 40 in a few hundred steps. The three
  concentrations always add up to 1, a linear invariant that every
  Runge-Kutta and multistep method keeps exactly.
- The van der Pol oscillator with large mu relaxes slowly along a curve and
  then jumps. Its Jacobian has an eigenvalue of size about mu on the slow
  part, so an explicit method needs a number of steps proportional to mu,
  while an implicit method's steps follow the solution, not mu.
- The Kepler problem (a planet around a sun) and the pendulum are
  Hamiltonian: energy is conserved, and for Kepler also the angular
  momentum. A symplectic method (Stormer-Verlet) keeps the energy error
  bounded for very long times; an explicit Runge-Kutta method such as RK4
  lets it drift. (Implicit Gauss-Legendre Runge-Kutta methods are
  symplectic too.)

Every problem comes with its Jacobian, so implicit methods can use Newton's
method without finite differences, and where a closed form exists with the
exact solution: Kepler's equation for the orbit, Jacobi's elliptic functions
for the pendulum.

Contents:
    container       ODEProblem (unpacks as f, jac, y0, t_span, reference)
    stiff           robertson, van_der_pol
    Hamiltonian     kepler, pendulum
    closed forms    kepler_anomaly (Kepler's equation by Newton),
                    jacobi_sn_cn (Jacobi elliptic functions by the AGM)

Conventions:
    - f(t, y) and jac(t, y) follow ode.py: y is a 1-D float array, f returns
      shape (d,), jac shape (d, d).
    - reference(t) returns the exact solution at the times t, shape
      (len(t), d) (or (d,) for a scalar t); it is None when there is no
      closed form (Robertson, van der Pol): compare with a fine-step or
      library solution instead.
    - invariants maps a name to a function of the states Y (shape (..., d))
      that is constant along exact solutions.
    - Hamiltonian problems store y = [q, p] (positions, then momenta, unit
      mass) and give the acceleration accel(q) for ode.stormer_verlet.
    - Time is scaled so that the constants are 1: G M = 1 and semi-major
      axis 1 for Kepler (period 2 pi), g / L = 1 for the pendulum.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from math import isfinite, pi, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]

__all__ = [
    "ODEProblem",
    "jacobi_sn_cn",
    "kepler",
    "kepler_anomaly",
    "pendulum",
    "robertson",
    "van_der_pol",
]


@dataclass(frozen=True, eq=False)
class ODEProblem:
    """An initial value problem y' = f(t, y), y(t0) = y0, with extras.

    Unpacks like the tuple (f, jac, y0, t_span, reference):

        f, jac, y0, t_span, reference = robertson()

    Attributes:
        name: short description.
        f: right-hand side f(t, y).
        jac: its Jacobian df/dy(t, y), shape (d, d).
        y0: initial value (a fresh copy is returned by every access).
        t_span: (t0, t1).
        reference: exact solution reference(t), or None.
        invariants: name -> conserved quantity as a function of Y (..., d).
        accel: acceleration a(q) of a separable Hamiltonian problem
            (q'' = a(q), y = [q, q']), or None.
    """

    name: str
    f: Callable[[float, Array], Array]
    jac: Callable[[float, Array], Array]
    _y0: Array = field(repr=False)
    t_span: tuple[float, float]
    reference: Callable[[ArrayLike], Array] | None = field(default=None, repr=False)
    invariants: dict[str, Callable[[ArrayLike], Array]] = field(
        default_factory=dict, repr=False
    )
    accel: Callable[[Array], Array] | None = field(default=None, repr=False)

    @property
    def y0(self) -> Array:
        return self._y0.copy()

    @property
    def dim(self) -> int:
        return self._y0.size

    def __iter__(self) -> Iterator:
        return iter((self.f, self.jac, self.y0, self.t_span, self.reference))


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not (isfinite(value) and value > 0):
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return value


def _rows(Y: ArrayLike, d: int) -> Array:
    Y = np.asarray(Y, dtype=np.float64)
    if Y.shape[-1:] != (d,):
        raise ValueError(f"states must have last dimension {d}, got shape {Y.shape}")
    return Y


# --------------------------------------------------------------------------
# stiff problems
# --------------------------------------------------------------------------


def robertson(t_end: float = 40.0) -> ODEProblem:
    """Robertson's chemical reaction A -> B, B + B -> C + B, B + C -> A + C.

        y1' = -0.04 y1 + 1e4 y2 y3
        y2' =  0.04 y1 - 1e4 y2 y3 - 3e7 y2^2
        y3' =                        3e7 y2^2,      y(0) = (1, 0, 0).

    The intermediate y2 rises within a few thousandths of a time unit to a
    peak of about 3.65e-5 and then follows the slow reactions; the Jacobian
    has an eigenvalue of size 1e3 to 1e4 from then on, so explicit methods
    need dt of about 1e-3 or less on the whole interval. The rows of the
    right-hand side add up to zero, so y1 + y2 + y3 = 1 (invariant "mass").

    Args:
        t_end: end of the interval (classically 40, or up to 1e11).

    Raises:
        ValueError: if t_end is not positive.
    """
    t_end = _positive(t_end, "t_end")

    def f(t: float, y: Array) -> Array:
        y1, y2, y3 = y
        r1, r2, r3 = 0.04 * y1, 1e4 * y2 * y3, 3e7 * y2 * y2
        return np.array([-r1 + r2, r1 - r2 - r3, r3])

    def jac(t: float, y: Array) -> Array:
        y1, y2, y3 = y
        return np.array(
            [
                [-0.04, 1e4 * y3, 1e4 * y2],
                [0.04, -1e4 * y3 - 6e7 * y2, -1e4 * y2],
                [0.0, 6e7 * y2, 0.0],
            ]
        )

    return ODEProblem(
        name="Robertson",
        f=f,
        jac=jac,
        _y0=np.array([1.0, 0.0, 0.0]),
        t_span=(0.0, t_end),
        invariants={"mass": lambda Y: _rows(Y, 3).sum(axis=-1)},
    )


def van_der_pol(mu: float = 1e3, t_end: float = 2.0) -> ODEProblem:
    """The van der Pol oscillator in its stiff (time-scaled) form.

        y1' = y2,   y2' = mu ((1 - y1^2) y2 - y1),   y(0) = (2, -2/3).

    This is x'' - nu (1 - x^2) x' + x = 0 with nu = sqrt(mu), with time
    divided by nu so that the period stays near 3 - 2 ln 2 = 1.61 however
    large mu is. For large mu the solution creeps along the slow curve
    y2 = y1 / (1 - y1^2) (y0 lies on it) and jumps when |y1| reaches 1, in
    a time of order 1/mu. On the slow curve df/dy has the eigenvalue
    -mu (y1^2 - 1), so an explicit method needs steps of size O(1/mu): its
    step count grows like mu, whereas the solution itself, and the steps of
    an implicit method, hardly change.

    Args:
        mu: stiffness parameter (> 0).
        t_end: end of the interval (default 2; for large mu a little over one
            period).

    Raises:
        ValueError: if mu or t_end is not positive.
    """
    mu = _positive(mu, "mu")
    t_end = _positive(t_end, "t_end")

    def f(t: float, y: Array) -> Array:
        return np.array([y[1], mu * ((1.0 - y[0] ** 2) * y[1] - y[0])])

    def jac(t: float, y: Array) -> Array:
        return np.array(
            [[0.0, 1.0], [-mu * (2.0 * y[0] * y[1] + 1.0), mu * (1.0 - y[0] ** 2)]]
        )

    return ODEProblem(
        name=f"van der Pol (mu = {mu:g})",
        f=f,
        jac=jac,
        _y0=np.array([2.0, -2.0 / 3.0]),
        t_span=(0.0, t_end),
    )


# --------------------------------------------------------------------------
# closed forms: Kepler's equation and Jacobi elliptic functions
# --------------------------------------------------------------------------


def kepler_anomaly(M: ArrayLike, e: float, tol: float = 1e-15) -> Array:
    """Solve Kepler's equation E - e sin E = M for the eccentric anomaly E.

    Newton's method on g(E) = E - e sin E - M, g' = 1 - e cos E >= 1 - e,
    started from Danby's guess E0 = M + 0.85 e sign(sin M), which converges
    for every M and every e < 1 not too close to 1 (it is tested up to
    e = 0.999). M is reduced to [-pi, pi) first and the multiple of 2 pi
    added back. An entry stops (and is not updated again) as soon as its
    Newton correction is below tol (1 + |E|), its residual |g(E)| is at
    rounding level, or the corrections stop shrinking: near e = 1 and
    E = 0 the derivative g' is tiny, so rounding in g makes the last
    corrections wobble above tol forever.

    Args:
        M: mean anomaly (any shape).
        e: eccentricity, 0 <= e < 1.
        tol: relative size of the Newton correction that counts as converged.

    Raises:
        ValueError: if e is not in [0, 1).
        RuntimeError: if Newton has not converged after 50 iterations.

    Cost: a few (usually < 6) Newton iterations per entry of M.
    """
    e = float(e)
    if not (0.0 <= e < 1.0):
        raise ValueError(f"e must satisfy 0 <= e < 1, got {e!r}")
    M = np.asarray(M, dtype=np.float64)
    turns = np.floor((M + pi) / (2.0 * pi))
    m = M - 2.0 * pi * turns
    E = m + 0.85 * e * np.sign(np.sin(m))
    active = np.ones(E.shape, dtype=bool)
    step_prev = np.full(E.shape, np.inf)
    eps = np.finfo(np.float64).eps
    for _ in range(50):
        g = E - e * np.sin(E) - m
        dE = g / (1.0 - e * np.cos(E))
        step = np.abs(dE)
        done = np.abs(g) <= 4.0 * eps * (np.abs(E) + np.abs(m))
        E = np.where(active & ~done, E - dE, E)
        done |= step <= tol * (1.0 + np.abs(E))
        # stagnation: the correction no longer shrinks at rounding level
        done |= (step >= step_prev) & (step <= 1e-8 * (1.0 + np.abs(E)))
        active &= ~done
        step_prev = step
        if not np.any(active):
            return E + 2.0 * pi * turns
    raise RuntimeError("Kepler's equation: Newton did not converge")


def jacobi_sn_cn(
    u: ArrayLike, m: float, *, m1: float | None = None
) -> tuple[Array, Array, float]:
    """Jacobi elliptic functions sn(u | m), cn(u | m) and K(m) by the AGM.

    The arithmetic-geometric mean a_{n+1} = (a_n + b_n) / 2,
    b_{n+1} = sqrt(a_n b_n), c_{n+1} = (a_n - b_n) / 2 with
    a_0 = 1, b_0 = sqrt(1 - m), c_0 = sqrt(m) converges quadratically. With
    N steps, phi_N = 2^N a_N u and the backward recursion
    phi_{n-1} = (phi_n + arcsin(c_n / a_n sin phi_n)) / 2 give the amplitude
    phi_0 = am(u), so sn = sin phi_0 and cn = cos phi_0. The complete
    elliptic integral is K(m) = pi / (2 a_N).

    For m near 1, b_0 = sqrt(1 - m) loses all digits of 1 - m that m
    cannot hold, and K grows like ln(4 / b_0), so K is off by about
    eps / (1 - m). Pass the complement m1 = 1 - m, computed accurately
    (for the pendulum cos^2(theta0 / 2)), to start from b_0 = sqrt(m1).

    Args:
        u: argument (any shape).
        m: parameter m = k^2, 0 <= m < 1 (m = 1 is allowed when m1 > 0 is
            given, since m may round to 1).
        m1: the complement 1 - m (keyword only; default 1 - m).

    Raises:
        ValueError: if m is not in [0, 1), or m1 is not in (0, 1] or does
            not match 1 - m to within 1e-12.

    Cost: a few AGM steps, then that many arcsines per entry of u. The
    count grows slowly as m -> 1: 5 steps for m = 0.5, 7 for
    1 - m = 1e-4, 9 for 1 - m = 1e-15 and, with m1 given, 13 for
    m1 = 1e-300.
    """
    m = float(m)
    if m1 is None:
        if not (0.0 <= m < 1.0):
            raise ValueError(f"m must satisfy 0 <= m < 1, got {m!r}")
        m1 = 1.0 - m
    else:
        m1 = float(m1)
        if not (0.0 <= m <= 1.0):
            raise ValueError(f"m must satisfy 0 <= m <= 1, got {m!r}")
        if not (0.0 < m1 <= 1.0 and abs(m + m1 - 1.0) <= 1e-12):
            raise ValueError(f"m1 must be 1 - m = {1.0 - m!r} in (0, 1], got {m1!r}")
    u = np.asarray(u, dtype=np.float64)
    a, b, c = [1.0], sqrt(m1), [sqrt(m)]
    while abs(c[-1]) > 1e-16 * a[-1] and len(a) < 40:
        a_n = a[-1]
        a.append(0.5 * (a_n + b))
        c.append(0.5 * (a_n - b))
        b = sqrt(a_n * b)
    n = len(a) - 1
    phi = 2.0**n * a[n] * u
    for j in range(n, 0, -1):
        phi = 0.5 * (phi + np.arcsin(c[j] / a[j] * np.sin(phi)))
    return np.sin(phi), np.cos(phi), pi / (2.0 * a[n])


# --------------------------------------------------------------------------
# Hamiltonian problems
# --------------------------------------------------------------------------


def kepler(e: float = 0.5, periods: float = 1.0) -> ODEProblem:
    """The Kepler two-body problem q'' = -q / |q|^3 in the plane.

    y = (q1, q2, p1, p2), started at the pericentre:
    q(0) = (1 - e, 0), p(0) = (0, sqrt((1 + e) / (1 - e))). The orbit is an
    ellipse with semi-major axis 1, eccentricity e and period 2 pi. Conserved:

        energy            H = |p|^2 / 2 - 1 / |q|  (= -1/2),
        angular_momentum  L = q1 p2 - q2 p1        (= sqrt(1 - e^2)).

    The exact solution follows from the eccentric anomaly E(t)
    (kepler_anomaly with M = t):
    q = (cos E - e, sqrt(1 - e^2) sin E),
    p = (-sin E, sqrt(1 - e^2) cos E) / (1 - e cos E).
    Near the pericentre the planet is fastest, so large e needs small steps.

    Args:
        e: eccentricity, 0 <= e < 1.
        periods: length of the interval in orbits (t1 = 2 pi periods).

    Raises:
        ValueError: if e is not in [0, 1) or periods is not positive.
    """
    e = float(e)
    if not (0.0 <= e < 1.0):
        raise ValueError(f"e must satisfy 0 <= e < 1, got {e!r}")
    periods = _positive(periods, "periods")
    # not 1 - e*e, which cancels for e near 1; 1 - e is exact for e >= 1/2
    s = sqrt((1.0 - e) * (1.0 + e))

    def accel(q: Array) -> Array:
        return -q / np.dot(q, q) ** 1.5

    def f(t: float, y: Array) -> Array:
        return np.concatenate([y[2:], accel(y[:2])])

    def jac(t: float, y: Array) -> Array:
        q = y[:2]
        r2 = float(np.dot(q, q))
        J = np.zeros((4, 4))
        J[:2, 2:] = np.eye(2)
        J[2:, :2] = (3.0 * np.outer(q, q) / r2 - np.eye(2)) / r2**1.5
        return J

    def reference(t: ArrayLike) -> Array:
        E = kepler_anomaly(t, e)
        cosE, sinE = np.cos(E), np.sin(E)
        w = 1.0 - e * cosE
        return np.stack([cosE - e, s * sinE, -sinE / w, s * cosE / w], axis=-1)

    def energy(Y: ArrayLike) -> Array:
        Y = _rows(Y, 4)
        r = np.hypot(Y[..., 0], Y[..., 1])
        return 0.5 * (Y[..., 2] ** 2 + Y[..., 3] ** 2) - 1.0 / r

    def angular_momentum(Y: ArrayLike) -> Array:
        Y = _rows(Y, 4)
        return Y[..., 0] * Y[..., 3] - Y[..., 1] * Y[..., 2]

    return ODEProblem(
        name=f"Kepler (e = {e:g})",
        f=f,
        jac=jac,
        _y0=np.array([1.0 - e, 0.0, 0.0, sqrt((1.0 + e) / (1.0 - e))]),
        t_span=(0.0, 2.0 * pi * periods),
        reference=reference,
        invariants={"energy": energy, "angular_momentum": angular_momentum},
        accel=accel,
    )


def pendulum(theta0: float = 2.0, periods: float = 1.0) -> ODEProblem:
    """The mathematical pendulum theta'' = -sin(theta), released at rest.

    y = (theta, omega), y(0) = (theta0, 0). Conserved:
    energy H = omega^2 / 2 - cos(theta). With k = sin(theta0 / 2) and
    m = k^2 the exact solution is

        theta(t) = 2 arcsin(k sn(t + K | m)),   omega(t) = 2 k cn(t + K | m),

    and the period is 4 K(m): 2 pi for small swings, growing without bound
    as theta0 -> pi (the pendulum takes ever longer near the top). K is
    computed from the complement 1 - m = cos^2(theta0 / 2), so the period
    stays accurate even when m rounds to 1.

    Args:
        theta0: amplitude, 0 < theta0 < pi.
        periods: length of the interval in swings (t1 = 4 K(m) periods).

    Raises:
        ValueError: if theta0 is not in (0, pi) or periods is not positive.
    """
    theta0 = float(theta0)
    if not (0.0 < theta0 < pi):
        raise ValueError(f"theta0 must satisfy 0 < theta0 < pi, got {theta0!r}")
    periods = _positive(periods, "periods")
    k = np.sin(0.5 * theta0)
    m = float(k * k)
    m1 = float(np.cos(0.5 * theta0) ** 2)
    K = jacobi_sn_cn(0.0, m, m1=m1)[2]

    def accel(q: Array) -> Array:
        return -np.sin(q)

    def f(t: float, y: Array) -> Array:
        return np.array([y[1], -np.sin(y[0])])

    def jac(t: float, y: Array) -> Array:
        return np.array([[0.0, 1.0], [-np.cos(y[0]), 0.0]])

    def reference(t: ArrayLike) -> Array:
        sn, cn, _ = jacobi_sn_cn(np.asarray(t, dtype=np.float64) + K, m, m1=m1)
        return np.stack([2.0 * np.arcsin(k * sn), 2.0 * k * cn], axis=-1)

    def energy(Y: ArrayLike) -> Array:
        Y = _rows(Y, 2)
        return 0.5 * Y[..., 1] ** 2 - np.cos(Y[..., 0])

    return ODEProblem(
        name=f"pendulum (theta0 = {theta0:g})",
        f=f,
        jac=jac,
        _y0=np.array([theta0, 0.0]),
        t_span=(0.0, 4.0 * K * periods),
        reference=reference,
        invariants={"energy": energy},
        accel=accel,
    )
