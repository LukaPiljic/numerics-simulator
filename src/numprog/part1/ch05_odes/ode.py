"""Chapter 5: ordinary differential equations.

An initial value problem y' = f(t, y), y(t0) = y0 is solved step by step on a
time grid t0 < t1 < ... < tN. A one-step method of order p makes a local
error O(dt^(p+1)) per step, which adds up to a global error O(dt^p), provided
the method is stable: consistency + stability => convergence.

Two words need a convention. The local error of a step is measured here as
the one-step error |u(t_{k+1}) - y_{k+1}| against the exact solution u
through (t_k, y_k), of order dt^(p+1). Some texts divide it by dt (the
defect of the difference quotient, of order dt^p); both say "order p". The
global error is max_k |y_k - y(t_k)| over the grid; the error at the end
point alone is a common, weaker variant with the same order. "Stable" here
means zero-stable (errors stay bounded as dt -> 0 on a fixed interval). The
two-step midpoint rule is zero-stable and converges in Dahlquist's sense;
its blow-up at a fixed dt as k -> infinity is weak instability (see
midpoint_rule).

Contents:
    driver              integrate (any one-step method, vector-valued y)
    Runge-Kutta         ButcherTableau, EULER, HEUN, RK4, explicit_rk
    adaptive            BOGACKI_SHAMPINE, DORMAND_PRINCE (embedded pairs),
                        adaptive_rk (step-size control), AdaptiveSolution
    multistep           adams_bashforth2, midpoint_rule (two-step, weakly stable),
                        adams_bashforth_coefficients, adams_bashforth (k steps)
    implicit            implicit_euler (linear systems y' = A y + g(t)),
                        implicit_euler_newton (nonlinear, Newton per step,
                        exact or finite-difference Jacobian),
                        numerical_jacobian,
                        predictor_corrector (explicit Euler predictor, fixed
                        number of trapezoid or implicit Euler corrections),
                        pc_stability_function
    error analysis      local_errors (one-step errors against the exact local
                        solution), global_error (max over the grid or at the
                        end), perturbation_growth (condition of the problem)
    stability           IMPLICIT_EULER, stability_function,
                        stability_function_full (any A, incl. Gauss, Radau)
    symplectic          stormer_verlet (q'' = a(q), energy stays bounded)

Conventions:
    - Right-hand sides are called f(t, y) with y a 1-D float array, also for
      scalar problems (shape (1,)). For a 1-D state f may return a scalar.
      Its value is copied, so f may return (and later overwrite) a buffer
      of its own.
    - Everything is real. A float64 copy of a complex value would keep only
      its real part, so complex y0, f(t, y), A, g, jac, flow or accel raise
      ValueError: write y = u + i v as a real system for (u, v); for
      y' = lambda y with lambda = a + i b that is u' = a u - b v,
      v' = b u + a v.
    - dt must divide t1 - t0 (up to rounding), otherwise ValueError. The grid
      has N + 1 points and its last point is exactly t1. Only adaptive_rk
      chooses its own, non-equidistant grid.
    - Every solver returns (t, Y) with t.shape == (N + 1,) and
      Y.shape == (N + 1, d): the whole history, Y[k] is the state at t[k].
    - An explicit Runge-Kutta method is only data (its Butcher tableau);
      explicit_rk turns the tableau into a step function.
    - Multistep methods get their missing start values from a one-step
      `starter` method (default: Heun for adams_bashforth2 and
      midpoint_rule, classical RK4 for adams_bashforth).
    - implicit_euler is linear only. The matrix I - dt*A is the same in every
      step, so it is LU-factored once (chapter 4) and every step only does a
      forward and a back substitution.
    - Nonlinear implicit methods take the Jacobian of f as an optional
      jac(t, y) -> (d, d) array. Without it, numerical_jacobian approximates
      it by forward differences with the step of chapter 1 (sqrt(eps)).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch02_interpolation.interpolation import lagrange_eval
from numprog.part1.ch03_quadrature.quadrature import gauss_quad
from numprog.part1.ch04_direct_solvers.linear_direct import lu_partial_pivot, lu_solve
from numprog.part1.ch06_iterative_methods.roots import newton_system

RHS = Callable[[float, NDArray[np.float64]], ArrayLike]
Step = Callable[[RHS, float, NDArray[np.float64], float], NDArray[np.float64]]
Solution = tuple[NDArray[np.float64], NDArray[np.float64]]
Jacobian = Callable[[float, NDArray[np.float64]], ArrayLike]


# --------------------------------------------------------------------------
# helpers: state, right-hand side, time grid
# --------------------------------------------------------------------------


def _real(value: ArrayLike, name: str) -> NDArray[np.float64]:
    """A float64 copy of value; complex input (a cast keeps Re) raises ValueError."""
    if np.iscomplexobj(value):
        raise ValueError(
            f"{name} is complex, but complex values are not supported (a float "
            "copy would drop the imaginary part); write y = u + i v as a real "
            "system for (u, v)"
        )
    return np.array(value, dtype=np.float64)


def _state(y0: ArrayLike, name: str = "y0") -> NDArray[np.float64]:
    """Copy y0 to a 1-D float64 vector (a scalar becomes shape (1,))."""
    y = np.atleast_1d(_real(y0, name))
    if y.ndim != 1:
        raise ValueError(f"{name} must be a scalar or a 1-D array, got shape {y.shape}")
    return y


def _eval(f: RHS, t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate f(t, y) as a new float vector of y's shape.

    A scalar (or shape (1,)) result is only accepted for a 1-D state, so a
    right-hand side that forgets a component of a vector state raises. The
    copy keeps stored slopes safe from an f that reuses its output buffer.
    """
    value = _real(f(t, y), "f(t, y)")
    allowed = ((), (1,)) if y.size == 1 else (y.shape,)
    if value.shape not in allowed:
        raise ValueError(f"f(t, y) has shape {value.shape}, expected {y.shape}")
    return value.reshape(y.shape)


def _time_grid(t_span: tuple[float, float], dt: float) -> tuple[NDArray, float]:
    """Equidistant grid t0, t0 + h, ..., t1 and the step h actually used.

    h = (t1 - t0) / N with N = round((t1 - t0) / dt), so the last point is t1
    exactly and h differs from dt only by rounding.
    """
    t0, t1 = float(t_span[0]), float(t_span[1])
    dt = float(dt)
    if not (isfinite(t0) and isfinite(t1) and t1 > t0):
        raise ValueError(f"t_span must satisfy t0 < t1, got {t_span!r}")
    if not (isfinite(dt) and dt > 0):
        raise ValueError(f"dt must be positive, got {dt!r}")
    n = round((t1 - t0) / dt)
    if n < 1 or abs(n * dt - (t1 - t0)) > 1e-9 * (t1 - t0):
        raise ValueError(f"dt = {dt} does not divide the interval {t_span!r}")
    t = t0 + (t1 - t0) * np.arange(n + 1) / n
    t[-1] = t1
    return t, (t1 - t0) / n


# --------------------------------------------------------------------------
# one-step methods: driver and Runge-Kutta from a Butcher tableau
# --------------------------------------------------------------------------


def integrate(
    step: Step, f: RHS, t_span: tuple[float, float], y0: ArrayLike, dt: float
) -> Solution:
    """Solve y' = f(t, y), y(t0) = y0 with a one-step method on a fixed grid.

    Args:
        step: one-step method, step(f, t, y, dt) -> y at t + dt, for example
            explicit_rk(RK4).
        f: right-hand side f(t, y).
        t_span: (t0, t1).
        y0: initial value (scalar or 1-D array; it is copied).
        dt: step size, must divide t1 - t0.

    Returns:
        (t, Y) with Y[k] the approximation of y(t[k]), shape (N + 1, d).

    Cost: N calls of step, i.e. N * s evaluations of f for an s-stage method.
    """
    t, h = _time_grid(t_span, dt)
    y = _state(y0)
    Y = np.empty((len(t), y.size))
    Y[0] = y
    for k in range(len(t) - 1):
        Y[k + 1] = step(f, t[k], Y[k], h)
    return t, Y


@dataclass(frozen=True, eq=False)
class ButcherTableau:
    """Coefficients of a Runge-Kutta method with s stages.

        T_i     = f(t + c_i dt, y + dt * sum_j A[i, j] T_j),   i = 1 .. s
        y_next  = y + dt * sum_i b_i T_i

    A strictly lower triangular A gives an explicit method (each stage only
    uses earlier ones). A lower triangular A with a nonzero diagonal is
    diagonally implicit; such tableaus are accepted for stability_function,
    not for explicit_rk.

    An embedded pair has a second set of weights b_hat of a lower order
    (embedded_order). Both solutions use the same stages, so their
    difference dt * sum_i (b_i - b_hat_i) T_i estimates the local error
    without extra steps; adaptive_rk uses it to choose the step size. It is
    not free: the last stage of DORMAND_PRINCE and BOGACKI_SHAMPINE feeds
    only b_hat, so the estimate costs one evaluation of f per step. (Their
    last stage equals the first stage of the next step, "first same as
    last"; production codes reuse it, adaptive_rk does not.)

    Checks: A is s x s and lower triangular, b and c have length s,
    sum(b) = 1 (consistency) and c_i = sum_j A[i, j] (row-sum condition);
    b_hat (if given) has length s, sums to 1 and comes with embedded_order.
    The arrays are stored read-only.
    """

    A: NDArray[np.float64]
    b: NDArray[np.float64]
    c: NDArray[np.float64]
    name: str
    order: int
    b_hat: NDArray[np.float64] | None = None
    embedded_order: int | None = None

    def __post_init__(self) -> None:
        A, b, c = _real(self.A, "A"), _real(self.b, "b"), _real(self.c, "c")
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 1:
            raise ValueError(f"A must be square, got shape {A.shape}")
        s = A.shape[0]
        if b.shape != (s,) or c.shape != (s,):
            raise ValueError(f"b and c must have length {s}, got {b.shape}, {c.shape}")
        if np.any(np.triu(A, 1) != 0):
            raise ValueError(
                "A must be lower triangular (explicit or diagonally implicit)"
            )
        if abs(b.sum() - 1) > 1e-12:
            raise ValueError(f"the weights b must sum to 1, got {b.sum()}")
        if np.any(np.abs(A.sum(axis=1) - c) > 1e-12):
            raise ValueError("c must equal the row sums of A")
        arrays = [("A", A), ("b", b), ("c", c)]
        if self.b_hat is not None:
            b_hat = _real(self.b_hat, "b_hat")
            if b_hat.shape != (s,):
                raise ValueError(f"b_hat must have length {s}, got {b_hat.shape}")
            if abs(b_hat.sum() - 1) > 1e-12:
                raise ValueError(f"the weights b_hat must sum to 1, got {b_hat.sum()}")
            if self.embedded_order is None:
                raise ValueError("an embedded pair needs its embedded_order")
            arrays.append(("b_hat", b_hat))
        elif self.embedded_order is not None:
            raise ValueError("embedded_order given without weights b_hat")
        for name, value in arrays:
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    @property
    def stages(self) -> int:
        """Number of stages s (= evaluations of f per step)."""
        return self.b.size

    @property
    def explicit(self) -> bool:
        """True if A is strictly lower triangular."""
        return not np.any(np.diag(self.A))


EULER = ButcherTableau([[0.0]], [1.0], [0.0], name="explicit Euler", order=1)
HEUN = ButcherTableau(
    [[0.0, 0.0], [1.0, 0.0]], [0.5, 0.5], [0.0, 1.0], name="Heun", order=2
)
RK4 = ButcherTableau(
    [[0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 1, 0]],
    [1 / 6, 1 / 3, 1 / 3, 1 / 6],
    [0.0, 0.5, 0.5, 1.0],
    name="classical RK4",
    order=4,
)
IMPLICIT_EULER = ButcherTableau([[1.0]], [1.0], [1.0], name="implicit Euler", order=1)

# Bogacki and Shampine (1989): order 3 with an embedded order-2 solution.
BOGACKI_SHAMPINE = ButcherTableau(
    [[0, 0, 0, 0], [1 / 2, 0, 0, 0], [0, 3 / 4, 0, 0], [2 / 9, 1 / 3, 4 / 9, 0]],
    [2 / 9, 1 / 3, 4 / 9, 0],
    [0.0, 1 / 2, 3 / 4, 1.0],
    name="Bogacki-Shampine 3(2)",
    order=3,
    b_hat=[7 / 24, 1 / 4, 1 / 3, 1 / 8],
    embedded_order=2,
)

# Dormand and Prince (1980): order 5 with an embedded order-4 solution, the
# pair behind MATLAB's ode45 and SciPy's RK45.
DORMAND_PRINCE = ButcherTableau(
    [
        [0, 0, 0, 0, 0, 0, 0],
        [1 / 5, 0, 0, 0, 0, 0, 0],
        [3 / 40, 9 / 40, 0, 0, 0, 0, 0],
        [44 / 45, -56 / 15, 32 / 9, 0, 0, 0, 0],
        [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0, 0, 0],
        [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656, 0, 0],
        [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0],
    ],
    [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0],
    [0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0],
    name="Dormand-Prince 5(4)",
    order=5,
    b_hat=[
        5179 / 57600,
        0,
        7571 / 16695,
        393 / 640,
        -92097 / 339200,
        187 / 2100,
        1 / 40,
    ],
    embedded_order=4,
)


def _stages(
    tableau: ButcherTableau, f: RHS, t: float, y: NDArray[np.float64], dt: float
) -> NDArray[np.float64]:
    """Stage slopes T_1 .. T_s of an explicit method as rows of an s x d array."""
    A, c, s = tableau.A, tableau.c, tableau.stages
    T = np.empty((s, y.size))
    for i in range(s):
        T[i] = _eval(f, t + c[i] * dt, y + dt * (A[i, :i] @ T[:i]))
    return T


def explicit_rk(tableau: ButcherTableau) -> Step:
    """Turn the Butcher tableau of an explicit method into a step function.

    The returned step(f, t, y, dt) computes the stage slopes T_1 .. T_s in
    order and returns y + dt * sum_i b_i T_i. It has the attribute `tableau`.

    Raises:
        ValueError: if the tableau is not explicit.

    Cost: s evaluations of f and O(s^2 d) flops per step.
    """
    if not tableau.explicit:
        raise ValueError(f"{tableau.name} is not an explicit method")

    def step(f: RHS, t: float, y: NDArray[np.float64], dt: float) -> NDArray:
        return y + dt * (tableau.b @ _stages(tableau, f, t, y, dt))

    step.tableau = tableau
    step.__name__ = step.__qualname__ = tableau.name.replace(" ", "_")
    return step


# --------------------------------------------------------------------------
# adaptive step size with an embedded pair
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class AdaptiveSolution:
    """Result of adaptive_rk.

    Attributes:
        t: accepted time points t0 < t1 < ... < tN = t_end (not equidistant).
        Y: states, Y[k] approximates y(t[k]), shape (N + 1, d).
        n_accepted: accepted steps (= N).
        n_rejected: steps that were tried, rejected and repeated smaller.
        n_evals: evaluations of f, stages * (n_accepted + n_rejected), plus
            one for the default first step (dt0 = None).
        rejected_t: start times of the rejected steps.
    """

    t: NDArray[np.float64]
    Y: NDArray[np.float64]
    n_accepted: int
    n_rejected: int
    n_evals: int
    rejected_t: NDArray[np.float64] = field(repr=False)


def _scaled_rms(v: NDArray[np.float64], scale: NDArray[np.float64]) -> float:
    """RMS of v / scale with 0 / 0 = 0 and v / 0 = inf (atol = 0, a zero component)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(scale > 0, v / scale, np.where(v == 0, 0.0, np.inf))
    return float(np.sqrt(np.mean(ratio**2)))


def _error_norm(
    err: NDArray[np.float64],
    y: NDArray[np.float64],
    y_new: NDArray[np.float64],
    rtol: float,
    atol: float,
) -> float:
    """RMS of err / (atol + rtol * max(|y|, |y_new|)); <= 1 means accepted."""
    scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
    return _scaled_rms(err, scale)


def adaptive_rk(
    tableau: ButcherTableau,
    f: RHS,
    t_span: tuple[float, float],
    y0: ArrayLike,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    dt0: float | None = None,
    max_step: float = np.inf,
    max_steps: int = 100_000,
) -> AdaptiveSolution:
    """Explicit Runge-Kutta with automatic step-size control.

    Every step computes both solutions of the embedded pair from the same
    stages. Their difference est = dt * sum_i (b_i - b_hat_i) T_i is an
    estimate of the local error of the lower-order solution, of size
    C dt^(q+1) with q = embedded_order. Measured in the norm

        err = rms(est_i / (atol + rtol * max(|y_i|, |y_new_i|))),

    the step is accepted if err <= 1 and repeated otherwise. Either way the
    next step size is

        dt_new = dt * min(5, max(0.2, 0.9 * err^(-1 / (q + 1)))).

    Since err scales like dt^(q+1), the step err^(-1/(q+1)) dt would hit
    err = 1 exactly; the safety factor 0.9 on the step aims at a predicted
    err of 0.9^(q+1) (0.59 for Dormand-Prince, 0.73 for Bogacki-Shampine),
    which leaves room for the estimate to be off.

    The solution continues with the higher-order weights b (local
    extrapolation), so the actual local error of each step is usually far
    below the estimate and the tolerance. Only the local error is
    controlled: the global error collects the local errors, each carried on
    to t_end and damped or amplified by the differential equation, and it
    can exceed the tolerance.

    The last step is adjusted to end exactly at t_end: shortened, or
    stretched by at most 1 % but never beyond max_step (up to a relative
    1e-12, the rounding in t when max_step divides the interval). A full
    step must never leave a sliver before t_end, so a remainder of up to
    1.01 steps that cannot be stretched is split into two equal steps.

    On a stiff problem the error estimate grows as soon as dt leaves the
    stability region, so the controller keeps dt near the stability limit:
    it does not make an explicit method stable, it only finds the limit.

    The estimate only sees what the stages sample. A step that jumps over a
    short feature (a narrow pulse, a sharp front) can miss it completely and
    still be accepted; max_step prevents that when the scale of such
    features is known.

    Args:
        tableau: an explicit tableau with embedded weights b_hat, for example
            BOGACKI_SHAMPINE or DORMAND_PRINCE.
        f: right-hand side f(t, y).
        t_span: (t0, t_end).
        y0: initial value (scalar or 1-D array; it is copied).
        rtol, atol: relative and absolute tolerance per component.
        dt0: first trial step (default: 1 % of |y0| / |f(t0, y0)| in the
            norm above, at most the whole interval and max_step).
        max_step: upper bound on every step (default: none).
        max_steps: limit on accepted plus rejected steps (an integer >= 1).

    Raises:
        ValueError: for a tableau without embedded weights or not explicit,
            non-positive or infinite tolerances, non-positive dt0 or
            max_step, max_steps < 1, or t0 >= t_end.
        RuntimeError: after max_steps steps, or if the step size underflows
            (the tolerance cannot be met, for example with atol = 0 where a
            component passes through 0).

    Cost: s evaluations of f per tried step (and one more for the default
    dt0); the number of steps adapts to
    the solution (small steps only where it changes fast).
    """
    if tableau.b_hat is None:
        raise ValueError(f"{tableau.name} has no embedded weights for an estimate")
    if not tableau.explicit:
        raise ValueError(f"{tableau.name} is not an explicit method")
    if not (rtol > 0 and isfinite(rtol)):
        raise ValueError(f"rtol must be positive and finite, got {rtol!r}")
    if not (atol >= 0 and isfinite(atol)):
        raise ValueError(f"atol must be >= 0 and finite, got {atol!r}")
    if (
        isinstance(max_steps, bool)
        or not isinstance(max_steps, (int, np.integer))
        or max_steps < 1
    ):
        raise ValueError(f"max_steps must be an integer >= 1, got {max_steps!r}")
    if not max_step > 0:
        raise ValueError(f"max_step must be positive, got {max_step!r}")
    t0, t_end = float(t_span[0]), float(t_span[1])
    if not (isfinite(t0) and isfinite(t_end) and t_end > t0):
        raise ValueError(f"t_span must satisfy t0 < t_end, got {t_span!r}")

    y = _state(y0)
    q = tableau.embedded_order
    weights_diff = tableau.b - tableau.b_hat
    if dt0 is None:
        scale = atol + rtol * np.abs(y)
        d0 = _scaled_rms(y, scale)
        d1 = _scaled_rms(_eval(f, t0, y), scale)
        dt = 0.01 * d0 / d1 if d0 > 1e-5 and 1e-5 < d1 < np.inf else 1e-6
        dt = min(dt, t_end - t0)
    elif not (isfinite(dt0) and dt0 > 0):
        raise ValueError(f"dt0 must be positive, got {dt0!r}")
    else:
        dt = float(dt0)
    dt = min(dt, max_step)
    n_first = 0 if dt0 is not None else 1  # f(t0, y0) for the default dt0

    ts, Ys, rejected = [t0], [y], []
    t = t0
    tries = 0
    while t < t_end:
        if tries >= max_steps:
            raise RuntimeError(f"max_steps = {max_steps} reached at t = {t}")
        tries += 1
        if dt <= 1e-14 * max(1.0, abs(t)):
            raise RuntimeError(f"step size underflow at t = {t}")
        # never leave a sliver before t_end: stretch the step by up to 1 %
        # (past max_step only by rounding in t), or else split the rest into
        # two halves
        rest = t_end - t
        last = rest <= min(1.01 * dt, max_step * (1 + 1e-12))
        if last:
            h = rest
        elif rest <= 1.01 * dt:
            h = 0.5 * rest
        else:
            h = dt
        T = _stages(tableau, f, t, y, h)
        y_new = y + h * (tableau.b @ T)
        err = _error_norm(h * (weights_diff @ T), y, y_new, rtol, atol)
        if not isfinite(err):
            err = np.inf
        factor = 5.0 if err == 0 else min(5.0, max(0.2, 0.9 * err ** (-1 / (q + 1))))
        if err <= 1:
            t = t_end if last else t + h
            y = y_new
            ts.append(t)
            Ys.append(y)
        else:
            rejected.append(t)
        dt = min(h * factor, max_step)

    n_acc, n_rej = len(ts) - 1, len(rejected)
    return AdaptiveSolution(
        t=np.array(ts),
        Y=np.array(Ys),
        n_accepted=n_acc,
        n_rejected=n_rej,
        n_evals=tableau.stages * (n_acc + n_rej) + n_first,
        rejected_t=np.array(rejected),
    )


# --------------------------------------------------------------------------
# two-step methods
# --------------------------------------------------------------------------


def _two_step(
    update: Callable[[NDArray, NDArray, NDArray, NDArray, float], NDArray],
    f: RHS,
    t_span: tuple[float, float],
    y0: ArrayLike,
    dt: float,
    starter: Step | None,
) -> Solution:
    """Shared loop: y_1 from the starter, then y_{k+1} = update(...)."""
    t, h = _time_grid(t_span, dt)
    y = _state(y0)
    starter = explicit_rk(HEUN) if starter is None else starter
    Y = np.empty((len(t), y.size))
    Y[0] = y
    Y[1] = starter(f, t[0], Y[0], h)
    f_prev = _eval(f, t[0], Y[0])
    for k in range(1, len(t) - 1):
        f_k = _eval(f, t[k], Y[k])
        Y[k + 1] = update(Y[k - 1], Y[k], f_prev, f_k, h)
        f_prev = f_k
    return t, Y


def adams_bashforth2(
    f: RHS,
    t_span: tuple[float, float],
    y0: ArrayLike,
    dt: float,
    starter: Step | None = None,
) -> Solution:
    """Two-step Adams-Bashforth method of order 2.

        y_{k+1} = y_k + dt/2 * (3 f_k - f_{k-1})

    It integrates the line through the last two slopes (f_{k-1}, f_k) over
    [t_k, t_{k+1}]: interpolation (ch. 2) plus quadrature (ch. 3).

    Args:
        f, t_span, y0, dt: as in integrate.
        starter: one-step method for y_1 (default explicit_rk(HEUN)).

    Cost: one evaluation of f per step (f_{k-1} is reused), plus the starter.
    """

    def update(y_prev, y_k, f_prev, f_k, h):
        return y_k + h / 2 * (3 * f_k - f_prev)

    return _two_step(update, f, t_span, y0, dt, starter)


def midpoint_rule(
    f: RHS,
    t_span: tuple[float, float],
    y0: ArrayLike,
    dt: float,
    starter: Step | None = None,
) -> Solution:
    """Explicit two-step midpoint rule (leapfrog), consistent of order 2.

        y_{k+1} = y_{k-1} + 2 dt f_k

    For y' = lambda y its characteristic polynomial has the roots
    mu = lambda dt +- sqrt(1 + (lambda dt)^2). For lambda < 0 the parasitic
    root is about -(1 - lambda dt), |mu| > 1 for every dt: a sign-flipping
    error mode grows like e^{|lambda| t}.

    The rule is zero-stable (at dt = 0 the roots are the simple roots +-1
    of mu^2 - 1), so it converges in Dahlquist's sense: on [0, T] the error
    goes to 0 like dt^2. The blow-up at a fixed dt as k -> infinity on
    decaying problems is weak instability. The parasitic mode carries a
    factor of the size e^{|lambda| T}; its seed is the distance of y_1 from
    mu_1 y_0, mu_1 = z + sqrt(1 + z^2) the principal root. For y' = lambda y
    that is O(dt^4) with a Heun starter (1 + z + z^2/2 agrees with mu_1 up
    to z^3) and O(dt^3) with the exact y_1, so it only takes over once T is
    long enough for that factor to win.

    Args:
        f, t_span, y0, dt: as in integrate.
        starter: one-step method for y_1 (default explicit_rk(HEUN)).

    Cost: one evaluation of f per step, plus the starter.
    """

    def update(y_prev, y_k, f_prev, f_k, h):
        return y_prev + 2 * h * f_k

    return _two_step(update, f, t_span, y0, dt, starter)


def _check_steps(k: int) -> int:
    """Require an integer number of steps k >= 1 (bool rejected)."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")
    return int(k)


def adams_bashforth_coefficients(k: int) -> NDArray[np.float64]:
    """Weights beta_0 .. beta_{k-1} of the k-step Adams-Bashforth method.

        y_{n+1} = y_n + dt * sum_j beta_j f_{n-j}

    The method replaces f on [t_n, t_{n+1}] by the polynomial of degree k - 1
    through the last k slopes, at the times t_n, t_{n-1}, ..., t_{n-k+1}, and
    integrates it exactly. In units of dt the nodes are s = 0, -1, ..., -(k-1),
    so beta_j is the integral over [0, 1] of the Lagrange basis polynomial
    L_j (chapter 2, lagrange_eval), computed with the k-point Gauss rule of
    chapter 3, which is exact for that degree. k = 1 is explicit Euler,
    k = 2 gives (3/2, -1/2), k = 3 gives (23, -16, 5)/12. The weights sum to
    1 (consistency), and the method has order k.

    Raises:
        ValueError: if k is not an integer >= 1.

    Cost: k Gauss quadratures of k points each, O(k^4) flops: every rule
    costs O(k^3) for its nodes and k Lagrange evaluations of O(k^2).
    """
    k = _check_steps(k)
    nodes = -np.arange(k, dtype=np.float64)
    beta = np.empty(k)
    for j in range(k):
        unit = np.zeros(k)
        unit[j] = 1.0
        beta[j] = gauss_quad(
            lambda s, unit=unit: lagrange_eval(nodes, unit, s), 0, 1, k
        )
    return beta


def adams_bashforth(
    f: RHS,
    t_span: tuple[float, float],
    y0: ArrayLike,
    dt: float,
    k: int = 2,
    starter: Step | None = None,
) -> Solution:
    """k-step Adams-Bashforth method of order k.

        y_{n+1} = y_n + dt * sum_{j=0}^{k-1} beta_j f_{n-j}

    with the weights of adams_bashforth_coefficients. The first k - 1 values
    y_1 .. y_{k-1} come from the one-step `starter` (default: classical RK4,
    whose start values are off by O(dt^5): enough for every k up to 5, for
    k >= 6 they cap the order at 5; a lower-order starter limits it
    earlier). k = 2 with a Heun starter is adams_bashforth2.

    Args:
        f, t_span, y0, dt: as in integrate.
        k: number of steps (an integer >= 1), also the order.
        starter: one-step method for the start values.

    Raises:
        ValueError: if k is not an integer >= 1 or the grid has fewer than
            k steps.

    Cost: one evaluation of f per step (the k - 1 older slopes are reused),
    plus the starter steps and O(k d) flops per step.
    """
    k = _check_steps(k)
    t, h = _time_grid(t_span, dt)
    if len(t) - 1 < k:
        raise ValueError(f"the grid has {len(t) - 1} steps, fewer than k = {k}")
    y = _state(y0)
    beta = adams_bashforth_coefficients(k)
    starter = explicit_rk(RK4) if starter is None else starter
    Y = np.empty((len(t), y.size))
    F = np.empty((len(t), y.size))
    Y[0] = y
    for n in range(k - 1):
        Y[n + 1] = starter(f, t[n], Y[n], h)
    for n in range(k - 1):
        F[n] = _eval(f, t[n], Y[n])
    for n in range(k - 1, len(t) - 1):
        F[n] = _eval(f, t[n], Y[n])
        # newest slope first: beta_0 f_n + beta_1 f_{n-1} + ...
        Y[n + 1] = Y[n] + h * (beta @ F[n - k + 1 : n + 1][::-1])
    return t, Y


# --------------------------------------------------------------------------
# implicit Euler for linear systems
# --------------------------------------------------------------------------


def _factor(M: NDArray[np.float64]) -> Callable[[NDArray], NDArray]:
    """Return a solver x = M^{-1} r for a matrix M that is reused many times.

    Factors P M = L R once with partial pivoting (chapter 4); each call then
    costs only the two triangular solves.

    Cost: (2/3) d^3 flops once, O(d^2) per call.
    """
    P, L, R = lu_partial_pivot(M)
    return lambda r: lu_solve(P, L, R, r)


def implicit_euler(
    A: ArrayLike,
    t_span: tuple[float, float],
    y0: ArrayLike,
    dt: float,
    g: Callable[[float], ArrayLike] | None = None,
) -> Solution:
    """Implicit Euler for the linear system y' = A y + g(t).

        y_{k+1} = y_k + dt * (A y_{k+1} + g(t_{k+1}))
        <=>  (I - dt A) y_{k+1} = y_k + dt g(t_{k+1})

    Its stability function is R(z) = 1 / (1 - z): |R| < 1 on the whole left
    half plane, so stiff problems can use dt far beyond the explicit limit.

    Args:
        A: d x d matrix (a scalar for d = 1).
        t_span, y0, dt: as in integrate.
        g: source term g(t) of shape (d,) or a scalar (default 0).

    Raises:
        ValueError: if A does not match y0, I - dt A is singular, or A, y0
            or g(t) is complex (y' = (B + i C) y is the real system
            [u; v]' = [[B, -C], [C, B]] [u; v] for y = u + i v).

    Cost: one O(d^3) LU factorisation of I - dt A, then O(d^2) per step.
    """
    t, h = _time_grid(t_span, dt)
    y = _state(y0)
    A = np.atleast_2d(_real(A, "A"))
    d = y.size
    if A.shape != (d, d):
        raise ValueError(f"A must have shape ({d}, {d}), got {A.shape}")

    def source(s: float) -> NDArray[np.float64]:
        if g is None:
            return np.zeros(d)
        value = _real(g(s), "g(t)")
        if value.shape not in ((), (1,), (d,)):
            raise ValueError(f"g(t) has shape {value.shape}, expected ({d},)")
        return np.broadcast_to(value, (d,))

    solve = _factor(np.eye(d) - h * A)
    Y = np.empty((len(t), d))
    Y[0] = y
    for k in range(len(t) - 1):
        Y[k + 1] = solve(Y[k] + h * source(t[k + 1]))
    return t, Y


def numerical_jacobian(f: RHS, t: float, y: ArrayLike) -> NDArray[np.float64]:
    """Forward-difference Jacobian of f(t, .) at y, column by column.

        J[:, j] ~ (f(t, y + h_j e_j) - f(t, y)) / h_j,   h_j = sqrt(eps) max(1, |y_j|)

    The step sqrt(eps) balances truncation error O(h) against rounding error
    O(eps / h) (chapter 1), so about half the digits are correct: plenty for
    Newton's method, which only needs a rough Jacobian to converge.

    Raises:
        ValueError: if y or f(t, y) is complex or f has the wrong shape.

    Cost: d + 1 evaluations of f.
    """
    y = _state(y, "y")
    f0 = _eval(f, t, y)
    J = np.empty((y.size, y.size))
    for j in range(y.size):
        h = sqrt(np.finfo(np.float64).eps) * max(1.0, abs(y[j]))
        yh = y.copy()
        yh[j] += h
        J[:, j] = (_eval(f, t, yh) - f0) / h
    return J


def implicit_euler_newton(
    f: RHS,
    t_span: tuple[float, float],
    y0: ArrayLike,
    dt: float,
    jac: Jacobian | None = None,
    tol: float = 1e-10,
    maxiter: int = 20,
) -> Solution:
    """Implicit Euler for a nonlinear y' = f(t, y), with Newton's method per step.

    Each step solves the nonlinear system

        G(z) = z - y_k - dt f(t_{k+1}, z) = 0,   G'(z) = I - dt J_f(t_{k+1}, z)

    for z = y_{k+1} by Newton's method (chapter 6), started from the old
    value y_k. For small dt that start is already close to z, so a few
    iterations suffice. Stability is that of the linear implicit_euler:
    R(z) = 1 / (1 - z), stable on the whole left half plane.

    Args:
        f, t_span, y0, dt: as in integrate.
        jac: Jacobian J_f(t, y) of shape (d, d). Default: numerical_jacobian.
        tol: Newton stops when ||s|| <= tol (1 + ||z||).
        maxiter: Newton iterations per step.

    Raises:
        ValueError: if Newton does not converge in some step (dt too large
            for the nonlinearity) or a Jacobian has the wrong shape.

    Cost: per step, one Newton iteration = one evaluation of f and of the
    Jacobian (d + 1 of f without jac) plus one O(d^3) linear solve.
    """
    t, h = _time_grid(t_span, dt)
    y = _state(y0)
    d = y.size

    def jacobian(s: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
        if jac is None:
            return numerical_jacobian(f, s, z)
        J = np.atleast_2d(_real(jac(s, z), "jac(t, y)"))
        if J.shape != (d, d):
            raise ValueError(f"jac(t, y) has shape {J.shape}, expected ({d}, {d})")
        return J

    Y = np.empty((len(t), d))
    Y[0] = y
    eye = np.eye(d)
    for k in range(len(t) - 1):
        s, yk = t[k + 1], Y[k]
        result = newton_system(
            lambda z, s=s, yk=yk: z - yk - h * _eval(f, s, z),
            lambda z, s=s: eye - h * jacobian(s, z),
            yk,
            tol=tol,
            maxiter=maxiter,
        )
        if not result.converged:
            raise ValueError(
                f"Newton did not converge in the step to t = {s:g}; try a smaller dt"
            )
        Y[k + 1] = result.x
    return t, Y


# --------------------------------------------------------------------------
# predictor-corrector: an implicit formula used explicitly
# --------------------------------------------------------------------------

_CORRECTORS = ("trapezoid", "implicit_euler")


def _check_pc(corrector: str, corrections: int) -> None:
    if corrector not in _CORRECTORS:
        raise ValueError(f"corrector must be one of {_CORRECTORS}, got {corrector!r}")
    if (
        isinstance(corrections, bool)
        or not isinstance(corrections, (int, np.integer))
        or corrections < 1
    ):
        raise ValueError(f"corrections must be an integer >= 1, got {corrections!r}")


def predictor_corrector(
    f: RHS,
    t_span: tuple[float, float],
    y0: ArrayLike,
    dt: float,
    corrector: str = "trapezoid",
    corrections: int = 1,
) -> Solution:
    """Predictor-corrector: an implicit formula evaluated a fixed number of times.

    An implicit rule such as the trapezoid rule
    y_{k+1} = y_k + dt/2 (f(t_k, y_k) + f(t_{k+1}, y_{k+1})) has the unknown
    on both sides. Instead of solving for it, predict it with explicit
    Euler and insert the prediction into the right-hand side, `corrections`
    times:

        z_0     = y_k + dt f(t_k, y_k)                      (predictor)
        z_{m+1} = y_k + dt/2 (f(t_k, y_k) + f(t_{k+1}, z_m))   ("trapezoid")
        z_{m+1} = y_k + dt f(t_{k+1}, z_m)               ("implicit_euler")
        y_{k+1} = z_corrections

    The trapezoid rule with one correction is exactly Heun's method. The
    result is an explicit method: cheap (no equation is solved), with the
    order of the corrector after enough corrections, but with a bounded
    stability region (see pc_stability_function). The unbounded region of
    the implicit formula is lost, so this is no cure for stiffness.

    Args:
        f, t_span, y0, dt: as in integrate.
        corrector: "trapezoid" (order 2) or "implicit_euler" (order 1).
        corrections: number of corrector evaluations per step (>= 1).

    Raises:
        ValueError: for an unknown corrector or corrections < 1.

    Cost: 1 + corrections evaluations of f per step.
    """
    _check_pc(corrector, corrections)
    t, h = _time_grid(t_span, dt)
    y = _state(y0)
    Y = np.empty((len(t), y.size))
    Y[0] = y
    for k in range(len(t) - 1):
        f_k = _eval(f, t[k], Y[k])
        z = Y[k] + h * f_k
        for _ in range(int(corrections)):
            f_new = _eval(f, t[k + 1], z)
            if corrector == "trapezoid":
                z = Y[k] + h / 2 * (f_k + f_new)
            else:
                z = Y[k] + h * f_new
        Y[k + 1] = z
    return t, Y


def pc_stability_function(
    z: ArrayLike, corrector: str = "trapezoid", corrections: int = 1
) -> NDArray:
    """Stability function R(z) of predictor_corrector, elementwise in z.

    On y' = lambda y with y_k = 1 and z = lambda dt the predictor gives
    w_0 = 1 + z and each correction w <- 1 + z/2 (1 + w) (trapezoid) or
    w <- 1 + z w (implicit Euler). R(z) is a polynomial of degree
    1 + corrections, so the region |R| <= 1 is bounded. For |z| < 2
    (trapezoid) or |z| < 1 (implicit Euler) the corrections converge to the
    implicit R(z) = (1 + z/2)/(1 - z/2) or 1/(1 - z); outside they diverge.

    Raises:
        ValueError: for an unknown corrector or corrections < 1.

    Cost: O(corrections) operations per point z.
    """
    _check_pc(corrector, corrections)
    z = np.asarray(z, dtype=np.complex128)
    w = 1 + z
    for _ in range(int(corrections)):
        w = 1 + z / 2 * (1 + w) if corrector == "trapezoid" else 1 + z * w
    return w


# --------------------------------------------------------------------------
# error analysis: local and global error, condition of the problem
# --------------------------------------------------------------------------

Flow = Callable[[float, NDArray[np.float64], float], ArrayLike]


def local_errors(
    step: Step,
    f: RHS,
    t_span: tuple[float, float],
    y0: ArrayLike,
    dt: float,
    flow: Flow | None = None,
    substeps: int = 64,
) -> NDArray[np.float64]:
    """Local errors of a one-step method along its own solution.

    Step k starts at the computed point (t_k, y_k). The exact solution u_k
    through that point (the "local solution") would reach u_k(t_{k+1}); the
    method reaches y_{k+1}. The local error of step k is

        l_k = || u_k(t_{k+1}) - y_{k+1} ||_inf,

    of order dt^(p+1) for a method of order p (consistency: l_k / dt -> 0).
    Some texts define the local error as this one-step error divided by dt,
    the defect of the difference quotient (y_{k+1} - y_k)/dt against the
    exact slope; that quantity is of order dt^p. The global error
    (global_error) is not the sum of the l_k: each l_k is carried on to t_N
    by the differential equation, damped or amplified.

    An embedded pair (adaptive_rk) estimates the same l_k from two
    solutions of different order, without the exact local solution.

    Args:
        step: one-step method, as in integrate.
        f, t_span, y0, dt: as in integrate.
        flow: exact local solution flow(t, y, h) = u(t + h) for u(t) = y. If
            None, u_k(t_{k+1}) is approximated by `substeps` RK4 steps of
            size dt / substeps (error about substeps^-4 times RK4's own).
        substeps: RK4 substeps per step when flow is None (an integer >= 1).

    Returns:
        l of shape (N,), l[k] the local error of the step from t_k.

    Raises:
        ValueError: for substeps < 1 or a flow of the wrong shape.

    Cost: N steps of `step`, plus N calls of flow or 4 * substeps * N
    evaluations of f.
    """
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)):
        raise ValueError(f"substeps must be an integer >= 1, got {substeps!r}")
    if substeps < 1:
        raise ValueError(f"substeps must be an integer >= 1, got {substeps!r}")
    t, Y = integrate(step, f, t_span, y0, dt)
    h = t[1] - t[0]
    rk4 = explicit_rk(RK4)
    out = np.empty(len(t) - 1)
    for k in range(len(t) - 1):
        if flow is None:
            u = Y[k].copy()
            for m in range(int(substeps)):
                u = rk4(f, t[k] + m * h / substeps, u, h / substeps)
        else:
            u = _real(flow(t[k], Y[k].copy(), h), "flow(t, y, h)")
            allowed = ((), (1,)) if Y[k].size == 1 else (Y[k].shape,)
            if u.shape not in allowed:
                raise ValueError(
                    f"flow returned shape {u.shape}, expected {Y[k].shape}"
                )
        out[k] = np.max(np.abs(u - Y[k + 1]))
    return out


def global_error(
    t: ArrayLike,
    Y: ArrayLike,
    exact: Callable[[float], ArrayLike],
    kind: str = "max",
) -> float:
    """Global error of a computed solution against the exact one.

        "max":  e = max_k || y_k - y(t_k) ||_inf   (over every grid point)
        "end":  e = || y_N - y(t_N) ||_inf          (at the end point only)

    The maximum over the grid is the standard definition: convergence means
    e -> 0 as dt -> 0. The end-point error is a common practical variant; it
    can be smaller (errors may cancel by the end) but has the same order for
    the methods of this module.

    Args:
        t, Y: a solution as returned by the solvers, Y.shape == (N + 1, d).
        exact: exact solution y(t), a scalar or a vector of shape (d,).
        kind: "max" or "end".

    Raises:
        ValueError: for an unknown kind, a Y that is not 1-D or 2-D,
            mismatched t and Y, an exact value of the wrong shape (a scalar
            or shape (1,) is only accepted for d = 1), or complex input.

    Cost: N + 1 evaluations of exact ("max") or one ("end").
    """
    t = _real(t, "t")
    Y = _real(Y, "Y")
    if Y.ndim == 1:
        Y = Y[:, None]  # a scalar history (N + 1,) becomes (N + 1, 1)
    if Y.ndim != 2:
        raise ValueError(f"Y must have shape (N + 1, d) or (N + 1,), got {Y.shape}")
    if t.ndim != 1 or Y.shape[0] != t.size:
        raise ValueError(f"t has {t.size} points but Y has {Y.shape[0]} rows")
    if kind not in ("max", "end"):
        raise ValueError(f"kind must be 'max' or 'end', got {kind!r}")
    d = Y.shape[1]
    allowed = ((), (1,)) if d == 1 else ((d,),)
    idx = range(len(t)) if kind == "max" else [len(t) - 1]
    worst = 0.0
    for k in idx:
        value = _real(exact(t[k]), "exact(t)")
        if value.shape not in allowed:
            raise ValueError(f"exact(t) has shape {value.shape}, expected ({d},)")
        worst = max(worst, float(np.max(np.abs(value - Y[k]))))
    return worst


def perturbation_growth(
    step: Step,
    f: RHS,
    t_span: tuple[float, float],
    y0: ArrayLike,
    dt: float,
    eps: float = 1e-6,
    direction: ArrayLike | None = None,
) -> tuple[NDArray, NDArray]:
    """How a small change of the initial value develops: the condition of the IVP.

    Solves the problem twice, from y0 and from y0 + eps * direction, and
    returns the distance delta(t_k) = || y_eps(t_k) - y(t_k) ||_inf. For a
    scalar linear problem y' = a(t) y it is exactly
    eps * exp(integral of a from t0 to t): a > 0 lets the perturbation grow
    (ill-conditioned for long times), a < 0 damps it (well-conditioned, even
    if a is so negative that the problem is stiff). In general a Lipschitz
    constant L of f bounds the growth by eps * e^{L (t - t0)}.

    Use an accurate step (RK4 with a small dt): the point is the behaviour
    of the problem, not of the method.

    Args:
        step: one-step method, as in integrate.
        f, t_span, y0, dt: as in integrate.
        eps: size of the perturbation (> 0).
        direction: direction of the perturbation, shape (d,); default the
            first unit vector.

    Returns:
        (t, delta) with delta.shape == (N + 1,) and delta[0] = eps * ||direction||.

    Raises:
        ValueError: for eps that is not a positive number or a direction of
            the wrong shape.

    Cost: two runs of integrate, 2 N calls of step.
    """
    try:
        eps_f = float(eps)
    except (TypeError, ValueError):
        raise ValueError(f"eps must be a positive number, got {eps!r}") from None
    if not (isfinite(eps_f) and eps_f > 0):
        raise ValueError(f"eps must be positive, got {eps!r}")
    eps = eps_f
    y = _state(y0)
    if direction is None:
        d = np.zeros_like(y)
        d[0] = 1.0
    else:
        d = np.atleast_1d(_real(direction, "direction"))
        if d.shape != y.shape:
            raise ValueError(f"direction must have shape {y.shape}, got {d.shape}")
    t, Y = integrate(step, f, t_span, y, dt)
    _, Ye = integrate(step, f, t_span, y + eps * d, dt)
    return t, np.max(np.abs(Ye - Y), axis=1)


# --------------------------------------------------------------------------
# stability functions
# --------------------------------------------------------------------------


def stability_function(tableau: ButcherTableau, z: ArrayLike) -> NDArray:
    """Stability function R(z) of a Runge-Kutta method, elementwise in z.

    One step of the method on the test equation y' = lambda y gives
    y_{k+1} = R(z) y_k with z = lambda dt. With y = 1 and f = z * y the
    stage slopes solve T_i = z (1 + sum_j A[i, j] T_j), so for lower
    triangular A

        T_i = z (1 + sum_{j<i} A[i, j] T_j) / (1 - z A[i, i]),
        R(z) = 1 + sum_i b_i T_i.

    The method is stable for this lambda and dt iff |R(z)| <= 1. Explicit
    methods give a polynomial (bounded region), implicit Euler 1 / (1 - z).

    Cost: O(s^2) operations per point z.
    """
    z = np.asarray(z, dtype=np.complex128)
    A, b = tableau.A, tableau.b
    T = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(tableau.stages):
            inner = 1 + sum(A[i, j] * T[j] for j in range(i))
            T.append(z * inner / (1 - z * A[i, i]))
        return 1 + sum(b_i * T_i for b_i, T_i in zip(b, T, strict=True))


def stability_function_full(A: ArrayLike, b: ArrayLike, z: ArrayLike) -> NDArray:
    """Stability function of any Runge-Kutta method, also fully implicit.

    For a full matrix A (Gauss-Legendre, Radau IIA) the stages couple, and
    R(z) = 1 + z b^T (I - z A)^{-1} 1 is a rational function. Cramer's rule
    gives the determinant form used here,

        R(z) = det(I - z A + z 1 b^T) / det(I - z A),

    which evaluates a whole grid of z at once with stacked determinants.
    Gauss methods have |R(iy)| = 1 on the imaginary axis and R(-inf) = +-1;
    Radau IIA methods have R(-inf) = 0 (L-stable): stiff components are
    damped, not just kept bounded.

    Raises:
        ValueError: if A is not square, b does not match, or A or b is
            complex (z may be complex, the coefficients may not).

    Cost: O(s^3) operations per point z.
    """
    A, b = _real(A, "A"), _real(b, "b")
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 1:
        raise ValueError(f"A must be square, got shape {A.shape}")
    s = A.shape[0]
    if b.shape != (s,):
        raise ValueError(f"b must have length {s}, got {b.shape}")
    z = np.asarray(z, dtype=np.complex128)
    Z = z[..., None, None]
    M = np.eye(s) - Z * A
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.linalg.det(M + Z * np.outer(np.ones(s), b)) / np.linalg.det(M)


# --------------------------------------------------------------------------
# symplectic: Stormer-Verlet for q'' = a(q)
# --------------------------------------------------------------------------


def stormer_verlet(
    accel: Callable[[NDArray[np.float64]], ArrayLike],
    t_span: tuple[float, float],
    q0: ArrayLike,
    v0: ArrayLike,
    dt: float,
) -> Solution:
    """Solve q'' = a(q) with the Stormer-Verlet method (velocity form).

    One step is a half kick, a drift and a half kick:
        v_half = v_k + dt/2 a(q_k)
        q_k+1  = q_k + dt v_half
        v_k+1  = v_half + dt/2 a(q_k+1)
    a(q_k+1) is reused as a(q_k) of the next step, so a step costs one
    force evaluation (RK4: four). The method has order 2, and for forces
    a = -grad U (a separable Hamiltonian H = |v|^2 / 2 + U(q)) it is

    - symplectic: the Jacobian Psi' of the step map Psi preserves the
      symplectic form, Psi'^T J Psi' = J with J = [[0, I], [-I, 0]]. For
      d = 1 that is phase-space area, det Psi' = 1; for d >= 2 (Kepler has
      d = 2) it is stronger: it implies det Psi' = 1 (volume), not the
      other way round. A symplectic method conserves a slightly perturbed
      energy up to exponentially small terms, so the true energy error
      stays bounded, O(dt^2), for exponentially long times instead of
      drifting like every explicit Runge-Kutta method;
    - time reversible: stepping back with -v retraces the path exactly (up
      to rounding).

    For the harmonic oscillator a(q) = -q it conserves
    v^2 + (1 - dt^2/4) q^2 exactly.

    Args:
        accel: acceleration a(q), returns an array of q's shape. Forces that
            depend on t or v break the symplectic structure and are not
            supported.
        t_span: (t0, t1).
        q0, v0: initial position and velocity, same size.
        dt: step size, must divide t1 - t0.

    Returns:
        (t, Y) as integrate, with Y[k] = [q_k, v_k], shape (N + 1, 2d).

    Raises:
        ValueError: if q0 and v0 differ in size, a(q) has the wrong shape,
            dt does not divide the interval, or q0, v0 or a(q) is complex.

    Cost: N + 1 evaluations of accel, O(N d) memory.
    """
    t, h = _time_grid(t_span, dt)
    q, v = _state(q0, "q0"), _state(v0, "v0")
    if q.shape != v.shape:
        raise ValueError(f"q0 and v0 must have the same size, got {q.size}, {v.size}")

    def a_of(q: NDArray[np.float64]) -> NDArray[np.float64]:
        value = _real(accel(q), "accel(q)")
        if value.shape not in (q.shape, () if q.size == 1 else q.shape):
            raise ValueError(f"accel(q) has shape {value.shape}, expected {q.shape}")
        return value.reshape(q.shape)

    d = q.size
    Y = np.empty((len(t), 2 * d))
    Y[0, :d], Y[0, d:] = q, v
    a = a_of(q)
    for k in range(len(t) - 1):
        v = v + 0.5 * h * a
        q = q + h * v
        a = a_of(q)
        v = v + 0.5 * h * a
        Y[k + 1, :d], Y[k + 1, d:] = q, v
    return t, Y
