"""Chapter 6c: nonlinear equations.

Find x with f(x) = 0. Bisection is slow but safe (it only needs a sign
change), fixed-point iteration converges linearly for contractions (Banach),
the secant method with order (1 + sqrt 5)/2, Newton quadratically, but only
near the solution. Regula falsi keeps the bracket of bisection but cuts it
with the secant; one endpoint tends to stick, which makes it linear, and the
Illinois fix (halve the stored value of a stuck endpoint) restores order
3^(1/3) ~ 1.44. For systems, a step-halving line search on ||F||^2 makes
Newton converge from far away, and Broyden's rank-1 updates replace the
Jacobian by secant information at superlinear speed. Cheaper Newton
variants reuse one factorised Jacobian for several steps (chord,
Shamanskii) or solve the linear systems only roughly with an iterative
method (inexact Newton).

An iteration converges with order p >= 1 if |e_{k+1}| <= c |e_k|^p for
all large k (for p = 1 with c < 1: linear); locally if it converges for
every start close enough to the solution, globally if for every start.

Contents:
    scalar equations    bisection, regula_falsi, fixed_point, newton, secant
    fixed points        contraction_check (the conditions of Banach's
                        theorem on an interval), ContractionCheck
    systems             newton_system (linear solves with chapter 4's LU,
                        optional Armijo damping, Jacobian reuse: chord and
                        Shamanskii), inexact_newton (GMRES inner solves),
                        broyden (solve with B_k, or update B_k^-1 by
                        Sherman-Morrison)
    diagnostics         estimated_order
    visualisation       newton_fractal, chaos_game (self-similar sets as
                        the attractor of a few contractions)

Conventions:
    - Every method returns a RootResult with the full iterate history.
    - A diverging iteration (non-finite iterate) or reaching maxiter returns
      converged=False instead of raising.
    - Real equations only: the systems solvers refuse a complex x0 or J0
      (a float64 copy would drop the imaginary part).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch04_direct_solvers.linear_direct import (
    gauss_solve,
    lu_partial_pivot,
    lu_solve,
)
from numprog.part1.ch06_iterative_methods.iterative import Operator, gmres
from numprog.part1.ch06_iterative_methods.sparse import _reject_complex


@dataclass(frozen=True, eq=False)
class RootResult:
    """Outcome of a root finder.

    Attributes:
        x: last iterate (float in 1D, array for systems).
        iterates: x_0, x_1, ...; shape (k + 1,) in 1D, (k + 1, d) for systems.
        converged: whether the stopping criterion was met.
    """

    x: float | NDArray[np.float64]
    iterates: NDArray[np.float64]
    converged: bool


def _result(iterates: list, converged: bool) -> RootResult:
    arr = np.array(iterates, dtype=np.float64)
    x = arr[-1] if arr.ndim > 1 else float(arr[-1])
    return RootResult(x, arr, converged)


# --------------------------------------------------------------------------
# Scalar equations
# --------------------------------------------------------------------------


def bisection(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-12,
    maxiter: int = 200,
) -> RootResult:
    """Bisection: halve an interval with a sign change until it is tiny.

    Linear convergence of the error *bound*: after k steps the root lies
    within (b - a) / 2^(k+1) of the midpoint. The iterates are the midpoints.
    Stops (converged) when f(m) == 0, when that bound is <= tol (an
    absolute tolerance), or when no float lies strictly between the ends
    of the bracket (the midpoint rounds to one of them): then the root is
    pinned down to one ulp and no further halving is possible. So a tol
    below the float spacing at the root (or tol = 0) still converges, to
    the float resolution.

    Raises:
        ValueError: if f(a) or f(b) is not finite, or if they have the same
            sign. A non-finite f(m) inside the bracket ends the run with
            converged=False.

    Cost: one evaluation of f per step, about log2((b - a) / tol) steps, or
    log2((b - a) / ulp(x*)) if the float spacing ulp(x*) at the root is
    larger than tol.
    """
    fa, fb = f(a), f(b)
    if not (np.isfinite(fa) and np.isfinite(fb)):
        raise ValueError(f"f(a) and f(b) must be finite, got {fa} and {fb}")
    if fa == 0:
        return _result([a], True)
    if fb == 0:
        return _result([b], True)
    if np.sign(fa) == np.sign(fb):
        raise ValueError("f(a) and f(b) must have opposite signs")
    if a > b:  # a reversed bracket: the stopping test needs b - a > 0
        a, b, fa, fb = b, a, fb, fa
    mids = []
    for _ in range(maxiter):
        m = (a + b) / 2
        mids.append(m)
        fm = f(m)
        if not np.isfinite(fm):
            return _result(mids, False)
        if fm == 0 or (b - a) / 2 <= tol or m <= a or m >= b:
            return _result(mids, True)
        if np.sign(fm) == np.sign(fa):
            a, fa = m, fm
        else:
            b = m
    return _result(mids, False)


def fixed_point(
    g: Callable[[float], float], x0: float, tol: float = 1e-12, maxiter: int = 500
) -> RootResult:
    """Fixed-point iteration x <- g(x).

    Banach's theorem: if g maps a closed interval [a, b] into itself and is
    a contraction there (|g'| <= L < 1), it has exactly one fixed point in
    [a, b], the iteration converges to it from every x0 in [a, b], and
    |x_k - x*| <= L^k / (1 - L) |x_1 - x_0| (see contraction_check). The
    local version: a fixed point with |g'(x*)| < 1 attracts the iterates
    from a small enough neighbourhood (linearly, with rate |g'(x*)|), one
    with |g'(x*)| > 1 repels them. Newton is the fixed-point iteration of
    g = x - f/f', with g'(x*) = 0 at a simple root. Stops when
    |x_{k+1} - x_k| <= tol (1 + |x|).

    Cost: one evaluation of g per step.
    """
    xs = [float(x0)]
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(maxiter):
            try:
                x_new = float(g(xs[-1]))
            except OverflowError:  # plain Python floats overflow by raising
                x_new = np.inf
            xs.append(x_new)
            if not np.isfinite(x_new):
                return _result(xs, False)
            if abs(x_new - xs[-2]) <= tol * (1 + abs(x_new)):
                return _result(xs, True)
    return _result(xs, False)


@dataclass(frozen=True)
class ContractionCheck:
    """The conditions of Banach's theorem for g on [a, b], checked on a grid.

    Attributes:
        image: (min g, max g) over the grid points.
        self_map: whether a <= g <= b on the grid (g maps [a, b] into itself).
        lipschitz: L, the largest |g'| on the grid (or the largest
            difference quotient if no derivative was given).
        contraction: self_map and L < 1: then g has exactly one fixed point
            in [a, b] and the iteration converges to it from every start in
            [a, b], with |x_k - x*| <= L^k / (1 - L) |x_1 - x_0|.
    """

    image: tuple[float, float]
    self_map: bool
    lipschitz: float

    @property
    def contraction(self) -> bool:
        return self.self_map and self.lipschitz < 1

    def a_priori_bound(self, k: int, step0: float) -> float:
        """L^k / (1 - L) |x_1 - x_0|, the error bound after k steps.

        Raises:
            ValueError: if the conditions of Banach's theorem fail.
        """
        if not self.contraction:
            raise ValueError(
                "the bound needs a contraction that maps [a, b] into itself"
            )
        return self.lipschitz**k / (1 - self.lipschitz) * abs(step0)


def contraction_check(
    g: Callable[[NDArray], ArrayLike],
    a: float,
    b: float,
    dg: Callable[[NDArray], ArrayLike] | None = None,
    n: int = 1001,
) -> ContractionCheck:
    """Check numerically whether g is a contraction of [a, b] into itself.

    Banach's theorem needs both: g([a, b]) inside [a, b] and |g'| <= L < 1
    on [a, b]. A fixed point with |g'(x*)| < 1 always has such an interval
    around it, but a given interval may fail either test: the self-map
    condition is the one that is easily forgotten. g and dg are evaluated
    at n equally spaced points (vectorised), so this is a check, not a
    proof; it is exact for the extreme values of monotone or quadratic g
    whose vertex lies on the grid.

    Raises:
        ValueError: unless a < b and n >= 2.

    Cost: n evaluations of g (and of dg).
    """
    if not a < b:
        raise ValueError(f"need a < b, got a = {a}, b = {b}")
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    x = np.linspace(a, b, n)
    gx = np.asarray(g(x), dtype=np.float64) * np.ones(n)
    if dg is None:
        L = float(np.max(np.abs(np.diff(gx) / np.diff(x))))
    else:
        L = float(np.max(np.abs(np.asarray(dg(x), dtype=np.float64) * np.ones(n))))
    lo, hi = float(gx.min()), float(gx.max())
    eps = 1e-12 * max(1.0, abs(a), abs(b))
    return ContractionCheck((lo, hi), bool(lo >= a - eps and hi <= b + eps), L)


def newton(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    tol: float = 1e-12,
    maxiter: int = 50,
) -> RootResult:
    """Newton's method x <- x - f(x) / f'(x).

    Quadratic convergence near a simple root (the number of correct digits
    doubles per step), but only locally: far from the root it can diverge.
    It is the limit of the secant method when its two points coincide, and
    on a linear f it lands on the root in one step from any x0.
    Stops when |step| <= tol (1 + |x|), or at once if f(x_k) == 0.

    A zero derivative at a later iterate (a horizontal tangent, or f'
    underflowing to 0 far out, as for arctan with 1 / (1 + x^2)) makes the
    step infinite: the next iterate is +-inf and the run ends with
    converged=False, like any other divergence.

    Raises:
        ValueError: if f'(x0) == 0 while f(x0) != 0 (the first step does
            not exist: choose another start).

    Cost: one evaluation of f and f' per step.
    """
    xs = [float(x0)]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for k in range(maxiter):
            x = xs[-1]
            try:
                fx = f(x)
                if fx == 0:
                    return _result([*xs, x], True)
                d = df(x)
                if d == 0 and k == 0:
                    raise ValueError(f"zero derivative at the start x0 = {x}")
                # float64 division: a zero derivative gives an infinite step
                x_new = float(x - np.float64(fx) / np.float64(d))
            except OverflowError:  # plain Python floats overflow by raising
                x_new = np.inf
            xs.append(x_new)
            if not np.isfinite(x_new):
                return _result(xs, False)
            if abs(x_new - x) <= tol * (1 + abs(x_new)):
                return _result(xs, True)
    return _result(xs, False)


def secant(
    f: Callable[[float], float],
    x0: float,
    x1: float,
    tol: float = 1e-12,
    maxiter: int = 50,
) -> RootResult:
    """Secant method: Newton with f' replaced by the slope through the last
    two iterates.

    Order (1 + sqrt 5)/2 ~ 1.618 with only one new evaluation of f per step,
    so per evaluation it is often faster than Newton.

    Equal function values at two later iterates (a horizontal secant, or f
    saturating far out, as arctan does at +-pi/2) make the step infinite:
    the next iterate is +-inf and the run ends with converged=False, like
    any other divergence (as in newton).

    Raises:
        ValueError: if f(x0) == f(x1) and neither is a root (the first step
            does not exist: choose other start points).

    Cost: one evaluation of f per step.
    """
    xs = [float(x0), float(x1)]
    f0, f1 = f(x0), f(x1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for k in range(maxiter):
            if f1 == 0:
                return _result(xs, True)
            if f1 == f0 and k == 0:
                raise ValueError(
                    "f(x0) == f(x1): the secant through the start points is horizontal"
                )
            try:
                # float64 division: equal values give an infinite step
                x_new = float(xs[-1] - f1 * (xs[-1] - xs[-2]) / np.float64(f1 - f0))
            except OverflowError:  # plain Python floats overflow by raising
                x_new = np.inf
            xs.append(x_new)
            if not np.isfinite(x_new):
                return _result(xs, False)
            if abs(x_new - xs[-2]) <= tol * (1 + abs(x_new)):
                return _result(xs, True)
            try:
                f0, f1 = f1, f(x_new)
            except OverflowError:
                return _result(xs, False)
    return _result(xs, False)


_RF_VARIANTS = ("plain", "illinois")


def regula_falsi(
    f: Callable[[float], float],
    a: float,
    b: float,
    variant: str = "plain",
    tol: float = 1e-12,
    maxiter: int = 1000,
) -> RootResult:
    """Regula falsi (false position): bisection's bracket, the secant's cut.

    The new point c = b - f(b) (b - a) / (f(b) - f(a)) is where the chord
    through (a, f(a)) and (b, f(b)) crosses zero; it replaces the endpoint
    with the same sign of f, so the root always stays bracketed. For convex
    or concave f one endpoint never moves and the method is only linear.
    variant="illinois" halves the stored f-value of an endpoint that is kept
    a second time in a row; this pulls the chord over and gives order
    3^(1/3) ~ 1.44 (a cycle of three steps has order 3).

    The iterates are the points c. Stops when f(c) == 0 or
    |c_k - c_{k-1}| <= tol (1 + |c_k|) (the bracket width is no criterion:
    one end may never move).

    Raises:
        ValueError: if variant is unknown, f(a) or f(b) is not finite, or
            they have the same sign. A non-finite f(c) at a new point ends
            the run with converged=False.

    Cost: one evaluation of f per step.
    """
    if variant not in _RF_VARIANTS:
        raise ValueError(f"variant must be one of {_RF_VARIANTS}, got {variant!r}")
    a, b = float(a), float(b)
    fa, fb = float(f(a)), float(f(b))
    if not (np.isfinite(fa) and np.isfinite(fb)):
        raise ValueError(f"f(a) and f(b) must be finite, got {fa} and {fb}")
    if fa == 0:
        return _result([a], True)
    if fb == 0:
        return _result([b], True)
    if np.sign(fa) == np.sign(fb):
        raise ValueError("f(a) and f(b) must have opposite signs")
    illinois = variant == "illinois"
    cs: list[float] = []
    kept = 0  # +1: a kept in the last step(s), -1: b kept
    for _ in range(maxiter):
        c = b - fb * (b - a) / (fb - fa)
        cs.append(c)
        fc = float(f(c))
        if not np.isfinite(fc):
            return _result(cs, False)
        if fc == 0 or (len(cs) > 1 and abs(c - cs[-2]) <= tol * (1 + abs(c))):
            return _result(cs, True)
        if np.sign(fc) == np.sign(fa):  # c replaces a, b is kept
            a, fa = c, fc
            if illinois and kept == -1:
                fb *= 0.5
            kept = -1
        else:  # c replaces b, a is kept
            b, fb = c, fc
            if illinois and kept == 1:
                fa *= 0.5
            kept = 1
    return _result(cs, False)


# --------------------------------------------------------------------------
# Systems
# --------------------------------------------------------------------------


def newton_system(
    F: Callable[[NDArray], ArrayLike],
    J: Callable[[NDArray], ArrayLike],
    x0: ArrayLike,
    tol: float = 1e-12,
    maxiter: int = 50,
    damping: str = "none",
    c: float = 1e-4,
    max_halvings: int = 30,
    jacobian_every: int | None = 1,
) -> RootResult:
    """Newton's method for F(x) = 0, F: R^d -> R^d.

    Each step solves the linear system J(x_k) s = -F(x_k) with Gaussian
    elimination (chapter 4, J = L R with partial pivoting) and sets
    x_{k+1} = x_k + t s; the inverse of J is never formed. Stops when the
    full Newton step is small, ||s|| <= tol (1 + ||x||); a non-finite
    iterate or step counts as divergence.

    damping="none" takes t = 1 (plain Newton, only locally convergent).
    damping="armijo" globalises it: s is a descent direction of
    phi(x) = 1/2 ||F(x)||^2 with slope grad phi . s = -||F||^2, so the first
    t in 1, 1/2, 1/4, ... with ||F(x + t s)||^2 <= (1 - 2 c t) ||F(x)||^2 is
    taken (at most max_halvings halvings). Near the root t = 1 is accepted
    and the quadratic convergence is kept.

    jacobian_every saves Jacobians and factorisations: the Jacobian is
    evaluated and factorised only in steps 0, m, 2m, ... (m =
    jacobian_every) and the LU factors are reused in between, so those
    steps cost O(d^2). m = 1 is Newton, m > 1 the Shamanskii method (order
    m + 1 per Jacobian), None the chord method (J(x_0) for every step:
    linear convergence, the cheapest steps).

    Raises:
        ValueError: if damping is unknown, unless 0 < c < 1/2 and
            max_halvings >= 0, if jacobian_every is not None or >= 1, if
            damping="armijo" is combined with Jacobian reuse (the descent
            argument needs the current Jacobian), if x0 is complex, or if
            a Jacobian is singular to working precision.

    Cost: one evaluation of F per step; one evaluation of J and one
    O(d^3) factorisation per Jacobian step, O(d^2) for the solve. With
    damping="armijo" also one evaluation of F per trial t, t = 1
    included, so an undamped step costs two (the accepted point is
    evaluated again at the start of the next step).
    """
    if damping not in ("none", "armijo"):
        raise ValueError(f"damping must be 'none' or 'armijo', got {damping!r}")
    if not 0 < c < 0.5:
        raise ValueError(f"c must satisfy 0 < c < 1/2, got {c}")
    if max_halvings < 0:
        raise ValueError(f"max_halvings must be >= 0, got {max_halvings}")
    if jacobian_every is not None and jacobian_every < 1:
        raise ValueError(f"jacobian_every must be None or >= 1, got {jacobian_every}")
    if damping == "armijo" and jacobian_every != 1:
        raise ValueError("damping='armijo' needs jacobian_every=1")
    _reject_complex(x0, "x0")
    xs = [np.array(x0, dtype=np.float64)]
    factors = None
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(maxiter):
            x = xs[-1]
            Fx = np.asarray(F(x), dtype=np.float64)
            if factors is None or (
                jacobian_every is not None and k % jacobian_every == 0
            ):
                factors = lu_partial_pivot(J(x))
            s = lu_solve(*factors, -Fx)
            if damping == "none":
                x_new = x + s
            else:
                x_new = _armijo_halving(F, x, Fx, s, c, max_halvings)
            xs.append(x_new)
            step = np.linalg.norm(s)  # overflows to inf when diverging
            if not (np.all(np.isfinite(x_new)) and np.isfinite(step)):
                return _result(xs, False)
            if step <= tol * (1 + np.linalg.norm(x_new)):
                return _result(xs, True)
    return _result(xs, False)


def _armijo_halving(
    F: Callable[[NDArray], ArrayLike],
    x: NDArray[np.float64],
    Fx: NDArray[np.float64],
    s: NDArray[np.float64],
    c: float,
    max_halvings: int,
) -> NDArray[np.float64]:
    """x + t s for the first t = 2^-j with sufficient decrease of ||F||^2."""
    phi0 = float(Fx @ Fx)
    t = 1.0
    for _ in range(max_halvings + 1):
        x_new = x + t * s
        F_new = np.asarray(F(x_new), dtype=np.float64)
        phi = float(F_new @ F_new)
        if np.isfinite(phi) and phi <= (1 - 2 * c * t) * phi0:
            return x_new
        t *= 0.5
    return x_new  # the last step tried (t = 2^-max_halvings), not an untested one


def _fd_jacobian(
    F: Callable[[NDArray], ArrayLike], x: NDArray[np.float64], Fx: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Forward differences with the sqrt(eps) step of chapter 1."""
    J = np.empty((Fx.size, x.size))
    for j in range(x.size):
        h = np.sqrt(np.finfo(np.float64).eps) * max(1.0, abs(x[j]))
        xh = x.copy()
        xh[j] += h
        J[:, j] = (np.asarray(F(xh), dtype=np.float64) - Fx) / h
    return J


def broyden(
    F: Callable[[NDArray], ArrayLike],
    x0: ArrayLike,
    J0: ArrayLike | None = None,
    tol: float = 1e-12,
    maxiter: int = 100,
    inverse_update: bool = False,
) -> RootResult:
    """Broyden's ("good") method: Newton with a Jacobian built from secants.

    B_0 = J0 (default: forward differences at x0). Each step solves
    B_k s = -F(x_k), sets x_{k+1} = x_k + s, and updates

        B_{k+1} = B_k + (y - B_k s) s^T / (s^T s),   y = F(x_{k+1}) - F(x_k),

    the smallest change (in the Frobenius norm) that satisfies the secant
    equation B_{k+1} s = y. Since B_k s = -F(x_k), the defect y - B_k s is
    simply F(x_{k+1}). No derivatives after the start; convergence is
    superlinear (e_{k+1} / e_k -> 0) though not quadratic. Stops when
    ||s|| <= tol (1 + ||x||) or F(x) == 0.

    inverse_update=True stores H_k = B_k^-1 instead (one O(d^3) inversion at
    the start) and updates it with the Sherman-Morrison formula for the
    inverse of a rank-1 update,

        H_{k+1} = H_k + (s - H_k y) s^T H_k / (s^T H_k y),

    so every step is s = -H_k F(x_k): O(d^2) instead of a new O(d^3)
    solve. The iterates are the same up to rounding.

    Raises:
        ValueError: if x0 or J0 is complex, J0 has the wrong shape, some
            B_k is singular to working precision, or (inverse_update)
            s^T H_k y = 0.

    Cost: one evaluation of F, one O(d^3) solve and an O(d^2) rank-1 update
    per step (only O(d^2) with inverse_update), plus d + 1 evaluations of F
    at the start if J0 is None.
    """
    _reject_complex(x0, "x0")
    _reject_complex(J0, "J0")
    x = np.array(x0, dtype=np.float64)
    Fx = np.asarray(F(x), dtype=np.float64)
    if J0 is None:
        B = _fd_jacobian(F, x, Fx)
    else:
        B = np.array(J0, dtype=np.float64)
        if B.shape != (Fx.size, x.size):
            raise ValueError(f"J0 must have shape {(Fx.size, x.size)}, got {B.shape}")
    H = lu_solve(*lu_partial_pivot(B), np.eye(x.size)) if inverse_update else None
    xs = [x.copy()]
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(maxiter):
            if not np.any(Fx):
                return _result(xs, True)
            s = -(H @ Fx) if H is not None else gauss_solve(B, -Fx)
            x = x + s
            xs.append(x.copy())
            step = np.linalg.norm(s)
            if not (np.all(np.isfinite(x)) and np.isfinite(step)):
                return _result(xs, False)
            if step <= tol * (1 + np.linalg.norm(x)):
                return _result(xs, True)
            F_new = np.asarray(F(x), dtype=np.float64)
            y = F_new - Fx
            if H is not None:
                sH = s @ H
                denom = float(sH @ y)
                if denom == 0:
                    raise ValueError("Sherman-Morrison update breaks down: s^T H y = 0")
                H = H + np.outer(s - H @ y, sH) / denom
            else:
                B = B + np.outer(y - B @ s, s) / float(s @ s)
            Fx = F_new
    return _result(xs, False)


def inexact_newton(
    F: Callable[[NDArray], ArrayLike],
    J: Callable[[NDArray], ArrayLike | Operator],
    x0: ArrayLike,
    forcing: float = 0.1,
    tol: float = 1e-12,
    maxiter: int = 50,
    inner_maxiter: int | None = None,
) -> RootResult:
    """Inexact Newton: solve J(x_k) s = -F(x_k) only roughly, with GMRES.

    For large sparse systems even one LU factorisation per step is too
    expensive, while an iterative solver gives an approximate s cheaply.
    The inner GMRES stops at the relative residual
    ||J s + F|| <= forcing ||F||; a constant forcing term eta < 1 gives
    linear convergence with a factor about eta, and the smaller eta, the
    closer to Newton's quadratic convergence (at the price of more inner
    steps). J(x) may return a matrix or any operator iterative.gmres
    accepts, e.g. a LinearOperator for Jacobian-vector products only.

    Args:
        forcing: eta in (0, 1), the relative tolerance of the inner solve.
        inner_maxiter: GMRES steps per Newton step (default: GMRES's).

    Raises:
        ValueError: unless 0 < forcing < 1, or if x0 is complex.

    Cost: one evaluation of F and of J per step, plus the GMRES steps
    (one product with J each).
    """
    if not 0 < forcing < 1:
        raise ValueError(f"forcing must lie in (0, 1), got {forcing}")
    _reject_complex(x0, "x0")
    xs = [np.array(x0, dtype=np.float64)]
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(maxiter):
            x = xs[-1]
            Fx = np.asarray(F(x), dtype=np.float64)
            if not np.any(Fx):
                return _result(xs, True)
            s = gmres(J(x), -Fx, tol=forcing, restart=None, maxiter=inner_maxiter).x
            x_new = x + s
            xs.append(x_new)
            step = np.linalg.norm(s)
            if not (np.all(np.isfinite(x_new)) and np.isfinite(step)):
                return _result(xs, False)
            if step <= tol * (1 + np.linalg.norm(x_new)):
                return _result(xs, True)
    return _result(xs, False)


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------


def estimated_order(errors: ArrayLike) -> float:
    """Measured convergence order q from consecutive errors e_k.

    If e_{k+1} ~ C e_k^q, then q ~ log(e_{k+1}/e_k) / log(e_k/e_{k-1}). Uses
    the errors inside (1e-14, 1) as long as they strictly decrease (before
    rounding takes over) and returns the median of the last three estimates.

    Raises:
        ValueError: if fewer than three usable errors remain.

    Cost: O(len(errors)).
    """
    e = np.asarray(errors, dtype=np.float64)
    e = e[(e > 1e-14) & (e < 1)]
    usable = [e[0]] if len(e) else []
    for value in e[1:]:
        if value >= usable[-1]:
            break
        usable.append(value)
    if len(usable) < 3:
        raise ValueError("need at least three decreasing errors in (1e-14, 1)")
    v = np.array(usable)
    q = np.log(v[2:] / v[1:-1]) / np.log(v[1:-1] / v[:-2])
    return float(np.median(q[-3:]))


# --------------------------------------------------------------------------
# Visualisation
# --------------------------------------------------------------------------


def newton_fractal(
    roots: ArrayLike,
    extent: tuple[float, float, float, float] = (-2.0, 2.0, -2.0, 2.0),
    resolution: int = 400,
    maxiter: int = 40,
    tol: float = 1e-8,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Basins of attraction of Newton's method for p(z) = prod (z - r_k).

    Runs complex Newton from every point of a resolution x resolution grid,
    vectorised. For a polynomial given by its roots, p/p' = 1 / sum 1/(z - r_k),
    so a step is z <- z - 1 / sum_k 1/(z - r_k). A point is frozen as soon as
    it is within tol of a root (otherwise hitting a root exactly would turn it
    into nan).

    Args:
        roots: the roots r_k (complex).
        extent: (re_min, re_max, im_min, im_max) of the grid.
        resolution: grid points per direction.
        maxiter: Newton steps per point.
        tol: distance at which a point counts as converged.

    Returns:
        (basin, iterations), both of shape (resolution, resolution). Row 0 is
        the top (imag = im_max), so imshow needs no flip. basin holds the
        index of the root reached, or -1; iterations the step at which it was
        reached (maxiter if never).

    Cost: O(resolution^2 * maxiter * len(roots)).
    """
    r = np.asarray(roots, dtype=np.complex128)
    re_min, re_max, im_min, im_max = extent
    re = np.linspace(re_min, re_max, resolution)
    im = np.linspace(im_max, im_min, resolution)
    z = re[None, :] + 1j * im[:, None]
    basin = np.full(z.shape, -1, dtype=np.intp)
    iterations = np.full(z.shape, maxiter, dtype=np.intp)
    active = np.ones(z.shape, dtype=bool)
    with np.errstate(all="ignore"):
        for k in range(maxiter + 1):
            for j, root in enumerate(r):
                hit = active & (np.abs(z - root) < tol)
                basin[hit] = j
                iterations[hit] = k
                active &= ~hit
            if k == maxiter or not active.any():
                break
            za = z[active]
            z[active] = za - 1.0 / np.sum(1.0 / (za[:, None] - r), axis=1)
    return basin, iterations


def chaos_game(
    maps: ArrayLike,
    n_points: int = 20_000,
    weights: ArrayLike | None = None,
    rng: np.random.Generator | int = 0,
    burn_in: int = 20,
) -> NDArray[np.float64]:
    """Points of the self-similar set left invariant by a few contractions.

    An iterated function system is a list of affine contractions
    w_i(x) = A_i x + t_i of the plane. Banach's theorem, applied to the map
    S -> w_1(S) u ... u w_k(S) on compact sets, gives exactly one set that
    is a fixed point: the attractor, made of k shrunken copies of itself
    (a fractal for suitable maps). The chaos game finds it by iterating
    x <- w_i(x) with a randomly chosen i in every step; after a few steps
    the points lie on the attractor up to rounding. Computer graphics
    builds plants, clouds and coastlines this way, from a handful of
    numbers.

    Args:
        maps: shape (k, 2, 3), map i as the matrix [A_i | t_i].
        n_points: points returned.
        weights: probabilities of the maps (default: proportional to
            max(|det A_i|, 0.01), the area factor of each map, so that all
            parts fill evenly and a flat map, such as the stem of a fern,
            is still chosen now and then).
        rng: seed or generator.
        burn_in: steps discarded at the start.

    Returns:
        Array of shape (n_points, 2).

    Raises:
        ValueError: on a wrong shape, a map that is not a contraction
            (spectral norm of A_i >= 1), weights that do not fit,
            n_points < 1 or burn_in < 0.

    Cost: O(n_points + burn_in).
    """
    if n_points < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points}")
    if burn_in < 0:
        raise ValueError(f"burn_in must be >= 0, got {burn_in}")
    W = np.array(maps, dtype=np.float64)
    if W.ndim != 3 or W.shape[1:] != (2, 3) or len(W) == 0:
        raise ValueError(f"maps must have shape (k, 2, 3), got {W.shape}")
    A, t = W[:, :, :2], W[:, :, 2]
    if np.any(np.linalg.norm(A, 2, axis=(1, 2)) >= 1):
        raise ValueError("every map must be a contraction (||A_i||_2 < 1)")
    if weights is None:
        p = np.maximum(np.abs(np.linalg.det(A)), 0.01)
    else:
        p = np.asarray(weights, dtype=np.float64)
        if p.shape != (len(W),) or np.any(p < 0) or p.sum() <= 0:
            raise ValueError(
                "weights must be k non-negative numbers with a positive sum"
            )
    p = p / p.sum()
    gen = np.random.default_rng(rng)
    choice = gen.choice(len(W), size=n_points + burn_in, p=p)
    out = np.empty((n_points, 2))
    x = np.zeros(2)
    for step, i in enumerate(choice):
        x = A[i] @ x + t[i]
        if step >= burn_in:
            out[step - burn_in] = x
    return out
