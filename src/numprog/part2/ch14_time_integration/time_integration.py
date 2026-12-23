"""Chapter 2.2: time integration II, for stiff, split and long problems.

Chapter 5 met stiffness: explicit methods are only stable for small steps,
and implicit Euler is stable for all steps but only first order. This
chapter collects the methods that do better.

- Linear multistep methods (Adams-Bashforth, Adams-Moulton, BDF) are data:
  two coefficient vectors (alpha, beta). Their order follows from linear
  conditions on the coefficients, their zero-stability from the roots of
  rho(zeta) = sum alpha_j zeta^j, their stability region from the boundary
  locus z = rho(e^{i theta}) / sigma(e^{i theta}). Dahlquist's second
  barrier: an A-stable multistep method has order at most 2 (BDF2,
  trapezoid). BDF up to order 6 is zero-stable and very good for stiff
  problems; BDF7 is not zero-stable at all.
- Implicit Runge-Kutta methods (Gauss, Radau IIA) reach high order and
  A-stability at once; Radau IIA is also L-stable (R(-inf) = 0).
- Splitting (Lie, Strang) and IMEX treat each part of y' = A(y) + B(y)
  with the method it deserves.
- Exponential integrators solve the stiff linear part exactly, via the
  phi-functions phi_k(z) = sum_j z^j / (j + k)!.
- Space discretisations have dispersion: semi_discrete_symbol shows how
  fast a wave of each wavelength really travels.
- Parareal parallelises in time: a cheap coarse solver predicts, an
  expensive fine one corrects in parallel.

Contents:
    multistep       LinearMultistep, bdf, AB1..AB4, AM1..AM3, BDF1..BDF6,
                    error_constants, root_condition, boundary_locus,
                    absolutely_stable, lmm_solve
    implicit RK     ImplicitRK, GAUSS1, GAUSS2, RADAU_IIA2, RADAU_IIA3,
                    irk_stability_function, irk_solve
    explicit RK     SSP_RK3 (Butcher tableau for chapter 5's explicit_rk)
    errors          NewtonFailure (a ValueError with the failure time .t)
    matrix functions expm, phi_functions
    splitting       lie_splitting, strang_splitting
    stiff linear    imex_euler, exponential_euler, etd2
    dispersion      semi_discrete_symbol
    parallel in time parareal, parareal_speedup

Conventions:
    - Problems are y' = f(t, y) as in chapter 5 (ode.py); solvers return
      (t, Y) with Y[k] = y(t[k]).
    - Implicit methods take an optional jac(t, y); without it they use
      ode.numerical_jacobian.
    - Multistep coefficients: alpha_k = 1 (normalised), the method is
      sum_j alpha_j y_{n+j} = h sum_j beta_j f_{n+j}, j = 0 .. k.
"""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import comb, factorial

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch04_direct_solvers.linear_direct import (
    gauss_solve,
    lu_partial_pivot,
    lu_solve,
)
from numprog.part1.ch05_odes import ode
from numprog.part1.ch06_iterative_methods.roots import newton_system

Array = NDArray[np.float64]
RHS = Callable[[float, Array], ArrayLike]


class NewtonFailure(ValueError):
    """The Newton iteration of an implicit step did not converge.

    Attributes:
        t: time (float) of the step that failed; the solution is valid up
            to the previous step. A smaller dt usually helps.

    A subclass of ValueError, so ``except ValueError`` still catches it.
    """

    def __init__(self, message: str, t: float) -> None:
        super().__init__(message)
        self.t = float(t)


# --------------------------------------------------------------------------
# Linear multistep methods as data
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LinearMultistep:
    """sum_{j=0}^k alpha_j y_{n+j} = h sum_{j=0}^k beta_j f(t_{n+j}, y_{n+j}).

    Attributes:
        name: for labels.
        alpha, beta: coefficient vectors of length k + 1, alpha[-1] = 1.
    """

    name: str
    alpha: tuple[Fraction, ...]
    beta: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        if len(self.alpha) != len(self.beta) or len(self.alpha) < 2:
            raise ValueError("alpha and beta must have the same length >= 2")
        if self.alpha[-1] != 1:
            raise ValueError("alpha must be normalised to alpha_k = 1")

    @property
    def steps(self) -> int:
        return len(self.alpha) - 1

    @property
    def explicit(self) -> bool:
        return self.beta[-1] == 0

    def order_conditions(self, q_max: int = 8) -> list[Fraction]:
        """C_q = sum_j alpha_j j^q / q! - sum_j beta_j j^(q-1) / (q-1)!, q = 0..q_max.

        The local error of the method is C_{p+1} h^(p+1) y^(p+1) + ..., so
        the order is the largest p with C_0 = ... = C_p = 0. Computed in
        exact rational arithmetic.
        """
        out = []
        for q in range(q_max + 1):
            c = sum(Fraction(a) * Fraction(j) ** q for j, a in enumerate(self.alpha))
            c /= factorial(q)
            if q >= 1:
                c -= sum(
                    Fraction(b) * Fraction(j) ** (q - 1)
                    for j, b in enumerate(self.beta)
                ) / factorial(q - 1)
            out.append(c)
        return out

    @property
    def order(self) -> int:
        """Largest p with C_0 = ... = C_p = 0 (0 if inconsistent)."""
        C = self.order_conditions(2 * self.steps + 1)  # p <= 2 k always
        p = -1
        while p + 1 < len(C) and C[p + 1] == 0:
            p += 1
        return max(p, 0)

    def rho_sigma(self, zeta: ArrayLike) -> tuple[NDArray, NDArray]:
        """rho(zeta) = sum alpha_j zeta^j and sigma(zeta) = sum beta_j zeta^j."""
        z = np.asarray(zeta, dtype=np.complex128)
        rho = sum(float(a) * z**j for j, a in enumerate(self.alpha))
        sigma = sum(float(b) * z**j for j, b in enumerate(self.beta))
        return rho, sigma


def _lmm(name: str, alpha: list, beta: list) -> LinearMultistep:
    return LinearMultistep(
        name, tuple(Fraction(a) for a in alpha), tuple(Fraction(b) for b in beta)
    )


def bdf(k: int) -> LinearMultistep:
    """The k-step backward differentiation formula, derived (not typed in):

        sum_{j=1}^k (1/j) nabla^j y_{n+1} = h f_{n+1},

    with the backward difference nabla y_{n+1} = y_{n+1} - y_n. It
    differentiates the interpolation polynomial through y_{n+1-k}..y_{n+1}
    at the newest point. Order k; zero-stable only for k <= 6.

    Raises:
        ValueError: if k < 1.

    Cost: O(k^2) exact fraction operations.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    coeff = [Fraction(0)] * (k + 1)  # coeff[m] multiplies y_{n+1-m}
    for j in range(1, k + 1):
        for m in range(j + 1):
            coeff[m] += Fraction((-1) ** m * comb(j, m), j)
    lead = coeff[0]
    alpha = [coeff[k - j] / lead for j in range(k + 1)]  # alpha_j for y_{n+1-k+j}
    beta = [Fraction(0)] * k + [Fraction(1) / lead]
    return LinearMultistep(f"BDF{k}", tuple(alpha), tuple(beta))


AB1 = _lmm("AB1 (explicit Euler)", [-1, 1], [1, 0])
AB2 = _lmm("AB2", [0, -1, 1], [Fraction(-1, 2), Fraction(3, 2), 0])
AB3 = _lmm(
    "AB3", [0, 0, -1, 1], [Fraction(5, 12), Fraction(-16, 12), Fraction(23, 12), 0]
)
AB4 = _lmm(
    "AB4",
    [0, 0, 0, -1, 1],
    [Fraction(-9, 24), Fraction(37, 24), Fraction(-59, 24), Fraction(55, 24), 0],
)
AM1 = _lmm("AM1 (trapezoid)", [-1, 1], [Fraction(1, 2), Fraction(1, 2)])
AM2 = _lmm("AM2", [0, -1, 1], [Fraction(-1, 12), Fraction(8, 12), Fraction(5, 12)])
AM3 = _lmm(
    "AM3",
    [0, 0, -1, 1],
    [Fraction(1, 24), Fraction(-5, 24), Fraction(19, 24), Fraction(9, 24)],
)
BDF1, BDF2, BDF3, BDF4, BDF5, BDF6 = (bdf(k) for k in range(1, 7))
MULTISTEP = {
    m.name: m
    for m in (AB1, AB2, AB3, AB4, AM1, AM2, AM3, BDF1, BDF2, BDF3, BDF4, BDF5, BDF6)
}


def error_constants(lmm: LinearMultistep) -> Fraction:
    """C_{p+1} / sigma(1): the normalised error constant of a method of order p.

    Cost: the order conditions, O(k) exact fraction operations each.
    """
    C = lmm.order_conditions(lmm.order + 1)
    return C[-1] / sum(lmm.beta)


def root_condition(lmm: LinearMultistep) -> tuple[bool, NDArray[np.complex128]]:
    """Zero-stability: all roots of rho in |zeta| <= 1, those on the circle simple.

    Returns (holds, roots). Without it errors grow without bound even for
    y' = 0 (Dahlquist's equivalence: convergence = consistency + zero-
    stability).

    Cost: one polynomial root solve, O(k^3) (companion matrix eigenvalues).
    """
    coeffs = [float(a) for a in reversed(lmm.alpha)]
    r = np.roots(coeffs)
    ok = True
    for z in r:
        m = abs(z)
        if m > 1 + 1e-9:
            ok = False
        elif abs(m - 1) <= 1e-9 and np.sum(np.abs(r - z) < 1e-6) > 1:
            ok = False
    return ok, r


def boundary_locus(lmm: LinearMultistep, n: int = 721) -> NDArray[np.complex128]:
    """z(theta) = rho(e^{i theta}) / sigma(e^{i theta}): the curve on which a
    root of rho(zeta) - z sigma(zeta) has modulus 1. The stability region is
    bounded by (parts of) it.

    Cost: O(n k) for rho and sigma at n points.
    """
    theta = np.linspace(0, 2 * np.pi, n)
    rho, sigma = lmm.rho_sigma(np.exp(1j * theta))
    with np.errstate(divide="ignore", invalid="ignore"):
        return rho / sigma


def absolutely_stable(lmm: LinearMultistep, z: ArrayLike) -> NDArray[np.bool_]:
    """Whether every root of rho(zeta) - z sigma(zeta) has modulus <= 1 and
    those of modulus 1 are simple: then y' = lambda y with z = lambda h stays
    bounded. Elementwise in z. False at the pole z = alpha_k / beta_k of an
    implicit method, where the step has no solution.

    Cost: one polynomial root solve per point, O(k^3) each.
    """
    z = np.atleast_1d(np.asarray(z, dtype=np.complex128))
    a = np.array([float(x) for x in lmm.alpha])
    b = np.array([float(x) for x in lmm.beta])
    out = np.empty(z.shape, dtype=bool)
    for idx, zz in np.ndenumerate(z):
        c = (a - zz * b)[::-1]
        if abs(c[0]) < 1e-14:  # the pole: one root is at infinity
            out[idx] = False
            continue
        r = np.roots(c)
        on_circle = r[np.abs(np.abs(r) - 1) <= 1e-9]
        simple = all(np.sum(np.abs(on_circle - w) < 1e-6) == 1 for w in on_circle)
        out[idx] = np.max(np.abs(r)) <= 1 + 1e-10 and simple
    return out


def lmm_solve(
    lmm: LinearMultistep,
    f: RHS,
    t_span: tuple[float, float],
    y0: ArrayLike,
    dt: float,
    jac: Callable | None = None,
    tol: float = 1e-12,
) -> tuple[Array, Array]:
    """Run a linear multistep method with fixed step dt.

    The k - 1 missing start values come from RK4 (explicit methods) or the
    L-stable Radau IIA (implicit methods, which are meant for stiff problems
    where RK4 would blow up in the start steps), with the same step. An
    implicit method solves

        y_{n+k} - h beta_k f(t_{n+k}, y_{n+k})
            = h sum_{j<k} beta_j f_{n+j} - sum_{j<k} alpha_j y_{n+j}

    by Newton's method, started from the previous value.

    Raises:
        NewtonFailure: if Newton fails or meets a singular Jacobian (dt too
            large for the nonlinearity); its .t is the time of the failed step.

    Cost: explicit methods one evaluation of f per step (k - 1 RK4 or Radau
    start steps first). Implicit methods add per step a few Newton
    iterations, each an evaluation of f, a Jacobian (d + 1 more evaluations
    of f without jac) and an O(d^3) dense solve.
    """
    t, h = ode._time_grid(t_span, dt)
    k = lmm.steps
    y = ode._state(y0)
    Y = np.empty((len(t), y.size))
    Y[0] = y
    n_start = min(k, len(t)) - 1
    if n_start > 0:  # start values: RK4 for explicit, Radau IIA for implicit
        span = (t[0], t[n_start])
        if lmm.explicit:
            _, S = ode.integrate(ode.explicit_rk(ode.RK4), f, span, y, h)
        else:
            _, S = irk_solve(RADAU_IIA3, f, span, y, h, jac=jac)
        Y[1 : n_start + 1] = S[1:]
    a = np.array([float(x) for x in lmm.alpha])
    b = np.array([float(x) for x in lmm.beta])
    F = [np.asarray(ode._eval(f, t[j], Y[j])) for j in range(min(k, len(t)))]
    d = Y.shape[1]
    eye = np.eye(d)
    for n in range(len(t) - k):
        rhs = h * sum(b[j] * F[j] for j in range(k)) - sum(
            a[j] * Y[n + j] for j in range(k)
        )
        tk = t[n + k]
        if lmm.explicit:
            y_new = rhs
        else:
            bk = b[k]

            def G(z, tk=tk, rhs=rhs, bk=bk):
                return z - h * bk * ode._eval(f, tk, z) - rhs

            def J(z, tk=tk, bk=bk):
                Jf = jac(tk, z) if jac is not None else ode.numerical_jacobian(f, tk, z)
                return eye - h * bk * np.atleast_2d(Jf)

            try:
                res = newton_system(G, J, Y[n + k - 1], tol=tol)
            except ValueError as err:  # singular Newton matrix
                raise NewtonFailure(
                    f"Newton failed at t = {tk:g} ({err}); try a smaller dt", tk
                ) from err
            if not res.converged:
                raise NewtonFailure(
                    f"Newton failed at t = {tk:g}; try a smaller dt", tk
                )
            y_new = res.x
        Y[n + k] = y_new
        F = F[1:] + [np.asarray(ode._eval(f, tk, y_new))]
    return t, Y


# --------------------------------------------------------------------------
# Implicit Runge-Kutta methods
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ImplicitRK:
    """A (fully) implicit Runge-Kutta method: any s x s matrix A."""

    name: str
    A: Array
    b: Array
    c: Array
    order: int

    @property
    def stages(self) -> int:
        return len(self.b)


_s3 = np.sqrt(3.0)
_s6 = np.sqrt(6.0)
GAUSS1 = ImplicitRK(
    "Gauss 1 (implicit midpoint)",
    np.array([[0.5]]),
    np.array([1.0]),
    np.array([0.5]),
    2,
)
GAUSS2 = ImplicitRK(
    "Gauss 2",
    np.array([[0.25, 0.25 - _s3 / 6], [0.25 + _s3 / 6, 0.25]]),
    np.array([0.5, 0.5]),
    np.array([0.5 - _s3 / 6, 0.5 + _s3 / 6]),
    4,
)
RADAU_IIA2 = ImplicitRK(
    "Radau IIA 2",
    np.array([[5 / 12, -1 / 12], [3 / 4, 1 / 4]]),
    np.array([3 / 4, 1 / 4]),
    np.array([1 / 3, 1.0]),
    3,
)
RADAU_IIA3 = ImplicitRK(
    "Radau IIA 3",
    np.array(
        [
            [(88 - 7 * _s6) / 360, (296 - 169 * _s6) / 1800, (-2 + 3 * _s6) / 225],
            [(296 + 169 * _s6) / 1800, (88 + 7 * _s6) / 360, (-2 - 3 * _s6) / 225],
            [(16 - _s6) / 36, (16 + _s6) / 36, 1 / 9],
        ]
    ),
    np.array([(16 - _s6) / 36, (16 + _s6) / 36, 1 / 9]),
    np.array([(4 - _s6) / 10, (4 + _s6) / 10, 1.0]),
    5,
)
IMPLICIT_RK = {m.name: m for m in (GAUSS1, GAUSS2, RADAU_IIA2, RADAU_IIA3)}

# Shu and Osher (1988): the optimal three-stage, third-order strong
# stability preserving method. Every stage is a convex combination of
# forward Euler steps, so a property that forward Euler keeps for
# dt <= dt_FE (TVD, a maximum principle) survives with the same dt.
# Chapter 2.7 (dg.py) runs it in that convex-combination form with a limiter
# after each stage; this tableau is its Butcher form for stability plots.
SSP_RK3 = ode.ButcherTableau(
    [[0, 0, 0], [1, 0, 0], [1 / 4, 1 / 4, 0]],
    [1 / 6, 1 / 6, 2 / 3],
    [0.0, 1.0, 0.5],
    name="SSP-RK3",
    order=3,
)


def irk_stability_function(method: ImplicitRK, z: ArrayLike) -> NDArray:
    """R(z) = 1 + z b^T (I - z A)^{-1} 1, elementwise in z.

    Cost: one s x s solve per point, O(s^3) each.
    """
    z = np.atleast_1d(np.asarray(z, dtype=np.complex128))
    s = method.stages
    out = np.empty(z.shape, dtype=np.complex128)
    for idx, zz in np.ndenumerate(z):
        M = np.eye(s) - zz * method.A
        out[idx] = 1 + zz * method.b @ np.linalg.solve(M, np.ones(s))
    return out


def irk_solve(
    method: ImplicitRK,
    f: RHS,
    t_span: tuple[float, float],
    y0: ArrayLike,
    dt: float,
    jac: Callable | None = None,
    tol: float = 1e-12,
    maxiter: int = 30,
) -> tuple[Array, Array]:
    """Implicit Runge-Kutta with simplified Newton for the stage values.

    The stages Z_i = y_n + h sum_j a_ij f(t_n + c_j h, y_n + Z_j) - y_n are
    solved together (s d unknowns). Simplified Newton uses one Jacobian
    J = df/dy(t_n, y_n) for all stages and iterations: the matrix
    I - h A (x) J is factored once per step (chapter 4).

    Raises:
        NewtonFailure: if the Newton iteration does not converge or its
            matrix is singular; its .t is the start time of the failed step.

    Cost: per step one Jacobian (d + 1 evaluations of f without jac), one LU
    of the (s d) x (s d) Newton matrix, O((s d)^3), per Newton iteration s
    evaluations of f and an O((s d)^2) solve, and s evaluations of f for the
    final update.
    """
    t, h = ode._time_grid(t_span, dt)
    y = ode._state(y0)
    d, s = y.size, method.stages
    A, b, c = method.A, method.b, method.c
    Y = np.empty((len(t), d))
    Y[0] = y
    for n in range(len(t) - 1):
        tn, yn = t[n], Y[n]
        J = jac(tn, yn) if jac is not None else ode.numerical_jacobian(f, tn, yn)
        M = np.eye(s * d) - h * np.kron(A, np.atleast_2d(J))
        try:
            P, L, R = lu_partial_pivot(M)
        except ValueError as err:  # singular Newton matrix
            raise NewtonFailure(
                f"simplified Newton failed at t = {tn:g} ({err}); try a smaller dt",
                tn,
            ) from err
        Z = np.zeros((s, d))
        for _ in range(maxiter):
            Fz = np.array([ode._eval(f, tn + c[i] * h, yn + Z[i]) for i in range(s)])
            G = (Z - h * A @ Fz).ravel()
            dZ = lu_solve(P, L, R, -G).reshape(s, d)
            Z += dZ
            size = np.linalg.norm(Z)  # inf or nan once the iteration overflows
            if np.isfinite(size) and np.linalg.norm(dZ) <= tol * (1 + size):
                break
        else:
            raise NewtonFailure(
                f"simplified Newton failed at t = {tn:g}; try a smaller dt", tn
            )
        Fz = np.array([ode._eval(f, tn + c[i] * h, yn + Z[i]) for i in range(s)])
        Y[n + 1] = yn + h * b @ Fz
    return t, Y


# --------------------------------------------------------------------------
# Matrix exponential and phi-functions
# --------------------------------------------------------------------------


def expm(M: ArrayLike) -> Array:
    """Matrix exponential by scaling and squaring with a [6/6] Pade approximant.

    e^M = (e^{M / 2^s})^{2^s}: scale until ||M / 2^s|| <= 1/2, where the
    Pade approximant is accurate to rounding, then square s times. (Not the
    eigenvalue route: eigenvectors can be ill-conditioned.)

    Raises:
        ValueError: unless M is square.

    Cost: O(n^3 (q + s)) flops: q = 6 products for the Pade numerator and
    denominator, one LU solve with n right-hand sides, and s squarings,
    s = ceil(log2(2 ||M||_inf)).
    """
    M = np.array(M, dtype=np.float64, ndmin=2)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"M must be square, got shape {M.shape}")
    n = M.shape[0]
    norm = float(np.max(np.sum(np.abs(M), axis=1))) if n else 0.0
    s = max(0, int(np.ceil(np.log2(norm / 0.5)))) if norm > 0.5 else 0
    A = M / 2.0**s
    # Pade [6/6] coefficients c_j = (2q - j)! q! / ((2q)! j! (q - j)!), q = 6
    q = 6
    cs = [
        factorial(2 * q - j)
        * factorial(q)
        / (factorial(2 * q) * factorial(j) * factorial(q - j))
        for j in range(q + 1)
    ]
    X = np.eye(n)
    N = cs[0] * np.eye(n)
    D = cs[0] * np.eye(n)
    for j in range(1, q + 1):
        X = X @ A
        N = N + cs[j] * X
        D = D + (-1) ** j * cs[j] * X
    E = gauss_solve(D, N)  # one factorisation for all n columns
    for _ in range(s):
        E = E @ E
    return E


def phi_functions(Z: ArrayLike, k: int) -> list[Array]:
    """[phi_0(Z), ..., phi_k(Z)] for a square matrix (or scalar) Z.

    phi_0(z) = e^z, phi_1(z) = (e^z - 1)/z, phi_{j+1}(z) = (phi_j(z) - 1/j!)/z,
    computed without the cancellation of these formulas for small z: the
    exponential of the block matrix

        [[Z, I, 0, ..], [0, 0, I, ..], .., [0, .., 0]]  (k + 1 blocks)

    has phi_1(Z), .., phi_k(Z) in its first block row (Saad 1992).

    Cost: one expm of order (k + 1) n.
    """
    Zm = np.array(Z, dtype=np.float64, ndmin=2)
    n = Zm.shape[0]
    big = np.zeros(((k + 1) * n, (k + 1) * n))
    big[:n, :n] = Zm
    for j in range(k):
        big[j * n : (j + 1) * n, (j + 1) * n : (j + 2) * n] = np.eye(n)
    E = expm(big)
    out = [E[:n, :n]] + [E[:n, j * n : (j + 1) * n] for j in range(1, k + 1)]
    return out if np.ndim(Z) >= 2 else [float(o[0, 0]) for o in out]


# --------------------------------------------------------------------------
# Splitting, IMEX, exponential integrators
# --------------------------------------------------------------------------

Flow = Callable[[Array, float, float], Array]  # (y, t, h) -> y after time h


def _split(
    flows: list[tuple[Flow, float, float]],
    t_span: tuple[float, float],
    y0: ArrayLike,
    dt: float,
) -> tuple[Array, Array]:
    """One step applies every (flow, start, length) in turn; start and length
    are fractions of dt, start counted from the beginning of the step."""
    t, h = ode._time_grid(t_span, dt)
    Y = np.empty((len(t), ode._state(y0).size))
    Y[0] = ode._state(y0)
    for n in range(len(t) - 1):
        y, tt = Y[n].copy(), t[n]
        for flow, start, length in flows:
            y = flow(y, tt + start * h, length * h)
        Y[n + 1] = y
    return t, Y


def lie_splitting(
    flow_a: Flow, flow_b: Flow, t_span: tuple[float, float], y0: ArrayLike, dt: float
) -> tuple[Array, Array]:
    """y_{n+1} = Phi_B^h(Phi_A^h(y_n)): first order; the error comes from
    the commutator [A, B] of the two vector fields.

    Cost: one call of flow_a and one of flow_b per step.
    """
    return _split([(flow_a, 0.0, 1.0), (flow_b, 0.0, 1.0)], t_span, y0, dt)


def strang_splitting(
    flow_a: Flow, flow_b: Flow, t_span: tuple[float, float], y0: ArrayLike, dt: float
) -> tuple[Array, Array]:
    """Half a step of A, a full step of B, half a step of A: second order,
    because the symmetric composition cancels the first commutator term.

    Cost: two calls of flow_a and one of flow_b per step (consecutive half
    steps of A could be merged).
    """
    flows = [(flow_a, 0.0, 0.5), (flow_b, 0.0, 1.0), (flow_a, 0.5, 0.5)]
    return _split(flows, t_span, y0, dt)


def imex_euler(
    L: ArrayLike, N: RHS, t_span: tuple[float, float], y0: ArrayLike, dt: float
) -> tuple[Array, Array]:
    """y' = L y + N(t, y): implicit Euler for the stiff linear part L,
    explicit Euler for N. (I - h L) y_{n+1} = y_n + h N(t_n, y_n); the
    matrix is factored once. First order; stable step limited by N only.

    Cost: one O(d^3) LU factorisation, then per step one evaluation of N
    and an O(d^2) solve.
    """
    t, h = ode._time_grid(t_span, dt)
    L = np.array(L, dtype=np.float64, ndmin=2)
    y = ode._state(y0)
    P, Lo, R = lu_partial_pivot(np.eye(y.size) - h * L)
    Y = np.empty((len(t), y.size))
    Y[0] = y
    for n in range(len(t) - 1):
        Y[n + 1] = lu_solve(P, Lo, R, Y[n] + h * ode._eval(N, t[n], Y[n]))
    return t, Y


def exponential_euler(
    L: ArrayLike, N: RHS, t_span: tuple[float, float], y0: ArrayLike, dt: float
) -> tuple[Array, Array]:
    """y_{n+1} = e^{hL} y_n + h phi_1(hL) N(t_n, y_n).

    The variation-of-constants formula with N frozen over the step: exact if
    N is constant, first order otherwise, and stable for any stiffness in L.

    Cost: phi_functions(hL, 1) once, then per step one evaluation of N and
    two O(d^2) matrix-vector products.
    """
    t, h = ode._time_grid(t_span, dt)
    L = np.array(L, dtype=np.float64, ndmin=2)
    E, P1 = phi_functions(h * L, 1)
    Y = np.empty((len(t), L.shape[0]))
    Y[0] = ode._state(y0)
    for n in range(len(t) - 1):
        Y[n + 1] = E @ Y[n] + h * P1 @ ode._eval(N, t[n], Y[n])
    return t, Y


def etd2(
    L: ArrayLike, N: RHS, t_span: tuple[float, float], y0: ArrayLike, dt: float
) -> tuple[Array, Array]:
    """ETD2RK (Cox and Matthews 2002): an exponential Euler predictor a, then

        y_{n+1} = a + h phi_2(hL) (N(t_n + h, a) - N(t_n, y_n)).

    Second order, stable for any stiffness in L.

    Cost: phi_functions(hL, 2) once, then per step two evaluations of N and
    three O(d^2) matrix-vector products.
    """
    t, h = ode._time_grid(t_span, dt)
    L = np.array(L, dtype=np.float64, ndmin=2)
    E, P1, P2 = phi_functions(h * L, 2)
    Y = np.empty((len(t), L.shape[0]))
    Y[0] = ode._state(y0)
    for n in range(len(t) - 1):
        Nn = ode._eval(N, t[n], Y[n])
        a = E @ Y[n] + h * P1 @ Nn
        Y[n + 1] = a + h * P2 @ (ode._eval(N, t[n] + h, a) - Nn)
    return t, Y


# --------------------------------------------------------------------------
# Dispersion of space discretisations
# --------------------------------------------------------------------------


def semi_discrete_symbol(scheme: str, theta: ArrayLike) -> NDArray[np.complex128]:
    """Modified wavenumber kappa(theta) h of a difference operator for d/dx.

    For u = e^{ikx} on a grid with spacing h and theta = k h, the exact
    derivative gives i theta / h; a difference operator gives i kappa(theta) / h.
    Re kappa / theta is the numerical phase speed (1 is exact). For
    u_t + a u_x = 0 with a > 0 a negative Im kappa damps the wave and a
    positive one makes it grow.

        central2:  sin theta                          (O(theta^2) phase error)
        central4:  (8 sin theta - sin 2 theta) / 6    (O(theta^4))
        upwind1:   sin theta - i (1 - cos theta)      (damps, O(theta))

    Raises:
        ValueError: for an unknown scheme.

    Cost: O(len(theta)).
    """
    th = np.asarray(theta, dtype=np.float64)
    if scheme == "central2":
        return np.sin(th).astype(np.complex128)
    if scheme == "central4":
        return ((8 * np.sin(th) - np.sin(2 * th)) / 6).astype(np.complex128)
    if scheme == "upwind1":
        return np.sin(th) - 1j * (1 - np.cos(th))
    raise ValueError(f"unknown scheme {scheme!r}")


# --------------------------------------------------------------------------
# Parallel in time: Parareal
# --------------------------------------------------------------------------

Propagator = Callable[[Array, float, float], Array]  # (y, t0, t1) -> y(t1)


def parareal(
    coarse: Propagator,
    fine: Propagator,
    t_span: tuple[float, float],
    y0: ArrayLike,
    N: int,
    K: int,
) -> tuple[Array, Array]:
    """Parareal (Lions, Maday, Turinici 2001) on N time slices, K iterations.

        U_{n+1}^{k+1} = G(U_n^{k+1}) + F(U_n^k) - G(U_n^k)

    The expensive fine solves F(U_n^k) of one iteration are independent and
    could run on N processors at once; only the cheap coarse sweep G is
    serial. After k iterations the first k slices are exact (equal to the
    serial fine solution), so K = N reproduces it completely; useful
    speedup needs convergence in K << N iterations.

    Returns:
        (T, U): slice boundaries (N + 1) and all iterates, shape
        (K + 1, N + 1, d); U[k] is the k-th approximation.

    Raises:
        ValueError: if N < 1 or K < 0.

    Cost: K N fine and (2 K + 1) N coarse propagations (G(U^k) is recomputed,
    not stored); the N fine solves of an iteration are independent.
    """
    if N < 1 or K < 0:
        raise ValueError("need N >= 1 and K >= 0")
    T = np.linspace(t_span[0], t_span[1], N + 1)
    y0 = ode._state(y0)
    U = np.empty((K + 1, N + 1, y0.size))
    U[:, 0] = y0
    for n in range(N):  # initial coarse sweep
        U[0, n + 1] = coarse(U[0, n], T[n], T[n + 1])
    for k in range(K):
        Fk = [fine(U[k, n], T[n], T[n + 1]) for n in range(N)]  # parallel
        Gk = [coarse(U[k, n], T[n], T[n + 1]) for n in range(N)]
        for n in range(N):
            U[k + 1, n + 1] = coarse(U[k + 1, n], T[n], T[n + 1]) + Fk[n] - Gk[n]
    return T, U


def parareal_speedup(N: int, K: int, cost_ratio: float) -> float:
    """Model speedup of K Parareal iterations on N processors.

    With tau_F the cost of a fine solve on one slice and cost_ratio =
    tau_G / tau_F: the serial run costs N tau_F, Parareal about
    (K + 1) N tau_G (serial coarse sweeps) + K tau_F (parallel fine
    solves), so S = N / ((K + 1) N cost_ratio + K) < N / K.

    Cost: O(1).
    """
    return N / ((K + 1) * N * cost_ratio + K)
