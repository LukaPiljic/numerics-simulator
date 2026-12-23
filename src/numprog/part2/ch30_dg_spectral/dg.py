"""Chapter 2.7: discontinuous Galerkin (DG) for conservation laws in 1D.

Finite volumes (chapter 2.3) keep one number per cell, the average, and
need a reconstruction to get beyond first order. DG keeps a whole
polynomial of degree p per element and lets it jump at the element
boundaries. Multiplying u_t + f(u)_x = 0 by a basis polynomial phi_i and
integrating by parts over one element gives

    (h/2) M du/dt = int f(u) phi_i' dxi - [F phi_i]_{-1}^{+1},

with the element mass matrix M on the reference interval [-1, 1] and a
numerical flux F(u_left, u_right) at the two ends, exactly the fluxes of
chapter 2.3. The elements talk to each other only through these fluxes, so
the method is local (block-diagonal mass matrix, explicit time stepping),
conservative (the p = 0 mode is a finite volume scheme) and, with an
upwind-type flux, of order p + 1 for smooth solutions.

The price is the time step. The eigenvalues of the semi-discrete operator
grow at most like (p + 1)^2 / h (with the upwind flux roughly like
(p + 1)^1.7 / h for p <= 12), and explicit Runge-Kutta needs
dt <= nu h / |a| with a Courant number nu that falls accordingly: with the
upwind flux SSP-RK3 allows about 2.2 / (p + 1)^2 at p = 4 and
3 / (p + 1)^2 at p = 12. The textbook rule of thumb nu = 1 / (2p + 1) is
below this limit for p <= 2, 10 % above it at p = 3 and further above it
for larger p, so the solvers measure the limit instead.

The flux decides the energy balance: the central flux gives a skew operator
(energy is conserved by the semi-discretisation), the upwind flux damps the
jumps (energy decays, and the error is O(h^(p+1))).

For Burgers' equation the polynomials oscillate at shocks. A minmod slope
limiter (Cockburn and Shu) applied after every stage of an SSP Runge-Kutta
method keeps the cell means total-variation diminishing, provided the flux
is monotone (rusanov, godunov) and the time step small enough.

Contents:
    basis           legendre_basis, dg_mass, dg_stiffness
    time stepping   ShuOsher, SSP1, SSP2, SSP3, SSP_SCHEMES, ssp_rk_step
    fluxes          DG_FLUXES (upwind, central, rusanov, godunov)
    discretisation  dg_project, dg_rhs, dg_advection_operator
    limiter         minmod_limiter
    solvers         DGResult, dg_advection_1d, dg_burgers_1d
    stability       dg_cfl, dg_cfl_limit

Conventions:
    - Domain [a, b] split into K equal elements of width h = (b - a)/K,
      periodic boundary conditions. Element k maps to [-1, 1] by
      x = a + (k + 1/2) h + xi h/2.
    - The basis is modal: phi_j = P_j, the Legendre polynomials, j = 0..p.
      The state U has shape (K, p + 1); U[k, 0] is the cell mean, U[k, 1]
      the jump from the mean to the right end of a linear profile.
    - Time steps: dt = cfl * h / max|f'(u)|, rounded down so that an integer
      number of steps hits t_end exactly. Default
      cfl = 0.8 * min(dg_cfl(p), dg_cfl_limit(p, flux, scheme)): the
      measured linear limit of the chosen flux and scheme, capped by the
      rule of thumb 1/(2p + 1) (which keeps p = 0 inside the TVD bound
      nu <= 1 of SSP-RK3). Schemes without a usable step for that p and
      flux (SSP1 for p >= 1, SSP2 with the central flux) raise ValueError.
    - Quadrature: chapter 3's Gauss-Legendre rule; numerical fluxes and the
      minmod function: chapter 2.3; Butcher form of SSP-RK3: chapter 2.2.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch03_quadrature.quadrature import gauss_legendre
from numprog.part1.ch05_odes import ode
from numprog.part2.ch14_time_integration.time_integration import SSP_RK3
from numprog.part2.ch15_finite_volumes import conservation as cl

Array = NDArray[np.float64]
Operator = Callable[[Array], Array]

_MAX_DEGREE = 12

# --------------------------------------------------------------------------
# Modal Legendre basis on [-1, 1]
# --------------------------------------------------------------------------


def _check_degree(p: int) -> int:
    if isinstance(p, bool) or not isinstance(p, (int, np.integer)):
        raise ValueError(f"p must be an integer, got {p!r}")
    if not 0 <= p <= _MAX_DEGREE:
        raise ValueError(f"p must be in 0..{_MAX_DEGREE}, got {p}")
    return int(p)


def legendre_basis(p: int, xi: ArrayLike) -> tuple[Array, Array]:
    """Legendre polynomials P_0..P_p and their derivatives at the points xi.

    Three-term recurrences (Bonnet):
        (n + 1) P_{n+1} = (2n + 1) xi P_n - n P_{n-1},
        P'_{n+1} = P'_{n-1} + (2n + 1) P_n.
    P_j(1) = 1 and P_j(-1) = (-1)^j, which is what the DG fluxes need.

    Returns:
        (V, dV), each of shape (len(xi), p + 1): V[q, j] = P_j(xi_q),
        dV[q, j] = P_j'(xi_q).

    Raises:
        ValueError: if p is not an integer in 0..12 or xi is not 1-D.

    Cost: O(p len(xi)).
    """
    p = _check_degree(p)
    x = np.array(xi, dtype=np.float64)
    if x.ndim == 0:
        x = x.reshape(1)
    if x.ndim != 1:
        raise ValueError(f"xi must be 1-D, got shape {x.shape}")
    V = np.empty((x.size, p + 1))
    dV = np.empty((x.size, p + 1))
    V[:, 0], dV[:, 0] = 1.0, 0.0
    if p >= 1:
        V[:, 1], dV[:, 1] = x, 1.0
    for n in range(1, p):
        V[:, n + 1] = ((2 * n + 1) * x * V[:, n] - n * V[:, n - 1]) / (n + 1)
        dV[:, n + 1] = dV[:, n - 1] + (2 * n + 1) * V[:, n]
    return V, dV


@lru_cache(maxsize=64)
def _rule(n: int) -> tuple[Array, Array]:
    xi, w = gauss_legendre(n)
    xi.flags.writeable = False
    w.flags.writeable = False
    return xi, w


def dg_mass(p: int) -> Array:
    """Element mass matrix M_ij = int_{-1}^{1} P_i P_j dxi.

    Computed with the (p + 1)-point Gauss rule, exact for degree 2p. The
    Legendre polynomials are orthogonal, so M = diag(2 / (2j + 1)); the
    block-diagonal global mass matrix (h/2) M is inverted for free.

    Raises:
        ValueError: if p is not an integer in 0..12.

    Cost: O(p^3) for the Gauss rule, O(p^3) for the products.
    """
    p = _check_degree(p)
    xi, w = _rule(p + 1)
    V, _ = legendre_basis(p, xi)
    return V.T @ (w[:, None] * V)


def dg_stiffness(p: int) -> Array:
    """Element stiffness matrix S_ij = int_{-1}^{1} P_i' P_j dxi.

    It is the volume term of the weak form for a linear flux: for
    f(u) = a u the term int f(u) phi_i' dxi is a (S U)_i. S is strictly
    lower triangular in this ordering (P_i' has degree i - 1) and
    S + S^T = e e^T - s s^T with e_j = P_j(1), s_j = P_j(-1) (integration
    by parts).

    Raises:
        ValueError: if p is not an integer in 0..12.

    Cost: O(p^3).
    """
    p = _check_degree(p)
    xi, w = _rule(p + 1)
    V, dV = legendre_basis(p, xi)
    return dV.T @ (w[:, None] * V)


# --------------------------------------------------------------------------
# Strong-stability-preserving Runge-Kutta in Shu-Osher form
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ShuOsher:
    """An explicit Runge-Kutta method as convex combinations of Euler steps.

        u^(0) = u_n,
        u^(i) = sum_{k < i} alpha[i-1, k] u^(k) + dt beta[i-1, k] L(u^(k)),
        u_{n+1} = u^(s).

    With alpha, beta >= 0, rows of alpha summing to 1 and beta = 0 wherever
    alpha = 0, each stage is a convex combination of forward Euler steps of
    size dt beta/alpha. If forward Euler (followed by a limiter) keeps a
    convex bound for steps up to dt_E, the method (with the limiter after
    each stage) keeps it for dt max(beta/alpha) <= dt_E: strong stability
    preservation. The maximum is 1 for SSP1, SSP2 and SSP3.

    Checks: alpha and beta are s x s, lower triangular, non-negative, and
    the rows of alpha sum to 1 (beta = 0 where alpha = 0 is not checked).
    The arrays are stored read-only.
    """

    alpha: Array
    beta: Array
    name: str
    order: int

    def __post_init__(self) -> None:
        al = np.array(self.alpha, dtype=np.float64)
        be = np.array(self.beta, dtype=np.float64)
        if al.ndim != 2 or al.shape[0] != al.shape[1] or al.shape[0] < 1:
            raise ValueError(f"alpha must be square, got shape {al.shape}")
        if be.shape != al.shape:
            raise ValueError(f"beta must have shape {al.shape}, got {be.shape}")
        if np.any(np.triu(al, 1)) or np.any(np.triu(be, 1)):
            raise ValueError("alpha and beta must be lower triangular")
        if np.any(al < 0) or np.any(be < 0):
            raise ValueError("alpha and beta must be non-negative")
        if np.any(np.abs(al.sum(axis=1) - 1) > 1e-12):
            raise ValueError("the rows of alpha must sum to 1")
        for name, value in (("alpha", al), ("beta", be)):
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    @property
    def stages(self) -> int:
        """Number of stages s (= evaluations of L per step)."""
        return self.alpha.shape[0]

    def to_butcher(self) -> ode.ButcherTableau:
        """The same method as a Butcher tableau (for stability functions).

        Write u^(i) = u_n + dt sum_j C[i, j] L(u^(j)). Then C[0] = 0,
        C[i] = sum_k alpha[i-1, k] C[k] + beta[i-1, k] e_k, stage i of the
        Butcher form evaluates L at u^(i), so A = C[:s], b = C[s].
        """
        s = self.stages
        C = np.zeros((s + 1, s))
        for i in range(1, s + 1):
            for k in range(i):
                C[i] += self.alpha[i - 1, k] * C[k]
                C[i, k] += self.beta[i - 1, k]
        A = C[:s]
        return ode.ButcherTableau(
            A, C[s], A.sum(axis=1), name=self.name, order=self.order
        )


SSP1 = ShuOsher([[1.0]], [[1.0]], "SSP-RK1 (forward Euler)", 1)
SSP2 = ShuOsher([[1, 0], [1 / 2, 1 / 2]], [[1, 0], [0, 1 / 2]], "SSP-RK2 (Heun)", 2)
SSP3 = ShuOsher(
    [[1, 0, 0], [3 / 4, 1 / 4, 0], [1 / 3, 0, 2 / 3]],
    [[1, 0, 0], [0, 1 / 4, 0], [0, 0, 2 / 3]],
    "SSP-RK3",
    3,
)
SSP_SCHEMES = {m.name: m for m in (SSP1, SSP2, SSP3)}


def ssp_rk_step(
    L: Operator,
    u: ArrayLike,
    dt: float,
    scheme: ShuOsher = SSP3,
    limiter: Operator | None = None,
) -> Array:
    """One step of an SSP Runge-Kutta method for u' = L(u).

    Args:
        L: right-hand side u -> L(u) (autonomous).
        u: current state (any shape; it is copied).
        dt: step size, > 0.
        scheme: the Shu-Osher coefficients (SSP1, SSP2, SSP3, ...).
        limiter: optional map u -> limited u, applied after every stage.

    Returns:
        The state after one step.

    Raises:
        ValueError: if dt <= 0.

    Cost: s evaluations of L (and of the limiter), O(s^2) state updates.
    """
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    stages = [np.array(u, dtype=np.float64)]
    slopes: list[Array] = []
    for i in range(scheme.stages):
        slopes.append(np.asarray(L(stages[i]), dtype=np.float64))
        new = np.zeros_like(stages[0])
        for k in range(i + 1):
            a, b = scheme.alpha[i, k], scheme.beta[i, k]
            if a:
                new += a * stages[k]
            if b:
                new += (dt * b) * slopes[k]
        stages.append(limiter(new) if limiter is not None else new)
    return stages[-1]


# --------------------------------------------------------------------------
# Spatial discretisation
# --------------------------------------------------------------------------


def _central(uL: Array, uR: Array, flux: cl.Flux, lam: float) -> Array:
    return 0.5 * (flux.f(uL) + flux.f(uR))


DG_FLUXES: dict[str, Callable[[Array, Array, cl.Flux, float], Array]] = {
    "upwind": cl.upwind,
    "central": _central,
    "rusanov": cl.rusanov,
    "godunov": cl.godunov,
}


def _check_flux(flux: str) -> Callable[[Array, Array, cl.Flux, float], Array]:
    if flux not in DG_FLUXES:
        raise ValueError(f"flux must be one of {sorted(DG_FLUXES)}, got {flux!r}")
    return DG_FLUXES[flux]


def _check_K(K: int) -> int:
    if isinstance(K, bool) or not isinstance(K, (int, np.integer)) or K < 2:
        raise ValueError(f"K must be an integer >= 2, got {K!r}")
    return int(K)


def _check_domain(domain: tuple[float, float]) -> tuple[float, float]:
    a, b = (float(v) for v in domain)
    if not (np.isfinite(a) and np.isfinite(b) and a < b):
        raise ValueError(f"domain must be (a, b) with a < b, got {domain!r}")
    return a, b


def _volume_points(p: int) -> int:
    # f(u) phi' has degree 3p - 1 for a quadratic flux: 2n - 1 >= 3p - 1
    return p + 1 + (p + 1) // 2


def _check_state(U: ArrayLike) -> Array:
    U = np.array(U, dtype=np.float64)
    if U.ndim != 2 or U.shape[0] < 2 or not 1 <= U.shape[1] <= _MAX_DEGREE + 1:
        raise ValueError(f"U must have shape (K, p + 1) with K >= 2, got {U.shape}")
    return U


def dg_project(
    u0: Callable[[Array], Array], p: int, K: int, domain: tuple[float, float] = (0, 1)
) -> Array:
    """L2 projection of u0 onto piecewise polynomials of degree p.

    U[k, j] = (2j + 1)/2 int_{-1}^{1} u0(x_k(xi)) P_j(xi) dxi, by a
    (p + 4)-point Gauss rule per element.

    Returns:
        U of shape (K, p + 1).

    Raises:
        ValueError: for invalid p, K or domain.

    Cost: K (p + 4) evaluations of u0 and O(K p^2) flops.
    """
    p, K = _check_degree(p), _check_K(K)
    a, b = _check_domain(domain)
    h = (b - a) / K
    xi, w = _rule(p + 4)
    V, _ = legendre_basis(p, xi)
    centres = a + (np.arange(K) + 0.5) * h
    x = centres[:, None] + 0.5 * h * xi[None, :]
    vals = np.asarray(u0(x), dtype=np.float64) * np.ones_like(x)
    return (vals * w) @ V * ((2 * np.arange(p + 1) + 1) / 2)


def dg_rhs(U: ArrayLike, flux: cl.Flux, numflux: str, h: float) -> Array:
    """The DG right-hand side dU/dt for u_t + f(u)_x = 0, periodic.

    dU[k, i]/dt = (2i + 1)/h * ( int f(u_k) P_i' dxi
                                 - F_{k+1/2} + (-1)^i F_{k-1/2} ),
    with u_k = sum_j U[k, j] P_j, the volume integral by Gauss quadrature
    (exact for a linear or quadratic flux) and F the numerical flux between
    the trace sum_j U[k, j] on the left of a face and
    sum_j (-1)^j U[k+1, j] on its right.

    Args:
        U: coefficients, shape (K, p + 1).
        flux: chapter 2.3's Flux (advection(a), burgers(), ...).
        numflux: a key of DG_FLUXES.
        h: element width, > 0.

    Raises:
        ValueError: for a bad shape, unknown numflux or h <= 0.

    Cost: O(K p^2) flops and K (p + 1 + (p + 1)//2) evaluations of f in the
    volume, plus 2 per face (3 for godunov).
    """
    U = _check_state(U)
    F_num = _check_flux(numflux)
    if not h > 0:
        raise ValueError(f"h must be > 0, got {h}")
    p = U.shape[1] - 1
    xi, w = _rule(_volume_points(p))
    V, dV = legendre_basis(p, xi)
    vol = (flux.f(U @ V.T) * w) @ dV
    sign = (-1.0) ** np.arange(p + 1)
    u_minus = U.sum(axis=1)  # trace at the right end of element k
    u_plus = np.roll(U @ sign, -1)  # trace at the left end of element k + 1
    F = F_num(u_minus, u_plus, flux, 0.0)  # flux through face k + 1/2
    surf = F[:, None] - np.roll(F, 1)[:, None] * sign[None, :]
    return (vol - surf) * ((2 * np.arange(p + 1) + 1) / h)


def dg_advection_operator(
    p: int,
    K: int,
    a: float = 1.0,
    flux: str = "upwind",
    domain: tuple[float, float] = (0, 1),
) -> Array:
    """The matrix A of the semi-discrete system dU/dt = A U for u_t + a u_x = 0.

    U is flattened element by element (U.ravel()). The eigenvalues of A,
    scaled by dt, must lie in the stability region of the time stepper;
    with the mass matrix W = kron(I_K, (h/2) M), W A is skew-symmetric for
    the central flux and has a negative semidefinite symmetric part for the
    upwind flux.

    Raises:
        ValueError: for invalid p, K, domain, flux or a not finite.

    Cost: n = K (p + 1) applications of dg_rhs, O(n^2 p) flops, n^2 memory.
    """
    p, K = _check_degree(p), _check_K(K)
    lo, hi = _check_domain(domain)
    _check_flux(flux)
    if not np.isfinite(a):
        raise ValueError(f"a must be finite, got {a}")
    h = (hi - lo) / K
    fl = cl.advection(float(a))
    n = K * (p + 1)
    A = np.empty((n, n))
    e = np.zeros(n)
    for col in range(n):
        e[col] = 1.0
        A[:, col] = dg_rhs(e.reshape(K, p + 1), fl, flux, h).ravel()
        e[col] = 0.0
    return A


# --------------------------------------------------------------------------
# Minmod slope limiter
# --------------------------------------------------------------------------


def minmod_limiter(U: ArrayLike) -> Array:
    """Cockburn-Shu minmod limiter for modal DG coefficients, periodic.

    With the cell means u_k = U[k, 0] and the neighbour differences
    d+ = u_{k+1} - u_k, d- = u_k - u_{k-1}, the deviations of the two end
    values from the mean are compared with minmod(., d+, d-). A cell where
    either deviation changes is "troubled": its profile is replaced by the
    line with slope coefficient minmod(U[k, 1], d+, d-), and the modes of
    degree >= 2 are dropped. Other cells keep their full polynomial. The
    means are never changed, so the limiter conserves mass exactly.

    Returns:
        The limited coefficients (a new array).

    Raises:
        ValueError: if U does not have shape (K, p + 1) with K >= 2.

    Cost: O(K p).
    """
    U = _check_state(U)
    if U.shape[1] == 1:
        return U
    p = U.shape[1] - 1
    mean = U[:, 0]
    dp = np.roll(mean, -1) - mean
    dm = mean - np.roll(mean, 1)
    window = cl.minmod(dp, dm)
    sign = (-1.0) ** np.arange(1, p + 1)
    right = U[:, 1:].sum(axis=1)  # u(right end) - mean
    left = -(U[:, 1:] @ sign)  # mean - u(left end)
    troubled = (cl.minmod(right, window) != right) | (cl.minmod(left, window) != left)
    U[troubled, 1] = cl.minmod(U[troubled, 1], window[troubled])
    U[troubled, 2:] = 0.0
    return U


# --------------------------------------------------------------------------
# Solvers
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class DGResult:
    """A DG solution on [a, b] at time t.

    Attributes:
        U: final coefficients, shape (K, p + 1).
        U0: initial coefficients (the projection of u0).
        p, K: degree and number of elements.
        domain: (a, b).
        h: element width.
        t: final time.
        dt: time step used (0 if no step was taken).
        steps: number of time steps.
        times: the step times, length steps + 1.
        mass: int u_h dx at every step time (conserved for periodic data).
        energy: int u_h^2 dx at every step time.
        flux: name of the numerical flux.
    """

    U: Array
    U0: Array
    p: int
    K: int
    domain: tuple[float, float]
    h: float
    t: float
    dt: float
    steps: int
    times: Array
    mass: Array
    energy: Array
    flux: str

    @property
    def cell_means(self) -> Array:
        """The cell averages U[:, 0]."""
        return self.U[:, 0].copy()

    def sample(self, m: int = 8) -> tuple[Array, Array]:
        """Values at m equispaced points per element, ends included.

        Returns (x, u), both of shape (K, m); plotting row by row shows the
        jumps between elements.

        Raises:
            ValueError: if m < 2.
        """
        if m < 2:
            raise ValueError(f"m must be >= 2, got {m}")
        xi = np.linspace(-1.0, 1.0, m)
        V, _ = legendre_basis(self.p, xi)
        centres = self.domain[0] + (np.arange(self.K) + 0.5) * self.h
        return centres[:, None] + 0.5 * self.h * xi[None, :], self.U @ V.T

    def evaluate(self, x: ArrayLike) -> Array:
        """u_h at the points x, wrapped periodically into [a, b).

        At an interface the element to the right wins (up to rounding), so
        the value there is that element's left trace. Raises nothing.
        """
        a, b = self.domain
        x = np.asarray(x, dtype=np.float64)
        s = np.mod(x - a, b - a)
        k = np.minimum((s / self.h).astype(int), self.K - 1)
        xi = 2 * (s - (k + 0.5) * self.h) / self.h
        V, _ = legendre_basis(self.p, xi.ravel())
        return np.sum(V * self.U[k.ravel()], axis=1).reshape(x.shape)

    def l2_error(self, exact: Callable[[Array], Array]) -> float:
        """|| u_h - exact ||_{L2(a, b)} by a (p + 4)-point Gauss rule per element.

        exact(x) is the reference at the final time t.
        """
        xi, w = _rule(self.p + 4)
        V, _ = legendre_basis(self.p, xi)
        centres = self.domain[0] + (np.arange(self.K) + 0.5) * self.h
        x = centres[:, None] + 0.5 * self.h * xi[None, :]
        diff = self.U @ V.T - np.asarray(exact(x), dtype=np.float64)
        return float(np.sqrt(0.5 * self.h * np.sum(diff**2 * w)))


def _mass_energy(U: Array, h: float) -> tuple[float, float]:
    weights = 2.0 / (2 * np.arange(U.shape[1]) + 1)
    return float(h * U[:, 0].sum()), float(0.5 * h * np.sum(U**2 * weights))


def _time_steps(t_end: float, dt_max: float) -> tuple[int, float]:
    if t_end == 0:
        return 0, 0.0
    n = int(np.ceil(t_end / dt_max * (1 - 1e-12)))
    return n, t_end / n


def _check_time(t_end: float, cfl: float | None, dt: float | None) -> None:
    if not (np.isfinite(t_end) and t_end >= 0):
        raise ValueError(f"t_end must be >= 0, got {t_end}")
    if cfl is not None and not (np.isfinite(cfl) and cfl > 0):
        raise ValueError(f"cfl must be finite and > 0, got {cfl}")
    if dt is not None and not (np.isfinite(dt) and dt > 0):
        raise ValueError(f"dt must be finite and > 0, got {dt}")


def _run(
    U: Array,
    L: Operator,
    h: float,
    t_end: float,
    dt_max: float,
    limiter: Operator | None,
    scheme: ShuOsher,
) -> tuple[Array, int, float, Array, Array, Array]:
    n, dt = _time_steps(t_end, dt_max)
    mass, energy = np.empty(n + 1), np.empty(n + 1)
    mass[0], energy[0] = _mass_energy(U, h)
    for k in range(n):
        U = ssp_rk_step(L, U, dt, scheme, limiter)
        mass[k + 1], energy[k + 1] = _mass_energy(U, h)
    times = np.linspace(0.0, t_end, n + 1)
    return U, n, dt, times, mass, energy


def _sine(x: Array) -> Array:
    return np.sin(2 * np.pi * x)


def dg_advection_1d(
    p: int,
    K: int,
    flux: str = "upwind",
    a: float = 1.0,
    u0: Callable[[Array], Array] = _sine,
    t_end: float = 1.0,
    domain: tuple[float, float] = (0, 1),
    cfl: float | None = None,
    dt: float | None = None,
    scheme: ShuOsher = SSP3,
) -> DGResult:
    """Solve u_t + a u_x = 0 with periodic DG of degree p on K elements.

    Args:
        p: polynomial degree (0 = first-order finite volumes).
        K: number of elements.
        flux: "upwind" (dissipative, order p + 1) or "central" (energy
            conserving semi-discretisation, can lose one order); "rusanov"
            and "godunov" reduce to upwind for a linear flux.
        a: advection speed, nonzero.
        u0: initial condition, vectorised; default sin(2 pi x).
        t_end: final time.
        domain: (a, b), periodic.
        cfl: Courant number nu in dt = nu h / |a|; default
            0.8 min(dg_cfl(p), dg_cfl_limit(p, flux, scheme)).
        dt: largest allowed step (overrides cfl).
        scheme: SSP Runge-Kutta scheme, default SSP3.

    Returns:
        DGResult; the exact solution is u0(x - a t) wrapped periodically.

    Raises:
        ValueError: for invalid p, K, flux, a, domain, t_end, cfl or dt, or
            if neither cfl nor dt is given and the scheme has no stable
            step for this p and flux (SSP1 for p >= 1, SSP2 with "central").

    Cost: O(K p^2) flops per stage, t_end / dt steps of scheme.stages stages;
    the default cfl adds one cached dg_cfl_limit per (p, flux, scheme).
    """
    p, K = _check_degree(p), _check_K(K)
    lo, hi = _check_domain(domain)
    _check_flux(flux)
    if not (np.isfinite(a) and a != 0):
        raise ValueError(f"a must be finite and nonzero, got {a}")
    _check_time(t_end, cfl, dt)
    h = (hi - lo) / K
    fl = cl.advection(float(a))
    if dt is None:
        nu = _default_cfl(p, flux, scheme) if cfl is None else cfl
        dt_max = nu * h / abs(a)
    else:
        dt_max = dt
    U0 = dg_project(u0, p, K, (lo, hi))

    def L(U: Array) -> Array:
        return dg_rhs(U, fl, flux, h)

    U, n, step, times, mass, energy = _run(U0, L, h, t_end, dt_max, None, scheme)
    return DGResult(
        U, U0, p, K, (lo, hi), h, float(t_end), step, n, times, mass, energy, flux
    )


def _burgers_initial(x: Array) -> Array:
    return 0.25 + 0.5 * np.sin(2 * np.pi * x)


def dg_burgers_1d(
    p: int,
    K: int,
    u0: Callable[[Array], Array] = _burgers_initial,
    t_end: float = 0.5,
    flux: str = "rusanov",
    limiter: bool = True,
    domain: tuple[float, float] = (0, 1),
    cfl: float | None = None,
    dt: float | None = None,
    scheme: ShuOsher = SSP3,
) -> DGResult:
    """Solve Burgers' equation u_t + (u^2/2)_x = 0 with limited DG, periodic.

    The default u0 = 1/4 + sin(2 pi x)/2 steepens into a shock at
    t = 1/pi. The minmod limiter runs after every SSP stage. With the
    rusanov or godunov flux and the default time step the cell means then
    stay total-variation diminishing and inside the initial range; with the
    central flux they do not.

    Args:
        p: polynomial degree.
        K: number of elements.
        u0: initial condition, vectorised.
        t_end: final time.
        flux: "rusanov" (default), "godunov", "upwind" or "central".
        limiter: apply minmod_limiter after each stage (and to U0).
        domain: (a, b), periodic.
        cfl: Courant number in dt = cfl h / max|u0|; default
            0.8 min(dg_cfl(p), dg_cfl_limit(p, flux, scheme)) (the linear
            limit, with rusanov and godunov treated as upwind).
        dt: largest allowed step (overrides cfl).
        scheme: SSP Runge-Kutta scheme, default SSP3.

    Returns:
        DGResult.

    Raises:
        ValueError: for invalid p, K, flux, domain, t_end, cfl or dt, if
            u0 is identically zero and no dt is given, or if neither cfl
            nor dt is given and the scheme has no stable step for this p
            and flux (SSP1 for p >= 1, SSP2 with "central").

    Cost: O(K p^2) flops and K (p + 1 + (p + 1)//2) evaluations of f in the
    volume plus 2 per face (3 for godunov) per stage, t_end / dt steps; the
    default cfl adds one cached dg_cfl_limit per (p, flux, scheme).
    """
    p, K = _check_degree(p), _check_K(K)
    lo, hi = _check_domain(domain)
    _check_flux(flux)
    _check_time(t_end, cfl, dt)
    h = (hi - lo) / K
    fl = cl.burgers()
    U0 = dg_project(u0, p, K, (lo, hi))
    lim = minmod_limiter if limiter else None
    if lim is not None:
        U0 = lim(U0)
    if dt is None:
        xi = np.linspace(-1.0, 1.0, p + 3)
        speed = float(np.max(np.abs(U0 @ legendre_basis(p, xi)[0].T)))
        if speed == 0:
            raise ValueError("u0 is zero; give dt explicitly")
        nu = _default_cfl(p, flux, scheme) if cfl is None else cfl
        dt_max = nu * h / speed
    else:
        dt_max = dt

    def L(U: Array) -> Array:
        return dg_rhs(U, fl, flux, h)

    U, n, step, times, mass, energy = _run(U0, L, h, t_end, dt_max, lim, scheme)
    return DGResult(
        U, U0, p, K, (lo, hi), h, float(t_end), step, n, times, mass, energy, flux
    )


# --------------------------------------------------------------------------
# Time-step restriction
# --------------------------------------------------------------------------


def dg_cfl(p: int) -> float:
    """Rule-of-thumb Courant number 1/(2p + 1) for DG of degree p with RK.

    The largest eigenvalue of the upwind DG operator grows roughly like
    (p + 1)^1.7 / h for p <= 12, so dt must shrink with the degree. The rule
    of thumb is close to the measured SSP-RK3 limits (dg_cfl_limit) only for
    p <= 3, where they are about 1.26, 0.41, 0.21, 0.13 (at p = 3 it is
    already 10 % too large). Beyond that it falls like 1/(2p) while the
    limits fall roughly like (p + 1)^-1.7 (upwind: about 2.2 / (p + 1)^2 at
    p = 4, 3 / (p + 1)^2 at p = 12), so from p = 5 on
    (p = 4 with the central flux) even 0.8 / (2p + 1) is unstable. With
    SSP2 it is too large for every p >= 2, with SSP1 for every p >= 1. The
    solvers therefore default to the measured limit.

    Raises:
        ValueError: if p is not an integer in 0..12.
    """
    return 1.0 / (2 * _check_degree(p) + 1)


def dg_cfl_limit(
    p: int,
    flux: str = "upwind",
    tableau: ode.ButcherTableau = SSP_RK3,
    K: int = 24,
    tol: float = 1e-6,
) -> float:
    """Largest Courant number nu = |a| dt / h with |R(dt lambda)| <= 1 + 1e-9.

    lambda runs over the eigenvalues of dg_advection_operator(p, K) with
    a = h = 1, R is the stability function of the explicit tableau
    (chapter 5's stability_function). Bisection on nu. For a periodic grid
    the eigenvalues sample the Fourier symbol at K wavenumbers; K = 24 is
    within 0.3 % of the limit for K -> infinity with SSP-RK3 (2 % with SSP2)
    and never below it.

    The slack 1e-9 absorbs rounding. Where no strict limit exists (SSP2 with
    the central flux, or with upwind and p >= 2 on fine grids) it determines
    the returned value.

    Raises:
        ValueError: for invalid p, K, flux, a non-explicit tableau or
            tol <= 0.

    Cost: one dense eigenvalue problem of size K (p + 1), O(K^3 p^3), plus
    O(log(1/tol)) evaluations of R on K (p + 1) points.
    """
    p, K = _check_degree(p), _check_K(K)
    _check_flux(flux)
    if not tableau.explicit:
        raise ValueError(f"{tableau.name} is not an explicit method")
    if not tol > 0:
        raise ValueError(f"tol must be > 0, got {tol}")
    lam = _unit_spectrum(p, flux, K)

    def stable(nu: float) -> bool:
        R = ode.stability_function(tableau, nu * lam)
        return bool(np.max(np.abs(R)) <= 1 + 1e-9)

    lo, hi = 0.0, 1.0
    while stable(hi):
        lo, hi = hi, 2 * hi
        if hi > 1e6:
            return float("inf")
    while hi - lo > tol * hi:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if stable(mid) else (lo, mid)
    return lo


@lru_cache(maxsize=64)
def _unit_spectrum(p: int, flux: str, K: int) -> Array:
    """Eigenvalues of the advection operator with a = h = 1 (read-only)."""
    lam = np.linalg.eigvals(dg_advection_operator(p, K, 1.0, flux, (0.0, float(K))))
    lam.flags.writeable = False
    return lam


# Below this value of nu * max|lambda| (the largest |z| = dt |lambda| the
# step reaches) a "limit" found by dg_cfl_limit is treated as no limit:
# SSP2 on the imaginary axis (|R(iy)|^2 = 1 + y^4/4) and forward Euler on
# the DG spectrum for p >= 1 are unstable for every dt. SSP2 with the
# upwind flux and p >= 2 has no mesh-independent limit either; there the
# 1e-9 slack sets the value (0.12 or more, reached at p = 12), which is
# kept because growth of at most 1e-9 per step is harmless in practice.
_NO_STEP = 0.05


def _default_cfl(p: int, flux: str, scheme: ShuOsher) -> float:
    """0.8 min(dg_cfl(p), dg_cfl_limit(p, flux, scheme)), cached."""
    return _default_cfl_cached(
        p,
        flux,
        scheme.name,
        scheme.order,
        scheme.stages,
        scheme.alpha.tobytes(),
        scheme.beta.tobytes(),
    )


@lru_cache(maxsize=256)
def _default_cfl_cached(
    p: int, flux: str, name: str, order: int, s: int, alpha: bytes, beta: bytes
) -> float:
    linear = "central" if flux == "central" else "upwind"
    scheme = ShuOsher(
        np.frombuffer(alpha).reshape(s, s),
        np.frombuffer(beta).reshape(s, s),
        name,
        order,
    )
    limit = dg_cfl_limit(p, linear, scheme.to_butcher())
    radius = float(np.max(np.abs(_unit_spectrum(p, linear, 24))))
    if limit * radius < _NO_STEP:
        raise ValueError(
            f"{name} has no stable time step for DG of degree p = {p} with "
            f"the {flux} flux (measured limit {limit:.2g}); use SSP3 or pass "
            "cfl or dt explicitly"
        )
    return 0.8 * min(dg_cfl(p), limit)
