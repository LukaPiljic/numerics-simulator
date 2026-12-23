import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="2.7 - DG and Spectral Methods",
    css_file="../numerics.css",
    html_head_file="../chrome.html",
)


@app.cell
async def _():
    import sys

    import marimo as mo

    if sys.platform == "emscripten":
        # In the browser (Pyodide) the local package is not installed. The site
        # build (scripts/build_site.sh) puts its wheel next to this notebook.
        import micropip

        _wheel = "numprog-0.1.0-py3-none-any.whl"
        await micropip.install(
            str(mo.notebook_location() / "public" / _wheel), deps=False
        )

    from numprog import viz
    from numprog.part1.ch04_direct_solvers import linear_direct as ld
    from numprog.part1.ch05_odes import ode
    from numprog.part2.ch14_time_integration.time_integration import SSP_RK3
    from numprog.part2.ch15_finite_volumes import conservation as cl
    from numprog.part2.ch30_dg_spectral import dg
    from numprog.part2.ch30_dg_spectral import spectral_collocation as sc

    return SSP_RK3, cl, dg, ld, mo, ode, sc, viz


@app.cell
def _(viz):
    import inspect

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    FAST = viz.fast_mode()

    def draw_dg(ax, result, color, label=None, m=8, **kw):
        """Draw a DG solution element by element, so the jumps stay visible."""
        _x, _u = result.sample(m)
        for _k in range(result.K):
            ax.plot(_x[_k], _u[_k], color=color, label=label if _k == 0 else None, **kw)

    return FAST, draw_dg, inspect, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 2.7 · Discontinuous Galerkin and Spectral Collocation

    Finite volumes (chapter 2.3) keep one number per cell, the average, and
    need a reconstruction to get beyond first order. What do we gain by
    keeping a whole polynomial per cell, or one polynomial for the whole
    domain? And what does the time step pay for it?

    **In this chapter**

    - discontinuous Galerkin (DG): order $p + 1$ from polynomials of degree
      $p$, coupled only by the numerical fluxes of chapter 2.3;
    - the price: how the largest stable time step shrinks as $p$ grows;
    - shocks, and the slope limiter that keeps DG from wiggling;
    - spectral collocation on Chebyshev points: errors that fall
      geometrically in $n$ instead of like a power of $h$;
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Problem and intuition

    Below, one bump is represented in three ways. DG with $K = 6$ elements
    stores its $L^2$ projection onto polynomials of degree $p$ on each
    element: constants for $p = 0$ (this is exactly what finite volumes
    store), lines for $p = 1$, cubics for $p = 3$. The pieces do not have to
    meet at the element boundaries. On the right, spectral collocation
    stores the values at Chebyshev points and connects them by a single
    polynomial.
    """)
    return


@app.cell(hide_code=True)
def _(dg, mo, np, plt, sc, viz):
    def _bump(x):
        return np.exp(-30 * (np.asarray(x) - 0.4) ** 2) + 0.3 * np.sin(4 * np.pi * x)

    _K, _m = 6, 40
    _h = 1.0 / _K
    _xi = np.linspace(-1, 1, _m)
    _xf = np.linspace(0, 1, 600)
    _errs = {}

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _ax1.plot(
        _xf,
        _bump(_xf),
        color=viz.COLORS["reference"],
        linewidth=4,
        alpha=0.6,
        label="u(x)",
    )
    for _p, _role in zip((0, 1, 3), ("series_1", "series_2", "series_3"), strict=True):
        _U = dg.dg_project(_bump, _p, _K)
        _V, _ = dg.legendre_basis(_p, _xi)
        _centres = (np.arange(_K) + 0.5) * _h
        _x = _centres[:, None] + 0.5 * _h * _xi[None, :]
        _u = _U @ _V.T
        for _k in range(_K):
            _ax1.plot(
                _x[_k],
                _u[_k],
                color=viz.COLORS[_role],
                label=f"DG, p = {_p}" if _k == 0 else None,
            )
        _errs[_p] = np.sqrt(np.mean((_u - _bump(_x)) ** 2))
    for _k in range(1, _K):
        _ax1.axvline(_k * _h, color=viz.COLORS["faint"], linewidth=0.8, zorder=0)
    _ax1.set(xlabel="x", title=f"Piecewise polynomials on K = {_K} elements")
    _ax1.legend(loc="lower left", fontsize=8, ncols=2)

    # the same bump on [0, 1], written in the variable s = 2x - 1 of [-1, 1]
    _n = 16
    _s = sc.cheb_points(_n)
    _vals = _bump((_s + 1) / 2)
    _cheb = sc.cheb_interp(_vals, 2 * _xf - 1)
    _errs["cheb"] = np.max(np.abs(_cheb - _bump(_xf)))
    _ax2.plot(
        _xf,
        _bump(_xf),
        color=viz.COLORS["reference"],
        linewidth=4,
        alpha=0.6,
        label="u(x)",
    )
    _ax2.plot(_xf, _cheb, color=viz.COLORS["chebyshev"], label=f"degree {_n}")
    _ax2.plot(
        (_s + 1) / 2,
        _vals,
        "o",
        color=viz.COLORS["chebyshev"],
        markersize=4,
        label=f"{_n + 1} Chebyshev points",
    )
    _ax2.set(xlabel="x", title="One global polynomial")
    _ax2.legend(loc="lower left", fontsize=8)
    _fig.tight_layout()

    viz.experiment(
        [],
        _fig,
        mo.md(f"""
    The root-mean-square projection error falls from {_errs[0]:.2g}
    ($p = 0$) to {_errs[1]:.2g} ($p = 1$) and {_errs[3]:.2g} ($p = 3$)
    on the same six elements: each extra degree buys accuracy without a
    finer mesh. The jumps between the pieces are the "discontinuous" in
    DG; they shrink as $p$ grows. The Chebyshev interpolant with only
    {_n + 1} values is within {_errs["cheb"]:.1e} of $u$ everywhere,
    with points crowded towards the ends (chapter 2's cure for the Runge
    effect).
    """),
        readout=("DG p = 3 error", f"{_errs[3]:.2g}"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Mechanism

    ### Part A · Discontinuous Galerkin

    **Weak form on one element.** Split $[0, 1]$ into $K$ elements of
    width $h$ and map element $k$ to the reference interval
    $\xi \in [-1, 1]$. On each element

    $$u_h = \sum_{j=0}^{p} U_{kj}\, P_j(\xi)$$

    with the Legendre polynomials $P_j$. Multiply
    $u_t + f(u)_x = 0$ by $P_i$, integrate over the element and integrate
    by parts once:

    $$\begin{aligned}
    \frac{h}{2}\, M\, \frac{\mathrm{d} U_k}{\mathrm{d}t}
      &= \int_{-1}^{1} f(u_h)\, P_i'(\xi)\, \mathrm{d}\xi -
      \Big[\hat F\, P_i\Big]_{\xi=-1}^{\xi=1}, \\
    M &= \operatorname{diag}\Big(\frac{2}{2j + 1}\Big).
    \end{aligned}$$
    """)
    return


@app.cell(hide_code=True)
def _(dg, np, plt, viz):
    _p, _K = 1, 6
    _r = dg.dg_advection_1d(
        _p, _K, u0=lambda x: np.exp(-60 * (x - 0.35) ** 2), t_end=0.12
    )
    _xi = np.linspace(-1, 1, 60)
    _V, _ = dg.legendre_basis(_p, _xi)
    _x = np.linspace(0, 1, 400)
    _fig, _ax = plt.subplots(figsize=(8.5, 3.4))
    _ax.plot(
        _x,
        np.exp(-60 * (_x - 0.47) ** 2),
        color=viz.GRAY,
        lw=1.3,
        ls="--",
        label="exact",
    )
    for _k in range(_K):
        _ax.plot(
            (_k + (_xi + 1) / 2) * _r.h,
            _V @ _r.U[_k],
            color=viz.BLUE,
            lw=2.6,
            label="$u_h$: one polynomial per element" if _k == 0 else None,
        )
        _ax.axvline(_k * _r.h, color=viz.COLORS["faint"], lw=1)
    _ax.axvline(1, color=viz.COLORS["faint"], lw=1)
    _jump = 2  # the interface with the arrow
    _left, _right = _V[-1] @ _r.U[_jump - 1], _V[0] @ _r.U[_jump]
    _xf = _jump * _r.h
    _ax.plot([_xf, _xf], [_left, _right], "o", color=viz.ORANGE, zorder=5)
    _ax.annotate(
        "$u^-$",
        (_xf, _left),
        xytext=(-20, -4),
        textcoords="offset points",
        color=viz.ORANGE,
    )
    _ax.annotate(
        "$u^+$",
        (_xf, _right),
        xytext=(6, -15),
        textcoords="offset points",
        color=viz.ORANGE,
    )
    viz.arrow(
        _ax, (_xf - 0.05, 0.86), (_xf + 0.05, 0.86), color=viz.ORANGE, linewidth=2.5
    )
    _ax.text(_xf, 0.95, r"$\hat F(u^-, u^+)$", ha="center", color=viz.ORANGE)
    _ax.set(
        xlabel="x",
        ylim=(-0.25, 1.45),
        title=f"p = {_p}, {_K} elements: jumps are allowed",
    )
    _ax.grid(False)
    _ax.legend(loc="upper right", ncol=2)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The Legendre polynomials are orthogonal, so the mass matrix is diagonal
    and "inverting" it is free. The volume integral uses chapter 3's
    Gauss–Legendre rule. The elements talk to each other only through the
    **numerical flux** $\hat F(u^-, u^+)$ at the element ends, where $u^-$
    and $u^+$ are the traces from the left and right element. These are
    chapter 2.3's fluxes. For $f(u) = a u$ with $a > 0$:

    - *upwind:* $\hat F = a\, u^-$, which damps the jumps;
    - *central:* $\hat F = a\, (u^- + u^+)/2$, whose semi-discrete
      operator is skew in the mass inner product (no damping at all).

    For $p = 0$ the volume term vanishes and DG *is* the first-order finite
    volume scheme. For smooth solutions and the upwind flux the error is
    $O(h^{p+1})$.

    **Time stepping.** The semi-discrete system $U' = L(U)$ is advanced by
    the strong-stability-preserving SSP-RK3 method, written as convex
    combinations of forward Euler steps (Shu–Osher form):

    $$\begin{aligned}
    U^{(1)} &= U^n + \Delta t\, L(U^n), \\
    U^{(2)} &= \frac34\, U^n + \frac14\Bigl(U^{(1)} + \Delta t\, L(U^{(1)})\Bigr), \\
    U^{n+1} &= \frac13\, U^n + \frac23\Bigl(U^{(2)} + \Delta t\, L(U^{(2)})\Bigr).
    \end{aligned}$$

    **The price: the time step.** The eigenvalues of the DG operator grow
    with the degree, at most like $(p + 1)^2/h$ (for the upwind flux and
    $p \le 12$ roughly like $(p + 1)^{1.7}/h$). Explicit time stepping is
    stable only if all $\Delta t\, \lambda$ lie in the stability region of
    the method (chapter 5), which gives a Courant number
    $\nu = |a|\, \Delta t / h \le \nu_{\max}(p)$.

    A popular rule of thumb, meant for a Runge–Kutta method of order
    $p + 1$, is $\nu_{\max} \approx 1/(2p + 1)$. Experiment 4.3 measures how
    good it is when SSP-RK3 is kept for every $p$. For $p \ge 1$ the upwind
    operator is not normal, so eigenvalues inside the region are necessary
    for stability but do not promise that the energy falls at every step.

    **Shocks.** For Burgers' equation $u_t + (u^2/2)_x = 0$ a smooth start
    steepens into a shock, and a polynomial of degree $p \ge 1$ oscillates
    across it. The **minmod limiter** (Cockburn and Shu) compares the
    in-element slope with the jumps of the neighbouring cell means. Where
    the polynomial would overshoot them, it replaces the profile by the
    minmod-limited line.

    It never changes the cell means, so mass is conserved exactly. Applied
    after every SSP stage, with a monotone flux (such as Rusanov or Godunov)
    and a small enough step, it keeps the means within their initial range.

    ### Part B · Spectral collocation

    Take the $n + 1$ Chebyshev points $x_j = \cos(j\pi/n)$ on $[-1, 1]$,
    interpolate the values $u_j$ by the polynomial of degree $n$ through them,
    and differentiate the polynomial exactly. Differentiation becomes a dense
    $(n + 1)\times(n + 1)$ matrix $D$ with explicit entries (Trefethen), and
    $-u'' = f$ with zero Dirichlet values becomes the dense system
    $-(D^2)_{\text{interior}}\, u = f$. Nonzero boundary values add their
    columns of $D^2$ to the right-hand side.
    """)
    return


@app.cell(hide_code=True)
def _(np, plt, sc, viz):
    _n = 14
    _x = sc.cheb_points(_n)
    _e = np.linspace(-1, 1, _n + 1)
    _fig, (_a, _b) = plt.subplots(1, 2, figsize=(9.5, 3.3))
    _s = np.linspace(0, np.pi, 200)
    _a.plot(np.cos(_s), np.sin(_s), color=viz.COLORS["faint"])
    _y = np.sqrt(1 - _x**2)
    _a.vlines(_x, 0, _y, color=viz.COLORS["faint"], lw=1)
    _a.plot(_x, _y, "o", mfc="none", mec=viz.BLUE)
    _a.plot(_x, 0 * _x, "o", color=viz.BLUE)
    viz.sketch(_a)
    _a.set(ylim=(-0.12, 1.12), title="equal angles, projected down")
    _z = np.linspace(-1, 1, 500)

    def _runge(x):
        return 1 / (1 + 25 * x**2)

    _b.plot(_z, _runge(_z), color=viz.GRAY, lw=4, alpha=0.6, label="exact")
    _b.plot(
        _z,
        sc.barycentric_eval(_e, _runge(_e), _z),
        color=viz.ORANGE,
        lw=1.6,
        label="equispaced",
    )
    _b.plot(
        _z, sc.cheb_interp(_runge(_x), _z), color=viz.BLUE, lw=1.6, label="Chebyshev"
    )
    _b.set(
        ylim=(-0.6, 1.9), xlabel="x", title=f"one function, two sets of {_n + 1} points"
    )
    _b.legend(loc="upper center", ncol=3, fontsize=9)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    If $u$ is analytic in an ellipse with foci $\pm 1$ and parameter $\rho >
    1$ (the sum of its semi-axes), the error falls like $\rho^{-n}$:
    *geometric* convergence. A second-order finite difference scheme with the
    tridiagonal stencil

    $$\frac{-u_{i-1} + 2 u_i - u_{i+1}}{h^2} = f(x_i)$$

    only reaches the *algebraic* rate $O(h^2) = O(n^{-2})$. On a periodic
    interval the same idea with equispaced points and trigonometric
    polynomials is the Fourier differentiation matrix, applied in
    $O(n \log n)$ by the FFT of chapter 2.
    """)
    return


@app.cell(hide_code=True)
def _(dg, inspect, mo, sc):
    _funcs = [
        dg.dg_rhs,
        dg.ssp_rk_step,
        dg.minmod_limiter,
        dg.dg_cfl_limit,
        sc.cheb_diff_matrix,
        sc.cheb_poisson_1d,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 3. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part2/ch30_dg_spectral/`) and tested in
    `tests/part2/ch30_dg_spectral/`.
    """),
            mo.accordion(
                {
                    f"`{_f.__module__.rsplit('.', 1)[-1]}.{_f.__name__}`": mo.md(
                        f"```python\n{inspect.getsource(_f)}\n```"
                    )
                    for _f in _funcs
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Experiments

    ### 4.1 A wave packet, one period later

    A Gaussian wave packet travels once around the periodic interval
    $[0, 1]$ ($u_t + u_x = 0$, $t = 1$), so the exact solution is the
    initial one. Every run uses **120 unknowns**: DG of degree $p$ on
    $K = 120/(p + 1)$ elements, against chapter 2.3's second-order MUSCL
    finite volume scheme (Godunov flux, minmod limiter) on 120 cells. The
    time step is 30 % of the measured upwind stability limit of each $p$ (for
    both fluxes), so that the error you see is mostly the error in space.
    """)
    return


@app.cell
def _(mo):
    packet_p = mo.ui.slider(0, 4, value=2, label="degree p", show_value=True)
    packet_flux = mo.ui.dropdown(["upwind", "central"], value="upwind", label="flux")
    return packet_flux, packet_p


@app.cell(hide_code=True)
def _(cl, dg, np):
    # every (p, flux) run once; the card only picks one
    PACKET_N = 120
    PACKET_PS = (0, 1, 2, 3, 4)
    PACKET_FRAC = 0.3

    def packet(x):
        """A Gaussian envelope times a wave with four periods per unit length."""
        x = np.asarray(x)
        return np.exp(-(((x - 0.5) / 0.1) ** 2)) * np.cos(8 * np.pi * (x - 0.5))

    cfl_upwind = {_p: dg.dg_cfl_limit(_p) for _p in PACKET_PS}
    packet_runs = {
        (_p, _fl): dg.dg_advection_1d(
            _p,
            PACKET_N // (_p + 1),
            _fl,
            u0=packet,
            t_end=1.0,
            cfl=PACKET_FRAC * cfl_upwind[_p],
        )
        for _p in PACKET_PS
        for _fl in ("upwind", "central")
    }
    packet_err = {_key: _r.l2_error(packet) for _key, _r in packet_runs.items()}

    def _mean_error(r):
        # discrete L2 error of the cell means against exact cell averages
        _avg = cl.cell_averages(packet, 0.0, 1.0, r.K)
        return float(np.sqrt(r.h * np.sum((r.cell_means - _avg) ** 2)))

    packet_mean_err = {_key: _mean_error(_r) for _key, _r in packet_runs.items()}

    _xc, _dx = cl.cell_centers(0.0, 1.0, PACKET_N)
    _avg0 = cl.cell_averages(packet, 0.0, 1.0, PACKET_N)
    _fv = cl.fv_solve(_avg0, _dx, [1.0], cl.advection(1.0), "Godunov", "minmod")
    packet_fv = {
        "x": _xc,
        "dx": _dx,
        "u": _fv.U[-1],
        "err": float(np.sqrt(_dx * np.sum((_fv.U[-1] - _avg0) ** 2))),
    }
    return (
        PACKET_FRAC,
        PACKET_N,
        PACKET_PS,
        cfl_upwind,
        packet,
        packet_err,
        packet_fv,
        packet_mean_err,
        packet_runs,
    )


@app.cell(hide_code=True)
def _(
    PACKET_FRAC,
    PACKET_N,
    PACKET_PS,
    draw_dg,
    mo,
    np,
    packet,
    packet_err,
    packet_flux,
    packet_fv,
    packet_mean_err,
    packet_p,
    packet_runs,
    plt,
    viz,
):
    _p, _fl = packet_p.value, packet_flux.value
    _r = packet_runs[(_p, _fl)]
    _xf = np.linspace(0, 1, 800)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11.5, 4), width_ratios=[1.6, 1])
    _ax1.plot(
        _xf,
        packet(_xf),
        color=viz.COLORS["reference"],
        linewidth=4,
        alpha=0.5,
        label="exact",
    )
    _ax1.stairs(
        packet_fv["u"],
        np.linspace(0, 1, PACKET_N + 1),
        color=viz.COLORS["fv"],
        linewidth=1.2,
        label="FV (MUSCL), 120 cells",
    )
    # the DG curve takes the colour of its flux, as in the right panel
    draw_dg(
        _ax1, _r, viz.COLORS[f"{_fl}_flux"], f"DG p = {_p}, K = {_r.K}", linewidth=1.6
    )
    _ax1.set(
        xlabel="x",
        ylabel="u(x, 1)",
        xlim=(0.15, 0.85),
        ylim=(-1.15, 1.25),
        title=f"{_fl} flux, {PACKET_N} unknowns, {_r.steps} time steps",
    )
    _ax1.legend(loc="upper left", fontsize=8, ncols=3)

    _ps = np.array(PACKET_PS)
    for _f in ("upwind", "central"):
        _ax2.semilogy(
            _ps,
            [packet_err[(_q, _f)] for _q in PACKET_PS],
            "o-",
            color=viz.COLORS[f"{_f}_flux"],
            label=f"DG, {_f}",
        )
    _ax2.axhline(
        packet_fv["err"],
        color=viz.COLORS["fv"],
        linestyle="--",
        label="FV (cell averages)",
    )
    _ax2.plot(
        [_p],
        [packet_err[(_p, _fl)]],
        "o",
        color=viz.COLORS[f"{_fl}_flux"],
        markersize=10,
        markeredgecolor=viz.SURFACE,
        markeredgewidth=2,
        zorder=5,
    )
    _ax2.set(
        xlabel="degree p (at 120 unknowns)",
        ylabel="L2 error at t = 1",
        xticks=_ps,
        title="Error over p",
    )
    _ax2.legend(loc="lower left", fontsize=8)
    _fig.tight_layout()

    _up = [packet_err[(_q, "upwind")] for _q in PACKET_PS]
    _ce = [packet_err[(_q, "central")] for _q in PACKET_PS]
    viz.experiment(
        [packet_p, packet_flux],
        _fig,
        mo.md(f"""
    With the same 120 numbers, the upwind error falls from {_up[0]:.2g} at $p
    = 0$ (first-order FV: the packet is almost erased) to {_up[2]:.2g} at $p =
    2$ and {_up[4]:.1e} at $p = 4$. The MUSCL scheme of chapter 2.3 ends at
    {packet_fv["err"]:.2g} (measured on its cell averages); measured the same
    way, the cell means of DG $p = 2$ are off by only
    {packet_mean_err[(2, "upwind")]:.1e}.

    Fewer, richer elements win as long as the solution is smooth. The central
    flux has no damping, so waves with a wrong speed and spurious waves
    between the elements stay in the solution: at $p = 2$ its error is
    {_ce[2]:.2g} against {_up[2]:.2g} for upwind, at $p = 1$ it is
    {_ce[1]:.2g} against {_up[1]:.2g}. All runs take {PACKET_FRAC:.0%} of the
    stable upwind step, so higher $p$ also means more steps (watch the title).
    """),
        readout=("L2 error", f"{packet_err[(_p, _fl)]:.2e}"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.2 The slope p + 1

    The same question as a convergence study: advect $\sin(2\pi x)$ to
    $t = 1/2$ on $K = 8, 16, 32, 64$ elements and fit the slope of the
    $L^2$ error over $h = 1/K$ on log-log axes. SSP-RK3 is only third order
    in time, so for $p = 3$ the time step shrinks like
    $\Delta t = 0.1\, h^{4/3}$ (then $\Delta t^3 \sim h^4$); the other
    degrees use the default Courant number.
    """)
    return


@app.cell
def _(mo):
    conv_flux = mo.ui.dropdown(["upwind", "central"], value="upwind", label="flux")
    return (conv_flux,)


@app.cell(hide_code=True)
def _(FAST, dg, np, viz):
    CONV_KS = np.array([8, 16, 32] if FAST else [8, 16, 32, 64])
    CONV_PS = (0, 1, 2, 3)

    def _sine(x):
        return np.sin(2 * np.pi * np.asarray(x))

    def _exact(x):
        return _sine(np.asarray(x) - 0.5)

    conv_err = {}
    for _fl in ("upwind", "central"):
        for _p in CONV_PS:
            _e = []
            for _K in CONV_KS:
                _dt = 0.1 * (1.0 / _K) ** (4 / 3) if _p == 3 else None
                _r = dg.dg_advection_1d(_p, int(_K), _fl, u0=_sine, t_end=0.5, dt=_dt)
                _e.append(_r.l2_error(_exact))
            conv_err[(_fl, _p)] = np.array(_e)
    conv_order = {
        _key: viz.empirical_order(1.0 / CONV_KS, _e) for _key, _e in conv_err.items()
    }
    # the central flux with p = 1 once more, at another end time
    _late = [
        dg.dg_advection_1d(1, int(_K), "central", u0=_sine, t_end=0.6).l2_error(
            lambda x: _sine(np.asarray(x) - 0.6)
        )
        for _K in CONV_KS
    ]
    conv_central_late = viz.empirical_order(1.0 / CONV_KS, np.array(_late))
    return CONV_KS, CONV_PS, conv_central_late, conv_err, conv_order


@app.cell(hide_code=True)
def _(
    CONV_KS,
    CONV_PS,
    conv_central_late,
    conv_err,
    conv_flux,
    conv_order,
    mo,
    plt,
    viz,
):
    _fl = conv_flux.value
    _h = 1.0 / CONV_KS
    _roles = ("series_1", "series_2", "series_3", "series_4")

    _fig, _ax = plt.subplots(figsize=(7.5, 4.2))
    for _p, _role in zip(CONV_PS, _roles, strict=True):
        _e = conv_err[(_fl, _p)]
        _ax.loglog(
            _h,
            _e,
            "o-",
            color=viz.COLORS[_role],
            label=f"p = {_p}: slope {conv_order[(_fl, _p)]:.2f}",
        )
        viz.loglog_reference(_ax, _h, _p + 1, (_h[0], _e[0] * 1.6))
    _ax.set(
        xlabel="element width h",
        ylabel="L2 error at t = 1/2",
        title=f"{_fl} flux; dashed: slope p + 1",
    )
    _ax.legend(loc="lower right", fontsize=8)
    _fig.tight_layout()

    _up = [conv_order[("upwind", _p)] for _p in CONV_PS]
    _ce = [conv_order[("central", _p)] for _p in CONV_PS]
    _p0 = (
        " ($p = 0$ is still on its way to slope 1: on these coarse grids the "
        "numerical diffusion of first-order upwind dominates)"
        if _up[0] < 0.9
        else ""
    )
    _ratio = conv_err[("central", 1)][-1] / conv_err[("upwind", 1)][-1]
    viz.experiment(
        [conv_flux],
        _fig,
        mo.md(f"""
    With the upwind flux the measured slopes are
    {", ".join(f"{_s:.2f}" for _s in _up)} for $p = 0, 1, 2, 3$: one order per
    degree, $p + 1${_p0}. On the finest grid the $p = 3$ upwind error is
    {conv_err[("upwind", 3)][-1]:.1e} with only {4 * int(CONV_KS[-1])}
    unknowns. The central flux gives slopes
    {", ".join(f"{_s:.2f}" for _s in _ce)} on this uniform grid at
    $t = 1/2$, with a $p = 1$ error {_ratio:.1f} times the upwind one.

    The good central slopes for odd $p$ are special to this end time. For
    $p = 1$ the central scheme also carries a spurious wave of speed $-3$,
    which is back in phase with the solution whenever $4t$ is an integer. At
    $t = 0.6$ the $p = 1$ slope is only {conv_central_late:.2f}.

    So the central flux can lose one order for odd $p$ even on a uniform grid,
    and on non-uniform meshes for even $p$ too. The upwind flux keeps $p + 1$;
    this is one reason why upwind-type fluxes are the default.
    """),
        readout=(
            f"slope p = 3 ({_fl})",
            f"{conv_order[(_fl, 3)]:.2f}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.3 Eigenvalues against the stability region

    Write DG for $u_t + u_x = 0$ as $U' = A U$ and compute the eigenvalues
    $\lambda$ of $A$ (with $h = 1$, so $\Delta t\, \lambda = \nu \lambda$).
    One step of SSP-RK3 multiplies each eigencomponent by $R(\nu\lambda)$,
    so the run is stable if all $\nu\lambda$ lie in the shaded region
    $|R(z)| \le 1$. The slider sets the Courant number **in units of the
    rule of thumb**, $\nu\,(2p + 1)$, so 1 means $\nu = 1/(2p + 1)$. The
    right panel runs the scheme with that $\nu$ on a square wave of width
    $7/16$, whose Fourier coefficients up to wavenumber 15 are all nonzero.
    """)
    return


@app.cell
def _(mo):
    eig_p = mo.ui.slider(0, 4, value=2, label="degree p", show_value=True)
    eig_scale = mo.ui.slider(
        0.1, 2.0, step=0.05, value=1.0, label="ν (2p + 1)", show_value=True
    )
    eig_flux = mo.ui.dropdown(["upwind", "central"], value="upwind", label="flux")
    return eig_flux, eig_p, eig_scale


@app.cell(hide_code=True)
def _(SSP_RK3, dg, np, ode):
    EIG_K = 16
    EIG_PS = (0, 1, 2, 3, 4)
    eig_lams = {
        (_p, _fl): np.linalg.eigvals(
            dg.dg_advection_operator(_p, EIG_K, 1.0, _fl, (0.0, float(EIG_K)))
        )
        for _p in EIG_PS
        for _fl in ("upwind", "central")
    }
    cfl_limit = {
        (_p, _fl): dg.dg_cfl_limit(_p, _fl, K=EIG_K)
        for _p in EIG_PS
        for _fl in ("upwind", "central")
    }
    _x = np.linspace(-4.2, 1.0, 261)
    _y = np.linspace(-3.6, 3.6, 361)
    _X, _Y = np.meshgrid(_x, _y)
    eig_region = (_x, _y, np.abs(ode.stability_function(SSP_RK3, _X + 1j * _Y)))

    def square(x):
        """A periodic square wave: 1 on [1/4, 11/16), 0 elsewhere."""
        x = np.asarray(x)
        return np.where((x >= 0.25) & (x < 0.6875), 1.0, 0.0)

    return EIG_K, EIG_PS, cfl_limit, eig_lams, eig_region, square


@app.cell(hide_code=True)
def _(
    EIG_K,
    EIG_PS,
    SSP_RK3,
    cfl_limit,
    dg,
    eig_flux,
    eig_lams,
    eig_p,
    eig_region,
    eig_scale,
    mo,
    np,
    ode,
    plt,
    square,
    viz,
):
    _p, _fl = eig_p.value, eig_flux.value
    _nu = eig_scale.value / (2 * _p + 1)
    _z = _nu * eig_lams[(_p, _fl)]
    _absR = np.abs(ode.stability_function(SSP_RK3, _z))
    _out = _absR > 1 + 1e-9
    _limit = cfl_limit[(_p, _fl)]

    # end at the first step past t = 1, so that the run uses exactly this nu
    _t_end = int(np.ceil(EIG_K / _nu)) * _nu / EIG_K
    with np.errstate(over="ignore", invalid="ignore"):
        _run = dg.dg_advection_1d(_p, EIG_K, _fl, u0=square, t_end=_t_end, cfl=_nu)
    _energy = _run.energy / _run.energy[0]
    _ok = np.isfinite(_energy)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), width_ratios=[1.15, 1])
    viz.stability_region(_ax1, *eig_region, viz.COLORS["stable"], "SSP-RK3: |R| ≤ 1")
    _ax1.plot(
        _z[~_out].real,
        _z[~_out].imag,
        "o",
        color=viz.COLORS["eigenvalue"],
        markersize=3.5,
        label="ν λ inside",
    )
    _ax1.plot(
        _z[_out].real,
        _z[_out].imag,
        "x",
        color=viz.COLORS["unstable_eigenvalue"],
        markersize=6,
        label=f"ν λ outside ({_out.sum()})",
    )
    _ax1.axhline(0, color=viz.COLORS["guide"], linewidth=0.8)
    _ax1.axvline(0, color=viz.COLORS["guide"], linewidth=0.8)
    _ax1.set(
        xlabel="Re z",
        ylabel="Im z",
        xlim=(-4.2, 1.0),
        ylim=(-3.6, 3.6),
        aspect="equal",
        title=f"p = {_p}, {_fl}, ν = {_nu:.3f}",
    )
    _ax1.legend(loc="lower left", fontsize=8)

    _ax2.semilogy(_run.times[_ok], _energy[_ok], color=viz.COLORS["energy"])
    _ax2.axhline(1.0, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
    _ax2.set(
        xlabel="t",
        ylabel="energy ∫u² / initial",
        title=f"square wave, K = {EIG_K}, {_run.steps} steps",
    )
    _fig.tight_layout()

    _units = [cfl_limit[(_q, "upwind")] * (2 * _q + 1) for _q in EIG_PS]
    _unsafe = [str(_q) for _q, _u in zip(EIG_PS, _units, strict=True) if _u < 1]
    _verdict = (
        f"safe for small $p$ but **too large for $p = {', '.join(_unsafe)}$**"
        if _unsafe
        else "safe for every $p$ shown"
    )
    if _fl == "central":
        _shape = "lie on a segment of the imaginary axis"
        _where = "at the two ends of the segment"
    else:
        _shape = "lie on a closed curve"
        _where = (
            "at the left end of the curve, the most strongly damped mode"
            if _p == 0
            else "near the left end of the curve, for a complex pair beside the "
            "leftmost eigenvalue"
        )
    _final = _energy[_ok][-1]
    _now = (
        f"Right now {_out.sum()} of {_z.size} eigenvalues are outside and the"
        f" energy ends at {_final:.2g} times its start."
        if _out.any()
        else f"Right now all are inside and the energy ends at {_final:.3f}"
        " times its start."
    )
    viz.experiment(
        [eig_p, eig_scale, eig_flux],
        _fig,
        mo.md(f"""
    The eigenvalues {_shape} that grows faster than linearly with the
    degree, so $\\nu$ must shrink. The bisected limit for this $p$ and flux is
    $\\nu_{{\\max}} = {_limit:.3f}$, i.e. {_limit * (2 * _p + 1):.2f} on the
    slider. In slider units the upwind limits for $p = 0, \\dots, 4$ are
    {", ".join(f"{_u:.2f}" for _u in _units)}: the rule of thumb $1/(2p + 1)$
    with SSP-RK3 is {_verdict}.

    Push the slider past the limit and the crosses appear first {_where}. The
    energy on the right then grows exponentially in the long run, but just
    past the limit this can be too slow to see by $t = 1$. {_now}

    The central eigenvalues lie on the imaginary axis, where SSP-RK3 is stable
    only up to $|z| = \\sqrt{{3}}$.
    """),
        readout=("max |R(ν λ)|", f"{_absR.max():.4f}"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.4 Burgers: shocks and the limiter

    Burgers' equation on the periodic interval, at 120 unknowns again
    ($K = 120/(p + 1)$ elements). Two initial states:

    - $u_0 = \tfrac14 + \tfrac12 \sin(2\pi x)$ steepens into a shock at
      $t = 1/\pi \approx 0.318$. Until then the reference is the exact
      solution along the characteristics, afterwards a MUSCL finite volume
      run on 1600 cells;
    - a square pulse, $u_0 = 1$ on $(0.2, 0.5)$, gives a rarefaction fan at
      $x = 0.2$ and a shock at $x = 0.5$ moving with speed $1/2$. Until the
      fan catches up with the shock at $t = 0.6$ the exact solution is
      chapter 2.3's `burgers_riemann`, twice.

    DG runs with the Rusanov flux, once with and once without the minmod
    limiter, against chapter 2.3's MUSCL scheme on 120 cells.
    """)
    return


@app.cell
def _(mo, np):
    BURGERS_TIMES = [round(float(_t), 2) for _t in np.arange(0.05, 0.551, 0.05)]
    burg_init = mo.ui.dropdown(["sine", "square pulse"], value="sine", label="u₀")
    burg_p = mo.ui.slider(1, 3, value=2, label="degree p", show_value=True)
    burg_t = mo.ui.slider(
        steps=BURGERS_TIMES, value=0.45, label="time t", show_value=True
    )
    return BURGERS_TIMES, burg_init, burg_p, burg_t


@app.cell(hide_code=True)
def _(BURGERS_TIMES, FAST, cl, np):
    def burgers_sine(x):
        return 0.25 + 0.5 * np.sin(2 * np.pi * np.asarray(x))

    def burgers_pulse(x):
        x = np.asarray(x)
        return np.where((x > 0.2) & (x < 0.5), 1.0, 0.0)

    def pulse_exact(x, t):
        """Rarefaction at 0.2 and shock at 0.5 + t/2, valid for t < 0.6."""
        x = np.asarray(x, dtype=float)
        return np.where(x < 0.5 + t / 2, cl.burgers_riemann(0.0, 1.0, x, t, 0.2), 0.0)

    def sine_exact(x, t):
        """u(x, t) = u0(y) with x = y + t u0(y), by bisection, for t < 1/pi."""
        x = np.asarray(x, dtype=float)
        lo, hi = x - 0.75 * t, x + 0.25 * t  # because -1/4 <= u0 <= 3/4
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            left = mid + t * burgers_sine(mid) < x
            lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
        return burgers_sine(0.5 * (lo + hi))

    # fine-grid reference for the sine, all slider times in one run
    _nf = 800 if FAST else 1600
    _xf, _dxf = cl.cell_centers(0.0, 1.0, _nf)
    _ref = cl.fv_solve(
        cl.cell_averages(burgers_sine, 0.0, 1.0, _nf),
        _dxf,
        BURGERS_TIMES,
        cl.burgers(),
        "Godunov",
        "minmod",
    )
    burgers_ref = {"x": _xf, "u": dict(zip(BURGERS_TIMES, _ref.U, strict=True))}
    return burgers_pulse, burgers_ref, burgers_sine, pulse_exact, sine_exact


@app.cell(hide_code=True)
def _(
    burg_init,
    burg_p,
    burg_t,
    burgers_pulse,
    burgers_ref,
    burgers_sine,
    cl,
    dg,
    draw_dg,
    mo,
    np,
    plt,
    pulse_exact,
    sine_exact,
    viz,
):
    _p, _t = burg_p.value, burg_t.value
    _N = 120
    _K = _N // (_p + 1)
    if burg_init.value == "sine":
        _u0 = burgers_sine
        _xr, _ur = burgers_ref["x"], burgers_ref["u"][_t]

        def _ref(x):
            if _t < 1 / np.pi:
                return sine_exact(x, _t)
            return np.interp(np.mod(x, 1.0), _xr, _ur, period=1.0)

        _lo0, _hi0 = -0.25, 0.75
    else:
        _u0 = burgers_pulse

        def _ref(x):
            return pulse_exact(x, _t)

        _lo0, _hi0 = 0.0, 1.0

    _runs = {
        _lim: dg.dg_burgers_1d(_p, _K, u0=_u0, t_end=_t, limiter=_lim)
        for _lim in (True, False)
    }
    _xc, _dx = cl.cell_centers(0.0, 1.0, _N)
    _fv = cl.fv_solve(
        cl.cell_averages(_u0, 0.0, 1.0, _N),
        _dx,
        [_t],
        cl.burgers(),
        "Godunov",
        "minmod",
    ).U[-1]

    def _overshoot(r):
        _u = r.sample(12)[1]
        return max(float(_u.max()) - _hi0, _lo0 - float(_u.min()), 0.0)

    _over = {_lim: _overshoot(_r) for _lim, _r in _runs.items()}
    # L1 errors (the norm of chapter 2.3) of all three piecewise functions,
    # evaluated on one fine grid of 4000 cell midpoints; FV with the minmod
    # slopes that MUSCL reconstructs from its cell averages
    _xm = (np.arange(4000) + 0.5) / 4000
    _rm = _ref(_xm)
    _j = (_xm * _N).astype(int)
    _slope = cl.minmod(np.roll(_fv, -1) - _fv, _fv - np.roll(_fv, 1))
    _dev = {_lim: np.abs(_r.evaluate(_xm) - _rm) for _lim, _r in _runs.items()}
    _dev["fv"] = np.abs(_fv[_j] + _slope[_j] * (_xm * _N - _j - 0.5) - _rm)
    _err = {_key: float(np.mean(_d)) for _key, _d in _dev.items()}
    _err_fv = _err["fv"]

    # zoom on the steepest part of the reference
    _xs = np.linspace(0, 1, 2001)
    _us = _ref(_xs)
    _x_shock = _xs[np.argmax(np.abs(np.diff(_us)))]

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11.5, 4), width_ratios=[1.5, 1])
    for _ax in (_ax1, _ax2):
        _ax.plot(
            _xs,
            _us,
            color=viz.COLORS["reference"],
            linewidth=4,
            alpha=0.5,
            label="reference",
        )
        _ax.stairs(
            _fv,
            np.linspace(0, 1, _N + 1),
            color=viz.COLORS["fv"],
            linewidth=1.2,
            label="FV (MUSCL)",
        )
        draw_dg(
            _ax, _runs[False], viz.COLORS["unlimited"], "DG, no limiter", linewidth=1.2
        )
        draw_dg(_ax, _runs[True], viz.COLORS["limited"], "DG + minmod", linewidth=1.6)
    _ax1.set(xlabel="x", ylabel="u", title=f"t = {_t:.2f}, p = {_p}, K = {_K}")
    _ax1.legend(loc="upper left", fontsize=8, ncols=2)
    _ax2.set(
        xlabel="x",
        xlim=(_x_shock - 0.08, _x_shock + 0.08),
        title="zoom on the steepest front",
    )
    _fig.tight_layout()

    _smooth = burg_init.value == "sine" and _t < 1 / np.pi
    if burg_init.value != "sine":
        _phase = "The pulse has a shock from the start."
    elif _smooth:
        _phase = f"At $t = {_t:.2f} < 1/\\pi$ the solution is still smooth."
    else:
        _phase = f"At $t = {_t:.2f} > 1/\\pi$ a shock has formed."
    _all = (_err[False], _err[True], _err_fv)
    if _smooth:
        _gain, _loss = (
            f"{_q:.0f}" if _q >= 10 else f"{_q:.1f}"
            for _q in (_err_fv / _err[False], _err[True] / _err[False])
        )
        _verdict = (
            f"While the solution is smooth, unlimited DG is {_gain}"
            " times more accurate than FV, and the limiter makes the DG error"
            f" {_loss} times larger: minmod cannot tell a"
            " smooth peak from a shock and flattens the extrema of the sine too."
        )
    else:
        _near = np.abs(_xm - _x_shock) < 0.03
        _share = min(float(_d[_near].sum() / _d.sum()) for _d in _dev.values())
        _rest = (
            " (most of the rest comes from the rarefaction fan)"
            if burg_init.value != "sine"
            else ""
        )
        _verdict = (
            f"With a shock the three errors are within a factor"
            f" {max(_all) / min(_all):.1f} of each other: at least {_share:.0%} of"
            f" each error sits within 0.03 of the jump{_rest}. There these"
            " schemes are at best first order, so a high degree does not pay at"
            " equal unknowns. What the limiter buys is a solution without new"
            " wiggles, like the TVD schemes of chapter 2.3."
        )
    _mass = max(float(np.ptp(_r.mass)) for _r in _runs.values())
    # overshoots at rounding level are reported as 0
    _over_lim = "0" if _over[True] < 1e-14 else f"{_over[True]:.1e}"
    viz.experiment(
        [burg_init, burg_p, burg_t],
        _fig,
        mo.md(f"""
    {_phase} Without the limiter the polynomials leave the initial range
    [{_lo0:g}, {_hi0:g}] by up to {_over[False]:.3f}; with the limiter by {_over_lim}.
    The $L^1$ errors are {_err[False]:.1e} (DG without
    limiter), {_err[True]:.1e} (DG + minmod) and {_err_fv:.1e} (FV with its
    minmod slopes).

    {_verdict}

    Mass is conserved in every run (largest drift {_mass:.1e}), since neither
    the fluxes nor the limiter change the sum of the cell means.
    """),
        readout=(
            "overshoot: no limiter / minmod",
            f"{_over[False]:.3f} / {_over_lim}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(SPEC_NS_FD, mo):
    _n_max = f"{int(SPEC_NS_FD[-1]):,}".replace(",", r"\,")
    mo.md(rf"""
    ### 4.5 Spectral accuracy: Chebyshev against finite differences

    Solve $-u'' = f$ on $[-1, 1]$ with the exact Dirichlet values, once by
    Chebyshev collocation on $n + 1$ points and once by the tridiagonal
    finite difference scheme on $n + 1$ equispaced points (solved with
    chapter 4's Thomas algorithm). Two exact solutions:

    - $u = 1/(1 + 16x^2)$, analytic except for poles at $\pm i/4$;
    - $u = e^x \sin(\pi x)$, analytic everywhere (entire).

    The middle panel has a logarithmic error axis only: a geometric rate
    $\rho^{{-n}}$ is a straight line there, an algebraic rate $n^{{-2}}$ bends
    and flattens. The right panel uses log-log axes and extends finite
    differences to $n = {_n_max}$.
    """)
    return


@app.cell
def _(mo):
    spec_fun = mo.ui.dropdown(
        ["1/(1 + 16x²)", "eˣ sin(πx)"], value="1/(1 + 16x²)", label="exact u"
    )
    spec_n = mo.ui.slider(4, 80, step=2, value=24, label="degree n", show_value=True)
    return spec_fun, spec_n


@app.cell(hide_code=True)
def _(FAST, ld, np, sc, viz):
    def _rational(x):
        return 1.0 / (1.0 + 16.0 * np.asarray(x) ** 2)

    def _rational_f(x):
        x = np.asarray(x)
        return -(6 * 256.0 * x**2 - 32.0) / (1.0 + 16.0 * x**2) ** 3

    def _entire(x):
        return np.exp(x) * np.sin(np.pi * np.asarray(x))

    def _entire_f(x):
        x = np.asarray(x)
        return -np.exp(x) * (
            (1 - np.pi**2) * np.sin(np.pi * x) + 2 * np.pi * np.cos(np.pi * x)
        )

    SPEC_FUNCS = {
        "1/(1 + 16x²)": (_rational, _rational_f),
        "eˣ sin(πx)": (_entire, _entire_f),
    }
    SPEC_NS = np.arange(4, 81, 2)
    SPEC_NS_FD = np.array(
        [10, 30, 100, 300, 1000, 3000, 10000] + ([] if FAST else [30000])
    )
    SPEC_RHO = 0.25 + np.sqrt(0.25**2 + 1)  # ellipse through the poles +-i/4

    def fd_poisson_error(u, f, n):
        """Max error of the 3-point scheme for -u'' = f on n + 1 points."""
        x = np.linspace(-1, 1, n + 1)
        h = 2.0 / n
        b = h * h * f(x[1:-1])
        b[0] += u(-1.0)
        b[-1] += u(1.0)
        m = n - 1
        ui = ld.thomas(-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1), b)
        return float(np.max(np.abs(ui - u(x[1:-1]))))

    spec_err = {}
    for _name, (_u, _f) in SPEC_FUNCS.items():
        _cheb = np.array(
            [
                np.max(
                    np.abs(
                        sc.cheb_poisson_1d(_f, int(_n), (_u(-1.0), _u(1.0))).u
                        - _u(sc.cheb_points(int(_n)))
                    )
                )
                for _n in SPEC_NS
            ]
        )
        spec_err[_name] = {
            "cheb": np.maximum(_cheb, 1e-17),
            "fd": np.array([fd_poisson_error(_u, _f, int(_n)) for _n in SPEC_NS]),
            "fd_big": np.array(
                [fd_poisson_error(_u, _f, int(_n)) for _n in SPEC_NS_FD]
            ),
        }

    # geometric rate of the rational case, fitted on n >= 30 above rounding
    _e = spec_err["1/(1 + 16x²)"]["cheb"]
    _mask = (SPEC_NS >= 30) & (_e > 1e-12)
    spec_rho_fit = float(np.exp(-np.polyfit(SPEC_NS[_mask], np.log(_e[_mask]), 1)[0]))
    spec_fd_order = {
        _k: viz.empirical_order(1.0 / SPEC_NS_FD, _v["fd_big"])
        for _k, _v in spec_err.items()
    }
    return (
        SPEC_FUNCS,
        SPEC_NS,
        SPEC_NS_FD,
        SPEC_RHO,
        spec_err,
        spec_fd_order,
        spec_rho_fit,
    )


@app.cell(hide_code=True)
def _(
    SPEC_FUNCS,
    SPEC_NS,
    SPEC_NS_FD,
    SPEC_RHO,
    mo,
    np,
    plt,
    sc,
    spec_err,
    spec_fd_order,
    spec_fun,
    spec_n,
    spec_rho_fit,
    viz,
):
    _name, _n = spec_fun.value, spec_n.value
    _u, _f = SPEC_FUNCS[_name]
    _i = int(np.searchsorted(SPEC_NS, _n))
    _err = spec_err[_name]
    _sol = sc.cheb_poisson_1d(_f, _n, (_u(-1.0), _u(1.0)))
    _xf = np.linspace(-1, 1, 600)

    _fig, (_ax1, _ax2, _ax3) = plt.subplots(1, 3, figsize=(13, 3.9))
    _ax1.plot(
        _xf,
        _u(_xf),
        color=viz.COLORS["reference"],
        linewidth=4,
        alpha=0.5,
        label="exact",
    )
    _ax1.plot(
        _xf,
        _sol.evaluate(_xf),
        color=viz.COLORS["chebyshev"],
        label=f"collocation, n = {_n}",
    )
    _ax1.plot(_sol.x, _sol.u, "o", color=viz.COLORS["chebyshev"], markersize=3)
    _ax1.set(xlabel="x", title="Chebyshev collocation")
    _ax1.legend(loc="lower center", fontsize=8)

    _ax2.semilogy(
        SPEC_NS,
        _err["cheb"],
        "o-",
        color=viz.COLORS["chebyshev"],
        markersize=3,
        label="Chebyshev",
    )
    _ax2.semilogy(
        SPEC_NS,
        _err["fd"],
        "o-",
        color=viz.COLORS["fd_vs_chebyshev"],
        markersize=3,
        label="finite differences",
    )
    if _name.startswith("1/"):
        _ax2.semilogy(
            SPEC_NS,
            3.0 * SPEC_RHO ** (-SPEC_NS.astype(float)),
            linestyle="--",
            color=viz.COLORS["guide"],
            label=f"ρ⁻ⁿ, ρ = {SPEC_RHO:.2f}",
        )
    for _key in ("cheb", "fd"):
        _role = "chebyshev" if _key == "cheb" else "fd_vs_chebyshev"
        _ax2.plot(
            [_n],
            [_err[_key][_i]],
            "o",
            color=viz.COLORS[_role],
            markersize=9,
            markeredgecolor=viz.SURFACE,
            markeredgewidth=2,
            zorder=5,
        )
    _ax2.set(
        xlabel="n",
        ylabel="max error",
        ylim=(1e-16, 1e2),
        title="semilog: geometric vs algebraic",
    )
    _ax2.legend(loc="lower left", fontsize=8)

    _ax3.loglog(
        SPEC_NS,
        _err["cheb"],
        "o-",
        color=viz.COLORS["chebyshev"],
        markersize=3,
        label="Chebyshev",
    )
    _ax3.loglog(
        SPEC_NS_FD,
        _err["fd_big"],
        "o-",
        color=viz.COLORS["fd_vs_chebyshev"],
        markersize=3,
        label=f"FD, slope {-spec_fd_order[_name]:.2f}",
    )
    _ax3.set(xlabel="n", ylim=(1e-16, 1e2), title="log-log")
    _ax3.legend(loc="lower left", fontsize=8)
    _fig.tight_layout()

    _tol = 1e-8
    _hit = int(SPEC_NS[np.argmax(_err["cheb"] < _tol)])
    # FD error ~ C n^-2: extrapolate from its largest run
    _n_fd = SPEC_NS_FD[-1] * np.sqrt(_err["fd_big"][-1] / _tol)
    _floor = float(np.min(_err["cheb"]))
    _stall = (
        f"and then stalls at rounding level ({_floor:.0e})"
        if _floor < 1e-13
        else f"and is down to {_floor:.0e} at $n = {SPEC_NS[-1]}$"
    )
    _rate = (
        f"The fitted rate for $n \\ge 30$ is $\\rho \\approx {spec_rho_fit:.2f}$; "
        f"the dashed line $\\rho^{{-n}}$ with $\\rho = {SPEC_RHO:.2f}$ (the "
        "ellipse through the poles $\\pm i/4$) is the asymptotic rate, and "
        "the data approach it slowly from the steep side."
        if _name.startswith("1/")
        else "For an entire function the line even bends downwards: the "
        "convergence is faster than any fixed $\\rho^{-n}$."
    )
    viz.experiment(
        [spec_fun, spec_n],
        _fig,
        mo.md(f"""
    Chebyshev reaches {_tol:.0e} at $n = {_hit}$ {_stall}: a straight
    line on the semilog plot, geometric convergence. {_rate}
    Finite differences converge with slope {spec_fd_order[_name]:.2f}
    on the log-log plot, i.e. like $n^{{-2}}$, and would need about
    $n \\approx$ {_n_fd:.1e} points for {_tol:.0e}.
    The price of collocation is a dense matrix ($O(n^3)$ to solve), but
    with $n$ in the tens that is nothing.
    """),
        readout=(
            "max error: Chebyshev / FD",
            f"{_err['cheb'][_i]:.1e} / {_err['fd'][_i]:.1e}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.6 Poisson in 2D: a tensor product

    On the square $[-1, 1]^2$ the Chebyshev grid is the tensor product of
    the 1D points, and the discrete Laplacian on the $(n - 1)^2$ interior
    points is $D_2 \otimes I + I \otimes D_2$ with the interior block $D_2$
    of $D^2$. Each row has $2n - 3$ nonzeros, since a point couples to its
    whole row and column of the grid. Stored and solved as a dense matrix, as
    here, the direct solve costs $O(n^6)$; it is only for small $n$. The
    exact solution here is $u = e^{x} \sin(\pi x) \sin(\pi y)$, zero on the
    boundary.
    """)
    return


@app.cell
def _(FAST, mo, np):
    SPEC2_NS = [int(_n) for _n in np.arange(4, (17 if FAST else 21), 2)]
    spec2_n = mo.ui.slider(steps=SPEC2_NS, value=12, label="degree n", show_value=True)
    return SPEC2_NS, spec2_n


@app.cell(hide_code=True)
def _(SPEC2_NS, np, sc):
    def poisson2_exact(X, Y):
        return np.exp(X) * np.sin(np.pi * X) * np.sin(np.pi * Y)

    def _rhs(X, Y):
        # -Laplace(u): -u_xx - u_yy with u_yy = -pi^2 u
        _uxx = (
            np.exp(X)
            * np.sin(np.pi * Y)
            * ((1 - np.pi**2) * np.sin(np.pi * X) + 2 * np.pi * np.cos(np.pi * X))
        )
        return -_uxx + np.pi**2 * poisson2_exact(X, Y)

    poisson2 = {}
    for _n in SPEC2_NS:
        _r = sc.cheb_poisson_2d(_rhs, _n)
        _X, _Y = np.meshgrid(_r.x, _r.y)
        poisson2[_n] = (_r, float(np.max(np.abs(_r.u - poisson2_exact(_X, _Y)))))
    return poisson2, poisson2_exact


@app.cell(hide_code=True)
def _(SPEC2_NS, mo, np, plt, poisson2, spec2_n, viz):
    _n = spec2_n.value
    _r, _e = poisson2[_n]
    _X, _Y = np.meshgrid(_r.x, _r.y)
    _errs = np.array([poisson2[_m][1] for _m in SPEC2_NS])

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), width_ratios=[1, 1.1])
    _cs = _ax1.contourf(_X, _Y, _r.u, levels=20, cmap="viridis")
    _ax1.plot(_X.ravel(), _Y.ravel(), ".", color=viz.COLORS["faint"], markersize=2.5)
    _fig.colorbar(_cs, ax=_ax1, shrink=0.85)
    _ax1.set(
        xlabel="x",
        ylabel="y",
        aspect="equal",
        title=f"u on the {_n + 1} × {_n + 1} Chebyshev grid",
    )

    _ax2.semilogy(
        SPEC2_NS, np.maximum(_errs, 1e-17), "o-", color=viz.COLORS["chebyshev"]
    )
    _ax2.plot(
        [_n],
        [max(_e, 1e-17)],
        "o",
        color=viz.COLORS["chebyshev"],
        markersize=10,
        markeredgecolor=viz.SURFACE,
        markeredgewidth=2,
        zorder=5,
    )
    _ax2.set(xlabel="n", ylabel="max error", title="2D collocation error")
    _fig.tight_layout()

    _best = int(SPEC2_NS[int(np.argmin(_errs))])
    viz.experiment(
        [spec2_n],
        _fig,
        mo.md(f"""
    The same geometric decay as in 1D: the error falls from
    {_errs[0]:.1e} at $n = {SPEC2_NS[0]}$ to {_errs.min():.1e} at
    $n = {_best}$, a system of only {(_best - 1) ** 2} unknowns. The
    second-order five-point scheme has an error of order $h^2$; to get
    within reach of this accuracy it would need $h$ near
    $10^{{{np.log10(_errs.min()) / 2:.0f}}}$, far beyond any grid. The
    grid points (dots) crowd towards the edges and the corners, as in 1D.
    """),
        readout=("max error", f"{_e:.1e}"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Three takeaways

    1. **A polynomial per element buys order, the flux buys stability.**
       With the upwind flux, DG of degree $p$ converges like $h^{p+1}$ on
       smooth solutions, and for $p \ge 1$ it beat the second-order finite
       volume scheme there at equal unknowns. The elements couple only through
       chapter 2.3's numerical fluxes. The upwind flux damps the jumps between
       them; the central flux does not damp at all, so wrong wave speeds and
       spurious waves stay in the solution.
    2. **The time step pays for the degree.** The eigenvalues of the DG
       operator grow faster than linearly in the degree, at most like
       $(p + 1)^2/h$, so the stable Courant number of SSP-RK3 falls with $p$.
       The rule of thumb $1/(2p + 1)$ is a guide, not a limit: measure it
       with the eigenvalues and the stability region.
    3. **Smoothness decides between algebraic and geometric.** Local
       methods (FD, FV, DG at fixed $p$) gain a fixed power of $h$; one
       global polynomial on Chebyshev points gains a constant factor per
       point for analytic data. At shocks both need help: a limiter for DG,
       and spectral methods are the wrong tool altogether.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Connections to other chapters

    - **Ch. 2 Interpolation:** Chebyshev points and the barycentric formula
      (in its
      [bonus](https://lukapiljic.github.io/numerics-explorer/02_bonus_interpolation/))
      are where spectral
      collocation starts; the Runge effect is why the points must cluster
      at the ends. The Fourier differentiation matrix is diagonal in the
      basis of chapter 2's FFT.
    - **Ch. 3 Quadrature:** the Gauss–Legendre rule computes the DG mass
      matrix, the volume integrals and the projections; Legendre
      polynomials are its orthogonal family.
    - **Ch. 2.2 Time integration:** SSP-RK3 and stability regions; the DG
      Courant limit is the size of the RK3 region divided by the size of
      the operator's spectrum.
    - **Ch. 2.3 Finite volumes:** DG with $p = 0$ is a finite volume scheme,
      and DG borrows its numerical fluxes, the minmod function, Burgers'
      equation and the Riemann solutions. The limiter plays the role of
      MUSCL's slope limiter.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    from numprog import exercises

    _names = exercises.names(30)
    practice_kind = mo.ui.dropdown(options=_names, value=_names[0], label="exercise")
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 7. Practice

    Solve the exercise on paper, then type your results into the boxes:
    they are checked as you type (fractions like `3/4` and decimals both
    work). "New numbers" draws a fresh exercise of the same kind. The
    answers are tested against the functions this notebook uses.
    "Printable worksheet" downloads six exercises as a PDF, with the solutions
    on separate pages.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # a cell of its own: marimo refuses to read practice_new.value on the click
    # if the button is made in the cell that makes practice_new
    practice_sheet = mo.download(
        data=lambda: exercises.worksheet_pdf([30], count=6, seed=practice_new.value),
        filename="worksheet_2.7.pdf",
        mimetype="application/pdf",
        label="Printable worksheet (PDF)",
    )
    return (practice_sheet,)


@app.cell(hide_code=True)
def _(exercises, mo, practice_kind, practice_new, practice_sheet):
    practice_ex = exercises.make(practice_kind.value, seed=practice_new.value)
    practice_inputs = mo.ui.dictionary(
        {_f.name: mo.ui.text(label=_f.label) for _f in practice_ex.fields}
    )
    mo.vstack(
        [
            mo.hstack(
                [practice_kind, practice_new, practice_sheet], justify="start", gap=1
            ),
            mo.md(practice_ex.question_markdown()),
            practice_inputs.vstack(),
        ]
    )
    return practice_ex, practice_inputs


@app.cell(hide_code=True)
def _(mo, practice_ex, practice_inputs):
    mo.vstack(
        [
            mo.md(practice_ex.feedback_markdown(practice_inputs.value)),
            mo.accordion(
                {
                    "Show the solution step by step": mo.md(
                        practice_ex.solution_markdown()
                    )
                }
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
