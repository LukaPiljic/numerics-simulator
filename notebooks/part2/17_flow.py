import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="2.6 - Incompressible Flow",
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
    from numprog.part2.ch17_flow import flow as fl
    from numprog.part2.ch17_flow import lbm

    return fl, lbm, mo, viz


@app.cell
def _(viz):
    import inspect

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    C = viz.COLORS
    FAST = viz.fast_mode()  # NUMPROG_FAST=1 in CI: fewer steps, same cells
    return C, FAST, inspect, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 2.6 · Incompressible Flow and Turbulence

    Water, air at low speed, blood: their density does not change, and the
    **incompressible Navier–Stokes equations** describe them in two lines,

    $$\mathbf u_t + (\mathbf u\cdot\nabla)\,\mathbf u
      = -\nabla p + \frac{1}{Re}\,\Delta \mathbf u,
      \qquad \nabla\cdot\mathbf u = 0 .$$

    The first line is Newton's law per unit volume (acceleration =
    pressure force + friction), the second says that no fluid is created or
    destroyed. The **Reynolds number** $Re = UL/\nu$ compares inertia with
    friction: honey has $Re \approx 1$, a swimmer about $10^6$.

    There is no equation *for* $p$, so the first question is how a solver
    finds the pressure.

    **In this chapter**

    - the projection method: why every time step solves a Poisson problem for
      the pressure;
    - the staggered grid, and the checkerboards it prevents;
    - the lid-driven cavity against published values, and once more with the
      lattice Boltzmann method;
    - turbulence in two dimensions, and the idea of modelling the small
      eddies (LES);
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live. Only the
    cavities at Re = 1000 are precomputed, with the same code.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Pressure is a Lagrange multiplier

    Take the divergence of the momentum equation. Since
    $\nabla\cdot\mathbf u = 0$ must hold at all times,
    $\nabla\cdot\mathbf u_t = 0$, and what is left is

    $$\Delta p = -\nabla\cdot\bigl((\mathbf u\cdot\nabla)\mathbf u\bigr).$$

    The pressure is whatever it has to be to keep the velocity
    divergence-free, exactly like a Lagrange multiplier keeps an
    optimisation on its constraint (chapter 29 in the follow-up project).
    It reacts instantly and everywhere: incompressible flow has infinitely
    fast sound waves.

    **Chorin's projection method** (1968) turns this into an algorithm.
    Per time step:

    1. **Ignore the pressure** and take an explicit step of the momentum
       equation: a tentative velocity $\mathbf F$ that is not
       divergence-free.
    2. **Solve a Poisson equation** with $\partial p/\partial n = 0$ on the
       walls,

        $$\Delta p = \frac{1}{\delta t}\,\nabla\cdot\mathbf F .$$

    3. **Project**: $\mathbf u = \mathbf F - \delta t\,\nabla p$.
    """)
    return


@app.cell(hide_code=True)
def _(fl, mo, np, plt, viz):
    _N = 16
    _h = 1 / _N
    _f = _h * np.arange(_N + 1)  # faces
    _m = _h * (np.arange(_N) + 0.5)  # centres
    # a swirl plus a source and a sink, on the staggered grid of section 2
    _u = np.sin(np.pi * _f)[None] ** 2 * np.sin(2 * np.pi * _m)[:, None]
    _v = -np.sin(2 * np.pi * _m)[None] * np.sin(np.pi * _f)[:, None] ** 2
    for _x0, _y0, _s in ((0.3, 0.35, 0.09), (0.7, 0.65, -0.09)):
        _ru = (_f[None] - _x0) ** 2 + (_m[:, None] - _y0) ** 2 + 0.01
        _rv = (_m[None] - _x0) ** 2 + (_f[:, None] - _y0) ** 2 + 0.01
        _u += _s * (_f[None] - _x0) / _ru
        _v += _s * (_f[:, None] - _y0) / _rv
    _u[:, [0, -1]] = 0
    _v[[0, -1]] = 0
    _p, _ = fl.solve_pressure(-fl.divergence(_u, _v), "cg")
    _gx, _gy = np.zeros_like(_u), np.zeros_like(_v)
    _gx[:, 1:-1], _gy[1:-1] = fl.mac_gradient(_p)
    _fig, _axes = plt.subplots(1, 3, figsize=(10, 3.9))
    for _ax, _a, _b, _t in (
        (_axes[0], _u, _v, "tentative F"),
        (_axes[1], _gx, _gy, "gradient part δt ∇p"),
        (_axes[2], _u - _gx, _v - _gy, "projected u"),
    ):
        _div = fl.divergence(_a, _b)
        _ax.imshow(
            _div,
            origin="lower",
            extent=(0, 1, 0, 1),
            cmap="RdBu_r",
            vmin=-8,
            vmax=8,
            alpha=np.clip(np.abs(_div) / 10, 0, 0.75),
        )
        _ax.quiver(
            _m,
            _m,
            (_a[:, 1:] + _a[:, :-1]) / 2,
            (_b[1:] + _b[:-1]) / 2,
            color=viz.TEXT,
            scale=14,
            width=0.006,
        )
        viz.sketch(_ax)
        _big = np.abs(_div).max()
        _ax.set_title(_t)
        _ax.set_xlabel(
            f"largest |div| = {_big:.1f}" if _big > 0.05 else "divergence-free"
        )
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(r"""
    Red cells produce fluid, blue cells swallow it. The Poisson equation finds
    exactly the part of $\mathbf F$ that does this; what is left only moves fluid
    around.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Step 3 subtracts the gradient part of $\mathbf F$ (Helmholtz
    decomposition), so the result is divergence-free up to the tolerance of
    step 2. Steps 1 and 3 are cheap stencils; step 2 is a whole linear
    solve, and chapter 6's multigrid decides how fast the simulation runs.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The staggered grid, and why collocated grids suffer from checkerboards

    Put $u$, $v$ and $p$ at the same points and use central differences,

    $$\frac{\partial p}{\partial x} \approx \frac{p_{i+1} - p_{i-1}}{2h} .$$

    The difference skips the middle point, so a pressure that alternates
    $+1, -1, +1, \dots$ has **zero gradient everywhere**: it exerts no force,
    the projection cannot see it, and it can grow freely and ruin the solution.

    The **MAC grid** (marker-and-cell, Harlow and Welch 1965) staggers the
    unknowns, as drawn below. Every pressure difference is now taken between
    direct neighbours, exactly where the velocity it drives lives, and the
    discrete divergence of a cell is its net outflow through its four faces.
    """)
    return


@app.cell(hide_code=True)
def _(C, plt, viz):
    _fig, _ax = plt.subplots(figsize=(6.2, 3.9))
    viz.sketch(_ax)
    _ax.set(xlim=(-0.35, 5.6), ylim=(-0.35, 3.3))
    _ax.add_patch(plt.Rectangle((1, 1), 1, 1, fc=viz.COLORS["highlight"], ec="none"))
    for _i in range(4):
        _ax.plot([_i, _i], [0, 3], color=viz.COLORS["faint"], lw=1)
        _ax.plot([0, 3], [_i, _i], color=viz.COLORS["faint"], lw=1)
    for _i in range(4):
        for _j in range(3):
            viz.arrow(_ax, (_i - 0.2, _j + 0.5), (_i + 0.2, _j + 0.5), color=viz.BLUE)
            viz.arrow(_ax, (_j + 0.5, _i - 0.2), (_j + 0.5, _i + 0.2), color=viz.ORANGE)
    for _i in range(3):
        for _j in range(3):
            _ax.plot(_i + 0.5, _j + 0.5, "o", color=viz.AQUA, ms=8)
    _ax.plot(3.65, 2.5, "o", color=viz.AQUA, ms=8)
    viz.arrow(_ax, (3.45, 1.9), (3.85, 1.9), color=viz.BLUE)
    viz.arrow(_ax, (3.65, 1.1), (3.65, 1.5), color=viz.ORANGE)
    for _y, _t in (
        (2.5, "p in the centre"),
        (1.9, "u on vertical faces"),
        (1.3, "v on horizontal faces"),
    ):
        _ax.text(4.0, _y, _t, va="center")
    _ax.add_patch(
        plt.Rectangle(
            (3.45, 0.5), 0.4, 0.4, fc=viz.COLORS["highlight"], ec=viz.COLORS["faint"]
        )
    )
    _ax.text(4.0, 0.7, "one cell, four faces", va="center")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(C, fl, mo, np, plt):
    _N = 8
    _p = fl.checkerboard(_N)
    _gx, _ = fl.central_gradient(_p)
    _mx, _ = fl.mac_gradient(_p)
    _fig, _axes = plt.subplots(1, 3, figsize=(10, 3.3))
    _axes[0].imshow(_p, cmap="RdBu_r", origin="lower")
    _axes[0].set_title("pressure p = (−1)^(i+j)")
    _axes[1].imshow(_gx, cmap="RdBu_r", vmin=-16, vmax=16, origin="lower")
    _axes[1].set_title(f"collocated ∂p/∂x: max {np.abs(_gx).max():.0f}")
    _axes[2].imshow(_mx, cmap="RdBu_r", vmin=-16, vmax=16, origin="lower")
    _axes[2].set_title(f"staggered ∂p/∂x: max {np.abs(_mx).max():.0f}")
    for _a in _axes:
        _a.set_xticks([])
        _a.set_yticks([])
    for _a, _k in ((_axes[1], "collocated"), (_axes[2], "mac")):
        for _s in _a.spines.values():
            _s.set_edgecolor(C[_k])
            _s.set_linewidth(2)
    _fig.tight_layout()

    mo.vstack(
        [
            _fig,
            mo.md(r"""
    **What to notice:** the middle panel is empty. The same checkerboard on
    the staggered grid gives the largest possible gradient $\pm 2/h$, so the
    projection removes it at once. The price of staggering is bookkeeping:
    three arrays of three different shapes, $(N, N{+}1)$, $(N{+}1, N)$ and
    $(N, N)$, and averaging whenever a $u$ is needed at a $v$ position.
    """),
            mo.md(r"""
    **The details of one step.** The convective fluxes blend central
    differences with the upwind (donor-cell) flux by a parameter
    $\gamma \in [0, 1]$, as in the classical scheme of Griebel, Dornseifer
    and Neunhoeffer. Walls and the moving lid enter through ghost values.

    The pressure solver is CG, multigrid V-cycles on cell centres, or CG
    preconditioned by one V-cycle (chapter 6). With Neumann boundaries the
    constant is in the null space, so it is removed after every cycle.

    The time step obeys both the explicit diffusion limit of chapter 2.1 and
    the CFL condition of chapter 2.3:

    $$\delta t = \tau \min\Bigl(\frac{Re\,h^2}{4},\
      \frac{h}{|u|_{\max}},\ \frac{h}{|v|_{\max}}\Bigr).$$
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fl, inspect, mo):
    _funcs = [
        fl.chorin_projection_step,
        fl.tentative_velocity,
        fl.pressure_vcycle,
        fl.stable_dt,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 3. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part2/ch17_flow/`) and tested in
    `tests/part2/ch17_flow/`.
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
def _(fl, mo, np):
    _rng = np.random.default_rng(0)
    _N = 32
    _state = fl.FlowState(
        np.pad(_rng.standard_normal((_N, _N - 1)), ((0, 0), (1, 1))),
        np.pad(_rng.standard_normal((_N - 1, _N)), ((1, 1), (0, 0))),
        np.zeros((_N, _N)),
    )
    _before = np.abs(fl.divergence(_state.u, _state.v)).max()
    _new, _info = fl.chorin_projection_step(_state, 1e-3, 100.0, tol=1e-10)
    mo.md(f"""
    **One projection, measured.** A random velocity field on {_N}² cells
    has $\\max|\\nabla\\cdot\\mathbf u| = {_before:.1f}$. One step of
    `chorin_projection_step` with multigrid-preconditioned CG
    ({_info.iterations} iterations) leaves
    $\\max|\\nabla\\cdot\\mathbf u| =$ {_info.max_divergence:.1e}: the
    divergence is gone, up to the solver tolerance.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    cav_N = mo.ui.dropdown(
        options={"16 × 16": 16, "32 × 32": 32}, value="16 × 16", label="grid"
    )
    cav_gamma = mo.ui.slider(
        0.0, 1.0, step=0.1, value=0.9, label="donor cell γ", show_value=True
    )
    mo.md(r"""
    ## 4. The lid-driven cavity at Re = 100

    A square box full of fluid; the lid slides to the right with speed 1,
    the other walls stand still (no slip). This is the standard benchmark
    of incompressible solvers: one main vortex, small counter-rotating
    eddies in the bottom corners, and a steady state that Ghia, Ghia and
    Shin (1982) tabulated with a fine multigrid solver. Their $u$ along the
    vertical centre line is typed into `fl.GHIA_U`.

    The simulation starts from rest and runs until the flow stops changing.
    $\gamma = 0$ is pure central differencing, $\gamma = 1$ pure upwind.
    32 × 32 takes a few seconds (longer in the browser).
    """)
    return cav_N, cav_gamma


@app.cell(hide_code=True)
def _(FAST, cav_N, cav_gamma, fl):
    cav = fl.lid_driven_cavity(
        100.0,
        N=cav_N.value,
        T=4.0 if FAST else 20.0,
        gamma=cav_gamma.value,
        steady_tol=1e-3,
    )
    return (cav,)


@app.cell(hide_code=True)
def _(C, cav, cav_N, cav_gamma, fl, mo, np, plt, viz):
    _s = cav.state
    _psi = fl.stream_function(_s)
    _x = np.linspace(0, 1, _s.N + 1)
    _y, _u = fl.centerline_u(_s)
    _gy, _gu = fl.GHIA_U[100]
    _dev = np.abs(np.interp(_gy, _y, _u) - _gu)
    _err = _dev.max()
    _ymax = _gy[np.argmax(_dev)]
    _where = (
        ", in the thin layer under the lid where $u$ changes fastest"
        if _ymax > 0.8
        else ""
    )

    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4.3))
    _ax = _axes[0]
    _ax.contour(
        _x,
        _x,
        _psi,
        levels=np.linspace(_psi.min(), 0, 12)[1:-1],
        colors=C["simulation"],
        linewidths=1,
        linestyles="solid",
    )
    if _psi.max() > 1e-7:  # corner eddies, rotating the other way
        _ax.contour(
            _x,
            _x,
            _psi,
            levels=[1e-6, 1e-5],
            colors=C["les"],
            linewidths=1,
            linestyles="solid",
        )
    _ax.set(
        aspect="equal", xlabel="x", ylabel="y", title="streamlines, lid moving right →"
    )
    _ax = _axes[1]
    _ax.plot(_u, _y, color=C["simulation"], label=f"projection, N = {_s.N}")
    _ax.plot(_gu, _gy, "o", color=C["ghia"], ms=4, label="Ghia et al. (1982)")
    _ax.set(xlabel="u(0.5, y)", ylabel="y", title="u on the vertical centre line")
    _ax.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()

    viz.experiment(
        [cav_N, cav_gamma],
        _fig,
        mo.md(f"""
    The run reached a steady state at $t \\approx$ {_s.t:.1f} after
    {len(cav.steps)} steps. Its centre-line profile stays within {_err:.3f} of
    the reference everywhere ({100 * _err:.1f} % of the lid speed), on a grid
    far coarser than Ghia's 129 × 129; the largest deviation is at $y =
    {_ymax:.3f}${_where}.

    Now slide $\\gamma$ towards 0: the error shrinks. Upwinding is free of
    wiggles at any cell size, as long as the time step is small enough, but it
    adds a numerical viscosity of about $\\gamma |u| h / 2$, which acts like a
    lower Reynolds number.

    Central differences ($\\gamma = 0$) are more accurate, but they are only
    guaranteed to be free of wiggles while the **cell Reynolds number**
    $Re\\,|u|\\,h$ is at most 2. Here it is {100 / _s.N:.1f}: wiggles are
    possible, but this smooth solution shows none, even at $\\gamma = 0$.

    The largest $\\max|\\nabla\\cdot\\mathbf u|$ after any projection was about
    {max(st.max_divergence for st in cav.steps):.1e}.
    """),
        readout=("max deviation from Ghia", f"{_err:.3f}"),
    )
    return


@app.cell(hide_code=True)
def _(C, fl, mo, np, plt):
    _st = fl.load_cavity(1000)
    _x = np.linspace(0, 1, _st.N + 1)
    _gy, _gu = fl.GHIA_U[1000]
    _dev = np.abs(np.interp(_gy, _st.y, _st.u) - _gu)
    _err = _dev.max()
    _psi = _st.psi

    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4.3))
    _ax = _axes[0]
    _neg = np.linspace(_psi.min(), 0, 14)[:-1]
    _pos = np.array([1e-6, 1e-5, 1e-4, 5e-4, 1e-3]) * np.sign(_psi.max())
    _ax.contour(
        _x,
        _x,
        _psi,
        levels=np.sort(_neg),
        colors=C["simulation"],
        linewidths=1,
        linestyles="solid",
    )
    _ax.contour(
        _x,
        _x,
        _psi,
        levels=np.sort(_pos),
        colors=C["les"],
        linewidths=1,
        linestyles="solid",
    )
    _ax.set(
        aspect="equal",
        xlabel="x",
        ylabel="y",
        title="Re = 1000: main vortex and corner eddies",
    )
    _ax = _axes[1]
    _ax.plot(
        _st.u,
        _st.y,
        color=C["simulation"],
        label=f"projection, N = {_st.N}, γ = {_st.gamma:g}",
    )
    _ax.plot(_gu, _gy, "o", color=C["ghia"], ms=4, label="Ghia et al. (1982)")
    _ax.set(xlabel="u(0.5, y)", ylabel="y", title="u on the vertical centre line")
    _ax.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 4b. Higher Reynolds number

    At $Re = 1000$ the vortex moves to the centre, the boundary layers get
    thin and the corner eddies (orange, rotating the other way) grow. The
    run needs about 5,500 projection steps on 64 × 64 cells, too many for
    the browser, so this one was computed with the same code by
    `scripts/make_flow_data.py` and is loaded from `numprog/data/flow`.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** the shape is right, the numbers less so: the profile
    misses the reference by up to {_err:.3f}. This largest error sits at the
    velocity minimum ($y = {_gy[np.argmax(_dev)]:.2f}$), where Ghia's
    $u = {_gu.min():.3f}$ becomes {_st.u.min():.3f}. In the upper part of the
    box it is almost as large: {_dev[_gy > 0.8].max():.3f}.

    Two errors add up: 64 cells do not resolve the boundary layers, and the
    upwind part of the convection ($\\gamma = {_st.gamma:g}$) adds numerical
    viscosity, which lowers the *effective* Reynolds number. Higher $Re$ needs
    finer grids, roughly like $\\sqrt{{Re}}$ per direction for laminar
    boundary layers, and in turbulence far more.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    lb_N = mo.ui.slider(16, 48, step=8, value=24, label="nodes N", show_value=True)
    lb_U = mo.ui.dropdown(
        options={"0.05": 0.05, "0.1": 0.1, "0.2": 0.2},
        value="0.1",
        label="lid speed U (lattice units)",
    )
    mo.md(r"""
    ### 4c. The same cavity from particles: lattice Boltzmann

    A completely different route to the same flow. The **lattice Boltzmann
    method** (LBM) keeps, on every node, nine populations $f_i$: the amount
    of fluid moving with one of the velocities $\mathbf e_i$ of the D2Q9
    lattice (rest, four neighbours, four diagonals). A step is

    $$\underbrace{f_i \leftarrow f_i - \tfrac{1}{\tau}\bigl(f_i -
    f_i^{eq}(\rho, \mathbf u)\bigr)}_{\text{collide: local}}
    \qquad
    \underbrace{f_i(\mathbf x + \mathbf e_i) \leftarrow
    f_i(\mathbf x)}_{\text{stream: one cell}},$$

    with $\rho = \sum_i f_i$ and $\rho\mathbf u = \sum_i \mathbf e_i f_i$.
    A Chapman–Enskog expansion shows that these moments obey
    Navier–Stokes with viscosity $\nu = (\tau - \tfrac12)/3$ and pressure
    $p = \rho/3$, up to errors of order $Ma^2$. **No Poisson equation
    anywhere**: the fluid is slightly compressible, and pressure waves do
    the work the projection did. Walls use *bounce-back*: a population that
    hits a wall comes back reversed, and the moving lid adds a little
    momentum. The lid speed $U$ sets the Mach number $Ma = U\sqrt3$.
    """)
    return lb_N, lb_U


@app.cell(hide_code=True)
def _(C, FAST, cav, fl, lb_N, lb_U, lbm, mo, np, plt, viz):
    import time as _time

    _t0 = _time.perf_counter()
    _run = lbm.lbm_cavity(
        100.0, N=lb_N.value, T=5.0 if FAST else 30.0, U=lb_U.value, steady_tol=1e-6
    )
    _secs = _time.perf_counter() - _t0
    _y, _u = lbm.lbm_centerline_u(_run)
    _gy, _gu = fl.GHIA_U[100]
    _err = np.abs(np.interp(_gy, _y, _u) - _gu).max()
    _py, _pu = fl.centerline_u(cav.state)
    _perr = np.abs(np.interp(_gy, _py, _pu) - _gu).max()
    _st = lbm.load_centerline(1000)
    _proj = fl.load_cavity(1000)
    _g1y, _g1u = fl.GHIA_U[1000]
    _e_lbm = np.abs(np.interp(_g1y, _st.y, _st.u) - _g1u).max()
    _e_proj = np.abs(np.interp(_g1y, _proj.y, _proj.u) - _g1u).max()
    _shear_tau = 0.8
    _, _nu = lbm.shear_wave_decay(32, _shear_tau, 200)

    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for _ax, (_title, _curves, _ref) in zip(
        _axes,
        [
            ("Re = 100, live", [(_pu, _py, C["simulation"],
              f"projection, N = {cav.state.N}"), (_u, _y, C["lbm"],
              f"lattice Boltzmann, N = {_run.N}")], (_gu, _gy)),
            ("Re = 1000, stored", [(_proj.u, _proj.y, C["simulation"],
              f"projection, N = {_proj.N}, γ = {_proj.gamma:g}"), (_st.u, _st.y,
              C["lbm"], f"lattice Boltzmann, N = {_st.N}")], (_g1u, _g1y)),
        ],
        strict=True,
    ):  # fmt: skip
        for _cu, _cy, _col, _lab in _curves:
            _ax.plot(_cu, _cy, color=_col, label=_lab)
        _ax.plot(*_ref, "o", color=C["ghia"], ms=4, label="Ghia et al. (1982)")
        _ax.set(xlabel="u(0.5, y)", ylabel="y", title=_title)
        _ax.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()
    viz.experiment(
        [lb_N, lb_U],
        _fig,
        mo.md(f"""
    The live run took {_run.steps} steps ({_run.convective_times:.1f}
    convective times, {_secs:.1f} s here) at $\\tau =$ {_run.state.tau:.3f},
    with a largest Mach number of {_run.max_mach:.2f}. Its centre line is
    within {_err:.3f} of Ghia's (the projection run above: {_perr:.3f}), and
    the total mass stayed at {_run.mass[-1]:.10g} for {_run.N**2} nodes.

    At Re = 1000 on 64 × 64 nodes the stored LBM run misses Ghia by
    {_e_lbm:.3f}, against {_e_proj:.3f} for the projection solver, but it
    needed {_st.steps} steps instead of about 5,500. A periodic shear wave at
    $\\tau = {_shear_tau}$ decays with $\\nu =$ {_nu:.5f}; the formula
    $(\\tau - 1/2)/3$ predicts {lbm.viscosity_from_tau(_shear_tau):.5f}.

    The two methods agree although they share no equation. LBM adds no
    upwinding, so at Re = 1000 it is more accurate than this projection run
    with $\\gamma = {_proj.gamma:g}$ on the same grid. With $\\gamma = 0$ the
    projection solver is the more accurate one.

    Its price is the time step: particles move one cell per step, so a
    convective time costs $N/U$ steps, and a smaller $U$ (less compressibility
    error) means proportionally more steps. Each step is cheap and *entirely
    local*: no linear solver, no global reduction, only neighbour copies. That
    is why LBM runs so well on GPUs and supercomputers (chapters 8 and 3.4),
    and why it handles porous media and complex geometries where meshing would
    hurt: a wall is just a node that bounces populations back.
    """),
        readout=("max deviation from Ghia", f"{_err:.3f}"),
    )
    return


@app.cell(hide_code=True)
def _(FAST, fl, np):
    # the time-step breakdown: the same 25 steps with each pressure solver
    _sizes = (16, 32) if FAST else (16, 32, 64)
    breakdown = {}
    for _N in _sizes:
        _warm = fl.lid_driven_cavity(100.0, N=_N, T=1.0)
        _dt = min(st.dt for st in _warm.steps)
        for _solver in fl.PRESSURE_SOLVERS:
            _state = _warm.state
            _infos = []
            for _ in range(25):
                _state, _info = fl.chorin_projection_step(
                    _state, _dt, 100.0, solver=_solver
                )
                _infos.append(_info)
            breakdown[_N, _solver] = (
                float(np.mean([i.iterations for i in _infos])),
                sum(i.pressure_time for i in _infos)
                / sum(i.total_time for i in _infos),
                float(np.mean([i.total_time for i in _infos])),
            )
    return (breakdown,)


@app.cell(hide_code=True)
def _(C, breakdown, fl, mo, np, plt):
    _sizes = sorted({k[0] for k in breakdown})
    _labels = {
        "cg": "CG",
        "multigrid": "multigrid V-cycles",
        "pcg_mg": "MG-preconditioned CG",
    }
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.8))
    _w = 0.26
    for _k, _s in enumerate(fl.PRESSURE_SOLVERS):
        _pos = np.arange(len(_sizes)) + (_k - 1) * _w
        _axes[0].bar(
            _pos,
            [breakdown[_n, _s][0] for _n in _sizes],
            _w,
            color=C[_s],
            label=_labels[_s],
        )
        _axes[1].bar(
            _pos, [100 * breakdown[_n, _s][1] for _n in _sizes], _w, color=C[_s]
        )
    for _a in _axes:
        _a.set_xticks(range(len(_sizes)), [f"{_n}²" for _n in _sizes])
        _a.set_xlabel("cells")
    _axes[0].set(ylabel="iterations per step", title="pressure solver iterations")
    _axes[1].set(
        ylabel="% of step time", title="share of the pressure solve", ylim=(0, 100)
    )
    _axes[0].legend(fontsize=8)
    _fig.tight_layout()
    _big = _sizes[-1]
    mo.vstack(
        [
            mo.md(r"""
    ## 5. Where the time goes

    25 steps of the cavity (from a flow that is already moving), each one
    warm-started from the previous pressure, with the three solvers.
    Measured live, so the shares depend on your machine.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** CG needs more iterations on every finer grid
    ({breakdown[_sizes[0], "cg"][0]:.0f} → {breakdown[_big, "cg"][0]:.0f}),
    multigrid does not ({breakdown[_sizes[0], "pcg_mg"][0]:.1f} →
    {breakdown[_big, "pcg_mg"][0]:.1f} for the preconditioned version). Even
    so the pressure solve takes {100 * breakdown[_big, "pcg_mg"][1]:.0f} % of
    a step on {_big}² cells with the best solver: the explicit stencils of
    steps 1 and 3 cost a few array operations, the solve dozens.

    This is why production CFD codes spend most of their engineering on the
    Poisson solver, and why multigrid (chapter 6) and its parallel versions
    (chapters 3.5, 3.4) exist. The warm start matters too: the pressure
    changes little between steps, so even CG starts close to the answer.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Turbulence in two dimensions

    At high Reynolds number the flow becomes chaotic and fills a range of
    scales. To study that without walls we switch to a **periodic box**
    $[0, 2\pi)^2$ and to the **vorticity** $\omega = v_x - u_y$, which in 2D
    is only carried along and diffused:

    $$\omega_t + \mathbf u\cdot\nabla\omega = \nu\,\Delta\omega,
    \qquad \Delta\psi = -\omega,\quad \mathbf u = (\psi_y, -\psi_x).$$

    The pressure has disappeared, and the Poisson equation for $\psi$ is a
    division in Fourier space: $\hat\psi_k = \hat\omega_k / |k|^2$. That makes
    a **pseudo-spectral** method natural: derivatives are exact
    multiplications by $ik$, products are taken on the grid, and the FFT
    (chapter 2, here the iterative radix-2 version) goes back and forth.

    Two details make it work. Products create frequencies up to twice the
    largest one, which an $N$-point grid folds back onto low modes
    (**aliasing**); Orszag's **2/3 rule** keeps only $|k| < N/3$, which makes
    every alias land outside the kept band.

    And the viscous term is stiff, so it is integrated exactly with the factor
    $e^{-\nu|k|^2 t}$ while RK4 handles the non-linear term (an exponential
    integrator, chapter 2.2). The tests check both: the Taylor–Green vortex
    decays like $e^{-2\nu k^2 t}$ to 9 digits, and without viscosity energy is
    conserved up to RK4's time-step error.
    """)
    return


@app.cell(hide_code=True)
def _(FAST, fl, mo):
    # decaying turbulence on 64^2: computed once, about 3 s
    _steps = 120 if FAST else 480
    turb_dt = 0.02
    turb_w0 = fl.random_vorticity(64, k_peak=6.0, rng=3)
    turb = fl.vorticity_spectral_run(
        turb_w0, turb_dt, _steps, nu=1e-3, record_every=_steps // 8
    )
    turb_t = mo.ui.slider(
        steps=list(range(len(turb.times))),
        value=len(turb.times) - 1,
        label="snapshot",
        show_value=False,
    )
    turb_model = mo.ui.dropdown(
        options=["only viscosity ν", "Smagorinsky LES on top"],
        value="only viscosity ν",
        label="small scales",
    )
    return turb, turb_dt, turb_model, turb_t, turb_w0


@app.cell(hide_code=True)
def _(fl, turb, turb_dt, turb_model, turb_w0):
    if turb_model.value == "Smagorinsky LES on top":
        turb_run = fl.vorticity_spectral_run(
            turb_w0,
            turb_dt,
            int(round(turb.times[-1] / turb_dt)),
            nu=1e-3,
            record_every=int(round((turb.times[1] - turb.times[0]) / turb_dt)),
            Cs=0.17,
        )
    else:
        turb_run = turb
    return (turb_run,)


@app.cell(hide_code=True)
def _(C, fl, mo, np, plt, turb, turb_model, turb_run, turb_t, viz):
    _i = turb_t.value
    _w = turb_run.omega[_i]
    _k, _E = fl.energy_spectrum(_w)
    _k0, _E0 = fl.energy_spectrum(turb_run.omega[0])
    _sel = (_k >= 8) & (_k <= 18)
    _slope = np.polyfit(np.log(_k[_sel]), np.log(_E[_sel]), 1)[0] if _i > 0 else np.nan

    _fig = plt.figure(figsize=(11, 3.8))
    _g = _fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1])
    _ax = _fig.add_subplot(_g[0])
    _lim = np.abs(_w).max()
    _ax.imshow(_w, cmap="RdBu_r", vmin=-_lim, vmax=_lim, origin="lower")
    _ax.set(xticks=[], yticks=[], title=f"vorticity, t = {turb_run.times[_i]:.1f}")
    _ax = _fig.add_subplot(_g[1])
    _ax.loglog(_k0, np.maximum(_E0, 1e-16), color=C["reference"], lw=1, label="t = 0")
    _ax.loglog(
        _k, np.maximum(_E, 1e-16), color=C["dns"], label=f"t = {turb_run.times[_i]:.1f}"
    )
    _ref = _E[8] * (_k / _k[8]) ** -3.0
    _ax.loglog(_k[4:], _ref[4:], ":", color=C["ghia"], label="k⁻³")
    _ax.axvline(64 / 3, color=C["reference"], lw=0.8, ls="--")
    _ax.text(64 / 3, 1e-9, " 2/3 cut (per axis)", fontsize=8, color=C["reference"])
    _ax.set(
        xlabel="wavenumber k", ylabel="E(k)", ylim=(1e-10, 1), title="energy spectrum"
    )
    _ax.legend(fontsize=8, loc="lower left")
    _ax = _fig.add_subplot(_g[2])
    _ax.plot(
        turb_run.times,
        turb_run.energy / turb_run.energy[0],
        color=C["energy"],
        label="energy",
    )
    _ax.plot(
        turb_run.times,
        turb_run.enstrophy / turb_run.enstrophy[0],
        color=C["enstrophy"],
        label="enstrophy",
    )
    _ax.axvline(turb_run.times[_i], color=C["reference"], lw=0.8)
    _ax.set(xlabel="t", ylabel="relative to t = 0", ylim=(0, 1.05), title="what decays")
    _ax.legend(fontsize=8)
    _fig.tight_layout()

    if not np.isfinite(_slope):
        _verdict = " (the initial field has no cascade yet; move the slider)"
    elif abs(_slope + 3) < 0.5:
        _verdict = ", close to Kraichnan's −3"
    elif _slope < -3:
        _verdict = (
            ", steeper than −3: early on the cascade has not filled the small "
            "scales yet, later dissipation drains them"
        )
    else:
        _verdict = ", shallower than −3 at this moment"
    _e_loss = 1 - turb_run.energy[-1] / turb_run.energy[0]
    _z_loss = 1 - turb_run.enstrophy[-1] / turb_run.enstrophy[0]
    viz.experiment(
        [turb_t, turb_model],
        _fig,
        mo.md(f"""
    Move the slider. Small vortices merge into larger ones of the same sign
    while thin filaments of vorticity are stretched out between them. Over the
    run the energy drops by only {100 * _e_loss:.0f} %, the enstrophy by
    {100 * _z_loss:.0f} %: in 2D, energy moves to **large** scales (where
    viscosity barely acts) and enstrophy to **small** ones (where it is
    destroyed). This is Kraichnan's dual cascade.

    In the enstrophy range the spectrum falls roughly like $k^{{-3}}$; the
    measured slope between $k = 8$ and $18$ is {_slope:.2f} at this
    snapshot{_verdict}. In 3D it is the other way around: energy cascades to
    small scales, with Kolmogorov's $k^{{-5/3}}$.
    """),
        readout=(
            "spectrum slope, k = 8 to 18",
            f"{_slope:.2f}" if np.isfinite(_slope) else "n/a",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Turbulence modelling: the idea of LES

    A 3D simulation that resolves every eddy (DNS) needs about $Re^{9/4}$
    grid points: about $10^{15}$ for a car ($Re \approx 5\cdot 10^6$).
    **Large-eddy simulation** resolves only the large scales and models the
    effect of the small ones as an extra, local viscosity.
    """)
    return


@app.cell(hide_code=True)
def _(np, plt, viz):
    _k = np.logspace(-0.3, 4, 400)
    # schematic 3D spectrum: rises at the large eddies, k^(-5/3), viscous cut-off
    _E = _k ** (-5 / 3) * (_k / np.hypot(_k, 3)) ** 4 * np.exp(-_k / 900)
    _kc = 60
    _fig, _ax = plt.subplots(figsize=(8.5, 3.5))
    _res = _k <= _kc
    _ax.fill_between(_k[_res], 1e-9, _E[_res], color=viz.COLORS["class_1_region"], lw=0)
    _ax.fill_between(
        _k[~_res], 1e-9, _E[~_res], color=viz.COLORS["class_0_region"], lw=0
    )
    _ax.loglog(_k, _E, color=viz.TEXT)
    _ax.axvline(_kc, color=viz.TEXT_SECONDARY, ls="--", lw=1.2)
    _ax.set(ylim=(1e-8, 9), xlim=(_k[0], _k[-1]), xticks=[], yticks=[])
    _ax.minorticks_off()
    _ax.grid(False)
    _ax.set(xlabel="wavenumber k (large eddies → small eddies)", ylabel="energy E(k)")
    _ax.text(
        5, 3e-6, "resolved\non the grid", ha="center", color=viz.BLUE, weight="bold"
    )
    _ax.text(
        330,
        3e-7,
        "modelled as\nextra viscosity",
        ha="center",
        color=viz.ORANGE,
        weight="bold",
    )
    _ax.text(_kc * 1.12, 1.0, "grid width Δ", color=viz.TEXT_SECONDARY)
    viz.arrow(_ax, (7, 0.5), (45, 0.025), color=viz.GRAY)
    _ax.text(2.6, 1.0, "energy cascade, $k^{-5/3}$", color=viz.TEXT_SECONDARY)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Smagorinsky's model (1963) makes that viscosity large where the
    resolved flow is strongly strained,

    $$\nu_t = (C_s \Delta)^2\, |S|,\qquad |S| = \sqrt{2 S_{ij} S_{ij}},$$

    with the filter width $\Delta$ equal to the grid spacing and
    $C_s \approx 0.17$. Choose "Smagorinsky LES on top" above: the model
    drains enstrophy faster and the spectrum tail drops, which is exactly
    the job of a subgrid model (in 2D, where the energy cascade goes the
    other way, it is too dissipative, a known flaw). Wall-resolved LES,
    dynamic models and RANS are the next steps in a CFD course.

    ## 8. Outlook: 3D and parallel

    In 3D the vorticity form loses its simplicity (vortex stretching), so
    codes keep $\mathbf u$ and $p$, and the pressure Poisson equation is
    solved on billions of cells. The MAC grid splits naturally into
    subdomains with one ghost layer, the halo exchange of chapter 3.4;
    the multigrid becomes parallel multigrid or the preconditioner of a
    Krylov method (chapter 3.5); and the spectral method needs a parallel
    FFT, whose all-to-all transposes are its bottleneck.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Three takeaways

    1. **Pressure is not a state, it is a constraint.** Incompressibility
       turns every time step into "move, then project", and the projection
       is a Poisson solve: the multigrid of chapter 6 is the heart of an
       incompressible solver.
    2. **Where the unknowns live matters.** With central differences a
       collocated grid cannot see the checkerboard pressure; the staggered
       MAC grid couples neighbours and makes the discrete divergence a
       finite-volume balance.
    3. **High Reynolds numbers mean many scales.** Stability needs upwinding
       or small steps, accuracy needs fine grids, and in turbulence energy
       moves across scales (in 2D to large ones, with a $k^{-3}$ enstrophy
       range), which LES models instead of resolving.

    ## 10. Connections to other chapters

    - **Chapter 2:** the iterative FFT and its bit-reversal permutation run
      the spectral solver. **Chapter 5 and 2.2:** explicit Euler for
      momentum, RK4 with an integrating factor for turbulence.
    - **Chapter 6 and 2.1:** multigrid and the stability limit $h^2/4$ of the
      heat equation, now with viscosity $1/Re$. **Chapter 2.3:** the CFL
      condition and upwind fluxes for the convective terms.
    - **Chapter 3.5 and 3.4:** parallel preconditioners and halo exchange,
      the way real CFD codes scale. **Chapter 29 (in the
      follow-up project):** the pressure as a Lagrange multiplier.
    """)
    return


@app.cell
def _(mo):
    from numprog import exercises

    _names = exercises.names(17)
    practice_kind = mo.ui.dropdown(options=_names, value=_names[0], label="exercise")
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 11. Practice

    The divergence of a cell on the staggered grid, the time step of the
    projection method, one pressure correction, and the units of a lattice
    Boltzmann run. Solve on paper, type your results into the boxes, and they
    are checked as you type; typical mistakes get a hint.
    "Printable worksheet" downloads six exercises as a PDF, with the solutions
    on separate pages.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # a cell of its own: marimo refuses to read practice_new.value on the click
    # if the button is made in the cell that makes practice_new
    practice_sheet = mo.download(
        data=lambda: exercises.worksheet_pdf([17], count=6, seed=practice_new.value),
        filename="worksheet_2.6.pdf",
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
