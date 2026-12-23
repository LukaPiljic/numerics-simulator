import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="2.1 - Heat Equation",
    css_file="../numerics.css",
    html_head_file="../chrome.html",
)


@app.cell
async def _():
    import os
    import sys

    # Multithreaded BLAS spends far more time waking its threads than
    # computing on vectors of a few thousand entries (a dot product of 16k
    # numbers: 8 ms with threads, 6 microseconds without). One thread, as in
    # the benchmarks of chapter 8; it must be set before NumPy loads.
    for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_var, "1")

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
    from numprog.part1.ch02_interpolation import fourier as ft
    from numprog.part1.ch06_iterative_methods import iterative as it
    from numprog.part1.ch06_iterative_methods import multigrid as mg
    from numprog.part1.ch07_eigenvalues import eigen as eg
    from numprog.part1.ch08_hardware import hardware as hw
    from numprog.part2.ch09_heat_equation import heat as ht

    return eg, ft, ht, hw, it, mg, mo, viz


@app.cell
def _(viz):
    import inspect
    import time

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    SOLVER_LABEL = {
        "lu": "dense LU (ch. 4)",
        "cg": "CG (ch. 6)",
        "pcg_ssor": "CG + SSOR",
        "pcg_mg": "CG + multigrid V-cycle",
        "multigrid": "multigrid V-cycles",
        "explicit": "explicit Euler (ch. 5)",
    }
    SOLVER_COLOR = {
        "lu": viz.TEXT,
        "cg": viz.BLUE,
        "pcg_ssor": viz.GRAY,
        "pcg_mg": viz.VIOLET,
        "multigrid": viz.AQUA,
        "explicit": viz.ORANGE,
    }
    return SOLVER_COLOR, SOLVER_LABEL, inspect, np, plt, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 2.1 · The Heat Equation from Start to Finish

    *Chapters 4 to 8 on one problem*

    A square metal plate, hot in the middle, its edges held at temperature 0.
    How does it cool down? The temperature $u(x, y, t)$ obeys the **heat
    equation**

    $$\begin{aligned}
    u_t &= \Delta u = u_{xx} + u_{yy} && \text{on } (0,1)^2, \\
    u &= 0 && \text{on the boundary}, \\
    u(\cdot, 0) &= u_0 .
    \end{aligned}$$

    This notebook solves it from the first discretisation to the last
    measured second. Every chapter from 4 to 8 has a part to play.

    **In this chapter**

    - from the equation to a system of ODEs: the grid of chapter 6, and why
      its eigenvalues (chapter 7) make the system stiff;
    - explicit against implicit Euler, and the sharp step limit between
      them (chapter 5);
    - a linear system in every implicit step: LU, conjugate gradients and
      multigrid race to the solution (chapters 4 and 6);
    - why the fastest solver is fast, in flops and on the roofline
      (chapter 8);
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live. Only the
    roofline of 4.5 uses measurements stored with the package.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Problem and intuition

    Heat flows from hot to cold, and the rate of change at a point is the
    curvature of the temperature there: a sharp hot spot cools quickly, a
    gentle slope slowly. The sine mode $\sin(j\pi x)\sin(k\pi y)$, for
    example, decays like $e^{-(j^2 + k^2)\pi^2 t}$:
    """)
    return


@app.cell(hide_code=True)
def _(np, plt, viz):
    _t = np.logspace(-5, 0, 400)
    _x = np.linspace(0, 1, 90)
    _modes = (1, 2, 4, 8, 16)
    _cols = (viz.BLUE, viz.AQUA, viz.VIOLET, viz.ORANGE, viz.GRAY)
    _fig = plt.figure(figsize=(9, 3.6))
    _grid = _fig.add_gridspec(
        3, 2, width_ratios=[1, 3.6], hspace=0.35, wspace=0.12, bottom=0.15
    )
    for _row, _j in enumerate((1, 4, 16)):
        _ax = _fig.add_subplot(_grid[_row, 0])
        _s = np.sin(_j * np.pi * _x)
        _ax.imshow(np.outer(_s, _s), cmap="RdBu_r", vmin=-1, vmax=1)
        viz.sketch(_ax)
        _ax.set_ylabel(
            f"({_j}, {_j})",
            rotation=0,
            ha="right",
            va="center",
            color=_cols[_modes.index(_j)],
        )
    _ax = _fig.add_subplot(_grid[:, 1])
    for _j, _c in zip(_modes, _cols, strict=True):
        _level = 0.5 if _j < 16 else 0.75  # the last label would hit its neighbour
        _at = -np.log(_level) / (2 * _j**2 * np.pi**2)
        _ax.semilogx(_t, np.exp(-2 * _j**2 * np.pi**2 * _t), color=_c)
        _ax.annotate(
            f"({_j}, {_j})",
            (_at, _level),
            xytext=(-5, -5),
            textcoords="offset points",
            color=_c,
            ha="right",
        )
    _ax.set(
        xlabel="time t",
        ylabel="what is left of the mode",
        title="The finer the ripple, the sooner it is gone",
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    That spread of time scales is the whole difficulty. A method that
    follows the fastest scale wastes millions of steps on a solution that is
    smooth after a moment; a method that ignores it has to stay stable
    anyway.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Mechanism

    **Method of lines.** Replace $\Delta$ on an $N \times N$ grid of mesh
    width $h = 1/(N+1)$ by the 5-point stencil of chapter 6. With the grid
    values in a vector $u(t) \in \mathbb{R}^{N^2}$ the PDE becomes a linear
    ODE system,

    $$u'(t) = -A\,u(t), \qquad A = \texttt{Poisson2D}(N),$$

    one ODE per grid point (orange), coupled to its four neighbours (blue).
    The numbers are the entries of $h^2 A$.
    """)
    return


@app.cell(hide_code=True)
def _(it, np, plt, viz):
    _N = 7
    _A = it.poisson_2d(_N).to_dense() / (_N + 1) ** 2  # without the factor 1/h^2
    _row, _col = 3, 2  # the grid point whose equation is highlighted
    _k = _row * _N + _col
    _fig, (_a, _b) = plt.subplots(1, 2, figsize=(9, 4.1))
    viz.sketch(_a, _b)
    _a.set(xlim=(-1.4, _N + 0.4), ylim=(-1.4, _N + 0.4))
    _a.add_patch(
        plt.Rectangle((-1, -1), _N + 1, _N + 1, fc=viz.COLORS["shade"], ec="none")
    )
    for _i in range(_N + 2):
        _a.plot([_i - 1] * 2, [-1, _N], color=viz.COLORS["faint"], lw=0.8)
        _a.plot([-1, _N], [_i - 1] * 2, color=viz.COLORS["faint"], lw=0.8)
    _X, _Y = np.meshgrid(range(_N), range(_N))
    _a.plot(_X.ravel(), _Y.ravel(), "o", color=viz.GRAY, ms=4)
    _near = [_j for _j in np.flatnonzero(_A[_k]) if _j != _k]
    for _j in _near:
        _r, _c = divmod(int(_j), _N)
        _a.plot([_col, _c], [_row, _r], color=viz.BLUE, lw=2)
        _a.plot(_c, _r, "o", color=viz.BLUE, ms=17)
        _a.text(
            _c,
            _r,
            f"{_A[_k, _j]:.0f}".replace("-", "−"),
            color="white",
            ha="center",
            va="center_baseline",
        )
    _a.plot(_col, _row, "o", color=viz.ORANGE, ms=20)
    _a.text(
        _col,
        _row,
        f"{_A[_k, _k]:.0f}",
        color="white",
        ha="center",
        va="center_baseline",
    )
    _a.set_title(f"{_N} × {_N} unknowns, edges held at 0")
    viz.spy(_b, _A, markersize=2.6, color=viz.GRAY)
    _b.axhspan(_k - 0.5, _k + 0.5, color=viz.COLORS["highlight"], zorder=0)
    _b.plot(_near, [_k] * len(_near), "s", color=viz.BLUE, ms=6)
    _b.plot(_k, _k, "s", color=viz.ORANGE, ms=6)
    _b.set_title(f"the matrix A: one row per point, {_N**2} rows")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Stiffness from the spectrum.** $A$ is symmetric positive definite with
    eigenvalues

    $$\lambda_{jk} = \frac{4}{h^2}
    \Bigl(\sin^2\frac{j\pi h}{2} + \sin^2\frac{k\pi h}{2}\Bigr),$$

    from $\lambda_{\min} \approx 2\pi^2$ to $\lambda_{\max} \approx 8/h^2$.
    Their ratio grows like $N^2$: refining the grid *creates* stiffness.

    **Explicit Euler** $u \leftarrow u - \delta t\, A u$ multiplies the
    eigencomponent of $\lambda$ by $1 - \delta t\,\lambda$. It is stable iff
    $\delta t\,\lambda_{\max} \le 2$ (chapter 5: the stability interval
    $[-2, 0]$), i.e. $\delta t \le h^2/4$ roughly. Halving $h$ means four
    times as many steps, each on four times as many points.

    **Implicit Euler** $(I + \delta t A)\,u_{\text{new}} = u_{\text{old}}$
    damps every component by $1/(1 + \delta t\,\lambda)$, stable for every
    $\delta t$. Divided by $\delta t$ this is

    $$\Bigl(\frac{1}{\delta t}\, I + A\Bigr)\,u_{\text{new}} =
    \frac{u_{\text{old}}}{\delta t},$$

    in code `Poisson2D(N, shift=1/dt)`, still symmetric positive definite. One
    linear system per step, and the race is about who solves it fastest:

    | solver | per step | where from |
    |---|---|---|
    | dense LU | $O(n^3)$ once, then $O(n^2)$ | chapter 4 |
    | CG | $O(\sqrt{\kappa})$ iterations of $O(n)$ | chapter 6 |
    | CG + SSOR | fewer iterations, each a sweep | chapter 6 |
    | multigrid | $O(1)$ V-cycles of $O(n)$ | chapter 6, now in 2D |

    with $n = N^2$ unknowns.
    """)
    return


@app.cell(hide_code=True)
def _(ht, inspect, mg, mo):
    _funcs = [
        ht.heat_implicit,
        ht.explicit_stability_limit,
        mg._mg_cycle_2d,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 3. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part2/ch09_heat_equation/` and, from Part 1,
    `src/numprog/part1/ch06_iterative_methods/`) and tested in
    `tests/part2/ch09_heat_equation/` and `tests/part1/ch06_iterative_methods/`.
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
def _(ht):
    # the plate cooling down: 63 x 63 grid, implicit Euler with multigrid,
    # dt = 0.002 up to t = 0.1, every state kept (computed once)
    cool_N, cool_dt = 63, 0.002
    cool = ht.heat_implicit(
        cool_N,
        ht.initial_hot_square(cool_N),
        cool_dt,
        50,
        solver="multigrid",
        tol=1e-8,
        keep_every=1,
    )
    return cool, cool_N


@app.cell
def _(mo):
    cool_step = mo.ui.slider(0, 50, value=5, label="time step", show_value=True)
    mo.vstack(
        [
            mo.md(r"""
    ## 4. Experiments

    ### 4.1 The plate cools

    The hot square $[\frac14, \frac34]^2$ at temperature 1 on a
    $63 \times 63$ grid, implicit Euler with $\delta t = 0.002$, every step
    solved by multigrid. Move through time.
    """),
            cool_step,
        ]
    )
    return (cool_step,)


@app.cell(hide_code=True)
def _(cool, cool_N, cool_step, ht, mo, np, plt, viz):
    _k = cool_step.value
    _U = cool.states[_k].reshape(cool_N, cool_N)
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10.5, 4), width_ratios=[1, 1.3])
    _im = _ax1.imshow(
        _U, origin="lower", extent=(0, 1, 0, 1), cmap="inferno", vmin=0, vmax=1
    )
    _fig.colorbar(_im, ax=_ax1, shrink=0.85)
    _ax1.set(title=f"u at t = {cool.t[_k]:.3f}", xlabel="x", ylabel="y")
    _ax1.grid(False)
    _x = np.arange(1, cool_N + 1) / (cool_N + 1)
    for _j in sorted({0, 2, 5, 15, 50, _k}):
        _ax2.plot(
            _x,
            cool.states[_j].reshape(cool_N, cool_N)[cool_N // 2],
            color=viz.ORANGE if _j == _k else viz.GRAY,
            linewidth=2 if _j == _k else 1,
            alpha=1 if _j == _k else 0.6,
            label=f"t = {cool.t[_j]:.3f}",
        )
    _ax2.set(
        xlabel="x (cut at y = 1/2)",
        ylabel="u",
        ylim=(0, 1.05),
        title="temperature along the middle line",
    )
    _ax2.legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    # how much of the slowest mode is left, and how fast the maximum decays
    _rate = -np.log(cool.max_norm[-1] / cool.max_norm[-11]) / (cool.t[-1] - cool.t[-11])
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Maximum temperature at $t = 0.1$: {cool.max_norm[-1]:.3f}; over the last
    10 steps it decays at the rate {_rate:.1f}, close to $2\pi^2 \approx$
    {2 * np.pi**2:.1f}, the rate of the slowest mode.

    **What to notice:** the corners of the hot square round off within a
    few steps; those are the fast, high-frequency modes. After that the
    profile is a smooth bump whose shape still changes while the next modes
    die out: the modes $(1, 3)$ and $(3, 1)$ decay about five times as fast as
    the slowest one.

    From about $t = 0.05$ on the bump keeps its shape and only shrinks:
    practically only the slowest mode $\sin(\pi x)\sin(\pi y)$ is left,
    decaying like $e^{{-2\pi^2 t}}$. Multigrid needed
    {cool.iterations.mean():.1f} V-cycles per step on average.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(eg, ht, it, mo, np, plt, viz):
    _Ns = np.array([7, 15, 31, 63, 127])
    _lo, _hi, _lz = [], [], []
    for _N in _Ns:
        _l, _u = it.poisson_2d(int(_N)).eigenvalue_bounds()
        _lo.append(_l)
        _hi.append(_u)
        _vals, _ = eg.lanczos(it.poisson_2d(int(_N)), min(60, int(_N) ** 2)).ritz()
        _lz.append((_vals[0], _vals[-1]))
    _lo, _hi, _lz = np.array(_lo), np.array(_hi), np.array(_lz)
    _steps = np.ceil(
        0.1 / np.array([ht.explicit_stability_limit(int(_N)) for _N in _Ns])
    )

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4))
    _ax1.loglog(_Ns, _hi, "o-", color=viz.ORANGE, label="λ_max (closed form)")
    _ax1.loglog(_Ns, _lo, "o-", color=viz.BLUE, label="λ_min (closed form)")
    _ax1.loglog(
        _Ns,
        _lz[:, 1],
        "x",
        color=viz.TEXT,
        markersize=9,
        label="Lanczos, 60 steps (ch. 7 bonus)",
    )
    _ax1.loglog(_Ns, _lz[:, 0], "x", color=viz.TEXT, markersize=9)
    _ax1.axhline(2 * np.pi**2, color=viz.GRAY, linestyle=":", linewidth=1)
    _ax1.set(
        xlabel="grid size N",
        ylabel="eigenvalue of A",
        title="the spectrum of the space discretisation",
    )
    _ax1.legend(fontsize=8, loc="center left")
    _ax2.loglog(_Ns, _hi / _lo, "o-", color=viz.TEXT, label="stiffness λ_max / λ_min")
    _ax2.loglog(
        _Ns,
        _steps,
        "s--",
        color=viz.ORANGE,
        label="explicit Euler steps to reach t = 0.1",
    )
    viz.loglog_reference(_ax2, _Ns, 2, (_Ns[0], _steps[0] * 0.5), label="∝ N²")
    _ax2.set(xlabel="grid size N", title="stiffness grows with the grid")
    _ax2.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()
    _off_hi = 100 * np.max(1 - _lz[:, 1] / _hi)  # in per cent

    mo.vstack(
        [
            mo.md(r"""
    ### 4.2 Stiffness from the spectrum (chapter 7)

    The extreme eigenvalues of $A$ in closed form, and as Ritz values of 60
    matrix-free Lanczos steps
    ([chapter 7 bonus](https://lukapiljic.github.io/numerics-explorer/07_bonus_eigenvalues/)),
    which find exactly the extremal ones first.
    """),
            _fig,
            mo.md(rf"""
    At $N = 127$: $\lambda_{{\min}} =$ {_lo[-1]:.2f}, $\lambda_{{\max}} =$
    {_hi[-1]:.3g}, ratio {_hi[-1] / _lo[-1]:.3g}; explicit Euler needs
    {int(_steps[-1]):,} steps to reach $t = 0.1$.

    **What to notice:** $\lambda_{{\min}}$ does not move; it is the slowest
    physical mode, $2\pi^2$, and it decides how long anything interesting
    happens. $\lambda_{{\max}} \approx 8/h^2$ is a grid artefact, the
    checkerboard mode that oscillates from one grid point to the next, and it
    grows like $N^2$. The physics did not get stiffer; the discretisation did.

    With at most 60 steps Lanczos gives $\lambda_{{\max}}$ to within
    {_off_hi:.2f} % on every grid, but on the finest grids it has not yet
    reached $\lambda_{{\min}}$: at $N = 127$ it returns {_lz[-1, 0]:.1f}. The
    spectrum is symmetric about $4/h^2$, so both ends are equally crowded. But
    an error that is tiny compared with $\lambda_{{\max}} \approx 8/h^2$ is
    large compared with $\lambda_{{\min}} \approx 2\pi^2$.

    The number of steps that $\lambda_{{\min}}$ needs grows like $N$ (about
    $2N$ are enough here), as for CG, whose speed depends on the same ratio.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    ei_factor = mo.ui.slider(
        steps=[0.5, 0.9, 1.0, 1.02, 1.1, 2.0, 10.0],
        value=1.02,
        label="δt / stability limit",
        show_value=True,
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 4.3 Explicit vs. implicit Euler (chapter 5)

    The hot square on a $31 \times 31$ grid up to $t = 0.05$, with
    $\delta t$ a multiple of the explicit stability limit
    $2/\lambda_{\max} \approx h^2/4$. Both methods take the same step.
    """),
            ei_factor,
        ]
    )
    return (ei_factor,)


@app.cell(hide_code=True)
def _(ei_factor, ht, mo, np, plt, viz):
    _N, _T = 31, 0.05
    _limit = ht.explicit_stability_limit(_N)
    _dt = ei_factor.value * _limit
    _steps = int(np.ceil(_T / _dt))
    _u0 = ht.initial_hot_square(_N)
    _ex = ht.heat_explicit(_N, _u0, _dt, _steps)
    _im = ht.heat_implicit(_N, _u0, _dt, _steps, solver="cg", tol=1e-10)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10.5, 4), width_ratios=[1.4, 1])
    _ax1.semilogy(_ex.t, _ex.max_norm, color=viz.ORANGE, label="explicit Euler")
    _ax1.semilogy(_im.t, _im.max_norm, color=viz.BLUE, label="implicit Euler")
    _ax1.set(
        xlabel="t",
        ylabel="max |u|",
        ylim=(1e-3, 1e6),
        title=f"δt = {ei_factor.value:g} × limit ({_steps} steps)",
    )
    _ax1.legend(loc="upper left")
    _U = _ex.u.reshape(_N, _N)
    _v = float(np.max(np.abs(_U)))
    _ax2.imshow(
        _U, origin="lower", cmap="RdBu_r", vmin=-_v, vmax=_v, extent=(0, 1, 0, 1)
    )
    _ax2.set(title="explicit Euler, last state", xticks=[], yticks=[])
    _ax2.grid(False)
    _fig.tight_layout()

    _blown = not _ex.max_norm[-1] < 10
    # amplitude of the checkerboard sin(N pi x) sin(N pi y) in the hot square
    _s = np.sin(_N * np.pi * np.arange(1, _N + 1) / (_N + 1))
    _checker = 4 / (_N + 1) ** 2 * abs(_s @ _u0.reshape(_N, _N) @ _s)
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Final max $|u|$: explicit {_ex.max_norm[-1]:.3g}
    {"(blown up)" if _blown else ""}, implicit {_im.max_norm[-1]:.3g}.

    **What to notice:** at $0.5$ and $0.9$ times the limit both methods cool
    the plate alike. Just above the limit the explicit solution first looks
    fine, then a **checkerboard** appears (right) and explodes: it is the
    eigenvector of $\lambda_{{\max}}$, amplified by $|1 - \delta
    t\,\lambda_{{\max}}| > 1$ in every step. It is there from the start: the
    jump of the hot square contains it with the amplitude {_checker:.4f}. At
    exactly 1.0 it neither grows nor decays.

    Implicit Euler does not care: at 10 times the limit it takes a tenth of
    the steps and stays smooth. Its accuracy is limited by $\delta t$ (order
    1), but its *stability* is not, and for the slow modes that matter here
    large steps are fine.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    race_go = mo.ui.run_button(
        label="Run the race (about 5 s locally, longer in the browser)"
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 4.4 ★ Time to solution (chapters 4 and 6)

    The full simulation of the hot square up to $t = 0.1$ on grids from
    $15^2$ to $127^2$ unknowns, timed live. Implicit Euler takes 10 steps of
    $\delta t = 0.01$ (10 to 650 times the explicit limit), each solved
    to a relative residual of $10^{-8}$ from the previous state. Explicit
    Euler takes as few steps as its stability limit
    $2/\lambda_{\max} \approx h^2/4$ allows.

    Dense LU is only run up to $31^2$ (its $O(n^3)$ factorisation takes about a
    minute at $63^2$), CG + SSOR up to $63^2$ (its wavefront sweeps are
    many small vector operations, slow in Python).
    """),
            race_go,
        ]
    )
    return (race_go,)


@app.cell(hide_code=True)
def _(SOLVER_COLOR, SOLVER_LABEL, ht, mo, np, plt, race_go, time, viz):
    mo.stop(not race_go.value, mo.md("*Press the button to run the race.*"))
    _Ns = [15, 31, 63, 127]
    _limits = {"lu": 31, "pcg_ssor": 63}
    race = {s: {"N": [], "time": [], "its": []} for s in (*ht.SOLVERS, "explicit")}
    for _N in _Ns:
        _u0 = ht.initial_hot_square(_N)
        for _s in ht.SOLVERS:
            if _N > _limits.get(_s, 10**9):
                continue
            _t0 = time.perf_counter()
            _r = ht.heat_implicit(_N, _u0, 0.01, 10, solver=_s, tol=1e-8)
            race[_s]["time"].append(time.perf_counter() - _t0)
            race[_s]["N"].append(_N)
            race[_s]["its"].append(_r.iterations.mean())
        _n_ex = int(np.ceil(0.1 / ht.explicit_stability_limit(_N)))
        _t0 = time.perf_counter()
        ht.heat_explicit(_N, _u0, 0.1 / _n_ex, _n_ex)
        race["explicit"]["time"].append(time.perf_counter() - _t0)
        race["explicit"]["N"].append(_N)
        race["explicit"]["its"].append(_n_ex)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for _s, _d in race.items():
        _n = np.array(_d["N"]) ** 2
        _ax1.loglog(
            _n, _d["time"], "o-", color=SOLVER_COLOR[_s], label=SOLVER_LABEL[_s]
        )
        if _s not in ("lu", "explicit"):
            _ax2.semilogx(
                _n, _d["its"], "o-", color=SOLVER_COLOR[_s], label=SOLVER_LABEL[_s]
            )
    _nn = np.array([15, 127]) ** 2
    viz.loglog_reference(
        _ax1, _nn, 1, (_nn[0], race["multigrid"]["time"][0] * 0.4), label="∝ n"
    )
    _ax1.set(
        xlabel="unknowns n = N²", ylabel="seconds to t = 0.1", title="time to solution"
    )
    _ax1.legend(fontsize=7, loc="upper left")
    _ax2.set(
        xlabel="unknowns n = N²",
        ylabel="iterations per time step",
        title="solver iterations per implicit step",
    )
    _ax2.legend(fontsize=7, loc="upper left")
    _fig.tight_layout()

    def _last(s):
        return race[s]["time"][-1]

    _ssor_growth = race["pcg_ssor"]["its"][-1] / race["pcg_ssor"]["its"][-2]

    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    At $n = 127^2 = 16129$: multigrid {_last("multigrid"):.2f} s, CG +
    multigrid {_last("pcg_mg"):.2f} s, CG {_last("cg"):.2f} s, explicit
    Euler {_last("explicit"):.2f} s ({race["explicit"]["its"][-1]:,} steps).

    **What to notice:** explicit Euler pays twice for every refinement: four
    times the points and four times the steps, $O(n^2)$ in total. It is
    competitive on coarse grids, where it needs no solver at all, and falls
    behind on fine ones.

    Among the implicit solvers, CG's iteration count doubles with every
    refinement ($\sqrt\kappa \sim N$, now on the matrix $I/\delta t + A$),
    SSOR slows that growth to about $\sqrt N$ (a factor of {_ssor_growth:.2f}
    from $31^2$ to $63^2$), but its sweeps are slow in Python, and dense LU is
    out of the race after $31^2$.

    Multigrid and multigrid-preconditioned CG need about 8 iterations
    **whatever the grid**, so their time grows at most like $n$ (on the small
    grids even slower, because the Python overhead per V-cycle dominates): the
    optimal solver.

    Your times depend on the machine (and in the browser on Pyodide), and on
    these small grids so do the slopes. The iteration counts on the right
    hardly do.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(hw, it, mo, np, plt, time, viz):
    from numprog.part1.ch04_direct_solvers.linear_direct import lu_partial_pivot as _lu

    def _best(fn, repeats=5):
        _t = []
        for _ in range(repeats):
            _t0 = time.perf_counter()
            fn()
            _t.append(time.perf_counter() - _t0)
        return min(_t)

    # 2047^2 points: 33 MB per vector, so the two or three vectors of a kernel
    # do not fit in the cache together and stream from memory as on a large grid
    _N = 2047
    _A = it.poisson_2d(_N, 100.0)
    _n = _A.n
    _x = np.random.default_rng(0).random(_n)
    _y = np.random.default_rng(1).random(_n)
    # (flops, bytes) per call with ideal reuse, and the measured time
    _kernels = {
        "stencil A u": (8 * _n, 16 * _n, _best(lambda: _A(_x), repeats=3)),
        "dot product": (2 * _n, 16 * _n, _best(lambda: _x @ _y, repeats=3)),
        "axpy y + a x": (2 * _n, 24 * _n, _best(lambda: _y + 0.5 * _x, repeats=3)),
    }
    _Nlu = 24
    _M = it.poisson_2d(_Nlu, 100.0).to_dense()
    _m = _M.shape[0]
    _kernels[f"LU factorisation, n = {_m}"] = (
        2 * _m**3 / 3,
        16 * _m * _m,  # matrix read, factors written
        _best(lambda: _lu(_M), repeats=1),
    )

    _sizes = hw.load_results("matmul_sizes").records
    _peak = max(
        hw.gflops(_r.n, _r.n, _r.n, _r.median_s)
        for _r in _sizes
        if _r.variant == "blas"
    )
    _mem = hw.load_results("memory").records
    _big = max(_r.n for _r in _mem)
    _bw = hw.bandwidth_gbs(
        _big,
        next(_r.median_s for _r in _mem if _r.variant == "stride8" and _r.n == _big),
    )

    _I = np.logspace(-2, 3, 300)
    _fig, _ax = plt.subplots(figsize=(8.5, 4.6))
    _ax.loglog(
        _I,
        hw.roofline(_I, _peak, _bw),
        color=viz.TEXT,
        linewidth=2.5,
        label="roofline of one core (chapter 8 bonus)",
    )
    _colors = iter([viz.BLUE, viz.AQUA, viz.ORANGE, viz.VIOLET])
    _rows = []
    for _name, (_f, _b, _t) in _kernels.items():
        _g = _f / _t / 1e9
        _ax.loglog(_f / _b, _g, "o", color=next(_colors), markersize=9, label=_name)
        _rows.append((_name, _f / _b, _g))
    _ax.axvline(_peak / _bw, color=viz.GRAY, linestyle=":", linewidth=1)
    _ax.set(
        xlabel="arithmetic intensity [flop / byte]",
        ylabel="GFLOP/s",
        xlim=(0.01, 1000),
        ylim=(1e-3, 3 * _peak),
        title="the solvers' building blocks on the roofline",
    )
    _ax.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()

    _table = "\n".join(f"| {_nm} | {_ai:.3g} | {_g:.3g} |" for _nm, _ai, _g in _rows)
    mo.vstack(
        [
            mo.md(r"""
    ### 4.5 The roofline view (chapter 8 bonus)

    What does one iteration cost, in the language of the [chapter 8
    bonus](https://lukapiljic.github.io/numerics-explorer/08_bonus_hardware/)?
    Plain CG is built from three kernels: the stencil product $Au$, dot
    products and vector updates (axpy). The SSOR sweeps and multigrid's
    transfers between the grids are further loops of the same kind, with a
    fixed number of flops per grid point.

    The speeds of the three kernels are measured here live with NumPy on
    vectors of $2047^2$ entries (33 MB each, so that the two or three vectors
    of a kernel do not fit in the cache together and stream from memory as on
    a large grid). Their arithmetic intensities assume ideal reuse. Both are
    placed on the roofline of the chapter 8 bonus (measured on one core: the
    bandwidth with Numba, the peak with a BLAS matrix product), with the dense
    LU factorisation of a $576 \times 576$ matrix.
    """),
            _fig,
            mo.md(rf"""
    | kernel | intensity [flop/byte] | measured GFLOP/s |
    |---|---|---|
    {_table}

    **What to notice:** all three kernels sit left of the ridge: even with
    ideal caching the memory limits the stencil to about {0.5 * _bw:.0f}
    GFLOP/s and the two vector kernels to at most {_bw / 8:.0f}, while the
    core can do {_peak:.0f}. They are **memory-bound**, so no amount of clever
    arithmetic makes one CG iteration much cheaper; the only lever is doing
    fewer of them.

    That is what multigrid does: in 4.4 it needs about 8 V-cycles per time
    step on every grid, each worth about 5 CG iterations (by the counts of
    4.6), while the number of CG iterations doubles with every refinement. It
    does not win by sweeping faster.

    Dense LU is the opposite: with ideal reuse its intensity grows with $n$,
    so it could be compute-bound. That takes a blocked algorithm; ours updates
    the whole remaining matrix once per column and stays far below the peak.
    Either way it does $O(n^3)$ work, so even perfect efficiency per flop
    would not save it.

    (Live NumPy, and especially the browser, stays below these roofs. The
    stencil, the axpy and the LU create temporary arrays and pass over the
    data several times, the lesson of section 1 of the [chapter 8
    bonus](https://lukapiljic.github.io/numerics-explorer/08_bonus_hardware/).
    The dot product is a single library call without temporaries and can come
    closer to its roof.)
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.6 ★ Three solvers, counted in flops (chapters 2 and 6)

    **The question.** Section 4.4 timed the solvers, and times depend on
    the machine and on Python's overhead. How much *work* does each one do?
    The race here solves the plain Poisson problem $-\Delta u = f$ (zero
    boundary values) once, on grids from $15^2$ to $255^2$ unknowns, with a
    source that is a patch of constant heating plus an off-centre Gaussian
    spike, so that no solver gets a single sine mode for free. The work is
    counted in floating-point operations, which do not depend on the
    machine.

    **The three methods.**

    - **CG** (chapter 6) on `Poisson2D(N)`, stopped at a relative residual
      of $10^{-8}$. Its iteration count grows like $\sqrt\kappa \sim N$.
    - **Multigrid V-cycles** (`multigrid_2d`, two damped Jacobi sweeps
      before and after the coarse-grid correction), stopped at the same
      residual. The cycle count does not depend on $N$.
    - **Fast sine transform** (`fourier.fast_poisson_2d`, chapter 2). The
      2D sine modes are the eigenvectors of the 5-point Laplacian, so the
      solver transforms $f$ (DST-I), divides by the eigenvalues
      $\lambda_k + \lambda_l$ and transforms back. It does not iterate; its
      answer is exact up to rounding. (For the implicit heat step it would
      divide by $1/\delta t + \lambda_k + \lambda_l$ instead.)

    **The counting rule.** One application of the 5-point stencil, the
    product $Au$, costs 8 flops per grid point (as in 4.5); a dot product or
    a vector update $y + \alpha x$ costs 2 per point. The work of each
    solver then follows from its code:

    - **CG:** $13n$ to start (the norm of $b$ and the first residual), then
      $18n$ per iteration (one stencil product, two dot products, three
      updates). The $11n$ that confirm the final residual are left out.
    - **Multigrid:** on a level with $n_\ell$ points, $12 n_\ell$ per
      smoothing sweep (stencil, difference, scaling, update), $9 n_\ell$
      for the residual, 11 flops per coarse point for full weighting and
      about 3 per fine point for bilinear interpolation and the
      correction; plus $13n$ to start and $11n$ per cycle for the residual
      norm of the stopping test.
    - **Sine transform:** the FFT butterflies, counted by
      `fast_poisson_2d` as they run, plus the eigenvalue division and the
      scaling.

    with $n = N^2$ unknowns on the finest grid.
    """)
    return


@app.cell(hide_code=True)
def _(ft, it, mg, np, viz):
    # the race: every solver on every grid once (about 1.5 s; 255^2 is
    # skipped in fast mode); flops by the counting rule of the text
    poisson_Ns = [15, 31, 63, 127] if viz.fast_mode() else [15, 31, 63, 127, 255]
    POISSON_TOL = 1e-8
    _NU = 2  # smoothing sweeps before and after the correction (the default)

    def _vcycle_flops(N):
        """Counted flops of one V-cycle of multigrid_2d on an N x N grid."""
        if N == 1:
            return 1  # exact division on the coarsest grid
        n, Nc = N * N, (N - 1) // 2
        smooth = 2 * _NU * 12 * n  # stencil 8, residual 1, scale 2, update 1
        residual = 9 * n
        restrict = 11 * Nc * Nc
        # bilinear interpolation: 2 flops at edge midpoints, 4 at cell
        # centres, then 1 per fine point for the correction
        prolong = 4 * Nc * (Nc + 1) + 4 * (Nc + 1) ** 2 + n
        return smooth + residual + restrict + prolong + _vcycle_flops(Nc)

    def _source(N):
        _x = np.arange(1, N + 1) / (N + 1)
        _X, _Y = np.meshgrid(_x, _x)
        _patch = (_X > 0.2) & (_X < 0.55) & (_Y > 0.3) & (_Y < 0.85)
        return _patch + 5 * np.exp(-80 * ((_X - 0.75) ** 2 + (_Y - 0.25) ** 2))

    poisson_race = {}
    for _N in poisson_Ns:
        _n, _h = _N * _N, 1 / (_N + 1)
        _f = _source(_N)
        _A = it.poisson_2d(_N)
        _fft = ft.fast_poisson_2d(_f, _h)
        _u = _fft.u.ravel()
        _scale = np.max(np.abs(_u))
        _cg = it.cg(_A, _f.ravel(), tol=POISSON_TOL)
        _mg = mg.multigrid_2d(_f.ravel(), nu=_NU, tol=POISSON_TOL)
        _k_cg = np.arange(_cg.iterations + 1)
        _k_mg = np.arange(_mg.iterations + 1)
        _cycle = _vcycle_flops(_N) + 11 * _n
        poisson_race[_N] = {
            "n": _n,
            "cg": {
                "its": _cg.iterations,
                "work": 13 * _n + 18 * _n * _k_cg,
                "res": _cg.residuals,
                "err": np.max(np.abs(_cg.x - _u)) / _scale,
            },
            "mg": {
                "its": _mg.iterations,
                "work": 13 * _n + _cycle * _k_mg,
                "res": _mg.residuals,
                "err": np.max(np.abs(_mg.x - _u)) / _scale,
            },
            "dst": {
                "its": 0,
                "work": np.array([_fft.flops]),
                "res": np.array(
                    [np.linalg.norm(_f.ravel() - _A(_u)) / np.linalg.norm(_f)]
                ),
                "err": 0.0,
            },
        }
    return POISSON_TOL, poisson_Ns, poisson_race


@app.cell
def _(mo, poisson_Ns):
    poisson_size = mo.ui.slider(
        steps=poisson_Ns,
        value=poisson_Ns[-2],
        label="grid N (N × N unknowns)",
        show_value=True,
    )
    return (poisson_size,)


@app.cell(hide_code=True)
def _(POISSON_TOL, mo, np, plt, poisson_Ns, poisson_race, poisson_size, viz):
    _N = poisson_size.value
    _d = poisson_race[_N]
    _n = _d["n"]
    _label = {"cg": "CG", "mg": "multigrid V-cycles", "dst": "fast sine transform"}
    _color = {
        "cg": viz.COLORS["cg"],
        "mg": viz.COLORS["multigrid"],
        "dst": viz.COLORS["dct"],
    }

    def _per_unknown(N, s):
        return poisson_race[N][s]["work"][-1] / poisson_race[N]["n"]

    _ns = np.array([poisson_race[_M]["n"] for _M in poisson_Ns])
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for _s in ("cg", "mg", "dst"):
        _pu = np.array([_per_unknown(_M, _s) for _M in poisson_Ns])
        _ax1.loglog(_ns, _pu, "o-", color=_color[_s], label=_label[_s])
        _ax1.plot(
            [_n],
            [_per_unknown(_N, _s)],
            "o",
            color=_color[_s],
            markersize=10,
            markeredgecolor=viz.SURFACE,
            markeredgewidth=2,
            zorder=5,
        )
        _r = _d[_s]
        _ax2.semilogy(
            _r["work"] / _n,
            np.maximum(_r["res"], 1e-17),
            "o" if _s == "dst" else ".-",
            color=_color[_s],
            markersize=9 if _s == "dst" else 4,
            label=_label[_s],
        )
    _ax1.set(
        xlabel="unknowns n = N²",
        ylabel="flops per unknown",
        title="counted work to solve once",
    )
    _ax1.legend(fontsize=8, loc="upper left")
    _ax2.axhline(POISSON_TOL, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
    _ax2.set(
        xscale="log",
        xlabel="flops so far / n",
        ylabel="relative residual",
        title=f"convergence against work, N = {_N}",
    )
    _ax2.legend(fontsize=8, loc="lower left")
    _fig.tight_layout()

    def _row(M):
        _r = poisson_race[M]
        _cells = [
            f"{M}²",
            f"{_r['n']:,}",
            f"{_r['cg']['its']}",
            f"{_r['cg']['work'][-1]:.3g}",
            f"{_r['mg']['its']}",
            f"{_r['mg']['work'][-1]:.3g}",
            f"{_r['dst']['work'][-1]:.3g}",
            " / ".join(f"{_per_unknown(M, _s):,.0f}" for _s in ("cg", "mg", "dst")),
        ]
        if M == _N:
            _cells = [f"**{_c}**" for _c in _cells]
        return "| " + " | ".join(_cells) + " |"

    _table = mo.md(
        "| grid | n | CG its | CG flops | MG cycles | MG flops | sine flops "
        "| flops per unknown CG / MG / sine |\n"
        "|---|---|---|---|---|---|---|---|\n" + "\n".join(_row(_M) for _M in poisson_Ns)
    )

    _cg_pu, _mg_pu, _dst_pu = (_per_unknown(_N, _s) for _s in ("cg", "mg", "dst"))
    _big, _prev = poisson_Ns[-1], poisson_Ns[-2]
    _cg_growth = poisson_race[_big]["cg"]["its"] / poisson_race[_prev]["cg"]["its"]
    _dst_step = _per_unknown(_big, "dst") - _per_unknown(_prev, "dst")
    _mg_cycles = sorted({poisson_race[_M]["mg"]["its"] for _M in poisson_Ns})
    _mg_range = (
        f"{_mg_cycles[0]} to {_mg_cycles[-1]}"
        if len(_mg_cycles) > 1
        else f"{_mg_cycles[0]}"
    )
    _doublings = (
        max(_per_unknown(_big, "mg") - _per_unknown(_big, "dst"), 0) / _dst_step
    )
    _cross = int(np.log2(_big + 1) + _doublings)

    viz.experiment(
        [poisson_size],
        [_fig, _table],
        mo.md(rf"""
    At $N = {_N}$ CG needs {_d["cg"]["its"]} iterations, {_cg_pu:,.0f}
    flops per unknown; multigrid {_d["mg"]["its"]} V-cycles, {_mg_pu:,.0f}
    flops per unknown; the sine transform {_dst_pu:,.0f}. All three agree:
    the iterative solutions differ from the transform's by
    {_d["cg"]["err"]:.0e} (CG) and {_d["mg"]["err"]:.0e} (multigrid)
    relative to its maximum, and the transform's own residual is
    {_d["dst"]["res"][0]:.0e}.

    CG's iteration count grows by a factor {_cg_growth:.2f} from $N = {_prev}$
    to $N = {_big}$, so its work per unknown grows like $N$ and its total like
    $n^{{3/2}}$. Multigrid needs {_mg_range} cycles on every grid: a constant
    price per unknown, the optimal $O(n)$.

    The sine transform is cheaper still, by a factor {_mg_pu / _dst_pu:.1f}
    here, and exact; its price per unknown rises by only about {_dst_step:.0f}
    flops with every doubling of $N$ (the $\log N$ of the FFT), so multigrid's
    constant price would undercut it only around $N \approx 2^{{{_cross}}}$,
    far beyond any real grid.

    The catch is in the method, not the count: the transform needs constant
    coefficients on a rectangle. A variable conductivity or a curved plate
    breaks the diagonalisation, while multigrid does not need it: it works
    with a stencil on every grid level, if the smoother suits the problem.
    (For a conductivity that is much larger in one direction, the damped
    Jacobi smoother used here is too weak.)

    Multigrid's bill is also inflated by the tolerance $10^{{-8}}$, far below
    the discretisation error ($O(h^2)$ for a smooth source, only about $O(h)$
    here, because the edges of the patch do not lie on grid lines); full
    multigrid stops there after about the work of one or two V-cycles.
    """),
        readout=("sine transform vs multigrid", f"{_mg_pu / _dst_pu:.1f}× fewer flops"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Three takeaways

    1. **Refining the grid creates stiffness.** $\lambda_{\max} \approx
       8/h^2$ belongs to the grid, not to the physics, yet it sets the
       explicit step to $h^2/4$: four times the steps for every halving of
       $h$.
    2. **Implicit steps move the cost into a linear solver**, and then the
       solver decides everything: dense LU needs $O(n^3)$ work and $O(n^2)$
       memory (2 GB for the matrix alone at $127^2$ unknowns), CG's
       iterations grow with $N$, multigrid needs a constant number of
       $O(n)$ cycles.
    3. **Memory-bound kernels are sped up by doing fewer of them.** Every
       iterative solver here streams vectors at a fraction of a flop per
       byte; the algorithm, not the hardware, is the lever.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Connections to the chapters

    - **Chapter 1, floating point.** The explicit blow-up of 4.3 needs no
      rounding errors, because the jump of the hot square already contains
      the checkerboard mode. The smooth start $\sin(\pi x)\sin(\pi y)$ does
      not: just above the limit it would decay for ever in exact arithmetic,
      but rounding errors feed the checkerboard, and it blows up all the
      same, only later.
    - **Chapter 2, Fourier transforms.** The DST-I built on the FFT
      diagonalises the 5-point Laplacian; it is the direct solver of 4.6.
    - **Chapter 4, direct solvers.** Dense LU with partial pivoting is the
      first entry of the race and the reason sparse direct solvers reorder
      their unknowns (fill-in).
    - **Chapter 5, ODEs.** Explicit vs. implicit Euler and the stability
      interval $[-2, 0]$, now with $\lambda$ from a PDE.
    - **Chapter 6, iterative methods.** The Poisson operator, CG, SSOR, and
      the 1D multigrid idea, now in 2D (`multigrid_2d`) and as a
      preconditioner for CG.
    - **Chapter 7, eigenvalues.** The spectrum of $A$ is the stiffness, and
      Lanczos
      ([bonus](https://lukapiljic.github.io/numerics-explorer/07_bonus_eigenvalues/))
      finds its upper end in 60 matrix-free steps; the lower end needs a
      number of steps that grows like $N$.
    - **Chapter 8, hardware.** The roofline
      ([bonus](https://lukapiljic.github.io/numerics-explorer/08_bonus_hardware/))
      says why the iterative solvers are memory-bound and why only fewer
      iterations help.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    from numprog import exercises

    _names = exercises.names(9)
    practice_kind = mo.ui.dropdown(options=_names, value=_names[0], label="exercise")
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 7. Practice

    The three exercises are about the heat equation itself: the explicit
    stability limit from Gershgorin's theorem, one implicit Euler step as a
    tridiagonal solve, and the work of explicit against implicit time
    stepping. The methods of chapters 4 to 7, which the capstone uses, are
    practised in
    [numerics-explorer](https://lukapiljic.github.io/numerics-explorer/).

    Solve on paper, type your results into the boxes, and they are checked as
    you type; typical mistakes get a hint. "New numbers" draws a fresh
    exercise of the same kind.
    "Printable worksheet" downloads six exercises as a PDF, with the solutions
    on separate pages.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # a cell of its own: marimo refuses to read practice_new.value on the click
    # if the button is made in the cell that makes practice_new
    practice_sheet = mo.download(
        data=lambda: exercises.worksheet_pdf([9], count=6, seed=practice_new.value),
        filename="worksheet_2.1.pdf",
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
