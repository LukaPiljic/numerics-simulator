import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="2.3 - Finite Volumes",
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
    from numprog.part2.ch15_finite_volumes import conservation as cl
    from numprog.part2.ch15_finite_volumes import systems as sy

    return cl, mo, sy, viz


@app.cell
def _(viz):
    import inspect

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    SCHEME_COLORS = {
        "upwind": viz.ORANGE,
        "Lax-Friedrichs": viz.GRAY,
        "Lax-Wendroff": viz.VIOLET,
        "MUSCL minmod": viz.AQUA,
        "MUSCL superbee": viz.BLUE,
        "MUSCL van Leer": viz.TEXT,
    }
    SCHEMES = {
        "upwind": ("upwind", None),
        "Lax-Friedrichs": ("Lax-Friedrichs", None),
        "Lax-Wendroff": ("Lax-Wendroff", None),
        "MUSCL minmod": ("Godunov", "minmod"),
        "MUSCL superbee": ("Godunov", "superbee"),
        "MUSCL van Leer": ("Godunov", "van Leer"),
    }

    def profile(x):
        """A square wave and a smooth Gaussian on the periodic interval [0, 1]."""
        return np.where((x > 0.1) & (x < 0.35), 1.0, 0.0) + np.exp(
            -300 * (x - 0.7) ** 2
        )

    return SCHEMES, SCHEME_COLORS, inspect, np, plt, profile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 2.3 · Conservation Laws and Finite Volumes

    Mass, momentum, energy, cars on a road: many physical quantities are
    neither created nor destroyed, only moved. In 1D that is a
    **conservation law**

    $$u_t + f(u)_x = 0,$$

    where $f(u)$ is the flux. Integrated over a cell $[x_{i-1/2}, x_{i+1/2}]$
    it says exactly: the amount in the cell changes by what flows in minus
    what flows out.

    A **finite volume method** keeps the cell averages $u_i$ and updates them
    with numerical fluxes at the faces,

    $$u_i^{n+1} = u_i^n - \frac{\delta t}{\delta x}\bigl(F_{i+1/2} - F_{i-1/2}\bigr),
    \qquad F_{i+1/2} = F(u_i, u_{i+1}).$$
    """)
    return


@app.cell(hide_code=True)
def _(np, plt, viz):
    _u = [0.75, 1.0, 1.35, 0.95, 0.6]
    _fig, _ax = plt.subplots(figsize=(8.5, 3))
    viz.sketch(_ax, equal=False)
    _ax.set(xlim=(-0.1, 5.1), ylim=(-0.38, 1.95))
    for _i, _h in enumerate(_u):
        _mid = _i == 2
        _ax.add_patch(
            plt.Rectangle(
                (_i, 0),
                1,
                _h,
                ec=viz.TEXT_SECONDARY,
                lw=1,
                fc=viz.COLORS["class_1_region" if _mid else "shade"],
            )
        )
        _name = ["i−2", "i−1", "i", "i+1", "i+2"][_i]
        _ax.text(
            _i + 0.5, _h / 2, f"$u_{{{_name}}}$", ha="center", va="center", fontsize=13
        )
    for _x, _lab, _c in ((2, "$F_{i-1/2}$", viz.BLUE), (3, "$F_{i+1/2}$", viz.ORANGE)):
        viz.arrow(_ax, (_x - 0.33, 1.55), (_x + 0.33, 1.55), color=_c, linewidth=3)
        _ax.plot([_x, _x], [0, 1.45], color=_c, lw=2.5)
        _ax.text(_x, 1.7, _lab, color=_c, ha="center", fontsize=13)
    _ax.text(2, -0.25, "in", color=viz.BLUE, ha="center", weight="bold")
    _ax.text(3, -0.25, "out", color=viz.ORANGE, ha="center", weight="bold")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    What one cell loses, its neighbour gains, so the total is conserved to
    rounding, even across shocks, where the differential form no longer makes
    sense. The art is the numerical flux $F$.

    **In this chapter**

    - advection with six schemes: which ones smear, which ones wiggle, and
      the modified equation that explains why;
    - the CFL condition, orders of accuracy, and what a jump does to them;
    - shocks and rarefactions: Burgers' equation and traffic flow;
    - systems: a dam break and Sod's shock tube, against exact solutions;
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(SCHEMES, mo):
    a_cfl = mo.ui.slider(
        0.1, 1.0, step=0.05, value=0.5, label="CFL number", show_value=True
    )
    a_turns = mo.ui.slider(1, 5, step=1, value=1, label="revolutions", show_value=True)
    a_N = mo.ui.slider(
        steps=[50, 100, 200, 400], value=200, label="cells N", show_value=True
    )
    a_pick = mo.ui.multiselect(
        options=list(SCHEMES), value=["upwind", "Lax-Wendroff", "MUSCL superbee"],
        label="schemes",
    )  # fmt: skip
    mo.vstack(
        [
            mo.md(r"""
    ## 1. Advection: the simplest conservation law

    For $f(u) = a u$ every profile moves with speed $a$, unchanged: after
    one revolution on a periodic interval it is back where it started.
    Any change is the scheme's error. The numerical fluxes:

    | scheme | flux $F(u_L, u_R)$ | order | new wiggles? |
    |---|---|---|---|
    | upwind | $f$ from the side the wave comes from | 1 | no |
    | Lax–Friedrichs | average $-\dfrac{\delta x}{2\delta t}(u_R - u_L)$ | 1 | zig-zag |
    | Lax–Wendroff | $f$ at a half time step (Richtmyer) | 2 | yes |
    | MUSCL + limiter | Godunov flux of limited slopes | 2 (smooth) | no (CFL ≤ ½) |
    """),
            mo.hstack([a_cfl, a_turns, a_N], justify="start", gap=2),
            a_pick,
        ]
    )
    return a_N, a_cfl, a_pick, a_turns


@app.cell(hide_code=True)
def _(
    SCHEMES, SCHEME_COLORS, a_N, a_cfl, a_pick, a_turns, cl, mo, np, plt, profile, viz
):
    _N = a_N.value
    _x, _dx = cl.cell_centers(0, 1, _N)
    _u0 = cl.cell_averages(profile, 0, 1, _N)
    _T = float(a_turns.value)
    _fig, _ax = plt.subplots(figsize=(9, 3.9))
    _ax.plot(_x, _u0, color=viz.COLORS["reference"], lw=1.2, label="exact")
    _rows = []
    for _name in a_pick.value:
        _nf, _lim = SCHEMES[_name]
        _r = cl.fv_solve(
            _u0, _dx, [_T], cl.advection(1.0), _nf, limiter=_lim, cfl=a_cfl.value, x=_x
        )
        _u = _r.U[-1]
        _ax.plot(_x, _u, color=SCHEME_COLORS[_name], label=_name)
        _rows.append(
            f"    | {_name} | {cl.l1_error(_u, _u0, _dx):.4f} | "
            f"{cl.total_variation(_u) - cl.total_variation(_u0):+.3f} | "
            f"{_u.min():+.3f} | {(_u.sum() - _u0.sum()) * _dx:+.1e} |"
        )
    _ax.set(xlabel="x", ylabel="u", ylim=(-0.35, 1.35))
    _ax.set_title(
        f"After {a_turns.value} revolution(s), N = {_N}, CFL = {a_cfl.value:.2f}"
    )
    _ax.legend(fontsize=8, ncol=2)
    _fig.tight_layout()
    _table = "\n".join(_rows)
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    | scheme | L1 error | change of total variation | minimum | mass change |
    |---|---|---|---|---|
{_table}

    **What to notice** (for a CFL number below 1; at exactly 1 the three
    schemes without a limiter only shift the profile and are exact): upwind
    and Lax–Friedrichs smear everything (Lax–Friedrichs with a small zig-zag,
    but without overshoots), the Gaussian loses height every revolution.
    Lax–Wendroff keeps the Gaussian well from 200 cells on, but surrounds the
    square wave with wiggles that undershoot 0, i.e. new extrema, visible on
    these grids as a growing total variation.

    Up to a CFL number of about 0.7 the limited MUSCL schemes keep the edges
    sharper than upwind, without wiggles; superbee squares off even the
    Gaussian a little (it is the most compressive of the three). This is
    guaranteed only up to ½ (minmod: ⅔); close to 1 they smear more than
    upwind and finally zig-zag. The mass is conserved to rounding in every
    case.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The modified equation: what a scheme really solves

    Expand a scheme in Taylor series and keep the leading error terms: it
    solves not $u_t + a u_x = 0$ but

    $$u_t + a u_x = D\, u_{xx} + E\, u_{xxx}.$$

    | scheme | numerical diffusion $D$ | dispersion $E$ |
    |---|---|---|
    | upwind | $\tfrac12 a\,\delta x (1 - c)$ | $O(\delta x^2)$ |
    | Lax–Friedrichs | $\dfrac{\delta x^2}{2\delta t}(1 - c^2)$ | $O(\delta x^2)$ |
    | Lax–Wendroff | 0 | $\tfrac16 a\,\delta x^2 (c^2 - 1)$ |

    with $a > 0$ and the CFL number $c = a\,\delta t/\delta x$. Next to $D$
    the two $O(\delta x^2)$ terms are small and are dropped below. Dispersion
    makes short waves travel at the wrong speed; for Lax–Wendroff ($E < 0$) they lag
    behind.
    """)
    return


@app.cell(hide_code=True)
def _(cl, np, plt, viz):
    _N, _c = 200, 0.5
    _x, _dx = cl.cell_centers(0, 1, _N)
    _dt = _c * _dx

    def _bump(x):
        return (np.tanh((x - 0.3) / 0.01) - np.tanh((x - 0.6) / 0.01)) / 2

    _u0 = cl.cell_averages(_bump, 0, 1, _N)
    _k = 2 * np.pi * np.fft.rfftfreq(_N, _dx)
    _fig, _axes = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True)
    for _ax, _s, _col, _t in (
        (_axes[0], "upwind", viz.ORANGE, "diffusion D smears"),
        (_axes[1], "Lax-Wendroff", viz.VIOLET, "dispersion E makes wiggles"),
    ):
        _D, _E = cl.modified_equation(_s, 1.0, _dx, _dt)
        _r = cl.fv_solve(_u0, _dx, [1.0], cl.advection(1.0), _s, dt=_dt)
        # the modified equation solved exactly, wave by wave
        _hat = np.fft.rfft(_u0) * np.exp(-_D * _k**2 - 1j * _E * _k**3)
        _ax.plot(_x, _u0, color=viz.GRAY, lw=1.5, label="exact")
        _ax.plot(
            _x,
            np.fft.irfft(_hat, _N),
            color=viz.TEXT,
            lw=1.3,
            ls="--",
            label="modified equation",
            zorder=3,
        )
        _ax.plot(
            _x, _r.U[-1], color=_col, lw=3.5, alpha=0.75, label=_s.replace("-", "–")
        )
        _ax.set(title=_t, xlabel="x", ylim=(-0.35, 1.65))
        _ax.legend(loc="upper left", fontsize=9, ncol=1)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    m_N = mo.ui.slider(
        steps=[25, 50, 100, 200], value=50, label="cells N", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    Diffusion damps a wave $\sin(kx)$ by $e^{-Dk^2t}$. Below: the
    measured damping of $\sin 2\pi x$ after one revolution (columns "upwind",
    "Lax–Friedrichs") against the prediction $e^{-Dk^2}$ (columns
    "predicted").
    """),
            m_N,
        ]
    )
    return (m_N,)


@app.cell(hide_code=True)
def _(cl, m_N, mo, np):
    _N = m_N.value
    _x, _dx = cl.cell_centers(0, 1, _N)
    _u0 = cl.cell_averages(lambda x: np.sin(2 * np.pi * x), 0, 1, _N)
    _rows = []
    for _c in (0.25, 0.5, 0.75, 1.0):
        _dt = _c * _dx
        _row = [f"{_c:.2f}"]
        for _s in ("upwind", "Lax-Friedrichs"):
            _r = cl.fv_solve(_u0, _dx, [1.0], cl.advection(1.0), _s, dt=_dt)
            _D, _ = cl.modified_equation(_s, 1.0, _dx, _dt)
            _row += [
                f"{np.max(np.abs(_r.U[-1])) / np.max(np.abs(_u0)):.4f}",
                f"{np.exp(-_D * (2 * np.pi) ** 2):.4f}",
            ]
        _rows.append("    | " + " | ".join(_row) + " |")
    _table = "\n".join(_rows)
    mo.md(rf"""
    | $c$ | upwind | predicted | Lax–Friedrichs | predicted |
    |---|---|---|---|---|
{_table}

    **What to notice:** the leading term of the modified equation predicts
    the damping to a few digits. Both schemes are exact at $c = 1$ (the
    diffusion vanishes) and get *worse* for smaller time steps: the
    numerical diffusion of Lax–Friedrichs grows like $1/\delta t$. A smaller
    step is not always more accurate, a surprise after chapter 5.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    c_cfl = mo.ui.slider(
        0.5, 1.3, step=0.05, value=1.05, label="CFL number", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 3. The CFL condition

    In one time step information may travel at most one cell (Courant,
    Friedrichs, Lewy 1928): the numerical domain of dependence must contain
    the physical one, $|a|\,\delta t \le \delta x$. Beyond it, upwind
    multiplies the shortest wave (the zig-zag $(-1)^i$) by $|1 - 2c| > 1$
    each step. Below: a smooth bump with an invisible zig-zag of amplitude
    $10^{-6}$ on top, 100 cells, 200 steps of upwind with a fixed step
    $\delta t = c\,\delta x$.
    """),
            c_cfl,
        ]
    )
    return (c_cfl,)


@app.cell(hide_code=True)
def _(c_cfl, cl, mo, np, plt, viz):
    _x, _dx = cl.cell_centers(0, 1, 100)
    _u0 = np.exp(-100 * (_x - 0.5) ** 2) + 1e-6 * (-1.0) ** np.arange(100)
    _c = c_cfl.value
    _times = [50 * _c * _dx * k for k in range(1, 5)]
    _r = cl.fv_solve(_u0, _dx, _times, cl.advection(1.0), "upwind", dt=_c * _dx)
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    for _k, _u in enumerate(_r.U):
        _ax1.plot(
            _x,
            np.clip(_u, -2, 3),
            color=viz.COLORS[f"series_{_k + 1}"],
            label=f"{50 * (_k + 1)} steps",
        )
    _ax1.set(xlabel="x", ylabel="u", ylim=(-2, 3), title=f"Upwind at CFL {_c:.2f}")
    _ax1.legend(fontsize=8)
    _ax2.semilogy(
        [50 * (k + 1) for k in range(4)],
        [np.max(np.abs(u)) for u in _r.U],
        "o-",
        color=viz.COLORS["naive"],
    )
    _ax2.set(xlabel="steps", ylabel="max |u|", title="Growth")
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Factor per step for the zig-zag: $|1 - 2c| = {abs(1 - 2 * _c):.2f}$;
    max |u| after 200 steps: {np.max(np.abs(_r.U[-1])):.3g}.

    **What to notice:** just above $c = 1$ the solution looks fine for a
    while, then the invisible zig-zag explodes: it grows exponentially,
    exactly like explicit Euler on a stiff ODE (chapter 5). Rounding errors
    alone would do the same, only later. For a nonlinear law the speed is $f'(u)$,
    which changes with the solution, so in every step `fv_solve` recomputes

    $$\delta t = \frac{{c\,\delta x}}{{\max|f'(u)|}} .$$
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(SCHEMES, cl, mo, np, plt, profile, viz):
    _sq = lambda x: np.where((x > 0.25) & (x < 0.5), 1.0, 0.0)  # noqa: E731
    _sm = lambda x: np.sin(2 * np.pi * x)  # noqa: E731
    _Ns = [50, 100, 200, 400]
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.8))
    _slopes = {}
    for _ax, (_title, _f) in zip(
        _axes,
        (("smooth: sin 2πx", _sm), ("discontinuous: square wave", _sq)),
        strict=True,
    ):
        for _name in ("upwind", "Lax-Wendroff", "MUSCL van Leer"):
            _nf, _lim = SCHEMES[_name]
            _errs, _hs = [], []
            for _N in _Ns:
                _x, _dx = cl.cell_centers(0, 1, _N)
                _u0 = cl.cell_averages(_f, 0, 1, _N)
                _r = cl.fv_solve(
                    _u0, _dx, [1.0], cl.advection(1.0), _nf, limiter=_lim, cfl=0.5, x=_x
                )
                _errs.append(cl.l1_error(_r.U[-1], _u0, _dx))
                _hs.append(_dx)
            _p = np.polyfit(np.log(_hs), np.log(_errs), 1)[0]
            _slopes[(_title, _name)] = _p
            _ax.loglog(
                _hs,
                _errs,
                "o-",
                color={
                    "upwind": viz.ORANGE,
                    "Lax-Wendroff": viz.VIOLET,
                    "MUSCL van Leer": viz.TEXT,
                }[_name],
                label=f"{_name} (slope {_p:.2f})",
            )
        _ax.set(xlabel="δx", ylabel="L1 error after one revolution", title=_title)
        _ax.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ## 4. Orders of accuracy, and what a jump does to them

    The order of a scheme is a promise for smooth solutions. The three
    schemes below smear a jump over a number of cells that grows with time
    (only a very compressive limiter such as superbee keeps the front a few
    cells wide). The L1 error then falls more slowly: asymptotically like
    $\delta x^{1/2}$ for upwind and $\delta x^{5/8}$ for Lax–Wendroff, whose
    front is narrower but trails slowly decaying wiggles (the measured slopes
    at these resolutions are lower).
    """),
            _fig,
            mo.md(r"""
    **What to notice:** on smooth data the orders are 1, 2 and (nearly) 2.
    On the square wave all of them collapse; the limited scheme keeps the
    smallest error at every resolution, even where its order is no better
    than Lax–Wendroff's.

    **Godunov's theorem** (1959) says why a limiter is needed at all: even on
    smooth data, a *linear* scheme that creates no new extrema is at most
    first order. Limiters escape by being nonlinear: second order where the
    solution is smooth, first order (and wiggle-free) at jumps and extrema.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    b_case = mo.ui.dropdown(
        options={
            "shock: u_L = 1, u_R = 0": (1.0, 0.0),
            "rarefaction: u_L = 0, u_R = 1": (0.0, 1.0),
            "transonic rarefaction: u_L = −0.5, u_R = 1": (-0.5, 1.0),
            "symmetric transonic: u_L = −1, u_R = 1": (-1.0, 1.0),
            "shock moving left: u_L = 0.5, u_R = −1": (0.5, -1.0),
        },
        value="shock: u_L = 1, u_R = 0",
        label="Riemann problem",
    )
    b_time = mo.ui.slider(
        0.05, 0.5, step=0.05, value=0.4, label="time t", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 5. Burgers' equation: shocks and rarefactions

    With $f(u) = u^2/2$ the speed of a value is the value itself: large
    values overtake small ones. Where faster characteristics run into slower
    ones, a **shock** forms, moving with the Rankine–Hugoniot speed

    $$s = \frac{[f]}{[u]} = \frac{u_L + u_R}{2} .$$

    Where they spread apart, a **rarefaction fan** $u = x/t$ opens. Godunov's
    flux uses the exact solution of this Riemann problem at every face.
    """),
            mo.hstack([b_case, b_time], justify="start", gap=2),
        ]
    )
    return b_case, b_time


@app.cell(hide_code=True)
def _(b_case, b_time, cl, mo, np, plt, viz):
    _uL, _uR = b_case.value
    _t = b_time.value
    _x, _dx = cl.cell_centers(-1, 1, 200)
    _u0 = np.where(_x < 0, _uL, _uR)
    _exact = cl.burgers_riemann(_uL, _uR, _x, _t)
    # the scheme computes cell averages, so the error is taken against averages
    _xf, _ = cl.cell_centers(-1, 1, 200 * 20)
    _avg = cl.burgers_riemann(_uL, _uR, _xf, _t).reshape(200, 20).mean(axis=1)
    _fig, _ax = plt.subplots(figsize=(8.5, 3.8))
    _ax.plot(_x, _exact, color=viz.COLORS["reference"], lw=2.5, label="exact")
    _errs = {}
    for _name, _nf, _lim, _c in (
        ("Godunov", "Godunov", None, viz.BLUE),
        ("upwind (average speed)", "upwind", None, viz.ORANGE),
        ("Rusanov", "Rusanov", None, viz.AQUA),
        ("Lax-Wendroff", "Lax-Wendroff", None, viz.VIOLET),
        ("MUSCL minmod", "Godunov", "minmod", viz.TEXT),
    ):
        _r = cl.fv_solve(
            _u0, _dx, [_t], cl.burgers(), _nf, limiter=_lim, boundary="outflow", x=_x
        )
        _ax.plot(_x, _r.U[-1], color=_c, lw=1.2, label=_name)
        _errs[_name] = cl.l1_error(_r.U[-1], _avg, _dx)
    _ax.set(
        xlabel="x", ylabel="u", xlim=(-1, 1), title=f"Burgers, t = {_t:.2f}, 200 cells"
    )
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    L1 errors: {", ".join(f"{k} {v:.4f}" for k, v in _errs.items())}.

    **What to notice:** every conservative scheme puts the shock at the right
    place, because conservation fixes its speed; Lax–Wendroff overshoots
    behind it.

    Choose a transonic rarefaction (a fan through $u = 0$, where the wave
    speed changes sign): the upwind flux that looks at the *average* speed at
    each face keeps a jump at $x = 0$, fully for $u_L = -1, u_R = 1$, where
    nothing moves at all. That stationary "expansion shock" is a weak solution
    too, conserving everything, but an unphysical one: characteristics would
    have to come *out of* it.

    The entropy condition (characteristics run into a shock) rules it out, and
    Godunov's flux, which solves the Riemann problem at every face exactly,
    opens the fan. The first-order fluxes leave a small dog-leg at the sonic
    point; the second-order schemes resolve the fan best.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    tr_case = mo.ui.dropdown(
        options=["red light: free road meets a queue", "green light: a queue starts"],
        value="red light: free road meets a queue",
        label="scenario",
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 6. Traffic flow

    The Lighthill–Whitham–Richards model treats cars as a fluid with
    density $\rho \in [0, 1]$ and speed $v = 1 - \rho$ (slower in dense
    traffic), so the flux is $f(\rho) = \rho(1 - \rho)$. Waves of density
    travel with $f'(\rho) = 1 - 2\rho$, which is **negative** in dense
    traffic: information travels backwards, against the cars. The flux is
    concave, so the roles of shocks and fans are swapped compared with
    Burgers.
    """),
            tr_case,
        ]
    )
    return (tr_case,)


@app.cell(hide_code=True)
def _(cl, mo, np, plt, tr_case, viz):
    _x, _dx = cl.cell_centers(0, 2, 300)
    if tr_case.value.startswith("red"):
        _rho0 = np.where(_x < 1.0, 0.2, 1.0)
    else:
        _rho0 = np.where(_x < 1.0, 1.0, 0.0)
    _fl = cl.lwr_traffic()
    _times = np.linspace(0, 1.0, 41)
    _r = cl.fv_solve(_rho0, _dx, _times, _fl, "Godunov", boundary="outflow", x=_x)
    _fig, (_ax1, _ax2) = plt.subplots(
        1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.2, 1]}
    )
    _im = _ax1.imshow(
        _r.U, origin="lower", aspect="auto", extent=(0, 2, 0, 1),
        cmap="magma_r", vmin=0, vmax=1,
    )  # fmt: skip
    _fig.colorbar(_im, ax=_ax1, label="density ρ")
    _ax1.grid(False)
    _ax1.set(
        xlabel="position x (cars drive to the right)",
        ylabel="time t",
        title="Space-time diagram",
    )
    for _k, _c in zip(
        (0, 20, 40),
        (viz.COLORS["faint"], viz.COLORS["reference"], viz.COLORS["truth"]),
        strict=True,
    ):
        _ax2.plot(_x, _r.U[_k], color=_c, label=f"t = {_times[_k]:.1f}")
    _ax2.set(xlabel="x", ylabel="ρ", ylim=(-0.05, 1.05), title="Density profiles")
    _ax2.legend(fontsize=8)
    _fig.tight_layout()
    if tr_case.value.startswith("red"):
        _s = (_fl.f(1.0) - _fl.f(0.2)) / (1.0 - 0.2)
        _text = (
            f"The back of the queue is a shock moving with speed "
            f"$[f]/[\\rho] = {_s:.2f}$: it travels *backwards* while every car moves "
            "forwards until it reaches it and stops."
        )
    else:
        _text = (
            "The queue dissolves in a rarefaction fan: the front cars accelerate "
            "at once, while the start wave travels backwards with speed "
            "$f'(1) = -1$, so a car at distance $d$ behind the light waits about $d$ "
            "time units before it moves. Everybody who has sat at a light knows it."
        )
    mo.vstack([_fig, mo.md(_text)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Systems: a dam break

    A dam holds 2 m of water against a shallow (or dry) channel and breaks
    at $t = 0$. How fast does the flood travel, and how high is the bore it
    pushes ahead? Water now carries **two** conserved quantities, the depth
    $h$ (mass) and the discharge $hu$ (momentum), and the **shallow water
    equations** are a system,

    $$\begin{pmatrix} h \\ hu \end{pmatrix}_t +
    \begin{pmatrix} hu \\ hu^2 + \tfrac12 g h^2 \end{pmatrix}_x = 0.$$

    The finite volume update does not change, only $u_i$ becomes a vector.
    What changes is how information travels: along two families of waves
    with the eigenvalues of the flux Jacobian, $u - \sqrt{gh}$ and
    $u + \sqrt{gh}$. The **HLL flux** (Harten, Lax, van Leer) uses only the
    slowest and the fastest of them, $S_L$ and $S_R$, and replaces
    everything in between by one averaged state:

    $$F^{\mathrm{HLL}} = \frac{S_R f(U_L) - S_L f(U_R) +
    S_L S_R (U_R - U_L)}{S_R - S_L} \quad (S_L < 0 < S_R),$$

    and the upwind flux $f(U_L)$ or $f(U_R)$ when all waves go one way.
    If $S_L$ and $S_R$ bound the true waves, that middle state is the average
    of the exact solution between them, so its depth is not negative, even
    when water runs onto a dry bed. The exact solution (the reference curve)
    comes from Newton's method (chapter 6) on one scalar equation for the
    middle depth $h^*$.
    """)
    return


@app.cell
def _(mo, sy):
    sw_times = [round(0.02 * _k, 2) for _k in range(26)]
    sw_case = mo.ui.dropdown(
        options={"wet bed, 0.5 m": 0.5, "dry bed": 0.0},
        value="wet bed, 0.5 m",
        label="downstream",
    )
    sw_flux = mo.ui.dropdown(
        options=list(sy.SYSTEM_FLUXES), value="HLL", label="numerical flux"
    )
    sw_muscl = mo.ui.switch(value=False, label="MUSCL + minmod")
    sw_time = mo.ui.slider(
        steps=sw_times, value=0.3, label="time t (s)", show_value=True
    )
    return sw_case, sw_flux, sw_muscl, sw_time, sw_times


@app.cell(hide_code=True)
def _(cl, np, sw_case, sw_times, sy, viz):
    # every flux, with and without MUSCL, is solved once for the whole time
    # grid; the time slider, the flux dropdown and the switch only pick a frame
    SW_HL, SW_G = 2.0, 9.81
    sw_N = 200 if viz.fast_mode() else 400
    sw_x, sw_dx = cl.cell_centers(-5, 5, sw_N)
    _hr = sw_case.value
    _U0 = np.stack([np.where(sw_x < 0, SW_HL, _hr), np.zeros_like(sw_x)])
    _flux = sy.shallow_water(SW_G)
    sw_runs = {
        (_name, _muscl): sy.fv_solve_system(
            _U0,
            sw_dx,
            sw_times,
            _flux,
            _name,
            limiter="minmod" if _muscl else None,
            x=sw_x,
        )
        for _name in sy.SYSTEM_FLUXES
        for _muscl in (False, True)
    }
    sw_exact = [sy.dam_break_exact(SW_HL, _hr, sw_x, _t) for _t in sw_times]
    # averages of the exact depth over the cells, for the errors
    _xf, _ = cl.cell_centers(-5, 5, 20 * sw_N)
    sw_exact_avg = [
        sy.dam_break_exact(SW_HL, _hr, _xf, _t)[0].reshape(sw_N, 20).mean(axis=1)
        for _t in sw_times
    ]
    return SW_G, SW_HL, sw_N, sw_dx, sw_exact, sw_exact_avg, sw_runs, sw_x


@app.cell(hide_code=True)
def _(
    SW_G,
    SW_HL,
    cl,
    mo,
    np,
    plt,
    sw_N,
    sw_case,
    sw_dx,
    sw_exact,
    sw_exact_avg,
    sw_flux,
    sw_muscl,
    sw_runs,
    sw_time,
    sw_times,
    sw_x,
    viz,
):
    def _velocity(U):
        """u = hu / h, set to 0 in (nearly) dry cells, where it is noise."""
        wet = U[0] > 1e-3
        return np.where(wet, U[1] / np.where(wet, U[0], 1.0), 0.0)

    _k = sw_times.index(sw_time.value)
    _t = sw_times[_k]
    _hr = sw_case.value
    _name = sw_flux.value
    _ex = sw_exact[_k]
    _all_errs, _all_mins = {}, {}
    for _key, _r in sw_runs.items():
        _Uk = _r.U[_k]
        _fine = bool(np.all(np.isfinite(_Uk)))
        _all_errs[_key] = (
            cl.l1_error(_Uk[0], sw_exact_avg[_k], sw_dx) if _fine else np.nan
        )
        _all_mins[_key] = float(_Uk[0].min()) if _fine else np.nan
    _on = sw_muscl.value
    _errs = {_n: _e for (_n, _m), _e in _all_errs.items() if _m == _on}
    _mins = {_n: _e for (_n, _m), _e in _all_mins.items() if _m == _on}
    _runs = {_n: _r for (_n, _m), _r in sw_runs.items() if _m == _on}
    _U = _runs[_name].U[_k]
    _ok = bool(np.all(np.isfinite(_U)))
    _U0 = _runs[_name].U[0]

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _ax1.plot(sw_x, _U0[0], color=viz.COLORS["faint"], lw=1.5, label="t = 0")
    _ax1.plot(sw_x, _ex[0], color=viz.COLORS["reference"], lw=2.5, label="exact")
    _ax2.plot(sw_x, _velocity(_ex), color=viz.COLORS["reference"], lw=2.5)
    if _ok:
        _ax1.plot(sw_x, _U[0], color=viz.COLORS["simulation"], lw=1.4, label=_name)
        _ax2.plot(sw_x, _velocity(_U), color=viz.COLORS["simulation"], lw=1.4)
    _ax1.set(
        xlabel="x (m)",
        ylabel="depth h (m)",
        ylim=(-0.1, 2.3),
        title=f"Depth at t = {_t:.2f} s, {sw_N} cells",
    )
    _ax1.legend(fontsize=8, loc="upper right")
    _ax2.set(
        xlabel="x (m)", ylabel="velocity u (m/s)", ylim=(-0.5, 9.5), title="Velocity"
    )
    _fig.tight_layout()

    _mode = "with MUSCL + minmod" if sw_muscl.value else "first order"
    _list = ", ".join(
        f"{_n} {_e:.4f}" if np.isfinite(_e) else f"{_n} blew up"
        for _n, _e in _errs.items()
    )
    _c_up, _c_down = np.sqrt(SW_G * SW_HL), np.sqrt(SW_G * _hr)
    if _hr > 0:
        # the exact middle plateau: the highest water right of the dam
        _right = sw_exact[-1][:, sw_x > 0]
        _j = int(np.argmax(_right[0]))
        _hs, _us = _right[0, _j], _right[1, _j] / _right[0, _j]
        _s = _hs * _us / (_hs - _hr)  # Rankine-Hugoniot for the mass equation
        # look for overshoots behind the bore only: from halfway between the
        # rarefaction tail and the bore onwards the exact depth is h* or h_R
        _tail = (_us - np.sqrt(SW_G * _hs)) * sw_times[-1]
        _back = sw_x > 0.5 * (_tail + _s * sw_times[-1])
        _ov = {
            _n: float(np.max(_r.U[-1][0][_back]) - _hs)
            for _n, _r in _runs.items()
            if np.all(np.isfinite(_r.U[-1]))
        }
        _worst = max(_ov, key=_ov.get)
        _physics = (
            "The exact solution pushes a bore downstream: the water behind it is "
            f"{_hs:.3f} m deep, a step of {_hs - _hr:.3f} m, moving "
            f"at {_s:.2f} m/s, faster than the gravity waves of the still water "
            f"ahead of it ($\\sqrt{{g h_R}}$ = {_c_down:.2f} m/s): a shock "
            "overtakes the water in front, which gets no warning. Upstream a "
            f"rarefaction runs back into the reservoir at {_c_up:.2f} m/s."
            f"\n\nAt t = {sw_times[-1]:.2f} s the largest overshoot above the "
            f"plateau is {_worst}'s, {_ov[_worst]:+.3f} m"
            + (
                ", and it also has the smallest L¹ error: a small L¹ error "
                "does not rule out wiggles."
                if _ov[_worst] > 0.01
                and _worst
                == min(_errs, key=lambda n: np.nan_to_num(_errs[n], nan=np.inf))
                else "."
            )
        )
    else:
        _ok_names = [_n for _n, _m in _mins.items() if np.isfinite(_m)]
        _neg = [_n for _n in _ok_names if _mins[_n] < 0]
        _physics = (
            f"On a dry bed there is no bore: the front is the tip of a "
            f"rarefaction and runs at $2\\sqrt{{g h_L}}$ = {2 * _c_up:.2f} m/s, "
            f"twice the speed of the wave going back ({_c_up:.2f} m/s)."
            "\n\nThe front is "
            f"{'where schemes fail' if _neg else 'the hard part'}: "
            "the smallest depth here is "
            + ", ".join(f"{_n} {_mins[_n]:.1e}" for _n in _ok_names)
            + "; "
            + (
                "negative for " + ", ".join(_neg) + "."
                if _neg
                else "no scheme goes negative at this time."
            )
            + " HLL keeps $h \\ge 0$ if the time step respects the CFL condition "
            "for its own wave speeds, up to twice the cell speeds at a dry front "
            "(with MUSCL: half that step)."
            + (
                " "
                + ", ".join(_n for _n in _errs if _n not in _ok_names)
                + " produced NaN: its flux has no positivity guarantee at the "
                "dry front."
                if len(_ok_names) < len(_errs)
                else ""
            )
        )
    _mass = (_U[0].sum() - _U0[0].sum()) * sw_dx if _ok else np.nan
    _total = _U0[0].sum() * sw_dx
    if not _ok:
        _mass_text = ""
    elif abs(_mass) <= 1e-12 * _total:
        _mass_text = (
            f"The mass change of {_name} is {_mass:+.1e} m², rounding: no wave "
            "has reached the outflow boundaries yet."
        )
    else:
        _mass_text = (
            f"The mass change of {_name} is {_mass:+.1e} m². The scheme itself "
            "conserves mass; this water left the domain: a film up to "
            f"{_U[0][sw_x > 2 * _c_up * _t].max():.0e} m deep runs ahead of the "
            f"exact front (x = {2 * _c_up * _t:.2f} m) to the outflow boundary."
        )
    _gain = {
        _n: _all_errs[(_n, False)] / _all_errs[(_n, True)]
        for _n in _errs
        if _all_errs[(_n, True)] > 0
        and np.isfinite(_all_errs[(_n, False)] / _all_errs[(_n, True)])
    }
    _better = [_n for _n, _f in _gain.items() if _f > 1.05]
    _worse = [_n for _n, _f in _gain.items() if _f < 0.95]
    _muscl = (
        "At t = 0 nothing has moved yet: move the time slider."
        if not _gain
        else "Switching MUSCL on divides the error at this time by "
        + ", ".join(f"{_f:.2f} for {_n}" for _n, _f in _gain.items())
        + ". "
        + ("It pays for " + ", ".join(_better) if _better else "It hardly pays here")
        + (
            "; "
            + ", ".join(_worse)
            + (" get" if len(_worse) > 1 else " gets")
            + " worse at this time."
            if _worse
            else "."
        )
    )
    viz.experiment(
        [sw_case, sw_flux, sw_muscl, sw_time],
        _fig,
        mo.md(rf"""
    L¹ errors in $h$ at t = {_t:.2f} s, {_mode}: {_list}.

    {_physics}

    {_muscl}

    {_mass_text}
    """),
        readout=(
            "L1 error in h",
            f"{_errs[_name]:.4f}" if np.isfinite(_errs[_name]) else "blew up",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Gas in a pipe: Sod's shock tube

    A membrane separates gas at high pressure and density (left) from gas at
    low pressure (right). The **Euler equations** conserve density $\rho$,
    momentum $\rho u$ and energy $E$, with the pressure of an ideal gas

    $$p = (\gamma - 1)\Bigl(E - \frac12\, \rho u^2\Bigr), \qquad \gamma = 1.4 .$$

    Now there are **three** wave families, $u - c$, $u$ and $u + c$ with the
    sound speed $c = \sqrt{\gamma p / \rho}$. When the membrane bursts, a
    rarefaction runs left, a shock runs right, and between them the middle
    wave carries a **contact discontinuity**: the density jumps there, the
    velocity and pressure do not. The same `fv_solve_system` with the same
    fluxes solves it; only the physical flux is new.
    """)
    return


@app.cell
def _(mo, sy):
    sod_flux = mo.ui.dropdown(
        options=list(sy.SYSTEM_FLUXES), value="HLL", label="numerical flux"
    )
    sod_muscl = mo.ui.switch(value=False, label="MUSCL + minmod")
    sod_N = mo.ui.slider(
        steps=[100, 200, 400, 800], value=200, label="cells N", show_value=True
    )
    return sod_N, sod_flux, sod_muscl


@app.cell(hide_code=True)
def _(cl, mo, np, plt, sod_N, sod_flux, sod_muscl, sy, viz):
    SOD_T, SOD_GAMMA = 0.2, 1.4
    _N = sod_N.value
    _x, _dx = cl.cell_centers(0, 1, _N)
    _gas = sy.euler_gas(SOD_GAMMA)
    _lim = "minmod" if sod_muscl.value else None
    _ex = sy.euler_riemann_exact(sy.SOD_LEFT, sy.SOD_RIGHT, _x, SOD_T, x0=0.5)
    _xf = np.linspace(0, 1, 2001)
    _exf = sy.euler_primitive(
        sy.euler_riemann_exact(sy.SOD_LEFT, sy.SOD_RIGHT, _xf, SOD_T, x0=0.5),
        SOD_GAMMA,
    )
    # averages of the exact density over the cells, for the errors
    _xs20, _ = cl.cell_centers(0, 1, 20 * _N)
    _avg = sy.euler_riemann_exact(sy.SOD_LEFT, sy.SOD_RIGHT, _xs20, SOD_T, x0=0.5)[0]
    _avg = _avg.reshape(_N, 20).mean(axis=1)
    _errs = {}
    for _n in sy.SYSTEM_FLUXES:
        _r = sy.fv_solve_system(
            sy.sod_initial(_x), _dx, [SOD_T], _gas, _n, limiter=_lim, x=_x
        )
        _errs[_n] = cl.l1_error(_r.U[-1][0], _avg, _dx)
        if _n == sod_flux.value:
            _U = _r.U[-1]
    _num = sy.euler_primitive(_U, SOD_GAMMA)

    _fig, _axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for _ax, _e, _v, _lab in zip(
        _axes, _exf, _num, ("density ρ", "velocity u", "pressure p"), strict=True
    ):
        _ax.plot(_xf, _e, color=viz.COLORS["reference"], lw=2.5, label="exact")
        _ax.plot(
            _x, _v, "o", ms=2.5, color=viz.COLORS["simulation"], label=sod_flux.value
        )
        _ax.set(xlabel="x", title=_lab)
    _axes[0].legend(fontsize=8)
    _fig.tight_layout()

    # star state of the exact solution and the positions of contact and shock
    _rho_e, _u_e, _p_e = sy.euler_primitive(_ex, SOD_GAMMA)
    _us = float(_exf[1].max())
    _ps = float(np.median(_exf[2][_exf[1] > 0.999 * _us]))
    _xc = 0.5 + _us * SOD_T
    _xs = float(_xf[_exf[0] > sy.SOD_RIGHT[0] + 1e-9].max())

    def _smear(x0):
        """Cells within 0.06 of x0 that miss the exact density by > 10 % of the jump,
        and whether they reach the edge of this window."""
        near = np.abs(_x - x0) < 0.06
        lo, hi = _rho_e[near].min(), _rho_e[near].max()
        bad = np.abs(_num[0][near] - _rho_e[near]) > 0.1 * (hi - lo)
        return int(bad.sum()), bool(bad[0] or bad[-1])

    (_nc, _cut), (_ns, _) = _smear(_xc), _smear(_xs)
    _cmp = " (the contact is the wider one)" if _nc > _ns else ""
    _u_over = float(_num[1].max() - _us)
    _x_over = float(_x[int(_num[1].argmax())])
    _mode = "with MUSCL + minmod" if sod_muscl.value else "first order"
    _list = ", ".join(f"{_n} {_e:.4f}" for _n, _e in _errs.items())
    viz.experiment(
        [sod_flux, sod_muscl, sod_N],
        _fig,
        mo.md(rf"""
    The exact middle state has $u^* = {_us:.4f}$ and $p^* = {_ps:.4f}$ on both
    sides of the contact at $x = {_xc:.3f}$; the shock is at $x = {_xs:.3f}$.
    L¹ errors in $\rho$ at $t = {SOD_T}$, {_mode}, {_N} cells: {_list}.

    With {sod_flux.value} the contact is smeared over
    {"at least " if _cut else ""}{_nc} cells, the shock over {_ns}{_cmp}. A shock
    is self-sharpening: the characteristics on both sides run into it and push
    smeared values back. The contact moves with the flow, characteristics run
    parallel to it, and nothing undoes the numerical diffusion, so it keeps
    spreading like the square wave of section 1.

    HLL's single middle state cannot represent a contact at all; solvers that
    restore it (HLLC, Roe) add the middle wave back. The largest velocity is
    {_u_over:+.3f} above $u^*$, at $x = {_x_over:.3f}$: a clearly positive value
    is an overshoot, which the exact solution does not have.
    """),
        readout=("L1 error in ρ", f"{_errs[sod_flux.value]:.4f}"),
    )
    return


@app.cell(hide_code=True)
def _(cl, mo, np, plt, sy, viz):
    _Ns = [100, 200, 400, 800]
    _sw, _gas = sy.shallow_water(9.81), sy.euler_gas(1.4)

    # errors against the averages of the exact solution over the cells
    def _dam(N, lim):
        x, dx = cl.cell_centers(-5, 5, N)
        U0 = np.stack([np.where(x < 0, 2.0, 0.5), np.zeros_like(x)])
        r = sy.fv_solve_system(U0, dx, [0.3], _sw, "HLL", limiter=lim, x=x)
        xf, _ = cl.cell_centers(-5, 5, 40 * N)
        ex = sy.dam_break_exact(2.0, 0.5, xf, 0.3)[0].reshape(N, 40).mean(axis=1)
        return dx, cl.l1_error(r.U[-1][0], ex, dx)

    def _sod(N, lim):
        x, dx = cl.cell_centers(0, 1, N)
        r = sy.fv_solve_system(sy.sod_initial(x), dx, [0.2], _gas, "HLL", limiter=lim)
        xf, _ = cl.cell_centers(0, 1, 40 * N)
        ex = sy.euler_riemann_exact(sy.SOD_LEFT, sy.SOD_RIGHT, xf, 0.2, x0=0.5)[0]
        return dx, cl.l1_error(r.U[-1][0], ex.reshape(N, 40).mean(axis=1), dx)

    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.8))
    _slopes, _lower = {}, []
    for _ax, (_title, _case) in zip(
        _axes, (("dam break: depth h", _dam), ("Sod: density ρ", _sod)), strict=True
    ):
        for _lab, _lim, _role in (
            ("HLL", None, "series_1"),
            ("HLL + MUSCL minmod", "minmod", "series_2"),
        ):
            _hs, _es = zip(*(_case(_N, _lim) for _N in _Ns), strict=True)
            _p = float(np.polyfit(np.log(_hs), np.log(_es), 1)[0])
            _slopes[(_title, _lab)] = _p
            _lower.append(np.array(_es))
            _ax.loglog(
                _hs,
                _es,
                "o-",
                color=viz.COLORS[_role],
                label=f"{_lab} (slope {_p:.2f})",
            )
        _ax.set(xlabel="δx", ylabel="L1 error", title=_title)
        _ax.legend(fontsize=8)
    _fig.tight_layout()
    _where = (
        "lowers the error at every resolution"
        if np.all(_lower[1] < _lower[0]) and np.all(_lower[3] < _lower[2])
        else "lowers the error on the finer grids"
    )
    _d1, _d2 = (
        _slopes[("dam break: depth h", _l)] for _l in ("HLL", "HLL + MUSCL minmod")
    )
    _s1, _s2 = (_slopes[("Sod: density ρ", _l)] for _l in ("HLL", "HLL + MUSCL minmod"))
    _contact = (
        "Sod is slower still because of its contact, which smears like the "
        "jump of linear advection in section 4, with an error of order "
        "$\\delta x^{1/2}$ for a first-order scheme and about "
        "$\\delta x^{2/3}$ for MUSCL with minmod, asymptotically. "
        + (
            "The measured Sod slopes are higher than that, because at these "
            "resolutions the rarefaction, whose error falls faster, still "
            "contributes a large part of the error."
            if 0.5 <= _s1 <= 1 and 2 / 3 <= _s2 <= 1
            else "At these resolutions the rarefaction still contributes a large "
            "part of the error."
        )
        if _s1 < _d1 and _s2 < _d2
        else "Sod also has a contact, which smears like the jump of linear "
        "advection in section 4, with an error of order "
        "$\\delta x^{1/2}$ (first order) or about $\\delta x^{2/3}$ (MUSCL with "
        "minmod) asymptotically; at these resolutions the other waves still "
        "dominate its error."
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 8.1 What order do shocks allow?

    The L¹ error against the exact solutions as the grid is refined, for
    HLL alone and with MUSCL reconstruction and Heun's method.
    """),
            _fig,
            mo.md(rf"""
    The measured slopes: dam break {_d1:.2f} (first order) and {_d2:.2f}
    (MUSCL), Sod density {_s1:.2f} and {_s2:.2f}.

    MUSCL {_where}, but it does not double the slope: near a shock
    any scheme is first order at best, so a solution with a shock converges
    in L¹ at most like $\delta x$.

    {_contact} Second order only shows where the solution is smooth.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(cl, inspect, mo, sy):
    _funcs = [
        cl.godunov,
        cl.lax_wendroff,
        cl.muscl_faces,
        cl.fv_solve,
        sy.hll,
        sy.fv_solve_system,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 9. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part2/ch15_finite_volumes/`) and tested in
    `tests/part2/ch15_finite_volumes/`.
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
    ## 10. Three takeaways

    1. **Write the scheme in conservation form.** Then mass is conserved
       to rounding and shocks move at the right speed, automatically.
    2. **Stable is not accurate.** The modified equation shows what a
       scheme adds: diffusion (smearing) or dispersion (wiggles). The CFL
       condition is necessary for stability (for upwind, Lax–Friedrichs and
       Lax–Wendroff it is exactly the stability limit), and below it a
       smaller step can even be worse.
    3. **Linear schemes cannot have it all (Godunov).** Second order and no
       new extrema need nonlinear limiters, which switch to first order
       exactly where the solution has a jump or an extremum.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11. Connections to other chapters

    - **Chapter 5:** for upwind the CFL condition is explicit Euler's
      stability limit for the semi-discrete system; Heun's method is the time
      integrator of MUSCL. **Chapter 2.2:** the dispersion of space
      discretisations and of the leapfrog scheme.
    - **Chapter 3.4:** finite volume codes are the classic domain-decomposition
      application: each rank updates its cells and exchanges a thin
      ghost layer with its neighbours (one cell for the first-order schemes,
      two per flux evaluation for MUSCL).
    - **Chapter 2.6:** incompressible flow uses the same upwind (donor-cell)
      flux and CFL condition for its convective terms. **Chapter 2.4:** the
      LWR model meets its microscopic twin, a traffic cellular automaton.
    """)
    return


@app.cell
def _(mo):
    from numprog import exercises

    _names = exercises.names(15)
    practice_kind = mo.ui.dropdown(options=_names, value=_names[0], label="exercise")
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 12. Practice

    Solve on paper, type your results into the boxes, and they are checked
    as you type. "New numbers" draws a fresh exercise of the same kind.
    "Printable worksheet" downloads six exercises as a PDF, with the solutions
    on separate pages.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # a cell of its own: marimo refuses to read practice_new.value on the click
    # if the button is made in the cell that makes practice_new
    practice_sheet = mo.download(
        data=lambda: exercises.worksheet_pdf([15], count=6, seed=practice_new.value),
        filename="worksheet_2.3.pdf",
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
