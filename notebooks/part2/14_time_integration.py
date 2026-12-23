import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="2.2 - Time Integration II",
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
    from numprog.part1.ch05_odes import ode
    from numprog.part2.ch14_time_integration import time_integration as ti
    from numprog.part2.ch14_time_integration import wave as wv

    return mo, ode, ti, viz, wv


@app.cell
def _(viz):
    import inspect

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    PALETTE = [viz.BLUE, viz.ORANGE, viz.AQUA, viz.VIOLET, viz.GRAY, viz.TEXT]
    return PALETTE, inspect, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 2.2 · Time Integration II: Stiff, Split, Exponential, Parallel

    Chapter 5 ended with stiffness: the heat equation's fastest modes force
    explicit methods to take tiny steps, and implicit Euler is stable for
    any step but only first order. Chapter 2.1 made it worse: refining the
    grid makes the problem stiffer.

    This chapter collects the methods that real codes use instead.

    **In this chapter**

    - multistep and implicit Runge–Kutta methods: high order *and* stable,
      with a theory that predicts both from a few coefficients;
    - splitting, IMEX and exponential integrators, which treat the stiff
      linear part and the nonlinear rest differently;
    - waves: the dispersion error of the grid, and an explicit scheme
      without any damping, up to a sharp stability limit;
    - Parareal, which makes the time direction parallel;
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Linear multistep methods are data

    A $k$-step method uses the last $k$ values:

    $$\sum_{j=0}^k \alpha_j y_{n+j}
      = h \sum_{j=0}^k \beta_j f(t_{n+j}, y_{n+j}),
    \qquad \alpha_k = 1.$$
    """)
    return


@app.cell(hide_code=True)
def _(mo, plt, ti, viz):
    _show = ["AB3", "AM2", "BDF3"]
    _fig, _axes = plt.subplots(1, 3, figsize=(9.5, 2.5))
    for _ax, _name in zip(_axes, _show, strict=True):
        _m = ti.MULTISTEP[_name]
        viz.sketch(_ax, equal=False)
        _ax.set(xlim=(-3.6, 0.75), ylim=(-0.75, 1.8))
        for _j, (_al, _be) in enumerate(zip(_m.alpha, _m.beta, strict=True)):
            _x = _j - _m.steps
            for _y, _on, _c in ((1, _al != 0, viz.BLUE), (0, _be != 0, viz.ORANGE)):
                _ax.plot(
                    _x,
                    _y,
                    "o",
                    ms=13,
                    mec=_c if _on else viz.COLORS["faint"],
                    mfc=_c if _on else "none",
                    mew=1.5,
                )
            _lab = "new" if _x == 0 else f"{_x}".replace("-", "−")
            _ax.text(_x, -0.65, _lab, ha="center", color=viz.TEXT_SECONDARY)
        _ax.axvspan(-0.4, 0.4, color=viz.COLORS["highlight"], zorder=0)
        _ax.text(-3.5, 1, "y", color=viz.BLUE, va="center", weight="bold")
        _ax.text(-3.5, 0, "f", color=viz.ORANGE, va="center", weight="bold")
        _kind = "explicit" if _m.explicit else "implicit"
        _ax.set_title(f"{_name}: {_kind}")
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(r"""
    Filled dots are the values each method uses: solutions $y$ in blue, slopes
    $f$ in orange. A filled orange dot in the "new" column makes the method
    implicit. Adams methods collect old slopes, BDF methods old solutions.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo, np, ti):
    _rows = []
    _left = np.concatenate(
        [
            np.array([-0.5 + 3j, -10.0, -1e3 + 1e3j]),
            -0.05 + 1j * np.linspace(0.2, 3, 15),
        ]
    )
    for _m in ti.MULTISTEP.values():
        _zs, _ = ti.root_condition(_m)
        _astab = bool(np.all(ti.absolutely_stable(_m, _left)))
        _rows.append(
            f"    | {_m.name} | {_m.steps} | "
            f"{'explicit' if _m.explicit else 'implicit'} | "
            f"{_m.order} | {ti.error_constants(_m)} | {'yes' if _zs else 'no'} | "
            f"{'yes' if _astab else 'no'} |"
        )
    _table = "\n".join(_rows)
    mo.md(rf"""
    Everything about it follows from $(\alpha, \beta)$. Inserting the exact
    solution and expanding in Taylor series gives the local error
    $C_{{p+1}} h^{{p+1}} y^{{(p+1)}}$ with

    $$C_q = \sum_j \alpha_j \frac{{j^q}}{{q!}} -
    \sum_j \beta_j \frac{{j^{{q-1}}}}{{(q-1)!}} .$$

    The order is the largest $p$ with $C_0 = \dots = C_p = 0$
    (`order_conditions`, computed in exact fractions).

    The BDF coefficients are not typed in but derived from backward
    differences (`bdf(k)`). The table lists the error constant
    $C_{{p+1}}/\sigma(1)$ with $\sigma(1) = \sum_j \beta_j$, which does not
    depend on how $(\alpha, \beta)$ is scaled.

    | method | steps | type | order | $C_{{p+1}}/\sigma(1)$ | zero-stable | A-stable |
    |---|---|---|---|---|---|---|
{_table}

    **Dahlquist's two barriers.** A zero-stable $k$-step method has order at
    most $k + 1$ for odd $k$ and $k + 2$ for even $k$ (first barrier), and an
    A-stable multistep method has order at most 2 (second barrier), with the
    trapezoid rule as the best one. The table agrees: only BDF1, BDF2 and the
    trapezoid (AM1) are A-stable.
    """)
    return


@app.cell(hide_code=True)
def _(mo, ti):
    s_pick = mo.ui.multiselect(
        options=list(ti.MULTISTEP),
        value=["AB2", "AM2", "BDF2", "BDF4"],
        label="methods",
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 1.1 Stability regions

    For $y' = \lambda y$ the method is a linear recursion whose
    characteristic polynomial is $\rho(\zeta) - z\,\sigma(\zeta)$ with
    $z = \lambda h$. It stays bounded iff all roots have modulus at most 1,
    those of modulus 1 being simple: the shaded region. Its boundary lies on
    the **boundary locus** (lines)

    $$z(\theta) = \frac{\rho(e^{i\theta})}{\sigma(e^{i\theta})} .$$
    """),
            s_pick,
        ]
    )
    return (s_pick,)


@app.cell(hide_code=True)
def _(PALETTE, mo, np, plt, s_pick, ti, viz):
    _names = list(s_pick.value)[:6] or ["BDF2"]
    _ncol = 2 if len(_names) == 4 else min(3, len(_names))
    _nrow = (len(_names) + _ncol - 1) // _ncol
    _fig, _axes = plt.subplots(
        _nrow, _ncol, figsize=(3.6 * _ncol, 3.4 * _nrow), squeeze=False
    )
    _X, _Y = np.meshgrid(np.linspace(-6, 3, 91), np.linspace(-4.5, 4.5, 91))
    _Z = _X + 1j * _Y
    for _ax in _axes.ravel()[len(_names) :]:
        _ax.axis("off")
    for _k, (_ax, _name) in enumerate(zip(_axes.ravel(), _names, strict=False)):
        _m = ti.MULTISTEP[_name]
        _c = PALETTE[_k % len(PALETTE)]
        _S = ti.absolutely_stable(_m, _Z)
        _ax.contourf(
            _X, _Y, _S.astype(float), levels=[0.5, 1.5], colors=[_c], alpha=0.3
        )
        _bl = ti.boundary_locus(_m)
        _ax.plot(_bl.real, _bl.imag, color=_c, lw=1.5)
        _ax.axhline(0, color=viz.COLORS["guide"], lw=0.8)
        _ax.axvline(0, color=viz.COLORS["guide"], lw=0.8)
        _ax.set(xlim=(-6, 3), ylim=(-4.5, 4.5), aspect="equal")
        _ax.set_title(f"{_name} (order {_m.order})", fontsize=10)
    _fig.tight_layout()
    _wedges = []  # half-angle of the wedge that the locus leaves free
    for _k in range(3, 7):
        _bl = ti.boundary_locus(ti.bdf(_k), 3601)
        _wedges.append(np.degrees(np.abs(np.angle(-_bl[_bl.real < -1e-6])).min()))
    _angles = ", ".join(f"{_w:.0f}°" for _w in _wedges[:-1])
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    **What to notice:** the explicit Adams methods have small bounded
    regions that *shrink* with the order. The implicit Adams regions are
    larger, but from AM2 on still bounded (AM1, the trapezoid rule, is
    A-stable).

    BDF regions are the outside of a closed curve. For BDF1 and BDF2 it lies
    in the right half plane, so the whole left half plane is stable
    (A-stable). For BDF3 to BDF6 it reaches further and further into the left
    half plane: only a wedge around the negative real axis is stable for
    every $|z|$, with half-angle {_angles} and {_wedges[-1]:.0f}°.

    Every wedge contains the negative real axis, where the eigenvalues of
    diffusion problems live. That is why stiff solvers (MATLAB's `ode15s`,
    SUNDIALS' CVODE) are built on BDF.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    z_k = mo.ui.slider(1, 7, step=1, value=6, label="BDF order k", show_value=True)
    mo.vstack(
        [
            mo.md(r"""
    ### 1.2 Zero-stability: the root condition

    Consistency ($C_0 = C_1 = 0$) is not enough. Even for $y' = 0$ the
    recursion $\sum \alpha_j y_{n+j} = 0$ must not amplify rounding errors,
    so all roots of $\rho(\zeta) = \sum \alpha_j \zeta^j$ must lie in the
    closed unit disc, those on the circle simple (root condition).
    **Dahlquist's equivalence theorem:** consistency + zero-stability
    $\Leftrightarrow$ convergence.
    """),
            z_k,
        ]
    )
    return (z_k,)


@app.cell(hide_code=True)
def _(mo, np, plt, ti, viz, z_k):
    _m = ti.bdf(z_k.value)
    _ok, _roots = ti.root_condition(_m)
    _fig, _ax = plt.subplots(figsize=(4.4, 4.2))
    _th = np.linspace(0, 2 * np.pi, 200)
    _ax.plot(np.cos(_th), np.sin(_th), color=viz.COLORS["guide"], lw=1)
    _ax.plot(
        _roots.real,
        _roots.imag,
        "o",
        color=viz.COLORS["stable"] if _ok else viz.COLORS["naive"],
        markersize=8,
    )
    _ax.set(
        aspect="equal",
        xlim=(-1.6, 1.6),
        ylim=(-1.6, 1.6),
        title=f"roots of ρ for BDF{z_k.value}",
    )
    _fig.tight_layout()
    mo.hstack(
        [
            _fig,
            mo.md(rf"""
    Largest root modulus apart from $\zeta = 1$:
    {np.sort(np.abs(_roots))[-2] if len(_roots) > 1 else 0:.4f}.
    Root condition: **{"holds" if _ok else "violated"}**.

    **What to notice:** $\zeta = 1$ is always a root (consistency). The
    other roots of BDF$k$ creep towards the unit circle as $k$ grows and
    leave it at $k = 7$: BDF7 is consistent of order 7 and useless, its
    parasitic solutions grow without bound. Chapter 5's two-step midpoint
    rule has the root $-1$ on the circle, which is why it is only weakly
    stable.
    """),
        ],
        widths=[1, 1.4],
        align="center",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Stiff problems

    The Prothero–Robinson problem $y' = \lambda(y - \cos t) - \sin t$ has
    the smooth solution $y = \cos t$ for every $\lambda$, but with
    $\lambda \ll 0$ every perturbation decays at rate $|\lambda|$.
    """)
    return


@app.cell(hide_code=True)
def _(mo, np, plt, viz):
    _lam, _h = -50.0, 0.042
    _n = 14
    _t = _h * np.arange(_n + 1)
    _exp, _imp = np.empty(_n + 1), np.empty(_n + 1)
    _exp[0] = _imp[0] = 1.5
    for _i in range(_n):
        _s, _s1 = _t[_i], _t[_i + 1]
        _exp[_i + 1] = _exp[_i] + _h * (_lam * (_exp[_i] - np.cos(_s)) - np.sin(_s))
        _imp[_i + 1] = (_imp[_i] - _h * (_lam * np.cos(_s1) + np.sin(_s1))) / (
            1 - _h * _lam
        )
    _x = np.linspace(0, _t[-1], 800)
    _fig, _ax = plt.subplots(figsize=(8.5, 3.5))
    _ax.axvspan(0, 4 / abs(_lam), color=viz.COLORS["highlight"], zorder=0)
    _ax.plot(
        _x,
        np.cos(_x) + 0.5 * np.exp(_lam * _x),
        color=viz.GRAY,
        lw=4,
        alpha=0.6,
        label="exact",
    )
    _ax.plot(_t, _exp, "o-", color=viz.ORANGE, lw=1.3, label="explicit Euler")
    _ax.plot(_t, _imp, "o-", color=viz.BLUE, lw=1.3, label="implicit Euler")
    _ax.set(ylim=(-1, 3.1), xlabel="t", ylabel="y")
    _ax.set_title(
        f"λ = {_lam:g}, step {_h:g}, explicit limit 2/|λ| = {2 / abs(_lam):g}".replace(
            "-", "−"
        )
    )
    _ax.legend(loc="upper left", ncol=3)
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(r"""
    The fast part dies within the shaded strip, and the solution is smooth from
    then on. Explicit Euler, with a step just above its limit, keeps
    overshooting the smooth curve and grows; implicit Euler takes the same
    step and settles.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    p_lam = mo.ui.slider(
        1, 5, step=1, value=3, label="stiffness: λ = −10^k, k", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    Now with $\lambda$ as a slider: the explicit embedded pair Dormand–Prince
    with step-size control
    ([chapter 5 bonus](https://lukapiljic.github.io/numerics-explorer/05_bonus_odes/),
    tolerance $10^{-6}$) against
    BDF2 and Radau IIA with a *fixed* step of 0.05.
    """),
            p_lam,
        ]
    )
    return (p_lam,)


@app.cell(hide_code=True)
def _(mo, np, ode, p_lam, ti):
    _rows = []
    for _k in range(1, p_lam.value + 1):
        _lam = -(10.0**_k)

        def _f(t, y, lam=_lam):
            return lam * (y - np.cos(t)) - np.sin(t)

        def _jac(t, y, lam=_lam):
            return np.array([[lam]])

        _ad = ode.adaptive_rk(ode.DORMAND_PRINCE, _f, (0, 2), 1.0, rtol=1e-6, atol=1e-8)
        _t, _Y = ti.lmm_solve(ti.BDF2, _f, (0, 2), 1.0, 0.05, jac=_jac)
        _t2, _Y2 = ti.irk_solve(ti.RADAU_IIA3, _f, (0, 2), 1.0, 0.05, jac=_jac)
        _rows.append(
            f"    | $-10^{_k}$ | {_ad.n_accepted + _ad.n_rejected} | "
            f"{np.max(np.abs(_ad.Y[:, 0] - np.cos(_ad.t))):.1e} | 40 | "
            f"{np.max(np.abs(_Y[:, 0] - np.cos(_t))):.1e} | "
            f"{np.max(np.abs(_Y2[:, 0] - np.cos(_t2))):.1e} |"
        )
    _table = "\n".join(_rows)
    mo.md(rf"""
    | λ | DOPRI steps | DOPRI error | BDF2/Radau steps | BDF2 error | Radau error |
    |---|---|---|---|---|---|
{_table}

    **What to notice:** the explicit method needs more steps for larger
    $|\lambda|$, although the solution is the same smooth $\cos t$ every time.
    For moderate $|\lambda|$ accuracy still sets many of the steps. From about
    $|\lambda| = 10^3$ on (slider at 4 and 5) stability sets them, and the
    count grows almost in proportion to $|\lambda|$.

    The implicit methods take the same 40 steps for every $\lambda$; BDF2's
    error even *falls* as the problem gets stiffer (the fast mode is damped
    harder), and Radau IIA's stays tiny. Each of their steps costs a Newton
    solve, a good trade as soon as the explicit method needs more than a few
    times as many steps.
    """)
    return


@app.cell(hide_code=True)
def _(mo, np, plt, ti, viz):
    _lam = -1e4

    def _f(t, y):
        return _lam * (y - np.cos(t)) - np.sin(t)

    def _jac(t, y):
        return np.array([[_lam]])

    _fig, _ax = plt.subplots(figsize=(7.5, 3.6))
    for _m, _c, _lab in (
        (ti.AM1, viz.COLORS["naive"], "trapezoid (A-stable)"),
        (ti.BDF2, viz.COLORS["stable"], "BDF2 (L-stable)"),
    ):
        _t, _Y = ti.lmm_solve(_m, _f, (0, 1), 2.0, 0.05, jac=_jac)
        _ax.plot(_t, _Y[:, 0] - np.cos(_t), "o-", color=_c, markersize=3, label=_lab)
    _t, _Y = ti.irk_solve(ti.RADAU_IIA3, _f, (0, 1), 2.0, 0.05, jac=_jac)
    _ax.plot(
        _t,
        _Y[:, 0] - np.cos(_t),
        "s--",
        color=viz.COLORS["pairwise"],
        markersize=3,
        label="Radau IIA (L-stable; lies on top of BDF2)",
    )
    _ax.set(
        xlabel="t",
        ylabel="y − cos t",
        title="Start off the slow solution: y(0) = 2, λ = −10⁴, h = 0.05",
    )
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ### 2.1 A-stable is not enough: L-stability

    Start one unit away from the smooth solution. The perturbation should
    vanish in $10^{-4}$ time units. With $z = \lambda h = -500$ the
    trapezoid rule multiplies it per step by

    $$R(z) = \frac{1 + z/2}{1 - z/2} \approx -1 .$$
    """),
            _fig,
            mo.md(r"""
    **What to notice:** the trapezoid rule is stable, the error never
    grows, but it flips sign and barely decays: a fake oscillation that
    lives for hundreds of steps. For BDF2 and Radau IIA the damping factors
    tend to 0 for $z \to -\infty$. Together with A-stability this is
    **L-stability**, and the transient is gone almost at once.

    The first step of the two curves is the same: `lmm_solve` takes BDF2's
    missing start value from one Radau IIA step. For stiff problems with fast
    transients (chemistry, circuits, the start of the heat equation)
    L-stability matters more than the order.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(np, ode, ti, viz):
    import warnings as _warnings

    from numprog.part1.ch05_odes import ode_problems as _op

    # every stiffness value is solved once here; the slider below only picks
    vdp_mus = [10, 30, 100, 300, 1000, 3000, 10000]
    if viz.fast_mode():
        vdp_mus = vdp_mus[:-1]
    VDP_T, VDP_H, VDP_TOL = 0.5, 0.05, 1e-6
    vdp_runs = {}
    for _mu in vdp_mus:
        _p = _op.van_der_pol(_mu, t_end=VDP_T)
        _ad = ode.adaptive_rk(
            ode.DORMAND_PRINCE, _p.f, _p.t_span, _p.y0, rtol=VDP_TOL, atol=VDP_TOL
        )
        _t, _Y = ti.irk_solve(ti.RADAU_IIA3, _p.f, _p.t_span, _p.y0, VDP_H, jac=_p.jac)
        # the same fixed step on [0, 2], through the first relaxation jump
        _full = _op.van_der_pol(_mu)
        try:
            with np.errstate(all="ignore"), _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                ti.irk_solve(
                    ti.RADAU_IIA3, _full.f, _full.t_span, _full.y0, VDP_H, jac=_full.jac
                )
            _fail = None
        except ti.NewtonFailure as _err:
            _fail = _err.t
        vdp_runs[_mu] = {
            "adaptive": _ad,
            "implicit": (_t, _Y),
            "fail": _fail,
        }

    # real stability interval [-beta, 0] of Dormand-Prince: |R(-x)| <= 1
    _x = np.linspace(0, 6, 6001)
    _R = np.abs(ode.stability_function(ode.DORMAND_PRINCE, -_x))
    VDP_BETA = float(_x[np.argmax(_R > 1 + 1e-12)])
    return VDP_BETA, VDP_H, VDP_T, VDP_TOL, vdp_mus, vdp_runs


@app.cell
def _(VDP_H, VDP_T, mo, np, vdp_mus):
    vdp_mu = mo.ui.slider(
        steps=vdp_mus,
        value=1000,
        label="stiffness parameter μ of the scaled form",
        show_value=True,
    )
    mo.md(rf"""
    ### 2.2 Van der Pol: a stiffness slider

    Prothero–Robinson is linear. Does the picture survive on a nonlinear
    oscillator whose stiffness comes from the solution itself?
    `ode_problems.van_der_pol(mu)` solves

    $$y_1' = y_2, \qquad y_2' = \mu\big((1 - y_1^2)\,y_2 - y_1\big),
    \qquad y(0) = (2, -\tfrac23).$$

    This is the classical oscillator $x'' - \nu(1 - x^2)x' + x = 0$ with
    $\nu = \sqrt{{\mu}}$ and time divided by $\nu$ (the slider's $\mu = 1000$ is
    the classical $\nu \approx {np.sqrt(1000):.1f}$). One cycle then lasts about
    1.6 for large $\mu$, and longer for small $\mu$.

    The solution creeps along the slow curve

    $$y_2 = \frac{{y_1}}{{1 - y_1^2}}$$

    and then jumps. On the slow curve the Jacobian has an eigenvalue
    $\lambda \approx -\mu(y_1^2 - 1)$, a fast mode the solution never shows.

    The race runs over the slow phase $t \in [0, {VDP_T:g}]$: Dormand–Prince
    with step-size control (tolerance $10^{{-6}}$) against Radau IIA with a
    fixed step $h = {VDP_H:g}$, i.e. {round(VDP_T / VDP_H)} steps.
    """)
    return (vdp_mu,)


@app.cell(hide_code=True)
def _(VDP_BETA, VDP_H, VDP_T, mo, np, plt, vdp_mu, vdp_mus, vdp_runs, viz):
    _mu = vdp_mu.value
    _run = vdp_runs[_mu]
    _ad = _run["adaptive"]
    _ti, _Yi = _run["implicit"]
    _n_imp = len(_ti) - 1
    _n_exp = {
        _m: r["adaptive"].n_accepted + r["adaptive"].n_rejected
        for _m, r in vdp_runs.items()
    }
    _gap = float(np.abs(_Yi[-1] - _ad.Y[-1]).max())

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    _dt = np.diff(_ad.t)
    _ax1.semilogy(
        _ad.t[1:],
        _dt,
        ".",
        color=viz.COLORS["naive"],
        markersize=5,
        zorder=3,
        label="Dormand–Prince, accepted steps",
    )
    _y1 = _ad.Y[:-1, 0]
    _ax1.semilogy(
        _ad.t[1:],
        VDP_BETA / (_mu * (_y1**2 - 1)),
        "--",
        color=viz.COLORS["guide"],
        linewidth=2,
        zorder=2,
        label=f"stability limit {VDP_BETA:.2f} / |λ|",
    )
    _ax1.semilogy(
        _ti[1:],
        np.full(_n_imp, VDP_H),
        "s-",
        color=viz.COLORS["stable"],
        markersize=4,
        label="Radau IIA, fixed h",
    )
    _ax1.set(
        xlabel="t",
        ylabel="step size",
        xlim=(0, VDP_T),
        ylim=(1e-6, 0.3),
        title=f"step sizes on the slow curve, μ = {_mu:g}",
    )
    _ax1.legend(fontsize=8, loc="lower right")

    _mus = np.array(vdp_mus, dtype=float)
    _counts = np.array([_n_exp[_m] for _m in vdp_mus], dtype=float)
    _stiff = _mus >= 300  # fit where the stability limit rules
    _slope = np.polyfit(np.log(_mus[_stiff]), np.log(_counts[_stiff]), 1)[0]
    _ax2.loglog(
        _mus,
        _counts,
        "o-",
        color=viz.COLORS["naive"],
        label=f"Dormand–Prince (slope {_slope:.2f} for μ ≥ 300)",
    )
    _ax2.loglog(
        _mus,
        np.full(len(_mus), _n_imp),
        "s-",
        color=viz.COLORS["stable"],
        label="Radau IIA",
    )
    _ax2.plot(
        [_mu, _mu],
        [_n_exp[_mu], _n_imp],
        "o",
        markersize=12,
        markerfacecolor="none",
        markeredgecolor=viz.TEXT,
        markeredgewidth=1.5,
    )
    _ax2.set(
        xlabel="stiffness parameter μ",
        ylabel=f"steps on [0, {VDP_T:g}] (accepted + rejected)",
        title="step counts",
    )
    _ax2.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()

    if 0.85 <= _slope <= 1.15:
        _prop = "in proportion to the stiffness"
    elif _slope > 1.15:
        _prop = "even faster than the stiffness"
    else:
        _prop = "but more slowly than the stiffness"
    _fails = {_m: r["fail"] for _m, r in vdp_runs.items()}
    _stuck = [_m for _m in vdp_mus if _fails[_m] is not None]
    if _fails[_mu] is not None:
        _why = (
            f"Beyond it the same step {VDP_H:g} fails: at μ = {_mu:g} "
            f"Newton's method stops converging at t = {_fails[_mu]:g}, where "
            "the solution leaves the slow curve and jumps in a time of order "
            "$1/\\mu$, far shorter than one step."
        )
    else:
        _why = (
            f"At μ = {_mu:g} the fixed step even gets through the first jump, "
            "because the jumps are still gentle; "
            + (
                f"from μ = {_stuck[0]:g} on Newton's method fails at the first "
                "jump, which takes a time of order $1/\\mu$, far shorter than one step."
                if _stuck
                else "for larger μ it would not."
            )
        )
    _near = float(np.median(_dt * _mu * (_y1**2 - 1) / VDP_BETA))
    if _near >= 0.8:
        _limit = (
            "On the left its steps hug the stability limit "
            f"${VDP_BETA:.2f}/|\\lambda|$ of "
            "its real stability interval, although the solution on the slow curve "
            "is as smooth as ever. The controller hovers around the limit: single "
            "steps overshoot it a little, then the error estimate grows and the "
            "step is cut."
        )
    else:
        _limit = (
            "On the left its steps stay below the stability limit "
            f"${VDP_BETA:.2f}/|\\lambda|$ of its real stability interval (median: "
            f"{100 * _near:.0f} % of it): accuracy still sets most of them. Move μ "
            "up to see the limit take over."
        )
    viz.experiment(
        [vdp_mu],
        _fig,
        mo.md(rf"""
    Dormand–Prince needs {_n_exp[_mu]} steps at μ = {_mu:g} and
    {_n_exp[vdp_mus[-1]]} at μ = {vdp_mus[-1]:g}; for μ ≥ 300 the count grows
    like $\mu^{{{_slope:.2f}}}$, {_prop}.

    {_limit}

    Radau IIA takes the same {_n_imp} steps for every μ and ends within
    {_gap:.0e} of the explicit solution. Each implicit step costs a Newton
    solve, so it pays once the explicit method needs more than a few times as
    many steps.

    The comparison stops at t = {VDP_T:g} on purpose: a fixed step of this
    size is only safe on the slow phase. {_why} Real stiff solvers adapt their
    step as well, taking tiny steps through the jump and large ones on the
    slow curve.
    """),
        readout=(
            f"steps at μ = {_mu:g}",
            f"explicit {_n_exp[_mu]} · implicit {_n_imp}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(PALETTE, mo, np, ode, plt, ti, viz):
    def _pend(t, y):
        return np.array([y[1], -np.sin(y[0])])

    _ref = ode.integrate(ode.explicit_rk(ode.RK4), _pend, (0, 2), [1.0, 0.0], 1e-4)[1][
        -1
    ]
    _dts = [0.2, 0.1, 0.05, 0.025]
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _slopes = []
    for _k, _m in enumerate(ti.IMPLICIT_RK.values()):
        _errs = [
            np.linalg.norm(
                ti.irk_solve(_m, _pend, (0, 2), [1.0, 0.0], dt)[1][-1] - _ref
            )
            for dt in _dts
        ]
        _errs = np.maximum(_errs, 1e-16)
        _p = np.polyfit(np.log(_dts), np.log(_errs), 1)[0]
        _slopes.append((_m.name, _m.order, _p))
        _ax1.loglog(
            _dts, _errs, "o-", color=PALETTE[_k], label=f"{_m.name} (slope {_p:.1f})"
        )
        _x = -np.logspace(-1, 4, 200)
        _ax2.semilogx(
            -_x,
            np.abs(ti.irk_stability_function(_m, _x)),
            color=PALETTE[_k],
            label=_m.name,
        )
    _ax1.set(xlabel="step h", ylabel="error at t = 2", title="Orders on the pendulum")
    _ax1.legend(fontsize=8)
    _ax2.set(
        xlabel="−z (z on the negative real axis)",
        ylabel="|R(z)|",
        title="Damping of stiff modes",
    )
    _ax2.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ## 3. Implicit Runge–Kutta methods

    With a full Butcher matrix $A$ (every stage depends on every other),
    $s$ stages can reach order $2s$ (Gauss) or $2s - 1$ (Radau IIA), and the
    methods are A-stable: no Dahlquist barrier for one-step methods. The
    price is a nonlinear system of $s \cdot d$ unknowns per step; simplified
    Newton factors $I - hA \otimes J$ once per step (`irk_solve`).
    """),
            _fig,
            mo.md(r"""
    **What to notice:** the measured slopes are 2, 4, 3 and 5, as promised. On
    the right, Gauss methods have $|R| \to 1$ for very stiff modes (like the
    trapezoid rule: no damping), Radau IIA has $|R| \to 0$.

    Gauss methods are symplectic and preserve quadratic invariants, ideal for
    long Hamiltonian simulations (Störmer–Verlet, in the [chapter 5
    bonus](https://lukapiljic.github.io/numerics-explorer/05_bonus_odes/), is
    the explicit relative); Radau IIA is the workhorse for stiff problems
    (`scipy.integrate.solve_ivp(method="Radau")` uses its 3-stage version).
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Splitting, IMEX and exponential integrators

    Many problems are a stiff *linear* part plus a harmless nonlinear one,
    $y' = Ly + N(y)$. Here: the Fisher–KPP reaction–diffusion equation

    $$u_t = \varepsilon\, u_{xx} + r\, u(1 - u)$$

    with $\varepsilon = 0.01$, $r = 5$, 63 interior points: a population that
    spreads and grows. $L$ (diffusion) has eigenvalues down to $-164$, so
    explicit Euler needs $h < 0.0122$; the reaction alone would allow steps of
    about $0.4$.

    | method | step | order |
    |---|---|---|
    | explicit Euler | $y + h(Ly + N(y))$ | 1, unstable for large $h$ |
    | IMEX Euler | $(I - hL)\,y_{n+1} = y_n + hN(y_n)$ | 1 |
    | exponential Euler | $e^{hL} y_n + h\varphi_1(hL) N(y_n)$ | 1 |
    | ETD2 | exponential Euler + $h\varphi_2(hL)$ correction | 2 |
    | Strang splitting | half diffusion, reaction, half diffusion (exact) | 2 |

    The function

    $$\varphi_1(z) = \frac{e^z - 1}{z}$$

    and its relatives are computed without cancellation from the exponential of
    a block matrix (`phi_functions`); the matrix exponential itself by scaling
    and squaring (`expm`).
    """)
    return


@app.cell(hide_code=True)
def _(PALETTE, mo, np, ode, plt, ti, viz):
    _n, _eps, _r = 63, 0.01, 5.0
    _h = 1 / (_n + 1)
    _x = np.arange(1, _n + 1) * _h
    _L = (
        _eps
        / _h**2
        * (
            np.diag(-2 * np.ones(_n))
            + np.diag(np.ones(_n - 1), 1)
            + np.diag(np.ones(_n - 1), -1)
        )
    )

    def _N(t, u):
        return _r * u * (1 - u)

    _u0 = np.exp(-200 * (_x - 0.3) ** 2)
    _ref = ti.etd2(_L, _N, (0, 1), _u0, 5e-4)[1][-1]

    def _strang(dt):
        _cache = {}

        def _diff(y, t, hh):
            if hh not in _cache:
                _cache[hh] = ti.expm(hh * _L)
            return _cache[hh] @ y

        def _react(y, t, hh):
            _e = np.exp(_r * hh)
            return y * _e / (1 - y + y * _e)

        return ti.strang_splitting(_diff, _react, (0, 1), _u0, dt)[1][-1]

    _dts = [0.1, 0.05, 0.025, 0.0125]
    _methods = {
        "explicit Euler": lambda dt: ode.integrate(
            ode.explicit_rk(ode.EULER), lambda t, u: _L @ u + _N(t, u), (0, 1), _u0, dt
        )[1][-1],
        "IMEX Euler": lambda dt: ti.imex_euler(_L, _N, (0, 1), _u0, dt)[1][-1],
        "exponential Euler": lambda dt: ti.exponential_euler(_L, _N, (0, 1), _u0, dt)[
            1
        ][-1],
        "ETD2": lambda dt: ti.etd2(_L, _N, (0, 1), _u0, dt)[1][-1],
        "Strang splitting": _strang,
    }
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _ax1.plot(_x, _u0, color=viz.COLORS["faint"], label="t = 0")
    _ax1.plot(_x, _ref, color=viz.COLORS["truth"], label="t = 1")
    _ax1.set(xlabel="x", ylabel="u", title="Fisher–KPP: spreading and growing")
    _ax1.legend(fontsize=8)
    _final = {}
    for _k, (_name, _run) in enumerate(_methods.items()):
        with np.errstate(over="ignore", invalid="ignore"):
            _errs = np.array([np.max(np.abs(_run(dt) - _ref)) for dt in _dts])
        _errs = np.where(np.isfinite(_errs), _errs, 1e3)
        _final[_name] = _errs
        _ax2.loglog(_dts, np.minimum(_errs, 1e3), "o-", color=PALETTE[_k], label=_name)
    _ax2.axvline(0.0122, color=viz.COLORS["guide"], ls=":", lw=1)
    _ee = _final["explicit Euler"][1]
    _ee_text = "diverges" if _ee >= 1e3 else f"{_ee:.1e}"
    _ax2.set(
        xlabel="step h",
        ylabel="max error at t = 1",
        ylim=(1e-5, 2e3),
        title="Error against step",
    )
    _ax2.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    At $h = 0.05$: IMEX Euler {_final["IMEX Euler"][1]:.1e}, exponential
    Euler {_final["exponential Euler"][1]:.1e}, ETD2
    {_final["ETD2"][1]:.1e}, Strang {_final["Strang splitting"][1]:.1e};
    explicit Euler {_ee_text}
    (dotted line: its stability limit).

    **What to notice:** explicit Euler blows up for the steps well above its
    stability limit. At $h = 0.0125$, just above it, the instability grows so
    slowly that it does not show yet at $t = 1$. The other four are stable for
    every step shown, so the step can be chosen for accuracy: IMEX and
    exponential Euler with slope 1, ETD2 and Strang with slope 2.

    Strang splitting wins here because both
    sub-problems are solved *exactly*: diffusion by the matrix exponential,
    the logistic reaction by its closed-form solution. Splitting is the
    standard trick of large simulation codes: each physical process gets
    its own best solver.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(PALETTE, mo, np, ode, plt, ti, viz):
    _th = np.linspace(1e-3, np.pi, 300)
    _fig, (_ax1, _ax2, _ax3) = plt.subplots(1, 3, figsize=(12, 3.6))
    for _k, _s in enumerate(("central2", "central4", "upwind1")):
        _kap = ti.semi_discrete_symbol(_s, _th)
        _ls = "--" if _s == "central2" else "-"  # coincides with another line
        _ax1.plot(
            _th / np.pi,
            np.real(_kap) / _th,
            _ls,
            color=PALETTE[_k],
            label=_s,
            zorder=3 if _ls == "--" else 2,
        )
        _ax2.plot(
            _th / np.pi,
            -np.imag(_kap),
            _ls,
            color=PALETTE[_k],
            label=_s,
            zorder=3 if _ls == "--" else 2,
        )
    _ax1.axhline(1, color=viz.COLORS["guide"], ls=":", lw=1)
    _ax1.set(
        xlabel="kh / π (points per wavelength = 2π/kh)",
        ylabel="phase speed / a",
        title="Dispersion",
    )
    _ax1.legend(fontsize=8)
    _ax2.set(xlabel="kh / π", ylabel="damping rate · h / a", title="Dissipation")
    # method of lines: advect a narrow pulse once around with RK4 (small dt)
    _N = 100
    _h = 1 / _N
    _x = np.arange(_N) * _h
    _u0 = np.exp(-400 * (_x - 0.5) ** 2)

    def _d1(u, scheme):
        if scheme == "central2":
            return (np.roll(u, -1) - np.roll(u, 1)) / (2 * _h)
        return (
            8 * (np.roll(u, -1) - np.roll(u, 1)) - (np.roll(u, -2) - np.roll(u, 2))
        ) / (12 * _h)

    _ax3.plot(_x, _u0, color=viz.COLORS["faint"], lw=2.5, label="exact")
    for _k, _s in enumerate(("central2", "central4")):
        _, _U = ode.integrate(
            ode.explicit_rk(ode.RK4),
            lambda t, u, s=_s: -_d1(u, s),
            (0, 1),
            _u0,
            0.2 * _h,
        )
        _ax3.plot(_x, _U[-1], color=PALETTE[_k], label=_s)
    _ax3.set(xlabel="x", title="A pulse after one revolution")
    _ax3.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ## 5. Dispersion: the space discretisation decides the speed of waves

    For $u_t + a u_x = 0$, a wave $e^{ikx}$ should travel with speed $a$
    for every wavenumber $k$. A difference quotient replaces $ik$ by
    $i\kappa(kh)/h$ (`semi_discrete_symbol`): if $\operatorname{Re}\kappa
    \ne kh$ the wave travels at the wrong speed (dispersion), if
    $a\operatorname{Im}\kappa < 0$ it is damped (dissipation), and if
    $a\operatorname{Im}\kappa > 0$ it grows. Even with a perfect time
    integrator these errors remain: the method of lines inherits them.
    """),
            _fig,
            mo.md(r"""
    **What to notice:** central differences are exact in amplitude (zero
    damping, the dashed and orange lines in the middle panel coincide) but
    slow down short waves, and upwinding has exactly the same phase speed as
    central2 (left panel, the lines coincide) plus damping; the shortest
    resolvable wave ($kh = \pi$, two points per wavelength) does not move at
    all.

    A narrow pulse contains short waves, so it leaves a train of wiggles
    *behind* it: chapter 2.3's Lax–Wendroff oscillations in the semi-discrete
    setting. The fourth- order stencil keeps the phase error below 1 % down to
    about 9 points per wavelength, the second-order one needs about 26.
    Upwinding trades the wiggles for damping.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(np, viz, wv):
    # every Courant number is run once here; the sliders below only pick
    WAVE_L, WAVE_C, WAVE_PLUCK = 1.0, 1.0, 0.3
    WAVE_N = 49 if viz.fast_mode() else 99
    WAVE_H = WAVE_L / (WAVE_N + 1)
    WAVE_T = 2 * WAVE_L / WAVE_C  # one period of the string
    wave_nus = [0.5, 0.8, 0.9, 0.95, 1.0, 1.005, 1.01, 1.02, 1.05]

    def wave_pluck(x):
        """A string lifted to height 1 at x = 0.3 and let go."""
        return np.where(
            x < WAVE_PLUCK, x / WAVE_PLUCK, (WAVE_L - x) / (WAVE_L - WAVE_PLUCK)
        )

    wave_runs = {}
    with np.errstate(over="ignore", invalid="ignore"):
        for _nu in wave_nus:
            _dt = _nu * WAVE_H / WAVE_C
            wave_runs[_nu] = wv.wave_leapfrog_1d(
                WAVE_C,
                WAVE_L,
                WAVE_N,
                wave_pluck,
                np.zeros(WAVE_N),
                _dt,
                int(np.ceil(WAVE_T / _dt)),
                keep_every=1,
            )
    # the highest grid mode has theta = N pi / (N + 1): the exact limit
    WAVE_THETA_MAX = WAVE_N * np.pi / (WAVE_N + 1)
    WAVE_NU_STAR = 1 / np.sin(WAVE_THETA_MAX / 2)

    # the same scheme on a membrane: the limit drops to 1 / sqrt(2)
    _n2 = 31
    _h2 = 1 / (_n2 + 1)
    wave_2d = {
        "N": _n2,
        "limit": wv.wave_cfl_limit(WAVE_C, _h2, 2) * WAVE_C / _h2,
        "exact": 1 / (np.sqrt(2) * np.sin(_n2 * np.pi / (2 * (_n2 + 1)))),
        "steps": 300,
        "max": {},
    }
    for _nu in (0.70, 0.71):
        _r2 = wv.wave_leapfrog_2d(
            WAVE_C,
            1.0,
            _n2,
            lambda X, Y: np.exp(-100 * ((X - 0.5) ** 2 + (Y - 0.5) ** 2)),
            lambda X, Y: np.zeros_like(X),
            _nu * _h2 / WAVE_C,
            wave_2d["steps"],
        )
        wave_2d["max"][_nu] = float(_r2.max_norm[-1])
    return (
        WAVE_C,
        WAVE_H,
        WAVE_L,
        WAVE_N,
        WAVE_NU_STAR,
        WAVE_T,
        WAVE_THETA_MAX,
        wave_2d,
        wave_nus,
        wave_pluck,
        wave_runs,
    )


@app.cell(hide_code=True)
def _(WAVE_N, WAVE_NU_STAR, WAVE_T, mo, wave_2d, wave_nus):
    wave_nu = mo.ui.slider(
        steps=wave_nus,
        value=0.9,
        label="Courant number ν = c Δt / h",
        show_value=True,
    )
    wave_t = mo.ui.slider(
        0, WAVE_T, step=0.02, value=0.6, label="time t", show_value=True
    )
    _m = wave_2d["max"]
    _lo, _hi = sorted(_m)
    _first = min(_v for _v in wave_nus if _v > WAVE_NU_STAR)
    mo.md(rf"""
    ## 6. The wave equation: no damping, and a sharp limit

    The heat equation forgets: every mode decays, the fast ones almost at
    once, so an implicit method that damps the fast modes too, even at the
    wrong rate, loses nothing. A plucked string,
    $u_{{tt}} = c^2 u_{{xx}}$ on $[0, L]$ with $u = 0$ at both ends,
    remembers: every mode oscillates forever and the energy

    $$E = \frac12 \int \bigl(u_t^2 + c^2 u_x^2\bigr)\,dx$$

    never changes. Which scheme neither damps nor grows?

    **Leapfrog** takes the second difference in time and the 3-point
    Laplacian in space (`wave.wave_leapfrog_1d`):

    $$u_j^{{n+1}} = 2u_j^n - u_j^{{n-1}} +
      \nu^2 \big(u_{{j-1}}^n - 2u_j^n + u_{{j+1}}^n\big),
    \qquad \nu = \frac{{c\,\Delta t}}{{h}}.$$

    It is explicit and second order; the first step is a Taylor step from
    $u^0$ and the initial velocity. A grid mode $\sin(k x_j)$ with $\theta =
    kh$ is multiplied per step by a root $g$ of

    $$g^2 - \Bigl(2 - 4\nu^2 \sin^2\frac{{\theta}}{{2}}\Bigr)\,g + 1 = 0 .$$

    The two roots have product 1: either both lie on the unit circle (no
    damping at all) or one lies outside (growth). They stay on the circle iff
    $\nu \sin(\theta/2) \le 1$ for every mode, which gives the CFL condition
    $\nu \le 1/\sqrt{{d}}$ in $d$ dimensions (`wave.wave_cfl_limit`).

    On a finite grid the highest mode has $\theta = N\pi/(N + 1)$, so with $N
    = {WAVE_N}$ interior points the exact limit is $\nu^* =
    {WAVE_NU_STAR:.5f}$, a hair above 1; the slider's first value above it is
    {_first:g}.

    On a membrane with $N = {wave_2d["N"]}$ the limit is $1/\sqrt2 =
    {wave_2d["limit"]:.4f}$ (exactly {wave_2d["exact"]:.4f} on that grid):
    after {wave_2d["steps"]} steps $\max|u|$ is {_m[_lo]:.2f} at $\nu =
    {_lo:g}$ and {_m[_hi]:.0f} at $\nu = {_hi:g}$.

    Leapfrog conserves a discrete energy (`wave.wave_energy`) exactly, up to
    rounding; below the limit this energy is a norm and bounds the solution.

    The exact solution is d'Alembert's
    $u = \tfrac12\big(F(x - ct) + F(x + ct)\big)$ (`wave.dalembert`): two
    copies of the initial shape travel apart, and the odd, $2L$-periodic
    extension $F$ of $u_0$ makes them flip sign at the walls.
    """)
    return wave_nu, wave_t


@app.cell(hide_code=True)
def _(
    WAVE_C,
    WAVE_L,
    WAVE_N,
    WAVE_NU_STAR,
    WAVE_THETA_MAX,
    mo,
    np,
    plt,
    viz,
    wave_nu,
    wave_nus,
    wave_pluck,
    wave_runs,
    wave_t,
    wv,
):
    _nu = wave_nu.value
    _r = wave_runs[_nu]
    _stable = _nu <= WAVE_NU_STAR
    _n = min(int(round(wave_t.value / _r.t[1])), len(_r.t) - 1)
    _tn = float(_r.t[_n])
    _u = _r.states[_n]
    _xf = np.linspace(0, WAVE_L, 501)
    _exact_f = wv.dalembert(wave_pluck, WAVE_C, WAVE_L, _xf, _tn)
    _exact = wv.dalembert(wave_pluck, WAVE_C, WAVE_L, _r.x, _tn)
    with np.errstate(over="ignore", invalid="ignore"):
        _err = float(np.max(np.abs(_u - _exact)))
        _drift = float((np.max(_r.energy) - np.min(_r.energy)) / abs(_r.energy[0]))
    _xs = np.concatenate([[0.0], _r.x, [WAVE_L]])
    _scale = float(np.max(np.abs(_u)))
    _scaled = _scale > 2
    _us = np.concatenate([[0.0], _u / _scale if _scaled else _u, [0.0]])
    _role = "stable" if _stable else "naive"

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.9))
    if not _scaled:
        _ax1.plot(
            _xf,
            _exact_f,
            color=viz.COLORS["truth"],
            lw=2.5,
            alpha=0.35,
            label="d'Alembert",
        )
    _ax1.plot(
        _xs,
        _us,
        "o-",
        color=viz.COLORS[_role],
        markersize=2.5,
        lw=1,
        label="leapfrog" + (" / max|u|" if _scaled else ""),
    )
    _ax1.axhline(0, color=viz.COLORS["guide"], lw=0.8)
    _ax1.set(
        xlabel="x",
        ylabel="u / max|u|" if _scaled else "u",
        ylim=(-1.25, 1.25),
        title=(
            f"t = {_tn:.2f}: max|u| = {_scale:.1e}, shape only"
            if _scaled
            else f"the string at t = {_tn:.2f}"
        ),
    )
    _ax1.legend(fontsize=8, loc="lower right")

    for _v in wave_nus:
        if _v != _nu:
            _ax2.semilogy(
                wave_runs[_v].t,
                wave_runs[_v].max_norm,
                color=viz.COLORS["faint"],
                lw=1,
            )
    _ax2.semilogy(
        _r.t, _r.max_norm, color=viz.COLORS[_role], lw=2, label=f"ν = {_nu:g}"
    )
    _ax2.axvline(_tn, color=viz.COLORS["guide"], ls=":", lw=1)
    _ax2.set(
        xlabel="t",
        ylabel="max |u|",
        ylim=(0.3, 10 * max(float(_w.max_norm.max()) for _w in wave_runs.values())),
        title="growth over one period (grey: the other ν)",
    )
    _ax2.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()

    if _stable:
        _why = (
            "round-off, because both start from the same shape. Move the time "
            "slider to see a difference."
            if _n == 0 and _nu < 1.0
            else "round-off. At ν = 1 the update reads "
            "$u_j^{n+1} = u_{j-1}^n + u_{j+1}^n - u_j^{n-1}$, and d'Alembert's "
            "travelling waves satisfy exactly this on the grid: the "
            "*magic time step*, with no dispersion at all."
            if _nu == 1.0
            else "the corners of the string are rounded off and small wiggles "
            "trail behind them: short waves travel too slowly (next card)."
        )
        _note = rf"""
    At $\nu = {_nu:g}$ the leapfrog string differs from d'Alembert's by
    {_err:.1e} at $t = {_tn:.2f}$: {_why} Over the whole period the
    discrete energy stays at {_r.energy[0]:.4f} with a relative drift of
    {_drift:.0e}, round-off: no mode is damped, unlike every scheme of the
    heat equation. Try ν = 1, then move ν just past 1.
    """
    else:
        _a = abs(1 - 2 * _nu**2 * np.sin(WAVE_THETA_MAX / 2) ** 2)
        _g = _a + np.sqrt(_a**2 - 1)
        _first = min(_v for _v in wave_nus if _v > WAVE_NU_STAR)
        _m = 40
        _g_meas = (_r.max_norm[-1] / _r.max_norm[-1 - _m]) ** (1 / _m)
        _note = rf"""
    At $\nu = {_nu:g}$, only {100 * (_nu / WAVE_NU_STAR - 1):.1f} % above the
    limit {WAVE_NU_STAR:.4f}, $\max|u|$ reaches {_r.max_norm[-1]:.0e} after
    {len(_r.t) - 1} steps. The growing shape is the sawtooth $(-1)^j$, the
    highest of the {WAVE_N} grid modes: theory predicts the factor $|g| =
    {_g:.3f}$ per step, the run measures {_g_meas:.3f}.

    The mode was a tiny part of the initial shape and now swamps everything.
    The energy is still an exact invariant of the recursion, but above the
    limit it is no longer a norm: it can stay fixed while $u$ grows. The
    drift of the computed value, a factor {_drift:.0e}, is the rounding of
    huge terms that cancel.

    There is no gentle degradation: already at $\nu =
    {_first:g}$, {100 * (_first / WAVE_NU_STAR - 1):.1f} % above the limit,
    the solution is destroyed within one period.
    """
    viz.experiment(
        [wave_nu, wave_t],
        _fig,
        mo.md(_note),
        readout=(
            f"ν = {_nu:g}",
            f"error {_err:.1e} · energy drift {_drift:.1e}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    wave_disp_nu = mo.ui.slider(
        steps=[0.2, 0.25, 0.4, 0.5, 0.8, 1.0],
        value=0.5,
        label="Courant number ν",
        show_value=True,
    )
    mo.md(r"""
    ### 6.1 Dispersion: the price of no damping

    Inserting a wave $e^{i(kx - \omega t)}$ into leapfrog gives
    $\sin(\omega\Delta t/2) = \nu \sin(\theta/2)$, so the numerical phase
    speed is

    $$\frac{c_\text{num}}{c} = \frac{2\arcsin\big(\nu\sin(\theta/2)\big)}{\nu\theta}$$

    (`wave.wave_phase_speed`). As $\Delta t \to 0$ it tends to

    $$\frac{\sin(\theta/2)}{\theta/2},$$

    the error of the space discretisation alone. That curve is section 5's: the
    3-point Laplacian is the central difference applied twice on a grid of half
    the spacing, so it is `semi_discrete_symbol("central2", θ/2)` divided by
    $\theta/2$. The space error makes short waves slower, the time error
    ($\arcsin s > s$) makes them faster, and at $\nu = 1$ the two cancel for
    every $\theta$. Right: a narrow pulse splits into two halves that travel
    apart.
    """)
    return (wave_disp_nu,)


@app.cell(hide_code=True)
def _(PALETTE, mo, np, plt, ti, viz, wave_disp_nu, wv):
    _nu = wave_disp_nu.value
    _th = np.linspace(1e-3, np.pi, 400)
    _space = np.real(ti.semi_discrete_symbol("central2", _th / 2)) / (_th / 2)
    _check = float(np.max(np.abs(wv.wave_phase_speed(1e-4, _th) - _space)))
    _ratio = wv.wave_phase_speed(_nu, _th)

    def _ppw(ratio):
        """Points per wavelength 2 pi / theta needed for 1 % phase error."""
        _bad = np.abs(1 - ratio) > 0.01
        return 2 * np.pi / _th[np.argmax(_bad)] if np.any(_bad) else 2.0

    _ppw_nu, _ppw_space = _ppw(_ratio), _ppw(_space)

    # a narrow pulse against d'Alembert, on a fixed grid (cheap at any nu)
    _N, _L, _T = 99, 1.0, 0.4
    _h = _L / (_N + 1)
    _w = 2.5 * _h

    def _pulse(x):
        return np.exp(-(((x - 0.5) / _w) ** 2))

    _steps = int(round(_T / (_nu * _h)))
    _r = wv.wave_leapfrog_1d(1.0, _L, _N, _pulse, np.zeros(_N), _nu * _h, _steps)
    _tn = float(_r.t[-1])
    _err = float(np.max(np.abs(_r.u - wv.dalembert(_pulse, 1.0, _L, _r.x, _tn))))
    _xf = np.linspace(0, _L, 801)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for _k, _v in enumerate((0.25, 0.5, 0.8)):
        if _v != _nu:
            _ax1.plot(
                _th / np.pi,
                wv.wave_phase_speed(_v, _th),
                color=PALETTE[1 + _k],
                lw=1,
                alpha=0.6,
                label=f"ν = {_v:g}",
            )
    _ax1.plot(
        _th / np.pi, _space, "--", color=viz.COLORS["guide"], label="Δt → 0 (space)"
    )
    _ax1.plot(
        _th / np.pi,
        _ratio,
        color=viz.COLORS["stable"],
        lw=2.5,
        label=f"ν = {_nu:g}",
    )
    _ax1.axhline(1, color=viz.COLORS["guide"], ls=":", lw=1)
    _ax1.set(
        xlabel="kh / π (points per wavelength = 2π/kh)",
        ylabel="phase speed / c",
        ylim=(0.6, 1.05),
        title="Leapfrog dispersion",
    )
    _ax1.legend(fontsize=8, loc="lower left")
    _ax2.plot(
        _xf,
        wv.dalembert(_pulse, 1.0, _L, _xf, _tn),
        color=viz.COLORS["truth"],
        lw=2.5,
        alpha=0.35,
        label="d'Alembert",
    )
    _ax2.plot(
        _r.x, _r.u, "o-", color=viz.COLORS["stable"], markersize=2.5, lw=1,
        label="leapfrog",
    )  # fmt: skip
    _ax2.set(xlabel="x", ylabel="u", title=f"a pulse of width {_w:g} at t = {_tn:g}")
    _ax2.legend(fontsize=8, loc="upper center")
    _fig.tight_layout()

    if _nu == 1.0:
        _how = (
            "at ν = 1 the curve is the flat line 1: every wave down to two "
            "points per wavelength travels at the right speed, and the pulse "
            f"arrives with an error of {_err:.0e}"
        )
    else:
        _how = (
            f"at ν = {_nu:g} a 1 % phase error needs {_ppw_nu:.0f} points per "
            f"wavelength, against {_ppw_space:.0f} for the space error alone. "
            f"The pulse, only {_w / _h:.1f} grid spacings wide, is made of short "
            "waves; they lag behind and leave a wiggly tail on the inner side "
            f"of each half (error {_err:.2f})"
        )
    viz.experiment(
        [wave_disp_nu],
        _fig,
        mo.md(rf"""
    The dashed $\Delta t \to 0$ curve from `semi_discrete_symbol` and
    `wave_phase_speed` at $\nu = 10^{{-4}}$ agree to {_check:.0e}. Larger
    steps lift the curve towards 1, so the largest stable step is also the
    most accurate one: {_how}.

    In 1D that makes $\nu = 1$ perfect; in 2D no single $\nu$ cancels the
    error in every direction, and real wave codes use higher-order stencils
    (section 5's central4) to need fewer points per wavelength.
    """),
        readout=(
            f"pulse error at ν = {_nu:g}",
            f"{_err:.1e}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    pr_K = mo.ui.slider(
        0, 6, step=1, value=2, label="Parareal iterations K", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 7. Parallel in time: Parareal

    Time stepping is sequential: step $n+1$ needs step $n$. Parareal (Lions,
    Maday, Turinici 2001) cuts $[0, T]$ into $N$ slices and iterates

    $$U_{n+1}^{k+1} = \mathcal G(U_n^{k+1}) + \mathcal F(U_n^k) - \mathcal G(U_n^k),$$

    with a cheap coarse propagator $\mathcal G$ (one big step) and an
    expensive fine one $\mathcal F$ (many small steps). The fine solves of
    one iteration are independent and run on $N$ processors at once; only
    the cheap coarse sweep is serial. Below: the pendulum on $[0, 10]$,
    $N = 10$ slices, $\mathcal G$ = one RK4 step per slice,
    $\mathcal F$ = 100 RK4 steps per slice.
    """),
            pr_K,
        ]
    )
    return (pr_K,)


@app.cell(hide_code=True)
def _(PALETTE, mo, np, ode, plt, pr_K, ti, viz):
    def _pend(t, y):
        return np.array([y[1], -np.sin(y[0])])

    def _prop(steps):
        def _p(y, t0, t1):
            return ode.integrate(
                ode.explicit_rk(ode.RK4), _pend, (t0, t1), y, (t1 - t0) / steps
            )[1][-1]

        return _p

    _N, _K = 10, 6
    _T, _U = ti.parareal(_prop(1), _prop(100), (0, 10), [2.0, 0.0], _N, _K)
    _serial = [np.array([2.0, 0.0])]
    for _n in range(_N):
        _serial.append(_prop(100)(_serial[-1], _T[_n], _T[_n + 1]))
    _serial = np.array(_serial)
    _errs = [np.max(np.abs(_U[k] - _serial)) for k in range(_K + 1)]
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _ax1.plot(
        _T,
        _serial[:, 0],
        "-",
        color=viz.COLORS["truth"],
        lw=2.5,
        label="serial fine solution",
    )
    for _k in range(pr_K.value + 1):
        _ax1.plot(
            _T,
            _U[_k, :, 0],
            "o--",
            color=PALETTE[_k % len(PALETTE)],
            markersize=4,
            label=f"k = {_k}",
        )
    _ax1.set(
        xlabel="t", ylabel="angle", title="Parareal iterates at the slice boundaries"
    )
    _ax1.legend(fontsize=7, ncol=2)
    _ax2.semilogy(
        range(_K + 1), np.maximum(_errs, 1e-17), "o-", color=viz.COLORS["stable"]
    )
    _ax2.set(
        xlabel="iteration k",
        ylabel="max error against serial fine",
        title="Convergence",
    )
    _fig.tight_layout()
    _ratio = 1 / 100
    _sp = [ti.parareal_speedup(_N, k, _ratio) for k in range(1, _K + 1)]
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Error after {pr_K.value} iteration(s): {_errs[pr_K.value]:.1e}. Model
    speedup on {_N} processors (coarse/fine cost ratio 1/100):
    {", ".join(f"K = {k}: {s:.1f}" for k, s in enumerate(_sp, start=1))}.

    **What to notice:** after $k$ iterations the first $k$ slices are exact
    (they equal the serial fine solution), so $K = N$ iterations give the
    serial result with no gain at all. The method only pays if it converges
    in $K \ll N$ iterations; then the speedup is about $N/K$, bounded by
    the cost of the serial coarse sweeps. Parallel efficiency is modest by
    design: Parareal is for the moment when space has no more parallelism
    to give (chapter 3.4's strong-scaling limit).
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(inspect, mo, ti, wv):
    _funcs = [
        ti.bdf,
        ti.root_condition,
        ti.irk_solve,
        ti.etd2,
        wv._leapfrog,
        ti.parareal,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 8. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part2/ch14_time_integration/`) and tested in
    `tests/part2/ch14_time_integration/`.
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
    ## 9. Three takeaways

    1. **Methods are data, and their properties are computable.** Order
       from linear conditions on $(\alpha, \beta)$, zero-stability from the
       roots of $\rho$, stability regions from the boundary locus. Dahlquist:
       an A-stable multistep method has order at most 2, BDF$k$ is useless
       for $k \ge 7$.
    2. **For stiff problems choose stability first.** Implicit methods with an
       unbounded stability region (BDF, trapezoid, Gauss, Radau IIA) take
       steps set by accuracy instead of the fastest mode; L-stability (BDF1,
       BDF2, Radau IIA) also damps fast transients, which the trapezoid and
       Gauss methods do not. Waves are the opposite case: every mode must survive,
       so the undamped explicit leapfrog at its CFL limit is the right tool,
       and a step just above the limit destroys the solution.
    3. **Treat the parts differently.** Exponential integrators solve the
       stiff linear part exactly, IMEX treats it implicitly, splitting gives
       every process its own best solver.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Connections to other chapters

    - **Chapter 5:** Runge–Kutta, stability functions, chapter 5's implicit
      Euler; **chapter 6:** the Newton iterations and the linear systems of
      every implicit step; **chapter 2.1:** the heat equation's stiffness that
      started it all, and its opposite: the wave equation of section 6 keeps
      the energy the heat equation loses.
    - **Chapter 2.3:** dispersion and dissipation are the semi-discrete view
      of the modified equation, and the CFL condition of its advection
      schemes is the same counting argument as leapfrog's
      $\nu \le 1/\sqrt{d}$; **chapter 3.4:** Parareal is parallelism in the
      time direction.
    - **Chapter 2.6:** the projection method of incompressible flow is a
      splitting (move, then project), and its turbulence solver integrates
      the viscous term exactly with an integrating factor, an exponential
      integrator. **Chapter 25 (in the follow-up project):** neural ODEs need
      the same integrators, run backwards for the adjoint.
    """)
    return


@app.cell
def _(mo):
    from numprog import exercises

    _names = exercises.names(14)
    practice_kind = mo.ui.dropdown(options=_names, value=_names[0], label="exercise")
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 11. Practice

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
        data=lambda: exercises.worksheet_pdf([14], count=6, seed=practice_new.value),
        filename="worksheet_2.2.pdf",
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
