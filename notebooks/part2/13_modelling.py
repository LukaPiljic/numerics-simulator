import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="2.4 - Modelling and Simulation",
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
    from numprog.part2.ch13_modelling import models as md

    return md, mo, ode, viz


@app.cell
def _(viz):
    import inspect

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    C = viz.COLORS
    return C, inspect, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 2.4 · Modelling and Simulation

    The other chapters assume the equations are given. Here they are not.
    **Modelling** is the step before: decide what matters, write it down as
    mathematics, simulate, compare with the world, and go round again.

    $$\begin{aligned}
    \text{question} &\;\to\; \text{assumptions} \;\to\; \text{model} \\
    &\;\to\; \text{simulation} \;\to\; \text{validation} \;\to\; \text{question}
    \end{aligned}$$

    A model is a set of assumptions you can test, and the same question can
    get very different models. How do traffic jams form? A **cellular
    automaton** treats cars as cells that hop, a **PDE** treats them as a
    density (chapter 2.3), a **queue** treats them as customers waiting at a
    light. Each answers a different part of the question.

    **In this chapter**

    - population models, and what the stability of an equilibrium says about
      their future;
    - control: a PID loop that steers a system to its set point;
    - traffic as single cars and as a density, and crowds as particles that
      push each other;
    - chance: queues, and decisions under uncertainty;
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    lv_x0 = mo.ui.slider(
        0.5, 5.0, step=0.25, value=3.0, label="prey x₀", show_value=True
    )
    lv_y0 = mo.ui.slider(0.5, 5.0, step=0.25, value=1.0, label="predators y₀",
                         show_value=True)  # fmt: skip
    lv_dt = mo.ui.slider(steps=[0.005, 0.01, 0.02, 0.05], value=0.02, label="δt",
                         show_value=True)  # fmt: skip
    mo.vstack(
        [
            mo.md(r"""
    ## 1. Population models

    **Logistic growth** $y' = r y (1 - y/K)$: exponential growth until the
    resources (capacity $K$) run out. **Predator and prey** (Lotka–Volterra):

    $$x' = a x - b x y, \qquad y' = c x y - d y.$$

    Hares grow on their own and are eaten; foxes starve on their own and grow
    by eating. The populations cycle forever around the equilibrium
    $(d/c, a/b)$, and the quantity

    $$V = c x - d \ln x + b y - a \ln y$$

    is constant along every orbit. Choose a start, and compare explicit Euler
    with a symplectic splitting (the Störmer–Verlet idea of the
    [chapter 5 bonus](https://lukapiljic.github.io/numerics-explorer/05_bonus_odes/)
    applied to $\ln x, \ln y$), $a = 1, b = c = 0.5, d = 1$.
    """),
            mo.hstack([lv_x0, lv_y0, lv_dt], justify="start", gap=2),
        ]
    )
    return lv_dt, lv_x0, lv_y0


@app.cell(hide_code=True)
def _(C, lv_dt, lv_x0, lv_y0, md, mo, np, ode, plt):
    _a, _b, _c, _d = 1.0, 0.5, 0.5, 1.0
    _z0 = [lv_x0.value, lv_y0.value]
    _T = 30.0
    _n = int(round(_T / lv_dt.value))
    _f = md.lotka_volterra(_a, _b, _c, _d)
    _, _Ye = ode.integrate(ode.explicit_rk(ode.EULER), _f, (0, _T), _z0, lv_dt.value)
    _Ys = md.lv_symplectic(_z0, _a, _b, _c, _d, lv_dt.value, _n)
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(10, 4))
    _a1.plot(_Ye[:, 0], _Ye[:, 1], color=C["euler"], lw=1, label="explicit Euler")
    _a1.plot(_Ys[:, 0], _Ys[:, 1], color=C["rk4"], lw=1.5, label="symplectic")
    _a1.plot([_d / _c], [_a / _b], "+", color=C["ghia"], ms=12)
    _a1.set(xlabel="prey x", ylabel="predators y", title=f"phase plane, t ≤ {_T:.0f}")
    _a1.legend(fontsize=8)
    _t = np.arange(_n + 1) * lv_dt.value
    _V0 = md.lv_invariant(np.array(_z0), _a, _b, _c, _d)
    _a2.plot(_t, md.lv_invariant(_Ye, _a, _b, _c, _d) - _V0, color=C["euler"])
    _a2.plot(_t, md.lv_invariant(_Ys, _a, _b, _c, _d) - _V0, color=C["rk4"])
    _a2.set(xlabel="t", ylabel="V(t) − V(0)", title="the invariant")
    _fig.tight_layout()
    _de = float(md.lv_invariant(_Ye[-1], _a, _b, _c, _d) - _V0)
    _ds = float(np.abs(md.lv_invariant(_Ys, _a, _b, _c, _d) - _V0).max())
    if _z0 == [_d / _c, _a / _b]:
        _note = """
    **What to notice:** this start is the equilibrium itself: nothing changes,
    and both methods stay there. Move a slider to see the cycles.
    """
    else:
        _note = f"""
    **What to notice:** explicit Euler spirals outwards: its invariant grows
    by {_de:.3f} by $t = {_T:.0f}$, as if the ecosystem gained energy every
    step, and the populations swing ever wider. The symplectic scheme keeps
    $V$ within {_ds:.1e} and the orbit closed. A model's qualitative
    behaviour (cycles, not spirals) can be destroyed by the numerics; the
    integrator has to respect the structure the model has.
    """
    mo.vstack([_fig, mo.md(_note)])
    return


@app.cell(hide_code=True)
def _(md, mo, np):
    _lv = md.lotka_volterra(1.0, 0.5, 0.5, 1.0)
    _sir = md.sir(0.3, 0.1)
    _rows = []
    for _name, _f, _y in (
        ("Lotka–Volterra, coexistence (2, 2)", _lv, [2.0, 2.0]),
        ("Lotka–Volterra, extinction (0, 0)", _lv, [0.0, 0.0]),
    ):
        _kind, _eig = md.classify_equilibrium(md.linearize(_f, _y))
        _ev = ", ".join(f"{e.real:+.2f}{e.imag:+.2f}i" for e in _eig)
        _rows.append(f"| {_name} | {_ev} | {_kind} |")
    _lam = md.linearize(md.logistic(1.0, 5.0), [5.0])[0, 0]
    _rows.append(
        f"| logistic ($r = 1$, $K = 5$) at $y = 5$ | {_lam:+.2f} "
        "| stable (one equation, one eigenvalue) |"
    )
    _J = md.linearize(lambda t, z: _sir(t, np.array([z[0], z[1], 0.0]))[:2], [1.0, 0.0])
    _ev = np.sort(np.linalg.eigvals(_J).real)
    mo.md(
        r"""
    ## 2. Stability of equilibria

    Where nothing changes, $f(y^*) = 0$. Whether the system returns after a
    small push is decided by the Jacobian $J = f'(y^*)$, as long as no
    eigenvalue of $J$ has zero real part: near $y^*$ the deviation obeys
    $e' = J e$ to first order, so the eigenvalues (chapter 7) tell the story.
    $J$ comes from chapter 5's `numerical_jacobian`. In the plane, trace and
    determinant are enough (`classify_equilibrium`).

    | equilibrium | eigenvalues of $J$ | type |
    |---|---|---|
    """
        + "\n".join(_rows)
        + f"""

    **What to notice:** coexistence of hares and foxes is a **centre**
    (purely imaginary eigenvalues). Here the linear model alone does not
    decide; the invariant $V$ of section 1 shows that the orbits are closed.
    It is a model on the edge, which a small change of assumptions tips
    either way. The empty ecosystem is a **saddle** (hares alone would grow,
    foxes alone die).

    For the epidemic, the disease-free state with everybody susceptible has
    eigenvalues {_ev[0]:+.2f} and {_ev[1]:+.2f} (in $S, I$):
    the positive one, $\\beta - \\gamma$, is why an epidemic with
    $R_0 = \\beta/\\gamma = 3$ takes off. (One eigenvalue with positive real
    part is enough for instability, even next to a zero one.)
    """
    )
    return


@app.cell(hide_code=True)
def _(md, mo, np, plt, viz):
    _lv = md.lotka_volterra(1.0, 0.5, 0.5, 1.0)

    def _limited(t, y):  # hares on limited food: at most 8 without foxes
        return _lv(t, y) - np.array([y[0] ** 2 / 8, 0 * y[1]])

    _fig, _axes = plt.subplots(1, 3, figsize=(10, 3.5))
    for _ax, _f, _eq, _r, _name, _c in (
        (_axes[0], _lv, (0.0, 0.0), 0.5, "both extinct", viz.ORANGE),
        (_axes[1], _lv, (2.0, 2.0), 1.6, "coexistence", viz.BLUE),
        (_axes[2], _limited, (2.0, 1.5), 1.4, "limited food", viz.AQUA),
    ):
        _gx = np.linspace(_eq[0] - _r, _eq[0] + _r, 25)
        _gy = np.linspace(_eq[1] - _r, _eq[1] + _r, 25)
        _X, _Y = np.meshgrid(_gx, _gy)
        _U, _V = _f(0.0, np.array([_X.ravel(), _Y.ravel()])).reshape(2, 25, 25)
        _ax.streamplot(_gx, _gy, _U, _V, color=_c, density=0.75, linewidth=1.2)
        _ax.plot(*_eq, "o", color=viz.TEXT, ms=7, zorder=5)
        _kind, _ = md.classify_equilibrium(md.linearize(_f, _eq))
        _ax.set(title=f"{_name}: {_kind}", xlabel="hares", aspect="equal")
    _axes[0].set_ylabel("foxes")
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(r"""
    The flow around three equilibria (the dots). The third panel is the small
    change of assumptions: hares whose food is limited turn the closed
    cycles into a spiral that settles.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Control: closing the loop

    A model can also be used to *steer*. A PID controller measures the error
    $e = r - y$ between set point and output and acts with

    $$u = K_p\, e + K_i \int e\,dt + K_d\, \dot e .$$
    """)
    return


@app.cell(hide_code=True)
def _(plt, viz):
    _fig, _ax = plt.subplots(figsize=(8.5, 2.3))
    viz.sketch(_ax, equal=False)
    _ax.set(xlim=(-0.2, 10.2), ylim=(-1.35, 0.85))
    for _x, _w, _t, _c in (
        (3.0, 2.2, "PID controller", viz.BLUE),
        (6.7, 1.7, "plant", viz.AQUA),
    ):
        _ax.add_patch(
            plt.Rectangle((_x, -0.45), _w, 0.9, fc=viz.COLORS["shade"], ec=_c, lw=2)
        )
        _ax.text(_x + _w / 2, 0, _t, ha="center", va="center")
    _ax.plot(
        1.5, 0, "o", ms=22, mfc=viz.COLORS["shade"], mec=viz.TEXT_SECONDARY, mew=1.5
    )
    _ax.text(1.5, 0, "−", ha="center", va="center_baseline", fontsize=14)
    for _a, _b in (
        ((0, 0), (1.24, 0)),
        ((1.76, 0), (3, 0)),
        ((5.2, 0), (6.7, 0)),
        ((8.4, 0), (10.1, 0)),
        ((1.5, -1.05), (1.5, -0.36)),
    ):
        viz.arrow(_ax, _a, _b)
    _ax.plot([9.2, 9.2, 1.5], [0, -1.05, -1.05], color=viz.TEXT_SECONDARY, lw=1.8)
    for _x, _y, _t in (
        (0.55, 0.2, "set point r"),
        (2.38, 0.2, "error e"),
        (5.95, 0.2, "action u"),
        (9.3, 0.2, "output y"),
        (5.3, -0.93, "measured and fed back"),
    ):
        _ax.text(_x, _y, _t, ha="center", color=viz.TEXT_SECONDARY)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    pid_kp = mo.ui.slider(0.0, 10.0, step=0.5, value=4.0, label="Kp", show_value=True)
    pid_ki = mo.ui.slider(0.0, 5.0, step=0.25, value=0.0, label="Ki", show_value=True)
    pid_kd = mo.ui.slider(0.0, 2.0, step=0.1, value=0.0, label="Kd", show_value=True)
    mo.vstack(
        [
            mo.md(r"""
    The plant is a damped oscillator,

    $$y'' + 2\zeta\omega\, y' + \omega^2 y = \omega^2 u
    \qquad (\zeta = 0.2,\ \omega = 2),$$

    think of a suspension or a thermostat with inertia. Start with pure P
    control, then add I and D.
    """),
            mo.hstack([pid_kp, pid_ki, pid_kd], justify="start", gap=2),
        ]
    )
    return pid_kd, pid_ki, pid_kp


@app.cell(hide_code=True)
def _(C, md, mo, pid_kd, pid_ki, pid_kp, plt):
    _r = md.pid_simulate(pid_kp.value, pid_ki.value, pid_kd.value, plant="second", T=15)
    _fig, _ax = plt.subplots(figsize=(8, 3.4))
    _ax.axhline(1, color=C["reference"], ls="--", lw=1, label="set point")
    _ax.plot(_r.t, _r.y, color=C["simulation"], label="output y")
    _gains = f"Kp = {pid_kp.value}, Ki = {pid_ki.value}, Kd = {pid_kd.value}"
    _ax.set(xlabel="t", ylabel="y", ylim=(-0.2, 2.0), title=_gains)
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _ss = _r.y[-1]
    _st = _r.settling_time()
    _p = pid_kp.value
    _offset = (
        "(the steady-state error of pure P control is "
        f"$1/(1 + K_p) = {1 / (1 + _p):.3f}$; only an integral term removes it)"
        if pid_ki.value == 0 and _p > 0
        else ""
    )
    _over = 100 * _r.overshoot()
    _peak = (
        f"with a peak {_over:.1f} % above the set point"
        if _over > 0
        else "and never exceeds the set point"
    )
    _settle = (
        f"settles within 2 % after t = {_st:.1f}"
        if _st < 15
        else "has not settled within 2 % by t = 15"
    )
    mo.vstack(
        [
            _fig,
            mo.md(f"""
    **What to notice:** the output ends at {_ss:.3f} {_offset}
    {_peak}; it {_settle}.

    Without the integral term, raising $K_p$ makes the loop faster and more
    oscillatory. $K_i$ removes the offset but adds overshoot, and too much of
    it makes the loop unstable: this plant settles only for

    $$\\begin{{aligned}}
    K_i &< (2\\zeta\\omega + \\omega^2 K_d)(1 + K_p) \\\\
    &= (0.8 + 4 K_d)(1 + K_p).
    \\end{{aligned}}$$

    $K_d$ damps. Tuning is a trade-off, and the model is what lets you explore
    it without breaking the real system.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    ns_density = mo.ui.slider(0.05, 0.6, step=0.05, value=0.25, label="density",
                              show_value=True)  # fmt: skip
    ns_p = mo.ui.slider(0.0, 0.5, step=0.05, value=0.25, label="dawdling p",
                        show_value=True)  # fmt: skip
    mo.vstack(
        [
            mo.md(r"""
    ## 4. Traffic, microscopic: a cellular automaton

    The Nagel–Schreckenberg model: a ring road of cells, each empty or holding
    one car with speed 0–5. Every step all cars accelerate by one, brake to
    the gap ahead, **dawdle** (slow down by one with probability $p$) and
    move. Four rules, no differential equation, and yet it produces jams
    that appear out of nowhere.
    """),
            mo.hstack([ns_density, ns_p], justify="start", gap=2),
        ]
    )
    return ns_density, ns_p


@app.cell(hide_code=True)
def _(C, md, mo, np, ns_density, ns_p, plt):
    _run = md.nagel_schreckenberg(300, ns_density.value, 5, ns_p.value, 300, rng=2)
    _rho = np.linspace(0.02, 0.8, 20)
    _fd = md.fundamental_diagram(_rho, L=300, p_slow=ns_p.value, steps=200,
                                 warmup=150, rng=3)  # fmt: skip
    _img = np.where(_run.speeds >= 0, _run.speeds, np.nan)
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    _a1.imshow(_img[100:], aspect="auto", cmap="RdYlGn", vmin=0, vmax=5,
               interpolation="nearest")  # fmt: skip
    _a1.set(xlabel="position (cells)", ylabel="time step",
            title="space-time (time runs down): red = stopped")  # fmt: skip
    _a2.plot(_rho, _fd, "o-", color=C["simulation"], label="automaton")
    _a2.plot(_rho, np.minimum(5 * _rho, 1 - _rho), ":", color=C["reference"],
             label="no dawdling: min(5ρ, 1 − ρ)")  # fmt: skip
    _a2.axvline(ns_density.value, color=C["selected"], lw=1)
    _a2.set(xlabel="density ρ (cars per cell)", ylabel="flux (cars per step)",
            title="fundamental diagram")  # fmt: skip
    _a2.legend(fontsize=8)
    _fig.tight_layout()
    _imax = int(np.argmax(_fd))
    _jams = (
        "but the red stripes (jams) move **left**, against the traffic, as on "
        "a real motorway."
        if (_run.speeds[100:] == 0).any()
        else "and at these settings no car ever stops, so there are no red "
        "stripes. Raise the density to see jams."
    )
    mo.vstack(
        [
            _fig,
            mo.md(f"""
    **What to notice:** in the space-time diagram cars move right,
    {_jams}

    The flux grows with the density only up to about
    $\\rho \\approx {_rho[_imax]:.2f}$ (here {_fd[_imax]:.3f} cars per step), then
    falls: past that point more cars mean less throughput. Dawdling lowers
    the maximum and moves it to lower density; with $p = 0$ the automaton
    follows the dotted triangle exactly.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(C, md, mo, np, plt):
    _N = 400
    _x = (np.arange(_N) + 0.5) / _N
    _rho0 = 0.25 + 0.6 * np.exp(-300 * (_x - 0.3) ** 2)
    _times = np.linspace(0, 1.2, 61)
    _res = md.lwr_simulate(_rho0, 1.0, _times)
    _turn = _times[np.argmax(_res.U.max(axis=1) < 1 - _rho0.min())]
    _fig, _ax = plt.subplots(figsize=(8, 3.6))
    _im = _ax.imshow(_res.U, aspect="auto", origin="lower", cmap="RdYlGn_r",
                     extent=(0, 1, 0, _times[-1]), vmin=0, vmax=0.9)  # fmt: skip
    _fig.colorbar(_im, ax=_ax, label="density ρ")
    _ax.set(
        xlabel="position", ylabel="time", title="LWR: a dense platoon on a ring road"
    )
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ## 5. Traffic, macroscopic: the same road as a PDE

    Forget the individual cars and keep their density $\rho(x, t)$. Cars are
    conserved, and if speed falls linearly with density,

    $$\rho_t + \bigl(\rho(1 - \rho)\bigr)_x = 0 .$$

    This is the LWR model, solved with chapter 2.3's Godunov scheme. It is
    deterministic and continuous, so it cannot dawdle; but it explains the jam
    fronts as shocks.
    """),
            _fig,
            mo.md(rf"""
    **What to notice:** the dense platoon (red) sharpens at its back into a
    shock, where fast cars from behind hit the jam, and fans out at its
    front, where cars leave it. The shock has speed $1 - \rho_L - \rho_R$,
    here $0.75 - \rho_R$ with $\rho_R$ the density in the jam. It creeps
    backwards, like the jams of the automaton, only while the jam is denser
    than 0.75 (up to $t \approx {_turn:.1f}$). Then the jam has thinned out,
    and its back edge moves forward with the traffic.

    The automaton adds what the PDE averages away (jams appearing
    spontaneously in uniform traffic), the PDE adds what the automaton hides
    in noise (the exact speed of the jam front from the flux).
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(inspect, md, mo):
    _p = md.SocialForceParams()
    _room = inspect.signature(md.evacuation).parameters
    _rw, _rh = _room["width"].default, _room["height"].default
    mo.md(rf"""
    ## 6. Crowds: pedestrians as particles

    A room empties through one door. How long does it take, and how much
    does a wider door help? Traffic needed a lane; people move in the plane
    and push each other, so the **social force model** (Helbing) treats them
    as particles, the way chapter 3.2 treats atoms. Pedestrian $i$ of mass
    $m$ wants to walk at speed $v_0$ towards its goal (direction $e_i$) and
    adapts its velocity within a relaxation time $\tau$; everybody else and
    every wall push it away:

    $$\begin{{aligned}}
    m \frac{{dv_i}}{{dt}} &= m\,\frac{{v_0 e_i - v_i}}{{\tau}}
    \;+\; \sum_{{j \ne i}} f_{{ij}} + \sum_W f_{{iW}}, \\
    f_{{ij}} &= A\, e^{{(r_i + r_j - d_{{ij}})/B}}\, n_{{ij}} + \text{{contact}}.
    \end{{aligned}}$$

    The exponential is personal space (strength $A$, range $B$, $d_{{ij}}$
    the distance of the centres, $n_{{ij}}$ the unit vector from $j$ to
    $i$); once two bodies touch, a stiff body force and sliding friction
    act as well. Here $v_0 = {_p.v0}$ m/s, $\tau = {_p.tau}$ s,
    $A = {_p.A:.0f}$ N and $B = {_p.B}$ m. The positions and velocities are
    integrated with chapter 5's RK4.

    The contact forces are stiff and would limit the time step in a crowd
    that is pressed together. At this walking speed the repulsion keeps the
    bodies in the runs below from touching. Everybody heads for the nearest
    point of the door in a {_rw:g} m × {_rh:g} m room.
    """)
    return


@app.cell(hide_code=True)
def _(md, viz):
    # one run per door width, computed once; the sliders only look them up
    crowd_n = 12 if viz.fast_mode() else 20
    crowd_doors = [1.0, 1.2, 1.6] if viz.fast_mode() else [1.2, 1.6, 2.4]
    crowd_runs = {
        _w: md.evacuation(crowd_n, _w, rng=0, t_max=80.0, record_every=5)
        for _w in crowd_doors
    }
    return crowd_doors, crowd_n, crowd_runs


@app.cell
def _(crowd_doors, mo):
    crowd_door = mo.ui.slider(
        steps=crowd_doors, value=crowd_doors[1], label="door width [m]",
        show_value=True,
    )  # fmt: skip
    crowd_frac = mo.ui.slider(
        0, 100, step=5, value=30, label="time, % of the evacuation", show_value=True
    )
    return crowd_door, crowd_frac


@app.cell(hide_code=True)
def _(C, crowd_door, crowd_doors, crowd_frac, crowd_n, crowd_runs, mo, np, plt, viz):
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Circle

    _w = crowd_door.value
    _run = crowd_runs[_w]
    _T = _run.evacuation_time if _run.finished else float(_run.t[-1])
    _k = min(int(np.searchsorted(_run.t, crowd_frac.value / 100 * _T)), len(_run.t) - 1)
    _on = _run.active[_k]
    _fig, (_a1, _a2) = plt.subplots(
        1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    for (_x0, _y0), (_x1, _y1) in _run.walls:
        _a1.plot([_x0, _x1], [_y0, _y1], color=viz.TEXT, lw=3, solid_capstyle="round")
    _a1.add_collection(
        PatchCollection(
            [
                Circle(_c, _r)
                for _c, _r in zip(_run.x[_k][_on], _run.radii[_on], strict=True)
            ],
            facecolor=C["simulation"],
            edgecolor=viz.SURFACE,
            linewidth=0.8,
        )
    )
    _a1.set(xlim=(-0.3, 7.3), ylim=(-0.3, 6.3), xlabel="x [m]", ylabel="y [m]")
    _a1.set_aspect("equal")
    _a1.set_title(f"t = {_run.t[_k]:.1f} s, {int(_on.sum())} of {crowd_n} inside")

    # runs that did not empty the room by t_max have evacuation_time = inf:
    # they are left out of the curve, the guide and the ratios
    _done = [_d for _d in crowd_doors if crowd_runs[_d].finished]
    _ws = np.array(_done)
    _Ts = np.array([crowd_runs[_d].evacuation_time for _d in _done])
    if len(_done) >= 2:
        _fine = np.linspace(_ws[0], _ws[-1], 100)
        _a2.plot(_fine, _Ts[-1] * _ws[-1] / _fine, ":", color=C["guide"],
                 label="widest door's time × (its width / w)")  # fmt: skip
    _a2.plot(_ws, _Ts, "o-", color=C["simulation"], label=f"{crowd_n} pedestrians")
    if _run.finished:
        _a2.plot([_w], [_run.evacuation_time], "o", color=C["selected"], ms=10,
                 markeredgecolor=viz.SURFACE, markeredgewidth=2, zorder=5)  # fmt: skip
    _a2.set(xlabel="door width w [m]", ylabel="evacuation time [s]",
            title="evacuation time over door width")  # fmt: skip
    _a2.legend(fontsize=8)
    _fig.tight_layout()

    if _run.finished:
        _now = (
            f"With a {_w:g} m door the last of {crowd_n} pedestrians is out after "
            f"{_run.evacuation_time:.1f} s, a flow of "
            f"{crowd_n / (_run.evacuation_time * _w):.2f}"
            " people per second and metre of door."
        )
        _readout = f"{_run.evacuation_time:.1f} s"
    else:
        _now = (
            f"With a {_w:g} m door the room has not emptied by "
            f"t = {_run.t[-1]:.0f} s: the crowd is stuck at the door."
        )
        _readout = f"> {_run.t[-1]:.0f} s"
    if len(_done) >= 2:
        _flow = crowd_n / (_Ts * _ws)  # pedestrians per second and metre of door
        _guide0 = _Ts[-1] * _ws[-1] / _ws[0]
        _cmp = "above" if _Ts[0] > _guide0 else "below"
        _faster = (
            f"{_Ts[0] / _Ts[-1]:.1f} times faster" if _Ts[0] > _Ts[-1] else "no faster"
        )
        _sweep = f"""In these runs (one random start, the same for every width)
    the door from {_ws[0]:g} m to {_ws[-1]:g} m is
    {_ws[-1] / _ws[0]:.1f} times wider and the evacuation {_faster}; the
    flow per metre of door goes from {_flow[0]:.2f} to {_flow[-1]:.2f}
    people/(s m). The dotted guide assumes the widest door's time simply
    scales with $1/w$; the narrowest door's time, {_Ts[0]:.0f} s, lies
    {_cmp} its {_guide0:.0f} s."""
    else:
        _sweep = """Too few of the runs emptied the room to compare door
    widths."""
    _left = len(crowd_doors) - len(_done)
    if _left:
        _sweep += f""" {_left} of the {len(crowd_doors)} widths did not empty
    the room in time and are left out of the curve."""
    viz.experiment(
        [crowd_door, crowd_frac],
        _fig,
        mo.md(f"""
    {_now}

    Step through the time slider: the crowd presses into a half ring
    around the door, and the people in front block each other in short-lived
    arches, while those at the back cannot walk at their desired speed.

    {_sweep}

    One seed is one sample, not a law; the tests check only that more
    pedestrians take longer on average over two seeds.
    """),
        readout=("evacuation time", _readout),
    )
    return


@app.cell(hide_code=True)
def _(C, md, mo, np, plt):
    _rhos = np.array([0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9])
    _sim = [md.mm1_simulate(r, 1.0, 20000, rng=int(100 * r)).L for r in _rhos]
    _fine = np.linspace(0.05, 0.92, 100)
    _fig, _ax = plt.subplots(figsize=(8, 3.6))
    _ax.plot(_fine, _fine / (1 - _fine), color=C["reference"], label="theory ρ/(1 − ρ)")
    _ax.plot(
        _rhos,
        _sim,
        "o",
        color=C["simulation"],
        label="event simulation, 20,000 customers",
    )
    _ax.set(xlabel="utilisation ρ = λ/μ", ylabel="mean number in system L",
            title="the M/M/1 queue")  # fmt: skip
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ## 7. Discrete-event simulation: queues

    Customers arrive at random (Poisson, rate $\lambda$) at one counter
    with random service times (exponential, rate $\mu$): the M/M/1 queue.
    A **discrete-event simulation** keeps a heap of future events (the
    next arrival, the next departure) and jumps from one to the next;
    between events nothing happens, so nothing is computed. Queueing
    theory predicts the mean number in the system,

    $$L = \frac{\rho}{1 - \rho} \qquad\text{with}\qquad
    \rho = \frac{\lambda}{\mu},$$

    and Little's law $L = \lambda W$ gives the mean time in the system.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** at moderate load simulation and theory agree closely
    (at $\\rho = 0.5$: {_sim[2]:.2f} against 1). Near saturation a single run
    of 20,000 customers still scatters: at $\\rho = 0.9$ it gives
    {_sim[-1]:.1f} against {0.9 / 0.1:.0f}, because long busy periods make the
    samples strongly correlated, so the closer to 1, the longer one has to
    simulate (the tests average eight independent runs at $\\rho = 0.6$ and
    allow three standard errors plus 0.05).

    And the curve explodes as $\\rho \\to 1$: a counter busy 90 % of the time
    has on average nine customers, at 95 % nineteen. This is why systems that
    run near full utilisation (servers, hospitals, roads) suddenly have
    queues; the last few percent of capacity are the expensive ones.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    dec_p = mo.ui.slider(
        0.0, 1.0, step=0.05, value=0.5, label="P(boom)", show_value=True
    )
    dec_p
    return (dec_p,)


@app.cell(hide_code=True)
def _(dec_p, md, mo, np, plt, viz):
    _payoff = np.array([[100, 20, -50], [60, 40, 10], [30, 30, 30]])
    _names = ["build a big plant", "build a small plant", "rent capacity"]
    _q = np.array([dec_p.value, (1 - dec_p.value) * 0.6, (1 - dec_p.value) * 0.4])
    _a, _ev = md.expected_value_decision(_payoff, _q)
    _b, _R = md.minimax_regret(_payoff)
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 2.9))
    for _ax, _M, _side, _best, _cmap, _title, _last in (
        (_axes[0], _payoff, _ev, _a, "RdBu", "payoff", "expected"),
        (_axes[1], _R, _R.max(axis=1), _b, "Reds", "regret", "worst"),
    ):
        _top = np.abs(_M).max()
        _lo = -_top if _cmap == "RdBu" else 0
        _ax.imshow(
            _M,
            cmap=_cmap,
            vmin=_lo,
            vmax=_top,
            alpha=0.35 * np.abs(_M) / _top,
            aspect="auto",
        )
        viz.sketch(_ax, equal=False)
        _ax.set_xlim(-0.5, 3.6)
        for _i in range(3):
            for _j in range(3):
                _ax.text(
                    _j,
                    _i,
                    f"{_M[_i, _j]:.0f}".replace("-", "−"),
                    ha="center",
                    va="center",
                )
            _on = _i == _best
            _ax.text(
                3.05,
                _i,
                f"{_side[_i]:.0f}".replace("-", "−"),
                ha="center",
                va="center",
                weight="bold" if _on else "normal",
                color=viz.BLUE if _on else viz.TEXT,
            )
        _ax.add_patch(
            plt.Rectangle(
                (-0.48, _best - 0.48), 4.03, 0.96, fill=False, ec=viz.BLUE, lw=2.5
            )
        )
        _ax.set_title(_title)
        _ax.set_xticks(range(4), ["boom", "normal", "slump", _last])
        _ax.tick_params(length=0)
    _axes[0].set_yticks(range(3), _names)
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(
                r"""
    ## 8. Decisions under uncertainty

    Sometimes the model's output is a decision. A firm can build a big
    plant, a small one, or rent; demand will be a boom, normal or a slump.
    The payoff matrix is the model; the slider sets the probability of a
    boom (the rest splits 60:40 into normal and slump).
    """
            ),
            _fig,
            mo.md(f"""
    **What to notice:** the expected-value rule picks **{_names[_a]}** at
    P(boom) = {dec_p.value:.2f}, and its choice flips as the slider moves:
    it trusts the probabilities completely. **Minimax regret** needs no
    probabilities at all: it minimises the worst "if only I had known"
    (regret = best payoff in that state minus mine) and always picks
    **{_names[_b]}**. Which rule is right is not a mathematical question;
    it depends on how much you believe your probabilities, another modelling
    assumption to make explicit.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(inspect, md, mo):
    _funcs = [
        md.nagel_schreckenberg,
        md.mm1_simulate,
        md.classify_equilibrium,
        md.pid_simulate,
        md.social_force_accel,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 9. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part2/ch13_modelling/`) and tested in
    `tests/part2/ch13_modelling/`.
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

    1. **A model is a set of testable assumptions**, not a truth. Different
       models of the same system (automaton, PDE, queue) answer different
       questions; choose by the question.
    2. **Equilibria and their stability** are the first thing to compute:
       the eigenvalues of the Jacobian say whether a model returns, spirals
       or escapes, unless their real part is zero: a centre is a warning that
       the model is fragile.
    3. **The numerics must respect the model's structure.** Euler turns
       Lotka–Volterra cycles into spirals; a symplectic method keeps them.

    ## 11. Connections

    Chapter 5 (ODE solvers, Jacobians; RK4 moves the crowd) and its
    [bonus](https://lukapiljic.github.io/numerics-explorer/05_bonus_odes/) (symplectic
    methods), chapter 7
    (eigenvalues), chapter 3.2 (particles with pair forces, as in the crowd
    model), chapter 2.3 (LWR traffic with finite volumes), chapter 2.2
    (stiff and split models), and in the follow-up project chapter 21
    (stochastic simulation and its error bars).
    """)
    return


@app.cell
def _(mo):
    from numprog import exercises

    _names = exercises.names(13)
    practice_kind = mo.ui.dropdown(options=_names, value=_names[0], label="exercise")
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 12. Practice

    The type of an equilibrium from its Jacobian, and the metrics of an
    M/M/1 queue with Little's law.
    "Printable worksheet" downloads six exercises as a PDF, with the solutions
    on separate pages.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # a cell of its own: marimo refuses to read practice_new.value on the click
    # if the button is made in the cell that makes practice_new
    practice_sheet = mo.download(
        data=lambda: exercises.worksheet_pdf([13], count=6, seed=practice_new.value),
        filename="worksheet_2.4.pdf",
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
