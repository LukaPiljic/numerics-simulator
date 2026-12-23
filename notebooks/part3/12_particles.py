import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="3.2 - Particles",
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
    from numprog.part3.ch12_particles import particles as pt
    from numprog.part3.ch12_particles import pic

    return mo, pic, pt, viz


@app.cell
def _(viz):
    import inspect
    import time

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    C = viz.COLORS
    FAST = viz.fast_mode()
    return C, FAST, inspect, np, plt, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 3.2 · Particles: Molecular Dynamics and N-Body

    Atoms in a liquid, stars in a galaxy, grains in a powder: many simulations
    are just particles that push and pull each other, integrated with
    Newton's law $\ddot x_i = F_i / m_i$. With $N$ particles there are
    $N(N-1)/2$ pairs. Each pair force costs a handful of flops, so the
    physics is cheap; the **number of pairs** is the problem.

    **In this chapter**

    - short-range forces: linked cells and Verlet lists find the few pairs
      that matter, without changing the answer;
    - why molecular dynamics uses the Verlet integrator: the energy over a
      long run;
    - long-range forces: the Barnes–Hut tree, with an error you control;
    - particles that stand for a fluid (SPH) or a plasma (particle-in-cell);
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live. Units are
    reduced Lennard-Jones units ($\sigma = \varepsilon = m = k_B = 1$).*
    """)
    return


@app.cell(hide_code=True)
def _(C, mo, np, plt, pt):
    _r = np.linspace(0.92, 3.0, 400)
    _fig, _ax = plt.subplots(figsize=(8, 3.4))
    _ax.plot(
        _r, pt.lj_potential(_r), color=C["simulation"], label="U(r), cut and shifted"
    )
    _ax.plot(_r, pt.lj_pair_force(_r) / 10, color=C["les"], label="F(r) / 10")
    _ax.axvline(pt.RC, color=C["reference"], ls="--", lw=1)
    _ax.axvline(2 ** (1 / 6), color=C["reference"], ls=":", lw=1)
    _ax.axhline(0, color=C["reference"], lw=0.8)
    _ax.text(pt.RC + 0.03, 0.6, "cut-off r_c = 2.5", fontsize=8)
    _ax.set(xlabel="distance r", ylim=(-1.3, 1.5), title="the Lennard-Jones pair")
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ## 1. Short-range forces: Lennard-Jones

    Noble-gas atoms repel strongly when their electron clouds overlap and
    attract weakly at a distance:

    $$U(r) = 4\left(r^{-12} - r^{-6}\right),\qquad
    F(r) = -U'(r) = 24\,(2 r^{-13} - r^{-7}).$$

    At $r_c = 2.5$ the potential is down to 1.6 % of the well depth, so it is
    cut off there (and $U$ shifted to stay continuous). Now every atom only
    feels the neighbours within $r_c$, a fixed number at fixed density,
    however many atoms there are. The naive double loop still *checks* all
    $N^2$ pairs.
    """),
            _fig,
        ]
    )
    return


@app.cell(hide_code=True)
def _(C, mo, np, plt, pt):
    _L = 12.0
    _X = pt.lattice(10, _L) + np.random.default_rng(0).normal(0, 0.15, (100, 2))
    _X %= _L
    _cl = pt.linked_cells(_X, _L)
    _, _, _kn = pt.lennard_jones_forces_naive(_X, _L)
    _, _, _kc = pt.lennard_jones_forces_cells(_X, _L)
    _nl = pt.verlet_neighbor_list(_X, _L, skin=0.3)
    _me = 45
    _cr, _cc = divmod(int(_cl.cell[_me]), _cl.m)
    _side = _L / _cl.m
    _fig, _ax = plt.subplots(figsize=(5.2, 5.2))
    for _k in range(_cl.m + 1):
        _ax.axhline(_k * _side, color=C["reference"], lw=0.6)
        _ax.axvline(_k * _side, color=C["reference"], lw=0.6)
    for _dr in (-1, 0, 1):
        for _dc in (-1, 0, 1):
            _r0, _c0 = (_cr + _dr) % _cl.m, (_cc + _dc) % _cl.m
            _ax.add_patch(plt.Rectangle((_c0 * _side, _r0 * _side), _side, _side,
                                        color=C["simulation"], alpha=0.12))  # fmt: skip
    _ax.scatter(_X[:, 0], _X[:, 1], s=18, color=C["ghia"])
    _ax.add_patch(plt.Circle(_X[_me], pt.RC, fill=False, color=C["les"], lw=1.5))
    _ax.scatter(*_X[_me], s=40, color=C["les"], zorder=5)
    _ax.set(xlim=(0, _L), ylim=(0, _L), aspect="equal", xticks=[], yticks=[],
            title=f"{_cl.m} × {_cl.m} linked cells, cut-off circle")  # fmt: skip
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ## 2. Linked cells and Verlet lists

    Cover the box with cells of side at least $r_c$. A particle's partners
    can only sit in its own cell or the 8 around it (blue, with periodic
    wrap-around). Sorting the particles into cells is one $O(N)$ pass with a
    counting sort (our code calls a library sort, $O(N \log N)$ but fast), and
    each particle then checks a bounded number of candidates: **$O(N)$ per
    force evaluation**. Visiting each cell with only half of its neighbours
    finds every pair exactly once.

    A **Verlet neighbour list** goes further: store all pairs closer than
    $r_c + \text{skin}$ once, and reuse the list for many steps until some
    particle has moved more than skin/2.

    In NumPy the cells become one padded array of size
    $m^2 \times \text{capacity}$, so the candidate pairs of *all* cells come
    out of five array operations instead of a loop over the atoms.
    """),
            mo.hstack(
                [
                    _fig,
                    mo.md(f"""
    **Pairs checked for these 100 atoms:**

    | method | pair distances |
    |---|---|
    | all pairs | {_kn} |
    | linked cells | {_kc} |
    | Verlet list (skin 0.3) | {len(_nl.i)} |

    All three give the same forces to rounding (a test checks it). The
    cells search {_kc / _kn:.0%} of the pairs here; with 10,000 atoms at the
    same density it would be about 0.4 % (9 of $48^2$ cells), because the
    naive count grows like $N^2$ and the cell count like $N$.
    """),
                ],
                widths=[1, 1],
                align="center",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(inspect, mo, pt):
    _funcs = [
        pt.linked_cells,
        pt.lennard_jones_forces_cells,
        pt.barnes_hut_forces,
        pt.md_run,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 3. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part3/ch12_particles/`) and tested in
    `tests/part3/ch12_particles/`.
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
    md_temp = mo.ui.slider(
        steps=[0.2, 0.5, 1.0, 2.0], value=0.5, label="temperature T", show_value=True
    )
    md_thermo = mo.ui.checkbox(value=False, label="Berendsen thermostat to T")
    mo.vstack(
        [
            mo.md(r"""
    ## 4. A Lennard-Jones fluid

    100 atoms in a periodic box of side 12 (density 0.69), started on a
    lattice with random velocities at temperature $T$, integrated with
    Störmer-Verlet
    ([chapter 5 bonus](https://lukapiljic.github.io/numerics-explorer/05_bonus_odes/)),
    $\delta t = 0.004$, forces from a Verlet list built with linked cells.
    Low $T$ and the atoms freeze into clusters, high $T$ and they move as a
    dense fluid.
    """),
            mo.hstack([md_temp, md_thermo], justify="start", gap=2),
        ]
    )
    return md_temp, md_thermo


@app.cell(hide_code=True)
def _(FAST, md_temp, md_thermo, pt):
    _X = pt.lattice(10, 12.0)
    _V = pt.maxwell_velocities(100, md_temp.value, rng=1)
    md = pt.md_run(
        _X, _V, 12.0, 0.004, 300 if FAST else 1500, record_every=25,
        forces="list", thermostat=(md_temp.value, 0.2) if md_thermo.value else None,
    )  # fmt: skip
    return (md,)


@app.cell(hide_code=True)
def _(md, mo):
    md_frame = mo.ui.slider(0, len(md.t) - 1, value=len(md.t) - 1, label="frame")
    md_frame
    return (md_frame,)


@app.cell(hide_code=True)
def _(C, md, md_frame, md_thermo, mo, np, plt):
    _i = md_frame.value
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    _a1.scatter(md.positions[_i, :, 0], md.positions[_i, :, 1], s=60,
                color=C["simulation"], edgecolor="white")  # fmt: skip
    _a1.set(xlim=(0, 12), ylim=(0, 12), aspect="equal", xticks=[], yticks=[],
            title=f"t = {md.t[_i]:.1f}")  # fmt: skip
    _a2.plot(md.t, md.kinetic, color=C["les"], label="kinetic")
    _a2.plot(md.t, md.potential, color=C["simulation"], label="potential")
    _a2.plot(md.t, md.total, color=C["ghia"], label="total")
    _a2.axvline(md.t[_i], color=C["reference"], lw=0.8)
    _a2.set(xlabel="t", ylabel="energy", title="energy exchange")
    _a2.legend(fontsize=8)
    _fig.tight_layout()
    _shift = np.abs(md.total - md.total[0]).max()
    if md_thermo.value:
        _balance = (
            "and with the thermostat on, energy also flows to and from a heat "
            f"bath. The total is not conserved: it moves by up to {_shift:.1f} "
            f"from its initial value {md.total[0]:.1f}."
        )
    else:
        _balance = (
            "but the total stays put: its largest deviation is "
            f"{100 * _shift / np.abs(md.total[0]):.2f} % of the initial value."
        )
    mo.vstack(
        [
            _fig,
            mo.md(f"""
    **What to notice:** kinetic and potential energy trade places as the
    lattice rearranges, {_balance} The neighbour list was rebuilt
    {md.rebuilds} times in {md.force_calls} force evaluations.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Why molecular dynamics uses Verlet

    RK4 is fourth order, Störmer-Verlet only second. At the same cost
    (RK4 needs four force evaluations per step, so it gets a four times
    larger step), which keeps the energy better over a long run?
    """)
    return


@app.cell(hide_code=True)
def _(mo, plt, viz):
    _fig, _ax = plt.subplots(figsize=(8.5, 2.5))
    viz.sketch(_ax, equal=False)
    _ax.set(xlim=(-0.45, 3.45), ylim=(-0.75, 1.55))
    for _y, _c in ((1, viz.BLUE), (0, viz.ORANGE)):
        _ax.axhline(_y, color=viz.COLORS["faint"], lw=1, zorder=0)
    for _n in range(4):
        _ax.plot(_n, 1, "o", ms=20, color=viz.BLUE)
        _ax.text(_n, 1, f"$x_{_n}$", color="white", ha="center", va="center")
        _ax.text(_n, -0.65, f"$t_{_n}$", color=viz.TEXT_SECONDARY, ha="center")
        if _n < 3:
            viz.arrow(_ax, (_n + 0.1, 1), (_n + 0.9, 1), color=viz.BLUE)
            _ax.plot(_n + 0.5, 0, "o", ms=26, color=viz.ORANGE)
            _ax.text(
                _n + 0.5,
                0,
                rf"$v_{{{2 * _n + 1}/2}}$",
                color="white",
                ha="center",
                va="center",
            )
            _ax.plot([_n + 0.5] * 2, [0.22, 0.95], color=viz.ORANGE, ls=":", lw=1.4)
        if 0 < _n < 3:
            viz.arrow(_ax, (_n - 0.37, 0), (_n + 0.37, 0), color=viz.ORANGE)
            _ax.plot([_n] * 2, [0.05, 0.8], color=viz.BLUE, ls=":", lw=1.4)
    _ax.text(0.5, 1.2, "drift with $v$", color=viz.BLUE, ha="center")
    _ax.text(1, -0.32, "kick with $F(x_1)$", color=viz.ORANGE, ha="center")
    _ax.text(2, -0.32, "kick with $F(x_2)$", color=viz.ORANGE, ha="center")
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(r"""
    Positions live at whole steps, velocities halfway between them, and each
    moves the other. One force evaluation per step is enough, and the scheme
    reads the same backwards in time.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(C, FAST, mo, np, plt, pt):
    _X = pt.lattice(6, 7.5)
    _V = pt.maxwell_velocities(36, 0.5, rng=3)
    _h = 0.004
    _n = 1500 if FAST else 6000
    _ver = pt.md_run(_X, _V, 7.5, _h, _n, "verlet", record_every=40)
    _rk4 = pt.md_run(_X, _V, 7.5, 4 * _h, _n // 4, "rk4", record_every=10)
    _fig, _ax = plt.subplots(figsize=(8, 3.4))
    _ax.plot(
        _ver.t,
        _ver.total - _ver.total[0],
        color=C["rk4"],
        label=f"Störmer-Verlet, δt = {_h}",
    )
    _ax.plot(
        _rk4.t,
        _rk4.total - _rk4.total[0],
        color=C["euler"],
        label=f"RK4, δt = {4 * _h}",
    )
    _ax.axhline(0, color=C["reference"], lw=0.8)
    _ax.set(xlabel="t", ylabel="E(t) − E(0)",
            title=f"same cost: {_ver.force_calls} force evaluations each")  # fmt: skip
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _ev = np.abs(_ver.total - _ver.total[0]).max()
    _er = abs(_rk4.total[-1] - _rk4.total[0])
    mo.vstack(
        [
            _fig,
            mo.md(f"""
    **What to notice:** Verlet's energy error wiggles but stays within
    {_ev:.3f}; RK4's drifts steadily to {_er:.3f} at the end, and would keep
    going. Verlet is **symplectic**: for a small enough step it conserves a
    slightly perturbed energy almost exactly over very long times, so the
    true energy error stays bounded instead of accumulating.

    RK4 is more accurate per step but adds a tiny systematic error every
    step. Over the millions of steps of a real MD run, structure wins over
    order.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(C, FAST, mo, np, plt, pt, time):
    def _best(f, *a, reps=3):
        best = np.inf
        for _ in range(reps):
            t0 = time.perf_counter()
            f(*a)
            best = min(best, time.perf_counter() - t0)
        return best

    _sides = [8, 12, 16, 24, 32] if FAST else [8, 12, 16, 24, 32, 45]
    _n = np.array(_sides) ** 2
    _naive = [_best(pt.lennard_jones_forces_naive, pt.lattice(s, 1.1 * s), 1.1 * s)
              for s in _sides[:-1]]  # fmt: skip
    _cells = [_best(pt.lennard_jones_forces_cells, pt.lattice(s, 1.1 * s), 1.1 * s)
              for s in _sides]  # fmt: skip
    _rng = np.random.default_rng(0)
    _bh = [_best(pt.barnes_hut_forces, _rng.random((n, 2))) for n in _n]
    _direct = [_best(pt.gravity_forces_direct, _rng.random((n, 2))) for n in _n[:-1]]
    _fig, _ax = plt.subplots(figsize=(8, 4))
    _ax.loglog(_n[:-1], _naive, "o-", color=C["naive"], label="LJ, all pairs")
    _ax.loglog(_n, _cells, "o-", color=C["simulation"], label="LJ, linked cells")
    _ax.loglog(_n[:-1], _direct, "s--", color=C["reference"], label="gravity, direct")
    _ax.loglog(_n, _bh, "s-", color=C["les"], label="gravity, Barnes-Hut θ = 0.5")
    _ax.set(xlabel="particles N", ylabel="time per force evaluation [s]",
            title="measured live")  # fmt: skip
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _slope = {
        "naive": np.polyfit(np.log(_n[2:-1]), np.log(_naive[2:]), 1)[0],
        "cells": np.polyfit(np.log(_n[2:]), np.log(_cells[2:]), 1)[0],
        "bh": np.polyfit(np.log(_n[2:]), np.log(_bh[2:]), 1)[0],
    }
    mo.vstack(
        [
            mo.md("## 6. Cost against N"),
            _fig,
            mo.md(f"""
    **What to notice:** the fitted slopes over the larger sizes are
    {_slope["naive"]:.1f} for all pairs, {_slope["cells"]:.1f} for linked
    cells and {_slope["bh"]:.1f} for Barnes-Hut (theory: 2, 1, and
    1 plus a logarithm). At the small end the linked-cell curve is still
    flatter than its slope 1: NumPy's overhead per call dominates it. The
    crossover is where the algorithm starts to matter.

    The counted pair evaluations, which do not depend on the machine, give
    slopes of 2 and 1 within a few percent (tested).
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Long-range forces: Barnes-Hut

    Gravity never cuts off, so cells alone do not help. But a distant group
    of stars pulls almost like one star of the same total mass at its
    centre of mass. The Barnes-Hut tree (a quadtree, sorted by the Morton
    curve of chapter 3.1) stores mass and centre of mass for every cell; a
    cell of side $s$ at distance $d$ is used as one body when $s/d < \theta$,
    otherwise it is opened.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bh_theta = mo.ui.slider(
        0.2, 1.5, step=0.1, value=0.7, label="opening angle θ", show_value=True
    )
    return (bh_theta,)


@app.cell(hide_code=True)
def _(bh_theta, mo, np, plt, pt, viz):
    _rng = np.random.default_rng(5)
    _X = np.vstack(
        [
            _rng.normal((0.3, 0.3), 0.12, (45, 2)),
            _rng.normal((0.74, 0.7), 0.11, (75, 2)),
        ]
    ).clip(0.01, 0.99)
    _target = np.array([0.3, 0.3])
    _T = pt.barnes_hut_tree(_X)
    _fig, _ax = plt.subplots(figsize=(5.4, 5.4))
    viz.sketch(_ax)
    _ax.plot(*_X.T, "o", ms=3, color=viz.GRAY)
    _todo, _far, _near = [(0, 0)], 0, 0
    while _todo:
        _lev, _k = _todo.pop()
        _s = 0.5**_lev
        _com = _T.com[_lev][_k]
        _run = _T.order[_T.first[_lev][_k] : _T.last[_lev][_k]]
        _corner = np.floor(_X[_run[0]] / _s) * _s
        if _s < bh_theta.value * np.hypot(*(_com - _target)):  # one body
            _far += 1
            _ax.add_patch(
                plt.Rectangle(
                    _corner,
                    _s,
                    _s,
                    fc=viz.COLORS["class_1_region"],
                    ec=viz.BLUE,
                    lw=1,
                )
            )
            _ax.plot(*_com, "o", ms=3 + 1.6 * np.sqrt(len(_run)), color=viz.BLUE)
        elif _lev == _T.depth:  # too close even on the finest level
            _near += len(_run)
            _ax.plot(*_X[_run].T, "o", ms=4, color=viz.ORANGE)
        else:
            _kids = np.flatnonzero(_T.codes[_lev + 1] >> 2 == _T.codes[_lev][_k])
            _todo += [(_lev + 1, int(_c)) for _c in _kids]
    _ax.plot(*_target, "*", ms=16, color=viz.TEXT, mec=viz.SURFACE)
    _ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
    _ax.set_title(f"{_far} cells + {_near} bodies instead of {len(_X)}")
    _fig.tight_layout()
    viz.experiment(
        [bh_theta],
        _fig,
        mo.md("""
        The star feels every blue square as one body at its centre of mass (blue
        dot). Squares grow with the distance; only the orange neighbours are
        summed one by one. A smaller θ opens more cells.
        """),
    )
    return


@app.cell(hide_code=True)
def _(C, mo, np, plt, pt):
    _rng = np.random.default_rng(5)
    _blob = lambda c, s, n: np.clip(_rng.normal(c, s, (n, 2)), 0.001, 0.999)  # noqa: E731
    _X = np.vstack(
        [_blob(0.3, 0.07, 600), _blob(0.7, 0.05, 400), _rng.random((200, 2))]
    )
    _Fd, _kd = pt.gravity_forces_direct(_X)
    _thetas = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.4])
    _err, _work = [], []
    for _t in _thetas:
        _F, _k = pt.barnes_hut_forces(_X, theta=_t)
        _err.append(
            np.linalg.norm(_F - _Fd, axis=1).mean() / np.linalg.norm(_Fd, axis=1).mean()
        )
        _work.append(_k / _kd)
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    _a1.scatter(_X[:, 0], _X[:, 1], s=3, color=C["ghia"])
    _a1.set(aspect="equal", xticks=[], yticks=[], title="1200 bodies, two clusters")
    _a2.semilogy(_thetas, _err, "o-", color=C["les"], label="relative force error")
    _a2.semilogy(_thetas, _work, "s-", color=C["simulation"], label="work / direct")
    _a2.set(xlabel="opening angle θ", title="Barnes-Hut: accuracy for work")
    _a2.legend(fontsize=8)
    _fig.tight_layout()
    _i = int(np.where(_thetas == 0.5)[0][0])
    mo.vstack(
        [
            _fig,
            mo.md(f"""
    **What to notice:** at the classical $\\theta = 0.5$ the forces are off
    by {100 * _err[_i]:.1f} % on average, for {100 * _work[_i]:.0f} % of the
    work of direct summation; the error falls steeply as $\\theta$ shrinks,
    and $\\theta \\to 0$ gives the direct sum exactly. The saving grows with N:
    $O(N \\log N)$ against $O(N^2)$.

    The fast multipole method (chapter 3.3) replaces the point mass by a
    multipole expansion and also lets whole cells act on whole cells through
    local expansions. The second step brings the cost down to $O(N)$.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. A fluid made of particles: SPH

    **The question.** Can the particle machinery of sections 1 and 2 simulate
    a liquid that splashes, without a mesh that would have to follow the free
    surface?

    **The method.** Smoothed particle hydrodynamics gives every particle a
    mass $m$ and spreads it with a kernel $W(r, h)$ that vanishes beyond
    $2h$ (here the cubic spline, normalised to integrate to one). The
    density is a kernel sum, and the pressure follows from an equation of
    state:

    $$\rho_i = \sum_j m_j\, W(|x_i - x_j|, h), \qquad
    p_i = \frac{\rho_0 c_0^2}{7}
    \left[\left(\frac{\rho_i}{\rho_0}\right)^{7} - 1\right].$$

    In the momentum equation the pressure and viscosity terms are a pair
    sum, antisymmetric in $i$ and $j$, so these internal forces conserve
    momentum exactly (gravity $g$ and the fixed walls do change it):

    $$\dot v_i = -\sum_j m_j \left(\frac{p_i}{\rho_i^2} + \frac{p_j}{\rho_j^2} +
    \Pi_{ij}\right) \nabla_i W_{ij} + g .$$

    $\Pi_{ij}$ is an artificial viscosity that damps particle noise. Because
    $W$ has compact support, the neighbours come from the linked cells of
    section 2: $O(N)$ per step. The water is *weakly compressible*: with a
    sound speed $c_0 = 10\sqrt{gH}$, about ten times the flow speed (which
    is of order $\sqrt{gH}$), density changes stay of the order of one
    percent and an explicit step (velocity Verlet) is enough.

    The test is a **dam break**: a water column of width 1 and height
    $H = 2$ at the left of a tank of width 4 collapses under gravity. The
    tank walls are three layers of fixed particles.
    """)
    return


@app.cell(hide_code=True)
def _(FAST, pt):
    sph_height = 2.0
    sph = (
        pt.dam_break(nx=6, height=sph_height, t_end=1.0)
        if FAST
        else pt.dam_break(nx=8, height=sph_height, t_end=2.0)
    )
    return sph, sph_height


@app.cell(hide_code=True)
def _(mo, sph):
    sph_frame = mo.ui.slider(
        0, len(sph.t) - 1, value=len(sph.t) // 2, label="frame", show_value=False
    )
    return (sph_frame,)


@app.cell(hide_code=True)
def _(C, mo, np, plt, sph, sph_frame, sph_height, viz):
    _i = sph_frame.value
    _ritter = 2.0 * np.sqrt(sph_height)  # shallow-water front speed, g = 1
    _fig, (_a1, _a2) = plt.subplots(
        1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.6, 1]}
    )
    _a1.scatter(sph.walls[:, 0], sph.walls[:, 1], s=4, color=C["faint"])
    _a1.scatter(sph.positions[_i, :, 0], sph.positions[_i, :, 1], s=7,
                color=C["simulation"])  # fmt: skip
    _a1.set(xlim=(-0.4, sph.walls[:, 0].max() + 0.1), ylim=(-0.4, 1.2 * sph_height),
            aspect="equal", xlabel="x", ylabel="y",
            title=f"t = {sph.t[_i]:.2f}")  # fmt: skip
    _a2.plot(sph.t, sph.front, color=C["simulation"], label="SPH front")
    _a2.plot(sph.t, 1.0 + _ritter * sph.t, ls="--", color=C["reference"],
             label="shallow water bound 1 + 2√(gH) t")  # fmt: skip
    _a2.plot([sph.t[_i]], [sph.front[_i]], "o", color=C["simulation"], ms=8,
             markeredgecolor=viz.SURFACE, markeredgewidth=2, zorder=5)  # fmt: skip
    _a2.set(xlabel="t", ylabel="front position x", ylim=(0.8, sph.front.max() + 0.6),
            title="the front along the floor")  # fmt: skip
    _a2.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()
    _late = sph.t >= 0.5 * sph.t[-1]
    _speed = np.polyfit(sph.t[_late], sph.front[_late], 1)[0]
    _energy = sph.kinetic + sph.potential
    _lost = 1.0 - _energy[-1] / _energy[0]
    viz.experiment(
        [sph_frame],
        _fig,
        mo.md(f"""
    The column slumps and a thin layer shoots along the floor. Over the
    second half of the run the front moves at {_speed:.2f}, below the
    shallow-water (Ritter) value $2\\sqrt{{gH}}$ = {_ritter:.2f}: the
    idealised theory has no friction and no vertical motion, so it is an
    upper bound.

    In the recorded frames the fluid is compressed by at most
    {100 * sph.max_compression.max():.1f} %, the weak compressibility the
    choice of $c_0$ promised. {100 * _lost:.0f} % of the initial energy has
    been dissipated by the artificial viscosity by $t$ =
    {sph.t[-1]:.1f}, the price of keeping the particles orderly.
    """),
        readout=("front at this frame", f"x = {sph.front[_i]:.2f}"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    ts_snaps = 11
    ts_v0 = mo.ui.slider(
        steps=[0.5, 0.8, 1.0, 1.3, 1.6, 2.0],
        value=1.0,
        label="beam speed v₀",
        show_value=True,
    )
    ts_snap = mo.ui.slider(0, ts_snaps - 1, value=7, label="snapshot", show_value=True)
    mo.md(r"""
    ## 9. A plasma on a grid: particle-in-cell

    **The question.** The electrons of a plasma all push each other with
    the long-range Coulomb force, and there are far too many of them for
    pair sums, even Barnes-Hut. How can they interact at all?

    **The method.** Particle-in-cell (PIC) lets the particles talk through
    a grid. Every step (1D, periodic, $n_g$ nodes, plasma frequency 1):

    1. **deposit**: each charge is shared between its two nearest nodes
       with linear (cloud-in-cell) weights $1 - w$ and $w$;
    2. **solve**: Poisson's equation $-\phi'' = \rho - \bar\rho$ with the
       FFT of chapter 2, $\hat\phi_k = \hat\rho_k / k^2$,
       $\hat E_k = -\mathrm{i} k \hat\phi_k$;
    3. **gather**: the field at each particle, with the same weights;
    4. **push**: leapfrog, $v \mathrel{+}= \delta t\, (q/m) E$,
       $x \mathrel{+}= \delta t\, v$.

    The cost is $O(N + n_g \log n_g)$ per step. Deposit and gather use the
    same weights and the step from $\rho$ to $E$ is antisymmetric, so no
    particle pushes itself and momentum is conserved.

    The classic test is the **two-stream instability**: two cold electron
    beams at $\pm v_0$. Linear theory (two beams, each with half the
    density) gives

    $$1 = \frac12\left[\frac{1}{(\omega - k v_0)^2} +
    \frac{1}{(\omega + k v_0)^2}\right],$$

    with a growing root $\omega = \mathrm{i}\gamma$ for $k v_0 < 1$. The
    fastest growth, $\gamma = 1/\sqrt 8 \approx 0.354$, is at
    $k v_0 = \sqrt{3/8}$. The box is set so that its longest wave sits there
    for $v_0 = 1$; faster beams push it towards $k v_0 \geq 1$, where it is
    stable. The field energy of a growing mode rises like
    $e^{2\gamma t}$: a straight line of slope $2\gamma$ on a log scale.
    """)
    return ts_snap, ts_snaps, ts_v0


@app.cell(hide_code=True)
def _(FAST, pic, ts_snaps, ts_v0):
    ts = pic.two_stream(
        n_particles=4096 if FAST else 8192, v0=ts_v0.value, snapshots=ts_snaps
    )
    return (ts,)


@app.cell(hide_code=True)
def _(C, mo, np, pic, plt, ts, ts_snap, ts_v0, viz):
    _i = ts_snap.value
    _half = ts.x.shape[1] // 2
    _gt = ts.gamma_theory
    _kv = 2.0 * np.pi / ts.length * ts_v0.value
    _vmax = 1.1 * np.abs(ts.v).max()
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(11, 4))
    _a1.scatter(ts.x[_i, :_half], ts.v[_i, :_half], s=0.6, color=C["series_1"],
                label="beam at +v₀", rasterized=True)  # fmt: skip
    _a1.scatter(ts.x[_i, _half:], ts.v[_i, _half:], s=0.6, color=C["series_2"],
                label="beam at −v₀", rasterized=True)  # fmt: skip
    _a1.set(xlim=(0, ts.length), ylim=(-_vmax, _vmax), xlabel="x", ylabel="v",
            title=f"phase space, t = {ts.t_snap[_i]:.1f}")  # fmt: skip
    _a1.legend(fontsize=8, loc="upper right", markerscale=8)
    _a2.semilogy(ts.t, ts.field_energy, color=C["simulation"], label="field energy")
    _a2.axvline(ts.t_snap[_i], color=C["guide"], lw=0.8)
    _y = np.log(ts.field_energy)
    _top = int(np.argmax(_y))
    if _gt > 0:
        try:
            _g = pic.fit_growth_rate(ts.t, ts.field_energy)
        except ValueError:
            _g = float("nan")
        # anchor the theory line halfway up the linear phase, past the transient
        _mid = int(np.argmax(_y >= _y[0] + 0.5 * (_y[_top] - _y[0])))
        _tt = ts.t[: _top + 1]
        _a2.semilogy(_tt, ts.field_energy[_mid] * np.exp(2 * _gt * (_tt - ts.t[_mid])),
                     ls="--", color=C["reference"],
                     label=f"theory, slope 2γ = {2 * _gt:.3f}")  # fmt: skip
        _readout = f"{_g:.3f} / {_gt:.3f}"
    else:
        _g = 0.0
        _readout = f"stable / {_gt:.0f}"
    _a2.set(xlabel="t", ylabel="field energy ½ Σ E² Δx",
            title=f"k v₀ = {_kv:.2f}")  # fmt: skip
    _a2.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()
    _drift = np.abs(ts.total_energy - ts.total_energy[0]).max() / ts.total_energy[0]
    _p_scale = 2.0 * ts.kinetic_energy[0] / ts_v0.value  # m N v0, both beams
    _p_rel = np.abs(ts.momentum).max() / _p_scale
    if _top < len(_y) - 1:
        _end = (
            f"Growth stops at $t \\approx$ {ts.t[_top]:.0f}, when the field is "
            "strong enough to trap electrons: step the snapshot past that time "
            "and the two beams roll up into a vortex in phase space, which "
            "linear theory cannot describe."
        )
    else:
        _end = (
            "This close to $k v_0 = 1$ the growth is slow: the run ends at $t$ = "
            f"{ts.t[-1]:.0f} while the mode is still growing, before the field "
            "can trap electrons."
        )
    if _gt > 0:
        _story = f"""
    At $v_0$ = {ts_v0.value:g} the box's wave has $k v_0$ = {_kv:.2f} < 1, so
    it grows. The field energy rises along the theoretical line: the fit
    gives $\\gamma$ = {_g:.3f} against {_gt:.3f} from the dispersion
    relation ({100 * abs(_g - _gt) / _gt:.0f} % apart). {_end}
    """
    else:
        _story = f"""
    At $v_0$ = {ts_v0.value:g} the box's wave has $k v_0$ = {_kv:.2f} ≥ 1:
    linear theory predicts no growth. The small density wave that was seeded
    only oscillates, and the field energy never rises above its initial
    value {ts.field_energy[0]:.1e}. The beams stream through each other
    undisturbed. Lower $v_0$ to make the mode unstable.
    """
    viz.experiment(
        [ts_v0, ts_snap],
        _fig,
        mo.md(
            _story
            + f"""
    Throughout, field plus kinetic energy stays within {100 * _drift:.2f} %
    of its initial value (leapfrog keeps the error bounded), and the total
    momentum stays at {_p_rel:.0e} of $N m v_0$, the momentum the two
    beams carry in magnitude between them: round-off, as the shared
    deposit and gather weights and the antisymmetric field solve guarantee.
    """
        ),
        readout=("γ measured / theory", _readout),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Three takeaways

    1. **The algorithm is avoiding pairs.** Linked cells and Verlet lists
       make short-range forces (and SPH's kernel sums) $O(N)$ without
       changing the answer; Barnes-Hut makes long-range forces
       $O(N \log N)$ with an error you choose through $\theta$; PIC skips
       pairs altogether and lets the particles meet on a grid,
       $O(N + n_g \log n_g)$.
    2. **Use a symplectic integrator.** Störmer-Verlet with a small
       enough step keeps the energy error bounded for very long runs; RK4
       drifts at the same cost.
    3. **Data layout is the hidden part.** Sorting particles by cell or by
       a space-filling curve makes neighbours neighbours in memory too, the
       cache argument of chapter 8 applied to particles.

    ## 11. Connections

    Chapter 2 (the FFT behind PIC's Poisson solve), the
    [chapter 5 bonus](https://lukapiljic.github.io/numerics-explorer/05_bonus_odes/)
    (Störmer-Verlet and leapfrog),
    chapter 8 (memory layout), chapter 3.1
    (Morton order, quadtrees), chapter 2.3 (a dam break on a mesh, with the
    shallow water equations), chapter 2.6 (incompressible flow on a mesh),
    chapter 3.4 (each rank owns a block of cells and exchanges a halo of
    particles), chapter 2.4 (models, here physical ones).
    """)
    return


@app.cell
def _(mo):
    from numprog import exercises

    _names = exercises.names(12)
    practice_kind = mo.ui.dropdown(options=_names, value=_names[0], label="exercise")
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 12. Practice

    One Lennard-Jones pair, and the cells a particle searches. Solve on
    paper, type your results, and they are checked as you type.
    "Printable worksheet" downloads six exercises as a PDF, with the solutions
    on separate pages.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # a cell of its own: marimo refuses to read practice_new.value on the click
    # if the button is made in the cell that makes practice_new
    practice_sheet = mo.download(
        data=lambda: exercises.worksheet_pdf([12], count=6, seed=practice_new.value),
        filename="worksheet_3.2.pdf",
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
