import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="3.3 - Fast Summation",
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
    from numprog.part3.ch31_fast_summation import fast_summation as fs

    return fs, mo, pt, viz


@app.cell
def _(viz):
    import dataclasses
    import functools
    import inspect

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import PatchCollection
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Rectangle

    viz.setup_style()
    fast = viz.fast_mode()
    return (
        PatchCollection,
        Rectangle,
        dataclasses,
        fast,
        functools,
        inspect,
        np,
        plt,
        to_rgba,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 3.3 · Fast Summation: FMM and Hierarchical Matrices

    Every particle pulls on every other one, so the potential of $N$ charges
    looks like $N^2$ work, and so does a product with a dense kernel matrix.
    Chapter 3.2's Barnes–Hut tree already beat that by replacing far-away
    cells with their centre of mass. This chapter goes the rest of the way.

    **In this chapter**

    - the **fast multipole method** (FMM): a few expansion coefficients per
      cell, and for evenly spread points $O(N)$ work at any accuracy you ask
      for;
    - accuracy against work, and how the work grows with $N$ for direct
      summation, Barnes–Hut and the FMM;
    - the same idea for matrices: far-field blocks have low rank, and
      **adaptive cross approximation** finds it from a few rows and columns;
    - **hierarchical matrices**, which compress a dense kernel matrix to
      almost linear storage;
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Problem and intuition

    Put $N$ charges $q_j$ at points $x_j$ in the unit square and ask for
    the logarithmic potential (the 2D Laplace kernel) at every charge,

    $$u_i = \sum_{j \ne i} q_j \log \lvert x_i - x_j \rvert,
      \qquad i = 1, \dots, N .$$

    Direct summation evaluates $N(N-1)$ kernel terms. Now look at a cluster of
    sources from far away. Its field is smooth there: the details of where
    each charge sits fade with distance. A handful of numbers (the total
    charge, a dipole moment, a quadrupole moment, ...) describe it to any
    accuracy, and the further away the target, the fewer numbers are needed.

    Fast summation is the bookkeeping that makes "far away" mean something at
    every scale at once: a quadtree of boxes, and for every box a list of
    boxes that are far enough to be summarised.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Mechanism

    **Complex variables.** Write a point as $z = x + i y$. Then
    $\log\lvert z - z_j\rvert = \operatorname{Re} \log(z - z_j)$, and the
    potential is the real part of the analytic function

    $$\phi(z) = \sum_j q_j \log(z - z_j) .$$

    Analytic functions have short power series, which is why the 2D log
    kernel is the cleanest place to learn the FMM.

    **Multipole expansion (far field of a box).** For sources in a box with
    centre $z_c$ and a target $z$ far from it,

    $$\begin{aligned}
    \phi(z) &= a_0 \log(z - z_c) +
    \sum_{k=1}^{p} \frac{a_k}{(z - z_c)^k} + \text{error}, \\
    a_0 &= \sum_j q_j, \qquad
    a_k = -\sum_j \frac{q_j (z_j - z_c)^k}{k} .
    \end{aligned}$$

    If the sources lie within radius $r$ of $z_c$ and the target is at
    distance $R$, the error falls like $(r/R)^{p+1}$: geometric in the
    order $p$.

    **Local expansion (near field of a box).** Inside a target box with
    centre $z_L$, the field of far sources is smooth and is a Taylor series

    $$\phi(z) \approx \sum_{k=0}^{p} b_k (z - z_L)^k .$$

    **Translations.** Expansions are converted into each other by
    $(p+1) \times (p+1)$ matrices. M2M and L2L give their $p+1$ coefficients
    exactly; M2L cuts off an infinite sum at order $p$. The steps of the
    method are:

    - **P2M:** particles into the multipole expansion of their leaf;
    - **M2M:** four children's multipole expansions into their parent's
      (upward pass);
    - **M2L:** a multipole expansion into the local expansion of a
      well-separated box of the same size;
    - **L2L:** a parent's local expansion into its children's (downward
      pass);
    - **L2P** and **P2P:** evaluate the local expansion at the particles,
      and add the near neighbours directly.
    """)
    return


@app.cell(hide_code=True)
def _(plt, viz):
    _fig, _ax = plt.subplots(figsize=(9.5, 3.9))
    viz.sketch(_ax, equal=False)
    _ax.set(xlim=(-0.3, 12.3), ylim=(-1.15, 3.6))
    _xy = {}
    for _side, _x0, _c in (("up", 0.0, viz.BLUE), ("down", 7.0, viz.ORANGE)):
        for _lev in range(3):  # 0 = leaves
            _m = 4 >> _lev
            for _k in range(_m):
                _w = 5 / _m
                _xy[_side, _lev, _k] = (_x0 + (_k + 0.5) * _w, 0.35 + 1.25 * _lev)
                _x, _y = _xy[_side, _lev, _k]
                _ax.add_patch(
                    plt.Rectangle(
                        (_x - 0.42 * _w, _y - 0.2),
                        0.84 * _w,
                        0.4,
                        fc=viz.COLORS["shade"],
                        ec=_c,
                        lw=1.6,
                    )
                )
                if _lev:
                    for _child in (2 * _k, 2 * _k + 1):
                        _a, _b = _xy[_side, _lev - 1, _child]
                        _low, _high = (_a, _b + 0.22), (_x + 0.3 * (_a - _x), _y - 0.22)
                        viz.arrow(
                            _ax,
                            *((_low, _high) if _side == "up" else (_high, _low)),
                            color=_c,
                        )
    for _side, _c in (("up", viz.BLUE), ("down", viz.ORANGE)):
        for _k in range(4):
            _x = _xy[_side, 0, _k][0]
            _ax.plot(
                [_x - 0.25, _x, _x + 0.25], [-0.75, -0.62, -0.78], "o", ms=4, color=_c
            )
            _pair = ((_x, -0.5), (_x, 0.13))
            viz.arrow(_ax, *(_pair if _side == "up" else _pair[::-1]), color=_c)
    for _lev, _a, _b in ((0, 3, 0), (1, 1, 0)):
        (_x, _y), (_u, _v) = _xy["up", _lev, _a], _xy["down", _lev, _b]
        _h = 0.42 * 5 / (4 >> _lev)
        viz.arrow(_ax, (_x + _h, _y), (_u - _h, _v), color=viz.VIOLET, linewidth=2.6)
        _ax.text(6, _y + 0.12, "M2L", color=viz.VIOLET, ha="center", weight="bold")
    viz.arrow(_ax, (4.75, -0.72), (7.25, -0.72), color=viz.GRAY)
    _ax.text(6, -0.6, "P2P (near)", color=viz.TEXT_SECONDARY, ha="center")
    for _x, _y, _t, _c in (
        (2.5, 3.3, "multipole expansions, upwards", viz.BLUE),
        (9.5, 3.3, "local expansions, downwards", viz.ORANGE),
        (-0.05, -0.25, "P2M", viz.BLUE),
        (-0.05, 0.85, "M2M", viz.BLUE),
        (12.05, -0.25, "L2P", viz.ORANGE),
        (12.05, 0.85, "L2L", viz.ORANGE),
    ):
        _ax.text(_x, _y, _t, color=_c, ha="center", weight="bold")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **The interaction list.** Which boxes does a box talk to through M2L?
    Its parent has already received everything far from the *parent*. What
    is left are the children of the parent's neighbours that do not touch
    the box itself: at most $6 \cdot 6 - 9 = 27$ boxes, at a distance of at
    least one box side. Each box does a bounded amount of work, so with
    about $s$ particles per leaf the total is $O(N p^2)$: linear in $N$.

    **The same idea for matrices.** Let $A_{ij} = \log\lvert x_i - y_j
    \rvert$. A block whose row points and column points are well separated
    has rapidly decaying singular values, so $A_{ts} \approx U V^\top$ with
    a small rank $k$.

    **Adaptive cross approximation** (ACA) finds $U, V$
    from $k$ rows and $k$ columns of the block: take the residual of one
    row, pick its largest entry as pivot, take the residual of that column,
    subtract the cross (column times row over pivot), and repeat until the
    new cross is below the tolerance. For a smooth far-field block a few
    crosses are enough, and most of the block is never read.
    """)
    return


@app.cell(hide_code=True)
def _(fs, mo, np, plt, viz):
    _m = 40
    _rng = np.random.default_rng(3)
    _X, _Y = _rng.random((_m, 2)), _rng.random((_m, 2))
    _X, _Y = _X[fs.cluster_order(_X)], _Y[fs.cluster_order(_Y)]
    _A = fs.log_kernel(_X, _Y + [2.0, 0.5])  # two boxes, one box apart
    _B = fs.aca(_A, tol=1e-14, max_rank=3)
    _used, _i = [], 0  # the rows the algorithm picks, starting with row 0
    for _k in range(3):
        _used.append(_i)
        _score = np.abs(_B.U[:, _k])
        _score[_used] = -1
        _i = int(np.argmax(_score))
    _piv = np.argmax(np.abs(_B.V), axis=0)  # the columns: there row/pivot = 1
    _fig, _axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    for _k, _ax in enumerate(_axes):
        _R = np.abs(_A - _B.U[:, :_k] @ _B.V[:, :_k].T)
        _im = _ax.imshow(np.log10(_R + 1e-16), cmap="viridis", vmin=-4, vmax=0.2)
        _ax.axhline(_used[_k], color=viz.ORANGE, lw=2.5)
        _ax.axvline(_piv[_k], color=viz.ORANGE, lw=2.5)
        _ax.plot(_piv[_k], _used[_k], "o", ms=9, color=viz.ORANGE, mec="white")
        viz.sketch(_ax)
        _ax.set_title(
            "the block" if _k == 0 else f"after {_k} cross{'es' if _k > 1 else ''}"
        )
        _ax.set_xlabel(f"largest entry {_R.max():.2f}")
    _fig.colorbar(_im, ax=_axes, label="log10 |entry|")
    mo.vstack(
        [
            _fig,
            mo.md(r"""
    Each orange cross is one row and one column, meeting in the pivot.
    Subtracting it leaves a smaller residual, and the next cross is picked from
    that residual.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Hierarchical matrices.** Order the points so that index ranges are
    spatial clusters (a Hilbert curve) and split the matrix recursively
    into $2 \times 2$ blocks.

    - **HODLR** compresses *every* off-diagonal block. That is $O(k\, n
      \log n)$ storage if the ranks $k$ stay small, which they do in 1D. In
      2D two halves of a point cloud touch along a curve and $k$ grows.
    - **H-matrices** compress a block only if it is *admissible*,
      $\min(\operatorname{diam} t, \operatorname{diam} s) \le \eta
      \operatorname{dist}(t, s)$, and split the others further. The ranks
      stay bounded in any dimension, at the price of many more, smaller
      blocks near the diagonal.
    """)
    return


@app.cell(hide_code=True)
def _(fs, inspect, mo):
    _funcs = [
        fs.fmm_potential,
        fs.interaction_list,
        fs.m2l_matrix,
        fs.aca,
        fs.hodlr,
        fs.h_matrix,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 3. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part3/ch31_fast_summation/`) and tested in
    `tests/part3/ch31_fast_summation/`.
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

    ### 4.1 The quadtree and one box's interaction list

    Pick a level and a point; the box that contains the point is the
    target. Its near neighbours are summed directly (P2P), its interaction
    list arrives through M2L, and everything else was already handled by
    an ancestor on a coarser level.
    """)
    return


@app.cell
def _(mo):
    tree_level = mo.ui.slider(2, 5, value=3, label="level", show_value=True)
    tree_x = mo.ui.slider(
        0.0, 0.99, step=0.01, value=0.40, label="point x", show_value=True
    )
    tree_y = mo.ui.slider(
        0.0, 0.99, step=0.01, value=0.55, label="point y", show_value=True
    )
    return tree_level, tree_x, tree_y


@app.cell(hide_code=True)
def _(fs, np):
    # interaction-list sizes of all boxes on level 3 (the pattern repeats on
    # every finer level); 64 boxes, cheap
    _sizes = np.array(
        [len(fs.interaction_list(_r, _c, 3)) for _r in range(8) for _c in range(8)]
    )
    ilist_sizes = dict(zip(*np.unique(_sizes, return_counts=True), strict=True))
    return (ilist_sizes,)


@app.cell(hide_code=True)
def _(
    Rectangle,
    fs,
    ilist_sizes,
    mo,
    np,
    plt,
    tree_level,
    tree_x,
    tree_y,
    viz,
):
    _L = tree_level.value
    _n = 2**_L
    _h = 1.0 / _n
    _row = min(int(tree_y.value * _n), _n - 1)
    _col = min(int(tree_x.value * _n), _n - 1)
    _far = fs.interaction_list(_row, _col, _L)
    _near = fs.near_neighbors(_row, _col, _L)

    _fig, _ax = plt.subplots(figsize=(5.2, 5.2))
    for _r, _c in _far:
        _ax.add_patch(
            Rectangle(
                (_c * _h, _r * _h), _h, _h, color=viz.COLORS["fmm"], alpha=0.45, lw=0
            )
        )
    for _r, _c in _near:
        _ax.add_patch(
            Rectangle(
                (_c * _h, _r * _h),
                _h,
                _h,
                color=viz.COLORS["direct"],
                alpha=0.45,
                lw=0,
            )
        )
    _ax.add_patch(Rectangle((_col * _h, _row * _h), _h, _h, color=viz.TEXT, lw=0))
    # grid of this level and the coarser grid of the parents
    for _k in range(_n + 1):
        _ax.axhline(_k * _h, color=viz.COLORS["faint"], lw=0.8, zorder=1)
        _ax.axvline(_k * _h, color=viz.COLORS["faint"], lw=0.8, zorder=1)
    for _k in range(_n // 2 + 1):
        _ax.axhline(2 * _k * _h, color=viz.COLORS["guide"], lw=1.4, zorder=2)
        _ax.axvline(2 * _k * _h, color=viz.COLORS["guide"], lw=1.4, zorder=2)
    _pr, _pc = _row // 2, _col // 2
    _ax.add_patch(
        Rectangle(
            (2 * _pc * _h, 2 * _pr * _h),
            2 * _h,
            2 * _h,
            fill=False,
            edgecolor=viz.TEXT,
            lw=2.2,
            zorder=3,
        )
    )
    _ax.plot(tree_x.value, tree_y.value, "o", color=viz.SURFACE, ms=4, zorder=4)
    _ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        aspect="equal",
        xlabel="x",
        ylabel="y",
        title=f"level {_L}: box (row {_row}, col {_col})",
    )
    _ax.grid(False)
    _ax.legend(
        handles=[
            Rectangle((0, 0), 1, 1, color=viz.TEXT, label="target box"),
            Rectangle(
                (0, 0), 1, 1, color=viz.COLORS["direct"], alpha=0.45, label="P2P"
            ),
            Rectangle((0, 0), 1, 1, color=viz.COLORS["fmm"], alpha=0.45, label="M2L"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncols=3,
    )
    _fig.tight_layout()

    _sizes = ", ".join(f"{_c} boxes with {_s}" for _s, _c in ilist_sizes.items())
    viz.experiment(
        [tree_level, tree_x, tree_y],
        _fig,
        mo.md(rf"""
    The blue boxes all sit inside the bold outlines of the parent's
    neighbours, and none of them touches the target, so each is at least one
    box side away. Slide the point across a bold line and (from level 3 on)
    the whole 6 × 6 block of candidates jumps, because the parent changes;
    across a thin line inside the parent only the 3 × 3 hole around the target
    moves.

    On level 3 the {sum(ilist_sizes.values())} boxes split into {_sizes}
    interaction partners; the maximum, {max(ilist_sizes)}, is reached by every
    box whose parent does not touch the border, on every finer level too.

    The white boxes are not forgotten: a coarser ancestor already took them in
    through its own interaction list. One level up, the bold box is the
    target.
    """),
        readout=("M2L · P2P boxes", f"{len(_far)} · {len(_near)}"),
    )
    return


@app.cell(hide_code=True)
def _(fmm_ps, mo):
    _orders = ", ".join(str(int(_p)) for _p in fmm_ps[:-1])
    mo.md(rf"""
    ### 4.2 Accuracy against work: the expansion order $p$

    $N = 2000$ random charges of both signs. Each M2L translation costs
    $(p+1)^2$ operations, so a higher order buys accuracy with work. The
    reference is the direct sum; the slider offers the orders {_orders}
    and {int(fmm_ps[-1])}.
    """)
    return


@app.cell
def _(mo, np):
    fmm_ps = np.array([1, 2, 4, 6, 8, 12, 16])
    fmm_p = mo.ui.slider(
        steps=[int(_p) for _p in fmm_ps], value=6, label="order p", show_value=True
    )
    fmm_level = mo.ui.dropdown(
        options=["2", "3", "4", "5"], value="3", label="leaf level"
    )
    return fmm_level, fmm_p, fmm_ps


@app.cell(hide_code=True)
def _(fmm_ps, fs, functools, np):
    _rng = np.random.default_rng(0)
    fmm_N = 2000
    fmm_X = _rng.random((fmm_N, 2))
    fmm_q = _rng.standard_normal(fmm_N)
    fmm_ref = fs.log_potential_direct(fmm_X, fmm_q)

    @functools.cache
    def fmm_sweep(level):
        """Relative error and work for the orders fmm_ps on one leaf level."""
        err, work = [], []
        for _p in fmm_ps:
            _r = fs.fmm_potential(fmm_X, fmm_q, int(_p), level)
            err.append(np.linalg.norm(_r.potential - fmm_ref) / np.linalg.norm(fmm_ref))
            work.append(_r.work)
        return np.array(err), np.array(work)

    return fmm_N, fmm_sweep


@app.cell(hide_code=True)
def _(fmm_N, fmm_level, fmm_p, fmm_ps, fmm_sweep, mo, np, plt, viz):
    _L = int(fmm_level.value)
    _err, _work = fmm_sweep(_L)
    _i = int(np.flatnonzero(fmm_ps == fmm_p.value)[0])
    _direct = fmm_N * (fmm_N - 1)
    _slope, _icpt = np.polyfit(fmm_ps, np.log(_err), 1)
    _ratio = np.exp(_slope)
    _bound = np.sqrt(2) / (4 - np.sqrt(2))
    _err_lo, _err_hi = _err[2], _err[-1]
    _p_lo, _p_hi = int(fmm_ps[2]), int(fmm_ps[-1])
    if _work[-1] < _direct:
        _work_txt = (
            f"The work grows only from {_work[0]:.2e} to {_work[-1]:.2e}, "
            f"while the direct sum costs {_direct:.2e}."
        )
    elif _work[0] < _direct:
        _p_x = int(fmm_ps[np.argmax(_work > _direct)])
        _work_txt = (
            f"The work grows from {_work[0]:.2e} to {_work[-1]:.2e} and passes "
            f"the direct sum ({_direct:.2e}) at p = {_p_x}."
        )
    else:
        _work_txt = (
            f"On this level even p = {int(fmm_ps[0])} costs {_work[0]:.2e} "
            f"operations, more than the direct sum ({_direct:.2e})."
        )

    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    _a1.semilogy(fmm_ps, _err, "o-", color=viz.COLORS["fmm"], label="FMM")
    _a1.semilogy(
        fmm_ps,
        np.exp(_icpt + _slope * fmm_ps),
        "--",
        color=viz.COLORS["reference"],
        lw=1.2,
        label=f"fit {_ratio:.2f}^p",
    )
    _a1.semilogy(
        fmm_ps,
        _err[0] * (0.5 ** (fmm_ps - 1)),
        ":",
        color=viz.COLORS["guide"],
        lw=1.2,
        label="(1/2)^p",
    )
    _a1.plot(
        fmm_p.value,
        _err[_i],
        "o",
        color=viz.COLORS["fmm"],
        ms=11,
        mec=viz.SURFACE,
        mew=2,
        zorder=5,
    )
    _a1.set(xlabel="order p", ylabel="relative error", title="Error per order")
    _a1.legend(loc="lower left")

    _a2.loglog(_work, _err, "o-", color=viz.COLORS["fmm"])
    _a2.axvline(_direct, color=viz.COLORS["direct"], lw=1.5, linestyle="--")
    _a2.annotate(
        "direct sum",
        (_direct, _err.max()),
        textcoords="offset points",
        xytext=(-6, -2),
        ha="right",
        fontsize=9,
        color=viz.COLORS["direct"],
    )
    _a2.plot(
        _work[_i],
        _err[_i],
        "o",
        color=viz.COLORS["fmm"],
        ms=11,
        mec=viz.SURFACE,
        mew=2,
        zorder=5,
    )
    _a2.set(xlabel="work (operations)", ylabel="relative error", title="Error per work")
    _a2.xaxis.set_minor_formatter(plt.NullFormatter())
    _fig.tight_layout()

    viz.experiment(
        [fmm_p, fmm_level],
        _fig,
        mo.md(rf"""
    Every extra term multiplies the error by about {_ratio:.2f} (fitted over p
    = {int(fmm_ps[0])} to {_p_hi} on level {_L}): from {_err_lo:.1e} at p =
    {_p_lo} to {_err_hi:.1e} at p = {_p_hi}. The error bound only promises a
    factor {_bound:.2f}, because it lets charges and targets lie anywhere in
    the discs around two boxes at the closest distance. {_work_txt}

    Now change the leaf level: the error curve barely moves, because it is set
    by the geometry of the interaction list, not by the box size. The work
    does move. Level 2 leaves about {fmm_N // 16} charges per leaf and is
    dominated by the direct near field; level 5 has about {fmm_N / 4**5:.0f}
    per leaf and pays for {4**5} boxes' worth of translations. From p = 2 on
    the sweet spot lies in between; at p = 1 a translation is so cheap that
    level 5 still wins.
    """),
        readout=(
            "error · work",
            f"{_err[_i]:.1e} · {_work[_i]:.2e}"
            f" ({100 * _work[_i] / _direct:.0f}% of direct)",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.3 Cost against $N$: direct, Barnes–Hut and FMM

    Operation counts, not stopwatch times: direct summation evaluates
    $N(N-1)$ pairs, Barnes–Hut (chapter 3.2, $\theta = 0.5$) counts the
    cell and particle interactions of its tree walk, and the FMM counts
    pairs plus $(p+1)$ per particle–expansion term plus $(p+1)^2$ per
    translation. The leaf level follows $N$ (about 16 charges per leaf).
    """)
    return


@app.cell
def _(fmm_ps, mo):
    # the orders of 4.2, whose accuracy the note quotes
    cost_p = mo.ui.slider(
        steps=[int(_p) for _p in fmm_ps[1:]],
        value=8,
        label="FMM order p",
        show_value=True,
    )
    return (cost_p,)


@app.cell(hide_code=True)
def _(fast, fs, np, pt):
    # the counts do not depend on p: one FMM run per N, re-weighted later
    cost_Ns = np.array(
        [256, 512, 1024, 2048] if fast else [1024, 2048, 4096, 8192, 16384]
    )
    _rng = np.random.default_rng(1)
    cost_fmm, cost_bh = [], []
    for _N in cost_Ns:
        _X, _q = _rng.random((_N, 2)), _rng.standard_normal(_N)
        cost_fmm.append(fs.fmm_potential(_X, _q, 1))
        cost_bh.append(pt.barnes_hut_forces(_X, theta=0.5)[1])
    cost_bh = np.array(cost_bh)
    cost_direct = cost_Ns * (cost_Ns - 1)
    # Barnes-Hut's accuracy: relative force error against the direct sum
    _X = _rng.random((1024, 2))
    _F_bh = pt.barnes_hut_forces(_X, theta=0.5, eps=1e-2)[0]
    _F_dir = pt.gravity_forces_direct(_X, eps=1e-2)[0]
    cost_bh_err = np.linalg.norm(_F_bh - _F_dir) / np.linalg.norm(_F_dir)
    return cost_Ns, cost_bh, cost_bh_err, cost_direct, cost_fmm


@app.cell(hide_code=True)
def _(
    cost_Ns,
    cost_bh,
    cost_bh_err,
    cost_direct,
    cost_fmm,
    cost_p,
    dataclasses,
    fmm_N,
    fmm_ps,
    fmm_sweep,
    mo,
    np,
    plt,
    viz,
):
    _acc = fmm_sweep(3)[0][int(np.flatnonzero(fmm_ps == cost_p.value)[0])]
    _fmm = [dataclasses.replace(_r, p_order=cost_p.value).work for _r in cost_fmm]
    _levels = [_r.levels for _r in cost_fmm]
    _e_fmm = viz.empirical_order(cost_Ns, _fmm)
    _e_bh = viz.empirical_order(cost_Ns, cost_bh)
    _e_dir = viz.empirical_order(cost_Ns, cost_direct)
    _jumps = [
        f"{cost_Ns[_k]}"
        for _k in range(1, len(cost_Ns))
        if _levels[_k] != _levels[_k - 1]
    ]

    _fig, _ax = plt.subplots(figsize=(7.5, 4.2))
    _ax.loglog(cost_Ns, cost_direct, "o-", color=viz.COLORS["direct"], label="direct")
    _ax.loglog(
        cost_Ns,
        cost_bh,
        "o-",
        color=viz.COLORS["barnes_hut"],
        label="Barnes–Hut θ = 0.5",
    )
    _ax.loglog(
        cost_Ns, _fmm, "o-", color=viz.COLORS["fmm"], label=f"FMM p = {cost_p.value}"
    )
    viz.loglog_reference(_ax, cost_Ns, 1.0, (cost_Ns[0], _fmm[0] / 2), label="slope 1")
    _ax.set(xlabel="N", ylabel="operations", title="Operation counts")
    _ax.legend(loc="upper left")
    _fig.tight_layout()

    viz.experiment(
        [cost_p],
        _fig,
        mo.md(rf"""
    The fitted exponents are {_e_dir:.2f} for the direct sum, {_e_bh:.2f} for
    Barnes–Hut and {_e_fmm:.2f} for the FMM. At N = {cost_Ns[-1]} the FMM
    needs {cost_direct[-1] / _fmm[-1]:.0f}× fewer operations than the direct
    sum. The FMM curve is a staircase: the leaf level steps up at N =
    {", ".join(_jumps) if _jumps else "none of these"}, and in between the
    boxes fill up and the near field grows.

    Do not read the vertical gap between Barnes–Hut and FMM as a verdict: the
    units differ. One Barnes–Hut interaction is a single centre-of-mass term,
    and with θ = 0.5 the forces it gives are off by {100 * cost_bh_err:.1f}%
    (relative force error at N = 1024). The FMM count weights every
    translation by $(p+1)^2$, and at p = {cost_p.value} the FMM's potential is
    accurate to {_acc:.0e} (experiment 4.2, N = {fmm_N}).

    Raise p: the FMM curve shifts up. The fitted exponent changes a little,
    because p shifts the weight between near field and translations, but the
    growth stays linear in N apart from the staircase.
    """),
        readout=(
            "exponents FMM · BH · direct",
            f"{_e_fmm:.2f} · {_e_bh:.2f} · {_e_dir:.2f}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.4 Adaptive cross approximation: rank against tolerance

    Two clusters of 300 and 400 random points, side by side with a gap
    between them, and the $300 \times 400$ block of $\log\lvert x - y\rvert$
    between them. ACA builds a rank-$k$ approximation from $k$ rows and
    $k$ columns; the singular values (the smallest rank that reaches each
    tolerance, in the spectral norm) are the reference. ACA only estimates
    its error, so it can stop a little too early and fall below that rank.
    """)
    return


@app.cell
def _(mo):
    aca_log_tol = mo.ui.slider(
        -12, -1, step=1, value=-6, label="log₁₀ tol", show_value=True
    )
    aca_gap = mo.ui.slider(
        steps=[0.0, 0.05, 0.1, 0.2, 0.4, 0.8], value=0.2, label="gap", show_value=True
    )
    return aca_gap, aca_log_tol


@app.cell(hide_code=True)
def _(aca_gap, aca_log_tol, fs, mo, np, plt, viz):
    _rng = np.random.default_rng(2)
    _S = 0.3 * _rng.random((300, 2))
    _T = 0.3 * _rng.random((400, 2)) + np.array([0.3 + aca_gap.value, 0.0])
    _A = fs.log_kernel(_S, _T)
    _s = np.linalg.svd(_A, compute_uv=False)
    _tols = 10.0 ** np.arange(-12, 0)
    _ranks = np.array([fs.aca(fs.log_kernel, _S, _T, _t).rank for _t in _tols])
    _svd_ranks = np.array([np.sum(_s > _t * _s[0]) for _t in _tols])
    _tol = 10.0**aca_log_tol.value
    _B = fs.aca(fs.log_kernel, _S, _T, _tol)
    _rel = np.linalg.norm(_B.to_dense() - _A) / np.linalg.norm(_A)
    _excess = int(np.max(_ranks - _svd_ranks))
    _per_decade = np.polyfit(np.log10(1 / _tols), _ranks, 1)[0]
    _mn = _A.size

    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    _k = np.arange(1, 41)
    _a1.semilogy(_k, _s[:40] / _s[0], "o", color=viz.COLORS["svd"], ms=4)
    _a1.axhline(_tol, color=viz.COLORS["guide"], lw=1.2, linestyle="--")
    _a1.axvline(_B.rank, color=viz.COLORS["selected"], lw=1.5)
    _a1.annotate(
        f"ACA rank {_B.rank}",
        (_B.rank, _s[0] / _s[0]),
        textcoords="offset points",
        xytext=(5, -12),
        fontsize=9,
        color=viz.COLORS["selected"],
    )
    _a1.set(
        xlabel="index k",
        ylabel="σₖ / σ₁",
        ylim=(1e-16, 2),
        title="Singular values of the block",
    )
    _a2.plot(
        np.log10(1 / _tols), _svd_ranks, "s--", color=viz.COLORS["svd"], label="SVD"
    )
    _a2.plot(np.log10(1 / _tols), _ranks, "o-", color=viz.COLORS["fmm"], label="ACA")
    _a2.plot(
        -aca_log_tol.value,
        _B.rank,
        "o",
        color=viz.COLORS["selected"],
        ms=10,
        mec=viz.SURFACE,
        mew=2,
        zorder=5,
    )
    _a2.set(xlabel="log₁₀(1/tol)", ylabel="rank", title="Rank per tolerance")
    _a2.legend(loc="upper left")
    _fig.tight_layout()

    viz.experiment(
        [aca_log_tol, aca_gap],
        _fig,
        mo.md(rf"""
    With a gap between the clusters the singular values fall roughly on a
    straight line in the semilog plot, down to the rounding level near 1e-16:
    each extra digit of accuracy costs about the same number of extra ranks,
    so the rank grows like $\log(1/\text{{tol}})$. At gap {aca_gap.value:g} ACA needs
    {_per_decade:.2f} more ranks per decade on average.

    ACA stays at most {_excess} ranks above the SVD's optimum and reaches a
    relative error of {_rel:.1e} at tol = {_tol:.0e}, after reading
    {_B.evaluations} of the {_mn} entries ({100 * _B.evaluations / _mn:.0f}%).

    Close the gap to 0: the clusters touch, the singular values decay more
    slowly and the ranks climb. Widen it and every tolerance of 1e-4 or below
    needs fewer ranks (the coarsest need only a handful anyway): from far away
    the block sees little more than the total charge and a few moments.
    """),
        readout=("rank · entries read", f"{_B.rank} · {_B.evaluations} of {_mn}"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.5 Block-rank picture: HODLR against the H-matrix

    The kernel matrix $\log\lvert x_i - x_j\rvert$ of random points in the
    unit square, in Hilbert-curve order. Orange blocks are stored dense,
    blue blocks as $U V^\top$, darker for a higher rank (the number in the
    larger blocks). A block whose $U V^\top$ would need as many numbers as the
    block itself is stored dense too, also in the HODLR matrix. The leaf size
    and $\eta$ only affect the H-matrix; HODLR keeps leaves of 32 points.
    """)
    return


@app.cell
def _(mo):
    hm_kind = mo.ui.dropdown(
        options=["HODLR", "H-matrix"], value="HODLR", label="structure"
    )
    hm_leaf = mo.ui.slider(steps=[16, 32, 64], value=32, label="leaf", show_value=True)
    hm_log_tol = mo.ui.slider(
        -9, -3, step=1, value=-6, label="log₁₀ tol", show_value=True
    )
    hm_eta = mo.ui.slider(
        steps=[0.5, 1.0, 2.0, 4.0], value=1.0, label="η", show_value=True
    )
    return hm_eta, hm_kind, hm_leaf, hm_log_tol


@app.cell(hide_code=True)
def _(fast, fs, np):
    hm_N = 512 if fast else 1024
    hm_X = np.random.default_rng(3).random((hm_N, 2))
    hm_A = fs.log_kernel(hm_X, hm_X)
    # max rank against N at fixed settings: the payoff of admissibility
    hm_Ns = [512, 1024] if fast else [512, 1024, 2048]
    _rng = np.random.default_rng(4)
    hm_rank_hodlr, hm_rank_h = [], []
    for _N in hm_Ns:
        _P = _rng.random((_N, 2))
        hm_rank_hodlr.append(fs.hodlr(fs.log_kernel, 32, 1e-6, points=_P).max_rank)
        hm_rank_h.append(fs.h_matrix(fs.log_kernel, _P, 32, 1.0, 1e-6).max_rank)
    return hm_A, hm_N, hm_Ns, hm_X, hm_rank_h, hm_rank_hodlr


@app.cell(hide_code=True)
def _(
    PatchCollection,
    Rectangle,
    fs,
    hm_A,
    hm_N,
    hm_Ns,
    hm_X,
    hm_eta,
    hm_kind,
    hm_leaf,
    hm_log_tol,
    hm_rank_h,
    hm_rank_hodlr,
    mo,
    np,
    plt,
    to_rgba,
    viz,
):
    _tol = 10.0**hm_log_tol.value
    _built = {
        # HODLR keeps leaf 32: its storage barely depends on the leaf size
        "HODLR": fs.hodlr(fs.log_kernel, 32, _tol, points=hm_X),
        "H-matrix": fs.h_matrix(fs.log_kernel, hm_X, hm_leaf.value, hm_eta.value, _tol),
    }
    _H = _built[hm_kind.value]
    _compare = (
        "more" if _built["H-matrix"].storage > _built["HODLR"].storage else "less"
    )
    _blocks = _H.blocks()
    _kmax = max(_H.max_rank, 1)
    _v = np.random.default_rng(5).standard_normal(hm_N)
    _matvec_err = np.linalg.norm(_H(_v) - hm_A @ _v) / np.linalg.norm(hm_A @ _v)

    def _pct(H):
        return 100 * H.storage / hm_N**2

    _fig, (_a1, _a2) = plt.subplots(
        1, 2, figsize=(9.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    # one PatchCollection: thousands of separate patches would take seconds
    _patches, _faces = [], []
    for _r0, _r1, _c0, _c1, _rank, _dense in _blocks:
        _patches.append(Rectangle((_c0, _r0), _c1 - _c0, _r1 - _r0))
        if _dense:
            _faces.append(to_rgba(viz.COLORS["dense_block"], 0.85))
        else:
            _alpha = 0.15 + 0.8 * _rank / _kmax
            _faces.append(to_rgba(viz.COLORS["lowrank_block"], _alpha))
        if not _dense and _c1 - _c0 >= hm_N // 8:
            _a1.text(
                (_c0 + _c1) / 2,
                (_r0 + _r1) / 2,
                str(_rank),
                ha="center",
                va="center",
                fontsize=8,
                color=viz.TEXT,
            )
    _a1.add_collection(
        PatchCollection(
            _patches, facecolors=_faces, edgecolors=viz.SURFACE, linewidths=0.3
        )
    )
    _a1.set(
        xlim=(0, hm_N),
        ylim=(hm_N, 0),
        aspect="equal",
        title=f"{hm_kind.value}, N = {hm_N}: {len(_blocks)} blocks",
    )
    _a1.grid(False)
    _a1.set_xticks([])
    _a1.set_yticks([])

    _a2.plot(hm_Ns, hm_rank_hodlr, "o-", color=viz.COLORS["series_1"], label="HODLR")
    _a2.plot(hm_Ns, hm_rank_h, "s-", color=viz.COLORS["series_2"], label="H, η = 1")
    _a2.set(
        xscale="log",
        xlabel="N",
        ylabel="largest rank",
        ylim=(0, None),
        title="Largest rank (leaf 32, tol 1e-6)",
    )
    _a2.set_xticks(hm_Ns, [str(_n) for _n in hm_Ns])
    _a2.minorticks_off()
    _a2.legend(loc="upper left")
    _fig.tight_layout()

    viz.experiment(
        [hm_kind, hm_leaf, hm_log_tol, hm_eta],
        _fig,
        mo.md(rf"""
    With these settings HODLR stores {_pct(_built["HODLR"]):.0f}% of the $N^2$
    entries with a largest rank of {_built["HODLR"].max_rank}, the H-matrix
    {_pct(_built["H-matrix"]):.0f}% with a largest rank of
    {_built["H-matrix"].max_rank}.

    HODLR's big off-diagonal blocks join two halves of the square that touch
    along a line, so their ranks are large and grow with N (right:
    {hm_rank_hodlr[0]} to {hm_rank_hodlr[-1]} from N = {hm_Ns[0]} to
    {hm_Ns[-1]}).

    The H-matrix only compresses blocks of separated clusters and keeps every
    rank small (at most {max(hm_rank_h)} for every N there), but it pays with
    many more blocks along the diagonal, and with these settings it stores
    *{_compare}* than HODLR.

    Bounded ranks are an asymptotic promise: storage $O(k N \log N)$ with a $k$
    that does not grow, which pays off for large N rather than at N = {hm_N}.

    Raise η to admit more blocks, lower the tolerance to raise every rank; the
    leaf slider changes only the H-matrix (HODLR stays at leaf 32). The
    product of the {hm_kind.value} with a random vector agrees with the dense
    one to a relative error of {_matvec_err:.1e}.
    """),
        readout=(
            "storage · max rank",
            f"{_pct(_H):.0f}% of N² · {_H.max_rank}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Three takeaways

    1. **Far away, a cluster is a few numbers.** A multipole expansion of
       order $p$ describes a box's field outside its neighbours with an
       error that falls geometrically in $p$, so accuracy is a dial, not a
       fixed property of the method.
    2. **The interaction list makes the cost linear.** Every box talks to
       at most 27 same-size boxes, and translations move information up
       and down the tree. With a bounded number of particles per leaf
       (evenly spread points on this uniform quadtree) the work is
       $O(N p^2)$, against Barnes–Hut's $O(N \log N)$ and the direct
       $O(N^2)$.
    3. **Separated blocks have low rank, and that compresses matrices
       too.** ACA finds the rank from a few rows and columns, with a rank
       that grows like $\log(1/\text{tol})$ for the log kernel. HODLR
       compresses every off-diagonal block, the H-matrix only the admissible
       ones, which keeps the ranks bounded where the geometry is
       two-dimensional.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Connections to other chapters

    - **Ch. 3.1 Space-filling curves:** the FMM tree is a quadtree indexed
      in Morton order, and the H-matrix numbers its points along a Hilbert
      curve so that index ranges are compact clusters: the same locality
      that partitions a mesh there makes matrix blocks low rank here.
    - **Ch. 3.2 Particles:** the FMM is built on Barnes–Hut's Morton tree.
      Barnes–Hut keeps one term per cell (the total mass, placed at the centre
      of mass) and walks the tree once per particle; the FMM keeps $p + 1$
      numbers per cell, adds local expansions, and drops the $\log N$.
    - **Kernels and low rank (chapter 24, in the follow-up project):** ACA
      is a cross approximation of a kernel block, a close relative of pivoted
      Cholesky and Nyström for kernel matrices; the singular values in 4.4
      decay for the same reason as the kernel eigenvalues there.
    - **Ch. 6 Iterative methods:** a Krylov solver only needs products
      $A v$. An H-matrix's `as_operator()` plugs into chapter 6's `gmres`,
      and into `cg` if the kernel matrix is symmetric positive definite (the
      log matrix of this chapter is not); both are explained in its
      [bonus](https://lukapiljic.github.io/numerics-explorer/06_bonus_iterative_methods/).
      Each iteration then has almost linear cost.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    from numprog import exercises

    _names = exercises.names(31)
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
        data=lambda: exercises.worksheet_pdf([31], count=6, seed=practice_new.value),
        filename="worksheet_3.3.pdf",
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
