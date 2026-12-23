import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="3.1 - Space-Filling Curves",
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
    from numprog.part1.ch08_hardware import sfc
    from numprog.part2.ch16_finite_elements import fem
    from numprog.part3.ch11_space_filling_curves import partition as pt
    from numprog.part3.ch11_space_filling_curves import sierpinski as sp

    return fem, mo, pt, sfc, sp, viz


@app.cell
def _(sfc, viz):
    import inspect
    import time

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    viz.setup_style()
    C = viz.COLORS
    CURVE_FUNCS = {
        "hilbert": sfc.hilbert_curve,
        "morton": sfc.morton_curve,
        "peano": sfc.peano_curve,
        "row_major": sfc.row_major_curve,
    }
    # 20 colours for parts: the dark shades of tab20 and every second of tab20b
    PART_COLORS = ListedColormap(
        plt.get_cmap("tab20").colors[::2] + plt.get_cmap("tab20b").colors[::2]
    )

    def draw_parts(ax, parts, N, title):
        ax.imshow(
            parts.reshape(N, N) % 20,
            cmap=PART_COLORS,
            vmin=0,
            vmax=19,
            origin="lower",
            interpolation="nearest",
        )
        ax.set(xticks=[], yticks=[], title=title)
        ax.grid(False)

    return C, CURVE_FUNCS, PART_COLORS, Rectangle, draw_parts, inspect, np, plt, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 3.1 · Space-Filling Curves, Trees and Partitioning

    A simulation on 1000 processes must cut its mesh into 1000 pieces. Every
    piece should carry the same work (**load balance**: the run waits for the
    slowest process). As few mesh edges as possible should cross between
    pieces (**communication**: the two cells of every crossing edge need each
    other's value, the halo exchange of chapter 3.4).

    The best cut is an NP-hard graph problem, and an adaptive mesh changes it
    every few time steps.

    The cheapest good answer is a **space-filling curve**: a path through
    all cells on which cells close along the path are also close in the plane.
    It turns the 2D mesh into a line, and cutting a line into $p$ pieces of
    equal weight is one prefix sum.
    """)
    return


@app.cell(hide_code=True)
def _(mo, np, plt, pt, Rectangle, sfc, viz):
    _n, _p = 8, 4
    _cells = sfc.hilbert_curve(3)  # (row, column) of every cell, in curve order
    # cells near a front (a diagonal) cost four times as much as the others
    _w = np.where(np.abs(_cells.sum(axis=1) - 9) <= 1, 4.0, 1.0)
    _part = pt.sfc_partition(_w, _p)
    _cols = [viz.BLUE, viz.ORANGE, viz.AQUA, viz.VIOLET]
    _fig, (_a, _b) = plt.subplots(1, 2, figsize=(10, 3.4), width_ratios=[1, 2.1])
    viz.sketch(_a)
    viz.sketch(_b, equal=False)
    _a.set(
        xlim=(-0.6, _n - 0.4), ylim=(-0.6, _n - 0.4), title="a curve through all cells"
    )
    _b.set(
        xlim=(-1, _n * _n), ylim=(-1.3, 5), title=f"unrolled and cut into {_p} pieces"
    )
    for _k, (_r, _c) in enumerate(_cells):
        _col = _cols[_part[_k]]
        _a.add_patch(
            Rectangle(
                (_c - 0.5, _r - 0.5),
                1,
                1,
                fc=_col,
                alpha=0.2 if _w[_k] == 1 else 0.5,
                lw=0,
            )
        )
        _b.add_patch(
            Rectangle(
                (_k - 0.5, 0),
                0.85,
                _w[_k],
                fc=_col,
                alpha=0.35 if _w[_k] == 1 else 0.8,
                lw=0,
            )
        )
    for _k in range(_n * _n - 1):
        _a.plot(
            _cells[_k : _k + 2, 1],
            _cells[_k : _k + 2, 0],
            lw=2.2,
            solid_capstyle="round",
            color=_cols[_part[_k]],
        )
    for _q in range(_p):
        _in = np.flatnonzero(_part == _q)
        _b.text(
            _in.mean(),
            -0.35,
            f"work {_w[_in].sum():.0f}",
            color=_cols[_q],
            ha="center",
            va="top",
            weight="bold",
        )
        _b.plot([_in[0] - 0.5, _in[-1] + 0.35], [-0.15] * 2, color=_cols[_q], lw=3)
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(r"""
    Tall bars are expensive cells along a diagonal front. The cuts
    balance the work, not the number of cells, and every piece stays connected.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **In this chapter**

    - the Hilbert, Peano and Morton curves: grammars, and formulas from index
      to cell and back;
    - how well each curve keeps neighbours together, measured;
    - adaptive quadtrees that follow a moving front, cut again in every step;
    - curves against graph partitioning, and the Sierpinski curve for
      triangle meshes;
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(CURVE_FUNCS, mo):
    g_curve = mo.ui.dropdown(options=list(CURVE_FUNCS), value="hilbert", label="curve")
    g_level = mo.ui.slider(1, 5, step=1, value=3, label="level", show_value=True)
    g_row = mo.ui.slider(0, 7, step=1, value=5, label="row", show_value=True)
    g_col = mo.ui.slider(0, 7, step=1, value=2, label="column", show_value=True)
    mo.vstack(
        [
            mo.md(r"""
    ## 1. Curves as grammars, and index ↔ cell in O(level)

    Each curve is a **grammar**: a rule for how a square is split into
    sub-squares, in which order they are visited, and how each sub-square's
    copy of the curve is rotated or reflected so that the pieces join.

    - **Hilbert:** four quadrants in a U; the first copy transposed, the
      last transposed and mirrored. Every step moves to a face neighbour.
    - **Morton (Z-order):** quadrants in reading order, no rotations. The
      position is just the bits of row and column interleaved, but the
      curve jumps.
    - **Peano:** 3 × 3 sub-squares in a serpentine.

    Because of the grammar, the position of a cell needs no curve at all:
    walk down the levels, two bits at a time, picking the quadrant and
    transforming the coordinates (`sfc.hilbert_index`, $O(\text{level})$).
    """),
            mo.hstack([g_curve, g_level], justify="start", gap=2),
            mo.hstack([g_row, g_col], justify="start", gap=2),
        ]
    )
    return g_col, g_curve, g_level, g_row


@app.cell(hide_code=True)
def _(C, CURVE_FUNCS, g_col, g_curve, g_level, g_row, mo, np, plt, sfc):
    _cells = CURVE_FUNCS[g_curve.value](g_level.value)
    _n = int(round(np.sqrt(len(_cells))))
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 4.4))
    _t = np.linspace(0, 1, len(_cells))
    _ax1.scatter(_cells[:, 1], _cells[:, 0], c=_t, cmap="viridis", s=12, zorder=3)
    _ax1.plot(_cells[:, 1], _cells[:, 0], color=C["reference"], lw=1)
    _ax1.set(
        xlim=(-0.5, _n - 0.5),
        ylim=(-0.5, _n - 0.5),
        aspect="equal",
        xlabel="column",
        ylabel="row",
        title=f"{g_curve.value}, level {g_level.value}: {len(_cells)} cells",
    )
    _ax1.grid(False)
    _L = 3
    _h = sfc.hilbert_curve(_L)
    _m = sfc.morton_curve(_L)
    _ax2.plot(_h[:, 1], _h[:, 0], color=C["hilbert"], lw=1.5, label="Hilbert")
    _ax2.plot(
        _m[:, 1] + 0.12,
        _m[:, 0] + 0.12,
        color=C["morton"],
        lw=1,
        alpha=0.7,
        label="Morton",
    )
    _ax2.plot(g_col.value, g_row.value, "o", ms=14, mfc="none", color=C["truth"])
    _ax2.set(
        xlim=(-0.5, 7.5),
        ylim=(-0.5, 7.5),
        aspect="equal",
        xlabel="column",
        ylabel="row",
        title="8 × 8: the chosen cell",
    )
    _ax2.legend(fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    _ax2.grid(False)
    _fig.tight_layout()
    _hi = int(sfc.hilbert_index(g_row.value, g_col.value, _L))
    _mi = int(sfc.morton_index(g_row.value, g_col.value, _L))
    _back = sfc.hilbert_coords(_hi, _L)
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Cell (row {g_row.value}, column {g_col.value}) =
    $({g_row.value:03b}_2, {g_col.value:03b}_2)$: Morton position
    ${_mi} = {_mi:06b}_2$ (the bits $r_2 c_2 r_1 c_1 r_0 c_0$), Hilbert
    position ${_hi} = {_hi:06b}_2$; and back,
    `hilbert_coords({_hi}, 3)` = ({_back[0]}, {_back[1]}).

    **What to notice:** every aligned block of $4^k$ consecutive positions
    fills a $2^k \times 2^k$ square, on both curves. That nesting is what
    makes them useful for trees (section 3). The Hilbert path never jumps;
    Morton's jumps at every second step, the longer the larger the quadrants
    it changes between.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(C, mo, np, plt, sfc):
    _L = 6
    _n = 2**_L
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _rows = []
    for _name, _role, _cells in (
        ("Hilbert", "hilbert", sfc.hilbert_curve(_L)),
        ("Morton", "morton", sfc.morton_curve(_L)),
        ("row-major", "row_major", sfc.row_major_curve(_L)),
    ):
        _d = sfc.neighbor_distances(sfc.visit_index(_cells))
        _ax1.hist(
            np.log2(_d),
            bins=np.arange(0, 2 * _L + 2) - 0.5,
            histtype="step",
            lw=2,
            color=C[_role],
            label=_name,
        )
        _rows.append(
            f"    | {_name} | {np.median(_d):.0f} | {np.mean(_d):.1f} | "
            f"{100 * np.mean(_d <= 4):.0f} % |"
        )
    _ax1.set(
        xlabel="log₂ of the address distance of grid neighbours",
        ylabel="pairs",
        title=f"Locality on the {_n} × {_n} grid",
    )
    _ax1.legend(fontsize=8)
    _rng = np.random.default_rng(0)
    _i, _j = _rng.integers(0, 4**_L, (2, 4000))
    _di = np.abs(_i - _j) + 0
    _keep = _di > 0
    for _name, _role, _coords in (
        ("Hilbert", "hilbert", sfc.hilbert_coords),
        ("Morton", "morton", sfc.morton_coords),
    ):
        _dx = np.linalg.norm(_coords(_i, _L) - _coords(_j, _L), axis=-1)
        _ax2.loglog(
            _di[_keep],
            _dx[_keep],
            ".",
            ms=2,
            alpha=0.4,
            color=C[_role],
            label=_name,
        )
    _s = np.logspace(0, np.log10(4**_L), 50)
    _ax2.loglog(
        _s, np.sqrt(6 * _s), "--", color=C["truth"], lw=1.2, label=r"$\sqrt{6\,|i-j|}$"
    )
    _ax2.set(
        xlabel="|i − j| along the curve",
        ylabel="distance in the plane",
        title="Close on the line ⇒ close in the plane?",
    )
    _ax2.legend(fontsize=8, markerscale=4)
    _fig.tight_layout()
    _table = "\n".join(_rows)
    mo.vstack(
        [
            mo.md(r"""
    ## 2. Locality, measured

    Two directions of "keeping neighbours close". Left: neighbours in the
    plane, how far apart are they on the line (the memory question of
    chapter 8)? Right: cells close on the line, how far apart are they in
    the plane (the partitioning question: is a piece of the line a compact
    region)?
    """),
            _fig,
            mo.md(rf"""
    | curve | median distance | mean distance | neighbours within 4 positions |
    |---|---|---|---|
{_table}

    **What to notice:** row-major keeps horizontal neighbours adjacent and
    puts vertical ones a full row apart; the curves have mostly tiny
    distances and a few large ones (at quadrant boundaries). On the right,
    every Hilbert pair lies below $\sqrt{{6\,|i-j|}}$: the Hilbert curve is
    **Hölder continuous with exponent ½**, so a piece of $m$ consecutive
    cells always fits in a disk of radius $O(\sqrt m)$ and is compact.
    Morton has no such bound: two consecutive positions can lie on opposite
    sides of the grid.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    q_t = mo.ui.slider(0.0, 1.0, step=0.05, value=0.1, label="time t", show_value=True)
    q_p = mo.ui.slider(2, 16, step=1, value=8, label="processes p", show_value=True)
    q_curve = mo.ui.dropdown(
        options=["hilbert", "morton"], value="hilbert", label="curve"
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 3. Adaptive quadtrees and a moving front

    An adaptive mesh refines where something happens: here a circular
    front (a flame, a shock) that moves with time. A **quadtree** splits a
    square into four as long as the front crosses it or passes close by, down
    to a smallest size.

    Every leaf is an aligned block, and on the curve such a block is one
    contiguous run of positions, so sorting the leaves by the curve position
    of any of their cells lists them in curve order. Cutting that list into
    $p$ pieces is the partition. When the front moves, the tree changes and
    the partition is simply recomputed: a sort and a prefix sum.
    """),
            mo.hstack([q_t, q_p, q_curve], justify="start", gap=2),
        ]
    )
    return q_curve, q_p, q_t


@app.cell(hide_code=True)
def _(C, PART_COLORS, Rectangle, mo, np, plt, pt, q_curve, q_p, q_t, time):
    _t0 = time.perf_counter()
    _q = pt.quadtree(pt.front_criterion(q_t.value), 7, 2, curve=q_curve.value)
    _parts = pt.sfc_partition(np.ones(_q.n_leaves), q_p.value)
    _t1 = time.perf_counter()
    _A = _q.adjacency()
    _qual = pt.partition_quality(_parts, _A)
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 5))
    _h = 2.0**-_q.max_level
    for _ax, _show_curve in ((_ax1, False), (_ax2, True)):
        for _k in range(_q.n_leaves):
            _ax.add_patch(
                Rectangle(
                    (_q.col[_k] * _h, _q.row[_k] * _h),
                    _q.size[_k],
                    _q.size[_k],
                    facecolor=PART_COLORS(_parts[_k] % 20)
                    if not _show_curve
                    else "none",
                    edgecolor=C["mesh"],
                    lw=0.3,
                )
            )
        _ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[], yticks=[])
        _ax.grid(False)
    _c = _q.centers
    _ax2.plot(_c[:, 0], _c[:, 1], color=C[q_curve.value], lw=0.8)
    _ax1.set_title(f"{_q.n_leaves} leaves on {q_p.value} processes")
    _ax2.set_title(f"the {q_curve.value} curve through the leaves")
    _fig.tight_layout()
    _counts = np.bincount(_parts)
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Leaves per process: {_counts.min()} to {_counts.max()} (imbalance
    {_qual.imbalance:.3f}); {_qual.edge_cut} of {len(_A)} leaf adjacencies
    cross between processes; building the tree and the partition took
    {1000 * (_t1 - _t0):.1f} ms.

    **What to notice:** the pieces follow the front, each one a compact
    clump of small leaves plus a few large ones. Move the front: the tree
    and the partition change completely and are recomputed in
    milliseconds, which is why adaptive codes (p4est, Peano and many
    others) use curves. With Morton the pieces can fall apart into
    disconnected bits (look for a colour in two places); with Hilbert
    consecutive leaves always share an edge, so every piece, a run of
    consecutive leaves, is connected.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(np, pt, time):
    CMP_N = 16
    CMP_E = pt.grid_edges(CMP_N)
    _pts = np.column_stack(np.divmod(np.arange(CMP_N**2), CMP_N)[::-1]).astype(float)
    CMP_P = [2, 4, 8, 16, 32, 64]
    CMP = {}
    CMP_TIME = {}
    for _name, _make in (
        ("strips", lambda p: pt.strip_partition(CMP_N, p)),
        ("row-major curve", lambda p: pt.curve_partition(4, p, "row_major")),
        ("Morton", lambda p: pt.curve_partition(4, p, "morton")),
        ("Hilbert", lambda p: pt.curve_partition(4, p, "hilbert")),
        ("coordinate bisection", lambda p: pt.recursive_coordinate_bisection(_pts, p)),
        (
            "spectral bisection",
            lambda p: pt.recursive_spectral_bisection(CMP_E, CMP_N**2, p),
        ),
    ):
        _t = time.perf_counter()
        CMP[_name] = {p: _make(p) for p in CMP_P}
        CMP_TIME[_name] = (time.perf_counter() - _t) / len(CMP_P)
    return CMP, CMP_E, CMP_N, CMP_P, CMP_TIME


@app.cell(hide_code=True)
def _(CMP_P, mo):
    c_p = mo.ui.slider(steps=CMP_P, value=8, label="processes p", show_value=True)
    mo.vstack(
        [
            mo.md(r"""
    ## 4. Curves against graph partitioning

    Six ways to cut the 16 × 16 grid:

    - **strips** are the 1D decomposition;
    - the three **curves** cut their line into equal pieces;
    - **recursive coordinate bisection** halves the longer side of the
      bounding box at the median;
    - **recursive spectral bisection** halves at the median of the Fiedler
      vector
      ([chapter 7 bonus](https://lukapiljic.github.io/numerics-explorer/07_bonus_eigenvalues/)),
      the eigenvector of the graph Laplacian to its second smallest
      eigenvalue: of all unit vectors orthogonal to the constant one it varies
      least across edges.

    The spectral split is a relaxed minimum cut. Each cut costs a sparse
    eigenvalue problem (Lanczos on the CSR Laplacian; the smallest Ritz pair
    by bisection on Sturm counts).
    """),
            c_p,
        ]
    )
    return (c_p,)


@app.cell(hide_code=True)
def _(C, CMP, CMP_E, CMP_N, CMP_P, CMP_TIME, c_p, draw_parts, mo, plt, pt):
    _p = c_p.value
    _names = ["strips", "Morton", "Hilbert", "spectral bisection"]
    _fig = plt.figure(figsize=(12, 6.4))
    _gs = _fig.add_gridspec(2, 4, height_ratios=[1, 1.15])
    for _k, _name in enumerate(_names):
        _ax = _fig.add_subplot(_gs[0, _k])
        _q = pt.partition_quality(CMP[_name][_p], CMP_E)
        draw_parts(_ax, CMP[_name][_p], CMP_N, f"{_name}\ncut {_q.edge_cut}")
    _ax = _fig.add_subplot(_gs[1, 1:3])
    _roles = {
        "strips": "strips",
        "row-major curve": "row_major",
        "Morton": "morton",
        "Hilbert": "hilbert",
        "coordinate bisection": "rcb",
        "spectral bisection": "spectral",
    }
    for _name, _parts in CMP.items():
        _pp = [p for p in CMP_P if _name != "strips" or p <= CMP_N]
        _cuts = [pt.partition_quality(_parts[p], CMP_E).edge_cut for p in _pp]
        _ax.loglog(
            _pp,
            _cuts,
            marker="o",
            ms=4,
            color=C[_roles[_name]],
            ls="--"
            if _name in ("row-major curve", "coordinate bisection", "Morton")
            else "-",
            label=_name,
        )
    _ax.axvline(_p, color=C["reference"], lw=0.8)
    _ax.set_xscale("log", base=2)
    _ax.xaxis.set_minor_formatter(plt.NullFormatter())
    _ax.yaxis.set_minor_formatter(plt.NullFormatter())
    _ax.set(xlabel="processes p", ylabel="edge cut", title="Communication against p")
    _ax.legend(fontsize=7, ncol=2)
    _fig.tight_layout()
    _rows = "\n".join(
        f"    | {_name} | {_q.edge_cut} | {_q.max_boundary} | {_q.imbalance:.2f} "
        f"| {1000 * CMP_TIME[_name]:.1f} |"
        for _name, _parts in CMP.items()
        for _q in [pt.partition_quality(_parts[_p], CMP_E, p=_p)]
    )
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    | method | edge cut | busiest process's cut edges | imbalance | ms per partition |
    |---|---|---|---|---|
{_rows}

    **What to notice:** strips cost $(p-1)N$ cut edges, which grows linearly
    in $p$ up to $p = N$ (there are only $N$ rows: for larger $p$ the other
    processes stay empty). Compact 2D pieces cost about $2(\sqrt p - 1)N$. For
    $p = 4^k$ the Hilbert and Morton pieces are exactly the square blocks.

    At $p = 2$ strips, Morton and Hilbert tie, because half of either curve is
    half of the square; from $p = 4$ on the two curves cut fewer edges at
    every $p$ of the slider. (Between powers of two strips can still win:
    three strips cut fewer edges than a curve's three crooked pieces.)

    Spectral bisection is the most expensive by orders of magnitude; on a
    perfectly square grid its Fiedler eigenvalue is double (the x and y
    modes), so the computed vector may be any mix of the two and the cut can
    come out diagonal. Its strength shows on irregular meshes, below.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo, np, pt, time):
    _q = pt.quadtree(pt.front_criterion(0.1), 7, 2)
    _A = _q.adjacency()
    _rows, _ms = [], []
    for _p in (4, 16):
        _out = []
        for _name, _make in (
            ("Hilbert", lambda p: pt.sfc_partition(np.ones(_q.n_leaves), p)),
            (
                "coordinate bisection",
                lambda p: pt.recursive_coordinate_bisection(_q.centers, p),
            ),
            (
                "spectral bisection",
                lambda p: pt.recursive_spectral_bisection(_A, _q.n_leaves, p),
            ),
        ):
            _t = time.perf_counter()
            _parts = _make(_p)
            _dt = time.perf_counter() - _t
            _qq = pt.partition_quality(_parts, _A)
            _out.append(f"{_qq.edge_cut} ({1000 * _dt:.1f} ms)")
            _ms.append(1000 * _dt)
        _rows.append(f"    | {_p} | " + " | ".join(_out) + " |")
    _table = "\n".join(_rows)
    _t_curve, _t_rcb, _t_spectral = _ms[-3:]  # at p = 16
    mo.md(rf"""
    ### On the adaptive mesh

    The quadtree of section 3 ({_q.n_leaves} leaves, {len(_A)} adjacencies),
    every leaf one unit of work:

    | p | Hilbert | coordinate bisection | spectral bisection |
    |---|---|---|---|
{_table}

    **What to notice:** on this mesh spectral bisection, which sees the edges,
    finds clearly smaller cuts than the curve. Seeing the edges is not the
    whole story: coordinate bisection knows only the leaf centres, also beats
    the curve, and at $p = 4$ even beats spectral bisection.

    Spectral bisection also costs far more time: at $p = 16$ it takes
    {_t_spectral:.0f} ms, against {_t_rcb:.1f} ms for coordinate bisection and
    {_t_curve:.1f} ms for the curve's prefix sum.

    Graph partitioners such as METIS combine both worlds (multilevel
    coarsening plus local refinement). Which one to use depends on how often
    the mesh changes: once per run, partition the graph; every few steps, use
    the curve.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. The Sierpinski curve on triangle meshes

    The finite element meshes of chapter 2.5 are not quadtrees but
    triangles, refined by **newest vertex bisection**: a triangle
    $(v_0, v_1, v_2)$ is cut at the midpoint $m$ of its refinement edge
    $v_1 v_2$ into $(m, v_0, v_1)$ and $(m, v_2, v_0)$. Every mesh this
    produces is the set of leaves of a binary forest, one tree per coarse
    triangle, and that forest carries its own space-filling curve.

    Let the curve run through every triangle from one end of its refinement
    edge to the other. Entering at $v_1$, it first passes through the child
    that holds $v_1$, leaves it at $v_0$, and runs through the other child to
    $v_2$; entering at $v_2$, it visits the two children the other way round.
    A depth-first traversal with this rule (`sp.sierpinski_order`, $O(m)$ for $m$
    triangles) lists the leaves so that **consecutive triangles share an
    edge**.

    The coarse triangles must chain the same way, so the L-shape here has all
    its diagonals through the re-entrant corner (`sp.l_shape_macro`).

    The mesh below is the adaptive solution of $-\Delta u = 0$ with the
    corner singularity $u = r^{2/3} \sin(2\theta/3)$ (chapter 2.5): each
    step solves, estimates the error per triangle, marks and bisects.
    Cutting its curve into $p$ pieces with equal numbers of triangles
    partitions the mesh.
    """)
    return


@app.cell(hide_code=True)
def _(fem, np, sp, viz):
    sierp_coarse = sp.l_shape_macro()
    _start = sierp_coarse
    for _ in range(2):  # every coarse node is on the boundary: no unknowns yet
        _start = fem.refine_marked(_start, np.arange(_start.n_triangles))
    _u, _ = fem.l_shape_solution()
    _steps = fem.adaptive_poisson(
        _start, lambda X: np.zeros(X.shape[:-1]), _u, steps=9 if viz.fast_mode() else 17
    )
    sierp_meshes = [_s.result.mesh for _s in _steps]
    return sierp_coarse, sierp_meshes


@app.cell
def _(mo, sierp_meshes):
    _last = len(sierp_meshes) - 1
    sierp_step = mo.ui.slider(
        0, _last, value=min(12, _last), label="adaptive steps", show_value=True
    )
    sierp_p = mo.ui.slider(2, 16, value=8, label="parts p", show_value=True)
    return sierp_p, sierp_step


@app.cell(hide_code=True)
def _(
    C,
    PART_COLORS,
    mo,
    np,
    plt,
    pt,
    sierp_coarse,
    sierp_meshes,
    sierp_p,
    sierp_step,
    sp,
    time,
    viz,
):
    _mesh = sierp_meshes[sierp_step.value]
    _p = sierp_p.value
    _curve = sp.sierpinski_order(_mesh, sierp_coarse)
    _t0 = time.perf_counter()  # the partition traverses the forest itself
    _parts = sp.sierpinski_partition(_mesh, sierp_coarse, _p)
    _ms = 1000 * (time.perf_counter() - _t0)
    _E = sp.dual_edges(_mesh)
    _q = pt.partition_quality(_parts, _E)
    _centroids = _mesh.points[_mesh.triangles].mean(axis=1)
    _q_rcb = pt.partition_quality(pt.recursive_coordinate_bisection(_centroids, _p), _E)
    # consecutive triangles along the curve: how many pairs share an edge?
    _TE = _mesh.triangle_edges[_curve.order]
    _shared = int(np.any(_TE[:-1, :, None] == _TE[1:, None, :], axis=(1, 2)).sum())
    _m = _mesh.n_triangles

    _zoom = 0.1
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for _ax, _lim, _lw in ((_axes[0], 1.0, 0.7), (_axes[1], _zoom, 1.1)):
        _ax.tripcolor(
            _mesh.points[:, 0],
            _mesh.points[:, 1],
            _mesh.triangles,
            facecolors=(_parts % 20).astype(float),
            cmap=PART_COLORS,
            vmin=0,
            vmax=19,
            edgecolors=C["mesh"],
            linewidth=0.15,
        )
        _ax.plot(
            _curve.points[:, 0], _curve.points[:, 1], color=C["sierpinski"], lw=_lw
        )
        _ax.set(
            xlim=(-_lim, _lim),
            ylim=(-_lim, _lim),
            aspect="equal",
            xticks=[],
            yticks=[],
        )
        _ax.grid(False)
    _axes[0].plot(
        [-_zoom, _zoom, _zoom, -_zoom, -_zoom],
        [-_zoom, -_zoom, _zoom, _zoom, -_zoom],
        color=C["guide"],
        lw=1,
    )
    _axes[0].set_title(f"{_m} triangles in {_p} parts")
    _axes[1].set_title(f"zoom on the corner, |x|, |y| < {_zoom}")
    _fig.tight_layout()

    if _q.edge_cut < _q_rcb.edge_cut:
        _cmp = (
            f"fewer than the {_q_rcb.edge_cut} of recursive coordinate "
            "bisection on the centroids"
        )
    elif _q.edge_cut > _q_rcb.edge_cut:
        _cmp = (
            f"{_q.edge_cut - _q_rcb.edge_cut} more than the {_q_rcb.edge_cut} "
            "of recursive coordinate "
            "bisection on the centroids, which sees the geometry directly"
        )
    else:
        _cmp = "the same as recursive coordinate bisection on the centroids"
    _lo, _hi = int(_curve.level.min()), int(_curve.level.max())
    if _hi > _lo:
        _levels = (
            f"The triangles sit {_lo} to {_hi} bisections below the coarse "
            "ones, the finest at the re-entrant corner, where the estimator "
            "puts the error; the curve crowds in there and the parts shrink "
            "to fit."
        )
    else:
        _levels = (
            f"Before any adaptive step all triangles sit {_hi} bisections "
            "below the coarse ones; move the step slider to refine."
        )
    if _shared == _m - 1:
        _conn = (
            f"All {_shared} of the {_m - 1} consecutive pairs along the curve "
            "share an edge, so every part, a stretch of the curve, is connected."
        )
    else:
        _conn = (
            f"{_shared} of the {_m - 1} consecutive pairs along the curve share "
            f"an edge; at the other {_m - 1 - _shared} the curve jumps, so a "
            "part can fall apart into pieces."
        )
    _note = rf"""
    {_conn} {_levels}
    Traversal and partition took {_ms:.1f} ms. The edge cut is
    {_q.edge_cut} of {len(_E)} interior edges, {_cmp}. The imbalance
    {_q.imbalance:.3f} is the rounding of {_m} triangles into {_p} parts:
    when the mesh changes, the parts are recomputed, not repaired.
    """
    viz.experiment(
        [sierp_step, sierp_p],
        _fig,
        mo.md(_note),
        readout=("edge cut, imbalance", f"{_q.edge_cut}, {_q.imbalance:.3f}"),
    )
    return


@app.cell(hide_code=True)
def _(inspect, mo, pt, sfc, sp):
    _funcs = [
        sfc.hilbert_index,
        pt.curve_partition,
        pt.quadtree,
        pt.recursive_spectral_bisection,
        sp.sierpinski_order,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 6. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part3/ch11_space_filling_curves/` and, from Part 1,
    `src/numprog/part1/ch08_hardware/`) and tested in
    `tests/part3/ch11_space_filling_curves/` and `tests/part1/ch08_hardware/`.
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
    ## 7. Three takeaways

    1. **A space-filling curve turns a 2D problem into a 1D one.** The
       index of a cell is a few bit operations (interleaving for Morton, a
       quadrant grammar for Hilbert), and the Hilbert curve's pieces are
       compact (Hölder exponent ½).
    2. **Partitioning along a curve is a prefix sum.** It balances any
       weights to within one cell, costs $O(n)$, and is redone in
       milliseconds when an adaptive mesh changes. On bisection meshes the
       Sierpinski curve comes free with the refinement tree, and its pieces
       are connected.
    3. **Graph partitioning can cut fewer edges, at a much higher price.**
       Spectral bisection solves an eigenvalue problem per cut. On the
       regular grid it does not even cut fewer edges than the Hilbert and
       Morton curves; it can pay off for irregular meshes that are
       partitioned once.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Connections to other chapters

    - **Chapter 7 (eigenvalues) and its
      [bonus](https://lukapiljic.github.io/numerics-explorer/07_bonus_eigenvalues/):**
      the Fiedler vector, Lanczos and Sturm sequences are the engine of
      spectral bisection.
    - **Chapter 8 (hardware):** the same curves order memory for the cache.
    - **Sparse grids:** hierarchical bases also halve intervals again and
      again, but in each direction on its own: products of 1D binary trees
      instead of a quadtree.
    - **Chapter 3.4 (parallel algorithms):** the edge cut estimates the halo
      exchange's message volume (a cell with several edges into the same part
      is sent only once); the imbalance is Amdahl-like waiting.
    - **Chapter 3.2 (particles):** Barnes–Hut sorts the particles by
      Morton code and builds its tree on the same quadtree.
    - **Chapter 2.5 (finite elements):** newest vertex bisection builds the
      adaptive triangle meshes whose bisection forest the Sierpinski curve
      traverses.
    - **Chapter 3.5 (sparse and HPC linear algebra):** additive Schwarz
      preconditioners use these partitions as subdomains.
    """)
    return


@app.cell
def _(mo):
    from numprog import exercises

    _names = exercises.names(11)
    practice_kind = mo.ui.dropdown(options=_names, value=_names[0], label="exercise")
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 9. Practice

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
        data=lambda: exercises.worksheet_pdf([11], count=6, seed=practice_new.value),
        filename="worksheet_3.1.pdf",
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
