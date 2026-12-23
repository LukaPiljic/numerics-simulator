import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="3.5 - Sparse and HPC Linear Algebra",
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
    from numprog.part1.ch06_iterative_methods import iterative as it
    from numprog.part1.ch06_iterative_methods import sparse
    from numprog.part2.ch16_finite_elements import fem
    from numprog.part3.ch11_space_filling_curves import partition as pt
    from numprog.part3.ch18_sparse_hpc_linalg import dense_blocked as db
    from numprog.part3.ch18_sparse_hpc_linalg import hpc_linalg as hl
    from numprog.part3.ch19_parallel_algorithms import parallel as par

    return db, fem, hl, it, mo, par, pt, sparse, viz


@app.cell
def _(viz):
    import inspect
    import time

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    C = viz.COLORS
    return C, inspect, np, plt, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 3.5 · Sparse and HPC Linear Algebra

    Chapter 6 counted iterations, chapter 8 explained why flops are cheap and
    memory is not, and chapter 3.4 priced messages. This chapter puts them
    together for the workhorse of scientific computing: solving a large
    sparse system $Ax = b$ on a parallel machine, such as the finite element
    matrices of chapter 2.5.

    **In this chapter**

    - how a sparse matrix is stored and moved, and how a good ordering keeps
      a direct solver sparse;
    - preconditioners that make Krylov methods converge fast: incomplete LU,
      domain decomposition, algebraic multigrid;
    - waiting less: dot products fused, overlapped and batched, and low
      precision for the heavy lifting;
    - dense factorisations that move less data: the same flops, regrouped
      into blocks;
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live. Only 1b
    shows measurements stored with the package.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Formats and memory traffic

    **CSR** stores the non-zeros row by row with their column indices and
    a row pointer. **ELL** pads every row to the same length and stores two
    dense $n \times w$ arrays: no row pointer, every row the same shape,
    which is what GPUs want (one thread per row, all in lock-step). The
    price is padding, which a few long rows make expensive.

    In both, one SpMV moves at least 12 bytes per non-zero (value and column
    index) for 2 flops: an arithmetic intensity of at most 1/6 flop/byte,
    about 1/8 once the vectors are counted. That is far to the left on the
    roofline of the
    [chapter 8 bonus](https://lukapiljic.github.io/numerics-explorer/08_bonus_hardware/).
    """)
    return


@app.cell(hide_code=True)
def _(mo, np, plt, sparse, viz):
    _D = np.array([[4, 0, 0, 1, 0], [0, 5, 0, 0, 0], [2, 0, 6, 3, 9],
                   [0, 0, 0, 7, 0], [0, 1, 0, 0, 8]])  # fmt: skip
    _r, _c = np.nonzero(_D)
    _A = sparse.COOMatrix(_r, _c, _D[_r, _c].astype(float), _D.shape).to_csr()
    _E = sparse.ELLMatrix.from_csr(_A)
    _len = np.diff(_A.indptr)
    _cols = [viz.BLUE, viz.ORANGE, viz.AQUA, viz.VIOLET, viz.GRAY]
    _fig, _axes = plt.subplots(1, 3, figsize=(10.5, 2.9), width_ratios=[5.2, 11.4, 9.2])
    viz.sketch(*_axes)

    def _box(ax, x, y, text, color, alpha=0.35):
        ax.add_patch(plt.Rectangle((x, -y), 1, -1, fc=color, alpha=alpha, lw=0))
        ax.add_patch(
            plt.Rectangle((x, -y), 1, -1, fill=False, ec=viz.TEXT_SECONDARY, lw=0.8)
        )
        ax.text(x + 0.5, -y - 0.5, text, ha="center", va="center", fontsize=9.5)

    for _i in range(5):
        for _j in range(5):
            _v = _D[_i, _j]
            _box(_axes[0], _j, _i, str(_v) if _v else "", _cols[_i] if _v else "none")
    _axes[0].set(xlim=(-0.1, 5.1), ylim=(-5.4, 0.3), title="matrix")
    _row = np.repeat(np.arange(5), _len)
    for _k, _i in enumerate(_row):
        _box(_axes[1], _k, 0.6, f"{_A.data[_k]:.0f}", _cols[_i])
        _box(_axes[1], _k, 2.4, str(_A.indices[_k]), _cols[_i])
    for _k, _v in enumerate(_A.indptr):
        _box(_axes[1], _k, 4.2, str(_v), _cols[_k] if _k < 5 else "none")
    for _y, _t in ((0.5, "values"), (2.3, "columns"), (4.1, "row starts")):
        _axes[1].text(0, -_y, _t, color=viz.TEXT_SECONDARY, va="bottom", fontsize=9)
    _axes[1].set(xlim=(-0.2, 11.2), ylim=(-5.4, 0.3), title="CSR: rows end to end")
    _w = _E.data.shape[1]
    for _i in range(5):
        for _j in range(_w):
            _real = _j < _len[_i]
            _box(
                _axes[2],
                _j,
                _i,
                f"{_E.data[_i, _j]:.0f}" if _real else "·",
                _cols[_i] if _real else "none",
            )
            _box(
                _axes[2],
                _j + _w + 0.8,
                _i,
                str(_E.indices[_i, _j]) if _real else "·",
                _cols[_i] if _real else "none",
            )
    _axes[2].set(
        xlim=(-0.2, 2 * _w + 1), ylim=(-5.4, 0.3), title="ELL: values, columns"
    )
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(r"""
    Each colour is one matrix row, and the dots are ELL's padding: one long row
    makes all the others pay.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    f_matrix = mo.ui.dropdown(
        options=["5-point Poisson", "FEM, uniform L-shape", "FEM, adaptive L-shape"],
        value="FEM, adaptive L-shape",
        label="matrix",
    )
    mo.vstack(
        [
            f_matrix,
        ]
    )
    return (f_matrix,)


@app.cell(hide_code=True)
def _(C, f_matrix, fem, mo, np, plt, sparse):
    if f_matrix.value == "5-point Poisson":
        _A = sparse.poisson_2d_csr(40)
    else:
        _m = fem.refine_uniform(fem.l_shape_mesh(4))
        if "adaptive" in f_matrix.value:
            _ul, _ = fem.l_shape_solution()
            _m = fem.adaptive_poisson(
                fem.l_shape_mesh(2), lambda X: 0 * X[:, 0], _ul, steps=14
            )[-1].result.mesh
        _A = fem.stiffness_matrix(_m).submatrix(_m.free)
    _E = sparse.ELLMatrix.from_csr(_A)
    _len = np.diff(_A.indptr)
    _fig, _ax = plt.subplots(figsize=(6.5, 3))
    _ax.hist(_len, bins=np.arange(_len.min(), _len.max() + 2) - 0.5, color=C["fem"])
    _ax.axvline(_E.width, color=C["uniform"], ls="--", label=f"ELL width {_E.width}")
    _ax.set(xlabel="non-zeros per row", ylabel="rows", title=f"{_A.shape[0]} rows")
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _bc, _be = sparse.spmv_bytes(_A), sparse.spmv_bytes(_E)
    _bw = 20e9  # bytes/s, a typical single-socket DRAM bandwidth
    _ic, _ie = 2 * _A.nnz / _bc, 2 * _A.nnz / _be
    _row_csr = (
        f"    | CSR | {_A.nnz} | {_bc} | {_ic:.3f} | {_ic * _bw / 1e9:.1f} GFLOP/s |"
    )
    _pad = 100 * (_E.stored / _A.nnz - 1)
    _row_ell = (
        f"    | ELL | {_E.stored} ({_pad:.0f} % padding) | {_be} | {_ie:.3f} | "
        f"{_ie * _bw / 1e9:.1f} GFLOP/s |"
    )
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    | format | stored entries | bytes per SpMV | flops / byte | bound at 20 GB/s |
    |---|---|---|---|---|
{_row_csr}
{_row_ell}

    **What to notice:** whatever the format, SpMV is memory-bound: at
    about 1/8 flop/byte a core that could do 50 GFLOP/s gets a few.

    The 5-point matrix has (almost) equal rows and ELL costs nothing extra.
    The rows of the adaptive mesh of chapter 2.5 are uneven, and ELL pays for
    its longest row in every row: about a third of extra storage. Production
    codes use hybrids (ELL for the regular part, CSR or COO for the rest) or
    sliced ELL.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo, np, plt, viz):
    from numprog.part1.ch08_hardware import hardware as _hw

    _tab = _hw.load_results("spmv")
    _fig, _ax = plt.subplots(figsize=(7.5, 4))
    _gbs, _sec = {}, {}
    for _v, _c in (("csr", viz.COLORS["uniform"]), ("ell", viz.COLORS["adaptive"])):
        _rs = sorted((r for r in _tab.records if r.variant == _v), key=lambda r: r.n)
        _N = np.array([r.n for r in _rs])
        # sparse.spmv_bytes without building up to 4 million rows: 12 bytes per
        # stored entry, 16 per row for x and y, 4 per row pointer (CSR)
        _rows = _N.astype(float) ** 2
        _bytes = 12 * 5 * _rows + 16 * _rows
        if _v == "csr":  # no neighbour across the four edges, but an indptr
            _bytes += 4 * (_rows + 1) - 12 * 4 * _N
        _sec[_v] = np.array([r.median_s for r in _rs])
        _gbs[_v] = _bytes / _sec[_v] / 1e9
        _ax.semilogx(_N**2, _gbs[_v], "o-", color=_c, label=_v.upper())
    _ax.set(xlabel="rows n = N²", ylabel="effective bandwidth [GB/s]",
            title="stored: one SpMV of the 5-point matrix, pinned core")  # fmt: skip
    _ax.legend()
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ### 1b. Measured: CSR against ELL

    `benchmarks/bench_spmv.py` compiled the loop kernels `csr_spmv_kernel`
    and `ell_spmv_kernel` with Numba and timed one product on grids from
    $16^2$ to $2048^2$ unknowns. Dividing `spmv_bytes` (the minimal traffic) by
    the time gives an effective bandwidth.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** ELL is faster than CSR on every size here, by
    {np.min(_sec["csr"] / _sec["ell"]):.1f}× to
    {np.max(_sec["csr"] / _sec["ell"]):.1f}×: every row has exactly five
    slots, so the inner loop has a fixed length and no `indptr` has to be
    read. The Poisson matrix has no long rows, so ELL pays almost nothing for
    padding; one dense row would change that.

    Both bandwidths are highest while the matrix fits in the
    {int(_tab.meta["l2_bytes"]) / 2**20:.0f} MB L2 cache (up to $128^2$ rows; at
    most {np.max(_gbs["ell"]):.0f} GB/s for ELL) and lower beyond it. The curves
    are not smooth, and at the largest size CSR reaches only
    {100 * _gbs["csr"][-1] / _gbs["ell"][-1]:.0f} % of ELL's bandwidth from the
    same memory: there its loop overhead, not the memory alone, sets the
    speed. Measured on {_tab.meta["cpu"]}, {_tab.meta["date"]}.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    o_N = mo.ui.slider(steps=[7, 15, 31], value=15, label="grid N", show_value=True)
    mo.vstack(
        [
            mo.md(r"""
    ## 2. Orderings and fill-in

    Cholesky on a sparse matrix creates **fill-in**: eliminating unknown
    $j$ connects all its remaining neighbours. How much depends on the
    order of the unknowns, and a good order can be found from the graph
    alone (the factor's pattern is computed by `symbolic_cholesky` without
    a single flop):

    - **natural** (row by row): bandwidth $N$, and everything inside the
      band fills in, $O(N^3)$ entries;
    - **reverse Cuthill–McKee:** breadth-first search from a peripheral
      node; small bandwidth for *any* numbering, even a shuffled one;
    - **nested dissection:** cut the grid with a separator, order both
      halves first (recursively) and the separator last. Eliminating the
      halves never connects them: $O(N^2 \log N)$ entries.
    """),
            o_N,
        ]
    )
    return (o_N,)


@app.cell(hide_code=True)
def _(hl, np, sparse):
    FILL_N = [7, 15, 31, 63]
    FILL = {"natural": [], "RCM": [], "nested dissection": []}
    for _N in FILL_N:
        _A = sparse.poisson_2d_csr(_N)
        FILL["natural"].append(hl.symbolic_cholesky(_A).nnz_L)
        FILL["RCM"].append(hl.symbolic_cholesky(_A, hl.reverse_cuthill_mckee(_A)).nnz_L)
        FILL["nested dissection"].append(
            hl.symbolic_cholesky(_A, hl.nested_dissection_grid(_N)).nnz_L
        )
    FILL = {k: np.array(v) for k, v in FILL.items()}
    return FILL, FILL_N


@app.cell(hide_code=True)
def _(C, FILL, FILL_N, hl, mo, np, o_N, plt, sparse, viz):
    _N = o_N.value
    _A = sparse.poisson_2d_csr(_N)
    _shuffle = np.random.default_rng(0).permutation(_N * _N)
    _As = _A.permuted(_shuffle)
    _orders = {
        "natural": None,
        "shuffled": _shuffle,
        "RCM of the shuffled": _shuffle[hl.reverse_cuthill_mckee(_As)],
        "nested dissection": hl.nested_dissection_grid(_N),
    }
    _fig = plt.figure(figsize=(12, 6.5))
    _gs = _fig.add_gridspec(2, 4, height_ratios=[1, 1.1])
    _rows, _nnz = [], {}
    for _k, (_name, _perm) in enumerate(_orders.items()):
        _B = _A if _perm is None else _A.permuted(_perm)
        _f = hl.symbolic_cholesky(_B)
        _nnz[_name] = _f.nnz_L
        _ax = _fig.add_subplot(_gs[0, _k])
        viz.spy(_ax, _B, markersize=max(0.5, 60 / _N), color=C["fem"])
        _ax.set(xticks=[], yticks=[])
        _ax.set_title(f"{_name}\nbandwidth {hl.bandwidth(_B)}", fontsize=9)
        _rows.append(f"    | {_name} | {hl.bandwidth(_B)} | {_f.nnz_L} | {_f.fill} |")
    _ax = _fig.add_subplot(_gs[1, 1:3])
    _n = np.array(FILL_N, dtype=float)
    _roles = {"natural": "naive", "RCM": "rcb", "nested dissection": "fem"}
    for _name, _vals in FILL.items():
        _ax.loglog(_n, _vals, "o-", color=C[_roles[_name]], label=_name)
    viz.loglog_reference(_ax, _n, 3, (_n[-1], FILL["natural"][-1] * 1.5), "N³")
    _ax.loglog(
        _n,
        FILL["nested dissection"][-1]
        * 0.6
        * (_n**2 * np.log2(_n))
        / (_n[-1] ** 2 * np.log2(_n[-1])),
        ":",
        color=C["reference"],
        label="N² log N",
    )
    _ax.set(xlabel="grid side N", ylabel="non-zeros of L", title="Size of the factor")
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _table = "\n".join(_rows)
    _ratio = FILL["natural"][-1] / FILL["nested dissection"][-1]
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    | ordering | bandwidth | non-zeros of L | fill-in |
    |---|---|---|---|
{_table}

    **What to notice:** the same matrix, four pictures. A random numbering
    scatters the non-zeros everywhere and the factor fills in most: here
    {_nnz["shuffled"] / _nnz["natural"]:.1f} times as many entries as in the
    natural order, and the ratio grows with N. RCM recovers a band from it
    without knowing the grid.

    Nested dissection looks messy (the separators sit at the end) but fills
    in least once the grid is large enough (from N = 15 on; at N = 7 RCM is
    slightly ahead). At N = 63 its factor is {_ratio:.1f}× smaller than the
    banded one, and the gap grows like $N / \log N$.

    The sparse direct solvers used by many FEM packages (MUMPS, PARDISO,
    CHOLMOD) can use nested dissection orderings computed by graph
    partitioners, the separators of chapter 3.1; minimum-degree orderings are
    a common alternative.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fem, hl, it, np, pt, time):
    PREC_N = [8, 16, 32, 64]
    PREC = {
        k: [] for k in ("CG", "ILU(0)", "Schwarz, 1 level", "Schwarz, 2 levels", "AMG")
    }
    PREC_T = {k: 0.0 for k in PREC}
    PREC_DOFS = []
    for _n in PREC_N:
        _m = fem.square_mesh(_n)
        _K = fem.stiffness_matrix(_m).submatrix(_m.free)
        _b = np.ones(_K.shape[0])
        PREC_DOFS.append(_K.shape[0])
        _parts = pt.recursive_coordinate_bisection(_m.points[_m.free], 16)
        for _name in PREC:
            if _n == 64 and _name in (
                "ILU(0)",
                "Schwarz, 1 level",
                "Schwarz, 2 levels",
            ):
                PREC[_name].append(np.nan)  # pure-Python sweeps: too slow live
                continue
            _t = time.perf_counter()
            if _name == "CG":
                _r = it.cg(_K, _b, tol=1e-8)
            else:
                if _name == "ILU(0)":
                    _M = hl.ilu0(_K)
                elif _name == "AMG":
                    _M = hl.smoothed_aggregation_amg(_K).preconditioner()
                else:
                    _M = hl.additive_schwarz(_K, _parts, 1, _name.endswith("levels"))
                _r = it.pcg(_K, _b, _M, tol=1e-8)
            if _n == 32:
                PREC_T[_name] = time.perf_counter() - _t
            PREC[_name].append(_r.iterations)
    return PREC, PREC_DOFS, PREC_N, PREC_T


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Preconditioners: from incomplete LU to algebraic multigrid

    CG on a FEM matrix needs $O(1/h)$ iterations (chapter 2.5). A
    preconditioner $M \approx A$ that is cheap to apply changes that:

    - **ILU(0):** Gaussian elimination that drops every entry outside the
      pattern of $A$. Cheap, sequential, and only a constant factor better.
    - **Additive Schwarz:** solve exactly on overlapping subdomains (the
      partitions of chapter 3.1, here 16 by coordinate bisection) and add
      the pieces up. Perfectly parallel; information moves one subdomain
      per iteration. A **coarse space** (one constant per subdomain) moves
      it everywhere at once.
    - **Smoothed aggregation AMG:** multigrid without a grid. Group
      strongly connected unknowns into aggregates, build a prolongation
      that is constant on each and smoothed by one Jacobi step, form the
      coarse matrix $P^T A P$, repeat. A V-cycle then removes all error
      frequencies in $O(\text{nnz})$ work.
    """)
    return


@app.cell(hide_code=True)
def _(C, PREC, PREC_DOFS, PREC_N, PREC_T, fem, hl, mo, np, plt, viz):
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    _roles = {
        "CG": "naive",
        "ILU(0)": "pcg_ssor",
        "Schwarz, 1 level": "rcb",
        "Schwarz, 2 levels": "pcg_sgs",
        "AMG": "adaptive",
    }
    _dofs = np.array(PREC_DOFS, dtype=float)
    for _name, _its in PREC.items():
        _ax1.loglog(
            _dofs,
            _its,
            marker="o",
            color=C[_roles[_name]],
            ls="--" if _name == "Schwarz, 1 level" else "-",
            label=_name,
        )
    viz.loglog_reference(
        _ax1, _dofs, 0.5, (_dofs[0], PREC["CG"][0]), r"$N^{1/2} \sim 1/h$"
    )
    _ax1.set(
        xlabel="unknowns", ylabel="iterations to 1e-8", title="Iterations against size"
    )
    _ax1.legend(fontsize=8)
    _m = fem.square_mesh(24)
    _K = fem.stiffness_matrix(_m).submatrix(_m.free)
    _amg = hl.smoothed_aggregation_amg(_K)
    _agg = _amg.aggregates[0]
    _pts = _m.points[_m.free]
    _colors = np.random.default_rng(1).permutation(_agg.max() + 1)[_agg]
    _ax2.scatter(_pts[:, 0], _pts[:, 1], c=_colors, cmap="tab20", s=22)
    _ax2.set(
        aspect="equal",
        xticks=[],
        yticks=[],
        title=f"AMG aggregates: {len(_agg)} → {_agg.max() + 1} unknowns",
    )
    _ax2.grid(False)
    _fig.tight_layout()
    _rows = "\n".join(
        f"    | {_name} | "
        + " | ".join("–" if np.isnan(v) else str(int(v)) for v in _its)
        + f" | {1000 * PREC_T[_name]:.0f} |"
        for _name, _its in PREC.items()
    )
    _sizes = " → ".join(str(M.shape[0]) for M in _amg.A)
    _gain = np.subtract(PREC["Schwarz, 1 level"], PREC["Schwarz, 2 levels"])
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    | method | {" | ".join(f"n = {n}" for n in PREC_N)} | ms at n = 32 (setup + solve) |
    |---|{"---|" * len(PREC_N)}---|
{_rows}

    AMG hierarchy at n = 24: {_sizes} unknowns, operator complexity
    {_amg.operator_complexity:.2f} (the hierarchy costs that many times the
    storage of $A$).

    **What to notice:** from n = 16 on CG about doubles its iterations with
    every refinement, and ILU(0) only divides them by about two (on the tiny
    n = 8 mesh it does not help at all). Both Schwarz variants grow slowly,
    because the overlap stays one layer while the subdomains get bigger. With
    only 16 subdomains the coarse space changes the count by
    {np.nanmax(np.abs(_gain)):.0f} at most; it pays off when there are many
    subdomains to cross.

    AMG stays almost flat (a slow logarithmic growth), with about
    {_amg.operator_complexity:.1f}× the memory of $A$, built from the matrix
    alone: the aggregates on the right are blocks of a few neighbouring nodes,
    the "coarse grid" AMG invented. "–" marks sizes where the pure-Python
    sweeps of ILU and the dense subdomain solves are too slow to run live.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Krylov methods that wait less

    Plain CG needs two dot products per iteration, $p^T A p$ (for α) and
    $r^T r$ (for β, after the update with α). On $p$ processes each one is
    an allreduce that costs $\log_2 p$ latencies and cannot start before
    the previous step has finished. Two cures, both mathematically CG:

    - **pipelined CG** (Ghysels–Vanroose) rewrites the recurrences with
      auxiliary vectors so that both dot products are computed together
      and the next matrix-vector product does not depend on them: one
      reduction per step, overlapped with the matvec;
    - **s-step CG** builds a basis of $s$ Krylov vectors with $s$ matvecs
      and no communication, then does $s$ steps' worth of CG with the Gram
      matrices from **one** reduction. The basis is the catch: the powers
      $A^j r$ (monomial) all turn towards the dominant eigenvector and
      become numerically dependent; Newton and Chebyshev bases on the
      spectral interval (from a few Lanczos steps) stay independent.

    Test problem: the 5-point Poisson matrix, $31^2$ unknowns.
    """)
    return


@app.cell(hide_code=True)
def _(mo, np, par, plt, viz):
    _p, _alpha, _n, _gamma = (
        1024,
        1e-6,
        1000,
        1e-9,
    )  # processes, latency, rows each, flop
    _red = np.log2(_p) * _alpha  # one allreduce
    _mv, _dot, _axpy = 9 * _n * _gamma, 2 * _n * _gamma, 2 * _n * _gamma
    _ev, _t = [], 0.0
    for _ in range(3):  # CG: matvec, p.Ap, reduce, x and r, r.r, reduce, p
        for _kind, _d in (
            ("compute", _mv + _dot),
            ("comm", _red),
            ("compute", 2 * _axpy + _dot),
            ("comm", _red),
            ("compute", _axpy),
        ):
            _ev.append(par.Event(0, _kind, _t, _t + _d))
            _t += _d
    _s = 0.0
    for _ in range(3):  # pipelined: both dots, reduce during the matvec, 6 updates
        _ev.append(par.Event(1, "compute", _s, _s + 2 * _dot))
        _s += 2 * _dot
        _ev.append(par.Event(1, "compute", _s, _s + _mv))
        _ev.append(par.Event(2, "comm", _s, _s + _red))
        _s += max(_mv, _red)
        _ev.append(par.Event(1, "compute", _s, _s + 6 * _axpy))
        _s += 6 * _axpy
    _fig, _ax = plt.subplots(figsize=(9, 2.5))
    viz.gantt(_ax, _ev, 3)
    _ax.set_yticks(range(3), ["CG", "pipelined: work", "pipelined: reduction"])
    _ax.set_title(
        f"three steps on {_p} processes: {_t * 1e6:.0f} µs against {_s * 1e6:.0f} µs"
    )
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(r"""
    A model run with 1000 unknowns per process, a latency of 1 µs and 1 ns per
    flop. CG stands still during both reductions of a step; pipelined CG hides its
    single one behind the matrix-vector product and pays with more vector updates.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(hl, mo):
    k_basis = mo.ui.dropdown(options=list(hl.BASES), value="monomial", label="basis")
    k_s = mo.ui.slider(1, 16, step=1, value=10, label="s", show_value=True)
    mo.vstack(
        [
            mo.hstack([k_basis, k_s], justify="start", gap=2),
        ]
    )
    return k_basis, k_s


@app.cell(hide_code=True)
def _(C, hl, k_basis, k_s, mo, np, plt, sparse):
    _A = sparse.poisson_2d_csr(31)
    _b = np.random.default_rng(6).normal(size=961)
    _c = hl.cg_counted(_A, _b, tol=1e-10)
    _p = hl.pipelined_cg(_A, _b, tol=1e-10)
    _bounds = hl.eigenvalue_bounds(_A)
    _s = hl.s_step_cg(_A, _b, k_s.value, k_basis.value, tol=1e-10, bounds=_bounds)
    _fig, _ax = plt.subplots(figsize=(8, 4))
    _ax.semilogy(
        np.arange(len(_c.residuals)),
        _c.residuals,
        color=C["cg"],
        lw=2.5,
        label=f"CG: {_c.reductions} reductions",
    )
    _ax.semilogy(
        np.arange(len(_p.residuals)),
        _p.residuals,
        "--",
        color=C["uniform"],
        label=f"pipelined CG: {_p.reductions} reductions",
    )
    _ax.semilogy(
        np.arange(len(_s.residuals)) * k_s.value,
        _s.residuals,
        "o-",
        ms=4,
        color=C["spectral"],
        label=f"s-step CG, s = {k_s.value}, {k_basis.value}: "
        f"{_s.reductions} reductions",
    )
    _ax.set(
        xlabel="matrix-vector products",
        ylabel="relative residual (updated)",
        ylim=(1e-11, 10),
        title="Same Krylov space, different synchronisation",
    )
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _true = np.linalg.norm(_b - _A(_s.x)) / np.linalg.norm(_b)
    _status = (
        f"stopped after {_s.iterations} outer steps with the updated residual "
        r"below $10^{-10}$; the true residual "
        rf"$\lVert b - Ax \rVert / \lVert b \rVert$ is {_true:.1e}"
        if _s.converged
        else f"stopped after {_s.iterations} outer steps at residual "
        f"{_s.residuals[-1]:.1e}: the Gram matrix became numerically singular"
    )
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    s-step CG {_status}. Pipelined CG agrees with CG to
    {np.max(np.abs(_p.x - _c.x)):.0e} with half the reductions.

    **What to notice:** with s = 1 every basis is CG. With the monomial
    basis s-step CG follows CG up to about s = 6. From s = 7 on the basis
    vectors are so nearly parallel that the true residual stagnates earlier
    and earlier (about $10^{{-5}}$ at s = 10), although the updated one in the plot
    still falls. At s = 12 the method stops after a few outer steps, and from
    s = 13 on it does not get through the first one.

    Switch to Newton or Chebyshev and s = 16 works: CG's convergence with one
    reduction per 16 steps instead of 32. That is the communication-avoiding
    Krylov idea: trade extra local work for far fewer synchronisations, as
    long as the numerics survive. The extra work is about 8s flops per unknown
    and step (Gram matrices and conjugation), against about 20 for a whole CG
    step.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    t_alpha = mo.ui.slider(
        steps=[0.5, 1, 2, 5, 10, 20], value=2, label="latency α (µs)", show_value=True
    )
    t_n = mo.ui.dropdown(
        options={"10⁶ unknowns": 10**6, "10⁸ unknowns": 10**8},
        value="10⁶ unknowns",
        label="problem size",
    )
    mo.vstack(
        [
            mo.md(r"""
    ### What reductions cost at scale

    A performance model in chapter 3.4's α–β–γ style. One CG iteration on
    $p$ processes costs the local work (a 5-point SpMV and a few vector
    updates, about 20 flops and 100 bytes per unknown, memory-bound at
    10 GB/s per process) plus the reductions, each an allreduce of one
    number by recursive doubling, $\log_2 p \cdot \alpha$. Pipelined CG
    hides its single reduction behind the SpMV (time = max instead of
    sum); s-step CG pays one reduction per s steps.

    The model leaves out the extra local work of both, so their curves are
    optimistic.
    """),
            mo.hstack([t_alpha, t_n], justify="start", gap=2),
        ]
    )
    return t_alpha, t_n


@app.cell(hide_code=True)
def _(C, mo, np, par, plt, t_alpha, t_n):
    _ps = 2 ** np.arange(0, 17)
    _n = t_n.value
    _alpha = t_alpha.value * 1e-6
    _local = 100 * _n / _ps / 10e9  # seconds of memory traffic per iteration
    _red = np.array(
        [
            par.collective_cost("allreduce_recursive_doubling", int(p), 2, _alpha, 0.0)
            for p in _ps
        ]
    )
    _t_cg = _local + 2 * _red
    _t_pipe = np.maximum(_local, _red)
    _t_s8 = _local + _red / 8
    _fig, _ax = plt.subplots(figsize=(8, 4))
    for _t, _lab, _col in (
        (_t_cg, "CG (2 reductions)", C["cg"]),
        (_t_pipe, "pipelined CG (1, overlapped)", C["uniform"]),
        (_t_s8, "s-step CG, s = 8", C["spectral"]),
    ):
        _ax.loglog(_ps, _t_cg[0] / _t, "o-", ms=3, color=_col, label=_lab)
    _ax.loglog(_ps, _ps, ":", color=C["reference"], label="ideal")
    _ax.set_xscale("log", base=2)
    _ax.set(
        xlabel="processes p",
        ylabel="speedup over one process",
        title=f"Modelled strong scaling, {_n:.0e} unknowns",
    )
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _cross = _ps[np.argmax(2 * _red > _local)] if np.any(2 * _red > _local) else None
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    {
                "Beyond p = "
                + str(_cross)
                + " processes CG spends more time in its two "
                "reductions than in its computation."
                if _cross
                else "In this range the computation still dominates CG's reductions."
            }
    At p = {_ps[-1]}: CG reaches a speedup of {(_t_cg[0] / _t_cg[-1]):.0f},
    pipelined CG {(_t_cg[0] / _t_pipe[-1]):.0f}, s-step CG
    {(_t_cg[0] / _t_s8[-1]):.0f}.

    **What to notice:** the local work shrinks like $1/p$, the reduction
    latency grows like $\log p$: at some point CG stops scaling, however
    big the machine. Raising the latency or shrinking the problem moves
    that point to smaller $p$.

    At 50 % parallel efficiency, hiding the reduction buys a factor of about
    3 in processes in this model, and batching eight steps a factor of 10 or
    more. That is why the HPCG benchmark and modern solver libraries (PETSc's
    `pipecg`) care about exactly this.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    m_kappa = mo.ui.slider(1, 9, step=1, value=4, label="log₁₀ κ(A)", show_value=True)
    m_fmt = mo.ui.dropdown(
        options=["float32", "float16", "bfloat16"],
        value="float32",
        label="factorisation format",
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 5. Mixed precision: factorise cheap, refine exact

    GPUs and their tensor cores do float32, float16 and bfloat16 many times
    faster than float64. **Iterative refinement** (Wilkinson 1948) lets us use
    that speed without losing accuracy: factorise $A$ in low precision once,
    then repeat *residual in double, correction with the cheap factors, update
    in double*.

    Each step multiplies the error by about $c\,\kappa(A)\,u_{\text{low}}$,
    where $c$ depends on the size of the matrix and the pivot growth; for the
    matrices here it is of order one or smaller. As a rule of thumb the
    iteration reaches the accuracy of a double-precision solve when
    $\kappa(A)\,u_{\text{low}}$ is clearly below 1.

    The low-precision LU is simulated with chapter 1's `round_to_format`:
    every entry computed by an elimination update and every component of the
    triangular solves is rounded to the format.
    """),
            mo.hstack([m_kappa, m_fmt], justify="start", gap=2),
        ]
    )
    return m_fmt, m_kappa


@app.cell(hide_code=True)
def _(C, hl, m_fmt, m_kappa, mo, np, plt):
    _u = {"float32": 2.0**-24, "float16": 2.0**-11, "bfloat16": 2.0**-8}
    _n = 60
    _x = np.random.default_rng(3).normal(size=_n)
    _fig, _ax = plt.subplots(figsize=(8, 4))
    for _k, _col in zip(
        (m_kappa.value - 2, m_kappa.value, m_kappa.value + 2),
        (C["series_3"], C["series_2"], C["series_1"]),
        strict=True,
    ):
        if _k < 0:
            continue
        _A = hl.matrix_with_condition(_n, 10.0**_k, rng=1)
        _r = hl.mixed_precision_refinement(_A, _A @ _x, m_fmt.value, 10, _x)
        _ax.semilogy(
            _r.errors,
            "o-",
            color=_col,
            lw=2.5 if _k == m_kappa.value else 1.2,
            label=f"κ = 1e{_k}, κu = {10.0**_k * _u[m_fmt.value]:.1e}",
        )
    _ax.axhline(2.0**-53, color=C["reference"], ls=":", label="double precision")
    _ax.set(
        xlabel="refinement step",
        ylabel="relative error",
        ylim=(1e-17, 1e3),
        title=f"LU in {m_fmt.value}, residuals in double",
    )
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _ku = 10.0**m_kappa.value * _u[m_fmt.value]
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    For $\kappa = 10^{{{m_kappa.value}}}$ and {m_fmt.value}
    ($u$ = {_u[m_fmt.value]:.1e}): $\kappa u$ = {_ku:.1e}, {
                "which promises about "
                + f"{-np.log10(_ku):.1f}"
                + " digits per step (an estimate: the curve often gains more)."
                if _ku < 1
                else "above 1: convergence is no longer guaranteed, and well "
                "above 1 it fails."
            }

    **What to notice:** the first solve has an error of the order of
    $\kappa u_{{\text{{low}}}}$, often clearly smaller; each refinement step
    multiplies it by a similar factor again, until it reaches the accuracy
    that even a solve entirely in double precision would give. That is the
    plateau: with float32 about $10^{{-11}}$ for $\kappa = 10^6$, a little below
    the bound $\kappa(A)\,u_{{\text{{double}}}} = 10^{{-10}}$.

    float32 handles $\kappa$ up to about $10^7$; bfloat16, with only 8 bits,
    just $\kappa \lesssim 100$. Refinement needs the residual in high
    precision: that one $O(n^2)$ product per step is what buys back the digits
    that the $O(n^3)$ factorisation saved. The same idea runs the HPL-MxP
    benchmark on today's exascale machines.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Dense factorisations that move less data

    Sparse solvers end in dense work: the separators of nested dissection
    become dense frontal matrices, and the coarsest multigrid level is a
    small dense system. Gaussian elimination costs $\tfrac23 n^3$ flops
    however the loops run. **The question:** how often must each number
    travel between slow and fast memory, or between processes?

    **The method.** Right-looking LU (chapter 4) sweeps the whole trailing
    matrix once per column, about one word moved per flop. **Blocked LU**
    regroups the same flops in steps of $b$ columns:

    1. *panel:* LU with partial pivoting of the $b$ columns $A_{k:,\,k:k+b}$;
    2. *TRSM:* the block row to the right, $U_{12} = L_{11}^{-1} A_{12}$;
    3. *GEMM:* the trailing update $A_{22} \leftarrow A_{22} - L_{21} U_{12}$,
       a matrix product of inner dimension $b$, done in $b \times b$ tiles.

    In exact arithmetic the pivots are those of unblocked LU, so the factors
    are identical (rounding can break a tie differently).

    In the GEMM every loaded word takes part in $b$ multiply-subtracts; the
    ideal tile model (`blocked_lu_counts`) moves about $\tfrac43 n^3 / b$
    words. That model assumes the tiles fit in fast memory. To see what
    happens when they do not, `blocked_lu_cache_misses` replays the
    element-by-element access stream through chapter 8's LRU cache simulator
    (one word per line, so every miss is one word loaded).
    """)
    return


@app.cell(hide_code=True)
def _(db, np, viz):
    LU_N, LU_M = (16, 64) if viz.fast_mode() else (32, 128)
    LU_B = [_b for _b in (1, 2, 4, 8, 16, 32) if _b <= LU_N]
    LU_MISSES = np.array(
        [db.blocked_lu_cache_misses(LU_N, _b, LU_M).misses for _b in LU_B]
    )
    LU_FLOPS, LU_WORDS = np.array([db.blocked_lu_counts(LU_N, _b) for _b in LU_B]).T
    return LU_B, LU_FLOPS, LU_M, LU_MISSES, LU_N, LU_WORDS


@app.cell(hide_code=True)
def _(LU_B, mo):
    lu_b = mo.ui.slider(steps=LU_B, value=4, label="block size b", show_value=True)
    return (lu_b,)


@app.cell(hide_code=True)
def _(C, LU_B, LU_FLOPS, LU_M, LU_MISSES, LU_N, LU_WORDS, lu_b, mo, np, plt, viz):
    _i = LU_B.index(lu_b.value)
    _bs = np.array(LU_B, dtype=float)
    _best = int(np.argmin(LU_MISSES))
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    _ax1.loglog(_bs, LU_MISSES, "o-", color=C["simulation"], label="LRU replay")
    _ax1.axhline(
        LU_N * LU_N,
        color=C["guide"],
        ls=":",
        lw=1,
        label=f"n² = {LU_N * LU_N} (each entry loaded once)",
    )
    _ax1.set(
        xlabel="block size b",
        ylabel="cache misses (words)",
        title=f"Replay: n = {LU_N}, cache of {LU_M} words",
    )
    _ax2.loglog(_bs, LU_WORDS, "o-", color=C["blocked"], label="tile model")
    viz.loglog_reference(_ax2, _bs, -1, (_bs[0], LU_WORDS[0] * 1.6), "1/b")
    _ax2.axhline(
        2 * LU_N * LU_N,
        color=C["guide"],
        ls=":",
        lw=1,
        label=f"2n² = {2 * LU_N * LU_N} (read + write once)",
    )
    _ax2.set(
        xlabel="block size b",
        ylabel="words moved",
        title=f"Tile model: each kernel's operands fit, n = {LU_N}",
    )
    for _ax, _y, _role in (
        (_ax1, LU_MISSES, "simulation"),
        (_ax2, LU_WORDS, "blocked"),
    ):
        _ax.plot(
            [_bs[_i]],
            [_y[_i]],
            "o",
            ms=11,
            color=C[_role],
            markeredgecolor=viz.SURFACE,
            markeredgewidth=2,
            zorder=5,
        )
        _ax.set_xscale("log", base=2)
        _ax.legend(fontsize=8)
    _fig.tight_layout()
    if _best < len(LU_B) - 1:
        _b_up = LU_B[_best + 1]
        _rel = "already exceeds" if _b_up**2 > LU_M else "fills"
        _replay = rf"""then climb back to {LU_MISSES[-1]:,}
    ({LU_MISSES[-1] / LU_MISSES[_best]:.1f}×) at b = {LU_B[-1]}. At
    b = {_b_up} a single $b \times b$ tile of the trailing update holds
    {_b_up**2} words, which {_rel} the cache of {LU_M}: tiles are evicted
    before they are reused, and the words fall with $b$ only until the
    block outgrows the cache."""
    else:
        _replay = rf"""the largest block tried: here even
    $b = {LU_B[-1]}$ ({LU_B[-1] ** 2} words per tile against a cache of
    {LU_M}) has not yet made the tiles too big to be reused."""
    viz.experiment(
        [lu_b],
        _fig,
        mo.md(rf"""
    The flops are the same for every block size ({LU_FLOPS[0]:,} at n =
    {LU_N}); only the traffic changes. In the replay the misses fall from
    {LU_MISSES[0]:,} at b = 1 to {LU_MISSES[_best]:,} at b = {LU_B[_best]},
    {_replay}

    The tile model on the right never sees that, because it assumes the tiles
    fit: its words fall like $1/b$ ({LU_WORDS[0]:,} → {LU_WORDS[3]:,} from b =
    1 to b = {LU_B[3]}) until they approach the floor of reading and writing
    the matrix once.

    Real libraries pick $b$ per cache level (and nest the blocking), which is
    why LAPACK's block size is a tuning parameter.
    """),
        readout=(
            f"b = {lu_b.value}: replay misses / model words",
            f"{LU_MISSES[_i]:,} / {LU_WORDS[_i]:,}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6b. Tall and skinny QR: fewer messages

    Least squares with many more rows than columns ($m \gg n$), the rows
    spread over $p$ processes. **Householder QR column by column** needs, for
    every column, a global norm and a global dot product with the rest of the
    matrix: about $2n$ allreduces one after the other, each $\log_2 p$
    messages deep.

    **TSQR** factors every local block at once, $A_r = Q_r R_r$, then combines
    the small $n \times n$ factors pairwise along a binary tree: the receiver
    factors the stacked $2n \times n$ matrix

    $$\begin{bmatrix} R_\text{mine} \\ R_\text{received} \end{bmatrix}.$$

    After $\lceil \log_2 p \rceil$ rounds rank 0 holds $R$, for a matrix of
    full column rank the same as Householder's up to the signs of its rows.

    Both run in chapter 3.4's SPMD simulator with latency $\alpha = 1$ and no
    bandwidth or compute cost, so the simulated time is the number of messages
    on the critical path.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    qr_p = mo.ui.slider(
        steps=[2, 4, 8, 16, 32], value=8, label="processes p", show_value=True
    )
    qr_n = mo.ui.slider(
        steps=[2, 4, 8, 16], value=4, label="columns n", show_value=True
    )
    return qr_n, qr_p


@app.cell(hide_code=True)
def _(C, db, mo, np, plt, qr_n, qr_p, viz):
    _p, _n = qr_p.value, qr_n.value
    _A = np.random.default_rng(18).normal(size=(4 * _p * _n, _n))
    _t = db.tsqr(_A, _p, alpha=1.0, beta=0.0)
    _h = db.householder_qr_parallel(_A, _p, alpha=1.0, beta=0.0)
    _sign = lambda R: R * np.sign(np.diag(R))[:, None]  # noqa: E731
    _dR = np.max(np.abs(_sign(_t.R) - _sign(_h.R))) / np.max(np.abs(_h.R))
    _depth = max(lv for lv, _, _ in _t.tree) + 1
    _fig, (_ax1, _ax2) = plt.subplots(
        1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    _drop = {s: lv for lv, _, s in _t.tree}
    for _r in range(_p):
        _ax1.plot([_r, _r], [0, _drop.get(_r, _depth)], color=C["faint"], lw=1)
    _ax1.scatter(
        range(_p), np.zeros(_p), s=50, color=C["compute"], zorder=3, label="local QR"
    )
    for _lv, _rcv, _snd in _t.tree:
        _ax1.annotate(
            "",
            xy=(_rcv, _lv + 1),
            xytext=(_snd, _lv),
            arrowprops={"arrowstyle": "->", "color": C["comm"], "lw": 1.4},
        )
    _comb = [(rcv, lv + 1) for lv, rcv, _ in _t.tree]
    _ax1.scatter(
        [c[0] for c in _comb],
        [c[1] for c in _comb],
        s=50,
        marker="s",
        color=C["tsqr"],
        zorder=3,
        label="combine [R; R]",
    )
    _ax1.plot([], [], color=C["comm"], label=f"message ({_t.messages} in total)")
    _ax1.set(
        xlabel="rank",
        ylabel="round",
        yticks=range(_depth + 1),
        xticks=range(0, _p, max(1, _p // 8)),
        title=f"TSQR reduction tree: p = {_p}, depth {_depth}",
    )
    _ax1.invert_yaxis()
    _ax1.grid(False)
    _ax1.legend(fontsize=8, loc="lower right")
    _ps = 2 ** np.arange(1, 7)
    _cost = {
        m: np.array([db.qr_comm_cost(m, _n, int(q), 1.0, 0.0)[1] for q in _ps])
        for m in ("tsqr", "householder")
    }
    _ax2.semilogy(
        _ps, _cost["householder"], "o-", color=C["householder"],
        label=f"Householder, (2n − 1) log₂ p = {2 * _n - 1} log₂ p",
    )  # fmt: skip
    _ax2.semilogy(_ps, _cost["tsqr"], "o-", color=C["tsqr"], label="TSQR, log₂ p")
    _ax2.plot(
        [_p, _p], [_t.time, _h.time], "o", ms=11, color=C["guide"], mfc="none",
        label="simulated at this p",
    )  # fmt: skip
    _ax2.set_xscale("log", base=2)
    _ax2.set(
        xlabel="processes p",
        ylabel="messages on the critical path",
        title=f"Latency count, n = {_n}",
    )
    _ax2.legend(fontsize=8)
    _fig.tight_layout()
    viz.experiment(
        [qr_p, qr_n],
        _fig,
        mo.md(rf"""
    TSQR finishes after {_t.time:.0f} message latencies; column-by-column
    Householder needs {_h.time:.0f}, {_h.time / _t.time:.0f}× more, and sends
    {_h.messages:,} messages in total against TSQR's {_t.messages}. Doubling
    $p$ adds one level to the tree and one latency to TSQR, but {2 * _n - 1}
    to Householder, and widening the matrix makes only Householder slower: its
    depth grows with $n$, TSQR's does not.

    The two $R$ factors agree to {_dR:.0e} (relative) once the signs of the
    rows are fixed. TSQR's messages are bigger ($n(n+1)/2$ numbers each), so
    on a network with little latency and low bandwidth the gap narrows; on
    real machines latency dominates for tall-skinny matrices, and TSQR is the
    panel factorisation of communication-avoiding QR.
    """),
        readout=(
            "messages deep: TSQR / Householder",
            f"{_t.time:.0f} / {_h.time:.0f}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(db, hl, inspect, mo):
    _funcs = [
        hl.symbolic_cholesky,
        hl.ilu0,
        hl.smoothed_aggregation_amg,
        hl.pipelined_cg,
        hl.mixed_precision_refinement,
        db.tsqr,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 7. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part3/ch18_sparse_hpc_linalg/`) and tested in
    `tests/part3/ch18_sparse_hpc_linalg/`.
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
    ## 8. Three takeaways

    1. **Sparse kernels are memory-bound, sparse factorisations are
       ordering-bound.** SpMV in CSR or ELL moves at least 12 bytes per 2
       flops (8 for the value, 4 for its column index); nested dissection
       turns an $O(N^3)$ factor into $O(N^2 \log N)$.
    2. **The right preconditioner makes the iteration count almost
       independent of the mesh.** ILU helps by a constant; algebraic
       multigrid builds the hierarchy from the matrix and stays almost flat.
    3. **At scale, data movement and synchronisation are the enemy.**
       Pipelined and s-step CG compute the same Krylov space with fewer,
       hidden reductions; blocked LU does the same flops with fewer words,
       and TSQR spends a few more flops (the QRs in the tree) to send far
       fewer messages; mixed precision does the expensive part in cheap
       arithmetic and restores accuracy by refinement.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Connections to other chapters

    - **Chapter 1 (floating point):** `round_to_format` simulates the low
      precisions of mixed-precision refinement.
    - **Chapter 4 (direct solvers):** Cholesky, now sparse; the ordering
      decides its cost. Up to rounding, blocked LU picks the pivots of
      `lu_partial_pivot`. **Chapter 6:** CG and PCG, and geometric multigrid,
      which AMG generalises.
    - **Chapter 7 (eigenvalues),
      [bonus](https://lukapiljic.github.io/numerics-explorer/07_bonus_eigenvalues/):**
      Lanczos estimates the spectral interval for the Chebyshev basis;
      randomized SVD (section 1 there) is the other big
      communication-avoiding algorithm.
    - **Chapter 8 (hardware):** the roofline (in its
      [bonus](https://lukapiljic.github.io/numerics-explorer/08_bonus_hardware/))
      explains SpMV, and the LRU cache
      simulator `simulate_cache` counts the words of blocked LU.
      **Chapter 3.4:** the α–β model prices every reduction, and its SPMD
      simulator runs TSQR and column-by-column Householder QR.
    - **Chapters 3.1 and 2.5:** partitions become Schwarz subdomains, FEM
      matrices become the test problems.
    """)
    return


@app.cell
def _(mo):
    from numprog import exercises

    _names = exercises.names(18)
    practice_kind = mo.ui.dropdown(options=_names, value=_names[0], label="exercise")
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 10. Practice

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
        data=lambda: exercises.worksheet_pdf([18], count=6, seed=practice_new.value),
        filename="worksheet_3.5.pdf",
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
