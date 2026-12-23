import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="2.5 - Finite Elements",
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
    from numprog.part2.ch16_finite_elements import elasticity, fem, fem_p2

    return elasticity, fem, fem_p2, mo, viz


@app.cell
def _(viz):
    import inspect

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    C = viz.COLORS

    # 1D test problems -u'' = f on (0, 1), u(0) = u(1) = 0
    PROBLEMS_1D = {
        "smooth: u = sin(πx)": (
            lambda x: np.sin(np.pi * x),
            lambda x: np.pi * np.cos(np.pi * x),
            lambda x: np.pi**2 * np.sin(np.pi * x),
        ),
        "singular: u = −x ln x": (
            lambda x: -x * np.log(np.where(x > 0, x, 1.0)),
            lambda x: -np.log(x) - 1,
            lambda x: 1 / x,
        ),
    }

    def h1_error_1d(x, u, du_exact):
        """|u_h - u|_H1 on the nodes x, 4-point Gauss per element."""
        t, w = np.polynomial.legendre.leggauss(4)
        a, b = x[:-1, None], x[1:, None]
        X = a + (b - a) * (1 + t) / 2
        slope = (np.diff(u) / np.diff(x))[:, None]
        return float(np.sqrt(np.sum((b - a) / 2 * w * (slope - du_exact(X)) ** 2)))

    def zero(X):
        return 0 * X[:, 0]

    return C, PROBLEMS_1D, h1_error_1d, inspect, np, plt, zero


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 2.5 · Finite Elements

    Finite differences (chapters 6 and 2.1) need a grid, ideally a uniform
    one. Real domains are not squares: a bracket with holes, a lung, the
    L-shaped room of section 5.

    The **finite element method** starts from a different place. Multiply
    $-\Delta u = f$ by a *test function* $v$ that vanishes on the boundary
    and integrate by parts:

    $$\int_\Omega \nabla u \cdot \nabla v\,dx = \int_\Omega f\,v\,dx
    \qquad \text{for all } v. \qquad\text{(weak form)}$$

    This asks less of $u$ (one derivative instead of two, in an average
    sense) and makes sense on any domain. **Galerkin's method** demands it
    only for $v$ in a finite-dimensional space $V_h$ and looks for $u_h$ in
    the same space.

    Take $V_h$ = continuous, piecewise linear functions on a triangulation,
    spanned by one "hat" $\varphi_i$ per node. The weak form becomes the
    linear system

    $$K u = F, \qquad K_{ij} = \int \nabla\varphi_j \cdot \nabla\varphi_i\,dx,
    \qquad F_i = \int f\,\varphi_i\,dx.$$
    """)
    return


@app.cell(hide_code=True)
def _(fem, np, plt, viz):
    _mesh = fem.square_mesh(5)
    _i, _j = 14, 15  # two neighbouring nodes
    _fig = plt.figure(figsize=(9, 3.8))
    _a = _fig.add_subplot(1, 2, 1, projection="3d")
    _hat = np.zeros(len(_mesh.points))
    _hat[_i] = 1.0
    _a.plot_trisurf(
        *_mesh.points.T,
        _hat,
        triangles=_mesh.triangles,
        cmap="Blues",
        vmin=-0.1,
        vmax=0.45,
        edgecolor=viz.COLORS["mesh"],
        linewidth=0.5,
    )
    _a.set_axis_off()
    _a.view_init(28, -62)
    _a.set_box_aspect((1, 1, 0.55), zoom=1.35)
    _a.set_title("one hat: 1 at its node, 0 at all others")
    _b = _fig.add_subplot(1, 2, 2)
    _in_i = (_mesh.triangles == _i).any(axis=1)
    _in_j = (_mesh.triangles == _j).any(axis=1)
    for _sel, _c in (
        (_in_i & ~_in_j, viz.COLORS["class_1_region"]),
        (_in_j & ~_in_i, viz.COLORS["class_0_region"]),
        (_in_i & _in_j, viz.VIOLET),
    ):
        for _t in _mesh.triangles[_sel]:
            _b.fill(*_mesh.points[_t].T, color=_c, lw=0)
    viz.trimesh(_b, _mesh.points, _mesh.triangles, linewidth=0.7)
    for _n, _c, _t in ((_i, viz.BLUE, "i"), (_j, viz.ORANGE, "j")):
        _b.plot(*_mesh.points[_n], "o", ms=17, color=_c)
        _b.text(
            *_mesh.points[_n],
            _t,
            color="white",
            ha="center",
            va="center_baseline",
            weight="bold",
        )
    viz.sketch(_b)
    _b.set_title(f"{(_in_i & _in_j).sum()} shared triangles make $K_{{ij}}$")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    $K$ is symmetric and sparse (hats of distant nodes never overlap). Once
    the boundary nodes, where $u$ is known, are dropped it is also positive
    definite, so chapter 6's CG solves it.

    **In this chapter**

    - from hats on a line to one triangle, and from triangles to a sparse
      matrix;
    - how fast the error falls (Céa's lemma), and how adaptive refinement
      repairs a corner singularity;
    - curved boundaries with quadratic, isoparametric elements;
    - linear elasticity, and why simple elements lock;
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(PROBLEMS_1D, mo):
    d_problem = mo.ui.dropdown(
        options=list(PROBLEMS_1D), value=list(PROBLEMS_1D)[0], label="problem"
    )
    d_n = mo.ui.slider(2, 24, step=1, value=6, label="elements n", show_value=True)
    d_grading = mo.ui.slider(
        steps=[1.0, 1.5, 2.0, 3.0], value=1.0, label="grading", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 1. Hats in one dimension

    On the nodes $x_i = (i/n)^{g}$ ($g$ = grading, $g = 1$ is uniform)
    each element $[x_k, x_{k+1}]$ of length $h_k$ adds to $K$ the matrix

    $$\frac{1}{h_k}\begin{pmatrix}1 & -1\\-1 & 1\end{pmatrix}.$$

    On a uniform mesh the rows are $(-1, 2, -1)/h$:
    **the finite difference matrix times $h$**. The difference is the right-hand
    side, an integral instead of a point value, and the fact that nothing
    requires a uniform mesh. The solution is $u_h = \sum_i u_i \varphi_i$, drawn
    below as the sum of scaled hats.
    """),
            mo.hstack([d_problem, d_n, d_grading], justify="start", gap=2),
        ]
    )
    return d_grading, d_n, d_problem


@app.cell(hide_code=True)
def _(C, PROBLEMS_1D, d_grading, d_n, d_problem, fem, h1_error_1d, mo, np, plt):
    _u, _du, _f = PROBLEMS_1D[d_problem.value]
    _x = fem.mesh_1d(d_n.value, d_grading.value)
    _uh = fem.solve_poisson_1d(_x, _f)
    _xs = np.linspace(0, 1, 801)
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for _i in range(1, len(_x) - 1):
        _ax1.fill_between(_xs, 0, _uh[_i] * fem.hat_1d(_x, _i, _xs),
                          color=C["fem"], alpha=0.12, lw=0)  # fmt: skip
    _ax1.plot(_xs, _u(_xs), color=C["truth"], lw=1.2, label="exact u")
    _ax1.plot(_x, _uh, "o-", color=C["fem"], label="u_h = Σ uᵢ φᵢ")
    _ax1.set(xlabel="x", title=f"Galerkin solution, {d_n.value} elements")
    _ax1.legend(fontsize=8)
    _ns = np.array([4, 8, 16, 32, 64, 128])
    _gradings = [1.0] if d_grading.value == 1.0 else [1.0, d_grading.value]
    for _g, _style in zip(_gradings, ("--", "-"), strict=False):
        _err = [h1_error_1d(fem.mesh_1d(int(_k), _g),
                            fem.solve_poisson_1d(fem.mesh_1d(int(_k), _g), _f), _du)
                for _k in _ns]  # fmt: skip
        _col = C["uniform" if _g == 1 else "adaptive"]
        _ax2.loglog(_ns, _err, "o" + _style, color=_col,
                    label=f"grading {_g:g}")  # fmt: skip
    _ax2.loglog(_ns, _err[0] * (_ns / _ns[0]) ** -1.0, ":", color=C["reference"],
                lw=1.2, label="slope −1")  # fmt: skip
    _ax2.set(xlabel="elements n", ylabel="H¹ error", title="Error of the derivative")
    _ax2.legend(fontsize=8)
    _fig.tight_layout()
    _nodal = float(np.max(np.abs(_uh - _u(_x))))
    # the same number for the smooth problem, whatever problem is selected
    _us, _, _fs = PROBLEMS_1D[list(PROBLEMS_1D)[0]]
    _smooth = float(np.max(np.abs(fem.solve_poisson_1d(_x, _fs) - _us(_x))))
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Largest error at the nodes: {_nodal:.1e}.

    **What to notice:** for the smooth problem the nodal values are exact up
    to the quadrature of $f$ ({_smooth:.0e} here), on *any* mesh. That is a 1D
    miracle: the Green's function of a node is piecewise linear, so it lies in
    $V_h$ and Galerkin cannot miss it. Between the nodes $u_h$ is only a
    linear interpolant, and the derivative error falls like $1/n$.

    For $u = -x \ln x$ the derivative is infinite at 0: on a uniform mesh
    the error falls only like $n^{{-1/2}}$. Grade the mesh and the rate
    recovers: $g = 2$ comes close to the slope −1 (up to a logarithm), $g = 3$
    reaches it. Putting the nodes where the solution needs them is the whole
    idea of section 5.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    t_x = mo.ui.slider(-1.0, 2.0, step=0.1, value=0.3, label="x₃", show_value=True)
    t_y = mo.ui.slider(0.2, 2.0, step=0.1, value=0.8, label="y₃", show_value=True)
    mo.vstack(
        [
            mo.md(r"""
    ## 2. One triangle: the element stiffness matrix

    On a triangle $T$ the three hats are the **barycentric coordinates**
    $\lambda_1, \lambda_2, \lambda_3$: linear, 1 at their own vertex, 0 at
    the other two, summing to 1. Their gradients are constant,

    $$\nabla\lambda_i = \frac{(b_i, c_i)}{2|T|}, \qquad
    b_i = y_{i+1} - y_{i+2}, \quad c_i = x_{i+2} - x_{i+1},$$

    so the element matrix is a product of small vectors:

    $$K^T_{ij} = |T|\,\nabla\lambda_i\cdot\nabla\lambda_j
    = \frac{b_i b_j + c_i c_j}{4|T|} = -\tfrac12\cot\theta_k \quad (i \ne j),$$

    with $\theta_k$ the angle opposite the edge $ij$. Move the third vertex
    $P_3$; $P_1 = (0, 0)$ and $P_2 = (1, 0)$ stay fixed.
    """),
            mo.hstack([t_x, t_y], justify="start", gap=2),
        ]
    )
    return t_x, t_y


@app.cell(hide_code=True)
def _(C, fem, mo, np, plt, t_x, t_y):
    _V = np.array([[0.0, 0.0], [1.0, 0.0], [t_x.value, t_y.value]])
    _K = fem.p1_local_stiffness(_V)
    _ang = []
    for _k in range(3):
        _a, _b = _V[(_k + 1) % 3] - _V[_k], _V[(_k + 2) % 3] - _V[_k]
        _ang.append(
            np.degrees(np.arccos(_a @ _b / np.linalg.norm(_a) / np.linalg.norm(_b)))
        )
    _fig, _ax = plt.subplots(figsize=(4.2, 3.4))
    _ax.fill(_V[:, 0], _V[:, 1], color=C["fem"], alpha=0.2)
    _ax.plot(*np.vstack([_V, _V[:1]]).T, color=C["fem"])
    for _k in range(3):
        _ax.annotate(f"P{_k + 1}\n{_ang[_k]:.0f}°", _V[_k], textcoords="offset points",
                     xytext=(-12, 6), fontsize=9)  # fmt: skip
    _ax.set(xlim=(-1.2, 2.3), ylim=(-0.3, 2.3), aspect="equal")
    _fig.tight_layout()
    _rows = "\n".join(
        "    | " + " | ".join(f"{_v:+.3f}" for _v in _row) + " |" for _row in _K
    )
    _obtuse = max(_ang) > 90 + 1e-9
    _positive = [(i + 1, j + 1) for i in range(3) for j in range(i + 1, 3)
                 if _K[i, j] > 1e-12]  # fmt: skip
    _note = (
        "the obtuse angle makes the entry K"
        + "".join(f"{_i}{_j}" for _i, _j in _positive)
        + " positive"
        if _obtuse
        else "all angles are at most 90°, so all off-diagonals are ≤ 0"
    )
    mo.hstack(
        [
            _fig,
            mo.md(rf"""
    | | | |
    |---|---|---|
{_rows}

    Row sums: {", ".join(f"{_s:+.1e}" for _s in _K.sum(axis=1))};
    largest angle {max(_ang):.0f}°.

    **What to notice:** the rows sum to zero (a constant has no gradient)
    and the diagonal is positive. The off-diagonal entries are
    $-\tfrac12\cot\theta$:
    {_note}.
    With non-positive off-diagonals the global matrix is an M-matrix and the
    discrete solution obeys a maximum principle, like the physical one.

    Flatten the triangle (y₃ → 0.2): the entries blow up, the condition
    number with them. Mesh generators avoid very small and very large
    angles for exactly these reasons.
    """),
        ],
        widths=[1, 1.6],
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Assembly into a sparse matrix

    The global matrix is the sum of all element matrices, each scattered into
    the rows and columns of its three nodes. In code that is one line of index
    arithmetic: every triangle contributes 9 triplets (row, column, value),
    and converting the triplets to CSR **sums the duplicates**
    (`sparse.COOMatrix`). No element looks at another, which is why assembly
    is trivially parallel.
    """)
    return


@app.cell(hide_code=True)
def _(fem, np, plt, viz):
    _mesh = fem.square_mesh(3)
    _e = 8
    _nodes = _mesh.triangles[_e]
    _local = fem.p1_local_stiffness(_mesh.points[_nodes])
    _K = fem.stiffness_matrix(_mesh).to_dense()
    _n = len(_K)
    _fig, (_a, _b, _d) = plt.subplots(1, 3, figsize=(10, 3.5))
    _a.fill(*_mesh.points[_nodes].T, color=viz.COLORS["class_0_region"], lw=0)
    viz.trimesh(_a, _mesh.points, _mesh.triangles, linewidth=0.8)
    for _k, _p in enumerate(_mesh.points):
        _on = _k in _nodes
        _a.plot(*_p, "o", ms=16, color=viz.ORANGE if _on else viz.GRAY)
        _a.text(
            *_p, str(_k), color="white", ha="center", va="center_baseline", fontsize=9
        )
    viz.sketch(_a, _b, _d)
    _a.set_title("one triangle")
    _b.set(xlim=(-1, 2.6), ylim=(2.6, -1), title="its 3 × 3 matrix")
    for _r in range(3):
        _b.text(
            _r,
            -0.72,
            _nodes[_r],
            color=viz.ORANGE,
            ha="center",
            va="center",
            weight="bold",
        )
        _b.text(
            -0.75,
            _r,
            _nodes[_r],
            color=viz.ORANGE,
            ha="center",
            va="center",
            weight="bold",
        )
        for _s in range(3):
            _b.add_patch(
                plt.Rectangle(
                    (_s - 0.5, _r - 0.5),
                    1,
                    1,
                    fc=viz.COLORS["class_0_region"],
                    ec=viz.TEXT_SECONDARY,
                    lw=0.8,
                )
            )
            _b.text(
                _s,
                _r,
                f"{_local[_r, _s] + 0.0:g}".replace("-", "−"),
                ha="center",
                va="center",
            )
    viz.spy(_d, np.abs(_K) > 1e-14, markersize=4.5, color=viz.GRAY)
    _R, _S = np.meshgrid(_nodes, _nodes)
    _d.plot(_S.ravel(), _R.ravel(), "s", ms=8, color=viz.ORANGE)
    for _k in _nodes:
        _d.text(_k, -1.0, _k, color=viz.ORANGE, ha="center", fontsize=9)
        _d.text(-1.2, _k, _k, color=viz.ORANGE, ha="right", va="center", fontsize=9)
    _d.set_title(f"their places in K ({_n} × {_n})", pad=16)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    a_domain = mo.ui.dropdown(options=["square", "L-shape"], value="L-shape",
                              label="domain")  # fmt: skip
    a_level = mo.ui.slider(1, 3, step=1, value=1, label="refinements", show_value=True)
    mo.vstack(
        [
            mo.md(r"""
    Then the rows and columns of the boundary nodes are dropped
    (`CSRMatrix.submatrix`), and their known values move to the right-hand
    side.
    """),
            mo.hstack([a_domain, a_level], justify="start", gap=2),
        ]
    )
    return a_domain, a_level


@app.cell(hide_code=True)
def _(C, a_domain, a_level, fem, mo, np, plt, viz):
    _m = fem.square_mesh(3) if a_domain.value == "square" else fem.l_shape_mesh(1)
    for _ in range(a_level.value):
        _m = fem.refine_uniform(_m)
    _K = fem.stiffness_matrix(_m)
    _Kff = _K.submatrix(_m.free)
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    viz.trimesh(_ax1, _m.points, _m.triangles, linewidth=0.8)
    _ax1.plot(*_m.points[_m.boundary].T, "o", ms=3, color=C["uniform"])
    _ax1.plot(*_m.points[~_m.boundary].T, "o", ms=3, color=C["fem"])
    if _m.n_nodes <= 70:
        for _i, (_px, _py) in enumerate(_m.points):
            _ax1.annotate(str(_i), (_px, _py), fontsize=6, xytext=(2, 2),
                          textcoords="offset points")  # fmt: skip
    _ax1.set_title(
        f"{_m.n_nodes} nodes ({len(_m.free)} free), {_m.n_triangles} triangles"
    )
    viz.spy(_ax2, _K, markersize=max(1.0, 160 / _m.n_nodes), color=C["fem"])
    _ax2.set_title(f"K: {_K.nnz} stored entries of {_K.shape[0] ** 2}")
    _fig.tight_layout()
    _per_row = np.diff(_K.indptr)
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    The full matrix stores {_K.nnz} entries, {_per_row.mean():.1f} per row on
    average and at most {_per_row.max()}; {100 * _K.density:.2f} % of a dense
    array. Without the boundary rows: {_Kff.n} unknowns, {_Kff.nnz} stored
    entries, symmetric: {_Kff.is_symmetric()}.

    **What to notice:** row $i$ stores an entry for every node that shares a
    triangle with node $i$, and nothing else, so the count per row stays
    bounded however fine the mesh: storage and one matrix-vector product
    are $O(n)$. (On these right triangles the entries across a hypotenuse are
    stored but equal to 0, since $\cot 90° = 0$.)

    The pattern follows the node numbering; refinement appends new nodes at
    the end, which is why the pattern spreads. Reordering the nodes (chapter
    3.5, and the space-filling curves of chapter 8) brings the entries back
    near the diagonal, which matters for the cache and for direct solvers.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fem, fem_p2, np):
    # both element orders on the same meshes, independent of the controls
    _u, _f, _g = fem.sine_solution()
    CONV_N = [4, 8, 16, 32]
    CONV = {"P1": [], "P2": []}
    for _n in CONV_N:
        _m = fem.square_mesh(_n)
        _r = fem.solve_poisson(_m, _f)
        CONV["P1"].append((_m.h, _r.dofs, fem.l2_error(_m, _r.u, _u),
                           fem.h1_error(_m, _r.u, _g), _r.iterations))  # fmt: skip
        _q = fem_p2.solve_poisson_p2(_m, _f)
        CONV["P2"].append((_m.h, _q.dofs, fem_p2.p2_l2_error(_q.p2, _q.u, _u),
                           fem_p2.p2_h1_error(_q.p2, _q.u, _g),
                           _q.iterations))  # fmt: skip
    CONV = {_k: np.array(_v) for _k, _v in CONV.items()}
    return CONV, CONV_N


@app.cell(hide_code=True)
def _(CONV_N, mo):
    s_n = mo.ui.slider(
        steps=CONV_N, value=16, label="cells per side n", show_value=True
    )
    s_order = mo.ui.dropdown(options=["P1", "P2"], value="P1", label="element")
    mo.md(r"""
    ## 4. Error theory: Céa's lemma and the two slopes

    Subtract the discrete equation from the continuous one: the error
    $e = u - u_h$ satisfies

    $$\int \nabla e\cdot\nabla v_h = 0 \qquad\text{for every } v_h \in V_h$$

    (**Galerkin orthogonality**). So $u_h$ is the orthogonal projection of $u$
    onto $V_h$ in the energy inner product, and

    $$|u - u_h|_{H^1} = \min_{v_h \in V_h} |u - v_h|_{H^1}
    \le |u - I_h u|_{H^1}\qquad\text{(Céa's lemma).}$$

    The error is reduced to an *interpolation* problem (chapter 2): the
    derivative of a piecewise polynomial interpolant of degree $k$ is accurate
    to $O(h^k)$ if $u$ is smooth, and on a convex domain a duality argument
    (Aubin–Nitsche) gives one more order in $L^2$, $O(h^{k+1})$. Hats are
    $k = 1$.

    **Quadratic (P2) elements** use the six-node triangle: the three vertices
    and the three edge midpoints, with shape functions $\lambda_i(2\lambda_i -
    1)$ at vertex $i$ and $4\lambda_j\lambda_k$ at the midpoint of edge $jk$.
    Assembly is unchanged, only the element matrices are $6\times 6$. Test
    case $u = \sin\pi x \sin\pi y$ on the unit square.
    """)
    return s_n, s_order


@app.cell(hide_code=True)
def _(C, CONV, CONV_N, fem, fem_p2, mo, plt, s_n, s_order, viz):
    _u, _f, _g = fem.sine_solution()
    _k = 1 if s_order.value == "P1" else 2
    _other = "P2" if _k == 1 else "P1"
    _m = fem.square_mesh(s_n.value)
    if _k == 1:
        _r = fem.solve_poisson(_m, _f)
        _uh, _err_h1 = _r.u, fem.h1_error(_m, _r.u, _g)
        _interp = fem.h1_error(_m, _u(_m.points), _g)
    else:
        _r = fem_p2.solve_poisson_p2(_m, _f)
        _uh = _r.u[: _m.n_nodes]  # vertices come first
        _err_h1 = fem_p2.p2_h1_error(_r.p2, _r.u, _g)
        _interp = fem_p2.p2_h1_error(_r.p2, _u(_r.p2.points), _g)
    _T = CONV[s_order.value]
    _sup = {1: "h", 2: "h²", 3: "h³"}
    _To = CONV[_other]
    _h = _T[:, 0]
    _pl2 = viz.empirical_order(_h, _T[:, 2])
    _ph1 = viz.empirical_order(_h, _T[:, 3])
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4))
    _map = viz.trimesh(_ax1, _m.points, _m.triangles, _uh, edges=s_n.value <= 16)
    _fig.colorbar(_map, ax=_ax1, shrink=0.8)
    if _k == 2 and s_n.value <= 8:
        _mid = _r.p2.points[_m.n_nodes :]
        _ax1.plot(_mid[:, 0], _mid[:, 1], ".", ms=3, color=C["truth"],
                  label="edge midpoints")  # fmt: skip
        _ax1.legend(fontsize=7, loc="lower right")
    _ax1.set_title(f"u_h ({s_order.value}, vertex values), n = {s_n.value}")
    _ax2.loglog(_h, _To[:, 2], "o-", color=C["faint"], label=f"{_other}: L², H¹")
    _ax2.loglog(_h, _To[:, 3], "s-", color=C["faint"])
    _ax2.loglog(_h, _T[:, 2], "o-", color=C["l2"],
                label=f"{s_order.value}: L² error (slope {_pl2:.2f})")  # fmt: skip
    _ax2.loglog(_h, _T[:, 3], "s-", color=C["h1"],
                label=f"{s_order.value}: H¹ error (slope {_ph1:.2f})")  # fmt: skip
    viz.loglog_reference(_ax2, _h, _k + 1, (_h[-1], _T[-1, 2] / 2), _sup[_k + 1])
    viz.loglog_reference(_ax2, _h, _k, (_h[-1], _T[-1, 3] / 2), _sup[_k])
    _ax2.invert_xaxis()
    _ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    _ax2.set(xlabel="mesh width h", ylabel="error", title="Convergence")
    _ax2.legend(fontsize=8)
    _fig.tight_layout()
    _rows = "\n".join(
        f"    | {_n} | {int(_d)} | {_e2:.2e} | {_e1:.2e} | {int(_it)} |"
        for _n, (_hh, _d, _e2, _e1, _it) in zip(CONV_N, _T, strict=True)
    )
    # P2 on n cells has as many unknowns as P1 on 2n cells
    _p1, _p2 = CONV["P1"], CONV["P2"]
    _same = (
        "At the same number of unknowns the higher degree wins for this smooth "
        f"solution: P2 with n = {CONV_N[-2]} and P1 "
        f"with n = {CONV_N[-1]} both have {int(_p2[-2, 1])} unknowns, and their "
        f"H¹ errors are {_p2[-2, 3]:.1e} against {_p1[-1, 3]:.1e}."
    )
    # growth of the CG iterations over the last halving of h, per degree
    _g1, _g2 = (_p[-1, 4] / _p[-2, 4] for _p in (_p1, _p2))
    _grow = (
        "roughly double, like $1/h$"
        if all(1.6 <= _q <= 2.5 for _q in (_g1, _g2))
        else "grow"
    )
    _cg = (
        f"The CG iterations {_grow}: from n = {CONV_N[-2]} to n = {CONV_N[-1]} "
        f"they grow by a factor {_g1:.1f} for P1 and {_g2:.1f} for P2."
    )
    viz.experiment(
        [s_order, s_n],
        [
            _fig,
            mo.md(rf"""
    | n | unknowns | L² error | H¹ error | CG iterations |
    |---|---|---|---|---|
    {_rows.lstrip()}
    """),
        ],
        mo.md(rf"""
    For {s_order.value} the slopes are {_pl2:.2f} in L² and {_ph1:.2f} in H¹,
    the predicted ${_k + 1}$ and ${_k}$. At n = {s_n.value} the Galerkin
    solution's H¹ error is {_err_h1:.5g}, below the {_interp:.5g} of the nodal
    interpolant: Céa's lemma in action, $u_h$ is the best function in $V_h$ in
    this norm. {_same} {_cg}

    The condition number of $K$ grows like $h^{{-2}}$ (as for finite
    differences), so CG needs $O(1/h)$ steps once the mesh is fine enough. A
    geometric multigrid needs the nested grid hierarchy we have here; for
    general meshes algebraic multigrid (chapter 3.5) builds one from the
    matrix alone.
    """),
        readout=("order L² / H¹", f"{_pl2:.2f} / {_ph1:.2f}"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    l_theta = mo.ui.slider(
        steps=[0.3, 0.5, 0.7, 1.0], value=0.5, label="Dörfler θ", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 5. A corner singularity and adaptive refinement

    In the L-shaped room $(-1, 1)^2 \setminus [0, 1] \times [-1, 0]$ the
    harmonic function $u = r^{2/3}\sin(2\theta/3)$ vanishes on the two walls
    of the re-entrant corner. Its gradient grows like $r^{-1/3}$ there:
    infinite at the corner, which is where a real L-shaped bracket cracks.
    Smooth-solution theory no longer applies, and uniform refinement
    converges like $h^{2/3}$ only, i.e. $N^{-1/3}$ in the number of unknowns
    $N$.

    The cure is to refine where the error is, and an **a posteriori error
    estimator** says where that is without knowing $u$. For P1 elements the
    residual lives in $f$ and in the jumps of the normal derivative across
    edges:

    $$\eta_T^2 = h_T^2\,\|f\|_{L^2(T)}^2 +
    \tfrac12\sum_{e \subset \partial T} h_e\,
    \bigl\|[\![\nabla u_h \cdot n]\!]\bigr\|_{L^2(e)}^2 .$$

    The loop is **SOLVE → ESTIMATE → MARK → REFINE**: mark the fewest
    triangles that carry a fraction θ of $\sum \eta_T^2$ (Dörfler), bisect
    them at their newest vertex, and bisect neighbours as needed to keep
    the mesh conforming (no hanging nodes).
    """),
            l_theta,
        ]
    )
    return (l_theta,)


@app.cell(hide_code=True)
def _(fem, l_theta, np, zero):
    _ul, _gl = fem.l_shape_solution()
    # with theta = 1 every step doubles the triangles, so stop earlier
    ADAPT = fem.adaptive_poisson(
        fem.l_shape_mesh(2), zero, _ul, steps=12 if l_theta.value == 1 else 16,
        theta=l_theta.value,
    )  # fmt: skip
    ADAPT_ERR = np.array(
        [fem.h1_error(_s.result.mesh, _s.result.u, _gl) for _s in ADAPT]
    )
    _m, _rows = fem.l_shape_mesh(2), []
    for _ in range(5):
        _r = fem.solve_poisson(_m, zero, _ul)
        _rows.append((_r.dofs, fem.h1_error(_m, _r.u, _gl)))
        _m = fem.refine_uniform(_m)
    UNIFORM = np.array(_rows)
    return ADAPT, ADAPT_ERR, UNIFORM


@app.cell(hide_code=True)
def _(ADAPT, mo):
    l_step = mo.ui.slider(0, len(ADAPT) - 1, step=1, value=10, label="adaptive step",
                          show_value=True)  # fmt: skip
    l_step
    return (l_step,)


@app.cell(hide_code=True)
def _(ADAPT, ADAPT_ERR, C, UNIFORM, l_step, l_theta, mo, np, plt, viz):
    _s = ADAPT[l_step.value]
    _m = _s.result.mesh
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    _map = viz.trimesh(_ax1, _m.points, _m.triangles, _s.result.u, linewidth=0.3)
    _fig.colorbar(_map, ax=_ax1, shrink=0.8)
    _mk = _m.points[_m.triangles[_s.marked]].mean(axis=1)
    _ax1.plot(_mk[:, 0], _mk[:, 1], ".", ms=2, color=C["uniform"], label="marked")
    _ax1.set_title(f"Step {l_step.value}: {_m.n_triangles} triangles")
    _ax1.legend(fontsize=7, loc="lower right")
    _dofs = np.array([_x.result.dofs for _x in ADAPT])
    _est = np.array([_x.estimate for _x in ADAPT])
    _ax2.loglog(UNIFORM[:, 0], UNIFORM[:, 1], "s-", color=C["uniform"],
                label="uniform: H¹ error")  # fmt: skip
    _ax2.loglog(_dofs, ADAPT_ERR, "o-", color=C["adaptive"], label="adaptive: H¹ error")
    _ax2.loglog(_dofs, _est, "--", color=C["estimator"], label="adaptive: estimator η")
    _ax2.plot(_dofs[l_step.value], ADAPT_ERR[l_step.value], "o", ms=10, mfc="none",
              color=C["truth"])  # fmt: skip
    viz.loglog_reference(_ax2, _dofs[2:], -0.5, (_dofs[-1], ADAPT_ERR[-1] / 1.5),
                         r"$N^{-1/2}$")  # fmt: skip
    _anchor = (UNIFORM[-1, 0], UNIFORM[-1, 1] * 1.5)
    viz.loglog_reference(_ax2, UNIFORM[:, 0], -1 / 3, _anchor, r"$N^{-1/3}$")
    _ax2.set(xlabel="unknowns N", ylabel="error", title="Uniform against adaptive")
    _ax2.legend(fontsize=8)
    _fig.tight_layout()
    _ra = -viz.empirical_order(_dofs[4:], ADAPT_ERR[4:])
    _ru = -viz.empirical_order(UNIFORM[:, 0], UNIFORM[:, 1])
    _eff = _est / ADAPT_ERR
    _target = UNIFORM[-1, 1]
    _need = (
        _dofs[np.argmax(ADAPT_ERR <= _target)] if np.any(ADAPT_ERR <= _target) else None
    )
    _cmp = (
        f"For the error {_target:.3f} of the finest uniform mesh "
        f"({int(UNIFORM[-1, 0])} unknowns) the adaptive loop needs {_need}."
        if _need is not None
        else ""
    )
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Rates: uniform $N^{{-{_ru:.2f}}}$, adaptive $N^{{-{_ra:.2f}}}$ (θ =
    {l_theta.value}). {_cmp} The estimator over the true error stays
    between {_eff.min():.1f} and {_eff.max():.1f}.

    **What to notice:** for θ < 1 the marked triangles (orange dots) gather at
    the re-entrant corner, and the mesh grades itself towards it, as the graded
    1D mesh of section 1 did by hand. The adaptive error then approaches the
    rate $N^{{-1/2}}$ of a smooth solution: adaptivity removes the penalty of
    the singularity.

    The estimator is computable from $u_h$ and $f$ alone and tracks the true
    error up to a constant factor that hardly changes (reliable and
    efficient), so it can also serve as a stopping criterion. θ = 1 marks
    everything, i.e. uniform refinement by bisection, and the rate falls back
    to $N^{{-1/3}}$; small θ refines very locally and needs more steps.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fem_p2, np):
    # area of the quarter disk seen by straight and by curved P2 elements
    DISK_N = [1, 2, 3, 4, 6, 8, 12, 16]
    _rows = []
    for _n in DISK_N:
        _m = fem_p2.quarter_disk_mesh(_n)
        _straight = fem_p2.p2_area(fem_p2.p2_mesh(_m))
        _curved = fem_p2.p2_area(
            fem_p2.p2_mesh(_m, boundary_map=fem_p2.project_to_unit_circle)
        )
        _rows.append((_m.h, abs(_straight - np.pi / 4), abs(_curved - np.pi / 4)))
    DISK = np.array(_rows)
    return DISK, DISK_N


@app.cell(hide_code=True)
def _(DISK_N, mo):
    c_n = mo.ui.slider(steps=DISK_N, value=2, label="cells per side n", show_value=True)
    mo.md(r"""
    ## 6. Curved boundaries: the isoparametric map

    P2 promises $O(h^3)$ in $L^2$, but only if the domain is right. A
    triangle mesh of a disk has straight chords where the circle bends:
    each boundary edge of length $h$ misses a sliver of area $O(h^3)$, and
    with $O(1/h)$ such edges the domain is wrong by $O(h^2)$. No element,
    however high its degree, can do better than the domain it lives on.

    The cure costs almost nothing. Move each boundary midpoint onto the
    curve and map the reference triangle $\hat T$ with **the same six
    quadratic shape functions** that carry the solution,

    $$x(\xi) = \sum_{a=1}^{6} N_a(\xi)\,x_a \qquad\text{(isoparametric map).}$$

    The boundary edge becomes a parabola through three points of the
    circle. Every integral moves to $\hat T$ with the Jacobian $J$,

    $$J = \frac{\partial x}{\partial \xi}, \qquad dx = |\det J|\,d\xi, \qquad
    \nabla_x = J^{-T}\nabla_\xi,$$

    evaluated at the quadrature points. Interior elements keep straight sides
    and a constant $J$. Below, the quarter disk $x, y \ge 0$, $x^2 + y^2 \le 1$
    with exact area $\pi/4$.
    """)
    return (c_n,)


@app.cell(hide_code=True)
def _(C, DISK, DISK_N, c_n, fem_p2, mo, np, plt, viz):
    from matplotlib.collections import LineCollection

    _m = fem_p2.quarter_disk_mesh(c_n.value)
    _curved = fem_p2.p2_mesh(_m, boundary_map=fem_p2.project_to_unit_circle)
    # outline of every element: the three reference edges, pushed through x(xi)
    _t = np.linspace(0, 1, 17)
    _edges = []
    for _k in range(3):
        _b = np.zeros((len(_t), 3))
        _b[:, (_k + 1) % 3], _b[:, (_k + 2) % 3] = 1 - _t, _t
        _edges.append(_b)
    _out = fem_p2.isoparametric_points(_curved.element_nodes, np.vstack(_edges))
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    _P = _m.points
    _ax1.triplot(_P[:, 0], _P[:, 1], _m.triangles, color=C["straight"], lw=0.8,
                 ls="--")  # fmt: skip
    _ax1.add_collection(
        LineCollection(list(_out), colors=C["isoparametric"], linewidths=1.0)
    )
    _ax1.plot(*_curved.points[_m.n_nodes :].T, ".", ms=4, color=C["isoparametric"])
    _th = np.linspace(0, np.pi / 2, 200)
    _ax1.plot(np.cos(_th), np.sin(_th), color=C["truth"], lw=0.8)
    _ax1.plot([], [], "--", color=C["straight"], label="straight edges")
    _ax1.plot([], [], color=C["isoparametric"], label="isoparametric P2")
    _ax1.plot([], [], color=C["truth"], lw=0.8, label="unit circle")
    _ax1.set(aspect="equal", xlim=(-0.03, 1.05), ylim=(-0.03, 1.05),
             title=f"n = {c_n.value}: {_m.n_triangles} triangles")  # fmt: skip
    _ax1.legend(fontsize=7, loc="lower left")
    _h = DISK[:, 0]
    _ps = viz.empirical_order(_h, DISK[:, 1])
    _pc = viz.empirical_order(_h, DISK[:, 2])
    _i = DISK_N.index(c_n.value)
    _ax2.loglog(_h, DISK[:, 1], "s-", color=C["straight"],
                label=f"straight (slope {_ps:.2f})")  # fmt: skip
    _ax2.loglog(_h, DISK[:, 2], "o-", color=C["isoparametric"],
                label=f"isoparametric (slope {_pc:.2f})")  # fmt: skip
    for _col in (1, 2):
        _ax2.plot(_h[_i], DISK[_i, _col], "o", ms=10, mfc="none", color=C["selected"])
    viz.loglog_reference(_ax2, _h, 2, (_h[-1], DISK[-1, 1] / 2), "h²")
    viz.loglog_reference(_ax2, _h, 4, (_h[-1], DISK[-1, 2] / 2), "h⁴")
    _ax2.invert_xaxis()
    _ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    _ax2.set(xlabel="mesh width h", ylabel="|area − π/4|", title="Area of the domain")
    _ax2.legend(fontsize=8)
    _fig.tight_layout()
    viz.experiment(
        [c_n],
        _fig,
        mo.md(rf"""
    The straight mesh loses area like $h^{{{_ps:.2f}}}$, the curved one like
    $h^{{{_pc:.2f}}}$: at n = {c_n.value} the errors are {DISK[_i, 1]:.1e} and
    {DISK[_i, 2]:.1e}, a factor {DISK[_i, 1] / DISK[_i, 2]:.0f} apart, and at
    n = {DISK_N[-1]} the factor is {DISK[-1, 1] / DISK[-1, 2]:.0f}.

    Fourth order from a quadratic is more than one might expect: the area
    under the parabola is exactly Simpson's rule (chapter 3) applied to the arc
    over its chord. Simpson's rule also integrates cubics exactly, so each edge
    has an area error of only $O(h^5)$, and the $O(1/h)$ boundary edges
    together one of $O(h^4)$.

    On the coarsest meshes the straight chords visibly cut the disk; the
    parabolas are almost indistinguishable from the circle already at n = 2. A
    solution can be no more accurate than the domain it is computed on, so the
    straight mesh's area error, of order $h^{{{_ps:.1f}}}$, is a floor that
    would cap P2 below its third order in $L^2$; the curved elements lower
    that floor to $h^{{{_pc:.1f}}}$.
    """),
        readout=(
            "area error straight / curved",
            f"{DISK[_i, 1]:.1e} / {DISK[_i, 2]:.1e}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(elasticity, np, viz):
    # FE tip deflection over beam theory for every nu and mesh, computed once
    NU_STEPS = [0.0, 0.2, 0.3, 0.4, 0.45, 0.49, 0.499]
    BEAM_NY = [2, 4] if viz.fast_mode() else [2, 4, 8]
    BEAM = {}
    for _ny in BEAM_NY:
        _rows = []
        for _nu in NU_STEPS:
            _r, _d = elasticity.cantilever(8 * _ny, _ny, nu=_nu)
            _ref = elasticity.beam_tip_deflection(8.0, 1.0, 1.0, _nu, 1e-3)
            _rows.append((_d / _ref, _r.iterations))
        BEAM[_ny] = np.array(_rows)
    # one deformation scale for every nu and mesh, so that locking shows
    BEAM_SCALE = 1.5 / elasticity.beam_tip_deflection(8.0, 1.0, 1.0, 0.0, 1e-3)
    return BEAM, BEAM_SCALE, NU_STEPS


@app.cell(hide_code=True)
def _(NU_STEPS, mo):
    e_nu = mo.ui.slider(steps=NU_STEPS, value=0.3, label="Poisson ratio ν",
                        show_value=True)  # fmt: skip
    e_ny = mo.ui.slider(steps=[2, 4, 8], value=4, label="elements across the height",
                        show_value=True)  # fmt: skip
    mo.md(r"""
    ## 7. Linear elasticity and locking

    A loaded solid moves each point by a displacement $u = (u_x, u_y)$. The
    strain is the symmetric gradient, and Hooke's law gives the stress:

    $$\varepsilon(u) = \frac12\bigl(\nabla u + \nabla u^T\bigr), \qquad
    \sigma = 2\mu\,\varepsilon + \lambda\,\mathrm{tr}(\varepsilon)\,I .$$

    Equilibrium $-\operatorname{div}\sigma = f$ has the weak form

    $$\int_\Omega \sigma(u) : \varepsilon(v)\,dx = \int_\Omega f\cdot v\,dx
    \qquad\text{for all } v .$$

    It is the Poisson problem with two unknowns per node. On a P1 triangle
    the strain is constant, $\varepsilon = B\,u_T$ with a $3\times 6$
    matrix $B$ of hat gradients, and the element matrix is
    $|T|\,B^T D\,B$ with the $3\times 3$ material matrix $D$ (plane
    strain). The Lamé parameters

    $$\mu = \frac{E}{2(1+\nu)}, \qquad
    \lambda = \frac{E\nu}{(1+\nu)(1-2\nu)}$$

    come from Young's modulus $E$ and Poisson's ratio $\nu$; as
    $\nu \to \tfrac12$ the material becomes incompressible and
    $\lambda \to \infty$.

    The test is a cantilever, $8 \times 1$, clamped on the left and pulled
    down by its own weight. Beam theory (Euler–Bernoulli bending plus
    Timoshenko's shear term) predicts the tip deflection. The deformation
    is drawn with one fixed scale factor for every ν.
    """)
    return e_nu, e_ny


@app.cell(hide_code=True)
def _(BEAM, BEAM_SCALE, C, NU_STEPS, e_ny, e_nu, elasticity, mo, np, plt, viz):
    _nu, _ny = e_nu.value, e_ny.value
    _L, _H, _q = 8.0, 1.0, 1e-3
    _r, _d = elasticity.cantilever(8 * _ny, _ny, nu=_nu)
    _ref = elasticity.beam_tip_deflection(_L, _H, 1.0, _nu, _q)
    _lam, _mu = elasticity.lame_parameters(1.0, _nu)
    # beam theory centre line: bending w x²(6L² − 4Lx + x²)/(24 E'I) plus shear
    _x = np.linspace(0, _L, 200)
    _w, _Ep, _G = _q * _H, 1.0 / (1 - _nu**2), 1.0 / (2 * (1 + _nu))
    _v = _w * _x**2 * (6 * _L**2 - 4 * _L * _x + _x**2) / (24 * _Ep * _H**3 / 12)
    _v += _w * (_L * _x - _x**2 / 2) / (5 / 6 * _G * _H)
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[1.6, 1])
    _P0 = _r.mesh.points
    _P1 = _r.deformed_points(BEAM_SCALE)
    _ax1.triplot(_P0[:, 0], _P0[:, 1], _r.mesh.triangles, color=C["faint"], lw=0.5)
    _ax1.triplot(_P1[:, 0], _P1[:, 1], _r.mesh.triangles, color=C["fem"], lw=0.6)
    _ax1.plot(_x, _H / 2 - BEAM_SCALE * _v, "--", color=C["truth"], lw=1.2,
              label="beam theory, centre line")  # fmt: skip
    _ax1.plot([], [], color=C["fem"], label="P1 finite elements")
    _ax1.axvline(0, color=C["guide"], lw=3)
    _ax1.set(aspect="equal", xlim=(-0.3, _L + 0.3), ylim=(-1.9, 1.3),
             xlabel="x", title=f"ν = {_nu:g}, {8 * _ny} × {_ny} cells, "
             f"displacement × {BEAM_SCALE:.2f}")  # fmt: skip
    _ax1.legend(fontsize=7, loc="lower left")
    _idx = np.arange(len(NU_STEPS))
    _marks = {2: "^", 4: "s", 8: "o"}
    for _k, _tab in BEAM.items():
        _sel = _k == _ny
        _ax2.plot(_idx, _tab[:, 0], _marks[_k] + "-",
                  color=C["fem"] if _sel else C["guide"], lw=2 if _sel else 1,
                  ms=4, label=f"{8 * _k} × {_k}")  # fmt: skip
    _ax2.plot(NU_STEPS.index(_nu), _d / _ref, "o", ms=10, mfc="none",
              color=C["truth"])  # fmt: skip
    _ax2.axhline(1.0, ls="--", color=C["truth"], lw=1, label="beam theory")
    _ax2.set_xticks(_idx, [f"{_s:g}" for _s in NU_STEPS], fontsize=7)
    _ax2.set(xlabel="Poisson ratio ν", ylabel="FE tip / beam tip", ylim=(0, 1.1),
             title="Stiffening of P1 triangles")  # fmt: skip
    _ax2.legend(fontsize=7, loc="lower left")
    _fig.tight_layout()
    _kc, _kf = min(BEAM), max(BEAM)
    _i0, _i1 = 0, len(NU_STEPS) - 1
    viz.experiment(
        [e_nu, e_ny],
        _fig,
        mo.md(rf"""
    Two kinds of stiffening show up. At ν = 0 the ratio rises from
    {BEAM[_kc][_i0, 0]:.2f} ({8 * _kc} × {_kc} cells) to
    {BEAM[_kf][_i0, 0]:.2f} ({8 * _kf} × {_kf}): constant-strain triangles
    cannot bend without also shearing, so a coarse beam is too stiff, but this
    **shear locking** fades as the mesh is refined.

    As ν → ½ a second effect takes over. Every triangle must keep its area,
    and a P1 mesh has only a few deformations that do so; at ν =
    {NU_STEPS[_i1]:g} the ratio is {BEAM[_kc][_i1, 0]:.2f} on the coarse mesh
    and still {BEAM[_kf][_i1, 0]:.2f} on the fine one. That is **volumetric
    locking**: the error constant in Céa's lemma grows with $\lambda/\mu$ (now
    {_lam / _mu:.3g}), so convergence is technically still there but useless.

    CG pays as well: {int(BEAM[_kf][_i0, 1])} iterations at ν = 0 against
    {int(BEAM[_kf][_i1, 1])} at ν = {NU_STEPS[_i1]:g} on the {8 * _kf} × {_kf}
    mesh, because the condition number scales with $\lambda/\mu$.

    The cures are higher-order elements, a mixed formulation with the pressure
    as a second unknown, or, for elements whose strain varies (bilinear
    quadrilaterals, P2), reduced integration of the volumetric term. On P1
    triangles reduced integration changes nothing: the strain is constant, so
    one point is already exact.
    """),
        readout=("tip: FE / beam", f"{_d:.3g} / {_ref:.3g} ({100 * _d / _ref:.0f} %)"),
    )
    return


@app.cell(hide_code=True)
def _(elasticity, fem, fem_p2, inspect, mo):
    _funcs = [
        fem.p1_local_stiffness,
        fem.assemble,
        fem.residual_estimator,
        fem.refine_marked,
        fem_p2.p2_local_stiffness,
        elasticity.elasticity_stiffness,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 8. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part2/ch16_finite_elements/`) and tested in
    `tests/part2/ch16_finite_elements/`.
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

    1. **Weak form plus Galerkin turns a PDE into a sparse SPD system on any
       mesh.** Assembly is a loop over elements that scatters small dense
       matrices; COO-to-CSR sums the overlaps. On a uniform grid it is the
       finite difference matrix in disguise.
    2. **The error of the Galerkin solution is a best-approximation error.**
       Céa's lemma reduces it to interpolation: $O(h^k)$ for the gradient and,
       by duality, $O(h^{k+1})$ for the values with degree $k$, if the solution is
       smooth and curved boundaries are mapped isoparametrically. Its constant
       depends on the problem: near-incompressible elasticity makes it huge,
       and P1 locks.
    3. **Singularities are local, so the cure is local.** A residual
       estimator finds them, Dörfler marking and newest vertex bisection
       refine there, and the optimal rate comes back.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Connections to other chapters

    - **Chapter 2 (interpolation):** P1 elements are piecewise linear
      interpolation in 2D; Céa's lemma turns the PDE error into an
      interpolation error. **Part 4 (the follow-up project), sparse
      grids:** the hats are the same functions as in the hierarchical basis.
    - **Chapter 3 (quadrature):** loads and errors are integrated with
      Gauss-type rules on triangles; the isoparametric boundary gains an
      order for the same reason as Simpson's rule.
    - **Chapters 4 and 6 (solvers):** $K$ is SPD, so Cholesky or CG; its
      condition number grows like $h^{-2}$, so CG needs $O(1/h)$ iterations.
    - **Chapter 2.1 (heat equation):** with the mass matrix $M$ the heat
      equation becomes $M u' = -K u$, and implicit Euler solves
      $(M + \delta t\, K)\,u_{\text{new}} = M u_{\text{old}}$.
    - **Later chapters:** sparse direct solvers, reorderings, ILU and
      algebraic multigrid on these matrices (chapter 3.5); incompressible
      flow on a staggered grid (chapter 2.6); physics-informed networks
      compared with classical solvers (scientific machine learning, in Part 4,
      the follow-up project).
    """)
    return


@app.cell
def _(mo):
    from numprog import exercises

    _names = exercises.names(16)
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
        data=lambda: exercises.worksheet_pdf([16], count=6, seed=practice_new.value),
        filename="worksheet_2.5.pdf",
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
