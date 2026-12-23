"""Render the static README figures into assets/.

Run with: uv run --with brotli python scripts/make_figures.py
Only some: uv run --with brotli python scripts/make_figures.py ch17 ch2   (name
prefixes). The lettering is Inter from notebooks/part2/public/fonts/, so it does
not depend on the fonts of the machine; brotli unpacks the .woff2 file.
"""

import re
import sys
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.collections
import matplotlib.colors
import matplotlib.font_manager
import matplotlib.patches
import matplotlib.ticker

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from numprog import viz  # noqa: E402
from numprog.part1.ch04_direct_solvers import linear_direct as ld  # noqa: E402
from numprog.part1.ch06_iterative_methods import iterative as it  # noqa: E402
from numprog.part2.ch09_heat_equation import heat as ht  # noqa: E402
from numprog.part2.ch13_modelling import models as mdl  # noqa: E402
from numprog.part2.ch14_time_integration import time_integration as ti  # noqa: E402
from numprog.part2.ch15_finite_volumes import conservation as cl  # noqa: E402
from numprog.part2.ch16_finite_elements import fem  # noqa: E402
from numprog.part2.ch17_flow import flow as fl  # noqa: E402
from numprog.part2.ch17_flow import lbm  # noqa: E402
from numprog.part2.ch30_dg_spectral import dg  # noqa: E402
from numprog.part2.ch30_dg_spectral import spectral_collocation as sc  # noqa: E402
from numprog.part3.ch11_space_filling_curves import partition as pt  # noqa: E402
from numprog.part3.ch12_particles import particles as pc  # noqa: E402
from numprog.part3.ch18_sparse_hpc_linalg import hpc_linalg as hl  # noqa: E402
from numprog.part3.ch19_parallel_algorithms import parallel as par  # noqa: E402
from numprog.part3.ch20_shared_memory import concurrency as cc  # noqa: E402
from numprog.part3.ch31_fast_summation import fast_summation as fs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
INTER = ROOT / "notebooks" / "part2" / "public" / "fonts" / "inter-latin.woff2"
# the pictures lie on the site's tiles, so they share the tiles' background
PAPER = re.search(
    r"--thumb-bg: (#\w+);", (ROOT / "web" / "style.css").read_text()
).group(1)


def gallery_style(tmp: Path) -> None:
    """viz's style with Inter lettering on the gallery's background.

    Matplotlib reads neither .woff2 nor the weights of a variable font, so the
    regular and the bold weight are written to tmp as .ttf files; they must stay
    there while the figures are drawn. DejaVu Sans fills in what the Latin file
    lacks (₁, ∞, Greek).
    """
    from fontTools.ttLib import TTFont
    from fontTools.varLib import instancer

    viz.setup_style("light")
    for name, weight in (("Regular", 400), ("Bold", 700)):
        font = instancer.instantiateVariableFont(TTFont(INTER), {"wght": weight})
        font.flavor = None
        font["OS/2"].usWeightClass = weight
        font.save(tmp / f"Inter-{name}.ttf")
        entry = matplotlib.font_manager.FontEntry(
            fname=str(tmp / f"Inter-{name}.ttf"), name="Inter", weight=weight
        )
        matplotlib.font_manager.fontManager.ttflist.append(entry)
    matplotlib.rcParams.update(
        {
            "font.family": ["Inter", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Inter",
            "mathtext.cal": "DejaVu Sans",  # the default is missing on most machines
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
        }
    )


def capstone_heat(path: Path) -> None:
    """The heat equation capstone: cooling, explicit blow-up, solver iterations."""
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12, 3.6), width_ratios=[0.85, 1, 1]
    )
    N = 63
    run = ht.heat_implicit(N, ht.initial_hot_square(N), 0.002, 5, keep_every=5)
    ax1.imshow(
        run.states[-1].reshape(N, N), origin="lower", cmap="inferno", vmin=0, vmax=1
    )
    ax1.set(title="the hot plate at t = 0.01", xticks=[], yticks=[])
    ax1.grid(False)

    N = 31
    u0 = ht.initial_hot_square(N)
    dt = 1.02 * ht.explicit_stability_limit(N)
    steps = int(np.ceil(0.05 / dt))
    ex = ht.heat_explicit(N, u0, dt, steps)
    im = ht.heat_implicit(N, u0, dt, steps, solver="cg")
    ax2.semilogy(ex.t, ex.max_norm, color=viz.ORANGE, label="explicit Euler")
    ax2.semilogy(im.t, im.max_norm, color=viz.BLUE, label="implicit Euler")
    ax2.set(xlabel="t", ylabel="max |u|", title="δt = 1.02 × stability limit")
    ax2.yaxis.set_minor_formatter(plt.NullFormatter())
    ax2.legend(loc="upper left", fontsize=8)

    Ns = [15, 31, 63, 127]
    for solver, color, label in (
        ("cg", viz.BLUE, "CG"),
        ("pcg_mg", viz.VIOLET, "CG + multigrid"),
        ("multigrid", viz.AQUA, "multigrid"),
    ):
        its = [
            ht.heat_implicit(
                n, ht.initial_hot_square(n), 0.01, 3, solver=solver, tol=1e-8
            ).iterations.mean()
            for n in Ns
        ]
        ax3.semilogx(np.array(Ns) ** 2, its, "o-", color=color, label=label)
    ax3.set(
        xlabel="unknowns n = N²",
        ylabel="iterations per step",
        title="one implicit step, three solvers",
    )
    ax3.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch14_time_integration(path: Path) -> None:
    """Stability regions of BDF methods, and L-stability on a stiff transient."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = [viz.BLUE, viz.AQUA, viz.ORANGE, viz.VIOLET]
    for k, color in zip((1, 2, 4, 6), colors, strict=True):
        bl = ti.boundary_locus(ti.bdf(k))
        ax1.plot(bl.real, bl.imag, color=color, label=f"BDF{k}")
    ax1.axhline(0, color=viz.COLORS["guide"], lw=0.8)
    ax1.axvline(0, color=viz.COLORS["guide"], lw=0.8)
    ax1.set(xlim=(-4, 14), ylim=(-9, 9), aspect="equal", xlabel="Re z", ylabel="Im z")
    ax1.set_title("BDF: stable outside each curve")
    ax1.legend(fontsize=8, loc="upper left")
    lam = -1e4

    def f(t, y):
        return lam * (y - np.cos(t)) - np.sin(t)

    def jac(t, y):
        return np.array([[lam]])

    t, Y = ti.lmm_solve(ti.AM1, f, (0, 1), 2.0, 0.05, jac=jac)
    ax2.plot(t, Y[:, 0] - np.cos(t), "o-", color=viz.COLORS["naive"], markersize=3,
             label="trapezoid (A-stable, R(−∞) = −1)")  # fmt: skip
    t, Y = ti.irk_solve(ti.RADAU_IIA3, f, (0, 1), 2.0, 0.05, jac=jac)
    ax2.plot(t, Y[:, 0] - np.cos(t), "s-", color=viz.COLORS["stable"], markersize=3,
             label="Radau IIA (L-stable, R(−∞) = 0)")  # fmt: skip
    ax2.set(xlabel="t", ylabel="y − cos t", ylim=(-1.2, 1.5))
    ax2.set_title("A stiff transient, λ = −10⁴, h = 0.05")
    ax2.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch15_finite_volumes(path: Path) -> None:
    """Advection of a square wave and a Gaussian, and a traffic jam."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.3, 1]}
    )

    def profile(x):
        return np.where((x > 0.1) & (x < 0.35), 1.0, 0.0) + np.exp(
            -300 * (x - 0.7) ** 2
        )

    x, dx = cl.cell_centers(0, 1, 200)
    u0 = cl.cell_averages(profile, 0, 1, 200)
    ax1.plot(x, u0, color=viz.COLORS["reference"], lw=1.2, label="exact")
    for name, nf, lim, color in (
        ("upwind", "upwind", None, viz.ORANGE),
        ("Lax–Wendroff", "Lax-Wendroff", None, viz.VIOLET),
        ("MUSCL superbee", "Godunov", "superbee", viz.BLUE),
    ):
        r = cl.fv_solve(u0, dx, [1.0], cl.advection(1.0), nf, limiter=lim, cfl=0.5, x=x)
        ax1.plot(x, r.U[-1], color=color, label=name)
    ax1.set(xlabel="x", ylabel="u", ylim=(-0.35, 1.35))
    ax1.set_title("Advection, one revolution: smearing, wiggles, limiter")
    ax1.legend(fontsize=8, ncol=2)
    xs, dxs = cl.cell_centers(0, 2, 300)
    rho = np.where(xs < 1.0, 0.2, 1.0)
    times = np.linspace(0, 1.0, 41)
    r = cl.fv_solve(
        rho, dxs, times, cl.lwr_traffic(), "Godunov", boundary="outflow", x=xs
    )
    im = ax2.imshow(
        r.U,
        origin="lower",
        aspect="auto",
        extent=(0, 2, 0, 1),
        cmap="magma_r",
        vmin=0,
        vmax=1,
    )
    fig.colorbar(im, ax=ax2, label="car density")
    ax2.set(xlabel="position (cars drive right)", ylabel="time")
    ax2.grid(False)
    ax2.set_title("Traffic: the queue grows backwards")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch19_parallel(path: Path) -> None:
    """Allreduce algorithms vs. message size, and Jacobi vs. CG scaling."""
    alpha, beta, gamma = 2e-6, 1e-9, 1e-9
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.9))

    p = 16
    ns = np.unique(np.logspace(0, 7, 120).astype(int))
    for name, label, role, style in (
        (
            "allreduce_recursive_doubling",
            "recursive doubling",
            "recursive_doubling",
            "-",
        ),
        ("allreduce_ring", "ring", "ring", "-"),
        ("allreduce_reduce_bcast", "reduce + broadcast", "reduce_bcast", "-"),
    ):
        t = [par.collective_cost(name, p, int(n), alpha, beta) for n in ns]
        ax1.loglog(
            8 * ns, np.array(t) * 1e6, style, color=viz.COLORS[role], label=label
        )
        fn = par.COLLECTIVES[name]
        sizes = [p * 4**k for k in range(0, 9, 2)]

        def prog(comm, n, fn=fn):
            return (yield from fn(comm, np.ones(n)))

        sim = [par.run_spmd(prog, p, n, alpha=alpha, beta=beta).time for n in sizes]
        ax1.plot([8 * n for n in sizes], np.array(sim) * 1e6, "o",
                 color=viz.COLORS[role], markersize=4)  # fmt: skip
    ax1.set(xlabel="message size [bytes]", ylabel="time [µs]")
    ax1.set_title(f"Allreduce on p = {p}: lines formula, dots simulated")
    ax1.legend(fontsize=8)

    N, k = 128, 5
    f = np.random.default_rng(0).standard_normal(N * N)
    ps = [1, 2, 4, 8, 16, 32, 64]
    grids = {1: (1, 1), 2: (2, 1), 4: (2, 2), 8: (4, 2), 16: (4, 4), 32: (8, 4),
             64: (8, 8)}  # fmt: skip
    t_cg = [par.parallel_cg_poisson(f, k, *grids[q], alpha=alpha, beta=beta,
                                    gamma=gamma)[2].time for q in ps]  # fmt: skip
    t_jac = [par.parallel_jacobi_2d(f, k, *grids[q], alpha=alpha, beta=beta,
                                    gamma=gamma)[1].time for q in ps]  # fmt: skip
    ax2.loglog(ps, ps, ":", color=viz.COLORS["reference"], label="ideal")
    ax2.loglog(ps, t_jac[0] / np.array(t_jac), "o-", color=viz.COLORS["jacobi"],
               label="Jacobi (neighbour messages only)")  # fmt: skip
    ax2.loglog(ps, t_cg[0] / np.array(t_cg), "o-", color=viz.COLORS["cg"],
               label="CG (+ 2 allreduces per iteration)")  # fmt: skip
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log", base=2)
    ax2.set(xlabel="processes p", ylabel="speedup")
    ax2.set_title(f"Strong scaling in the simulator, N = {N}")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch11_partitioning(path: Path) -> None:
    """A quadtree around a front cut along the Hilbert curve; edge cut vs. p."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.2]}
    )
    cmap = ListedColormap(plt.get_cmap("tab20").colors[::2])
    q = pt.quadtree(pt.front_criterion(0.1), 7, 2)
    parts = pt.sfc_partition(np.ones(q.n_leaves), 8)
    h = 2.0**-q.max_level
    for k in range(q.n_leaves):
        ax1.add_patch(Rectangle((q.col[k] * h, q.row[k] * h), q.size[k], q.size[k],
                                facecolor=cmap(parts[k] % 10),
                                edgecolor=viz.COLORS["mesh"], lw=0.25))  # fmt: skip
    c = q.centers
    ax1.plot(c[:, 0], c[:, 1], color=viz.TEXT, lw=0.4, alpha=0.6)
    ax1.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[], yticks=[])
    ax1.grid(False)
    ax1.set_title(f"{q.n_leaves} quadtree leaves on 8 processes (Hilbert)")
    N = 32
    E = pt.grid_edges(N)
    ps = [2, 4, 8, 16, 32, 64]
    for name, role, make in (
        ("strips", "strips", lambda p: pt.strip_partition(N, p)),
        ("Hilbert curve", "hilbert", lambda p: pt.curve_partition(5, p, "hilbert")),
        ("Morton curve (same cuts)", "morton",
         lambda p: pt.curve_partition(5, p, "morton")),
        ("spectral bisection", "spectral",
         lambda p: pt.recursive_spectral_bisection(E, N * N, p)),
    ):  # fmt: skip
        pp = [p for p in ps if name != "strips" or p <= N]
        cuts = [pt.partition_quality(make(p), E).edge_cut for p in pp]
        ax2.loglog(pp, cuts, marker="o", ms=4, color=viz.COLORS[role], label=name,
                   ls=":" if role == "morton" else "-")  # fmt: skip
    ax2.set_xscale("log", base=2)
    ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    ax2.set(xlabel="processes p", ylabel="edge cut (communication)")
    ax2.set_title(f"Partitioning the {N} × {N} grid")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch16_finite_elements(path: Path) -> None:
    """Adaptive mesh on the L-shape, and uniform vs. adaptive convergence."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.25]}
    )
    ul, gl = fem.l_shape_solution()

    def zero(X):
        return 0 * X[:, 0]

    steps = fem.adaptive_poisson(fem.l_shape_mesh(2), zero, ul, steps=16)
    s = steps[11]
    mappable = viz.trimesh(
        ax1, s.result.mesh.points, s.result.mesh.triangles, s.result.u, linewidth=0.3
    )
    fig.colorbar(mappable, ax=ax1, shrink=0.8)
    ax1.set_title(f"Adaptive mesh, {s.result.mesh.n_triangles} triangles")
    dofs = [st.result.dofs for st in steps]
    err = [fem.h1_error(st.result.mesh, st.result.u, gl) for st in steps]
    m, ud, ue = fem.l_shape_mesh(2), [], []
    for _ in range(5):
        r = fem.solve_poisson(m, zero, ul)
        ud.append(r.dofs)
        ue.append(fem.h1_error(m, r.u, gl))
        m = fem.refine_uniform(m)
    u, f, g = fem.sine_solution()
    sd, se = [], []
    for n in (4, 8, 16, 32, 64):
        sq = fem.square_mesh(n)
        r = fem.solve_poisson(sq, f)
        sd.append(r.dofs)
        se.append(fem.h1_error(sq, r.u, g))
    ax2.loglog(ud, ue, "s-", color=viz.COLORS["uniform"], label="L-shape, uniform")
    ax2.loglog(dofs, err, "o-", color=viz.COLORS["adaptive"], label="L-shape, adaptive")
    ax2.loglog(sd, se, "^--", color=viz.COLORS["reference"],
               label="smooth solution, uniform")  # fmt: skip
    viz.loglog_reference(ax2, dofs[2:], -0.5, (dofs[-1], err[-1] / 1.6), r"$N^{-1/2}$")
    viz.loglog_reference(ax2, ud, -1 / 3, (ud[-1], ue[-1] * 1.6), r"$N^{-1/3}$")
    ax2.set(xlabel="unknowns N", ylabel="H¹ error")
    ax2.set_title("A corner singularity: uniform vs. adaptive")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch18_sparse_hpc(path: Path) -> None:
    """Preconditioned CG iterations against size; s-step CG with two bases."""
    from numprog.part1.ch06_iterative_methods.sparse import poisson_2d_csr

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    rows = {"CG": [], "ILU(0)": [], "two-level Schwarz": [], "AMG": []}
    dofs = []
    for n in (8, 16, 32):
        m = fem.square_mesh(n)
        K = fem.stiffness_matrix(m).submatrix(m.free)
        b = np.ones(K.shape[0])
        dofs.append(K.shape[0])
        parts = pt.recursive_coordinate_bisection(m.points[m.free], 16)
        rows["CG"].append(it.cg(K, b, tol=1e-8).iterations)
        rows["ILU(0)"].append(it.pcg(K, b, hl.ilu0(K), tol=1e-8).iterations)
        rows["two-level Schwarz"].append(
            it.pcg(K, b, hl.additive_schwarz(K, parts, 1, True), tol=1e-8).iterations
        )
        rows["AMG"].append(
            it.pcg(
                K, b, hl.smoothed_aggregation_amg(K).preconditioner(), tol=1e-8
            ).iterations
        )
    for name, role in (
        ("CG", "naive"),
        ("ILU(0)", "pcg_ssor"),
        ("two-level Schwarz", "pcg_sgs"),
        ("AMG", "adaptive"),
    ):
        ax1.loglog(dofs, rows[name], "o-", color=viz.COLORS[role], label=name)
    ax1.set(xlabel="unknowns (P1 FEM, unit square)", ylabel="iterations to 1e-8")
    ax1.set_title("Preconditioners: only AMG stays flat")
    ax1.legend(fontsize=8)
    A = poisson_2d_csr(31)
    b = np.random.default_rng(6).normal(size=961)
    bounds = hl.eigenvalue_bounds(A)
    c = hl.cg_counted(A, b, tol=1e-10)
    ax2.semilogy(c.residuals, color=viz.COLORS["naive"], lw=2.5,
                 label=f"CG, {c.reductions} reductions")  # fmt: skip
    for s, basis, role in ((10, "monomial", "rcb"), (16, "chebyshev", "spectral")):
        r = hl.s_step_cg(A, b, s, basis, tol=1e-10, bounds=bounds)
        ax2.semilogy(
            np.arange(len(r.residuals)) * s,
            r.residuals,
            "o-",
            ms=4,
            color=viz.COLORS[role],
            label=f"s-step CG, s = {s}, {basis}: {r.reductions} reductions",
        )
    ax2.set(xlabel="matrix-vector products", ylabel="relative residual")
    ax2.set_title("Communication-avoiding CG: the basis decides")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch17_flow(path: Path) -> None:
    """Re = 1000 cavity streamlines, projection against lattice Boltzmann on
    the centre line, decaying 2D turbulence and its spectrum."""
    fig, (ax1, ax4, ax2, ax3) = plt.subplots(
        1, 4, figsize=(15, 4.0), gridspec_kw={"width_ratios": [1, 1, 1, 1.2]}
    )
    st = fl.load_cavity(1000)
    x = np.linspace(0, 1, st.N + 1)
    ax1.contour(
        x,
        x,
        st.psi,
        levels=np.linspace(st.psi.min(), 0, 14)[1:-1],
        colors=viz.COLORS["simulation"],
        linewidths=1,
        linestyles="solid",
    )
    ax1.contour(x, x, st.psi, levels=[1e-6, 1e-5, 1e-4, 5e-4],
                colors=viz.COLORS["les"], linewidths=1, linestyles="solid")  # fmt: skip
    ax1.set(aspect="equal", xticks=[], yticks=[])
    ax1.set_title("lid-driven cavity, Re = 1000")
    gy, gu = fl.GHIA_U[1000]
    lb = lbm.load_centerline(1000)
    ax4.plot(st.u, st.y, color=viz.COLORS["simulation"],
             label=f"projection, {st.N}² cells")  # fmt: skip
    ax4.plot(lb.u, lb.y, color=viz.COLORS["lbm"],
             label=f"lattice Boltzmann, {lb.N}² nodes")  # fmt: skip
    ax4.plot(gu, gy, "o", ms=3.5, color=viz.COLORS["ghia"], label="Ghia et al. (1982)")
    ax4.set(xlabel="u(0.5, y)", ylabel="y")
    ax4.set_title("centre line: two methods, one flow")
    ax4.legend(fontsize=7, loc="lower right")
    w0 = fl.random_vorticity(128, k_peak=8.0, rng=3)
    run = fl.vorticity_spectral_run(w0, 0.01, 800, nu=2.5e-4, record_every=800)
    w = run.omega[-1]
    lim = np.abs(w).max()
    ax2.imshow(w, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower")
    ax2.set(xticks=[], yticks=[])
    ax2.set_title(f"2D turbulence, vorticity at t = {run.times[-1]:.0f}")
    k0, E0 = fl.energy_spectrum(run.omega[0])
    k, E = fl.energy_spectrum(w)
    ax3.loglog(k0, np.maximum(E0, 1e-16), color=viz.COLORS["reference"], lw=1,
               label="t = 0")  # fmt: skip
    ax3.loglog(k, np.maximum(E, 1e-16), color=viz.COLORS["dns"],
               label=f"t = {run.times[-1]:.0f}")  # fmt: skip
    ref = E[10] * (k / k[10]) ** -3.0
    ax3.loglog(k[5:45], ref[5:45], ":", color=viz.COLORS["ghia"], label="k⁻³")
    ax3.set(xlabel="wavenumber k", ylabel="E(k)", ylim=(1e-10, 1))
    ax3.set_title("energy spectrum: the enstrophy cascade")
    ax3.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch12_particles(path: Path) -> None:
    """Verlet against RK4 energy at equal cost, and Barnes-Hut error against work."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))
    X = pc.lattice(6, 7.5)
    V = pc.maxwell_velocities(36, 0.5, rng=3)
    h = 0.004
    ver = pc.md_run(X, V, 7.5, h, 10000, "verlet", record_every=50)
    rk4 = pc.md_run(X, V, 7.5, 4 * h, 2500, "rk4", record_every=10)
    ax1.plot(ver.t, ver.total - ver.total[0], color=viz.COLORS["rk4"],
             label="Störmer-Verlet, δt = 0.004")  # fmt: skip
    ax1.plot(rk4.t, rk4.total - rk4.total[0], color=viz.COLORS["euler"],
             label="RK4, δt = 0.016 (same cost)")  # fmt: skip
    ax1.set(xlabel="t", ylabel="E(t) − E(0)")
    ax1.set_title("36 Lennard-Jones atoms: energy over 10⁴ force evaluations")
    ax1.legend(fontsize=8)
    rng = np.random.default_rng(5)
    Y = np.vstack([np.clip(rng.normal(0.3, 0.07, (1500, 2)), 0.001, 0.999),
                   np.clip(rng.normal(0.7, 0.05, (1000, 2)), 0.001, 0.999),
                   rng.random((500, 2))])  # fmt: skip
    Fd, kd = pc.gravity_forces_direct(Y)
    for theta in (0.2, 0.3, 0.5, 0.7, 1.0, 1.4):
        F, k = pc.barnes_hut_forces(Y, theta=theta)
        err = np.linalg.norm(F - Fd, axis=1).mean() / np.linalg.norm(Fd, axis=1).mean()
        ax2.loglog(k / kd, err, "o", color=viz.COLORS["les"])
        ax2.annotate(f"θ = {theta}", (k / kd, err), xytext=(5, 4),
                     textcoords="offset points", fontsize=8)  # fmt: skip
    ax2.set(xlabel="work relative to direct summation", ylabel="relative force error")
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_title("Barnes-Hut on 3000 bodies: accuracy for work")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch13_modelling(path: Path) -> None:
    """Traffic automaton space-time diagram, fundamental diagram, M/M/1 queue."""
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(13, 4.0), gridspec_kw={"width_ratios": [1.2, 1, 1]}
    )
    run = mdl.nagel_schreckenberg(300, 0.25, 5, 0.25, 300, rng=2)
    img = np.where(run.speeds >= 0, run.speeds, np.nan)
    ax1.imshow(img[100:], aspect="auto", cmap="RdYlGn", vmin=0, vmax=5,
               interpolation="nearest")  # fmt: skip
    ax1.set(xlabel="position", ylabel="time step (runs down)")
    ax1.set_title("traffic automaton: jams move backwards")
    rho = np.linspace(0.02, 0.8, 24)
    for p, c in ((0.0, viz.COLORS["reference"]), (0.25, viz.COLORS["simulation"])):
        ax2.plot(rho, mdl.fundamental_diagram(rho, L=300, p_slow=p, steps=200,
                                              warmup=150, rng=3),
                 "o-", ms=3, color=c, label=f"dawdling p = {p}")  # fmt: skip
    ax2.set(xlabel="density", ylabel="flux (cars per step)")
    ax2.set_title("fundamental diagram")
    ax2.legend(fontsize=8)
    rhos = np.array([0.2, 0.4, 0.5, 0.6, 0.7, 0.8])
    sims = [np.mean([mdl.mm1_simulate(r, 1.0, 10000, rng=s).L for s in range(4)])
            for r in rhos]  # fmt: skip
    fine = np.linspace(0.05, 0.85, 100)
    ax3.plot(fine, fine / (1 - fine), color=viz.COLORS["reference"], label="ρ/(1 − ρ)")
    ax3.plot(rhos, sims, "o", color=viz.COLORS["simulation"], label="event simulation")
    ax3.set(xlabel="utilisation ρ", ylabel="customers in system")
    ax3.set_title("the M/M/1 queue")
    ax3.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch20_shared_memory(path: Path) -> None:
    """False sharing against padding, and work-stealing speedup against Brent."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.9))
    pads = [8, 16, 32, 48, 64, 128]
    inv = [cc.simulate_coherent_caches(cc.false_sharing_trace(2, 200, p)).invalidations
           for p in pads]  # fmt: skip
    colors = [viz.COLORS["naive"] if v else viz.COLORS["stable"] for v in inv]
    ax1.bar([str(p) for p in pads], inv, color=colors)
    ax1.set(xlabel="distance between the two counters [bytes]", ylabel="invalidations")
    ax1.set_title("false sharing: two cores, 200 increments each")
    g = cc.fork_join_graph(7)
    T1, Ti = g.total_work(), g.span()
    ps = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    ws = [T1 / cc.work_stealing_schedule(g, int(p), 0.1, rng=1).makespan for p in ps]
    ax2.loglog(ps, ps, ":", color=viz.COLORS["reference"], label="ideal p")
    ax2.loglog(ps, T1 / (T1 / ps + Ti), "--", color=viz.COLORS["ghia"],
               label="greedy schedules (Brent): T₁ / (T₁/p + T∞)")  # fmt: skip
    ax2.axhline(T1 / Ti, color=viz.COLORS["reference"], lw=0.8)
    ax2.loglog(ps, ws, "o-", color=viz.COLORS["stable"], label="work stealing")
    ax2.set(xlabel="processors p", ylabel="speedup")
    ax2.set_title(f"fork-join tree, parallelism T₁/T∞ = {T1 / Ti:.0f}")
    ax2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch30_dg_spectral(path: Path) -> None:
    """Limited and unlimited DG at a Burgers shock, and Chebyshev collocation
    against finite differences for a Poisson problem."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))
    p, K = 2, 20
    for lim, role, name in ((False, "unlimited", "unlimited"),
                            (True, "limited", "minmod limiter")):  # fmt: skip
        r = dg.dg_burgers_1d(p, K, t_end=0.4, limiter=lim)
        xs, us = r.sample(10)
        for k, (x, u) in enumerate(zip(xs, us, strict=True)):
            ax1.plot(x, u, color=viz.COLORS[role], lw=1.6,
                     label=name if k == 0 else None)  # fmt: skip
    for x in np.linspace(0, 1, K + 1):
        ax1.axvline(x, color=viz.COLORS["faint"], lw=0.5, zorder=0)
    ax1.set(xlabel="x", ylabel="u", xlim=(0.4, 1.0))
    ax1.set_title(f"Burgers shock, DG with p = {p} on {K} cells")
    ax1.legend(fontsize=8, loc="lower left")

    def u(x: np.ndarray) -> np.ndarray:
        return np.exp(x) * np.sin(np.pi * x)

    def f(x: np.ndarray) -> np.ndarray:  # -u''
        return -np.exp(x) * ((1 - np.pi**2) * np.sin(np.pi * x)
                             + 2 * np.pi * np.cos(np.pi * x))  # fmt: skip

    ncheb = np.arange(4, 41, 2)
    cheb = [np.max(np.abs(sc.cheb_poisson_1d(f, int(m), (u(-1.0), u(1.0))).u
                          - u(sc.cheb_points(int(m))))) for m in ncheb]  # fmt: skip
    nfd = np.array([8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192])
    fd = []
    for m in nfd:
        x = np.linspace(-1, 1, m + 1)
        rhs = (2.0 / m) ** 2 * f(x[1:-1])
        rhs[0] += u(-1.0)
        rhs[-1] += u(1.0)
        ui = ld.thomas(-np.ones(m - 2), 2 * np.ones(m - 1), -np.ones(m - 2), rhs)
        fd.append(np.max(np.abs(ui - u(x[1:-1]))))
    ax2.loglog(ncheb, np.maximum(cheb, 1e-17), "o-", ms=4,
               color=viz.COLORS["chebyshev"],
               label="Chebyshev collocation")  # fmt: skip
    ax2.loglog(nfd, fd, "s-", ms=4, color=viz.COLORS["fd_vs_chebyshev"],
               label="3-point finite differences")  # fmt: skip
    viz.loglog_reference(ax2, nfd, -2.0, (nfd[0], 2 * fd[0]), label="slope −2")
    ax2.set(xlabel="n (degree or number of intervals)", ylabel="max error")
    ax2.set_title("−u'' = f on [−1, 1]: Chebyshev against FD")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch31_fast_summation(path: Path) -> None:
    """The FMM interaction list of one box, and the block-rank picture of an
    H-matrix for the logarithmic kernel."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11, 4.9), gridspec_kw={"width_ratios": [1, 1.1]}
    )
    level, row, col = 3, 4, 2
    m = 2**level
    far = {tuple(b) for b in fs.interaction_list(row, col, level)}
    near = {tuple(b) for b in fs.near_neighbors(row, col, level)}
    for r in range(m):
        for c in range(m):
            if (r, c) == (row, col):
                face, name = viz.TEXT, "target box"
            elif (r, c) in near:
                face, name = viz.COLORS["direct"], "near field: direct sum"
            elif (r, c) in far:
                face, name = viz.COLORS["fmm"], f"interaction list: {len(far)} M2L"
            else:
                face, name = viz.COLORS["shade"], "handled by the parent (L2L)"
            ax1.add_patch(matplotlib.patches.Rectangle(
                (c, r), 1, 1, facecolor=face, edgecolor=viz.SURFACE, lw=1.5,
                label=name))  # fmt: skip
    for k in range(0, m + 1, 2):
        ax1.axhline(k, color=viz.TEXT_SECONDARY, lw=1.2)
        ax1.axvline(k, color=viz.TEXT_SECONDARY, lw=1.2)
    handles, labels = ax1.get_legend_handles_labels()
    keep = dict(zip(labels, handles, strict=True))
    ax1.legend(keep.values(), keep.keys(), fontsize=8, loc="upper center",
               bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)  # fmt: skip
    ax1.set(xlim=(0, m), ylim=(m, 0), aspect="equal", xticks=[], yticks=[])
    ax1.grid(False)
    ax1.set_title("FMM, level 3: children of the parent's neighbours")
    n, eta = 4096, 2.0
    X = np.random.default_rng(3).random((n, 2))
    H = fs.h_matrix(fs.log_kernel, X, leaf=32, eta=eta, tol=1e-6)
    blocks = H.blocks()
    kmax = max(H.max_rank, 1)
    patches, faces = [], []
    for r0, r1, c0, c1, rank, dense in blocks:
        patches.append(matplotlib.patches.Rectangle((c0, r0), c1 - c0, r1 - r0))
        if dense:
            faces.append(matplotlib.colors.to_rgba(viz.COLORS["dense_block"], 0.85))
        else:
            alpha = 0.15 + 0.8 * rank / kmax
            faces.append(matplotlib.colors.to_rgba(viz.COLORS["lowrank_block"], alpha))
            if c1 - c0 >= n // 4:
                ax2.text((c0 + c1) / 2, (r0 + r1) / 2, str(rank), ha="center",
                         va="center", fontsize=8, color=viz.TEXT)  # fmt: skip
    ax2.add_collection(matplotlib.collections.PatchCollection(
        patches, facecolors=faces, edgecolors=viz.SURFACE, linewidths=0.3))  # fmt: skip
    ax2.set(xlim=(0, n), ylim=(n, 0), aspect="equal", xticks=[], yticks=[])
    ax2.grid(False)
    ax2.set_title(f"H-matrix of log|x − y|, N = {n}, η = {eta:g}")
    ax2.set_xlabel(f"dense blocks (orange), low-rank blocks (blue, darker = higher "
                   f"rank, ≤ {H.max_rank}): {100 * H.storage / n**2:.0f} % of n² "
                   f"numbers", fontsize=8)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    figures = {
        "capstone_heat.png": capstone_heat,
        "ch11_partitioning.png": ch11_partitioning,
        "ch12_particles.png": ch12_particles,
        "ch13_modelling.png": ch13_modelling,
        "ch14_time_integration.png": ch14_time_integration,
        "ch15_finite_volumes.png": ch15_finite_volumes,
        "ch16_finite_elements.png": ch16_finite_elements,
        "ch17_flow.png": ch17_flow,
        "ch18_sparse_hpc.png": ch18_sparse_hpc,
        "ch19_parallel.png": ch19_parallel,
        "ch20_shared_memory.png": ch20_shared_memory,
        "ch30_dg_spectral.png": ch30_dg_spectral,
        "ch31_fast_summation.png": ch31_fast_summation,
    }
    wanted = sys.argv[1:]
    with tempfile.TemporaryDirectory() as tmp:
        gallery_style(Path(tmp))
        for name, draw in figures.items():
            if wanted and not any(name.startswith(w) for w in wanted):
                continue
            draw(ASSETS / name)
            print(f"wrote {ASSETS / name}")


if __name__ == "__main__":
    main()
