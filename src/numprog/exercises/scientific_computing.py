"""Practice exercises for Capstone I and algorithms of scientific computing
(chapters 9, 11 and 12).

Every generator takes a seed and returns an Exercise; GENERATORS maps each
chapter to its exercises in display order (see numprog.exercises).
"""

import math
from collections.abc import Callable
from fractions import Fraction

import numpy as np

from numprog.exercises.core import (
    Exercise,
    Field,
    _frac,
    _ftex,
    _show,
    _vec,
)
from numprog.part1.ch04_direct_solvers import linear_direct as la
from numprog.part1.ch06_iterative_methods import iterative as it
from numprog.part1.ch07_eigenvalues import eigen
from numprog.part1.ch08_hardware import sfc
from numprog.part2.ch09_heat_equation import heat
from numprog.part3.ch11_space_filling_curves import partition as pt
from numprog.part3.ch12_particles import particles as pt12
from numprog.part3.ch12_particles import pic as pt12_pic

# --------------------------------------------------------------------------
# Chapter 9: Capstone: the heat equation
# --------------------------------------------------------------------------


def heat_stability_limit(seed: int) -> Exercise:
    """Gershgorin bound for the 2D heat equation and the explicit Euler limit."""
    rng = np.random.default_rng(seed)
    N = int(rng.choice([3, 4, 5, 7, 9]))
    k = int(rng.choice([1, 2, 3, 5]))
    h = Fraction(1, N + 1)
    centers, radii = eigen.gershgorin_discs(it.poisson_2d(N).to_dense())
    bound = float(np.max(centers.real + radii))  # 8 / h^2
    dt_max = 2.0 / bound  # h^2 / 4
    dt = k * float(h * h) / 8
    explicit = 1.0 - dt * bound
    implicit = 1.0 / (1.0 + dt * bound)
    exact = float(heat.explicit_stability_limit(N))
    return Exercise(
        kind="heat_stability_limit",
        title="Stability limit of the heat equation",
        question=f"The heat equation $u_t = \\Delta u$ on the unit square is "
        f"discretised with the 5-point stencil on $N = {N}$ interior points per "
        f"direction ($h = {_show(h)}$), giving $u' = -Au$. (a) Give the "
        "Gershgorin upper bound for the largest eigenvalue of $A$. (b) Which "
        "time step $\\delta t$ does that bound guarantee to be stable for "
        "explicit Euler? (c) For $\\delta t = "
        f"{_show(_frac(dt))}$, compute the factor by which explicit Euler and "
        "by which implicit Euler multiply, in one step, a component whose "
        "eigenvalue $\\lambda$ equals the bound from (a).",
        fields=(
            Field("bound", "Gershgorin bound for λ_max", _frac(bound)),
            Field("dt", "stable δt ≤", _frac(dt_max)),
            Field("explicit", "explicit Euler factor 1 − δt λ", _frac(explicit)),
            Field("implicit", "implicit Euler factor 1 / (1 + δt λ)", _frac(implicit)),
        ),
        steps=(
            f"Every row of $A$ has the diagonal $4/h^2 = "
            f"{_show(_frac(4 / float(h * h)))}$ "
            "and at most four off-diagonal entries $-1/h^2$, so every Gershgorin disc "
            "lies in $[0, 8/h^2]$: $$\\lambda_{\\max} \\le \\frac{8}{h^2} = "
            f"{_show(_frac(bound))}.$$",
            "Explicit Euler multiplies the component of $\\lambda$ by "
            "$1 - \\delta t\\,\\lambda$, which stays "
            "in $[-1, 1]$ for $0 \\le \\delta t\\,\\lambda \\le 2$. With "
            "$\\lambda \\le 8/h^2$: "
            "$$\\delta t \\le \\frac{2}{8/h^2} = \\frac{h^2}{4} = "
            f"{_ftex(_frac(dt_max))}.$$ The exact limit is a little larger, "
            f"{exact:.5f}, because $$\\lambda_{{\\max}} = \\frac{{8}}{{h^2}} "
            "\\cos^2\\frac{\\pi h}{2} < \\frac{8}{h^2}.$$",
            f"With $\\lambda = 8/h^2$: $\\delta t\\,\\lambda = "
            f"{_show(_frac(dt * bound))}$, explicit factor "
            f"$1 - \\delta t\\,\\lambda = {_show(_frac(explicit))}$"
            + (
                " — larger than 1 in magnitude, so such a component grows: "
                "unstable (the true $\\lambda_{\\max}$ gives a factor below $-1$ as "
                "well)."
                if abs(explicit) > 1
                else ", magnitude at most 1: stable."
            ),
            "The implicit factor is $$\\frac{1}{1 + \\delta t\\,\\lambda} = "
            f"{_ftex(_frac(implicit))},$$ always in "
            "$(0, 1)$, for every $\\delta t$. Stability costs a linear solve per "
            "step instead.",
        ),
        seed=seed,
        data={"N": N, "dt": dt},
    )


def implicit_heat_step(seed: int) -> Exercise:
    """One implicit Euler step of the 1D heat equation (a tridiagonal solve)."""
    rng = np.random.default_rng(seed)
    N = int(rng.choice([2, 3]))
    r = Fraction(int(rng.choice([1, 2, 4])), 2)  # dt / h^2 in {1/2, 1, 2}
    u0 = rng.integers(-3, 5, size=N).astype(float)
    if not u0.any():
        u0[0] = 2.0
    h = Fraction(1, N + 1)
    dt = r * h * h
    diag = np.full(N, float(1 + 2 * r))
    off = np.full(N - 1, float(-r))
    u1 = la.thomas(off, diag, off, u0)
    return Exercise(
        kind="implicit_heat_step",
        title="One implicit Euler step of the heat equation",
        question=f"Solve $u_t = u_{{xx}}$ on $(0, 1)$ with $u = 0$ at both ends, "
        f"$N = {N}$ interior points ($h = {_show(h)}$) and the 3-point stencil. "
        f"Do one implicit Euler step with $\\delta t = {_show(dt)}$ from "
        f"$u^{{(0)}} = {_vec(u0)}$: set up $$(I + \\delta t\\, A)\\, u^{{(1)}} = "
        "u^{(0)}$$ and solve it.",
        fields=(
            Field("diag", "diagonal entry of I + δt A", _frac(diag[0])),
            Field("off", "off-diagonal entry of I + δt A", _frac(off[0])),
            *(Field(f"u{i}", f"u{'₁₂₃'[i]}⁽¹⁾", _frac(u1[i])) for i in range(N)),
        ),
        steps=(
            "The 3-point stencil gives $$A = \\frac{1}{h^2} "
            "\\operatorname{tridiag}(-1, 2, -1),$$ so "
            "$$I + \\delta t\\, A = \\operatorname{tridiag}(-r, 1 + 2r, -r) "
            "\\quad\\text{with}\\quad r = \\frac{\\delta t}{h^2} = "
            f"{_ftex(r)}.$$ The diagonal entry is ${_show(_frac(diag[0]))}$, the "
            f"off-diagonal one ${_show(_frac(off[0]))}$.",
            "The matrix is strictly diagonally dominant ($1 + 2r > 2r$), so "
            "elimination without pivoting is safe: the Thomas algorithm "
            "(chapter 4) with one sweep down and one back substitution.",
            f"$u^{{(1)}} = {_vec(u1)}$. The largest $|u_i|$ did not grow (discrete "
            "maximum principle): the heat spreads out and leaves through the "
            "cold boundary, for every $\\delta t$.",
        ),
        seed=seed,
        data={"N": N, "r": r},
    )


def heat_work_exercise(seed: int) -> Exercise:
    """Steps and work of explicit and implicit Euler up to a time T."""
    rng = np.random.default_rng(seed)
    N = int(rng.choice([7, 9, 15, 19, 31]))
    h = Fraction(1, N + 1)
    T = Fraction(1, int(rng.choice([4, 8, 16])))
    m = int(rng.choice([10, 20, 50]))  # implicit steps
    c = int(rng.choice([10, 20, 30]))  # matvecs per implicit solve (multigrid)
    dt_explicit = h * h / 4  # the Gershgorin step of heat_stability_limit
    assert float(dt_explicit) <= heat.explicit_stability_limit(N)
    steps = T / dt_explicit
    work_implicit = Fraction(m * c)
    ratio = steps / work_implicit
    exact_steps = math.ceil(float(T) / heat.explicit_stability_limit(N) - 1e-9)
    return Exercise(
        kind="heat_work_exercise",
        title="Explicit or implicit: counting the work",
        question=f"The heat equation on the unit square with $N = {N}$ interior "
        f"points per direction ($h = {_show(h)}$) is integrated up to "
        f"$T = {_show(T)}$. Explicit Euler runs at the safe step "
        "$\\delta t = h^2/4$; one explicit step costs one matrix-vector "
        f"product. Implicit Euler takes {m} steps, and each solve costs about "
        f"{c} matrix-vector products (multigrid-preconditioned CG). How many "
        "explicit steps are needed, how many matrix-vector products does the "
        "implicit run cost, and what is the ratio explicit work / implicit work?",
        fields=(
            Field(
                "steps",
                "explicit steps",
                steps,
                mistakes=(
                    (T / (h * h), "The safe step is h²/4, not h²."),
                    (T / (h * h / 2), "In 2D the limit is h²/4 (1D: h²/2)."),
                ),
            ),
            Field("implicit", "matvecs of the implicit run", work_implicit),
            Field(
                "ratio",
                "explicit work / implicit work",
                ratio,
                mistakes=(
                    (steps / m, f"Each implicit step costs {c} matvecs, not one."),
                ),
            ),
        ),
        steps=(
            f"$$\\delta t = \\frac{{h^2}}{{4}} = {_ftex(dt_explicit)}, "
            f"\\quad\\text{{so}}\\quad \\frac{{T}}{{\\delta t}} = {_ftex(T)} \\cdot "
            f"{_show(1 / dt_explicit)} = {_ftex(steps)}$$ explicit steps. (The exact "
            f"limit is slightly larger and needs {exact_steps}; the order is the "
            "same.)",
            f"Implicit: {m} steps · {c} matvecs = {m * c} matvecs.",
            f"The ratio is $$\\frac{{{_show(steps)}}}{{{m * c}}} = {_ftex(ratio)}.$$ "
            "Halving $h$ "
            "quadruples the explicit steps, while the implicit step count is set "
            "by accuracy and multigrid keeps the cost per solve flat: on fine "
            "grids implicit wins.",
        ),
        seed=seed,
        data={"N": N, "T": T, "m": m, "c": c},
    )


# --------------------------------------------------------------------------
# Chapter 11: Space-filling curves, trees and partitioning
# --------------------------------------------------------------------------


def hilbert_index_exercise(seed: int) -> Exercise:
    """Hilbert and Morton position of a cell of the 4 x 4 grid."""
    rng = np.random.default_rng(seed)
    row, col = (int(v) for v in rng.integers(0, 4, size=2))
    h = int(sfc.hilbert_index(row, col, 2))
    m = int(sfc.morton_index(row, col, 2))
    q = int(sfc.hilbert_index(row // 2, col // 2, 1))
    frames = ["transposed (rows and columns swapped)", "unchanged", "unchanged",
              "transposed and mirrored"]  # fmt: skip
    return Exercise(
        kind="hilbert_index_exercise",
        title="Positions on the Hilbert and Morton curves",
        question="On the 2 × 2 grid the Hilbert curve visits the cells (row, col) "
        "in the order (0, 0), (1, 0), (1, 1), (0, 1): a U. On the 4 × 4 grid it "
        "visits the four 2 × 2 quadrants in the same U order, each holding a "
        "copy of the U: the first one transposed, the middle two unchanged, "
        "the last one transposed and mirrored, so that the pieces join. The "
        "Morton curve takes column bits as the even and row bits as the odd "
        f"bits of the position. Positions start at 0. Where is cell "
        f"({row}, {col}) on each curve?",
        fields=(
            Field(
                "h",
                "Hilbert position",
                Fraction(h),
                mistakes=((Fraction(m), "That is the Morton position (Z order)."),),
            ),
            Field(
                "m",
                "Morton position",
                Fraction(m),
                mistakes=(
                    (
                        Fraction(
                            4 * (row % 2 + 2 * (row // 2)) + col % 2 + 2 * (col // 2)
                        ),
                        "Interleave the bits: … r₁ c₁ r₀ c₀, column bit lowest.",
                    ),
                ),
            ),  # fmt: skip
        ),
        steps=(
            f"Quadrant: row {row} ≥ 2? {'yes' if row >= 2 else 'no'}; column "
            f"{col} ≥ 2? {'yes' if col >= 2 else 'no'}. In U order that is "
            f"quadrant number {q}, so the position is 4·{q} + (position inside).",
            f"Inside the quadrant the local cell is ({row % 2}, {col % 2}); the "
            f"copy there is {frames[q]}, which puts it at local position "
            f"{h - 4 * q}. Hilbert position: {h}.",
            f"Morton: row {row} = {row:02b}₂, column {col} = {col:02b}₂, interleaved "
            f"r₁c₁r₀c₀ = {m:04b}₂ = {m}.",
        ),
        seed=seed,
    )


def morton_decode_exercise(seed: int) -> Exercise:
    """Morton (Z-order) encoding and decoding on the 8 x 8 grid."""
    rng = np.random.default_rng(seed)
    row, col = (int(v) for v in rng.integers(0, 8, size=2))
    d = int(rng.integers(0, 64))
    m = int(sfc.morton_index(row, col, 3))
    r2, c2 = (int(v) for v in sfc.morton_coords(d, 3))
    return Exercise(
        kind="morton_decode_exercise",
        title="Bit interleaving",
        question="The Morton (Z-order) position of cell (row, col) on the 8 × 8 "
        "grid interleaves the bits r₂c₂r₁c₁r₀c₀ (column bits in the even "
        f"positions). Encode the cell ({row}, {col}), and decode the position "
        f"{d} into its row and column.",
        fields=(
            Field(
                "m",
                f"position of ({row}, {col})",
                Fraction(m),
                mistakes=(
                    (
                        Fraction(int(sfc.morton_index(col, row, 3))),
                        "Row and column swapped: the column bit is the lowest.",
                    ),
                ),
            ),  # fmt: skip
            Field("r", f"row of position {d}", Fraction(r2)),
            Field("c", f"column of position {d}", Fraction(c2)),
        ),
        steps=(
            f"({row}, {col}) = ({row:03b}₂, {col:03b}₂); interleaved "
            f"r₂c₂r₁c₁r₀c₀ = {m:06b}₂ = {m}.",
            f"{d} = {d:06b}₂: the odd bits (from the left: 1st, 3rd, 5th) give the "
            f"row {r2:03b}₂ = {r2}, the even bits the column {c2:03b}₂ = {c2}.",
            "No loops over the grid: encoding is a few bit operations, which is "
            "why Morton keys index octrees and spatial databases.",
        ),
        seed=seed,
    )


def sfc_partition_exercise(seed: int) -> Exercise:
    """Cut a weighted curve into equal pieces."""
    rng = np.random.default_rng(seed)
    w = [int(v) for v in rng.integers(1, 6, size=8)]
    p = int(rng.choice([2, 4]))
    parts = pt.sfc_partition(np.array(w, dtype=float), p)
    load = np.bincount(parts, weights=w, minlength=p)
    imbalance = _frac(load.max() / load.mean())
    first_cut = int(np.argmax(parts > 0))
    return Exercise(
        kind="sfc_partition_exercise",
        title="Partitioning along a curve",
        question=f"Eight cells in curve order carry the work {', '.join(map(str, w))}. "
        f"Cut the curve into $p = {p}$ consecutive pieces: a cell goes to the part "
        "in which the midpoint of its work interval falls, i.e. to part "
        "$$\\left\\lfloor \\frac{p\\,(W_k - w_k/2)}{W} \\right\\rfloor$$ with the "
        "prefix sum $W_k$ and the total $W$. Give the "
        "number of cells (counted from 1) the first part ends with, the largest "
        "load, and the load imbalance (largest load / mean load).",
        fields=(
            Field("cut", "last cell of part 0", Fraction(first_cut)),
            Field("max", "largest load", _frac(load.max())),
            Field(
                "imb",
                "imbalance",
                imbalance,
                # a part without any cell has no such quotient
                mistakes=(
                    (
                        _frac(load.max() / load.min()),
                        "Divide by the mean load, W / p, not by the smallest.",
                    ),
                )
                if load.min() > 0
                else (),
            ),  # fmt: skip
        ),
        steps=(
            f"Prefix sums: {', '.join(str(int(v)) for v in np.cumsum(w))}; total "
            f"$W = {sum(w)}$, so each part should get "
            f"$W/p = {_show(Fraction(sum(w), p))}$.",
            "Midpoints $W_k - w_k/2$: "
            + ", ".join(
                _show(Fraction(2 * int(c) - x, 2))
                for c, x in zip(np.cumsum(w), w, strict=True)
            )
            + f"; parts: {', '.join(str(int(v)) for v in parts)}.",
            f"Loads {', '.join(str(int(v)) for v in load)}: the largest is "
            f"{int(load.max())}, imbalance {_show(imbalance)}. The cut needs one "
            "prefix sum, $O(n)$: cheap enough to redo after every adaptive step.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Chapter 12: Particles: molecular dynamics and N-body
# --------------------------------------------------------------------------


def lj_force_pair_exercise(seed: int) -> Exercise:
    """Lennard-Jones potential and force of one pair."""
    rng = np.random.default_rng(seed)
    eps = Fraction(int(rng.choice([1, 2, 3])), int(rng.choice([1, 2])))
    q = Fraction(*[(1, 1), (1, 2), (1, 4), (2, 1)][int(rng.integers(4))])
    U = 4 * eps * (q * q - q)
    rF = 24 * eps * (2 * q * q - q)  # r F(r)
    r = float(q) ** (-1 / 6)
    assert (
        abs(float(rF) - r * float(eps) * float(pt12.lj_pair_force(r, rc=10.0))) < 1e-9
    )
    return Exercise(
        kind="lj_force_pair_exercise",
        title="One Lennard-Jones pair",
        question="Two atoms interact by $$U(r) = 4\\varepsilon \\left("
        "\\left(\\frac{\\sigma}{r}\\right)^{12} - "
        "\\left(\\frac{\\sigma}{r}\\right)^6\\right)$$ "
        f"with $\\varepsilon = {_show(eps)}$ (no cut-off). They are "
        f"at the distance where $(\\sigma/r)^6 = {_show(q)}$. Give the potential "
        "energy and $r F(r)$, the distance times the force magnitude "
        "$F = -dU/dr$ (positive = repulsive).",
        fields=(
            Field("U", "U(r)", U),
            Field(
                "rF",
                "r F(r)",
                rF,
                mistakes=(
                    (-rF, "F = -dU/dr: positive means the atoms push apart."),
                    (
                        12 * eps * (2 * q * q - q),
                        "d/dr of r^-12 is -12 r^-13: "
                        "the prefactor is 4 · 6 = 24, not 12.",
                    ),
                ),
            ),
        ),
        steps=(
            f"$(\\sigma/r)^{{12}} = ((\\sigma/r)^6)^2 = {_show(q * q)}$, so "
            f"$$U = 4 \\cdot {_ftex(eps)} \\cdot \\left({_ftex(q * q)} - "
            f"{_ftex(q)}\\right) = {_ftex(U)}.$$",
            "$$-\\frac{dU}{dr} = 4\\varepsilon "
            "\\left(\\frac{12\\,\\sigma^{12}}{r^{13}} "
            "- \\frac{6\\,\\sigma^6}{r^7}\\right),$$ so "
            "$$r F = 24\\,\\varepsilon \\left(2 "
            "\\left(\\frac{\\sigma}{r}\\right)^{12} - "
            f"\\left(\\frac{{\\sigma}}{{r}}\\right)^6\\right) = {_ftex(rF)}.$$ "
            + (
                "Zero: the bottom of the potential well at $r = 2^{1/6}\\,\\sigma$."
                if rF == 0
                else (
                    "Repulsive: the atoms are closer than the minimum."
                    if rF > 0
                    else "Attractive: the atoms are beyond the minimum."
                )
            ),
        ),
        seed=seed,
    )


def cells_to_check_exercise(seed: int) -> Exercise:
    """Linked cells: grid size, the cell of a particle, the cells it checks."""
    rng = np.random.default_rng(seed)
    rc = Fraction(int(rng.choice([2, 3, 5])), 2)
    m = int(rng.integers(4, 9))
    extra = Fraction(int(rng.integers(0, 2)), 4)
    box = m * rc + extra  # floor(box / rc) = m
    x = Fraction(int(rng.integers(0, int(4 * box))), 4)
    y = Fraction(int(rng.integers(0, int(4 * box))), 4)
    side = box / m
    col, row = int(x // side), int(y // side)
    cl = pt12.linked_cells(np.array([[float(x), float(y)], [0.0, 0.0]]), float(box),
                           float(rc))  # fmt: skip
    assert cl.m == m and int(cl.cell[0]) == row * m + col
    return Exercise(
        kind="cells_to_check_exercise",
        title="Which cells does a particle check?",
        question=f"A periodic box of side $L = {_show(box)}$ with cut-off radius "
        f"$r_c = {_show(rc)}$ is divided into linked cells of side at least $r_c$, "
        "as many as fit. How many cells per side are there, in which cell "
        "(row from $y$, column from $x$, counted from 0; a point on the edge "
        "between two cells belongs to the upper or right one) is a particle at "
        f"$({_show(x)}, {_show(y)})$, and how many cells must it search for "
        "interaction partners (its own included)?",
        fields=(
            Field("m", "cells per side", Fraction(m)),
            Field("row", "row of the particle's cell", Fraction(row)),
            Field("col", "column of the particle's cell", Fraction(col)),
            Field(
                "cells",
                "cells to search",
                Fraction(9),
                mistakes=(
                    (Fraction(8), "Its own cell counts too: 3 × 3 = 9."),
                    (
                        Fraction(5),
                        "With the half-shell trick each *pair* is found "
                        "once, but a particle's partners still lie in 9 cells.",
                    ),
                ),
            ),
        ),
        steps=(
            "$$m = \\left\\lfloor \\frac{L}{r_c} \\right\\rfloor = "
            f"\\left\\lfloor \\frac{{{_show(box)}}}{{{_show(rc)}}} "
            f"\\right\\rfloor = {m}.$$ "
            f"The cells have side $s = L/m = {_show(side)} \\ge r_c$.",
            f"column $= \\lfloor x/s \\rfloor = {col}$, "
            f"row $= \\lfloor y/s \\rfloor = {row}$.",
            "Any partner closer than $r_c$ lies in the same cell or one of the 8 "
            "neighbours (with periodic wrap-around): 9 cells, however large the "
            "box is. That makes the force evaluation $O(N)$.",
        ),
        seed=seed,
    )


def thermostat_exercise(seed: int) -> Exercise:
    """Kinetic temperature of a few particles and one Berendsen rescaling."""
    rng = np.random.default_rng(seed)
    while True:
        v = rng.integers(-2, 3, size=(4, 2))
        if np.sum(v * v) > 0:
            break
    s = int(np.sum(v * v))
    T = Fraction(s, v.size)  # k_B = m = 1, d N degrees of freedom
    T0 = Fraction(int(rng.choice([1, 2, 3])), int(rng.choice([1, 2])))
    r = Fraction(1, int(rng.choice([2, 4, 5, 10])))  # dt / tau
    lam2 = 1 + r * (T0 / T - 1)
    T_new = lam2 * T
    assert _frac(pt12.kinetic_temperature(v)) == T
    v_new = pt12.berendsen_thermostat(v, float(T0), float(r), 1.0)
    assert abs(pt12.kinetic_temperature(v_new) - float(T_new)) < 1e-9
    rows = ", ".join(f"({a}, {b})" for a, b in v)
    return Exercise(
        kind="thermostat_exercise",
        title="Temperature and the Berendsen thermostat",
        question=f"Four particles of unit mass move in 2D with velocities {rows} "
        "($k_B = 1$). (a) Give the kinetic temperature "
        "$$T = \\frac{1}{dN} \\sum_i |v_i|^2.$$ (b) A Berendsen thermostat with target "
        f"$T_0 = {_show(T0)}$ and $\\delta t / \\tau = {_show(r)}$ scales every "
        "velocity by $\\lambda$ with $$\\lambda^2 = 1 + \\frac{\\delta t}{\\tau} "
        "\\left(\\frac{T_0}{T} - 1\\right).$$ Give $\\lambda^2$ and the temperature "
        "after scaling.",
        fields=(
            Field(
                "T",
                "T",
                T,
                mistakes=(
                    (Fraction(s, 4), "Divide by the degrees of freedom d N = 8."),
                    (Fraction(s, 16), "No factor 1/2: KE = (d N / 2) T."),
                ),
            ),
            Field("lam2", "λ²", lam2),
            Field(
                "T_new",
                "T after scaling",
                T_new,
                mistakes=((T0, "One step only moves T a fraction δt/τ towards T₀."),),
            ),
        ),
        steps=(
            f"The sum is $$\\sum_i |v_i|^2 = {s};$$ with $dN = 2 \\cdot 4 = 8$ degrees "
            f"of freedom, $T = {s}/8{'' if T.denominator == 8 else f' = {_show(T)}'}$ "
            "(each degree of freedom carries $T/2$).",
            "$$\\lambda^2 = 1 + \\frac{\\delta t}{\\tau} "
            "\\left(\\frac{T_0}{T} - 1\\right) = "
            f"1 + {_ftex(r)} \\left(\\frac{{{_show(T0)}}}{{{_show(T)}}} - 1\\right) = "
            f"{_ftex(lam2)}.$$",
            "Scaling all velocities by $\\lambda$ scales $T$ by $\\lambda^2$: the new "
            "temperature is "
            "$$T + \\frac{\\delta t}{\\tau}\\,(T_0 - T) = "
            f"{_ftex(T_new)}.$$ The temperature relaxes towards $T_0$ with time "
            "constant $\\tau$.",
        ),
        seed=seed,
        data={"v": v.tolist(), "T0": T0, "r": r},
    )


def cic_weights_exercise(seed: int) -> Exercise:
    """Cloud-in-cell deposit of one particle onto a periodic 1D grid."""
    rng = np.random.default_rng(seed)
    ng = int(rng.choice([8, 16]))
    dx = Fraction(1, int(rng.choice([1, 2, 4]))) * int(rng.choice([1, 2]))
    L = ng * dx
    j = ng - 1 if rng.random() < 0.25 else int(rng.integers(0, ng - 1))
    w = Fraction(int(rng.integers(1, 8)), 8)
    q = int(rng.choice([1, 2, 3, 4, -1, -2]))
    x = (j + w) * dx
    jr = (j + 1) % ng
    rho = pt12_pic.deposit_cic([float(x)], float(q), ng, float(L))
    left, right = _frac(rho[j]), _frac(rho[jr])
    assert left == q * (1 - w) / dx and right == q * w / dx
    wrap = (
        f" The right neighbour of node {j} is node {jr}: the grid is periodic."
        if jr == 0
        else ""
    )
    return Exercise(
        kind="cic_weights_exercise",
        title="Cloud-in-cell weights",
        question=f"A periodic 1D grid on $[0, {_show(L)})$ has {ng} nodes "
        f"$x_k = k\\,\\delta x$, $\\delta x = {_show(dx)}$, $k = 0, \\dots, {ng - 1}$. "
        f"A particle with charge $q = {q}$ sits at $x = {_show(x)}$. With "
        "cloud-in-cell weighting, give the index $j$ of the node to its left, "
        "the weight $$w = \\frac{x - x_j}{\\delta x},$$ and the charge densities it "
        "adds to node $j$ and to the next node to the right.",
        fields=(
            Field("j", "left node j", Fraction(j)),
            Field(
                "w",
                "w",
                w,
                mistakes=((1 - w, "w is measured from the left node: (x − x_j)/δx."),),
            ),
            Field(
                "left",
                "ρ at node j",
                left,
                mistakes=(
                    (right, "The nearer node gets the larger share: q (1 − w)/δx."),
                    (q * (1 - w), "ρ is a density: divide the charge share by δx."),
                ),
            ),
            Field(
                "right",
                "ρ at the right neighbour",
                right,
                mistakes=((q * w, "ρ is a density: divide the charge share by δx."),),
            ),
        ),
        steps=(
            f"$$\\frac{{x}}{{\\delta x}} = \\frac{{{_show(x)}}}{{{_show(dx)}}} = "
            f"{_ftex(x / dx)},$$ so $j = \\lfloor x/\\delta x \\rfloor = {j}$ and "
            f"$w = {_show(x / dx)} - {j} = {_show(w)}$.{wrap}",
            f"Node $j$ gets the share $1 - w = {_show(1 - w)}$ of the charge: "
            f"$$\\rho_j = \\frac{{q\\,(1 - w)}}{{\\delta x}} = "
            f"\\frac{{{q} \\cdot {_show(1 - w)}}}{{{_show(dx)}}} = {_ftex(left)}.$$",
            f"Node {jr} gets $w = {_show(w)}$: $$\\rho = "
            f"\\frac{{{q} \\cdot {_show(w)}}}{{{_show(dx)}}} = {_ftex(right)}.$$",
            "Check: $(\\rho_j + \\rho_{j+1})\\,\\delta x = "
            f"{_show((left + right) * dx)} = q$, so "
            "charge is conserved exactly. Gathering the field back with the same "
            "weights, together with an antisymmetric field solve, keeps the scheme "
            "free of self-forces.",
        ),
        seed=seed,
        data={"ng": ng, "L": L, "x": x, "q": q},
    )


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    9: {
        "heat equation stability limit": heat_stability_limit,
        "implicit Euler step of the heat equation": implicit_heat_step,
        "explicit or implicit: counting the work": heat_work_exercise,
    },
    11: {
        "positions on the Hilbert and Morton curves": hilbert_index_exercise,
        "bit interleaving": morton_decode_exercise,
        "partitioning along a curve": sfc_partition_exercise,
    },
    12: {
        "one Lennard-Jones pair": lj_force_pair_exercise,
        "which cells does a particle check?": cells_to_check_exercise,
        "temperature and the Berendsen thermostat": thermostat_exercise,
        "cloud-in-cell weights": cic_weights_exercise,
    },
}
