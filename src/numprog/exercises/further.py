"""Practice exercises for high-order methods and fast summation (chapters 30
and 31).

Every generator takes a seed and returns an Exercise; GENERATORS maps each
chapter to its exercises in display order (see numprog.exercises).
The answers are computed in exact Fraction arithmetic from closed forms;
the tests recompute them with the library functions they practise.
"""

import math
from collections.abc import Callable
from fractions import Fraction

import numpy as np

from numprog.exercises.core import (
    Exercise,
    Field,
    _coef,
    _ftex,
    _pick,
    _show,
    _tex_mat,
    _tup,
)

# --------------------------------------------------------------------------
# Chapter 30: Discontinuous Galerkin and spectral collocation
# --------------------------------------------------------------------------


def dg_mass_exercise(seed: int) -> Exercise:
    """The diagonal DG mass matrix of a Legendre basis."""
    rng = np.random.default_rng(seed)
    p = int(rng.integers(1, 4))
    K = int(rng.choice([4, 5, 8, 10, 16, 20]))
    h = Fraction(1, K)
    ref = tuple(Fraction(2, 2 * j + 1) for j in range(p + 1))
    phys = tuple(h / 2 * m for m in ref)
    inv = (2 * p + 1) / h
    return Exercise(
        kind="dg_mass_exercise",
        title="The DG mass matrix",
        question="A DG method of degree $p = "
        f"{p}$ uses the Legendre polynomials $P_0, \\dots, P_{p}$ on the "
        "reference element $[-1, 1]$. Give the diagonal of the reference mass "
        "matrix $$M_{ij} = \\int_{-1}^1\\, P_i P_j\\,d\\xi,$$ the diagonal of the "
        f"mass matrix on an element of width $h = {_show(h)}$, and the factor "
        "$1/(\\text{mass})$ that multiplies the equation of the highest "
        "coefficient.",
        fields=(
            Field(
                "ref",
                "diagonal of M (reference)",
                ref,
                "vector",
                mistakes=(
                    (
                        tuple(Fraction(1, 2 * j + 1) for j in range(p + 1)),
                        "∫₋₁¹ P₀² dξ = 2: the interval has length 2.",
                    ),
                ),
            ),
            Field(
                "phys",
                "diagonal on the element",
                phys,
                "vector",
                mistakes=((ref, "Scale by the Jacobian dx/dξ = h/2."),),
            ),
            Field(
                "inv",
                f"factor of coefficient {p}",
                inv,
                mistakes=(
                    (
                        Fraction(2 * p + 1, 2),
                        "Include the Jacobian: 1/((h/2)·2/(2p + 1)).",
                    ),
                ),
            ),
        ),
        steps=(
            "The Legendre polynomials are orthogonal on $[-1, 1]$ with "
            "$$\\int_{-1}^{1}\\, P_j^2\\,d\\xi = \\frac{2}{2j + 1},$$ so "
            f"$M = \\operatorname{{diag}}{_tup(ref)}$.",
            "$x = x_c + (h/2)\\,\\xi$ gives $dx = (h/2)\\,d\\xi$: the element mass is "
            f"$$\\frac{{h}}{{2}}\\, M = \\operatorname{{diag}}{_tup(phys)}.$$",
            f"Inverting is free: the equation of coefficient {p} is multiplied "
            f"by $$\\frac{{2p + 1}}{{h}} = {_show(inv)},$$ the $(2i + 1)/h$ of the DG "
            "right-hand side.",
        ),
        seed=seed,
        data={"p": p, "h": h},
    )


def dg_time_step_exercise(seed: int) -> Exercise:
    """The rule-of-thumb DG time step dt = h / (|a| (2p + 1))."""
    rng = np.random.default_rng(seed)
    p = int(rng.integers(0, 4))
    K = int(rng.choice([10, 20, 25, 40, 50]))
    a = _pick(
        rng, [Fraction(1), Fraction(2), Fraction(1, 2), Fraction(-1), Fraction(5, 4)]
    )
    T = _pick(rng, [Fraction(1, 2), Fraction(1), Fraction(2)])
    h = Fraction(1, K)
    cfl = Fraction(1, 2 * p + 1)
    dt = cfl * h / abs(a)
    n = math.ceil(T / dt)
    speed = "" if abs(a) == 1 else f"{_ftex(abs(a))}\\,"
    return Exercise(
        kind="dg_time_step_exercise",
        title="The DG time step",
        question=f"DG of degree $p = {p}$ with an explicit Runge-Kutta method "
        f"solves $u_t {'-' if a < 0 else '+'} {speed}u_x = 0$ on "
        f"$K = {K}$ elements of $[0, 1]$. "
        "Using the rule-of-thumb Courant number $1/(2p + 1)$, give the Courant "
        "number, the time step $\\Delta t$ and the number of steps to reach "
        f"$T = {_show(T)}$.",
        fields=(
            Field(
                "cfl",
                "Courant number",
                cfl,
                mistakes=(
                    (Fraction(1, (p + 1) ** 2), "The rule of thumb is 1/(2p + 1)."),
                    (Fraction(1), "That is the finite-volume (p = 0) limit."),
                ),
            ),
            Field(
                "dt",
                "Δt",
                dt,
                mistakes=(
                    (h / abs(a), "Multiply h/|a| by the Courant number."),
                    (cfl * h, f"Divide by the speed |a| = {_show(abs(a))}."),
                ),
            ),
            Field("n", "steps to T", Fraction(n)),
        ),
        steps=(
            "The largest eigenvalue of the DG operator grows faster than "
            "linearly in the degree (roughly like $(p + 1)^{1.7}/h$ with the upwind "
            "flux), so higher degrees need smaller steps; $1/(2p + 1)$ is the usual "
            f"rule of thumb: {_show(cfl)} for $p = {p}$. It is a rule of thumb, "
            "not the exact limit: the true SSP-RK3 limit (`dg_cfl_limit`) is "
            "close to it for $p \\le 3$ but falls roughly like $(p + 1)^{-1.7}$ "
            "beyond.",
            f"$$\\Delta t = \\frac{{1}}{{2p + 1}} \\cdot \\frac{{h}}{{|a|}} = "
            f"{_ftex(cfl)} \\cdot \\frac{{{_show(h)}}}{{{_show(abs(a))}}} "
            f"= {_ftex(dt)}.$$",
            f"Steps: $\\lceil T/\\Delta t \\rceil = \\lceil {_show(T / dt)} \\rceil = "
            f"{n}$. Each step updates "
            f"$p + 1 = {p + 1}$ unknowns per element, so for a fixed mesh the number "
            "of updates grows like $p^2$. The operations grow like $p^3$, because a "
            "step costs $O(p^2)$ per element.",
        ),
        seed=seed,
        data={"p": p, "K": K, "a": a, "T": T},
    )


_COS = {2: (Fraction(1), Fraction(0), Fraction(-1)),
        3: (Fraction(1), Fraction(1, 2), Fraction(-1, 2), Fraction(-1))}  # fmt: skip


def _cheb_D(n: int) -> list[list[Fraction]]:
    """cheb_diff_matrix(n) in exact arithmetic (n = 2, 3)."""
    x = _COS[n]
    c = [(2 if j in (0, n) else 1) * (-1) ** j for j in range(n + 1)]
    D = [[Fraction(0)] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(n + 1):
            if i != j:
                D[i][j] = Fraction(c[i], c[j]) / (x[i] - x[j])
        D[i][i] = -sum(D[i])
    return D


def cheb_points_exercise(seed: int) -> Exercise:
    """Chebyshev extreme points on an interval and the corner entry of D."""
    rng = np.random.default_rng(seed)
    n = int(rng.choice([2, 3]))
    a = int(rng.integers(-3, 3))
    b = a + int(rng.choice([2, 4, 6]))
    mid, half = Fraction(a + b, 2), Fraction(b - a, 2)
    pts = tuple(mid + half * xi for xi in _COS[n])
    d00 = Fraction(2 * n * n + 1, 6) / half
    equi = tuple(Fraction(b) - Fraction(b - a, n) * j for j in range(n + 1))
    return Exercise(
        kind="cheb_points_exercise",
        title="Chebyshev points on an interval",
        question=f"Spectral collocation of degree $n = {n}$ on $[{a}, {b}]$ uses "
        "the Chebyshev extreme points $\\cos(j\\pi/n)$, $j = 0, \\dots, n$, "
        "mapped from $[-1, 1]$. List them in descending order, and give the "
        "corner entry $D_{00}$ of the differentiation matrix on this interval "
        "(on $[-1, 1]$ it is $(2n^2 + 1)/6$).",
        fields=(
            Field(
                "pts",
                "points (descending)",
                pts,
                "vector",
                mistakes=(
                    (tuple(reversed(pts)), "x_j = cos(jπ/n) starts at the right end."),
                    (equi, "Those are equispaced points; use cos(jπ/n)."),
                ),
            ),
            Field(
                "d00",
                "D₀₀ on the interval",
                d00,
                mistakes=(
                    (
                        Fraction(2 * n * n + 1, 6),
                        "d/dx = (2/(b − a)) d/dξ: rescale the entry.",
                    ),
                ),
            ),
        ),
        steps=(
            f"On $[-1, 1]$: $\\cos(j\\pi/{n}) = {_tup(_COS[n])}$, exact rationals for "
            "$n = 2$ and $3$ ($n = 4$ would need $\\sqrt{2}/2$).",
            "$$x = \\frac{a + b}{2} + \\frac{b - a}{2}\\,\\xi = "
            f"{_show(mid)} + {_coef(half)}\\xi$$ gives ${_tup(pts)}$. "
            + (
                "For $n = 2$ they are still equispaced; from $n = 3$ on they cluster "
                "near the ends, which keeps the interpolation stable."
                if n == 2
                else "The points cluster near the ends, which keeps the "
                "interpolation stable."
            ),
            "$$D_{00} = \\frac{2n^2 + 1}{6} = "
            f"{_ftex(Fraction(2 * n * n + 1, 6))}$$ on $[-1, 1]$; the chain rule "
            f"divides by $(b - a)/2$: ${_show(d00)}$.",
        ),
        seed=seed,
        data={"n": n, "a": a, "b": b},
    )


def cheb_derivative_exercise(seed: int) -> Exercise:
    """Differentiate samples with the Chebyshev differentiation matrix."""
    rng = np.random.default_rng(seed)
    n = int(rng.choice([2, 3]))
    while True:
        coef = [int(v) for v in rng.integers(-3, 4, size=n + 1)]
        if coef[-1] != 0:
            break
    x = _COS[n]
    v = [sum(Fraction(cf) * xi**k for k, cf in enumerate(coef)) for xi in x]
    D = _cheb_D(n)
    dv = tuple(sum(D[i][j] * v[j] for j in range(n + 1)) for i in range(n + 1))
    d2 = sum(D[0][j] * dv[j] for j in range(n + 1))
    fd = []
    for i in range(n + 1):
        lo, hi = max(i - 1, 0), min(i + 1, n)
        fd.append((v[hi] - v[lo]) / (x[hi] - x[lo]))
    return Exercise(
        kind="cheb_derivative_exercise",
        title="Differentiation by collocation",
        question=f"On the Chebyshev points $x = {_tup(x)}$ ($n = {n}$) a "
        f"function has the values $v = {_tup(v)}$. Compute $Dv$, the "
        "derivative of the interpolating polynomial at the points, with the "
        "Chebyshev differentiation matrix $$D_{ij} = \\frac{c_i}{c_j} \\cdot "
        "\\frac{(-1)^{i+j}}{x_i - x_j}$$ off the diagonal ($c_0 = c_n = 2$, "
        "otherwise $1$; "
        "diagonal: minus the row sum). Also give the second derivative at "
        "$x_0 = 1$, $(D^2v)_0$.",
        fields=(
            Field(
                "dv",
                "Dv",
                dv,
                "vector",
                mistakes=(
                    (
                        tuple(fd),
                        "Those are difference quotients; D differentiates the "
                        "interpolating polynomial exactly.",
                    ),
                ),
            ),
            Field("d2", "(D²v)₀", d2),
        ),
        steps=(
            f"$$D = {_tex_mat(D)}.$$ Each row sums to 0, so constants have "
            "derivative 0.",
            f"$Dv = {_tup(dv)}$.",
            f"The data come from a polynomial of degree $\\le {n}$, so $Dv$ is its "
            f"exact derivative and $(D^2v)_0 = (D(Dv))_0 = {_show(d2)}$ its exact "
            "second derivative at 1. For smooth functions the error falls "
            "faster than any power of $n$.",
        ),
        seed=seed,
        data={"n": n, "v": v},
    )


# --------------------------------------------------------------------------
# Chapter 31: Fast summation
# --------------------------------------------------------------------------


def _clip_count(lo: int, hi: int, n: int) -> int:
    """Number of integers in [lo, hi] that lie in 0..n-1."""
    return max(0, min(hi, n - 1) - max(lo, 0) + 1)


def fmm_lists_exercise(seed: int) -> Exercise:
    """Interaction-list and near-neighbour sizes of a quadtree box."""
    rng = np.random.default_rng(seed)
    level = int(rng.integers(2, 5))
    n = 2**level
    kind = int(rng.integers(0, 3))  # corner, edge, anywhere
    if kind == 0:
        row, col = int(rng.choice([0, n - 1])), int(rng.choice([0, n - 1]))
    elif kind == 1:
        row, col = int(rng.choice([0, n - 1])), int(rng.integers(0, n))
    else:
        row, col = (int(v) for v in rng.integers(0, n, size=2))
    if rng.integers(0, 2):
        row, col = col, row
    pr, pc = 2 * (row // 2), 2 * (col // 2)
    block = _clip_count(pr - 2, pr + 3, n) * _clip_count(pc - 2, pc + 3, n)
    near = _clip_count(row - 1, row + 1, n) * _clip_count(col - 1, col + 1, n)
    m2l = block - near
    return Exercise(
        kind="fmm_lists_exercise",
        title="Interaction lists of the FMM",
        question=f"Level {level} of a 2D FMM quadtree has ${n} \\times {n}$ "
        f"boxes. For the box in row {row}, column {col} (counting from 0), "
        "how many boxes are in its interaction list (children of its parent's "
        "neighbours and of its parent that do not touch it; they send M2L "
        "translations), and how many near-field boxes, itself included, does "
        "it sum directly (P2P)?",
        fields=(
            Field(
                "m2l",
                "interaction list",
                Fraction(m2l),
                mistakes=(
                    (
                        Fraction(27),
                        "27 is the maximum, for a box whose parent does not touch "
                        "the border. Clip the 6 × 6 block to the grid.",
                    ),
                ),
            ),
            Field(
                "near",
                "near field (with itself)",
                Fraction(near),
                mistakes=((Fraction(near - 1), "Count the box itself too."),),
            ),
        ),
        steps=(
            f"The parent covers rows {pr}..{pr + 1} and columns {pc}..{pc + 1}; "
            f"its neighbours' children fill rows {pr - 2}..{pr + 3} and columns "
            f"{pc - 2}..{pc + 3}, clipped to 0..{n - 1}: {block} boxes.",
            f"The near field is the 3 × 3 block around ({row}, {col}), clipped: "
            f"{near} boxes.",
            f"Interaction list = {block} − {near} = {m2l} (at most 6 · 6 − 9 = 27). "
            "Every box does a bounded amount of work, which makes the FMM $O(N)$.",
        ),
        seed=seed,
        data={"row": row, "col": col, "level": level},
    )


def fmm_counts_exercise(seed: int) -> Exercise:
    """Translations, coefficients and direct pairs of a full FMM tree."""
    rng = np.random.default_rng(seed)
    L = int(rng.choice([3, 4]))
    p = int(rng.integers(2, 13))
    n = 2**L
    m2m = sum(4**lev for lev in range(3, L + 1))
    coeffs = (p + 1) * sum(4**lev for lev in range(2, L + 1))
    pairs = 2 * (2 * n * (n - 1) + 2 * (n - 1) ** 2)
    return Exercise(
        kind="fmm_counts_exercise",
        title="Counting the work of the FMM",
        question=f"An FMM of order $p = {p}$ uses a full quadtree with leaf "
        f"level $L = {L}$ (${n} \\times {n}$ leaves, one particle in each). "
        "Expansions live on levels 2 to $L$ (levels 0 and 1 have no far field). "
        "How many M2M translations does the upward pass make, how many "
        "multipole coefficients are stored in total, and how many ordered "
        "particle pairs does the near field sum directly (each particle with "
        "the other particles of its 3 × 3 neighbourhood)?",
        fields=(
            Field(
                "m2m",
                "M2M translations",
                Fraction(m2m),
                mistakes=(
                    (
                        Fraction(m2m + 16),
                        "Level-2 boxes do not pass their expansion up.",
                    ),
                ),
            ),
            Field(
                "coeffs",
                "multipole coefficients",
                Fraction(coeffs),
                mistakes=(
                    (
                        Fraction(p * coeffs // (p + 1)),
                        "An expansion of order p has p + 1 coefficients (a₀ too).",
                    ),
                ),
            ),
            Field(
                "p2p",
                "direct pairs",
                Fraction(pairs),
                mistakes=(
                    (
                        Fraction(8 * n * n),
                        "Boxes on the boundary have fewer neighbours.",
                    ),
                ),
            ),
        ),
        steps=(
            "M2M shifts every box of levels $L, \\dots, 3$ to its parent: "
            + " + ".join(str(4**lev) for lev in range(3, L + 1))
            + f" = {m2m}. L2L makes the same number of shifts downwards.",
            f"Each box of levels 2..$L$ stores $p + 1 = {p + 1}$ coefficients: "
            f"{p + 1} · {sum(4**lev for lev in range(2, L + 1))} = {coeffs}.",
            "Direct pairs = ordered pairs of touching leaves: "
            f"$$2\\,(2n(n - 1) + 2(n - 1)^2) = {pairs} \\quad\\text{{for}}\\quad "
            f"n = {n},$$ with $2n(n - 1)$ horizontal and vertical and $2(n - 1)^2$ "
            "diagonal pairs. Each translation costs $O(p^2)$, so the total is "
            "$O(N p^2)$.",
        ),
        seed=seed,
        data={"L": L, "p": p},
    )


def aca_rank_exercise(seed: int) -> Exercise:
    """Rank and storage of an exactly low-rank block."""
    rng = np.random.default_rng(seed)
    while True:
        m, n = int(rng.choice([3, 4])), int(rng.choice([4, 5]))
        k = int(rng.integers(1, 3))
        U = rng.integers(-2, 3, size=(m, k))
        V = rng.integers(-2, 3, size=(n, k))
        A = U @ V.T
        if np.linalg.matrix_rank(A) == k and np.count_nonzero(A) >= m * n // 2:
            break
    rows = [[Fraction(int(a)) for a in row] for row in A]
    return Exercise(
        kind="aca_rank_exercise",
        title="Low rank and adaptive cross approximation",
        question=f"Adaptive cross approximation factors the block "
        f"$$A = {_tex_mat(rows)}$$ as $UV^T$ with $U$ of shape "
        f"$({m}, k)$ and $V$ of shape $({n}, k)$. Which rank $k$ does it find "
        "(the block is exactly low rank), how many numbers does $UV^T$ store, "
        "and how many does the dense block store?",
        fields=(
            Field(
                "k",
                "rank k",
                Fraction(k),
                mistakes=((Fraction(min(m, n)), "Look for dependent rows."),),
            ),
            Field(
                "low",
                "numbers in U Vᵀ",
                Fraction(k * (m + n)),
                mistakes=((Fraction(k * m * n), "U and V hold k(m + n) numbers."),),
            ),
            Field("dense", "numbers in A", Fraction(m * n)),
        ),
        steps=(
            "ACA takes a row, its largest entry as pivot, the matching column, "
            "subtracts the cross $(\\text{column})\\,(\\text{row}/\\text{pivot})^T$ "
            "and repeats; it stops when the residual vanishes.",
            f"Every row of $A$ is a combination of {k} row"
            f"{'s' if k > 1 else ''}, so the residual is zero after $k = {k}$ "
            "crosses.",
            f"Storage $k(m + n) = {k} \\cdot {m + n} = {k * (m + n)}$ against "
            f"$mn = {m * n}$"
            + (", so this small block saves nothing" if k * (m + n) >= m * n else "")
            + ". For large far-field blocks of a smooth kernel $k$ grows only like a "
            "power of $\\log(1/\\text{tol})$, which is what H-matrices exploit.",
        ),
        seed=seed,
        data={"A": A.tolist(), "k": k},
    )


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    30: {
        "the DG mass matrix": dg_mass_exercise,
        "the DG time step": dg_time_step_exercise,
        "Chebyshev points on an interval": cheb_points_exercise,
        "differentiation by collocation": cheb_derivative_exercise,
    },
    31: {
        "interaction lists of the FMM": fmm_lists_exercise,
        "counting the work of the FMM": fmm_counts_exercise,
        "low rank and cross approximation": aca_rank_exercise,
    },
}
