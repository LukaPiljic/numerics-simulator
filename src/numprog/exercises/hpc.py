"""Practice exercises for High performance computing (chapters 18-20).

Every generator takes a seed and returns an Exercise; GENERATORS maps each
chapter to its exercises in display order (see numprog.exercises).
"""

from collections.abc import Callable
from fractions import Fraction

import numpy as np

from numprog.exercises.core import (
    Exercise,
    Field,
    _frac,
    _ftex,
    _show,
)
from numprog.part3.ch18_sparse_hpc_linalg import hpc_linalg as hl
from numprog.part3.ch19_parallel_algorithms import parallel as par
from numprog.part3.ch20_shared_memory import concurrency as cc20
from numprog.part3.ch20_shared_memory import gpu

# --------------------------------------------------------------------------
# Chapter 18: Sparse and HPC linear algebra
# --------------------------------------------------------------------------


def csr_exercise(seed: int) -> Exercise:
    """The three CSR arrays of a small sparse matrix."""
    from numprog.part1.ch06_iterative_methods.sparse import CSRMatrix

    rng = np.random.default_rng(seed)
    while True:
        M = rng.integers(1, 10, (4, 4)) * (rng.random((4, 4)) < 0.4)
        if (M != 0).sum() >= 5 and np.all((M != 0).sum(axis=1) >= 1):
            break
    A = CSRMatrix.from_dense(M)
    indptr = tuple(int(v) for v in A.indptr)
    indices = tuple(int(v) for v in A.indices)
    rows = " \\\\ ".join(" & ".join(str(int(v)) for v in r) for r in M)
    return Exercise(
        kind="csr_exercise",
        title="Compressed sparse row storage",
        question="Store the matrix "
        f"$$\\begin{{pmatrix}}{rows}\\end{{pmatrix}}$$ in CSR form (0-based). Give "
        "the number of non-zeros, the row pointer `indptr` and the column "
        "indices `indices` (comma or space separated; `data` are just the non-zero "
        "values row by row).",
        fields=(
            Field("nnz", "nnz", Fraction(A.nnz)),
            Field(
                "indptr",
                "indptr (n + 1 numbers)",
                indptr,
                "vector",
                mistakes=((indptr[1:], "indptr starts with 0 and has n + 1 entries."),),
            ),
            Field("indices", "indices (nnz numbers)", indices, "vector"),
        ),
        steps=(
            "Read the matrix row by row and keep only the non-zeros.",
            "`indptr[i]` is where row $i$ starts in `data` and `indices`: the "
            f"running count of non-zeros, 0, {', '.join(str(v) for v in indptr[1:])}. "
            "Row $i$ is `data[indptr[i]:indptr[i+1]]`.",
            f"`indices` lists their columns: {' '.join(map(str, indices))}. A "
            "matrix-vector product reads each of the three arrays once: 12 bytes "
            "per non-zero (8 for the value, 4 for a 32-bit column index) for "
            "2 flops, plus 4 bytes per entry of `indptr`.",
        ),
        seed=seed,
    )


def fill_in_exercise(seed: int) -> Exercise:
    """Fill-in of Cholesky elimination for two orderings of a star graph."""
    from numprog.part1.ch06_iterative_methods.sparse import COOMatrix, CSRMatrix

    rng = np.random.default_rng(seed)
    n = 5
    c = int(rng.integers(0, n))
    leaves = [v for v in range(n) if v != c]
    pairs = [(a, b) for k, a in enumerate(leaves) for b in leaves[k + 1 :]]
    n_extra = int(rng.integers(0, 3))
    extra = [pairs[int(k)] for k in rng.choice(len(pairs), n_extra, replace=False)]
    edges = [(min(c, v), max(c, v)) for v in leaves] + extra
    r = [i for i, j in edges] + [j for i, j in edges] + list(range(n))
    q = [j for i, j in edges] + [i for i, j in edges] + list(range(n))
    vals = [-1.0] * (2 * len(edges)) + [5.0] * n
    A = CSRMatrix.from_coo(COOMatrix(r, q, vals, (n, n)))
    first = [c] + leaves
    last = leaves + [c]
    f_first = hl.symbolic_cholesky(A, first).fill
    f_last = hl.symbolic_cholesky(A, last).fill
    return Exercise(
        kind="fill_in_exercise",
        title="Fill-in and ordering",
        question=f"A symmetric 5 × 5 matrix has the graph with nodes 0–4 and edges "
        f"{', '.join(f'{{{i},{j}}}' for i, j in edges)} (node {c} is connected to "
        "all others). Eliminating a node connects all its remaining neighbours "
        "with each other. How many new edges (fill-in entries of L) appear if node "
        f"{c} is eliminated first, and how many if it is eliminated last? The "
        "other nodes are eliminated in the order "
        f"{', '.join(map(str, leaves))} in both cases.",
        fields=(
            Field(
                "first",
                f"fill-in, node {c} first",
                Fraction(f_first),
                mistakes=(
                    (Fraction(6), "Leaf pairs that are already edges are no fill."),
                ),
            ),
            Field("last", f"fill-in, node {c} last", Fraction(f_last)),
        ),  # fmt: skip
        steps=(
            f"Node {c} first: its 4 neighbours become a clique, C(4, 2) = 6 pairs, "
            f"{n_extra} of which are already edges: {f_first} fill entries.",
            f"Node {c} last, the others in the order {', '.join(map(str, leaves))}: "
            f"eliminating a leaf connects its remaining neighbours; {c} is always "
            "one of them, so new edges only appear between two leaves that share "
            f"a leaf neighbour: {f_last} fill.",
            "That is the idea of nested dissection: number the separators (here the "
            "hub) last, so eliminating the pieces never connects them.",
        ),
        seed=seed,
    )


def reductions_exercise(seed: int) -> Exercise:
    """Global reductions of CG, pipelined CG and s-step CG, and their latency."""
    rng = np.random.default_rng(seed)
    s = int(rng.choice([2, 4, 5, 8]))
    K = s * int(rng.integers(5, 26))
    logp = int(rng.integers(4, 13))
    p = 2**logp
    alpha = Fraction(int(rng.choice([1, 2, 5])), 1)  # microseconds
    t_plain = float(
        par.collective_cost("allreduce_recursive_doubling", p, 1, float(alpha), 0.0)
    )
    total = Fraction(2 * K) * _frac(t_plain) / 1000  # milliseconds
    return Exercise(
        kind="reductions_exercise",
        title="Counting global reductions",
        question=f"CG needs {K} iterations on $p = {p}$ processes. A global reduction "
        "of one number (recursive doubling) costs $\\log_2 p$ latencies of "
        f"$\\alpha = {alpha}$ µs. How many reductions do plain CG, pipelined CG and "
        f"$s$-step CG with $s = {s}$ need, and how many milliseconds does plain CG "
        "spend in reductions?",
        fields=(
            Field(
                "cg",
                "plain CG",
                Fraction(2 * K),
                mistakes=(
                    (
                        Fraction(K),
                        "Plain CG has two dot products per step that cannot be fused.",
                    ),
                ),
            ),
            Field("pipe", "pipelined CG", Fraction(K)),
            Field(
                "sstep",
                f"s-step CG (s = {s})",
                Fraction(K // s),
                mistakes=((Fraction(K), "s-step CG needs one reduction per s steps."),),
            ),
            Field("time", "plain CG reduction time (ms)", total),
        ),  # fmt: skip
        steps=(
            "Plain CG: $p^T A p$ before $\\alpha$ and $r^T r$ after the update, two "
            f"reductions per iteration: {2 * K}.",
            f"Pipelined CG fuses them into one per iteration: {K}. $s$-step CG "
            f"computes all Gram matrices of $s$ steps at once: ${K}/{s} = {K // s}$.",
            f"One reduction: $\\log_2 {p} \\cdot \\alpha = {logp} \\cdot {alpha}$ µs = "
            f"{_show(_frac(t_plain))} µs; "
            f"plain CG: {2 * K} · {_show(_frac(t_plain))} µs = {_show(total)} ms. "
            "The cost of one reduction does not depend on the problem size, so "
            "with few unknowns per process the latency, not the flops, sets the "
            "speed.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Chapter 19: Parallel algorithms and performance models
# --------------------------------------------------------------------------


def amdahl_exercise(seed: int) -> Exercise:
    """Speedup, efficiency and the speedup limit from Amdahl's law."""
    rng = np.random.default_rng(seed)
    f = Fraction(1, int(rng.choice([4, 5, 10, 20])))
    p = int(rng.choice([2, 4, 5, 8, 10, 16]))
    S = float(par.amdahl_speedup(float(f), p))
    E = float(par.efficiency(S, p))
    return Exercise(
        kind="amdahl_exercise",
        title="Amdahl's law",
        question=f"A program spends a fraction $f = {_show(f)}$ of its one-core "
        f"run time in code that cannot be parallelised. Compute the speedup "
        f"$S$ and the efficiency $E = S/p$ on $p = {p}$ cores, and the largest "
        "speedup any number of cores can reach.",
        fields=(
            Field("S", f"speedup S({p})", _frac(S)),
            Field("E", "efficiency E", _frac(E)),
            Field("limit", "limit for p → ∞", _frac(1 / float(f))),
        ),
        steps=(
            "$$S(p) = \\frac{1}{f + (1 - f)/p} = "
            f"\\frac{{1}}{{{_show(f)} + ({_show(1 - f)})/{p}}} = {_ftex(_frac(S))}.$$",
            f"$E = S/p = {_show(_frac(E))}$: that share of the {p} cores' time is "
            "useful work.",
            "For $p \\to \\infty$ the parallel part vanishes: "
            f"$S \\to 1/f = {_show(1 / f)}$, however many cores.",
        ),
        seed=seed,
    )


def allreduce_cost_exercise(seed: int) -> Exercise:
    """alpha-beta cost of recursive-doubling and ring allreduce."""
    rng = np.random.default_rng(seed)
    p = int(rng.choice([2, 4, 8]))
    a = int(rng.choice([1, 2, 5]))  # latency in microseconds
    b = int(rng.choice([1, 2, 4]))  # nanoseconds per byte
    n = int(rng.choice([120, 240, 1000]))  # doubles, divisible by every p
    us = 1e-6
    rd = par.collective_cost("allreduce_recursive_doubling", p, n, a * us, b * 1e-9)
    ring = par.collective_cost("allreduce_ring", p, n, a * us, b * 1e-9)
    msg = 8 * n * b / 1000  # microseconds for the full vector
    L = int(np.log2(p))
    return Exercise(
        kind="allreduce_cost_exercise",
        title="Cost of an allreduce",
        question=f"$p = {p}$ processes each hold a vector of $n = {n}$ doubles "
        f"and need the sum (allreduce). A message of $m$ bytes takes "
        f"${{\\alpha + m\\beta}}$ with $\\alpha = {a}$ µs and $\\beta = {b}$ ns/byte; "
        "ignore the time for the additions. How long do recursive doubling and "
        "the ring algorithm take, in µs?",
        fields=(
            Field("rd", "recursive doubling [µs]", _frac(rd / us)),
            Field("ring", "ring [µs]", _frac(ring / us)),
        ),
        steps=(
            f"The full vector has $m = 8n = {8 * n}$ bytes; "
            f"$m\\beta = {_show(_frac(msg))}$ µs.",
            f"Recursive doubling: $\\log_2 p = {L}$ rounds, each exchanging the whole "
            f"vector: ${{{L} \\cdot ({a} + {_show(_frac(msg))})}} = "
            f"{_show(_frac(rd / us))}$ µs.",
            f"Ring: $2(p - 1) = {2 * (p - 1)}$ steps, each sending one chunk of "
            f"$m/p$ bytes: ${{{2 * (p - 1)} \\cdot ({a} + {_show(_frac(msg / p))})}} = "
            f"{_show(_frac(ring / us))}$ µs.",
            "For $p = 2$ both algorithms send $m$ bytes per process and the ring pays "
            "one latency more, so recursive doubling is always faster. From $p = 4$ "
            "on the ring sends fewer bytes and wins for long messages."
            if p == 2
            else "Recursive doubling pays fewer latencies, the ring sends fewer "
            "bytes per process: short messages favour the first, long ones the "
            "second.",
        ),
        seed=seed,
    )


def halo_exercise(seed: int) -> Exercise:
    """Halo bytes of strips and square blocks."""
    rng = np.random.default_rng(seed)
    N = int(rng.choice([64, 96, 128, 256, 512]))
    p = int(rng.choice([4, 16, 64]))
    q = int(round(np.sqrt(p)))
    strips, _ = par.halo_volume(N, p, 1)
    blocks, _ = par.halo_volume(N, q, q)
    return Exercise(
        kind="halo_exercise",
        title="Halo exchange: strips or blocks?",
        question=f"A Jacobi sweep on an $N \\times N$ grid of doubles, "
        f"$N = {N}$, runs on $p = {p}$ processes with one ghost layer. "
        "How many bytes does the busiest process send per sweep "
        f"(a) if the grid is cut into {p} horizontal strips, "
        f"(b) if it is cut into ${q} \\times {q}$ square blocks?",
        fields=(
            Field("strips", "strips: bytes sent", _frac(strips)),
            Field("blocks", "blocks: bytes sent", _frac(blocks)),
        ),
        steps=(
            "A strip in the middle has two neighbours and sends one row of "
            f"$N = {N}$ values to each: 2 · {N} · 8 = {strips} bytes, independent "
            "of $p$.",
            f"A block has side $N/\\sqrt{{p}} = {N // q}$ and up to "
            f"{4 if q > 2 else 2} neighbours: {4 if q > 2 else 2} · {N // q} · 8 = "
            f"{blocks} bytes.",
            "Communication scales with the surface, work with the volume: for "
            "the same area a square block has the smaller surface. Once a block "
            "has four neighbours ($\\sqrt{p} \\ge 3$), a strip sends "
            "$\\sqrt{p}/2$ times as much.",
        ),
        seed=seed,
    )


def dependence_exercise(seed: int) -> Exercise:
    """Distance vector, parallel loop and legal interchange of a double loop."""
    rng = np.random.default_rng(seed)
    choices = [(r1, r2) for r1 in (-1, 0, 1) for r2 in (-1, 0, 1) if (r1, r2) != (0, 0)]
    r1, r2 = choices[int(rng.integers(len(choices)))]
    deps = par.uniform_dependences([(0, 0)], [(r1, r2)])
    kind, d = deps[0]
    inner_parallel = par.parallel_levels([d], 2)[1]
    swap = par.interchange_legal([d], (1, 0))

    def idx(var: str, off: int) -> str:
        return var if off == 0 else f"{var}{off:+d}"

    return Exercise(
        kind="dependence_exercise",
        title="Data dependences of a loop nest",
        question="In the loop nest `for i: for j: a[i][j] = a["
        f"{idx('i', r1)}][{idx('j', r2)}] + 1`, give the (lexicographically "
        "positive) distance vector of the dependence, and answer with 1 (yes) "
        "or 0 (no): may the inner loop j run in parallel? May the two loops be "
        "interchanged?",
        fields=(
            Field("d1", "distance in i", Fraction(d[0])),
            Field("d2", "distance in j", Fraction(d[1])),
            Field("par", "inner loop parallel (1/0)", Fraction(int(inner_parallel))),
            Field("swap", "interchange legal (1/0)", Fraction(int(swap))),
        ),
        steps=(
            f"Iteration (i, j) reads the element that iteration "
            f"(i{r1:+d}, j{r2:+d}) writes. So the distance from the write to "
            f"the read is $w - r = ({-r1}, {-r2})$. "
            + (
                f"That vector is lexicographically positive: a flow dependence "
                f"(read after write) with distance {d}."
                if kind == "flow"
                else f"That vector is negative: the element is read *before* it is "
                f"overwritten, an anti dependence with distance {d}."
            ),
            f"The dependence is carried by the loop of its first non-zero entry, "
            f"{'i' if d[0] != 0 else 'j'}. "
            + (
                "The inner loop j carries nothing, so it may run in parallel."
                if inner_parallel
                else "So the inner loop j must stay sequential."
            ),
            f"Interchanging gives the vector ({d[1]}, {d[0]}), which is "
            + (
                "still lexicographically non-negative: legal."
                if swap
                else "lexicographically negative: illegal, a value would be "
                + (
                    "used before it is computed."
                    if kind == "flow"
                    else "overwritten before it is read."
                )
            ),
        ),
        seed=seed,
    )


def _cart_neighbour(
    coords: tuple[int, int],
    dims: tuple[int, int],
    periods: tuple[bool, bool],
    k: int,
    s: int,
) -> int:
    """Row-major rank s steps along dimension k from coords, -1 off the edge."""
    c = list(coords)
    c[k] += s
    if periods[k]:
        c[k] %= dims[k]
    elif not 0 <= c[k] < dims[k]:
        return -1
    return c[0] * dims[1] + c[1]


def cart_neighbours_exercise(seed: int) -> Exercise:
    """Coordinates and shift neighbours of one rank in a 2D process grid."""
    rng = np.random.default_rng(seed)
    dims = (int(rng.integers(2, 6)), int(rng.integers(2, 6)))
    periods = (bool(rng.random() < 0.5), bool(rng.random() < 0.5))
    r = int(rng.integers(0, dims[0] * dims[1]))
    i, j = divmod(r, dims[1])
    shift = [
        tuple(_cart_neighbour((i, j), dims, periods, k, s) for s in (-1, 1))
        for k in (0, 1)
    ]
    kind = {True: "periodic", False: "not periodic"}
    return Exercise(
        kind="cart_neighbours_exercise",
        title="A rank in a Cartesian process grid",
        question=f"{dims[0] * dims[1]} processes form a ${dims[0]} \\times "
        f"{dims[1]}$ Cartesian grid (dims = ({dims[0]}, {dims[1]})), numbered "
        "row-major as in MPI_Cart_create without reordering. Dimension 0 (the "
        f"row index i) is {kind[periods[0]]}, dimension 1 (the column index j) "
        f"is {kind[periods[1]]}. For rank {r}, give its coordinates (i, j) and, "
        "for a shift by +1 along each dimension, the pair (source, dest) that "
        "MPI_Cart_shift returns: source is the rank one step behind, dest the "
        "rank one step ahead. Write −1 where there is no neighbour "
        "(MPI_PROC_NULL).",
        fields=(
            Field(
                "coords",
                "(i, j)",
                (i, j),
                "vector",
                mistakes=(
                    (
                        (r % dims[0], r // dims[0]),
                        "Row-major: the last coordinate runs fastest, "
                        f"r = i · {dims[1]} + j.",
                    ),
                ),
            ),
            Field(
                "dim0",
                "dimension 0: (source, dest)",
                shift[0],
                "vector",
                mistakes=((shift[0][::-1], "source is behind (i − 1), dest ahead."),),
            ),
            Field(
                "dim1",
                "dimension 1: (source, dest)",
                shift[1],
                "vector",
                mistakes=((shift[1][::-1], "source is behind (j − 1), dest ahead."),),
            ),
        ),
        steps=(
            f"Row-major: $r = i \\cdot {dims[1]} + j$, so $i$ = {r} div {dims[1]} = "
            f"{i} and $j$ = {r} mod {dims[1]} = {j}.",
            f"Dimension 0 changes i by ∓1, i.e. the rank by ∓{dims[1]}: "
            f"(source, dest) = ({shift[0][0]}, {shift[0][1]})"
            + (
                f", wrapping around modulo {dims[0]}."
                if periods[0]
                else "; off the edge there is no neighbour (−1)."
            ),
            f"Dimension 1 changes j by ∓1, i.e. the rank by ∓1: "
            f"(source, dest) = ({shift[1][0]}, {shift[1][1]})"
            + (
                f", wrapping around modulo {dims[1]}."
                if periods[1]
                else "; off the edge there is no neighbour (−1)."
            ),
            "In a halo exchange every rank sends to dest and receives from "
            "source; sending to MPI_PROC_NULL is a no-op, so boundary ranks need "
            "no special case.",
        ),
        seed=seed,
        data={"dims": dims, "periods": periods, "rank": r},
    )


# --------------------------------------------------------------------------
# Chapter 20: Shared memory and GPUs: races, schedules, SIMT
# --------------------------------------------------------------------------


def interleaving_outcomes_exercise(seed: int) -> Exercise:
    """Schedules and possible results of two racy increments."""
    rng = np.random.default_rng(seed)
    a, b = (int(v) for v in rng.choice([1, 2, 3, 5, 10], size=2, replace=False))
    x0 = int(rng.integers(0, 4))
    prog = cc20.Program.of(
        [cc20.read("x", "r"), cc20.write("x", "r", a)],
        [cc20.read("x", "r"), cc20.write("x", "r", b)],
        x=x0,
    )
    runs = cc20.all_interleavings(prog)
    finals = sorted({m["x"] for _, m in runs})
    count = len(runs)
    return Exercise(
        kind="interleaving_outcomes_exercise",
        title="A data race by hand",
        question=f"Shared x starts at {x0}. Thread A runs `r = x; x = r + {a}`, "
        f"thread B runs `r = x; x = r + {b}` (r is private, each of the two "
        "statements is one atomic step). How many interleavings (schedules) are "
        "there, and what are the smallest and largest possible final values of x?",
        fields=(
            Field(
                "count",
                "number of interleavings",
                Fraction(count),
                mistakes=(
                    (
                        Fraction(2),
                        "Not just 'A first' or 'B first': each "
                        "of the 4 steps can interleave, C(4, 2) = 6.",
                    ),
                ),
            ),  # fmt: skip
            Field("min", "smallest final x", Fraction(min(finals))),
            Field(
                "max",
                "largest final x",
                Fraction(max(finals)),
                mistakes=(
                    (Fraction(x0 + a + b + max(a, b)), "Each thread adds only once."),
                ),
            ),  # fmt: skip
        ),
        steps=(
            "A schedule chooses which 2 of the 4 steps belong to A: C(4, 2) = "
            f"{count} interleavings.",
            f"If one thread finishes before the other reads, x = {x0} + {a} + {b} = "
            f"{x0 + a + b}: the correct result.",
            f"If both read {x0} before either writes, the second write wins and "
            f"one update is lost: x = {x0 + a} or {x0 + b}. So x ∈ {set(finals)}.",
            "An atomic fetch-and-add (or a lock around both statements) removes "
            "the lost updates: only the sum is possible.",
        ),
        seed=seed,
    )


def brent_bound_exercise(seed: int) -> Exercise:
    """Work, span, Brent's bound and the maximal speedup of a task graph."""
    rng = np.random.default_rng(seed)
    T1 = int(rng.choice([120, 240, 360, 480, 600]))
    Tinf = int(rng.choice([4, 6, 8, 10, 12, 15]))
    p = int(rng.choice([2, 4, 6, 8, 12]))
    bound = Fraction(T1, p) + Tinf
    return Exercise(
        kind="brent_bound_exercise",
        title="Brent's bound",
        question=f"A task graph has total work $T_1 = {T1}$ and span (critical "
        f"path) $T_\\infty = {Tinf}$. Give the lower bound for the time on "
        f"$p = {p}$ processors, the upper bound that any greedy schedule meets "
        "(Brent), and the largest speedup possible with any number of "
        "processors.",
        fields=(
            Field(
                "lower",
                "lower bound max(T₁/p, T_∞)",
                Fraction(max(Fraction(T1, p), Tinf)),
            ),  # fmt: skip
            Field(
                "upper",
                "Brent: T₁/p + T_∞",
                bound,
                mistakes=(
                    (
                        Fraction(T1, p),
                        "Add the span: some processors idle "
                        "while the critical path runs.",
                    ),
                ),
            ),  # fmt: skip
            Field(
                "speedup",
                "max speedup T₁/T_∞",
                Fraction(T1, Tinf),
                mistakes=(
                    (
                        Fraction(p),
                        "p limits the speedup on p processors only; "
                        "with any number of processors the critical path is "
                        "the limit.",
                    ),
                ),
            ),  # fmt: skip
        ),
        steps=(
            "No schedule beats the work per processor, $T_1/p = "
            f"{_show(Fraction(T1, p))}$, "
            f"nor the critical path, $T_\\infty = {Tinf}$: $T_p \\ge "
            f"{_show(max(Fraction(T1, p), Tinf))}$.",
            "A greedy schedule never idles while a task is ready. Count steps where "
            "all processors are busy (at most $T_1/p$) and steps where some idle (each "
            "shortens the remaining critical path, at most $T_\\infty$): $T_p \\le "
            f"{_show(bound)}$.",
            "With $p \\to \\infty$ only the span is left: speedup "
            f"$\\le T_1/T_\\infty = {_show(Fraction(T1, Tinf))}$, "
            "the parallelism of the graph.",
        ),
        seed=seed,
    )


def false_sharing_exercise(seed: int) -> Exercise:
    """Coherence traffic of per-thread counters in one cache line or padded."""
    rng = np.random.default_rng(seed)
    p = int(rng.choice([2, 3, 4]))
    u = int(rng.choice([3, 5, 10, 25, 50, 100]))
    turns = p * u
    packed = cc20.simulate_coherent_caches(cc20.false_sharing_trace(p, u, padding=8))
    padded = cc20.simulate_coherent_caches(cc20.false_sharing_trace(p, u, padding=64))
    assert packed.bus_transactions == 2 * turns - 1
    assert packed.invalidations == turns - 1
    assert padded.bus_transactions == p and padded.invalidations == 0
    return Exercise(
        kind="false_sharing_exercise",
        title="False sharing, counted",
        question=f"{p} threads each increment their own 8-byte counter {u} times, "
        "taking turns (thread 0, 1, ..., then thread 0 again); an increment is "
        "a read followed by a write. The caches use MESI with 64-byte lines and "
        "start empty. (a) The counters are packed next to each other (one "
        "line): how many bus transactions (reads, upgrades, read-exclusives) "
        "and how many invalidations happen? (b) How many bus transactions if "
        "every counter is padded to its own line?",
        fields=(
            Field(
                "bus",
                "bus transactions, packed",
                Fraction(2 * turns - 1),
                mistakes=(
                    (
                        Fraction(2 * turns),
                        "The very first read finds no other copy: Exclusive, so its "
                        "write is a silent hit.",
                    ),
                    (Fraction(turns), "Each turn costs a read miss and an upgrade."),
                ),
            ),
            Field("inv", "invalidations, packed", Fraction(turns - 1)),
            Field(
                "padded",
                "bus transactions, padded",
                Fraction(p),
                mistakes=((Fraction(0), "Each line is still read once (cold miss)."),),
            ),
        ),
        steps=(
            "Turn 1: thread 0 reads the line (bus read, Exclusive) and writes it "
            "(hit, Modified).",
            "Every later turn: the reader misses because the previous writer holds "
            "the line Modified (bus read, both Shared), then its write upgrades "
            "the line and invalidates that one other copy.",
            f"{turns} turns: 1 + 2 · {turns - 1} = {2 * turns - 1} bus transactions "
            f"and {turns - 1} invalidations, although no data is shared.",
            f"Padded: one cold miss per thread, {p} bus transactions, then only "
            "hits. Padding to the line size removes the ping-pong.",
        ),
        seed=seed,
        data={"p": p, "u": u},
    )


def static_chunks_exercise(seed: int) -> Exercise:
    """Iterations of one thread under schedule(static) and schedule(static, c)."""
    rng = np.random.default_rng(seed)
    while True:
        p = int(rng.choice([2, 3, 4]))
        c = int(rng.choice([1, 2, 3, 4]))
        n = int(rng.integers(9, 25))
        if n >= p * c and not (c == 1 and n % p == 0 and rng.random() < 0.5):
            break
    t = int(rng.integers(0, p))
    ones = np.ones(n)
    chunked = tuple(
        int(v) for v in cc20.loop_schedule(ones, p, f"static,{c}").iterations(t)
    )
    block = tuple(int(v) for v in cc20.loop_schedule(ones, p, "static").iterations(t))
    last = ((n - 1) // c) % p
    q, rem = divmod(n, p)
    own = sorted({i // c for i in chunked})
    chunk_text = f"iterations ${c}k$ to ${c}k + {c - 1}$" if c > 1 else "iteration $k$"
    return Exercise(
        kind="static_chunks_exercise",
        title="OpenMP static schedules",
        question=f"A loop `for (i = 0; i < {n}; i++)` runs on {p} threads "
        f"(numbered 0 to {p - 1}). List, in increasing order, the iterations "
        f"thread {t} executes (a) with `schedule(static, {c})` and (b) with "
        "plain `schedule(static)` (contiguous blocks, the first $n \\bmod p$ "
        "threads get one extra iteration). (c) Which thread runs the last "
        f"iteration $i = {n - 1}$ under `schedule(static, {c})`?",
        fields=(
            Field(
                "chunked",
                f"static, {c}: iterations of thread {t}",
                chunked,
                "vector",
                mistakes=(
                    (block, f"static, {c} deals chunks of {c} round-robin."),
                    (
                        tuple(v + 1 for v in chunked),
                        "The iterations are numbered from 0.",
                    ),
                ),
            ),
            Field(
                "block",
                f"static: iterations of thread {t}",
                block,
                "vector",
                mistakes=((chunked, "Plain static gives every thread one block."),),
            ),
            Field("last", f"thread of iteration {n - 1}", Fraction(last)),
        ),
        steps=(
            f"static, {c}: chunk $k$ = {chunk_text} goes to thread "
            f"$k \\bmod {p}$. There are $\\lceil {n}/{c} \\rceil = {-(-n // c)}$ "
            f"chunks; thread {t} "
            f"gets chunk{'s' if len(own) > 1 else ''} {', '.join(map(str, own))}: "
            f"iterations {', '.join(map(str, chunked))}.",
            f"static: {n} = {q} · {p} + {rem}, so "
            f"{'thread 0 gets' if rem == 1 else f'threads 0 to {rem - 1} get'} "
            f"{q + 1} iterations and the others {q}; thread {t}'s block is "
            f"{block[0]} … {block[-1]}."
            if rem
            else f"static: {n} = {q} · {p}, so every thread gets a block of {q}; "
            f"thread {t}'s block is {block[0]} … {block[-1]}.",
            f"Iteration {n - 1} lies in chunk $\\lfloor {n - 1}/{c} \\rfloor = "
            f"{(n - 1) // c}$, which goes to thread "
            f"${(n - 1) // c} \\bmod {p} = {last}$.",
            "Both assignments are fixed before the loop starts, so they cost no "
            "synchronisation. Small chunks interleave the threads and balance a "
            "loop whose cost grows with i; large blocks keep each thread's data "
            "contiguous.",
        ),
        seed=seed,
        data={"n": n, "p": p, "c": c, "t": t},
    )


def coalescing_exercise(seed: int) -> Exercise:
    """Memory transactions of one warp for a strided load."""
    rng = np.random.default_rng(seed)
    stride = int(rng.choice([1, 2, 4, 8, 16, 32]))
    elem = int(rng.choice([4, 8]))
    offset = int(rng.choice([0, 0, 1, 4]))
    addresses = gpu.strided_addresses(32, stride, elem, offset)
    T = int(gpu.coalescing(addresses, warp_size=32, segment=128)[0])
    T0 = int(gpu.coalescing(gpu.strided_addresses(32, stride, elem))[0])
    efficiency = Fraction(32 * elem, 128 * T)
    naive = min(32, stride)
    dtype = {4: "float (4 bytes)", 8: "double (8 bytes)"}[elem]
    first, last = int(addresses[0]), int(addresses[-1])
    share = 128 // (stride * elem)  # threads per full segment
    whole = first % 128 // (stride * elem) == 0  # the first segment is full
    term = "i" if stride == 1 else f"{stride} * i"
    index = f"{offset} + {term}" if offset else term
    return Exercise(
        kind="coalescing_exercise",
        title="Coalesced or not?",
        question=f"The 32 threads of a warp execute `y = x[{index}]` "
        f"with thread index $i = 0, \\dots, 31$, where `x` is an array of {dtype} that "
        "starts at byte address 0. The memory system serves a warp in aligned "
        "128-byte segments, one transaction per segment touched. How many "
        "transactions does the load need, and what fraction of the fetched "
        "bytes is used?",
        fields=(
            Field(
                "T",
                "transactions",
                Fraction(T),
                mistakes=(
                    (
                        Fraction(naive),
                        (
                            "Count bytes, not elements: the warp spans bytes "
                            if elem == 8
                            else "That is the count for an aligned start (offset "
                            "0): this warp spans bytes "
                        )
                        + f"{first} … {last + elem - 1}, and each segment is 128 "
                        "bytes.",
                    ),
                ),
            ),
            Field("eff", "fraction of fetched bytes used", efficiency),
        ),
        steps=(
            f"Thread $i$ reads bytes ${elem} \\cdot ({offset} + {stride}i)$ to that "
            f"plus {elem - 1}: the warp touches bytes {first} … {last + elem - 1}.",
            "The segment of thread $i$ is $$\\left\\lfloor \\frac{"
            f"{elem} \\cdot ({offset} + {stride}i)}}{{128}} \\right\\rfloor.$$ "
            + (
                f"Consecutive threads are ${stride * elem} \\ge 128$ bytes apart, so "
                "every thread needs its own segment."
                if stride * elem >= 128
                else f"{share} consecutive threads share a segment."
                if whole
                else f"At most {share} consecutive threads share a segment; the "
                "start is not aligned, so the first and last segments hold fewer."
            )
            + f" Distinct segments: {T}.",
            f"Used: 32 · {elem} = {32 * elem} bytes of {T} · 128 = {128 * T} "
            f"fetched, a fraction {_show(efficiency)}."
            + (
                f" Aligned (offset 0) it would be {T0}: the misaligned start "
                "costs the extra segments."
                if T > T0
                else ""
            ),
        ),
        seed=seed,
        data={"stride": stride, "elem": elem, "offset": offset},
    )


def occupancy_exercise(seed: int) -> Exercise:
    """Resident blocks, warps and occupancy of a launch configuration."""
    rng = np.random.default_rng(seed)
    while True:
        tpb = int(rng.choice([64, 128, 192, 256, 384, 512, 768, 1024]))
        regs = int(rng.choice([16, 24, 32, 40, 48, 64, 72, 96, 128]))
        smem_kib = int(rng.choice([0, 4, 8, 12, 16, 24, 32, 48, 64]))
        occ = gpu.occupancy(tpb, regs, smem_kib * 1024)
        values = list(occ.blocks_by_limit.values())
        if occ.blocks_per_sm > 0 and values.count(occ.blocks_per_sm) == 1:
            break
    warps = tpb // 32
    by = occ.blocks_by_limit
    occupancy = Fraction(occ.active_warps, occ.max_warps)
    smem_text = (
        f"{smem_kib} KiB of shared memory per block" if smem_kib else "no shared memory"
    )
    return Exercise(
        kind="occupancy_exercise",
        title="Occupancy of a GPU kernel",
        question=f"A kernel is launched with {tpb} threads per block, uses {regs} "
        f"registers per thread and {smem_text}. One SM holds at most 2048 "
        "threads, 32 blocks, 65536 registers and 164 KiB of shared memory; a "
        "warp has 32 threads. A block is placed on an SM only as a whole. How "
        "many blocks are resident per SM, how many warps is that, what is the "
        "occupancy (active warps / 64), and which resource limits it "
        "(threads, blocks, registers or shared memory)?",
        fields=(
            Field("blocks", "blocks per SM", Fraction(occ.blocks_per_sm)),
            Field(
                "warps",
                "active warps",
                Fraction(occ.active_warps),
                mistakes=(
                    (
                        Fraction(occ.blocks_per_sm * tpb),
                        f"That counts threads; a warp is 32 of them ({warps} per "
                        "block).",
                    ),
                ),
            ),
            Field("occ", "occupancy", occupancy),
            Field(
                "limiter",
                "limiting resource",
                occ.limiter,
                "choice",
                options=("threads", "blocks", "registers", "shared memory"),
            ),
        ),
        steps=(
            f"Threads: 2048 / {tpb} → {by['threads']} blocks. Blocks: at most 32.",
            f"Registers: {regs} · {tpb} = {regs * tpb} per block, "
            f"65536 / {regs * tpb} → {by['registers']} "
            f"block{'s' if by['registers'] != 1 else ''}.",
            f"Shared memory: 164 / {smem_kib} → {by['shared memory']} blocks."
            if smem_kib
            else "Shared memory: not used, no limit.",
            f"The smallest count wins: {occ.blocks_per_sm} "
            f"block{'s' if occ.blocks_per_sm != 1 else ''} ({occ.limiter}), "
            f"{occ.blocks_per_sm} · {warps} = {occ.active_warps} warps of 64, "
            f"occupancy {_show(occupancy)}. More resident warps give the scheduler "
            "more work to switch to while others wait for memory.",
        ),
        seed=seed,
        data={"tpb": tpb, "regs": regs, "smem": smem_kib * 1024},
    )


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    18: {
        "compressed sparse row storage": csr_exercise,
        "fill-in and ordering": fill_in_exercise,
        "counting global reductions": reductions_exercise,
    },
    19: {
        "Amdahl's law": amdahl_exercise,
        "cost of an allreduce": allreduce_cost_exercise,
        "halo exchange: strips or blocks": halo_exercise,
        "data dependences of a loop nest": dependence_exercise,
        "a rank in a Cartesian process grid": cart_neighbours_exercise,
    },
    20: {
        "a data race by hand": interleaving_outcomes_exercise,
        "Brent's bound": brent_bound_exercise,
        "false sharing, counted": false_sharing_exercise,
        "OpenMP static schedules": static_chunks_exercise,
        "coalesced or not?": coalescing_exercise,
        "occupancy of a GPU kernel": occupancy_exercise,
    },
}
