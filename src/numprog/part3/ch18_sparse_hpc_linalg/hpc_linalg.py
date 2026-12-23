"""Chapter 3.5: sparse and HPC linear algebra.

At scale, two things decide how fast a sparse solver runs: moving data
(a sparse matrix-vector product reads every non-zero once for two flops)
and synchronising (every dot product is a global reduction that waits for
the slowest process). This module collects the classical answers:

- reorderings that keep a sparse factorisation sparse: reverse
  Cuthill-McKee (small bandwidth) and nested dissection (small fill);
- preconditioners that make Krylov methods converge in few steps:
  incomplete LU, additive Schwarz on chapter 3.1's subdomains (with a
  coarse space), and smoothed-aggregation algebraic multigrid, which needs
  only the matrix, not a grid;
- Krylov methods that synchronise less: pipelined CG (one fused reduction
  per step, overlappable with the matrix-vector product) and s-step CG
  (one reduction per s steps, at the price of a basis that can become
  ill-conditioned);
- mixed-precision iterative refinement: factorise in low precision, fix
  the accuracy with residuals in double.

Contents:
    reordering          bandwidth, reverse_cuthill_mckee, symbolic_cholesky,
                        nested_dissection_grid
    preconditioners     ILU0 / ilu0, additive_schwarz, AMGHierarchy,
                        smoothed_aggregation_amg
    Krylov              KrylovResult, cg_counted, pipelined_cg, s_step_cg,
                        BASES
    mixed precision     matrix_with_condition, lu_low_precision,
                        RefinementResult, mixed_precision_refinement

Conventions:
    - Matrices are numprog.part1.ch06_iterative_methods.sparse.CSRMatrix (square,
      symmetric where an SPD method needs it); dense ndarrays are accepted where noted.
    - A preconditioner is a function r -> z = M^-1 r, as in chapter 6, so
      iterative.pcg accepts every one of them.
    - KrylovResult counts matrix-vector products and global reductions
      (every fused group of dot products that a parallel run would
      allreduce counts once).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import isqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch01_floating_point.floating_point import round_to_format
from numprog.part1.ch02_interpolation.least_squares import qr_mgs
from numprog.part1.ch04_direct_solvers.linear_direct import (
    back_substitution,
    cholesky,
    forward_substitution,
)
from numprog.part1.ch06_iterative_methods.sparse import COOMatrix, CSRMatrix
from numprog.part1.ch07_eigenvalues.eigen import lanczos

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]
Preconditioner = Callable[[Array], Array]


def _check_square(A: CSRMatrix) -> int:
    if not isinstance(A, CSRMatrix) or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square CSRMatrix")
    return A.shape[0]


# --------------------------------------------------------------------------
# Reordering and fill-in
# --------------------------------------------------------------------------


def bandwidth(A: CSRMatrix) -> int:
    """max |i - j| over the stored entries: a banded Cholesky factor has the
    same bandwidth and costs O(n b^2)."""
    rows = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
    return int(np.max(np.abs(rows - A.indices))) if A.nnz else 0


def _neighbours(A: CSRMatrix, i: int) -> IntArray:
    cols = A.indices[A.indptr[i] : A.indptr[i + 1]]
    return cols[cols != i]


def _bfs_levels(A: CSRMatrix, start: int, mask: NDArray[np.bool_]) -> list[list[int]]:
    """Level structure of the BFS from start inside the nodes where mask is True."""
    seen = {start}
    levels = [[start]]
    while True:
        nxt = []
        for v in levels[-1]:
            for w in _neighbours(A, v):
                w = int(w)
                if mask[w] and w not in seen:
                    seen.add(w)
                    nxt.append(w)
        if not nxt:
            return levels
        levels.append(nxt)


def reverse_cuthill_mckee(A: CSRMatrix) -> IntArray:
    """Reverse Cuthill-McKee ordering: a permutation that makes the bandwidth small.

    Breadth-first search from a pseudo-peripheral node (one end of a long
    path, found by repeating BFS from the farthest node of the last level),
    visiting the neighbours of each node by increasing degree. Nodes of one
    BFS level get consecutive numbers, so every edge connects the same or
    adjacent levels and the bandwidth is at most twice the widest level.
    Reversing the order (George) does not change the bandwidth but reduces
    the fill-in of a factorisation. Every connected component is handled.

    Cost: O(nnz log max degree) per breadth-first sweep, plus O(n) for every
    connected component.
    """
    n = _check_square(A)
    degree = np.diff(A.indptr)
    visited = np.zeros(n, dtype=bool)
    order: list[int] = []
    while len(order) < n:
        rest = np.flatnonzero(~visited)
        start = int(rest[np.argmin(degree[rest])])
        mask = ~visited
        levels = _bfs_levels(A, start, mask)
        while True:  # pseudo-peripheral node
            last = levels[-1]
            cand = min(last, key=lambda v: degree[v])
            new = _bfs_levels(A, cand, mask)
            if len(new) <= len(levels):
                break
            start, levels = cand, new
        visited[start] = True
        queue = [start]
        head = 0
        while head < len(queue):
            v = queue[head]
            head += 1
            nb = [int(w) for w in _neighbours(A, v) if not visited[w]]
            nb.sort(key=lambda w: degree[w])
            for w in nb:
                visited[w] = True
                queue.append(w)
        order.extend(queue)
    return np.array(order[::-1], dtype=np.int64)


@dataclass(frozen=True, eq=False)
class FillResult:
    """Structure of the Cholesky factor L of P A P^T.

    Attributes:
        nnz_L: stored entries of L, diagonal included.
        fill: entries of L that are zero in A (lower triangle).
        parent: elimination tree, parent[j] = first off-diagonal row of
            column j of L (-1 for roots).
    """

    nnz_L: int
    fill: int
    parent: IntArray


def symbolic_cholesky(A: CSRMatrix, perm: ArrayLike | None = None) -> FillResult:
    """Count the non-zeros of the Cholesky factor without computing it.

    Eliminating node j connects all its not yet eliminated neighbours into
    a clique (the elimination graph). Column j of L is therefore its own
    lower pattern in A plus the patterns of its children in the elimination
    tree (minus j itself), with parent(j) = the smallest row index in that
    column. A good ordering eliminates nodes whose neighbours are already
    eliminated, which is what nested dissection arranges.

    Raises:
        ValueError: for a non-square matrix or a bad permutation.

    Cost: O(nnz(L)) set operations.
    """
    n = _check_square(A)
    B = A if perm is None else A.permuted(perm)
    children: list[list[int]] = [[] for _ in range(n)]
    parent = np.full(n, -1, dtype=np.int64)
    pattern: list[set[int]] = [set() for _ in range(n)]
    nnz_lower_a = 0
    for j in range(n):
        cols = B.indices[B.indptr[j] : B.indptr[j + 1]]
        lower = {int(c) for c in cols if c > j}
        nnz_lower_a += len(lower)
        s = lower
        for c in children[j]:
            s |= pattern[c]
        s.discard(j)
        pattern[j] = s
        if s:
            parent[j] = min(s)
            children[parent[j]].append(j)
        for c in children[j]:
            pattern[c] = set()  # free memory, no longer needed
    # recount: pattern sets of finished columns were freed, so count on the fly
    return _count_fill(B, parent, n, nnz_lower_a)


def _count_fill(B: CSRMatrix, parent: IntArray, n: int, nnz_lower_a: int) -> FillResult:
    # Row subtree method: the pattern of row i of L is the union of the paths
    # from each k in the lower pattern of row i of A up the elimination tree
    # towards i. Counting the visited nodes gives nnz(L) exactly.
    mark = np.full(n, -1, dtype=np.int64)
    nnz = n
    for i in range(n):
        mark[i] = i
        cols = B.indices[B.indptr[i] : B.indptr[i + 1]]
        for k in cols:
            k = int(k)
            if k >= i:
                continue
            while mark[k] != i:
                mark[k] = i
                nnz += 1
                k = int(parent[k])
                if k < 0:
                    break
    return FillResult(nnz, nnz - n - nnz_lower_a, parent)


def nested_dissection_grid(N: int) -> IntArray:
    """Nested dissection ordering of the N x N grid (lexicographic cells i N + j).

    Cut the grid by a middle row or column (the separator), order both
    halves recursively, the separator last. Eliminating the halves first
    never connects them, and the separators are small, so the Cholesky
    factor of the 5-point matrix has O(N^2 log N) non-zeros instead of the
    O(N^3) of a banded ordering (George 1973).

    Raises:
        ValueError: if N < 1.

    Cost: O(N^2).
    """
    if N < 1:
        raise ValueError(f"N must be at least 1, got {N}")
    order: list[int] = []

    def rec(r0: int, r1: int, c0: int, c1: int) -> None:  # half-open ranges
        h, w = r1 - r0, c1 - c0
        if h <= 0 or w <= 0:
            return
        if h * w <= 4:
            order.extend(i * N + j for i in range(r0, r1) for j in range(c0, c1))
            return
        if h >= w:
            m = (r0 + r1) // 2
            rec(r0, m, c0, c1)
            rec(m + 1, r1, c0, c1)
            order.extend(m * N + j for j in range(c0, c1))
        else:
            m = (c0 + c1) // 2
            rec(r0, r1, c0, m)
            rec(r0, r1, m + 1, c1)
            order.extend(i * N + m for i in range(r0, r1))

    rec(0, N, 0, N)
    return np.array(order, dtype=np.int64)


# --------------------------------------------------------------------------
# Incomplete LU
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ILU0:
    """ILU(0): L and U share the sparsity pattern of A.

    Attributes:
        A: the matrix (its pattern holds the factors).
        lu: values of L (strictly lower part, unit diagonal implied) and U
            (diagonal and upper part) in A's CSR positions.
        diag: position of the diagonal entry of every row in lu.
    """

    A: CSRMatrix
    lu: Array
    diag: IntArray

    def solve(self, r: ArrayLike) -> Array:
        """z = (L U)^-1 r: one forward and one backward sweep over the pattern.

        Cost: O(nnz), sequential (each row needs the previous ones).
        """
        indptr, idx, lu, dg = self.A.indptr, self.A.indices, self.lu, self.diag
        n = len(dg)
        y = np.array(r, dtype=np.float64)
        for i in range(n):
            lo, d = indptr[i], dg[i]
            if d > lo:
                y[i] -= lu[lo:d] @ y[idx[lo:d]]
        for i in range(n - 1, -1, -1):
            d, hi = dg[i], indptr[i + 1]
            if hi > d + 1:
                y[i] -= lu[d + 1 : hi] @ y[idx[d + 1 : hi]]
            y[i] /= lu[d]
        return y

    def __call__(self, r: ArrayLike) -> Array:
        return self.solve(r)


def ilu0(A: CSRMatrix) -> ILU0:
    """Incomplete LU factorisation with zero fill-in.

    Gaussian elimination (IKJ variant, row by row) that simply drops every
    entry outside the pattern of A: no fill, same storage as A. L U = A
    holds exactly on the pattern, so for a tridiagonal matrix (no fill
    anyway) ILU(0) is the exact LU. As a preconditioner it typically halves
    to quarters the CG iterations of a Poisson problem, but the count still
    grows like 1/h.

    Raises:
        ValueError: if A is not square, misses a diagonal entry or a pivot
            becomes zero.

    Cost: O(sum over rows of nnz(row)^2), sequential.
    """
    n = _check_square(A)
    indptr, idx = A.indptr, A.indices
    lu = A.data.copy()
    diag = np.empty(n, dtype=np.int64)
    pos: list[dict[int, int]] = []
    for i in range(n):
        lo, hi = indptr[i], indptr[i + 1]
        cols = idx[lo:hi]
        where = np.flatnonzero(cols == i)
        if len(where) == 0:
            raise ValueError(f"row {i} has no diagonal entry")
        diag[i] = lo + where[0]
        pos.append({int(c): lo + k for k, c in enumerate(cols)})
    for i in range(1, n):
        lo = indptr[i]
        row = pos[i]
        for p in range(lo, diag[i]):
            k = int(idx[p])
            if lu[diag[k]] == 0:
                raise ValueError(f"zero pivot in row {k}")
            lu[p] /= lu[diag[k]]
            lik = lu[p]
            for q in range(diag[k] + 1, indptr[k + 1]):
                j = int(idx[q])
                t = row.get(j)
                if t is not None:
                    lu[t] -= lik * lu[q]
    if np.any(lu[diag] == 0):
        raise ValueError("zero pivot")
    return ILU0(A, lu, diag)


# --------------------------------------------------------------------------
# Additive Schwarz
# --------------------------------------------------------------------------


def _chol_solver(M: Array) -> Callable[[Array], Array]:
    G = cholesky(M)
    return lambda r: back_substitution(G.T, forward_substitution(G, r))


def additive_schwarz(
    A: CSRMatrix, parts: ArrayLike, overlap: int = 1, coarse: bool = False
) -> Preconditioner:
    """Additive Schwarz preconditioner on subdomains given by a partition.

    M^-1 r = sum_i R_i^T A_i^-1 R_i r, where R_i restricts to subdomain i
    (the nodes of part i plus `overlap` layers of neighbours) and
    A_i = R_i A R_i^T is solved exactly (dense Cholesky). Every subdomain
    solve is independent: one per process, no communication but the halo.
    Information travels only one subdomain per iteration, so the iteration
    count grows with the number of subdomains; the coarse space (one
    constant per part, A_0 = R_0 A R_0^T) moves it across the whole domain
    at once, so with many subdomains the count grows much less with their
    number (two-level Schwarz). With a few subdomains it gains nothing.
    The entries of parts are labels: any integers, gaps allowed.

    Raises:
        ValueError: for a parts array of the wrong length or overlap < 0.

    Cost: setup O(sum n_i^3), application O(sum n_i^2) (dense local solves).
    """
    n = _check_square(A)
    P = np.asarray(parts, dtype=np.int64).ravel()
    if P.shape != (n,) or overlap < 0:
        raise ValueError("parts must have one entry per row, overlap >= 0")
    P = np.unique(P, return_inverse=True)[1]  # labels 0 .. p - 1, none empty
    pattern = CSRMatrix(A.indptr, A.indices, np.ones(A.nnz), A.shape)
    locals_: list[tuple[IntArray, Callable[[Array], Array]]] = []
    for k in range(int(P.max()) + 1):
        member = (P == k).astype(np.float64)
        for _ in range(overlap):
            member = np.minimum(member + pattern(member), 1.0)
        nodes = np.flatnonzero(member > 0)
        locals_.append((nodes, _chol_solver(A.submatrix(nodes).to_dense())))
    coarse_solve = None
    if coarse:
        p = int(P.max()) + 1
        R0 = CSRMatrix.from_coo(COOMatrix(P, np.arange(n), np.ones(n), (p, n)))
        A0 = R0.matmat(A).matmat(R0.transpose()).to_dense()
        solve0 = _chol_solver(A0)
        coarse_solve = (R0, solve0)

    def apply(r: Array) -> Array:
        r = np.asarray(r, dtype=np.float64)
        z = np.zeros(n)
        for nodes, solve in locals_:
            z[nodes] += solve(r[nodes])
        if coarse_solve is not None:
            R0, solve0 = coarse_solve
            z += R0.transpose()(solve0(R0(r)))
        return z

    return apply


# --------------------------------------------------------------------------
# Smoothed aggregation algebraic multigrid
# --------------------------------------------------------------------------


def _rho_dinv_a(A: CSRMatrix, dinv: Array, steps: int = 15) -> float:
    """Estimate the spectral radius of D^-1 A by power iteration."""
    x = np.random.default_rng(0).standard_normal(A.shape[0])
    lam = 1.0
    for _ in range(steps):
        y = dinv * A(x)
        lam = float(np.linalg.norm(y) / np.linalg.norm(x))
        x = y / np.linalg.norm(y)
    return lam * 1.05  # power iteration underestimates; a margin keeps omega safe


def _aggregate(A: CSRMatrix, theta: float) -> IntArray:
    """Greedy aggregation on the strong-connection graph |a_ij| >= theta
    sqrt(a_ii a_jj): roots whose strong neighbours are all free form an
    aggregate with them; leftovers join a neighbouring aggregate."""
    n = A.shape[0]
    d = np.abs(A.diagonal())
    rows = np.repeat(np.arange(n), np.diff(A.indptr))
    strong_entry = (np.abs(A.data) >= theta * np.sqrt(d[rows] * d[A.indices])) & (
        rows != A.indices
    )
    strong = [
        A.indices[A.indptr[i] : A.indptr[i + 1]][
            strong_entry[A.indptr[i] : A.indptr[i + 1]]
        ]
        for i in range(n)
    ]
    agg = np.full(n, -1, dtype=np.int64)
    count = 0
    for i in range(n):  # pass 1: roots with a free neighbourhood
        if agg[i] < 0 and np.all(agg[strong[i]] < 0):
            agg[i] = count
            agg[strong[i]] = count
            count += 1
    for i in range(n):  # pass 2: join a neighbouring aggregate
        if agg[i] < 0:
            taken = strong[i][agg[strong[i]] >= 0]
            if len(taken):
                agg[i] = agg[taken[0]]
    for i in range(n):  # pass 3: isolated leftovers
        if agg[i] < 0:
            agg[i] = count
            count += 1
    return agg


@dataclass(frozen=True, eq=False)
class AMGHierarchy:
    """A multigrid hierarchy built from the matrix alone.

    Attributes:
        A: matrices A_0 (finest) .. A_L (coarsest), CSR.
        P: prolongations P_l from level l + 1 to level l.
        dinv: inverse diagonals of every level (for the smoother).
        omega: Jacobi damping of every level.
        coarse_solve: dense Cholesky solve on the coarsest level.
        aggregates: for every coarsening step, the aggregate of each node.
    """

    A: list[CSRMatrix]
    P: list[CSRMatrix]
    dinv: list[Array]
    omega: list[float]
    coarse_solve: Callable[[Array], Array] = field(repr=False)
    aggregates: list[IntArray] = field(default_factory=list, repr=False)

    @property
    def levels(self) -> int:
        return len(self.A)

    @property
    def operator_complexity(self) -> float:
        """sum nnz(A_l) / nnz(A_0): the memory (and work) overhead of the hierarchy."""
        return sum(M.nnz for M in self.A) / self.A[0].nnz

    def v_cycle(self, b: ArrayLike, x0: ArrayLike | None = None, nu: int = 1) -> Array:
        """One V(nu, nu)-cycle with damped Jacobi smoothing.

        Smooth on the fine level (removes oscillating error), restrict the
        residual with P^T, solve the coarse problem recursively, prolongate
        the correction with P, smooth again. With x0 = 0 and equal pre- and
        post-smoothing it is a symmetric positive definite operator, so it
        can precondition CG.
        """

        def cycle(lv: int, rhs: Array, x: Array) -> Array:
            A = self.A[lv]
            if lv == self.levels - 1:
                return self.coarse_solve(rhs)
            w, dinv = self.omega[lv], self.dinv[lv]
            for _ in range(nu):
                x = x + w * dinv * (rhs - A(x))
            r = rhs - A(x)
            P = self.P[lv]
            ec = cycle(lv + 1, P.transpose()(r), np.zeros(P.shape[1]))
            x = x + P(ec)
            for _ in range(nu):
                x = x + w * dinv * (rhs - A(x))
            return x

        b = np.asarray(b, dtype=np.float64)
        x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=np.float64)
        return cycle(0, b, x)

    def preconditioner(self) -> Preconditioner:
        """r -> one V-cycle from zero: the AMG-preconditioned CG of chapter 6."""
        return lambda r: self.v_cycle(r)


def smoothed_aggregation_amg(
    A: CSRMatrix, theta: float = 0.08, max_coarse: int = 40, max_levels: int = 10
) -> AMGHierarchy:
    """Smoothed aggregation AMG (Vanek, Mandel, Brezina 1996).

    Geometric multigrid (chapter 6) needs nested grids; finite element
    matrices on unstructured meshes have none. AMG builds the hierarchy
    from the matrix: strongly connected nodes are grouped into aggregates,
    the tentative prolongation P_0 is piecewise constant on them (the
    near-null space of a Laplacian), and one damped Jacobi step smooths it,
    P = (I - omega D^-1 A) P_0 with omega = 4 / (3 rho(D^-1 A)). The coarse
    matrix is the Galerkin product P^T A P. Repeat until the matrix is
    small, then solve it directly. The columns of P_0 have norm 1, so on the
    coarser levels the near-null vector is sqrt(aggregate size); this version
    uses the constant there too.

    Raises:
        ValueError: if A is not square.

    Cost: setup about a few times nnz(A) log n; a V-cycle O(nnz).
    """
    _check_square(A)
    As, Ps, dinvs, omegas, aggs = [A], [], [], [], []
    while As[-1].shape[0] > max_coarse and len(As) < max_levels:
        M = As[-1]
        n = M.shape[0]
        dinv = 1.0 / M.diagonal()
        omega = 4.0 / (3.0 * _rho_dinv_a(M, dinv))  # 2/3 for the Poisson matrix
        agg = _aggregate(M, theta)
        nc = int(agg.max()) + 1
        if nc >= n:  # no coarsening possible
            break
        size = np.bincount(agg, minlength=nc)
        P0 = CSRMatrix.from_coo(
            COOMatrix(np.arange(n), agg, 1 / np.sqrt(size[agg]), (n, nc))
        )
        S = M.scaled_rows(dinv).matmat(P0)
        coo0, coo1 = P0.to_coo(), S.to_coo()
        P = CSRMatrix.from_coo(
            COOMatrix(
                np.concatenate([coo0.rows, coo1.rows]),
                np.concatenate([coo0.cols, coo1.cols]),
                np.concatenate([coo0.vals, -omega * coo1.vals]),
                (n, nc),
            )
        )
        Ac = P.transpose().matmat(M.matmat(P))
        Ps.append(P)
        aggs.append(agg)
        dinvs.append(dinv)
        omegas.append(omega)
        As.append(Ac)
    coarse = _chol_solver(As[-1].to_dense())
    return AMGHierarchy(As, Ps, dinvs, omegas, coarse, aggs)


# --------------------------------------------------------------------------
# Krylov methods that synchronise less
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class KrylovResult:
    """Outcome of a Krylov solver with communication accounting.

    Attributes:
        x: final iterate.
        residuals: relative (recursively updated) residual norms, one per
            iteration, starting with 1.
        matvecs: matrix-vector products (halo exchanges in parallel).
        reductions: global reductions (allreduces in parallel).
        converged: the recursively updated residual reached the tolerance.
            For s_step_cg with a large s or an ill-conditioned matrix the
            true residual b - A x can be much larger.
    """

    x: Array
    residuals: Array
    matvecs: int
    reductions: int
    converged: bool

    @property
    def iterations(self) -> int:
        return len(self.residuals) - 1


def _op(A: CSRMatrix | ArrayLike) -> tuple[Callable[[Array], Array], int]:
    if isinstance(A, CSRMatrix):
        return A, A.shape[0]
    M = np.asarray(A, dtype=np.float64)
    return (lambda v: M @ v), M.shape[0]


def cg_counted(
    A: CSRMatrix | ArrayLike,
    b: ArrayLike,
    tol: float = 1e-8,
    maxiter: int | None = None,
) -> KrylovResult:
    """Plain CG (chapter 6) with its communication counted: per iteration one
    matvec and two reductions that cannot be fused, p^T A p (needed for
    alpha) and r^T r (needed for beta, after the update with alpha).

    Cost: per iteration 1 matvec, 2 reductions, O(n).
    """
    matvec, n = _op(A)
    b = np.asarray(b, dtype=np.float64)
    maxiter = 10 * n if maxiter is None else maxiter
    x = np.zeros(n)
    r = b.copy()
    p = r.copy()
    rr = float(r @ r)
    bn = np.sqrt(rr)
    res, red, mv = [1.0], 1, 0
    for _ in range(maxiter):
        if np.sqrt(rr) <= tol * bn:
            break
        Ap = matvec(p)
        mv += 1
        alpha = rr / float(p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        rr_new = float(r @ r)
        red += 2
        p = r + (rr_new / rr) * p
        rr = rr_new
        res.append(np.sqrt(rr) / bn)
    return KrylovResult(x, np.array(res), mv, red, bool(bn == 0 or res[-1] <= tol))


def pipelined_cg(
    A: CSRMatrix | ArrayLike,
    b: ArrayLike,
    tol: float = 1e-8,
    maxiter: int | None = None,
) -> KrylovResult:
    """Pipelined CG (Ghysels and Vanroose 2014): one fused reduction per step.

    Mathematically CG, but rearranged with the auxiliary vectors w = A r,
    s = A p, z = A s and q = A w, updated by recurrences, so that the two
    dot products gamma = r^T r and delta = w^T r are computed together, and
    the matrix-vector product q = A w that follows does not depend on them:
    in a parallel run the allreduce can overlap with the matvec. The extra
    recurrences cost three more vector updates per step and amplify
    rounding errors, so the attainable accuracy is worse than CG's: for the
    5-point matrices of this chapter the true residual stagnates two to
    three orders of magnitude higher.

    Cost: per iteration 1 matvec, 1 reduction, O(n) (about 3 more axpys).
    """
    matvec, n = _op(A)
    b = np.asarray(b, dtype=np.float64)
    maxiter = 10 * n if maxiter is None else maxiter
    x = np.zeros(n)
    r = b.copy()
    w = matvec(r)
    z, s, p = np.zeros(n), np.zeros(n), np.zeros(n)
    bn = float(np.linalg.norm(b))
    res, red, mv = [1.0], 1, 1
    gamma_old = alpha_old = 0.0
    for i in range(maxiter + 1):
        gamma, delta = float(r @ r), float(w @ r)  # one fused reduction
        red += 1
        if i > 0:
            res.append(np.sqrt(gamma) / bn)
        if np.sqrt(gamma) <= tol * bn or i == maxiter:
            break
        q = matvec(w)  # overlaps with the reduction in a parallel run
        mv += 1
        if i > 0:
            beta = gamma / gamma_old
            alpha = gamma / (delta - beta * gamma / alpha_old)
        else:
            beta, alpha = 0.0, gamma / delta
        z = q + beta * z
        s = w + beta * s
        p = r + beta * p
        x = x + alpha * p
        r = r - alpha * s
        w = w - alpha * z
        gamma_old, alpha_old = gamma, alpha
    return KrylovResult(x, np.array(res), mv, red, bool(bn == 0 or res[-1] <= tol))


BASES = ("monomial", "newton", "chebyshev")


def _leja_order(points: Array) -> Array:
    """Leja ordering: each next point maximises the product of distances to
    the ones before, which keeps the Newton basis well scaled."""
    pts = list(points)
    out = [max(pts, key=abs)]
    pts.remove(out[0])
    while pts:
        nxt = max(pts, key=lambda z: np.prod([abs(z - o) for o in out]))
        out.append(nxt)
        pts.remove(nxt)
    return np.array(out)


def _krylov_basis(
    matvec: Callable[[Array], Array], r: Array, s: int, basis: str, lo: float, hi: float
) -> tuple[Array, Array]:
    """Basis V = [v_0 .. v_(s-1)] of the Krylov space K_s(A, r) and A V, with
    s matvecs: A v_j is a combination of v_(j-1), v_j, v_(j+1)."""
    n = len(r)
    V = np.empty((n, s + 1))
    V[:, 0] = r / np.linalg.norm(r)
    c, h = (hi + lo) / 2, (hi - lo) / 2
    if basis == "newton":
        k = np.arange(s)
        shifts = _leja_order(c + h * np.cos((2 * k + 1) * np.pi / (2 * s)))
    AV = np.empty((n, s))
    for j in range(s):
        Av = matvec(V[:, j])
        if basis == "monomial":  # scaled powers of A
            V[:, j + 1] = Av / hi
            AV[:, j] = Av
        elif basis == "newton":
            V[:, j + 1] = (Av - shifts[j] * V[:, j]) / h
            AV[:, j] = Av
        else:  # Chebyshev polynomials of (A - c) / h
            t = (Av - c * V[:, j]) / h
            V[:, j + 1] = t if j == 0 else 2 * t - V[:, j - 1]
            AV[:, j] = Av
    return V[:, :s], AV


def _small_solve(M: Array, rhs: Array) -> Array | None:
    """Solve the small Gram system; None if it is numerically singular."""
    try:
        G = cholesky(M)
    except ValueError:
        return None
    if not np.all(np.isfinite(G)) or np.min(np.abs(np.diag(G))) < 1e-14 * np.max(
        np.abs(np.diag(G))
    ):
        return None
    return back_substitution(G.T, forward_substitution(G, rhs))


def eigenvalue_bounds(A: CSRMatrix | ArrayLike, steps: int = 20) -> tuple[float, float]:
    """Estimates of the smallest and largest eigenvalue from a few Lanczos
    steps (chapter 7): the extreme Ritz values, the largest padded by 5 %."""
    matvec, n = _op(A)
    x0 = np.random.default_rng(1).standard_normal(n)
    values, _ = lanczos(matvec, min(steps, n), x0, n=n).ritz()
    return float(values[0]), float(values[-1]) * 1.05


def s_step_cg(
    A: CSRMatrix | ArrayLike,
    b: ArrayLike,
    s: int = 4,
    basis: str = "chebyshev",
    tol: float = 1e-8,
    max_outer: int | None = None,
    bounds: tuple[float, float] | None = None,
) -> KrylovResult:
    """s-step CG: s CG steps per global reduction (Chronopoulos and Gear 1989).

    Each outer iteration builds a basis V of the Krylov space
    K_s(A, r) = span{r, A r, ..., A^(s-1) r} with s matvecs and no
    reduction, makes it A-conjugate to the previous block, and minimises
    the energy norm over the new block. All the dot products it needs
    (the Gram matrices P^T A P and P_prev^T A V and P^T r) can be computed
    in one reduction. In exact arithmetic the result after k outer steps is
    CG after k s steps; s = 1 is CG. This assumes that the Krylov space still
    grows by s dimensions in every outer step. If fewer are left (small
    matrices, few distinct eigenvalues, a symmetric right-hand side), the
    Gram matrix is singular for every basis and the solver stops with
    converged = False; use a smaller s then.

    The catch is the basis. The plain powers A^j r (monomial basis, here
    scaled by the largest eigenvalue) all turn towards the dominant
    eigenvector, and the Gram matrix becomes ill-conditioned: for the 5-point
    matrix with 31^2 unknowns its condition number is about 1e9 at s = 7 and
    1e15 at s = 11. From s of about 7 on the true residual stagnates earlier
    and earlier, and at s of about 12 the matrix is numerically singular and
    the method stops. Newton (shifted products with Leja-ordered Chebyshev
    points) and Chebyshev bases on the spectral interval keep the basis well
    conditioned for much larger s. The interval comes from min(20, n) Lanczos
    steps if not given; matvecs includes them, reductions does not.

    Raises:
        ValueError: for s < 1 or an unknown basis.

    Cost: per outer iteration s matvecs, 1 reduction, O(n s^2) local work.
    """
    if s < 1:
        raise ValueError(f"s must be at least 1, got {s}")
    if basis not in BASES:
        raise ValueError(f"unknown basis {basis!r}, use one of {BASES}")
    matvec, n = _op(A)
    b = np.asarray(b, dtype=np.float64)
    max_outer = (10 * n) // s + 1 if max_outer is None else max_outer
    lo, hi = bounds if bounds is not None else eigenvalue_bounds(A)
    x = np.zeros(n)
    r = b.copy()
    bn = float(np.linalg.norm(b))
    res, red, mv = [1.0], 1, 0
    if bounds is None:
        mv += min(20, n)  # the Lanczos steps
    P_prev = AP_prev = W_prev = None
    converged = bn == 0
    for _ in range(max_outer):
        if converged:
            break
        V, AV = _krylov_basis(matvec, r, s, basis, lo, hi)
        mv += s
        red += 1  # all Gram matrices below in one allreduce
        if P_prev is not None:
            B = _small_solve(W_prev, P_prev.T @ AV)
            if B is None:
                break
            P, AP = V - P_prev @ B, AV - AP_prev @ B
        else:
            P, AP = V, AV
        W = P.T @ AP
        W = 0.5 * (W + W.T)
        a = _small_solve(W, P.T @ r)
        if a is None:
            break
        x = x + P @ a
        r = r - AP @ a
        res.append(float(np.linalg.norm(r)) / bn)
        if not np.isfinite(res[-1]):
            break
        converged = res[-1] <= tol
        P_prev, AP_prev, W_prev = P, AP, W
    return KrylovResult(x, np.array(res), mv, red, bool(converged))


# --------------------------------------------------------------------------
# Mixed precision
# --------------------------------------------------------------------------


def matrix_with_condition(
    n: int, kappa: float, rng: np.random.Generator | int = 0
) -> Array:
    """A random symmetric positive definite n x n matrix with condition number
    kappa: Q diag(sigma) Q^T with log-spaced sigma in [1/kappa, 1] and Q from
    chapter 2's QR of a random matrix.

    Raises:
        ValueError: if n < 2 or kappa < 1.
    """
    if n < 2 or kappa < 1:
        raise ValueError("need n >= 2 and kappa >= 1")
    Q, _ = qr_mgs(np.random.default_rng(rng).standard_normal((n, n)))
    sigma = np.logspace(0, -np.log10(kappa), n)
    return (Q * sigma) @ Q.T


def lu_low_precision(A: ArrayLike, fmt: str) -> tuple[IntArray, Array]:
    """LU with partial pivoting in a low-precision format (float32, float16,
    bfloat16), simulated by rounding every computed entry to the format
    (chapter 1's round_to_format). Only the precision of the format is
    simulated, not its exponent range.

    Returns:
        (perm, F): row order and the packed factors (L strictly below the
        diagonal with unit diagonal, U on and above), P A ~ L U.

    Cost: O(n^3) flops, one rounding per entry of every elimination step.
    """
    F = round_to_format(np.array(A, dtype=np.float64), fmt)
    n = F.shape[0]
    perm = np.arange(n)
    for k in range(n - 1):
        piv = k + int(np.argmax(np.abs(F[k:, k])))
        if piv != k:
            F[[k, piv]] = F[[piv, k]]
            perm[[k, piv]] = perm[[piv, k]]
        F[k + 1 :, k] = round_to_format(F[k + 1 :, k] / F[k, k], fmt)
        F[k + 1 :, k + 1 :] = round_to_format(
            F[k + 1 :, k + 1 :] - np.outer(F[k + 1 :, k], F[k, k + 1 :]), fmt
        )
    return perm, F


def _lu_solve_low(perm: IntArray, F: Array, r: Array, fmt: str) -> Array:
    n = len(r)
    y = round_to_format(r[perm], fmt)
    for i in range(1, n):
        y[i] = round_to_format(y[i] - F[i, :i] @ y[:i], fmt)
    for i in range(n - 1, -1, -1):
        y[i] = round_to_format((y[i] - F[i, i + 1 :] @ y[i + 1 :]) / F[i, i], fmt)
    return y


@dataclass(frozen=True, eq=False)
class RefinementResult:
    """Mixed-precision iterative refinement.

    Attributes:
        x: final solution (double precision).
        errors: relative forward error ||x_k - x|| / ||x|| after each step
            (step 0 = the low-precision solve), if the exact solution was given.
        backward: normwise backward errors ||b - A x_k|| / (||A|| ||x_k||).
    """

    x: Array
    errors: Array
    backward: Array


def mixed_precision_refinement(
    A: ArrayLike,
    b: ArrayLike,
    fmt: str = "float32",
    steps: int = 10,
    x_exact: ArrayLike | None = None,
) -> RefinementResult:
    """Factorise in low precision, refine in double (Wilkinson's iterative
    refinement in the form used on GPUs with tensor cores).

        x_0 = solve with the low-precision LU
        repeat: r = b - A x (in double), d = solve with the same LU, x += d

    Each step reduces the error by a factor of the order of kappa(A) u_low
    (times a constant that depends on n and the pivot growth), where
    u_low is the unit roundoff of the factorisation format, until the
    error reaches kappa(A) u_double, the accuracy of a solve entirely in
    double. With float32 (u ~ 6e-8) that works for kappa up to ~10^7, at
    the cost of a float32 factorisation (about twice as fast, half the
    memory); with bfloat16 (u ~ 4e-3) only for kappa below a few hundred.
    When kappa(A) u_low is well above 1 the iteration diverges or stagnates.

    Only the precision of the format is simulated, not its exponent range:
    in real float16 the residual has to be scaled (for example to maximum
    norm 1) before each solve, otherwise it underflows and the refinement
    stalls.

    Raises:
        ValueError: for an unknown format or shapes that do not match.

    Cost: one O(n^3) low-precision factorisation, O(n^2) per step.
    """
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or b.shape != (A.shape[0],):
        raise ValueError("A must be square and b match it")
    perm, F = lu_low_precision(A, fmt)
    normA = float(np.max(np.sum(np.abs(A), axis=1)))
    xe = None if x_exact is None else np.asarray(x_exact, dtype=np.float64)
    x = _lu_solve_low(perm, F, b, fmt)
    errs, back = [], []

    def record(x: Array) -> None:
        if xe is not None:
            errs.append(float(np.linalg.norm(x - xe) / np.linalg.norm(xe)))
        res = b - A @ x
        back.append(float(np.max(np.abs(res)) / (normA * np.max(np.abs(x)) + 1e-300)))

    record(x)
    for _ in range(steps):
        r = b - A @ x  # double precision
        with np.errstate(all="ignore"):
            x = x + _lu_solve_low(perm, F, r, fmt)
        if not np.all(np.isfinite(x)):
            break
        record(x)
    return RefinementResult(x, np.array(errs), np.array(back))


def grid_side(n: int) -> int:
    """N for an N x N grid with n cells (helper for the notebook)."""
    N = isqrt(n)
    if N * N != n:
        raise ValueError(f"{n} is not a square")
    return N
