"""Sparse matrices: COO for building, CSR for computing.

Chapter 6 avoids storing the Poisson matrix by writing its stencil as a
function (Poisson2D). That only works on structured grids. A finite element
matrix on a triangle mesh, a graph Laplacian or an ILU factor have no
stencil, yet they are just as sparse: a few non-zeros per row. Compressed
sparse row (CSR) storage keeps exactly those, in three arrays:

    data[k]     value of the k-th non-zero, row by row
    indices[k]  its column
    indptr[i]   where row i starts in data/indices (indptr[n] = nnz)

so row i is data[indptr[i]:indptr[i+1]]. A matrix-vector product reads each
non-zero once: 2 nnz flops for about 12 nnz bytes, which makes SpMV a
memory-bound kernel (chapter 8's roofline).

Contents:
    building            COOMatrix (triplets, duplicates are summed),
                        CSRMatrix.from_coo, CSRMatrix.from_dense
    model problems      poisson_2d_csr (the 5-point matrix of chapter 6),
                        laplacian_1d_csr
    operations          CSRMatrix: __call__ / @ (SpMV), diagonal, to_dense,
                        transpose, is_symmetric, row, submatrix, permuted,
                        matmat (sparse x sparse), scaled_rows
    ELL format          ELLMatrix (padded rows, the GPU-friendly layout),
                        spmv_bytes (memory traffic of one SpMV)
    kernels             csr_spmv_kernel, ell_spmv_kernel (Numba-ready loop
                        versions of SpMV)

Conventions:
    - A CSRMatrix is square or rectangular, float64, with sorted column
      indices in each row and no explicit duplicates. Explicit zeros are
      allowed (an assembled matrix may cancel), they still count in nnz.
    - Calling a square CSRMatrix applies it, like Poisson2D, so every solver
      of chapter 6 (cg, pcg, gmres, bicgstab, jacobi, gauss_seidel, sor)
      accepts it as the operator A.
    - Arrays handed to the constructors are copied; a CSRMatrix is immutable.
      Complex values or vectors are refused with a ValueError (a float64
      copy would silently drop the imaginary part).
    - NumPy only. SciPy's scipy.sparse is the reference in the tests.
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "COOMatrix",
    "CSRMatrix",
    "ELLMatrix",
    "spmv_bytes",
    "csr_spmv_kernel",
    "ell_spmv_kernel",
    "laplacian_1d_csr",
    "poisson_2d_csr",
]


def _reject_complex(x: ArrayLike, name: str) -> None:
    """Raise ValueError if x is complex (a float64 copy would drop Im x)."""
    if np.iscomplexobj(x):
        raise ValueError(
            f"{name} must be real (a float64 copy would drop the imaginary "
            "part); treat Re and Im separately"
        )


def _check_shape(shape: tuple[int, int]) -> tuple[int, int]:
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError(f"shape must be two positive integers, got {shape}")
    return int(shape[0]), int(shape[1])


# --------------------------------------------------------------------------
# Kernel (Numba-ready: self-contained, range loops, scalar arithmetic)
# --------------------------------------------------------------------------


def csr_spmv_kernel(
    indptr: NDArray, indices: NDArray, data: NDArray, x: NDArray, y: NDArray
) -> None:
    """y = A x for A in CSR form, written into y. numba.njit compiles it unchanged.

    Cost: 2 nnz flops; reads data, indices (each once) and x (indirectly).
    """
    for i in range(len(indptr) - 1):
        s = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            s += data[k] * x[indices[k]]
        y[i] = s


def ell_spmv_kernel(indices: NDArray, data: NDArray, x: NDArray, y: NDArray) -> None:
    """y = A x for A in ELL form (n x width arrays), written into y.

    Every row has the same number of slots, so the inner loop has a fixed
    length: no indptr to read, regular access to indices and data, padding
    computed as 0 * x[col]. numba.njit compiles it unchanged.

    Cost: 2 n width flops (padding included).
    """
    n, width = indices.shape
    for i in range(n):
        s = 0.0
        for k in range(width):
            s += data[i, k] * x[indices[i, k]]
        y[i] = s


# --------------------------------------------------------------------------
# COO: a list of (row, col, value) triplets, the format for assembly
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class COOMatrix:
    """Coordinate format: parallel arrays rows, cols, vals.

    Entries with the same (row, col) are *summed* when converted, which is
    exactly what finite element assembly needs: every element adds its local
    matrix into the global one and nobody has to look up existing entries.

    Raises:
        ValueError: on arrays of different length, indices out of range or
            complex values.
    """

    rows: NDArray[np.intp]
    cols: NDArray[np.intp]
    vals: NDArray[np.float64]
    shape: tuple[int, int]

    def __post_init__(self) -> None:
        shape = _check_shape(self.shape)
        _reject_complex(self.vals, "vals")
        rows = np.array(self.rows, dtype=np.intp).ravel()
        cols = np.array(self.cols, dtype=np.intp).ravel()
        vals = np.array(self.vals, dtype=np.float64).ravel()
        if not len(rows) == len(cols) == len(vals):
            raise ValueError("rows, cols and vals must have the same length")
        if len(rows) and (
            rows.min() < 0
            or cols.min() < 0
            or rows.max() >= shape[0]
            or cols.max() >= shape[1]
        ):
            raise ValueError(f"index out of range for shape {shape}")
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "cols", cols)
        object.__setattr__(self, "vals", vals)
        object.__setattr__(self, "shape", shape)

    def to_csr(self) -> "CSRMatrix":
        """Sort by (row, col), sum duplicates, compress rows. Cost: O(nnz log nnz)."""
        return CSRMatrix.from_coo(self)


# --------------------------------------------------------------------------
# CSR
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CSRMatrix:
    """Compressed sparse row matrix (see the module docstring for the layout).

    Raises:
        ValueError: if the three arrays do not describe a valid CSR matrix
            (indptr not starting at 0, decreasing, or not ending at nnz;
            column indices out of range or unsorted within a row), or if
            data is complex.
    """

    indptr: NDArray[np.intp]
    indices: NDArray[np.intp]
    data: NDArray[np.float64]
    shape: tuple[int, int]
    _row_ids: NDArray[np.intp] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        shape = _check_shape(self.shape)
        _reject_complex(self.data, "data")
        indptr = np.array(self.indptr, dtype=np.intp).ravel()
        indices = np.array(self.indices, dtype=np.intp).ravel()
        data = np.array(self.data, dtype=np.float64).ravel()
        if len(indptr) != shape[0] + 1 or indptr[0] != 0:
            raise ValueError(f"indptr must have length {shape[0] + 1} and start at 0")
        if np.any(np.diff(indptr) < 0) or indptr[-1] != len(data):
            raise ValueError("indptr must be non-decreasing and end at nnz")
        if len(indices) != len(data):
            raise ValueError("indices and data must have the same length")
        if len(indices) and (indices.min() < 0 or indices.max() >= shape[1]):
            raise ValueError(f"column index out of range for shape {shape}")
        row_ids = np.repeat(np.arange(shape[0], dtype=np.intp), np.diff(indptr))
        # columns strictly increasing inside each row (sorted, no duplicates)
        same_row = row_ids[1:] == row_ids[:-1]
        if np.any(np.diff(indices)[same_row] <= 0):
            raise ValueError("column indices must be sorted and unique in each row")
        for name, value in (
            ("indptr", indptr),
            ("indices", indices),
            ("data", data),
            ("shape", shape),
            ("_row_ids", row_ids),
        ):
            object.__setattr__(self, name, value)
        for a in (indptr, indices, data, row_ids):
            a.flags.writeable = False

    # ---- construction ----------------------------------------------------

    @classmethod
    def from_coo(cls, coo: COOMatrix) -> "CSRMatrix":
        """Convert triplets, summing duplicates. Cost: O(nnz log nnz)."""
        m, n = coo.shape
        if len(coo.vals) == 0:
            return cls(np.zeros(m + 1, np.intp), [], [], coo.shape)
        # row-major position, unique per entry; int64 because m * n can exceed
        # the 32 bits np.intp has in the browser
        key = coo.rows.astype(np.int64) * n + coo.cols
        order = np.argsort(key, kind="stable")
        key, vals = key[order], coo.vals[order]
        first = np.concatenate([[True], key[1:] != key[:-1]])
        starts = np.flatnonzero(first)
        summed = np.add.reduceat(vals, starts)
        rows, cols = np.divmod(key[starts], n)
        indptr = np.zeros(m + 1, dtype=np.intp)
        np.add.at(indptr, rows + 1, 1)
        return cls(np.cumsum(indptr), cols, summed, coo.shape)

    @classmethod
    def from_dense(cls, A: ArrayLike, tol: float = 0.0) -> "CSRMatrix":
        """Keep the entries with |a_ij| > tol, and every NaN.

        A NaN is not known to be small, so it is stored (as scipy.sparse
        does) instead of silently becoming a structural zero.

        Raises:
            ValueError: if A is not 2D or is complex.

        Cost: O(m n).
        """
        _reject_complex(A, "A")
        M = np.asarray(A, dtype=np.float64)
        if M.ndim != 2:
            raise ValueError(f"matrix must be 2D, got shape {M.shape}")
        rows, cols = np.nonzero(~(np.abs(M) <= tol))
        return cls.from_coo(COOMatrix(rows, cols, M[rows, cols], M.shape))

    # ---- properties --------------------------------------------------------

    @property
    def n(self) -> int:
        """Number of rows (the solvers of chapter 6 read A.n)."""
        return self.shape[0]

    @property
    def nnz(self) -> int:
        """Number of stored entries."""
        return len(self.data)

    @property
    def density(self) -> float:
        """nnz / (m n): the fraction a dense array would actually use."""
        return self.nnz / (self.shape[0] * self.shape[1])

    # ---- operations --------------------------------------------------------

    def __call__(self, x: ArrayLike) -> NDArray[np.float64]:
        """Sparse matrix-vector product A x (vectorised).

        Raises:
            ValueError: unless x is real with shape (n,), n = shape[1].

        Cost: O(nnz).
        """
        _reject_complex(x, "x")
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (self.shape[1],):
            raise ValueError(f"x must have shape ({self.shape[1]},), got {x.shape}")
        return np.bincount(
            self._row_ids, weights=self.data * x[self.indices], minlength=self.shape[0]
        )

    def __matmul__(self, x: ArrayLike) -> NDArray[np.float64]:
        return self(x)

    def row(self, i: int) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        """(columns, values) of the stored entries of row i."""
        lo, hi = self.indptr[i], self.indptr[i + 1]
        return self.indices[lo:hi], self.data[lo:hi]

    def diagonal(self) -> NDArray[np.float64]:
        """Main diagonal (zeros where no entry is stored). Cost: O(nnz)."""
        d = np.zeros(min(self.shape))
        on_diag = self._row_ids == self.indices
        d[self._row_ids[on_diag]] = self.data[on_diag]
        return d

    def to_dense(self) -> NDArray[np.float64]:
        """The full m x n array, for tests and small pictures."""
        M = np.zeros(self.shape)
        M[self._row_ids, self.indices] = self.data
        return M

    def to_coo(self) -> COOMatrix:
        return COOMatrix(self._row_ids, self.indices, self.data, self.shape)

    def submatrix(self, rows: ArrayLike, cols: ArrayLike | None = None) -> "CSRMatrix":
        """A[rows][:, cols] for index arrays (cols defaults to rows).

        Removing the rows and columns of Dirichlet nodes from a finite
        element matrix is the typical use: rows = cols = the free nodes.

        Raises:
            ValueError: for indices out of range or repeated.

        Cost: O(nnz + m + n).
        """
        r = np.asarray(rows, dtype=np.intp).ravel()
        c = r if cols is None else np.asarray(cols, dtype=np.intp).ravel()
        maps = []
        for idx, size in ((r, self.shape[0]), (c, self.shape[1])):
            if len(idx) == 0 or idx.min() < 0 or idx.max() >= size:
                raise ValueError("submatrix indices out of range or empty")
            if len(np.unique(idx)) != len(idx):
                raise ValueError("submatrix indices must not repeat")
            new = np.full(size, -1, dtype=np.intp)
            new[idx] = np.arange(len(idx))
            maps.append(new)
        nr, nc = maps[0][self._row_ids], maps[1][self.indices]
        keep = (nr >= 0) & (nc >= 0)
        return CSRMatrix.from_coo(
            COOMatrix(nr[keep], nc[keep], self.data[keep], (len(r), len(c)))
        )

    def permuted(self, perm: ArrayLike) -> "CSRMatrix":
        """P A P^T for the ordering perm: new row k is old row perm[k].

        Raises:
            ValueError: if perm is not a permutation of 0 .. n - 1.

        Cost: O(nnz log nnz).
        """
        perm = np.asarray(perm, dtype=np.intp).ravel()
        n = self.shape[0]
        if self.shape[0] != self.shape[1] or not np.array_equal(
            np.sort(perm), np.arange(n)
        ):
            raise ValueError(
                "perm must be a permutation of the rows of a square matrix"
            )
        inv = np.empty(n, dtype=np.intp)
        inv[perm] = np.arange(n)
        return CSRMatrix.from_coo(
            COOMatrix(inv[self._row_ids], inv[self.indices], self.data, self.shape)
        )

    def matmat(self, B: "CSRMatrix") -> "CSRMatrix":
        """Sparse product A B (both CSR).

        Every stored a_ik meets every stored entry of row k of B; the
        products are written as triplets (i, j, a_ik b_kj) and the CSR
        conversion sums those that land on the same (i, j). Algebraic
        multigrid builds its coarse matrices P^T A P this way.

        Raises:
            ValueError: if the inner dimensions differ.

        Cost: O(flops log flops), flops = sum_k nnz(A[:, k]) nnz(B[k, :]).
        """
        if self.shape[1] != B.shape[0]:
            raise ValueError(f"shapes {self.shape} and {B.shape} do not match")
        k = self.indices
        counts = B.indptr[k + 1] - B.indptr[k]
        rows = np.repeat(self._row_ids, counts)
        vals_a = np.repeat(self.data, counts)
        start = np.repeat(B.indptr[k], counts)
        offset = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        pos = start + offset
        return CSRMatrix.from_coo(
            COOMatrix(
                rows, B.indices[pos], vals_a * B.data[pos], (self.shape[0], B.shape[1])
            )  # fmt: skip
        )

    def scaled_rows(self, d: ArrayLike) -> "CSRMatrix":
        """diag(d) A: row i multiplied by d[i].

        Raises:
            ValueError: unless d is real with shape (m,), m = shape[0].

        Cost: O(nnz).
        """
        _reject_complex(d, "d")
        d = np.asarray(d, dtype=np.float64)
        if d.shape != (self.shape[0],):
            raise ValueError(f"d must have shape ({self.shape[0]},), got {d.shape}")
        return CSRMatrix(
            self.indptr, self.indices, self.data * d[self._row_ids], self.shape
        )

    def transpose(self) -> "CSRMatrix":
        """A^T, again in CSR form. Cost: O(nnz log nnz)."""
        m, n = self.shape
        return CSRMatrix.from_coo(
            COOMatrix(self.indices, self._row_ids, self.data, (n, m))
        )

    @property
    def T(self) -> "CSRMatrix":
        return self.transpose()

    def is_symmetric(self, rtol: float = 1e-12) -> bool:
        """Whether A = A^T up to rtol * max |a_ij| (explicit zeros ignored)."""
        if self.shape[0] != self.shape[1]:
            return False
        scale = float(np.max(np.abs(self.data))) if self.nnz else 0.0
        diff = self.to_coo()
        t = self.transpose()
        D = CSRMatrix.from_coo(
            COOMatrix(
                np.concatenate([diff.rows, t._row_ids]),
                np.concatenate([diff.cols, t.indices]),
                np.concatenate([diff.vals, -t.data]),
                self.shape,
            )
        )
        return bool(np.all(np.abs(D.data) <= rtol * scale))


# --------------------------------------------------------------------------
# Model problems
# --------------------------------------------------------------------------


def laplacian_1d_csr(n: int) -> CSRMatrix:
    """tridiag(-1, 2, -1) of size n (without the 1/h^2 factor).

    Raises:
        ValueError: if n < 1.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    i = np.arange(n)
    rows = np.concatenate([i, i[1:], i[:-1]])
    cols = np.concatenate([i, i[1:] - 1, i[:-1] + 1])
    vals = np.concatenate([np.full(n, 2.0), -np.ones(n - 1), -np.ones(n - 1)])
    return COOMatrix(rows, cols, vals, (n, n)).to_csr()


def poisson_2d_csr(N: int, shift: float = 0.0) -> CSRMatrix:
    """The matrix of iterative.Poisson2D(N, shift), stored explicitly in CSR.

    Same lexicographic order, same 1/h^2 scaling, so poisson_2d_csr(N)(u)
    equals poisson_2d(N)(u). About 5 N^2 non-zeros out of N^4 entries.

    Raises:
        ValueError: if N < 1 or shift < 0.
    """
    if N < 1:
        raise ValueError(f"N must be at least 1, got {N}")
    if shift < 0:
        raise ValueError(f"shift must be >= 0, got {shift}")
    h2 = (1.0 / (N + 1)) ** 2
    idx = np.arange(N * N).reshape(N, N)
    rows = [idx.ravel()]
    cols = [idx.ravel()]
    vals = [np.full(N * N, 4.0 / h2 + shift)]
    # the four neighbours that exist inside the grid
    for a, b in (
        (idx[1:, :], idx[:-1, :]),
        (idx[:-1, :], idx[1:, :]),
        (idx[:, 1:], idx[:, :-1]),
        (idx[:, :-1], idx[:, 1:]),
    ):
        rows.append(a.ravel())
        cols.append(b.ravel())
        vals.append(np.full(a.size, -1.0 / h2))
    return COOMatrix(
        np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), (N * N,) * 2
    ).to_csr()


# --------------------------------------------------------------------------
# ELL: every row padded to the same length
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ELLMatrix:
    """ELLPACK format: two dense n x width arrays, columns and values, every
    row padded to the longest row (padding has value 0 and repeats a valid
    column).

    No indptr is needed and every row has the same length, so the SpMV is
    one vectorised gather, the layout GPUs like (one thread per row, all
    threads in step). The price is the padding: a single long row inflates
    the whole matrix.
    """

    indices: NDArray[np.intp]
    data: NDArray[np.float64]
    shape: tuple[int, int]

    @classmethod
    def from_csr(cls, A: CSRMatrix) -> "ELLMatrix":
        """Pad the rows of a CSR matrix (width 0 if A stores nothing).

        Cost: O(n width).
        """
        lengths = np.diff(A.indptr)
        width = int(lengths.max()) if len(lengths) else 0
        n = A.shape[0]
        if width == 0:  # no stored entries: no slots, A x = 0
            return cls(np.zeros((n, 0), dtype=np.intp), np.zeros((n, 0)), A.shape)
        idx = np.zeros((n, width), dtype=np.intp)
        val = np.zeros((n, width))
        slot = np.arange(A.nnz) - np.repeat(A.indptr[:-1], lengths)
        idx[A._row_ids, slot] = A.indices
        val[A._row_ids, slot] = A.data
        # padding points at the row's first column (any valid index works)
        first = np.where(lengths > 0, idx[:, 0], 0)
        pad = np.arange(width)[None, :] >= lengths[:, None]
        idx[pad] = np.broadcast_to(first[:, None], (n, width))[pad]
        return cls(idx, val, A.shape)

    @property
    def width(self) -> int:
        return self.indices.shape[1]

    @property
    def stored(self) -> int:
        """Entries stored including padding: n * width."""
        return self.indices.size

    def __call__(self, x: ArrayLike) -> NDArray[np.float64]:
        """y = A x: y_i = sum_k data[i, k] x[indices[i, k]].

        Raises:
            ValueError: unless x is real with shape (n,), n = shape[1].

        Cost: O(n width).
        """
        _reject_complex(x, "x")
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (self.shape[1],):
            raise ValueError(f"x must have shape ({self.shape[1]},), got {x.shape}")
        return np.sum(self.data * x[self.indices], axis=1)

    def __matmul__(self, x: ArrayLike) -> NDArray[np.float64]:
        return self(x)


def spmv_bytes(A: "CSRMatrix | ELLMatrix", index_bytes: int = 4) -> int:
    """Minimal memory traffic of one y = A x in double precision.

    Every stored value (8 bytes) and index (index_bytes) once, x and y once
    (8 bytes per entry each), plus indptr (m + 1 indices) for CSR:

        CSR: (8 + index_bytes) nnz + index_bytes (m + 1) + 8 (m + n)
        ELL: (8 + index_bytes) n_rows width + 8 (m + n)

    With 2 nnz useful flops the arithmetic intensity 2 nnz / bytes is at
    most 1/6 flop/byte for CSR with 4-byte indices (values and indices
    alone, 12 bytes per non-zero), and about 1/8 for the 5-point matrix
    once x, y and indptr are counted: far left on chapter 8's roofline, so
    SpMV runs at memory speed.
    """
    m, n = A.shape
    vectors = 8 * (m + n)
    if isinstance(A, ELLMatrix):
        return A.stored * (8 + index_bytes) + vectors
    return A.nnz * (8 + index_bytes) + (m + 1) * index_bytes + vectors
