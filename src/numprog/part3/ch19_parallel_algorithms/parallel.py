"""Chapter 3.4: parallel algorithms and performance models.

A distributed-memory program is p copies of the same code (SPMD), each with
its own memory, that cooperate only by sending messages. Whether it scales
is decided before anything runs: how much work each process gets, how many
bytes cross the network, and how often everybody waits for everybody.

This module runs such programs in a *deterministic simulator* in plain
Python (the simulator itself, with communicators, Cartesian process grids
and one-sided communication, lives in comm.py). Every rank is a generator
that yields operations (send, receive, compute); the scheduler matches
messages and advances one virtual clock per rank with the
latency-bandwidth (alpha-beta) cost model

    a message of m bytes takes   alpha + m * beta   seconds,
    a computation of k flops     k * gamma          seconds.

The results are exact (the same numbers as a serial run where the arithmetic
is the same), the times are model times, and the browser can run all of it.
Real speedups on a multicore CPU are measured in chapter 8.

Contents:
    speedup laws        amdahl_speedup, gustafson_speedup, karp_flatt,
                        fit_amdahl (from numprog.part1.ch08_hardware.hardware),
                        efficiency
    simulator           Comm, CartComm, Send, Recv, Isend, Irecv, Wait,
                        Sendrecv, Compute, Request, Event, SPMDResult,
                        DeadlockError, run_spmd (defined in comm.py, with
                        communicators, process grids and one-sided
                        communication), message_time
    collectives         bcast_binomial, reduce_binomial,
                        allreduce_recursive_doubling, allreduce_ring,
                        allreduce_reduce_bcast, allgather_ring,
                        barrier_dissemination, alltoall_pairwise,
                        scatter_binomial, gather_binomial (from comm.py),
                        COLLECTIVES, collective_cost
    domain decomposition block_ranges, halo_volume, parallel_jacobi_2d,
                        jacobi_sweep_time, parallel_cg_poisson
    prefix sums         blelloch_scan (work-efficient, on one array),
                        parallel_prefix_sum (SPMD: local scans + scan of
                        the block sums)
    dependences         uniform_dependences, carried_level, parallel_levels,
                        interchange_legal, gcd_test

Conventions:
    - A program is a function program(comm, *args) that returns a generator.
      It yields operations and gets their results back:
          x = yield comm.recv(0)          # blocking receive
          yield comm.send(1, x)           # blocking send
          y = yield from allreduce_ring(comm, x)
      and its return value is the rank's result.
    - Sends are synchronous (like MPI_Ssend): a blocking send completes only
      when the matching receive is posted. That makes deadlocks
      deterministic: two ranks that both send first always deadlock.
      Isend/Irecv/Wait and Sendrecv are the ways around it.
    - Messages between a pair of ranks with the same tag and communicator
      are matched in order (FIFO). There is no "any source".
    - The collectives send through comm.send/recv/sendrecv, so they work on
      any communicator, e.g. a row of a process grid from comm.split.
    - A transfer starts when both sides have posted, at
      max(t_send, t_recv), and ends alpha + bytes * beta later. Every rank
      can send and receive any number of messages at the same time (no link
      contention, full duplex): the model behind the classical cost
      formulas of collective algorithms.
    - Message data is copied when it is sent; ranks never share arrays.
    - Times are in seconds; message sizes in bytes (float64: 8 per number).
"""

from collections.abc import Callable, Sequence
from math import ceil, gcd, log2

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch08_hardware.hardware import (  # noqa: F401  (re-exported for this chapter)
    amdahl_speedup,
    fit_amdahl,
    gustafson_speedup,
    karp_flatt,
)
from numprog.part3.ch19_parallel_algorithms.comm import (  # noqa: F401  (re-exported: the simulator)
    CartComm,
    Collective,
    Comm,
    Compute,
    DeadlockError,
    Event,
    Irecv,
    Isend,
    Recv,
    Request,
    Send,
    Sendrecv,
    SPMDResult,
    Wait,
    alltoall_pairwise,
    gather_binomial,
    run_spmd,
    scatter_binomial,
)

# --------------------------------------------------------------------------
# Speedup laws
# --------------------------------------------------------------------------


def efficiency(speedup: ArrayLike, p: ArrayLike) -> NDArray[np.float64]:
    """Parallel efficiency E = S / p: the fraction of the p processors' time
    spent on useful work (1 is perfect scaling).

    Raises:
        ValueError: if some p < 1.
    """
    p = np.asarray(p, dtype=np.float64)
    if np.any(p < 1):
        raise ValueError("the number of processors p must be >= 1")
    return np.asarray(speedup, dtype=np.float64) / p


def message_time(n_bytes: ArrayLike, alpha: float, beta: float) -> NDArray:
    """alpha + n_bytes * beta: latency plus size over bandwidth.

    The half-performance length alpha / beta is the message size at which
    latency and bandwidth cost the same; much shorter messages are
    latency-bound, much longer ones bandwidth-bound.
    """
    if alpha < 0 or beta < 0:
        raise ValueError("alpha and beta must be >= 0")
    return alpha + np.asarray(n_bytes, dtype=np.float64) * beta


# --------------------------------------------------------------------------
# Collectives (generator functions: use with `yield from` inside a program)
# --------------------------------------------------------------------------

# message tags, so that collectives never match each other's messages
_TAG_BCAST, _TAG_REDUCE, _TAG_ALLRED = 101, 102, 103
_TAG_GATHER, _TAG_BARRIER = 104, 105


def _elements(data: object) -> int:
    return int(np.size(data))


def bcast_binomial(comm: Comm, data: object, root: int = 0) -> Collective:
    """Broadcast data from root along a binomial tree.

    The root first sends to the rank 2^(L-1) places further, L = ceil(log2 p).
    In every later round the distance halves, and every rank that already
    has the data sends it that far (if there is such a rank). That takes L
    rounds of one message each. If p is a power of two, the number of
    informed ranks doubles in every round.

    Cost: ceil(log2 p) (alpha + m beta) for m bytes.
    """
    p, r = comm.size, (comm.rank - root) % comm.size
    mask = 1
    while mask < p:
        if r & mask:
            data = yield comm.recv((r - mask + root) % p, _TAG_BCAST)
            break
        mask <<= 1
    mask >>= 1
    while mask > 0:
        if r + mask < p:
            yield comm.send((r + mask + root) % p, data, _TAG_BCAST)
        mask >>= 1
    return data


def reduce_binomial(
    comm: Comm, data: ArrayLike, root: int = 0, op: Callable = np.add
) -> Collective:
    """Combine everybody's data with op (default +) onto root, binomial tree.

    The mirror image of bcast_binomial: in round k the ranks with bit k set
    send their partial result 2^k places down and drop out. Returns the
    result on root, None elsewhere.

    Cost: ceil(log2 p) (alpha + m beta + n gamma) for n numbers of m bytes.
    """
    p, r = comm.size, (comm.rank - root) % comm.size
    acc = np.array(data, dtype=np.float64)
    mask = 1
    while mask < p:
        if r & mask:
            yield comm.send((r - mask + root) % p, acc, _TAG_REDUCE)
            return None
        if r + mask < p:
            other = yield comm.recv((r + mask + root) % p, _TAG_REDUCE)
            yield Compute(_elements(acc), "reduce")
            acc = op(acc, other)
        mask <<= 1
    return acc


def allreduce_reduce_bcast(comm: Comm, data: ArrayLike) -> Collective:
    """Allreduce as reduce to rank 0 followed by a broadcast: works for any p.

    Cost: 2 ceil(log2 p) (alpha + m beta) + ceil(log2 p) n gamma.
    """
    total = yield from reduce_binomial(comm, data)
    return (yield from bcast_binomial(comm, total))


def allreduce_recursive_doubling(comm: Comm, data: ArrayLike) -> Collective:
    """Allreduce (sum) by recursive doubling: p must be a power of two.

    In round k every rank exchanges its partial sum with the rank whose
    number differs in bit k and adds. After log2 p rounds everybody has the
    total. Both partners add in the same order (lower rank first), so every
    rank ends with bitwise the same result.

    Raises:
        ValueError: if p is not a power of two.

    Cost: log2 p (alpha + m beta + n gamma): few, but full-size messages,
    best for short messages.
    """
    p, rank = comm.size, comm.rank
    if p & (p - 1):
        raise ValueError(f"recursive doubling needs a power of two, got p = {p}")
    acc = np.array(data, dtype=np.float64)
    mask = 1
    while mask < p:
        partner = rank ^ mask
        other = yield comm.sendrecv(partner, acc, partner, _TAG_ALLRED, _TAG_ALLRED)
        yield Compute(_elements(acc), "reduce")
        acc = acc + other if rank < partner else other + acc
        mask <<= 1
    return acc


def allreduce_ring(comm: Comm, data: ArrayLike) -> Collective:
    """Allreduce (sum) on a ring: reduce-scatter, then allgather.

    The vector is cut into p chunks. In p - 1 steps every rank passes one
    chunk to its right neighbour and adds the chunk coming from the left;
    afterwards rank r owns the complete sum of chunk r + 1. Another p - 1
    steps pass the finished chunks around. Every rank sends 2 (p - 1) / p
    of the vector in total, almost independent of p: bandwidth-optimal,
    the algorithm behind data-parallel training (chapter 26, mlperf).

    Cost: 2 (p - 1) alpha + 2 ((p - 1) / p) m beta + ((p - 1) / p) n gamma.
    """
    p, rank = comm.size, comm.rank
    x = np.array(data, dtype=np.float64)
    if p == 1:
        return x
    chunks = np.array_split(x.ravel(), p)
    right, left = (rank + 1) % p, (rank - 1) % p
    for s in range(p - 1):
        send_idx, recv_idx = (rank - s) % p, (rank - s - 1) % p
        incoming = yield comm.sendrecv(
            right, chunks[send_idx], left, _TAG_ALLRED, _TAG_ALLRED
        )
        yield Compute(len(incoming), "reduce")
        chunks[recv_idx] = chunks[recv_idx] + incoming
    for s in range(p - 1):
        send_idx, recv_idx = (rank - s + 1) % p, (rank - s) % p
        chunks[recv_idx] = yield comm.sendrecv(
            right, chunks[send_idx], left, _TAG_ALLRED, _TAG_ALLRED
        )
    return np.concatenate(chunks).reshape(x.shape)


def allgather_ring(comm: Comm, block: ArrayLike) -> Collective:
    """Everybody contributes a block, everybody gets all blocks (in rank order).

    p - 1 steps on a ring; in each, every rank forwards the block it received
    last. Returns the list of the p blocks.

    Cost: (p - 1) (alpha + m beta) for blocks of m bytes.
    """
    p, rank = comm.size, comm.rank
    blocks: list = [None] * p
    blocks[rank] = np.array(block, dtype=np.float64)
    right, left = (rank + 1) % p, (rank - 1) % p
    for s in range(p - 1):
        send_idx, recv_idx = (rank - s) % p, (rank - s - 1) % p
        blocks[recv_idx] = yield comm.sendrecv(
            right, blocks[send_idx], left, _TAG_GATHER, _TAG_GATHER
        )
    return blocks


def barrier_dissemination(comm: Comm) -> Collective:
    """Barrier: nobody leaves before everybody arrived.

    In round k every rank signals the rank 2^k ahead (mod p) and waits for
    the signal from 2^k behind. After ceil(log2 p) rounds every rank has
    heard, directly or indirectly, from all others. The messages are empty.

    Cost: ceil(log2 p) alpha.
    """
    p, rank = comm.size, comm.rank
    k = 1
    while k < p:
        yield comm.sendrecv(
            (rank + k) % p, None, (rank - k) % p, _TAG_BARRIER, _TAG_BARRIER
        )
        k <<= 1
    return None


COLLECTIVES = {
    "bcast_binomial": bcast_binomial,
    "reduce_binomial": reduce_binomial,
    "allreduce_reduce_bcast": allreduce_reduce_bcast,
    "allreduce_recursive_doubling": allreduce_recursive_doubling,
    "allreduce_ring": allreduce_ring,
    "allgather_ring": allgather_ring,
    "barrier_dissemination": barrier_dissemination,
    "alltoall_pairwise": alltoall_pairwise,
    "scatter_binomial": scatter_binomial,
    "gather_binomial": gather_binomial,
}


def collective_cost(
    name: str, p: int, n: int, alpha: float, beta: float, gamma: float = 0.0
) -> float:
    """Closed-form alpha-beta-gamma time of a collective on p ranks.

    n is the number of float64 values: the vector length for broadcast,
    reduce and allreduce, the total gathered length for allgather and
    gather (n / p per rank), the length root holds for scatter (n / p per
    rank), the length every rank sends in total for alltoall (n / p to each
    rank), ignored for the barrier. For the ring, alltoall, scatter and
    gather algorithms the formulas are exact when p divides n.

    Raises:
        ValueError: for an unknown name, p < 1, or recursive doubling with p
            not a power of two.
    """
    if p < 1:
        raise ValueError(f"p must be at least 1, got {p}")
    L = ceil(log2(p))
    m = 8 * n
    costs = {
        "bcast_binomial": L * (alpha + m * beta),
        "reduce_binomial": L * (alpha + m * beta + n * gamma),
        "allreduce_reduce_bcast": 2 * L * (alpha + m * beta) + L * n * gamma,
        "allreduce_recursive_doubling": log2(p) * (alpha + m * beta + n * gamma),
        "allreduce_ring": 2 * (p - 1) * alpha
        + 2 * (p - 1) / p * m * beta
        + (p - 1) / p * n * gamma,
        "allgather_ring": (p - 1) * (alpha + m / p * beta),
        "barrier_dissemination": L * alpha,
        "alltoall_pairwise": (p - 1) * (alpha + m / p * beta),
        "scatter_binomial": L * alpha + (p - 1) * m / p * beta,
        "gather_binomial": L * alpha + (p - 1) * m / p * beta,
    }
    if name not in costs:
        raise ValueError(f"unknown collective {name!r}; choose from {sorted(costs)}")
    if name == "allreduce_recursive_doubling" and p & (p - 1):
        raise ValueError(f"recursive doubling needs a power of two, got p = {p}")
    return float(costs[name])


# --------------------------------------------------------------------------
# Domain decomposition: parallel Jacobi with halo exchange
# --------------------------------------------------------------------------

_TAG_HALO = 200  # + direction


def block_ranges(N: int, parts: int) -> list[tuple[int, int]]:
    """Split 0..N-1 into `parts` contiguous ranges whose sizes differ by <= 1.

    Raises:
        ValueError: unless 1 <= parts <= N.
    """
    if not 1 <= parts <= N:
        raise ValueError(f"need 1 <= parts <= N, got parts = {parts}, N = {N}")
    edges = np.linspace(0, N, parts + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def halo_volume(N: int, px: int, py: int) -> tuple[int, float]:
    """Halo traffic of an N x N grid split into px x py blocks (one ghost layer).

    Returns:
        (bytes, ratio): the bytes the busiest rank sends per sweep (8 per
        boundary value, one message per neighbour), and the
        surface-to-volume ratio of that rank (halo values / own values).
        That rank sends 2N values for strips (py = 1) from px = 3 on,
        whatever p is, and about 4N / sqrt(p) for square blocks from 3 x 3
        on, so blocks win for large p.

    Raises:
        ValueError: unless 1 <= px, py <= N.
    """
    rows, cols = block_ranges(N, px), block_ranges(N, py)
    best = (0, 0.0)
    for i, (r0, r1) in enumerate(rows):
        for j, (c0, c1) in enumerate(cols):
            halo = 0
            halo += (c1 - c0) * ((i > 0) + (i < px - 1))
            halo += (r1 - r0) * ((j > 0) + (j < py - 1))
            ratio = halo / ((r1 - r0) * (c1 - c0))
            best = max(best, (8 * halo, ratio))
    return best


def _grid_neighbors(comm: Comm, px: int, py: int) -> tuple[CartComm, dict[str, int]]:
    """The px x py process grid (non-periodic) and this rank's neighbours.

    up/down are the neighbours along dimension 0 (block row i - 1, i + 1),
    left/right along dimension 1; missing ones (at the domain boundary)
    are left out. Ranks are row-major, rank = i * py + j.
    """
    grid = comm.cart_create((px, py), periods=(False, False))
    up, down = grid.cart_shift(0, 1)
    left, right = grid.cart_shift(1, 1)
    nb = {"up": up, "down": down, "left": left, "right": right}
    return grid, {side: r for side, r in nb.items() if r is not None}


_OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}
_DIR_TAG = {"up": 0, "down": 1, "left": 2, "right": 3}


def _edge(U: NDArray, side: str) -> NDArray:
    """The own boundary values a neighbour on `side` needs (U has ghost layer)."""
    return {
        "up": U[1, 1:-1],
        "down": U[-2, 1:-1],
        "left": U[1:-1, 1],
        "right": U[1:-1, -2],
    }[side]


def _set_ghost(U: NDArray, side: str, values: NDArray) -> None:
    if side == "up":
        U[0, 1:-1] = values
    elif side == "down":
        U[-1, 1:-1] = values
    elif side == "left":
        U[1:-1, 0] = values
    else:
        U[1:-1, -1] = values


def _post_halo(comm: Comm, U: NDArray, nb: dict[str, int]) -> Collective:
    """Post all halo sends and receives; returns the list of requests."""
    reqs = []
    for side, peer in nb.items():
        # the message travelling *towards* side carries the tag of that side
        s = yield comm.isend(peer, _edge(U, side), _TAG_HALO + _DIR_TAG[side])
        r = yield comm.irecv(peer, _TAG_HALO + _DIR_TAG[_OPPOSITE[side]])
        reqs.append((side, s, r))
    return reqs


def _finish_halo(U: NDArray, reqs: list) -> Collective:
    if reqs:
        flat = tuple(q for _, s, r in reqs for q in (s, r))
        payloads = yield Wait(flat)
        for k, (side, _, _) in enumerate(reqs):
            _set_ghost(U, side, payloads[2 * k + 1])
    return None


# A u: 1 multiplication, 4 subtractions, 1 scaling; residual; R / d; update
_FLOPS_PER_POINT = 9


def _jacobi_rank(
    comm: Comm, F: NDArray, U0: NDArray, sweeps: int, px: int, py: int, overlap: bool
) -> Collective:
    N = F.shape[0]
    grid, nb = _grid_neighbors(comm, px, py)
    bi, bj = grid.cart_coords()
    (r0, r1), (c0, c1) = block_ranges(N, px)[bi], block_ranges(N, py)[bj]
    h2 = (1.0 / (N + 1)) ** 2
    U = np.zeros((r1 - r0 + 2, c1 - c0 + 2))
    U[1:-1, 1:-1] = U0[r0:r1, c0:c1]
    B = F[r0:r1, c0:c1]
    d = 4.0 / h2 + 0.0
    n_own = (r1 - r0) * (c1 - c0)
    n_inner = max(r1 - r0 - 2, 0) * max(c1 - c0 - 2, 0)
    for _ in range(sweeps):
        reqs = yield from _post_halo(grid, U, nb)
        if overlap:
            # points that need no ghost value can be updated while waiting
            yield Compute(_FLOPS_PER_POINT * n_inner, "interior")
            yield from _finish_halo(U, reqs)
            yield Compute(_FLOPS_PER_POINT * (n_own - n_inner), "boundary")
        else:
            yield from _finish_halo(U, reqs)
            yield Compute(_FLOPS_PER_POINT * n_own, "sweep")
        # exactly the operations of iterative.jacobi on Poisson2D (shift 0)
        X = U[1:-1, 1:-1]
        AU = 4 * X - U[:-2, 1:-1] - U[2:, 1:-1] - U[1:-1, :-2] - U[1:-1, 2:]
        R = B - (AU / h2 + 0.0 * X)
        U[1:-1, 1:-1] = X + R / d
    return (r0, r1, c0, c1, U[1:-1, 1:-1].copy())


def parallel_jacobi_2d(
    f: ArrayLike,
    sweeps: int,
    px: int,
    py: int,
    u0: ArrayLike | None = None,
    overlap: bool = False,
    alpha: float = 1e-6,
    beta: float = 1e-9,
    gamma: float = 1e-9,
) -> tuple[NDArray[np.float64], SPMDResult]:
    """Jacobi sweeps for the 2D Poisson problem on px x py simulated ranks.

    The N x N grid (f is the right-hand side b of iterative.Poisson2D, flat
    or N x N) is cut into px x py blocks, one per rank of a non-periodic
    px x py Cartesian communicator (comm.cart_create; block (i, j) is rank
    i * py + j, its neighbours come from cart_shift). Every rank stores its
    block plus one ghost layer; before each sweep it sends its boundary
    values to its up to four neighbours and receives theirs (halo exchange).
    The update is the same arithmetic as iterative.jacobi, so the result is
    *bitwise* identical to the serial run.

    With overlap=True each rank posts the halo messages, updates the points
    that do not touch a ghost value while the messages travel, and only then
    waits: communication is hidden behind computation (the numbers are the
    same, only the timeline changes).

    Returns:
        (u, result): the iterate after `sweeps` sweeps (flat, length N^2) and
        the simulation result (timeline, messages, model time).

    Raises:
        ValueError: if f is not N x N, sweeps < 0, or the process grid does
            not fit the grid.

    Cost: sweeps * 4 messages per interior rank; model time per sweep in
    jacobi_sweep_time.
    """
    F = np.asarray(f, dtype=np.float64)
    N = int(round(np.sqrt(F.size)))
    if N * N != F.size or N < 1:
        raise ValueError("f must hold N x N values")
    F = F.reshape(N, N)
    U0 = np.zeros((N, N)) if u0 is None else np.asarray(u0, float).reshape(N, N)
    if sweeps < 0:
        raise ValueError(f"sweeps must be >= 0, got {sweeps}")
    block_ranges(N, px), block_ranges(N, py)  # validate
    res = run_spmd(
        _jacobi_rank, px * py, F, U0, sweeps, px, py, overlap,
        alpha=alpha, beta=beta, gamma=gamma,
    )  # fmt: skip
    U = np.empty((N, N))
    for r0, r1, c0, c1, block in res.values:
        U[r0:r1, c0:c1] = block
    return U.ravel(), res


def jacobi_sweep_time(
    N: int,
    px: int,
    py: int,
    alpha: float,
    beta: float,
    gamma: float,
    overlap: bool = False,
) -> float:
    """Model time of one parallel Jacobi sweep (exact for the simulator when
    px and py divide N and every block has at least 3 x 3 points).

    All halo messages of a rank travel at the same time, so the exchange
    costs one message time, alpha + 8 m beta, for the longest edge m. The
    update costs 9 flops per point:

        blocking:  alpha + 8 m beta + 9 (N^2 / p) gamma
        overlap:   max(alpha + 8 m beta, 9 n_inner gamma) + 9 n_edge gamma

    with n_inner = (a - 2)(b - 2) the points of an a x b block that are at
    least one cell away from its edge (they never need a ghost value).
    """
    if px * py == 1:
        return _FLOPS_PER_POINT * N * N * gamma
    a, b = N / px, N / py
    m = max(b if px > 1 else 0, a if py > 1 else 0)
    t_msg = alpha + 8 * m * beta
    if not overlap:
        return t_msg + _FLOPS_PER_POINT * a * b * gamma
    inner = max(a - 2, 0) * max(b - 2, 0)
    return (
        max(t_msg, _FLOPS_PER_POINT * inner * gamma)
        + _FLOPS_PER_POINT * (a * b - inner) * gamma
    )


# --------------------------------------------------------------------------
# Parallel CG: halo exchange for A p, an allreduce for every dot product
# --------------------------------------------------------------------------


def _cg_rank(
    comm: Comm,
    F: NDArray,
    iterations: int,
    px: int,
    py: int,
    allreduce: Callable,
) -> Collective:
    N = F.shape[0]
    comm, nb = _grid_neighbors(comm, px, py)
    bi, bj = comm.cart_coords()
    (r0, r1), (c0, c1) = block_ranges(N, px)[bi], block_ranges(N, py)[bj]
    h2 = (1.0 / (N + 1)) ** 2
    n_own = (r1 - r0) * (c1 - c0)
    P = np.zeros((r1 - r0 + 2, c1 - c0 + 2))
    b = F[r0:r1, c0:c1].copy()

    def dot(u: NDArray, v: NDArray) -> Collective:
        yield Compute(2 * n_own, "dot")
        s = yield from allreduce(comm, np.array([float(np.sum(u * v))]))
        return float(s[0])

    def apply_A(V: NDArray) -> Collective:
        P[1:-1, 1:-1] = V
        reqs = yield from _post_halo(comm, P, nb)
        yield from _finish_halo(P, reqs)
        yield Compute(6 * n_own, "matvec")
        X = P[1:-1, 1:-1]
        return (4 * X - P[:-2, 1:-1] - P[2:, 1:-1] - P[1:-1, :-2] - P[1:-1, 2:]) / h2

    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    bb = yield from dot(b, b)
    nb_norm = np.sqrt(bb)
    rr = bb
    residuals = [np.sqrt(rr) / nb_norm if nb_norm > 0 else 0.0]
    for k in range(iterations):
        if rr == 0.0:  # solved exactly; rr is the same on every rank
            residuals += [0.0] * (iterations - k)
            break
        Ap = yield from apply_A(p)
        pAp = yield from dot(p, Ap)
        alpha = rr / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rr_new = yield from dot(r, r)
        yield Compute(6 * n_own, "axpy")
        p = r + (rr_new / rr) * p
        rr = rr_new
        residuals.append(np.sqrt(rr) / nb_norm)
    return (r0, r1, c0, c1, x, residuals)


def parallel_cg_poisson(
    f: ArrayLike,
    iterations: int,
    px: int,
    py: int = 1,
    allreduce: str = "recursive_doubling",
    alpha: float = 1e-6,
    beta: float = 1e-9,
    gamma: float = 1e-9,
) -> tuple[NDArray[np.float64], NDArray[np.float64], SPMDResult]:
    """CG for the 2D Poisson problem (iterative.Poisson2D, x0 = 0) on px x py ranks.

    Every iteration does one matrix-vector product (a halo exchange, as in
    parallel_jacobi_2d) and two dot products. A dot product is a local sum
    plus an allreduce of one number: a global synchronisation that costs
    log2 p latencies however small the problem per rank is. That is why CG
    stops scaling long before Jacobi does, and why communication-avoiding
    and pipelined CG variants exist (chapter 3.5, hpc_linalg).

    Args:
        allreduce: "recursive_doubling" (p a power of two), "reduce_bcast"
            or "ring".

    Returns:
        (x, residuals, result): the iterate (flat), the relative residual
        history (length iterations + 1) and the simulation result. The
        iterates agree with iterative.cg up to rounding (the dot products
        are summed in another order).

    Raises:
        ValueError: on an unknown allreduce or bad grid sizes.
    """
    algorithms = {
        "recursive_doubling": allreduce_recursive_doubling,
        "reduce_bcast": allreduce_reduce_bcast,
        "ring": allreduce_ring,
    }
    if allreduce not in algorithms:
        raise ValueError(f"allreduce must be one of {sorted(algorithms)}")
    F = np.asarray(f, dtype=np.float64)
    N = int(round(np.sqrt(F.size)))
    if N * N != F.size:
        raise ValueError("f must hold N x N values")
    F = F.reshape(N, N)
    block_ranges(N, px), block_ranges(N, py)
    res = run_spmd(
        _cg_rank, px * py, F, iterations, px, py, algorithms[allreduce],
        alpha=alpha, beta=beta, gamma=gamma,
    )  # fmt: skip
    X = np.empty((N, N))
    for r0, r1, c0, c1, block, _ in res.values:
        X[r0:r1, c0:c1] = block
    return X.ravel(), np.array(res.values[0][5]), res


# --------------------------------------------------------------------------
# Prefix sums
# --------------------------------------------------------------------------


def blelloch_scan(x: ArrayLike) -> tuple[NDArray[np.float64], list[NDArray]]:
    """Exclusive prefix sum by Blelloch's work-efficient up-sweep / down-sweep.

    Up-sweep: a binary tree of partial sums is built in place (level d adds
    pairs 2^d apart). Down-sweep: the root is set to 0 and every node passes
    its value to its left child and value + left sum to its right child.
    2 log2 n levels, each fully parallel, with 2 (n - 1) additions in total:
    about twice the work of the serial loop, still O(n), but depth O(log n).

    Returns:
        (scan, levels): the exclusive scan (scan[i] = x[0] + ... + x[i-1])
        and the array after every level, for pictures.

    Raises:
        ValueError: unless len(x) is a power of two.
    """
    a = np.array(x, dtype=np.float64).ravel()
    n = len(a)
    if n == 0 or n & (n - 1):
        raise ValueError(f"length must be a power of two, got {n}")
    levels = [a.copy()]
    d = 1
    while d < n:  # up-sweep
        a[2 * d - 1 :: 2 * d] += a[d - 1 :: 2 * d]
        levels.append(a.copy())
        d *= 2
    a[-1] = 0.0
    d = n // 2
    while d >= 1:  # down-sweep
        left = a[d - 1 :: 2 * d].copy()
        a[d - 1 :: 2 * d] = a[2 * d - 1 :: 2 * d]
        a[2 * d - 1 :: 2 * d] += left
        levels.append(a.copy())
        d //= 2
    return a, levels


def _scan_rank(comm: Comm, x: NDArray) -> Collective:
    lo, hi = block_ranges(len(x), comm.size)[comm.rank]
    local = np.cumsum(x[lo:hi])
    yield Compute(hi - lo, "local scan")
    # scan of the block sums over the ranks (Hillis-Steele): incl holds the
    # sum of the blocks so far, offset the same without the own block
    incl = float(local[-1])
    offset = 0.0
    k = 1
    while k < comm.size:
        dst = comm.rank + k if comm.rank + k < comm.size else None
        src = comm.rank - k if comm.rank - k >= 0 else None
        reqs = []
        if dst is not None:
            reqs.append((yield comm.isend(dst, incl, 300 + k)))
        recv = (yield comm.irecv(src, 300 + k)) if src is not None else None
        if recv is not None:
            reqs.append(recv)
        out = (yield Wait(tuple(reqs))) if reqs else ()
        if recv is not None:
            offset = out[-1] + offset
            incl = out[-1] + incl
            yield Compute(2, "add")
        k *= 2
    yield Compute(hi - lo, "add offset")
    return local + offset


def parallel_prefix_sum(
    x: ArrayLike, p: int, alpha: float = 1e-6, beta: float = 1e-9, gamma: float = 1e-9
) -> tuple[NDArray[np.float64], SPMDResult]:
    """Inclusive prefix sum of x on p simulated ranks.

    Each rank scans its block (n/p additions), the ranks scan their block
    totals in ceil(log2 p) message rounds, and each rank adds the sum of
    all blocks before it. Time about 2 (n/p) gamma + log2 p (alpha + 8 beta):
    the dependency chain of the serial loop has become a tree.

    Raises:
        ValueError: unless 1 <= p <= len(x).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    block_ranges(len(x), p)
    res = run_spmd(_scan_rank, p, x, alpha=alpha, beta=beta, gamma=gamma)
    return np.concatenate(res.values), res


# --------------------------------------------------------------------------
# Data dependences of loop nests
# --------------------------------------------------------------------------


def _lex_sign(v: Sequence[int]) -> int:
    for c in v:
        if c != 0:
            return 1 if c > 0 else -1
    return 0


def uniform_dependences(
    writes: Sequence[Sequence[int]], reads: Sequence[Sequence[int]]
) -> list[tuple[str, tuple[int, ...]]]:
    """Dependences of a loop nest whose statement writes and reads one array
    at offsets of the loop indices, like  a[i][j] = a[i-1][j+1] + a[i][j-1].

    writes/reads hold the offset vectors: [(0, 0)] and [(-1, 1), (0, -1)]
    for the example. The element written in iteration I is read in
    iteration I' with I' + r = I + w, so the distance is d = w - r:

        d lexicographically positive  ->  flow dependence (read after write)
        d negative                    ->  anti dependence (write after read),
                                          reported with distance -d
        d = 0                         ->  inside one iteration, no constraint

    Two writes give output dependences in the same way.

    Returns:
        (kind, distance) pairs with lexicographically positive distances,
        without duplicates, sorted.
    """
    found = set()

    def add(kind_pos: str, kind_neg: str, d: tuple[int, ...]) -> None:
        s = _lex_sign(d)
        if s > 0:
            found.add((kind_pos, d))
        elif s < 0:
            found.add((kind_neg, tuple(-c for c in d)))

    dims = {len(v) for v in [*writes, *reads]}
    if len(dims) > 1:
        raise ValueError("all offset vectors must have the same length")
    for w in writes:
        for r in reads:
            add("flow", "anti", tuple(int(a - b) for a, b in zip(w, r, strict=True)))
        for w2 in writes:
            if w2 is not w:
                d = tuple(int(a - b) for a, b in zip(w, w2, strict=True))
                if _lex_sign(d) > 0:
                    found.add(("output", d))
    return sorted(found)


def carried_level(distance: Sequence[int]) -> int | None:
    """The loop (0 = outermost) that carries a dependence: its first non-zero."""
    for k, c in enumerate(distance):
        if c != 0:
            return k
    return None


def parallel_levels(distances: Sequence[Sequence[int]], depth: int) -> list[bool]:
    """Which loops of a nest of the given depth may run in parallel.

    Loop k may be parallel (all its iterations at the same time, outer loops
    fixed) iff it carries none of the dependences. An inner loop is free
    when every dependence is carried further out.
    """
    carried = {carried_level(d) for d in distances}
    return [k not in carried for k in range(depth)]


def interchange_legal(distances: Sequence[Sequence[int]], perm: Sequence[int]) -> bool:
    """Whether reordering the loops by perm keeps every dependence.

    perm lists the old loop indices from outermost to innermost, e.g. (1, 0)
    swaps a double loop. A reordering is legal iff every permuted distance
    vector stays lexicographically positive. Then every pair of dependent
    accesses keeps its order: no value is read before it is written,
    overwritten before it is read, or overwritten by an older one.
    """
    if sorted(perm) != list(range(len(perm))):
        raise ValueError(f"perm must be a permutation of 0..{len(perm) - 1}")
    return all(_lex_sign([d[k] for k in perm]) >= 0 for d in distances)


def gcd_test(a: int, b: int, c: int, d: int) -> bool:
    """Whether x[a*i + b] (write) and x[c*j + d] (read) can touch the same
    element for some integers i, j: only if gcd(a, c) divides d - b.

    False proves independence; True only means "maybe" (the test ignores
    the loop bounds).
    """
    g = gcd(a, c)
    if g == 0:
        return b == d
    return (d - b) % g == 0
