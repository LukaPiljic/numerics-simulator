"""Chapter 3.4: a simulated MPI, with communicators, process grids and RMA.

A distributed-memory program is p copies of the same code (SPMD), each with
its own memory, that cooperate only by sending messages. This module runs
such programs in a deterministic simulator in plain Python. Every rank is a
generator that yields operations (send, receive, compute); the scheduler
matches messages and advances one virtual clock per rank with the
latency-bandwidth (alpha-beta) cost model

    a message of m bytes takes   alpha + m * beta   seconds,
    a computation of k flops     k * gamma          seconds.

Real MPI programs rarely talk to "everybody". A matrix on a q x q process
grid reduces along its rows and broadcasts along its columns; a stencil code
only talks to the neighbours in its process grid. MPI expresses this with
communicators: a group of ranks with its own numbering 0..size-1 and its own
message space, so that a reduction over a row never sees the messages of a
column. The Comm below has the same structure:

    row = yield from comm.split(color=i, key=j)   # a sub-communicator
    grid = comm.cart_create((px, py), periods=(True, False))
    up, down = grid.cart_shift(0, 1)              # neighbours in the grid

and the collectives of chapter 3.4 (parallel.allreduce_ring, ...) work on any
of them. alltoall (every rank sends one block to every other rank) is the
communication pattern of a distributed transpose or FFT; scatter and gather
move blocks between a root and everybody. One-sided communication (RMA)
lets a rank write into, or read from, another rank's memory window without
the target taking part, until both meet at a fence.

Contents:
    operations          Send, Recv, Isend, Irecv, Wait, Sendrecv, Compute,
                        Request
    communicators       Comm (send/recv/isend/irecv/wait/sendrecv/compute,
                        split, cart_create, alltoall, scatter, gather,
                        win_create), CartComm (cart_coords, cart_rank,
                        cart_shift, cart_sub), dims_create
    collectives         alltoall_pairwise, scatter_binomial,
                        gather_binomial, alltoall_schedule
    one-sided           Window (put, accumulate, get, fence), GetHandle
    scheduler           run_spmd, SPMDResult, Event, DeadlockError

Conventions:
    - A program is a function program(comm, *args) that returns a generator.
      It yields operations and gets their results back:
          x = yield comm.recv(0)          # blocking receive
          yield comm.send(1, x)           # blocking send
          y = yield from comm.alltoall(blocks)
      and its return value is the rank's result. Collective methods
      (split, alltoall, scatter, gather, Window.fence) are generators: use
      them with ``yield from``. cart_create, cart_sub and win_create need no
      messages and are plain calls.
    - Sends are synchronous (like MPI_Ssend): a blocking send completes only
      when the matching receive is posted, so deadlocks are deterministic.
      Isend/Irecv/Wait and Sendrecv are the ways around it.
    - Messages are matched by (source, destination, tag, communicator) in
      order (FIFO). There is no "any source".
    - A transfer starts when both sides have posted, at max(t_send, t_recv),
      and ends alpha + bytes * beta later. Every rank can send and receive
      any number of messages at the same time (no link contention, full
      duplex): the model behind the classical cost formulas.
    - Ranks inside a communicator are local (0..size-1); the scheduler, the
      Requests and the timeline use the global ("world") ranks.
    - Message data is copied when it is sent; ranks never share arrays. A
      window is the rank's own array; puts and gets travel as messages at
      the fence.
    - Times are in seconds; message sizes in bytes (float64: 8 per number).
"""

from collections import deque
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from math import prod

import numpy as np
from numpy.typing import ArrayLike, NDArray

Collective = Generator[object, object, object]
Context = tuple  # communicator id: () for the world, nested tuples below it

# --------------------------------------------------------------------------
# Operations
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Send:
    """Blocking synchronous send of data to (global) rank dst."""

    dst: int
    data: object
    tag: int = 0
    context: Context = ()


@dataclass(frozen=True, eq=False)
class Recv:
    """Blocking receive from (global) rank src; the yield returns the data."""

    src: int
    tag: int = 0
    context: Context = ()


@dataclass(frozen=True, eq=False)
class Isend:
    """Non-blocking send; the yield returns a Request at once."""

    dst: int
    data: object
    tag: int = 0
    context: Context = ()


@dataclass(frozen=True, eq=False)
class Irecv:
    """Non-blocking receive; the yield returns a Request at once."""

    src: int
    tag: int = 0
    context: Context = ()


@dataclass(frozen=True, eq=False)
class Wait:
    """Block until the request(s) completed. Returns the received data of a
    receive request (None for a send), a tuple for several requests."""

    requests: "Request | tuple[Request, ...]"


@dataclass(frozen=True, eq=False)
class Sendrecv:
    """Send to dst and receive from src at the same time (deadlock-free
    exchange, like MPI_Sendrecv). Returns the received data."""

    dst: int
    data: object
    src: int
    sendtag: int = 0
    recvtag: int = 0
    context: Context = ()


@dataclass(frozen=True, eq=False)
class Compute:
    """Local work of `flops` floating-point operations (takes flops * gamma)."""

    flops: float
    label: str = "compute"


@dataclass(eq=False)
class Request:
    """Handle of a posted Isend/Irecv (filled in by the scheduler)."""

    kind: str  # "send" or "recv"
    rank: int
    peer: int
    tag: int
    post_time: float
    nbytes: int = 0
    payload: object = None
    done: bool = False
    start_time: float = 0.0
    end_time: float = 0.0


@dataclass(frozen=True)
class Event:
    """One bar of a rank's timeline: kind is 'compute', 'comm' or 'idle'."""

    rank: int
    kind: str
    start: float
    end: float
    label: str = ""


@dataclass(frozen=True, eq=False)
class SPMDResult:
    """Outcome of run_spmd.

    Attributes:
        values: return value of every rank's program.
        finish: virtual time at which each rank finished.
        events: the timeline (compute, comm and idle intervals).
        messages: number of messages sent.
        bytes_sent: total payload bytes.
    """

    values: list
    finish: NDArray[np.float64]
    events: list[Event]
    messages: int
    bytes_sent: int

    @property
    def time(self) -> float:
        """Parallel run time: when the last rank finished."""
        return float(self.finish.max()) if len(self.finish) else 0.0

    def time_by_kind(self) -> dict[str, NDArray[np.float64]]:
        """Per rank, the total time spent in compute, comm and idle."""
        p = len(self.finish)
        out = {k: np.zeros(p) for k in ("compute", "comm", "idle")}
        for e in self.events:
            out[e.kind][e.rank] += e.end - e.start
        return out


class DeadlockError(RuntimeError):
    """Every unfinished rank waits for a message that nobody will send."""


# message tags of the collectives in this module (parallel.py uses 101-105,
# 200+ and 300+); communicators keep them apart from user messages anyway
_TAG_ALLTOALL, _TAG_SCATTER, _TAG_GATHER = 110, 111, 112
_TAG_SPLIT, _TAG_RMA, _TAG_RMA_REPLY = 113, 114, 115


# --------------------------------------------------------------------------
# Communicators
# --------------------------------------------------------------------------


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class Comm:
    """What a rank knows about its communicator; also builds the operations.

    Attributes:
        rank: this rank's number inside the communicator (0..size-1).
        size: number of ranks in the communicator.
        group: the global rank of every member (None: the world, 0..size-1).
        context: identifies the communicator, so that messages of different
            communicators never match (() for the world).

    Peers passed to the operation methods are local ranks; the methods
    translate them to global ranks.
    """

    rank: int
    size: int
    group: tuple[int, ...] | None = None
    context: Context = ()
    _created: list = field(
        default_factory=lambda: [0], repr=False, compare=False, hash=False
    )

    # ---- ranks ------------------------------------------------------------

    def world_rank(self, rank: int | None = None) -> int:
        """Global rank of local `rank` (default: this rank).

        Raises:
            ValueError: if rank is not in 0..size-1.
        """
        r = self.rank if rank is None else self._local(rank)
        return r if self.group is None else self.group[r]

    def _local(self, peer: object) -> int:
        if (
            isinstance(peer, bool)
            or not isinstance(peer, int | np.integer)
            or not 0 <= peer < self.size
        ):
            raise ValueError(
                f"rank {self.rank}: peer {peer!r} is not in 0..{self.size - 1}"
            )
        return int(peer)

    def _peer(self, peer: object) -> int:
        """Local peer -> global rank. The world passes peers on unchecked
        (run_spmd reports bad ones), sub-communicators check them."""
        if self.group is None and not self.context:
            return peer  # type: ignore[return-value]
        return self.world_rank(peer)  # type: ignore[arg-type]

    def _next_context(self, kind: str, *extra: object) -> Context:
        """A new communicator id; every member computes the same one because
        communicators are created collectively, in the same order."""
        self._created[0] += 1
        return self.context + ((kind, self._created[0], *extra),)

    # ---- point-to-point ---------------------------------------------------

    def send(self, dst: int, data: object, tag: int = 0) -> Send:
        return Send(self._peer(dst), data, tag, self.context)

    def recv(self, src: int, tag: int = 0) -> Recv:
        return Recv(self._peer(src), tag, self.context)

    def isend(self, dst: int, data: object, tag: int = 0) -> Isend:
        return Isend(self._peer(dst), data, tag, self.context)

    def irecv(self, src: int, tag: int = 0) -> Irecv:
        return Irecv(self._peer(src), tag, self.context)

    def wait(self, *requests: Request) -> Wait:
        return Wait(requests[0] if len(requests) == 1 else tuple(requests))

    def sendrecv(
        self, dst: int, data: object, src: int, sendtag: int = 0, recvtag: int = 0
    ) -> Sendrecv:
        return Sendrecv(
            self._peer(dst), data, self._peer(src), sendtag, recvtag, self.context
        )

    def compute(self, flops: float, label: str = "compute") -> Compute:
        return Compute(flops, label)

    # ---- new communicators ------------------------------------------------

    def split(self, color: int | None, key: int | None = None) -> Collective:
        """Collective: split into sub-communicators, one per color (MPI_Comm_split).

        Ranks with the same color form a new communicator, numbered in the
        order of (key, old rank). Every rank must call it. Use as
        ``sub = yield from comm.split(color, key)``; a rank with color None
        (MPI_UNDEFINED) gets None.

        Raises:
            ValueError: if color is not None or an integer >= 0, or key is
                not an integer.

        Cost: an allgather of (color, key) on a ring,
        (size - 1) (alpha + 16 beta).
        """
        if color is not None and _check_int(color, "color") < 0:
            raise ValueError(f"color must be None or >= 0, got {color}")
        key = self.rank if key is None else _check_int(key, "key")
        ctx = self._next_context("split")
        pairs = yield from _ring_allgather(
            self, (None if color is None else int(color), key), _TAG_SPLIT
        )
        if color is None:
            return None
        members = sorted((k, r) for r, (c, k) in enumerate(pairs) if c == color)
        local = [r for _, r in members]
        group = tuple(self.world_rank(r) for r in local)
        return Comm(local.index(self.rank), len(group), group, ctx + (int(color),))

    def cart_create(
        self, dims: Sequence[int], periods: Sequence[bool] | None = None
    ) -> "CartComm | None":
        """A Cartesian process grid on the first prod(dims) ranks (MPI_Cart_create).

        Ranks are numbered row-major (the last coordinate runs fastest) and
        not reordered, so on a px x py grid rank = i * py + j. Every rank
        must call it with the same arguments; ranks beyond prod(dims) get
        None. No messages are needed.

        Raises:
            ValueError: if a dimension is < 1, prod(dims) > size, or periods
                has another length than dims.
        """
        dims_t = tuple(_check_int(d, "dims") for d in dims)
        if not dims_t or min(dims_t) < 1:
            raise ValueError(f"dims must be positive integers, got {dims}")
        if prod(dims_t) > self.size:
            raise ValueError(
                f"dims {dims_t} need {prod(dims_t)} ranks, the communicator "
                f"has {self.size}"
            )
        periods_t = (
            (False,) * len(dims_t) if periods is None else tuple(map(bool, periods))
        )
        if len(periods_t) != len(dims_t):
            raise ValueError("periods must have one entry per dimension")
        ctx = self._next_context("cart")
        n = prod(dims_t)
        if self.rank >= n:
            return None
        group = tuple(self.world_rank(r) for r in range(n))
        return CartComm(self.rank, n, group, ctx, dims=dims_t, periods=periods_t)

    # ---- collectives ------------------------------------------------------

    def alltoall(self, blocks: Sequence[object]) -> Collective:
        """Collective: send blocks[j] to rank j, return what each rank sent here.

        Use as ``got = yield from comm.alltoall(blocks)``; see
        alltoall_pairwise.
        """
        return alltoall_pairwise(self, blocks)

    def scatter(self, blocks: Sequence[object] | None, root: int = 0) -> Collective:
        """Collective: rank j gets blocks[j] of root (see scatter_binomial)."""
        return _scatter(self, blocks, root)

    def gather(self, block: object, root: int = 0) -> Collective:
        """Collective: root gets the list of all blocks (see gather_binomial)."""
        return _gather(self, block, root)

    # ---- one-sided --------------------------------------------------------

    def win_create(self, memory: ArrayLike) -> "Window":
        """Expose a copy of `memory` (flattened, float64) as an RMA window.

        Every rank must call it (the windows of all ranks belong together);
        no messages are needed. Puts and gets of the other ranks reach this
        rank's window at the next ``yield from win.fence()``.

        Raises:
            ValueError: if memory is empty.
        """
        mem = np.array(memory, dtype=np.float64).ravel()
        if mem.size == 0:
            raise ValueError("memory must hold at least one value")
        ctx = self._next_context("win")
        sub = Comm(self.rank, self.size, self.group, ctx)
        return Window(sub, mem)


@dataclass(frozen=True)
class CartComm(Comm):
    """A communicator with a Cartesian process grid (see Comm.cart_create).

    Attributes:
        dims: number of ranks along every grid dimension.
        periods: whether each dimension wraps around (a torus).
    """

    dims: tuple[int, ...] = ()
    periods: tuple[bool, ...] = ()

    def cart_coords(self, rank: int | None = None) -> tuple[int, ...]:
        """Grid coordinates of local `rank` (default: this rank), row-major.

        Raises:
            ValueError: if rank is not in 0..size-1.
        """
        r = self.rank if rank is None else self._local(rank)
        return tuple(int(c) for c in np.unravel_index(r, self.dims))

    def cart_rank(self, coords: Sequence[int]) -> int | None:
        """Local rank at `coords`. Periodic dimensions wrap; outside a
        non-periodic dimension the answer is None (MPI_PROC_NULL).

        Raises:
            ValueError: if coords has the wrong length.
        """
        if len(coords) != len(self.dims):
            raise ValueError(f"coords must have {len(self.dims)} entries")
        c = []
        for x, d, per in zip(coords, self.dims, self.periods, strict=True):
            x = _check_int(x, "coords")
            if per:
                x %= d
            elif not 0 <= x < d:
                return None
            c.append(x)
        return int(np.ravel_multi_index(tuple(c), self.dims))

    def cart_shift(
        self, direction: int, disp: int = 1
    ) -> tuple[int | None, int | None]:
        """(source, dest) of a shift by `disp` along `direction` (MPI_Cart_shift).

        dest is the rank disp steps ahead, source the rank disp steps behind:
        in a shift everybody sends to dest and receives from source. Off the
        edge of a non-periodic dimension the neighbour is None.

        Raises:
            ValueError: if direction is not a dimension of the grid.
        """
        direction = _check_int(direction, "direction")
        if not 0 <= direction < len(self.dims):
            raise ValueError(f"direction must be in 0..{len(self.dims) - 1}")
        disp = _check_int(disp, "disp")
        c = list(self.cart_coords())
        ahead, behind = c.copy(), c.copy()
        ahead[direction] += disp
        behind[direction] -= disp
        return self.cart_rank(behind), self.cart_rank(ahead)

    def cart_sub(self, remain: Sequence[bool]) -> "CartComm":
        """Keep the dimensions with remain[d] True (MPI_Cart_sub).

        On a px x py grid, cart_sub((False, True)) is this rank's row (the
        py ranks with the same i), cart_sub((True, False)) its column. Every
        rank must call it; no messages are needed.

        Raises:
            ValueError: if remain has the wrong length.
        """
        remain_t = tuple(map(bool, remain))
        if len(remain_t) != len(self.dims):
            raise ValueError(f"remain must have {len(self.dims)} entries")
        coords = self.cart_coords()
        fixed = tuple(c for c, k in zip(coords, remain_t, strict=True) if not k)
        ctx = self._next_context("sub", remain_t) + (fixed,)
        dims = tuple(d for d, k in zip(self.dims, remain_t, strict=True) if k) or (1,)
        periods = tuple(
            p for p, k in zip(self.periods, remain_t, strict=True) if k
        ) or (False,)
        members = [
            r
            for r in range(self.size)
            if all(
                c == x
                for c, x, k in zip(self.cart_coords(r), coords, remain_t, strict=True)
                if not k
            )
        ]
        group = tuple(self.world_rank(r) for r in members)
        return CartComm(
            members.index(self.rank), len(group), group, ctx, dims=dims, periods=periods
        )


def dims_create(p: int, ndims: int) -> tuple[int, ...]:
    """The most balanced grid of p ranks in ndims dimensions (like MPI_Dims_create).

    Among all ways to write p as a product of ndims factors it picks the one
    in decreasing order that is lexicographically smallest, i.e. with the
    smallest largest dimension (12, 2 -> (4, 3); 360, 3 -> (9, 8, 5)).
    On a square or cubic domain balanced grids have the shortest subdomain
    boundaries, so the least halo traffic; on an elongated domain more ranks
    along its long side can be better.

    Raises:
        ValueError: if p < 1 or ndims < 1.
    """
    p, ndims = _check_int(p, "p"), _check_int(ndims, "ndims")
    if p < 1 or ndims < 1:
        raise ValueError("p and ndims must be >= 1")

    def best(n: int, k: int, cap: int) -> tuple[int, ...] | None:
        # factorisations of n into k factors, each <= cap, decreasing
        if k == 1:
            return (n,) if n <= cap else None
        for d in range(1, min(n, cap) + 1):
            if n % d == 0 and d**k >= n:  # the largest factor is >= n^(1/k)
                rest = best(n // d, k - 1, d)
                if rest is not None:
                    return (d, *rest)  # smallest feasible largest factor first
        return None

    return best(p, ndims, p)  # type: ignore[return-value]


# --------------------------------------------------------------------------
# Collectives (generator functions: use with `yield from` inside a program)
# --------------------------------------------------------------------------


def _ring_allgather(comm: Comm, item: object, tag: int) -> Collective:
    """Everybody's item, in rank order, by p - 1 ring steps."""
    p, rank = comm.size, comm.rank
    items: list = [None] * p
    items[rank] = item
    right, left = (rank + 1) % p, (rank - 1) % p
    for s in range(p - 1):
        send_idx, recv_idx = (rank - s) % p, (rank - s - 1) % p
        items[recv_idx] = yield comm.sendrecv(right, items[send_idx], left, tag, tag)
    return items


def alltoall_schedule(p: int) -> list[list[tuple[int, int]]]:
    """The pairwise-exchange schedule of alltoall: in step k = 1..p-1 rank r
    sends to (r + k) mod p and receives from (r - k) mod p.

    Returns:
        schedule[k - 1][r] = (dest, source) of rank r in step k. Every rank
        sends and receives exactly once per step, and over the p - 1 steps
        every ordered pair (r, j), r != j, appears once.

    Raises:
        ValueError: if p < 1.
    """
    p = _check_int(p, "p")
    if p < 1:
        raise ValueError(f"p must be at least 1, got {p}")
    return [[((r + k) % p, (r - k) % p) for r in range(p)] for k in range(1, p)]


def _as_blocks(data: object, p: int, name: str) -> list:
    """A sequence of p blocks; a flat array is cut into p chunks."""
    if data is None:
        raise ValueError(f"{name} must hold {p} blocks, got None")
    if isinstance(data, np.ndarray) and data.ndim == 1:
        return np.array_split(data, p)
    if isinstance(data, list | tuple | np.ndarray) and len(data) == p:
        return list(data)
    if isinstance(data, list | tuple | np.ndarray):
        raise ValueError(f"{name} must hold one block per rank ({p}), got {len(data)}")
    return np.array_split(np.asarray(data, dtype=np.float64).ravel(), p)


def alltoall_pairwise(comm: Comm, data: object) -> Collective:
    """Alltoall by pairwise exchange: rank r sends block j to rank j.

    data is a sequence of p blocks (any objects, arrays usually), or a flat
    array that is cut into p chunks. Returns the list `got` with got[j] =
    block r of rank j: viewed as a p x p matrix of blocks, alltoall is a
    transpose. The p - 1 steps follow alltoall_schedule, one Sendrecv each,
    so no step can deadlock; the own block is copied without a message.

    Raises:
        ValueError: if data does not hold p blocks.

    Cost: (p - 1) (alpha + m beta) for blocks of m bytes; every rank sends
    (p - 1) / p of its data. Latency grows linearly in p, the price of
    sending every byte only once (a Bruck-style algorithm needs log2 p
    steps but forwards data several times).
    """
    p, rank = comm.size, comm.rank
    blocks = _as_blocks(data, p, "data")
    got: list = [None] * p
    got[rank] = _copy(blocks[rank])
    for k in range(1, p):
        dst, src = (rank + k) % p, (rank - k) % p
        got[src] = yield comm.sendrecv(
            dst, blocks[dst], src, _TAG_ALLTOALL, _TAG_ALLTOALL
        )
    return got


def scatter_binomial(comm: Comm, data: object, root: int = 0) -> Collective:
    """Scatter along a binomial tree: rank j gets block j of root's data.

    data (read on root only) is a sequence of p blocks or a flat array cut
    into p chunks. In each round a rank that holds the blocks of a subtree
    hands the upper half of them to the rank `mask` places further on.

    Raises:
        ValueError: if root is not a rank or data does not hold p blocks.

    Cost: ceil(log2 p) alpha + (p - 1) m beta for blocks of m bytes (root
    sends every block except its own once; the subtrees finish no later).
    """
    return _scatter(comm, data, root)


def _scatter(comm: Comm, data: object, root: int) -> Collective:
    p = comm.size
    root = comm._local(root)
    r = (comm.rank - root) % p
    chunk: list = []
    if r == 0:
        blocks = _as_blocks(data, p, "data")
        chunk = [blocks[(i + root) % p] for i in range(p)]  # relative order
    mask = 1
    while mask < p:
        if r & mask:
            chunk = yield comm.recv((r - mask + root) % p, _TAG_SCATTER)
            break
        mask <<= 1
    mask >>= 1
    while mask > 0:
        if r + mask < p:
            yield comm.send((r + mask + root) % p, chunk[mask:], _TAG_SCATTER)
            chunk = chunk[:mask]
        mask >>= 1
    return _copy(chunk[0])


def gather_binomial(comm: Comm, block: object, root: int = 0) -> Collective:
    """Gather along a binomial tree: root gets [block of rank 0, ..., p - 1].

    The mirror image of scatter_binomial: in round k the ranks with bit k
    set send everything they collected 2^k places down. Returns the list on
    root, None elsewhere.

    Raises:
        ValueError: if root is not a rank.

    Cost: ceil(log2 p) alpha + (p - 1) m beta for blocks of m bytes.
    """
    return _gather(comm, block, root)


def _gather(comm: Comm, block: object, root: int) -> Collective:
    p = comm.size
    root = comm._local(root)
    r = (comm.rank - root) % p
    chunk = [_copy(block)]
    mask = 1
    while mask < p:
        if r & mask:
            yield comm.send((r - mask + root) % p, chunk, _TAG_GATHER)
            return None
        if r + mask < p:
            chunk = chunk + (yield comm.recv((r + mask + root) % p, _TAG_GATHER))
        mask <<= 1
    return [chunk[(i - root) % p] for i in range(p)]


# --------------------------------------------------------------------------
# One-sided communication: windows with active-target (fence) synchronisation
# --------------------------------------------------------------------------

_PUT, _ACC, _GET = 0, 1, 2


@dataclass(eq=False)
class GetHandle:
    """Result of Window.get; `data` is filled in by the next fence."""

    target: int
    offset: int
    count: int
    data: NDArray[np.float64] | None = None

    @property
    def done(self) -> bool:
        return self.data is not None


@dataclass(eq=False)
class Window:
    """This rank's part of an RMA window (see Comm.win_create).

    `memory` is the rank's own exposed array; it may read and write it
    directly between fences. put, accumulate and get on any rank only queue
    the access. ``yield from win.fence()`` (collective, MPI_Win_fence) ends
    the epoch: every target first answers the gets with its memory as it is
    at the fence, then applies the puts and accumulates in the order of the
    origin ranks (and, per origin, the order they were issued). MPI leaves
    a put and a get of the same location in one epoch undefined; here the
    get sees the old value.
    """

    comm: Comm
    memory: NDArray[np.float64]
    _queue: list = field(default_factory=list, repr=False)

    def _check(self, target: int, offset: int, count: int) -> int:
        target = self.comm._local(target)
        if _check_int(offset, "offset") < 0 or _check_int(count, "count") < 0:
            raise ValueError("offset and count must be >= 0")
        return target

    def put(self, target: int, data: ArrayLike, offset: int = 0) -> None:
        """Queue: write data into target's window at offset (MPI_Put).

        Raises:
            ValueError: on a bad target or a negative offset.
        """
        values = np.array(data, dtype=np.float64).ravel()
        target = self._check(target, offset, values.size)
        self._queue.append((target, _PUT, int(offset), values))

    def accumulate(self, target: int, data: ArrayLike, offset: int = 0) -> None:
        """Queue: add data to target's window at offset (MPI_Accumulate, sum).

        Raises:
            ValueError: on a bad target or a negative offset.
        """
        values = np.array(data, dtype=np.float64).ravel()
        target = self._check(target, offset, values.size)
        self._queue.append((target, _ACC, int(offset), values))

    def get(self, target: int, offset: int = 0, count: int = 1) -> GetHandle:
        """Queue: read count values of target's window at offset (MPI_Get).

        The returned handle's data is filled in by the next fence.

        Raises:
            ValueError: on a bad target, a negative offset or count.
        """
        target = self._check(target, offset, count)
        handle = GetHandle(target, int(offset), int(count))
        self._queue.append((target, _GET, int(offset), handle))
        return handle

    def fence(self) -> Collective:
        """Collective: complete all queued accesses of all ranks (MPI_Win_fence).

        The requests travel in one alltoall (empty lists cost alpha); the
        targets answer gets in a second, point-to-point round, only between
        the ranks that asked.

        Raises:
            ValueError: if an access falls outside the target's window.

        Cost: (p - 1) alpha for the alltoall of the requests, plus
        16 beta per put or accumulate (kind and offset) and the bytes put,
        24 beta per get request (kind, offset, count); when gets were
        issued, one more round of alpha plus the bytes of the replies.
        """
        comm = self.comm
        p, me = comm.size, comm.rank
        outgoing: list[list] = [[] for _ in range(p)]
        handles: list[list[GetHandle]] = [[] for _ in range(p)]
        for target, kind, offset, item in self._queue:
            if kind == _GET:
                outgoing[target].append((kind, offset, item.count))
                handles[target].append(item)
            else:
                outgoing[target].append((kind, offset, item))
        self._queue = []
        incoming = yield from alltoall_pairwise(comm, outgoing)
        n = self.memory.size
        for origin, ops in enumerate(incoming):
            for kind, offset, item in ops:
                count = item if kind == _GET else item.size
                if offset + count > n:
                    raise ValueError(
                        f"rank {origin}: access [{offset}, {offset + count}) is "
                        f"outside the window of rank {me} (size {n})"
                    )
        replies = [
            [self.memory[o : o + c].copy() for k, o, c in ops if k == _GET]
            for ops in incoming
        ]
        for ops in incoming:
            for kind, offset, item in ops:
                if kind == _PUT:
                    self.memory[offset : offset + item.size] = item
                elif kind == _ACC:
                    self.memory[offset : offset + item.size] += item
        reqs, sources = [], []
        for origin in range(p):
            if origin != me and replies[origin]:
                reqs.append((yield comm.isend(origin, replies[origin], _TAG_RMA_REPLY)))
        for target in range(p):
            if target != me and handles[target]:
                reqs.append((yield comm.irecv(target, _TAG_RMA_REPLY)))
                sources.append(target)
        results = list((yield Wait(tuple(reqs)))) if reqs else []
        answers = {me: replies[me]}
        for target, data in zip(
            sources, results[len(reqs) - len(sources) :], strict=True
        ):
            answers[target] = data
        for target in range(p):
            for h, values in zip(handles[target], answers.get(target, []), strict=True):
                h.data = values
        return None


# --------------------------------------------------------------------------
# Scheduler
# --------------------------------------------------------------------------


def _nbytes(data: object) -> int:
    """Message size: array bytes, 8 per number, 0 for None."""
    if data is None:
        return 0
    if isinstance(data, np.ndarray):
        return int(data.nbytes)
    if isinstance(data, bool | int | float | complex | np.number):
        return 8 if not isinstance(data, complex) else 16
    if isinstance(data, tuple | list):
        return sum(_nbytes(d) for d in data)
    return 8


def _copy(data: object) -> object:
    if isinstance(data, np.ndarray):
        return data.copy()
    if isinstance(data, list):
        return [_copy(d) for d in data]
    if isinstance(data, tuple):
        return tuple(_copy(d) for d in data)
    return data


@dataclass(eq=False)
class _Rank:
    gen: Generator
    clock: float = 0.0
    done: bool = False
    value: object = None
    reply: object = None
    waiting: tuple[Request, ...] | None = None
    single: bool = True
    what: str = ""


def run_spmd(
    program: Callable[..., Generator],
    p: int,
    *args: object,
    alpha: float = 1e-6,
    beta: float = 1e-9,
    gamma: float = 0.0,
) -> SPMDResult:
    """Run program(Comm(rank, p), *args) on p simulated ranks.

    Args:
        program: generator function (see the module conventions).
        p: number of ranks.
        args: passed to every rank's program.
        alpha: latency per message in seconds (default 1 microsecond).
        beta: seconds per byte (default 1 ns/byte = 1 GB/s).
        gamma: seconds per flop of Compute operations (default 0).

    Raises:
        DeadlockError: if all unfinished ranks wait for each other.
        ValueError: on a message to a rank outside 0..p-1, or p < 1.
        TypeError: if a program yields something that is not an operation.

    Cost: one step per operation, plus a look at all p ranks in every pass of
    the scheduler. A dependency chain that runs against the rank order needs
    one pass per message, so up to about p times the number of operations.
    The simulated time does not depend on the order in which the scheduler
    runs the ranks.
    """
    if p < 1:
        raise ValueError(f"p must be at least 1, got {p}")
    if min(alpha, beta, gamma) < 0:
        raise ValueError("alpha, beta and gamma must be >= 0")
    ranks = [_Rank(program(Comm(r, p), *args)) for r in range(p)]
    Key = tuple[int, int, int, Context]
    sends: dict[Key, deque[Request]] = {}
    recvs: dict[Key, deque[Request]] = {}
    events: list[Event] = []
    counters = {"messages": 0, "bytes": 0}

    def check_peer(peer: int, rank: int) -> int:
        if not isinstance(peer, int | np.integer) or not 0 <= peer < p:
            raise ValueError(f"rank {rank}: peer {peer!r} is not in 0..{p - 1}")
        return int(peer)

    def match(s: Request, r: Request) -> None:
        start = max(s.post_time, r.post_time)
        end = start + alpha + s.nbytes * beta
        for q in (s, r):
            q.done, q.start_time, q.end_time = True, start, end
        r.payload, r.nbytes = s.payload, s.nbytes

    def post_send(rank: int, dst: int, data: object, tag: int, ctx: Context) -> Request:
        dst = check_peer(dst, rank)
        req = Request("send", rank, dst, tag, ranks[rank].clock, _nbytes(data))
        req.payload = _copy(data)
        counters["messages"] += 1
        counters["bytes"] += req.nbytes
        key = (rank, dst, tag, ctx)
        if recvs.get(key):
            match(req, recvs[key].popleft())
        else:
            sends.setdefault(key, deque()).append(req)
        return req

    def post_recv(rank: int, src: int, tag: int, ctx: Context) -> Request:
        src = check_peer(src, rank)
        req = Request("recv", rank, src, tag, ranks[rank].clock)
        key = (src, rank, tag, ctx)
        if sends.get(key):
            match(sends[key].popleft(), req)
        else:
            recvs.setdefault(key, deque()).append(req)
        return req

    def block(st: _Rank, reqs: tuple[Request, ...], single: bool, what: str) -> None:
        st.waiting, st.single, st.what = reqs, single, what

    def handle(rank: int, op: object) -> None:
        st = ranks[rank]
        st.reply = None
        if isinstance(op, Compute):
            if op.flops < 0:
                raise ValueError(f"rank {rank}: negative flop count")
            t1 = st.clock + op.flops * gamma
            if t1 > st.clock:
                events.append(Event(rank, "compute", st.clock, t1, op.label))
            st.clock = t1
        elif isinstance(op, Isend):
            st.reply = post_send(rank, op.dst, op.data, op.tag, op.context)
        elif isinstance(op, Irecv):
            st.reply = post_recv(rank, op.src, op.tag, op.context)
        elif isinstance(op, Send):
            req = post_send(rank, op.dst, op.data, op.tag, op.context)
            block(st, (req,), True, f"send to {op.dst} (tag {op.tag})")
        elif isinstance(op, Recv):
            req = post_recv(rank, op.src, op.tag, op.context)
            block(st, (req,), True, f"receive from {op.src} (tag {op.tag})")
        elif isinstance(op, Sendrecv):
            s = post_send(rank, op.dst, op.data, op.sendtag, op.context)
            r = post_recv(rank, op.src, op.recvtag, op.context)
            block(st, (s, r), True, f"sendrecv with {op.dst}/{op.src}")
            st.single = False  # reply is the received part only, set below
            st.what = "sendrecv:" + st.what
        elif isinstance(op, Wait):
            reqs = op.requests if isinstance(op.requests, tuple) else (op.requests,)
            if not all(isinstance(q, Request) and q.rank == rank for q in reqs):
                raise TypeError(f"rank {rank}: Wait needs its own Request objects")
            block(st, reqs, not isinstance(op.requests, tuple), "wait")
        elif isinstance(op, Generator):
            raise TypeError(
                f"rank {rank} yielded a generator (a collective?): "
                "use `yield from`, not `yield`"
            )
        else:
            raise TypeError(f"rank {rank} yielded {op!r}, not an operation")

    def finish_wait(rank: int) -> None:
        st = ranks[rank]
        reqs = st.waiting
        for q in sorted(reqs, key=lambda q: q.start_time):
            if q.start_time > st.clock:  # none of the rank's transfers is running
                events.append(Event(rank, "idle", st.clock, q.start_time, st.what))
                st.clock = q.start_time
            if q.end_time > st.clock:
                events.append(Event(rank, "comm", st.clock, q.end_time, st.what))
                st.clock = q.end_time
        payloads = tuple(q.payload if q.kind == "recv" else None for q in reqs)
        if st.what.startswith("sendrecv:"):
            st.reply = payloads[1]
        elif st.single:
            st.reply = payloads[0]
        else:
            st.reply = payloads
        st.waiting = None

    while True:
        progress = False
        for rank, st in enumerate(ranks):
            while not st.done:
                if st.waiting is not None:
                    if not all(q.done for q in st.waiting):
                        break
                    finish_wait(rank)
                try:
                    op = st.gen.send(st.reply)
                except StopIteration as stop:
                    st.done, st.value = True, stop.value
                    progress = True
                    break
                handle(rank, op)
                progress = True
        if all(st.done for st in ranks):
            break
        if not progress:
            blocked = [
                f"rank {r} waits for {st.what.removeprefix('sendrecv:')}"
                for r, st in enumerate(ranks)
                if not st.done
            ]
            raise DeadlockError("deadlock: " + "; ".join(blocked))

    return SPMDResult(
        values=[st.value for st in ranks],
        finish=np.array([st.clock for st in ranks]),
        events=events,
        messages=counters["messages"],
        bytes_sent=counters["bytes"],
    )
