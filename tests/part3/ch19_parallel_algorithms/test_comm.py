"""Tests for numprog.part3.ch19_parallel_algorithms.comm: communicators (split),
Cartesian process grids, alltoall/scatter/gather and one-sided windows, each
against a NumPy reference or the closed-form alpha-beta time."""

import itertools

import numpy as np
import pytest

from numprog.part3.ch19_parallel_algorithms import comm as cm
from numprog.part3.ch19_parallel_algorithms import parallel as par

ALPHA, BETA = 3e-6, 2e-9


# ---- split ----------------------------------------------------------------------


def _row_col_sums(comm, px, py, A):
    i, j = divmod(comm.rank, py)
    row = yield from comm.split(color=i, key=j)
    col = yield from comm.split(color=j, key=i)
    x = np.array([A[i, j]])
    rsum = yield from par.allreduce_ring(row, x)
    csum = yield from par.allreduce_reduce_bcast(col, x)
    return row.rank, row.size, col.rank, col.size, float(rsum[0]), float(csum[0])


@pytest.mark.parametrize(("px", "py"), [(2, 3), (3, 3), (4, 2), (1, 5)])
def test_row_and_column_communicators_reduce_correctly(px: int, py: int) -> None:
    A = np.arange(px * py, dtype=float).reshape(px, py) ** 2
    res = cm.run_spmd(_row_col_sums, px * py, px, py, A)
    for r, (rr, rs, cr, cs, rsum, csum) in enumerate(res.values):
        i, j = divmod(r, py)
        assert (rr, rs, cr, cs) == (j, py, i, px)
        assert rsum == A[i].sum() and csum == A[:, j].sum()


def test_split_orders_by_key_and_undefined_color_gets_none() -> None:
    def prog(comm):
        # odd ranks form one group, numbered in reverse; rank 0 opts out
        color = None if comm.rank == 0 else comm.rank % 2
        sub = yield from comm.split(color, key=-comm.rank)
        if sub is None:
            return None
        members = yield from sub.gather(comm.rank, root=0)
        return sub.rank, sub.size, members

    vals = cm.run_spmd(prog, 7).values
    assert vals[0] is None
    assert vals[5] == (0, 3, [5, 3, 1]) and vals[6] == (0, 3, [6, 4, 2])
    assert vals[3] == (1, 3, None) and vals[1] == (2, 3, None)
    assert vals[2] == (2, 3, None)


def test_communicators_do_not_mix_messages() -> None:
    # the same tag and the same pair of world ranks on three communicators:
    # each receive gets the message of its own communicator, whatever order
    # they were sent in
    def prog(comm):
        a = yield from comm.split(0)
        b = yield from comm.split(0)
        if comm.rank == 0:
            reqs = []
            for c, text in ((comm, "world"), (b, "b"), (a, "a")):
                reqs.append((yield c.isend(1, text)))
            yield comm.wait(*reqs)
            return None
        return ((yield a.recv(0)), (yield b.recv(0)), (yield comm.recv(0)))

    assert cm.run_spmd(prog, 2).values[1] == ("a", "b", "world")


def test_split_cost_is_one_ring_allgather_of_two_numbers() -> None:
    def prog(comm):
        yield from comm.split(comm.rank % 2)

    for p in (2, 5, 8):
        res = cm.run_spmd(prog, p, alpha=ALPHA, beta=BETA)
        assert res.time == pytest.approx((p - 1) * (ALPHA + 16 * BETA), rel=1e-12)


def test_sub_communicator_rejects_peers_outside_it() -> None:
    def prog(comm):
        sub = yield from comm.split(comm.rank % 2)
        yield sub.send(sub.size, 1.0)

    with pytest.raises(ValueError, match="peer"):
        cm.run_spmd(prog, 4)

    def bad_color(comm):
        yield from comm.split(-1)

    with pytest.raises(ValueError, match="color"):
        cm.run_spmd(bad_color, 2)


# ---- Cartesian topologies -------------------------------------------------------


@pytest.mark.parametrize(
    ("dims", "periods"),
    [((3, 4), (True, True)), ((2, 3), (False, True)), ((2, 2, 3), (True, False, True))],
)
def test_cart_shift_matches_the_periodic_grid(dims, periods) -> None:
    p = int(np.prod(dims))
    ranks = np.arange(p).reshape(dims)

    def prog(comm):
        grid = comm.cart_create(dims, periods)
        return grid.cart_coords(), [
            grid.cart_shift(d, s) for d in range(len(dims)) for s in (1, 2)
        ]
        yield

    vals = cm.run_spmd(prog, p).values
    for r, (coords, shifts) in enumerate(vals):
        assert coords == tuple(int(c) for c in np.argwhere(ranks == r)[0])
        k = 0
        for d in range(len(dims)):
            for s in (1, 2):
                # np.roll by +s moves the rank s steps behind onto r's place
                src = int(np.roll(ranks, s, axis=d)[coords])
                dst = int(np.roll(ranks, -s, axis=d)[coords])
                c = coords[d]
                if not periods[d]:
                    src = src if c - s >= 0 else None
                    dst = dst if c + s < dims[d] else None
                assert shifts[k] == (src, dst)
                k += 1


def test_cart_shift_exchange_rotates_data_around_the_torus() -> None:
    dims = (3, 4)

    def prog(comm):
        grid = comm.cart_create(dims, (True, True))
        src, dst = grid.cart_shift(1, 1)
        return (yield grid.sendrecv(dst, comm.rank, src))

    got = np.array(cm.run_spmd(prog, 12).values).reshape(dims)
    np.testing.assert_array_equal(got, np.roll(np.arange(12).reshape(dims), 1, axis=1))


def test_cart_create_extra_ranks_and_validation() -> None:
    def prog(comm):
        grid = comm.cart_create((2, 2))
        return None if grid is None else grid.size
        yield

    assert cm.run_spmd(prog, 6).values == [4, 4, 4, 4, None, None]

    def too_big(comm):
        comm.cart_create((3, 3))
        yield

    with pytest.raises(ValueError, match="dims"):
        cm.run_spmd(too_big, 4)


def test_cart_sub_rows_and_columns() -> None:
    px, py = 3, 4
    A = np.arange(px * py, dtype=float).reshape(px, py) + 1

    def prog(comm):
        grid = comm.cart_create((px, py))
        i, j = grid.cart_coords()
        row, col = grid.cart_sub((False, True)), grid.cart_sub((True, False))
        x = np.array([A[i, j]])
        r = yield from par.allreduce_ring(row, x)
        c = yield from par.allreduce_ring(col, x)
        return row.dims, col.dims, row.cart_coords(), float(r[0]), float(c[0])

    for rank, (rd, cd, rc, r, c) in enumerate(cm.run_spmd(prog, px * py).values):
        i, j = divmod(rank, py)
        assert (rd, cd, rc) == ((py,), (px,), (j,))
        assert r == A[i].sum() and c == A[:, j].sum()


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


@pytest.mark.parametrize("p", [1, 2, 6, 7, 12, 16, 30, 64, 360])
def test_dims_create_is_most_balanced(p: int) -> None:
    for nd in (1, 2, 3):
        dims = cm.dims_create(p, nd)
        assert len(dims) == nd and int(np.prod(dims)) == p
        assert list(dims) == sorted(dims, reverse=True)
        # brute force over divisors: no factorisation has a smaller maximum
        best = min(
            max(c)
            for c in itertools.product(_divisors(p), repeat=nd)
            if int(np.prod(c)) == p
        )
        assert dims[0] == best
    assert cm.dims_create(12, 2) == (4, 3) and cm.dims_create(360, 3) == (9, 8, 5)
    with pytest.raises(ValueError):
        cm.dims_create(0, 2)


# ---- alltoall, scatter, gather --------------------------------------------------


@pytest.mark.parametrize("p", [1, 2, 3, 5, 8])
def test_alltoall_is_a_block_transpose(p: int) -> None:
    b = 3
    A = np.arange(p * p * b, dtype=float).reshape(p, p, b)  # A[r, j] goes r -> j

    def prog(comm):
        got = yield from comm.alltoall(list(A[comm.rank]))
        return np.array(got)

    out = np.array(cm.run_spmd(prog, p).values)
    np.testing.assert_array_equal(out, A.transpose(1, 0, 2))


@pytest.mark.parametrize("p", [2, 3, 4, 7, 16])
def test_alltoall_time_is_p_minus_1_messages(p: int) -> None:
    m_values = 50

    def prog(comm):
        yield from comm.alltoall([np.ones(m_values) for _ in range(comm.size)])

    res = cm.run_spmd(prog, p, alpha=ALPHA, beta=BETA)
    assert res.time == pytest.approx((p - 1) * (ALPHA + 8 * m_values * BETA), rel=1e-12)
    assert res.messages == p * (p - 1)


def test_alltoall_schedule_covers_every_pair_once() -> None:
    for p in (1, 2, 5, 8):
        sched = cm.alltoall_schedule(p)
        assert len(sched) == p - 1
        pairs = [(r, d) for step in sched for r, (d, _) in enumerate(step)]
        assert sorted(pairs) == [(r, j) for r in range(p) for j in range(p) if r != j]
        for step in sched:
            dests = [d for d, _ in step]
            assert sorted(dests) == list(range(p))  # everybody receives once
            assert all(step[d][1] == r for r, (d, _) in enumerate(step))


def test_alltoall_and_ring_allgather_have_the_same_model_time() -> None:
    # same per-pair block size: alltoall and ring allgather both take p - 1
    # steps, but alltoall moves p (p - 1) distinct blocks, allgather forwards
    p, n = 8, 64
    t_a2a = par.collective_cost("alltoall_pairwise", p, n, ALPHA, BETA)
    t_ag = par.collective_cost("allgather_ring", p, n, ALPHA, BETA)
    assert t_a2a == pytest.approx(t_ag)


@pytest.mark.parametrize(("p", "root"), [(1, 0), (4, 0), (5, 2), (8, 7), (6, 3)])
def test_scatter_then_gather_round_trip(p: int, root: int) -> None:
    data = [np.full(2, 10.0 * j) for j in range(p)]

    def prog(comm):
        mine = yield from comm.scatter(data if comm.rank == root else None, root)
        back = yield from comm.gather(mine + comm.rank, root)
        return mine, back

    vals = cm.run_spmd(prog, p).values
    for j, (mine, back) in enumerate(vals):
        np.testing.assert_array_equal(mine, data[j])
        if j == root:
            np.testing.assert_array_equal(
                np.array(back), np.array(data) + np.arange(p)[:, None]
            )
        else:
            assert back is None


def test_scatter_and_alltoall_reject_missing_data() -> None:
    def scatter(comm):
        return (yield from comm.scatter(None))

    def alltoall(comm):
        return (yield from comm.alltoall(None))

    for prog in (scatter, alltoall):
        with pytest.raises(ValueError, match="blocks"):
            cm.run_spmd(prog, 3)


@pytest.mark.parametrize("p", [2, 3, 5, 8, 13])
def test_scatter_gather_time_is_log_latency_plus_all_bytes(p: int) -> None:
    m = 16  # values per block

    def scatter(comm):
        yield from comm.scatter([np.ones(m)] * p if comm.rank == 0 else None)

    def gather(comm):
        yield from comm.gather(np.ones(m))

    L = int(np.ceil(np.log2(p)))
    expected = L * ALPHA + (p - 1) * 8 * m * BETA
    for prog in (scatter, gather):
        res = cm.run_spmd(prog, p, alpha=ALPHA, beta=BETA)
        assert res.time == pytest.approx(expected, rel=1e-12)
        assert res.messages == p - 1


def test_yielding_a_collective_instead_of_yield_from_is_reported() -> None:
    def prog(comm):
        yield comm.alltoall([1.0] * comm.size)

    with pytest.raises(TypeError, match="yield from"):
        cm.run_spmd(prog, 2)


# ---- one-sided ------------------------------------------------------------------


def test_put_is_visible_on_the_target_only_after_the_fence() -> None:
    def prog(comm):
        win = comm.win_create(np.zeros(comm.size))
        right = (comm.rank + 1) % comm.size
        win.put(right, [comm.rank + 1.0], offset=comm.rank)
        before = win.memory.copy()
        yield from win.fence()
        return before, win.memory.copy()

    p = 5
    for r, (before, after) in enumerate(cm.run_spmd(prog, p).values):
        np.testing.assert_array_equal(before, np.zeros(p))
        expected = np.zeros(p)
        left = (r - 1) % p
        expected[left] = left + 1.0
        np.testing.assert_array_equal(after, expected)


def test_get_accumulate_and_epoch_semantics() -> None:
    def prog(comm):
        p = comm.size
        win = comm.win_create(np.full(3, 100.0 * comm.rank))
        h_old = win.get((comm.rank + 1) % p, offset=0, count=3)
        win.accumulate(0, [1.0], offset=2)  # everybody adds 1 on rank 0
        win.put((comm.rank + 1) % p, [-1.0], offset=0)
        assert not h_old.done
        yield from win.fence()
        h_new = win.get((comm.rank + 1) % p, offset=0, count=1)
        yield from win.fence()
        return h_old.data, h_new.data, win.memory.copy()

    p = 4
    vals = cm.run_spmd(prog, p).values
    for r, (old, new, mem) in enumerate(vals):
        np.testing.assert_array_equal(old, np.full(3, 100.0 * ((r + 1) % p)))
        np.testing.assert_array_equal(new, [-1.0])  # the put of this epoch
        np.testing.assert_array_equal(mem[:2], [-1.0, 100.0 * r])
        assert mem[2] == 100.0 * r + (p if r == 0 else 0)


def test_fence_cost_and_bounds() -> None:
    def empty(comm):
        win = comm.win_create(np.zeros(2))
        yield from win.fence()

    for p in (2, 6):
        res = cm.run_spmd(empty, p, alpha=ALPHA, beta=BETA)
        assert res.time == pytest.approx((p - 1) * ALPHA, rel=1e-12)

    # one put of k doubles: a 16-byte header (kind, offset) plus the data in
    # the single alltoall round of p = 2
    k = 5

    def one_put(comm):
        win = comm.win_create(np.zeros(8))
        if comm.rank == 0:
            win.put(1, np.ones(k), offset=1)
        yield from win.fence()

    res = cm.run_spmd(one_put, 2, alpha=ALPHA, beta=BETA)
    assert res.bytes_sent == 16 + 8 * k
    assert res.time == pytest.approx(ALPHA + (16 + 8 * k) * BETA, rel=1e-12)

    # one get of k doubles: a 24-byte request (kind, offset, count), then a
    # second round that carries the k values back
    def one_get(comm):
        win = comm.win_create(np.arange(8.0))
        h = win.get(1, offset=2, count=k) if comm.rank == 0 else None
        yield from win.fence()
        return None if h is None else h.data

    res = cm.run_spmd(one_get, 2, alpha=ALPHA, beta=BETA)
    np.testing.assert_array_equal(res.values[0], np.arange(2.0, 2.0 + k))
    assert res.bytes_sent == 24 + 8 * k
    assert res.time == pytest.approx(2 * ALPHA + (24 + 8 * k) * BETA, rel=1e-12)

    def overflow(comm):
        win = comm.win_create(np.zeros(2))
        win.put(0, [1.0, 2.0], offset=1)
        yield from win.fence()

    with pytest.raises(ValueError, match="outside the window"):
        cm.run_spmd(overflow, 2)


def test_parallel_module_reexports_the_simulator() -> None:
    assert par.Comm is cm.Comm and par.run_spmd is cm.run_spmd
    assert par.COLLECTIVES["alltoall_pairwise"] is cm.alltoall_pairwise
