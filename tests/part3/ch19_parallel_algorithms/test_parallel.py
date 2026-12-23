"""Tests for numprog.part3.ch19_parallel_algorithms.parallel: the simulator's semantics,
collective algorithms against their closed-form costs, parallel solvers against the
serial ones, prefix sums and dependence analysis."""

import itertools

import numpy as np
import pytest

from numprog.part1.ch06_iterative_methods import iterative as it
from numprog.part3.ch19_parallel_algorithms import parallel as par

ALPHA, BETA, GAMMA = 2e-6, 1e-9, 1e-8


# ---- speedup laws -------------------------------------------------------------


def test_efficiency_and_reexported_laws() -> None:
    np.testing.assert_allclose(par.efficiency([1, 2, 3], [1, 2, 4]), [1, 1, 0.75])
    assert par.amdahl_speedup(0.5, 2) == pytest.approx(4 / 3)
    with pytest.raises(ValueError):
        par.efficiency(1.0, 0)


def test_message_time_half_performance_length() -> None:
    alpha, beta = 1e-6, 1e-9
    m_half = alpha / beta  # latency = bandwidth term
    assert par.message_time(m_half, alpha, beta) == pytest.approx(2 * alpha)
    with pytest.raises(ValueError):
        par.message_time(1, -1.0, 0.0)


# ---- simulator semantics ------------------------------------------------------


def _ping_pong(comm, n):
    if comm.rank == 0:
        yield comm.send(1, np.ones(n))
        back = yield comm.recv(1)
        return float(back.sum())
    x = yield comm.recv(0)
    yield comm.send(0, 2 * x)
    return None


def test_ping_pong_values_and_time() -> None:
    n = 1000
    res = par.run_spmd(_ping_pong, 2, n, alpha=ALPHA, beta=BETA)
    assert res.values == [2.0 * n, None]
    assert res.time == pytest.approx(2 * (ALPHA + 8 * n * BETA))
    assert res.messages == 2 and res.bytes_sent == 2 * 8 * n


def test_blocking_send_send_deadlocks_and_sendrecv_does_not() -> None:
    def both_send_first(comm):
        other = 1 - comm.rank
        yield comm.send(other, comm.rank)
        return (yield comm.recv(other))

    with pytest.raises(par.DeadlockError, match="rank 0.*rank 1"):
        par.run_spmd(both_send_first, 2)

    def ordered(comm):
        other = 1 - comm.rank
        if comm.rank == 0:
            yield comm.send(other, 10)
            return (yield comm.recv(other))
        got = yield comm.recv(other)
        yield comm.send(other, 11)
        return got

    assert par.run_spmd(ordered, 2).values == [11, 10]

    def exchange(comm):
        other = 1 - comm.rank
        return (yield comm.sendrecv(other, comm.rank + 10, other))

    res = par.run_spmd(exchange, 2, alpha=ALPHA, beta=BETA)
    assert res.values == [11, 10]
    assert res.time == pytest.approx(ALPHA + 8 * BETA)  # both directions at once


def test_nonblocking_overlaps_communication_with_computation() -> None:
    n, flops = 10_000, 50_000

    def prog(comm, overlap):
        other = 1 - comm.rank
        s = yield comm.isend(other, np.zeros(n))
        r = yield comm.irecv(other)
        if overlap:
            yield comm.compute(flops)
            yield comm.wait(s, r)
        else:
            yield comm.wait(s, r)
            yield comm.compute(flops)

    t_msg, t_cmp = ALPHA + 8 * n * BETA, flops * GAMMA
    serial = par.run_spmd(prog, 2, False, alpha=ALPHA, beta=BETA, gamma=GAMMA)
    hidden = par.run_spmd(prog, 2, True, alpha=ALPHA, beta=BETA, gamma=GAMMA)
    assert serial.time == pytest.approx(t_msg + t_cmp)
    assert hidden.time == pytest.approx(max(t_msg, t_cmp))
    kinds = hidden.time_by_kind()
    assert kinds["compute"] == pytest.approx([t_cmp, t_cmp])


def test_messages_are_copied_and_matched_in_order() -> None:
    def prog(comm):
        if comm.rank == 0:
            buf = np.array([1.0])
            r1 = yield comm.isend(1, buf)
            buf[0] = 2.0  # must not change the message already sent
            r2 = yield comm.isend(1, buf)
            yield comm.wait(r1, r2)
            return None
        a = yield comm.recv(0)
        b = yield comm.recv(0)
        return (float(a[0]), float(b[0]))

    assert par.run_spmd(prog, 2).values[1] == (1.0, 2.0)


def test_idle_time_is_recorded_when_a_partner_is_late() -> None:
    def prog(comm):
        if comm.rank == 0:
            yield comm.compute(1000)
            yield comm.send(1, 1.0)
        else:
            yield comm.recv(0)

    res = par.run_spmd(prog, 2, alpha=0.0, beta=0.0, gamma=1e-6)
    idle = res.time_by_kind()["idle"]
    assert idle[1] == pytest.approx(1e-3) and idle[0] == 0.0


def test_waiting_for_two_transfers_is_idle_only_while_none_runs() -> None:
    n = 1000  # doubles in the long message

    def prog(comm):
        if comm.rank == 0:
            long = yield comm.irecv(1)
            late = yield comm.irecv(2)
            yield comm.wait(long, late)
        elif comm.rank == 1:
            yield comm.send(0, np.ones(n))
        else:
            yield comm.compute(900)
            yield comm.send(0, 1.0)

    t_long = ALPHA + 8 * n * BETA
    late_start = 900 * GAMMA
    t_late = late_start + ALPHA + 8 * BETA
    assert late_start < t_long < t_late  # the second transfer starts in the first
    res = par.run_spmd(prog, 3, alpha=ALPHA, beta=BETA, gamma=GAMMA)
    kinds = res.time_by_kind()
    assert kinds["idle"][0] == 0.0
    assert kinds["comm"][0] == pytest.approx(t_late)
    assert res.finish[0] == pytest.approx(t_late)


def test_waiting_for_no_requests_returns_at_once() -> None:
    def prog(comm):
        return (yield comm.wait())

    res = par.run_spmd(prog, 3)
    assert res.values == [(), (), ()]
    assert res.time == 0.0


def test_simulator_rejects_bad_programs() -> None:
    def bad_peer(comm):
        yield comm.send(5, 1.0)

    with pytest.raises(ValueError, match="peer"):
        par.run_spmd(bad_peer, 2)

    def bad_op(comm):
        yield 42

    with pytest.raises(TypeError):
        par.run_spmd(bad_op, 1)
    with pytest.raises(ValueError):
        par.run_spmd(bad_op, 0)


# ---- collectives --------------------------------------------------------------


def _collective_program(name, n, p):
    fn = par.COLLECTIVES[name]

    def prog(comm):
        x = np.arange(n, dtype=float) * (comm.rank + 1)
        if name == "barrier_dissemination":
            return (yield from fn(comm))
        if name in ("allgather_ring", "gather_binomial"):
            lo, hi = par.block_ranges(n, p)[comm.rank]
            return (yield from fn(comm, x[lo:hi]))
        return (yield from fn(comm, x))

    return prog


CASES = [
    (name, p)
    for name in par.COLLECTIVES
    for p in (1, 2, 3, 4, 6, 8, 16)
    if not (name == "allreduce_recursive_doubling" and p & (p - 1))
]


@pytest.mark.parametrize(("name", "p"), CASES)
def test_collective_time_equals_closed_form(name: str, p: int) -> None:
    n = 48  # divisible by every p above
    res = par.run_spmd(
        _collective_program(name, n, p), p, alpha=ALPHA, beta=BETA, gamma=GAMMA
    )
    expected = par.collective_cost(name, p, n, ALPHA, BETA, GAMMA)
    assert res.time == pytest.approx(expected, rel=1e-12, abs=1e-18)


@pytest.mark.parametrize("p", [1, 2, 3, 5, 8])
def test_collective_results(p: int) -> None:
    n = 40
    total = np.arange(n, dtype=float) * sum(range(1, p + 1))
    for name in ("allreduce_reduce_bcast", "allreduce_ring"):
        values = par.run_spmd(_collective_program(name, n, p), p).values
        for v in values:
            np.testing.assert_allclose(v, total)
        assert all(np.array_equal(v, values[0]) for v in values)  # bitwise equal
    red = par.run_spmd(_collective_program("reduce_binomial", n, p), p).values
    np.testing.assert_allclose(red[0], total)
    assert all(v is None for v in red[1:])
    bc = par.run_spmd(_collective_program("bcast_binomial", n, p), p).values
    for v in bc:
        np.testing.assert_array_equal(v, np.arange(n, dtype=float))  # root's data
    gathered = par.run_spmd(_collective_program("allgather_ring", n, p), p).values
    for blocks in gathered:
        x = np.concatenate(blocks)
        expected = np.concatenate(
            [
                np.arange(n, dtype=float)[lo:hi] * (r + 1)
                for r, (lo, hi) in enumerate(par.block_ranges(n, p))
            ]
        )
        np.testing.assert_array_equal(x, expected)


def test_recursive_doubling_is_bitwise_identical_and_needs_power_of_two() -> None:
    values = par.run_spmd(_collective_program("allreduce_recursive_doubling", 7, 8), 8)
    assert all(np.array_equal(v, values.values[0]) for v in values.values)
    with pytest.raises(ValueError, match="power of two"):
        par.run_spmd(_collective_program("allreduce_recursive_doubling", 7, 6), 6)


def test_ring_beats_recursive_doubling_only_for_long_messages() -> None:
    p = 16
    short = [
        par.collective_cost(a, p, 1, ALPHA, BETA)
        for a in ("allreduce_ring", "allreduce_recursive_doubling")
    ]
    long = [
        par.collective_cost(a, p, 10**7, ALPHA, BETA)
        for a in ("allreduce_ring", "allreduce_recursive_doubling")
    ]
    assert short[0] > short[1] and long[0] < long[1]
    # crossover where 2(p-1) a + 2(p-1)/p m b = log2 p (a + m b)
    L = np.log2(p)
    m_star = (2 * (p - 1) - L) * ALPHA / ((L - 2 * (p - 1) / p) * BETA)
    n_star = m_star / 8
    lo = par.collective_cost("allreduce_ring", p, int(n_star * 0.9), ALPHA, BETA)
    lo_rd = par.collective_cost(
        "allreduce_recursive_doubling", p, int(n_star * 0.9), ALPHA, BETA
    )
    hi = par.collective_cost("allreduce_ring", p, int(n_star * 1.1), ALPHA, BETA)
    hi_rd = par.collective_cost(
        "allreduce_recursive_doubling", p, int(n_star * 1.1), ALPHA, BETA
    )
    assert lo > lo_rd and hi < hi_rd


def test_collective_cost_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        par.collective_cost("scatter_magic", 4, 10, 1.0, 1.0)
    with pytest.raises(ValueError, match="unknown"):
        par.collective_cost("scatter_magic", 1, 10, 1.0, 1.0)


def test_collective_cost_on_one_rank_is_zero() -> None:
    for name in par.COLLECTIVES:
        assert par.collective_cost(name, 1, 10, 1.0, 1.0, 1.0) == 0.0


@pytest.mark.parametrize("p", [3, 6, 12])
def test_collective_cost_of_recursive_doubling_needs_power_of_two(p: int) -> None:
    # the algorithm itself does not run on p ranks, so it has no time
    with pytest.raises(ValueError, match="power of two"):
        par.collective_cost("allreduce_recursive_doubling", p, 1, 1.0, 0.0)


# ---- domain decomposition ----------------------------------------------------


def test_block_ranges_balance() -> None:
    for N, parts in itertools.product([1, 7, 10, 33], [1, 2, 3, 7]):
        if parts > N:
            with pytest.raises(ValueError):
                par.block_ranges(N, parts)
            continue
        r = par.block_ranges(N, parts)
        sizes = [b - a for a, b in r]
        assert r[0][0] == 0 and r[-1][1] == N and max(sizes) - min(sizes) <= 1


def test_halo_volume_strips_vs_blocks() -> None:
    N = 256
    strips = par.halo_volume(N, 16, 1)
    blocks = par.halo_volume(N, 4, 4)
    assert strips[0] == 8 * 2 * N
    assert blocks[0] == 8 * 4 * (N // 4)
    assert blocks[1] < strips[1]
    assert par.halo_volume(N, 1, 1) == (0, 0.0)


@pytest.mark.parametrize(("px", "py"), [(1, 1), (2, 1), (1, 3), (3, 2), (4, 4)])
def test_parallel_jacobi_is_bitwise_serial_jacobi(px: int, py: int) -> None:
    N = 13
    f = np.random.default_rng(px * 10 + py).standard_normal(N * N)
    serial = it.jacobi(it.poisson_2d(N), f, tol=0.0, maxiter=7)
    for overlap in (False, True):
        u, _ = par.parallel_jacobi_2d(f, 7, px, py, overlap=overlap)
        assert np.array_equal(u, serial.x)


@pytest.mark.parametrize(("px", "py"), [(1, 1), (2, 2), (4, 1), (2, 4)])
@pytest.mark.parametrize("overlap", [False, True])
def test_parallel_jacobi_time_equals_model(px, py, overlap) -> None:
    N, sweeps = 16, 3
    _, res = par.parallel_jacobi_2d(
        np.ones(N * N), sweeps, px, py, overlap=overlap,
        alpha=ALPHA, beta=BETA, gamma=GAMMA,
    )  # fmt: skip
    model = par.jacobi_sweep_time(N, px, py, ALPHA, BETA, GAMMA, overlap)
    assert res.time == pytest.approx(sweeps * model, rel=1e-12)


def test_overlap_never_slower_and_messages_counted() -> None:
    N = 32
    _, a = par.parallel_jacobi_2d(np.ones(N * N), 2, 2, 2, gamma=GAMMA)
    _, b = par.parallel_jacobi_2d(np.ones(N * N), 2, 2, 2, gamma=GAMMA, overlap=True)
    assert b.time <= a.time
    assert a.messages == 2 * 8  # 4 ranks with 2 neighbours each, per sweep


@pytest.mark.parametrize(
    ("px", "py", "allreduce"),
    [(1, 1, "recursive_doubling"), (2, 2, "recursive_doubling"),
     (3, 1, "reduce_bcast"), (2, 3, "ring")],
)  # fmt: skip
def test_parallel_cg_matches_serial_cg(px, py, allreduce) -> None:
    N, k = 15, 12
    f = np.random.default_rng(3).standard_normal(N * N)
    x, res, sim = par.parallel_cg_poisson(f, k, px, py, allreduce=allreduce)
    serial = it.cg(it.poisson_2d(N), f, tol=0.0, maxiter=k)
    np.testing.assert_allclose(x, serial.x, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(res, serial.residuals, rtol=1e-8)


def test_cg_dot_products_cost_log_p_latencies() -> None:
    # tiny problem, high latency: the allreduces dominate and more ranks hurt
    N, k = 16, 5
    f = np.ones(N * N)
    times = [
        par.parallel_cg_poisson(f, k, p, 1, alpha=1e-4, gamma=1e-9)[2].time
        for p in (1, 2, 4, 8)
    ]
    assert times[1] > times[0] and times[3] > times[2]


@pytest.mark.parametrize("allreduce", ["recursive_doubling", "reduce_bcast", "ring"])
@pytest.mark.parametrize("f", [np.zeros(16), np.ones(4)], ids=["f = 0", "one step"])
def test_parallel_cg_stops_at_the_exact_solution(f, allreduce) -> None:
    # f = 0 is solved at the start, f = 1 on 2 x 2 points after one step
    x, hist, _ = par.parallel_cg_poisson(f, 3, 2, 1, allreduce)
    A = it.poisson_2d(int(np.sqrt(f.size))).to_dense()
    np.testing.assert_allclose(x, np.linalg.solve(A, f), atol=1e-15)
    assert len(hist) == 4
    assert hist[0] == (1.0 if f.any() else 0.0)
    np.testing.assert_array_equal(hist[1:], 0.0)


def test_parallel_cg_rejects_unknown_allreduce() -> None:
    with pytest.raises(ValueError):
        par.parallel_cg_poisson(np.ones(16), 1, 2, allreduce="magic")


# ---- prefix sums --------------------------------------------------------------


def test_blelloch_scan_is_exclusive_cumsum() -> None:
    for n in (1, 2, 8, 64):
        x = np.random.default_rng(n).integers(-5, 6, n).astype(float)
        scan, levels = par.blelloch_scan(x)
        np.testing.assert_array_equal(scan, np.concatenate([[0], np.cumsum(x)[:-1]]))
        assert len(levels) == 1 + 2 * int(np.log2(n)) + (n == 1) * 0
    with pytest.raises(ValueError):
        par.blelloch_scan(np.ones(6))


@pytest.mark.parametrize("p", [1, 2, 3, 4, 7])
def test_parallel_prefix_sum(p: int) -> None:
    x = np.random.default_rng(p).integers(0, 10, 50).astype(float)
    s, res = par.parallel_prefix_sum(x, p)
    np.testing.assert_array_equal(s, np.cumsum(x))
    rounds = int(np.ceil(np.log2(p))) if p > 1 else 0
    assert res.messages == sum(p - 2**k for k in range(rounds))


def test_parallel_prefix_sum_keeps_small_blocks_before_a_large_one() -> None:
    # the last block's total 1e17 + 3 absorbs what the earlier blocks add
    for p in (2, 4):
        s, _ = par.parallel_prefix_sum([1.0, 2.0, 3.0, 1e17], p)
        np.testing.assert_array_equal(s, [1.0, 3.0, 6.0, 1e17])


# ---- dependence analysis -----------------------------------------------------


def test_uniform_dependences_kinds() -> None:
    # a[i] = a[i-1]: flow, distance 1, the loop is sequential
    assert par.uniform_dependences([(0,)], [(-1,)]) == [("flow", (1,))]
    # a[i] = a[i+1]: anti dependence (read before it is overwritten)
    assert par.uniform_dependences([(0,)], [(1,)]) == [("anti", (1,))]
    # a[i] = 2 a[i]: no loop-carried dependence
    assert par.uniform_dependences([(0,)], [(0,)]) == []


def test_parallel_levels_and_interchange() -> None:
    # a[i][j] = a[i-1][j+1]: distance (1, -1)
    d = [v for _, v in par.uniform_dependences([(0, 0)], [(-1, 1)])]
    assert d == [(1, -1)]
    assert par.parallel_levels(d, 2) == [False, True]  # inner loop parallel
    assert not par.interchange_legal(d, (1, 0))  # (-1, 1) would be negative
    # a[i][j] = a[i-1][j-1]: distance (1, 1), interchange is legal
    assert par.interchange_legal([(1, 1)], (1, 0))
    # Gauss-Seidel stencil: both loops carry dependences
    gs = [v for _, v in par.uniform_dependences([(0, 0)], [(-1, 0), (0, -1)])]
    assert par.parallel_levels(gs, 2) == [False, False]
    with pytest.raises(ValueError):
        par.interchange_legal(d, (0, 0))


def test_matmul_loop_orders_are_all_legal() -> None:
    # C[i][j] += A[i][k] B[k][j] in loop order (i, j, k): C is read and
    # written at the same (i, j) for every k, distance (0, 0, 1)
    d = [v for _, v in par.uniform_dependences([(0, 0, 0)], [(0, 0, -1)])]
    assert d == [(0, 0, 1)]
    for perm in itertools.permutations(range(3)):
        assert par.interchange_legal(d, perm)
    assert par.parallel_levels(d, 3) == [True, True, False]


def test_gcd_test() -> None:
    assert not par.gcd_test(2, 0, 2, 1)  # even vs odd elements: independent
    assert par.gcd_test(2, 0, 4, 2)
    assert par.gcd_test(0, 3, 0, 3) and not par.gcd_test(0, 3, 0, 4)


def test_jacobi_charges_nine_flops_per_point() -> None:
    # (4 u - n - s - e - w) / h^2: 6, residual 1, division by d 1, update 1
    N = 6
    _, res = par.parallel_jacobi_2d(
        np.ones((N, N)), 1, 1, 1, alpha=0.0, beta=0.0, gamma=1.0
    )
    assert res.time == 9 * N * N
    assert par.jacobi_sweep_time(N, 1, 1, 0.0, 0.0, 1.0) == 9 * N * N
