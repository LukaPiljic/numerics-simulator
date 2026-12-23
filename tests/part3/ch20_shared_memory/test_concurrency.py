"""Tests for numprog.part3.ch20_shared_memory.concurrency (chapter 20)."""

import numpy as np
import pytest

from numprog.part3.ch20_shared_memory import concurrency as cc


def test_lost_update_and_atomic_increment() -> None:
    racy = cc.lost_update_program(atomic=False)
    runs = cc.all_interleavings(racy)
    assert len(runs) == cc.interleaving_count([3, 3]) == 20
    assert {m["x"] for _, m in runs} == {1, 2}
    assert cc.outcomes(racy, "x") == {1, 2}
    assert cc.outcomes(cc.lost_update_program(atomic=True), "x") == {2}
    assert cc.outcomes(cc.lost_update_program(atomic=False, threads=3), "x") == {
        1,
        2,
        3,
    }
    lost = [s for s, m in runs if m["x"] == 1]
    assert (0, 1, 0, 1, 0, 1) in lost  # both read 0 before either writes


def test_interleaving_count_is_multinomial() -> None:
    assert cc.interleaving_count([2, 2]) == 6
    assert cc.interleaving_count([1, 1, 1]) == 6
    assert cc.interleaving_count([3, 2, 1]) == 60
    with pytest.raises(ValueError, match="max_steps"):
        cc.all_interleavings(cc.lost_update_program(threads=5))


def test_peterson_gives_mutual_exclusion_and_the_naive_lock_does_not() -> None:
    assert cc.mutual_exclusion(cc.peterson_program(correct=True))
    assert not cc.mutual_exclusion(cc.peterson_program(correct=False))


def test_test_and_set_lock() -> None:
    lock = [cc.tas("l", "got"), cc.jump_if(lambda e: e["got"] == 1, 0), cc.crit(),
            cc.write("l", value=0)]  # fmt: skip
    assert cc.mutual_exclusion(cc.Program.of(lock, lock))


def test_padding_removes_false_sharing() -> None:
    shared = cc.simulate_coherent_caches(cc.false_sharing_trace(2, 100, padding=8))
    padded = cc.simulate_coherent_caches(cc.false_sharing_trace(2, 100, padding=64))
    assert shared.invalidations >= 190 and padded.invalidations == 0
    assert padded.hits > 390
    # a true sharer: both cores write the same address, also ping-pong
    same = cc.simulate_coherent_caches(cc.false_sharing_trace(2, 50, padding=0))
    assert same.invalidations >= 90


def test_mesi_basics() -> None:
    st = cc.simulate_coherent_caches(
        [(0, "r", 0), (0, "w", 0), (1, "r", 0), (1, "w", 0)]
    )
    # read miss -> E, silent upgrade to M (hit), remote read -> S, upgrade
    assert (st.bus_reads, st.hits, st.bus_upgrades, st.invalidations) == (2, 1, 1, 1)


def test_ttas_and_ticket_cause_less_traffic_than_tas() -> None:
    traffic = {
        k: cc.simulate_coherent_caches(cc.spin_lock_trace(k, 4, 3, 4)).invalidations
        for k in ("tas", "ttas", "ticket")
    }
    assert traffic["ticket"] < traffic["ttas"] < traffic["tas"]
    assert traffic["ticket"] < traffic["tas"] / 2


def test_sense_reversing_barrier_is_correct() -> None:
    for p in (2, 3, 5):
        for seed in range(5):
            ok, _ = cc.sense_reversing_barrier(p, rounds=4, rng=seed)
            assert ok
    assert cc.barrier_cost("central", 64) > cc.barrier_cost("tree", 64)
    assert cc.barrier_cost("tree", 1) == 0


def test_reductions_agree_and_privatisation_is_fastest() -> None:
    res = cc.reduction_strategies(np.arange(1000.0), p=8)
    sums = {v[0] for v in res.values()}
    assert sums == {499500.0}
    assert res["privatize"][1] < res["atomic"][1] < res["critical"][1]


def test_schedules_respect_brent_and_dependencies() -> None:
    for graph in (cc.fork_join_graph(6), cc.random_graph(60, 0.08, rng=2)):
        T1, Tinf = graph.total_work(), graph.span()
        for p in (1, 2, 4, 8):
            g = cc.greedy_schedule(graph, p)
            assert (
                max(T1 / p, Tinf) - 1e-9
                <= g.makespan
                <= cc.brent_bound(T1, Tinf, p) + 1e-9
            )
            ws = cc.work_stealing_schedule(graph, p, steal_cost=0.05, rng=1)
            assert ws.makespan >= max(T1 / p, Tinf) - 1e-9
            assert ws.makespan <= cc.brent_bound(T1, Tinf, p) + ws.steals * 0.05 + 1e-9
            # every task runs exactly once, after its predecessors finished
            start = {int(e.label): e.start for e in ws.events if e.kind == "compute"}
            finish = {int(e.label): e.end for e in ws.events if e.kind == "compute"}
            assert sorted(start) == list(range(graph.n))
            for i, pr in enumerate(graph.preds):
                assert all(finish[j] <= start[i] + 1e-12 for j in pr)
    assert cc.greedy_schedule(cc.fork_join_graph(4), 1).makespan == pytest.approx(
        cc.fork_join_graph(4).total_work()
    )


# --------------------------------------------------------------------------
# OpenMP loop schedules
# --------------------------------------------------------------------------

LOOP_KINDS = ["static", "static,4", "dynamic", "dynamic,4", "guided", "guided,4"]
WORKLOADS = ["uniform", "triangular", "heavy", "mandelbrot"]


@pytest.mark.parametrize("workload", WORKLOADS)
@pytest.mark.parametrize("kind", LOOP_KINDS)
def test_loop_schedule_covers_every_iteration_once_and_respects_the_bound(
    kind: str, workload: str
) -> None:
    costs = cc.loop_workload(workload, 60, max_iter=40)
    s = cc.loop_schedule(costs, 4, kind, overhead=0.5)
    done = np.sort(np.concatenate([s.iterations(t) for t in range(4)]))
    np.testing.assert_array_equal(done, np.arange(60))
    work = sum(e.end - e.start for e in s.events if e.kind == "compute")
    assert work == pytest.approx(costs.sum())
    assert s.makespan >= max(costs.sum() / 4, costs.max()) - 1e-9
    assert s.makespan == pytest.approx(max(e.end for e in s.events))
    # each thread's bars follow one another without overlap
    for t in range(4):
        bars = sorted((e.start, e.end) for e in s.events if e.rank == t)
        assert all(b[0] >= a[1] - 1e-12 for a, b in zip(bars, bars[1:], strict=False))


def test_static_chunks_are_dealt_round_robin() -> None:
    n, p, c = 23, 3, 2
    s = cc.loop_schedule(np.ones(n), p, f"static,{c}")
    for t in range(p):
        expected = [i for i in range(n) if (i // c) % p == t]
        np.testing.assert_array_equal(s.iterations(t), expected)
    block = cc.loop_schedule(np.ones(n), p, "static")
    sizes = [len(block.iterations(t)) for t in range(p)]
    assert sizes == [8, 8, 7]
    np.testing.assert_array_equal(block.iterations(1), np.arange(8, 16))


def test_static_is_optimal_for_uniform_costs() -> None:
    costs = np.ones(64)
    static = cc.loop_schedule(costs, 8, "static", overhead=0.1)
    assert static.makespan == static.lower_bound == 8.0
    for kind in ("dynamic", "dynamic,4", "guided"):
        other = cc.loop_schedule(costs, 8, kind, overhead=0.1)
        assert other.makespan > static.makespan, kind


def test_dynamic_and_guided_beat_static_on_the_triangular_loop() -> None:
    costs = cc.loop_workload("triangular", 400)
    static = cc.loop_schedule(costs, 8, "static", overhead=0.5)
    # the last block holds the most expensive iterations
    assert static.makespan == pytest.approx(costs[350:].sum())
    for kind in ("dynamic", "dynamic,4", "guided", "static,1"):
        other = cc.loop_schedule(costs, 8, kind, overhead=0.5)
        assert other.makespan < 0.6 * static.makespan, kind
        assert other.efficiency > 0.9, kind


def test_dynamic_one_obeys_grahams_list_scheduling_bound() -> None:
    for workload in WORKLOADS:
        costs = cc.loop_workload(workload, 50, rng=3, max_iter=30)
        for p in (2, 3, 7):
            s = cc.loop_schedule(costs, p, "dynamic")
            assert s.makespan <= costs.sum() / p + costs.max() + 1e-9


def test_chunk_counts_dynamic_linear_and_guided_logarithmic() -> None:
    p = 8
    ns = 2 ** np.arange(8, 15)
    guided = [cc.loop_schedule(np.ones(n), p, "guided").n_chunks for n in ns]
    for n, k in zip(ns, guided, strict=True):
        assert k <= p * (np.log(n / p) + 2)
        assert cc.loop_schedule(np.ones(n), p, "dynamic,4").n_chunks == n // 4
    # each doubling of n adds about p ln 2 chunks: slope in ln n is about p
    slope = np.polyfit(np.log(ns), guided, 1)[0]
    assert slope == pytest.approx(p, rel=0.15)
    # guided chunks shrink and never drop below c
    s = cc.loop_schedule(np.ones(1000), p, "guided,7")
    sizes = [b - a for _, a, b in s.chunks]
    assert sizes[0] == 125
    assert all(x >= y for x, y in zip(sizes, sizes[1:], strict=False))
    assert min(sizes[:-1]) == 7


def test_heavy_tail_and_mandelbrot_workloads() -> None:
    a = cc.loop_workload("heavy", 5000, rng=1)
    np.testing.assert_array_equal(a, cc.loop_workload("heavy", 5000, rng=1))
    assert a.min() >= 1.0
    assert a.max() > 20 * np.median(a)  # heavy tail
    m = cc.loop_workload("mandelbrot", 40, max_iter=50)
    assert m.shape == (40,)
    np.testing.assert_allclose(m, m[::-1])  # the set is symmetric in y
    assert m[20] > 3 * m[0]  # rows through the set cost more


def test_loop_schedule_validates() -> None:
    with pytest.raises(ValueError, match="kind"):
        cc.loop_schedule([1.0], 2, "auto")
    with pytest.raises(ValueError, match="kind"):
        cc.loop_schedule([1.0], 2, "dynamic,0")
    with pytest.raises(ValueError, match="costs"):
        cc.loop_schedule([], 2)
    with pytest.raises(ValueError, match="costs"):
        cc.loop_schedule([1.0, -1.0], 2)
    with pytest.raises(ValueError, match="p must"):
        cc.loop_schedule([1.0], 0)
    with pytest.raises(ValueError, match="overhead"):
        cc.loop_schedule([1.0], 2, overhead=-1)
    with pytest.raises(ValueError, match="kind"):
        cc.loop_workload("sawtooth", 10)
    with pytest.raises(ValueError, match="n must"):
        cc.loop_workload("uniform", 0)


def test_spin_lock_threads_make_at_most_one_access_per_turn() -> None:
    for kind in ("tas", "ttas", "ticket"):
        trace = cc.spin_lock_trace(kind, 4)
        # round robin: the core number never repeats back to back while
        # several threads are still competing
        busy = trace[: len(trace) // 2]
        assert all(a[0] != b[0] for a, b in zip(busy, busy[1:], strict=False)), kind
    # after a release several TTAS threads see the lock free; all but one of
    # their test-and-sets fail, on top of 12 acquisitions and 12 releases
    writes = sum(op == "w" for _, op, _ in cc.spin_lock_trace("ttas", 4))
    assert writes > 24
