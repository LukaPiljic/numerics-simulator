import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="3.6 - Shared Memory and GPUs",
    css_file="../numerics.css",
    html_head_file="../chrome.html",
)


@app.cell
async def _():
    import sys

    import marimo as mo

    if sys.platform == "emscripten":
        # In the browser (Pyodide) the local package is not installed. The site
        # build (scripts/build_site.sh) puts its wheel next to this notebook.
        import micropip

        _wheel = "numprog-0.1.0-py3-none-any.whl"
        await micropip.install(
            str(mo.notebook_location() / "public" / _wheel), deps=False
        )

    from numprog import viz
    from numprog.part3.ch20_shared_memory import concurrency as cc
    from numprog.part3.ch20_shared_memory import gpu

    return cc, gpu, mo, viz


@app.cell
def _(viz):
    import inspect

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    C = viz.COLORS
    return C, inspect, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 3.6 · Shared Memory and GPUs: Races, Schedules, SIMT

    Chapter 3.4 gave every process its own memory and made communication
    explicit. Threads share one memory instead: any thread can read and
    write any variable, which is convenient and dangerous. The operating
    system and the hardware interleave the threads' instructions in an
    order nobody chooses.

    **In this chapter**

    - what goes wrong when two threads touch the same data, and what atomics,
      locks and barriers forbid;
    - what that costs on real hardware, where "memory" is a set of caches
      kept coherent by messages;
    - keeping all threads busy: Brent's bound, work stealing and OpenMP loop
      schedules;
    - one instruction for 32 lanes at once: branches, memory access and
      occupancy on a GPU;
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live. Everything
    is enumerated or simulated, because the browser has no threads. The
    memory model is sequential consistency: steps are atomic, their order is
    arbitrary.*
    """)
    return


@app.cell(hide_code=True)
def _(C, cc, mo, np, plt):
    _prog = cc.lost_update_program(atomic=False)
    _runs = cc.all_interleavings(_prog)
    _steps = ["r = x", "r += 1", "x = r"]
    _fig, (_a1, _a2) = plt.subplots(
        1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.4, 1]}
    )
    # the tree of all schedules: depth = step, leaves = final values
    _leaves = len(_runs)
    _pos = {}

    def _place(prefix, lo, hi):
        _pos[prefix] = ((lo + hi) / 2, -len(prefix))
        kids = sorted(
            {
                s[: len(prefix) + 1]
                for s, _ in _runs
                if s[: len(prefix)] == prefix and len(s) > len(prefix)
            }
        )
        if not kids:
            return
        sizes = [sum(1 for s, _ in _runs if s[: len(k)] == k) for k in kids]
        x = lo
        for k, n in zip(kids, sizes, strict=True):
            w = (hi - lo) * n / sum(sizes)
            _place(k, x, x + w)
            x += w

    _place((), 0.0, float(_leaves))
    for _p, (_x, _y) in _pos.items():
        if _p:
            _px, _py = _pos[_p[:-1]]
            _a1.plot(
                [_px, _x],
                [_py, _y],
                color=C["thread_a" if _p[-1] == 0 else "thread_b"],
                lw=1.2,
            )
    _final = {s: m["x"] for s, m in _runs}
    for _s, _v in _final.items():
        _x, _y = _pos[_s]
        _a1.plot(_x, _y, "o", ms=7, color=C["naive"] if _v == 1 else C["stable"])
    _a1.set_yticks(-np.arange(7), [f"step {k}" for k in range(7)])
    _a1.set(xticks=[], title="every schedule of two threads doing x += 1")
    _a1.plot([], [], color=C["thread_a"], label="thread A steps")
    _a1.plot([], [], color=C["thread_b"], label="thread B steps")
    _a1.legend(fontsize=8, loc="upper left")
    _vals = [m["x"] for _, m in _runs]
    _a2.bar(["x = 1 (lost update)", "x = 2"], [_vals.count(1), _vals.count(2)],
            color=[C["naive"], C["stable"]])  # fmt: skip
    _a2.set(ylabel="schedules", title=f"{len(_runs)} interleavings")
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ## 1. A data race

    Two threads each increment a shared counter, `x += 1`. In machine terms
    that is three steps: load `x` into a register, add one, store it back.
    With 3 + 3 steps there are

    $$\binom{6}{3} = 20$$

    possible schedules. The explorer runs all of them.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** {_vals.count(1)} of the {len(_runs)} schedules end
    with $x = 1$: both threads loaded 0 before either stored, and one update
    vanished; only the two schedules that run one thread completely before the
    other are correct.

    In real code the three instructions are a tiny window inside much longer
    work, so the bad interleavings are rare in time: tests pass for months,
    and a debugger changes the timing so the bug disappears.

    With an **atomic** fetch-and-add the increment is one indivisible step and
    the only outcome is
    {sorted(cc.outcomes(cc.lost_update_program(atomic=True), "x"))[0]}
    (`outcomes` checks it for every schedule). Three threads without atomics
    can end with any of
    {sorted(cc.outcomes(cc.lost_update_program(threads=3), "x"))}.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(cc, mo):
    _cases = {
        "Peterson's lock (flag + turn)": cc.peterson_program(correct=True),
        "naive lock: check the other flag, then raise mine": cc.peterson_program(
            correct=False
        ),
        "test-and-set spin lock": cc.Program.of(
            *[
                [
                    cc.tas("l", "got"),
                    cc.jump_if(lambda e: e["got"] == 1, 0),
                    cc.crit(),
                    cc.write("l", value=0),
                ]
            ]
            * 2  # fmt: skip
        ),
    }
    _rows = []
    for _name, _p in _cases.items():
        _n = len(cc.reachable_states(_p))
        _ok = cc.mutual_exclusion(_p)
        _rows.append(f"| {_name} | {_n} | {'yes' if _ok else '**no**'} |")
    mo.md(
        r"""
    ## 2. Locks, checked exhaustively

    A lock (mutex) lets only one thread at a time into its critical section.
    Can it be built from plain reads and writes? Peterson (1981) showed how
    for two threads: raise your flag, give the other thread the turn, and
    wait only while the other wants in *and* has the turn. Because the
    threads spin in loops, the explorer here does not list schedules but
    searches the whole **state space** (program counters, registers,
    memory) for a state with both threads in the critical section: explicit
    model checking.

    | algorithm | reachable states | mutual exclusion |
    |---|---|---|
    """
        + "\n".join(_rows)
        + r"""

    **What to notice:** the naive lock looks first and raises its flag
    afterwards, so both threads can look, both see the other flag down, and
    both enter. (Raising the flag first keeps them apart, but without the
    turn variable both can then wait for each other forever.) The model
    checker finds the bad interleaving among a few dozen states, where
    testing might run for weeks without hitting it.

    Hardware locks use an atomic **test-and-set** instead, which needs no
    turn variable at all. (On a real CPU, Peterson's lock also needs memory
    fences, because processors reorder independent reads and writes; the
    model here is the idealised sequentially consistent one.)
    """
    )
    return


@app.cell(hide_code=True)
def _(cc, mo, np, plt, viz):
    _fig, _axes = plt.subplots(1, 2, figsize=(9.5, 4.5))
    for _ax, _ok, _name in (
        (_axes[0], False, "naive lock"),
        (_axes[1], True, "Peterson's lock"),
    ):
        _prog = cc.peterson_program(correct=_ok)
        _len = len(_prog.threads[0])
        _crit = [_i.op for _i in _prog.threads[0]].index("crit")
        _count = np.zeros((_len + 1, _len + 1), dtype=int)
        for _pcs, *_ in cc.reachable_states(_prog):
            _count[_pcs[1], _pcs[0]] += 1
        _r, _c = np.nonzero(_count)
        _ax.add_patch(
            plt.Rectangle((_crit - 0.5, -0.5), 1, _len + 1, fc=viz.COLORS["shade"])
        )
        _ax.add_patch(
            plt.Rectangle((-0.5, _crit - 0.5), _len + 1, 1, fc=viz.COLORS["shade"])
        )
        _ax.scatter(_c, _r, s=45 * _count[_r, _c], color=viz.BLUE, zorder=3)
        _both = _count[_crit, _crit]
        _ax.add_patch(
            plt.Rectangle(
                (_crit - 0.5, _crit - 0.5),
                1,
                1,
                fill=False,
                ec=viz.ORANGE,
                lw=2.5,
                zorder=4,
            )
        )
        _ax.set(xlim=(-0.6, _len + 0.6), ylim=(-0.6, _len + 0.6), aspect="equal")
        _ax.grid(False)
        _lab = [str(_k + 1) for _k in range(_len)] + ["end"]
        _lab[_crit] = "in"
        _ax.set_xticks(range(_len + 1), _lab)
        _ax.set_yticks(range(_len + 1), _lab)
        _ax.set(xlabel="where thread A is", ylabel="where thread B is")
        _ax.set_title(f"{_name}: {'both can get in' if _both else 'never both inside'}")
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(r"""
    Every dot is a pair of program positions some schedule reaches (bigger dot:
    more combinations of memory and register contents). The orange square is the
    disaster, both threads inside. The naive lock has a dot there, Peterson's
    lock none.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(C, cc, mo, np, plt):
    _pads = [8, 16, 32, 48, 64, 128]
    _inv = [cc.simulate_coherent_caches(cc.false_sharing_trace(2, 200, p)).invalidations
            for p in _pads]  # fmt: skip
    _cores = [2, 4, 8]
    _kinds = ["tas", "ttas", "ticket"]

    def _bus(kind, cores, hold=4):
        trace = cc.spin_lock_trace(kind, cores, 3, hold)
        return cc.simulate_coherent_caches(trace).bus_transactions

    _traffic = {k: [_bus(k, c) for c in _cores] for k in _kinds}
    _long = {k: _bus(k, _cores[-1], hold=16) for k in _kinds}
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _a1.bar(
        [str(p) for p in _pads],
        _inv,
        color=[C["naive"] if v else C["stable"] for v in _inv],
    )
    _a1.set(xlabel="distance between the two counters [bytes]", ylabel="invalidations",
            title="two cores, 200 increments each")  # fmt: skip
    _w = 0.27
    for _k, _kind in enumerate(_kinds):
        _a2.bar(np.arange(3) + (_k - 1) * _w, _traffic[_kind], _w, label=_kind,
                color=[C["naive"], C["stable"], C["pairwise"]][_k])  # fmt: skip
    _a2.set_xticks(range(3), [f"{c} cores" for c in _cores])
    _a2.set(ylabel="bus transactions", title="spin locks, 3 acquisitions per core")
    _a2.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ## 3. Cache coherence and false sharing

    Every core has its own cache. To keep them consistent, a protocol like
    **MESI** tracks each cache line as Modified, Exclusive, Shared or
    Invalid: before a core may write a line, every other copy is
    invalidated, and the next reader must fetch it again over the bus.
    `simulate_coherent_caches` runs memory traces through that protocol.

    Left: two threads increment *their own* counters, which sit some bytes
    apart. Right: threads compete for one spin lock; test-and-set (TAS)
    writes on every attempt, test-and-test-and-set (TTAS) spins on reads and
    only writes when the lock looks free, a ticket lock hands out numbers.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** with both counters in one 64-byte cache line (here at
    every distance below 64 bytes, because the first counter starts a line)
    every increment after the first invalidates the other core's copy:
    {_inv[0]} invalidations for 400 increments, although the threads never
    share a variable. This is **false sharing**; padding each counter to its
    own line brings it to {_inv[-1]}.

    On the right, TAS floods the bus ({_traffic["tas"][-1]} transactions with
    8 cores) because every spinning attempt is a write. TTAS
    ({_traffic["ttas"][-1]}) and the ticket lock ({_traffic["ticket"][-1]})
    spin in their own caches and cause traffic only around each handover. So
    hold the lock four times as long and TAS needs {_long["tas"]}
    transactions, while the other two stay at {_long["ttas"]} and
    {_long["ticket"]}.

    A TTAS handover is still expensive: every waiting thread sees the lock
    free, all of them try at once, and only one succeeds. A ticket names the
    next thread, so nobody else tries; its extra traffic comes from drawing
    tickets, because the two counters share one cache line here.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(C, cc, mo, np, plt):
    _p = 2 ** np.arange(1, 11)
    _central = [cc.barrier_cost("central", int(p)) for p in _p]
    _tree = [cc.barrier_cost("tree", int(p)) for p in _p]
    _ok = all(
        cc.sense_reversing_barrier(p, 4, s)[0] for p in (2, 4, 7) for s in range(10)
    )
    _red = {p: cc.reduction_strategies(np.ones(10_000), p) for p in (1, 4, 16, 64)}
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _a1.loglog(_p, _central, "o-", color=C["naive"], label="central counter")
    _a1.loglog(_p, _tree, "s-", color=C["stable"], label="combining tree")
    _a1.set(
        xlabel="threads p", ylabel="critical path [time units]", title="one barrier"
    )
    _a1.legend(fontsize=8)
    for _name, _c, _style in (
        ("critical", C["naive"], "o-"),
        ("atomic", C["mc"], "s--"),
        ("privatize", C["stable"], "o-"),
    ):
        _times = [_red[p][_name][1] for p in _red]
        _a2.loglog(list(_red), _times, _style, color=_c, label=_name)
    _a2.set(xlabel="threads p", ylabel="modelled time", title="summing 10,000 numbers")
    _a2.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ## 4. Barriers and reductions

    A **barrier** makes every thread wait until all have arrived (the end of
    an OpenMP parallel loop). The simplest one is a shared counter that each
    thread decrements atomically; the last one flips a shared *sense* flag,
    and reversing the sense every episode lets the same barrier be reused
    safely. A **reduction** combines one value per thread, for example a
    dot product of chapter 6's CG.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** the sense-reversing barrier passed every randomised
    check ({"no thread ever left early" if _ok else "a thread left early"});
    but its $p$ atomic decrements on one counter serialise, so its cost grows
    like $p$, while a combining tree needs $2 \\log_2 p$ steps.

    For the sum, a lock around every addition is slowest, atomics are better,
    and the winner by far is to **privatise**: every thread sums its share in
    a private variable and the partial sums are combined once, in a tree
    ({_red[64]["privatize"][1]:.0f} against {_red[64]["critical"][1]:.0f} time
    units at 64 threads). The tree is the one behind the reductions of
    chapter 3.4. `reduction(+:s)` in OpenMP privatises in the same way, but
    leaves open how the partial sums are combined.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    ws_p = mo.ui.slider(steps=[2, 4, 8], value=4, label="processors p", show_value=True)
    ws_p
    return (ws_p,)


@app.cell(hide_code=True)
def _(C, cc, mo, np, plt, viz, ws_p):
    _g = cc.fork_join_graph(5)
    _T1, _Ti = _g.total_work(), _g.span()
    _p = ws_p.value
    _greedy = cc.greedy_schedule(_g, _p)
    _ws = cc.work_stealing_schedule(_g, _p, steal_cost=0.1, rng=1)
    _fig, (_a1, _a2) = plt.subplots(2, 1, figsize=(10, 2.2 + 0.7 * _p), sharex=True)
    viz.gantt(_a1, _greedy.events, _p, time_unit=1.0, unit_label="time units")
    _a1.set_title(f"greedy list scheduling: {_greedy.makespan:.1f}")
    viz.gantt(_a2, _ws.events, _p, time_unit=1.0, unit_label="time units")
    _a2.set_title(f"work stealing ({_ws.steals} steals, orange): {_ws.makespan:.1f}")
    for _a in (_a1, _a2):
        _a.axvline(cc.brent_bound(_T1, _Ti, _p), color=C["ghia"], ls="--", lw=1)
        _a.axvline(max(_T1 / _p, _Ti), color=C["reference"], ls=":", lw=1)
    _fig.tight_layout()
    _brent = cc.brent_bound(_T1, _Ti, _p)
    _within = (
        "Both schedules lie between the dotted lower bound and the dashed Brent bound."
        if max(_greedy.makespan, _ws.makespan) <= _brent + 1e-9
        else "Greedy stays within the dashed Brent bound; work stealing pays "
        "its steal costs on top."
    )
    _ps = np.array([1, 2, 4, 8, 16, 32])
    _speed = [
        _T1 / cc.work_stealing_schedule(_g, int(q), 0.1, rng=1).makespan for q in _ps
    ]
    mo.vstack(
        [
            mo.md(r"""
    ## 5. Scheduling task graphs: Brent's bound

    Many parallel programs are task graphs: a fork-join tree of
    divide-and-conquer calls, here with 32 leaves. Two numbers describe it:
    the **work** $T_1$ (total time on one processor) and the **span**
    $T_\infty$ (the longest chain of dependent tasks).

    No schedule beats $\max(T_1/p, T_\infty)$, and Brent's bound says that any
    **greedy** schedule (never idle while a task is ready) needs at most

    $$\frac{T_1}{p} + T_\infty .$$

    **Work stealing** (Cilk, TBB, OpenMP tasks) gets close without a central
    queue: each processor works on its own deque and an idle one steals the
    oldest task of a random victim.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** $T_1 = {_T1:.1f}$ and $T_\\infty = {_Ti:.1f}$, so the
    parallelism $T_1/T_\\infty$ is {_T1 / _Ti:.0f}: no number of processors
    can do better than that. {_within} Work stealing needed only
    {_ws.steals} steals: an idle processor steals the *oldest* task, the
    root of a big subtree, and then works alone for a long time. With 1, 2,
    4, 8, 16, 32 processors its speedup is
    {", ".join(f"{s:.1f}" for s in _speed)}: close to $p$ while $p$ is far
    below the parallelism, then flattening.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    ls_kind = mo.ui.dropdown(
        ["static", "static,c", "dynamic,c", "guided,c"],
        value="static",
        label="schedule",
    )
    ls_work = mo.ui.dropdown(
        ["uniform", "triangular", "heavy", "mandelbrot"],
        value="triangular",
        label="workload",
    )
    ls_chunk = mo.ui.slider(
        steps=[1, 2, 4, 8, 16], value=4, label="chunk c", show_value=True
    )
    ls_p = mo.ui.slider(
        steps=[2, 3, 4, 6, 8], value=4, label="threads p", show_value=True
    )
    mo.md(r"""
    ## 6. Splitting a parallel loop: OpenMP schedules

    The most common shared-memory program is a loop whose iterations are
    independent, `#pragma omp parallel for`. The question is only who does
    which iteration. OpenMP offers three answers:

    - `schedule(static)`: $p$ contiguous blocks of $n/p$ iterations, fixed
      before the loop starts (`static,c`: chunks of $c$ dealt round-robin);
    - `schedule(dynamic,c)`: a shared counter hands out chunks of $c$ to
      whichever thread is free first;
    - `schedule(guided,c)`: like dynamic, but each chunk is
      $\max(\lceil \text{remaining}/p \rceil, c)$: big chunks first, small
      ones at the end.

    Static costs nothing at run time; every chunk taken from the shared
    counter costs an atomic increment on a contended cache line (section
    3), drawn in orange. `loop_schedule` replays the loop as a
    discrete-event simulation. The four workloads: every iteration equal;
    iteration $i$ costing $i + 1$ (a triangular loop nest); random
    heavy-tailed costs; and the rows of a Mandelbrot image, whose cost is
    the escape-time iterations of their pixels. No schedule can beat
    $\max(T_1/p, \text{largest iteration})$, the dashed line.
    """)
    return ls_chunk, ls_kind, ls_p, ls_work


@app.cell(hide_code=True)
def _(cc, viz):
    # every workload once, so moving a control never recomputes Mandelbrot
    ls_n = 48 if viz.fast_mode() else 96
    ls_costs = {
        _w: cc.loop_workload(_w, ls_n, rng=3)
        for _w in ("uniform", "triangular", "heavy", "mandelbrot")
    }
    ls_overhead = 0.05  # dispatch cost of one chunk, as a fraction of the mean
    return ls_costs, ls_n, ls_overhead


@app.cell(hide_code=True)
def _(
    C,
    cc,
    ls_chunk,
    ls_costs,
    ls_kind,
    ls_n,
    ls_overhead,
    ls_p,
    ls_work,
    mo,
    np,
    plt,
    viz,
):
    _w = ls_costs[ls_work.value]
    _p, _c = ls_p.value, ls_chunk.value
    _oh = ls_overhead * float(_w.mean())
    _spec = {
        "static": "static",
        "static,c": f"static,{_c}",
        "dynamic,c": f"dynamic,{_c}",
        "guided,c": f"guided,{_c}",
    }
    _all = {k: cc.loop_schedule(_w, _p, v, _oh) for k, v in _spec.items()}
    _s = _all[ls_kind.value]
    _bound = _s.lower_bound

    _fig = plt.figure(figsize=(11, 4.6 + 0.35 * _p))
    _gs = _fig.add_gridspec(
        2, 2, height_ratios=[0.6 + 0.3 * _p, 2.0], width_ratios=[1.25, 1]
    )
    _a1 = _fig.add_subplot(_gs[0, :])
    viz.gantt(_a1, _s.events, _p, time_unit=1, unit_label="cost")
    _a1.set_yticks(range(_p), [f"thread {t}" for t in range(_p)])
    _a1.axvline(_bound, color=C["guide"], ls="--", lw=1)
    _a1.set_title(
        f"schedule({_spec[ls_kind.value]}): {_s.n_chunks} chunks, "
        f"makespan {_s.makespan:.0f}"
    )
    _a2 = _fig.add_subplot(_gs[1, 0])
    _a2.bar(np.arange(ls_n), _w, width=1.0, color=C["compute"])
    _a2.set(
        xlabel="iteration i",
        ylabel="cost",
        title=f"the {ls_work.value} workload, n = {ls_n}",
    )
    _a3 = _fig.add_subplot(_gs[1, 1])
    _names = list(_spec.values())
    _ms = [s.makespan for s in _all.values()]
    _a3.barh(
        _names,
        _ms,
        color=[C["selected"] if k == ls_kind.value else C["faint"] for k in _spec],
    )
    _a3.axvline(_bound, color=C["guide"], ls="--", lw=1)
    _a3.set_ylim(len(_names) - 0.5, -0.5)
    _a3.set(xlabel="makespan [cost]", title=f"all four schedules, p = {_p}")
    _fig.tight_layout()

    _best = min(_all, key=lambda k: _all[k].makespan)
    _st = _all["static"]
    _dyn, _gui = _all["dynamic,c"], _all["guided,c"]
    if _st.makespan <= _bound * (1 + 1e-9):
        _why = (
            "with equal iterations, equal blocks are equal work"
            if np.ptp(_w) == 0
            else "the image is mirror-symmetric, so its two halves cost the "
            "same although the rows do not"
        )
        _verdict = (
            f"Plain static already meets the lower bound: {_why}. The other "
            "schedules can only lose time, to dispatch costs or to chunks "
            "that do not split evenly over the threads."
        )
    elif _best == "static":
        _verdict = (
            f"Plain static is fastest here ({_st.makespan:.0f}, "
            f"{_st.makespan / _bound:.2f} times the bound): with chunks of "
            f"{_c} out of {ls_n} iterations the other schedules have too few "
            "pieces to balance, and dynamic and guided pay dispatch on top."
        )
    else:
        _verdict = (
            f"Here `{_spec[_best]}` finishes first "
            f"({_all[_best].makespan:.0f}, {_all[_best].makespan / _bound:.2f} "
            f"times the bound); plain static needs {_st.makespan:.0f}, "
            f"{_st.makespan / _bound:.2f} times the bound, because it splits "
            "the iterations evenly, not the work."
        )
    _chunk_note = (
        " Plain static ignores the chunk slider: one block per thread."
        if ls_kind.value == "static"
        else ""
    )
    _g1 = cc.loop_schedule(_w, _p, "guided", _oh).n_chunks
    _g1_est = _p * np.log(ls_n / _p) + _p
    _mw = ls_costs["mandelbrot"]
    _moh = ls_overhead * float(_mw.mean())
    _mg = cc.loop_schedule(_mw, _p, f"guided,{_c}", _moh).makespan
    _md = cc.loop_schedule(_mw, _p, f"dynamic,{_c}", _moh).makespan
    _mand = (
        f"on the Mandelbrot rows with these settings guided needs {_mg:.0f} "
        f"against {_md:.0f} for dynamic"
        if _mg > 1.01 * _md
        else "with these settings the Mandelbrot rows do not show it (guided "
        f"{_mg:.0f}, dynamic {_md:.0f}), but $p = 4$ with $c = 4$ does"
    )
    _note = mo.md(f"""
    {_verdict}{_chunk_note}

    Dynamic balances at the end but takes
    {_dyn.n_chunks} chunks from the counter, which costs
    {_dyn.n_chunks * _oh:.0f} in dispatch overhead (here {ls_overhead:.0%} of
    a mean iteration per chunk). Guided takes {_gui.n_chunks}, never more than
    dynamic, because no chunk except the last is shorter than $c$. (With
    $c = 1$ it takes {_g1}; the estimate $p \\ln(n/p) + p$ gives
    {_g1_est:.0f}.)

    Its first chunk has $\\lceil n/p \\rceil$ iterations, or $c$ if that is
    larger, and each further one is about $1 - 1/p$ times as long, until $c$
    is reached. If the expensive iterations sit in one of the long early
    chunks, no other thread can help: {_mand}.

    A small $c$ balances well and pays per chunk, a large $c$ is cheap and
    lumpy; try $c = 16$ on the triangular loop.
    """)
    viz.experiment(
        [ls_kind, ls_work, ls_chunk, ls_p],
        _fig,
        _note,
        readout=(
            "makespan / lower bound",
            f"{_s.makespan:.0f} / {_bound:.0f} ({_s.efficiency:.0%} efficiency)",
        ),
    )
    return


@app.cell(hide_code=True)
def _(gpu, mo, plt, viz):
    _w = 8
    _fr = [1.0, 0.5, 0.1]
    _if = [gpu.simd_lanes(1.0, _w, f).speedup for f in _fr]
    _ifelse = [gpu.simd_lanes((1.0, 1.0), _w, f).speedup for f in _fr]
    _lay = {u: gpu.aos_vs_soa(4096, 8, u) for u in (1, 2, 8)}
    _rare_if = (
        "an `if` without `else` is even slower than the scalar loop"
        if _if[2] < 1
        else f"an `if` without `else` gains only {_if[2]:.1f}×"
    )
    _red = gpu.gpu_reduction_steps(1_000_000, 256)
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.7))
    _small = gpu.aos_vs_soa(8, 8, 1)
    for _ax, _name, _lines in (
        (_axes[0], "AoS", _small.aos_misses),
        (_axes[1], "SoA", _small.soa_misses),
    ):
        viz.sketch(_ax)
        for _line in range(8):
            for _k in range(8):
                _record, _field = (_line, _k) if _name == "AoS" else (_k, _line)
                _ax.add_patch(
                    plt.Rectangle(
                        (_k, 7 - _line),
                        1,
                        0.8,
                        ec=viz.TEXT_SECONDARY,
                        lw=0.6,
                        fc=viz.ORANGE if _field == 0 else viz.COLORS["shade"],
                    )
                )
                _ax.text(
                    _k + 0.5,
                    7.4 - _line,
                    f"{'abcdefgh'[_field]}{_record}",
                    fontsize=8,
                    ha="center",
                    va="center_baseline",
                    color="white" if _field == 0 else viz.TEXT_SECONDARY,
                )
            if _name == "AoS" or _line == 0:
                _ax.add_patch(
                    plt.Rectangle(
                        (-0.12, 6.9 - _line), 8.24, 1, fill=False, ec=viz.BLUE, lw=1.8
                    )
                )
        _ax.set(xlim=(-0.3, 8.3), ylim=(-0.3, 8.1))
        _ax.set_title(
            f"{_name}: {_lines} cache line{'s' if _lines > 1 else ''} for field a"
        )
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(rf"""
    ## 7. Lockstep hardware: SIMD lanes and GPU warps

    Threads run independent instruction streams. Vector units and GPUs
    give that up: one instruction drives many lanes at once. A CPU SIMD
    register holds 4 to 16 numbers; a GPU **warp** is 32 threads that
    issue the same instruction together. Arithmetic is then almost free,
    and performance depends on how well control flow and data fit the
    lockstep. The module `gpu` counts passes, transactions and cache
    lines; it predicts no clock times, it compares variants.

    ### 7.1 Branches and layouts on a CPU vector unit

    A vectorised loop with an `if` computes both sides for all lanes and
    blends them under a mask (if-conversion), so masked-off lanes are
    wasted work. With {_w} lanes, and with 10 % of the lanes active,
    {_rare_if}:

    | fraction taking the branch | 100 % | 50 % | 10 % |
    |---|---|---|---|
    | speedup of `if (c) x = f(x)` | {" | ".join(f"{v:.1f}" for v in _if)} |
    | speedup of `if/else`, equal costs | {" | ".join(f"{v:.1f}" for v in _ifelse)} |

    The data layout matters as much. A loop that reads some fields of
    4096 records with 8 fields of 8 bytes loads, through chapter 8's cache
    simulator, {_lay[1].aos_misses} cache lines as an array of structures
    (AoS) for one field against {_lay[1].soa_misses} as a structure of
    arrays (SoA), {_lay[2].aos_misses} against {_lay[2].soa_misses} for
    two fields, and the same {_lay[8].aos_misses} for all eight: AoS drags
    the unused fields through the cache, SoA streams only what the loop
    reads, and consecutive SoA elements are exactly what fills a vector
    register or a warp's load (7.3).
    """),
            _fig,
            mo.md(r"""
    Eight records with fields a to h. A row is one cache line of 64 bytes; framed
    rows are loaded to read field a of all eight records.
    """),
            mo.md(rf"""
    A reduction on a GPU uses the same tree as section 4: each block of
    256 threads halves its active threads per level in shared memory,
    with a barrier after each. Summing $10^6$ numbers takes
    {_red.launches} launches with {_red.barriers} barrier levels and
    {_red.adds:,} additions (a few are padding zeros).
    """),
        ]
    )
    return


@app.cell
def _(mo):
    warp_pattern = mo.ui.dropdown(
        [
            "if (i < 128)",
            "if (i % 2)",
            "if ((i / 32) % 2)",
            "if ((i / 16) % 2)",
            "if (i < 40)",
            "switch (i % 4)",
            "if (rand() < 0.5)",
            "if (rand() < 0.03)",
        ],
        value="if (i % 2)",
        label="branch of thread i",
    )
    mo.md(r"""
    ### 7.2 Warp divergence

    A warp issues one instruction at a time for all its threads. When they
    disagree at a branch, it runs every side that at least one thread takes,
    with the other threads masked off. Unlike CPU if-conversion, a side that
    no thread takes is skipped.

    (Older GPUs had one program counter per warp and ran the sides one after
    the other. On NVIDIA GPUs from compute capability 7.0 on every thread has
    its own and the sides may interleave, but they still do not run
    together.)

    Below, 256 threads in 8 warps; each cell is a thread, coloured by the
    branch it takes.
    """)
    return (warp_pattern,)


@app.cell(hide_code=True)
def _(C, gpu, mo, np, plt, viz, warp_pattern):
    from matplotlib.colors import to_rgb

    _n, _ws = 256, 32
    _i = np.arange(_n)
    _rng = np.random.default_rng(0)
    _patterns = {
        "if (i < 128)": _i >= 128,
        "if (i % 2)": _i % 2,
        "if ((i / 32) % 2)": (_i // 32) % 2,
        "if ((i / 16) % 2)": (_i // 16) % 2,
        "if (i < 40)": _i >= 40,
        "switch (i % 4)": _i % 4,
        "if (rand() < 0.5)": _rng.random(_n) >= 0.5,
        "if (rand() < 0.03)": _rng.random(_n) >= 0.03,
    }
    _lab = np.asarray(_patterns[warp_pattern.value]).astype(int)
    _d = gpu.simt_warp_divergence(_lab, _ws)
    _roles = [C["branch_1"], C["branch_2"], C["branch_3"], C["branch_4"]]
    _img = np.array([to_rgb(_roles[k]) for k in _lab]).reshape(-1, _ws, 3)
    _fig, (_a1, _a2) = plt.subplots(
        1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [3.2, 1]}
    )
    _a1.imshow(_img, aspect="auto", interpolation="nearest")
    _a1.set_xticks(range(0, _ws, 8))
    _a1.set_yticks(range(len(_d.passes)), [f"warp {w}" for w in range(len(_d.passes))])
    _a1.grid(False)
    _a1.set(xlabel="lane", title=f"{warp_pattern.value}: branch of every thread")
    _a2.barh(
        range(len(_d.passes)),
        _d.passes,
        color=[C["selected"] if q > 1 else C["other"] for q in _d.passes],
    )
    _a2.set_ylim(len(_d.passes) - 0.5, -0.5)
    _a2.set_yticks(range(len(_d.passes)), [])
    _a2.set(xlabel="passes", title="passes per warp", xlim=(0, 4.5))
    _fig.tight_layout()

    def _eff(lab):
        return gpu.simt_warp_divergence(lab, _ws).efficiency

    _mod2 = _eff(_patterns["if (i % 2)"])
    _blk = _eff(_patterns["if ((i / 32) % 2)"])
    _rare = gpu.simt_warp_divergence(_patterns["if (rand() < 0.03)"], _ws)
    _cpu = gpu.simd_lanes((1.0, 1.0), _ws, 1.0).efficiency
    _note = mo.md(f"""
    This pattern costs {_d.total_passes} passes for {len(_d.passes)} warps, so
    {_d.efficiency:.0%} of the issued lane slots do useful work. `i % 2` and
    `(i / 32) % 2` send the same number of threads each way, but the first
    splits every warp ({_mod2:.0%} efficiency) and the second keeps every warp
    whole ({_blk:.0%}): on a GPU, branch on the warp index where you can.

    Even a rare branch is expensive: with a 3 % chance per thread,
    {int((_rare.passes > 1).sum())} of the {len(_rare.passes)} warps hold at
    least one taker and pay for both sides (on average $1 - 0.97^{{32}}$ =
    {1 - 0.97**32:.0%} of them). A CPU vector loop with if-conversion would
    pay both sides in every vector, even when all lanes agree ({_cpu:.0%} for
    an if/else with equal costs).
    """)
    viz.experiment(
        [warp_pattern],
        _fig,
        _note,
        readout=(
            "passes / lanes busy",
            f"{_d.total_passes} passes, {_d.efficiency:.0%} busy",
        ),
    )
    return


@app.cell
def _(mo):
    coal_strides = [0, 1, 2, 3, 4, 8, 16, 32, 64]
    coal_stride = mo.ui.slider(
        steps=coal_strides,
        value=1,
        label="stride (elements)",
        show_value=True,
    )
    coal_offset = mo.ui.slider(
        0, 32, value=0, label="offset (elements)", show_value=True
    )
    coal_elem = mo.ui.dropdown(
        {"float32 (4 B)": 4, "float64 (8 B)": 8},
        value="float32 (4 B)",
        label="element",
    )
    mo.md(r"""
    ### 7.3 Coalesced memory access

    When a warp loads, thread $i$ reading `x[offset + i * stride]`, the
    memory system serves the 32 addresses in aligned **segments**. A load
    costs as many transactions as distinct segments the warp touches;
    whatever else is in those segments is moved for nothing.

    We take segments of 128 bytes, one cache line, as on older devices.
    NVIDIA GPUs from compute capability 6.0 on move 32-byte pieces, which
    changes the counts and wastes less at large strides, but not the pattern.
    """)
    return coal_elem, coal_offset, coal_stride, coal_strides


@app.cell(hide_code=True)
def _(C, coal_elem, coal_offset, coal_stride, coal_strides, gpu, mo, np, plt, viz):
    _ws, _seg = 32, 128
    _eb, _off, _st = coal_elem.value, coal_offset.value, coal_stride.value
    _addr = gpu.strided_addresses(_ws, _st, _eb, _off)
    _t = int(gpu.coalescing(_addr, _ws, _seg)[0])
    _useful = np.unique(_addr).size * _eb
    _eff = _useful / (_t * _seg)
    _strides = coal_strides
    _ts = [int(gpu.coalescing(gpu.strided_addresses(_ws, s, _eb, _off), _ws, _seg)[0])
           for s in _strides]  # fmt: skip
    _rand = np.random.default_rng(5).integers(0, 2**24, 32 * _ws) // _eb * _eb
    _t_rand = float(gpu.coalescing(_rand, _ws, _seg).mean())

    _fig, (_a1, _a2) = plt.subplots(
        1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    for _s in np.unique(_addr // _seg):
        _a1.axvspan(_s * _seg, (_s + 1) * _seg, color=C["shade"], lw=0)
        _a1.axvline(_s * _seg, color=C["faint"], lw=0.8)
    _a1.plot(_addr, np.arange(_ws), "o", ms=4, color=C["stable"])
    _a1.set(
        xlabel="byte address",
        ylabel="lane",
        title=f"one warp: {_t} segment{'s' if _t > 1 else ''} touched (shaded)",
    )
    _a2.bar(
        [str(s) for s in _strides] + ["rand"],
        _ts + [_t_rand],
        color=[C["selected"] if s == _st else C["other"] for s in _strides]
        + [C["reference"]],
    )
    _a2.set(
        xlabel="stride",
        ylabel="transactions per warp",
        title=f"offset {_off}, {_eb}-byte elements",
    )
    _fig.tight_layout()

    _t1 = int(gpu.coalescing(gpu.strided_addresses(_ws, 1, _eb, 0), _ws, _seg)[0])
    _tmis = int(gpu.coalescing(gpu.strided_addresses(_ws, 1, _eb, 1), _ws, _seg)[0])
    _t0 = _ts[_strides.index(0)]
    _note = mo.md(f"""
    Stride {_st} with offset {_off} needs {_t}
    transaction{"s" if _t > 1 else ""} per warp and uses {_eff:.0%} of the
    bytes it moves. Consecutive {_eb}-byte elements from an aligned start need
    {_t1} (32 × {_eb} bytes = {32 * _eb} bytes), and a start shifted by one
    element splits the same load over {_tmis}.

    Once the stride reaches {_seg // _eb} elements every thread gets its own
    segment: {max(_ts)} transactions, almost all bytes wasted, like random
    gathers ("rand", {_t_rand:.1f} on average). Stride 0 is a broadcast: all
    threads read one word, {_t0} transaction. This is the AoS/SoA question of
    7.1 again: reading one field of an array of structures is a strided load.
    """)
    viz.experiment(
        [coal_stride, coal_offset, coal_elem],
        _fig,
        _note,
        readout=("transactions per warp", f"{_t} ({_eff:.0%} of bytes used)"),
    )
    return


@app.cell
def _(gpu, mo):
    _L = gpu.GPULimits()
    occ_tpb = mo.ui.slider(
        steps=list(range(32, 1025, 32)),
        value=256,
        label="threads per block",
        show_value=True,
    )
    occ_regs = mo.ui.slider(
        0, 255, value=64, label="registers per thread", show_value=True
    )
    occ_smem = mo.ui.slider(
        0, 160, step=4, value=0, label="shared memory per block [KiB]", show_value=True
    )
    mo.md(rf"""
    ### 7.4 Occupancy

    A GPU hides the latency of memory (hundreds of cycles) by switching
    between warps: while one waits, another computes. How many warps a
    streaming multiprocessor (SM) keeps resident depends on what each
    block needs. Blocks are placed whole, and each resource caps their
    number: threads ({_L.max_threads_per_sm} per SM), blocks
    ({_L.max_blocks_per_sm}), registers ({_L.regs_per_sm:,}, handed out
    per warp in units of {_L.reg_alloc_unit}) and shared memory
    ({_L.smem_per_sm // 1024} KiB). The smallest cap wins; **occupancy** is
    the resident warps over the maximum of
    {_L.max_threads_per_sm // _L.warp_size}.
    """)
    return occ_regs, occ_smem, occ_tpb


@app.cell(hide_code=True)
def _(C, gpu, mo, np, occ_regs, occ_smem, occ_tpb, plt, viz):
    _tpb, _r, _sm = occ_tpb.value, occ_regs.value, occ_smem.value * 1024
    _o = gpu.occupancy(_tpb, _r, _sm)
    _by = _o.blocks_by_limit
    _rs = np.arange(0, 256)
    _curve = [gpu.occupancy(_tpb, int(r), _sm).occupancy for r in _rs]

    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    _a1.barh(
        list(_by),
        list(_by.values()),
        color=[C["selected"] if k == _o.limiter else C["other"] for k in _by],
    )
    _a1.axvline(_o.blocks_per_sm, color=C["guide"], ls="--", lw=1)
    _a1.set_ylim(len(_by) - 0.5, -0.5)
    _a1.set(
        xlabel="blocks per SM this resource allows",
        title=f"{_o.blocks_per_sm} blocks × {-(-_tpb // 32)} warps resident",
    )
    _a2.step(_rs, _curve, where="post", color=C["stable"])
    _a2.plot([_r], [_o.occupancy], "o", ms=8, color=C["selected"])
    _a2.set(
        xlabel="registers per thread",
        ylabel="occupancy",
        ylim=(0, 1.05),
        title=f"occupancy for {_tpb} threads/block",
    )
    _fig.tight_layout()

    _keep = int(max(r for r, v in zip(_rs, _curve, strict=True) if v >= _o.occupancy))
    _full = _rs[np.array(_curve) >= 1.0]
    _full_txt = (
        f"Full occupancy needs at most {int(_full.max())} registers per thread "
        "with this block size and shared memory."
        if _full.size
        else "No register count reaches full occupancy with this block size "
        "and shared memory."
    )
    _resident = (
        "Not even one block fits on the SM (limited by "
        f"**{_o.limiter}**): this kernel cannot be launched."
        if _o.blocks_per_sm == 0
        else f"{_o.active_warps} of {_o.max_warps} warps are resident "
        f"({_o.occupancy:.0%}), limited by **{_o.limiter}**. The kernel could "
        f"use up to {_keep} registers per thread before occupancy drops below "
        "that: the curve on the right falls in steps, because blocks only fit "
        "whole."
    )
    _note = mo.md(f"""
    {_resident} {_full_txt}

    High occupancy is a means, not the goal: a kernel with enough independent
    instructions per thread can hide latency at 50 %, and spilling registers
    to memory to gain occupancy often costs more than it saves.

    Try 1024 threads per block with 32 registers per thread and no shared
    memory: two blocks fill the SM. One register more keeps the second block
    out and halves the occupancy, and above 64 registers not even one fits.
    """)
    viz.experiment(
        [occ_tpb, occ_regs, occ_smem],
        _fig,
        _note,
        readout=("occupancy", f"{_o.occupancy:.0%} ({_o.limiter})"),
    )
    return


@app.cell(hide_code=True)
def _(cc, gpu, inspect, mo):
    _funcs = [
        cc.reachable_states,
        cc.simulate_coherent_caches,
        cc.work_stealing_schedule,
        cc.loop_schedule,
        gpu.coalescing,
        gpu.occupancy,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 8. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part3/ch20_shared_memory/`) and tested in
    `tests/part3/ch20_shared_memory/`.
    """),
            mo.accordion(
                {
                    f"`{_f.__module__.rsplit('.', 1)[-1]}.{_f.__name__}`": mo.md(
                        f"```python\n{inspect.getsource(_f)}\n```"
                    )
                    for _f in _funcs
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Three takeaways

    1. **A data race is an interleaving you did not think of.** Reason
       about all of them (or let a model checker do it), never about the
       likely ones.
    2. **Memory traffic is the price.** Atomics, locks and barriers all
       end up as cache-line traffic; false sharing makes independent data
       pay the same price, and padding fixes it. On lockstep hardware the
       same holds for layout: SoA and coalesced loads move only the bytes
       the lanes use.
    3. **Balance decides parallel time.** $T_1/p + T_\infty$ is reachable
       by any greedy schedule, and work stealing gets there without a
       central bottleneck. For loops, static is free: plain static
       balances only when equal blocks are equal work, small round-robin
       chunks (`static,c`) also even out costs that vary smoothly. Dynamic
       balances irregular loops at a cost per chunk; guided takes fewer
       chunks, but a long early one can hold up the loop. In a warp,
       threads that branch apart wait for each other.

    ## 10. Connections

    Chapter 8 (caches, SIMD) and its
    [bonus](https://lukapiljic.github.io/numerics-explorer/08_bonus_hardware/) (the
    roofline, Numba's `prange`), chapter 3.4
    (message passing, the same reduction trees as allreduce), chapter 3.5
    (the reductions inside parallel CG), and in the follow-up project
    chapter 26 (data-parallel training, where the reduction is an allreduce
    of gradients).
    """)
    return


@app.cell
def _(mo):
    from numprog import exercises

    _names = exercises.names(20)
    practice_kind = mo.ui.dropdown(options=_names, value=_names[0], label="exercise")
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 11. Practice

    Races, scheduling bounds and memory traffic, with new numbers each time.
    "Printable worksheet" downloads six exercises as a PDF, with the solutions
    on separate pages.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # a cell of its own: marimo refuses to read practice_new.value on the click
    # if the button is made in the cell that makes practice_new
    practice_sheet = mo.download(
        data=lambda: exercises.worksheet_pdf([20], count=6, seed=practice_new.value),
        filename="worksheet_3.6.pdf",
        mimetype="application/pdf",
        label="Printable worksheet (PDF)",
    )
    return (practice_sheet,)


@app.cell(hide_code=True)
def _(exercises, mo, practice_kind, practice_new, practice_sheet):
    practice_ex = exercises.make(practice_kind.value, seed=practice_new.value)
    practice_inputs = mo.ui.dictionary(
        {_f.name: mo.ui.text(label=_f.label) for _f in practice_ex.fields}
    )
    mo.vstack(
        [
            mo.hstack(
                [practice_kind, practice_new, practice_sheet], justify="start", gap=1
            ),
            mo.md(practice_ex.question_markdown()),
            practice_inputs.vstack(),
        ]
    )
    return practice_ex, practice_inputs


@app.cell(hide_code=True)
def _(mo, practice_ex, practice_inputs):
    mo.vstack(
        [
            mo.md(practice_ex.feedback_markdown(practice_inputs.value)),
            mo.accordion(
                {
                    "Show the solution step by step": mo.md(
                        practice_ex.solution_markdown()
                    )
                }
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
