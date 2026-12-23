import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="3.4 - Parallel Algorithms",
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
    from numprog.part1.ch06_iterative_methods import iterative as it
    from numprog.part3.ch19_parallel_algorithms import comm as cm
    from numprog.part3.ch19_parallel_algorithms import parallel as par

    return cm, it, mo, par, viz


@app.cell
def _(viz):
    import inspect

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()

    # default machine model for the whole chapter: 2 µs latency, 1 GB/s,
    # 1 GFLOP/s per core (round numbers of the right order for a cluster
    # node pair; the sliders in 3.1, 7.3 and 8 set their own values)
    ALPHA, BETA, GAMMA = 2e-6, 1e-9, 1e-9
    US = 1e-6

    def factor_grid(p):
        """px x py with px >= py and px * py = p, as square as possible."""
        _py = int(np.sqrt(p))
        while p % _py:
            _py -= 1
        return p // _py, _py

    return ALPHA, BETA, GAMMA, US, factor_grid, inspect, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 3.4 · Parallel Algorithms and Performance Models

    Chapter 8 measured threads on one laptop and hit the memory wall after a
    few cores. Large simulations run on thousands of processes with
    separate memories, connected by a network. Each process owns a piece of
    the data, and the only way to see someone else's piece is a message.

    This chapter runs such programs in a **simulator**: every process
    ("rank") is a Python generator, and a virtual clock per rank charges
    $\alpha + m\beta$ for a message of $m$ bytes and $\gamma$ per flop.

    The numbers the ranks compute are real (the parallel Jacobi below is
    *bitwise* the serial one). The times are model times, exact enough to
    reason with.

    **In this chapter**

    - how far parallel programs can scale: Amdahl, Gustafson, and the cost of
      one message;
    - message passing: ping-pong, deadlock, collective operations, process
      grids and one-sided communication;
    - domain decomposition and parallel CG: surface against volume, and the
      price of a dot product;
    - turning chains into trees (prefix sums), and testing which loops may
      run in parallel;
    - practice exercises with checked answers at the end.

    *Move the sliders and change the inputs, all plots update live. Only 7.4
    shows measurements stored with the package.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Problem and intuition

    A parallel program for distributed memory is written once and started
    $p$ times (**SPMD**, single program, multiple data). Copy number
    $r \in \{0, \dots, p-1\}$ knows its rank and decides from it which part
    of the work is its own. Three costs decide whether it is fast:

    | cost | model | typical value |
    |---|---|---|
    | computing | $\gamma$ per flop | 1 ns (1 GFLOP/s, scalar code) |
    | starting a message (latency) | $\alpha$ | 1–10 µs on a cluster network |
    | moving data (inverse bandwidth) | $\beta$ per byte | 0.1–1 ns (1–10 GB/s) |
    """)
    return


@app.cell(hide_code=True)
def _(plt, viz):
    _fig, _ax = plt.subplots(figsize=(8.5, 2.9))
    viz.sketch(_ax, equal=False)
    _ax.set(xlim=(-0.1, 10.1), ylim=(-0.75, 3.1))
    for _r in range(4):
        _x, _on = 2.6 * _r, _r in (1, 2)
        _ax.add_patch(
            plt.Rectangle(
                (_x, 0.55),
                2.1,
                2.4,
                fc=viz.COLORS["shade"],
                ec=viz.TEXT_SECONDARY,
                lw=1.2,
            )
        )
        _ax.text(_x + 1.05, 2.6, f"rank {_r}", ha="center", weight="bold")
        _ax.text(_x + 1.05, 2.15, "own program", ha="center", color=viz.TEXT_SECONDARY)
        _ax.text(_x + 1.05, 1.65, "own memory", ha="center", color=viz.TEXT_SECONDARY)
        for _k in range(4):
            _hot = (_r, _k) == (1, 3)
            _ax.add_patch(
                plt.Rectangle(
                    (_x + 0.25 + 0.4 * _k, 0.95),
                    0.4,
                    0.45,
                    ec=viz.TEXT_SECONDARY,
                    lw=0.8,
                    fc=viz.ORANGE
                    if _hot or (_r, _k) == (2, 0)
                    else viz.COLORS["class_1_region"],
                )
            )
    _ax.plot(
        [0, 9.9], [-0.1, -0.1], color=viz.COLORS["faint"], lw=9, solid_capstyle="round"
    )
    _ax.text(0.1, -0.62, "network", color=viz.TEXT_SECONDARY)
    _ax.plot([4.25, 4.25, 5.65], [0.95, -0.1, -0.1], color=viz.ORANGE, lw=2.5)
    viz.arrow(_ax, (5.65, -0.1), (5.65, 0.93), color=viz.ORANGE, linewidth=2.5)
    _ax.text(
        4.95,
        -0.62,
        "one message of m bytes: α + mβ",
        color=viz.ORANGE,
        ha="center",
        weight="bold",
    )
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    One message start costs as much as thousands of flops. A good parallel
    algorithm therefore (1) gives every rank the same amount of work,
    (2) sends few messages, and (3) sends few bytes. For small messages (2)
    matters more than (3), for large ones it is the other way round.

    The simulator's rules (module docstring of `parallel.py`):

    - `yield comm.send(dst, x)` blocks until rank `dst` posts the matching
      receive (**synchronous**, like `MPI_Ssend`); `x = yield comm.recv(src)`
      blocks until the data has arrived.
    - `isend`/`irecv` return a request at once; `wait` blocks on it.
      `sendrecv` sends and receives at the same time.
    - A transfer starts when both sides have posted and takes
      $\alpha + m\beta$. A rank can send and receive any number of messages
      at once (no network contention).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    f_slider = mo.ui.slider(
        0.0, 0.3, step=0.01, value=0.05, label="serial fraction f", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 2. Speedup laws

    ### 2.1 Amdahl and Gustafson

    If a fraction $f$ of the one-process run time is serial, $p$ processes
    reach at most

    $$S_\text{Amdahl}(p) = \frac{1}{f + \dfrac{1-f}{p}} \;<\; \frac1f
    \qquad\text{(strong scaling: fixed problem)}.$$

    Gustafson turned the question around: if every process keeps the same
    amount of work, the problem grows with $p$, and with $f$ the serial
    share of the *parallel* run,

    $$S_\text{Gustafson}(p) = f + (1-f)\,p
    \qquad\text{(weak scaling: fixed work per process)}.$$

    The **efficiency** $E = S/p$ is the share of the processors' time that
    does useful work.
    """),
            f_slider,
        ]
    )
    return (f_slider,)


@app.cell(hide_code=True)
def _(f_slider, mo, np, par, plt, viz):
    _f = f_slider.value
    _p = np.arange(1, 129)
    _sa = par.amdahl_speedup(_f, _p)
    _sg = par.gustafson_speedup(_f, _p)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.9))
    _ax1.plot(_p, _p, ":", color=viz.COLORS["reference"], label="ideal S = p")
    _ax1.plot(_p, _sg, color=viz.COLORS["gustafson"], label="Gustafson")
    _ax1.plot(_p, _sa, color=viz.COLORS["amdahl"], label="Amdahl")
    if _f > 0:
        _ax1.axhline(1 / _f, color=viz.COLORS["amdahl"], linestyle="--", lw=1)
    _ax1.set(xlabel="processes p", ylabel="speedup S", title=f"f = {_f:.2f}")
    _ax1.legend(fontsize=8)
    _ax2.plot(_p, par.efficiency(_sg, _p), color=viz.COLORS["gustafson"])
    _ax2.plot(_p, par.efficiency(_sa, _p), color=viz.COLORS["amdahl"])
    _ax2.set(xlabel="processes p", ylabel="efficiency E = S / p", ylim=(0, 1.05))
    _ax2.set_title("Efficiency")
    _fig.tight_layout()

    _half = next((int(q) for q, e in zip(_p, _sa / _p, strict=True) if e < 0.5), None)
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    With $f = {_f:.2f}$: Amdahl gives $S(128) = {_sa[-1]:.1f}$
    {"(limit $1/f = " + f"{1 / _f:.1f}" + "$)" if _f > 0 else ""}, Gustafson
    $S(128) = {_sg[-1]:.1f}$.
    {f"Amdahl's efficiency drops below 50 % at p = {_half}." if _half else ""}

    **What to notice:** even 5 % serial code caps a fixed problem at a
    speedup of 20, so with 128 processes most of the machine waits. Both
    laws are right; they answer different questions. Codes on big machines
    are often judged by weak scaling: more processes are used to solve a
    larger problem (a finer grid) in the same time, not the same problem
    faster.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    alpha_us = mo.ui.slider(
        0.5, 20.0, step=0.5, value=2.0, label="latency α [µs]", show_value=True
    )
    bandwidth = mo.ui.slider(
        0.5, 25.0, step=0.5, value=1.0, label="bandwidth 1/β [GB/s]", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 3. The latency–bandwidth model

    ### 3.1 One message

    A message of $m$ bytes takes $T(m) = \alpha + m\beta$. The size where
    both terms are equal, $m_{1/2} = \alpha/\beta$, splits messages into
    *latency-bound* (much shorter: their number counts) and
    *bandwidth-bound* (much longer: their bytes count). Sending one message
    of $2m$ bytes is cheaper than sending two of $m$ bytes one after the
    other, by one $\alpha$.
    """),
            mo.hstack([alpha_us, bandwidth], justify="start", gap=2),
        ]
    )
    return alpha_us, bandwidth


@app.cell(hide_code=True)
def _(alpha_us, bandwidth, mo, np, par, plt, viz):
    _a, _b = alpha_us.value * 1e-6, 1e-9 / bandwidth.value
    _m = np.logspace(0, 9, 200)
    _t = par.message_time(_m, _a, _b)
    _half = _a / _b
    _fig, _ax = plt.subplots(figsize=(7.5, 3.8))
    _ax.loglog(_m, _t * 1e6, color=viz.COLORS["comm"], label="α + m β")
    _ax.loglog(_m, np.full_like(_m, _a * 1e6), "--", color=viz.COLORS["reference"])
    _ax.loglog(_m, _m * _b * 1e6, ":", color=viz.COLORS["reference"])
    _ax.axvline(_half, color=viz.COLORS["compute"], lw=1, label="m½ = α / β")
    _ax.set(xlabel="message size m [bytes]", ylabel="time [µs]")
    _ax.set_title("Time of one message")
    _ax.legend(fontsize=8)
    _fig.tight_layout()

    def _fmt(b):
        for _u, _s in (("MB", 1e6), ("kB", 1e3)):
            if b >= _s:
                return f"{b / _s:.3g} {_u}"
        return f"{b:.3g} bytes"

    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    $m_{{1/2}} =$ {_fmt(_half)}, that is {_half / 8:.0f} doubles. One double
    costs {par.message_time(8, _a, _b) * 1e6:.2f} µs; a whole column of a
    $10^4 \times 10^4$ grid (80 kB) costs
    {par.message_time(8e4, _a, _b) * 1e6:.1f} µs.

    **What to notice:** far below $m_{{1/2}}$ the line is flat: a message of
    $m_{{1/2}}/100$ bytes costs only 1 % more than an empty one. Algorithms
    for short messages (a dot product's single number) must minimise the
    *number* of messages; algorithms for long ones (a gradient of $10^8$
    weights) the *bytes per process*.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Message passing in the simulator

    ### 4.1 Ping-pong

    The classic first program: rank 0 sends an array to rank 1, which doubles
    it and sends it back. Both ranks run the same function and branch on
    their rank:

    ```python
    def ping_pong(comm, n):
        if comm.rank == 0:
            yield comm.compute(2 * n)           # prepare the data
            yield comm.send(1, np.ones(n))
            back = yield comm.recv(1)
            return back.sum()
        x = yield comm.recv(0)
        yield comm.compute(n)                   # x -> 2 x
        yield comm.send(0, 2 * x)

    result = par.run_spmd(ping_pong, 2, 10_000, alpha=..., beta=..., gamma=...)
    ```

    The timeline shows, per rank, computing (blue), transferring (orange)
    and waiting for a partner (grey).
    """)
    return


@app.cell(hide_code=True)
def _(ALPHA, BETA, GAMMA, US, mo, np, par, plt, viz):
    def _ping_pong(comm, n):
        if comm.rank == 0:
            yield comm.compute(2 * n)
            yield comm.send(1, np.ones(n))
            back = yield comm.recv(1)
            return float(back.sum())
        x = yield comm.recv(0)
        yield comm.compute(n)
        yield comm.send(0, 2 * x)
        return None

    _n = 10_000
    _res = par.run_spmd(_ping_pong, 2, _n, alpha=ALPHA, beta=BETA, gamma=GAMMA)
    _fig, _ax = plt.subplots(figsize=(8, 1.9))
    viz.gantt(_ax, _res.events, 2)
    _ax.set_title("Ping-pong of 10 000 doubles")
    _fig.tight_layout()
    _msg = par.message_time(8 * _n, ALPHA, BETA)
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Rank 0 gets back {_res.values[0]:.0f} (= 2 · {_n}). Model time
    {_res.time / US:.1f} µs: compute {3 * _n * GAMMA / US:.0f} µs plus two
    messages of {_msg / US:.1f} µs each ({_res.messages} messages,
    {_res.bytes_sent} bytes in total).

    **What to notice:** rank 1 is idle until the data arrives, and rank 0 is
    idle while rank 1 works. In a two-rank ping-pong nobody computes and
    communicates at the same time: the dependency chain is serial. The rest
    of the chapter is about breaking such chains.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    deadlock_choice = mo.ui.dropdown(
        options=[
            "both ranks send first",
            "rank 0 sends first, rank 1 receives first",
            "both use sendrecv",
            "both use isend + irecv + wait",
        ],
        value="both ranks send first",
        label="exchange pattern",
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 4.2 Deadlock

    Two neighbours want to swap their boundary values. The obvious code,
    "send mine, then receive yours", hangs forever with synchronous sends:
    each rank waits for the other to receive. Real MPI usually buffers
    small messages and hides the bug until the messages grow. The simulator
    always enforces the synchronous rule, so the bug shows up at once.
    """),
            deadlock_choice,
        ]
    )
    return (deadlock_choice,)


@app.cell(hide_code=True)
def _(ALPHA, BETA, US, deadlock_choice, mo, np, par, plt, viz):
    _mode = deadlock_choice.value

    def _swap(comm):
        other = 1 - comm.rank
        mine = np.full(1000, float(comm.rank))
        if _mode == "both ranks send first":
            yield comm.send(other, mine)
            theirs = yield comm.recv(other)
        elif _mode.startswith("rank 0 sends first"):
            if comm.rank == 0:
                yield comm.send(other, mine)
                theirs = yield comm.recv(other)
            else:
                theirs = yield comm.recv(other)
                yield comm.send(other, mine)
        elif _mode == "both use sendrecv":
            theirs = yield comm.sendrecv(other, mine, other)
        else:
            s = yield comm.isend(other, mine)
            r = yield comm.irecv(other)
            theirs = (yield comm.wait(s, r))[1]
        return float(theirs[0])

    try:
        _res = par.run_spmd(_swap, 2, alpha=ALPHA, beta=BETA)
        _fig, _ax = plt.subplots(figsize=(8, 1.9))
        viz.gantt(_ax, _res.events, 2)
        _ax.set_title(_mode)
        _fig.tight_layout()
        _out = mo.vstack(
            [
                _fig,
                mo.md(
                    f"Rank 0 received {_res.values[0]:.0f}, rank 1 received "
                    f"{_res.values[1]:.0f}; time {_res.time / US:.1f} µs."
                ),
            ]
        )
    except par.DeadlockError as _err:
        _out = mo.callout(mo.md(f"**DeadlockError:** {_err}"), kind="danger")

    mo.vstack(
        [
            _out,
            mo.md(r"""
    **What to notice:** ordering the calls (rank 0 sends first) works but
    serialises the swap: two message times. `sendrecv` and the non-blocking
    pair let both directions travel at once, one message time, which is why
    every halo exchange below uses them.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    coll_p = mo.ui.slider(
        steps=[2, 4, 8, 16, 32, 64], value=16, label="processes p", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 5. Collective operations

    Some patterns occur in every parallel code: send one value to everybody
    (**broadcast**), combine everybody's values (**reduce**, and
    **allreduce** when everybody needs the result), collect everybody's
    blocks (**allgather**). Their algorithms trade messages against bytes:

    | algorithm | rounds | time ($L = \lceil\log_2 p\rceil$) |
    |---|---|---|
    | binomial broadcast | $L$ | $L(\alpha + m\beta)$ |
    | allreduce, recursive doubling | $\log_2 p$ | $\log_2 p\,(\alpha + m\beta)$ |
    | allreduce, ring | $2(p-1)$ | $2(p-1)\alpha + 2\,\dfrac{p-1}{p}\,m\beta$ |
    | allreduce = reduce + broadcast | $2L$ | $2L(\alpha + m\beta)$ |

    In the ring every process sends less than $2m$ bytes, however large $p$
    is, but it pays $2(p-1)$ latencies. The dots in the plot are
    simulated runs; the lines are the formulas.
    """),
            coll_p,
        ]
    )
    return (coll_p,)


@app.cell(hide_code=True)
def _(ALPHA, BETA, US, coll_p, mo, np, par, plt, viz):
    _p = coll_p.value
    _ns = np.unique(np.logspace(0, 7, 120).astype(int))
    # broadcast first and wide: for p a power of two (and no flops counted)
    # recursive doubling costs exactly a broadcast and is drawn dashed on top
    _algs = {
        "bcast_binomial": ("broadcast (binomial)", "binomial"),
        "allreduce_reduce_bcast": ("reduce + broadcast", "reduce_bcast"),
        "allreduce_ring": ("ring", "ring"),
        "allreduce_recursive_doubling": ("recursive doubling", "recursive_doubling"),
    }
    _style = {
        "bcast_binomial": {"lw": 5, "alpha": 0.45},
        "allreduce_recursive_doubling": {"ls": "--"},
    }

    def _sim(name, n):
        _fn = par.COLLECTIVES[name]

        def _prog(comm):
            return (yield from _fn(comm, np.ones(n)))

        return par.run_spmd(_prog, _p, alpha=ALPHA, beta=BETA).time

    _fig, _ax = plt.subplots(figsize=(7.8, 4.0))
    for _name, (_label, _role) in _algs.items():
        _t = [par.collective_cost(_name, _p, int(_n), ALPHA, BETA) for _n in _ns]
        _ax.loglog(
            8 * _ns,
            np.array(_t) / US,
            color=viz.COLORS[_role],
            label=_label,
            **_style.get(_name, {}),
        )
        # every rank holds the message, so stay below 2^24 doubles in all
        _nsim = [_p * 4**k for k in range(0, 9, 2) if _p * _p * 4**k <= 2**24]
        _ax.plot(
            [8 * n for n in _nsim],
            [_sim(_name, n) / US for n in _nsim],
            "o",
            color=viz.COLORS[_role],
            markersize=4,
        )
    _ax.set(xlabel="message size m [bytes]", ylabel="time [µs]")
    _ax.set_title(f"Allreduce and broadcast on p = {_p} (lines: formula, dots: run)")
    _ax.legend(fontsize=8)
    _fig.tight_layout()

    _L = np.log2(_p)
    _den = (_L - 2 * (_p - 1) / _p) * BETA
    _cross = (2 * (_p - 1) - _L) * ALPHA / _den if _den > 0 else np.inf
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    For $p = {_p}$ the ring overtakes recursive doubling at messages of
    about {"%.0f kB" % (_cross / 1e3) if np.isfinite(_cross) else "∞ (never)"}.

    **What to notice:** for short messages (left) the time is a staircase of
    latencies, and the ring's $2(p-1)$ of them lose. For long messages (right)
    only bytes count. Per process the ring sends

    $$2\,\frac{{p-1}}{{p}}\,m < 2m$$

    bytes, and from $p = 4$ on this beats the tree algorithms with their
    $\log_2 p$ rounds of $m$ bytes, more clearly the larger $p$ is. (At
    $p = 2$ recursive doubling sends just as few bytes, in one message less.)

    With $p$ a power of two and the additions not counted, as here,
    recursive doubling costs exactly as much as a broadcast, yet everybody
    ends up with the *sum*: every rank sends in every round, where the
    broadcast tree leaves most ranks idle in the early rounds.

    This is why the dot products of CG (8 bytes) use trees, and why the
    gradients in data-parallel training (megabytes) use rings. For the
    powers of two shown here, reduce plus broadcast is never the best
    choice. Its merit is that it works for every $p$: for $p = 6$, where this
    recursive doubling is not available, it beats the ring on short messages.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(ALPHA, BETA, GAMMA, mo, np, par, plt, viz):
    def _ring(comm):
        return (yield from par.allreduce_ring(comm, np.ones(40_000)))

    _res = par.run_spmd(_ring, 4, alpha=ALPHA, beta=BETA, gamma=GAMMA)
    _fig, _ax = plt.subplots(figsize=(8, 2.4))
    viz.gantt(_ax, _res.events, 4)
    _ax.set_title("Ring allreduce of 40 000 doubles on 4 ranks")
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(r"""
    The first three steps are the reduce-scatter (every transfer is followed
    by adding the incoming chunk), the last three the allgather. All ranks
    are busy all the time: nobody waits, every link carries a quarter of the
    vector in each step.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Communicators, process grids and one-sided communication

    ### 6.1 Sub-communicators and Cartesian grids

    So far every collective involved all $p$ ranks. Real codes rarely work
    that way. A matrix distributed over a $p_x \times p_y$ **process grid**
    sums along its rows and broadcasts along its columns; a stencil code
    talks only to its four grid neighbours. MPI expresses this with
    **communicators**: a group of ranks with its own numbering
    $0, \dots, \text{size}-1$ and its own message space, so a reduction over
    one row never sees the messages of another row or of a column.

    ```python
    def program(comm, dims, periods):
        grid = comm.cart_create(dims, periods)       # no messages needed
        i, j = grid.cart_coords()                    # rank = i * py + j
        row = yield from comm.split(color=i, key=j)  # collective: allgather
        col = grid.cart_sub((True, False))           # keep dimension 0
        up, down = grid.cart_shift(0, 1)             # (source, dest)
        left, right = grid.cart_shift(1, 1)
        s = yield from par.allreduce_ring(row, x)    # sums over my row only
    ```

    All three are collective: every rank must call them, in the same order.
    `split` also needs messages (every rank must learn everybody's colour);
    `cart_create` and `cart_sub` are here pure arithmetic on the coordinates.

    `dims_create` picks the most square grid for $p$: on a square domain this
    gives the most square blocks, which have the shortest boundaries
    (section 7). Off the edge of a non-periodic grid `cart_shift` returns
    `None` (`MPI_PROC_NULL`); on a periodic grid (a torus) the neighbour
    wraps around.
    """)
    return


@app.cell
def _(mo):
    grid_p = mo.ui.slider(
        steps=[4, 6, 8, 9, 12, 16, 24, 32], value=12, label="processes p",
        show_value=True,
    )  # fmt: skip
    grid_periodic = mo.ui.checkbox(value=False, label="periodic (torus)")
    return grid_p, grid_periodic


@app.cell
def _(grid_p, mo):
    grid_rank = mo.ui.slider(
        0, grid_p.value - 1, value=min(5, grid_p.value - 1), label="rank",
        show_value=True,
    )  # fmt: skip
    return (grid_rank,)


@app.cell(hide_code=True)
def _(ALPHA, BETA, cm, grid_p, grid_periodic, grid_rank, mo, np, par, plt, viz):
    _p, _per = grid_p.value, grid_periodic.value
    # a quick move can still send a rank of the larger grid before
    _r = min(grid_rank.value, _p - 1)
    _dims = cm.dims_create(_p, 2)
    _px, _py = _dims

    def _grid_program(comm, dims, periods):
        grid = comm.cart_create(dims, periods)
        i, j = grid.cart_coords()
        row = yield from comm.split(color=i, key=j)
        col = grid.cart_sub((True, False))
        mine = np.array([float(comm.rank)])
        row_sum = yield from par.allreduce_ring(row, mine)
        col_sum = yield from par.allreduce_ring(col, mine)
        return {
            "coords": (i, j),
            "row": row.group,
            "col": col.group,
            "vertical": grid.cart_shift(0, 1),
            "horizontal": grid.cart_shift(1, 1),
            "sums": (float(row_sum[0]), float(col_sum[0])),
        }

    _res = cm.run_spmd(_grid_program, _p, _dims, (_per, _per), alpha=ALPHA, beta=BETA)
    _me = _res.values[_r]
    _i, _j = _me["coords"]
    _up, _down = _me["vertical"]
    _left, _right = _me["horizontal"]
    _row_ref = sum(_i * _py + j for j in range(_py))
    _col_ref = sum(i * _py + _j for i in range(_px))
    _sums_ok = _me["sums"] == (float(_row_ref), float(_col_ref))

    _fig, _ax = plt.subplots(figsize=(1.0 * _py + 2.8, 0.8 * _px + 1.4))
    for _q in range(_p):
        _qi, _qj = _res.values[_q]["coords"]
        _face, _alpha = viz.COLORS["shade"], 1.0
        if _q in _me["row"]:
            _face, _alpha = viz.COLORS["row_comm"], 0.35
        if _q in _me["col"]:
            _face, _alpha = viz.COLORS["col_comm"], 0.35
        _ax.add_patch(
            plt.Rectangle(
                (_qj - 0.45, _qi - 0.4), 0.9, 0.8, facecolor=_face, alpha=_alpha,
                edgecolor="none",
            )
        )  # fmt: skip
        _ax.text(_qj, _qi - 0.08, str(_q), ha="center", va="center", fontsize=12,
                 fontweight="bold" if _q == _r else "normal",
                 color=viz.TEXT)  # fmt: skip
        _ax.text(_qj, _qi + 0.22, f"({_qi}, {_qj})", ha="center", va="center",
                 fontsize=7, color=viz.TEXT_SECONDARY)  # fmt: skip
    _ax.add_patch(
        plt.Rectangle(
            (_j - 0.45, _i - 0.4), 0.9, 0.8, facecolor="none",
            edgecolor=viz.TEXT, lw=2,
        )
    )  # fmt: skip

    _arrow = {"arrowstyle": "->", "color": viz.COLORS["neighbour"], "lw": 1.8}
    for _nb, (_di, _dj) in zip(
        (_up, _down, _left, _right), ((-1, 0), (1, 0), (0, -1), (0, 1)), strict=True
    ):
        _start = (_j + 0.3 * _dj, _i + 0.3 * _di)
        if _nb is None:
            # off the edge of a non-periodic grid: MPI_PROC_NULL
            _end = (_j + 0.75 * _dj, _i + 0.75 * _di)
            _ax.annotate("", xy=_end, xytext=_start, arrowprops=_arrow)
            _ax.text(_end[0] + 0.12 * _dj, _end[1] + 0.12 * _di, "None",
                     ha="center", va="center", fontsize=8,
                     color=viz.COLORS["neighbour"])  # fmt: skip
            continue
        _ni, _nj = _res.values[_nb]["coords"]
        if (_ni, _nj) == (_i + _di, _j + _dj):
            _ax.annotate("", xy=(_nj - 0.3 * _dj, _ni - 0.3 * _di), xytext=_start,
                         arrowprops=_arrow)  # fmt: skip
        else:
            # wrap-around on the torus: leave the grid, re-enter on the far side
            _ax.annotate("", xy=(_j + 0.75 * _dj, _i + 0.75 * _di), xytext=_start,
                         arrowprops=_arrow)  # fmt: skip
            _ax.annotate("", xy=(_nj - 0.3 * _dj, _ni - 0.3 * _di),
                         xytext=(_nj - 0.75 * _dj, _ni - 0.75 * _di),
                         arrowprops={**_arrow, "linestyle": "--"})  # fmt: skip
    _ax.set_xlim(-1.0, _py)
    _ax.set_ylim(_px, -1.0)
    _ax.set_aspect("equal")
    _ax.set_xticks(range(_py))
    _ax.set_yticks(range(_px))
    _ax.set(xlabel="j (dimension 1)", ylabel="i (dimension 0)")
    _ax.grid(False)
    _ax.set_title(
        f"{_px} × {_py} grid{', periodic' if _per else ''}: row and column of rank {_r}"
    )
    _ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=viz.COLORS["row_comm"], alpha=0.35,
                          label="row (split)"),
            plt.Rectangle((0, 0), 1, 1, color=viz.COLORS["col_comm"], alpha=0.35,
                          label="column (cart_sub)"),
            plt.Line2D([], [], color=viz.COLORS["neighbour"], label="cart_shift"),
        ],
        loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False,
    )  # fmt: skip
    _fig.tight_layout()

    def _name(q):
        return "None" if q is None else str(q)

    viz.experiment(
        [grid_p, grid_periodic, grid_rank],
        _fig,
        mo.md(f"""
    `dims_create({_p}, 2)` gives a {_px} × {_py} grid. Rank {_r} sits at $(i,
    j) = ({_i}, {_j})$, so its row communicator holds the global ranks
    {list(_me["row"])} and its column communicator {list(_me["col"])}; inside
    them it is rank {_j} and rank {_i}.

    An allreduce of the rank numbers over the row gives {_me["sums"][0]:.0f},
    over the column {_me["sums"][1]:.0f}, the sums of exactly those ranks
    (check: {"yes" if _sums_ok else "no"}), although all of them run at the
    same time in the same program. Its `cart_shift` neighbours are up
    {_name(_up)}, down {_name(_down)}, left {_name(_left)} and right
    {_name(_right)}.

    Switch off "periodic" with a rank on the edge selected: the missing
    neighbour becomes `None`, and a halo exchange with it is simply skipped,
    which is how a physical boundary enters the code. The whole program, with
    one split and two allreduces, took {_res.time * 1e6:.1f} µs of model time.
    """),
        readout=(
            f"rank {_r}",
            f"({_i}, {_j}); up {_name(_up)}, down {_name(_down)}, "
            f"left {_name(_left)}, right {_name(_right)}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.2 alltoall: everybody sends something different to everybody

    In an **alltoall** rank $r$ holds $p$ blocks and sends block $j$ to rank
    $j$; afterwards rank $j$ holds block $j$ of every rank. Viewed as a
    $p \times p$ matrix of blocks (row = owner), this is a **transpose**,
    the communication step of a distributed FFT or of redistributing a
    matrix from rows to columns. The pairwise-exchange algorithm needs
    $p-1$ steps; in step $k$ rank $r$ sends to $r+k$ and receives from
    $r-k$ (mod $p$), one `sendrecv` each, so no step can deadlock:

    $$T_\text{alltoall} = (p-1)\,(\alpha + m\beta)
    \qquad\text{for blocks of } m \text{ bytes.}$$

    The ring **allgather** of section 5, where every rank ends up with
    everybody's single block, has the same formula. Below both run on the
    same block size.
    """)
    return


@app.cell
def _(mo):
    a2a_p = mo.ui.slider(
        steps=[2, 4, 8, 16], value=8, label="processes p", show_value=True
    )
    a2a_n = mo.ui.slider(
        steps=[1, 10, 100, 1000, 10_000, 100_000], value=1000,
        label="doubles per block", show_value=True,
    )  # fmt: skip
    return a2a_n, a2a_p


@app.cell(hide_code=True)
def _(ALPHA, BETA, US, a2a_n, a2a_p, cm, mo, np, par, plt, viz):
    _p, _n = a2a_p.value, a2a_n.value

    def _alltoall(comm, n):
        # block j of rank r is tagged with the number 100 r + j
        blocks = [np.full(n, 100.0 * comm.rank + j) for j in range(comm.size)]
        got = yield from comm.alltoall(blocks)
        return [float(g[0]) for g in got]

    def _allgather(comm, n):
        got = yield from par.allgather_ring(comm, np.full(n, float(comm.rank)))
        return [float(g[0]) for g in got]

    _ra = cm.run_spmd(_alltoall, _p, _n, alpha=ALPHA, beta=BETA)
    _rg = cm.run_spmd(_allgather, _p, _n, alpha=ALPHA, beta=BETA)
    _ta = par.collective_cost("alltoall_pairwise", _p, _p * _n, ALPHA, BETA)
    _tg = par.collective_cost("allgather_ring", _p, _p * _n, ALPHA, BETA)
    _transposed = all(
        _ra.values[r][j] == 100.0 * j + r for r in range(_p) for j in range(_p)
    )

    # who sends to whom, and in which step
    _steps_a = np.full((_p, _p), np.nan)
    for _k, _pairs in enumerate(cm.alltoall_schedule(_p), start=1):
        for _src, (_dst, _) in enumerate(_pairs):
            _steps_a[_src, _dst] = _k
    _count_g = np.full((_p, _p), np.nan)
    for _src in range(_p):
        _count_g[_src, (_src + 1) % _p] = _p - 1

    _fig = plt.figure(figsize=(11, 0.42 * _p + 2.4))
    _gs = _fig.add_gridspec(2, 2, width_ratios=[2.3, 1])
    _axg = [_fig.add_subplot(_gs[0, 0]), _fig.add_subplot(_gs[1, 0])]
    _axm = [_fig.add_subplot(_gs[0, 1]), _fig.add_subplot(_gs[1, 1])]
    _xmax = 1.05 * max(_ra.time, _rg.time) / US
    for _ax, _res, _title in zip(
        _axg, (_ra, _rg), ("alltoall (pairwise exchange)", "allgather (ring)"),
        strict=True,
    ):  # fmt: skip
        viz.gantt(_ax, _res.events, _p)
        _ax.set_xlim(0, _xmax)
        _ax.set_title(f"{_title}: {_res.time / US:.1f} µs")
        if _p > 8:
            _ax.set_yticks(range(0, _p, 2), [f"rank {r}" for r in range(0, _p, 2)])
    for _ax, _mat, _title in zip(
        _axm, (_steps_a, _count_g),
        ("alltoall: step of message r → j", "ring: messages r → j"), strict=True,
    ):  # fmt: skip
        _ax.imshow(_mat, cmap="viridis", vmin=0, vmax=_p - 1)
        if _p <= 8:
            for (_a, _b), _v in np.ndenumerate(_mat):
                if np.isfinite(_v):
                    # dark text on the light (yellow) end of viridis
                    _ink = viz.TEXT if _v > 0.6 * (_p - 1) else viz.SURFACE
                    _ax.text(_b, _a, f"{_v:.0f}", ha="center", va="center",
                             fontsize=8, color=_ink)  # fmt: skip
        _ax.set_title(_title, fontsize=10)
        _ax.set(xlabel="to rank j", ylabel="from rank r")
        _ax.grid(False)
        _tick = range(0, _p, 1 if _p <= 8 else 4)
        _ax.set_xticks(_tick)
        _ax.set_yticks(_tick)
    _fig.tight_layout()

    _bytes_a = _ra.bytes_sent / _p
    _bytes_g = _rg.bytes_sent / _p
    _match = max(abs(_ra.time - _ta) / _ta, abs(_rg.time - _tg) / _tg)
    if _match < 1e-9:
        _vs = "exactly the formula"
    else:
        _vs = (
            f"against the formula's {_ta / US:.1f} µs and {_tg / US:.1f} µs "
            f"(at most {_match:.1%} apart)"
        )
    viz.experiment(
        [a2a_p, a2a_n],
        _fig,
        mo.md(f"""
    Both collectives take {_p - 1} steps of
    {par.message_time(8 * _n, ALPHA, BETA) / US:.2f} µs, and every rank sends
    {_bytes_a / 1e3:.1f} kB (alltoall) and {_bytes_g / 1e3:.1f} kB
    (allgather): the simulated times, {_ra.time / US:.1f} µs and
    {_rg.time / US:.1f} µs, are {_vs}. Rank $j$ received the numbers $100r +
    j$, block $j$ of every rank $r$: the data was transposed (check:
    {"yes" if _transposed else "no"}).

    The timelines are identical, the traffic is not. The ring uses only the
    $p$ links $r \\to r+1$, again and again; after its own block every rank
    passes on the blocks of others, which it keeps as well. alltoall uses each
    of the $p(p-1)$ pairs exactly once; in step $k$ every message goes $k$
    ranks ahead (mod $p$), a distance of $\\min(k, p-k)$ ranks on a ring.

    The model assumes a network where any pair can talk at full speed at the
    same time. On a real torus, or on a fat tree whose upper levels are
    thinned out, the long-distance steps of alltoall share links and slow
    down, which is why a distributed FFT is limited there by the network's
    bisection bandwidth while a ring is not.
    """),
        readout=(
            "simulated / formula",
            f"alltoall {_ra.time / US:.1f} / {_ta / US:.1f} µs, "
            f"allgather {_rg.time / US:.1f} / {_tg / US:.1f} µs",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.3 One-sided communication: put, get and fence

    With a `send` both sides take part: the receiver must post the matching
    `recv`. **One-sided** communication (remote memory access, RMA) lets a
    rank write into (`put`), add to (`accumulate`) or read from (`get`)
    another rank's exposed memory, its **window**, without the target doing
    anything. With the synchronisation used here, the accesses are only
    guaranteed to have happened after the next **fence**, a collective that
    closes the access epoch (MPI also has locks, where the target takes no
    part):

    ```python
    win = comm.win_create(np.full(p, np.nan))   # every rank exposes p slots
    win.put((comm.rank + 1) % p, [comm.rank], offset=comm.rank)
    yield from win.fence()                      # now the put is visible
    ```

    The fence is where the cost hides: every rank has to learn whether
    anybody accessed its window, so in the simulator it is an alltoall of
    the queued requests, $p-1$ latencies even when there is a single put.
    """)
    return


@app.cell
def _(mo):
    rma_mode = mo.ui.dropdown(
        options=[
            "put: r writes r into slot r of rank r + 1",
            "accumulate: everybody adds r + 1 to slot 0 of rank 0",
            "get: r reads the whole window of rank r - 1",
        ],
        value="put: r writes r into slot r of rank r + 1",
        label="access",
    )
    rma_p = mo.ui.slider(2, 8, value=4, label="processes p", show_value=True)
    return rma_mode, rma_p


@app.cell(hide_code=True)
def _(ALPHA, BETA, US, cm, mo, np, plt, rma_mode, rma_p, viz):
    _p, _mode = rma_p.value, rma_mode.value.split(":")[0]

    def _rma(comm, mode):
        p, r = comm.size, comm.rank
        if mode == "put":
            win = comm.win_create(np.full(p, np.nan))
            win.put((r + 1) % p, [float(r)], offset=r)
        elif mode == "accumulate":
            win = comm.win_create(np.zeros(p))
            win.accumulate(0, [r + 1.0], offset=0)
        else:
            win = comm.win_create(10.0 * r + np.arange(p))
            handle = win.get((r - 1) % p, offset=0, count=p)
        before = win.memory.copy()
        yield from win.fence()
        if mode == "get":
            # what the rank fetched, next to its own (unchanged) window
            return before, handle.data.copy()
        return before, win.memory.copy()

    _res = cm.run_spmd(_rma, _p, _mode, alpha=ALPHA, beta=BETA)
    _before = np.array([v[0] for v in _res.values])
    _after = np.array([v[1] for v in _res.values])

    _fig, (_axg, _axt) = plt.subplots(
        1, 2, figsize=(11, 0.4 * _p + 1.9), gridspec_kw={"width_ratios": [1.6, 1]}
    )
    viz.gantt(_axg, _res.events, _p)
    _axg.set_title(f"win.fence() on {_p} ranks: {_res.time / US:.2f} µs")
    _changed = ~((_after == _before) | (np.isnan(_after) & np.isnan(_before))) | (
        _mode == "get"
    )
    _axt.imshow(np.zeros_like(_after), cmap="Greys", vmin=0, vmax=1, aspect="auto")
    for (_a, _b), _v in np.ndenumerate(_after):
        _axt.text(
            _b, _a, "·" if np.isnan(_v) else f"{_v:g}", ha="center", va="center",
            color=viz.COLORS["comm"] if _changed[_a, _b] else viz.TEXT_SECONDARY,
            fontweight="bold" if _changed[_a, _b] else "normal",
        )  # fmt: skip
    _axt.set_xticks(range(_p), [f"slot {s}" for s in range(_p)], fontsize=8)
    _axt.set_yticks(range(_p), [f"rank {r}" for r in range(_p)])
    _axt.grid(False)
    _axt.set_title(
        "fetched data after the fence" if _mode == "get" else "windows after the fence",
        fontsize=10,
    )
    _fig.tight_layout()

    _lat = (_p - 1) * ALPHA
    _ok = {
        "put": all(_after[(r + 1) % _p, r] == r for r in range(_p)),
        "accumulate": _after[0, 0] == _p * (_p + 1) / 2,
        "get": all(np.array_equal(_after[r], _before[(r - 1) % _p]) for r in range(_p)),
    }[_mode]
    _detail = {
        "put": f"Every rank's value landed in its right neighbour's window "
        f"(check: {'yes' if _ok else 'no'}).",
        "accumulate": f"Rank 0's slot 0 holds {_after[0, 0]:g} = "
        f"1 + 2 + … + {_p} (check: {'yes' if _ok else 'no'}); "
        "accumulate applies all contributions, where competing puts would "
        "leave only one.",
        "get": "Every rank fetched its left neighbour's window, as it was at "
        f"the fence (check: {'yes' if _ok else 'no'}). A get needs a reply, "
        "a second round of messages after the alltoall.",
    }[_mode]
    viz.experiment(
        [rma_mode, rma_p],
        _fig,
        mo.md(f"""
    {_detail} The fence took {_res.time / US:.2f} µs, of which
    {_lat / US:.0f} µs are the {_p - 1} latencies of its alltoall: only
    {_res.bytes_sent} bytes moved in total. No rank called `recv`, yet it
    still had to wait in the fence for everybody else.

    With fences, one-sided communication saves the matching of sends and
    receives, not the synchronisation; it pays off when many puts share one
    fence (a whole halo, or the scattered updates of a particle code), so
    that the $(p-1)\\alpha$ is spread over many accesses.
    """),
        readout=(
            "fence time",
            f"{_res.time / US:.2f} µs, of which (p − 1) α = {_lat / US:.0f} µs",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Domain decomposition

    ### 7.1 Surface and volume

    Jacobi on the $N \times N$ Poisson grid (chapter 6) updates every point
    from its four neighbours. Cut the grid into pieces, one per rank: a rank
    can update its own points if it also has a copy of the neighbouring
    ranks' boundary values (a **ghost layer** or **halo**), refreshed by a
    message exchange before every sweep. The work of a rank is its area,
    the communication its perimeter.
    """)
    return


@app.cell(hide_code=True)
def _(plt, viz):
    _n = 4
    _fig, _ax = plt.subplots(figsize=(8.5, 3.6))
    viz.sketch(_ax)
    _ax.set(xlim=(-1.2, 12.2), ylim=(-1.75, 5.9))
    for _r, _x0, _c, _o in ((0, 0, viz.BLUE, viz.ORANGE), (1, 7, viz.ORANGE, viz.BLUE)):
        _edge, _ghost = (3, 4) if _r == 0 else (0, -1)  # facing the neighbour
        for _i in range(-1, _n + 1):
            for _j in range(-1, _n + 1):
                _own = 0 <= _i < _n and 0 <= _j < _n
                if not _own and (_i in (-1, _n)) and (_j in (-1, _n)):
                    continue  # the 5-point stencil needs no corners
                _fc, _al = (_c, 0.25) if _own else ("none", 1)
                if _own and _i == _edge:
                    _al = 0.9
                if _i == _ghost:
                    _fc, _al = _o, 0.55
                _ax.add_patch(
                    plt.Rectangle((_x0 + _i, _j), 1, 1, fc=_fc, alpha=_al, lw=0)
                )
                _ax.add_patch(
                    plt.Rectangle(
                        (_x0 + _i, _j),
                        1,
                        1,
                        fill=False,
                        ec=viz.TEXT_SECONDARY if _own else viz.GRAY,
                        lw=0.9 if _own else 0.7,
                        ls="-" if _own else ":",
                    )
                )
        _ax.text(_x0 + 2, 5.3, f"rank {_r}", ha="center", color=_c, weight="bold")
    viz.arrow(_ax, (3.5, 2.5), (6.4, 2.5), color=viz.TEXT, linewidth=2.2)
    viz.arrow(_ax, (7.5, 1.5), (4.6, 1.5), color=viz.TEXT, linewidth=2.2)
    _ax.text(
        5.5,
        -1.6,
        "strong colour: cells to send · dotted: ghost cells, copies of the neighbour's",
        ha="center",
        color=viz.TEXT_SECONDARY,
    )
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    halo_N = mo.ui.slider(
        steps=[256, 1024, 4096], value=1024, label="grid size N", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    - **Strips** ($p \times 1$): an inner rank sends two rows of $N$ values,
      whatever $p$ is.
    - **Blocks** ($\sqrt p \times \sqrt p$): an inner rank sends four edges of
      $N/\sqrt p$ values, shrinking as $p$ grows. (For $p = 4$ every block is
      a corner and sends only two edges, as many bytes as four edges at
      $p = 16$.)
    """),
            halo_N,
        ]
    )
    return (halo_N,)


@app.cell(hide_code=True)
def _(halo_N, mo, np, par, plt, viz):
    _N = halo_N.value
    _ps = np.array([4, 16, 64, 256, 1024])
    _ps = _ps[_ps <= _N]
    _strip = np.array([par.halo_volume(_N, int(p), 1) for p in _ps])
    _block = np.array(
        [par.halo_volume(_N, int(np.sqrt(p)), int(np.sqrt(p))) for p in _ps]
    )
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.7))
    _ax1.loglog(_ps, _strip[:, 0], "o-", color=viz.COLORS["strips"], label="strips")
    _ax1.loglog(_ps, _block[:, 0], "o-", color=viz.COLORS["blocks"], label="blocks")
    _ax1.set(xlabel="processes p", ylabel="halo bytes per rank and sweep")
    _ax1.set_title(f"Communication, N = {_N}")
    _ax1.legend(fontsize=8)
    _ax2.loglog(_ps, _strip[:, 1], "o-", color=viz.COLORS["strips"])
    _ax2.loglog(_ps, _block[:, 1], "o-", color=viz.COLORS["blocks"])
    _ax2.set(xlabel="processes p", ylabel="halo values / own values")
    _ax2.set_title("Surface-to-volume ratio")
    _fig.tight_layout()
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    At $p = {_ps[-1]}$: strips send {_strip[-1, 0] / 1e3:.1f} kB per rank and
    sweep, blocks {_block[-1, 0] / 1e3:.1f} kB; a strip's halo is
    {_strip[-1, 1]:.0%} of its own points, a block's {_block[-1, 1]:.0%}.

    **What to notice:** the surface-to-volume ratio grows with $p$ for both
    (the pieces get smaller), but like $p/N$ for strips and only like
    $\sqrt p / N$ for blocks. In 3D the gap is larger still. Space-filling
    curves (chapters 8 and 3.1) give block-like pieces for
    irregular, adaptive grids.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    jac_layout = mo.ui.dropdown(
        options={
            "4 × 1 strips": (4, 1),
            "2 × 2 blocks": (2, 2),
            "4 × 2 blocks": (4, 2),
            "8 × 1 strips": (8, 1),
        },
        value="2 × 2 blocks",
        label="process grid",
    )
    jac_overlap = mo.ui.checkbox(value=False, label="overlap communication")
    mo.vstack(
        [
            mo.md(r"""
    ### 7.2 Parallel Jacobi, and hiding communication

    `parallel_jacobi_2d` runs Jacobi sweeps with halo exchange on the
    simulated ranks; the cell below compares the result with
    `iterative.jacobi`. With **overlap**, each rank posts its halo
    messages, updates the points that need no ghost value while the messages
    travel, waits, and only then updates its boundary points. Same numbers,
    different timeline.
    """),
            mo.hstack([jac_layout, jac_overlap], justify="start", gap=2),
        ]
    )
    return jac_layout, jac_overlap


@app.cell(hide_code=True)
def _(ALPHA, BETA, US, it, jac_layout, jac_overlap, mo, np, par, plt, viz):
    _N, _sweeps = 64, 3
    _px, _py = jac_layout.value
    _f = np.random.default_rng(0).standard_normal(_N * _N)
    # cores half as fast as GAMMA, so that the interior update is clearly
    # longer than a message for every process grid offered
    _gamma = 2e-9
    _u, _res = par.parallel_jacobi_2d(
        _f, _sweeps, _px, _py, overlap=jac_overlap.value,
        alpha=ALPHA, beta=BETA, gamma=_gamma,
    )  # fmt: skip
    _serial = it.jacobi(it.poisson_2d(_N), _f, tol=0.0, maxiter=_sweeps)
    _same = np.array_equal(_u, _serial.x)
    _p = _px * _py
    _fig, _ax = plt.subplots(figsize=(8.5, 0.45 * _p + 1.0))
    viz.gantt(_ax, _res.events, _p)
    _ax.set_title(
        f"{_sweeps} Jacobi sweeps, N = {_N}, {_px} × {_py} ranks"
        + (", with overlap" if jac_overlap.value else "")
    )
    _fig.tight_layout()
    _t1 = _sweeps * par.jacobi_sweep_time(_N, 1, 1, ALPHA, BETA, _gamma)
    _kinds = _res.time_by_kind()
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Identical to the serial `jacobi`, bit for bit: **{"yes" if _same else "no"}**.
    Model time {_res.time / US:.1f} µs against {_t1 / US:.1f} µs on one rank:
    speedup {_t1 / _res.time:.2f} on {_p} ranks
    (`jacobi_sweep_time` predicts
    {
                _sweeps
                * par.jacobi_sweep_time(
                    _N, _px, _py, ALPHA, BETA, _gamma, jac_overlap.value
                )
                / US:.1f} µs).
    Rank 0 spends {_kinds["comm"][0] / _res.time:.0%} of the time in
    transfers and {_kinds["idle"][0] / _res.time:.0%} waiting.

    **What to notice:** without overlap every sweep is "exchange, then
    compute", and the exchange is pure loss. With overlap the transfer hides
    behind the interior update; only the thin boundary update remains after
    the wait. The whole transfer is hidden as long as the interior takes
    longer than a message, which is true for any block of reasonable size.
    The strips need longer messages (whole rows) than the blocks.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    scale_N = mo.ui.slider(
        steps=[128, 512, 2048, 8192], value=512, label="grid size N", show_value=True
    )
    scale_alpha = mo.ui.slider(
        1.0, 50.0, step=1.0, value=2.0, label="latency α [µs]", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ### 7.3 How far does it scale?

    The model time of one sweep (exact for the simulator when the blocks
    divide evenly) is

    $$T(p) = \alpha + 8\,\frac{N}{\sqrt p}\,\beta + 9\,\frac{N^2}{p}\,\gamma
    \quad\text{(blocks, no overlap)}.$$

    The compute term falls like $1/p$, the message term only like
    $1/\sqrt p$, and the latency not at all. Speedup is therefore good
    while the compute term dominates. When a rank's block is so small that
    one latency costs as much as its update, the efficiency has dropped to
    one half or less, and the speedup levels off towards $T(1)/\alpha$.
    """),
            mo.hstack([scale_N, scale_alpha], justify="start", gap=2),
        ]
    )
    return scale_N, scale_alpha


@app.cell(hide_code=True)
def _(BETA, GAMMA, factor_grid, mo, np, par, plt, scale_N, scale_alpha, viz):
    _N, _a = scale_N.value, scale_alpha.value * 1e-6
    _ps = np.array([4**k for k in range(0, 9)])
    _ps = _ps[_ps <= _N * _N // 16]
    _t1 = par.jacobi_sweep_time(_N, 1, 1, _a, BETA, GAMMA)
    _sb = [
        _t1 / par.jacobi_sweep_time(_N, *factor_grid(int(p)), _a, BETA, GAMMA)
        for p in _ps
    ]
    _sbo = [
        _t1 / par.jacobi_sweep_time(_N, *factor_grid(int(p)), _a, BETA, GAMMA, True)
        for p in _ps
    ]
    _ss = [
        _t1 / par.jacobi_sweep_time(_N, int(p), 1, _a, BETA, GAMMA)
        for p in _ps
        if p <= _N
    ]
    _fig, _ax = plt.subplots(figsize=(7.8, 4.0))
    _ax.loglog(_ps, _ps, ":", color=viz.COLORS["reference"], label="ideal")
    _ax.loglog(_ps[: len(_ss)], _ss, "o-", color=viz.COLORS["strips"], label="strips")
    _ax.loglog(_ps, _sb, "o-", color=viz.COLORS["blocks"], label="blocks")
    _ax.loglog(
        _ps,
        _sbo,
        "s--",
        color=viz.COLORS["blocks"],
        mfc="none",
        label="blocks + overlap",
    )
    _ax.set(xlabel="processes p", ylabel="speedup of one sweep")
    _ax.set_title(f"Strong scaling of Jacobi, N = {_N}, α = {scale_alpha.value:g} µs")
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _eff = np.array(_sb) / _ps
    _p50 = next((int(q) for q, e in zip(_ps, _eff, strict=True) if e < 0.5), None)
    _limit = _t1 / _a
    if _p50:
        _update = _t1 / _p50
        _message = _t1 / _sb[list(_ps).index(_p50)] - _update
        _half = (
            f"Of the $p$ shown, $p = {_p50}$ is the first with an efficiency "
            f"below 50 %, with {_N * _N // _p50} points per rank: there one "
            f"block update takes {_update / _message:.0%} of the time of one "
            "message (at an efficiency of 50 % the two take equally long)."
        )
    else:
        _half = "The efficiency stays above 50 % for every $p$ shown."
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Blocks reach a speedup of {max(_sb):.0f} on $p = {int(_ps[-1])}$; the
    latency alone caps it at $T(1)/\alpha = {_limit:.0f}$.
    {_half}

    **What to notice:** raise the latency and the curves bend earlier; make
    the grid larger and they bend later. That is weak scaling in one
    picture: a larger problem keeps more processes busy.

    Overlap saves the shorter of the two times, message or interior update,
    so it helps most where they are about equal. As long as the interior
    update takes longer, the message is hidden completely; once the blocks
    are tiny, there is hardly any interior left to hide it behind.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo, np, plt, viz):
    from numprog.part1.ch08_hardware import hardware as _hw

    _tab = _hw.load_results("parallel_scaling")
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    _s = sorted(
        (r for r in _tab.records if r.variant == "strong"), key=lambda r: r.block
    )
    _w = sorted((r for r in _tab.records if r.variant == "weak"), key=lambda r: r.block)
    _p = np.array([r.block for r in _s])
    _speed = _s[0].median_s / np.array([r.median_s for r in _s])
    _a1.plot(_p, _speed, "o-", color=viz.COLORS["measured"], label="measured")
    _a1.plot(_p, _p, ":", color=viz.COLORS["reference"], label="ideal")
    _a1.set(xlabel="threads", ylabel="speedup", xticks=_p,
            title=f"strong scaling, N = {_s[0].n}")  # fmt: skip
    _a1.legend(fontsize=8)
    _pw = np.array([r.block for r in _w])
    _eff = _w[0].median_s / np.array([r.median_s for r in _w])
    _a2.plot(_pw, _eff, "o-", color=viz.COLORS["gustafson"], label="measured")
    _a2.axhline(1, ls=":", color=viz.COLORS["reference"], label="ideal")
    _a2.set(xlabel="threads", ylabel="weak efficiency T₁ / T_p", xticks=_pw,
            ylim=(0, 1.2), title=f"weak scaling, N = {_w[0].n}…{_w[-1].n}")  # fmt: skip
    _a2.legend(fontsize=8)
    _fig.tight_layout()
    _rate = [(r.n**2 / r.median_s) for r in (_w[0], _s[0])]
    mo.vstack(
        [
            mo.md(r"""
    ### 7.4 Measured: strong and weak scaling of a real Jacobi sweep

    `benchmarks/bench_parallel.py --experiment scaling` ran the Numba
    Jacobi sweep of chapter 8 (`prange` over rows) on 1 to all threads:
    with a fixed grid (strong scaling) and with a grid that grows like
    $\sqrt p$ so that every thread keeps the same number of points (weak
    scaling). Real threads, real memory, no simulator.
    """),
            _fig,
            mo.md(f"""
    **What to notice:** with {_p[-1]} threads the fixed grid ran
    {_speed[-1]:.1f}× faster, and already {_speed[1]:.1f}× with two threads,
    more than ideal. In the models of this chapter two threads give at most a
    speedup of 2, so the one-thread run is suspect. It swept the ${_s[0].n}^2$
    grid at {_rate[1] / 1e6:.0f} M points/s, but one thread reached
    {_rate[0] / 1e6:.0f} M points/s on the ${_w[0].n}^2$ grid, and each of two
    threads {_s[1].n ** 2 / _s[1].median_s / _p[1] / 1e6:.0f} M points/s on the
    large one. A slow one-thread run makes every speedup look better.

    Weak scaling kept {100 * _eff[-1]:.0f} % efficiency at {_pw[-1]} threads:
    no communication here, only the shared memory bus. The machine was a
    shared cloud VM ({_tab.meta["cpu"]}, {_tab.meta["threads_available"]}
    threads), so repeat runs scatter: the ${_s[-1].n}^2$ sweep on {_p[-1]} threads
    took {_s[-1].median_s * 1e3:.1f} ms in the strong run and
    {_w[-1].median_s * 1e3:.1f} ms in the weak one. Rerun the script on your
    own machine.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    cg_alpha = mo.ui.slider(
        0.5, 20.0, step=0.5, value=2.0, label="latency α [µs]", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 8. Parallel CG: the price of a dot product

    CG converges in $O(N)$ iterations where Jacobi needs $O(N^2)$ (chapter
    6), so it is the better method. But every CG iteration has two dot
    products, and a dot product needs *everybody's* contribution: a local
    sum and an **allreduce** of one number, $\log_2 p$ latencies on the
    critical path, however small the problem per rank is. Jacobi has only
    neighbour messages.

    Below, 10 CG iterations on a $64 \times 64$ grid run in the simulator
    for growing $p$ (blocks, recursive doubling). The iterates agree with
    `iterative.cg` up to rounding.
    """),
            cg_alpha,
        ]
    )
    return (cg_alpha,)


@app.cell(hide_code=True)
def _(BETA, GAMMA, US, cg_alpha, factor_grid, it, mo, np, par, plt, viz):
    _N, _k, _a = 64, 10, cg_alpha.value * 1e-6
    _f = np.random.default_rng(1).standard_normal(_N * _N)
    _ps = [1, 2, 4, 8, 16, 32, 64]
    _rows = []
    for _p in _ps:
        _x, _r, _res = par.parallel_cg_poisson(
            _f, _k, *factor_grid(_p), alpha=_a, beta=BETA, gamma=GAMMA
        )
        _kinds = _res.time_by_kind()
        _rows.append(
            (_res.time, _kinds["compute"].mean(), _res.time - _kinds["compute"].mean())
        )
    _rows = np.array(_rows)
    _serial = it.cg(it.poisson_2d(_N), _f, tol=0.0, maxiter=_k)
    _err = float(np.max(np.abs(_x - _serial.x)) / np.max(np.abs(_serial.x)))

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _ax1.bar(
        np.arange(len(_ps)) - 0.2, _rows[:, 1] / US, 0.4,
        color=viz.COLORS["compute"], label="compute",
    )  # fmt: skip
    _ax1.bar(
        np.arange(len(_ps)) + 0.2, _rows[:, 2] / US, 0.4,
        color=viz.COLORS["comm"], label="communication + waiting",
    )  # fmt: skip
    _ax1.set_xticks(range(len(_ps)), [str(p) for p in _ps])
    _ax1.set(xlabel="processes p", ylabel="time per rank [µs]")
    _ax1.set_title(f"{_k} CG iterations, N = {_N}")
    _ax1.legend(fontsize=8)
    _ax2.loglog(_ps, _ps, ":", color=viz.COLORS["reference"], label="ideal")
    _ax2.loglog(
        _ps, _rows[0, 0] / _rows[:, 0], "o-", color=viz.COLORS["cg"], label="CG"
    )
    _ax2.set_xscale("log", base=2)
    _ax2.set_yscale("log", base=2)
    _ax2.set(xlabel="processes p", ylabel="speedup")
    _ax2.legend(fontsize=8)
    _ax2.set_title("Speedup of parallel CG")
    _fig.tight_layout()
    _best = _ps[int(np.argmin(_rows[:, 0]))]
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Relative difference to the serial CG after {_k} iterations: {_err:.1e}.
    Fastest at $p = {_best}$ with speedup {_rows[0, 0] / _rows[:, 0].min():.1f}.

    **What to notice:** the compute bar halves with every doubling of $p$,
    the communication bar does not shrink: the halo messages get shorter,
    but the two allreduces per iteration cost $2\log_2 p$ latencies and
    *grow*. Past the optimum, more processes make CG slower. Remedies, in
    chapter 3.5: pipelined CG (overlap the allreduce with the
    matrix-vector product) and $s$-step CG ($s$ iterations per
    synchronisation), which trade rounding stability for fewer latencies.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(ALPHA, BETA, mo, np, par, plt, viz):
    _x = np.array([3.0, 1, 7, 0, 4, 1, 6, 3])
    _scan, _levels = par.blelloch_scan(_x)
    _L = np.array(_levels)
    _fig, _ax = plt.subplots(figsize=(7.5, 3.4))
    _ax.imshow(np.zeros_like(_L), cmap="Greys", vmin=0, vmax=1)
    for _i in range(_L.shape[0]):
        for _j in range(_L.shape[1]):
            _changed = _i > 0 and _L[_i, _j] != _L[_i - 1, _j]
            _ax.text(
                _j, _i, f"{_L[_i, _j]:g}", ha="center", va="center",
                color=viz.COLORS["comm"] if _changed else viz.TEXT,
                fontweight="bold" if _changed else "normal",
            )  # fmt: skip
    _names = ["input"] + [f"up {k}" for k in range(1, 4)]
    _names += [f"down {k}" for k in range(1, 4)]
    _ax.set_yticks(range(len(_names)), _names)
    _ax.set_xticks(range(8), [f"x{j}" for j in range(8)])
    _ax.grid(False)
    _ax.set_title("Blelloch scan: values changed in each level in orange")
    _fig.tight_layout()

    _xs = np.arange(1.0, 1025)
    _ps = [1, 2, 4, 8, 16, 32]
    _g = 1e-8
    _times = [
        par.parallel_prefix_sum(_xs, p, alpha=ALPHA, beta=BETA, gamma=_g)[1].time
        for p in _ps
    ]
    _loop = (len(_xs) - 1) * _g
    mo.vstack(
        [
            mo.md(r"""
    ## 9. Prefix sums: turning a chain into a tree

    The running sum $s_i = x_0 + \dots + x_i$ looks hopelessly serial: every
    $s_i$ needs $s_{i-1}$. But addition is associative, so the sums can be
    regrouped. Blelloch's scan builds a tree of partial sums (**up-sweep**),
    then pushes the prefixes back down (**down-sweep**): $2\log_2 n$ levels,
    each fully parallel, and only $2(n-1)$ additions, about twice the $n-1$
    of the loop and still $O(n)$. Prefix sums are a building block of
    parallel sorting, stream compaction and sparse-matrix assembly.
    """),
            _fig,
            mo.md(rf"""
    Exclusive scan of {_x.astype(int).tolist()}: {_scan.astype(int).tolist()}.

    On distributed memory, `parallel_prefix_sum` lets every rank scan its
    own block, scans the $p$ block totals across the ranks in
    $\lceil\log_2 p\rceil$ message rounds, and adds the offset.

    For $n = 1024$, $\gamma = 10$ ns and the latency and bandwidth of this
    chapter the model times for $p = 1, 2, \dots, 32$ are
    {", ".join(f"{t * 1e6:.1f}" for t in _times)} µs, against
    {_loop * 1e6:.1f} µs for the plain loop. The parallel version adds every
    number about twice (local scan, then offset), so two ranks do not pay off
    yet. The local part shrinks like $n/p$ while the rounds add a latency each.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    dep_choice = mo.ui.dropdown(
        options={
            "a[i][j] = a[i-1][j] + a[i][j-1]   (Gauss–Seidel)": (
                [(0, 0)],
                [(-1, 0), (0, -1)],
            ),
            "a[i][j] = a[i-1][j+1]": ([(0, 0)], [(-1, 1)]),
            "a[i][j] = a[i-1][j-1]": ([(0, 0)], [(-1, -1)]),
            "a[i][j] = a[i+1][j]   (anti dependence)": ([(0, 0)], [(1, 0)]),
            "a[i][j] = a[i][j-1]": ([(0, 0)], [(0, -1)]),
            "b[i][j] = a[i-1][j] + a[i+1][j]   (Jacobi: reads a, writes b)": ([], []),
        },
        value="a[i][j] = a[i-1][j+1]",
        label="loop body (loops: for i: for j:)",
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 10. Which loops may run in parallel? Dependence analysis

    Before a compiler (or you) parallelises or reorders a loop nest, it must
    check that no value is read before it is written (**flow** dependence) or
    overwritten before it is read (**anti** dependence).

    For a statement that writes `a[i][j]` and reads `a[i+r1][j+r2]`, the
    element written in iteration $(i, j)$ is read $d = -r$ iterations later:
    the **distance vector**. If the first non-zero entry of $-r$ is negative,
    the read comes first: an anti dependence, with distance $d = r$.

    - A loop **carries** a dependence if it is the first loop with a
      non-zero entry of $d$. A loop that carries no dependence may run in
      parallel.
    - Reordering the loops permutes $d$. It is **legal** iff every permuted
      $d$ stays lexicographically positive (first non-zero entry > 0).

    The arrows below connect each iteration with the iteration that depends
    on it.
    """),
            dep_choice,
        ]
    )
    return (dep_choice,)


@app.cell(hide_code=True)
def _(dep_choice, mo, np, par, plt, viz):
    _writes, _reads = dep_choice.value
    _deps = par.uniform_dependences(_writes, _reads)
    _ds = [d for _, d in _deps]
    _par = par.parallel_levels(_ds, 2)
    _swap = par.interchange_legal(_ds, (1, 0))

    _fig, _ax = plt.subplots(figsize=(4.4, 4.0))
    _n = 5
    _I, _J = np.meshgrid(range(_n), range(_n), indexing="ij")
    _ax.plot(_J.ravel(), _I.ravel(), "o", color=viz.COLORS["reference"])
    for _kind, (_di, _dj) in _deps:
        _col = viz.COLORS["comm"] if _kind == "flow" else viz.COLORS["compute"]
        for _i in range(_n):
            for _j in range(_n):
                if 0 <= _i + _di < _n and 0 <= _j + _dj < _n:
                    _ax.annotate(
                        "", xy=(_j + _dj, _i + _di), xytext=(_j, _i),
                        arrowprops={"arrowstyle": "->", "color": _col, "lw": 1},
                    )  # fmt: skip
    _ax.set_xlim(-0.5, _n - 0.5)
    _ax.set_ylim(_n - 0.5, -0.5)
    _ax.set(xlabel="j (inner loop)", ylabel="i (outer loop)")
    _ax.set_title("Iteration space")
    _ax.set_aspect("equal")
    _fig.tight_layout()

    _desc = (
        "\n".join(f"- {k} dependence, distance $({d[0]}, {d[1]})$" for k, d in _deps)
        or "- none: no iteration reads what another writes"
    )
    mo.hstack(
        [
            _fig,
            mo.md(rf"""
    **Dependences**

    {_desc}

    | question | answer |
    |---|---|
    | outer loop `i` parallel? | {"yes" if _par[0] else "no"} |
    | inner loop `j` parallel? | {"yes" if _par[1] else "no"} |
    | interchange `i` ↔ `j` legal? | {"yes" if _swap else "no"} |

    **What to notice:** lexicographic Gauss–Seidel carries dependences in
    both loops, so neither may run in parallel, which is exactly why chapter
    8 used red-black ordering. With $d = (1, -1)$ the inner loop is
    parallel but the loops may not be swapped. Jacobi writes into a second
    array, so it has no dependences at all, and every point can be updated
    at once.
    """),
        ],
        widths=[1, 1.3],
        align="center",
    )
    return


@app.cell(hide_code=True)
def _(inspect, mo, par):
    _funcs = [
        par.allreduce_ring,
        par.collective_cost,
        par._jacobi_rank,
        par._cg_rank,
        par.blelloch_scan,
        par.uniform_dependences,
    ]
    mo.vstack(
        [
            mo.md("""
    ## 11. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part3/ch19_parallel_algorithms/`) and tested in
    `tests/part3/ch19_parallel_algorithms/`.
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
    ## 12. Three takeaways

    1. **Model before you measure.** Amdahl and Gustafson bound what is
       possible; the $\alpha$–$\beta$–$\gamma$ model predicts the simulated
       times of every collective and of parallel Jacobi, exactly if the data
       divide evenly among the ranks. When a measurement disagrees with the
       model, the model says where to look.
    2. **Latency counts messages, bandwidth counts bytes.** Short messages
       want few rounds (trees, recursive doubling), long messages few bytes
       per process (rings). Halo exchange costs a surface, work a volume, so
       square blocks beat strips, and overlap hides the rest.
    3. **Global synchronisation is the enemy of scaling.** Neighbour-only
       communication (Jacobi) scales far; every allreduce (CG's dot
       products) adds $\log_2 p$ latencies that no number of processes can
       remove. Better algorithms in serial (CG) can scale worse in parallel.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 13. Connections to other chapters

    - **Chapter 6:** Jacobi and CG are the methods run in parallel here;
      their iteration counts decide how many sweeps or dot products are
      needed at all.
    - **[Chapter 8 bonus](https://lukapiljic.github.io/numerics-explorer/08_bonus_hardware/):**
      shared-memory threads hit
      the memory bandwidth; Karp–Flatt showed a "serial fraction" that is
      really a shared resource. Red-black ordering is the dependence
      analysis of section 10 applied by hand.
    - **Chapters 3.1, 3.5, 3.6 and 26:** space-filling curves and graph partitioning
      (3.1), communication-avoiding and pipelined CG (3.5), shared-memory
      synchronisation (3.6), data-parallel training as an allreduce (26).
    """)
    return


@app.cell
def _(mo):
    from numprog import exercises

    _names = exercises.names(19)
    practice_kind = mo.ui.dropdown(options=_names, value=_names[0], label="exercise")
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 14. Practice

    Solve on paper, type your results into the boxes, and they are checked
    as you type. "New numbers" draws a fresh exercise of the same kind.
    "Printable worksheet" downloads six exercises as a PDF, with the solutions
    on separate pages.
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # a cell of its own: marimo refuses to read practice_new.value on the click
    # if the button is made in the cell that makes practice_new
    practice_sheet = mo.download(
        data=lambda: exercises.worksheet_pdf([19], count=6, seed=practice_new.value),
        filename="worksheet_3.4.pdf",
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
