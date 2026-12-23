"""Chapter 3.6: shared memory: races, locks, barriers, false sharing.

Threads that share memory run their instructions in an order nobody
chooses: the scheduler interleaves them. A data race is an interleaving
you did not think of. Atomics, locks and barriers each forbid some
interleavings, at a cost; and on real hardware the cost is cache-coherence
traffic, which can turn "independent" writes to one cache line into a
bottleneck (false sharing).

Everything here is enumerated or simulated, so it runs anywhere:

- a tiny instruction set and a model checker that explores every
  interleaving of small programs under sequential consistency;
- spin locks (test-and-set, test-and-test-and-set, ticket) whose memory
  accesses are fed through a MESI cache-coherence simulator;
- barriers and reductions with simple cost models;
- greedy and work-stealing schedules of task graphs against Brent's bound
  T_p <= T_1 / p + T_inf;
- OpenMP loop schedules (static, static,c, dynamic,c, guided,c) as a
  discrete-event simulation on four workloads.

Contents:
    programs            Instr, read, write, add, atomic_add, tas, jump_if,
                        crit, Program, all_interleavings, outcomes,
                        reachable_states, mutual_exclusion,
                        lost_update_program, peterson_program
    coherence           CoherenceStats, simulate_coherent_caches,
                        false_sharing_trace, spin_lock_trace
    barriers            sense_reversing_barrier, barrier_cost
    reductions          reduction_strategies
    scheduling          TaskGraph, fork_join_graph, random_graph,
                        greedy_schedule, work_stealing_schedule,
                        Schedule, brent_bound, interleaving_count
    loops               LoopSchedule, loop_schedule, loop_workload

Conventions:
    - Memory is a dict name -> int, every variable starts at 0 unless the
      program says otherwise; registers are per thread.
    - The memory model is sequential consistency (each step is atomic,
      interleavings are arbitrary). Real hardware is weaker; fences restore
      this model.
"""

import heapq
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import ceil, comb, log2

import numpy as np

from numprog.part3.ch19_parallel_algorithms.parallel import Event

# --------------------------------------------------------------------------
# A tiny instruction set and an interleaving explorer
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Instr:
    """One step of a thread. Build them with the helpers below."""

    op: str
    var: str = ""
    reg: str = ""
    value: int = 0
    target: int = 0
    cond: Callable[[dict], bool] | None = field(default=None, compare=False)
    text: str = ""

    def __str__(self) -> str:
        return self.text or self.op


def read(var: str, reg: str) -> Instr:
    """reg = var (one memory access)."""
    return Instr("read", var, reg, text=f"{reg} = {var}")


def write(var: str, reg: str | None = None, value: int = 0) -> Instr:
    """var = reg + value (or var = value without a register)."""
    rhs = f"{reg} + {value}" if reg and value else (reg or str(value))
    return Instr("write", var, reg or "", value, text=f"{var} = {rhs}")


def add(reg: str, value: int) -> Instr:
    """reg += value (local, no memory access)."""
    return Instr("addreg", reg=reg, value=value, text=f"{reg} += {value}")


def atomic_add(var: str, value: int) -> Instr:
    """var += value as one indivisible step (fetch-and-add)."""
    return Instr("atomic_add", var, value=value, text=f"atomic {var} += {value}")


def tas(var: str, reg: str) -> Instr:
    """Test-and-set: reg = var; var = 1, indivisibly."""
    return Instr("tas", var, reg, text=f"{reg} = test_and_set({var})")


def jump_if(cond: Callable[[dict], bool], target: int, text: str = "") -> Instr:
    """Jump to instruction `target` if cond(registers and memory) holds."""
    return Instr(
        "jump", target=target, cond=cond, text=text or f"if ...: goto {target}"
    )


def crit() -> Instr:
    """Marks the critical section (no effect; checked by mutual_exclusion)."""
    return Instr("crit", text="critical section")


@dataclass(frozen=True)
class Program:
    """Threads (lists of instructions) and the initial memory."""

    threads: tuple[tuple[Instr, ...], ...]
    init: tuple[tuple[str, int], ...] = ()

    @staticmethod
    def of(*threads: Sequence[Instr], **init: int) -> "Program":
        return Program(tuple(tuple(t) for t in threads), tuple(sorted(init.items())))


State = tuple[tuple[int, ...], tuple[tuple[str, int], ...], tuple[tuple, ...]]


def _start(prog: Program) -> State:
    regs = tuple(() for _ in prog.threads)
    return (tuple(0 for _ in prog.threads), prog.init, regs)


def _step(prog: Program, state: State, t: int) -> State:
    """Execute thread t's next instruction."""
    pcs, mem_t, regs_t = state
    mem, regs = dict(mem_t), dict(regs_t[t])
    ins = prog.threads[t][pcs[t]]
    pc = pcs[t] + 1
    if ins.op == "read":
        regs[ins.reg] = mem.get(ins.var, 0)
    elif ins.op == "write":
        mem[ins.var] = (regs.get(ins.reg, 0) if ins.reg else 0) + ins.value
    elif ins.op == "addreg":
        regs[ins.reg] = regs.get(ins.reg, 0) + ins.value
    elif ins.op == "atomic_add":
        mem[ins.var] = mem.get(ins.var, 0) + ins.value
    elif ins.op == "tas":
        regs[ins.reg] = mem.get(ins.var, 0)
        mem[ins.var] = 1
    elif ins.op == "jump":
        env = {**mem, **regs, "me": t}
        if ins.cond(env):
            pc = ins.target
    new_pcs = pcs[:t] + (pc,) + pcs[t + 1 :]
    new_regs = regs_t[:t] + (tuple(sorted(regs.items())),) + regs_t[t + 1 :]
    return new_pcs, tuple(sorted(mem.items())), new_regs


def _done(prog: Program, state: State, t: int) -> bool:
    return state[0][t] >= len(prog.threads[t])


def all_interleavings(prog: Program, max_steps: int = 14):
    """Every schedule of a straight-line program and its final memory.

    A schedule is the sequence of thread numbers in the order their steps
    run. Two threads with m and n steps have C(m + n, m) of them, so the
    count explodes; programs are capped at max_steps steps in total.

    Returns:
        list of (schedule, final memory dict).

    Raises:
        ValueError: for jumps (use reachable_states) or too many steps.
    """
    lengths = [len(t) for t in prog.threads]
    if any(i.op == "jump" for t in prog.threads for i in t):
        raise ValueError("all_interleavings needs straight-line threads")
    if sum(lengths) > max_steps:
        raise ValueError(f"{sum(lengths)} steps exceed max_steps = {max_steps}")
    out = []

    def rec(state: State, sched: list[int]) -> None:
        live = [t for t in range(len(lengths)) if not _done(prog, state, t)]
        if not live:
            out.append((tuple(sched), dict(state[1])))
            return
        for t in live:
            rec(_step(prog, state, t), [*sched, t])

    rec(_start(prog), [])
    return out


def reachable_states(prog: Program, max_states: int = 200_000) -> set[State]:
    """All states reachable under any scheduling (breadth-first search).

    Works with loops (jumps), as long as the state space is finite: this
    is explicit-state model checking.

    Raises:
        RuntimeError: if more than max_states states are reachable.
    """
    start = _start(prog)
    seen = {start}
    todo = deque([start])
    while todo:
        s = todo.popleft()
        for t in range(len(prog.threads)):
            if not _done(prog, s, t):
                n = _step(prog, s, t)
                if n not in seen:
                    seen.add(n)
                    todo.append(n)
                    if len(seen) > max_states:
                        raise RuntimeError("state space too large")
    return seen


def outcomes(prog: Program, var: str) -> set[int]:
    """Possible final values of var over all terminating schedules."""
    finals = [
        s for s in reachable_states(prog)
        if all(_done(prog, s, t) for t in range(len(prog.threads)))
    ]  # fmt: skip
    return {dict(s[1]).get(var, 0) for s in finals}


def mutual_exclusion(prog: Program) -> bool:
    """True iff no reachable state has two threads in a critical section."""
    for pcs, _, _ in reachable_states(prog):
        inside = sum(
            1
            for t, pc in enumerate(pcs)
            if pc < len(prog.threads[t]) and prog.threads[t][pc].op == "crit"
        )
        if inside > 1:
            return False
    return True


def lost_update_program(atomic: bool = False, threads: int = 2) -> Program:
    """Each thread increments x once: r = x; r += 1; x = r (or one atomic add)."""
    if atomic:
        body = [atomic_add("x", 1)]
    else:
        body = [read("x", "r"), add("r", 1), write("x", "r")]
    return Program.of(*[body] * threads)


def peterson_program(correct: bool = True) -> Program:
    """Peterson's lock for two threads around a critical section.

        flag[me] = 1; turn = other
        while flag[other] and turn == other: spin
        critical section
        flag[me] = 0

    With correct=False a thread first checks the other flag and only then
    raises its own (no turn variable); the explorer finds the interleaving
    in which both look, both see 0, and both enter.
    """
    threads = []
    for me, other in ((0, 1), (1, 0)):
        fo = f"flag{other}"
        body = [write(f"flag{me}", value=1)]
        if correct:
            body.append(write("turn", value=other))
            body += [read(fo, "f"), read("turn", "u"),
                     jump_if(lambda e, o=other: e["f"] == 1 and e["u"] == o, 2,
                             f"if flag{other} and turn == {other}: retry")]  # fmt: skip
            body += [crit(), write(f"flag{me}", value=0)]
        else:  # look first, then raise the flag: both can look at once
            retry = jump_if(lambda e: e["f"] == 1, 0, f"if {fo}: retry")
            body = [read(fo, "f"), retry, write(f"flag{me}", value=1), crit(),
                    write(f"flag{me}", value=0)]  # fmt: skip
        threads.append(body)
    return Program.of(*threads)


# --------------------------------------------------------------------------
# Cache coherence (MESI)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CoherenceStats:
    """Counted coherence events of a run.

    Attributes:
        hits: accesses served by the own cache without bus traffic.
        bus_reads: line fetched for reading (miss).
        bus_upgrades: write to a line held Shared (others invalidated).
        bus_read_exclusive: write miss (fetch the line and invalidate others).
        invalidations: copies destroyed in other caches.
    """

    hits: int
    bus_reads: int
    bus_upgrades: int
    bus_read_exclusive: int
    invalidations: int

    @property
    def bus_transactions(self) -> int:
        return self.bus_reads + self.bus_upgrades + self.bus_read_exclusive


def simulate_coherent_caches(
    accesses: Sequence[tuple[int, str, int]], line_bytes: int = 64
) -> CoherenceStats:
    """Run a global sequence of (core, 'r' or 'w', address) through MESI.

    Each core has a private cache (unbounded here, so apart from the first
    access to a line only coherence misses occur). A line is Modified,
    Exclusive, Shared or Invalid per core: reading an Invalid line is a bus
    read (others drop to Shared); writing a Shared line is an upgrade that
    invalidates every other copy; writing an Invalid line is a
    read-exclusive. Two cores writing different variables in the same line
    therefore ping-pong it: false sharing.

    Cost: O(len(accesses) * cores).
    """
    state: dict[tuple[int, int], str] = {}
    hits = br = bu = brx = inv = 0
    cores = {c for c, _, _ in accesses}
    for core, op, addr in accesses:
        line = addr // line_bytes
        mine = state.get((core, line), "I")
        others = [c for c in cores if c != core and state.get((c, line), "I") != "I"]
        if op == "r":
            if mine != "I":
                hits += 1
            else:
                br += 1
                for c in others:
                    state[(c, line)] = "S"
                state[(core, line)] = "S" if others else "E"
        elif op == "w":
            if mine in ("M", "E"):
                hits += 1
            else:
                if mine == "S":
                    bu += 1
                else:
                    brx += 1
                for c in others:
                    state[(c, line)] = "I"
                    inv += 1
            state[(core, line)] = "M"
        else:
            raise ValueError(f"op must be 'r' or 'w', got {op!r}")
    return CoherenceStats(hits, br, bu, brx, inv)


def false_sharing_trace(
    cores: int = 2, updates: int = 100, padding: int = 8
) -> list[tuple[int, str, int]]:
    """Each core increments its own counter, round-robin; counter c lives at
    address c * padding bytes. padding = 8 packs them into one line,
    padding >= 64 gives each its own line."""
    out = []
    for _ in range(updates):
        for c in range(cores):
            out += [(c, "r", c * padding), (c, "w", c * padding)]
    return out


def spin_lock_trace(
    kind: str, cores: int = 4, acquisitions: int = 3, hold: int = 4
) -> list[tuple[int, str, int]]:
    """Memory accesses of `cores` threads competing for one spin lock.

    Round-robin scheduler, at most one access per thread per turn. The
    holder releases in the hold-th turn after it took the lock.

        "tas"     spin with test-and-set (a write every attempt)
        "ttas"    spin reading the lock, test-and-set in the turn
                  after it looked free (which fails if another was faster)
        "ticket"  take a ticket (fetch-and-add on 'next'), spin reading
                  'serving' until it equals the ticket; release increments it

    The lock variables live in one cache line (address 0 and 8).
    """
    if kind not in ("tas", "ttas", "ticket"):
        raise ValueError("kind must be 'tas', 'ttas' or 'ticket'")
    out: list[tuple[int, str, int]] = []
    locked, holder, left_in_cs = False, None, 0
    done = [0] * cores
    ticket = [None] * cores
    looks_free = [False] * cores  # ttas: the last read saw the lock free
    nxt = serving = 0
    while min(done) < acquisitions:
        for c in range(cores):
            if done[c] >= acquisitions:
                continue
            if holder == c:
                left_in_cs -= 1
                if left_in_cs <= 0:  # release
                    out.append((c, "w", 8 if kind == "ticket" else 0))
                    holder, locked = None, False
                    if kind == "ticket":
                        serving += 1
                        ticket[c] = None
                    done[c] += 1
                continue
            if kind == "tas":
                out.append((c, "w", 0))
                if not locked:
                    locked, holder, left_in_cs = True, c, hold
            elif kind == "ttas":
                if looks_free[c]:
                    out.append((c, "w", 0))
                    looks_free[c] = False
                    if not locked:
                        locked, holder, left_in_cs = True, c, hold
                else:
                    out.append((c, "r", 0))
                    looks_free[c] = not locked
            else:
                if ticket[c] is None:
                    out.append((c, "w", 0))  # fetch-and-add on next
                    ticket[c] = nxt
                    nxt += 1
                    continue
                out.append((c, "r", 8))
                if serving == ticket[c] and holder is None:
                    holder, left_in_cs = c, hold
    return out


# --------------------------------------------------------------------------
# Barriers and reductions
# --------------------------------------------------------------------------


def sense_reversing_barrier(
    p: int, rounds: int = 3, rng: np.random.Generator | int = 0
) -> tuple[bool, int]:
    """Simulate p threads passing a centralised sense-reversing barrier.

    Shared: count = p, sense = 0. Each thread flips its local sense, does
    an atomic decrement; the last one resets count and flips the shared
    sense, the others spin until sense equals their local sense. Threads
    take steps in random order. The check: in every round, no thread
    leaves before all have arrived.

    Returns:
        (correct, number of spin steps wasted while waiting).
    """
    g = np.random.default_rng(rng)
    count, sense = p, 0
    local = [0] * p
    arrived_round = [0] * p
    phase = ["work"] * p
    spins = 0
    ok = True
    while min(arrived_round) < rounds or any(ph != "work" for ph in phase):
        t = int(g.integers(p))
        if phase[t] == "work":
            if arrived_round[t] >= rounds:
                continue
            local[t] ^= 1
            arrived_round[t] += 1
            count -= 1
            if count == 0:
                count = p
                sense = local[t]
                phase[t] = "work"
            else:
                phase[t] = "spin"
        else:
            if sense == local[t]:
                phase[t] = "work"
                if min(arrived_round) < arrived_round[t]:
                    ok = False  # left before a slower thread arrived
            else:
                spins += 1
    return ok, spins


def barrier_cost(
    kind: str, p: int, t_atomic: float = 1.0, t_flag: float = 1.0
) -> float:
    """Critical path of one barrier episode under a simple cost model.

        "central"  p serialised atomic decrements on one counter, then one
                   flag broadcast: p t_atomic + t_flag
        "tree"     combining tree of fan-in 2: ceil(log2 p) levels of
                   arrival and as many of wake-up: 2 ceil(log2 p) t_flag

    Raises:
        ValueError: for an unknown kind or p < 1.
    """
    if p < 1:
        raise ValueError("p must be >= 1")
    if kind == "central":
        return p * t_atomic + t_flag
    if kind == "tree":
        return 2 * ceil(log2(p)) * t_flag if p > 1 else 0.0
    raise ValueError("kind must be 'central' or 'tree'")


def reduction_strategies(
    values: Sequence[float], p: int, t_add: float = 1.0, t_sync: float = 20.0
) -> dict[str, tuple[float, float]]:
    """Sum `values` with p threads three ways: (result, modelled time).

        "critical"   every addition inside a lock: n (t_add + t_sync), serial
        "atomic"     atomic adds on one variable, contended: n t_add + n t_sync / 2
        "privatize"  each thread sums n / p locally, then a tree combine:
                     ceil(n / p) t_add + ceil(log2 p) (t_add + t_sync)

    All three return the same sum up to rounding (privatize adds in another
    order); only the time differs.
    """
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    total = float(v.sum())
    chunks = np.array_split(v, p)
    private = float(sum(c.sum() for c in chunks))
    L = ceil(log2(p)) if p > 1 else 0
    return {
        "critical": (total, n * (t_add + t_sync)),
        "atomic": (total, n * t_add + n * t_sync / 2),
        "privatize": (private, ceil(n / p) * t_add + L * (t_add + t_sync)),
    }


# --------------------------------------------------------------------------
# Scheduling task graphs
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TaskGraph:
    """A DAG of tasks: work[i] and the list of predecessors of task i."""

    work: np.ndarray
    preds: tuple[tuple[int, ...], ...]

    @property
    def n(self) -> int:
        return len(self.work)

    def total_work(self) -> float:
        """T_1: the time on one processor."""
        return float(self.work.sum())

    def span(self) -> float:
        """T_inf: the longest path (critical path), the time on infinitely many."""
        finish = np.zeros(self.n)
        for i in range(self.n):  # tasks are in topological order
            finish[i] = self.work[i] + max(
                (finish[j] for j in self.preds[i]), default=0
            )
        return float(finish.max())


def fork_join_graph(depth: int, leaf: float = 1.0, node: float = 0.2) -> TaskGraph:
    """A binary fork-join tree: each internal task forks two children and a
    join task waits for both (like recursive divide and conquer)."""
    work: list[float] = []
    preds: list[tuple[int, ...]] = []

    def build(d: int, parent: int | None) -> int:
        """Returns the index of the subtree's final (join or leaf) task."""
        if d == 0:
            work.append(leaf)
            preds.append(() if parent is None else (parent,))
            return len(work) - 1
        work.append(node)
        preds.append(() if parent is None else (parent,))
        me = len(work) - 1
        a = build(d - 1, me)
        b = build(d - 1, me)
        work.append(node)
        preds.append((a, b))
        return len(work) - 1

    build(depth, None)
    return TaskGraph(np.array(work), tuple(preds))


def random_graph(
    n: int, p_edge: float = 0.1, rng: np.random.Generator | int = 0
) -> TaskGraph:
    """n tasks in topological order, each with work in [1, 3) and an edge
    from every earlier task with probability p_edge."""
    g = np.random.default_rng(rng)
    work = g.uniform(1, 3, n)
    preds = tuple(
        tuple(int(j) for j in np.nonzero(g.random(i) < p_edge)[0]) for i in range(n)
    )
    return TaskGraph(work, preds)


@dataclass(frozen=True, eq=False)
class Schedule:
    """A schedule: makespan, per-processor timeline, steals."""

    makespan: float
    events: list
    steals: int = 0


def brent_bound(T1: float, Tinf: float, p: int) -> float:
    """Brent / Graham: any greedy schedule takes at most T_1 / p + T_inf."""
    return T1 / p + Tinf


def greedy_schedule(graph: TaskGraph, p: int) -> Schedule:
    """List scheduling: whenever a processor is idle and a task is ready, run it.

    Greedy schedules never idle while work is available, which is exactly
    what Brent's bound needs: T_p <= T_1 / p + T_inf.
    """
    n = graph.n
    remaining = [len(pr) for pr in graph.preds]
    succ: list[list[int]] = [[] for _ in range(n)]
    for i, pr in enumerate(graph.preds):
        for j in pr:
            succ[j].append(i)
    ready = deque(i for i in range(n) if remaining[i] == 0)
    free_at = [0.0] * p
    running: list[tuple[float, int, int]] = []  # (finish, proc, task)
    events, t = [], 0.0
    while ready or running:
        idle = [q for q in range(p) if free_at[q] <= t]
        while ready and idle:
            q = idle.pop(0)
            i = ready.popleft()
            end = t + graph.work[i]
            events.append(Event(q, "compute", t, end, str(i)))
            free_at[q] = end
            running.append((end, q, i))
        running.sort()
        end, q, i = running.pop(0)
        t = end
        for k in succ[i]:
            remaining[k] -= 1
            if remaining[k] == 0:
                ready.append(k)
        while running and running[0][0] <= t:
            _, _, i2 = running.pop(0)
            for k in succ[i2]:
                remaining[k] -= 1
                if remaining[k] == 0:
                    ready.append(k)
    return Schedule(max(e.end for e in events), events)


def work_stealing_schedule(
    graph: TaskGraph,
    p: int,
    steal_cost: float = 0.1,
    rng: np.random.Generator | int = 0,
) -> Schedule:
    """Randomised work stealing (Cilk style), simulated with discrete events.

    Every processor keeps a deque. It pushes the tasks its finished task
    makes ready and pops from the bottom (LIFO, good locality); an idle
    processor steals from the top of the deque of a random processor that
    has work, paying steal_cost per steal. Failed attempts are not modelled:
    with nothing to steal it waits for the next completion. No central
    queue, so no central bottleneck; for fork-join graphs (one root, bounded
    out-degree) the expected time is T_1 / p + O(T_inf). Many independent
    tasks all start in the first processor's deque and cost about one steal
    each.
    """
    g = np.random.default_rng(rng)
    n = graph.n
    remaining = [len(pr) for pr in graph.preds]
    succ: list[list[int]] = [[] for _ in range(n)]
    for i, pr in enumerate(graph.preds):
        for j in pr:
            succ[j].append(i)
    deques = [deque() for _ in range(p)]
    for i in range(n):
        if remaining[i] == 0:
            deques[0].append(i)
    clock = [0.0] * p
    finished = 0
    events, steals = [], 0
    pending: list[tuple[float, int, int]] = []  # tasks running: (end, proc, task)
    while finished < n:
        q = int(np.argmin(clock))
        t = clock[q]
        # complete everything that ended by t
        pending.sort()
        while pending and pending[0][0] <= t:
            end, owner, i = pending.pop(0)
            finished += 1
            for k in succ[i]:
                remaining[k] -= 1
                if remaining[k] == 0:
                    deques[owner].append(k)
        if finished == n:
            break
        if deques[q]:
            i = deques[q].pop()
            end = t + graph.work[i]
            events.append(Event(q, "compute", t, end, str(i)))
            pending.append((end, q, i))
            clock[q] = end
            continue
        victims = [v for v in range(p) if v != q and deques[v]]
        if victims:
            v = victims[int(g.integers(len(victims)))]
            i = deques[v].popleft()  # the oldest task: usually the biggest
            steals += 1
            start = t + steal_cost
            events.append(Event(q, "comm", t, start, "steal"))
            end = start + graph.work[i]
            events.append(Event(q, "compute", start, end, str(i)))
            pending.append((end, q, i))
            clock[q] = end
        else:  # nothing to steal: wait for the next completion
            nxt = min((e for e, _, _ in pending), default=t + steal_cost)
            wait_until = max(nxt, t + 1e-12)
            events.append(Event(q, "idle", t, wait_until, ""))
            clock[q] = wait_until
    makespan = max(e.end for e in events if e.kind == "compute")
    return Schedule(makespan, [e for e in events if e.start < makespan], steals)


def interleaving_count(lengths: Sequence[int]) -> int:
    """Number of schedules of threads with these step counts: the multinomial
    coefficient (sum n_i)! / prod n_i!."""
    total, out = 0, 1
    for k in lengths:
        total += k
        out *= comb(total, k)
    return out


# --------------------------------------------------------------------------
# OpenMP loop schedules
# --------------------------------------------------------------------------

_LOOP_KINDS = ("static", "dynamic", "guided")


@dataclass(frozen=True, eq=False)
class LoopSchedule:
    """Outcome of loop_schedule.

    Attributes:
        kind: the schedule kind ('static', 'dynamic' or 'guided').
        chunk: the chunk parameter c (0 for plain 'static': one block each).
        p: number of threads.
        chunks: (thread, first, stop) per chunk in the order they were
            handed out; the chunk covers iterations first, ..., stop - 1.
        finish: finish time of every thread, shape (p,).
        makespan: max(finish), the time of the whole loop.
        events: ch19 Events for viz.gantt: kind 'compute' for the work of a
            chunk (label 'first-last'), 'comm' for its dispatch overhead.
        total: sum of the iteration costs, T_1.
        max_cost: the most expensive single iteration.
    """

    kind: str
    chunk: int
    p: int
    chunks: tuple[tuple[int, int, int], ...]
    finish: np.ndarray
    makespan: float
    events: list
    total: float
    max_cost: float

    @property
    def n_chunks(self) -> int:
        return len(self.chunks)

    @property
    def lower_bound(self) -> float:
        """No schedule beats max(T_1 / p, the largest iteration)."""
        return max(self.total / self.p, self.max_cost)

    @property
    def efficiency(self) -> float:
        """T_1 / (p * makespan): 1 for a perfectly balanced loop."""
        return self.total / (self.p * self.makespan) if self.makespan else 1.0

    def iterations(self, thread: int) -> np.ndarray:
        """The iterations thread `thread` executed, in execution order."""
        out = [np.arange(a, b) for t, a, b in self.chunks if t == thread]
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def _parse_loop_kind(kind: str) -> tuple[str, int]:
    name, _, c = kind.replace(" ", "").partition(",")
    if name not in _LOOP_KINDS:
        raise ValueError(f"kind must be one of {_LOOP_KINDS} with an optional ',c'")
    if not c:
        return name, 0 if name == "static" else 1
    if not c.isdigit() or int(c) < 1:
        raise ValueError(f"kind: the chunk size must be a positive integer, got {c!r}")
    return name, int(c)


def _loop_chunks(name: str, c: int, n: int, p: int) -> list[tuple[int, int]]:
    """(first, stop) of every chunk in hand-out order: the only place where
    the kinds differ. guided shrinks with the iterations left, so it is
    computed on the fly by the driver."""
    if name == "static" and c == 0:  # one contiguous block per thread
        q, r = divmod(n, p)
        starts = [t * q + min(t, r) for t in range(p + 1)]
        return [(starts[t], starts[t + 1]) for t in range(p)]
    return [(a, min(a + c, n)) for a in range(0, n, c)]


def loop_schedule(
    costs: Sequence[float] | np.ndarray,
    p: int,
    kind: str = "static",
    overhead: float = 0.0,
) -> LoopSchedule:
    """Simulate `#pragma omp parallel for schedule(kind)` on p threads.

    Iteration i costs costs[i]. The kinds, as in OpenMP:

        "static"     n iterations split into p contiguous blocks of
                     n // p or n // p + 1, block t to thread t;
        "static,c"   chunks of c iterations dealt round-robin: chunk k goes
                     to thread k mod p, fixed before the loop starts;
        "dynamic,c"  chunks of c taken from a shared counter by whichever
                     thread is free first ("dynamic" means c = 1);
        "guided,c"   like dynamic, but each chunk is
                     max(ceil(remaining / p), c) iterations: big chunks
                     first, small ones at the end ("guided" means c = 1).

    Static assignment is computed once at loop entry from n and p, with no
    synchronisation between threads, so it is free here; every chunk a
    thread takes from the shared counter (dynamic, guided) costs
    `overhead` before its work starts (an atomic increment on a contended
    cache line). Free threads are served in the order
    (free time, thread id), so the simulation is deterministic. guided
    hands out about p ln(n / p) + p chunks, dynamic,c ceil(n / c).

    Raises:
        ValueError: for empty or negative costs, p < 1, overhead < 0 or a
            kind that is not one of the above.

    Cost: O(n_chunks log p) for the event queue plus O(n) for the costs.
    """
    w = np.array(costs, dtype=np.float64).ravel()
    if w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("costs must be a non-empty array of finite values >= 0")
    if int(p) != p or p < 1:
        raise ValueError(f"p must be a positive integer, got {p}")
    if not overhead >= 0:
        raise ValueError(f"overhead must be >= 0, got {overhead}")
    p = int(p)
    name, c = _parse_loop_kind(kind)
    n = w.size
    prefix = np.concatenate([[0.0], np.cumsum(w)])
    finish = np.zeros(p)
    events: list[Event] = []
    chunks: list[tuple[int, int, int]] = []

    def run(t: int, a: int, b: int, cost_dispatch: float) -> None:
        start = finish[t]
        if cost_dispatch > 0:
            events.append(Event(t, "comm", start, start + cost_dispatch, "dispatch"))
            start += cost_dispatch
        end = start + float(prefix[b] - prefix[a])
        events.append(Event(t, "compute", start, end, f"{a}-{b - 1}"))
        finish[t] = end
        chunks.append((t, a, b))

    if name == "static":  # assignment fixed up front, round-robin
        for k, (a, b) in enumerate(_loop_chunks(name, c, n, p)):
            if b > a:
                run(k % p, a, b, 0.0)
    else:  # a shared counter: the thread that is free first takes the next chunk
        free = [(0.0, t) for t in range(p)]
        a = 0
        while a < n:
            _, t = heapq.heappop(free)
            size = c if name == "dynamic" else max(ceil((n - a) / p), c)
            b = min(a + size, n)
            run(t, a, b, float(overhead))
            heapq.heappush(free, (float(finish[t]), t))
            a = b
    return LoopSchedule(
        kind=name,
        chunk=c,
        p=p,
        chunks=tuple(chunks),
        finish=finish.copy(),
        makespan=float(finish.max()),
        events=events,
        total=float(prefix[-1]),
        max_cost=float(w.max()),
    )


def loop_workload(
    kind: str,
    n: int,
    rng: np.random.Generator | int = 0,
    max_iter: int = 200,
) -> np.ndarray:
    """Iteration costs of four classic loops, shape (n,).

        "uniform"     every iteration costs 1;
        "triangular"  iteration i costs i + 1 (the inner loop of
                      for i: for j <= i, e.g. a triangular matrix with its
                      diagonal);
        "heavy"       Pareto(alpha = 1.5) costs with minimum 1: mostly
                      cheap, occasionally huge (random, uses rng);
        "mandelbrot"  row i of an n x 2n grid over [-2, 0.6] x [-1.2, 1.2]
                      costs the total escape-time iterations of its pixels
                      (capped at max_iter): rows through the set are
                      expensive, rows outside it cheap.

    Raises:
        ValueError: for an unknown kind, n < 1 or max_iter < 1.

    Cost: O(n) for the first three; O(2 n^2 max_iter) for mandelbrot.
    """
    if int(n) != n or n < 1:
        raise ValueError(f"n must be a positive integer, got {n}")
    n = int(n)
    if kind == "uniform":
        return np.ones(n)
    if kind == "triangular":
        return np.arange(1, n + 1, dtype=np.float64)
    if kind == "heavy":
        return np.random.default_rng(rng).pareto(1.5, n) + 1.0
    if kind == "mandelbrot":
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        y = np.linspace(-1.2, 1.2, n)
        x = np.linspace(-2.0, 0.6, 2 * n)
        cgrid = x[None, :] + 1j * y[:, None]
        z = np.zeros_like(cgrid)
        count = np.zeros(cgrid.shape)
        alive = np.ones(cgrid.shape, dtype=bool)
        for _ in range(max_iter):
            z[alive] = z[alive] ** 2 + cgrid[alive]
            count += alive
            alive &= np.abs(z) <= 2.0
            if not alive.any():
                break
        return count.sum(axis=1)
    raise ValueError("kind must be 'uniform', 'triangular', 'heavy' or 'mandelbrot'")
