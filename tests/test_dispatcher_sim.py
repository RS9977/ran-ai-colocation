import numpy as np
import pytest

from slotguard.analysis import Block, derive
from slotguard.backend_sim import SimBackend, SimSpec, default_spec
from slotguard.clock import FakeClock
from slotguard.dispatcher import levels_for, run_block
from slotguard.policy import FreeRun, NoAI

US = 1000
T = 500 * US


def spec(**kw):
    s = SimSpec(ran_service_us=[(130, 160), (50, 65)], ran_launch_us=(15, 25),
                ai_service_us=[(40, 50), (5000, 5000)], ai_launch_us=(15, 20))
    for k, v in kw.items():
        setattr(s, k, v)
    return s


# ------------------------------------------------------------------ simulator alone

def _trace(sim):
    return sim.trace()


def test_job_never_starts_before_arrival_and_fifo_order():
    clk = FakeClock()
    sim = SimBackend(clk, spec(seed=3))
    hs = []
    for i in range(30):
        hs.append(sim.launch_ai(0) if i % 3 else sim.launch_ran(0))
        clk.advance(37 * US)
    sim.drain()
    tr = _trace(sim)
    for arr, st, fin, _ in tr:
        assert st >= arr and fin > st
    starts = [st for _, st, _, _ in tr]
    assert starts == sorted(starts)


def test_prio_overtakes_pending_not_running():
    clk = FakeClock()
    sim = SimBackend(clk, spec(discipline="prio"))
    a1 = sim.launch_ai(1)          # starts at once, runs 5 ms
    a2 = sim.launch_ai(1)          # pending
    r = sim.launch_ran(0)          # pending, arrives after a2
    sim.drain()
    tr = _trace(sim)
    assert tr[r][1] >= tr[a1][2]                # never preempts the running chunk
    assert tr[r][1] < tr[a2][1]                 # overtakes the pending chunk
    clk2 = FakeClock()
    fifo = SimBackend(clk2, spec(discipline="fifo"))
    _, b2, rr = fifo.launch_ai(1), fifo.launch_ai(1), fifo.launch_ran(0)
    fifo.drain()
    t2 = _trace(fifo)
    assert t2[rr][1] >= t2[b2][2]


def test_overlap_penalty_only_with_ai_in_system():
    clk = FakeClock()
    sim = SimBackend(clk, spec(overlap_penalty=1.0, seed=1))
    r0 = sim.launch_ran(0)
    clk.advance(1000 * US)
    a = sim.launch_ai(1)
    r1 = sim.launch_ran(0)
    sim.drain()
    assert 130 <= sim.gpu_span_us(r0) <= 160
    assert 260 <= sim.gpu_span_us(r1) <= 320
    assert sim.done(a)


def test_slow_from():
    clk = FakeClock()
    sim = SimBackend(clk, spec(slow_factor=2.0, slow_from=3))
    hs = [sim.launch_ai(0) for _ in range(6)]
    spans = [sim.gpu_span_us(h) for h in hs]
    assert all(40 <= s <= 50 for s in spans[:3]) and all(80 <= s <= 100 for s in spans[3:])


def test_same_seed_same_trace(cfg):
    def run(seed):
        clk = FakeClock()
        b = SimBackend(clk, default_spec("matmul", cfg, discipline="fifo", seed=seed))
        log = run_block(b, clk, FreeRun(3, 2), n_slots=200, period_ns=T)
        return log.s_done_ns.tolist(), log.c_done_ns.tolist()
    assert run(5) == run(5)
    assert run(5) != run(6)


# ------------------------------------------------------------------ dispatcher

def _block(log, D=1500.0, Dt=500.0):
    arrays = {k: getattr(log, k) for k in ("s_level", "s_release_ns", "s_submit_start_ns",
                                           "s_submit_done_ns", "s_done_ns", "s_gpu_span_us",
                                           "s_ai_out", "s_cpu_stall", "s_dropped", "s_warmup")}
    return Block("mem", arrays, {"deadline_us": D, "tight_deadline_us": Dt}, log.loop_hist)


def test_release_times_exact_and_one_entry_per_slot(cfg):
    clk = FakeClock()
    b = SimBackend(clk, default_spec("matmul", cfg, discipline="fifo", seed=1))
    log = run_block(b, clk, NoAI(), n_slots=300, period_ns=T, warmup_slots=10)
    assert np.array_equal(log.s_release_ns, np.arange(300) * T)
    for name in ("s_level", "s_submit_start_ns", "s_submit_done_ns", "s_done_ns",
                 "s_gpu_span_us", "s_ai_out", "s_cpu_stall", "s_dropped", "s_warmup"):
        assert getattr(log, name).shape == (300,)
    assert log.s_warmup.sum() == 10
    assert (log.s_submit_start_ns >= log.s_release_ns).all()
    assert log.completed and (log.s_done_ns > 0).all()


def test_backlog_drops():
    clk = FakeClock()
    b = SimBackend(clk, spec())
    log = run_block(b, clk, FreeRun(1, depth=1), n_slots=200, period_ns=T, max_backlog=8)
    dropped = log.s_dropped == 1
    assert dropped.any()
    assert (log.s_done_ns[dropped] == -1).all()
    assert (log.s_submit_done_ns[dropped] == -1).all()
    assert log.max_ran_outstanding <= 8
    d = derive(_block(log))
    assert d.miss[dropped].all()


def test_stall_flags_right_slots():
    clk = FakeClock()
    b = SimBackend(clk, spec())
    t0 = 5_000_000                       # the first now() returns 0, so t0 = 5 ms
    clk.add_stall(t0 + 50 * T + 100 * US, 1_200 * US)
    log = run_block(b, clk, NoAI(), n_slots=100, period_ns=T, stall_ns=100 * US)
    flagged = np.flatnonzero(log.s_cpu_stall)
    assert log.n_stalls == 1
    # slot 50 is outstanding when the stall starts; releases 51 and 52 fall inside it
    assert set(flagged.tolist()) == {50, 51, 52}


def test_unfinished_slots_count_as_misses():
    log_like = type("L", (), {})()
    n = 5
    log_like.s_level = np.zeros(n, np.int8)
    log_like.s_release_ns = np.arange(n) * T
    log_like.s_submit_start_ns = np.arange(n) * T
    log_like.s_submit_done_ns = np.arange(n) * T + 10
    done = np.arange(n) * T + 100 * US
    done[3] = -1
    log_like.s_done_ns = done
    log_like.s_gpu_span_us = np.zeros(n, np.float32)
    for k in ("s_ai_out", "s_cpu_stall", "s_dropped", "s_warmup"):
        setattr(log_like, k, np.zeros(n, np.int8))
    log_like.loop_hist = np.zeros(48)
    d = derive(_block(log_like))
    assert d.miss.tolist() == [False, False, False, True, False]
    assert np.isinf(d.R[3])


@pytest.mark.parametrize("depth", [1, 2])
def test_ai_outstanding_never_exceeds_depth(cfg, depth):
    clk = FakeClock()
    b = SimBackend(clk, default_spec("matmul", cfg, discipline="fifo", seed=2))
    log = run_block(b, clk, FreeRun(4, depth=depth), n_slots=200, period_ns=T)
    assert 1 <= log.max_ai_outstanding <= depth


def test_ran_disabled_and_max_chunks(cfg):
    clk = FakeClock()
    b = SimBackend(clk, default_spec("matmul", cfg, discipline="fifo", seed=2))
    log = run_block(b, clk, FreeRun(2, depth=2), n_slots=100, period_ns=T, ran_enabled=False)
    assert log.s_release_ns.size == 0 and log.s_done_ns.size == 0
    assert log.c_issue_ns.size > 0
    log = run_block(b, clk, FreeRun(2, depth=1), n_slots=10**6, period_ns=T, ran_enabled=False,
                    max_chunks=7, start_delay_ns=0)
    assert log.c_issue_ns.size == 7 and (log.c_done_ns >= 0).all()


def test_chunk_log_full_invalidates():
    clk = FakeClock()
    b = SimBackend(clk, spec())
    log = run_block(b, clk, FreeRun(0, 1), n_slots=50, period_ns=T, chunk_capacity=5)
    assert log.chunk_log_full and log.c_issue_ns.size == 5


def test_levels_and_pattern(cfg):
    assert levels_for("DDDDU", 10).tolist() == [1, 1, 1, 1, 0, 1, 1, 1, 1, 0]
    clk = FakeClock()
    b = SimBackend(clk, default_spec("matmul", cfg, discipline="fifo", seed=2))
    log = run_block(b, clk, NoAI(), n_slots=50, period_ns=T, levels=levels_for("DDDDU", 50))
    spans = log.s_gpu_span_us
    assert spans[log.s_level == 1].max() < spans[log.s_level == 0].min()


# ------------------------------------------------------------------ start / completion bounds

def test_started_and_start_time_between_launch_and_done():
    clk = FakeClock()
    sim = SimBackend(clk, spec())
    h = sim.launch_ai(1)                 # 5 ms chunk
    r = sim.launch_ran(0)                # waits behind it (one server)
    assert sim.started(h) and not sim.started(r)
    clk.advance(5_100 * US)
    assert sim.started(r)
    clk2 = FakeClock()
    b = SimBackend(clk2, spec())
    log = run_block(b, clk2, FreeRun(1, depth=1), n_slots=200, period_ns=T, max_backlog=8)
    fin = log.s_done_ns >= 0
    seen = fin & (log.s_start_ns >= 0)
    assert seen.sum() > 50
    assert (log.s_start_ns[seen] >= log.s_submit_done_ns[seen]).all()
    assert (log.s_start_ns[seen] <= log.s_done_ns[seen]).all()
    dropped = log.s_dropped == 1
    assert dropped.any()
    assert (log.s_start_ns[dropped] == -1).all() and (log.s_done_lo_ns[dropped] == -1).all()


def test_completion_lower_bound(cfg):
    clk = FakeClock()                    # 2 us per now()
    b = SimBackend(clk, default_spec("matmul", cfg, discipline="fifo", seed=3))
    log = run_block(b, clk, NoAI(), n_slots=400, period_ns=T)
    fin = log.s_done_ns >= 0
    assert fin.all()
    lo, done = log.s_done_lo_ns, log.s_done_ns
    assert (lo <= done).all() and (lo >= log.s_submit_done_ns).all()
    assert (np.diff(lo) >= 0).all()
    u = done - lo
    assert u.max() <= 4 * 2 * US           # an undisturbed slot: a few ticks
    # the true completion (simulator trace) lies in (lo, done]
    tr = b.trace()
    t0 = log.t0_ns
    true_fin = np.array([f for _, _, f, ran in tr if ran]) - t0
    assert (true_fin > lo).all() and (true_fin <= done).all()


def test_cpu_stall_inside_a_slot_shows_as_detection_uncertainty():
    clk = FakeClock()
    b = SimBackend(clk, spec())
    t0 = 5_000_000
    clk.add_stall(t0 + 50 * T + 50 * US, 300 * US)        # slot 50 runs 130 to 160 us
    log = run_block(b, clk, NoAI(), n_slots=100, period_ns=T, stall_ns=100 * US)
    u = (log.s_done_ns - log.s_done_lo_ns) / 1000.0
    assert abs(u[50] - 300) <= 10 and log.s_cpu_stall[50] == 1
    others = np.delete(u, 50)
    assert others.max() <= 8


def test_catch_up_after_long_stall_drops_nothing():
    # regression test of the release-before-completion-poll order: a CPU stall of 12 periods with
    # a fast GPU. Completions are polled before every release, so the overdue releases are
    # launched one by one onto a queue that the GPU keeps emptying; nothing is dropped.
    clk = FakeClock()
    b = SimBackend(clk, spec(ran_service_us=[(20, 30), (10, 15)]))
    t0 = 5_000_000
    clk.add_stall(t0 + 20 * T + 200 * US, 12 * T)
    log = run_block(b, clk, NoAI(), n_slots=100, period_ns=T, max_backlog=8, stall_ns=100 * US)
    assert log.n_stalls == 1
    assert log.s_dropped.sum() == 0 and (log.s_done_ns >= 0).all()
    assert log.max_ran_outstanding < 8


class _JustBeforeRelease:
    """Each slot finishes 1 ns before the next release. `done` answers for the loop-top time
    (FakeClock grid: 2 us), so the completion first shows in the iteration that releases the next
    slot: the case in which a release-first loop counted the next slot as queued."""
    n_rungs = 0

    def __init__(self, clk, t0):
        self.clk, self.t0, self.fin = clk, t0, []

    def launch_ran(self, level):
        k = len(self.fin)
        self.fin.append(self.t0 + (k + 1) * T - 1)
        return k

    def launch_ai(self, rung_idx):
        raise AssertionError("no AI work in this test")

    def done(self, h):
        return self.clk.peek() - self.clk.tick_ns >= self.fin[h]

    def gpu_span_us(self, h):
        return 400.0

    def drain(self):
        pass


def test_slot_finishing_before_the_next_release_is_not_queued():
    from slotguard.analysis import service_us
    clk = FakeClock()
    b = _JustBeforeRelease(clk, 5_000_000)
    log = run_block(b, clk, NoAI(), n_slots=200, period_ns=T)
    X = (log.s_done_ns - log.s_submit_done_ns) / 1000.0
    S = service_us(log.s_submit_done_ns, log.s_done_ns)
    assert np.array_equal(X, S)
    assert (log.s_done_ns[:-1] <= log.s_submit_done_ns[1:]).all()
    assert (log.s_start_ns == -1).all()          # a backend without started(): no start times


# ------------------------------------------------------------------ stall rule: time lost in a poll

LOST = 3_000 * US


class _LoseTimeInDone:
    """Wraps a backend: just before `done()` first returns True for handle `target`, the host
    loses `LOST` (the virtual clock jumps), as when the vCPU is descheduled inside the query."""

    def __init__(self, inner, clk, target):
        self.inner, self.clk, self.target, self.fired = inner, clk, target, False
        self.n_rungs = getattr(inner, "n_rungs", 0)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def done(self, h):
        r = self.inner.done(h)
        if r and h == self.target and not self.fired:
            self.fired = True
            self.clk.advance(LOST)
        return r


def _expected_late_flags(log, j):
    """Slot j and every later slot whose nominal release is at or before j's completion
    timestamp (the time the host resumed)."""
    late = log.s_done_ns[j]
    return {j} | {int(i) for i in np.flatnonzero(log.s_release_ns <= late) if i > j}


def test_time_lost_inside_a_ran_completion_poll_is_a_stall():
    from slotguard.calibrate import alone_stats
    clk = FakeClock()
    b = _LoseTimeInDone(SimBackend(clk, spec()), clk, 50)      # NoAI: handle = slot index
    log = run_block(b, clk, NoAI(), n_slots=100, period_ns=T, stall_ns=100 * US)
    assert b.fired and log.n_stalls == 1                       # counted once, not twice
    flagged = set(np.flatnonzero(log.s_cpu_stall).tolist())
    want = _expected_late_flags(log, 50)
    assert flagged == want and {50, 51, 56} <= want and 57 not in want
    assert log.c_stall.size == 0
    m = alone_stats(log, 2.0, 99.9, 0.25)
    assert m["split"]["u_max"] <= 100 + 5 * 2                  # stall_us + a few ticks
    assert m["n_stall_excluded"] == len(want)
    assert m["max_us"] < 1000                                  # the 3 ms are no service sample


def test_time_lost_in_a_poll_while_a_release_is_due_flags_the_late_release():
    clk = FakeClock()
    inner = _JustBeforeRelease(clk, 5_000_000)
    b = _LoseTimeInDone(inner, clk, 50)
    log = run_block(b, clk, NoAI(), n_slots=100, period_ns=T, stall_ns=100 * US)
    assert b.fired and log.n_stalls == 1
    # slot 50's completion shows in the iteration that releases slot 51: 51 is launched late
    assert log.s_submit_done_ns[51] > log.s_release_ns[51] + LOST - T
    flagged = set(np.flatnonzero(log.s_cpu_stall).tolist())
    assert 51 in flagged and flagged == _expected_late_flags(log, 50)


def test_time_lost_inside_a_chunk_completion_poll_flags_that_chunk_only():
    clk = FakeClock()
    b = _LoseTimeInDone(SimBackend(clk, spec()), clk, 10)      # RAN disabled: handle = chunk
    log = run_block(b, clk, FreeRun(0, depth=1), n_slots=200, period_ns=T, ran_enabled=False,
                    stall_ns=100 * US, start_delay_ns=0)
    assert b.fired and log.n_stalls == 1
    assert log.c_stall.shape == log.c_issue_ns.shape and log.c_stall.dtype == np.int8
    assert np.flatnonzero(log.c_stall).tolist() == [10]


def test_loop_top_stall_flags_the_outstanding_chunk():
    clk = FakeClock()
    b = SimBackend(clk, spec())
    at = 12_000 * US                                           # inside the third 5 ms chunk
    clk.add_stall(at, 300 * US)
    log = run_block(b, clk, FreeRun(1, depth=1), n_slots=100, period_ns=T, ran_enabled=False,
                    stall_ns=100 * US, start_delay_ns=0)
    assert log.n_stalls == 1
    i = np.flatnonzero(log.c_stall).tolist()
    assert len(i) == 1
    assert log.c_issue_ns[i[0]] <= at <= log.c_done_ns[i[0]]


def test_no_injected_stall_no_flag(cfg):
    clk = FakeClock()
    b = SimBackend(clk, default_spec("matmul", cfg, discipline="fifo", seed=2))
    log = run_block(b, clk, FreeRun(3, depth=2), n_slots=400, period_ns=T)
    assert log.n_stalls == 0 and log.c_stall.sum() == 0 and log.s_cpu_stall.sum() == 0
    assert log.c_stall.shape == log.c_issue_ns.shape
