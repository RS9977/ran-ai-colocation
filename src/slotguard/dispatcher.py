"""The dispatcher: the only timed loop. One busy-spinning loop releases RAN slots at absolute times
`t0 + k*T` and asks a policy whether (and which) AI chunk may be issued. No torch import.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

PRETOUCH_LIMIT_BYTES = 256 * 2 ** 20


class Backend(Protocol):
    n_rungs: int

    def launch_ran(self, level: int) -> int: ...
    def launch_ai(self, rung_idx: int) -> int: ...
    def done(self, h: int) -> bool: ...
    def started(self, h: int) -> bool: ...     # optional: the stream has reached slot h
    def gpu_span_us(self, h: int) -> float: ...
    def drain(self) -> None: ...


@dataclass
class BlockLog:
    s_level: np.ndarray
    s_release_ns: np.ndarray
    s_submit_start_ns: np.ndarray
    s_submit_done_ns: np.ndarray
    s_done_ns: np.ndarray
    s_gpu_span_us: np.ndarray
    s_ai_out: np.ndarray
    s_cpu_stall: np.ndarray
    s_dropped: np.ndarray
    s_warmup: np.ndarray
    s_start_ns: np.ndarray        # first poll that saw the slot's start event complete; -1 = none
    s_done_lo_ns: np.ndarray      # lower bound of the completion time; -1 = not finished
    c_rung_idx: np.ndarray        # rung *index*; the block writer converts to values
    c_issue_ns: np.ndarray
    c_launch_done_ns: np.ndarray
    c_done_ns: np.ndarray
    c_wcet_us: np.ndarray
    c_next_release_ns: np.ndarray
    c_planned_cross: np.ndarray
    c_stall: np.ndarray           # 1 = the host did not observe the chunk for > stall_ns
    t0_ns: int
    n_stalls: int
    loop_hist: np.ndarray
    max_ran_outstanding: int
    max_ai_outstanding: int
    completed: bool
    chunk_log_full: bool
    n_backoff: int


def levels_for(pattern: str, n_slots: int) -> np.ndarray:
    """Slot levels for a cyclic pattern over {U, D}: U -> 0 (heavy), D -> 1 (light)."""
    lv = np.array([0 if ch == "U" else 1 for ch in pattern], dtype=np.int8)
    reps = -(-n_slots // len(lv)) if n_slots else 0
    return np.tile(lv, reps)[:n_slots].astype(np.int8)


def chunk_capacity_for(n_slots: int, duration_ns: int, min_w_ns: int) -> int:
    """Chunk-log capacity, from the block duration and the shortest plausible chunk cycle.

    `min_w_ns` is a duration *bound* of the smallest rung (a maximum plus a margin); a
    free-running chunk is typically much shorter, so a quarter of the bound is assumed, but never
    less than 10 us (one launch call alone costs more). The capacity does not depend on the slot
    period, so relaxed timing cannot overflow the log. Arrays are lazily committed, so a generous
    capacity costs address space, not memory. `n_slots` is kept for the call signature.
    """
    cycle_ns = max(10_000, int(min_w_ns) // 4)
    return min(-(-int(duration_ns) // cycle_ns), 48_000_000) + 1024


def _flag_late(s_stall, c_stall, ran_k, ai_i, k: int, jh: int) -> None:
    """Rare path of the stall rule: the host lost more than `stall_ns` inside a completion
    query. Flags the slots still outstanding, the slots not yet released whose nominal release
    is at or before the time the host resumed (`jh`, -1 = none) and the outstanding chunks."""
    for j in ran_k:
        s_stall[j] = 1
    for j in range(k, jh + 1):
        s_stall[j] = 1
    for i in ai_i:
        c_stall[i] = 1


def run_block(backend, clock, policy, *, n_slots: int, period_ns: int,
              levels: np.ndarray | None = None, warmup_slots: int = 0, max_backlog: int = 8,
              stall_ns: int = 100_000, ran_enabled: bool = True, max_chunks: int | None = None,
              chunk_capacity: int = 65536, start_delay_ns: int = 5_000_000) -> BlockLog:
    period_ns = int(period_ns)
    ns = n_slots if ran_enabled else 0
    cap = int(chunk_capacity)
    s_level = np.zeros(ns, np.int8)
    if levels is not None and ns:
        s_level[:] = np.asarray(levels[:ns], dtype=np.int8)
    s_rel = np.arange(ns, dtype=np.int64) * period_ns
    s_sub0 = np.zeros(ns, np.int64)
    s_sub1 = np.zeros(ns, np.int64)
    s_done = np.zeros(ns, np.int64)
    s_span = np.zeros(ns, np.float32)
    s_aio = np.zeros(ns, np.int8)
    s_stall = np.zeros(ns, np.int8)
    s_drop = np.zeros(ns, np.int8)
    s_warm = np.zeros(ns, np.int8)
    s_warm[:min(warmup_slots, ns)] = 1
    s_start = np.full(ns, -1, np.int64)       # np.full writes every element: pre-touched
    s_dlo = np.full(ns, -1, np.int64)
    c_idx = np.zeros(cap, np.int32)
    c_issue = np.zeros(cap, np.int64)
    c_ld = np.zeros(cap, np.int64)
    c_done = np.zeros(cap, np.int64)
    c_wcet = np.zeros(cap, np.int64)          # ns, -1 = not applicable
    c_next = np.zeros(cap, np.int64)
    c_pc = np.zeros(cap, np.int8)
    c_st = np.zeros(cap, np.int8)
    for a in (s_sub0, s_sub1, s_done, s_span, s_aio, s_stall, s_drop):   # slot logs: always
        a.fill(0)
    arrays = (c_idx, c_issue, c_ld, c_done, c_wcet, c_next, c_pc, c_st)
    if sum(a.nbytes for a in arrays) < PRETOUCH_LIMIT_BYTES:
        for a in arrays:
            a.fill(0)
    lv = s_level.tolist() if ns else [0] * n_slots

    now_f = clock.now
    done = backend.done
    started = getattr(backend, "started", None)
    span = backend.gpu_span_us
    l_ran = backend.launch_ran
    l_ai = backend.launch_ai
    decide = policy.decide
    on_slot = policy.on_slot_done
    on_chunk = policy.on_chunk_done
    depth = policy.depth
    hist = [0] * 48
    ran_h: deque = deque()
    ran_k: deque = deque()
    ran_sd: deque = deque()
    ran_ao: deque = deque()
    ai_h: deque = deque()
    ai_i: deque = deque()
    ai_c: deque = deque()
    ai_t: deque = deque()
    ai_p: deque = deque()
    n_issued = n_cdone = n_stalls = max_ran = max_ai = 0
    k = 0
    admit = depth > 0
    log_full = False
    completed = True
    limit = max_chunks if max_chunks is not None else -1
    t0 = now_f() + int(start_delay_ns)
    r_next = t0
    r_last = t0 + (n_slots - 1) * period_ns
    safety = 8 * max(period_ns, 5_000_000)
    ran_free = 0                  # detection time of the last completed slot
    head_seen = False             # start of the head slot of the RAN queue already logged
    nd = 0                        # loop-top time of the last poll that found the head not done
    lo_prev = 0                   # completion lower bound of the previous slot
    late = 0                      # host time after a stall inside a completion query; 0 = none
    last = now_f()

    while True:
        now = now_f()
        gap = now - last
        if gap > stall_ns:
            n_stalls += 1
            if ns:
                for j in ran_k:
                    s_stall[j] = 1
                jl = max(0, (last - t0 + period_ns - 1) // period_ns)
                jh = min(ns - 1, (now - t0) // period_ns)
                for j in range(jl, jh + 1):
                    s_stall[j] = 1
            for i in ai_i:
                c_st[i] = 1
        hist[min(gap.bit_length(), 47)] += 1
        last = now
        # 1. RAN start and completions (one stream is FIFO: only the head can complete). Polled
        # before the release, so that a release never sees a queue that is already stale.
        if ran_h:
            if not head_seen and started is not None and started(ran_h[0]):
                s_start[ran_k[0]] = now_f() - t0
                head_seen = True
            while ran_h:
                if not done(ran_h[0]):
                    nd = now              # loop-top time: this poll happened after it
                    break
                t = now_f()
                h = ran_h.popleft()
                j = ran_k.popleft()
                if t - now > stall_ns:     # host time lost inside the poll: flag what it hid
                    s_stall[j] = 1
                    late = t
                sd = ran_sd.popleft()
                lo = nd if nd > sd else sd
                if lo < lo_prev:
                    lo = lo_prev
                s_dlo[j] = lo - t0
                lo_prev = lo
                nd = 0
                head_seen = False
                r_j = t0 + j * period_ns
                s_done[j] = t - t0
                s_span[j] = span(h)
                # service time: a slot launched behind a running one starts when that one ends
                on_slot(j, t - (sd if sd > ran_free else ran_free), sd - r_j, t - r_j,
                        ran_ao.popleft())
                ran_free = t
            if late:
                n_stalls += 1
                _flag_late(s_stall, c_st, ran_k, ai_i, k,
                           min(ns - 1, (late - t0) // period_ns) if ns else -1)
                last = late               # the next loop top must not count it again
                late = 0
        # 2. release
        if k < n_slots and now >= r_next:
            if ns:
                if len(ran_h) >= max_backlog:
                    s_drop[k] = 1
                else:
                    ao = 1 if ai_h else 0
                    h = l_ran(lv[k])
                    t = now_f()
                    s_sub0[k] = now - t0
                    s_sub1[k] = t - t0
                    s_aio[k] = ao
                    ran_h.append(h)
                    ran_k.append(k)
                    ran_sd.append(t)
                    ran_ao.append(ao)
                    if len(ran_h) > max_ran:
                        max_ran = len(ran_h)
            k += 1
            r_next += period_ns
            last = now_f()
            continue
        # 3. AI completions
        # (`last` is the loop-top time, or the time the host resumed after a stall that step 1
        # already counted, so that one stall is counted once)
        while ai_h and done(ai_h[0]):
            t = now_f()
            ai_h.popleft()
            i = ai_i.popleft()
            c_done[i] = t - t0
            if t - last > stall_ns:
                c_st[i] = 1
                late = t
            n_cdone += 1
            on_chunk(ai_c.popleft(), t - ai_t.popleft(), ai_p.popleft())
        if late:
            n_stalls += 1
            _flag_late(s_stall, c_st, ran_k, ai_i, k,
                       min(ns - 1, (late - t0) // period_ns) if ns else -1)
            last = late
            late = 0
        # 4. AI admission
        if admit and 0 < k < n_slots and len(ai_h) < depth:   # AI starts with the first release
            if n_issued >= cap:
                log_full = True
                admit = False
            else:
                t = now_f()
                c = decide(t, r_next, not ran_h, k)
                if c is not None:
                    h = l_ai(c)
                    t2 = now_f()
                    i = n_issued
                    pc = policy.last_planned_cross
                    w = policy.last_wcet_ns
                    c_idx[i] = c
                    c_issue[i] = t - t0
                    c_ld[i] = t2 - t0
                    c_wcet[i] = w
                    c_next[i] = r_next - t0
                    c_pc[i] = pc
                    ai_h.append(h)
                    ai_i.append(i)
                    ai_c.append(c)
                    ai_t.append(t)
                    ai_p.append(pc)
                    n_issued = i + 1
                    if len(ai_h) > max_ai:
                        max_ai = len(ai_h)
                    if n_issued == limit:
                        admit = False
                    last = now_f()
        # 5. exit
        if not ran_h and (k >= n_slots or (limit >= 0 and n_cdone >= limit)):
            break
        if k >= n_slots and now - r_last > safety:
            completed = False
            break

    backend.drain()
    for i in ai_i:
        c_done[i] = -1
    if ns:
        for j in ran_k:
            s_done[j] = -1
            s_start[j] = -1
            s_dlo[j] = -1
        d = s_drop == 1
        s_done[d] = -1
        s_sub0[d] = -1
        s_sub1[d] = -1
        s_start[d] = -1
        s_dlo[d] = -1
        s_span[s_done < 0] = np.nan
    n = n_issued
    wcet_ns = c_wcet[:n]
    wcet_us = np.where(wcet_ns >= 0, wcet_ns / 1000.0, np.nan).astype(np.float32)
    return BlockLog(
        s_level=s_level, s_release_ns=s_rel, s_submit_start_ns=s_sub0, s_submit_done_ns=s_sub1,
        s_done_ns=s_done, s_gpu_span_us=s_span, s_ai_out=s_aio, s_cpu_stall=s_stall,
        s_dropped=s_drop, s_warmup=s_warm, s_start_ns=s_start, s_done_lo_ns=s_dlo,
        c_rung_idx=c_idx[:n].copy(), c_issue_ns=c_issue[:n].copy(),
        c_launch_done_ns=c_ld[:n].copy(),
        c_done_ns=c_done[:n].copy(), c_wcet_us=wcet_us, c_next_release_ns=c_next[:n].copy(),
        c_planned_cross=c_pc[:n].copy(), c_stall=c_st[:n].copy(), t0_ns=t0, n_stalls=n_stalls,
        loop_hist=np.array(hist, dtype=np.int64), max_ran_outstanding=max_ran,
        max_ai_outstanding=max_ai, completed=completed, chunk_log_full=log_full,
        n_backoff=int(getattr(policy, "n_backoff", 0)))
