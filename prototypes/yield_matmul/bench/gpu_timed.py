"""GPU-timed release: the slot's start and the AI's stop are timed on the GPU, not by
the host.

A Python host thread on a shared node cannot meet a deadline to tens of µs: the OS
pauses it for hundreds of µs to ms now and then, and with a host-timed release (the
host raises the stop flag at the lead and launches the slot at r) every such pause near
a release is a missed slot.  Here the host enqueues each slot well ahead, behind a
one-program gate kernel on the slot stream:

    gate(k):    spin until r_k - lead;  host word raised = k (then a system fence);
                read the slot's stop mode (0 none, 1 whole, 2 partial); set the flag;
                spin until r_k; exit  ->  the slot's kernels, queued behind it, start
    slot(k):    the cuPHY PUSCH receive (queued right after the gate)
    release(k): stamp the end; a partial stop is lowered (CAS 2 -> 0) only if it is
                still slot k's stop; host words old flag value, ended = k; the mode word
                returns to its default

Several cuPHY pipelines take turns (each on its own high-priority stream; three by
default): cuPHY's setup synchronizes the stream it uses, so slot k+P is set up and
queued on pipeline k mod P as soon as slot k has ended, about P - 1 periods ahead.
The host only reacts after a slot (re-issue after a whole stop or an escalation,
rejoin after a partial one, crediting finished AI work); none of that is on the
slot's critical path.

The host never credits an AI unit that may have exited because of a stop: the gate
writes the host word before it raises the flag (with a system-scope fence), and the
host reads the word after it has seen a unit's event complete.  A unit seen complete
while no raised slot is unhandled finished before any raise.

Times are %globaltimer (ns); a slot's response is its end stamp minus r_k.
"""
import collections
import time

import numpy as np
import torch
import triton
import triton.language as tl

NS = time.perf_counter_ns
# host words, one row per pipeline: raised slot, ended slot, old flag at the release,
# the stop mode the gate used
RAISED, ENDED, OLD, MODE = 0, 1, 2, 3


@triton.jit
def _clock():
    z = tl.zeros([32], dtype=tl.int32)
    t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [z], dtype=tl.int64,
                                  is_pure=False, pack=1)
    return tl.min(t, 0)


@triton.jit
def clock_kernel(out_ptr):
    tl.store(out_ptr, _clock())


# The gate and release kernels are plain CUDA C, compiled once (NVRTC through CuPy) and
# launched by each cuPHY pipeline's native thread (cuLaunchKernel, all arguments 64-bit):
# no per-call specialization or recompilation, and no Python on the per-slot path.
GATE_SRC = r"""
typedef unsigned long long u64;
typedef long long i64;
__device__ __forceinline__ i64 gt() {
    i64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
// The mode word is tagged with its slot, (k << 2) | m: a choice the host makes too late
// for slot k (or meant for another slot) is ignored and the slot takes the default, a
// whole stop, which is always safe.
extern "C" __global__ void gate(u64 flag, u64 mode, u64 win, u64 host, u64 stamp,
                                i64 k, i64 t_lead, i64 t_rel, i64 dflt) {
    int* f = (int*)flag;
    volatile i64* h = (volatile i64*)host;
    i64* st = (i64*)stamp;
    i64 t = gt();
    st[5] = t;                                  // the gate is on the GPU from here
    while (t < t_lead) t = gt();
    i64 t1 = t;
    h[0] = k;                                   // raised = k, visible before the flag
    __threadfence_system();
    int raw = *(volatile int*)mode;
    int m = (raw >> 2) == (int)k ? (raw & 3) : (int)dflt;
    h[3] = m;
    *(volatile int*)win = (int)k;
    if (m == 1) atomicExch(f, 1); else if (m == 2) atomicCAS(f, 0, 2);
    while (t < t_rel) t = gt();
    // again at the release: a host clear of the last slot's stop that raced with the
    // raise above cannot leave this slot unprotected
    if (m == 1) atomicExch(f, 1); else if (m == 2) atomicCAS(f, 0, 2);
    st[0] = t1; st[1] = t; st[2] = m;
}
extern "C" __global__ void release(u64 flag, u64 mode, u64 win, u64 host, u64 stamp,
                                   i64 k, i64 mode_default) {
    int* f = (int*)flag;
    volatile i64* h = (volatile i64*)host;
    i64* st = (i64*)stamp;
    i64 t3 = gt();
    int m = (int)st[2];
    int old = *(volatile int*)f;
    int w = *(volatile int*)win;
    if (m == 2 && w == (int)k) old = atomicCAS(f, 2, 0);
    st[3] = t3; st[4] = old;
    h[2] = old;
    __threadfence_system();
    h[1] = k;                                   // ended = k, after the old value
}
"""


def _cuda_functions():
    import cupy as cp
    mod = cp.RawModule(code=GATE_SRC, options=("-std=c++17",))
    g, r = mod.get_function("gate"), mod.get_function("release")
    return (mod, g, r), g.kernel.ptr, r.kernel.ptr      # keep the kernels alive


class GpuClock:
    """%globaltimer read on demand, and its offset from the host clock (for reporting
    only: no decision depends on it)."""

    def __init__(self):
        self.h = torch.zeros(1, dtype=torch.int64, pin_memory=True)
        self.d = torch.zeros(1, dtype=torch.int64, device="cuda")
        best = None
        for _ in range(30):
            ta = NS()
            clock_kernel[(1,)](self.d, num_warps=1)
            self.h.copy_(self.d)
            tb = NS()
            g = int(self.h[0])
            if best is None or tb - ta < best[0]:
                best = (tb - ta, g - (ta + tb) // 2)
        self.offset = best[1]                   # gpu = host + offset

    def measure(self):
        """A fresh offset estimate (ns), without changing self.offset."""
        best = None
        for _ in range(30):
            ta = NS()
            clock_kernel[(1,)](self.d, num_warps=1)
            self.h.copy_(self.d)
            tb = NS()
            g = int(self.h[0])
            if best is None or tb - ta < best[0]:
                best = (tb - ta, g - (ta + tb) // 2)
        return best[1]

    def now(self):
        return NS() + self.offset


class GatedSlots:
    """cuPHY pipelines (slot k on pipeline k mod P) whose slots are released by gate
    kernels."""

    def __init__(self, slots, flag, mode_default):
        self.slots = slots
        self.P = P = len(slots)
        self.flag = flag
        self.default = mode_default
        self.mode = torch.full((P,), mode_default, dtype=torch.int32, device="cuda")
        self.win = torch.full((1,), -1, dtype=torch.int32, device="cuda")
        self.host = torch.full((P, 4), -1, dtype=torch.int64, pin_memory=True)
        self.hn = self.host.numpy()
        self.side = torch.cuda.Stream(priority=-1)
        self._mod, self.gate_fn, self.rel_fn = _cuda_functions()
        # each pipeline's native thread schedules its own slots (no host handoff)
        self.series = hasattr(slots[0].rxp.pusch_pipeline, "start_gated_series")
        self.promoted = [False] * P
        self.stamps = None

    def reset(self, n):
        self.stamps = torch.zeros(n, 6, dtype=torch.int64, device="cuda")
        kk = torch.arange(n, dtype=torch.int32) << 2
        self.tags = torch.stack([kk | 1, kk | 2], 1).pin_memory()   # (k << 2) | mode
        self.t_enq = np.zeros(n, dtype=np.int64)
        self.native = hasattr(self.slots[0].rxp.pusch_pipeline, "gated_times")
        if self.native:                       # drop times left from an earlier run
            for sl in self.slots:
                sl.rxp.pusch_pipeline.gated_times()
        self.hn[:] = -1
        self.mode.fill_(self.default)
        self.win.fill_(-1)
        torch.cuda.synchronize()
        self.promoted = [False] * self.P

    def set_mode(self, k, v, wait=False):
        """Whole (1) or partial (2) stop for slot k, in its pipeline's mode word through
        a side-stream copy, tagged with k: if it lands after slot k's gate has read the
        word, slot k is a whole stop and the choice is ignored."""
        p = k % self.P
        with torch.cuda.stream(self.side):
            self.mode[p:p + 1].copy_(self.tags[k, v - 1:v], non_blocking=True)
        if wait:
            self.side.synchronize()
        self.promoted[p] = v == 2

    def start(self, n, g0, T, lead):
        """Each pipeline's native thread runs its slots k = p, p + P, ... < n on its own:
        setup, then the gate (raised at g0 + k T - lead, released at g0 + k T), the run
        and the release. The host only chooses whole or partial stops."""
        # each slot's decode is checked on its native thread once it has ended (the
        # host may fall behind and the next slot reuses the output buffers)
        self.chk = np.zeros(n, dtype=np.int8)
        self._keep = []
        for p, s in enumerate(self.slots):
            ptrs = [self.flag.data_ptr(), self.mode[p:p + 1].data_ptr(),
                    self.win.data_ptr(), self.host[p].data_ptr(), self.stamps.data_ptr()]
            o = s.p2.dataOut
            crc, pay = np.asarray(o.tbCrcs), np.asarray(o.tbPayloads)
            exp = np.ascontiguousarray(s.tb, dtype=np.uint8)
            self._keep += [crc, pay, exp]
            check = [crc.ctypes.data, crc.dtype.itemsize, pay.ctypes.data, exp.ctypes.data,
                     s.tb_bytes, self.chk.ctypes.data]
            s.rxp.pusch_pipeline.start_gated_series(
                s.hbuf_int, s.hlen, self.gate_fn, self.rel_fn, ptrs,
                p, self.P, n, g0, T, lead, self.default, check)
            s.pending = True

    def wait(self):
        if self.series:
            err = sum(s.rxp.pusch_pipeline.wait_gated_series() for s in self.slots)
            for p, s in enumerate(self.slots):
                c = self.chk[p::self.P]
                s.checked += int((c & 4).astype(bool).sum())
                s.crc_fail += int((c & 1).astype(bool).sum())
                s.byte_fail += int((c & 2).astype(bool).sum())
            # a slot never checked counts as failed
            missing = int((self.chk & 4 == 0).sum())
            self.slots[0].crc_fail += missing
            return err
        for s in self.slots:
            s.rxp.pusch_pipeline.wait_setup()
        return sum(s.rxp.pusch_pipeline.gated_errors() for s in self.slots)

    def enqueue(self, k, t_lead, t_rel, clock):
        """Hand slot k to its pipeline's native thread: setup, gate, run, release (with
        self-scheduled pipelines, only the time the host made slot k's choice)."""
        p = k % self.P
        s = self.slots[p]
        self.t_enq[k] = NS()
        if self.series:
            return
        common = [self.flag.data_ptr(), self.mode[p:p + 1].data_ptr(), self.win.data_ptr(),
                  self.host[p].data_ptr(), self.stamps[k].data_ptr(), k]
        s.rxp.pusch_pipeline.queue_gated_slot(
            s.hbuf_int, s.hlen, self.gate_fn, common + [t_lead, t_rel, self.default],
            self.rel_fn, common + [self.default])
        s.pending = True

    # >=: a self-scheduled pipeline keeps running slots even if the host falls behind
    def raised(self, k):
        return int(self.hn[k % self.P, RAISED]) >= k

    def ended(self, k):
        return int(self.hn[k % self.P, ENDED]) >= k

    def old(self, k):
        return int(self.hn[k % self.P, OLD])


def q(v, ps=(50, 99, 99.9)):
    v = np.asarray(v, dtype=float)
    out = {f"p{p:g}": float(np.percentile(v, p)) for p in ps}
    out.update(min=float(v.min()), max=float(v.max()), mean=float(v.mean()), n=int(v.size))
    return out


def run_gated(cond, gs, clock, n, T_us, lead_us, pf=None, p50=None, pass_work=None,
              depth=8, mem_bound=frozenset()):
    """n slots, period T, with the AI (an op stream `pf`) under `cond`: 'alone' (no AI),
    'none' (the AI is never stopped: no control), 'whole' (every slot stops all the AI)
    or 'partial' (the mask's SMs only; a slot that may overlap a memory-bound op gets a
    whole stop).  Returns the record."""
    T, lead = int(T_us * 1000), int(lead_us * 1000)
    ps = pf.ps if pf is not None else None
    gs.reset(n)
    queue = collections.deque()
    work, escal, whole_slots, rejoins, held_mb = 0.0, 0, 0, 0, 0
    carry, forced = False, 0
    post, enq_host = [], []
    nxt = getattr(pf, "held", None) if pf is not None else None
    off0 = clock.measure()
    g0 = clock.now() + 3_000_000
    r = [g0 + i * T for i in range(n)]

    P = gs.P

    def window_open(k_lo):
        # a raised slot not yet handled: AI units may exit because of its stop
        return any(gs.raised(k) for k in range(k_lo, min(k_lo + P, n)))

    def credit(k_lo):
        nonlocal work
        if window_open(k_lo):
            return
        c = 0
        while c < len(queue) and queue[c][1].query():
            c += 1
        if c and not window_open(k_lo):      # read after the events: race-free
            for _ in range(c):
                work += p50.get(queue.popleft()[0].key, 0.0)

    def mb_running():
        return any(u.key in mem_bound and not e.query() for u, e in queue)

    def guard_mb(k_lo):
        """A memory-bound op restarted by a re-issue or a rejoin must not overlap a
        partial stop either: demote the pending partial slots whose gate has not fired,
        and turn a fired one into a whole stop (the host raises the flag to 1; the
        release only lowers a 2, so the slot is then handled as escalated)."""
        nonlocal carry, forced
        if cond != "partial" or not mb_running():
            return
        for k in range(k_lo, min(k_lo + P, n)):
            if not gs.promoted[k % P]:
                continue
            if not gs.raised(k):
                gs.set_mode(k, 1, wait=True)
                if not gs.raised(k):
                    continue
                gs.promoted[k % P] = True           # fired meanwhile, maybe as partial
            if gs.ended(k) or int(gs.hn[k % P, MODE]) != 2:
                continue
            with torch.cuda.stream(gs.side):
                gs.flag.fill_(1)
            gs.side.synchronize()
            carry = True                            # re-issue at the next slot handled
            forced += 1

    def enqueue(k):
        if cond == "partial":
            if not mb_running() and not (nxt is not None and nxt.key in mem_bound):
                gs.set_mode(k, 2)
        t = NS()
        gs.enqueue(k, r[k] - lead, r[k], clock)
        enq_host.append((NS() - t) / 1e3)

    for k in range(min(P, n)):
        enqueue(k)                               # the first choices, before any gate
    if gs.series:
        gs.start(n, g0, T, lead)
    h = 0                                        # next slot to handle
    # diagnostics: the AI units in flight at some point between handling slot h-1 and
    # slot h (so over slot h's run), and the longest gap between two passes of this loop
    alongside, pushed = [], []
    gap_max, gaps, t_prev = 0, [], NS()
    while h < n:
        t_now = NS()
        gap_max = max(gap_max, t_now - t_prev)
        t_prev = t_now
        s = gs.slots[h % P]
        if gs.ended(h):
            tp = NS()
            if pf is not None:
                ks = list(dict.fromkeys(pushed + [u.key for u, _ in queue]))
                alongside.append(ks)
                pushed = [u.key for u, _ in queue]
            gaps.append(gap_max / 1e3)
            gap_max = 0
            if gs.series:
                s.pending = False               # checked on its native thread
            else:
                s.finish()
            if cond not in ("alone", "none"):
                p = h % P
                mode, old = int(gs.hn[p, MODE]), int(gs.hn[p, OLD])
                again_needed = mode == 1 or old == 1
                if mode == 1 and cond == "partial":
                    whole_slots += 1
                if mode == 2 and old == 1:
                    escal += 1                  # the activation escalated it
                if h + 1 < n and gs.raised(h + 1):
                    # the next slot's stop is already up: leave the AI as it is (a
                    # whole or escalated stop keeps the flag at 1 until we clear it)
                    carry = carry or again_needed
                elif carry or again_needed:
                    carry = False
                    ps.flag.raised = True
                    done, again = ps.check_and_reissue(queue)
                    for u in done:
                        work += p50.get(u.key, 0.0)
                    queue = again
                    pushed.extend(u.key + "@reissue" for u, _ in queue
                                  if u.key in mem_bound)
                    guard_mb(h + 1)
                else:
                    ps.flag.raised = False
                    ev = torch.cuda.Event()
                    ev.record()                 # the slot has ended: nothing to wait for
                    rejoins += ps._rejoin(queue, ev)
                    pushed.extend(u.key + "@rejoin" for u, _ in queue
                                  if u.key in mem_bound)
                    guard_mb(h + 1)
                gs.promoted[p] = False
            post.append((NS() - tp) / 1e3)
            h += 1
            if h + P - 1 < n:
                enqueue(h + P - 1)
            continue
        if cond == "alone":
            continue
        credit(h)
        if len(queue) >= depth:
            continue
        stopped_all = cond == "whole" and window_open(h)
        if stopped_all:
            continue                            # everything would exit at once
        u = nxt or pf.next()
        nxt = None
        if u.key in mem_bound and cond == "partial":
            # never let a memory-bound op overlap a partial stop: demote pending slots
            # whose gate has not fired; hold the op while a fired one is partial
            hold = False
            for k in range(h, min(h + P, n)):
                if gs.promoted[k % P]:
                    if gs.raised(k):
                        hold = True
                    else:
                        gs.set_mode(k, 1, wait=True)
                        if gs.raised(k):         # fired meanwhile, maybe as partial
                            gs.promoted[k % P] = True
                            hold = True
            if hold:
                nxt = u
                held_mb += 1
                continue
        ps.push(queue, u)
        pushed.append(u.key + ("@push" if u.key in mem_bound else ""))
    if pf is not None:
        pf.held = nxt
    native_errors = gs.wait()
    torch.cuda.synchronize()
    t_end = clock.now()
    off1 = clock.measure()
    for u, _ in queue:
        work += p50.get(u.key, 0.0) if p50 else 0.0
    st = gs.stamps.cpu().numpy()
    rr = np.asarray(r)
    resp = (st[:, 3] - rr) / 1e3
    gate_late = (st[:, 0] - (rr - lead)) / 1e3
    start_late = (st[:, 1] - rr) / 1e3
    slot_gpu = (st[:, 3] - st[:, 1]) / 1e3
    # how long each gate was already on the GPU before its lead (GPU clock only)
    gate_wait = ((rr - lead) - st[:, 5]) / 1e3
    dur = (t_end - g0) / 1e9
    miss = resp > T_us
    out = dict(cond=cond, period_us=T_us, n=n, lead_us=lead_us, release="gpu_timed",
               self_scheduled=gs.series, native_errors=int(native_errors),
               response_us=q(resp), miss_at_T=int(miss.sum()),
               gate_late_us=q(gate_late), start_late_us=q(start_late),
               slot_gpu_us=q(slot_gpu), gate_wait_us=q(gate_wait),
               clock_offset_change_us=(off1 - off0) / 1e3,
               enqueue_host_us=q(enq_host), post_slot_host_us=q(post),
               misses=[dict(slot=int(i), resp=float(resp[i]), gate_late=float(gate_late[i]),
                            start_late=float(start_late[i]), slot_gpu=float(slot_gpu[i]),
                            gate_wait=float(gate_wait[i]), mode=int(st[i, 2]),
                            old_flag=int(st[i, 4]))
                       for i in np.nonzero(miss)[0][:40]])
    # where a late gate's time went: host queue -> native thread wakes -> setup phase 1
    # -> phase 2 -> gate launched -> gate on the GPU (host clock + offset = GPU clock)
    if gs.native:
        tm = np.full((n, 4), -1, dtype=np.int64)
        for sl in gs.slots:
            v = np.asarray(sl.rxp.pusch_pipeline.gated_times(), dtype=np.int64).reshape(-1, 5)
            v = v[(v[:, 0] >= 0) & (v[:, 0] < n)]
            tm[v[:, 0]] = v[:, 1:]
        ok = (tm[:, 3] > 0) & (gs.t_enq > 0)
        tgt = rr - lead
        ph = dict(enq_ahead=(tgt - (gs.t_enq + off0)) / 1e3,
                  wake=(tm[:, 0] - gs.t_enq) / 1e3,
                  setup1=(tm[:, 1] - tm[:, 0]) / 1e3, setup2=(tm[:, 2] - tm[:, 1]) / 1e3,
                  launch_ahead=(tgt - (tm[:, 3] + off0)) / 1e3,
                  gpu_arrive=(st[:, 5] - (tm[:, 3] + off0)) / 1e3)
        out["phases_us"] = {k: q(v[ok]) for k, v in ph.items()} if ok.any() else {}
        for m in out["misses"]:
            i = m["slot"]
            m.update({k: float(v[i]) for k, v in ph.items()} if ok[i] else {})
    # host stalls: the longest loop gap before each slot was handled
    gaps = np.asarray(gaps)
    out.update(loop_gap_us=q(gaps, (50, 99, 99.9)),
               loop_gap_top=[dict(slot=int(i), gap_us=float(gaps[i]))
                             for i in np.argsort(-gaps)[:10]])
    # slow slots: more than twice the median GPU time, with what the AI was running
    slow = np.nonzero(slot_gpu > 2 * np.median(slot_gpu))[0]
    out["slow_slots"] = int(len(slow))
    if pf is not None and len(alongside) == n:
        mb = mem_bound or set()
        out["slow_slot_detail"] = [
            dict(slot=int(i), slot_gpu=float(slot_gpu[i]), resp=float(resp[i]),
                 mode=int(st[i, 2]), old_flag=int(st[i, 4]),
                 mem_bound=sorted(k for k in alongside[i] if k.split("@")[0] in mb),
                 ai_units=alongside[i]) for i in slow[:40]]
        def share(idx):
            return (float(np.mean([any(k.split("@")[0] in mb for k in alongside[i])
                                   for i in idx]))
                    if len(idx) else None)
        out["mem_bound_alongside_share"] = dict(slow=share(slow), all=share(range(n)))
    if pf is not None:
        pe = work / pass_work
        out.update(seconds=dur, pass_equiv=pe, passes_per_s=pe / dur,
                   escalated_slots=escal, whole_stop_slots=(whole_slots if cond == "partial"
                                     else 0 if cond == "none" else n),
                   rejoins=rejoins, mem_bound_holds=held_mb,
                   mem_bound_forced_whole=forced,
                   modes=dict(zip(*np.unique(st[:, 2], return_counts=True))))
        out["modes"] = {int(a): int(b) for a, b in out["modes"].items()}
    else:
        out.update(passes_per_s=0.0)
    return out
