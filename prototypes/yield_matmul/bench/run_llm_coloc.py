"""LLM step 2: a periodic slot co-located with real LLM prefill (Qwen2.5).

The AI tenant runs prefill passes of Qwen2.5 back to back (B prompts of S tokens).
A host loop releases a slot (the CUDA graph from stage 1b) every T on a high-priority
stream and feeds the model's ops to a low-priority stream under one of four policies:

  alone       no AI
  free        cuBLAS/SDPA ops queued with no regard for the slot (16 ops ahead)
  chunk_gate  SlotGuard-style: long ops are split into row chunks (linear: 512 rows;
              attention: one batch x KV-head group per chunk); a unit is queued only if
              its offline bound (p99.9 x 1.25 of its alone GPU time) ends before the
              next release minus a guard
  yield_*     hybrid gate on the yieldable kernels: ops are queued ahead while their
              bounds end before the stop point (release - lead); the one long op that
              would cross it is queued last and stopped at the stop point, then resumed
              after the slot.  Short ops are never stopped: they are only queued if
              they fit.  A check after each stop verifies that every earlier launch ran
              to completion; if one did not (a bound was too small), the pass is redone
              and counted.
  pre_*       the fully stoppable stream (llm/preempt.py, step 2b): short ops are guarded
              Triton kernels too, so no bounds are needed.  The host keeps 8 units
              queued; at the stop point it raises the flag (everything queued drains in
              microseconds), and after the slot it re-issues every incomplete unit.

Reported per condition: slot response quantiles and misses at T; AI throughput in
tokens/s, relative to the same backend alone and to cuBLAS alone; yield latency.
Writes results/<tag>/llm_coloc.json.  Run on a GPU node only.
"""
import argparse
import collections
import gc
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from llm.preempt import PreemptStream  # noqa: E402
from llm.qwen import Attention, Linear, Qwen2, load_kernels  # noqa: E402
from run_stage1 import env_info, q  # noqa: E402
from run_stage1b import Slot, spin_until, wait_event  # noqa: E402
from yieldpass import SharedState  # noqa: E402

NS = time.perf_counter_ns
ROWS = 512                    # chunk gate: rows per linear chunk
ISSUE_GUARD_NS = 80_000       # stoppable stream: no new issue this close to a stop


class Unit:
    """One piece of work the host can enqueue."""
    __slots__ = ("key", "long", "fn", "flop", "launch", "last_of_pass")

    def __init__(self, key, long, fn, flop=0.0, launch=None):
        self.key, self.long, self.fn, self.flop, self.launch = key, long, fn, flop, launch
        self.last_of_pass = False


def op_key(name):
    if name.startswith("lm_head"):
        return "lm_head_part"
    return name.split(".", 1)[-1] if name.startswith("L") else name


def expand(op, st, mode, kernels=None, shared=None, poll=None):
    """Units for one op.  mode: torch (whole ops), chunk (long ops split), yield."""
    key = op_key(op.name)
    if not op.long:
        if op.rows is None or mode == "torch" or op.rows <= ROWS:
            return [Unit(key, False, lambda: op.run(st))]
        first = [True]

        def piece(a, e):
            if first[0]:                       # outputs are allocated once, by the first piece
                st.update(op.alloc(st))
                first[0] = False
            op.fn(st, a, e)
        return [Unit(f"{key}/{ROWS}", False, lambda a=a: piece(a, min(a + ROWS, op.rows)))
                for a in range(0, op.rows, ROWS)]
    if mode == "torch":
        return [Unit(key, True, lambda: op.ref(st), op.flop(st))]
    if mode == "yield":
        lz = op.bind(st, kernels, shared, poll)
        return [Unit(key, True, lz.start, op.flop(st), lz)]
    if isinstance(op, Linear):
        x, w, b = st[op.x], op.w, op.b
        M = x.shape[0]
        y = torch.empty(M, w.shape[0], dtype=x.dtype, device=x.device)
        st[op.out] = y
        units = []
        for a in range(0, M, ROWS):
            e = min(a + ROWS, M)

            def fn(a=a, e=e):
                if b is None:
                    torch.mm(x[a:e], w.t(), out=y[a:e])
                else:
                    torch.addmm(b, x[a:e], w.t(), out=y[a:e])
            units.append(Unit(f"{key}/{ROWS}", True, fn, 2.0 * (e - a) * w.shape[0] * w.shape[1]))
        return units
    assert isinstance(op, Attention)
    qq, k, v = st["q"], st["k"], st["v"]
    B, S, H, D = qq.shape
    Hkv = k.shape[2]
    g = H // Hkv
    o = torch.empty(B, S, H, D, dtype=qq.dtype, device=qq.device)
    st[op.out] = o.view(B * S, H * D)
    units = []
    for bi in range(B):
        for kh in range(Hkv):
            def fn(bi=bi, kh=kh):
                qs = qq[bi:bi + 1, :, kh * g:(kh + 1) * g].transpose(1, 2)
                ks = k[bi:bi + 1, :, kh:kh + 1].transpose(1, 2).expand(-1, g, -1, -1)
                vs = v[bi:bi + 1, :, kh:kh + 1].transpose(1, 2).expand(-1, g, -1, -1)
                r = torch.nn.functional.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
                o[bi:bi + 1, :, kh * g:(kh + 1) * g] = r.transpose(1, 2)
            units.append(Unit(f"{key}/bg", True, fn, 2.0 * S * S * D * g))
    return units


class Feeder:
    """Endless stream of units from back-to-back prefill passes."""

    def __init__(self, model, ids, mode, kernels=None, shared=None, poll=None):
        self.model, self.ids, self.mode = model, ids, mode
        self.kernels, self.shared, self.poll = kernels, shared, poll
        self.passes = 0
        self.redone = 0
        self.work_us = 0.0            # alone GPU time (p50) of the units enqueued
        self.pass_work = 0.0          # of those, in the current pass
        self.p50 = {}
        self._new_pass()

    def _new_pass(self):
        self.pass_work = 0.0
        self.st = {}
        self.ops = self.model.prefill_ops(self.ids)
        self.pending = []

    def restart_pass(self):
        self.redone += 1
        self.work_us -= self.pass_work           # that work is lost
        self._new_pass()

    def next(self):
        if not self.pending:
            op = next(self.ops, None)
            if op is None:
                self.passes += 1
                self._new_pass()
                op = next(self.ops)
            self.pending = expand(op, self.st, self.mode, self.kernels, self.shared, self.poll)
        return self.pending[0]

    def pop(self):
        u = self.pending.pop(0)
        w = self.p50.get(u.key, 0.0)
        self.work_us += w
        self.pass_work += w
        return u


def calibrate(feeder, ai, n_passes):
    """Per-key GPU time of every unit with the GPU backlogged: (p50, w_hat) and the
    alone throughput in passes per second."""
    samples = {}
    for rep in range(n_passes + 1):
        p0 = feeder.passes
        evs = []
        torch.cuda.synchronize()
        with torch.cuda.stream(ai):
            torch.cuda._sleep(int(1e9))         # hold the GPU while a pass is queued
            while feeder.passes == p0:
                u = feeder.next()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                u.fn()
                e1.record()
                feeder.pop()
                evs.append((u.key, e0, e1))
        torch.cuda.synchronize()
        if rep == 0:
            continue                                  # warm-up (compilation)
        for key, e0, e1 in evs:
            samples.setdefault(key, []).append(e0.elapsed_time(e1) * 1e3)
    bounds = {k: dict(p50=float(np.median(v)), w_hat=float(np.percentile(v, 99.9)) * 1.25,
                      n=len(v)) for k, v in samples.items()}
    feeder.p50 = {k: v["p50"] for k, v in bounds.items()}
    pass_work = sum(feeder.p50[key] for key, _, _ in evs)
    # host time to enqueue each unit, measured with the GPU idle (with a backlog the
    # host would block on a full launch queue); it is added to the bound, since a
    # launch reaches the GPU only after it has been enqueued
    host = {}
    p0 = feeder.passes
    with torch.cuda.stream(ai):
        while feeder.passes == p0:
            u = feeder.next()
            ai.synchronize()
            th = NS()
            u.fn()
            host.setdefault(u.key, []).append((NS() - th) / 1e3)
            feeder.pop()
    for k, v in host.items():
        if k in bounds:
            bounds[k]["host_p99"] = float(np.percentile(v, 99))
    # alone throughput: passes back to back, host-driven as in the co-location loop
    torch.cuda.synchronize()
    t0, p0 = NS(), feeder.passes
    with torch.cuda.stream(ai):
        while feeder.passes < p0 + n_passes:
            feeder.next().fn()
            feeder.pop()
    torch.cuda.synchronize()
    pps = n_passes / ((NS() - t0) / 1e9)
    return bounds, pps, pass_work


def run(cond, slot, n_slots, T_us, feeder, ai, bounds=None, lead_us=0.0, guard_us=20.0,
        shared=None, pass_work=1.0):
    T = int(T_us * 1000)
    resp, yl, late, ver_fail = [], [], 0, 0
    inflight = []                     # (event) of queued units, free mode
    last_ev = torch.cuda.Event()
    pred_end = 0
    crossing = None                   # the long unit allowed to cross the stop point
    ev_cross = torch.cuda.Event()     # recorded right after it
    cross_rem = 1.0                   # fraction of its tiles still to do
    launched_since_check = []         # yield units launched since the last stop
    w_start = feeder.work_us
    p_start = feeder.passes
    t0 = NS() + 5_000_000
    k = launched = skipped = 0
    stops = 0

    def enqueue(u):
        with torch.cuda.stream(ai):
            u.fn()
            last_ev.record()
        feeder.pop()

    while launched < n_slots:
        r = t0 + k * T
        stop_at = r - int(lead_us * 1000)
        # ---- feed the AI stream until the release (or the stop point)
        while True:
            now = NS()
            if now >= (stop_at if cond.startswith("yield") else r):
                break
            if cond == "alone":
                continue
            if cond == "free":
                while inflight and inflight[0].query():
                    inflight.pop(0)
                if len(inflight) < 16:
                    enqueue(feeder.next())
                    e = torch.cuda.Event()
                    e.record(ai)
                    inflight.append(e)
                continue
            if crossing is not None:
                if not ev_cross.query():
                    continue                     # nothing may be queued behind it
                crossing = None                  # it finished before the stop point
                pred_end = now
            u = feeder.next()
            bd = bounds[u.key]
            start = max(now + int(bd.get("host_p99", 0.0) * 1000), pred_end)
            end = start + int(bd["w_hat"] * 1000)
            limit = r - int(guard_us * 1000) if cond == "chunk_gate" else stop_at
            if end <= limit:
                enqueue(u)
                pred_end = end
                if u.launch is not None:
                    launched_since_check.append(u)
            elif cond.startswith("yield") and u.long and start < stop_at:
                enqueue(u)
                pred_end = end
                crossing = u
                ev_cross.record(ai)
                launched_since_check.append(u)
        # ---- stop point (yield): stop the crossing op, verify earlier launches
        if cond.startswith("yield"):
            t_req = NS()
            if not last_ev.query():
                shared.flag.set(1)
                shared.dirty = True
                stops += 1
            wait_event(last_ev)
            shared.flag.sync()
            t_y = NS()
            yl.append((t_y - t_req) / 1e3)
            if launched_since_check:
                ctrl = shared.ctrl.cpu()
                for u in launched_since_check:
                    if u is crossing:
                        continue
                    if int(ctrl[u.launch.row, 1]) < u.launch.n_tiles:
                        ver_fail += 1            # a bound was too small: redo the pass
                        feeder.restart_pass()
                        crossing = None
                        break
                if crossing is not None:
                    d = int(ctrl[crossing.launch.row, 1])
                    if d >= crossing.launch.n_tiles:
                        crossing = None          # it finished before the stop
                    else:
                        cross_rem = 1.0 - d / crossing.launch.n_tiles
                launched_since_check = [crossing] if crossing is not None else []
            if t_y > r:
                late += 1
        # ---- the slot
        spin_until(r)
        slot.launch()
        wait_event(slot.ev)
        t_done = NS()
        resp.append((t_done - r) / 1e3)
        launched += 1
        k_next = max(k + 1, -(-(t_done - t0) // T))
        skipped += k_next - k - 1
        k = k_next
        pred_end = 0
        if cond.startswith("yield") and crossing is not None:
            crossing.launch.resume()             # continues where it stopped
            with torch.cuda.stream(ai):
                last_ev.record()
            ev_cross.record(ai)
            # bound the remainder by the op's bound times the share of tiles left (plus a
            # tile's worth); if that ends before the next stop point, later ops may be
            # queued behind it again
            bd = bounds[crossing.key]
            pred_end = NS() + int((bd["w_hat"] * min(1.0, cross_rem + 0.05)
                                   + bd.get("host_p99", 0.0)) * 1000)
            if pred_end <= t0 + k * T - int(lead_us * 1000):
                crossing = None
    t_end = NS()
    torch.cuda.synchronize()
    dur = (t_end - t0) / 1e9
    passes = feeder.passes - p_start
    pass_equiv = (feeder.work_us - w_start) / pass_work
    resp = np.asarray(resp)
    out = dict(cond=cond, period_us=T_us, n=n_slots, lead_us=lead_us,
               response_us=q(resp, (50, 99, 99.9)), miss_at_T=int((resp > T_us).sum()),
               skipped_releases=int(skipped), passes_started=passes, seconds=dur,
               pass_equiv=pass_equiv, passes_per_s=pass_equiv / dur)
    if cond.startswith("yield"):
        out.update(yield_us=q(yl, (50, 99, 99.9)), slot_started_late=late, stops=stops,
                   passes_redone=ver_fail)
    return out


class PreFeeder:
    """Endless units of back-to-back prefill passes through a PreemptStream."""

    def __init__(self, ps, ids):
        self.ps, self.ids, self.passes = ps, ids, 0
        self._new()

    def _new(self):
        self.st = {}
        self.gen = self.ps.pass_units(self.ids, self.st)

    def next(self):
        u = next(self.gen, None)
        if u is None:
            self.passes += 1
            self._new()
            u = next(self.gen)
        return u


def calibrate_pre(pf, ai, n_passes, depth=8):
    """p50 GPU time per unit key (GPU backlogged), work of one pass, and the alone
    throughput with the queue kept `depth` units deep."""
    samples = {}
    for rep in range(n_passes + 1):
        p0, evs = pf.passes, []
        torch.cuda.synchronize()
        with torch.cuda.stream(ai):
            torch.cuda._sleep(int(1e9))
            while pf.passes == p0:
                u = pf.next()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                pf.ps.issue(u)
                e1.record()
                evs.append((u.key, e0, e1))
        torch.cuda.synchronize()
        if rep:
            for key, e0, e1 in evs:
                samples.setdefault(key, []).append(e0.elapsed_time(e1) * 1e3)
    p50 = {k: float(np.median(v)) for k, v in samples.items()}
    pass_work = sum(p50[k] for k, _, _ in evs)
    queue = collections.deque()
    torch.cuda.synchronize()
    t0, p0 = NS(), pf.passes
    with torch.cuda.stream(ai):
        while pf.passes < p0 + n_passes:
            while len(queue) >= depth:
                pf.ps.prune(queue)
            pf.ps.push(queue, pf.next())
    torch.cuda.synchronize()
    return p50, pass_work, n_passes / ((NS() - t0) / 1e9)


def run_pre(slot, n_slots, T_us, pf, ai, lead_us, p50, pass_work, depth=8):
    ps = pf.ps
    T = int(T_us * 1000)
    resp, yl, late, stops, reissued, work = [], [], 0, 0, 0, 0.0
    host_late, worst = [], []
    queue = collections.deque()
    t0 = NS() + 5_000_000
    k = launched = skipped = 0
    with torch.cuda.stream(ai):
        while launched < n_slots:
            r = t0 + k * T
            stop_at = r - int(lead_us * 1000)
            # no new issue within ISSUE_GUARD of the stop point: an issue takes up to
            # ~70 us of host time and would delay the stop, and the unit would be
            # stopped at once anyway
            last_issue = stop_at - ISSUE_GUARD_NS
            while NS() < stop_at:
                for u in ps.prune(queue):
                    work += p50.get(u.key, 0.0)
                if len(queue) < depth and NS() < last_issue:
                    ps.push(queue, pf.next())
            t_req = NS()
            host_late.append((t_req - stop_at) / 1e3)
            stopped = ps.raise_stop(queue)
            t_idle = None
            while True:
                now = NS()
                if t_idle is None and ps.drained(queue):
                    t_idle = now
                if now >= r:
                    break
            if t_idle is None:
                late += 1
            slot.launch()
            while not slot.ev.query():               # keep timing the drain past the release
                if t_idle is None and ps.drained(queue):
                    t_idle = NS()
            t_done = NS()
            if t_idle is None:
                while not ps.drained(queue):
                    pass
                t_idle = NS()
            slot.after(r, t_done)
            if stopped:
                stops += 1
                yl.append((t_idle - t_req) / 1e3)
            resp.append((t_done - r) / 1e3)
            if resp[-1] > 1.5 * slot.alone_us and len(worst) < 200:
                worst.append(dict(resp_us=resp[-1], drain_us=(t_idle - t_req) / 1e3,
                                  host_late_us=host_late[-1],
                                  queued=[u.key for u, _ in queue]))
            launched += 1
            k_next = max(k + 1, -(-(NS() - t0) // T))
            skipped += k_next - k - 1
            k = k_next
            if stopped:
                done, queue = ps.check_and_reissue(queue)
                reissued += len(queue)
                for u in done:
                    work += p50.get(u.key, 0.0)
    t_end = NS()
    torch.cuda.synchronize()
    dur = (t_end - t0) / 1e9
    resp = np.asarray(resp)
    pe = work / pass_work
    return dict(cond=None, period_us=T_us, n=n_slots, lead_us=lead_us,
                response_us=q(resp, (50, 99, 99.9)), miss_at_T=int((resp > T_us).sum()),
                skipped_releases=int(skipped), seconds=dur, pass_equiv=pe,
                passes_per_s=pe / dur, stops=stops, reissued_units=reissued,
                drain_us=q(yl, (50, 99, 99.9)) if yl else None, ai_not_drained_at_release=late,
                host_late_us=q(host_late, (50, 99, 99.9)), worst_slots=worst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "..", "models", "Qwen2.5-1.5B"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    info = env_info()
    model = Qwen2(args.model)
    kernels = load_kernels()
    hi = torch.cuda.Stream(priority=-1)
    ai = torch.cuda.Stream(priority=0)
    shared = SharedState(torch.device("cuda"), ai)
    res = dict(env=info, model=os.path.basename(os.path.normpath(args.model)), rows=ROWS,
               workloads=[])
    n = 1000 if args.quick else 5000
    # leads from the quick run's stop latencies (p99: L1 111 us, k16 80 us, k4 40 us)
    yields = [("yield_k4", 4, 60.0)]
    # the lead covers the running kernel's stop plus the queued kernels' exits
    pres = [("pre_L1", None, 200.0), ("pre_k4", 4, 100.0), ("pre_k16", 16, 140.0)]
    for B, S in ([(1, 2048)] if args.quick else [(1, 2048), (4, 2048)]):
        ids = torch.randint(0, 150000, (B, S), device="cuda")
        wl = dict(B=B, S=S, tokens_per_pass=B * S, runs=[], bounds={}, alone_passes_per_s={},
                  pass_work_us={})
        with torch.no_grad():
            feeders = {"torch": Feeder(model, ids, "torch"), "chunk": Feeder(model, ids, "chunk")}
            for name, poll, _ in yields:
                feeders[name] = Feeder(model, ids, "yield", kernels, shared, poll)
            pfs = {nm: PreFeeder(PreemptStream(model, kernels, ai, poll_every=p), ids)
                   for nm, p, _ in pres}
            pre_cal = {}
            for nm, pf in pfs.items():
                p50, pw, pps = calibrate_pre(pf, ai, 2 if args.quick else 5)
                pre_cal[nm] = (p50, pw)
                wl["alone_passes_per_s"][nm] = pps
                wl["pass_work_us"][nm] = pw
                print(f"B={B} S={S} {nm}: alone {pps * B * S:,.0f} tok/s", flush=True)
            for name, f in feeders.items():
                b, pps, pw = calibrate(f, ai, 2 if args.quick else 5)
                wl["bounds"][name], wl["alone_passes_per_s"][name] = b, pps
                wl["pass_work_us"][name] = pw
                print(f"B={B} S={S} {name}: alone {pps * B * S:,.0f} tok/s; longest unit "
                      f"w_hat {max(v['w_hat'] for v in b.values()):.0f} us", flush=True)
            for T_us, slot_us in ((1000.0, 200.0), (500.0, 100.0)):
                slot = Slot(slot_us, hi)
                plan = [("alone", "torch", 0.0), ("free", "torch", 0.0),
                        ("chunk_gate", "chunk", 0.0)] + [(nm, nm, ld) for nm, _, ld in yields]
                plan += [(nm, nm, ld) for nm, _, ld in pres]
                for cond, fname, lead in plan:
                    gc.collect()
                    gc.disable()                 # no collector pauses inside the timed loop
                    if cond.startswith("pre_"):
                        r = run_pre(slot, n, T_us, pfs[cond], ai, lead, *pre_cal[cond])
                        r["cond"] = cond
                    else:
                        f = feeders[fname]
                        r = run(cond, slot, n, T_us, f, ai, bounds=wl["bounds"][fname],
                                lead_us=lead, shared=shared,
                                pass_work=wl["pass_work_us"][fname])
                    gc.enable()
                    r["backend"] = fname
                    r["slot_alone_graph_us"] = slot.alone_us
                    r["tokens_per_s"] = r["passes_per_s"] * B * S
                    r["frac_of_same_backend_alone"] = (
                        r["passes_per_s"] / wl["alone_passes_per_s"][fname])
                    r["frac_of_cublas_alone"] = (
                        r["passes_per_s"] / wl["alone_passes_per_s"]["torch"])
                    wl["runs"].append(r)
                    print("run", json.dumps({kk: r[kk] for kk in (
                        "cond", "period_us", "miss_at_T", "tokens_per_s",
                        "frac_of_cublas_alone")}),
                          json.dumps(r["response_us"]), flush=True)
                    torch.cuda.synchronize()
        res["workloads"].append(wl)
    tag = f"{info['gpu'].replace(' ', '_')}-{time.strftime('%Y%m%d-%H%M%S')}"
    d = os.path.join(HERE, "..", "results", tag)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "llm_coloc.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", os.path.join(d, "llm_coloc.json"))


if __name__ == "__main__":
    main()
