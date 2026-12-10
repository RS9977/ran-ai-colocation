"""Partial yield, stage 2: the slot next to AI work that frees only some SMs.

A host loop releases the slot (the CUDA graph of stage 1b) every T on a high-priority
stream, as in sections 7 and 11.  `lead` µs before each release the AI is stopped:

  whole      every program stops (flag 1); the AI resumes after the slot
  partial_f  only the programs on a fixed set of SMs (a fraction f of them) stop
             (flag 2); the other SMs keep working through the slot; after the slot,
             programs for the freed SMs rejoin the running op
  restricted_f  (matmul part) no AI; the same SMs are left free and the others are
             held by a blocker kernel that computes from shared memory and registers
             only (no memory traffic): the slot's time on that many SMs, without
             memory contention.  partial_f minus restricted_f is the contention.

--part matmul : the generated 8192x8192x4096 matmul (k4), launched back to back
--part llm    : Qwen2.5-1.5B prefill through the stoppable stream (k4), 1x2048 and
                4x2048; `whole` is the stoppable stream of section 11 (pre_k4)
Reported per condition: slot response quantiles and misses at T, AI throughput.
Writes results/<tag>/partial_coloc_<part>.json.  Run on a GPU node only.
"""
import argparse
import faulthandler
import collections
import gc
import json
import os
import sys
import time

import numpy as np
import torch
import triton
import triton.language as tl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from run_partial_check import sm_ids  # noqa: E402
from run_stage1 import env_info, q  # noqa: E402
from run_stage1b import Slot, spin_until, wait_event  # noqa: E402
from run_stage2 import mm_problem  # noqa: E402
from yieldpass import SharedState, Yieldable  # noqa: E402
from yieldpass.examples import matmul_kernel  # noqa: E402
from yieldpass.runtime import stays  # noqa: E402
from yieldpass.transform import CTRL_WORDS  # noqa: E402

NS = time.perf_counter_ns
PLANS = ((1000.0, 200.0), (500.0, 100.0))       # (T, slot target), as in sections 7 and 11
GUARD_NS = 80_000                               # no host issue within 80 µs of a release


@triton.jit
def blocker_kernel(flag_ptr, mask_ptr, a_ptr, out_ptr, BM: tl.constexpr, BK: tl.constexpr,
                   BK2: tl.constexpr):
    """Holds an SM like an AI program (about as much shared memory and as many
    registers) without memory traffic: operands are loaded once, then tensor-core
    work on them until the flag is raised.  Programs on SMs in the mask exit at once."""
    z = tl.zeros([128], dtype=tl.int32)
    s = tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r,r", [z], dtype=tl.int32,
                                  is_pure=True, pack=1)
    if tl.max(tl.load(mask_ptr + s), 0) == 0:
        # two operand pairs held in shared memory: 2 * BM*BK + 2 * BM*BK2 halves
        r = tl.arange(0, BM)
        a = tl.load(a_ptr + r[:, None] * BK + tl.arange(0, BK)[None, :])
        b = tl.load(a_ptr + tl.arange(0, BK)[:, None] * BM + r[None, :])
        c = tl.load(a_ptr + r[:, None] * BK2 + tl.arange(0, BK2)[None, :])
        d = tl.load(a_ptr + tl.arange(0, BK2)[:, None] * BM + r[None, :])
        acc = tl.zeros([BM, BM], dtype=tl.float32)
        f = tl.max(tl.load(flag_ptr + z, volatile=True), 0)
        while f == 0:
            acc = tl.dot(a, b, acc)
            acc = tl.dot(c, d, acc)
            f = tl.max(tl.load(flag_ptr + z, volatile=True), 0)
        tl.store(out_ptr + tl.program_id(0), tl.sum(tl.sum(acc, 1), 0))


def _resources(k):
    try:
        return dict(n_regs=int(k.n_regs), shared_bytes=int(k.metadata.shared))
    except Exception as e:                       # differs between Triton versions
        return dict(error=repr(e))


def run_restricted(slot, n_slots, T_us, freed, n_sm, shared):
    """The slot alone, with the SMs outside `freed` held by the blocker."""
    from yieldmm.runtime import DeviceFlag
    bs = torch.cuda.Stream(priority=0)
    flag = DeviceFlag(torch.device("cuda"), bs)
    a = torch.randn(128 * 256, device="cuda", dtype=torch.float16)
    out = torch.zeros(n_sm, device="cuda")
    mask = torch.zeros_like(shared.mask)
    mask[freed] = 1
    torch.cuda.synchronize()
    with torch.cuda.stream(bs):
        k = blocker_kernel[(n_sm,)](flag, mask, a, out, BM=128, BK=128, BK2=64, num_warps=8,
                                    num_stages=1)
    spin_until(NS() + 2_000_000)
    r = run_mm("alone", slot, n_slots, T_us, None, 0.0, [], None)
    flag.set(1)
    torch.cuda.synchronize()
    r.update(cond="restricted", freed_smids=freed, blocker=_resources(k))
    return r


# ---- the generated matmul ---------------------------------------------------------------
class MatmulFeed:
    """Back-to-back launches of the generated matmul, two in flight, each with a fresh
    control block (a rejoin may run late; it must never see a reused block)."""

    def __init__(self, ymm, problem, shared, poll):
        self.ymm, self.shared, self.poll = ymm, shared, poll
        self.grid, self.args, self.kw = problem[0], problem[1], problem[2]
        self.flop_tile = 2.0 * 128 * 128 * problem[1][5]
        self.q = collections.deque()

    def launch(self):
        with torch.cuda.stream(self.shared.stream):
            ctrl = torch.zeros(CTRL_WORDS, dtype=torch.int32, device="cuda")
            yl = self.ymm.bind(self.grid, *self.args, poll_every=self.poll, shared=self.shared,
                               ctrl=ctrl, **self.kw)
            yl.track_start = True
            yl.start(clear_flag=False)
            self.last_compiled = yl.compiled
            e = torch.cuda.Event()
            e.record()
        self.q.append((yl, e))

    def fill(self, n=2):
        """Credit finished launches, keep n in flight; returns flop finished."""
        f = 0.0
        while self.q and self.q[0][1].query():
            yl, _ = self.q.popleft()
            f += yl.n_tiles * self.flop_tile
        while len(self.q) < n:
            self.launch()
        return f

    def running(self):
        for yl, e in self.q:
            if not e.query():
                return yl
        return None

    def drain_credit(self):
        torch.cuda.synchronize()
        return sum(int(yl.done.item()) * self.flop_tile for yl, _ in self.q)


def mm_alone(feed, seconds=3.0):
    feed.fill()
    torch.cuda.synchronize()
    t0, f = NS(), 0.0
    while NS() - t0 < seconds * 1e9:
        f += feed.fill()
    f += feed.drain_credit()
    feed.q.clear()
    return f / ((NS() - t0) / 1e9) / 1e12


def cublas_alone(seconds=3.0):
    a = torch.randn(8192, 4096, device="cuda", dtype=torch.float16)
    b = torch.randn(4096, 8192, device="cuda", dtype=torch.float16)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t0, n = NS(), 0
    while NS() - t0 < seconds * 1e9:
        a @ b
        n += 1
        if n % 4 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return n * 2.0 * 8192 * 8192 * 4096 / ((NS() - t0) / 1e9) / 1e12


def run_mm(cond, slot, n_slots, T_us, feed, lead_us, freed, rs):
    sh = feed.shared if feed is not None else None
    T = int(T_us * 1000)
    resp, late, rejoins, flop = [], 0, 0, 0.0
    if cond == "partial":
        sh.set_mask(freed)
    if cond != "alone":
        stays(reset=True)
        flop += feed.fill()
    t0 = NS() + 5_000_000
    k = launched = skipped = 0
    while launched < n_slots:
        r = t0 + k * T
        stop_at = r - int(lead_us * 1000)
        if cond != "alone":
            while NS() < stop_at:
                flop += feed.fill()
        if cond == "whole":
            sh.flag.set(1)
            for _, e in feed.q:                  # every queued launch has exited
                wait_event(e)
            if NS() > r:
                late += 1
        elif cond == "partial":
            sh.flag.post(2)
        spin_until(r)
        slot.launch()
        wait_event(slot.ev)
        t_done = NS()
        resp.append((t_done - r) / 1e3)
        slot.after(r, t_done)
        launched += 1
        k_next = max(k + 1, -(-(NS() - t0) // T))
        skipped += k_next - k - 1
        k = k_next
        if cond == "whole":
            # finished launches are credited; unfinished ones are resumed in order
            torch.cuda.synchronize()
            old = list(feed.q)
            feed.q.clear()
            sh.flag.set(0)
            for yl, _ in old:
                if int(yl.done.item()) >= yl.n_tiles:
                    flop += yl.n_tiles * feed.flop_tile
                else:
                    with torch.cuda.stream(sh.stream):
                        yl._launch()
                        e = torch.cuda.Event()
                        e.record()
                    feed.q.append((yl, e))
        elif cond == "partial":
            sh.flag.post(0)
            yl = feed.running()
            if yl is not None:
                e = torch.cuda.Event()
                e.record(sh.flag.side)
                rs.wait_event(e)
                rs.wait_event(yl.ev_start)
                yl.rejoin(len(freed), rs)
                yl.ctrl.record_stream(rs)
                rejoins += 1
    t_end = NS()
    if cond != "alone":
        flop += feed.drain_credit()
        feed.q.clear()
        torch.cuda.synchronize()
    else:
        slot.stream.synchronize()             # a blocker may be holding SMs
    resp = np.asarray(resp)
    return dict(cond=cond, period_us=T_us, n=n_slots, lead_us=lead_us,
                freed_frac=len(freed) / max(1, sh.programs) if cond == "partial" else None,
                freed_smids=freed if cond == "partial" else None,
                response_us=q(resp, (50, 99, 99.9)), miss_at_T=int((resp > T_us).sum()),
                skipped_releases=int(skipped), ai_tflops=flop / ((t_end - t0) / 1e9) / 1e12,
                slot_started_late=late, rejoins=rejoins,
                stayed_programs=stays() if cond != "alone" else None)


def part_matmul(args, out, smids, n_sm):
    hi = torch.cuda.Stream(priority=-1)
    ai = torch.cuda.Stream(priority=0)
    rs = torch.cuda.Stream(priority=0)
    shared = SharedState(torch.device("cuda"), ai)
    ymm = Yieldable(matmul_kernel)
    feed = MatmulFeed(ymm, mm_problem(8192, 8192, 4096, seed=5), shared, 4)
    out["ai_alone_tflops_cublas"] = cublas_alone()
    out["ai_alone_tflops_generated_k4"] = mm_alone(feed)
    out["ai_kernel_resources"] = _resources(feed.last_compiled)
    print("alone TFLOPS: cuBLAS %.1f, generated k4 %.1f" % (
        out["ai_alone_tflops_cublas"], out["ai_alone_tflops_generated_k4"]), flush=True)
    n = 500 if args.quick else 5000
    lead = 80.0                                   # section 7's lead for k4
    out["runs"] = []
    for T_us, slot_us in PLANS:
        slot = Slot(slot_us, hi)
        sets = [smids[:max(1, int(round(f * n_sm)))] for f in (0.1, 0.2, 0.3, 0.4)]
        plan = ([("alone", [])] + [("whole", [])] + [("partial", fs) for fs in sets]
                + [("restricted", fs) for fs in sets])
        for cond, freed in plan:
            gc.collect()
            gc.disable()
            if cond == "restricted":
                r = run_restricted(slot, n, T_us, freed, n_sm, shared)
            else:
                if cond != "alone":                  # untimed warm-up of every code path
                    run_mm(cond, slot, 100, T_us, feed, lead, freed, rs)
                r = run_mm(cond, slot, n, T_us, feed, lead, freed, rs)
            gc.enable()
            r["slot_alone_graph_us"] = slot.alone_us
            r["frac_of_cublas_alone"] = r["ai_tflops"] / out["ai_alone_tflops_cublas"]
            r["frac_of_generated_alone"] = r["ai_tflops"] / out["ai_alone_tflops_generated_k4"]
            if cond in ("partial", "restricted"):
                r["cond"] = f"{cond}_{round(100 * len(freed) / n_sm)}"
            out["runs"].append(r)
            print("run", json.dumps({k: r[k] for k in ("cond", "period_us", "miss_at_T",
                                                       "ai_tflops", "frac_of_cublas_alone")}),
                  json.dumps(r["response_us"]), flush=True)


# ---- the LLM --------------------------------------------------------------------------
# Units bound by memory bandwidth, not by SMs.  Freeing SMs does not protect a slot from
# them: a traced 1x2048 run showed the slot at ~735 us next to the LM head against ~170
# us next to the GEMMs.  A slot whose window may hold one of these pauses the whole GPU
# instead (the other slots stay partial).
#   lm_head_part: the LM head on the last token, a GEMV with B rows (~B flop per byte);
# The activation (SiLU(gate) * up, ~440 MB at 4 x 2048) is handled on the device instead:
# if it starts during a partial stop it escalates it to a global stop (llm/guarded.py).
# A host rule for it was too coarse: an activation is almost always among the 8 queued
# units, so nearly every slot became a whole-GPU stop.
MEM_BOUND = {"lm_head_part"}


def run_partial_pre(slot, n_slots, T_us, pf, ai, lead_us, p50, pass_work, depth=8,
                    mem_bound=MEM_BOUND):
    """Partial yield for the LLM: at the lead, the freed SMs' programs leave and the
    others keep working (more units are issued until GUARD_NS before the release); after
    the slot, programs rejoin the running long op.  If a memory-bound unit is queued (or
    next) at the lead, this slot uses a whole-GPU stop instead (flag 1, as run_pre)."""
    ps = pf.ps
    T = int(T_us * 1000)
    resp, work, host_late, rejoins = [], 0.0, [], 0
    launch_late, push_max, head, modes = [], [], [], []
    post, esc_flag = [], []                # host time after each slot; escalated or not
    pre_push = []                          # slowest push and credit before each lead
    escalated = 0
    queue = collections.deque()
    stays(reset=True)
    nxt = getattr(pf, "held", None)       # a unit looked at but not issued by the last call
    t0 = NS() + 5_000_000
    k = launched = skipped = 0

    def credit():
        nonlocal work
        for u in ps.prune(queue):
            work += p50.get(u.key, 0.0)

    with torch.cuda.stream(ai):
        while launched < n_slots:
            r = t0 + k * T
            stop_at = r - int(lead_us * 1000)
            pre_max = cred_max = 0
            while NS() < stop_at:
                tc = NS()
                credit()
                cred_max = max(cred_max, NS() - tc)
                if len(queue) < depth and NS() < stop_at - GUARD_NS:
                    tp = NS()
                    ps.push(queue, nxt or pf.next())
                    pre_max = max(pre_max, NS() - tp)
                    nxt = None
            host_late.append((NS() - stop_at) / 1e3)
            pre_push.append((pre_max / 1e3, cred_max / 1e3))
            if nxt is None:
                nxt = pf.next()
            whole = nxt.key in mem_bound or any(
                u.key in mem_bound and not e.query() for u, e in queue)
            pm = 0
            if whole:
                stopped = ps.raise_stop(queue)
                while NS() < r:
                    pass
            else:
                ps.raise_partial()
                while NS() < r:                      # the other SMs keep working
                    credit()
                    if (len(queue) < depth and NS() < r - GUARD_NS
                            and nxt.key not in mem_bound):
                        tp = NS()
                        ps.push(queue, nxt)
                        nxt = pf.next()
                        pm = max(pm, NS() - tp)
            launch_late.append((NS() - r) / 1e3)
            push_max.append(pm / 1e3)
            head.append(queue[0][0].key if queue else "")
            modes.append("whole" if whole else "partial")
            slot.launch()
            wait_event(slot.ev)
            t_done = NS()
            resp.append((t_done - r) / 1e3)
            slot.after(r, t_done)
            launched += 1
            k_next = max(k + 1, -(-(NS() - t0) // T))
            skipped += k_next - k - 1
            k = k_next
            if whole:
                if stopped:
                    done, queue = ps.check_and_reissue(queue)
                    for u in done:
                        work += p50.get(u.key, 0.0)
            else:
                rj, done = ps.end_partial(queue)
                rejoins += rj
                if done is not None:              # escalated by the activation
                    escalated += 1
                    for u in done:
                        work += p50.get(u.key, 0.0)
            post.append((NS() - t_done) / 1e3)
            esc_flag.append(not whole and done is not None)
    pf.held = nxt                         # issued first by the next call, so no op is lost
    t_end = NS()
    torch.cuda.synchronize()
    for u, _ in queue:
        work += p50.get(u.key, 0.0)
    dur = (t_end - t0) / 1e9
    resp = np.asarray(resp)
    miss = resp > T_us
    late_miss = [dict(slot=int(i), resp=float(resp[i]), launch_late=launch_late[i],
                      host_late=host_late[i], push_max=push_max[i], head=head[i],
                      mode=modes[i], post_prev_us=post[i - 1] if i else None,
                      escalated_prev=esc_flag[i - 1] if i else None,
                      push_pre_max=pre_push[i][0], credit_pre_max=pre_push[i][1])
                 for i in np.nonzero(miss)[0][:40]]
    pe = work / pass_work
    whole_n = sum(m == "whole" for m in modes)
    return dict(cond=None, period_us=T_us, n=n_slots, lead_us=lead_us,
                response_us=q(resp, (50, 99, 99.9)), miss_at_T=int(miss.sum()),
                skipped_releases=int(skipped), seconds=dur, pass_equiv=pe,
                passes_per_s=pe / dur, rejoins=rejoins, stayed_programs=stays(),
                whole_stop_slots=int(whole_n), mem_bound_units=sorted(mem_bound),
                escalated_slots=escalated,
                miss_partial_slots=int(sum(1 for i in np.nonzero(miss)[0]
                                           if modes[i] == "partial")),
                host_late_us=q(host_late, (50, 99, 99.9)),
                launch_late_us=q(launch_late, (50, 99, 99.9)),
                push_max_us=q(push_max, (50, 99, 99.9)), misses=late_miss,
                post_slot_host_us=q(post, (50, 99, 99.9)),
                push_pre_max_us=q([p[0] for p in pre_push], (50, 99, 99.9)),
                credit_pre_max_us=q([p[1] for p in pre_push], (50, 99, 99.9)))


def part_llm(args, out, smids, n_sm):
    from llm.preempt import PreemptStream
    from llm.qwen import Qwen2, load_kernels
    from run_llm_coloc import Feeder, PreFeeder, calibrate, calibrate_pre, run_pre
    model = Qwen2(args.model)
    kernels = load_kernels()
    hi = torch.cuda.Stream(priority=-1)
    ai = torch.cuda.Stream(priority=0)
    n = args.n or (1000 if args.quick else 5000)
    lead = 100.0                                  # section 11's lead for k4
    fracs = [float(f) for f in args.fracs.split(",")]
    out["fracs"], out["workloads"] = fracs, []
    cuphy = None
    if args.slot == "cuphy":
        from aerial_slot import AerialSlot
        rx, layers, mcs = (int(v) for v in args.cuphy.split(","))
        cuphy = AerialSlot(hi, rx=rx, layers=layers, mcs=mcs,
                           threaded=not args.cuphy_inline)
        out["slot"] = cuphy.stats()
        out["slot"]["alone_us"] = cuphy.alone_us
        print("cuPHY slot:", json.dumps(out["slot"]), flush=True)
    batches = ([int(b) for b in args.batches.split(",")] if args.batches
               else [1] if args.quick else [1, 4])
    plans = [p for p in PLANS if not args.periods
             or p[0] in [float(t) for t in args.periods.split(",")]]
    for B, S in [(b, 2048) for b in batches]:
        ids = torch.randint(0, 150000, (B, S), device="cuda")
        wl = dict(B=B, S=S, tokens_per_pass=B * S, runs=[], alone_passes_per_s={})
        with torch.no_grad():
            torch_feed = Feeder(model, ids, "torch")
            _, pps, _ = calibrate(torch_feed, ai, 2 if args.quick else 5)
            wl["alone_passes_per_s"]["torch"] = pps
            whole = PreFeeder(PreemptStream(model, kernels, ai, poll_every=4), ids)
            part = PreFeeder(PreemptStream(model, kernels, ai, poll_every=4), ids)
            part.ps.enable_partial(smids[:1])
            cal = {}
            for nm, pf in (("whole", whole), ("partial", part)):
                p50, pw, pps = calibrate_pre(pf, ai, 2 if args.quick else 5)
                cal[nm] = (p50, pw)
                wl["alone_passes_per_s"][nm] = pps
            print(f"B={B} S={S} alone tok/s:",
                  {k: round(v * B * S) for k, v in wl["alone_passes_per_s"].items()}, flush=True)
            for T_us, slot_us in plans:
                slot = Slot(slot_us, hi) if cuphy is None else cuphy
                plan = [("alone", None), ("whole", None)] + [
                    ("partial", smids[:max(1, int(round(f * n_sm)))]) for f in fracs]
                for cond, freed in plan:
                    gc.collect()
                    gc.disable()
                    if cuphy is not None:
                        cuphy.reset_counts()
                    if cond == "alone":
                        r = run_mm("alone", slot, n, T_us, None, 0.0, [], None)
                        r.update(passes_per_s=0.0)
                    elif cond == "whole":
                        run_pre(slot, 200, T_us, whole, ai, lead, *cal["whole"])   # warm-up
                        r = run_pre(slot, n, T_us, whole, ai, lead, *cal["whole"])
                    else:
                        part.ps.enable_partial(freed)
                        run_partial_pre(slot, 200, T_us, part, ai, lead, *cal["partial"])
                        r = run_partial_pre(slot, n, T_us, part, ai, lead, *cal["partial"])
                        r["freed_smids"] = freed
                    gc.enable()
                    r["cond"] = (cond if cond != "partial"
                                 else f"partial_{round(100 * len(freed) / n_sm)}")
                    r["slot_alone_graph_us"] = slot.alone_us
                    r["slot"] = slot.stats()
                    r["tokens_per_s"] = r["passes_per_s"] * B * S
                    r["frac_of_cublas_alone"] = (r["passes_per_s"]
                                                 / wl["alone_passes_per_s"]["torch"])
                    r.pop("worst_slots", None)
                    wl["runs"].append(r)
                    print("run", json.dumps({k: r[k] for k in (
                        "cond", "period_us", "miss_at_T", "tokens_per_s", "frac_of_cublas_alone")}),
                          json.dumps(r["response_us"]), flush=True)
                    torch.cuda.synchronize()
        out["workloads"].append(wl)


def decode_torch_steps_per_s(model, ids, ctx, stream, steps=50):
    """Stand-alone throughput of the PyTorch decode step (cuBLAS, SDPA), in steps/s."""
    from llm.preempt import PreemptStream
    B = ids.shape[0]
    ps = PreemptStream(model, None, stream)   # only for the shared cache
    ps.decode_ctx = ctx
    kv = ps.kv_cache(B)
    with torch.cuda.stream(stream):
        for _ in range(5):
            model.decode_ref(ids, kv, ctx - 1)
        stream.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            model.decode_ref(ids, kv, ctx - 1)
        stream.synchronize()
    return steps / (time.perf_counter() - t0)


def part_llm_gated(args, out, smids, n_sm):
    """The LLM next to the cuPHY slot with a GPU-timed release (bench/gpu_timed.py)."""
    from aerial_slot import AerialSlot
    from gpu_timed import GatedSlots, GpuClock, run_gated
    from llm.preempt import PreemptStream
    from llm.qwen import Qwen2, load_kernels
    from run_llm_coloc import Feeder, PreFeeder, calibrate, calibrate_pre
    model = Qwen2(args.model)
    kernels = load_kernels()
    ai = torch.cuda.Stream(priority=0)
    rejoin = None
    if args.ai_reserve:
        # the AI runs on a green context without `ai_reserve` SMs, so a gate kernel
        # always finds room on the GPU; rejoins use a second context of the same size
        from torch.cuda.green_contexts import GreenContext
        from run_partial_check import smid_kernel
        ctxs = [GreenContext.create(num_sms=n_sm - args.ai_reserve) for _ in range(2)]
        ai, rejoin = ctxs[0].Stream(), ctxs[1].Stream()
        used = []
        for st in (ai, rejoin):
            ids = torch.full((8 * n_sm,), -1, dtype=torch.int32, device="cuda")
            with torch.cuda.stream(st):
                smid_kernel[(8 * n_sm,)](ids, 20_000)
            torch.cuda.synchronize()
            used.append(sorted(set(ids.tolist())))
        out["ai_reserve"] = dict(sms=args.ai_reserve, ai_smids=used[0],
                                 same_sms=used[0] == used[1])
        print("ai_reserve:", len(used[0]), "SMs, same set for rejoins:", used[0] == used[1],
              flush=True)
    n = args.n or (1000 if args.quick else 5000)
    lead = args.lead
    poll = args.poll or None                     # 0: poll only between output tiles
    fracs = [float(f) for f in args.fracs.split(",")] if args.fracs else []
    statics = [float(f) for f in args.static.split(",")] if args.static else []
    out["fracs"], out["workloads"], out["release"] = fracs, [], "gpu_timed"
    out.update(lead_us=lead, poll_every=poll, static_fracs=statics)
    green = {}                                   # static SM partition: one green context per share
    for f in statics:
        from torch.cuda.green_contexts import GreenContext
        k = n_sm - 2 * max(1, int(round(f * n_sm / 2)))   # the AI keeps k SMs (even count)
        gc_ = GreenContext.create(num_sms=k)
        green[f] = (gc_, gc_.Stream(), k)
    rx, layers, mcs = (int(v) for v in args.cuphy.split(","))
    slots = [AerialSlot(torch.cuda.Stream(priority=-1), rx=rx, layers=layers, mcs=mcs,
                        threaded=False) for _ in range(args.pipelines)]
    out["slot"] = slots[0].stats()
    out["slot"]["alone_us"] = slots[0].alone_us
    clock = GpuClock()
    print(f"cuPHY slot ({len(slots)} pipelines, GPU-timed release):", json.dumps(out["slot"]),
          flush=True)

    def slot_stats():
        st = [sl.stats() for sl in slots]
        return dict(slot_kind="cuphy_pusch", pipelines=len(slots),
                    slots_checked=sum(x["slots_checked"] for x in st),
                    crc_fail=sum(x["crc_fail"] for x in st),
                    byte_fail=sum(x["byte_fail"] for x in st))

    batches = ([int(b) for b in args.batches.split(",")] if args.batches
               else [1] if args.quick else [1, 4])
    plans = [p for p in PLANS if not args.periods
             or p[0] in [float(t) for t in args.periods.split(",")]]
    dec = args.stage == "decode"
    out["stage"], out["decode_ctx"] = args.stage, args.ctx if dec else None

    def stream(st_):
        ps = PreemptStream(model, kernels, st_, poll_every=poll)
        ps.stage, ps.decode_ctx = args.stage, args.ctx
        return ps
    for B, S in [(b, 1 if dec else 2048) for b in batches]:
        ids = torch.randint(0, 150000, (B, S), device="cuda")
        wl = dict(B=B, S=S, tokens_per_pass=B * S, runs=[], alone_passes_per_s={},
                  stage=args.stage, ctx=args.ctx if dec else S)
        with torch.no_grad():
            if dec:
                wl["alone_passes_per_s"]["torch"] = decode_torch_steps_per_s(
                    model, ids, args.ctx, ai)
            else:
                torch_feed = Feeder(model, ids, "torch")
                _, pps, _ = calibrate(torch_feed, ai, 2 if args.quick else 5)
                wl["alone_passes_per_s"]["torch"] = pps
            whole = PreFeeder(stream(ai), ids)
            part = PreFeeder(stream(ai), ids)
            for pf_ in (whole, part):
                pf_.ps.rejoin_stream = rejoin
            part.ps.enable_partial(smids[:1])
            # static partition: the same kernels on a green context that leaves the
            # receiver a fixed share of the SMs; they are never stopped
            stat = {f: PreFeeder(stream(g[1]), ids) for f, g in green.items()}
            cal = {}
            for nm, pf in (("whole", whole), ("partial", part)):
                p50, pw, pps = calibrate_pre(pf, ai, 2 if args.quick else 5)
                cal[nm] = (p50, pw)
                wl["alone_passes_per_s"][nm] = pps
            print(f"{args.stage} B={B} S={S} alone tok/s:",
                  {k: round(v * B * S) for k, v in wl["alone_passes_per_s"].items()}, flush=True)
            dummy = torch.zeros(1, dtype=torch.int32, device="cuda")
            for T_us, _ in plans:
                plan = [("alone", None), ("none", None), ("whole", None)] + [
                    ("partial", smids[:max(1, int(round(f * n_sm)))]) for f in fracs] + [
                    ("static", f) for f in statics]
                if args.conds:
                    plan = [c for c in plan if c[0] in args.conds.split(",")]
                for cond, freed in plan:
                    gc.collect()
                    gc.disable()
                    for sl in slots:
                        sl.reset_counts()
                    with torch.cuda.stream(green[freed][1] if cond == "static" else ai):
                        if cond == "alone":
                            gs = GatedSlots(slots, dummy, 0)
                            run_gated("alone", gs, clock, 200, T_us, lead)
                            r = run_gated("alone", gs, clock, n, T_us, lead)
                        else:
                            pf = (part if cond == "partial" else stat[freed]
                                  if cond == "static" else whole)
                            if cond == "partial":
                                part.ps.enable_partial(freed)
                            # no control: the gates write to a dummy flag, so the AI
                            # (the same stoppable kernels) is never stopped
                            gs = (GatedSlots(slots, dummy, 0) if cond in ("none", "static")
                                  else GatedSlots(slots, pf.ps.flag.t, 1))
                            ck = "whole" if cond in ("none", "static") else cond
                            kw = dict(pf=pf, p50=cal[ck][0], pass_work=cal[ck][1],
                                      mem_bound=MEM_BOUND)
                            for sl in slots:
                                sl.reset_counts()
                            rc = "none" if cond == "static" else cond   # never stopped
                            run_gated(rc, gs, clock, 200, T_us, lead, **kw)
                            for sl in slots:
                                sl.reset_counts()
                            r = run_gated(rc, gs, clock, n, T_us, lead, **kw)
                            if cond == "partial":
                                r["freed_smids"] = freed
                    gc.enable()
                    r["cond"] = (f"partial_{round(100 * len(freed) / n_sm)}" if cond == "partial"
                                 else f"static_{round(100 * freed)}" if cond == "static"
                                 else cond)
                    if cond == "static":
                        r["ai_sms"] = green[freed][2]
                    r["slot"] = slot_stats()
                    r["tokens_per_s"] = r["passes_per_s"] * B * S
                    r["frac_of_cublas_alone"] = (r["passes_per_s"]
                                                 / wl["alone_passes_per_s"]["torch"])
                    wl["runs"].append(r)
                    print("run", json.dumps({k: r[k] for k in (
                        "cond", "period_us", "miss_at_T", "tokens_per_s", "frac_of_cublas_alone")}),
                          json.dumps({k: round(v, 1) for k, v in r["response_us"].items()
                                      if k in ("p50", "p99", "max")}),
                          "slot", json.dumps(r["slot"]), "slow", r.get("slow_slots"),
                          "gap_max", round(r["loop_gap_us"]["max"]), flush=True)
                    torch.cuda.synchronize()
                    save_partial(out, wl)
        out["workloads"].append(wl)


_PARTIAL = None      # results so far, rewritten after every run: a crash keeps them


def save_partial(out, wl):
    if _PARTIAL:
        with open(_PARTIAL, "w") as f:
            json.dump(dict(out, workloads=out["workloads"] + [wl], partial=True), f)


def main():
    global _PARTIAL
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("matmul", "llm"), required=True)
    ap.add_argument("--fracs", default="0.2,0.3", help="SM fractions for --part llm")
    ap.add_argument("--model", default=os.path.join(HERE, "..", "models", "Qwen2.5-1.5B"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n", type=int, default=0, help="slots per condition (default 5000)")
    ap.add_argument("--batches", default="", help="LLM batch sizes, e.g. 4 (default 1,4)")
    ap.add_argument("--periods", default="", help="slot periods in us, e.g. 500")
    ap.add_argument("--slot", choices=("synthetic", "cuphy"), default="synthetic",
                    help="the high-priority slot: the synthetic graph or a real cuPHY PUSCH "
                         "receive (needs pyAerial in this process)")
    ap.add_argument("--cuphy", default="4,1,27", help="rx antennas, layers, MCS index")
    ap.add_argument("--conds", default="",
                    help="with --release gpu: run only these of alone,none,whole,partial")
    ap.add_argument("--release", choices=("host", "gpu"), default="host",
                    help="who times the stop and the slot's start: the host loop, or a gate "
                         "kernel on the slot stream (bench/gpu_timed.py)")
    ap.add_argument("--pipelines", type=int, default=3,
                    help="cuPHY pipelines taking turns with --release gpu")
    ap.add_argument("--lead", type=float, default=100.0,
                    help="with --release gpu: lead time of the stop before each slot, us")
    ap.add_argument("--poll", type=int, default=4,
                    help="with --release gpu: poll every N inner-loop chunks (0: only "
                         "between output tiles)")
    ap.add_argument("--static", default="",
                    help="with --release gpu: static SM partitions to add, as the receiver's "
                         "share, e.g. 0.2,0.4 (the AI runs on a green context)")
    ap.add_argument("--stage", choices=("prefill", "decode"), default="prefill",
                    help="with --release gpu: the LLM runs back-to-back prefills or decode steps")
    ap.add_argument("--ctx", type=int, default=2048,
                    help="with --stage decode: context length of the KV cache")
    ap.add_argument("--ai-reserve", type=int, default=0,
                    help="with --release gpu: keep this many SMs free of AI work (green "
                         "context), so gate kernels always find room")
    ap.add_argument("--cuphy-inline", action="store_true",
                    help="run the cuPHY setup on the scheduler thread (default: a worker)")
    args = ap.parse_args()
    faulthandler.enable()                                  # a crash prints its traceback
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    out = dict(env=env_info(), part=args.part)
    n_sm = torch.cuda.get_device_properties(0).multi_processor_count
    smids = sm_ids(n_sm)
    out["sm_count"], out["smids"] = n_sm, smids
    tag = f"{out['env']['gpu'].replace(' ', '_')}-{time.strftime('%Y%m%d-%H%M%S')}"
    d = os.path.join(HERE, "..", "results", tag)
    os.makedirs(d, exist_ok=True)
    sfx = ("" if args.slot != "cuphy" else "_cuphy_gpu" if args.release == "gpu"
           else "_cuphy_inline" if args.cuphy_inline else "_cuphy")
    name = f"partial_coloc_{args.part}{sfx}.json"
    _PARTIAL = os.path.join(d, name + ".partial")
    print("partial results in", _PARTIAL, flush=True)
    if args.part == "matmul":
        part_matmul(args, out, smids, n_sm)
    elif args.release == "gpu":
        assert args.slot == "cuphy", "the GPU-timed release is written for the cuPHY slot"
        part_llm_gated(args, out, smids, n_sm)
    else:
        part_llm(args, out, smids, n_sm)
    with open(os.path.join(d, name), "w") as f:
        json.dump(out, f, indent=1)
    if os.path.exists(_PARTIAL):
        os.remove(_PARTIAL)
    print("wrote", os.path.join(d, name))


if __name__ == "__main__":
    main()
