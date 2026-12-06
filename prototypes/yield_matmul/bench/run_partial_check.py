"""Partial yield, stage 1: correctness, placement and shrink latency.

A partial stop (flag 2) stops only the programs on the SMs set in a per-SM mask; the
other programs keep going, take over the saved partial tiles and finish the launch.
After the slot, programs for the freed SMs rejoin the running launch.

  1. SM ids: which %smid values exist (a kernel with many blocks records them)
  2. generated matmul and attention (L1, k4, k16): output with random partial stops
     (random masks of 10-40 % of the SMs, random times, rejoins) and with random
     global stops, against the same kernel without stops: must be bit-identical
  3. Qwen2.5-1.5B prefill through the stoppable stream (k4, k16, L1) with random
     partial stops and with random global stops, bit-identical to no stops; greedy
     generation with partial stops vs Hugging Face
  4. placement and shrink latency: a long generated matmul runs, the mask frees a
     fixed set of SMs, then a probe "slot" kernel runs on a high-priority stream and
     records the SM of each block.  Every AI program records its SM and lifetime.
     Reported: did probe blocks run only on freed SMs, did any share an SM with a
     running AI program, and the time from the flag landing (seen by a watcher
     kernel) until the last AI program on a freed SM exited.
Writes results/<tag>/partial_check.json.  Run on a GPU node only.
"""
import argparse
import faulthandler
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
from run_stage1 import env_info, q  # noqa: E402
from run_stage2 import at_problem, mm_problem  # noqa: E402
from yieldpass import Yieldable  # noqa: E402
from yieldpass.examples import attn_fwd_kernel, matmul_kernel  # noqa: E402

NS = time.perf_counter_ns
POLLS = [("L1", None), ("k4", 4), ("k16", 16)]


def spin_us(us):
    t = NS() + int(us * 1000)
    while NS() < t:
        pass


@triton.jit
def _smid():
    z = tl.zeros([32], dtype=tl.int32)
    s = tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r,r", [z], dtype=tl.int32,
                                  is_pure=True, pack=1)
    return tl.max(s, 0)


@triton.jit
def _clock():
    z = tl.zeros([32], dtype=tl.int32)
    t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [z], dtype=tl.int64,
                                  is_pure=False, pack=1)
    return tl.min(t, 0)


@triton.jit
def smid_kernel(out_ptr, spin_ns):
    t0 = _clock()
    t = t0
    while t - t0 < spin_ns:
        t = _clock()
    tl.store(out_ptr + tl.program_id(0), _smid())


@triton.jit
def watch_kernel(flag_ptr, out_ptr, target):
    """Spins until the flag holds `target`, then records the time (the flag landing)."""
    f = tl.max(tl.load(flag_ptr + tl.zeros([32], dtype=tl.int32), volatile=True), 0)
    while f != target:
        f = tl.max(tl.load(flag_ptr + tl.zeros([32], dtype=tl.int32), volatile=True), 0)
    tl.store(out_ptr, _clock())
    tl.store(out_ptr + 1, _smid().to(tl.int64))


@triton.jit
def probe_light(out_ptr, spin_ns):
    """A slot stand-in with almost no resources: records SM, start, end."""
    t0 = _clock()
    t = t0
    while t - t0 < spin_ns:
        t = _clock()
    p = out_ptr + tl.program_id(0) * 3
    tl.store(p, _smid().to(tl.int64))
    tl.store(p + 1, t0)
    tl.store(p + 2, t)


@triton.jit
def probe_heavy(out_ptr, a_ptr, spin_ns, BM: tl.constexpr, BK: tl.constexpr):
    """A slot stand-in that uses tensor cores and shared memory (like a small GEMM)."""
    t0 = _clock()
    r = tl.arange(0, BM)
    c = tl.arange(0, BK)
    a = tl.load(a_ptr + r[:, None] * BK + c[None, :])
    b = tl.load(a_ptr + c[:, None] * BM + r[None, :])
    acc = tl.zeros([BM, BM], dtype=tl.float32)
    t = t0
    while t - t0 < spin_ns:
        acc = tl.dot(a, b, acc)
        t = _clock()
    p = out_ptr + tl.program_id(0) * 3
    tl.store(p, _smid().to(tl.int64) + (tl.sum(tl.sum(acc, 1), 0) * 0).to(tl.int64))
    tl.store(p + 1, t0)
    tl.store(p + 2, t)


def sm_ids(n_sm):
    out = torch.full((16 * n_sm,), -1, dtype=torch.int32, device="cuda")
    smid_kernel[(16 * n_sm,)](out, 20_000)
    torch.cuda.synchronize()
    ids = sorted(set(out.cpu().tolist()))
    return ids


# ---- 2. generated kernels ------------------------------------------------------------
def run_with_stops(yl, rng, smids, mode, rejoin_stream):
    """Runs one launch to completion with random stops; returns counts."""
    sh = yl.shared
    yl.track_start = True
    yl.start()
    ev = torch.cuda.Event()
    ev.record(yl.stream)
    n_part = n_glob = n_rej = 0
    while True:
        spin_us(rng.uniform(20, 300))
        if ev.query():
            torch.cuda.synchronize()
            if int(yl.done.item()) >= yl.n_tiles:
                break
            yl.resume()                      # after a global stop
            ev = torch.cuda.Event()
            ev.record(yl.stream)
            continue
        if mode == "partial":
            k = max(1, int(round(rng.uniform(0.1, 0.4) * len(smids))))
            sh.post_mask(rng.choice(smids, size=k, replace=False).tolist())
            sh.flag.post(2)
            n_part += 1
            spin_us(rng.uniform(20, 200))
            sh.flag.post(0)
            e = torch.cuda.Event()
            e.record(sh.flag.side)
            rejoin_stream.wait_event(e)
            rejoin_stream.wait_event(yl.ev_start)
            yl.rejoin(k, rejoin_stream)
            n_rej += 1
        else:
            yl.request_stop()
            n_glob += 1
            ev.synchronize()
            rejoin_stream.synchronize()
    torch.cuda.synchronize()
    return dict(partial_stops=n_part, global_stops=n_glob, rejoins=n_rej)


def check_kernels(rng, smids, quick):
    ai = torch.cuda.Stream()
    rs = torch.cuda.Stream()
    ymm, yat = Yieldable(matmul_kernel), Yieldable(attn_fwd_kernel)
    probs = [("matmul 4096x4096x4096", ymm, mm_problem(4096, 4096, 4096, seed=1)),
             ("attention 2x16x2048x64", yat, at_problem(2, 16, 2048, seed=2))]
    if not quick:
        probs.append(("matmul 8192x8192x4096", ymm, mm_problem(8192, 8192, 4096, seed=3)))
    rows = []
    for name, yk, (grid, args, kw, out, _, _) in probs:
        for pname, poll in POLLS:
            with torch.cuda.stream(ai):
                yl = yk.bind(grid, *args, poll_every=poll, stream=ai, **kw)
                yl.start()
                torch.cuda.synchronize()
                ref = out.clone()
                row = dict(kernel=name, poll=pname)
                for mode in ("partial", "global"):
                    for t in range(2 if quick else 4):
                        out.zero_()
                        cnt = run_with_stops(yl, rng, smids, mode, rs)
                        eq = bool(torch.equal(out, ref))
                        row.setdefault(f"{mode}_bitwise_equal", []).append(eq)
                        for k_, v in cnt.items():
                            row[f"{mode}_{k_}"] = row.get(f"{mode}_{k_}", 0) + v
                rows.append(row)
                print(json.dumps(row), flush=True)
    return rows


# ---- 3. the LLM ----------------------------------------------------------------------
def check_llm(model_dir, rng, smids, quick):
    from llm.preempt import PreemptStream, run_pass_with_partial_stops, run_pass_with_stops
    from llm.qwen import Qwen2, load_kernels
    from run_llm_check import PROMPTS, cmp
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                              attn_implementation="sdpa").cuda().eval()
    model = Qwen2(model_dir)
    kernels = load_kernels()
    ai = torch.cuda.Stream()
    streams = {}
    for tag, p in (("k4", 4), ("k16", 16), ("L1", None)):
        ps = PreemptStream(model, kernels, ai, poll_every=p)
        ps.enable_partial(smids[: len(smids) // 5])
        streams[tag] = ps
    cases = [("prompt0", tok(PROMPTS[0], return_tensors="pt").input_ids.cuda()),
             ("rand_B2_S700", torch.randint(0, 150000, (2, 700), device="cuda"))]
    if not quick:
        cases.append(("rand_B4_S2048", torch.randint(0, 150000, (4, 2048), device="cuda")))
    rows = []
    with torch.no_grad():
        for name, ids in cases:
            ref_hf = hf(ids).logits[:, -1]
            torch.cuda.set_stream(ai)
            row = dict(case=name, shape=list(ids.shape))
            for tag, ps in streams.items():
                y, _, _ = run_pass_with_stops(ps, ids)
                row[f"{tag}_vs_hf"] = cmp(y, ref_hf)
                for rep in range(2):
                    e0 = ps.escalations
                    yp, n_st, n_rj = run_pass_with_partial_stops(ps, ids, rng, smids=smids)
                    row[f"{tag}_escalations"] = (row.get(f"{tag}_escalations", 0)
                                                 + ps.escalations - e0)
                    row.setdefault(f"{tag}_partial_bitwise_equal", []).append(
                        bool(torch.equal(yp, y)))
                    row[f"{tag}_partial_stops"] = row.get(f"{tag}_partial_stops", 0) + n_st
                    row[f"{tag}_rejoins"] = row.get(f"{tag}_rejoins", 0) + n_rj
                yg, n_g, _ = run_pass_with_stops(ps, ids, rng=rng)
                row[f"{tag}_global_bitwise_equal"] = bool(torch.equal(yg, y))
                row[f"{tag}_global_stops"] = n_g
            torch.cuda.set_stream(torch.cuda.default_stream())
            rows.append(row)
            print(json.dumps(row), flush=True)
    gens = []
    with torch.no_grad():
        for p in PROMPTS:
            ids = tok(p, return_tensors="pt").input_ids.cuda()
            hf_ids = hf.generate(ids, max_new_tokens=24, do_sample=False,
                                 attention_mask=torch.ones_like(ids))[0, ids.shape[1]:]
            cur = ids
            torch.cuda.set_stream(ai)
            for _ in range(24):
                lg, _, _ = run_pass_with_partial_stops(streams["k4"], cur, rng, smids=smids)
                cur = torch.cat([cur, lg.argmax(-1).view(1, 1)], dim=1)
            torch.cuda.set_stream(torch.cuda.default_stream())
            ours = cur[0, ids.shape[1]:]
            n_same = int((ours == hf_ids).long().cumprod(0).sum())
            gens.append(dict(prompt=p, hf=tok.decode(hf_ids), partial_k4=tok.decode(ours),
                             identical_prefix_tokens=n_same, tokens=24))
            print(json.dumps(gens[-1]), flush=True)
    del hf
    torch.cuda.empty_cache()
    return rows, gens


# ---- 4. placement and shrink latency -------------------------------------------------
def placement(smids, n_sm, fracs, trials, lead_us=100.0, probe_us=50.0):
    ymm = Yieldable(matmul_kernel)
    grid, args, kw, out, _, _ = mm_problem(8192, 8192, 4096, seed=4)
    ai = torch.cuda.Stream(priority=0)
    hi = torch.cuda.Stream(priority=-1)
    ws = torch.cuda.Stream(priority=0)
    rs = torch.cuda.Stream(priority=0)
    pa = torch.randn(128 * 64, device="cuda", dtype=torch.float16)
    rows = []
    with torch.cuda.stream(ai):
        yl = ymm.bind(grid, *args, poll_every=4, stream=ai, **kw)
        yl.start()
        torch.cuda.synchronize()
        ref = out.clone()
        yl.shared.enable_trace()
        yl.track_start = True
        # load every kernel before the trials: loading a module waits for running
        # kernels, and the watcher runs until the flag is raised after that load
        yl.start()
        w0 = torch.zeros(2, dtype=torch.int64, device="cuda")
        watch_kernel[(1,)](yl.flag, w0, 0, num_warps=1)
        probe_light[(1,)](w0.repeat(2), 1000, num_warps=4)
        probe_heavy[(1,)](w0.repeat(2), pa, 1000, BM=128, BK=64, num_warps=4, num_stages=1)
        torch.cuda.synchronize()
        for frac in fracs:
            k = max(1, int(round(frac * n_sm)))
            freed = smids[:k]
            yl.shared.set_mask(freed)
            for probe in ("light", "heavy"):
                agg = dict(frac=frac, freed_smids=freed, probe=probe, trials=trials,
                           probe_blocks_per_trial=k, probe_on_freed=0, probe_elsewhere=0,
                           probe_sharing_sm_with_ai=0, shrink_us=[], first_exit_us=[],
                           ai_on_freed_after_landing=0, ai_stayed_despite_mask=0,
                           bitwise_equal=[])
                for _ in range(trials):
                    yl.shared.trace.zero_()
                    w_out = torch.zeros(2, dtype=torch.int64, device="cuda")
                    p_out = torch.zeros(3 * k, dtype=torch.int64, device="cuda")
                    out.zero_()
                    torch.cuda.synchronize()
                    with torch.cuda.stream(ws):
                        watch_kernel[(1,)](yl.flag, w_out, 2, num_warps=1)
                    spin_us(200)
                    yl.start()
                    spin_us(1500)                         # the matmul is resident
                    yl.flag.post(2)
                    spin_us(lead_us)
                    with torch.cuda.stream(hi):
                        if probe == "light":
                            probe_light[(k,)](p_out, int(probe_us * 1000), num_warps=4)
                        else:
                            probe_heavy[(k,)](p_out, pa, int(probe_us * 1000), BM=128,
                                              BK=64, num_warps=4, num_stages=1)
                    hi.synchronize()
                    yl.flag.post(0)
                    e = torch.cuda.Event()
                    e.record(yl.flag.side)
                    rs.wait_event(e)
                    rs.wait_event(yl.ev_start)
                    yl.rejoin(k, rs)
                    torch.cuda.synchronize()
                    agg["bitwise_equal"].append(bool(torch.equal(out, ref)))
                    t_land = int(w_out[0].item())
                    tr = yl.shared.read_trace()
                    pr = p_out.view(k, 3).cpu().numpy()
                    fs = set(freed)
                    # AI programs alive on a freed SM when the flag landed
                    alive = [r for r in tr if r[0] in fs and r[1] <= t_land < r[2]]
                    if alive:
                        agg["shrink_us"].append((max(r[2] for r in alive) - t_land) / 1e3)
                        agg["first_exit_us"].append((min(r[2] for r in alive) - t_land) / 1e3)
                    for s_, ts, te in pr:
                        if s_ in fs:
                            agg["probe_on_freed"] += 1
                        else:
                            agg["probe_elsewhere"] += 1
                        if any(r[0] == s_ and r[1] < te and r[2] > ts for r in tr):
                            agg["probe_sharing_sm_with_ai"] += 1
                    # AI programs that ran work on a freed SM between landing and the
                    # end of the probe (should be none: they exit at their first poll)
                    p_end = int(pr[:, 2].max())
                    agg["ai_on_freed_after_landing"] += sum(
                        1 for r in tr if r[0] in fs and r[1] > t_land and r[1] < p_end
                        and r[3] >= 4)
                    agg["ai_stayed_despite_mask"] += sum(1 for r in tr if r[3] & 2)
                agg["shrink_us"] = q(agg["shrink_us"], (50, 99)) if agg["shrink_us"] else None
                agg["first_exit_us"] = (q(agg["first_exit_us"], (50, 99))
                                        if agg["first_exit_us"] else None)
                rows.append(agg)
                print(json.dumps(agg), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "..", "models", "Qwen2.5-1.5B"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    args = ap.parse_args()
    faulthandler.dump_traceback_later(120, repeat=True)   # where a hang is, in the log
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    out = dict(env=env_info())
    n_sm = torch.cuda.get_device_properties(0).multi_processor_count
    smids = sm_ids(n_sm)
    out["sm_count"], out["smids"] = n_sm, smids
    out["smids_contiguous"] = smids == list(range(n_sm))
    print("SMs", n_sm, "ids contiguous:", out["smids_contiguous"], flush=True)
    out["placement"] = placement(smids, n_sm, (0.1, 0.2, 0.3, 0.4), 3 if args.quick else 10)
    out["kernels"] = check_kernels(rng, smids, args.quick)
    if not args.skip_llm:
        out["llm"], out["generation"] = check_llm(args.model, rng, smids, args.quick)
    tag = f"{out['env']['gpu'].replace(' ', '_')}-{time.strftime('%Y%m%d-%H%M%S')}"
    d = os.path.join(HERE, "..", "results", tag)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "partial_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.join(d, "partial_check.json"))


if __name__ == "__main__":
    main()
