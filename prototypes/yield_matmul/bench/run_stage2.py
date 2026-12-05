"""Stage 2: kernels made yieldable automatically by yieldpass.transform.

For two ordinary Triton kernels (tutorial matmul, FlashAttention-style forward):
  1. correctness of the generated kernel against a reference, with and without
     repeated random stops
  2. throughput against the original kernel launched normally (and, for the matmul,
     against the hand-written stage-1 kernel and cuBLAS)
  3. yield latency, host-observed, at random points in the kernel
Writes results/<tag>/stage2.json and the generated sources next to it.
"""
import argparse
import json
import os
import random
import shutil
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from run_stage1 import bench_ms, busy_wait_ns, env_info, q  # noqa: E402
from yieldmm import YieldMatmul  # noqa: E402
from yieldpass import Yieldable  # noqa: E402
from yieldpass.examples import attn_fwd_kernel, matmul_kernel  # noqa: E402

NS = time.perf_counter_ns
POLLS = [("L1", None), ("k4", 4), ("k16", 16)]
MM_CFG = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, GROUP_SIZE_M=8,
              num_warps=8, num_stages=3)
AT_CFG = dict(BLOCK_M=128, BLOCK_N=64, HEAD_DIM=64, num_warps=4, num_stages=3)


def rel_err(c, ref):
    return float((c.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6))


# ---- problem builders: (grid, args, kwargs, out tensor, reference) -------------------
def mm_problem(m, n, k, act="", seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn((m, k), device="cuda", dtype=torch.float16, generator=g)
    b = torch.randn((k, n), device="cuda", dtype=torch.float16, generator=g)
    c = torch.empty((m, n), device="cuda", dtype=torch.float16)
    grid = (triton_cdiv(m, 128) * triton_cdiv(n, 128),)
    args = (a, b, c, m, n, k, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
            c.stride(0), c.stride(1))
    kw = dict(MM_CFG, ACTIVATION=act)

    def ref():
        r = a.float() @ b.float()
        return torch.where(r >= 0, r, 0.01 * r) if act == "leaky_relu" else r
    return grid, args, kw, c, ref, 2.0 * m * n * k


def at_problem(z, h, n_ctx, d=64, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    qq, kk, vv = (torch.randn((z, h, n_ctx, d), device="cuda", dtype=torch.float16, generator=g)
                  for _ in range(3))
    o = torch.empty_like(qq)
    scale = d ** -0.5
    grid = (n_ctx // AT_CFG["BLOCK_M"], z * h)
    args = (qq, kk, vv, o, scale, qq.stride(0), qq.stride(1), qq.stride(2), qq.stride(3),
            h, n_ctx)

    def ref():
        return torch.nn.functional.scaled_dot_product_attention(
            qq.float(), kk.float(), vv.float(), scale=scale)
    return grid, args, dict(AT_CFG), o, ref, 4.0 * z * h * n_ctx * n_ctx * d


def triton_cdiv(a, b):
    return -(-a // b)


def check(yk, problem, poll, stop_trials):
    grid, args, kw, out, ref_fn, _ = problem
    ref = ref_fn()
    yl = yk.bind(grid, *args, poll_every=poll, **kw)
    out.zero_()
    yl.start()
    yl.wait()
    while not yl.finished():
        yl.resume()
    e0 = rel_err(out, ref)
    errs, ylds = [], []
    for t in range(stop_trials):
        out.zero_()
        yl.start()
        rng, n_y = random.Random(t), 0
        while True:
            busy_wait_ns(rng.randint(20_000, 400_000))
            yl.request_stop()
            if yl.finished():
                break
            n_y += 1
            yl.resume()
        errs.append(rel_err(out, ref))
        ylds.append(n_y)
    return dict(err_no_stop=e0, err_with_stops_max=max(errs), stops_p50=q(ylds, (50,))["p50"],
                ok=bool(max([e0] + errs) < 2e-2))


def overhead(name, yk, orig, problem, reps, extra=None):
    grid, args, kw, out, _, flop = problem
    rec = dict(kernel=name)
    rec["original_ms"] = bench_ms(lambda: orig[grid](*args, **kw), reps)
    for pname, poll in POLLS:
        yl = yk.bind(grid, *args, poll_every=poll, **kw)
        rec[f"gen_{pname}_ms"] = bench_ms(yl.start, reps)
    for k, fn in (extra or {}).items():
        rec[f"{k}_ms"] = bench_ms(fn, reps)
    rec["tflops"] = {k[:-3]: flop / (v * 1e-3) / 1e12 for k, v in rec.items() if k.endswith("_ms")}
    rec["vs_original_pct"] = {k[:-3]: 100.0 * (v / rec["original_ms"] - 1)
                              for k, v in rec.items() if k.endswith("_ms")}
    print("overhead", json.dumps(rec), flush=True)
    return rec


def latency(yk, problem, trials, hand=None):
    grid, args, kw, *_ = problem
    yl0 = yk.bind(grid, *args, poll_every=None, **kw)
    full_ms = bench_ms(yl0.start, 5)
    rng = random.Random(7)
    res = dict(full_kernel_ms=full_ms)
    cands = [(f"gen_{n}", (lambda p=p: yk.bind(grid, *args, poll_every=p, **kw)))
             for n, p in POLLS]
    if hand:
        cands += hand
    for name, make in cands:
        yl = make()
        lat = []
        for _ in range(trials):
            yl.start()
            busy_wait_ns(int(rng.uniform(0.1, 0.8) * full_ms * 1e6))
            t0 = NS()
            yl.request_stop()
            yl.wait()
            dt = (NS() - t0) / 1e3
            if int(yl.done.item()) < yl.n_tiles:
                lat.append(dt)
        res[name] = dict(latency_us=q(lat) if lat else None, interrupted=len(lat), trials=trials)
        print("yield", name, json.dumps(res[name]), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    info = env_info()
    tag = args.tag or (info["gpu"].replace(" ", "_") + time.strftime("-%Y%m%d-%H%M%S"))
    outdir = os.path.join(os.path.dirname(__file__), "..", "results", tag)
    os.makedirs(outdir, exist_ok=True)
    print("env", info, flush=True)
    quick = args.quick
    res = dict(env=info, mm_cfg=MM_CFG, attn_cfg=AT_CFG)
    ymm, yat = Yieldable(matmul_kernel), Yieldable(attn_fwd_kernel)
    res["pass_info"] = dict(matmul=ymm.info, attention=yat.info)
    for yk, fname in ((ymm, "generated_matmul"), (yat, "generated_attention")):
        # saved as .py.txt: generated artifacts, not repository source (not linted)
        shutil.copy(yk.path, os.path.join(outdir, fname + ".py.txt"))
        shutil.copy(yk.path_l1, os.path.join(outdir, fname + "_L1.py.txt"))
    trials = 2 if quick else 6
    res["correctness"] = []
    mm_sizes = [(1024, 1024, 1024), (3000, 5000, 2000)] + ([] if quick else [(4096, 4096, 8192)])
    for size in mm_sizes:
        for act in ("", "leaky_relu"):
            for pname, poll in POLLS:
                r = check(ymm, mm_problem(*size, act=act), poll, trials)
                r.update(kernel="matmul", size=list(size), activation=act, poll=pname)
                res["correctness"].append(r)
                print("correct", r, flush=True)
    for z, h, n_ctx in [(1, 4, 1024)] + ([] if quick else [(2, 8, 4096)]):
        for pname, poll in POLLS:
            r = check(yat, at_problem(z, h, n_ctx), poll, trials)
            r.update(kernel="attention", size=[z, h, n_ctx, 64], poll=pname)
            res["correctness"].append(r)
            print("correct", r, flush=True)
    reps = 5 if quick else 20
    mmp = mm_problem(8192, 8192, 4096, seed=3)
    a, b = mmp[1][0], mmp[1][1]
    hand4 = YieldMatmul(a, b, level=2, poll_every=4)
    hand1 = YieldMatmul(a, b, level=1)
    res["overhead"] = [
        overhead("matmul 8192x8192x4096", ymm, matmul_kernel, mmp, reps,
                 extra=dict(cublas=lambda: a @ b, hand_L1=hand1.start, hand_k4=hand4.start)),
        overhead("attention 4x16x4096x64", yat, attn_fwd_kernel, at_problem(4, 16, 4096, seed=3),
                 reps)]
    n_lat = 30 if quick else 300
    res["latency"] = dict(
        matmul=latency(ymm, mmp, n_lat, hand=[("hand_k4", lambda: hand4),
                                              ("hand_L1", lambda: hand1)]),
        attention=latency(yat, at_problem(4, 16, 4096, seed=3), n_lat))
    with open(os.path.join(outdir, "stage2.json"), "w") as f:
        json.dump(res, f, indent=1)
    ok = all(r["ok"] for r in res["correctness"])
    print("wrote", os.path.relpath(os.path.join(outdir, "stage2.json")), flush=True)
    print("CORRECTNESS", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
