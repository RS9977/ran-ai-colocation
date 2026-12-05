"""Stage 1 measurements for the yieldable matmul.

  1. correctness  : levels 0/1/2 against torch.matmul, with and without repeated yields
  2. overhead     : throughput of cuBLAS vs the persistent kernel at levels 0/1/2
  3. yield latency: host time from "raise flag" to "kernel exited", many trials,
                    against the time a non-yielding kernel would still have run

Writes results/<tag>/stage1.json and prints a summary.  Run on a GPU node only.
"""
import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch
import triton

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from yieldmm import YieldMatmul  # noqa: E402

NS = time.perf_counter_ns


def busy_wait_ns(ns):
    t_end = NS() + ns
    while NS() < t_end:
        pass


def q(x, ps=(50, 90, 99, 99.9)):
    x = np.asarray(x, dtype=float)
    out = {f"p{p}": float(np.percentile(x, p)) for p in ps}
    out.update(min=float(x.min()), max=float(x.max()), mean=float(x.mean()), n=int(x.size))
    return out


def env_info():
    p = torch.cuda.get_device_properties(0)
    try:
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,clocks.max.sm",
                              "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        drv = "n/a"
    return dict(gpu=p.name, sms=p.multi_processor_count, driver_and_max_sm_clock=drv,
                torch=torch.__version__, triton=triton.__version__, cuda=torch.version.cuda,
                python=platform.python_version())


def rand(m, n, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((m, n), device="cuda", dtype=torch.float16, generator=g)


def max_rel_err(c, ref):
    return float((c.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6))


LEVELS = [("L0", dict(level=0)), ("L1", dict(level=1)), ("L1/mapped", dict(level=1, flag="mapped")),
          ("L2/k1", dict(level=2, poll_every=1)), ("L2/k4", dict(level=2, poll_every=4)),
          ("L2/k16", dict(level=2, poll_every=16))]


def test_correctness(sizes, yield_trials):
    out = []
    for (m, n, k) in sizes:
        a, b = rand(m, k, 1), rand(k, n, 2)
        ref = a.float() @ b.float()
        for name, kw in LEVELS:
            ym = YieldMatmul(a, b, **kw)
            ym.start()
            ym.run_to_completion()
            e_plain = max_rel_err(ym.c, ref)
            rec = dict(size=[m, n, k], cfg=name, err_no_yield=e_plain)
            if kw["level"] >= 1:
                errs, ylds = [], []
                for t in range(yield_trials):
                    ym.c.zero_()
                    ym.start()
                    n_y = 0
                    rng = random.Random(t)
                    while True:
                        busy_wait_ns(rng.randint(20_000, 400_000))
                        ym.request_stop()
                        if ym.finished():
                            break
                        n_y += 1
                        ym.resume()
                    errs.append(max_rel_err(ym.c, ref))
                    ylds.append(n_y)
                rec.update(err_with_yields_max=max(errs), yields_per_run=q(ylds, (50,)))
            rec["ok"] = all(v < 2e-2 for kk, v in rec.items() if kk.startswith("err"))
            out.append(rec)
            print("correct", rec, flush=True)
    return out


def bench_ms(fn, reps):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return float(np.median(ts))


def test_overhead(sizes, reps):
    out = []
    for (m, n, k) in sizes:
        a, b = rand(m, k, 3), rand(k, n, 4)
        flop = 2.0 * m * n * k
        rec = dict(size=[m, n, k])
        rec["cublas_ms"] = bench_ms(lambda: a @ b, reps)
        for name, kw in LEVELS:
            ym = YieldMatmul(a, b, **kw)

            def run():
                ym.start()
            rec[f"{name}_ms"] = bench_ms(run, reps)
        rec["tflops"] = {kk[:-3]: flop / (v * 1e-3) / 1e12
                         for kk, v in rec.items() if kk.endswith("_ms")}
        base = rec["L0_ms"]
        rec["overhead_vs_L0_pct"] = {nm: 100.0 * (rec[f"{nm}_ms"] / base - 1) for nm, _ in LEVELS}
        ym = YieldMatmul(a, b, level=0)
        rec["tile_us_est"] = 1e3 * base * ym.programs / ym.n_tiles
        rec["n_tiles"], rec["programs"] = ym.n_tiles, ym.programs
        out.append(rec)
        print("overhead", json.dumps(rec), flush=True)
    return out


def sync_floor_us(trials=300):
    """Host-side cost of synchronize() on an idle stream: subtracted nowhere, reported."""
    torch.cuda.synchronize()
    ts = []
    for _ in range(trials):
        t0 = NS()
        torch.cuda.current_stream().synchronize()
        ts.append((NS() - t0) / 1e3)
    return q(ts)


def test_yield_latency(size, trials, warm_frac=(0.1, 0.8)):
    m, n, k = size
    a, b = rand(m, k, 5), rand(k, n, 6)
    ym0 = YieldMatmul(a, b, level=0)
    full_ms = bench_ms(lambda: ym0.start(), 5)
    rng = random.Random(123)
    res = dict(size=list(size), full_kernel_ms=full_ms)
    for name, kw in LEVELS:
        lat, valid = [], 0
        ym = YieldMatmul(a, b, **kw)
        for _ in range(trials):
            ym.start()
            busy_wait_ns(int(rng.uniform(*warm_frac) * full_ms * 1e6))
            t0 = NS()
            ym.request_stop()
            ym.wait()
            dt = (NS() - t0) / 1e3
            if kw["level"] == 0:   # baseline: the kernel ignores the flag and runs to the end
                lat.append(dt)
            elif int(ym.done.item()) < ym.n_tiles:   # the kernel really was interrupted
                lat.append(dt)
                valid += 1
        key = "remaining_runtime_us" if kw["level"] == 0 else "latency_us"
        res[name] = {key: q(lat) if lat else None, "interrupted": valid, "trials": trials}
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
    res = dict(env=info)
    res["correctness"] = test_correctness(
        [(1024, 1024, 1024), (3000, 5000, 2000)] + ([] if quick else [(4096, 4096, 8192)]),
        yield_trials=3 if quick else 10)
    res["overhead"] = test_overhead([(4096, 4096, 4096)] + ([] if quick else [(8192, 8192, 8192)]),
                                    reps=5 if quick else 20)
    res["sync_floor_us"] = sync_floor_us()
    res["yield_latency"] = [test_yield_latency(s, 30 if quick else 500)
                            for s in ([(8192, 8192, 4096)] if quick else
                                      [(8192, 8192, 4096), (8192, 8192, 16384)])]
    with open(os.path.join(outdir, "stage1.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", os.path.relpath(os.path.join(outdir, "stage1.json")), flush=True)
    all_ok = all(r["ok"] for r in res["correctness"])
    print("CORRECTNESS", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
