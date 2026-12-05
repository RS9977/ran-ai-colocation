"""Throughput overhead, repeated: configurations interleaved over several rounds.

Each round times every configuration (median of 20 runs) in a rotated order; the
report gives, per configuration, the median and the range over rounds of the time
relative to the original kernel measured in the same round.
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from run_stage1 import bench_ms, env_info  # noqa: E402
from run_stage2 import at_problem, mm_problem  # noqa: E402
from yieldmm import YieldMatmul  # noqa: E402
from yieldpass import Yieldable  # noqa: E402
from yieldpass.examples import attn_fwd_kernel, matmul_kernel  # noqa: E402

ROUNDS = 7


def configs(kern, prob, hand=False):
    grid, args, kw, *_ = prob
    yk = Yieldable(kern)
    cfg = {"original": lambda: kern[grid](*args, **kw)}
    for name, poll in (("gen_L1", None), ("gen_k4", 4), ("gen_k16", 16)):
        cfg[name] = yk.bind(grid, *args, poll_every=poll, **kw).start
    if hand:
        a, b = args[0], args[1]
        cfg["cublas"] = lambda: a @ b
        cfg["hand_L1"] = YieldMatmul(a, b, level=1).start
        cfg["hand_k4"] = YieldMatmul(a, b, level=2, poll_every=4).start
        cfg["hand_k16"] = YieldMatmul(a, b, level=2, poll_every=16).start
    return cfg


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    out = dict(env=env_info(), rounds=ROUNDS)
    for name, kern, prob, hand in (
            ("matmul 8192x8192x4096", matmul_kernel, mm_problem(8192, 8192, 4096, seed=3), True),
            ("attention 4x16x4096x64", attn_fwd_kernel, at_problem(4, 16, 4096, seed=3), False)):
        cfg = configs(kern, prob, hand)
        names = list(cfg)
        rel = {n: [] for n in names}
        ms = {n: [] for n in names}
        for r in range(ROUNDS):
            order = names[r % len(names):] + names[:r % len(names)]
            t = {n: bench_ms(cfg[n], 20) for n in order}
            for n in names:
                ms[n].append(t[n])
                rel[n].append(100.0 * (t[n] / t["original"] - 1))
        res = {n: dict(ms_median=float(np.median(ms[n])),
                       pct_vs_original_median=float(np.median(rel[n])),
                       pct_min=float(np.min(rel[n])), pct_max=float(np.max(rel[n])))
               for n in names}
        out[name] = res
        print(name, json.dumps(res), flush=True)
    tag = out["env"]["gpu"].replace(" ", "_") + time.strftime("-%Y%m%d-%H%M%S")
    d = os.path.join(os.path.dirname(__file__), "..", "results", tag)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "overhead_repeat.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.relpath(os.path.join(d, "overhead_repeat.json")))


if __name__ == "__main__":
    main()
