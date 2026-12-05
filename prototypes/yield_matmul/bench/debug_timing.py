"""Debug: where does level-2 time go?  Times full runs and single stop/resume cycles."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from yieldmm import YieldMatmul  # noqa: E402


def ev_ms(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e))
    return sorted(out)[len(out) // 2]


for (m, n, k) in [(1024, 1024, 1024), (4096, 4096, 4096)]:
    a = torch.randn((m, k), device="cuda", dtype=torch.float16)
    b = torch.randn((k, n), device="cuda", dtype=torch.float16)
    print(f"size {m}x{n}x{k}  cublas {ev_ms(lambda: a @ b):.3f} ms", flush=True)
    for lvl, pe, fk in [(0, 1, "device"), (1, 1, "mapped"), (1, 1, "device"), (2, 1, "device"),
                        (2, 4, "device"), (2, 16, "device")]:
        ym = YieldMatmul(a, b, level=lvl, poll_every=pe, flag=fk)
        full = ev_ms(ym.start)
        # one cycle: launch with the flag already set (cost of an empty launch)
        ym.start()
        ym.wait()
        ym.request_stop()
        t0 = time.perf_counter_ns()
        ym._launch()
        ym.wait()
        empty_us = (time.perf_counter_ns() - t0) / 1e3
        # stop after ~100 us, report progress
        ym.start()
        t_end = time.perf_counter_ns() + 100_000
        while time.perf_counter_ns() < t_end:
            pass
        ym.request_stop()
        ym.wait()
        prog = int(ym.done.item()), int((ym.redo >= 0).sum()), int(ym.redo_k.sum())
        print(f"  L{lvl}/k{pe} {fk}: full {full:.3f} ms  empty-launch {empty_us:.0f} us  "
              f"after 100us stop: done {prog[0]} parked {prog[1]} sum_chunks {prog[2]}",
              flush=True)
