"""Debug: stop a long matmul part-way, inspect state, resume, check every tile."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from yieldmm import YieldMatmul  # noqa: E402

level = int(sys.argv[1])
m = n = 4096
k = 16384
g = torch.Generator(device="cuda").manual_seed(0)
a = torch.randn((m, k), device="cuda", dtype=torch.float16, generator=g)
b = torch.randn((k, n), device="cuda", dtype=torch.float16, generator=g)
ref = a.float() @ b.float()
ym = YieldMatmul(a, b, level=level, poll_every=int(sys.argv[2]) if len(sys.argv) > 2 else 4)
for delay_us in (50, 300, 1000, 3000):
    ym.c.fill_(float("nan"))
    torch.cuda.synchronize()
    ym.start()
    t_end = time.perf_counter_ns() + delay_us * 1000
    while time.perf_counter_ns() < t_end:
        pass
    ym.request_stop()
    try:
        ym.wait()
    except Exception as e:  # report and stop
        print("level", level, "delay", delay_us, "ERROR at wait after stop:", repr(e)[:200])
        sys.exit(1)
    d, cnt = int(ym.done.item()), int(ym.counter.item())
    redo = ym.redo.tolist()
    print("level", level, "delay", delay_us, "after stop: done", d, "/", ym.n_tiles,
          "counter", cnt, "parked", sum(r >= 0 for r in redo))
    resumes = 0
    while not ym.finished():
        ym.resume()
        resumes += 1
    c = ym.c.float()
    bad = ~torch.isclose(c, ref, rtol=2e-2, atol=0.5)
    tiles = bad.view(m // 128, 128, n // 128, 128).any(3).any(1)
    err = float((c - ref).abs().nan_to_num(1e9).max())
    print("   after resume x", resumes, ": done", int(ym.done.item()),
          "bad tiles", int(tiles.sum()), "nan", int(torch.isnan(c).sum()), "max abs err", err)
