"""Child process of mode naive_xproc: an unrelated AI process free-running on the same GPU.

Protocol: prints READY once the tenant is built and warm; free-runs the top rung at depth 2 with
event polling (no sleeping); on SIGTERM prints one JSON line
{"chunks", "elapsed_s", "work_units", "rung"} and exits.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from collections import deque

_STOP = False


def _on_term(signum, frame):
    global _STOP
    _STOP = True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m slotguard.xproc")
    ap.add_argument("--tenant", default="matmul", choices=["matmul"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--core", type=int, default=None)
    ap.add_argument("--device", default="cuda", help=argparse.SUPPRESS)
    ap.add_argument("--max-chunks", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, _on_term)
    if a.core is not None and hasattr(os, "sched_setaffinity"):
        try:
            cpus = os.sched_getaffinity(0)
            os.sched_setaffinity(0, {a.core if a.core in cpus else max(cpus)})
        except OSError:
            pass
    import torch

    from .config import load_config
    from .tenants import build_tenant
    cfg = load_config(a.config)
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    gpu = a.device != "cpu"
    if gpu:  # GPU-only: not exercised in CI
        from .backend_torch import require_cuda
        require_cuda()
        total = torch.cuda.mem_get_info()[1]
        torch.cuda.set_per_process_memory_fraction(min(1.0, 0.5 * 2 ** 30 / total))
    tenant = build_tenant(a.tenant, cfg, device=a.device, capture=gpu)
    top = len(tenant.rungs) - 1
    stream = torch.cuda.Stream() if gpu else None
    if gpu:  # GPU-only: not exercised in CI
        torch.cuda.set_stream(stream)
        for _ in range(3):
            tenant.launch(top)
        torch.cuda.synchronize()
        events = [torch.cuda.Event() for _ in range(4)]
    print("READY", flush=True)
    out: deque = deque()
    n_done = 0
    k = 0
    t0 = time.perf_counter()
    while not _STOP and (a.max_chunks is None or n_done < a.max_chunks):
        if len(out) < 2:
            tenant.launch(top)
            if gpu:
                e = events[k % 4]
                e.record(stream)
                stream.query()
                out.append(e)
                k += 1
            else:
                n_done += 1
        if out and out[0].query():
            out.popleft()
            n_done += 1
    if gpu:
        torch.cuda.synchronize()
        n_done += len(out)
    elapsed = time.perf_counter() - t0
    print(json.dumps({"chunks": n_done, "elapsed_s": elapsed,
                      "work_units": n_done * tenant.work_units(top), "rung": tenant.rungs[top]}),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
