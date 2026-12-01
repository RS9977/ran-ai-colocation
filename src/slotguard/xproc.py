"""Child process of mode naive_xproc: an unrelated AI process free-running on the same GPU.

Protocol (version 2): prints READY once the tenant is built and warm; free-runs the top rung at
depth 2 with event polling (no sleeping). Every output line after READY is one JSON object
{"chunks", "elapsed_s", "work_units", "rung", "final"}; `chunks` counts completed chunks only.
When a chunk completes and at least `--report-s` seconds have passed since the last line, a
progress line (`"final": false`) is written. On SIGTERM or SIGINT, when `--max-chunks` is reached,
or when the parent process has gone (orphan), the loop stops and the final line
(`"final": true`) is written and flushed before any synchronize, so a stop that hangs in the GPU
driver still leaves a result in the pipe.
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


def _on_stop(signum, frame):
    global _STOP
    _STOP = True


def _emit(obj: dict) -> bool:
    """Write one JSON line and flush. A closed pipe (the parent has gone) stops the loop."""
    global _STOP
    try:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()
        return True
    except (BrokenPipeError, OSError, ValueError):
        _STOP = True
        try:      # no second BrokenPipeError when the interpreter flushes stdout at exit
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
        except (OSError, ValueError):
            pass
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m slotguard.xproc")
    ap.add_argument("--tenant", default="matmul", choices=["matmul"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--core", type=int, default=None)
    ap.add_argument("--device", default="cuda", help=argparse.SUPPRESS)
    ap.add_argument("--max-chunks", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--report-s", type=float, default=1.0, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, _on_stop)
    signal.signal(signal.SIGINT, _on_stop)
    ppid0 = os.getppid()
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
    unit = tenant.work_units(top)
    rung = tenant.rungs[top]
    stream = torch.cuda.Stream() if gpu else None
    if gpu:  # GPU-only: not exercised in CI
        torch.cuda.set_stream(stream)
        for _ in range(3):
            tenant.launch(top)
        torch.cuda.synchronize()
        events = [torch.cuda.Event() for _ in range(4)]
    if not _emit_ready():
        return 0
    out: deque = deque()
    n_done = 0
    k = 0
    report_s = float(a.report_s)
    t0 = time.perf_counter()
    t_last = t0

    def line(elapsed: float, final: bool) -> dict:
        return {"chunks": n_done, "elapsed_s": elapsed, "work_units": n_done * unit,
                "rung": rung, "final": final}

    while not _STOP and (a.max_chunks is None or n_done < a.max_chunks):
        completed = False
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
                completed = True
        if out and out[0].query():
            out.popleft()
            n_done += 1
            completed = True
        if completed:            # the clock is read only here, never in the polling spin
            now = time.perf_counter()
            if now - t_last >= report_s:
                t_last = now
                if os.getppid() != ppid0:      # the parent has gone: stop (orphan)
                    break
                _emit(line(now - t0, False))
    elapsed = time.perf_counter() - t0
    _emit(line(elapsed, True))     # before any synchronize: a hung driver cannot hold it back
    if gpu:  # GPU-only: not exercised in CI
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
    return 0


def _emit_ready() -> bool:
    global _STOP
    try:
        print("READY", flush=True)
        return True
    except (BrokenPipeError, OSError, ValueError):
        _STOP = True
        return False


if __name__ == "__main__":
    sys.exit(main())
