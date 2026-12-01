"""PyTorch backends: TorchBackend (CUDA, the real thing) and EagerCpuBackend (CPU tests only).

Every function that touches torch.cuda is marked "GPU-only: not exercised in CI". Such code was
written without access to a GPU and is unverified until the staged run plan has been executed.
No torch.cuda call happens at import time.
"""

from __future__ import annotations

import gc
import time

import torch

from .errors import BlockingCheckFailed, GpuUnavailable

__all__ = ["GpuUnavailable", "require_cuda", "make_streams", "setup_process", "TorchBackend",
           "EagerCpuBackend", "guarded_build", "free_cuda_cache"]


def cuda_message() -> str:
    return (f"CUDA is not available to PyTorch (torch {torch.__version__}, built for CUDA "
            f"{torch.version.cuda or 'none'}). On WSL2 check that 'nvidia-smi' works inside WSL "
            f"and "
            f"that a CUDA build of PyTorch is installed. You can still run: pytest -m \"not gpu\"; "
            f"slotguard sim.")


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise GpuUnavailable(cuda_message())


def _stream(priority: int):
    # GPU-only: not exercised in CI
    return torch.cuda.Stream(priority=priority)


def make_streams(ran_priority: int, ai_priority: int):
    """Two distinct non-default pool streams. Falls back to milder priorities and reports it."""
    # GPU-only: not exercised in CI
    info = {"requested": [ran_priority, ai_priority], "fallbacks": []}
    s_ran = None
    for p in dict.fromkeys([ran_priority, -1 if ran_priority < -1 else ran_priority, 0]):
        try:
            s_ran = _stream(p)
            break
        except (RuntimeError, ValueError) as e:
            info["fallbacks"].append(f"Stream(priority={p}) failed: {e}")
    if s_ran is None:
        raise BlockingCheckFailed("could not create the RAN stream: "
                                  + "; ".join(info["fallbacks"]))
    default = torch.cuda.default_stream().cuda_stream
    s_ai = None
    for _ in range(8):
        cand = _stream(ai_priority)
        if cand.cuda_stream not in (s_ran.cuda_stream, default):
            s_ai = cand
            break
        info["fallbacks"].append("AI stream equal to RAN or default stream; requested another")
    if s_ai is None or s_ran.cuda_stream == default:
        raise BlockingCheckFailed("could not obtain two distinct non-default CUDA streams")
    info["obtained"] = [getattr(s_ran, "priority", None), getattr(s_ai, "priority", None)]
    if info["obtained"][0] != ran_priority:
        print(f"note: RAN stream priority {ran_priority} not obtained; got {info['obtained'][0]} "
              f"(recorded in meta.json)")
    return s_ran, s_ai, info


def setup_process(cfg) -> dict:
    """Threads, autograd off, free-memory check, allocator cap. Call before any allocation."""
    # GPU-only: not exercised in CI
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    free, total = torch.cuda.mem_get_info()
    # Memory this process already holds in PyTorch's allocator is not "someone else's": count it
    # as available, so that a second session in one process (pytest -m gpu) is not refused.
    free += torch.cuda.memory_reserved()
    need = cfg.memory.min_free_gib * 2 ** 30
    if free < need:
        raise BlockingCheckFailed(
            f"only {free / 2**30:.2f} GiB of GPU memory free, {cfg.memory.min_free_gib} GiB "
            f"needed. "
            f"Close GPU applications (lowering memory.min_free_gib is NOT advised: under WDDM an "
            f"over-allocation spills to shared memory and looks like interference).")
    frac = min(1.0, cfg.memory.cap_gib * 2 ** 30 / total)
    torch.cuda.set_per_process_memory_fraction(frac)
    return {"free_gib": free / 2 ** 30, "total_gib": total / 2 ** 30, "fraction": frac,
            "note": "the cap covers PyTorch's allocator only, not the CUDA context or cuFFT plans"}


def free_cuda_cache() -> None:
    # GPU-only: not exercised in CI
    torch.cuda.synchronize()
    gc.collect()               # a dropped RAN pipeline is a reference cycle; collect it first
    torch.cuda.empty_cache()


def guarded_build(fn, what: str, cfg, cpu: bool):
    """Run a build step; turn an out-of-memory error into a blocking check with numbers."""
    if cpu:
        return fn()
    try:
        return fn()
    except torch.cuda.OutOfMemoryError as e:  # GPU-only: not exercised in CI
        raise BlockingCheckFailed(
            f"out of GPU memory while building {what}: allocated "
            f"{torch.cuda.memory_allocated() / 2**20:.0f} MB, reserved "
            f"{torch.cuda.memory_reserved() / 2**20:.0f} MB, cap {cfg.memory.cap_gib} GiB: {e}"
        ) from None
    except RuntimeError as e:  # GPU-only: not exercised in CI
        raise BlockingCheckFailed(
            f"building {what} failed: {e}. If CUDA graph capture of the RAN slot failed, STOP: "
            f"eager launch cannot meet the period (run 'slotguard probe' for the per-stage report)"
        ) from None


class TorchBackend:
    """Two pool streams, pre-recorded event rings, a flush (stream.query) after every launch."""

    def __init__(self, ran, tenant, *, ran_priority: int, ai_priority: int, flush: bool = True,
                 ring: int = 64, max_backlog: int = 8, depth: int = 2, streams=None,
                 filler=None) -> None:
        # GPU-only: not exercised in CI
        # `streams` = a (s_ran, s_ai, info) triple from make_streams, reused across backends: every
        # new stream that runs cuBLAS costs a workspace (about 8 MiB) that is never freed,
        # and the per-priority stream pool wraps around after 32 requests.
        assert ring > max_backlog + depth, "event ring must exceed max_backlog + depth"
        self.ran, self.tenant, self.ring, self.flush = ran, tenant, ring, flush
        self.n_rungs = len(tenant.rungs) if tenant is not None else 0
        self.filler = filler          # keep-alive: launch_ai(n_rungs) issues it (opt-in)
        self.s_ran, self.s_ai, self.streams_info = (
            streams if streams is not None else make_streams(ran_priority, ai_priority))
        ev = torch.cuda.Event
        self._e0 = [ev(enable_timing=True) for _ in range(ring)]
        self._e1 = [ev(enable_timing=True) for _ in range(ring)]
        self._ea = [ev(enable_timing=True) for _ in range(ring)]
        for e in self._e0 + self._e1:          # record once: a never-recorded event reads as done
            e.record(self.s_ran)
        for e in self._ea:
            e.record(self.s_ai)
        torch.cuda.synchronize()
        self._q = [e.query for e in self._e1 + self._ea]
        self._q0 = [e.query for e in self._e0]
        self._graphs = ran.graphs if ran is not None else []
        self._ri = 0
        self._ai = 0
        self._set = torch.cuda.set_stream
        self._default = torch.cuda.default_stream()

    def launch_ran(self, level: int) -> int:
        # GPU-only: not exercised in CI
        i = self._ri
        self._ri = (i + 1) % self.ring
        s = self.s_ran
        self._set(s)
        self._e0[i].record(s)
        self._graphs[level].replay()
        self._e1[i].record(s)
        if self.flush:
            s.query()
        return i

    def launch_ai(self, rung_idx: int) -> int:
        # GPU-only: not exercised in CI
        j = self._ai
        self._ai = (j + 1) % self.ring
        s = self.s_ai
        self._set(s)
        if rung_idx == self.n_rungs:
            self.filler.launch()
        else:
            self.tenant.launch(rung_idx)
        self._ea[j].record(s)
        if self.flush:
            s.query()
        return self.ring + j

    def done(self, h: int) -> bool:
        # GPU-only: not exercised in CI
        return self._q[h]()

    def started(self, h: int) -> bool:
        """The RAN stream has reached slot h (its start event is complete). RAN handles only."""
        # GPU-only: not exercised in CI
        return self._q0[h]()

    def gpu_span_us(self, h: int) -> float:
        # GPU-only: not exercised in CI
        return self._e0[h].elapsed_time(self._e1[h]) * 1000.0

    def drain(self) -> None:
        # GPU-only: not exercised in CI
        self.s_ran.synchronize()
        self.s_ai.synchronize()
        # Leave the default stream current: code between blocks (verify, builds, captures) must
        # not run, or allocate, on a timed stream.
        self._set(self._default)

    def warm_up(self, n: int = 50) -> None:
        """Replay every graph and launch every rung on ITS stream; use events and elapsed_time."""
        # GPU-only: not exercised in CI
        for level in range(len(self._graphs)):
            if self._graphs[level] is None:
                continue
            for _ in range(n):
                self.launch_ran(level)
        h = None
        for idx in range(self.n_rungs):
            for _ in range(3):
                h = self.launch_ai(idx)
        if self.filler is not None:
            for _ in range(3):
                h = self.launch_ai(self.n_rungs)
        torch.cuda.synchronize()
        if self._graphs and self._graphs[0] is not None:
            hr = self.launch_ran(0)
            self.drain()
            self.done(hr)
            self.gpu_span_us(hr)
        if h is not None:
            self.done(h)
        self._set(self._default)


class EagerCpuBackend:
    """Synchronous CPU execution of the real RAN and tenant code. Timings mean nothing."""

    def __init__(self, ran, tenant, filler=None) -> None:
        self.ran, self.tenant, self.filler = ran, tenant, filler
        self.n_rungs = len(tenant.rungs) if tenant is not None else 0
        self._spans: list[float] = []

    def launch_ran(self, level: int) -> int:
        t = time.perf_counter_ns()
        self.ran.run_eager(level)
        self._spans.append((time.perf_counter_ns() - t) / 1000.0)
        return len(self._spans) - 1

    def launch_ai(self, rung_idx: int) -> int:
        if rung_idx == self.n_rungs:
            self.filler.launch()
        else:
            self.tenant.launch(rung_idx)
        return -1

    def done(self, h: int) -> bool:
        return True

    def started(self, h: int) -> bool:
        return True

    def gpu_span_us(self, h: int) -> float:
        return self._spans[h] if h >= 0 else float("nan")

    def drain(self) -> None:
        pass
