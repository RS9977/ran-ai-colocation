"""Stage 1b: a periodic slot kernel co-located with an AI matmul.

A host loop releases a slot every T microseconds (a CUDA graph of FFTs and small
matmuls, standing in for one RAN slot) on a high-priority stream, and measures its
response time (release -> completion, host-observed).  The AI tenant is managed in
one of these ways:

  alone        no AI (the slot's own floor)
  free         cuBLAS matmuls queued back-to-back on a low-priority stream
  chunk_gate   a simplified SlotGuard gate: after the slot completes, launch the
               largest cuBLAS chunk whose offline bound (p99.9 x 1.25) still ends
               before the next release; one chunk in flight at a time
  yield_L1     the yieldable matmul, stopped `lead` us before each release and
               resumed after the slot completes; polls between tiles
  yield_L2k4   the same, polling every 4 k-steps (shorter lead)

AI throughput is reported in TFLOPS and relative to cuBLAS running alone.
Writes results/<tag>/stage1b.json.  Run on a GPU node only.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from run_stage1 import env_info, q  # noqa: E402
from yieldmm import YieldMatmul  # noqa: E402

NS = time.perf_counter_ns
AI_M, AI_N, AI_K = 8192, 8192, 4096
AI_FLOP = 2.0 * AI_M * AI_N * AI_K


def spin_until(t_ns):
    while NS() < t_ns:
        pass


def wait_event(ev):
    while not ev.query():
        pass


class Slot:
    """One slot's work captured as a CUDA graph, scaled to a target duration."""

    def __init__(self, target_us, stream):
        self.stream = stream
        self.x = torch.randn(14, 4096, device="cuda", dtype=torch.complex64)
        self.w = torch.randn(4096, 256, device="cuda", dtype=torch.float16)
        reps = 1
        while True:
            g = self._capture(reps)
            us = self._time(g)
            if us >= target_us or reps >= 512:
                break
            reps = max(reps + 1, int(reps * target_us / max(us, 1.0)))
        self.graph, self.reps, self.alone_us = g, reps, us
        self.ev = torch.cuda.Event()

    def _capture(self, reps):
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            for _ in range(3):
                self._work(reps)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            self.out = self._work(reps)
        return g

    def _work(self, reps):
        y = None
        for _ in range(reps):
            f = torch.fft.fft(self.x, dim=1)
            y = f.real.to(torch.float16) @ self.w
        return y

    def _time(self, g):
        ts = []
        for _ in range(50):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(self.stream):
                s.record()
                g.replay()
                e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e) * 1e3)
        return float(np.median(ts))

    def launch(self):
        with torch.cuda.stream(self.stream):
            self.graph.replay()
            self.ev.record()

    def after(self, r=None, t_done=None):
        """Host work between slots (none here; a real PHY slot checks and sets up)."""

    def stats(self):
        return dict(slot_kind="synthetic", reps=self.reps)


def ai_alone_tflops(a, b, seconds=2.0):
    torch.cuda.synchronize()
    n, t0 = 0, NS()
    while NS() - t0 < seconds * 1e9:
        a @ b
        n += 1
        if n % 4 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return n * AI_FLOP / ((NS() - t0) / 1e9) / 1e12


def calibrate_chunks(b, ai_stream, rows=(256, 512, 1024, 2048), reps=300):
    """Offline bound per chunk size: p99.9 of alone duration x 1.25 (as in SlotGuard)."""
    chunks = []
    for r in rows:
        a = torch.randn(r, AI_K, device="cuda", dtype=torch.float16)
        with torch.cuda.stream(ai_stream):
            for _ in range(30):
                a @ b
        ai_stream.synchronize()
        ts = []
        for _ in range(reps):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(ai_stream):
                s.record()
                a @ b
                e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e) * 1e3)
        w = float(np.percentile(ts, 99.9)) * 1.25
        chunks.append(dict(rows=r, a=a, w_hat_us=w, p50_us=float(np.median(ts)),
                           flop=2.0 * r * AI_N * AI_K))
    return chunks


def run_condition(cond, slot, n_slots, period_us, *, a, b, ai_stream, chunks=None,
                  lead_us=0.0, guard_us=20.0):
    T = int(period_us * 1000)
    resp, late_starts, yield_lat = [], 0, []
    ai_flop, overruns, ai_busy_ns = 0.0, 0, 0
    ev_ai = torch.cuda.Event()
    ym = None
    inflight = []
    if cond.startswith("yield"):
        lvl, pe = (1, 4) if cond == "yield_L1" else (2, 4)
        ym = YieldMatmul(a, b, level=lvl, poll_every=pe, stream=ai_stream)
        ym.start()
        with torch.cuda.stream(ai_stream):
            ev_ai.record()
        last_done = 0
        t_resume = NS()
    t0 = NS() + 5_000_000
    if cond == "free":
        for _ in range(2):
            with torch.cuda.stream(ai_stream):
                a @ b
                e = torch.cuda.Event()
                e.record()
            inflight.append(e)
    k, launched, skipped = 0, 0, 0
    while launched < n_slots:
        r = t0 + k * T
        if ym is not None:
            spin_until(r - int(lead_us * 1000))
            t_req = NS()
            ym.request_stop()
            wait_event(ev_ai)
            ym.flag.sync()
            t_y = NS()
            yield_lat.append((t_y - t_req) / 1e3)
            ai_busy_ns += t_y - t_resume
            if t_y > r:
                late_starts += 1
        elif cond == "free":
            while inflight and inflight[0].query():
                inflight.pop(0)
                ai_flop += AI_FLOP
                with torch.cuda.stream(ai_stream):
                    a @ b
                    e = torch.cuda.Event()
                    e.record()
                inflight.append(e)
        spin_until(r)
        slot.launch()
        wait_event(slot.ev)
        t_done = NS()
        resp.append((t_done - r) / 1e3)
        launched += 1
        k_next = max(k + 1, -(-(t_done - t0) // T))   # first release not yet passed
        skipped += k_next - k - 1
        k = k_next
        if ym is not None:
            d = int(ym.done.item())
            ai_flop += (d - last_done) * 2.0 * ym.cfg["BM"] * ym.cfg["BN"] * AI_K
            last_done = d
            if d >= ym.n_tiles:
                ym.start()
                last_done = 0
            else:
                ym.resume()
            with torch.cuda.stream(ai_stream):
                ev_ai.record()
            t_resume = NS()
        elif cond == "chunk_gate":
            nxt = r + T
            while True:
                now = NS()
                fit = [c for c in chunks
                       if now + (c["w_hat_us"] + guard_us) * 1000 <= nxt]
                if not fit:
                    break
                c = fit[-1]
                with torch.cuda.stream(ai_stream):
                    c["a"] @ b
                    ev_ai.record()
                wait_event(ev_ai)
                if NS() > nxt:
                    overruns += 1
                ai_flop += c["flop"]
        elif cond == "free":
            while inflight and inflight[0].query():
                inflight.pop(0)
                ai_flop += AI_FLOP
                with torch.cuda.stream(ai_stream):
                    a @ b
                    e = torch.cuda.Event()
                    e.record()
                inflight.append(e)
    t_end = NS()
    torch.cuda.synchronize()
    dur_s = (t_end - t0) / 1e9
    resp = np.asarray(resp)
    out = dict(cond=cond, period_us=period_us, n=n_slots, lead_us=lead_us,
               response_us=q(resp, (50, 99, 99.9)),
               miss_at_T=int((resp > period_us).sum()),
               skipped_releases=int(skipped),
               ai_tflops=ai_flop / dur_s / 1e12)
    if ym is not None:
        out.update(yield_us=q(yield_lat, (50, 99, 99.9)), slot_started_late=late_starts,
                   ai_window_frac=ai_busy_ns / (t_end - t0),
                   ai_tflops_while_running=ai_flop / max(ai_busy_ns, 1) * 1e9 / 1e12)
    if cond == "chunk_gate":
        out.update(chunk_overran_release=overruns)
    return out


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
    hi = torch.cuda.Stream(priority=-1)
    lo = torch.cuda.Stream(priority=0)
    a = torch.randn(AI_M, AI_K, device="cuda", dtype=torch.float16)
    b = torch.randn(AI_K, AI_N, device="cuda", dtype=torch.float16)
    res = dict(env=info, ai_shape=[AI_M, AI_N, AI_K])
    res["ai_alone_tflops_cublas"] = ai_alone_tflops(a, b)
    ym = YieldMatmul(a, b, level=2, poll_every=4, stream=lo)
    ym.start()
    ym.wait()
    t_a = NS()
    for _ in range(10):
        ym.start()
        ym.wait()
    res["ai_alone_tflops_yield_L2k4"] = 10 * AI_FLOP / ((NS() - t_a) / 1e9) / 1e12
    print("ai alone", res["ai_alone_tflops_cublas"], res["ai_alone_tflops_yield_L2k4"], flush=True)
    chunks = calibrate_chunks(b, lo)
    res["chunks"] = [{k: v for k, v in c.items() if k != "a"} for c in chunks]
    print("chunks", res["chunks"], flush=True)
    n = 2000 if args.quick else 20000
    plans = [(1000.0, 200.0), (500.0, 100.0)]
    res["runs"] = []
    for period_us, slot_us in plans:
        slot = Slot(slot_us, hi)
        print(f"period {period_us} us: slot reps {slot.reps}, alone {slot.alone_us:.1f} us",
              flush=True)
        for cond, lead in [("alone", 0), ("free", 0), ("chunk_gate", 0),
                           ("yield_L1", 250), ("yield_L2k4", 80)]:
            r = run_condition(cond, slot, n, period_us, a=a, b=b, ai_stream=lo,
                              chunks=chunks, lead_us=lead)
            r["slot_alone_graph_us"] = slot.alone_us
            r["ai_frac_of_cublas_alone"] = r["ai_tflops"] / res["ai_alone_tflops_cublas"]
            res["runs"].append(r)
            print("run", json.dumps(r), flush=True)
    with open(os.path.join(outdir, "stage1b.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", os.path.relpath(os.path.join(outdir, "stage1b.json")), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
