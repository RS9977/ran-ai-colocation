"""`slotguard probe`: capability and timing checks P1 to P10. Each output line is self-contained."""

from __future__ import annotations

import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from .calibrate import ENV_CHECKLIST, alone_stats, assess, select_preset, timing_ladder
from .config import load_config

SKIP_NO_CUDA = "SKIP (no CUDA device)"


@dataclass
class CheckResult:
    status: str
    summary: str
    action: str = ""
    data: dict = field(default_factory=dict)


def _f(v, f="{:.1f}") -> str:
    return "n/a" if v is None else f.format(v)


def _pcts(ns: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(ns, 50)) / 1000, float(np.percentile(ns, 99.9)) / 1000


def _cost(fn, n: int = 100_000) -> np.ndarray:
    pc = time.perf_counter_ns
    out = np.empty(n, np.int64)
    for i in range(n):
        t = pc()
        fn()
        out[i] = pc() - t
    return out


def _nvidia_smi(args, exe="nvidia-smi", timeout=10):
    try:
        p = subprocess.run([exe] + args, capture_output=True, text=True, errors="replace",
                           timeout=timeout)
        return p.returncode, p.stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return -1, str(e)


def p1_env(cfg, cuda: bool) -> CheckResult:
    rc, drv = _nvidia_smi(["--query-gpu=driver_version", "--format=csv,noheader"])
    data = {"python": platform.python_version(), "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "driver": drv if rc == 0 else None}
    if not cuda:
        return CheckResult("WARN", f"versions only: python {data['python']}, torch {data['torch']}"
                           f" (CUDA {data['torch_cuda']}); device checks skipped (no CUDA device)",
                           "run without --dry-run on the GPU machine", data)
    # GPU-only: not exercised in CI
    from .backend_torch import make_streams
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    data.update(device=torch.cuda.get_device_name(0), sm_count=p.multi_processor_count,
                free_gib=free / 2 ** 30, total_gib=total / 2 ** 30)
    hi, lo, info = make_streams(-3, 0)
    f1, f2, info0 = make_streams(0, 0)
    data["prio_obtained"] = info["obtained"]
    handles = {hi.cuda_stream, lo.cuda_stream, torch.cuda.default_stream().cuda_stream}
    torch.cuda.set_stream(hi)
    rt = torch.cuda.current_stream().cuda_stream == hi.cuda_stream
    torch.cuda.set_stream(torch.cuda.default_stream())
    problems = []
    if free < cfg.memory.min_free_gib * 2 ** 30:
        problems.append(f"free memory {free / 2**30:.2f} GiB < {cfg.memory.min_free_gib} GiB: "
                        f"close GPU applications (lowering memory.min_free_gib is NOT advised)")
    if len(handles) != 3 or f1.cuda_stream == f2.cuda_stream:
        problems.append("streams not distinct from each other or from the default stream")
    if not rt:
        problems.append("set_stream did not round-trip")
    if info["obtained"][0] != -3:
        problems.append(f"priority -3 not accepted, got {info['obtained'][0]}")
    summ = (f"{data['device']}, {data['sm_count']} SMs, {free / 2**30:.2f}/{total / 2**30:.2f} GiB "
            f"free, torch {data['torch']} (CUDA {data['torch_cuda']}), driver {data['driver']}, "
            f"priorities obtained {info['obtained']}")
    fatal = problems and not (len(problems) == 1 and "priority" in problems[0])
    return CheckResult("FAIL" if fatal else ("WARN" if problems else "PASS"), summ,
                       "; ".join(problems), data)


def p2_loop_cost(cuda: bool) -> CheckResult:
    pc = _cost(time.perf_counter_ns)
    p50, p999 = _pcts(pc)
    data = {"perf_counter_ns_us": [p50, p999]}
    total = p50
    if cuda:  # GPU-only: not exercised in CI
        s = torch.cuda.Stream()
        e = torch.cuda.Event()
        e.record(s)
        torch.cuda.synchronize()
        eq, sq = _pcts(_cost(e.query)), _pcts(_cost(s.query))
        data.update(event_query_us=list(eq), stream_query_us=list(sq))
        total += eq[0] + sq[0]
    ok = total <= 20.0
    which = "perf_counter_ns only" if not cuda else "perf_counter_ns + Event.query + Stream.query"
    return CheckResult("PASS" if ok else "FAIL",
                       f"{which}: sum of p50 = {total:.2f} us (perf_counter_ns p50 {p50:.3f} us, "
                       f"p99.9 {p999:.3f} us)",
                       "" if ok else "loop too slow for T = 500 us: run with timing relaxed "
                       "(period_us 1000, deadline_us 3000, tight_deadline_us 1000)", data)


def p3_capture(ran_cache: dict) -> CheckResult:
    # GPU-only: not exercised in CI
    from .ran import PRESETS, STAGES, build_ran, capture_stage, graph_span_us
    stage_us: dict = {}
    per = {n: capture_stage(n, "M", stage_us) for n in STAGES}
    bad = [n for n, (ok, _) in per.items() if not ok]
    slots: dict = {}
    name = "M"
    try:
        for name in PRESETS:            # smallest first; P7 scans them in this order
            slots[name] = build_ran(name, substitute=bad)
        ran = slots["M"]
        ran_cache["ran"] = ran          # P5 and P6 reuse the M slot, P7 all of them
        ran_cache["slots"] = slots
    except Exception as e:
        return CheckResult("FAIL", f"whole slot (preset {name}) does not capture: "
                           f"{type(e).__name__}: {e}",
                           "STOP: eager launch cannot meet the period",
                           {"stages": {n: m for n, (_, m) in per.items()}})
    s = torch.cuda.Stream()
    torch.cuda.set_stream(s)
    g = ran.graphs[0]
    cost = np.empty(2000, np.int64)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    spans = []
    for i in range(2000):
        t = time.perf_counter_ns()
        g.replay()
        cost[i] = time.perf_counter_ns() - t
        if i % 10 == 0:
            e0.record(s)
            g.replay()
            e1.record(s)
            s.synchronize()
            spans.append(e0.elapsed_time(e1) * 1000)
        s.synchronize()
    # GPU time of every preset, heavy and light level (the slot time is set by the kernel count)
    preset_us: dict = {}
    try:                # a failed timing must not turn a successful capture into a STOP
        for p, r in slots.items():
            preset_us[p] = [graph_span_us(r.graphs[0]), graph_span_us(r.graphs[1])]
    except Exception as e:
        print(f"note: per-preset GPU spans not measured ({type(e).__name__}: {e})")
    torch.cuda.set_stream(torch.cuda.default_stream())
    c50, c999 = _pcts(cost)
    data = {"stages": {n: m for n, (_, m) in per.items()}, "substituted": bad,
            "replay_cpu_us": [c50, c999], "span_us_p50": float(np.median(spans)),
            "checksum": ran.checksum, "stage_span_us": stage_us, "preset_span_us": preset_us}
    summ = (f"slot captures (checksum matches eager, rtol 1e-4); preset M: replay CPU p50 "
            f"{c50:.1f} us, p99.9 {c999:.1f} us, GPU span p50 {data['span_us_p50']:.1f} us; "
            f"GPU span p50 heavy/light us by preset: "
            + ", ".join(f"{p} {a:.0f}/{b:.0f}" for p, (a, b) in preset_us.items())
            + "; preset M by stage us: "
            + ", ".join(f"{n} {v:.0f}" for n, v in stage_us.items()))
    act = "; ".join(f"stage {n} will be substituted by an equal-cost matmul" for n in bad)
    return CheckResult("WARN" if bad else "PASS", summ, act, data)


def _mm_setup():
    # GPU-only: not exercised in CI
    a = torch.randn(2048, 2048, device="cuda")
    b = torch.randn(2048, 2048, device="cuda")
    c = torch.empty(2048, 2048, device="cuda")
    torch.mm(a, b, out=c)
    torch.cuda.synchronize()
    return a, b, c


def p4_placement() -> CheckResult:
    # GPU-only: not exercised in CI
    a, b, c = _mm_setup()
    sa, sb = torch.cuda.Stream(), torch.cuda.Stream()
    ea, eb = torch.cuda.Event(), torch.cuda.Event()
    # Warm both streams first: the first cuBLAS call on a stream allocates a workspace and the
    # first record creates the event, which would otherwise be timed as "placement".
    torch.cuda.set_stream(sa)
    torch.mm(a, b, out=c)
    ea.record(sa)
    torch.cuda.set_stream(sb)
    eb.record(sb)
    torch.cuda.synchronize()
    torch.cuda.set_stream(sa)
    t = time.perf_counter_ns()
    for _ in range(3):
        torch.mm(a, b, out=c)
    ea.record(sa)
    sa.query()
    torch.cuda.set_stream(sb)
    tb0 = time.perf_counter_ns()          # eB is timed from its own record, not from t
    eb.record(sb)
    sb.query()
    tb = ta = None
    b_first = False
    while ta is None:
        now = time.perf_counter_ns()
        if tb is None and eb.query():
            tb = now - tb0
            b_first = not ea.query()
        if ea.query():
            ta = now - t
    torch.cuda.synchronize()
    torch.cuda.set_stream(torch.cuda.default_stream())
    ok = tb is not None and b_first and tb <= 200_000 and ta >= 5_000_000
    data = {"eB_done_us": None if tb is None else tb / 1000, "eA_done_us": ta / 1000,
            "eB_done_before_eA": b_first}
    return CheckResult("PASS" if ok else "FAIL",
                       f"event on idle stream done {data['eB_done_us']} us after its record "
                       f"({'before' if b_first else 'NOT before'} the busy stream finished); event "
                       f"after 3 x matmul 2048 done after {ta / 1000:.0f} us",
                       "" if ok else "STOP: stream placement is not what the design assumes; "
                       "priorities and gating would be meaningless", data)


def p5_flush(ran_graph) -> CheckResult:
    # GPU-only: not exercised in CI
    s = torch.cuda.Stream()
    torch.cuda.set_stream(s)
    res = {}
    # `lat` runs from before the launch call to the first sight of the start event, so it
    # contains the CPU time of the launch call itself. `after` is the part that remains once the
    # call has returned; only that part is in X (and in X - G).
    for flush in (False, True):
        lat, after = [], []
        for _ in range(2000):
            ev = torch.cuda.Event(enable_timing=True)
            t = time.perf_counter_ns()
            ev.record(s)
            ran_graph.replay()
            if flush:
                s.query()
            t1 = time.perf_counter_ns()
            while not ev.query():
                pass
            t2 = time.perf_counter_ns()
            lat.append((t2 - t) / 1000)
            after.append((t2 - t1) / 1000)
            s.synchronize()
        key = "with_query" if flush else "without_query"
        res[key] = [float(np.median(lat)), float(np.percentile(lat, 99.9))]
        res[key + "_after_return"] = [float(np.median(after)), float(np.percentile(after, 99)),
                                      float(np.percentile(after, 99.9))]
    torch.cuda.set_stream(torch.cuda.default_stream())
    d = res["without_query"][0] - res["with_query"][0]
    a = res["with_query_after_return"]
    return CheckResult("PASS", f"launch-to-start p50 without flush {res['without_query'][0]:.1f} "
                       f"us, with flush {res['with_query'][0]:.1f} us (difference {d:.1f} us), "
                       f"launch call included; start event seen p50 {a[0]:.1f} us, p99 "
                       f"{a[1]:.1f} us, p99.9 {a[2]:.1f} us after the call returned; "
                       f"flush stays on", "", res)


def p6_overlap(ran_graph) -> CheckResult:
    # GPU-only: not exercised in CI
    from .backend_torch import make_streams
    a, b, c = _mm_setup()
    out = {}
    for pr in (0, -3):
        sr, sa, _ = make_streams(pr, 0)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        em = torch.cuda.Event()
        alone, shared, before = [], [], 0
        for i in range(200):
            torch.cuda.set_stream(sr)
            e0.record(sr)
            ran_graph.replay()
            e1.record(sr)
            sr.synchronize()
            alone.append(e0.elapsed_time(e1) * 1000)
            torch.cuda.set_stream(sa)
            torch.mm(a, b, out=c)
            em.record(sa)
            sa.query()
            torch.cuda.set_stream(sr)
            e0.record(sr)
            ran_graph.replay()
            e1.record(sr)
            sr.query()
            while not e1.query():
                pass
            before += int(not em.query())
            torch.cuda.synchronize()
            shared.append(e0.elapsed_time(e1) * 1000)
        ratio = float(np.median(shared) / np.median(alone))
        frac = before / 200
        kind = (f"concurrent (x{ratio:.1f})" if frac > 0.5
                else f"serialized (slot waited {np.median(shared) / 1000:.1f} ms)")
        out[f"prio_{pr}"] = {"finished_before_matmul": frac, "span_ratio": ratio, "kind": kind}
    torch.cuda.set_stream(torch.cuda.default_stream())
    summ = "; ".join(f"priorities ({k[5:]}, 0): {v['kind']}" for k, v in out.items())
    return CheckResult("PASS", summ, "early evidence only; see claims A and B", out)


def p7_pacing(cfg, slots: dict) -> CheckResult:
    """RAN alone, paced by the dispatcher, judged with the preset rule of `slotguard calibrate`
    (guarantee conditions and typical load, presets smallest first, relaxed timing if no preset
    meets the guarantee conditions). A quick prediction from 4000 slots per preset; calibration
    decides."""
    # GPU-only: not exercised in CI
    from .analysis import xg_values
    from .backend_torch import TorchBackend, make_streams
    from .clock import PerfClock
    from .dispatcher import run_block
    from .experiment import timed_region
    from .policy import NoAI
    t = cfg.timing
    c = cfg.calib
    load, g = c.preset_load, 1.0 + c.rho
    ladder = timing_ladder({"period_us": float(t.period_us), "deadline_us": float(t.deadline_us),
                            "tight_deadline_us": float(t.tight_deadline_us)})
    streams = make_streams(0, 0)        # one pair for all blocks (the stream pool is finite)
    warm, n = 400, 4000
    scans, parts = [], []
    choice = sel = None
    for tm in ladder:
        T, D = tm["period_us"], tm["deadline_us"]
        measured: dict = {}
        for p, ran in slots.items():
            be = TorchBackend(ran, None, ran_priority=0, ai_priority=0,
                              max_backlog=t.max_backlog, streams=streams)
            be.warm_up()
            with timed_region(cfg):
                log = run_block(be, PerfClock(), NoAI(), n_slots=warm + n,
                                period_ns=int(round(T * 1000)), warmup_slots=warm,
                                max_backlog=t.max_backlog, stall_ns=int(t.stall_us * 1000))
            m = assess(alone_stats(log, c.k_out, c.quantile, c.rho), T, D, load, c.rho)
            ms = log.s_warmup == 0
            fin = log.s_done_ns >= 0
            R = np.where(fin, (log.s_done_ns - log.s_release_ns) / 1000.0, np.inf)
            X = np.where(fin, (log.s_done_ns - log.s_submit_done_ns) / 1000.0, np.inf)
            J = ((log.s_submit_done_ns - log.s_release_ns) / 1000.0)[ms & (log.s_dropped == 0)]
            xg = xg_values(log.s_done_ns, log.s_submit_start_ns, X,
                           log.s_gpu_span_us.astype(np.float64), ms)
            sp = m["split"]
            m.update(misses=int((R[ms] > D).sum()), n_slots=int(ms.sum()),
                     resp_p50_us=float(np.median(R[ms])), stalls=int(log.n_stalls),
                     jitter_us=[float(np.percentile(J, q)) for q in (50, 99.9)] if J.size else [],
                     xg_us=[float(np.percentile(xg, q)) for q in (50, 99)] if xg.size else [],
                     loop_hist=log.loop_hist.tolist())
            measured[p] = m
            verdict = ("qualifies" if m["qualifies"] else
                       "meets the guarantee conditions, typical load too high" if m["guarantee"]
                       else "does not meet the guarantee conditions")
            parts.append(
                f"T = {T:.0f} us preset {p}: C_1 {m['c1_us']:.1f}, J_1 {m['j1_us']:.1f} us; "
                f"A4 {g:g} * C_1 = {g * m['c1_us']:.1f} <= {T:.0f} "
                f"{'ok' if m['a4_ok'] else 'NO'}, bound {g * (m['c1_us'] + m['j1_us']):.1f} <= "
                f"D = {D:.0f} {'ok' if m['deadline_ok'] else 'NO'}, typical load R p50 "
                f"{m['resp_p50_us']:.1f} <= {load * T:.0f} {'ok' if m['load_ok'] else 'NO'} "
                f"({verdict}); service p50/p99/p99.9/max "
                f"{m['p50_us']:.1f}/{m['p99_us']:.1f}/{m['p999_us']:.1f}/{m['max_us']:.1f} us, "
                f"above C_1 {m['eps_c']:.1e}, launched behind a running slot {m['n_queued']}, "
                f"misses at D {m['misses']}/{m['n_slots']}, dropped {m['n_dropped']}, jitter "
                f"p50/p99.9 {'/'.join(f'{v:.1f}' for v in m['jitter_us'])} us, X - G "
                f"p50/p99 {'/'.join(f'{v:.1f}' for v in m['xg_us'])} us, GPU span p50 first/last "
                f"s {_f(sp.get('g_first'))}/{_f(sp.get('g_last'))} us, detection uncertainty p99 "
                f"{_f(sp.get('u_p99'))} us, stalls {m['stalls']}")
            if not m["qualifies"]:
                break
        choice = select_preset(measured, T, D, load, c.rho)
        scans.append({"period_us": T, "deadline_us": D, "presets": measured, "choice": choice})
        if choice:
            sel = measured[choice]
            break
    relaxed = bool(choice) and len(scans) > 1
    data = {"scans": scans, "preset": choice, "relaxed": relaxed, "preset_load": load,
            "quantile": c.quantile, "period_us": scans[-1]["period_us"] if choice else None}
    summ = "; ".join(parts)
    quick = " (4000-slot quick look: the GPU clock state may not have settled; see P10)"
    if not choice:
        return CheckResult("FAIL", summ + "; no preset meets the guarantee conditions" + quick,
                           "calibration would be infeasible: go through the environment "
                           "checklist and send these lines", data)
    summ += f"; predicted choice: preset {choice} at T = {data['period_us']:.0f} us" + quick
    act = []
    if relaxed:
        act.append(f"nothing to set: `slotguard calibrate` applies the same rule and relaxes "
                   f"the timing to T = {data['period_us']:.0f} us by itself")
    if not sel["load_ok"]:
        act.append("the chosen preset leaves less than the configured share of a typical period "
                   "for AI work (the bound is unaffected)")
    if sel["misses"]:
        act.append(f"the chosen preset alone misses {sel['misses']} deadlines: check the "
                   f"environment checklist")
    return CheckResult("WARN" if act else "PASS", summ, "; ".join(act), data)


def p8_clients(cfg) -> CheckResult:
    from .experiment import windows_gpu_clients
    r = windows_gpu_clients(cfg.platform.nvidia_smi_exe)
    if r["status"].startswith("unchecked"):
        return CheckResult("WARN", f"{cfg.platform.nvidia_smi_exe} not reachable",
                           "WSL interop disabled or path wrong: assumption A5 recorded as "
                           "unchecked",
                           r)
    if r["list"]:
        return CheckResult("WARN", f"other GPU clients listed: {r['list'][:5]}",
                           "close them before measuring (assumption A5)", r)
    return CheckResult("PASS", "Windows-side nvidia-smi reachable; no other GPU clients", "", r)


def p9_greenctx() -> CheckResult:
    try:
        from .experiment import child_env
        p = subprocess.run([sys.executable, "-m", "slotguard.greenctx"], capture_output=True,
                           text=True, timeout=120, env=child_env())
    except subprocess.TimeoutExpired:
        return CheckResult("FAIL", "green-context probe timed out",
                           "green contexts not evaluated on this stack")
    if p.returncode < 0:
        return CheckResult("FAIL", f"crashed with signal {-p.returncode} (ctypes layout "
                           f"mismatch is "
                           f"the likely cause)", "green contexts not evaluated on this stack")
    try:
        r = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return CheckResult("ERROR", f"no JSON from the probe: {p.stderr[-300:]}",
                           "green contexts not evaluated on this stack")
    ok = r.get("status") == "effective"
    return CheckResult("PASS" if ok else "WARN", f"{r.get('status')} at step {r.get('step')}: "
                       f"{r.get('detail')}", "" if ok else "green contexts not evaluated on this "
                       "stack", r)


# ----------------------------------------------------------------------------- P10

# Durations of P10 (seconds). Module constants so that the CPU test can shorten them.
P10_IDLE_S = 2.0          # GPU idle before each condition
P10_WARM_S = 1.0          # block A: discarded warm-up ...
P10_MEAS_S = 6.0          # ... and measured part (all timing numbers come from A)
P10_B_S = 3.0             # block B, sampler running (clock numbers come from B)
P10_HOT_S = 2.0           # hot reference: back-to-back replays
P10_FILLER_WARM_S = 0.5   # filler bounds: free-running, discarded ...
P10_FILLER_S = 1.0        # ... and measured
P10_SAMPLE_INTERVAL_S = 0.25
P10_MODES = ("off", "gated", "free")
SLOW_LIMIT = 1.25


def _hot_span_gpu(ran, seconds: float) -> float:
    """Median GPU span of the last 200 of back-to-back replays of the heavy-level graph."""
    # GPU-only: not exercised in CI
    g = ran.graphs[0]
    s = torch.cuda.Stream()
    torch.cuda.set_stream(s)
    ring = 200
    e0 = [torch.cuda.Event(enable_timing=True) for _ in range(ring)]
    e1 = [torch.cuda.Event(enable_timing=True) for _ in range(ring)]
    n = 0
    t_end = time.perf_counter() + seconds
    while n < ring or time.perf_counter() < t_end:
        i = n % ring
        if n >= ring:
            e1[i].synchronize()        # at most `ring` replays queued: the GPU never idles
        e0[i].record(s)
        g.replay()
        e1[i].record(s)
        n += 1
    s.synchronize()
    torch.cuda.set_stream(torch.cuda.default_stream())
    return float(np.median([e0[i].elapsed_time(e1[i]) * 1000.0 for i in range(ring)]))


def _smi_sampler(cfg):
    """Default sampler hook: `start(seconds)` launches the bounded nvidia-smi.exe sampler and
    returns `stop()`, which returns the readings taken between start and stop."""
    from . import clockstate
    exe, core = cfg.platform.nvidia_smi_exe, cfg.timing.cpu_core

    def start(seconds: float):
        n = int(seconds / P10_SAMPLE_INTERVAL_S) + 2
        t0 = time.monotonic()
        p = clockstate.start_sampler(exe, n, P10_SAMPLE_INTERVAL_S, core)

        def stop() -> list:
            t1 = time.monotonic()
            got = clockstate.collect(p, timeout=1.0)
            return [d for d in got if t0 <= float(d.get("t", -1.0)) <= t1]
        return stop
    return start


def clock_verdict(rows: list, g_hot_us, clock_hot) -> tuple[str, str, str]:
    """Pure: (status, text, decision) of P10. `text` holds the findings; its last line is the
    one-sentence reason printed with the decision."""
    by = {(r["T_us"], r["keepalive"]): r for r in rows}
    Ts = sorted({r["T_us"] for r in rows})
    off = {T: by.get((T, "off")) for T in Ts}

    def has(r, *keys):
        return r is not None and all(r.get(k) is not None for k in keys)
    if not Ts or not g_hot_us or g_hot_us <= 0 or not all(has(off[T], "g_p50", "g_last")
                                                          for T in Ts):
        return ("WARN", "rows missing\nthe decision needs the hot reference and, at every period, "
                "the keep-alive-off row with a GPU span", "undetermined")
    art = []
    for T in Ts:
        r = off[T]
        lim = max(30.0, 0.2 * r["g_p50"])
        if r.get("eg_p50") is not None and r["eg_p50"] > lim:
            art.append(f"T = {T:.0f} us: host exec - GPU span p50 {r['eg_p50']:.1f} us > "
                       f"{lim:.1f} us")
        if r.get("u_p99") is not None and r["u_p99"] > 30.0:
            art.append(f"T = {T:.0f} us: detection uncertainty p99 {r['u_p99']:.1f} us > 30 us")
    if art:
        return ("FAIL", "measurement artefact, keep-alive off: " + "; ".join(art)
                + "\nthe host sees slot completions late (a measurement artefact, not a GPU "
                "slow-down): do not calibrate on these numbers", "detection_artefact")
    slow = {T: off[T]["g_last"] / g_hot_us for T in Ts}
    hot = (clock_hot or {}).get("sm_mhz_p50")
    parts = []
    for T in Ts:
        dur = (off[T].get("clock") or {}).get("sm_mhz_p50")
        if hot and dur:
            ratio = hot / dur
            expl = ("consistent with clock scaling" if 1 / 1.5 <= ratio / slow[T] <= 1.5 else
                    "the reported SM clock does not explain it: power gating or platform "
                    "scheduler") + f" (SM clock {hot:.0f} MHz hot, {dur:.0f} MHz during the block)"
        else:
            expl = "clock not readable"
        parts.append(f"T = {T:.0f} us x{slow[T]:.2f}, {expl}")
    text = (f"slow-down factor = GPU span in the last second, keep-alive off / hot reference "
            f"{g_hot_us:.1f} us: " + "; ".join(parts))
    a0, a1 = off[Ts[0]].get("a_p50"), off[Ts[-1]].get("a_p50")
    if len(Ts) > 1 and a0 and a1 and a1 > 2 * a0:
        text += (f"; launch-to-start p50 grows from {a0:.1f} us at T = {Ts[0]:.0f} us to "
                 f"{a1:.1f} us at T = {Ts[-1]:.0f} us (wake-up latency)")
    slowed = [T for T in Ts if slow[T] >= SLOW_LIMIT]
    if not slowed:
        return ("PASS", text + f"\nno GPU-side slow-down at any period (all factors below "
                f"{SLOW_LIMIT}): keep-alive is not needed", "not_needed")

    def restores(mode, key, T):
        r = by.get((T, mode))
        return r is not None and r.get(key) is not None and r[key] / g_hot_us <= SLOW_LIMIT
    g_ok = [T for T in Ts if restores("gated", "g_p50", T)]
    f_ok = [T for T in Ts if restores("free", "g_p10", T)]

    def names(ts):
        return ", ".join(f"{T:.0f}" for T in ts) + " us" if ts else "no period"
    text += (f"; GPU-side slow-down at T = {names(slowed)}; keep-alive gated restores the span "
             f"(G p50 within {SLOW_LIMIT} x hot) at T = {names(g_ok)}, free (G p10) at "
             f"T = {names(f_ok)}")
    long_ = [T for T in Ts if T >= 1000]
    if all(T in g_ok for T in slowed):
        return ("WARN", text + f"\nthe gated keep-alive restores the GPU span at every period "
                f"with a slow-down ({names(slowed)}): calibrate with --keepalive",
                "keepalive_gated")
    if long_ and all(T in g_ok for T in long_):
        return ("WARN", text + f"\nthe gated keep-alive restores the GPU span at "
                f"{names(long_)} but not at {names([T for T in slowed if T not in g_ok])}: "
                f"calibrate with --keepalive (the calibration relaxes the timing if needed)",
                "keepalive_gated")
    if all(T in f_ok for T in slowed):
        return ("WARN", text + "\nonly the free-running filler, which ignores the release, "
                "restores the GPU span; the gated one does not, so keep-alive cannot be used "
                "under the guarantee", "keepalive_free_only")
    return ("WARN", text + "\nneither the gated nor the free-running filler restores the GPU "
            "span: the slow-down is not a clock that follows the load", "keepalive_ineffective")


def _row_line(r: dict) -> str:
    c = r.get("clock") or {}
    from .clockstate import fmt_summary
    return (f"    T = {r['T_us']:.0f} us keep-alive {r['keepalive']}: service p50/p99.9 "
            f"{_f(r['svc_p50'])}/{_f(r['svc_p999'])}, G p10/p50 {_f(r['g_p10'])}/"
            f"{_f(r['g_p50'])}, G first/last s {_f(r['g_first'])}/{_f(r['g_last'])}, "
            f"launch-to-start p50/p99 {_f(r['a_p50'])}/{_f(r['a_p99'])}, host exec - G p50/p99 "
            f"{_f(r['eg_p50'])}/{_f(r['eg_p99'])}, detection uncertainty p99/max "
            f"{_f(r['u_p99'])}/{_f(r['u_max'])} us; queued {r['n_queued']}, dropped "
            f"{r['n_dropped']}, fillers/slot {r['ka_per_slot']:.2f}; clock during B: "
            f"{fmt_summary(c)}; G p50 in B {_f(r['g_b_p50'])} us")


def p10_clock(cfg, slots: dict, *, hot_span=None, sampler=None, sleep=time.sleep) -> CheckResult:
    """Service time versus GPU span of the smallest preset at every period of the timing ladder,
    keep-alive off / gated / free, with the GPU clock sampled during a second block. Decides
    whether the slot slows down on the GPU side when the GPU idles between slots, whether the
    numbers are a detection artefact instead, and whether the opt-in keep-alive restores the
    span. The three hooks let the CPU test run it on the simulator."""
    from . import clockstate
    from .analysis import split_stats
    from .backend_torch import TorchBackend, make_streams
    from .calibrate import bound_of
    from .clock import PerfClock
    from .dispatcher import chunk_capacity_for, run_block
    from .experiment import timed_region
    from .policy import FreeRun, KeepAlive, NoAI
    from .tenants import Filler
    t, c = cfg.timing, cfg.calib
    sg = cfg.modes.slotguard
    preset = next(iter(slots))
    ran = slots[preset]
    hot_span = hot_span or (lambda r: _hot_span_gpu(r, P10_HOT_S))
    sampler = sampler or _smi_sampler(cfg)
    filler = Filler(cfg.platform.keepalive.size)
    be = TorchBackend(ran, None, ran_priority=0, ai_priority=0, max_backlog=t.max_backlog,
                      streams=make_streams(0, 0), filler=filler)
    be.warm_up()
    clock = PerfClock()
    idx = be.n_rungs
    ladder = timing_ladder({"period_us": float(t.period_us), "deadline_us": float(t.deadline_us),
                            "tight_deadline_us": float(t.tight_deadline_us)})
    stall_ns = int(t.stall_us * 1000)

    def ns(us):
        return int(round(us * 1000))
    # 1. hot reference
    stop = sampler(P10_HOT_S)
    g_hot = float(hot_span(ran))
    clock_hot = clockstate.summarize(stop())
    # 2. filler bounds (free-running, warm prefix discarded)
    T0 = ns(ladder[0]["period_us"])
    n_f = int(math.ceil((P10_FILLER_WARM_S + P10_FILLER_S) * 1e9 / T0))
    with timed_region(cfg):
        lf = run_block(be, clock, FreeRun(idx, 1), n_slots=n_f, period_ns=T0, ran_enabled=False,
                       chunk_capacity=chunk_capacity_for(n_f, n_f * T0, 0), start_delay_ns=0)
    keep = (lf.c_done_ns >= 0) & (lf.c_issue_ns >= P10_FILLER_WARM_S * 1e9)
    w_ka = 2.0 * bound_of((lf.c_done_ns[keep] - lf.c_issue_ns[keep]) / 1000.0, c.quantile,
                          c.k_out)[0]
    l_ka = 2.0 * bound_of((lf.c_launch_done_ns[keep] - lf.c_issue_ns[keep]) / 1000.0, c.quantile,
                          c.k_out)[0]

    def policy(mode):
        if mode == "off":
            return NoAI()
        return KeepAlive(NoAI(), idx, w_ns=ns(w_ka), l_ns=ns(l_ka), guard_ns=ns(sg.guard_us),
                         cpu_guard_ns=ns(sg.cpu_guard_us),
                         min_interval_ns=ns(cfg.platform.keepalive.min_interval_us),
                         gated=mode == "gated")

    def block(mode, pn, n_slots, warm):
        # capacity for a 10 us chunk cycle: the free filler runs back to back, whatever W is
        cap = chunk_capacity_for(n_slots, n_slots * pn, 0)
        with timed_region(cfg):
            return run_block(be, clock, policy(mode), n_slots=n_slots, period_ns=pn,
                             warmup_slots=warm, max_backlog=t.max_backlog, stall_ns=stall_ns,
                             chunk_capacity=cap)
    # 3. the conditions
    rows = []
    for tm in ladder:
        T = float(tm["period_us"])
        pn = ns(T)
        warm = int(round(P10_WARM_S * 1e6 / T))
        meas = int(round(P10_MEAS_S * 1e6 / T))
        for mode in P10_MODES:
            sleep(P10_IDLE_S)
            la = block(mode, pn, warm + meas, warm)
            m = alone_stats(la, c.k_out, c.quantile, c.rho)
            sp = m["split"]
            nf = int(((la.c_rung_idx == idx) & (la.c_issue_ns >= warm * pn)).sum())
            stop = sampler(P10_B_S)
            lb = block(mode, pn, int(round(P10_B_S * 1e6 / T)), 0)
            clk = clockstate.summarize(stop())
            spb = split_stats(lb, (lb.s_dropped == 0) & (lb.s_cpu_stall == 0), pn)
            rows.append({"T_us": T, "keepalive": mode, "svc_p50": m["p50_us"],
                         "chunk_log_full": bool(la.chunk_log_full or lb.chunk_log_full),
                         "svc_p999": m["p999_us"], "g_p10": sp["g_p10"], "g_p50": sp["g_p50"],
                         "g_first": sp["g_first"], "g_last": sp["g_last"], "a_p50": sp["a_p50"],
                         "a_p99": sp["a_p99"], "eg_p50": sp["eg_p50"], "eg_p99": sp["eg_p99"],
                         "u_p99": sp["u_p99"], "u_max": sp["u_max"], "n": sp["n"],
                         "n_queued": m["n_queued"], "n_dropped": m["n_dropped"],
                         "ka_per_slot": nf / m["n"] if m["n"] else 0.0, "clock": clk,
                         "g_b_p50": spb["g_p50"], "stalls": int(la.n_stalls)})
    status, text, decision = clock_verdict(rows, g_hot, clock_hot)
    findings, _, reason = text.rpartition("\n")
    line = f"decision: {decision}: {reason}"
    head = (f"preset {preset}, RAN alone at T = "
            + "/".join(f"{tm['period_us']:.0f}" for tm in ladder)
            + f" us, keep-alive off/gated/free; hot reference (back-to-back) GPU span p50 "
            f"{g_hot:.1f} us, clock {clockstate.fmt_summary(clock_hot)}; filler bounds W/L "
            f"{w_ka:.1f}/{l_ka:.1f} us")
    summ = "\n".join([head] + [_row_line(r) for r in rows] + ["    " + findings])
    act = {"not_needed": "", "keepalive_gated": "calibrate with --keepalive (see decision)",
           "detection_artefact": "STOP: paste everything"}.get(decision,
                                                               "run both short calibrations, "
                                                               "paste everything, stop")
    data = {"preset": preset, "rows": rows, "g_hot": g_hot, "clock_hot": clock_hot,
            "w_ka_us": w_ka, "l_ka_us": l_ka, "decision": decision, "decision_line": line}
    return CheckResult(status, summ, act, data)


def run_probe(out: str, greenctx: bool, dry_run: bool, config: str | None = None) -> int:
    cfg = load_config(config)
    if not dry_run:
        from .backend_torch import require_cuda
        require_cuda()
        print("initialising CUDA ...", flush=True)
        torch.set_grad_enabled(False)
    cuda = not dry_run
    print(f"environment checklist: {ENV_CHECKLIST}")
    results: dict[str, CheckResult] = {}
    ran_cache: dict = {}

    def get_ran():
        if "ran" not in ran_cache:      # only when P3 failed: fails again, with its message
            from .ran import build_ran
            ran_cache["ran"] = build_ran("M")
        return ran_cache["ran"]

    def get_slots():
        if "slots" not in ran_cache:    # only when P3 failed, as above
            from .ran import PRESETS, build_ran
            ran_cache["slots"] = {p: build_ran(p) for p in PRESETS}
        return ran_cache["slots"]

    def get_graph():
        return get_ran().graphs[0]

    checks = [
        ("P1", lambda: p1_env(cfg, cuda)),
        ("P2", lambda: p2_loop_cost(cuda)),
        ("P3", (lambda: p3_capture(ran_cache)) if cuda else None),
        ("P4", p4_placement if cuda else None),
        ("P5", (lambda: p5_flush(get_graph())) if cuda else None),
        ("P6", (lambda: p6_overlap(get_graph())) if cuda else None),
        ("P7", (lambda: p7_pacing(cfg, get_slots())) if cuda else None),
        ("P8", lambda: p8_clients(cfg)),
        ("P9", p9_greenctx if (greenctx and cuda) else None),
        ("P10", (lambda: p10_clock(cfg, get_slots())) if cuda else None),
    ]
    for name, fn in checks:
        if fn is None:
            why = SKIP_NO_CUDA if not cuda else "SKIP (not requested; use --greenctx)"
            r = CheckResult("SKIP", "not run", "", {"reason": why[6:-1]})
            line_status = why
        else:
            try:
                r = fn()
            except Exception as e:
                r = CheckResult("ERROR", f"{type(e).__name__}: {e}", "see the message; other "
                                "checks still ran")
            line_status = r.status
        results[name] = r
        print(f"{name} {line_status}  {r.summary} | action: {r.action or 'none'}", flush=True)
        if r.data.get("decision_line"):
            print(r.data["decision_line"], flush=True)
    stop = [n for n in ("P1", "P3", "P4") if results[n].status in ("FAIL", "ERROR")]
    p3 = results["P3"].data
    caps = {"schema": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "checks": {n: asdict(r) for n, r in results.items()},
            "decisions": {"flush": True,
                          "relax_timing": results["P2"].status == "FAIL"
                          or results["P7"].status == "FAIL"
                          or bool(results["P7"].data.get("relaxed")),
                          "substitute_stages": p3.get("substituted", []),
                          "prio_levels": results["P1"].data.get("prio_obtained", [-3, 0]),
                          "greenctx": results["P9"].status if greenctx else "not evaluated",
                          "keepalive": results["P10"].data.get(
                              "decision", "undetermined" if cuda else "not evaluated")}}
    from .analysis import _jsonable
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(caps), fh, indent=2)
    print(f"RESULT: {'STOP (' + ', '.join(stop) + ')' if stop else 'OK'}  (written {out})")
    return 2 if stop else 0
