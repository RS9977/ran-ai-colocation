"""`slotguard probe`: capability and timing checks P1 to P9. Each output line is self-contained."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from .calibrate import ENV_CHECKLIST
from .config import load_config

SKIP_NO_CUDA = "SKIP (no CUDA device)"


@dataclass
class CheckResult:
    status: str
    summary: str
    action: str = ""
    data: dict = field(default_factory=dict)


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
    from .ran import STAGES, build_ran, capture_stage
    per = {n: capture_stage(n, "M") for n in STAGES}
    bad = [n for n, (ok, _) in per.items() if not ok]
    try:
        ran = build_ran("M", substitute=bad)
        ran_cache["ran"] = ran          # P5, P6 and P7 reuse this slot: one build, one graph pool
    except Exception as e:
        return CheckResult("FAIL", f"whole slot does not capture: {type(e).__name__}: {e}",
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
    torch.cuda.set_stream(torch.cuda.default_stream())
    c50, c999 = _pcts(cost)
    data = {"stages": {n: m for n, (_, m) in per.items()}, "substituted": bad,
            "replay_cpu_us": [c50, c999], "span_us_p50": float(np.median(spans)),
            "checksum": ran.checksum}
    summ = (f"slot captures (checksum matches eager, rtol 1e-4); replay CPU p50 {c50:.1f} us, "
            f"p99.9 {c999:.1f} us; GPU span p50 {data['span_us_p50']:.1f} us")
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
    for flush in (False, True):
        lat = []
        for _ in range(2000):
            ev = torch.cuda.Event(enable_timing=True)
            t = time.perf_counter_ns()
            ev.record(s)
            ran_graph.replay()
            if flush:
                s.query()
            while not ev.query():
                pass
            lat.append((time.perf_counter_ns() - t) / 1000)
            s.synchronize()
        res["with_query" if flush else "without_query"] = [float(np.median(lat)),
                                                           float(np.percentile(lat, 99.9))]
    torch.cuda.set_stream(torch.cuda.default_stream())
    d = res["without_query"][0] - res["with_query"][0]
    return CheckResult("PASS", f"launch-to-start p50 without flush {res['without_query'][0]:.1f} "
                       f"us, with flush {res['with_query'][0]:.1f} us (difference {d:.1f} us); "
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


def p7_pacing(cfg, ran) -> CheckResult:
    # GPU-only: not exercised in CI
    from .backend_torch import TorchBackend
    from .clock import PerfClock
    from .dispatcher import run_block
    from .experiment import timed_region
    from .policy import NoAI
    be = TorchBackend(ran, None, ran_priority=0, ai_priority=0)
    be.warm_up()
    with timed_region(cfg):
        log = run_block(be, PerfClock(), NoAI(), n_slots=4000, period_ns=500_000)
    J = (log.s_submit_done_ns - log.s_release_ns) / 1000
    R = np.where(log.s_done_ns >= 0, (log.s_done_ns - log.s_release_ns) / 1000, np.inf)
    j999, jmax = float(np.percentile(J, 99.9)), float(J.max())
    misses = int((R > 1500).sum())
    ok = j999 <= 100 and log.n_stalls <= 5
    return CheckResult("PASS" if ok else "FAIL",
                       f"4000 slots at T = 500 us: jitter p99.9 {j999:.1f} us, max {jmax:.1f} us, "
                       f"stalls {log.n_stalls}, misses at 1.5 ms {misses}",
                       "" if ok else "set period_us 1000 / deadline_us 3000 / tight_deadline_us "
                       "1000 and rerun", {"jitter_p999_us": j999, "jitter_max_us": jmax,
                                          "stalls": log.n_stalls, "misses": misses,
                                          "loop_hist": log.loop_hist.tolist()})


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
        p = subprocess.run([sys.executable, "-m", "slotguard.greenctx"], capture_output=True,
                           text=True, timeout=120)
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


def run_probe(out: str, greenctx: bool, dry_run: bool) -> int:
    cfg = load_config(None)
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

    def get_graph():
        return get_ran().graphs[0]

    checks = [
        ("P1", lambda: p1_env(cfg, cuda)),
        ("P2", lambda: p2_loop_cost(cuda)),
        ("P3", (lambda: p3_capture(ran_cache)) if cuda else None),
        ("P4", p4_placement if cuda else None),
        ("P5", (lambda: p5_flush(get_graph())) if cuda else None),
        ("P6", (lambda: p6_overlap(get_graph())) if cuda else None),
        ("P7", (lambda: p7_pacing(cfg, get_ran())) if cuda else None),
        ("P8", lambda: p8_clients(cfg)),
        ("P9", p9_greenctx if (greenctx and cuda) else None),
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
    stop = [n for n in ("P1", "P3", "P4") if results[n].status in ("FAIL", "ERROR")]
    p3 = results["P3"].data
    caps = {"schema": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "checks": {n: asdict(r) for n, r in results.items()},
            "decisions": {"flush": True,
                          "relax_timing": results["P2"].status == "FAIL"
                          or results["P7"].status == "FAIL",
                          "substitute_stages": p3.get("substituted", []),
                          "prio_levels": results["P1"].data.get("prio_obtained", [-3, 0]),
                          "greenctx": results["P9"].status if greenctx else "not evaluated"}}
    from .analysis import _jsonable
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(caps), fh, indent=2)
    print(f"RESULT: {'STOP (' + ', '.join(stop) + ')' if stop else 'OK'}  (written {out})")
    return 2 if stop else 0
