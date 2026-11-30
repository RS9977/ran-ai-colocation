"""Two-stage, measurement-based execution-time bounds (DESIGN 4.6). No torch import.

Every bound computed here is an observed maximum plus a margin, after a declared disturbance rule.
These are measurement-based bounds, not proven worst cases.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .analysis import percentile_censored
from .config import RAN_PRESETS
from .dispatcher import levels_for, run_block
from .errors import CalibrationInfeasible
from .policy import FreeRun, Gated, NoAI

NOTE = "measurement-based bounds, not proven worst cases"
RELAXED = {"period_us": 1000.0, "deadline_us": 3000.0, "tight_deadline_us": 1000.0}
ENV_CHECKLIST = ("mains power; performance power profile; NVIDIA power management 'prefer maximum "
                 "performance'; display on the integrated GPU; no other GPU clients; "
                 "no browser video")


def robust_max(x: np.ndarray, k_out: float) -> tuple[float, float, int]:
    """Disturbance rule: samples above k_out * p99.9 are counted and excluded (n >= 1000 only)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float("nan"), 0.0, 0
    if x.size < 1000 or math.isinf(k_out):
        return float(x.max()), 0.0, 0
    q = percentile_censored(x, 99.9)
    out = x > k_out * q
    n_ex = int(out.sum())
    rest = x[~out]
    return (float(rest.max()) if rest.size else float("nan")), n_ex / x.size, n_ex


def _ns(us: float) -> int:
    return int(round(us * 1000))


def _block_kwargs(session, n_slots: int, warmup: int) -> dict:
    t = session.timing
    cfg = session.cfg
    return dict(n_slots=n_slots + warmup, period_ns=_ns(t["period_us"]), warmup_slots=warmup,
                max_backlog=cfg.timing.max_backlog, stall_ns=_ns(cfg.timing.stall_us))


def _warmup_slots(session) -> int:
    return int(round(session.cfg.timing.warmup_s * 1e6 / session.timing["period_us"]))


def measure_alone(session, n_slots, levels=None) -> dict:
    k_out = session.cfg.calib.k_out
    warm = _warmup_slots(session)
    kw = _block_kwargs(session, int(n_slots), warm)
    lv = levels if levels is not None else levels_for("U", kw["n_slots"])
    with session.region():
        log = run_block(session.backend_for(False), session.clock, NoAI(), levels=lv, **kw)
    return alone_stats(log, k_out)


def alone_stats(log, k_out: float) -> dict:
    """Stage-1 numbers of one RAN-alone block. Pure; also used by probe P7. `n_dropped` > 0
    (backlog cap reached) means the slot does not fit the period at all."""
    ms = (log.s_warmup == 0) & (log.s_dropped == 0)
    st = log.s_cpu_stall == 1
    fin = log.s_done_ns >= 0
    X = np.where(fin, (log.s_done_ns - log.s_submit_done_ns) / 1000.0, np.inf)
    J = (log.s_submit_done_ns - log.s_release_ns) / 1000.0
    use = ms & ~st
    c1, eps_c, _ = robust_max(X[use], k_out)
    j1, eps_j, _ = robust_max(J[use], k_out)
    xs = X[use]
    n_drop = int(((log.s_warmup == 0) & (log.s_dropped == 1)).sum())
    return {"c1_us": c1, "j1_us": j1, "p50_us": percentile_censored(xs, 50),
            "p999_us": percentile_censored(xs, 99.9),
            "max_us": float(xs.max()) if xs.size else None,
            "eps_c": eps_c, "eps_j": eps_j, "n_stall_excluded": int((ms & st).sum()),
            "n": int(use.sum()), "n_dropped": n_drop, "completed": log.completed}


def measure_rung(session, rung_idx, reps) -> dict:
    k_out = session.cfg.calib.k_out
    T = session.timing["period_us"]
    backend = session.backend_for(False)
    with session.region():
        pilot = run_block(backend, session.clock, FreeRun(rung_idx, 1), n_slots=100000,
                          period_ns=_ns(T), ran_enabled=False, max_chunks=3, start_delay_ns=0)
    est_us = max(1.0, float(np.max(pilot.c_done_ns - pilot.c_issue_ns)) / 1000.0)
    n = int(min(reps, max(20, 2e6 / est_us)))
    n_slots = int(math.ceil(4 * n * est_us / T)) + 200
    with session.region():
        log = run_block(backend, session.clock, FreeRun(rung_idx, 1), n_slots=n_slots,
                        period_ns=_ns(T), ran_enabled=False, max_chunks=n,
                        chunk_capacity=n + 16, start_delay_ns=0)
    ok = log.c_done_ns >= 0
    w = (log.c_done_ns[ok] - log.c_issue_ns[ok]) / 1000.0
    lt = (log.c_launch_done_ns - log.c_issue_ns) / 1000.0
    w1, eps, _ = robust_max(w, k_out)
    l1, _, _ = robust_max(lt, k_out)
    return {"w1_us": w1, "l1_us": l1, "eps_w": eps, "n": int(w.size)}


def rehearse(session, c1_us, w1_us, l1_us, seconds, *, j1_us) -> dict:
    """Stage 2: gated policy at beta = 0, round-robin over the fitting rungs, bounds 2x stage 1."""
    cfg = session.cfg
    k_out = cfg.calib.k_out
    t = session.timing
    pol = Gated(w_hat_ns=[_ns(2 * w) for w in w1_us], l_hat_ns=[_ns(2 * x) for x in l1_us],
                c_hat_ns=_ns(2 * c1_us), j_hat_ns=_ns(2 * j1_us), period_ns=_ns(t["period_us"]),
                deadline_ns=_ns(t["deadline_us"]), beta_ns=0,
                guard_ns=_ns(cfg.modes.slotguard.guard_us),
                cpu_guard_ns=_ns(cfg.modes.slotguard.cpu_guard_us), select="round_robin")
    n_slots = int(round(seconds * 1e6 / t["period_us"]))
    warm = _warmup_slots(session)
    kw = _block_kwargs(session, n_slots, warm)
    dur_ns = kw["n_slots"] * kw["period_ns"]
    from .dispatcher import chunk_capacity_for
    cap = chunk_capacity_for(kw["n_slots"], dur_ns, _ns(min(w1_us)))
    with session.region():
        log = run_block(session.backend_for(True), session.clock, pol,
                        levels=levels_for("U", kw["n_slots"]), chunk_capacity=cap, **kw)
    ms = (log.s_warmup == 0) & (log.s_dropped == 0)
    st = log.s_cpu_stall == 1
    use = ms & ~st
    fin = log.s_done_ns >= 0
    X = np.where(fin, (log.s_done_ns - log.s_submit_done_ns) / 1000.0, np.inf)[use]
    J = ((log.s_submit_done_ns - log.s_release_ns) / 1000.0)[use]
    c_rh, eps_c, _ = robust_max(X, k_out)
    j_rh, eps_j, _ = robust_max(J, k_out)
    nr = len(w1_us)
    w_rh, l_rh, rehearsed = [None] * nr, [None] * nr, [False] * nr
    cdone = log.c_done_ns >= 0
    for c in range(nr):
        sel = (log.c_rung_idx == c) & cdone
        if sel.any():
            rehearsed[c] = True
            w_rh[c] = robust_max((log.c_done_ns[sel] - log.c_issue_ns[sel]) / 1000.0, k_out)[0]
            l_rh[c] = robust_max((log.c_launch_done_ns[sel] - log.c_issue_ns[sel]) / 1000.0,
                                 k_out)[0]
    return {"c_rh_us": c_rh, "j_rh_us": j_rh, "eps_c": eps_c, "eps_j": eps_j, "w_rh_us": w_rh,
            "l_rh_us": l_rh, "rehearsed": rehearsed, "n_stall_excluded": int((ms & st).sum()),
            "n_chunks": int(log.c_issue_ns.size), "misses": int((~fin[ms]).sum())}


def qualifies(m: dict, period_us: float, load: float = 0.5) -> bool:
    return bool(m["c1_us"] + m["j1_us"] <= load * period_us)


def select_preset(measured: dict, period_us: float, load: float = 0.5) -> str | None:
    """Largest preset with C_1 + J_1 <= load * T. Sets `qualifies` on each entry."""
    choice = None
    for p in RAN_PRESETS:
        if p not in measured:
            continue
        m = measured[p]
        m["qualifies"] = qualifies(m, period_us, load)
        if m["qualifies"]:
            choice = p
    return choice


def scan_presets(presets, measure, period_us: float, load: float) -> tuple[str | None, dict]:
    """Measure presets smallest first and stop after the first one that does not qualify (a
    larger preset is a superset of the work of a smaller one). `measure(p)` returns the
    alone_stats dictionary of preset p. Returns (choice, measured)."""
    measured: dict = {}
    for p in [q for q in RAN_PRESETS if q in presets]:
        measured[p] = measure(p)
        if not qualifies(measured[p], period_us, load):
            break
    return select_preset(measured, period_us, load), measured


def assemble(cfg, timing, alone, rungs, rehearsal) -> dict:
    """Pure: build the calib.json dictionary from the measurements."""
    rho = cfg.calib.rho
    g = 1.0 + rho
    c_hat = g * max(alone["c1_us"], rehearsal["c_rh_us"])
    j_hat = g * rehearsal["j_rh_us"]
    w_hat, l_hat = [], []
    for c, w1 in enumerate(rungs["w1_us"]):
        if rehearsal["rehearsed"][c]:
            w_hat.append(g * max(w1, rehearsal["w_rh_us"][c]))
            l_hat.append(g * max(rungs["l1_us"][c], rehearsal["l_rh_us"][c]))
        else:
            w_hat.append(g * w1)
            l_hat.append(g * rungs["l1_us"][c])
    T, D = timing["period_us"], timing["deadline_us"]
    guard = cfg.modes.slotguard.guard_us
    gap = T - c_hat - j_hat - cfg.modes.static_tdm.guard_us
    static = None
    for r, w in zip(rungs["rungs"], w_hat):
        if w <= gap:
            static = r
    calib = {
        "schema": 1, "created": None, "tenant": rungs.get("tenant"), "short": None,
        "simulated": None,
        "timing": {"period_us": T, "deadline_us": D,
                   "tight_deadline_us": timing["tight_deadline_us"],
                   "relaxed": bool(timing.get("relaxed", False))},
        "ran": {"preset": alone["preset"], "n_kernels": alone.get("n_kernels"),
                "substitutions": alone.get("substitutions", []), "presets": alone["presets"]},
        "c1_us": alone["c1_us"], "c_rehearsal_us": rehearsal["c_rh_us"], "c_hat_us": c_hat,
        "j_hat_us": j_hat, "eps_c": max(alone["eps_c"], rehearsal["eps_c"]),
        "eps_j": rehearsal["eps_j"],
        "n_stall_excluded": alone["n_stall_excluded"] + rehearsal["n_stall_excluded"],
        "rungs": list(rungs["rungs"]), "w1_us": list(rungs["w1_us"]), "l1_us": list(rungs["l1_us"]),
        "w_hat_us": w_hat, "l_hat_us": l_hat, "rehearsed": list(rehearsal["rehearsed"]),
        "eps_w": list(rungs["eps_w"]), "beta_max_us": max(0.0, D - c_hat - j_hat),
        "gap_us": gap, "static_rung": static, "feasibility": "",
        "rho": rho, "k_out": cfg.calib.k_out if math.isfinite(cfg.calib.k_out) else "inf",
        "preset_load": cfg.calib.preset_load,
        "guard_us": guard, "cpu_guard_us": cfg.modes.slotguard.cpu_guard_us,
        "checks": {"a4_c_hat_le_period": bool(c_hat <= T),
                   "eps_c_ok": bool(max(alone["eps_c"], rehearsal["eps_c"]) <= 1e-3)},
        "note": NOTE,
    }
    calib["feasibility"] = feasibility_line(calib)
    return calib


def feasibility_line(calib: dict) -> str:
    gap = calib["gap_us"]
    wmin = min(calib["w_hat_us"])
    s = (f"gap = T - C_hat - J_hat - guard = {gap:.1f} us; smallest W_hat = {wmin:.1f} us; "
         f"beta_max = {calib['beta_max_us']:.1f} us; ")
    if gap < wmin:
        s += ("static reservation can never admit this tenant; the dynamic rule at beta = 0 "
              "admits only when a slot finishes early")
    else:
        s += f"static reservation rung = {calib['static_rung']}"
    return s


def make_gated(calib: dict, cfg, *, beta_us, static=False, adapt=False, select="largest") -> Gated:
    t = calib["timing"]
    auto = cfg.modes.slotguard_auto
    guard = cfg.modes.static_tdm.guard_us if static else cfg.modes.slotguard.guard_us
    return Gated(w_hat_ns=[_ns(w) for w in calib["w_hat_us"]],
                 l_hat_ns=[_ns(x) for x in calib["l_hat_us"]], c_hat_ns=_ns(calib["c_hat_us"]),
                 j_hat_ns=_ns(calib["j_hat_us"]), period_ns=_ns(t["period_us"]),
                 deadline_ns=_ns(t["deadline_us"]), beta_ns=_ns(beta_us), guard_ns=_ns(guard),
                 cpu_guard_ns=_ns(cfg.modes.slotguard.cpu_guard_us), select=select, static=static,
                 adapt=adapt, rho=cfg.calib.rho, backoff_init=auto.backoff_init,
                 backoff_max=auto.backoff_max)


def preset_line(p: str, m: dict) -> str:
    drop = f", {m['n_dropped']} slots dropped (does not fit the period)" if m.get(
        "n_dropped") else ""
    return (f"  preset {p}: C_1 = {m['c1_us']:.1f} us, J_1 = {m['j1_us']:.1f} us, "
            f"p50 = {m['p50_us']:.1f} us, eps_C = {m['eps_c']:.2e}{drop}")


def _infeasible_message(measured: dict, timing: dict, load: float = 0.5) -> str:
    lines = [f"calibration infeasible: no RAN preset has C_1 + J_1 <= {load:g} * T even at "
             f"T = {timing['period_us']:.0f} us"
             + (" (relaxed timing)." if timing.get("relaxed") else ".")]
    for p, m in measured.items():
        lines.append(preset_line(p, m))
    lines.append("(presets are scanned smallest first; the scan stops at the first one that does "
                 "not qualify. calib.preset_load sets the fraction; assumption A4 needs "
                 "(1 + rho) * C_1 <= T.)")
    lines.append(f"Environment checklist: {ENV_CHECKLIST}.")
    return "\n".join(lines)


def calibrate(session, *, short: bool) -> dict:
    cfg = session.cfg
    c = cfg.calib
    ran_slots, chunk_reps, rehearsal_s = (20000, 500, 10) if short else (
        c.ran_slots, c.chunk_reps, c.rehearsal_s)
    presets = list(RAN_PRESETS) if cfg.ran.preset == "auto" else [cfg.ran.preset]
    choice = None
    measured: dict = {}

    def measure(p):
        session.use_preset(p)
        m = measure_alone(session, ran_slots)
        m.update(session.preset_info())
        print(preset_line(p, m))
        return m

    for relaxed in (False, True):
        if relaxed:
            if session.timing["period_us"] >= RELAXED["period_us"]:
                break                      # already at or beyond the relaxed timing: infeasible
            print(f"no preset qualifies at T = {session.timing['period_us']:.0f} us "
                  f"(C_1 + J_1 <= {c.preset_load:g} * T); relaxing "
                  f"timing to T = 1000 us, D = 3000 us, D' = 1000 us (stated in every output)")
            session.set_timing(dict(RELAXED, relaxed=True))
        choice, measured = scan_presets(presets, measure, session.timing["period_us"],
                                        c.preset_load)
        if choice:
            break
    if choice is None:
        raise CalibrationInfeasible(_infeasible_message(measured, session.timing, c.preset_load))
    if session.preset != choice:
        session.use_preset(choice)
    sel = measured[choice]
    presets_out = {p: {"c1_us": m["c1_us"], "j1_us": m["j1_us"], "p50_us": m["p50_us"],
                       "p999_us": m["p999_us"], "max_us": m["max_us"], "eps_c": m["eps_c"],
                       "qualifies": m["qualifies"]} for p, m in measured.items()}
    alone = {"preset": choice, "presets": presets_out, "c1_us": sel["c1_us"],
             "j1_us": sel["j1_us"], "eps_c": sel["eps_c"],
             "n_stall_excluded": sel["n_stall_excluded"], "n_kernels": sel.get("n_kernels"),
             "substitutions": sel.get("substitutions", [])}
    tenant = session.tenant
    rr = {"tenant": tenant.name, "rungs": list(tenant.rungs), "w1_us": [], "l1_us": [], "eps_w": []}
    for idx in range(len(tenant.rungs)):
        m = measure_rung(session, idx, chunk_reps)
        rr["w1_us"].append(m["w1_us"])
        rr["l1_us"].append(m["l1_us"])
        rr["eps_w"].append(m["eps_w"])
    reh = rehearse(session, sel["c1_us"], rr["w1_us"], rr["l1_us"], rehearsal_s,
                   j1_us=sel["j1_us"])
    calib = assemble(cfg, session.timing, alone, rr, reh)
    calib.update(created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), tenant=tenant.name,
                 short=bool(short), simulated=bool(session.simulated))
    print_calibration(calib)
    return calib


def print_calibration(calib: dict) -> None:
    t = calib["timing"]
    sim = " [SIMULATED]" if calib.get("simulated") else ""
    print(f"calibration{sim}: preset {calib['ran']['preset']}, T = {t['period_us']:.0f} us, "
          f"D = {t['deadline_us']:.0f} us, D' = {t['tight_deadline_us']:.0f} us"
          + (" (RELAXED timing)" if t["relaxed"] else ""))
    print(f"  C_hat = {calib['c_hat_us']:.1f} us, J_hat = {calib['j_hat_us']:.1f} us, "
          f"bound at beta = 0: {calib['c_hat_us'] + calib['j_hat_us']:.1f} us")
    print("  rung      W_1 us   W_hat us  L_hat us  rehearsed")
    for r, w1, w, lh, rh in zip(calib["rungs"], calib["w1_us"], calib["w_hat_us"],
                                calib["l_hat_us"], calib["rehearsed"]):
        print(f"  {r:>6} {w1:>10.1f} {w:>10.1f} {lh:>9.1f}  {'yes' if rh else 'no'}")
    print(f"  disturbance rates: eps_C = {calib['eps_c']:.2e}, eps_J = {calib['eps_j']:.2e}, "
          f"stall-flagged samples excluded: {calib['n_stall_excluded']}")
    ch = calib["checks"]
    print(f"  check A4 (C_hat <= T): {'ok' if ch['a4_c_hat_le_period'] else 'FAILED'}; "
          f"check eps_C <= 1e-3: {'ok' if ch['eps_c_ok'] else 'FAILED (session INCONCLUSIVE)'}")
    print(f"  feasibility: {calib['feasibility']}")
    print(f"  {NOTE}")
