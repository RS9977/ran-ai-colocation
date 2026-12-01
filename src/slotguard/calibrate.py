"""Two-stage, measurement-based execution-time bounds (DESIGN 4.6). No torch import.

Every bound computed here is a declared quantile of the measured samples plus a margin (the
disturbance rule, DESIGN 4.6). These are measurement-based bounds, not proven worst cases: a bound
is exceeded at the platform's disturbance rate, which is measured with the RAN alone.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .analysis import block_diagnostics, percentile_censored, service_us, split_stats
from .clockstate import fmt as fmt_clock
from .config import RAN_PRESETS
from .dispatcher import chunk_capacity_for, levels_for, run_block
from .errors import BlockingCheckFailed, CalibrationInfeasible
from .policy import FreeRun, Gated, KeepAlive, NoAI

NOTE = "measurement-based bounds, not proven worst cases"
RELAXED = {"period_us": 1000.0, "deadline_us": 3000.0, "tight_deadline_us": 1000.0}
# Timings tried after the configured one, in this order (same ratios D = 3 T, D' = T). The second
# is a last resort: a disturbance that arrives at a rate per second, not per slot, hits a larger
# fraction of the slots when the period is longer.
RELAX_LADDER = (RELAXED,
                {"period_us": 2000.0, "deadline_us": 6000.0, "tight_deadline_us": 2000.0})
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


def bound_of(x: np.ndarray, quantile: float, k_out: float) -> tuple[float, float, int]:
    """The disturbance rule. Returns (bound, eps, n_above).

    `quantile` < 100: the bound is that nearest-rank percentile of the samples; the samples above
    it are the platform disturbances by declaration, and `eps` is their fraction (at most
    1 - quantile / 100). With fewer than 1 / (1 - quantile / 100) samples this is the maximum.
    An `inf` sample is an unfinished slot; it is kept, so too many of them give an infinite bound.
    `quantile` = 100: the maximum after the `k_out` rule (`robust_max`)."""
    x = np.asarray(x, dtype=np.float64)
    if quantile >= 100.0:
        return robust_max(x, k_out)
    if x.size == 0:
        return float("nan"), 0.0, 0
    b = percentile_censored(x, quantile)
    n_ab = int((x > b).sum())
    return b, n_ab / x.size, n_ab


def timing_ladder(timing: dict) -> list[dict]:
    """The configured timing, then the relaxed timings with a longer period."""
    out = [dict(timing)]
    out += [dict(r, relaxed=True) for r in RELAX_LADDER if r["period_us"] > timing["period_us"]]
    return out


def _ns(us: float) -> int:
    return int(round(us * 1000))


def _block_kwargs(session, n_slots: int, warmup: int) -> dict:
    t = session.timing
    cfg = session.cfg
    return dict(n_slots=n_slots + warmup, period_ns=_ns(t["period_us"]), warmup_slots=warmup,
                max_backlog=cfg.timing.max_backlog, stall_ns=_ns(cfg.timing.stall_us))


def _warmup_slots(session) -> int:
    return int(round(session.cfg.timing.warmup_s * 1e6 / session.timing["period_us"]))


def _checked(log):
    """Every calibration block must keep a complete chunk log."""
    if log.chunk_log_full:
        raise BlockingCheckFailed("chunk log full during calibration")
    return log


def _ka_policy(session, inner, ka: dict | None):
    """`inner` wrapped by the free-running keep-alive when the calibration measures with it."""
    if not ka:
        return inner
    sg = session.cfg.modes.slotguard
    return KeepAlive(inner, session.keepalive["idx"], w_ns=_ns(ka["w_us"]), l_ns=_ns(ka["l_us"]),
                     guard_ns=_ns(sg.guard_us), cpu_guard_ns=_ns(sg.cpu_guard_us),
                     min_interval_ns=_ns(session.keepalive["min_interval_us"]), gated=False)


def _clock_state(session):
    fn = getattr(session.env, "clock_state", None)
    return fn() if fn is not None else None


def filler_samples(log, idx: int, from_ns: int = 0) -> tuple[np.ndarray, np.ndarray, int]:
    """Durations and launch-call times (us) of the finished keep-alive filler chunks issued at or
    after `from_ns` (relative to t0; the end of the warm-up), and the number of those chunks
    whose duration is excluded because they carry the stall flag (launch calls are kept)."""
    sel = (log.c_rung_idx == idx) & (log.c_done_ns >= 0) & (log.c_issue_ns >= from_ns)
    ok = sel & (log.c_stall == 0)
    return ((log.c_done_ns[ok] - log.c_issue_ns[ok]) / 1000.0,
            (log.c_launch_done_ns[sel] - log.c_issue_ns[sel]) / 1000.0,
            int((sel & ~ok).sum()))


def measure_alone(session, n_slots, levels=None, ka: dict | None = None) -> dict:
    """Stage 1 for the current preset. `ka` (keep-alive on): `{"w_us", "l_us", "w_p50_us"}`, the
    free-running filler is issued whenever no slot is outstanding, so `C_1` contains the blocking
    of a slot by a running filler (the service time starts at the launch of the slot)."""
    c = session.cfg.calib
    warm = _warmup_slots(session)
    kw = _block_kwargs(session, int(n_slots), warm)
    lv = levels if levels is not None else levels_for("U", kw["n_slots"])
    if ka:
        # the free-running filler runs back to back: size the log by its typical duration
        kw["chunk_capacity"] = chunk_capacity_for(kw["n_slots"], kw["n_slots"] * kw["period_ns"],
                                                  _ns(ka["w_p50_us"]))
    clock_before = _clock_state(session)
    with session.region():
        log = _checked(run_block(session.backend_for(False), session.clock,
                                 _ka_policy(session, NoAI(), ka), levels=lv, **kw))
    clock_after = _clock_state(session)
    m = alone_stats(log, c.k_out, c.quantile, c.rho)
    m.update(clock_before=clock_before, clock_after=clock_after)
    if m["n_dropped"]:
        m["drop_diag"] = drop_summary(log, session.keepalive["idx"] if ka else None)
    if ka:
        w, lt, n_st = filler_samples(log, session.keepalive["idx"], warm * kw["period_ns"])
        m["ka_w_us"], m["ka_l_us"], m["ka_n_stall_excluded"] = w, lt, n_st
        m["ka_per_slot"] = float(w.size + n_st) / m["n"] if m["n"] else 0.0
    return m


def drop_summary(log, ka_idx: int | None) -> str:
    """The one-line `analysis.block_diagnostics` summary of a block with dropped slots; never
    raises."""
    try:
        return block_diagnostics(log, ka_idx=ka_idx)["summary"]
    except Exception as e:  # reported, never fatal
        return f"diagnostics failed ({type(e).__name__}: {e})"


def drops_line(m: dict) -> str | None:
    """The line under a preset line when its RAN-alone block dropped slots, else None."""
    return f"      drops: {m['drop_diag']}" if m.get("drop_diag") else None


def alone_stats(log, k_out: float, quantile: float = 99.9, rho: float = 0.25) -> dict:
    """Stage-1 numbers of one RAN-alone block. Pure; also used by probe P7.

    `C_1` is the disturbance-rule bound of the *service* time (`analysis.service_us`: time queued
    behind the previous slot is not execution time; assumption A1 is stated the same way).
    `n_queued` counts the slots that were launched while their predecessor was still running.
    `n_dropped` > 0 (backlog cap reached) means the slot does not fit the period at all."""
    ms = (log.s_warmup == 0) & (log.s_dropped == 0)
    st = log.s_cpu_stall == 1
    fin = log.s_done_ns >= 0
    S = service_us(log.s_submit_done_ns, log.s_done_ns)
    X = np.where(fin, (log.s_done_ns - log.s_submit_done_ns) / 1000.0, np.inf)
    J = (log.s_submit_done_ns - log.s_release_ns) / 1000.0
    R = np.where(fin, (log.s_done_ns - log.s_release_ns) / 1000.0, np.inf)
    use = ms & ~st
    xs = S[use]
    c1, eps_c, _ = bound_of(xs, quantile, k_out)
    j1, eps_j, _ = bound_of(J[use], quantile, k_out)
    n = int(use.sum())
    dropped = (log.s_warmup == 0) & (log.s_dropped == 1)
    n_drop = int(dropped.sum())
    rel = log.s_release_ns
    period_ns = int(rel[1] - rel[0]) if rel.size > 1 else 0
    c_marg = (1.0 + rho) * c1
    return {"c1_us": c1, "j1_us": j1, "p50_us": percentile_censored(xs, 50),
            "p99_us": percentile_censored(xs, 99), "p999_us": percentile_censored(xs, 99.9),
            "p9999_us": percentile_censored(xs, 99.99),
            "max_us": float(xs.max()) if xs.size else None,
            "r_p50_us": percentile_censored(R[use], 50),
            "eps_c": eps_c, "eps_j": eps_j,
            "eps_c_margin": float((xs > c_marg).sum()) / n if n else 0.0,
            "n_queued": int((X[use] > xs + 1e-6).sum()),
            "n_stall_excluded": int((ms & st).sum()),
            "n": n, "n_dropped": n_drop, "n_dropped_stall": int((dropped & st).sum()),
            "split": split_stats(log, use, period_ns), "completed": log.completed}


def measure_rung(session, rung_idx, reps, *, min_s=None, warm_s=None) -> dict:
    """Stage 1 for one rung (DESIGN 4.6): free-running chunks, one at a time. A warm prefix of
    `warm_s` seconds is run and discarded (no gap before the measured part), and the measured
    part lasts at least `min_s` seconds, so that short chunks are not measured on a GPU that has
    not left its idle clock. Defaults: `calib.rung_warm_s`, `calib.rung_min_s` on a GPU session;
    0, 0 on a simulated one (virtual time has no clock state)."""
    c = session.cfg.calib
    k_out, qt = c.k_out, c.quantile
    if min_s is None:
        min_s = 0.0 if session.simulated else float(c.rung_min_s)
    if warm_s is None:
        warm_s = 0.0 if session.simulated else float(c.rung_warm_s)
    T = session.timing["period_us"]
    backend = session.backend_for(False)
    with session.region():
        pilot = _checked(run_block(backend, session.clock, FreeRun(rung_idx, 1), n_slots=100000,
                                   period_ns=_ns(T), ran_enabled=False, max_chunks=3,
                                   start_delay_ns=0))
    est_us = max(1.0, float(np.max(pilot.c_done_ns - pilot.c_issue_ns)) / 1000.0)
    n_old = int(min(reps, max(20, 2e6 / est_us)))
    n = int(min(200000, max(n_old, math.ceil(min_s * 1e6 / est_us))))
    n_warm = int(math.ceil(warm_s * 1e6 / est_us))
    total = n_warm + n
    n_slots = int(math.ceil(4 * total * est_us / T)) + 200
    with session.region():
        log = _checked(run_block(backend, session.clock, FreeRun(rung_idx, 1), n_slots=n_slots,
                                 period_ns=_ns(T), ran_enabled=False, max_chunks=total,
                                 chunk_capacity=total + 16, start_delay_ns=0))
    keep = np.arange(log.c_issue_ns.size) >= n_warm
    fin = (log.c_done_ns >= 0) & keep
    ok = fin & (log.c_stall == 0)          # a chunk the host did not observe: no duration sample
    w = (log.c_done_ns[ok] - log.c_issue_ns[ok]) / 1000.0
    lt = ((log.c_launch_done_ns - log.c_issue_ns) / 1000.0)[keep]
    w1, eps, _ = bound_of(w, qt, k_out)
    l1, _, _ = bound_of(lt, qt, k_out)
    return {"w1_us": w1, "l1_us": l1, "eps_w": eps, "n": int(w.size), "n_warm": n_warm,
            "w_p50_us": percentile_censored(w, 50), "n_stall_excluded": int((fin & ~ok).sum())}


def measure_filler(session, reps, *, min_s=None, warm_s=None) -> dict:
    """Keep-alive stage 0: the `measure_rung` rule applied to the filler."""
    return measure_rung(session, session.keepalive["idx"], reps, min_s=min_s, warm_s=warm_s)


def rehearse(session, c1_us, w1_us, l1_us, seconds, *, j1_us, ka: dict | None = None) -> dict:
    """Stage 2: gated policy at beta = 0, round-robin over the fitting rungs, bounds 2x stage 1.
    With keep-alive (`ka`, as in `measure_alone`) the gated policy is wrapped by it."""
    cfg = session.cfg
    k_out, qt = cfg.calib.k_out, cfg.calib.quantile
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
    min_w = min(list(w1_us) + ([ka["w_p50_us"]] if ka else []))
    cap = chunk_capacity_for(kw["n_slots"], dur_ns, _ns(min_w))
    with session.region():
        log = _checked(run_block(session.backend_for(True), session.clock,
                                 _ka_policy(session, pol, ka),
                                 levels=levels_for("U", kw["n_slots"]), chunk_capacity=cap, **kw))
    ms = (log.s_warmup == 0) & (log.s_dropped == 0)
    st = log.s_cpu_stall == 1
    use = ms & ~st
    fin = log.s_done_ns >= 0
    X = service_us(log.s_submit_done_ns, log.s_done_ns)[use]
    J = ((log.s_submit_done_ns - log.s_release_ns) / 1000.0)[use]
    c_rh, eps_c, _ = bound_of(X, qt, k_out)
    j_rh, eps_j, _ = bound_of(J, qt, k_out)
    nr = len(w1_us)
    w_rh, l_rh, rehearsed = [None] * nr, [None] * nr, [False] * nr
    cdone = log.c_done_ns >= 0
    cok = cdone & (log.c_stall == 0)
    n_cst = 0
    for c in range(nr):
        sel = (log.c_rung_idx == c) & cdone
        ok = sel & cok
        n_cst += int((sel & ~ok).sum())
        if ok.any():
            rehearsed[c] = True
            w_rh[c] = bound_of((log.c_done_ns[ok] - log.c_issue_ns[ok]) / 1000.0, qt, k_out)[0]
            l_rh[c] = bound_of((log.c_launch_done_ns[sel] - log.c_issue_ns[sel]) / 1000.0,
                               qt, k_out)[0]
    out = {"c_rh_us": c_rh, "j_rh_us": j_rh, "eps_c": eps_c, "eps_j": eps_j, "w_rh_us": w_rh,
           "l_rh_us": l_rh, "rehearsed": rehearsed, "n_stall_excluded": int((ms & st).sum()),
           "n_chunks": int((log.c_rung_idx < nr).sum()), "misses": int((~fin[ms]).sum())}
    if ka:
        w, lt, n_st = filler_samples(log, session.keepalive["idx"], warm * kw["period_ns"])
        out["ka_w_rh_us"] = bound_of(w, qt, k_out)[0] if w.size else None
        out["ka_l_rh_us"] = bound_of(lt, qt, k_out)[0] if lt.size else None
        out["n_keepalive"] = int(w.size + n_st)
        n_cst += n_st
    out["n_chunk_stall_excluded"] = n_cst
    return out


def assess(m: dict, period_us: float, deadline_us: float, load: float = 0.5,
           rho: float = 0.25) -> dict:
    """Judge one preset from its stage-1 numbers and store the verdicts in `m`.

    `guarantee`: what the bound needs. A4 with the margin, `(1 + rho) * C_1 <= T`, and the bound
    at beta = 0 within the deadline, `(1 + rho) * (C_1 + J_1) <= D`; no dropped slot.
    `load_ok`: what AI throughput needs, which is a statement about the typical slot, not the
    worst one: the median response leaves `1 - load` of the period free, `p50(R) <= load * T`.
    `qualifies`: both."""
    g = 1.0 + rho
    c1, j1 = float(m["c1_us"]), float(m["j1_us"])
    typ = m.get("r_p50_us")
    typ = c1 + j1 if typ is None else float(typ)
    m["a4_ok"] = bool(g * c1 <= period_us)
    m["deadline_ok"] = bool(g * (c1 + j1) <= deadline_us)
    m["guarantee"] = bool(m["a4_ok"] and m["deadline_ok"] and not m.get("n_dropped"))
    m["load_ok"] = bool(typ <= load * period_us)
    m["qualifies"] = bool(m["guarantee"] and m["load_ok"])
    return m


def select_preset(measured: dict, period_us: float, deadline_us: float, load: float = 0.5,
                  rho: float = 0.25) -> str | None:
    """Largest preset that qualifies (guarantee conditions and typical load). If none does, the
    smallest preset that meets the guarantee conditions: the guarantee does not depend on the
    load rule, only the room left for AI work does, and that is reported. None if no preset
    meets the guarantee conditions (the timing must then be relaxed)."""
    choice = fallback = None
    for p in RAN_PRESETS:
        if p not in measured:
            continue
        m = assess(measured[p], period_us, deadline_us, load, rho)
        if m["qualifies"]:
            choice = p
        elif m["guarantee"] and fallback is None:
            fallback = p
    return choice or fallback


def scan_presets(presets, measure, period_us: float, deadline_us: float, load: float = 0.5,
                 rho: float = 0.25) -> tuple[str | None, dict]:
    """Measure presets smallest first and stop after the first one that does not qualify (a
    larger preset is a superset of the work of a smaller one). `measure(p)` returns the
    alone_stats dictionary of preset p. Returns (choice, measured)."""
    measured: dict = {}
    for p in [q for q in RAN_PRESETS if q in presets]:
        measured[p] = assess(measure(p), period_us, deadline_us, load, rho)
        if not measured[p]["qualifies"]:
            break
    return select_preset(measured, period_us, deadline_us, load, rho), measured


def keepalive_entry(cfg, filler: dict | None, stage1: dict | None, rehearsal: dict) -> dict:
    """Pure: the calib.json `keepalive` entry. `filler` = stage 0 (`measure_rung` result on the
    filler), `stage1` = the selected preset's RAN-alone stats; None = keep-alive off."""
    if not filler:
        return {"enabled": False}
    k = cfg.calib
    g = 1.0 + k.rho

    def b(x):
        x = np.asarray(x if x is not None else [], dtype=np.float64)
        return bound_of(x, k.quantile, k.k_out)[0] if x.size else 0.0
    ws = [filler["w1_us"], b(stage1.get("ka_w_us")), rehearsal.get("ka_w_rh_us") or 0.0]
    ls = [filler["l1_us"], b(stage1.get("ka_l_us")), rehearsal.get("ka_l_rh_us") or 0.0]
    ka = cfg.platform.keepalive
    return {"enabled": True, "mode": "free", "size": int(ka.size),
            "min_interval_us": float(ka.min_interval_us),
            "w1_us": filler["w1_us"], "l1_us": filler["l1_us"], "w_p50_us": filler["w_p50_us"],
            "w_hat_us": g * max(ws), "l_hat_us": g * max(ls),
            "per_slot": float(stage1.get("ka_per_slot") or 0.0), "eps_w": filler["eps_w"]}


def assemble(cfg, timing, alone, rungs, rehearsal, keepalive: dict | None = None) -> dict:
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
    eps_target = 1e-3 if cfg.calib.quantile >= 100 else 1.0 - cfg.calib.quantile / 100.0
    r_p50 = alone.get("r_p50_us")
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
        "eps_j": rehearsal["eps_j"], "eps_target": eps_target,
        "eps_c_margin": alone.get("eps_c_margin"), "quantile": cfg.calib.quantile,
        "r_p50_us": r_p50, "typical_gap_us": None if r_p50 is None else T - r_p50,
        "load_ok": alone.get("load_ok"),
        "n_stall_excluded": alone["n_stall_excluded"] + rehearsal["n_stall_excluded"],
        "rungs": list(rungs["rungs"]), "w1_us": list(rungs["w1_us"]), "l1_us": list(rungs["l1_us"]),
        "w_p50_us": list(rungs.get("w_p50_us") or []),
        "w_hat_us": w_hat, "l_hat_us": l_hat, "rehearsed": list(rehearsal["rehearsed"]),
        "eps_w": list(rungs["eps_w"]), "beta_max_us": max(0.0, D - c_hat - j_hat),
        "gap_us": gap, "static_rung": static, "feasibility": "",
        "rho": rho, "k_out": cfg.calib.k_out if math.isfinite(cfg.calib.k_out) else "inf",
        "preset_load": cfg.calib.preset_load,
        "guard_us": guard, "cpu_guard_us": cfg.modes.slotguard.cpu_guard_us,
        "checks": {"a4_c_hat_le_period": bool(c_hat <= T),
                   "bound_le_deadline": bool(c_hat + j_hat <= D),
                   "eps_c_ok": bool(max(alone["eps_c"], rehearsal["eps_c"])
                                    <= eps_target * (1 + 1e-9))},
        "note": NOTE,
        "keepalive": keepalive or {"enabled": False},
    }
    calib["feasibility"] = feasibility_line(calib)
    return calib


def feasibility_line(calib: dict) -> str:
    gap = calib["gap_us"]
    wmin = min(calib["w_hat_us"])
    s = (f"gap = T - C_hat - J_hat - guard = {gap:.1f} us; smallest W_hat = {wmin:.1f} us; "
         f"beta_max = {calib['beta_max_us']:.1f} us; ")
    typ = calib.get("typical_gap_us")
    if typ is not None:
        s += f"typical free time per period T - p50(R) = {typ:.1f} us; "
    if gap < wmin:
        s += ("static reservation can never admit this tenant; the dynamic rule at beta = 0 "
              "admits only when a slot finishes early")
        if typ is not None and typ - calib["guard_us"] < wmin:
            s += " (and the typical slot leaves no room either: expect almost no AI work)"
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


def _yn(ok: bool) -> str:
    return "ok" if ok else "NO"


def _v(x, f="{:.1f}") -> str:
    return "n/a" if x is None else f.format(x)


def split_text(sp: dict) -> str:
    return (f"GPU span p10 / p50 = {_v(sp.get('g_p10'))} / {_v(sp.get('g_p50'))} us (first s "
            f"{_v(sp.get('g_first'))}, last s {_v(sp.get('g_last'))}), launch-to-start p50 / p99 "
            f"= {_v(sp.get('a_p50'))} / {_v(sp.get('a_p99'))} us, host exec - GPU span p50 / p99 = "
            f"{_v(sp.get('eg_p50'))} / {_v(sp.get('eg_p99'))} us, detection uncertainty p99 / max "
            f"= {_v(sp.get('u_p99'))} / {_v(sp.get('u_max'))} us")


def preset_line(p: str, m: dict) -> str:
    drop = f", {m['n_dropped']} slots dropped (does not fit the period)" if m.get(
        "n_dropped") else ""
    if m.get("n_dropped") and "n_dropped_stall" in m:
        drop += f", of the dropped slots {m['n_dropped_stall']} after a CPU stall"
    s = (f"  preset {p}: C_1 = {m['c1_us']:.1f} us, J_1 = {m['j1_us']:.1f} us, service p50 / p99 / "
         f"p99.9 / p99.99 / max = {m['p50_us']:.1f} / {m.get('p99_us', float('nan')):.1f} / "
         f"{m['p999_us']:.1f} / {m.get('p9999_us', float('nan')):.1f} / "
         f"{m['max_us'] if m['max_us'] is not None else float('nan'):.1f} us, "
         f"eps_C = {m['eps_c']:.2e}, launched behind a running slot: {m.get('n_queued', 0)}{drop}")
    if "guarantee" in m:
        s += (f"; A4 {_yn(m['a4_ok'])}, bound <= D {_yn(m['deadline_ok'])}, typical load "
              f"(p50 R = {m.get('r_p50_us', float('nan')):.1f} us) {_yn(m['load_ok'])}")
    if m.get("split"):
        s += "; " + split_text(m["split"])
    return s


def clock_line(m: dict) -> str | None:
    """The second line under a preset line, or None when the clock state was not read."""
    b, a = m.get("clock_before"), m.get("clock_after")
    if b is None and a is None:
        return None
    return (f"    clock state before / after the block (read with the GPU idle): {fmt_clock(b)} / "
            f"{fmt_clock(a)}")


def _infeasible_message(measured_by_timing: list, cfg) -> str:
    c = cfg.calib
    g = 1.0 + c.rho
    rule = (f"p{c.quantile:g} of the service time" if c.quantile < 100
            else "maximum after the k_out rule")
    lines = [f"calibration infeasible: at no timing does a RAN preset meet the guarantee "
             f"conditions {g:g} * C_1 <= T (A4) and {g:g} * (C_1 + J_1) <= D, with "
             f"C_1 = {rule}."]
    for timing, measured in measured_by_timing:
        lines.append(f" T = {timing['period_us']:.0f} us, D = {timing['deadline_us']:.0f} us"
                     + (" (relaxed timing):" if timing.get("relaxed") else ":"))
        for p, m in measured.items():
            lines.append(preset_line(p, m))
            dl = drops_line(m)
            if dl:
                lines.append(dl)
    lines.append("(presets are scanned smallest first; the scan stops at the first one that does "
                 "not qualify. The service-time percentiles above show which calib.quantile "
                 "would be feasible; the chosen quantile is part of the claim.)")
    lines.append(f"Environment checklist: {ENV_CHECKLIST}.")
    return "\n".join(lines)


def calibrate(session, *, short: bool) -> dict:
    cfg = session.cfg
    c = cfg.calib
    ran_slots, chunk_reps, rehearsal_s = (20000, 500, 10) if short else (
        c.ran_slots, c.chunk_reps, c.rehearsal_s)
    presets = list(RAN_PRESETS) if cfg.ran.preset == "auto" else [cfg.ran.preset]
    # --short shortens the rung measurement on a GPU session (simulated: no minimum, see
    # measure_rung)
    rung_min = 0.5 if (short and not session.simulated) else None
    choice = None
    measured: dict = {}
    tried: list = []
    filler = ka = None
    n_cst = 0                     # chunk duration samples excluded after a host stall
    if getattr(session, "keepalive", None):
        filler = measure_filler(session, chunk_reps, min_s=rung_min)       # stage 0
        n_cst += filler["n_stall_excluded"]
        # free-running (no admission test): these feed only the static reservation's turn test
        # and, with the p50, the chunk-log capacity
        ka = {"w_us": filler["w1_us"], "l_us": filler["l1_us"], "w_p50_us": filler["w_p50_us"]}

    def measure(p):
        session.use_preset(p)
        m = measure_alone(session, ran_slots, ka=ka)
        m.update(session.preset_info())
        t = session.timing
        print(preset_line(p, assess(m, t["period_us"], t["deadline_us"], c.preset_load, c.rho)))
        cl = clock_line(m)
        if cl:
            print(cl)
        dl = drops_line(m)
        if dl:
            print(dl)
        return m

    for timing in timing_ladder(session.timing):
        if tried:
            print(f"no preset meets the guarantee conditions at T = "
                  f"{session.timing['period_us']:.0f} us; relaxing timing to T = "
                  f"{timing['period_us']:.0f} us, D = {timing['deadline_us']:.0f} us, D' = "
                  f"{timing['tight_deadline_us']:.0f} us (stated in every output)")
            session.set_timing(timing)
        t = session.timing
        choice, measured = scan_presets(presets, measure, t["period_us"], t["deadline_us"],
                                        c.preset_load, c.rho)
        tried.append((dict(t), measured))
        if choice:
            break
    if choice is None:
        raise CalibrationInfeasible(_infeasible_message(tried, cfg))
    if session.preset != choice:
        session.use_preset(choice)
    sel = measured[choice]
    if not sel["load_ok"]:
        print(f"preset {choice} meets the guarantee conditions but not the typical-load rule "
              f"(p50 R = {sel['r_p50_us']:.1f} us > {c.preset_load:g} * T): the bound is "
              f"unaffected, little time is left for AI work; see the feasibility line")
    keys = ("c1_us", "j1_us", "p50_us", "p99_us", "p999_us", "p9999_us", "max_us", "r_p50_us",
            "eps_c", "n_queued", "a4_ok", "deadline_ok", "load_ok", "guarantee", "qualifies")
    presets_out = {p: {k: m.get(k) for k in keys} for p, m in measured.items()}
    for p, m in measured.items():
        if m.get("drop_diag"):
            presets_out[p]["drop_diag"] = m["drop_diag"]
    alone = {"preset": choice, "presets": presets_out, "c1_us": sel["c1_us"],
             "j1_us": sel["j1_us"], "eps_c": sel["eps_c"],
             "eps_c_margin": sel.get("eps_c_margin"), "r_p50_us": sel.get("r_p50_us"),
             "load_ok": sel["load_ok"],
             "n_stall_excluded": sel["n_stall_excluded"], "n_kernels": sel.get("n_kernels"),
             "substitutions": sel.get("substitutions", [])}
    tenant = session.tenant
    rr = {"tenant": tenant.name, "rungs": list(tenant.rungs), "w1_us": [], "l1_us": [], "eps_w": [],
          "w_p50_us": []}
    for idx in range(len(tenant.rungs)):
        m = measure_rung(session, idx, chunk_reps, min_s=rung_min)
        rr["w1_us"].append(m["w1_us"])
        rr["l1_us"].append(m["l1_us"])
        rr["eps_w"].append(m["eps_w"])
        rr["w_p50_us"].append(m["w_p50_us"])
        n_cst += m["n_stall_excluded"]
    reh = rehearse(session, sel["c1_us"], rr["w1_us"], rr["l1_us"], rehearsal_s,
                   j1_us=sel["j1_us"], ka=ka)
    calib = assemble(cfg, session.timing, alone, rr, reh,
                     keepalive_entry(cfg, filler, sel, reh) if filler else None)
    n_cst += reh["n_chunk_stall_excluded"] + int(sel.get("ka_n_stall_excluded", 0))
    calib.update(created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), tenant=tenant.name,
                 short=bool(short), simulated=bool(session.simulated),
                 n_chunk_stall_excluded=n_cst)
    print_calibration(calib)
    return calib


def monotone_note(rungs, w1) -> str | None:
    """One line if a smaller rung has a larger W_1 than a larger rung (the pair with the largest
    ratio is named), else None."""
    worst = None
    for i in range(len(rungs)):
        for j in range(i + 1, len(rungs)):
            if w1[i] > w1[j] > 0:
                r = w1[i] / w1[j]
                if worst is None or r > worst[0]:
                    worst = (r, rungs[i], rungs[j])
    if worst is None:
        return None
    return (f"note: W_1 is not monotone in the rung size ({worst[1]} > {worst[2]}): short chunks "
            f"are dominated by launch latency and clock state")


def print_calibration(calib: dict) -> None:
    t = calib["timing"]
    sim = " [SIMULATED]" if calib.get("simulated") else ""
    ka = calib.get("keepalive") or {}
    print(f"calibration{sim}: preset {calib['ran']['preset']}, T = {t['period_us']:.0f} us, "
          f"D = {t['deadline_us']:.0f} us, D' = {t['tight_deadline_us']:.0f} us"
          + (" (RELAXED timing)" if t["relaxed"] else "")
          + (" | keep-alive ON (free-running filler)" if ka.get("enabled") else ""))
    if ka.get("enabled"):
        print(f"  keep-alive: free-running filler matmul n = {ka['size']} (W p50 = "
              f"{_v(ka.get('w_p50_us'))} us, W_hat = {ka['w_hat_us']:.1f} us), "
              f"{ka['per_slot']:.2f} per slot; the GPU is never idle between slots, and the "
              f"blocking of a slot by a running filler is inside C_1 (opt-in; the results "
              f"describe this platform with the filler load)")
    print(f"  C_hat = {calib['c_hat_us']:.1f} us, J_hat = {calib['j_hat_us']:.1f} us, "
          f"bound at beta = 0: {calib['c_hat_us'] + calib['j_hat_us']:.1f} us")
    print("  rung    W p50 us    W_1 us   W_hat us  L_hat us  rehearsed")
    p50 = calib.get("w_p50_us") or [float("nan")] * len(calib["rungs"])
    for r, wp, w1, w, lh, rh in zip(calib["rungs"], p50, calib["w1_us"], calib["w_hat_us"],
                                    calib["l_hat_us"], calib["rehearsed"]):
        print(f"  {r:>6} {wp:>10.1f} {w1:>10.1f} {w:>10.1f} {lh:>9.1f}  {'yes' if rh else 'no'}")
    note = monotone_note(calib["rungs"], calib["w1_us"])
    if note:
        print(note)
    q = calib.get("quantile", 100)
    rule = (f"bounds are p{q:g} of the samples times (1 + rho)" if q < 100
            else "bounds are maxima after the k_out rule times (1 + rho)")
    em = calib.get("eps_c_margin")
    print(f"  disturbance rule: {rule}; samples above the quantile: eps_C = "
          f"{calib['eps_c']:.2e}, eps_J = {calib['eps_j']:.2e}"
          + (f"; RAN-alone slots above (1 + rho) * C_1: {em:.2e}" if em is not None else "")
          + f"; stall-flagged samples excluded: {calib['n_stall_excluded']}"
          + f"; chunk samples excluded after a host stall: "
            f"{calib.get('n_chunk_stall_excluded', 0)}")
    ch = calib["checks"]
    bad = "FAILED (session INCONCLUSIVE)"
    print(f"  check A4 (C_hat <= T): {'ok' if ch['a4_c_hat_le_period'] else bad}; "
          f"check C_hat + J_hat <= D: {'ok' if ch['bound_le_deadline'] else bad}; "
          f"check eps_C <= {calib.get('eps_target', 1e-3):g}: "
          f"{'ok' if ch['eps_c_ok'] else bad}")
    print(f"  feasibility: {calib['feasibility']}")
    print(f"  {NOTE}")
