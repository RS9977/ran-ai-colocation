"""RESULTS.md: a one-page account of one run, generated from the run's own files.

Every number is read from the run (`analysis.session_from_run`, `analysis.evaluate_claims`,
`calib.json`, `meta.json`); this module contains no measured value. Plain ASCII Markdown. No
verdict word is generated that is not a claim result or a count. No torch, no matplotlib.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

from . import analysis as _an
from .analysis import evaluate_claims, rule_of_three, session_from_run
from .errors import BadInput

SECTIONS = ("1. Setup", "2. Interference", "3. Existing knobs", "4. Gated admission",
            "5. Scope", "6. All blocks", "7. Chunk audit detail")
AUDIT_NOTE = ("Reported only: no claim and no check uses this section. Durations are issue to "
              "completion detection, in us; chunks with a host-stall flag are counted apart.")
BIN_S = 10.0
SLOT_30KHZ_US = 500.0       # one slot at 30 kHz subcarrier spacing (the reference scale)


# ----------------------------------------------------------------------------- formatting

def _num(v) -> float | None:
    if v in ("", None):
        return None
    if isinstance(v, str):
        if v in ("inf", "-inf"):
            return float(v)
        try:
            return float(v)
        except ValueError:
            return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _us(v) -> str:
    """A time in us: `inf`, no decimals from 100 us, one decimal below; `-` when missing."""
    f = _num(v)
    if f is None:
        return "-"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    return f"{f:.0f}" if abs(f) >= 100 else f"{f:.1f}"


def _g(v, nd: int = 2) -> str:
    f = _num(v)
    if f is None:
        return "-"
    if math.isinf(f):
        return "inf"
    return f"{f:.{nd}f}"


def _int(v) -> str:
    f = _num(v)
    return "-" if f is None else str(int(f))


def _pct(v) -> str:
    f = _num(v)
    return "-" if f is None or math.isinf(f) else f"{f:.0%}"


def _e(v) -> str:
    f = _num(v)
    return "-" if f is None else f"{f:.2e}"


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def _ascii(text: str) -> str:
    return text.encode("ascii", errors="replace").decode("ascii")


# ----------------------------------------------------------------------------- pooling

def _sum(rows, key) -> int:
    return int(sum(_num(r.get(key)) or 0 for r in rows))


def _max(rows, key) -> float | None:
    v = [x for x in (_num(r.get(key)) for r in rows) if x is not None]
    return max(v) if v else None


def _median(rows, key) -> float | None:
    v = [x for x in (_num(r.get(key)) for r in rows) if x is not None]
    return float(np.median(v)) if v else None


def _mean(rows, key) -> float | None:
    v = [x for x in (_num(r.get(key)) for r in rows) if x is not None and math.isfinite(x)]
    return float(np.mean(v)) if v else None


def pool(rows: list[dict]) -> dict:
    """One table line from the valid blocks of one condition: slots, misses and counts are sums;
    R p50 is the median of the blocks' p50; R p99.9 and R max are maxima over the blocks;
    throughput is the mean of ai_norm."""
    n = _sum(rows, "n_slots")
    return {
        "n": n, "miss": _sum(rows, "n_miss"), "miss_t": _sum(rows, "n_miss_tight"),
        "miss_ns": _sum(rows, "n_miss_nostall"), "drop": _sum(rows, "n_drop"),
        "viol": _sum(rows, "n_bound_viol"), "r50": _median(rows, "resp_p50"),
        "r999": _max(rows, "resp_p999"), "rmax": _max(rows, "resp_max"),
        "tight": _max(rows, "tightness"), "norm": _mean(rows, "ai_norm"),
        "chunks": _sum(rows, "n_chunks"), "over": _sum(rows, "n_overrun"),
        "cross": _sum(rows, "n_overrun_cross"), "excess": _max(rows, "overrun_excess_max_us"),
        "chunk_p50": _median(rows, "chunk_p50_us"), "bound": _max(rows, "bound_us"),
        "blocks": len(rows),
    }


def _kn(k: int, n: int) -> str:
    return f"{k} / {n}"


def _valid(rows):
    return [r for r in rows if r.get("valid", 1)]


def _sel(rows, mode, *, soak=False, pattern="U", beta=None):
    out = []
    for r in _valid(rows):
        if r.get("mode") != mode or bool(int(_num(r.get("soak")) or 0)) != soak:
            continue
        if pattern is not None and (r.get("pattern") or "U") != pattern:
            continue
        if beta is not None and (_num(r.get("beta_us")) or 0.0) != beta:
            continue
        out.append(r)
    return out


def _rung_lines(rungs: list[tuple[int, dict]], label: str, miss_key: str) -> str:
    ok = [(r, p) for r, p in rungs if p["n"] and p[miss_key] == 0]
    if not ok:
        return f"largest rung without a miss at {label}: none"
    r, p = max(ok, key=lambda x: x[0])
    return (f"largest rung without a miss at {label}: r{r} (throughput {_g(p['norm'])}, "
            f"R max {_us(p['rmax'])} us)")


# ----------------------------------------------------------------------------- one run

def _flag(claims: dict) -> str:
    if claims.get("simulated"):
        return "[SIMULATED]"
    if claims.get("demo"):
        return "[demo, not valid for claims]"
    return "[valid for claims]"


def _reference_line(T) -> str:
    t = _num(T)
    x = f"{t / SLOT_30KHZ_US:g}" if t else "-"
    return (f"reference: one slot of 30 kHz subcarrier spacing is {SLOT_30KHZ_US:.0f} us; "
            f"T here is {x} times that")


def report_text(s, claims: dict, meta: dict | None, calib: dict | None = None) -> str:
    """The Markdown section of one session (`SessionData` `s`, its `evaluate_claims([s])`, the
    run's meta.json and calib.json; calib defaults to `s.calib`)."""
    meta = meta or {}
    cal = calib if calib is not None else (s.calib or {})
    rows = list(s.rows)
    cl = claims["claims"]
    A, B, C = cl["A"], cl["B"], cl["C"]
    st = (claims.get("sessions") or [{}])[0]
    t = cal.get("timing") or {}
    T, D, Dt = t.get("period_us"), t.get("deadline_us"), t.get("tight_deadline_us")
    cfg = meta.get("config") if isinstance(meta.get("config"), dict) else {}
    L: list[str] = [f"# SlotGuard results: {s.run_id} {_flag(claims)}", ""]

    # ---- 1. Setup
    dev = meta.get("device") or {}
    ver = meta.get("versions") or {}
    ka = cal.get("keepalive") or {}
    ran = cal.get("ran") or {}
    L += [f"## {SECTIONS[0]}", ""]
    L.append(f"- device: {dev.get('name') or '-'}, {dev.get('sm_count') or '-'} SMs; driver "
             f"{meta.get('driver') or '-'}; kernel {meta.get('wsl_kernel') or '-'}; torch "
             f"{ver.get('torch') or '-'}; git commit {meta.get('git_commit') or '-'}")
    L.append(f"- RAN stand-in: preset {ran.get('preset') or '-'}, "
             f"{_int(ran.get('n_kernels'))} kernels per slot; T = {_us(T)} us, D = {_us(D)} us, "
             f"D' = {_us(Dt)} us" + (" (RELAXED timing)" if t.get("relaxed") else ""))
    L.append(f"- {_reference_line(T)}")
    if ka.get("enabled"):
        L.append(f"- keep-alive ON: a free-running filler kernel (n = {ka.get('size', '-')}) runs "
                 f"whenever no slot and no AI chunk is outstanding, so the GPU is never idle; "
                 f"the results describe this platform with that background load")
    else:
        L.append("- keep-alive OFF: the GPU idles between slots when no AI work runs")
    reg = [r for r in rows if not int(_num(r.get("soak")) or 0)]
    reps = sorted({int(_num(r.get("rep")) or 0) for r in reg})
    alone_reg = _sel(rows, "alone", pattern=None)
    blk_s = (pool(alone_reg[:1])["n"] * float(T) / 1e6) if (alone_reg and _num(T)) else None
    soak = [r for r in _valid(rows) if int(_num(r.get("soak")) or 0)]
    soak_min = (max(_num(r.get("n_slots")) or 0 for r in soak) * float(T) / 60e6
                if soak and _num(T) else 0.0)
    warm = (cfg.get("timing") or {}).get("warmup_s")
    L.append(f"- tenant {s.tenant}, rungs {cal.get('rungs') or '-'}; blocks of "
             f"{_g(blk_s, 1)} s measured" + (f" (+ {warm:g} s warm-up)" if warm is not None
                                             else "")
             + f", {len(reps)} repetition{'s' if len(reps) != 1 else ''}, soak "
             + (f"{soak_min:.1f} min per soak condition" if soak else "none")
             + "; block order randomised per repetition")
    c_hat, j_hat = _num(cal.get("c_hat_us")), _num(cal.get("j_hat_us"))
    ws = cal.get("w_hat_us") or []
    L.append(f"- C_hat = {_us(c_hat)} us, J_hat = {_us(j_hat)} us, bound at beta = 0: "
             f"{_us((c_hat or 0) + (j_hat or 0)) if c_hat is not None else '-'} us; "
             f"smallest W_hat {_us(min(ws) if ws else None)} us, largest "
             f"{_us(max(ws) if ws else None)} us")
    q = _num(cal.get("quantile"))
    rule = (f"p{q:g} of the calibration samples times (1 + rho), rho = {cal.get('rho', '-')}"
            if q is not None and q < 100 else
            f"maxima after the k_out rule times (1 + rho), rho = {cal.get('rho', '-')}")
    L.append(f"- disturbance rule: bounds are {rule}; samples above the quantile: eps_C = "
             f"{_e(cal.get('eps_c'))}, eps_J = {_e(cal.get('eps_j'))} (declared "
             f"{_e(cal.get('eps_target'))}); stall-flagged samples excluded: "
             f"{_int(cal.get('n_stall_excluded'))}")
    L.append("- measurement-based bounds, not proven worst cases")
    status = st.get("status", "-")
    L.append(f"- session status: {status}" + (" (" + "; ".join(st.get("reasons") or []) + ")"
                                              if st.get("reasons") else ""))
    ex = st.get("excluded") or []
    L.append("- excluded invalid baseline blocks: " + (", ".join(
        f"{e.get('cond_id')} rep{e.get('rep')} ({str(e.get('reason') or '-')[:300]})"
        for e in ex) if ex else "none"))
    L.append("")

    # ---- 2. Interference
    where = ", ".join(A.get("where") or []) or "-"
    L += [f"## {SECTIONS[1]} (claim A: {A.get('result')}, where {where})", ""]
    trs = []
    for label, mode in (("alone", "alone"), ("naive", "naive"), ("naive_xproc", "naive_xproc"),
                        ("prio", "prio")):
        rs = _sel(rows, mode, pattern=None)
        if not rs:
            continue
        p = pool(rs)
        trs.append([label, str(p["n"]), _kn(p["miss"], p["n"]), _kn(p["miss_t"], p["n"]),
                    str(p["drop"]), _us(p["r50"]), _us(p["r999"]),
                    "-" if mode == "alone" else _g(p["norm"])])
    L += _table(["cond", "slots", "miss D", "miss D'", "dropped", "R p50", "R p99.9", "AI thr"],
                trs)
    L.append("")
    L.append(f"R in us; miss cells are misses / slots; AI throughput is relative to the AI "
             f"tenant alone. Evaluation deadline D_eval: {claims.get('d_eval_us')} "
             f"({claims.get('d_eval_reason')}).")
    for ne in A.get("not_evaluated") or []:
        L.append(f"Not evaluated: {ne.get('where')} ({ne.get('mode')}: "
                 f"{str(ne.get('reason') or '-')[:300]}).")
    L.append("")

    # ---- 3. Existing knobs
    L += [f"## {SECTIONS[2]} (claim B: {B.get('result')})", ""]
    pr = _sel(rows, "prio", pattern=None)
    if pr:
        p = pool(pr)
        L.append(f"prio (RAN stream at high priority, AI free-running): {_kn(p['miss'], p['n'])} "
                 f"slots missed D, {_kn(p['miss_t'], p['n'])} missed D', {p['drop']} dropped, "
                 f"R p50 {_us(p['r50'])} us, R p99.9 {_us(p['r999'])} us, AI throughput "
                 f"{_g(p['norm'])}.")
    else:
        L.append("prio: no valid block.")
    L.append("")
    by: dict = {}
    for r in _sel(rows, "chunk", pattern=None):
        rv = _num(r.get("rung"))
        if rv is not None:
            by.setdefault(int(rv), []).append(r)
    rung_pools = [(rv, pool(by[rv])) for rv in sorted(by)]
    L += _table(["rung", "chunk p50", "miss D", "miss D'", "R p50", "R p99.9", "R max", "AI thr"],
                [[f"r{rv}", _us(p["chunk_p50"]), _kn(p["miss"], p["n"]),
                  _kn(p["miss_t"], p["n"]), _us(p["r50"]), _us(p["r999"]), _us(p["rmax"]),
                  _g(p["norm"])] for rv, p in rung_pools])
    L.append("")
    rl_d = _rung_lines(rung_pools, "D", "miss")
    rl_t = _rung_lines(rung_pools, "D'", "miss_t")
    L += [rl_d, "", rl_t, ""]
    a2 = (A.get("numbers") or {}).get("A-ii") or {}
    if a2.get("slope") is not None:
        L.append(f"A-ii attribution: {a2.get('attribution')} (slope of R p99.9 on the median "
                 f"chunk duration {_g(a2.get('slope'))}, r2 {_g(a2.get('r2'))}, "
                 f"{a2.get('n_rungs')} rungs without drops)")
    else:
        L.append(f"A-ii attribution: {a2.get('attribution', 'not determinable')} "
                 f"({a2.get('n_rungs', 0)} rungs without drops; at least 4 needed)")
    L.append("")

    # ---- 4. Gated admission
    ct = (C.get("per_tenant") or {}).get(s.tenant) or {}
    sub = ", ".join(f"{k} {ct.get(k)}" for k in ("C-i", "C-ii", "C-iii", "C-iv", "C-v")
                    if k in ct)
    L += [f"## {SECTIONS[3]} (claim C: {C.get('result')}" + (f"; {sub}" if sub else "") + ")", ""]

    def grow(label, p):
        tight = "-" if p["tight"] is None else _g(p["tight"])
        return [label, _us(p["bound"]), _kn(p["miss"], p["n"]), _kn(p["miss_t"], p["n"]),
                _kn(p["miss_ns"], p["n"]), str(p["viol"]), _us(p["r50"]), _us(p["r999"]),
                _us(p["rmax"]), tight, _g(p["norm"]), str(p["chunks"]),
                f"{p['over']} (cross {p['cross']})"]

    head = ["cond", "bound", "miss D", "miss D'", "miss D ns", "viol ns", "R p50", "R p99.9",
            "R max", "max/bound", "AI thr", "chunks", "overruns"]
    gr = []
    betas = sorted({_num(r.get("beta_us")) or 0.0 for r in _sel(rows, "slotguard")})
    for b in betas:
        gr.append(grow(f"b{int(b)}", pool(_sel(rows, "slotguard", beta=b))))
    sta = _sel(rows, "static_tdm")
    if sta:
        gr.append(grow("static", pool(sta)))
    soak_rows = []
    for cid in sorted({r.get("cond_id") for r in soak}, key=lambda c: (c != "alone-soak", c)):
        soak_rows.append(grow(str(cid), pool([r for r in soak if r.get("cond_id") == cid])))
    L += _table(head, gr + soak_rows)
    L.append("")
    L.append("Bound = C_hat + beta + J_hat in us; `ns` = not stall-flagged; violations and "
             "max/bound over slots not stall-flagged; overruns = chunks longer than their W_hat "
             "(cross = ran past the next release). Soak rows follow the regular rows.")
    L.append("")
    calc = []
    if ct.get("C-i_statement"):
        calc.append(f"C-i: {ct['C-i_statement']}")
    alone_all = _sel(rows, "alone", pattern=None) + [r for r in soak if r.get("mode") == "alone"]
    fp = pool(alone_all)
    calc.append(f"floor: RAN alone missed {fp['miss']} of {fp['n']} slots at D "
                f"({fp['miss_ns']} not stall-flagged), {fp['viol']} bound violations")
    if ws and _num(T):
        w = min(ws)
        calc.append(f"reserve before each release at beta = 0: smallest W_hat {_us(w)} us = "
                    f"{_pct(w / float(T))} of the period")
    ceil_ = _ceiling(rows)
    calc.append(f"throughput ceiling 1 - C_ran / T = {_g(ceil_)}")
    civ = ct.get("C-iv_numbers") or {}
    stn = civ.get("static") or {}
    sp = pool(sta) if sta else None
    calc.append(f"static reservation: gap {_us(stn.get('gap_us', cal.get('gap_us')))} us, "
                f"smallest W_hat {_us(stn.get('w_hat_min_us'))} us, admitted "
                f"{sp['chunks'] if sp else '-'} chunks; share of the period it could use at best "
                f"{_pct(stn.get('share_limit'))}")
    for pat, v in civ.items():
        if pat == "static" or not isinstance(v, dict):
            continue
        dyn = float(np.mean(v.get("slotguard") or [0.0]))
        stv = float(np.mean(v.get("static") or [0.0]))
        if v.get("degenerate"):
            calc.append(f"C-iv pattern {pat}: degenerate; the static reservation admitted no AI "
                        f"work (slotguard b0 throughput {_g(dyn)})")
        else:
            calc.append(f"C-iv pattern {pat}: slotguard b0 throughput {_g(dyn)}, static "
                        f"{_g(stv)}, ratio {_g(v.get('ratio'))}")
    au = ct.get("C-iii_numbers") or {}
    b0 = _sel(rows, "slotguard", beta=0.0) + [r for r in soak if r.get("mode") == "slotguard"
                                               and (_num(r.get("beta_us")) or 0.0) == 0.0]
    bp = pool(b0)
    calc.append(f"C-iii audit: {au.get('n_overrun', bp['over'])} of "
                f"{au.get('n_chunks', bp['chunks'])} chunks above W_hat (limit "
                f"{_e(au.get('overrun_limit', cal.get('eps_target')))}), {bp['cross']} ran "
                f"past the release, largest excess {_us(bp['excess'])} us")
    calc += [f"for comparison, chunk sweep: {rl_d}", f"for comparison, chunk sweep: {rl_t}"]
    for x in calc:
        L += [x, ""]

    # ---- 5. Scope
    L += [f"## {SECTIONS[4]}", ""]
    if claims.get("simulated"):
        L.append("- platform: the simulated backend; no GPU was measured")
    else:
        L.append(f"- platform: laptop GPU under WSL2 ({dev.get('name') or '-'}), scheduled by "
                 f"the Windows display driver; no MIG, no MPS")
    L.append(f"- timing scale: {_reference_line(T)}"
             + ("; the calibration relaxed the timing" if t.get("relaxed") else ""))
    if ka.get("enabled"):
        L.append("- keep-alive background load ON: a filler kernel runs whenever the GPU would "
                 "idle; the numbers describe the GPU with that load, not the bare GPU")
    L.append(f"- synthetic slot kernels (preset {ran.get('preset') or '-'}) and one AI tenant "
             f"({s.tenant})")
    L.append("- in-process scheduler; naive_xproc is only an observation (the scheduler does not "
             "control another process)")
    n_st = _sum(rows, "stalls")
    n_fl = _sum(rows, "_n_stall_flagged")
    L.append(f"- host stalls: {n_st} stall events, {n_fl} slots stall-flagged (counted as misses "
             f"when late, excluded from bound checks)")
    L.append(f"- platform floor: RAN alone missed {fp['miss']} of {fp['n']} slots at D "
             f"({fp['miss_ns']} not stall-flagged), R max {_us(fp['rmax'])} us")
    L.append(f"- bounds are p{q:g} of calibration samples times 1 + rho (rho = "
             f"{cal.get('rho', '-')})" if q is not None else "- bounds: quantile not recorded")
    if bp["n"]:
        if bp["miss"] == 0:
            L.append(f"- N = {bp['n']} slots of slotguard b0 without a miss bound the miss "
                     f"probability by 3 / N = {rule_of_three(bp['n']):.2g} (one-sided 95 %), "
                     f"nothing more")
        else:
            L.append(f"- slotguard b0 missed {bp['miss']} of {bp['n']} slots at D; N slots "
                     f"without a miss would bound the miss probability by 3 / N, nothing more")
    if claims.get("simulated"):
        L.append("- SIMULATED: the numbers come from the simulated backend and are not results")
    elif claims.get("demo"):
        L.append("- demo run (short blocks, one repetition): not valid for claims")
    else:
        L.append("- valid for claims: full session, settings fixed before the run")
    L.append("")

    # ---- 6. All blocks
    L += [f"## {SECTIONS[5]}", ""]
    br = []
    for r in sorted(rows, key=lambda r: (_num(r.get("_order")) or 0)):
        br.append([str(int(_num(r.get("_order")) or 0) + 1), str(r.get("cond_id")),
                   _int(r.get("rep")), _int(r.get("valid")), _int(r.get("n_slots")),
                   _int(r.get("n_miss")), _int(r.get("n_miss_tight")),
                   _int(r.get("n_miss_nostall")), _int(r.get("n_bound_viol")),
                   _int(r.get("n_drop")), _us(r.get("resp_p50")), _us(r.get("resp_p999")),
                   _us(r.get("resp_max")), _g(r.get("ai_norm")), _int(r.get("n_keepalive")),
                   _int(r.get("stalls")), _int(r.get("n_overrun")),
                   _int(r.get("n_overrun_cross"))])
    L += _table(["order", "cond_id", "rep", "valid", "slots", "miss", "miss_tight",
                 "miss_nostall", "bound_viol", "drop", "R p50", "R p99.9", "R max", "ai_norm",
                 "fillers", "stalls", "overruns", "overruns_cross"], br)
    L.append("")
    return _ascii("\n".join(L))


def _ceiling(rows) -> float | None:
    """1 - C_ran / T as used for ai_vs_ceiling (= ai_norm / ai_vs_ceiling of any block)."""
    for r in rows:
        a, v = _num(r.get("ai_norm")), _num(r.get("ai_vs_ceiling"))
        if a is not None and v:
            return a / v
    return None


def _read_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as e:
        raise BadInput(f"{path}: {e}") from None


# ----------------------------------------------------------------------------- 7. chunk audit

def _pct2(k: int, n: int) -> str:
    """k / n as a percentage with 2 significant digits; `-` when n is 0."""
    if not n:
        return "-"
    v = 100.0 * k / n
    if v == 0:
        return "0%"
    nd = max(0, 1 - math.floor(math.log10(v)))
    v = round(v, nd)
    nd = max(0, 1 - math.floor(math.log10(v)))
    return f"{v:.{nd}f}%"


def _row_key(r) -> tuple:
    return (int(_num(r.get("_order")) or 0), str(r.get("cond_id")), int(_num(r.get("rep")) or 0))


def _blk_key(b) -> tuple:
    m = b.meta
    return (int(_num(m.get("order")) or 0), str(m.get("cond_id")), int(_num(m.get("rep")) or 0))


def audit_section(blocks: list, rows: list[dict]) -> list[str]:
    """Body of section 7 (reported only) from the run's valid block files and summary rows."""
    blocks = [b for b in blocks if b.meta.get("valid")]
    L = [AUDIT_NOTE, "", "### 7a. Per rung", ""]
    by: dict = {}
    for b in blocks:
        if b.meta.get("mode") in ("slotguard", "slotguard_auto"):
            by.setdefault(str(b.meta.get("cond_id")), []).append(b)
    n_tab = 0
    for cid, bs in by.items():
        aud = _an.chunk_audit(bs)
        n = sum(x["n"] for x in aud)
        if not n:
            continue
        n_tab += 1
        over = sum(x["n_overrun"] for x in aud)
        cross = sum(x["n_overrun_cross"] for x in aud)
        den = sum(x["n"] - x["n_planned_cross"] for x in aud)
        L.append(f"{cid}: {len(bs)} block(s), {n} chunks, {over} above W_hat "
                 f"({_pct2(over, den)}), {cross} past the next release")
        L.append("")
        L += _table(["rung", "W_hat", "chunks", "dur p50", "dur p99", "dur p99.9", "dur max",
                     "launch p50", "overruns", "rate", "cross", "excess p50", "excess max",
                     "launch p50 (overruns)", "planned cross", "past budget", "stall-flagged"],
                    [[f"r{x['rung']}", _us(x["w_hat_us"]), str(x["n"]), _us(x["dur_p50_us"]),
                      _us(x["dur_p99_us"]), _us(x["dur_p999_us"]), _us(x["dur_max_us"]),
                      _us(x["launch_p50_us"]), str(x["n_overrun"]),
                      _pct2(x["n_overrun"], x["n"] - x["n_planned_cross"]),
                      str(x["n_overrun_cross"]), _us(x["over_excess_p50_us"]),
                      _us(x["over_excess_max_us"]), _us(x["over_launch_p50_us"]),
                      str(x["n_planned_cross"]), str(x["n_past_budget"]), str(x["n_stall"])]
                     for x in aud])
        L.append("")
    if not n_tab:
        L += ["no gated block with AI chunks", ""]
    L += ["rate = overruns / chunks not planned to cross; past budget = chunks planned to cross "
          "a release that ended after r_next + beta (check C-iii does not judge them); W_hat is "
          "the median of the chunks' limits.", ""]
    L += [f"### 7b. Soak blocks in {BIN_S:g} s bins", ""]
    soak = [b for b in blocks if b.meta.get("soak")]
    for b in soak:
        prof = _an.time_profile(b, BIN_S)
        top = prof[0]["chunk_rung"] if prof else None
        cid = str(b.meta.get("cond_id"))
        L.append(f"{cid}: {BIN_S:g} s bins" + (f"; chunk p50 is of rung r{top}"
                                                 if top is not None else ""))
        L.append("")
        dash = top is None
        L += _table(["t s", "slots", "miss D", "miss D'", "stall slots", "R p50", "GPU span p50",
                     "chunks", "overruns", "cross", "chunk p50", "fillers"],
                    [[f"{x['t_s']:g}", str(x["slots"]), str(x["miss"]), str(x["miss_tight"]),
                      str(x["stall_slots"]), _us(x["r_p50_us"]), _us(x["g_p50_us"]),
                      "-" if dash else str(x["chunks"]), "-" if dash else str(x["overruns"]),
                      "-" if dash else str(x["overruns_cross"]),
                      "-" if dash else _us(x["chunk_p50_us"]), str(x["fillers"])]
                     for x in prof])
        tot = sum(x["overruns"] for x in prof)
        if tot:
            k = max(1, len(prof) // 10)
            m = sum(sorted((x["overruns"] for x in prof), reverse=True)[:k])
            L.append("")
            L.append(f"overruns in the {k} bin(s) with the most overruns (10 % of the bins, at "
                     f"least 1): {m} of {tot}")
        L.append("")
    if not soak:
        L += ["no soak block", ""]
    L += ["Bins start at the end of the warm-up; chunks issued during the warm-up count in the "
          "first bin, so that each column adds up to the block's total.", ""]
    L += ["### 7c. Clock per block", "",
          "clock and temperature are read with the GPU idle, before and after the block", ""]
    rk = {_row_key(r): r for r in rows}
    cr = []
    for b in blocks:
        r = rk.get(_blk_key(b)) or {}
        m = b.meta
        cr.append([str(int(_num(m.get("order")) or 0) + 1), str(m.get("cond_id")),
                   _int(m.get("rep")), _int(r.get("clk_sm_start")), _int(r.get("clk_sm_end")),
                   _int(m.get("temp_start")), _int(m.get("temp_end")), _us(r.get("g_p50")),
                   _us(r.get("g_first")), _us(r.get("g_last")), _us(r.get("chunk_p50_us"))])
    L += _table(["order", "cond_id", "rep", "SM clock start", "SM clock end", "temp start",
                 "temp end", "GPU span p50", "first s", "last s", "chunk p50"], cr)
    L.append("")
    return L


def audit_text(run_dir: str, rows: list[dict]) -> str:
    """Section 7 of one run, from its block files. Never raises: on any failure the body is one
    line `chunk audit detail skipped: <Exception>: <message>`."""
    head = [f"## {SECTIONS[6]}", ""]
    try:
        blocks, _, _ = _an._load_run(run_dir)
        body = audit_section(blocks, rows)
    except Exception as e:  # reported only: never fails the report
        body = [f"chunk audit detail skipped: {type(e).__name__}: {e}", ""]
    return _ascii("\n".join(head + body))


def run_report(run_dir: str) -> str:
    if not os.path.isdir(run_dir):
        raise BadInput(f"{run_dir}: not a directory")
    s = session_from_run(run_dir)
    claims = evaluate_claims([s])
    meta = _read_json(os.path.join(run_dir, "meta.json"))
    calib = _read_json(os.path.join(run_dir, "calib.json"))
    return report_text(s, claims, meta, calib) + "\n" + audit_text(run_dir, s.rows)


def write_report(run_dirs: list[str], out_path: str | None) -> str:
    """Write RESULTS.md (one section per run, no cross-run statistics); return its path. One run
    without `out_path`: `<run>/RESULTS.md`; several runs need `out_path`."""
    if not run_dirs:
        raise BadInput("no run directory given")
    if out_path is None:
        if len(run_dirs) > 1:
            raise BadInput("several runs need --out FILE")
        out_path = os.path.join(run_dirs[0], "RESULTS.md")
    text = "\n".join(run_report(rd) for rd in run_dirs)
    d = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(d, exist_ok=True)
    with open(out_path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(text)
    return out_path
