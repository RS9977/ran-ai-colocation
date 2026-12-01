"""Statistics over block files, summary.csv and the claims logic (DESIGN 4.3, 6.1, 6.3).

No torch import.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from .errors import BadInput

SUMMARY_COLUMNS: list[str] = [
    "run_id", "cond_id", "mode", "tenant", "rung", "beta_us", "pattern", "rep", "soak", "n_slots",
    "n_miss", "n_drop", "n_episodes", "miss_rate", "miss_ci_lo", "miss_ci_hi", "n_miss_nostall",
    "n_miss_tight", "resp_p50", "resp_p99", "resp_p999", "resp_p9999", "resp_max", "jit_p9999",
    "jit_max", "xg_p50", "xg_p99", "ai_work_per_s", "ai_norm", "ai_vs_ceiling", "n_chunks",
    "n_overrun", "bound_us", "n_bound_viol", "n_bound_episodes", "tightness", "n_exceed_c",
    "n_exceed_j", "backoffs", "c_hat_us", "j_hat_us", "temp_start", "temp_end", "mem_peak_mb",
    "stalls", "valid", "g_p50", "g_first", "g_last", "det_unc_p99", "keepalive", "n_keepalive",
    "n_ka_overrun", "clk_sm_start", "clk_sm_end", "n_overrun_stall", "n_miss_tight_nostall",
    "n_overrun_cross", "overrun_excess_max_us", "chunk_p50_us",
]
# Baseline modes: an invalid block of one of them is excluded from the statistics and listed;
# an invalid block of any other mode (floor, normalisation, system under test) voids the session.
BASELINE_MODES = ("naive", "naive_xproc", "prio", "chunk", "chunk_prio")

SLOT_ARRAYS = {"s_level": np.int8, "s_release_ns": np.int64, "s_submit_start_ns": np.int64,
               "s_submit_done_ns": np.int64, "s_done_ns": np.int64, "s_gpu_span_us": np.float32,
               "s_ai_out": np.int8, "s_cpu_stall": np.int8, "s_dropped": np.int8,
               "s_warmup": np.int8, "s_start_ns": np.int64, "s_done_lo_ns": np.int64}
# slot arrays added later: a block file written before them loads with -1 (not observed)
OPTIONAL_SLOT_ARRAYS = ("s_start_ns", "s_done_lo_ns")
CHUNK_ARRAYS = {"c_rung": np.int32, "c_issue_ns": np.int64, "c_launch_done_ns": np.int64,
                "c_done_ns": np.int64, "c_wcet_us": np.float32, "c_next_release_ns": np.int64,
                "c_planned_cross": np.int8, "c_stall": np.int8}
# chunk arrays added later: a block file written before them loads with 0 (no flag)
OPTIONAL_CHUNK_ARRAYS = ("c_stall",)
PLATFORM = "on a laptop GPU under WSL2"
KEEPALIVE_NOTE = (", with a free-running keep-alive filler as background load (the GPU is never "
                  "idle)")
XG_SPREAD_US = 50.0     # default of analysis.xg_spread_us (see session_status)


# ----------------------------------------------------------------------------- basic statistics

def percentile_censored(x, p: float) -> float:
    """Nearest-rank percentile: sorted[ceil(p/100*n) - 1]. `inf` values are kept (censored)."""
    a = np.sort(np.asarray(x, dtype=np.float64))
    n = a.size
    if n == 0:
        return float("nan")
    i = max(0, math.ceil(round(p * n / 100.0, 9)) - 1)
    return float(a[min(i, n - 1)])


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    from scipy.stats import beta
    if n <= 0:
        return float("nan"), float("nan")
    a = 1.0 - conf
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def rule_of_three(n: int) -> float:
    return 3.0 / n


def episodes(flags, gap: int = 16) -> int:
    """Maximal runs of flagged indices in which consecutive flagged indices are < gap apart."""
    idx = np.flatnonzero(np.asarray(flags))
    if idx.size == 0:
        return 0
    return int(1 + np.count_nonzero(np.diff(idx) >= gap))


def episode_test(e1: int, n1: int, e0: int, n0: int) -> float:
    """One-sided conditional test of two Poisson rates: P(X >= e1), X ~ Bin(e0+e1, n1/(n0+n1))."""
    if e0 + e1 == 0:
        return 1.0
    from scipy.stats import binomtest
    return float(binomtest(int(e1), int(e0 + e1), n1 / (n0 + n1), alternative="greater").pvalue)


def ols(x, y) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or np.ptp(x) == 0:
        return float("nan"), float("nan"), float("nan")
    slope, icpt = np.polyfit(x, y, 1)
    ss_res = float(np.sum((y - (slope * x + icpt)) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(slope), float(icpt), r2


# ----------------------------------------------------------------------------- blocks

@dataclass
class Block:
    path: str
    arrays: dict
    meta: dict
    loop_hist: np.ndarray


@dataclass
class Derived:
    J: np.ndarray
    X: np.ndarray
    S: np.ndarray
    R: np.ndarray
    G: np.ndarray
    miss: np.ndarray
    miss_tight: np.ndarray
    measured: np.ndarray
    stall: np.ndarray


def load_block(path) -> Block:
    try:
        with np.load(path, allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
    except Exception as e:  # zipfile, OSError, ValueError, EOFError ...
        raise BadInput(f"cannot read block file {path}: {type(e).__name__}: {e}") from None
    if "s_release_ns" in arrays:
        for k in OPTIONAL_SLOT_ARRAYS:
            if k not in arrays:
                arrays[k] = np.full(arrays["s_release_ns"].size, -1, np.int64)
    if "c_rung" in arrays:
        for k in OPTIONAL_CHUNK_ARRAYS:
            if k not in arrays:
                arrays[k] = np.zeros(arrays["c_rung"].size, CHUNK_ARRAYS[k])
    missing = [k for k in list(SLOT_ARRAYS) + list(CHUNK_ARRAYS) + ["meta_json", "loop_hist"]
               if k not in arrays]
    if missing:
        raise BadInput(f"block file {path} lacks arrays {missing}")
    try:
        meta = json.loads(str(arrays.pop("meta_json")))
    except ValueError as e:
        raise BadInput(f"block file {path}: meta_json is not valid JSON: {e}") from None
    return Block(path=str(path), arrays=arrays, meta=meta, loop_hist=arrays.pop("loop_hist"))


def service_us(submit_done_ns, done_ns) -> np.ndarray:
    """Service time `S_k` of each slot in us: detection time minus the later of its own launch
    and the detection of its predecessor on the RAN stream (one FIFO stream, so a slot cannot
    start before its predecessor has finished). This is the quantity assumption A1 bounds.
    `X_k = done - launch` additionally contains the time queued behind the predecessor, so one
    long slot makes a run of long `X_k` but a single long `S_k`. `inf` for dropped and
    unfinished slots (`done < 0`)."""
    sub = np.asarray(submit_done_ns, dtype=np.float64)
    don = np.asarray(done_ns, dtype=np.float64)
    if don.size == 0:
        return np.zeros(0, dtype=np.float64)
    prev = np.empty_like(don)
    prev[0] = -np.inf
    prev[1:] = np.maximum.accumulate(np.where(don >= 0, don, -np.inf))[:-1]
    return np.where(don >= 0, (don - np.maximum(sub, prev)) / 1000.0, np.inf)


def derive(block: Block) -> Derived:
    a, m = block.arrays, block.meta
    rel = a["s_release_ns"].astype(np.float64)
    sub = a["s_submit_done_ns"].astype(np.float64)
    don = a["s_done_ns"].astype(np.float64)
    dropped = a["s_dropped"] == 1
    fin = don >= 0
    J = np.where(dropped, np.inf, (sub - rel) / 1000.0)
    X = np.where(fin, (don - sub) / 1000.0, np.inf)
    R = np.where(fin, (don - rel) / 1000.0, np.inf)
    D, Dt = float(m["deadline_us"]), float(m["tight_deadline_us"])
    return Derived(J=J, X=X, S=service_us(sub, don), R=R,
                   G=a["s_gpu_span_us"].astype(np.float64),
                   miss=(R > D) | dropped | ~fin, miss_tight=(R > Dt) | dropped | ~fin,
                   measured=a["s_warmup"] == 0, stall=a["s_cpu_stall"] == 1)


def empty_stream_mask(done_ns, submit_start_ns, X, G, use) -> np.ndarray:
    """Slots launched onto an empty RAN stream (the previous slot had been seen complete before
    this launch call began), restricted to `use`, with a finite X and G."""
    ok = np.zeros(done_ns.size, bool)
    ok[1:] = (done_ns[:-1] >= 0) & (done_ns[:-1] <= submit_start_ns[1:]) & (done_ns[1:] >= 0)
    ok &= use & np.isfinite(G) & np.isfinite(X)
    return ok


def xg_values(done_ns, submit_start_ns, X, G, use) -> np.ndarray:
    """`X - G` of the slots launched onto an empty RAN stream (`empty_stream_mask`). Also used by
    probe P7."""
    ok = empty_stream_mask(done_ns, submit_start_ns, X, G, use)
    return X[ok] - G[ok]


SPLIT_KEYS = ("n", "a_p50", "a_p99", "e_p50", "e_p99", "g_p10", "g_p50", "g_p99", "eg_p50",
              "eg_p99", "u_p50", "u_p99", "u_max", "n_u_gt20", "g_first", "g_last", "tail_a",
              "tail_g", "tail_eg")


def split_stats(log_or_arrays, use, period_ns) -> dict:
    """Split of `X` per slot (pure). Over the slots in `use` launched onto an empty RAN stream
    whose start was seen: launch-to-start `a = start - submit_done`, execution as the host saw it
    `e = done - start`, GPU span `G` (CUDA events), host execution minus GPU span `e - G`. The
    detection uncertainty `u = done - done_lo` (the true completion lies in `(done_lo, done]`)
    is taken over all finished slots in `use`. `g_first` / `g_last`: p50 of `G` over the first
    and the last second of those slots by release time (first and last tenth below 4 s).
    `tail_*`: medians over the slots whose `X` is above its own p99. None when no samples."""
    def get(k):
        src = log_or_arrays
        has = (k in src) if isinstance(src, dict) else hasattr(src, k)
        if not has and k in OPTIONAL_SLOT_ARRAYS:       # written before these arrays existed
            return np.full(get("s_release_ns").size, -1, np.int64)
        return np.asarray(src[k] if isinstance(src, dict) else getattr(src, k))
    out: dict = {k: None for k in SPLIT_KEYS}
    out["n"] = 0
    out["n_u_gt20"] = 0
    rel = get("s_release_ns").astype(np.float64)
    if rel.size == 0:
        return out
    use = np.asarray(use, bool)
    sub0, sub1 = get("s_submit_start_ns"), get("s_submit_done_ns").astype(np.float64)
    don = get("s_done_ns")
    donf = don.astype(np.float64)
    G = get("s_gpu_span_us").astype(np.float64)
    st = get("s_start_ns").astype(np.float64)
    lo = get("s_done_lo_ns").astype(np.float64)
    fin = don >= 0
    X = np.where(fin, (donf - sub1) / 1000.0, np.inf)

    def pc(x, p):
        return percentile_censored(x, p) if x.size else None

    fu = use & fin & (lo >= 0)
    u = (donf[fu] - lo[fu]) / 1000.0
    if u.size:
        out.update(u_p50=pc(u, 50), u_p99=pc(u, 99), u_max=float(u.max()),
                   n_u_gt20=int((u > 20.0).sum()))
    m = empty_stream_mask(don, sub0, X, G, use) & (st >= 0)
    n = int(m.sum())
    out["n"] = n
    if not n:
        return out
    a = (st[m] - sub1[m]) / 1000.0
    e = (donf[m] - st[m]) / 1000.0
    g = G[m]
    eg = e - g
    out.update(a_p50=pc(a, 50), a_p99=pc(a, 99), e_p50=pc(e, 50), e_p99=pc(e, 99),
               g_p10=pc(g, 10), g_p50=pc(g, 50), g_p99=pc(g, 99), eg_p50=pc(eg, 50),
               eg_p99=pc(eg, 99))
    r = rel[m]
    T = float(period_ns) if period_ns else 0.0
    span = float(r.max() - r.min()) + T
    w = 1e9 if span >= 4e9 else span / 10.0
    first, last = r < r.min() + w, r > r.max() + T - w
    out["g_first"] = pc(g[first], 50)
    out["g_last"] = pc(g[last], 50)
    x = X[m]
    tail = x > percentile_censored(x, 99)
    if tail.any():
        out.update(tail_a=pc(a[tail], 50), tail_g=pc(g[tail], 50), tail_eg=pc(eg[tail], 50))
    return out


def _fmt(v):
    if v is None or v == "":
        return ""
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, float) and math.isnan(v):
        return ""
    return v


def _measured_window_ns(meta: dict) -> tuple[int, int]:
    T = int(round(float(meta["period_us"]) * 1000))
    return int(meta.get("warmup_slots", 0)) * T, int(meta.get("n_slots_total", 0)) * T


def summarize_block(block: Block, ref: dict) -> dict:
    """One summary row (CSV columns) plus private `_` keys used by the claims logic."""
    m, a = block.meta, block.arrays
    gap = int(ref.get("episode_gap", 16))
    mode = m.get("mode", "")
    row = {c: "" for c in SUMMARY_COLUMNS}
    for k in ("run_id", "cond_id", "mode", "tenant", "rung", "beta_us", "pattern", "rep",
              "c_hat_us", "j_hat_us", "temp_start", "temp_end", "mem_peak_mb", "stalls",
              "backoffs"):
        row[k] = _fmt(m.get(k))
    row["soak"] = int(bool(m.get("soak")))
    row["valid"] = int(bool(m.get("valid")))
    row["_invalid_reason"] = m.get("invalid_reason")
    row["_bracket"] = m.get("bracket")
    row["_order"] = m.get("order", 0)
    bound = m.get("bound_us")
    c_hat, j_hat = m.get("c_hat_us"), m.get("j_hat_us")
    ev = {}
    if a["s_release_ns"].size:
        d = derive(block)
        ms = d.measured
        n = int(ms.sum())
        Rm, Jm, Sm = d.R[ms], d.J[ms], d.S[ms]
        miss, mt, st = d.miss[ms], d.miss_tight[ms], d.stall[ms]
        ao = a["s_ai_out"][ms] == 1
        row["_n_stall_flagged"] = int(st.sum())
        row.update(n_slots=n, n_miss=int(miss.sum()), n_drop=int(a["s_dropped"][ms].sum()),
                   n_episodes=episodes(miss, gap), n_miss_nostall=int((miss & ~st).sum()),
                   n_miss_tight=int(mt.sum()))
        if n:
            lo, hi = clopper_pearson(int(miss.sum()), n)
            row.update(miss_rate=float(miss.sum()) / n, miss_ci_lo=lo, miss_ci_hi=hi,
                       resp_p50=percentile_censored(Rm, 50), resp_p99=percentile_censored(Rm, 99),
                       resp_p999=percentile_censored(Rm, 99.9),
                       resp_p9999=percentile_censored(Rm, 99.99), resp_max=float(Rm.max()))
            jf = Jm[np.isfinite(Jm)]
            if jf.size:
                row.update(jit_p9999=percentile_censored(jf, 99.99), jit_max=float(jf.max()))
        if mode == "alone":
            xg = xg_values(a["s_done_ns"], a["s_submit_start_ns"], d.X, d.G, ms)
            if xg.size:
                row.update(xg_p50=percentile_censored(xg, 50), xg_p99=percentile_censored(xg, 99))
        sp = split_stats(a, d.measured & ~d.stall, int(round(float(m["period_us"]) * 1000))
                         if m.get("period_us") else 0)
        row.update(g_p50=_fmt(sp["g_p50"]), g_first=_fmt(sp["g_first"]),
                   g_last=_fmt(sp["g_last"]), det_unc_p99=_fmt(sp["u_p99"]))
        ok = ~st
        for name, flags in (("D", miss), ("Dt", mt)):
            ev[name] = {"n": int(flags.sum()), "ep": episodes(flags, gap),
                        "n_ns": int((flags & ok).sum()), "ep_ns": episodes(flags & ok, gap)}
        row["n_miss_tight_nostall"] = ev["Dt"]["n_ns"]
        if c_hat is not None and j_hat is not None:
            fl = Rm > float(c_hat) + float(j_hat)
            ev["flag"] = {"n": int(fl.sum()), "ep": episodes(fl, gap),
                          "n_ns": int((fl & ok).sum()), "ep_ns": episodes(fl & ok, gap)}
            row["n_exceed_c"] = int((ok & ~ao & (Sm > float(c_hat))).sum())
            row["n_exceed_j"] = int((ok & (Jm > float(j_hat))).sum())
        if bound not in (None, ""):
            viol = ok & (Rm > float(bound))
            row["bound_us"] = float(bound)
            row["n_bound_viol"] = int(viol.sum())
            row["n_bound_episodes"] = episodes(viol, gap)
            rf = Rm[ok]
            row["tightness"] = float(rf.max()) / float(bound) if rf.size else ""
        misses = np.flatnonzero(miss | mt) if row["soak"] else np.array([], int)
        row["_misses"] = [{"slot": int(i), "R_us": float(Rm[i]), "stall": int(st[i]),
                           "miss_D": int(miss[i]), "miss_tight": int(mt[i])} for i in misses[:200]]
    else:
        row["n_slots"] = 0
    row["_ev"] = ev
    ka = m.get("keepalive") or {}
    row["keepalive"] = int(bool(ka.get("enabled")))
    for col, key in (("clk_sm_start", "clock_start"), ("clk_sm_end", "clock_end")):
        c = m.get(key)
        row[col] = _fmt(c.get("sm_mhz")) if isinstance(c, dict) else ""
    # AI side; keep-alive filler chunks (c_rung == 0) are not AI work and are counted apart
    cr_all = a["c_rung"]
    filler = cr_all == 0
    tc = ~filler
    cr = cr_all[tc]
    row["n_chunks"] = int(cr.size)
    rungs, wu = m.get("rungs") or [], m.get("work_units") or []
    unit = {int(r): float(w) for r, w in zip(rungs, wu)}
    w0, w1 = _measured_window_ns(m)
    cd = a["c_done_ns"][tc]
    if mode == "naive_xproc" and m.get("xproc"):
        x = m["xproc"]
        row["ai_work_per_s"] = float(x["work_units"]) / float(x["elapsed_s"]) if x.get(
            "elapsed_s") else 0.0
    elif w1 > w0 and mode != "alone":
        inwin = (cd >= w0) & (cd <= w1)
        work = sum(unit.get(int(r), 0.0) for r in cr[inwin])
        row["ai_work_per_s"] = work / ((w1 - w0) / 1e9)
    if row["ai_work_per_s"] != "":
        if ref.get("ai_alone_rate"):
            row["ai_norm"] = row["ai_work_per_s"] / ref["ai_alone_rate"]
            if ref.get("c_ran_us") is not None:
                ceil_ = 1.0 - ref["c_ran_us"] / float(m["period_us"])
                if ceil_ > 0:
                    row["ai_vs_ceiling"] = row["ai_norm"] / ceil_
    wc = a["c_wcet_us"].astype(np.float64)
    dur = (a["c_done_ns"] - a["c_issue_ns"]) / 1000.0
    fin = (a["c_done_ns"] >= 0) & np.isfinite(wc) & (a["c_planned_cross"] == 0)
    cst = a.get("c_stall")
    cst = np.zeros(cr_all.size, bool) if cst is None else (np.asarray(cst) == 1)
    # a chunk the host did not observe for more than stall_us has no valid duration sample
    over_any = fin & (dur > wc)
    over = over_any & ~cst
    row["n_overrun"] = int((over & tc).sum())
    # reported only (C-iii counts n_overrun): an overrun that ended before the next release
    # delayed nothing; the excess is the largest duration above W_hat
    oc = over & tc
    row["n_overrun_cross"] = int((oc & (a["c_done_ns"] > a["c_next_release_ns"])).sum())
    row["overrun_excess_max_us"] = float((dur - wc)[oc].max()) if oc.any() else ""
    row["n_overrun_stall"] = int((over_any & cst & tc).sum())
    row["n_keepalive"] = int(filler.sum())
    row["n_ka_overrun"] = int((over & filler).sum())
    done = (a["c_done_ns"] >= 0) & tc
    row["_median_chunk_us"] = float(np.median(dur[done])) if done.any() else float("nan")
    row["chunk_p50_us"] = row["_median_chunk_us"] if done.any() else ""
    return row


def _load_run(run_dir: str) -> tuple[list[Block], dict | None, dict | None]:
    files = sorted(glob.glob(os.path.join(run_dir, "blocks", "*.npz")))
    blocks = [load_block(f) for f in files]
    blocks.sort(key=lambda b: (b.meta.get("order", 0), b.path))
    calib = meta = None
    for name in ("calib.json", "meta.json"):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as fh:
                    obj = json.load(fh)
            except ValueError as e:
                raise BadInput(f"{p}: invalid JSON: {e}") from None
            if name == "calib.json":
                calib = obj
            else:
                meta = obj
    return blocks, calib, meta


def reference(blocks: list[Block], episode_gap: int = 16) -> dict:
    """Per-session references: mean ai_alone throughput and median alone execution span."""
    rates, xs = [], []
    for b in blocks:
        mode = b.meta.get("mode")
        if mode == "ai_alone" and b.meta.get("valid"):
            r = summarize_block(b, {"episode_gap": episode_gap})["ai_work_per_s"]
            if r != "":
                rates.append(r)
        elif mode == "alone" and b.arrays["s_release_ns"].size:
            d = derive(b)
            x = d.X[d.measured & np.isfinite(d.X)]
            if x.size:
                xs.append(x)
    return {"ai_alone_rate": float(np.mean(rates)) if rates else None,
            "c_ran_us": float(np.median(np.concatenate(xs))) if xs else None,
            "episode_gap": episode_gap}


def summarize_run(run_dir) -> list[dict]:
    blocks, _, meta = _load_run(str(run_dir))
    gap = 16
    if meta and isinstance(meta.get("config"), dict):
        gap = int(meta["config"].get("analysis", {}).get("episode_gap_slots", 16))
    ref = reference(blocks, gap)
    return [summarize_block(b, ref) for b in blocks]


def write_summary(run_dir, rows) -> None:
    with open(os.path.join(run_dir, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(SUMMARY_COLUMNS)
        for r in rows:
            w.writerow([_csv_cell(r.get(c, "")) for c in SUMMARY_COLUMNS])


def _csv_cell(v):
    if isinstance(v, float):
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        if math.isnan(v):
            return ""
        return f"{v:.6g}"
    return v


# ----------------------------------------------------------------------------- claims

@dataclass
class SessionData:
    run_id: str
    tenant: str
    calib: dict
    rows: list[dict]
    simulated: bool = False
    demo: bool = False
    extra: dict = field(default_factory=dict)


def _ev(row, key, nostall=False):
    e = row.get("_ev", {}).get(key)
    if not e:
        return 0, 0
    return (e["n_ns"], e["ep_ns"]) if nostall else (e["n"], e["ep"])


def _pool(rows, key, nostall=False):
    n_ev = ep = n = 0
    for r in rows:
        a, b = _ev(r, key, nostall)
        n_ev += a
        ep += b
        n += int(r.get("n_slots") or 0)
    return n_ev, ep, n


def compare_floor(cond_rows, floor_rows, key, nostall=False) -> dict:
    """Episode comparison with the floor: 'above', 'not_above' or 'undetermined'."""
    k1, e1, n1 = _pool(cond_rows, key, nostall)
    k0, e0, n0 = _pool(floor_rows, key, nostall)
    if n1 == 0 or n0 == 0:
        return {"verdict": "undetermined", "reason": "no slots", "e1": e1, "n1": n1, "e0": e0,
                "n0": n0, "k1": k1, "k0": k0, "p": None}
    p = episode_test(e1, n1, e0, n0)
    every = all(_ev(r, key, nostall)[0] > 0 for r in cond_rows)
    # Sustained failure: a block that misses continuously forms ONE episode, which leaves the
    # episode test without power (1 episode against 0 gives p = n1 / (n0 + n1)). The episode
    # test exists to stop a single clustered burst from counting as many events, not to hide a
    # condition that is failing all the time, so a per-slot rate at or above the claim A-i
    # threshold, max(100 * p0, 1e-2), in every block is "above" whatever the episode count.
    thr = max(100.0 * k0 / n0, 1e-2)
    gross = bool(cond_rows) and all(
        _ev(r, key, nostall)[0] >= thr * max(1, int(r.get("n_slots") or 0)) for r in cond_rows)
    if gross:
        v = "above"
    elif e1 == 0 or p > 0.05:
        v = "not_above"
    elif every and p < 0.01:
        v = "above"
    else:
        v = "undetermined"
    return {"verdict": v, "p": p, "e1": e1, "n1": n1, "e0": e0, "n0": n0, "k1": k1, "k0": k0,
            "gross_rate": gross}


def _rows(s: SessionData, mode=None, cond=None, soak=None, pattern="U", valid_only=True):
    out = []
    for r in s.rows:
        if mode is not None and r.get("mode") != mode:
            continue
        if cond is not None and r.get("cond_id") != cond:
            continue
        if soak is not None and bool(r.get("soak")) != soak:
            continue
        if pattern is not None and (r.get("pattern") or "U") != pattern:
            continue
        if valid_only and not r.get("valid", 1):
            continue
        out.append(r)
    return out


def _rate(row, key):
    n = int(row.get("n_slots") or 0)
    return _ev(row, key)[0] / n if n else 0.0


def session_status(s: SessionData) -> dict:
    alone = _rows(s, mode="alone", pattern=None)
    reasons = []
    k, e0, n0 = _pool(alone, "D")
    _, e0_ns, _ = _pool(alone, "D", nostall=True)
    p0 = k / n0 if n0 else None
    if not alone or not n0:
        reasons.append("no alone blocks")
    else:
        if p0 > 1e-3:
            reasons.append(f"alone miss rate {p0:.2e} > 1e-3")
        # episodes explained by a host stall are excluded, as in C-i (compare_floor, nostall)
        if e0_ns / len(alone) > 1:
            reasons.append(f"{e0_ns} miss episodes not explained by a host stall in "
                           f"{len(alone)} alone blocks (> 1 per block)")
    # X - G (CPU-side minus GPU-side span of a slot launched onto an empty stream) is the
    # platform's launch-to-start latency. Its level and its spread within a block are inside
    # every measured service time, hence inside the calibrated quantile C_hat, and are only
    # reported. What invalidates a session is a latency that is not stationary: a drift of its
    # p50 or of its p99 between the alone blocks beyond analysis.xg_spread_us (calibration
    # would then no longer describe the blocks it is applied to).
    lim = float(s.calib.get("_xg_spread_us", XG_SPREAD_US))
    xg = [r["xg_p99"] for r in alone if r.get("xg_p99") not in ("", None)]
    xg_p99 = max(xg) if xg else None
    pairs = [(float(r["xg_p50"]), float(r["xg_p99"])) for r in alone
             if r.get("xg_p50") not in ("", None) and r.get("xg_p99") not in ("", None)]
    xg_p50 = xg_spread = xg_drift = xg_drift99 = None
    if pairs:
        p50s = [a for a, _ in pairs]
        p99s = [b for _, b in pairs]
        xg_p50 = float(np.median(p50s))
        xg_spread = max(b - a for a, b in pairs)
        xg_drift = max(p50s) - min(p50s)
        xg_drift99 = max(p99s) - min(p99s)
        if xg_drift > lim:
            reasons.append(f"X - G offset (p50) drifts by {xg_drift:.1f} us > {lim:g} us between "
                           f"alone blocks")
        if xg_drift99 > lim:
            reasons.append(f"X - G p99 drifts by {xg_drift99:.1f} us > {lim:g} us between "
                           f"alone blocks")
    eps_c = s.calib.get("eps_c")
    eps_lim = float(s.calib.get("eps_target") or 1e-3)
    if eps_c is not None and eps_c > eps_lim * (1 + 1e-9):
        reasons.append(f"disturbance rate eps_C {eps_c:.2e} > {eps_lim:g}")
    for name, text in (("a4_c_hat_le_period", "C_hat > T (assumption A4)"),
                       ("bound_le_deadline", "C_hat + J_hat > D")):
        if (s.calib.get("checks") or {}).get(name) is False:
            reasons.append(f"calibration check failed: {text}")
    invalid = [r for r in s.rows if not r.get("valid", 1)]
    bad = [r["cond_id"] for r in invalid if r.get("mode") not in BASELINE_MODES]
    if bad:
        reasons.append(f"invalid blocks: {', '.join(sorted(set(bad)))}")
    # an invalid baseline block is left out of every statistic (_rows) and listed here
    excluded = [{"cond_id": r.get("cond_id"), "rep": r.get("rep"),
                 "reason": r.get("_invalid_reason")}
                for r in invalid if r.get("mode") in BASELINE_MODES]
    return {"run_id": s.run_id, "tenant": s.tenant, "status": "INCONCLUSIVE" if reasons else "OK",
            "keepalive": keepalive_on(s.calib), "reasons": reasons, "excluded": excluded,
            "p0": p0, "e0": e0,
            "e0_nostall": e0_ns, "n0": n0, "eps_c": eps_c, "xg_p99": xg_p99,
            "xg_p50": xg_p50, "xg_spread": xg_spread, "xg_drift": xg_drift,
            "xg_drift99": xg_drift99, "xg_limit": lim}


def keepalive_on(calib: dict | None) -> bool:
    return bool(((calib or {}).get("keepalive") or {}).get("enabled"))


def _a_i(s: SessionData, mode: str, key: str) -> dict:
    alone = _rows(s, mode="alone", pattern=None)
    k0, _, n0 = _pool(alone, key)
    p0 = k0 / n0 if n0 else 0.0
    thr = max(100 * p0, 1e-2)
    rows = _rows(s, mode=mode, soak=False)
    rates = [_rate(r, key) for r in rows]
    return {"holds": bool(rows) and all(x >= thr for x in rates), "rates": rates,
            "threshold": thr, "reps": len(rows)}


def _a_ii(s: SessionData) -> dict:
    by = {}
    for r in _rows(s, mode="chunk", soak=False):
        by.setdefault(r["rung"], []).append(r)
    xs, ys = [], []
    for rung, rows in sorted(by.items(), key=lambda kv: float(kv[0])):
        if sum(int(r.get("n_drop") or 0) for r in rows):
            continue
        y = [r["resp_p999"] for r in rows if r.get("resp_p999") not in ("", None)]
        x = [r["_median_chunk_us"] for r in rows if r.get("_median_chunk_us") is not None]
        if y and x and all(math.isfinite(v) for v in y + x):
            xs.append(float(np.mean(x)))
            ys.append(float(np.mean(y)))
    if len(xs) < 4:
        return {"attribution": "not determinable", "n_rungs": len(xs)}
    slope, icpt, r2 = ols(xs, ys)
    hol = slope >= 0.5 and r2 >= 0.8
    return {"attribution": "head-of-line-like" if hol else "contention-dominated",
            "slope": slope, "intercept": icpt, "r2": r2, "n_rungs": len(xs), "x_us": xs, "y_us": ys}


def _clean_relative(cmp: dict) -> str:
    if cmp["k1"] == 0 and cmp["k0"] == 0:
        return "PASS-clean"
    if cmp["k0"] > 0 and cmp["verdict"] == "not_above":
        return "PASS-relative"
    return "FAIL"


def _c_checks(s: SessionData, cond_rows, floor_rows, key, soak_cond, soak_floor) -> dict:
    out: dict = {}
    ci_c, ci_f = (soak_cond, soak_floor) if soak_cond and soak_floor else (cond_rows, floor_rows)
    cmp = compare_floor(ci_c, ci_f, key, nostall=True)
    out["C-i"] = _clean_relative(cmp)
    n = cmp["n1"]
    out["C-i_numbers"] = dict(cmp, evaluated_on="soak" if ci_c is soak_cond else "regular blocks")
    if out["C-i"] == "PASS-clean" and n:
        out["C-i_statement"] = (f"miss probability per slot below 3/N = {rule_of_three(n):.2g} "
                                f"(one-sided 95 %, N = {n}); this does not exclude rarer misses")
    out["misses"] = [dict(m, cond_id=r["cond_id"]) for r in ci_c for m in r.get("_misses", [])]
    # C-ii: bound violations vs alone violations of C_hat + J_hat
    viol = sum(int(r.get("n_bound_viol") or 0) for r in cond_rows)
    vep = sum(int(r.get("n_bound_episodes") or 0) for r in cond_rows)
    n1 = sum(int(r.get("n_slots") or 0) for r in cond_rows)
    fviol = sum(int(r.get("n_bound_viol") or 0) for r in floor_rows)
    fep = sum(int(r.get("n_bound_episodes") or 0) for r in floor_rows)
    n0 = sum(int(r.get("n_slots") or 0) for r in floor_rows)
    p = episode_test(vep, n1, fep, n0) if n1 and n0 else 1.0
    cmp2 = {"k1": viol, "k0": fviol, "e1": vep, "e0": fep, "n1": n1, "n0": n0, "p": p,
            "verdict": "not_above" if (vep == 0 or p > 0.05) else "above"}
    out["C-ii"] = _clean_relative(cmp2)
    tight = [r["tightness"] for r in cond_rows if r.get("tightness") not in ("", None)]
    out["C-ii_numbers"] = dict(cmp2, tightness=max(tight) if tight else None)
    # C-iii: assumption audit
    chunks = sum(int(r.get("n_chunks") or 0) for r in cond_rows)
    over = sum(int(r.get("n_overrun") or 0) for r in cond_rows)
    eps_lim = float(s.calib.get("eps_target") or 1e-3)     # the declared disturbance rate
    ok = (over <= eps_lim * chunks) if chunks else True
    audit = {"n_chunks": chunks, "n_overrun": over, "overrun_limit": eps_lim}
    for col in ("n_exceed_c", "n_exceed_j"):
        k1 = sum(int(r.get(col) or 0) for r in cond_rows)
        k0 = sum(int(r.get(col) or 0) for r in floor_rows)
        pv = episode_test(k1, max(n1, 1), k0, max(n0, 1))
        audit[col] = {"cond": k1, "alone": k0, "p": pv}
        ok = ok and (k1 == 0 or pv > 0.05)
    out["C-iii"] = "PASS" if ok else "FAIL"
    out["C-iii_numbers"] = audit
    return out


def _norms(rows):
    return [float(r["ai_norm"]) for r in rows if r.get("ai_norm") not in ("", None)]


def _c_tenant(s: SessionData, key: str, d_eval_us) -> dict:
    beta0 = [r for r in _rows(s, mode="slotguard", soak=False) if float(r.get("beta_us") or 0) == 0]
    floor = _rows(s, mode="alone", soak=False)
    soak_c = [r for r in _rows(s, mode="slotguard", soak=True) if float(r.get("beta_us") or 0) == 0]
    soak_f = _rows(s, mode="alone", soak=True)
    res = _c_checks(s, beta0 + soak_c, floor + soak_f, key, soak_c, soak_f)
    # C-iv dynamic vs static
    # A pattern whose static blocks admitted no AI work at all is degenerate: "dynamic beats
    # static" is then trivially true and is not evidence for the dynamic rule.
    ratios: dict = {}
    civ = None
    n_cmp = n_deg = 0
    for pat in ("U", s.calib.get("_variable_pattern") or "DDDDU"):
        dyn = _norms([r for r in _rows(s, mode="slotguard", soak=False, pattern=pat)
                      if float(r.get("beta_us") or 0) == 0])
        sta = _norms(_rows(s, mode="static_tdm", soak=False, pattern=pat))
        if dyn and sta:
            n_cmp += 1
            deg = all(v <= 0 for v in sta)
            ratios[pat] = {"slotguard": dyn, "static": sta, "degenerate": deg,
                           "ratio": (np.mean(dyn) / np.mean(sta))
                           if (not deg and np.mean(sta) > 0) else None}
            if deg:
                n_deg += 1
                continue
            held = min(dyn) > max(sta)
            civ = "PASS" if held or civ == "PASS" else "FAIL"
    if civ != "PASS" and n_cmp and n_deg == n_cmp:
        civ = "degenerate"
    res["C-iv"] = civ or "n/a"
    gap, ws = s.calib.get("gap_us"), s.calib.get("w_hat_us") or []
    per = (s.calib.get("timing") or {}).get("period_us")
    ratios["static"] = {"gap_us": gap, "w_hat_min_us": min(ws) if ws else None,
                        "share_limit": (max(0.0, float(gap)) / float(per))
                        if (gap is not None and per) else None}
    res["C-iv_numbers"] = ratios
    norm = _norms(beta0)
    starved = gap is not None and ws and min(ws) > gap
    if norm and float(np.mean(norm)) >= 0.05:
        res["C-v"] = "PASS"
    else:
        res["C-v"] = "starved-as-predicted" if starved else "FAIL"
    res["C-v_numbers"] = {"ai_norm_mean": float(np.mean(norm)) if norm else None}
    if d_eval_us is not None and s.calib.get("c_hat_us") is not None:
        b = s.calib["c_hat_us"] + s.calib["j_hat_us"]
        res["bound_le_d_eval"] = b <= d_eval_us
    return res


def _secondary(s: SessionData, key: str, d_eval_us) -> dict:
    out = {}
    floor = _rows(s, mode="alone", soak=False)
    soak_f = _rows(s, mode="alone", soak=True)
    betas = sorted({float(r["beta_us"]) for r in _rows(s, mode="slotguard")
                    if float(r.get("beta_us") or 0) > 0})
    for b in betas:
        if d_eval_us is not None and s.calib.get("c_hat_us") is not None:
            if s.calib["c_hat_us"] + b + s.calib["j_hat_us"] > d_eval_us:
                out[str(int(b))] = {"label": "evidence about A3",
                                    "skipped": "bound exceeds the evaluation deadline"}
                continue
        reg = [r for r in _rows(s, mode="slotguard", soak=False) if float(r["beta_us"]) == b]
        sk = [r for r in _rows(s, mode="slotguard", soak=True) if float(r["beta_us"]) == b]
        res = _c_checks(s, reg + sk, floor + soak_f, key, sk, soak_f if sk else [])
        res["label"] = "evidence about A3"
        out[str(int(b))] = res
    return out


def evaluate_claims(sessions: list[SessionData]) -> dict:
    simulated = any(s.simulated for s in sessions)
    demo = any(s.demo for s in sessions)
    st = [session_status(s) for s in sessions]
    ok = [s for s, x in zip(sessions, st) if x["status"] == "OK"]
    run_t = {s.tenant for s in sessions}
    not_run = [t for t in ("matmul", "mlp", "memcpy") if t not in run_t]
    out = {"schema": 1, "simulated": simulated, "demo": demo,
           "valid_for_claims": not (simulated or demo), "sessions": st, "not_run": not_run}
    mm = next((s for s in ok if s.tenant == "matmul"), None)
    # ---- claim A
    A: dict = {"result": "INCONCLUSIVE", "where": [], "attribution": "not determinable",
               "numbers": {}}
    if mm is not None:
        ai = {f"{m}@{k}": _a_i(mm, m, k) for m in ("naive", "naive_xproc") for k in ("D", "Dt")}
        for s in ok:
            if s.tenant != "matmul":
                ai[f"{s.tenant}:naive@D"] = _a_i(s, "naive", "D")
                ai[f"{s.tenant}:naive@Dt"] = _a_i(s, "naive", "Dt")
        # a location without a valid block is not evaluated (not "does not hold"); it is
        # listed when its blocks existed but were all invalid
        locs = (("naive", "in-process"), ("naive_xproc", "cross-process"))
        evaluated, not_eval = [], []
        for m, w in locs:
            if _rows(mm, mode=m, soak=False):
                evaluated.append(w)
                continue
            planned = _rows(mm, mode=m, soak=False, valid_only=False)
            if planned:
                why = sorted({str(r.get("_invalid_reason") or "invalid") for r in planned})
                not_eval.append({"where": w, "mode": m, "reason": "; ".join(why)})
        where = [w for m, w in locs if w in evaluated and ai[f"{m}@D"]["holds"]]
        tight = [w for m, w in locs if w in evaluated and ai[f"{m}@Dt"]["holds"]]
        a2 = _a_ii(mm)
        A.update(numbers={"A-i": ai, "A-ii": a2}, attribution=a2["attribution"],
                 evaluated=evaluated, not_evaluated=not_eval)
        if where:
            A.update(result="PASS", where=where)
        elif tight:
            A.update(result="PASS_TIGHT_ONLY", where=tight,
                     note="interference reproduced only at a tight deadline")
        elif "in-process" in evaluated:
            A["result"] = "FAIL"
    # ---- D_eval
    d_eval, key = None, "flag"
    reason = "no in-process miss to fix: B and C use R > C_hat + J_hat (bound events)"
    if mm is not None:
        if A["numbers"]["A-i"]["naive@D"]["holds"]:
            d_eval, key, reason = mm.calib["timing"]["deadline_us"], "D", "naive breaks D"
        elif A["numbers"]["A-i"]["naive@Dt"]["holds"]:
            d_eval, key = mm.calib["timing"]["tight_deadline_us"], "Dt"
            reason = "naive breaks only the tight deadline D'"
    else:
        reason = "matmul session missing or inconclusive; B and C use R > C_hat + J_hat"
    out["d_eval_us"], out["d_eval_reason"] = d_eval, reason
    # ---- claim B
    B: dict = {"result": "INCONCLUSIVE", "knob": "stream priorities (as PyTorch exposes them)",
               "per_tenant": {}, "numbers": {}}
    if (A["result"] in ("PASS", "PASS_TIGHT_ONLY") and A["where"] == ["cross-process"]
            and "in-process" in A.get("evaluated", [])):
        B["result"] = "NOT_APPLICABLE"
        B["note"] = "stream priorities do not act across processes"
    elif ok:
        verdicts = []
        for s in ok:
            alone = _rows(s, mode="alone", pattern=None)
            k0, _, n0 = _pool(alone, key)
            p0 = k0 / n0 if n0 else 0.0
            prio = _rows(s, mode="prio", soak=False)
            cmp = compare_floor(prio, alone, key)
            rate = cmp["k1"] / cmp["n1"] if cmp["n1"] else 0.0
            if cmp["verdict"] == "above" and rate >= max(10 * p0, 1e-5):
                v = "insufficient"
            elif cmp["verdict"] == "not_above":
                v = "restores floor"
            else:
                v = "undetermined"
            verdicts.append(v)
            B["per_tenant"][s.tenant] = {**cmp, "floor_verdict": cmp["verdict"], "verdict": v,
                                         "rate": rate}
        if "insufficient" in verdicts:
            B["result"] = "PASS"
        elif all(v == "restores floor" for v in verdicts):
            B["result"] = "FAIL"
    # ---- claim C
    C: dict = {"result": "INCONCLUSIVE", "per_tenant": {}, "secondary_beta": {}}
    for s in ok:
        C["per_tenant"][s.tenant] = _c_tenant(s, key, d_eval)
        C["secondary_beta"][s.tenant] = _secondary(s, key, d_eval)

    def passed(r, full):
        base = (r["C-i"].startswith("PASS") and r["C-ii"].startswith("PASS")
                and r["C-iii"] == "PASS")
        return base and (r["C-iv"] in ("PASS", "degenerate") if full else True)

    if C["per_tenant"]:
        all_ok = all(passed(r, t == "matmul") for t, r in C["per_tenant"].items())
        if not all_ok:
            C["result"] = "FAIL"
        elif "matmul" in C["per_tenant"]:
            C["result"] = "PASS"
    n_total = sum(sum(int(r.get("n_slots") or 0) for r in _rows(s, mode="slotguard", pattern=None))
                  for s in ok)
    where = "on the simulated GPU" if simulated else PLATFORM
    if any(keepalive_on(s.calib) for s in sessions):
        where += KEEPALIVE_NOTE
    if C["result"] == "PASS":
        C["wording"] = (f"no miss and no bound violation beyond the platform floor in {n_total} "
                        f"slots, with assumptions A1 to A5 audited, {where}")
    elif C["result"] == "FAIL":
        C["wording"] = (f"the gated scheduler did not stay within the platform floor or its "
                        f"assumption audit in {n_total} slots, {where}")
    else:
        C["wording"] = "claim C could not be evaluated (see sessions and reasons)"
    if C["result"] in ("PASS", "FAIL") and any(r.get("C-iv") == "degenerate"
                                               for r in C["per_tenant"].values()):
        C["wording"] += ("; the static worst-case reservation admits no AI work here (gap < "
                         "smallest W_hat), so the comparison with it is degenerate and is not "
                         "evidence for the dynamic rule")
    out["claims"] = {"A": A, "B": B, "C": C}
    return _jsonable(out)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def session_from_run(run_dir: str) -> SessionData:
    rows = summarize_run(run_dir)
    _, calib, meta = _load_run(run_dir)
    if calib is None:
        raise BadInput(f"{run_dir}: calib.json missing")
    calib = dict(calib)
    if meta and isinstance(meta.get("config"), dict):
        calib["_variable_pattern"] = meta["config"].get("experiments", {}).get(
            "variable_load_pattern", "DDDDU")
        calib["_xg_spread_us"] = float(meta["config"].get("analysis", {}).get(
            "xg_spread_us", XG_SPREAD_US))
    tenant = (meta or {}).get("tenant") or calib.get("tenant") or "matmul"
    return SessionData(run_id=(meta or {}).get("run_id", os.path.basename(run_dir.rstrip("/"))),
                       tenant=tenant, calib=calib, rows=rows,
                       simulated=bool((meta or {}).get("simulated", calib.get("simulated"))),
                       demo=bool((meta or {}).get("demo", False)))


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def analyze(run_dirs: list[str], out_dir: str | None) -> dict:
    if not run_dirs:
        raise BadInput("no run directory given")
    sessions = []
    for rd in run_dirs:
        if not os.path.isdir(rd):
            raise BadInput(f"{rd}: not a directory")
        s = session_from_run(rd)
        write_summary(rd, s.rows)
        _write_json(os.path.join(rd, "claims.json"), evaluate_claims([s]))
        sessions.append(s)
    combined = evaluate_claims(sessions)
    if out_dir and len(run_dirs) > 1:
        os.makedirs(out_dir, exist_ok=True)
        _write_json(os.path.join(out_dir, "claims.json"), combined)
    return combined


def _not_evaluated(a: dict) -> str:
    ne = a.get("not_evaluated") or []
    return (" not evaluated: " + ", ".join(x["where"] for x in ne)) if ne else ""


def result_lines(claims: dict) -> list[str]:
    c = claims["claims"]
    tag = " [SIMULATED]" if claims.get("simulated") else (" [demo, not valid for claims]"
                                                          if claims.get("demo") else "")
    lines = ["sessions: " + ", ".join(f"{s['tenant']}={s['status']}" for s in claims["sessions"]),
             f"D_eval: {claims['d_eval_us']} ({claims['d_eval_reason']})",
             f"claim A: {c['A']['result']} where={c['A']['where']} "
             f"attribution={c['A']['attribution']}{_not_evaluated(c['A'])}{tag}",
             f"claim B: {c['B']['result']}{tag}",
             f"claim C: {c['C']['result']}: {c['C']['wording']}{tag}"]
    for s in claims["sessions"]:
        ex = s.get("excluded") or []
        if ex:
            lines.insert(1, f"  {s['tenant']}: excluded invalid baseline blocks: " + ", ".join(
                f"{e['cond_id']} rep{e['rep']} ({str(e.get('reason') or '')[:120]})"
                for e in ex))
        if s["status"] != "OK":
            lines.insert(1, f"  {s['tenant']} INCONCLUSIVE because: " + "; ".join(s["reasons"]))
    for s in claims["sessions"]:
        if s.get("xg_spread") is not None:
            lines.append(f"  X - G in alone blocks [{s['tenant']}]: offset p50 {s['xg_p50']:.1f} "
                         f"us and spread (p99 - p50) {s['xg_spread']:.1f} us (reported only: "
                         f"both are inside C_hat); drift between blocks of the p50 "
                         f"{s['xg_drift']:.1f} us, of the p99 {s['xg_drift99']:.1f} us "
                         f"(limit {s['xg_limit']:g} us)")
    for t, r in c["C"]["per_tenant"].items():
        lines.append(f"  C[{t}]: C-i={r['C-i']} C-ii={r['C-ii']} C-iii={r['C-iii']} "
                     f"C-iv={r['C-iv']} C-v={r['C-v']}")
    return lines


# ----------------------------------------------------------------------------- drop diagnostics

DROP_CAUSES = ("overload", "host_stall", "launch_call_blocked", "late_release", "gpu_exec",
               "gpu_wait", "detected_late", "unknown")


def _r1(x) -> float | None:
    """ns -> us, rounded to 0.1 us, as a Python float; None for a missing value."""
    if x is None:
        return None
    f = float(x)
    if not math.isfinite(f):
        return None
    return round(f / 1000.0, 1)


def _pct_us(x, p: float) -> float | None:
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    return round(percentile_censored(a, p) / 1000.0, 1)


def _cell(v, w: int) -> str:
    if v is None:
        s = "-"
    elif isinstance(v, float):
        s = f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}"
    else:
        s = str(v)
    return s.rjust(w)


def _slot_detail(log, j: int) -> dict:
    """Timing of one launched slot (us); `None` where a value was not observed."""
    rel = int(log.s_release_ns[j])
    s0 = int(log.s_submit_start_ns[j])
    s1 = int(log.s_submit_done_ns[j])
    st = int(log.s_start_ns[j])
    dn = int(log.s_done_ns[j])
    lo = int(log.s_done_lo_ns[j])
    fin = dn >= 0
    span = float(log.s_gpu_span_us[j])
    return {"k": int(j), "late_us": _r1(s0 - rel), "call_us": _r1(s1 - s0),
            "to_start_us": _r1(st - s1) if st >= 0 else None,
            "exec_us": _r1(dn - st) if (st >= 0 and fin) else None,
            "resp_us": _r1(dn - rel) if fin else None,
            "span_us": round(span, 1) if (fin and math.isfinite(span)) else None,
            "unc_us": _r1(dn - lo) if (fin and lo >= 0) else None,
            "stall": bool(log.s_cpu_stall[j]), "ai_out": int(log.s_ai_out[j])}


_HEAD_KEYS = ("late_us", "call_us", "to_start_us", "exec_us", "resp_us", "span_us", "unc_us",
              "stall", "ai_out")


def _cause(ep: dict, head: dict | None, period_us: float | None, overloaded: bool) -> str:
    if ep["n_dropped"] > 100 or overloaded:
        return "overload"
    if ep["n_stall_flagged"] > 0:
        return "host_stall"
    if max(ep["max_call_us"] or 0.0, ep["max_chunk_call_us"] or 0.0) >= 1000.0:
        return "launch_call_blocked"
    if period_us and (ep["max_late_us"] or 0.0) >= period_us:
        return "late_release"
    if head is None or not head.get("resp_us"):
        return "unknown"
    r = head["resp_us"]
    if head["span_us"] is not None and head["span_us"] >= r / 2:
        return "gpu_exec"
    if head["to_start_us"] is not None and head["to_start_us"] >= r / 2:
        return "gpu_wait"
    if (head["exec_us"] is not None and head["exec_us"] >= r / 2
            and (head["span_us"] is None or head["span_us"] < r / 4)):
        return "detected_late"
    return "unknown"


def block_diagnostics(log, *, ka_idx: int | None = None, gap_slots: int = 16,
                      max_episodes: int = 3, context: int = 2) -> dict:
    """Post-hoc account of the dropped slots of one block (a `dispatcher.BlockLog`). Pure.

    A slot is dropped when `max_backlog` slots are outstanding at its release; in a completed
    block a dropped slot is the only kind of unfinished slot. Drops closer than `gap_slots` slots
    form one episode. Per episode the oldest slot still outstanding at the release of the first
    drop (`head`) is broken down into lateness of the release, launch call, launch-to-start,
    execution and detection, and a cause hint is derived (first rule that applies):
    overload (> 100 drops in the episode, or > 5 % of the block's slots dropped), host_stall
    (a stall-flagged slot), launch_call_blocked (a slot or chunk launch call >= 1 ms),
    late_release (a release late by >= T), gpu_exec (GPU span of the head >= half its
    response), gpu_wait (launch-to-start >= half), detected_late (execution seen by the host
    >= half but GPU span < a quarter), unknown. Every value is JSON-serialisable;
    times are in us. Never raises on empty or degenerate logs.
    """
    rel = np.asarray(log.s_release_ns, dtype=np.int64)
    ns = int(rel.size)
    drop = np.asarray(log.s_dropped).astype(bool)
    warm = np.asarray(log.s_warmup).astype(bool)
    done = np.asarray(log.s_done_ns, dtype=np.int64)
    sub0 = np.asarray(log.s_submit_start_ns, dtype=np.int64)
    stall = np.asarray(log.s_cpu_stall).astype(bool)
    fin = done >= 0
    launched = ~drop
    period_ns = int(rel[1] - rel[0]) if ns >= 2 else None
    period_us = _r1(period_ns) if period_ns is not None else None
    # an unfinished launched slot (a block left by the safety exit) is outstanding for ever
    done_eff = np.where(fin, done, np.iinfo(np.int64).max)
    use = fin & ~warm & launched
    R = (done - rel)[use]
    span = np.asarray(log.s_gpu_span_us, dtype=np.float64)[use]
    span = span[np.isfinite(span)]

    c_issue = np.asarray(log.c_issue_ns, dtype=np.int64)
    c_ld = np.asarray(log.c_launch_done_ns, dtype=np.int64)
    c_done = np.asarray(log.c_done_ns, dtype=np.int64)
    c_idx = np.asarray(log.c_rung_idx)
    c_st = np.asarray(log.c_stall).astype(bool)
    nc = int(c_issue.size)
    c_fin = c_done >= 0
    c_dur = (c_done - c_issue)[c_fin]
    c_call = c_ld - c_issue

    # chunks issued while a launched slot was outstanding (submit start <= issue < completion).
    # Launched slots have increasing submit and completion times: the last launched slot whose
    # submit started at or before the issue has the latest completion of all candidates.
    n_while = 0
    if nc and ns and launched.any():
        ls = sub0[launched]
        ld = done_eff[launched]
        pos = np.searchsorted(ls, c_issue, side="right") - 1
        ok = pos >= 0
        n_while = int((ld[pos[ok]] > c_issue[ok]).sum())

    d = {
        "period_us": period_us, "n_slots": ns, "n_warmup": int(warm.sum()),
        "n_dropped": int(drop.sum()), "n_dropped_warmup": int((drop & warm).sum()),
        "n_unfinished": int((~fin).sum()), "n_launched_unfinished": int((~fin & ~drop).sum()),
        "n_stalls": int(log.n_stalls), "n_stall_flagged": int(stall.sum()),
        "max_ran_outstanding": int(log.max_ran_outstanding),
        "max_ai_outstanding": int(log.max_ai_outstanding), "completed": bool(log.completed),
        "chunk_log_full": bool(log.chunk_log_full),
        "resp_p50_us": _pct_us(R, 50), "resp_max_us": _r1(R.max()) if R.size else None,
        "span_p50_us": (round(float(percentile_censored(span, 50)), 1) if span.size else None),
        "n_chunks": nc, "chunks_per_slot": round(nc / ns, 2) if ns else None,
        "chunk_dur_p50_us": _pct_us(c_dur, 50), "chunk_dur_p999_us": _pct_us(c_dur, 99.9),
        "chunk_dur_max_us": _r1(c_dur.max()) if c_dur.size else None,
        "chunk_call_p50_us": _pct_us(c_call, 50),
        "chunk_call_max_us": _r1(c_call.max()) if nc else None,
        "n_chunk_stall": int(c_st.sum()),
        "n_issued_while_slot_outstanding": n_while,
    }
    if ka_idx is not None:
        d["n_fillers"] = int((c_idx == int(ka_idx)).sum())

    # episodes of dropped slots
    di = np.flatnonzero(drop)
    groups: list[list[int]] = []
    for j in di.tolist():
        if groups and j - groups[-1][-1] < gap_slots:
            groups[-1].append(j)
        else:
            groups.append([j])
    d["n_episodes"] = len(groups)
    # a slot slower than the period all the time drops a slot every few periods: the drops are
    # spread over many short episodes, so the block share counts as well
    overloaded = bool(ns) and int(drop.sum()) > 0.05 * ns
    eps = []
    for g in groups[:max_episodes]:
        first, last = g[0], g[-1]
        cand = np.flatnonzero(launched[:first] & (done_eff[:first] > rel[first]))
        hj = int(cand[0]) if cand.size else None
        head = _slot_detail(log, hj) if hj is not None else None
        a = hj if hj is not None else first
        ep = {"first": int(first), "last": int(last), "n_dropped": len(g),
              "in_warmup": bool(warm[first]), "t_ms": round(float(rel[first]) / 1e6, 3),
              "head": hj}
        for key in _HEAD_KEYS:
            ep[key] = head[key] if head is not None else None
        ep["chunk_at_head"] = None
        if hj is not None and nc:
            s = int(sub0[hj])
            m = np.flatnonzero((c_issue <= s) & ((c_done > s) | ~c_fin))
            if m.size:
                i = int(m[-1])
                ep["chunk_at_head"] = {"i": i, "rung_idx": int(c_idx[i]),
                                       "issue_us": _r1(c_issue[i] - rel[hj]),
                                       "dur_us": _r1(c_done[i] - c_issue[i]) if c_fin[i] else None,
                                       "call_us": _r1(c_call[i]), "stall": bool(c_st[i])}
        rng = np.arange(a, last + 1)
        lr = rng[launched[a:last + 1]]
        ep["max_late_us"] = _r1((sub0[lr] - rel[lr]).max()) if lr.size else None
        ep["max_call_us"] = (_r1((np.asarray(log.s_submit_done_ns)[lr] - sub0[lr]).max())
                             if lr.size else None)
        lo_t = int(rel[a]) - (period_ns or 0)
        cw = (c_issue >= lo_t) & (c_issue <= int(rel[last]))
        ep["max_chunk_call_us"] = _r1(c_call[cw].max()) if cw.any() else None
        ep["n_stall_flagged"] = int(stall[a:last + 1].sum())
        ep["cause"] = _cause(ep, head, period_us, overloaded)
        eps.append(ep)
    d["episodes"] = eps
    d["summary"] = _diag_summary(d)
    d["text"] = _diag_text(d, log, eps, context)
    return d


def _diag_summary(d: dict) -> str:
    T = d["period_us"]
    ne = d["n_episodes"]
    s = (f"T={T:.0f} us: " if T is not None else "T=- us: ")
    s += (f"{d['n_slots']} slots ({d['n_warmup']} warm-up), dropped {d['n_dropped']} "
          f"({d['n_dropped_warmup']} in warm-up)")
    if d["n_dropped"]:
        s += f" in {ne} episode{'s' if ne != 1 else ''}"
    cps = d["chunks_per_slot"]
    s += (f", launched-unfinished {d['n_launched_unfinished']}, max outstanding "
          f"{d['max_ran_outstanding']}, host stalls {d['n_stalls']} ({d['n_stall_flagged']} slots "
          f"flagged), chunks {d['n_chunks']} ({cps if cps is not None else '-'} per slot, "
          f"{d['n_issued_while_slot_outstanding']} issued while a slot was outstanding), "
          f"resp p50/max {_cell(d['resp_p50_us'], 0)}/{_cell(d['resp_max_us'], 0)} us")
    if not d["episodes"]:
        return s + "; no dropped slot"
    ep = d["episodes"][0]
    s += (f"; episode 1 at {ep['t_ms'] / 1000.0:.3f} s: slots {ep['first']}..{ep['last']}, "
          f"cause {ep['cause']}")
    if ep["head"] is not None:
        s += (f" (head {ep['head']}: resp {_cell(ep['resp_us'], 0)}, span "
              f"{_cell(ep['span_us'], 0)}, to-start {_cell(ep['to_start_us'], 0)} us)")
    else:
        s += " (no slot outstanding at the first drop)"
    if ne > 1:
        s += f"; {ne - 1} more episode{'s' if ne > 2 else ''}"
    return s


def _wrap(s: str, width: int = 110, indent: str = "  ") -> list[str]:
    import textwrap
    return textwrap.wrap(s, width=width, subsequent_indent=indent, break_on_hyphens=False) or [""]


def _diag_text(d: dict, log, eps: list, context: int) -> str:
    lines = _wrap(d["summary"])
    ns = d["n_slots"]
    rel = np.asarray(log.s_release_ns, dtype=np.int64)
    drop = np.asarray(log.s_dropped).astype(bool)
    c_issue = np.asarray(log.c_issue_ns, dtype=np.int64)
    c_ld = np.asarray(log.c_launch_done_ns, dtype=np.int64)
    c_done = np.asarray(log.c_done_ns, dtype=np.int64)
    c_idx = np.asarray(log.c_rung_idx)
    c_st = np.asarray(log.c_stall).astype(bool)
    for n, ep in enumerate(eps, 1):
        hj = ep["head"]
        a = hj if hj is not None else ep["first"]
        lines += _wrap(
            f"episode {n}: slots {ep['first']}..{ep['last']} ({ep['n_dropped']} dropped"
            f"{', in warm-up' if ep['in_warmup'] else ''}) at {ep['t_ms']:.1f} ms, cause "
            f"{ep['cause']}; head {hj if hj is not None else '-'}; over head..last: max late "
            f"{_cell(ep['max_late_us'], 0).strip()}, max launch call "
            f"{_cell(ep['max_call_us'], 0).strip()}, max chunk call "
            f"{_cell(ep['max_chunk_call_us'], 0).strip()} us, {ep['n_stall_flagged']} slots "
            f"stall-flagged")
        ch = ep["chunk_at_head"]
        if ch is not None:
            lines += _wrap(f"  chunk outstanding at the launch of the head: #{ch['i']} rung "
                           f"{ch['rung_idx']}, issued {_cell(ch['issue_us'], 0).strip()} us "
                           f"from the head's release, call {_cell(ch['call_us'], 0).strip()} us, "
                           f"duration {_cell(ch['dur_us'], 0).strip()} us, stall "
                           f"{int(ch['stall'])}")
        elif hj is not None:
            lines.append("  no chunk outstanding at the launch of the head")
        lo = max(0, a - context)
        hi = min(ep["last"] + context, a + 16, ns - 1)
        lines.append("  " + "".join(_cell(c, w) for c, w in (
            ("k", 7), ("rel_ms", 10), ("late", 8), ("call", 8), ("to_st", 8), ("exec", 8),
            ("resp", 8), ("span", 8), ("unc", 8), ("ai", 4), ("stall", 6), ("drop", 5))))
        for j in range(lo, hi + 1):
            if drop[j]:
                row = [j, round(rel[j] / 1e6, 3)] + [None] * 7 + [None, None, 1]
            else:
                x = _slot_detail(log, j)
                row = [j, round(rel[j] / 1e6, 3), x["late_us"], x["call_us"], x["to_start_us"],
                       x["exec_us"], x["resp_us"], x["span_us"], x["unc_us"], x["ai_out"],
                       int(x["stall"]), 0]
            ws = (7, 10, 8, 8, 8, 8, 8, 8, 8, 4, 6, 5)
            cells = [_cell(row[0], ws[0]), f"{row[1]:.3f}".rjust(ws[1])]
            cells += [_cell(v, w) for v, w in zip(row[2:], ws[2:])]
            lines.append("  " + "".join(cells))
        t_lo = int(rel[lo])
        t_hi = int(rel[ep["last"]])
        sel = np.flatnonzero((c_issue >= t_lo) & (c_issue <= t_hi))
        if sel.size:
            lines += _wrap(f"  chunks issued from the release of slot {lo} to that of slot "
                           f"{ep['last']}: {sel.size} (issue in us relative to the release of "
                           f"slot {a})", indent="    ")
            lines.append("  " + "".join(_cell(c, w) for c, w in (
                ("#", 9), ("rung", 6), ("issue", 10), ("call", 8), ("dur", 8), ("stall", 6))))
            show = sel.tolist() if sel.size <= 12 else sel[:6].tolist() + [-1] + sel[-6:].tolist()
            for i in show:
                if i < 0:
                    lines.append(f"  {'...':>9} ({sel.size - 12} more)")
                    continue
                dur = _r1(c_done[i] - c_issue[i]) if c_done[i] >= 0 else None
                lines.append("  " + _cell(int(i), 9) + _cell(int(c_idx[i]), 6)
                             + _cell(_r1(c_issue[i] - rel[a]), 10)
                             + _cell(_r1(c_ld[i] - c_issue[i]), 8) + _cell(dur, 8)
                             + _cell(int(c_st[i]), 6))
        else:
            lines += _wrap(f"  no chunk issued from the release of slot {lo} to that of slot "
                           f"{ep['last']}", indent="    ")
    if d["n_episodes"] > len(eps):
        lines.append(f"  ({d['n_episodes'] - len(eps)} more episodes not detailed)")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- chunk audit detail
# Reported only (RESULTS.md section 7): no claim and no check reads these two functions. The chunk
# masks repeat those of `summarize_block` line for line, so that the counts add up to its
# `n_overrun` and `n_overrun_cross`; `summarize_block` itself is left as it is.

AUDIT_KEYS = ("rung", "w_hat_us", "n", "n_planned_cross", "n_stall", "dur_p50_us", "dur_p99_us",
              "dur_p999_us", "dur_max_us", "launch_p50_us", "n_overrun", "n_overrun_cross",
              "over_excess_p50_us", "over_excess_max_us", "over_launch_p50_us", "n_past_budget")
PROFILE_KEYS = ("t_s", "slots", "miss", "miss_tight", "stall_slots", "r_p50_us", "g_p50_us",
                "chunks", "overruns", "overruns_cross", "chunk_p50_us", "fillers", "chunk_rung")


def _chunk_masks(block: Block) -> dict:
    """Per-chunk arrays and masks of one block, defined as in `summarize_block`: AI chunks are
    `c_rung != 0`; duration `(c_done - c_issue) / 1000`; an overrun is finished, has a finite
    `c_wcet_us`, was not planned to cross a release, is not stall-flagged and ran longer than
    its `c_wcet_us`; `past_budget`: planned to cross, finished, not stall-flagged and ended after
    `c_next_release + beta` (`beta_us` of the block; 0 or missing: never)."""
    a, m = block.arrays, block.meta
    cr = np.asarray(a["c_rung"])
    ai = cr != 0
    done_ns = np.asarray(a["c_done_ns"], dtype=np.int64)
    issue_ns = np.asarray(a["c_issue_ns"], dtype=np.int64)
    nxt = np.asarray(a["c_next_release_ns"], dtype=np.int64)
    wc = np.asarray(a["c_wcet_us"]).astype(np.float64)
    dur = (done_ns - issue_ns) / 1000.0
    launch = (np.asarray(a["c_launch_done_ns"], dtype=np.int64) - issue_ns) / 1000.0
    done = done_ns >= 0
    pc = np.asarray(a["c_planned_cross"])
    cst = a.get("c_stall")
    cst = np.zeros(cr.size, bool) if cst is None else (np.asarray(cst) == 1)
    fin = done & np.isfinite(wc) & (pc == 0)
    over = fin & (dur > wc) & ~cst & ai
    beta = m.get("beta_us")
    beta_ns = int(round(float(beta) * 1000)) if beta not in (None, "") else 0
    past = ((pc == 1) & done & ~cst & (done_ns > nxt + beta_ns) & ai) if beta_ns > 0 \
        else np.zeros(cr.size, bool)
    return {"rung": cr, "ai": ai, "issue_ns": issue_ns, "done": done, "dur": dur,
            "launch": launch, "wc": wc, "planned": pc == 1, "not_planned": pc == 0,
            "stall": cst, "over": over, "cross": over & (done_ns > nxt), "past": past}


def _p(x, p: float) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    return percentile_censored(x, p) if x.size else None


def _med(x) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    return float(np.median(x)) if x.size else None


def chunk_audit(blocks: list[Block]) -> list[dict]:
    """The AI chunks of `blocks` pooled (the caller passes the blocks of one cond_id), one dict
    per rung value present, ascending (keys `AUDIT_KEYS`). Durations in us; `dur_*` over finished
    chunks that are neither stall-flagged nor planned to cross (nearest-rank percentiles);
    `w_hat_us`, `launch_p50_us` and the `over_*` values are medians / maxima. Summed over the
    rungs, `n_overrun` and `n_overrun_cross` equal those of `summarize_block` for the same
    blocks. Pure; reported only."""
    keys = ("rung", "ai", "done", "dur", "launch", "wc", "planned", "not_planned", "stall",
            "over", "cross", "past")
    parts = [_chunk_masks(b) for b in blocks]
    if not parts:
        return []
    c = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    out = []
    for r in np.unique(c["rung"][c["ai"]]):
        sel = c["ai"] & (c["rung"] == r)
        wc = c["wc"][sel & c["not_planned"]]
        wc = wc[np.isfinite(wc)]
        clean = sel & c["done"] & ~c["stall"] & c["not_planned"]
        d = c["dur"][clean]
        ov = sel & c["over"]
        exc = (c["dur"] - c["wc"])[ov]
        out.append({
            "rung": int(r), "w_hat_us": _med(wc), "n": int(sel.sum()),
            "n_planned_cross": int((sel & c["planned"]).sum()),
            "n_stall": int((sel & c["done"] & c["stall"]).sum()),
            "dur_p50_us": _p(d, 50), "dur_p99_us": _p(d, 99), "dur_p999_us": _p(d, 99.9),
            "dur_max_us": float(d.max()) if d.size else None,
            "launch_p50_us": _med(c["launch"][clean]),
            "n_overrun": int(ov.sum()), "n_overrun_cross": int((sel & c["cross"]).sum()),
            "over_excess_p50_us": _med(exc),
            "over_excess_max_us": float(exc.max()) if exc.size else None,
            "over_launch_p50_us": _med(c["launch"][ov]),
            "n_past_budget": int((sel & c["past"]).sum()),
        })
    return out


def _top_rung(block: Block) -> int | None:
    """The most frequent AI rung value of a block (the smallest on a tie); None without AI
    chunks."""
    cr = np.asarray(block.arrays["c_rung"])
    cr = cr[cr != 0]
    if not cr.size:
        return None
    v, n = np.unique(cr, return_counts=True)
    return int(v[int(np.argmax(n))])


def time_profile(block: Block, bin_s: float = 10.0) -> list[dict]:
    """The measured window of one block (warm-up slots excluded) in bins of `bin_s` seconds from
    the end of the warm-up; the last bin takes the remainder of the window and may be shorter.
    Slots are binned by nominal release, chunks by issue time; a chunk issued before the window
    (warm-up) counts in the first bin and one issued after it in the last, so that the columns
    add up to the block's `n_miss`, `n_miss_tight`, `n_overrun` and `n_overrun_cross`. Misses as
    in `summarize_block` (dropped and unfinished slots are misses). `chunk_p50_us` is the median
    duration of the bin's finished, not stall-flagged AI chunks of the block's most frequent rung
    (`chunk_rung`). Keys `PROFILE_KEYS`. Pure; reported only."""
    m, a = block.meta, block.arrays
    w0, w1 = _measured_window_ns(m)
    rel = np.asarray(a["s_release_ns"], dtype=np.int64)
    if w1 <= w0:                        # metadata without the window: use the slots themselves
        T = int(round(float(m.get("period_us") or 0) * 1000))
        ms = np.asarray(a["s_warmup"]) == 0
        w0 = int(rel[ms].min()) if ms.any() else 0
        w1 = int(rel[ms].max()) + T if ms.any() else w0
    bin_ns = int(round(float(bin_s) * 1e9))
    nb = max(1, int(math.ceil((w1 - w0) / bin_ns - 1e-9))) if bin_ns > 0 else 1
    bins = [{k: 0 for k in PROFILE_KEYS} for _ in range(nb)]
    top = _top_rung(block)
    for i, b in enumerate(bins):
        b.update(t_s=i * bin_ns / 1e9, r_p50_us=None, g_p50_us=None, chunk_p50_us=None,
                 chunk_rung=top)

    def idx(t):
        return np.clip((np.asarray(t, dtype=np.int64) - w0) // bin_ns, 0, nb - 1).astype(int)

    if rel.size:
        d = derive(block)
        ms = d.measured
        bi = idx(rel[ms])
        miss, mt, st = d.miss[ms], d.miss_tight[ms], d.stall[ms]
        R = d.R[ms]
        fin = np.asarray(a["s_done_ns"])[ms] >= 0
        G = d.G[ms]
        for i in range(nb):
            s = bi == i
            gs = G[s & fin]
            gs = gs[np.isfinite(gs)]
            bins[i].update(slots=int(s.sum()), miss=int(miss[s].sum()),
                           miss_tight=int(mt[s].sum()), stall_slots=int(st[s].sum()),
                           r_p50_us=_p(R[s], 50), g_p50_us=_p(gs, 50))
    c = _chunk_masks(block)
    if c["rung"].size:
        ci = idx(c["issue_ns"])
        ok = c["ai"] & c["done"] & ~c["stall"] & (c["rung"] == (top if top is not None else -1))
        for i in range(nb):
            s = ci == i
            bins[i].update(chunks=int((s & c["ai"]).sum()), overruns=int((s & c["over"]).sum()),
                           overruns_cross=int((s & c["cross"]).sum()),
                           chunk_p50_us=_med(c["dur"][s & ok]),
                           fillers=int((s & ~c["ai"]).sum()))
    return bins
