import math

import numpy as np
import pytest
from scipy.stats import binomtest

from slotguard.analysis import (SUMMARY_COLUMNS, SessionData, clopper_pearson, episode_test,
                                episodes, evaluate_claims, ols, percentile_censored, rule_of_three)
from slotguard.calibrate import bound_of, robust_max

LITERAL_COLUMNS = [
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


def test_summary_columns_literal():
    assert SUMMARY_COLUMNS == LITERAL_COLUMNS


def test_percentiles_nearest_rank_with_inf():
    x = np.arange(1, 101, dtype=float)
    assert percentile_censored(x, 50) == 50
    assert percentile_censored(x, 99) == 99
    assert percentile_censored(x, 99.9) == 100
    assert percentile_censored(np.arange(1, 1001), 99.9) == 999
    y = np.array([1.0, 2.0, np.inf, np.inf])
    assert percentile_censored(y, 50) == 2 and math.isinf(percentile_censored(y, 75))
    assert math.isnan(percentile_censored(np.array([]), 50))


def test_clopper_pearson_known_values():
    lo, hi = clopper_pearson(0, 100)
    assert lo == 0 and round(hi, 4) == 0.0362
    lo, hi = clopper_pearson(5, 100)
    assert (round(lo, 4), round(hi, 4)) == (0.0164, 0.1128)


def test_rule_of_three():
    assert rule_of_three(1_200_000) == 2.5e-6


def test_episodes():
    f = np.zeros(100, bool)
    assert episodes(f) == 0
    f[[10, 25]] = True                      # 15 apart: merged
    assert episodes(f, 16) == 1
    f = np.zeros(100, bool)
    f[[10, 26]] = True                      # 16 apart: split
    assert episodes(f, 16) == 2
    f = np.zeros(100, bool)
    f[10:20] = True
    f[60] = True
    assert episodes(f, 16) == 2


def test_episode_test():
    assert episode_test(0, 10, 0, 10) == 1.0
    for e1, n1, e0, n0 in [(5, 1000, 1, 3000), (2, 50, 2, 50), (0, 10, 3, 10)]:
        want = binomtest(e1, e0 + e1, n1 / (n0 + n1), alternative="greater").pvalue
        assert episode_test(e1, n1, e0, n0) == pytest.approx(want)


def test_ols_exact():
    s, i, r2 = ols([1, 2, 3, 4], [3, 5, 7, 9])
    assert s == pytest.approx(2) and i == pytest.approx(1) and r2 == pytest.approx(1)


def test_robust_max():
    rng = np.random.default_rng(0)
    x = rng.uniform(100, 110, 5000)
    m, eps, n = robust_max(x, 2.0)
    assert m == x.max() and eps == 0 and n == 0
    x2 = np.concatenate([x, [5000.0, 6000.0]])
    m, eps, n = robust_max(x2, 2.0)
    assert m == x.max() and n == 2 and eps == pytest.approx(2 / x2.size)
    assert robust_max(x2, float("inf"))[0] == 6000.0
    small = np.concatenate([x[:500], [9999.0]])
    assert robust_max(small, 2.0)[0] == 9999.0          # < 1000 samples: no exclusion


def test_bound_of_quantile_rule():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.uniform(100, 110, 9990), np.full(10, 5000.0)])   # 1e-3 disturbed
    b, eps, n = bound_of(x, 99.9, 2.0)
    assert b <= 110 and n == 10 and eps == pytest.approx(1e-3)
    # the bound does not creep with the sample count the way a maximum does
    assert bound_of(np.tile(x, 10), 99.9, 2.0)[0] == b
    # one disturbance more than the declared rate: the bound must cover it
    assert bound_of(np.concatenate([x, [5000.0, 5000.0]]), 99.9, 2.0)[0] == 5000.0
    assert bound_of(x, 99.0, 2.0)[0] <= 110
    assert bound_of(x, 100.0, 2.0) == robust_max(x, 2.0)        # quantile 100: the k_out rule
    assert bound_of(x[:500], 99.9, 2.0)[0] == x[:500].max()     # few samples: the maximum
    assert math.isinf(bound_of(np.concatenate([x, np.full(20, np.inf)]), 99.9, 2.0)[0])
    assert math.isnan(bound_of(np.array([]), 99.9, 2.0)[0])


# ------------------------------------------------------------------ claims on hand-built sessions

N = 60000


def row(mode, cond=None, rep=0, *, n=N, miss=0, ep=0, miss_t=None, ep_t=None, flag=0, flag_ep=0,
        soak=False, beta=None, pattern="U", ai_norm="", viol=0, viol_ep=0, chunks=0, overrun=0,
        exc_c=0, exc_j=0, drop=0, p999=200.0, med_chunk=float("nan"), rung="", xg=5.0, valid=1,
        xg50=None):
    miss_t = miss if miss_t is None else miss_t
    ep_t = ep if ep_t is None else ep_t
    ev = {"D": {"n": miss, "ep": ep, "n_ns": miss, "ep_ns": ep},
          "Dt": {"n": miss_t, "ep": ep_t, "n_ns": miss_t, "ep_ns": ep_t},
          "flag": {"n": flag, "ep": flag_ep, "n_ns": flag, "ep_ns": flag_ep}}
    return {"cond_id": cond or mode, "mode": mode, "rep": rep, "soak": int(soak),
            "beta_us": beta if beta is not None else "", "pattern": pattern, "n_slots": n,
            "n_miss": miss, "n_episodes": ep, "n_miss_tight": miss_t, "n_drop": drop,
            "ai_norm": ai_norm, "n_bound_viol": viol, "n_bound_episodes": viol_ep,
            "n_chunks": chunks, "n_overrun": overrun, "n_exceed_c": exc_c, "n_exceed_j": exc_j,
            "resp_p999": p999, "_median_chunk_us": med_chunk, "rung": rung,
            "xg_p99": xg if mode == "alone" else "", "valid": valid, "tightness": 0.8,
            "xg_p50": (xg - 3.0 if xg50 is None else xg50) if mode == "alone" else "",
            "_ev": ev, "_misses": []}


CALIB = {"timing": {"period_us": 500.0, "deadline_us": 1500.0, "tight_deadline_us": 500.0},
         "eps_c": 0.0, "c_hat_us": 200.0, "j_hat_us": 40.0, "gap_us": 240.0,
         "w_hat_us": [60.0, 100.0, 200.0]}


def session(tenant="matmul", *, naive_miss=30000, naive_ep=3, xproc_miss=None, prio_miss=20000,
            prio_ep=3, sg_miss=0, alone_miss=0, alone_ep=0, sg_soak_miss=0, sg_soak_ep=0,
            alone_soak_miss=0, alone_soak_ep=0, naive_tight=None, chunk_hol=True,
            static_norm=0.3, sg_norm=0.45, extra=()):
    rows = []
    for rep in range(3):
        rows += [row("alone", rep=rep, miss=alone_miss, ep=alone_ep),
                 row("alone", rep=rep, miss=alone_miss, ep=alone_ep),
                 row("ai_alone", rep=rep, n=0, ai_norm=1.0),
                 row("naive", rep=rep, miss=naive_miss, ep=naive_ep, miss_t=naive_tight,
                     ep_t=naive_ep if naive_tight is None else (3 if naive_tight else 0),
                     ai_norm=0.9),
                 row("prio", rep=rep, miss=prio_miss, ep=prio_ep, flag=prio_miss,
                     flag_ep=prio_ep, ai_norm=0.8),
                 row("static_tdm", rep=rep, ai_norm=static_norm, chunks=1000),
                 row("slotguard", "slotguard-b0", rep=rep, beta=0, miss=sg_miss,
                     ep=1 if sg_miss else 0, ai_norm=sg_norm, chunks=3000),
                 row("slotguard", "slotguard-b500", rep=rep, beta=500, ai_norm=0.6, chunks=2000)]
        if xproc_miss is not None:
            rows.append(row("naive_xproc", rep=rep, miss=xproc_miss, ep=3 if xproc_miss else 0))
        for k, r in enumerate([16, 64, 256, 1024]):
            d = [40.0, 160.0, 640.0, 2560.0][k]
            y = 200 + d if chunk_hol else 300 + 10 * k
            rows.append(row("chunk", f"chunk-r{r}", rep=rep, rung=r, med_chunk=d, p999=y))
    rows += [row("alone", "alone-soak", n=1_200_000, soak=True, miss=alone_soak_miss,
                 ep=alone_soak_ep),
             row("slotguard", "slotguard-b0-soak", n=1_200_000, soak=True, beta=0,
                 miss=sg_soak_miss, ep=sg_soak_ep, chunks=60000)]
    rows += list(extra)
    return SessionData(run_id=f"r-{tenant}", tenant=tenant, calib=dict(CALIB), rows=rows)


def test_all_pass_clean():
    c = evaluate_claims([session(xproc_miss=0)])
    assert c["claims"]["A"]["result"] == "PASS"
    assert c["claims"]["A"]["where"] == ["in-process"]
    assert c["claims"]["A"]["attribution"] == "head-of-line-like"
    assert c["d_eval_us"] == 1500.0
    assert c["claims"]["B"]["result"] == "PASS"
    ct = c["claims"]["C"]["per_tenant"]["matmul"]
    assert ct["C-i"] == "PASS-clean" and "3/N" in ct["C-i_statement"]
    assert ct["C-ii"] == "PASS-clean" and ct["C-iii"] == "PASS" and ct["C-iv"] == "PASS"
    assert ct["C-v"] == "PASS"
    assert c["claims"]["C"]["result"] == "PASS"
    assert "platform floor" in c["claims"]["C"]["wording"]
    assert c["not_run"] == ["mlp", "memcpy"]
    assert c["valid_for_claims"] is True


def _alone_episodes(n_ns):
    """Every alone block with three miss episodes, of which `n_ns` are not stall-flagged."""
    s = session()
    for r in s.rows:
        if r["mode"] == "alone":
            r["_ev"]["D"] = {"n": 3, "ep": 3, "n_ns": n_ns, "ep_ns": n_ns}
    return s


def test_alone_miss_episodes_explained_by_host_stalls_keep_the_session_valid():
    st = evaluate_claims([_alone_episodes(0)])["sessions"][0]
    assert st["status"] == "OK" and st["e0"] == 21 and st["e0_nostall"] == 0
    st = evaluate_claims([_alone_episodes(3)])["sessions"][0]
    assert st["status"] == "INCONCLUSIVE" and st["e0_nostall"] == 21
    assert any("not explained by a host stall" in r for r in st["reasons"])


def _with_xg(pairs, calib=None):
    s = session()
    alone = [r for r in s.rows if r["mode"] == "alone"]
    for r, (p50, p99) in zip(alone, pairs * len(alone)):
        r["xg_p50"], r["xg_p99"] = p50, p99
    if calib:
        s.calib = dict(s.calib, **calib)
    return evaluate_claims([s])["sessions"][0]


def test_xg_constant_offset_is_reported_not_judged():
    st = _with_xg([(90.0, 110.0)])            # 90 us launch latency, steady: fine
    assert st["status"] == "OK" and st["xg_p50"] == 90.0 and st["xg_p99"] == 110.0
    assert st["xg_spread"] == 20.0 and st["xg_drift"] == 0.0 and st["xg_limit"] == 50.0


def test_xg_spread_is_reported_and_drift_makes_session_inconclusive():
    # a launch latency with a tail (p99 far above p50), the same in every block: it is inside
    # the calibrated quantile, so it is reported and not judged (second laptop run: 42 / 171 us)
    st = _with_xg([(42.0, 171.0)])
    assert st["status"] == "OK" and st["xg_spread"] == 129.0 and st["xg_drift99"] == 0.0
    st = _with_xg([(20.0, 30.0), (80.0, 90.0)])   # the level drifts between blocks
    assert st["status"] == "INCONCLUSIVE" and "p50" in st["reasons"][0]
    st = _with_xg([(20.0, 60.0), (25.0, 140.0)])  # the tail drifts between blocks
    assert st["status"] == "INCONCLUSIVE" and "p99 drifts" in st["reasons"][0]
    two = [(20.0, 60.0), (25.0, 140.0)]
    assert _with_xg(two, {"_xg_spread_us": 100.0})["status"] == "OK"   # config key
    assert _with_xg(two, {"_xg_spread_us": float("inf")})["status"] == "OK"


def test_failed_calibration_check_or_eps_makes_session_inconclusive():
    def status(calib):
        s = session()
        s.calib = dict(s.calib, **calib)
        return evaluate_claims([s])["sessions"][0]
    st = status({"checks": {"a4_c_hat_le_period": False, "bound_le_deadline": True}})
    assert st["status"] == "INCONCLUSIVE" and "A4" in st["reasons"][0]
    st = status({"checks": {"a4_c_hat_le_period": True, "bound_le_deadline": False}})
    assert st["status"] == "INCONCLUSIVE" and "C_hat + J_hat > D" in st["reasons"][0]
    assert status({"eps_c": 5e-3})["status"] == "INCONCLUSIVE"
    assert status({"eps_c": 5e-3, "eps_target": 1e-2})["status"] == "OK"   # calib.quantile: 99
    assert status({"eps_c": 1e-3, "eps_target": 1e-3})["status"] == "OK"


def test_service_time_excludes_queueing_behind_the_previous_slot():
    from slotguard.analysis import service_us
    # T = 500 us, ordinary service 190 us; slot 1 is hit by a 1500 us disturbance
    sub = np.array([30, 530, 1030, 1530, 2030, 2530, 3030, 3530], np.int64) * 1000
    done = np.array([220, 2030, 2220, 2410, 2600, 2790, -1, 3720], np.int64) * 1000
    s = service_us(sub, done)
    x = np.where(done >= 0, (done - sub) / 1000.0, np.inf)
    assert x[1:6].tolist() == [1500.0, 1190.0, 880.0, 570.0, 260.0]   # one event, five long X
    assert s.tolist() == [190.0, 1500.0, 190.0, 190.0, 190.0, 190.0, np.inf, 190.0]
    assert service_us(np.zeros(0), np.zeros(0)).size == 0


def test_xg_values_only_slots_launched_onto_an_empty_stream():
    from slotguard.analysis import xg_values
    done = np.array([100, 1050, 1100, -1, 2100], np.int64)
    sub0 = np.array([0, 500, 1000, 1500, 2000], np.int64)      # slot 2 launched before 1 done
    X = np.array([90.0, 190.0, 95.0, np.inf, 80.0])
    G = np.array([50.0, 60.0, 55.0, np.nan, 50.0])
    v = xg_values(done, sub0, X, G, np.ones(5, bool))
    assert v.tolist() == [130.0]          # slot 1 only: 0 has no predecessor, 4 follows a loss


def test_inconclusive_when_floor_noisy():
    c = evaluate_claims([session(alone_miss=200, alone_ep=3)])
    assert c["sessions"][0]["status"] == "INCONCLUSIVE"
    assert c["claims"]["A"]["result"] == "INCONCLUSIVE"
    assert c["claims"]["C"]["result"] == "INCONCLUSIVE"


def test_fail_when_nothing_breaks():
    c = evaluate_claims([session(naive_miss=0, naive_ep=0, naive_tight=0, xproc_miss=0,
                                 prio_miss=0, prio_ep=0)])
    assert c["claims"]["A"]["result"] == "FAIL"
    assert c["d_eval_us"] is None and "C_hat + J_hat" in c["d_eval_reason"]
    assert c["claims"]["B"]["result"] == "FAIL"        # flag events: prio restores the floor
    assert c["claims"]["C"]["result"] == "PASS"


def test_pass_tight_only():
    c = evaluate_claims([session(naive_miss=0, naive_ep=0, naive_tight=20000)])
    assert c["claims"]["A"]["result"] == "PASS_TIGHT_ONLY"
    assert c["d_eval_us"] == 500.0


def test_cross_process_only_makes_b_not_applicable():
    c = evaluate_claims([session(naive_miss=0, naive_ep=0, naive_tight=0, xproc_miss=30000)])
    assert c["claims"]["A"]["result"] == "PASS"
    assert c["claims"]["A"]["where"] == ["cross-process"]
    assert c["claims"]["B"]["result"] == "NOT_APPLICABLE"


def test_pass_relative_and_fail_c():
    c = evaluate_claims([session(alone_soak_miss=3, alone_soak_ep=1, sg_soak_miss=2,
                                 sg_soak_ep=1)])
    assert c["claims"]["C"]["per_tenant"]["matmul"]["C-i"] == "PASS-relative"
    c = evaluate_claims([session(sg_soak_miss=50, sg_soak_ep=12)])
    assert c["claims"]["C"]["per_tenant"]["matmul"]["C-i"] == "FAIL"
    assert c["claims"]["C"]["result"] == "FAIL"


def test_c_iv_fails_when_static_is_as_good():
    c = evaluate_claims([session(static_norm=0.5, sg_norm=0.45)])
    assert c["claims"]["C"]["per_tenant"]["matmul"]["C-iv"] == "FAIL"
    assert c["claims"]["C"]["result"] == "FAIL"


def test_attribution_contention():
    c = evaluate_claims([session(chunk_hol=False)])
    assert c["claims"]["A"]["attribution"] == "contention-dominated"


def test_d_eval_null_uses_flag_events_and_missing_tenants():
    s = session("mlp", naive_miss=0, naive_ep=0, naive_tight=0)
    c = evaluate_claims([s])
    assert c["not_run"] == ["matmul", "memcpy"]
    assert c["d_eval_us"] is None
    assert c["claims"]["A"]["result"] == "INCONCLUSIVE"
    assert c["claims"]["B"]["per_tenant"]["mlp"]["verdict"] == "insufficient"   # flag events
    assert c["claims"]["C"]["result"] == "INCONCLUSIVE"     # matmul not run


def test_starved_as_predicted_and_simulated_flag():
    s = session(sg_norm=0.0)
    s.calib["w_hat_us"] = [300.0, 400.0]
    s.simulated = True
    c = evaluate_claims([s])
    assert c["claims"]["C"]["per_tenant"]["matmul"]["C-v"] == "starved-as-predicted"
    assert c["simulated"] is True and c["valid_for_claims"] is False


def test_secondary_beta_labelled():
    c = evaluate_claims([session()])
    sec = c["claims"]["C"]["secondary_beta"]["matmul"]["500"]
    assert sec["label"] == "evidence about A3" and sec["C-i"] == "PASS-clean"


def test_sustained_failure_is_above_the_floor_despite_one_episode():
    # One repetition, no soak (the demo and the simulated run): a block that misses 80 % of its
    # slots in one unbroken episode must not be reported as "restores the floor".
    from slotguard.analysis import compare_floor
    floor = [row("alone", n=20000), row("alone", n=20000)]
    cmp = compare_floor([row("prio", n=20000, miss=16000, ep=1)], floor, "D")
    assert cmp["p"] > 0.05 and cmp["gross_rate"] and cmp["verdict"] == "above"
    # a single short burst is still judged by the episode test
    cmp = compare_floor([row("prio", n=20000, miss=40, ep=1)], floor, "D")
    assert not cmp["gross_rate"] and cmp["verdict"] == "not_above"


# ------------------------------------------------------------------ split of X (third laptop run)

PT = 500_000          # period, ns


def _split_log(n=300):
    """Hand-made slot log: launch-to-start 30 us, host execution 200 us, GPU span 190 us,
    detection uncertainty 3 us, with marked exceptions (see test_split_stats_every_field)."""
    k = np.arange(n, dtype=np.int64)
    rel = k * PT
    e = np.full(n, 200_000, np.int64)
    G = np.full(n, 190.0)
    e[:31], G[:31] = 160_000, 150.0                  # first tenth: G 150
    e[271:], G[271:] = 260_000, 250.0                # last tenth: G 250
    e[100], G[100] = 320_000, 300.0                  # a long slot, host exec - G 20
    e[250] = 460_000                                 # runs past the next launch: 251 queued
    start = rel + 60_000
    start[200] = -1                                  # start never seen
    done = start.copy()
    done[start < 0] = rel[200] + 260_000
    done[start >= 0] = start[start >= 0] + e[start >= 0]
    lo = done - 3_000
    lo[50] = done[50] - 30_000                       # one slot detected 30 us late
    return {"s_release_ns": rel, "s_submit_start_ns": rel + 10_000,
            "s_submit_done_ns": rel + 30_000, "s_done_ns": done,
            "s_gpu_span_us": G.astype(np.float32), "s_start_ns": start, "s_done_lo_ns": lo}


def test_split_stats_every_field():
    from slotguard.analysis import split_stats
    a = _split_log()
    use = np.ones(300, bool)
    use[10] = False
    sp = split_stats(a, use, PT)
    # in the mask: 1..299 without 10 (not in use), 200 (start unseen), 251 (launched behind 250)
    assert sp["n"] == 296
    assert sp["a_p50"] == sp["a_p99"] == 30.0
    assert sp["e_p50"] == 200.0 and sp["e_p99"] == 260.0
    assert (sp["g_p10"], sp["g_p50"], sp["g_p99"]) == (190.0, 190.0, 250.0)
    assert sp["eg_p50"] == sp["eg_p99"] == 10.0
    assert (sp["u_p50"], sp["u_p99"], sp["u_max"], sp["n_u_gt20"]) == (3.0, 3.0, 30.0, 1)
    assert sp["g_first"] == 150.0 and sp["g_last"] == 250.0       # first / last tenth (< 4 s)
    # X above its own p99 (290 us): slots 100 (X 350) and 250 (X 490)
    assert (sp["tail_a"], sp["tail_g"], sp["tail_eg"]) == (30.0, 190.0, 20.0)


def test_split_stats_empty_and_excluded():
    from slotguard.analysis import SPLIT_KEYS, split_stats
    a = _split_log()
    sp = split_stats(a, np.zeros(300, bool), PT)
    assert sp["n"] == 0 and sp["n_u_gt20"] == 0
    assert all(sp[k] is None for k in SPLIT_KEYS if k not in ("n", "n_u_gt20"))
    empty = {k: v[:0] for k, v in a.items()}
    assert split_stats(empty, np.zeros(0, bool), PT)["n"] == 0
    # every slot launched behind a running one: nothing in the mask, the uncertainty remains
    b = dict(a, s_done_ns=a["s_release_ns"] + PT + 20_000)
    sp = split_stats(b, np.ones(300, bool), PT)
    assert sp["n"] == 0 and sp["g_p50"] is None and sp["u_max"] is not None
    # old logs (no start / lower bound): no split, no uncertainty
    old = {k: v for k, v in a.items() if k not in ("s_start_ns", "s_done_lo_ns")}
    sp = split_stats(old, np.ones(300, bool), PT)
    assert sp["n"] == 0 and sp["u_p99"] is None


def _summary_block(tmp_path=None):
    from slotguard.analysis import Block
    n = 300
    a = _split_log(n)
    a.update(s_level=np.zeros(n, np.int8), s_ai_out=np.zeros(n, np.int8),
             s_cpu_stall=np.zeros(n, np.int8), s_dropped=np.zeros(n, np.int8),
             s_warmup=np.zeros(n, np.int8))
    us = 1000
    issue = np.array([1000, 2000, 3000, 4000, 5000], np.int64) * us
    dur = np.array([50, 120, 80, 50, 300], np.int64) * us
    a.update(c_rung=np.array([16, 0, 32, 0, 0], np.int32), c_issue_ns=issue,
             c_launch_done_ns=issue + 15 * us, c_done_ns=issue + dur,
             c_wcet_us=np.array([60, 100, 70, 100, 100], np.float32),
             c_next_release_ns=issue + 400 * us, c_planned_cross=np.zeros(5, np.int8))
    meta = {"mode": "slotguard", "cond_id": "slotguard-b0", "period_us": 500.0,
            "deadline_us": 1500.0, "tight_deadline_us": 500.0, "rungs": [16, 32],
            "work_units": [1.0, 2.0], "warmup_slots": 0, "n_slots_total": n, "valid": True,
            "keepalive": {"enabled": True}, "clock_start": {"sm_mhz": 210.0},
            "clock_end": None}
    return Block("mem", a, meta, np.zeros(48, np.int64))


def test_summarize_block_counts_filler_chunks_apart():
    from slotguard.analysis import summarize_block
    row = summarize_block(_summary_block(), {})
    assert row["n_chunks"] == 2 and row["n_overrun"] == 1          # rung 32: 80 us > 70 us
    assert row["n_keepalive"] == 3 and row["n_ka_overrun"] == 2
    assert row["ai_work_per_s"] == pytest.approx(3.0 / (300 * PT / 1e9))
    assert row["_median_chunk_us"] == 65.0
    assert row["keepalive"] == 1 and row["clk_sm_start"] == 210.0 and row["clk_sm_end"] == ""
    assert row["g_p50"] == 190.0 and row["g_first"] == 150.0 and row["det_unc_p99"] == 3.0
    assert row["g_last"] != ""


def test_stall_flagged_chunk_overruns_are_counted_apart():
    from slotguard.analysis import summarize_block
    b = _summary_block()
    b.arrays["c_stall"] = np.array([0, 1, 1, 0, 0], np.int8)    # a filler and rung 32
    row = summarize_block(b, {})
    assert row["n_overrun"] == 0 and row["n_overrun_stall"] == 1
    assert row["n_ka_overrun"] == 1 and row["n_keepalive"] == 3 and row["n_chunks"] == 2
    b.arrays["c_stall"] = np.zeros(5, np.int8)
    row = summarize_block(b, {})
    assert row["n_overrun"] == 1 and row["n_overrun_stall"] == 0 and row["n_ka_overrun"] == 2


def test_block_file_without_the_new_slot_arrays_loads(tmp_path):
    from slotguard.analysis import load_block, summarize_block
    from slotguard.experiment import write_block
    b = _summary_block()
    arrays = {k: v for k, v in b.arrays.items()
              if k not in ("s_start_ns", "s_done_lo_ns", "c_stall")}
    arrays["loop_hist"] = b.loop_hist
    meta = {k: v for k, v in b.meta.items() if k not in ("keepalive", "clock_start", "clock_end")}
    write_block(str(tmp_path / "old.npz"), arrays, meta)
    blk = load_block(str(tmp_path / "old.npz"))
    assert (blk.arrays["s_start_ns"] == -1).all() and (blk.arrays["s_done_lo_ns"] == -1).all()
    row = summarize_block(blk, {})
    assert row["keepalive"] == 0 and row["g_p50"] == "" and row["det_unc_p99"] == ""
    assert row["n_keepalive"] == 3                    # the chunk arrays carry the filler rows
    assert blk.arrays["c_stall"].dtype == np.int8 and (blk.arrays["c_stall"] == 0).all()
    assert blk.arrays["c_stall"].shape == blk.arrays["c_rung"].shape
    assert row["n_overrun"] == 1 and row["n_overrun_stall"] == 0



def test_new_summary_columns_on_a_synthetic_block():
    from slotguard.analysis import summarize_block
    b = _summary_block()
    row = summarize_block(b, {})
    # rung 32 ran 80 us against W_hat 70 us and ended before the next release
    assert row["n_overrun"] == 1 and row["n_overrun_cross"] == 0
    assert row["overrun_excess_max_us"] == pytest.approx(10.0)
    assert row["chunk_p50_us"] == 65.0 and row["n_miss_tight_nostall"] == row["n_miss_tight"]
    b.arrays["c_next_release_ns"] = b.arrays["c_issue_ns"] + 60_000      # it now ran past it
    row = summarize_block(b, {})
    assert row["n_overrun"] == 1 and row["n_overrun_cross"] == 1
    # a stall-flagged tight miss is not in n_miss_tight_nostall
    b = _summary_block()
    assert summarize_block(b, {})["n_miss_tight_nostall"] == 1   # slot 250: R 520 us > D'
    b.arrays["s_cpu_stall"][250] = 1
    row = summarize_block(b, {})
    assert row["n_miss_tight"] == 1 and row["n_miss_tight_nostall"] == 0
    # no overrun, no AI chunk: empty cells
    b.arrays["c_rung"] = np.zeros(5, np.int32)
    row = summarize_block(b, {})
    assert row["overrun_excess_max_us"] == "" and row["chunk_p50_us"] == ""


def _invalid(mode, cond=None, reps=(0, 1, 2), reason="xproc child completed no chunk", **kw):
    """`session()` with the blocks of `mode` (cond_id `cond`) of the given reps made invalid."""
    s = session(**kw)
    for r in s.rows:
        if r["mode"] == mode and (cond is None or r["cond_id"] == cond) and r["rep"] in reps \
                and not r["soak"]:
            r["valid"] = 0
            r["_invalid_reason"] = reason
    return s


def _strip(c):
    return {k: v for k, v in c.items() if k not in ("sessions",)}


def test_invalid_cross_process_blocks_are_excluded_not_voiding():
    s = _invalid("naive_xproc", xproc_miss=30000)
    c = evaluate_claims([s])
    st = c["sessions"][0]
    assert st["status"] == "OK" and len(st["excluded"]) == 3
    assert st["excluded"][0] == {"cond_id": "naive_xproc", "rep": 0,
                                 "reason": "xproc child completed no chunk"}
    A = c["claims"]["A"]
    assert A["result"] == "PASS" and A["where"] == ["in-process"]
    assert [x["where"] for x in A["not_evaluated"]] == ["cross-process"]
    assert "no chunk" in A["not_evaluated"][0]["reason"]
    ref = evaluate_claims([session()])
    assert c["claims"]["B"] == ref["claims"]["B"] and c["claims"]["C"] == ref["claims"]["C"]
    assert c["d_eval_us"] == ref["d_eval_us"]
    from slotguard.analysis import result_lines
    lines = result_lines(c)
    assert lines[1].startswith("  matmul: excluded invalid baseline blocks: naive_xproc rep0 (")
    assert "not evaluated: cross-process" in next(ln for ln in lines if ln.startswith("claim A"))
    assert not any("excluded" in ln for ln in result_lines(ref))


@pytest.mark.parametrize("mode,cond", [("slotguard", "slotguard-b0"), ("alone", None),
                                       ("ai_alone", None), ("static_tdm", None)])
def test_invalid_floor_or_system_blocks_still_void_the_session(mode, cond):
    c = evaluate_claims([_invalid(mode, cond, reps=(1,), reason="tenant verify() failed")])
    st = c["sessions"][0]
    assert st["status"] == "INCONCLUSIVE" and st["excluded"] == []
    assert any(r.startswith("invalid blocks: ") for r in st["reasons"])
    assert c["claims"]["A"]["result"] == c["claims"]["C"]["result"] == "INCONCLUSIVE"


def test_claim_a_by_evaluated_location():
    # no valid in-process block, the cross-process one holds
    c = evaluate_claims([_invalid("naive", xproc_miss=30000)])
    A = c["claims"]["A"]
    assert c["sessions"][0]["status"] == "OK"
    assert A["result"] == "PASS" and A["where"] == ["cross-process"]
    assert [x["where"] for x in A["not_evaluated"]] == ["in-process"]
    assert c["claims"]["B"]["result"] != "NOT_APPLICABLE"
    # neither location has a valid block: not evaluated, not FAIL
    s = _invalid("naive", xproc_miss=30000)
    for r in s.rows:
        if r["mode"] == "naive_xproc":
            r["valid"] = 0
    A = evaluate_claims([s])["claims"]["A"]
    assert A["result"] == "INCONCLUSIVE"
    assert [x["where"] for x in A["not_evaluated"]] == ["in-process", "cross-process"]
    # a location that was never planned is not listed
    assert evaluate_claims([session()])["claims"]["A"]["not_evaluated"] == []


def test_claim_b_without_a_valid_prio_block_is_inconclusive():
    c = evaluate_claims([_invalid("prio", reason="peak memory 2000 MB above the cap")])
    assert c["sessions"][0]["status"] == "OK"
    assert c["claims"]["B"]["result"] == "INCONCLUSIVE"
    assert c["claims"]["B"]["per_tenant"]["matmul"]["verdict"] == "undetermined"
    assert c["claims"]["A"]["result"] == "PASS"


def test_claim_a_on_the_valid_repetition_only():
    # the invalid repetitions carry no misses; the valid one breaks the deadline
    s = _invalid("naive", reps=(1,), naive_miss=30000)
    for r in s.rows:
        if r["mode"] == "naive" and r["rep"] == 1:
            r["_ev"] = {k: {"n": 0, "ep": 0, "n_ns": 0, "ep_ns": 0} for k in ("D", "Dt", "flag")}
    c = evaluate_claims([s])
    ai = c["claims"]["A"]["numbers"]["A-i"]["naive@D"]
    assert ai["reps"] == 2 and ai["holds"] is True and c["claims"]["A"]["result"] == "PASS"
    assert c["sessions"][0]["excluded"] == [{"cond_id": "naive", "rep": 1,
                                             "reason": "xproc child completed no chunk"}]


def test_c_iv_degenerate_when_static_admitted_nothing():
    c = evaluate_claims([session(static_norm=0.0)])
    ct = c["claims"]["C"]["per_tenant"]["matmul"]
    assert ct["C-iv"] == "degenerate"
    num = ct["C-iv_numbers"]
    assert num["U"]["degenerate"] is True and num["U"]["ratio"] is None
    assert num["static"] == {"gap_us": 240.0, "w_hat_min_us": 60.0, "share_limit": 0.48}
    assert c["claims"]["C"]["result"] == "PASS"
    assert c["claims"]["C"]["wording"].endswith(
        "; the static worst-case reservation admits no AI work here (gap < smallest W_hat), so "
        "the comparison with it is degenerate and is not evidence for the dynamic rule")
    # static admitted work and dynamic is above: PASS with a ratio, no appended wording
    c = evaluate_claims([session(static_norm=0.3, sg_norm=0.45)])
    ct = c["claims"]["C"]["per_tenant"]["matmul"]
    assert ct["C-iv"] == "PASS" and ct["C-iv_numbers"]["U"]["ratio"] == pytest.approx(1.5)
    assert ct["C-iv_numbers"]["U"]["degenerate"] is False
    assert "degenerate" not in c["claims"]["C"]["wording"]
    # a negative gap: the share is 0
    s = session(static_norm=0.0)
    s.calib["gap_us"] = -590.0
    num = evaluate_claims([s])["claims"]["C"]["per_tenant"]["matmul"]["C-iv_numbers"]
    assert num["static"]["share_limit"] == 0.0


# ------------------------------------------------------------------ chunk audit detail (reported)

def _audit_block(beta_us=500):
    """`_summary_block` with its chunks replaced: rung 16: a chunk within W_hat, an overrun that
    ends before the next release, an unfinished chunk; rung 32: an overrun past the next release,
    a stall-flagged chunk longer than W_hat, two chunks planned to cross (one ending after
    r_next + beta, one before); two filler chunks longer than their limit."""
    b = _summary_block()
    us = 1000
    issue = np.arange(1, 10, dtype=np.int64) * 1000 * us
    #                  r16  r16  r32  r32  r32  r32  r16  fill fill
    rung = np.array([16, 16, 32, 32, 32, 32, 16, 0, 0], np.int32)
    dur = np.array([50, 80, 120, 300, 900, 600, 0, 300, 300], np.int64) * us
    done = issue + dur
    done[6] = -1                                                   # unfinished
    nxt = issue + 400 * us
    nxt[2] = issue[2] + 100 * us                                   # overrun past the release
    nxt[4:6] = issue[4:6] + 200 * us                               # planned to cross
    b.arrays.update(c_rung=rung, c_issue_ns=issue,
                    c_launch_done_ns=issue + np.arange(1, 10, dtype=np.int64) * 10 * us,
                    c_done_ns=done,
                    c_wcet_us=np.array([60, 60, 100, 100, 999, 999, 60, 100, 100], np.float32),
                    c_next_release_ns=nxt,
                    c_planned_cross=np.array([0, 0, 0, 0, 1, 1, 0, 0, 0], np.int8),
                    c_stall=np.array([0, 0, 0, 1, 0, 0, 0, 0, 0], np.int8))
    b.meta["beta_us"] = beta_us
    return b


def test_chunk_audit_per_rung_on_a_synthetic_block():
    from slotguard.analysis import AUDIT_KEYS, chunk_audit, summarize_block
    b = _audit_block()
    aud = chunk_audit([b])
    assert [x["rung"] for x in aud] == [16, 32]
    assert all(tuple(x) == AUDIT_KEYS for x in aud)
    r16, r32 = aud
    assert r16 == {"rung": 16, "w_hat_us": 60.0, "n": 3, "n_planned_cross": 0, "n_stall": 0,
                   "dur_p50_us": 50.0, "dur_p99_us": 80.0, "dur_p999_us": 80.0,
                   "dur_max_us": 80.0, "launch_p50_us": 15.0, "n_overrun": 1,
                   "n_overrun_cross": 0, "over_excess_p50_us": 20.0, "over_excess_max_us": 20.0,
                   "over_launch_p50_us": 20.0, "n_past_budget": 0}
    # W_hat ignores the planned-cross chunks (999); the stall-flagged chunk (300 us > 100 us) is
    # no overrun and no duration sample
    assert r32 == {"rung": 32, "w_hat_us": 100.0, "n": 4, "n_planned_cross": 2, "n_stall": 1,
                   "dur_p50_us": 120.0, "dur_p99_us": 120.0, "dur_p999_us": 120.0,
                   "dur_max_us": 120.0, "launch_p50_us": 30.0, "n_overrun": 1,
                   "n_overrun_cross": 1, "over_excess_p50_us": 20.0, "over_excess_max_us": 20.0,
                   "over_launch_p50_us": 30.0, "n_past_budget": 1}
    row = summarize_block(b, {})
    assert sum(x["n_overrun"] for x in aud) == row["n_overrun"] == 2
    assert sum(x["n_overrun_cross"] for x in aud) == row["n_overrun_cross"] == 1
    assert sum(x["n"] for x in aud) == row["n_chunks"]
    for beta in (0, None):
        b0 = _audit_block(beta)
        assert [x["n_past_budget"] for x in chunk_audit([b0])] == [0, 0]
    del b0.meta["beta_us"]
    assert [x["n_past_budget"] for x in chunk_audit([b0])] == [0, 0]
    assert chunk_audit([]) == []


def test_chunk_audit_pooled_over_blocks_sums_the_counts():
    from slotguard.analysis import chunk_audit
    b1, b2 = _audit_block(), _audit_block(1000)        # beta 1000: no chunk past the budget
    b2.arrays["c_stall"] = np.zeros(9, np.int8)          # rung 32's 300 us chunk now overruns
    one, two, both = chunk_audit([b1]), chunk_audit([b2]), chunk_audit([b1, b2])
    counts = ("n", "n_planned_cross", "n_stall", "n_overrun", "n_overrun_cross", "n_past_budget")
    for x, y, z in zip(one, two, both):
        assert x["rung"] == y["rung"] == z["rung"]
        for k in counts:
            assert z[k] == x[k] + y[k], k
    assert both[1]["n_overrun"] == 3 and both[1]["n_past_budget"] == 1


def _profile_block(chunks=True):
    """30 s measured (T = 10 ms, 3000 slots) after a 1 s warm-up (100 slots)."""
    from slotguard.analysis import Block
    T = 10_000_000
    n = 3100
    k = np.arange(n, dtype=np.int64)
    rel = k * T
    done = rel + 200_000
    done[50] = rel[50] + 5_000_000          # warm-up: excluded
    done[150] = rel[150] + 5_000_000        # bin 0: miss at D and D'
    done[1600] = rel[1600] + 2_000_000      # bin 1: miss at D' only, stall-flagged
    done[2900] = -1                         # bin 2: dropped
    drop = np.zeros(n, np.int8)
    drop[2900] = 1
    stall = np.zeros(n, np.int8)
    stall[1600] = 1
    warm = (k < 100).astype(np.int8)
    a = {"s_level": np.zeros(n, np.int8), "s_release_ns": rel, "s_submit_start_ns": rel + 5_000,
         "s_submit_done_ns": rel + 10_000, "s_done_ns": done,
         "s_gpu_span_us": np.full(n, 150.0, np.float32), "s_ai_out": np.zeros(n, np.int8),
         "s_cpu_stall": stall, "s_dropped": drop, "s_warmup": warm,
         "s_start_ns": rel + 20_000, "s_done_lo_ns": done - 3_000}
    s = 1_000_000_000
    if chunks:
        #          warm-up  bin 0   bin 0   bin 0  bin 1   bin 1    bin 1   bin 2   bin 2
        issue = np.array([s // 2, 2 * s, 3 * s, 5 * s, 12 * s, 13 * s, 15 * s, 25 * s,
                          30 * s + 9 * s // 10], np.int64)
        rung = np.array([64, 64, 0, 128, 64, 0, 64, 64, 64], np.int32)
        dur = np.array([200, 100, 100, 100, 200, 100, 100, 200, 100], np.int64) * 1000
        nxt = issue + 500_000
        nxt[4] = issue[4] + 120_000         # the overrun at 12 s runs past the release
    else:
        issue = rung = dur = nxt = np.zeros(0, np.int64)
        rung = rung.astype(np.int32)
    nc = issue.size
    a.update(c_rung=rung, c_issue_ns=issue, c_launch_done_ns=issue + 10_000,
             c_done_ns=issue + dur, c_wcet_us=np.full(nc, 150.0, np.float32),
             c_next_release_ns=nxt, c_planned_cross=np.zeros(nc, np.int8),
             c_stall=np.zeros(nc, np.int8))
    meta = {"mode": "slotguard", "cond_id": "slotguard-b0-soak", "soak": True,
            "period_us": 10_000.0, "deadline_us": 3_000.0, "tight_deadline_us": 1_000.0,
            "warmup_slots": 100, "n_slots_total": n, "valid": True, "beta_us": 0}
    return Block("mem", a, meta, np.zeros(48, np.int64))


def test_time_profile_bins_add_up_to_the_block():
    from slotguard.analysis import PROFILE_KEYS, summarize_block, time_profile
    b = _profile_block()
    prof = time_profile(b, 10.0)
    assert len(prof) == 3 and all(tuple(x) == PROFILE_KEYS for x in prof)
    assert [x["t_s"] for x in prof] == [0.0, 10.0, 20.0]
    assert [x["slots"] for x in prof] == [1000, 1000, 1000]       # warm-up slots excluded
    assert [x["miss"] for x in prof] == [1, 0, 1]                 # the dropped slot is a miss
    assert [x["miss_tight"] for x in prof] == [1, 1, 1]
    assert [x["stall_slots"] for x in prof] == [0, 1, 0]
    assert [x["chunks"] for x in prof] == [3, 2, 2]               # warm-up chunk in bin 0
    assert [x["overruns"] for x in prof] == [1, 1, 1]
    assert [x["overruns_cross"] for x in prof] == [0, 1, 0]
    assert [x["fillers"] for x in prof] == [1, 1, 0]
    assert [x["chunk_rung"] for x in prof] == [64, 64, 64]
    assert [x["chunk_p50_us"] for x in prof] == [150.0, 150.0, 150.0]
    assert prof[0]["r_p50_us"] == 200.0 and prof[0]["g_p50_us"] == 150.0
    row = summarize_block(b, {})
    for col, key in (("miss", "n_miss"), ("miss_tight", "n_miss_tight"),
                     ("overruns", "n_overrun"), ("overruns_cross", "n_overrun_cross")):
        assert sum(x[col] for x in prof) == row[key], col
    assert row["n_miss"] == 2 and row["n_overrun"] == 3
    # a shorter last bin takes the remainder of the window
    assert [x["slots"] for x in time_profile(b, 12.0)] == [1200, 1200, 600]
    # a block without AI chunks
    prof = time_profile(_profile_block(chunks=False), 10.0)
    assert all(x["chunks"] == 0 and x["chunk_p50_us"] is None for x in prof)
    assert all(x["chunk_rung"] is None and x["overruns"] == 0 for x in prof)
    assert sum(x["miss"] for x in prof) == 2
