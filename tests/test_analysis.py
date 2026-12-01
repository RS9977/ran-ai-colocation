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
    "stalls", "valid",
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
