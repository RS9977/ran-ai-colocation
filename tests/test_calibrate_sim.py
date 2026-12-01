import numpy as np
import pytest

from slotguard.backend_sim import PRESET_SCALE
from slotguard.calibrate import (alone_stats, assess, calibrate, scan_presets, select_preset,
                                 timing_ladder)
from slotguard.dispatcher import run_block
from slotguard.errors import CalibrationInfeasible
from slotguard.experiment import make_session, sim_config
from slotguard.policy import NoAI

CALIB_KEYS = ["schema", "created", "tenant", "short", "simulated", "timing", "ran", "c1_us",
              "c_rehearsal_us", "c_hat_us", "j_hat_us", "eps_c", "eps_j", "n_stall_excluded",
              "rungs", "w1_us", "l1_us", "w_hat_us", "l_hat_us", "rehearsed", "eps_w",
              "beta_max_us", "gap_us", "static_rung", "feasibility", "rho", "k_out", "guard_us",
              "cpu_guard_us", "checks", "note", "quantile", "eps_target", "eps_c_margin",
              "r_p50_us", "typical_gap_us", "load_ok", "preset_load"]


@pytest.fixture(scope="module")
def sim_calib():
    from slotguard.config import load_config
    cfg = sim_config(load_config(None))
    s = make_session(cfg, "matmul", "sim")
    return s, calibrate(s, short=False)


def test_calib_keys(sim_calib):
    _, c = sim_calib
    assert set(CALIB_KEYS) <= set(c)
    assert set(c["timing"]) == {"period_us", "deadline_us", "tight_deadline_us", "relaxed"}
    assert set(c["ran"]) == {"preset", "n_kernels", "substitutions", "presets"}
    for p in c["ran"]["presets"].values():
        assert {"c1_us", "j1_us", "p50_us", "p99_us", "p999_us", "p9999_us", "max_us",
                "r_p50_us", "eps_c", "n_queued", "a4_ok", "deadline_ok", "load_ok", "guarantee",
                "qualifies"} == set(p)
    assert set(c["checks"]) == {"a4_c_hat_le_period", "bound_le_deadline", "eps_c_ok"}
    assert all(c["checks"].values())
    assert c["quantile"] == 99.9 and c["eps_target"] == pytest.approx(1e-3)
    assert c["note"] == "measurement-based bounds, not proven worst cases"
    assert c["simulated"] is True and c["tenant"] == "matmul"
    assert len(c["w_hat_us"]) == len(c["rungs"]) == len(c["rehearsed"]) == 8
    assert "typical free time per period" in c["feasibility"]


def test_preset_selected_and_bound_covers_alone(sim_calib):
    s, c = sim_calib
    assert c["ran"]["preset"] == "M"            # L: the typical slot takes more than 0.5 T
    assert c["ran"]["presets"]["L"]["guarantee"] and not c["ran"]["presets"]["L"]["load_ok"]
    assert c["timing"]["relaxed"] is False and c["load_ok"] is True
    assert c["checks"]["a4_c_hat_le_period"]
    log = run_block(s.backend_for(False), s.clock, NoAI(), n_slots=2000, period_ns=500_000)
    X = (log.s_done_ns - log.s_submit_done_ns) / 1000.0
    assert X[log.s_level == 0].max() <= c["c_hat_us"]
    assert c["w_hat_us"][0] >= c["w1_us"][0]
    assert c["rehearsed"][0] and not c["rehearsed"][-1]


def _scaled(lo, hi, floor=0.0):
    def fn(spec, preset):
        sc = max(PRESET_SCALE[preset], floor)
        spec.ran_service_us[0] = (lo * sc, hi * sc)
        return spec
    return fn


def test_smaller_preset_avoids_relaxation(cfg):
    # XXS and XS fit half a period; S does not (typical load), M and L are never measured
    s = make_session(sim_config(cfg), "matmul", "sim", sim_spec_fn=_scaled(380, 400))
    calib = calibrate(s, short=True)
    assert calib["timing"]["relaxed"] is False and calib["timing"]["period_us"] == 500
    assert calib["ran"]["preset"] == "XS" and list(calib["ran"]["presets"]) == ["XXS", "XS", "S"]


def test_load_rule_is_a_preference_not_a_condition_of_the_guarantee(cfg, capsys):
    # the smallest preset needs 266 to 280 us of a 500 us period: more than half of it, but
    # (1 + rho) * C_1 <= T and the bound is far below D. The timing is NOT relaxed.
    s = make_session(sim_config(cfg), "matmul", "sim", sim_spec_fn=_scaled(380, 400, 0.7))
    calib = calibrate(s, short=True)
    assert calib["timing"]["relaxed"] is False and calib["timing"]["period_us"] == 500
    assert calib["ran"]["preset"] == "XXS" and list(calib["ran"]["presets"]) == ["XXS"]
    assert calib["load_ok"] is False and all(calib["checks"].values())
    assert calib["c_hat_us"] + calib["j_hat_us"] <= 1500
    assert "not the typical-load rule" in capsys.readouterr().out


def test_relaxation_triggers(cfg):
    # even the smallest preset breaks A4 at T = 500 us ((1 + rho) * 434 us > 500 us)
    c = sim_config(cfg)
    s = make_session(c, "matmul", "sim", sim_spec_fn=_scaled(600, 620, 0.7))
    calib = calibrate(s, short=False)
    assert calib["timing"]["relaxed"] is True
    assert calib["timing"]["period_us"] == 1000 and calib["timing"]["deadline_us"] == 3000
    assert calib["ran"]["preset"] == "S"
    # the scan runs smallest first and stops at the first preset that does not qualify
    ps = calib["ran"]["presets"]
    assert list(ps) == ["XXS", "XS", "S", "M"] and not ps["M"]["qualifies"]
    assert ps["M"]["guarantee"] and not ps["M"]["load_ok"]


def test_last_resort_timing(cfg, capsys):
    def slow(spec, preset):
        spec.ran_service_us[0] = (1100, 1150)
        return spec
    s = make_session(sim_config(cfg), "matmul", "sim", sim_spec_fn=slow)
    calib = calibrate(s, short=True)
    t = calib["timing"]
    assert (t["period_us"], t["deadline_us"], t["tight_deadline_us"]) == (2000, 6000, 2000)
    assert t["relaxed"] is True
    out = capsys.readouterr().out
    assert "relaxing timing to T = 1000 us" in out and "relaxing timing to T = 2000 us" in out


def test_infeasible_raises(cfg):
    def hopeless(spec, preset):
        spec.ran_service_us[0] = (2500, 2600)
        return spec
    s = make_session(sim_config(cfg), "matmul", "sim", sim_spec_fn=hopeless)
    with pytest.raises(CalibrationInfeasible) as e:
        calibrate(s, short=False)
    msg = str(e.value)
    assert "preset XXS" in msg and "preset XS" not in msg       # scan stopped at the smallest
    assert "T = 500 us" in msg and "T = 2000 us" in msg and "checklist" in msg
    assert "p99.9 of the service time" in msg and "calib.quantile" in msg
    # the dropped slots of each RAN-alone block are diagnosed under its preset line
    assert "\n      drops: T=500 us: " in msg and "\n      drops: T=2000 us: " in msg
    assert "cause overload" in msg


def test_timing_ladder():
    t = {"period_us": 500.0, "deadline_us": 1500.0, "tight_deadline_us": 500.0, "relaxed": False}
    assert [x["period_us"] for x in timing_ladder(t)] == [500, 1000, 2000]
    assert [x["relaxed"] for x in timing_ladder(t)] == [False, True, True]
    assert [x["period_us"] for x in timing_ladder(dict(t, period_us=1000.0))] == [1000, 2000]
    assert [x["period_us"] for x in timing_ladder(dict(t, period_us=4000.0))] == [4000]


def test_assess_and_select_preset_pure():
    def m(c1, j1, r50):
        return {"c1_us": c1, "j1_us": j1, "r_p50_us": r50}
    ms = {"S": m(150, 20, 120), "M": m(300, 40, 230), "L": m(390, 40, 300)}
    assert select_preset(ms, 500, 1500) == "M"
    assert ms["S"]["qualifies"] and ms["M"]["qualifies"]
    assert ms["L"]["guarantee"] and not ms["L"]["load_ok"] and not ms["L"]["qualifies"]
    # the report-2 shape: a tail far above the median. A4 fails at 500 us, holds at 1000 us.
    tail = m(520, 170, 217)
    assert assess(dict(tail), 500, 1500)["a4_ok"] is False
    assert select_preset({"XXS": dict(tail)}, 500, 1500) is None
    assert select_preset({"XXS": dict(tail)}, 1000, 3000) == "XXS"
    # guarantee met, typical load not: chosen as the fallback, flagged
    tight = {"XXS": m(390, 40, 300)}
    assert select_preset(tight, 500, 1500) == "XXS" and tight["XXS"]["load_ok"] is False
    # bound above the deadline, or a dropped slot: no guarantee
    assert assess(m(390, 900, 100), 500, 1500)["deadline_ok"] is False
    assert assess(dict(m(100, 20, 100), n_dropped=3), 500, 1500)["guarantee"] is False
    assert assess(m(float("inf"), 20, 100), 500, 1500)["guarantee"] is False
    assert assess({"c1_us": 100, "j1_us": 20}, 500, 1500)["qualifies"] is True   # no p50: C + J


def test_scan_presets_smallest_first_and_early_stop():
    cost = {"XXS": 100, "XS": 200, "S": 300, "M": 500, "L": 900}
    seen = []

    def measure(p):
        seen.append(p)
        return {"c1_us": cost[p], "j1_us": 20, "r_p50_us": cost[p] + 20}
    choice, m = scan_presets(list(cost), measure, 1000, 3000, 0.5)
    assert choice == "S" and seen == ["XXS", "XS", "S", "M"]       # L never measured
    assert m["M"]["qualifies"] is False and m["M"]["guarantee"] is True
    seen.clear()
    choice, m = scan_presets(list(cost), measure, 500, 1500, 0.5)
    assert choice == "XS" and seen == ["XXS", "XS", "S"]
    seen.clear()
    assert scan_presets(list(cost), measure, 120, 360, 0.5)[0] is None and seen == ["XXS"]
    seen.clear()
    assert scan_presets(list(cost), measure, 500, 1500, 0.8)[0] == "S"   # calib.preset_load
    assert scan_presets(["M"], measure, 2000, 6000, 0.5)[0] == "M"       # a fixed ran.preset


def test_preset_load_is_used_and_recorded(cfg):
    c = sim_config(cfg)
    c.calib.preset_load = 0.8
    calib = calibrate(make_session(c, "matmul", "sim"), short=True)
    assert calib["preset_load"] == 0.8 and calib["ran"]["preset"] == "L"


# ------------------------------------------------- platform disturbances (second laptop run)

def _tail(spec, preset):
    spec.ran_tail = (6e-4, 1000.0, 1500.0)      # 0.06 % of the slots take 1 to 1.5 ms longer
    return spec


def test_one_disturbance_is_one_service_sample_not_a_run_of_queued_ones(cfg):
    c = sim_config(cfg)
    s = make_session(c, "matmul", "sim", sim_spec_fn=_tail)
    s.use_preset("M")
    log = run_block(s.backend_for(False), s.clock, NoAI(), n_slots=40000, period_ns=500_000)
    X = (log.s_done_ns - log.s_submit_done_ns) / 1000.0
    m = alone_stats(log, 2.0, 99.9, 0.25)
    # every disturbed slot delays the three or four behind it, so the launch-to-completion span
    # has more than 0.1 % of long samples and its p99.9 is a queueing delay ...
    assert np.percentile(X, 99.9) > 400 and m["n_queued"] > 40
    # ... while the service time has only the disturbed slots themselves above the bound
    assert m["c1_us"] <= 160.5 and 2e-4 < m["eps_c"] <= 1e-3
    assert m["max_us"] > 1000 and m["p50_us"] < 160 and 0 < m["eps_c_margin"] <= m["eps_c"]
    # the rule that failed on the laptop (maximum of the spans after the k_out exclusion)
    from slotguard.calibrate import robust_max
    assert robust_max(X, 2.0)[0] > 500


def test_calibration_with_disturbances_stays_feasible_and_bound_is_audited(cfg):
    c = sim_config(cfg)
    s = make_session(c, "matmul", "sim", sim_spec_fn=_tail)
    calib = calibrate(s, short=False)
    assert calib["timing"]["relaxed"] is False and calib["ran"]["preset"] == "M"
    assert all(calib["checks"].values()) and 0 < calib["eps_c"] <= 1e-3
    assert calib["c_hat_us"] <= 1.25 * 165 and calib["beta_max_us"] > 1000
    # RAN alone: the bound C_hat + J_hat is exceeded at the disturbance rate, and (D = 3 T
    # absorbs a 1.5 ms disturbance or not) the misses are the platform floor
    log = run_block(s.backend_for(False), s.clock, NoAI(), n_slots=40000, period_ns=500_000)
    R = (log.s_done_ns - log.s_release_ns) / 1000.0
    viol = (R > calib["c_hat_us"] + calib["j_hat_us"]).mean()
    assert 2e-4 < viol < 5e-3


def test_maximum_rule_still_available(cfg):
    c = sim_config(cfg)
    c.calib.quantile = 100.0
    calib = calibrate(make_session(c, "matmul", "sim"), short=True)
    assert calib["quantile"] == 100.0 and calib["eps_target"] == 1e-3
    assert calib["eps_c"] == 0.0 and all(calib["checks"].values())


# ------------------------------------- GPU clock that follows the load (third laptop run)

DVFS = (20000, 0.45, 50.0)          # 20 ms window, 45 % busy target, at most 50 x slower


def _dvfs(spec, preset):
    spec.dvfs = DVFS
    return spec


def _relaxed(cfg, ka: bool):
    c = sim_config(cfg)
    c.timing.period_us, c.timing.deadline_us, c.timing.tight_deadline_us = 1000, 3000, 1000
    c.ran.preset = "M"
    c.platform.keepalive.enabled = ka
    return c


def test_clock_model_gives_a_constant_busy_fraction_and_the_split_shows_it(cfg):
    from slotguard.calibrate import measure_alone
    s = make_session(sim_config(cfg), "matmul", "sim", sim_spec_fn=_dvfs)
    s.use_preset("M")
    for T in (500, 1000, 2000):
        s.set_timing({"period_us": T, "deadline_us": 3 * T, "tight_deadline_us": T,
                      "relaxed": False})
        m = measure_alone(s, 2000)
        sp = m["split"]
        assert 0.40 * T <= m["p50_us"] <= 0.52 * T                # nominal is 130 to 160 us
        assert 0.40 * T <= sp["g_p50"] <= 0.52 * T                # the GPU span moves with it
        assert abs(sp["eg_p50"]) <= 8 and sp["u_p99"] <= 8        # the host side does not
        assert m["clock_before"] is None and m["clock_after"] is None


def test_keepalive_restores_the_service_time_under_the_clock_model(cfg, monkeypatch, capsys,
                                                                   tmp_path):
    from slotguard import calibrate as cm
    from slotguard.backend_sim import filler_service_us
    from slotguard.experiment import Condition, run_block_condition
    orig = cm.measure_filler
    # virtual time starts cold: force the filler's warm prefix (the argument exists for this)
    monkeypatch.setattr(cm, "measure_filler", lambda s, reps, **kw: orig(s, reps, warm_s=0.3))
    off = calibrate(make_session(_relaxed(cfg, False), "matmul", "sim", sim_spec_fn=_dvfs),
                    short=False)
    capsys.readouterr()
    s = make_session(_relaxed(cfg, True), "matmul", "sim", sim_spec_fn=_dvfs)
    on = calibrate(s, short=False)
    out = capsys.readouterr().out
    nominal, filler = 145.0, filler_service_us(512)                # M: 130 to 160 us; 80 us
    assert off["ran"]["presets"]["M"]["p50_us"] > 400               # 0.45 T
    assert 130 <= on["ran"]["presets"]["M"]["p50_us"] <= 160 + filler   # nominal + one filler
    ka = on["keepalive"]
    assert set(ka) == {"enabled", "mode", "size", "min_interval_us", "w1_us", "l1_us",
                       "w_p50_us", "w_hat_us", "l_hat_us", "per_slot", "eps_w"}
    assert ka["enabled"] is True and ka["mode"] == "free" and ka["size"] == 512
    assert ka["per_slot"] > 1 and 0.95 * filler <= ka["w_p50_us"] <= ka["w1_us"]
    assert ka["w_hat_us"] >= 1.25 * ka["w1_us"] and ka["l_hat_us"] >= 1.25 * ka["l1_us"]
    assert "| keep-alive ON (free-running filler)" in out
    assert "keep-alive: free-running filler matmul n = 512 (W p50 = " in out
    assert "the blocking of a slot by a running filler is inside C_1" in out
    assert "chunk samples excluded after a host stall: 0" in out
    assert on["n_chunk_stall_excluded"] == 0
    assert all(on["checks"].values())
    # the GPU span is back within 25 % of nominal with the filler running
    m = cm.measure_alone(s, 2000, ka={"w_us": ka["w1_us"], "l_us": ka["l1_us"],
                                      "w_p50_us": ka["w_p50_us"]})
    assert m["split"]["g_p50"] <= 1.25 * nominal and m["ka_per_slot"] > 1
    # a 30 s block of virtual time (fillers back to back) does not fill the chunk log
    meta = run_block_condition(s, on, Condition("alone", "alone"), 0, str(tmp_path), seconds=30,
                               order=0)
    assert meta["valid"] and not meta["chunk_log_full"], meta["invalid_reason"]


def test_keepalive_off_issues_no_filler(sim_calib, capsys):
    s, c = sim_calib
    assert c["keepalive"] == {"enabled": False} and s.keepalive is None
    assert s.backend_for(False).spec.ka_service_us is None      # launch_ai(n_rungs) would raise
    from slotguard.calibrate import print_calibration
    print_calibration(c)
    out = capsys.readouterr().out
    assert "keep-alive" not in out and "W p50 us" in out
    assert len(c["w_p50_us"]) == len(c["rungs"])


def test_measure_rung_warm_prefix_and_minimum_duration(cfg, monkeypatch, capsys):
    from slotguard import calibrate as cm
    logs = []
    real = cm.run_block

    def spy(*a, **kw):
        log = real(*a, **kw)
        logs.append(log)
        return log
    monkeypatch.setattr(cm, "run_block", spy)
    s = make_session(sim_config(cfg), "matmul", "sim")
    m = cm.measure_rung(s, 0, 50, min_s=0.05, warm_s=0.01)
    est = float(np.max(logs[0].c_done_ns - logs[0].c_issue_ns)) / 1000.0   # the pilot
    assert m["n_warm"] == int(np.ceil(0.01e6 / est)) > 0
    assert m["n"] >= 0.05e6 / est and m["n"] > 50                # min_s beats reps
    assert logs[1].c_issue_ns.size == m["n_warm"] + m["n"]        # one block, warm part dropped
    assert m["w_p50_us"] is not None and m["w_p50_us"] <= m["w1_us"]
    m0 = cm.measure_rung(s, 0, 50)                                  # simulated default: 0, 0
    assert m0["n_warm"] == 0 and m0["n"] == 50

    def slow_small(spec, preset):
        spec.ai_service_us[0] = (900.0, 950.0)                     # 16 rows slower than 64
        return spec
    monkeypatch.setattr(cm, "run_block", real)
    c = sim_config(cfg)
    c.ran.preset = "M"
    calibrate(make_session(c, "matmul", "sim", sim_spec_fn=slow_small), short=False)
    out = capsys.readouterr().out
    assert "note: W_1 is not monotone in the rung size (16 > 32)" in out


def test_chunk_log_full_during_calibration_is_blocking(cfg, monkeypatch):
    from slotguard import calibrate as cm
    from slotguard.errors import BlockingCheckFailed
    monkeypatch.setattr(cm, "chunk_capacity_for", lambda *a: 5)     # the rehearsal's log
    c = sim_config(cfg)
    c.ran.preset = "M"
    with pytest.raises(BlockingCheckFailed, match="chunk log full during calibration"):
        calibrate(make_session(c, "matmul", "sim"), short=False)
