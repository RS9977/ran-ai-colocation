import numpy as np
import pytest

from slotguard.backend_sim import PRESET_SCALE
from slotguard.calibrate import calibrate, scan_presets, select_preset
from slotguard.dispatcher import run_block
from slotguard.errors import CalibrationInfeasible
from slotguard.experiment import make_session, sim_config
from slotguard.policy import NoAI

CALIB_KEYS = ["schema", "created", "tenant", "short", "simulated", "timing", "ran", "c1_us",
              "c_rehearsal_us", "c_hat_us", "j_hat_us", "eps_c", "eps_j", "n_stall_excluded",
              "rungs", "w1_us", "l1_us", "w_hat_us", "l_hat_us", "rehearsed", "eps_w",
              "beta_max_us", "gap_us", "static_rung", "feasibility", "rho", "k_out", "guard_us",
              "cpu_guard_us", "checks", "note"]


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
        assert set(p) == {"c1_us", "j1_us", "p50_us", "p999_us", "max_us", "eps_c", "qualifies"}
    assert set(c["checks"]) == {"a4_c_hat_le_period", "eps_c_ok"}
    assert c["note"] == "measurement-based bounds, not proven worst cases"
    assert c["simulated"] is True and c["tenant"] == "matmul"
    assert len(c["w_hat_us"]) == len(c["rungs"]) == len(c["rehearsed"]) == 8


def test_preset_selected_and_bound_covers_alone(sim_calib):
    s, c = sim_calib
    assert c["ran"]["preset"] == "M"            # L does not fit 0.5 T with the stand-in costs
    assert c["timing"]["relaxed"] is False
    assert c["checks"]["a4_c_hat_le_period"]
    log = run_block(s.backend_for(False), s.clock, NoAI(), n_slots=2000, period_ns=500_000)
    X = (log.s_done_ns - log.s_submit_done_ns) / 1000.0
    assert X[log.s_level == 0].max() <= c["c_hat_us"]
    assert c["w_hat_us"][0] >= c["w1_us"][0]
    assert c["rehearsed"][0] and not c["rehearsed"][-1]


def test_smaller_preset_avoids_relaxation(cfg):
    def slow(spec, preset):                  # S, M, L too slow for T = 500 us; XXS and XS fit
        sc = PRESET_SCALE[preset]
        spec.ran_service_us[0] = (380 * sc, 400 * sc)
        return spec
    s = make_session(sim_config(cfg), "matmul", "sim", sim_spec_fn=slow)
    calib = calibrate(s, short=True)
    assert calib["timing"]["relaxed"] is False and calib["timing"]["period_us"] == 500
    assert calib["ran"]["preset"] == "XS" and list(calib["ran"]["presets"]) == ["XXS", "XS", "S"]


def test_relaxation_triggers(cfg):
    def slow(spec, preset):                  # even the smallest preset is too slow for 500 us
        sc = max(PRESET_SCALE[preset], 0.7)
        spec.ran_service_us[0] = (380 * sc, 400 * sc)
        return spec
    c = sim_config(cfg)
    s = make_session(c, "matmul", "sim", sim_spec_fn=slow)
    calib = calibrate(s, short=False)
    assert calib["timing"]["relaxed"] is True
    assert calib["timing"]["period_us"] == 1000 and calib["timing"]["deadline_us"] == 3000
    assert calib["ran"]["preset"] in ("S", "M")
    # the scan runs smallest first and stops at the first preset that does not qualify
    ps = calib["ran"]["presets"]
    assert list(ps)[0] == "XXS"
    assert [p for p, m in ps.items() if not m["qualifies"]] in ([], [list(ps)[-1]])


def test_infeasible_raises(cfg):
    def hopeless(spec, preset):
        spec.ran_service_us[0] = (900, 1000)
        return spec
    s = make_session(sim_config(cfg), "matmul", "sim", sim_spec_fn=hopeless)
    with pytest.raises(CalibrationInfeasible) as e:
        calibrate(s, short=False)
    msg = str(e.value)
    assert "preset XXS" in msg and "preset XS" not in msg       # scan stopped at the smallest
    assert "0.5 * T" in msg and "checklist" in msg


def test_select_preset_pure():
    m = {"S": {"c1_us": 100, "j1_us": 20}, "M": {"c1_us": 200, "j1_us": 40},
         "L": {"c1_us": 300, "j1_us": 40}}
    assert select_preset(m, 500) == "M"
    assert m["L"]["qualifies"] is False and m["S"]["qualifies"] is True
    assert select_preset({"S": {"c1_us": 400, "j1_us": 20}}, 500) is None
    assert np.isfinite(m["S"]["c1_us"])


def test_scan_presets_smallest_first_and_early_stop():
    cost = {"XXS": 100, "XS": 200, "S": 300, "M": 500, "L": 900}
    seen = []

    def measure(p):
        seen.append(p)
        return {"c1_us": cost[p], "j1_us": 20}
    choice, m = scan_presets(list(cost), measure, 1000, 0.5)
    assert choice == "S" and seen == ["XXS", "XS", "S", "M"]       # L never measured
    assert m["M"]["qualifies"] is False
    seen.clear()
    choice, m = scan_presets(list(cost), measure, 500, 0.5)
    assert choice == "XS" and seen == ["XXS", "XS", "S"]
    seen.clear()
    assert scan_presets(list(cost), measure, 200, 0.5)[0] is None and seen == ["XXS"]
    seen.clear()
    assert scan_presets(list(cost), measure, 500, 0.8)[0] == "S"   # calib.preset_load
    assert scan_presets(["M"], measure, 2000, 0.5)[0] == "M"       # a fixed ran.preset


def test_preset_load_is_used_and_recorded(cfg):
    c = sim_config(cfg)
    c.calib.preset_load = 0.8
    calib = calibrate(make_session(c, "matmul", "sim"), short=True)
    assert calib["preset_load"] == 0.8 and calib["ran"]["preset"] == "L"
