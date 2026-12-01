"""Probe P7 (the preset scan) on the simulated backend: the GPU classes are replaced, the scan
logic, the status rules and the summary line are the real ones."""
import contextlib

import pytest

pytest.importorskip("torch")

from slotguard.backend_sim import PRESET_SCALE, SimBackend, default_spec  # noqa: E402
from slotguard.clock import FakeClock  # noqa: E402
from slotguard.config import RAN_PRESETS  # noqa: E402


def _p7(cfg, monkeypatch, service_us):
    from slotguard import backend_torch, clock, experiment, probe
    fake = FakeClock()

    class Backend(SimBackend):
        def __init__(self, ran, tenant, **kw):
            assert kw["streams"] == "one pair" and tenant is None
            spec = default_spec("matmul", cfg, discipline="fifo", seed=1, preset=ran)
            lo, hi = service_us(ran)
            spec.ran_service_us[0] = (lo, hi)
            super().__init__(fake, spec)

        def warm_up(self):
            pass

    @contextlib.contextmanager
    def region(cfg, **kw):
        yield

    monkeypatch.setattr(backend_torch, "TorchBackend", Backend)
    monkeypatch.setattr(backend_torch, "make_streams", lambda a, b: "one pair")
    monkeypatch.setattr(clock, "PerfClock", lambda: fake)
    monkeypatch.setattr(experiment, "timed_region", region)
    return probe.p7_pacing(cfg, {p: p for p in RAN_PRESETS})


def test_p7_passes_at_the_configured_timing(cfg, monkeypatch):
    r = _p7(cfg, monkeypatch, lambda p: (140 * PRESET_SCALE[p], 150 * PRESET_SCALE[p]))
    assert r.status == "PASS" and r.action == ""
    d = r.data
    assert d["preset"] == "M" and d["relaxed"] is False and d["period_us"] == 500
    assert list(d["scans"][0]["presets"]) == list(RAN_PRESETS)       # L measured, did not fit
    big = d["scans"][0]["presets"]["L"]
    assert big["qualifies"] is False and big["guarantee"] is True and big["load_ok"] is False
    assert "predicted choice: preset M at T = 500 us" in r.summary
    m = d["scans"][0]["presets"]["M"]
    assert m["misses"] == 0 and m["n_slots"] == 4000 and len(m["jitter_us"]) == 2
    assert "A4 1.25 * C_1" in r.summary and "service p50/p99/p99.9/max" in r.summary


def test_p7_predicts_relaxed_timing_when_no_preset_meets_a4_at_500us(cfg, monkeypatch):
    # (1 + rho) * C_1 > 500 us for every preset; at T = 1000 us the smaller ones qualify
    r = _p7(cfg, monkeypatch, lambda p: (400 + 100 * PRESET_SCALE[p], 410 + 100 * PRESET_SCALE[p]))
    d = r.data
    assert r.status == "WARN" and d["relaxed"] is True and d["period_us"] == 1000
    assert list(d["scans"][0]["presets"]) == ["XXS"]                 # early stop at T = 500 us
    assert d["scans"][0]["presets"]["XXS"]["a4_ok"] is False
    assert d["preset"] in ("XS", "S", "M") and "relaxes the timing" in r.action


def test_p7_typical_load_too_high_is_a_warning_not_a_failure(cfg, monkeypatch):
    # the slot takes 300 of 500 us: the guarantee conditions hold, little room for AI work
    r = _p7(cfg, monkeypatch, lambda p: (300 + 100 * PRESET_SCALE[p], 310 + 100 * PRESET_SCALE[p]))
    d = r.data
    assert r.status == "WARN" and d["relaxed"] is False and d["period_us"] == 500
    assert d["preset"] == "XXS" and "the bound is unaffected" in r.action
    assert "typical load too high" in r.summary


def test_p7_overloaded_slot_is_reported_as_such(cfg, monkeypatch):
    # the first laptop run: a slot longer than the period. Only the last-resort timing fits.
    r = _p7(cfg, monkeypatch, lambda p: (1100, 1150))
    assert r.status == "WARN" and r.data["period_us"] == 2000 and len(r.data["scans"]) == 3
    m = r.data["scans"][0]["presets"]["XXS"]
    assert m["n_dropped"] > 0 and m["misses"] > 3900 and m["guarantee"] is False


def test_p7_fails_when_no_timing_fits(cfg, monkeypatch):
    r = _p7(cfg, monkeypatch, lambda p: (2500, 2600))
    assert r.status == "FAIL" and r.data["preset"] is None and len(r.data["scans"]) == 3
    assert "no preset meets the guarantee conditions" in r.summary


# ------------------------------------------------------------------ P10 (clock state, keep-alive)

HOT = 43.5                # nominal GPU span of preset XXS on the simulator (39 to 48 us)
SAMPLES = [{"sm_mhz": 2100.0, "pstate": "P0", "power_w": 40.0, "temp_c": 60.0}]


def _p10(cfg, monkeypatch, *, dvfs=None, late_done=False):
    from slotguard import backend_torch, clock, experiment, probe, tenants
    fake = FakeClock()

    class Backend(SimBackend):
        def __init__(self, ran, tenant, **kw):
            assert kw["streams"] == "one pair" and tenant is None and kw["filler"] is not None
            spec = default_spec("matmul", cfg, discipline="fifo", seed=1, preset=ran)
            spec.ai_service_us = []           # no tenant: the filler is index 0, as on the GPU
            spec.ka_service_us = (76.0, 80.0)
            spec.dvfs = dvfs
            super().__init__(fake, spec)

        def warm_up(self):
            pass

        def done(self, h):
            # a completion that the host sees only 100 us after it happened (at every period:
            # a phase-dependent window would depend on how long the earlier conditions ran)
            return super().done(h) and (not late_done or fake.peek() >= self._finish[h] + 100_000)

    @contextlib.contextmanager
    def region(cfg, **kw):
        yield

    monkeypatch.setattr(backend_torch, "TorchBackend", Backend)
    monkeypatch.setattr(backend_torch, "make_streams", lambda a, b: "one pair")
    monkeypatch.setattr(clock, "PerfClock", lambda: fake)
    monkeypatch.setattr(experiment, "timed_region", region)
    monkeypatch.setattr(tenants, "Filler", lambda n, **kw: object())
    # shortened durations; the filler warm prefix stays long (virtual time starts cold)
    for k, v in (("P10_WARM_S", 0.1), ("P10_MEAS_S", 0.3), ("P10_B_S", 0.05),
                 ("P10_FILLER_WARM_S", 0.3), ("P10_FILLER_S", 0.05)):
        monkeypatch.setattr(probe, k, v)
    return probe.p10_clock(cfg, {p: p for p in RAN_PRESETS}, hot_span=lambda ran: HOT,
                           sampler=lambda seconds: (lambda: list(SAMPLES)),
                           sleep=lambda s: fake.advance(int(s * 1e9)))


def test_p10_clock_model_slow_down_restored_by_free_keepalive(cfg, monkeypatch):
    r = _p10(cfg, monkeypatch, dvfs=(20000, 0.45, 50.0))
    d = r.data
    assert r.status == "WARN" and d["decision"] == "keepalive"
    assert d["preset"] == "XXS" and len(d["rows"]) == 6 and d["g_hot"] == HOT
    assert {x["keepalive"] for x in d["rows"]} == {"off", "free"}
    for T in (500, 1000, 2000):
        assert f"T = {T} us x" in r.summary                      # the factor per period
        off = next(x for x in d["rows"] if x["T_us"] == T and x["keepalive"] == "off")
        on = next(x for x in d["rows"] if x["T_us"] == T and x["keepalive"] == "free")
        assert off["g_last"] > 0.4 * T and on["g_p10"] <= 1.25 * HOT and on["ka_per_slot"] > 1
        assert off["ka_per_slot"] == 0 and off["eg_p50"] < 10 and off["u_p99"] < 10
    assert d["decision_line"].startswith("decision: keepalive: ")
    assert "calibrate and run with --keepalive" in d["decision_line"]
    assert "keep-alive off/free" in r.summary and "filler W p50/p99.9 " in r.summary
    assert 76 <= d["w_ka_p50_us"] <= d["w_ka_p999_us"]
    assert "calibrate and run with --keepalive" in r.action
    assert "clock during B: SM 2100 MHz P0" in r.summary
    assert "does not explain it" in r.summary         # the fake sampler reports a fixed clock


def test_p10_no_slow_down_passes(cfg, monkeypatch):
    r = _p10(cfg, monkeypatch)
    assert r.status == "PASS" and r.data["decision"] == "not_needed" and r.action == ""
    assert r.data["decision_line"].startswith("decision: not_needed: ")


def test_p10_late_completion_is_a_detection_artefact(cfg, monkeypatch):
    r = _p10(cfg, monkeypatch, late_done=True)
    assert r.status == "FAIL" and r.data["decision"] == "detection_artefact"
    assert "detection uncertainty p99" in r.summary and "STOP" in r.action


def _vrow(T, mode, g, *, g_last=None, g_p10=None, eg=2.0, u=3.0, a=20.0, clk=None):
    return {"T_us": float(T), "keepalive": mode, "g_p50": g, "g_last": g if g_last is None
            else g_last, "g_p10": g if g_p10 is None else g_p10, "eg_p50": eg, "u_p99": u,
            "a_p50": a, "clock": clk}


def _rows(off, free, clk=None):
    out = []
    for T, o, f in zip((500, 1000, 2000), off, free):
        out += [_vrow(T, "off", o, clk=clk), _vrow(T, "free", 300, g_p10=f)]
    return out


def test_clock_verdict_pure_cases():
    from slotguard.probe import clock_verdict
    hot = {"sm_mhz_p50": 2100.0}
    slow = (200.0, 400.0, 800.0)                     # hot reference 100 us
    st, text, dec = clock_verdict(_rows(slow, (110, 110, 110)), 100.0, hot)
    assert (st, dec) == ("WARN", "keepalive") and "clock not readable" in text
    assert text.endswith("calibrate and run with --keepalive")
    assert "at every period with a slow-down (500, 1000, 2000 us)" in text
    st, text, dec = clock_verdict(_rows(slow, (300, 300, 300)), 100.0, hot)
    assert (st, dec) == ("WARN", "keepalive_ineffective")
    st, text, dec = clock_verdict(_rows(slow, (300, 110, 110)), 100.0, hot)
    assert dec == "keepalive_ineffective" and "does not restore the GPU span at 500 us" in text
    # a period without a slow-down needs no restoring
    st, text, dec = clock_verdict(_rows((105.0, 400.0, 800.0), (300, 110, 110)), 100.0, hot)
    assert (st, dec) == ("WARN", "keepalive")
    st, text, dec = clock_verdict(_rows((100, 105, 110), (300,) * 3), 100.0, hot)
    assert (st, dec) == ("PASS", "not_needed")
    # missing rows or no hot reference
    rows = [r for r in _rows(slow, (110,) * 3) if r["T_us"] != 1000.0 or r["keepalive"] != "off"]
    assert clock_verdict(rows, 100.0, hot)[2] == "undetermined"
    assert clock_verdict(_rows(slow, (110,) * 3), None, hot)[2] == "undetermined"
    assert clock_verdict([], 100.0, hot)[2] == "undetermined"
    # the sampled clock explains the factor, or does not; unreadable
    rows = _rows(slow, (110,) * 3, clk={"sm_mhz_p50": 1050.0})
    text = clock_verdict(rows, 100.0, hot)[1]
    assert "T = 500 us x2.00, consistent with clock scaling" in text
    assert "T = 2000 us x8.00, the reported SM clock does not explain it" in text
    assert "clock not readable" in clock_verdict(rows, 100.0, {"sm_mhz_p50": None})[1]
    # detection artefact: host exec - G or the detection uncertainty too large (off rows only)
    rows = _rows(slow, (110,) * 3)
    rows[0]["eg_p50"] = 45.0                         # > max(30, 0.2 * 200)
    assert clock_verdict(rows, 100.0, hot)[:3:2] == ("FAIL", "detection_artefact")
    rows = _rows(slow, (110,) * 3)
    rows[2]["u_p99"] = 31.0                          # T = 1000 us, keep-alive off
    assert clock_verdict(rows, 100.0, hot)[2] == "detection_artefact"
    rows = _rows(slow, (110,) * 3)
    rows[3]["u_p99"] = 31.0                          # a free row: not judged
    assert clock_verdict(rows, 100.0, hot)[2] == "keepalive"
    # launch latency note
    rows = _rows(slow, (110,) * 3)
    rows[4]["a_p50"] = 50.0                          # T = 2000 us, keep-alive off
    assert "wake-up latency" in clock_verdict(rows, 100.0, hot)[1]
