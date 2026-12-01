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
