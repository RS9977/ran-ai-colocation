import math
import os

import pytest
import yaml

from slotguard.config import (ConfigError, default_yaml_text, load_config, resolve_betas,
                              resolve_rungs)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_defaults_load_and_round_trip(cfg, tmp_path):
    d = cfg.to_dict()
    assert d["timing"]["period_us"] == 500
    assert d["modes"]["slotguard"]["beta_us"] == [0, 500, "max"]
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(d))
    assert load_config(str(p)).to_dict() == d


def test_packaged_yaml_identical():
    with open(f"{REPO}/configs/default.yaml", "rb") as fh:
        assert fh.read().decode() == default_yaml_text()


def _bad(tmp_path, patch, key):
    d = load_config(None).to_dict()
    patch(d)
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ConfigError) as e:
        load_config(str(p))
    assert key in str(e.value)


@pytest.mark.parametrize("patch,key", [
    (lambda d: d["timing"].update(foo=1), "timing.foo"),
    (lambda d: d.update(bogus=1), "bogus"),
    (lambda d: d["timing"].update(period_us=0), "timing.period_us"),
    (lambda d: d["timing"].update(block_s=-1), "timing.block_s"),
    (lambda d: d["timing"].update(deadline_us=400), "timing.deadline_us"),
    (lambda d: d["ran"].update(pattern="UXD"), "ran.pattern"),
    (lambda d: d["ran"].update(preset="XL"), "ran.preset"),
    (lambda d: d["ran"].update(priority=-4), "ran.priority"),
    (lambda d: d["ran"].update(priority=1), "ran.priority"),
    (lambda d: d["tenants"]["matmul"].update(rungs=[16, 16, 32]), "tenants.matmul.rungs"),
    (lambda d: d["tenants"]["mlp"].update(rungs=[0, 64]), "tenants.mlp.rungs"),
    (lambda d: d["calib"].update(k_out=0.5), "calib.k_out"),
    (lambda d: d["calib"].update(preset_load=1.5), "calib.preset_load"),
    (lambda d: d["calib"].update(quantile=50), "calib.quantile"),
    (lambda d: d["calib"].update(quantile=100.5), "calib.quantile"),
    (lambda d: d["calib"].update(preset_load=0), "calib.preset_load"),
    (lambda d: d["analysis"].update(xg_spread_us=0), "analysis.xg_spread_us"),
    (lambda d: d["modes"]["slotguard"].update(beta_us=[0, -5]), "beta_us"),
    (lambda d: d["modes"]["slotguard"].update(beta_us=[0, "min"]), "beta_us"),
    (lambda d: d["modes"]["greenctx"].update(enabled=True), "modes.greenctx.enabled"),
    (lambda d: d["modes"]["chunk"]["rungs"].update(matmul=["huge"]), "modes.chunk.rungs.matmul"),
    (lambda d: d["calib"].update(rung_min_s=-1), "calib.rung_min_s"),
    (lambda d: d["calib"].update(rung_warm_s=-0.5), "calib.rung_warm_s"),
    (lambda d: d["platform"]["keepalive"].update(enabled="yes"), "platform.keepalive.enabled"),
    (lambda d: d["platform"]["keepalive"].update(size=32), "platform.keepalive.size"),
    (lambda d: d["platform"]["keepalive"].update(size=4096), "platform.keepalive.size"),
    (lambda d: d["platform"]["keepalive"].update(size=512.0), "platform.keepalive.size"),
    (lambda d: d["platform"]["keepalive"].update(min_interval_us=-1),
     "platform.keepalive.min_interval_us"),
    (lambda d: d["platform"]["keepalive"].update(gated=False), "platform.keepalive.gated"),
])
def test_validation_rejects(tmp_path, patch, key):
    _bad(tmp_path, patch, key)


def test_k_out_inf_allowed(tmp_path):
    d = load_config(None).to_dict()
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(d).replace("k_out: 2.0", "k_out: .inf"))
    assert math.isinf(load_config(str(p)).calib.k_out)


def test_partial_file_takes_defaults(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("timing: {block_s: 5}\n")
    c = load_config(str(p))
    assert c.timing.block_s == 5 and c.timing.period_us == 500


def test_resolve_betas_and_rungs():
    assert resolve_betas([0, 500, "max"], 300) == [0, 300]
    assert resolve_betas([0, 500, "max"], 1270.6) == [0, 500, 1270]
    rungs = [16, 32, 64, 128, 256, 512, 1024, 2048]
    assert resolve_rungs(["mid"], rungs) == [256]
    assert resolve_rungs("all", rungs) == rungs
    assert resolve_rungs(["min", "mid", "max"], [2, 8, 32, 128, 256]) == [2, 32, 256]
    assert resolve_rungs([64, "max"], rungs) == [64, 2048]


def test_new_keys_defaults_and_presets(tmp_path):
    c = load_config(None)
    assert c.calib.preset_load == 0.5 and c.analysis.xg_spread_us == 50
    assert c.calib.quantile == 99.9
    p = tmp_path / "c.yaml"
    p.write_text("ran: {preset: XXS}\ncalib: {preset_load: 0.8}\n"
                 "analysis: {xg_spread_us: .inf}\n")
    c = load_config(str(p))
    assert c.ran.preset == "XXS" and c.calib.preset_load == 0.8
    assert math.isinf(c.analysis.xg_spread_us)


def test_keepalive_and_rung_keys_defaults(tmp_path):
    c = load_config(None)
    ka = c.platform.keepalive
    assert (ka.enabled, ka.size, ka.min_interval_us) == (False, 512, 0)
    assert c.calib.rung_min_s == 1.0 and c.calib.rung_warm_s == 0.5
    text = default_yaml_text()
    assert "keepalive:              # OPT-IN." in text and "rung_warm_s: 0.5" in text
    p = tmp_path / "c.yaml"
    p.write_text("platform: {keepalive: {enabled: true, size: 256, min_interval_us: 50}}\n")
    ka = load_config(str(p)).platform.keepalive
    assert (ka.enabled, ka.size, ka.min_interval_us) == (True, 256, 50)
