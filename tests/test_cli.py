import os
import shutil

import numpy as np
import pytest

from slotguard.cli import build_parser, main


@pytest.mark.parametrize("argv", [
    ["probe"], ["probe", "--out", "x.json", "--greenctx", "--dry-run"],
    ["calibrate", "--tenant", "mlp", "--short", "--out", "c.json", "--dry-run"],
    ["demo", "--out", "runs", "--dry-run"],
    ["run", "--tenant", "matmul", "--modes", "prio", "slotguard", "--reps", "2", "--no-soak",
     "--soak-min", "1", "--soak-bmax", "--calib", "c.json", "--out", "r", "--dry-run"],
    ["analyze", "a", "b", "--out", "d"], ["plot", "a", "--out", "d"], ["sim", "--out", "r"],
    ["report", "a"], ["report", "a", "b", "--out", "x.md"],
    ["--debug", "calibrate", "--backend", "sim"],
    ["calibrate", "--backend", "sim", "--debug"], ["probe", "--debug", "--dry-run"],
    ["probe", "--config", "c.yaml", "--dry-run"],
    ["calibrate", "--keepalive", "--backend", "sim"], ["demo", "--keepalive", "--dry-run"],
    ["run", "--tenant", "matmul", "--keepalive", "--calib", "c.json", "--dry-run"],
])
def test_parses(argv):
    a = build_parser().parse_args(argv)
    assert callable(a.func)


@pytest.mark.parametrize("argv,debug", [
    (["--debug", "probe"], True), (["probe", "--debug"], True), (["probe"], False),
    (["--debug", "sim", "--out", "r"], True), (["sim", "--out", "r", "--debug"], True),
])
def test_debug_before_or_after_the_command(argv, debug):
    assert build_parser().parse_args(argv).debug is debug


def test_run_requires_tenant(capsys):
    with pytest.raises(SystemExit) as e:
        main(["run"])
    assert e.value.code != 0
    assert "usage" in capsys.readouterr().err


def test_dry_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["probe", "--dry-run", "--out", "caps.json"]) == 0
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln[:1] == "P" and ln[1:2].isdigit()]
    assert len(lines) == 10 and "RESULT: OK" in out
    assert sum("SKIP (no CUDA device)" in ln for ln in lines) == 7
    import json
    caps = json.load(open("caps.json"))
    assert caps["schema"] == 1 and set(caps["checks"]) == {f"P{i}" for i in range(1, 11)}
    assert set(caps["decisions"]) == {"flush", "relax_timing", "substitute_stages",
                                      "prio_levels", "greenctx", "keepalive"}
    assert caps["decisions"]["keepalive"] == "not evaluated"
    for c in caps["checks"].values():
        assert c["status"] in ("PASS", "WARN", "FAIL", "SKIP", "ERROR")
    assert main(["calibrate", "--dry-run"]) == 0
    assert main(["demo", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "9 per repetition" in out
    assert main(["run", "--tenant", "matmul", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "20 per repetition x 3, 2 soak" in out and "estimated wall time" in out
    assert main(["run", "--tenant", "mlp", "--dry-run", "--soak-bmax"]) == 0
    assert "14 per repetition x 3, 3 soak" in capsys.readouterr().out
    assert main(["run", "--tenant", "memcpy", "--dry-run"]) == 0
    assert "14 per repetition" in capsys.readouterr().out


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@pytest.mark.skipif(_cuda(), reason="checks the no-CUDA path")
@pytest.mark.parametrize("argv", [["probe"], ["calibrate"], ["demo"], ["run", "--tenant",
                                                                        "matmul"]])
def test_gpu_commands_exit_3_without_cuda(tmp_path, monkeypatch, capsys, argv):
    monkeypatch.chdir(tmp_path)
    assert main(argv) == 3
    err = capsys.readouterr().err
    assert "CUDA is not available to PyTorch" in err and "slotguard sim" in err


def test_analyze_bad_input_returns_4(tmp_path, capsys):
    rd = tmp_path / "run"
    (rd / "blocks").mkdir(parents=True)
    (rd / "calib.json").write_text("{}")
    (rd / "blocks" / "alone_rep0.npz").write_bytes(b"PK\x03\x04truncated")
    assert main(["analyze", str(rd)]) == 4
    assert "error:" in capsys.readouterr().err
    assert main(["analyze", str(tmp_path / "missing")]) == 4


def test_bad_config_returns_4(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("timing: {period_us: -1}\n")
    assert main(["run", "--tenant", "matmul", "--config", str(p), "--dry-run"]) == 4


def test_analyze_and_plot_on_copy_of_sim(tmp_path, capsys):
    assert main(["sim", "--out", str(tmp_path)]) == 0
    rd = next(p for p in tmp_path.iterdir() if p.is_dir())
    shutil.rmtree(rd / "plots")
    os.remove(rd / "summary.csv")
    assert main(["analyze", str(rd), str(rd), "--out", str(tmp_path / "comb")]) == 0
    assert (rd / "summary.csv").exists() and (tmp_path / "comb" / "claims.json").exists()
    assert main(["plot", str(rd)]) == 0
    assert len(list((rd / "plots").glob("*.png"))) == 6
    assert (rd / "plots" / "tradeoff.png").stat().st_size > 1000


def test_keepalive_on_the_simulated_backend(tmp_path, monkeypatch, capsys):
    import json
    monkeypatch.chdir(tmp_path)
    assert main(["calibrate", "--dry-run", "--keepalive"]) == 0
    assert "keep-alive: ON" in capsys.readouterr().out
    assert main(["calibrate", "--dry-run"]) == 0
    assert "keep-alive: OFF" in capsys.readouterr().out
    assert main(["calibrate", "--tenant", "matmul", "--backend", "sim", "--out", "c0.json"]) == 0
    out = capsys.readouterr().out
    assert "keep-alive" not in out and json.load(open("c0.json"))["keepalive"] == {
        "enabled": False}
    assert main(["calibrate", "--tenant", "matmul", "--backend", "sim", "--keepalive", "--out",
                 "c1.json"]) == 0
    out = capsys.readouterr().out
    assert "| keep-alive ON (free-running filler)" in out
    assert "keep-alive: free-running filler matmul n = 512 (W p50 = " in out
    ka = json.load(open("c1.json"))["keepalive"]
    assert ka["enabled"] is True and ka["mode"] == "free" and ka["w_p50_us"] > 0
    # a run takes the keep-alive setting of its calibration file
    run = ["run", "--tenant", "matmul", "--backend", "sim", "--modes", "slotguard", "--reps", "1",
           "--no-soak", "--out", "runs"]
    assert main(run + ["--calib", "c1.json"]) == 0
    out = capsys.readouterr().out
    assert "keep-alive: ON (free-running filler) (from the calibration file)" in out
    assert "with a free-running keep-alive filler as background load" in out
    rd = next((tmp_path / "runs").iterdir())
    blocks = [json.loads(str(np.load(f)["meta_json"])) for f in (rd / "blocks").glob("*.npz")]
    assert blocks and all(m["keepalive"]["enabled"] for m in blocks)
    assert main(run + ["--calib", "c1.json", "--dry-run"]) == 0
    assert "keep-alive: ON (free-running filler) (from the calibration file)" in \
        capsys.readouterr().out
    assert main(run + ["--calib", "c0.json", "--keepalive"]) == 4
    assert "recalibrate with --keepalive" in capsys.readouterr().err
    # a calibration with the gated keep-alive of an earlier version (no "mode") is rejected
    old = json.load(open("c1.json"))
    del old["keepalive"]["mode"]
    json.dump(old, open("c_old.json", "w"))
    assert main(run + ["--calib", "c_old.json"]) == 4
    assert "gated keep-alive of an earlier version: recalibrate" in capsys.readouterr().err
    from slotguard.experiment import check_keepalive, make_session, sim_config
    from slotguard.config import load_config
    from slotguard.errors import BadInput
    c = sim_config(load_config(None))
    c.platform.keepalive.enabled = True
    with pytest.raises(BadInput, match="earlier version"):
        check_keepalive(make_session(c, "matmul", "sim"), old)


def test_demo_keepalive_on_the_simulated_backend(tmp_path, capsys):
    import csv
    import json
    assert main(["demo", "--keepalive", "--backend", "sim", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "| keep-alive ON (free-running filler)" in out
    assert "\nkeep-alive: ON (free-running filler)\n" in out
    assert "claim C: PASS" in out and "free-running keep-alive filler as background load" in out
    rd = next(p for p in tmp_path.iterdir() if p.is_dir())
    assert (rd / "plots" / "demo.png").stat().st_size > 1000
    with open(rd / "summary.csv") as fh:
        rows = {r["cond_id"]: r for r in csv.DictReader(fh)}
    # the filler runs where the GPU would idle; modes that keep it busy never issue one
    for cond in ("alone", "static_tdm", "slotguard-b0"):
        assert int(rows[cond]["n_keepalive"]) > 0, cond
        assert f"] {cond:<24} rep0 " in out and "fillers=0 " not in next(
            ln for ln in out.splitlines() if f"] {cond:<24} rep0 " in ln)
    for cond in ("naive", "prio", "chunk-r256", "ai_alone"):
        assert int(rows[cond]["n_keepalive"]) == 0, cond
    assert int(rows["alone"]["n_keepalive"]) > int(rows["alone"]["n_slots"])
    for f in (rd / "blocks").glob("*.npz"):
        with np.load(f) as z:
            assert z["c_stall"].dtype == np.int8 and z["c_stall"].shape == z["c_rung"].shape
            m = json.loads(str(z["meta_json"]))
        assert m["keepalive"]["enabled"] and m["keepalive"]["mode"] == "free"
        # the baselines drop slots by design: diagnosed in the file, not printed
        assert (m["drop_diag"] is None) == (m["mode"] not in ("naive", "prio")), m["mode"]
    assert "drops:" not in out and "episode 1: slots" not in out


def test_help_lists_the_report_command(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "report" in out and "RESULTS.md" in out
    a = build_parser().parse_args(["report", "r1", "--out", "f.md"])
    assert a.runs == ["r1"] and a.out == "f.md"
