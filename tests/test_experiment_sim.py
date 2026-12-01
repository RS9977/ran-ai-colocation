import csv
import glob
import json
import os
import time

import numpy as np
import pytest

from slotguard.analysis import CHUNK_ARRAYS, SLOT_ARRAYS, SUMMARY_COLUMNS, load_block
from slotguard.cli import main
from slotguard.experiment import block_plan, condition_matrix

CAL = {"beta_max_us": 1270.4}


def plan(cfg, tenant, **kw):
    conds = condition_matrix(cfg, CAL, tenant, **{k: v for k, v in kw.items()
                                                 if k in ("demo", "modes", "sim")})
    return block_plan(cfg, conds, reps=kw.get("reps", 3), soak_min=kw.get("soak_min", 10),
                      soak_bmax=kw.get("soak_bmax", False), seed=1)


@pytest.mark.parametrize("tenant,n", [("matmul", 20), ("mlp", 14), ("memcpy", 14)])
def test_blocks_per_repetition(cfg, tenant, n):
    p = plan(cfg, tenant)
    for rep in range(3):
        blocks = [b for b in p if b.rep == rep and not b.cond.soak]
        assert len(blocks) == n
        assert blocks[0].cond.cond_id == "alone" and blocks[0].bracket == "start"
        assert blocks[-1].cond.cond_id == "alone" and blocks[-1].bracket == "end"
        assert blocks[-1].file == f"alone_rep{rep}_end.npz"
    soaks = [b.cond.cond_id for b in p if b.cond.soak]
    assert soaks == ["alone-soak", "slotguard-b0-soak"]
    assert all(b.rep == 0 for b in p if b.cond.soak)


def test_cond_ids(cfg):
    ids = {b.cond.cond_id for b in plan(cfg, "matmul", soak_bmax=True)}
    want = {"alone", "ai_alone", "naive", "naive_xproc", "prio", "static_tdm", "slotguard-b0",
            "slotguard-b500", "slotguard-b1270", "static_tdm-pDDDDU", "slotguard-b0-pDDDDU",
            "alone-soak", "slotguard-b0-soak", "slotguard-b1270-soak"}
    want |= {f"chunk-r{r}" for r in cfg.tenants.matmul.rungs}
    assert ids == want
    ids = {b.cond.cond_id for b in plan(cfg, "memcpy")}
    assert {"chunk-r2", "chunk-r32", "chunk-r256"} <= ids and "naive_xproc" not in ids


def test_plan_deterministic_and_filtered(cfg):
    a = [b.cond.cond_id for b in plan(cfg, "matmul")]
    b = [b.cond.cond_id for b in plan(cfg, "matmul")]
    assert a == b
    p = plan(cfg, "matmul", modes=["prio"], reps=1, soak_min=0)
    assert {x.cond.cond_id for x in p} == {"alone", "ai_alone", "prio"}


def test_demo_conditions(cfg):
    p = plan(cfg, "matmul", demo=True, reps=1, soak_min=0)
    assert [b.cond.cond_id for b in p][0] == "alone"
    assert {b.cond.cond_id for b in p} == {"alone", "ai_alone", "naive", "naive_xproc", "prio",
                                           "chunk-r256", "static_tdm", "slotguard-b0"}


@pytest.fixture(scope="module")
def sim_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("sim")
    t = time.time()
    assert main(["sim", "--out", str(out)]) == 0
    took = time.time() - t
    runs = glob.glob(os.path.join(out, "*-sim"))
    assert len(runs) == 1
    return runs[0], took


def test_sim_writes_everything(sim_run):
    rd, took = sim_run
    assert took < 120
    for f in ("meta.json", "calib.json", "summary.csv", "claims.json"):
        assert os.path.exists(os.path.join(rd, f)), f
    with open(os.path.join(rd, "summary.csv")) as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == SUMMARY_COLUMNS
    claims = json.load(open(os.path.join(rd, "claims.json")))
    assert claims["simulated"] is True and claims["valid_for_claims"] is False
    meta = json.load(open(os.path.join(rd, "meta.json")))
    assert meta["simulated"] and meta["kind"] == "sim"
    for key in ("schema", "run_id", "kind", "simulated", "demo", "tenant", "seed", "config",
                "calib", "capabilities", "versions", "git_commit", "device", "driver",
                "wsl_kernel", "process", "gpu_clients", "blocks", "started", "finished", "argv"):
        assert key in meta, key
    for b in meta["blocks"]:
        path = os.path.join(rd, b["file"])
        assert os.path.exists(path), path
        with np.load(path) as f:
            for name, dt in {**SLOT_ARRAYS, **CHUNK_ARRAYS}.items():
                assert f[name].dtype == dt, name
            assert f["loop_hist"].dtype == np.int64 and f["loop_hist"].shape == (48,)
        m = load_block(path).meta
        assert m["simulated"] is True and m["cond_id"] == b["cond_id"]
    assert len(rows) - 1 == len(meta["blocks"]) == 19
    for p in ("demo.png", "timeline.png", "hol_slope.png", "pareto.png", "bound.png",
              "tradeoff.png"):
        assert os.path.getsize(os.path.join(rd, "plots", p)) > 1000


def test_sim_results(sim_run):
    rd, _ = sim_run
    with open(os.path.join(rd, "summary.csv")) as fh:
        rows = {r["cond_id"]: r for r in csv.DictReader(fh)}
    sg = rows["slotguard-b0"]
    assert int(sg["n_miss"]) == 0 and int(sg["n_bound_viol"]) == 0
    assert int(rows["naive"]["n_miss"]) > 0
    assert float(sg["ai_work_per_s"]) >= float(rows["static_tdm"]["ai_work_per_s"])
    assert int(rows["alone"]["n_miss"]) == 0


def test_xproc_core_avoids_dispatcher_cpu_and_sibling():
    import os

    from slotguard.experiment import xproc_core
    avail = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
    c = xproc_core(avail[0])
    assert isinstance(c, int)
    if len(avail) > 1:
        assert c != avail[0] and c in avail


def test_fifo_refused_under_rt_throttling(monkeypatch):
    import builtins
    import io

    from slotguard import experiment as ex
    real_open = builtins.open

    def fake_open(path, *a, **k):
        if path == "/proc/sys/kernel/sched_rt_runtime_us":
            return io.StringIO("950000\n")
        return real_open(path, *a, **k)

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.delenv("SLOTGUARD_NO_FIFO", raising=False)
    monkeypatch.setattr(ex.platform, "release", lambda: "5.15.167.4-microsoft-standard-WSL2")
    assert "throttling" in ex._fifo_refusal()
    monkeypatch.setattr(ex.platform, "release", lambda: "6.18.40.1-microsoft-standard-WSL2")
    assert ex._fifo_refusal() is None
    monkeypatch.setenv("SLOTGUARD_NO_FIFO", "1")
    assert ex._fifo_refusal() is not None


def test_block_files_carry_the_split_and_keepalive_fields(sim_run):
    rd, _ = sim_run
    meta = json.load(open(os.path.join(rd, "meta.json")))
    for b in meta["blocks"]:
        with np.load(os.path.join(rd, b["file"])) as f:
            assert f["s_start_ns"].shape == f["s_done_lo_ns"].shape == f["s_release_ns"].shape
            m = json.loads(str(f["meta_json"]))
            n_drop = int(f["s_dropped"].sum())
            fin = f["s_done_ns"] >= 0
            if fin.any():
                assert (f["s_done_lo_ns"][fin] <= f["s_done_ns"][fin]).all()
                assert (f["s_done_lo_ns"][~fin] == -1).all()
        assert m["keepalive"] == {"enabled": False}
        assert m["clock_start"] is None and m["clock_end"] is None
        assert "drop_diag" in m
        if m["drop_diag"] is not None:
            assert m["drop_diag"]["n_dropped"] == n_drop > 0
        else:
            assert n_drop == 0
    with open(os.path.join(rd, "summary.csv")) as fh:
        rows = {r["cond_id"]: r for r in csv.DictReader(fh)}
    for col in ("g_p50", "g_first", "g_last", "det_unc_p99", "keepalive", "n_keepalive",
                "n_ka_overrun", "clk_sm_start", "clk_sm_end"):
        assert col in rows["alone"]
    assert float(rows["alone"]["g_p50"]) > 0 and float(rows["alone"]["det_unc_p99"]) < 20
    assert rows["alone"]["keepalive"] == "0" and rows["slotguard-b0"]["n_keepalive"] == "0"
    calib = json.load(open(os.path.join(rd, "calib.json")))
    assert calib["keepalive"] == {"enabled": False} and len(calib["w_p50_us"]) == 8


def test_naive_xproc_is_not_wrapped_by_the_keepalive_filler(cfg, tmp_path, monkeypatch):
    # its child process keeps the GPU busy; an in-process filler would be a second interference
    # source. The child is replaced by a stub; the in-process side is the real block runner.
    from slotguard import experiment as ex
    from slotguard.analysis import load_block, summarize_block
    c = ex.sim_config(cfg)
    c.platform.keepalive.enabled = True
    s = ex.make_session(c, "matmul", "sim")
    monkeypatch.setattr(ex, "start_xproc", lambda *a, **k: object())
    monkeypatch.setattr(ex, "stop_xproc", lambda child: _stop("final"))
    monkeypatch.setattr(ex, "kill_xproc", lambda child: None)
    ka = {"enabled": True, "mode": "free", "size": 512, "min_interval_us": 0.0,
          "w_hat_us": 100.0, "l_hat_us": 25.0, "w_p50_us": 80.0}
    calib = {"timing": {"period_us": 500.0, "deadline_us": 1500.0, "tight_deadline_us": 500.0},
             "c_hat_us": 300.0, "j_hat_us": 60.0, "w_hat_us": [80.0] * 8, "keepalive": ka}
    n = {}
    for mode in ("naive_xproc", "alone"):
        cond = ex.Condition(mode, mode, rung=2048, rung_idx=7)
        meta = ex.run_block_condition(s, calib, cond, 0, str(tmp_path), seconds=0.2, order=0)
        assert meta["valid"], meta["invalid_reason"]
        n[mode] = summarize_block(load_block(str(tmp_path / f"{mode}_rep0.npz")), {})[
            "n_keepalive"]
    assert n["naive_xproc"] == 0 and n["alone"] > 400


def test_blocks_with_drops_carry_and_print_their_diagnosis(cfg, tmp_path, capsys):
    # a period shorter than the slot overloads the RAN stream: every block with slots drops
    from slotguard.calibrate import calibrate
    from slotguard.experiment import DIAGNOSED_MODES, make_session, run_session, sim_config
    c = sim_config(cfg)
    c.timing.block_s = 0.2
    calib = calibrate(make_session(c, "matmul", "sim"), short=True)
    calib["timing"]["period_us"] = 120.0
    path = tmp_path / "c.json"
    path.write_text(json.dumps(calib))
    capsys.readouterr()
    rd = run_session(make_session(c, "matmul", "sim"), out_root=str(tmp_path / "runs"),
                     modes=["naive", "static_tdm", "slotguard"], reps=1, no_soak=True,
                     calib_path=str(path))
    out = capsys.readouterr().out
    meta = json.load(open(os.path.join(rd, "meta.json")))
    blocks = []
    for b in sorted(meta["blocks"], key=lambda b: b["order"]):
        blk = load_block(os.path.join(rd, b["file"]))
        d = blk.meta["drop_diag"]
        n = int(blk.arrays["s_dropped"].sum()) if blk.arrays["s_dropped"].size else 0
        assert (d is None) == (n == 0)           # e.g. ai_alone, and the light DDDDU pattern
        if d is not None:
            assert d["n_dropped"] == n and d["summary"].startswith("T=120 us: ")
            assert d["episodes"][0]["cause"] == "overload"
            blocks.append((b["order"], blk.meta["mode"], d))
    shown = [(k, d) for k, mode, d in blocks if mode in DIAGNOSED_MODES]
    assert len(shown) >= 5 and any(mode == "naive" for _, mode, _ in blocks)
    lines = out.splitlines()
    # the first three diagnosed blocks with drops print the full diagnosis, later ones the
    # summary only; a baseline that drops by design (naive) prints nothing more than its line
    assert sum(ln.startswith("    episode 1: slots ") for ln in lines) == 3
    assert sum(ln.startswith("    drops: T=120 us: ") for ln in lines) == len(shown) - 3
    assert "        k    rel_ms    late    call   to_st" in out
    for k, d in shown[3:]:
        i = next(i for i, ln in enumerate(lines) if ln.startswith(f"[{k + 1:>3}] "))
        assert lines[i + 1] == "    drops: " + d["summary"]
    i = next(i for i, ln in enumerate(lines) if ln.startswith("[") and " naive " in ln)
    assert lines[i + 1].startswith("[") or not lines[i + 1].startswith("    ")


def _stop(outcome, chunks=5):
    res = {"chunks": chunks, "elapsed_s": 1.0, "work_units": 1.0, "rung": 2048,
           "final": outcome == "final"}
    return {"result": None if outcome == "no_report" else res, "outcome": outcome,
            "alive_at_stop": outcome != "exited_early",
            "returncode": 1 if outcome == "exited_early" else -15, "killed": False,
            "stop_s": 0.1, "n_lines": 0 if outcome == "no_report" else 1,
            "stderr_tail": "Traceback ...\nRuntimeError: CUDA error: out of memory\n"
            if outcome == "exited_early" else ""}


@pytest.mark.parametrize("outcome,valid,reason", [
    ("final", True, None), ("progress", True, None),
    ("exited_early", False, "xproc child exited during the block (return code 1): Traceback"),
    ("no_report", False, "xproc child completed no chunk"),
], ids=["final", "progress", "exited_early", "no_report"])
def test_naive_xproc_block_validity_follows_the_stop(cfg, tmp_path, monkeypatch, outcome, valid,
                                                     reason):
    from slotguard import experiment as ex
    from slotguard.experiment import _block_line
    c = ex.sim_config(cfg)
    s = ex.make_session(c, "matmul", "sim")
    monkeypatch.setattr(ex, "start_xproc", lambda *a, **k: object())
    monkeypatch.setattr(ex, "stop_xproc", lambda child: _stop(outcome))
    monkeypatch.setattr(ex, "kill_xproc", lambda child: None)
    calib = {"timing": {"period_us": 500.0, "deadline_us": 1500.0, "tight_deadline_us": 500.0},
             "c_hat_us": 300.0, "j_hat_us": 60.0, "w_hat_us": [80.0] * 8}
    cond = ex.Condition("naive_xproc", "naive_xproc", rung=2048, rung_idx=7)
    meta = ex.run_block_condition(s, calib, cond, 0, str(tmp_path), seconds=0.2, order=0)
    assert meta["valid"] is valid
    if reason:
        assert meta["invalid_reason"].startswith(reason)
    else:
        assert meta["invalid_reason"] is None
    blk = load_block(str(tmp_path / "naive_xproc_rep0.npz"))
    assert blk.meta["xproc_stop"]["outcome"] == outcome and "result" not in blk.meta["xproc_stop"]
    assert blk.meta["xproc"] == _stop(outcome)["result"]
    pb = ex.PlannedBlock(0, cond, 0, None, 0.2, "naive_xproc_rep0.npz")
    line = _block_line(pb, meta, str(tmp_path / "naive_xproc_rep0.npz"))
    assert f" xproc={outcome} " in line and " miss_tight=" in line and "stop=" not in line
    meta["xproc_stop"]["stop_s"] = 7.25
    assert " xproc=" + outcome + " stop=7.2s " in _block_line(
        pb, meta, str(tmp_path / "naive_xproc_rep0.npz"))
