import glob
import json
import os
import shutil

import numpy as np
import pytest

from slotguard.cli import main
from slotguard.report import SECTIONS, report_text, write_report

HEADINGS = [f"## {s}" for s in SECTIONS]


@pytest.fixture(scope="module")
def sim_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("sim_report")
    assert main(["sim", "--out", str(out)]) == 0
    runs = glob.glob(os.path.join(out, "*-sim"))
    assert len(runs) == 1
    return runs[0]


def _text(path):
    with open(path, encoding="ascii") as fh:      # fails on any non-ASCII byte
        return fh.read()


def test_results_md_written_by_the_run(sim_dir):
    text = _text(os.path.join(sim_dir, "RESULTS.md"))
    assert text.startswith("# SlotGuard results: ") and "[SIMULATED]" in text.splitlines()[0]
    pos = [text.index(h) for h in HEADINGS]
    assert pos == sorted(pos)
    assert "reference: one slot of 30 kHz subcarrier spacing is 500 us; T here is 1 times that" \
        in text
    assert "measurement-based bounds, not proven worst cases" in text
    calib = json.load(open(os.path.join(sim_dir, "calib.json")))
    for r in calib["rungs"]:
        assert sum(ln.startswith(f"| r{r} |") for ln in text.splitlines()) == 1, r
    betas = sorted({json.loads(str(np.load(f)["meta_json"]))["beta_us"]
                    for f in glob.glob(os.path.join(sim_dir, "blocks", "slotguard-b*_rep0.npz"))})
    assert betas
    for b in betas:
        assert sum(ln.startswith(f"| b{b} |") for ln in text.splitlines()) == 1, b
    assert "| static |" in text and "largest rung without a miss at D: r" in text
    assert "excluded invalid baseline blocks: none" in text
    meta = json.load(open(os.path.join(sim_dir, "meta.json")))
    sec6 = text[text.index(HEADINGS[5]):]
    assert sum(ln.startswith("| ") for ln in sec6.splitlines()) == len(meta["blocks"]) + 1


def test_report_command_rewrites_and_prints_the_path(sim_dir, capsys):
    path = os.path.join(sim_dir, "RESULTS.md")
    os.remove(path)
    capsys.readouterr()
    assert main(["report", sim_dir]) == 0
    assert capsys.readouterr().out.strip() == path
    assert "## 6. All blocks" in _text(path)


def test_several_runs_need_out(sim_dir, tmp_path, capsys):
    assert main(["report", sim_dir, sim_dir]) == 4
    assert "--out" in capsys.readouterr().err
    out = tmp_path / "both.md"
    assert main(["report", sim_dir, sim_dir, "--out", str(out)]) == 0
    text = _text(out)
    assert text.count("# SlotGuard results: ") == 2 and text.count(HEADINGS[0]) == 2


def test_invalid_cross_process_block_is_listed(sim_dir, tmp_path):
    rd = tmp_path / "run"
    shutil.copytree(sim_dir, rd)
    with np.load(rd / "blocks" / "naive_rep0.npz") as f:
        arrays = {k: f[k] for k in f.files}
    meta = json.loads(str(arrays.pop("meta_json")))
    meta.update(mode="naive_xproc", cond_id="naive_xproc", order=99, valid=False,
                invalid_reason="xproc child exited during the block (return code 1): boom",
                xproc=None, xproc_stop={"outcome": "exited_early", "alive_at_stop": False})
    np.savez_compressed(rd / "blocks" / "naive_xproc_rep0.npz",
                        meta_json=np.array(json.dumps(meta)), **arrays)
    path = write_report([str(rd)], None)
    text = _text(path)
    assert ("excluded invalid baseline blocks: naive_xproc rep0 (xproc child exited during the "
            "block (return code 1): boom)") in text
    assert "- session status: OK" in text
    assert "Not evaluated: cross-process (naive_xproc: xproc child exited" in text
    assert "| 100 | naive_xproc | 0 | 0 |" in text


def test_degenerate_static_session_prints_no_ratio():
    from slotguard.analysis import evaluate_claims
    from test_analysis import session
    s = session(static_norm=0.0)
    s.calib["gap_us"] = -590.0
    claims = evaluate_claims([s])
    assert claims["claims"]["C"]["per_tenant"]["matmul"]["C-iv"] == "degenerate"
    text = report_text(s, claims, {})
    text.encode("ascii")
    line = next(ln for ln in text.splitlines() if ln.startswith("static reservation: "))
    assert "gap -590 us" in line and "share of the period it could use at best 0%" in line
    assert "C-iv pattern U: degenerate" in text and ", ratio " not in text
    assert "[valid for claims]" in text.splitlines()[0]
    assert ", C-iv degenerate, " in text
