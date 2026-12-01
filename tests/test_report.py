import glob
import json
import os
import shutil

import numpy as np
import pytest

from slotguard.cli import main
from slotguard.report import AUDIT_NOTE, SECTIONS, report_text, write_report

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
    head6 = text[:text.index(HEADINGS[6])]          # section 7 has rung rows of its own
    for r in calib["rungs"]:
        assert sum(ln.startswith(f"| r{r} |") for ln in head6.splitlines()) == 1, r
    betas = sorted({json.loads(str(np.load(f)["meta_json"]))["beta_us"]
                    for f in glob.glob(os.path.join(sim_dir, "blocks", "slotguard-b*_rep0.npz"))})
    assert betas
    for b in betas:
        assert sum(ln.startswith(f"| b{b} |") for ln in head6.splitlines()) == 1, b
    assert "| static |" in text and "largest rung without a miss at D: r" in text
    assert "excluded invalid baseline blocks: none" in text
    meta = json.load(open(os.path.join(sim_dir, "meta.json")))
    sec6 = text[text.index(HEADINGS[5]):text.index(HEADINGS[6])]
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


# ------------------------------------------------------------------ 7. chunk audit detail

def _section7(text):
    return text[text.index(HEADINGS[6]):]


def _metas(run_dir):
    out = []
    for f in sorted(glob.glob(os.path.join(run_dir, "blocks", "*.npz"))):
        with np.load(f) as z:
            out.append(json.loads(str(z["meta_json"])))
    return sorted(out, key=lambda m: m["order"])


def _audit_sums_match_summary(run_dir):
    from slotguard.analysis import _load_run, chunk_audit, summarize_run
    blocks, _, _ = _load_run(run_dir)
    rows = summarize_run(run_dir)
    conds = {r["cond_id"] for r in rows if r["mode"] == "slotguard"}
    assert conds
    for cid in conds:
        aud = chunk_audit([b for b in blocks if b.meta["cond_id"] == cid])
        rs = [r for r in rows if r["cond_id"] == cid]
        for k_a, k_r in (("n", "n_chunks"), ("n_overrun", "n_overrun"),
                         ("n_overrun_cross", "n_overrun_cross")):
            assert sum(x[k_a] for x in aud) == sum(int(r[k_r]) for r in rs), (cid, k_a)


def test_seven_sections_and_the_chunk_audit_detail(sim_dir):
    assert SECTIONS[6] == "7. Chunk audit detail" and len(HEADINGS) == 7
    text = _text(os.path.join(sim_dir, "RESULTS.md"))
    pos = [text.index(h) for h in HEADINGS]
    assert pos == sorted(pos) and text.count(HEADINGS[6]) == 1
    sec7 = _section7(text).splitlines()
    assert sec7[1] == "" and sec7[2] == AUDIT_NOTE
    assert AUDIT_NOTE.startswith("Reported only: no claim and no check uses this section.")
    metas = [m for m in _metas(sim_dir) if m.get("valid")]
    gated = []
    for m in metas:
        if m["mode"] == "slotguard" and m["cond_id"] not in gated:
            gated.append(m["cond_id"])
    caps = [ln for ln in sec7 if ln.split(":")[0] in gated and " block(s), " in ln]
    assert [c.split(":")[0] for c in caps] == gated            # one caption each, in run order
    sec7c = "\n".join(sec7)[("\n".join(sec7)).index("### 7c."):].splitlines()
    rows = [ln for ln in sec7c if ln.startswith("| ") and not ln.startswith("| order")]
    assert len(rows) == len(metas)
    assert "no soak block" in sec7                             # `slotguard sim` has no soak
    _audit_sums_match_summary(sim_dir)


SOAK_CFG = """timing: {block_s: 1, warmup_s: 0.1, reps: 1}
calib: {ran_slots: 4000, chunk_reps: 50, rehearsal_s: 1.0}
modes:
  slotguard: {beta_us: [0, 1000]}
"""


@pytest.fixture(scope="module")
def soak_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("sim_soak")
    cfg = out / "soak.yaml"
    cfg.write_text(SOAK_CFG)
    assert main(["run", "--tenant", "matmul", "--backend", "sim", "--config", str(cfg),
                 "--reps", "1", "--soak-min", "0.02", "--soak-bmax", "--out", str(out)]) == 0
    runs = glob.glob(os.path.join(out, "*-sim"))
    assert len(runs) == 1
    return runs[0]


def test_soak_tables_and_past_budget_column(soak_dir):
    text = _text(os.path.join(soak_dir, "RESULTS.md"))
    sec7 = _section7(text).splitlines()
    soaks = [m["cond_id"] for m in _metas(soak_dir) if m.get("soak")]
    assert soaks[:2] == ["alone-soak", "slotguard-b0-soak"] and len(soaks) == 3
    assert soaks[2].startswith("slotguard-b") and soaks[2].endswith("-soak")
    caps = [ln for ln in sec7 if ln.split(":")[0] in soaks and ": 10 s bins" in ln]
    assert [c.split(":")[0] for c in caps] == soaks
    assert caps[0] == "alone-soak: 10 s bins"
    assert caps[1].startswith("slotguard-b0-soak: 10 s bins; chunk p50 is of rung r")
    # the beta > 0 conditions: a `past budget` column with an integer
    for cid in ("slotguard-b1000", soaks[2]):
        i = next(j for j, ln in enumerate(sec7) if ln.startswith(f"{cid}: ")
                 and " block(s), " in ln)
        head = [c.strip() for c in sec7[i + 2].strip("|").split("|")]
        row = [c.strip() for c in sec7[i + 4].strip("|").split("|")]
        assert int(row[head.index("past budget")]) >= 0
    claims = json.load(open(os.path.join(soak_dir, "claims.json")))
    sec = claims["claims"]["C"]["secondary_beta"]["matmul"]
    assert sec["1000"]["C-i_numbers"]["evaluated_on"] == "soak"
    _audit_sums_match_summary(soak_dir)


def test_chunk_audit_failure_leaves_the_report(soak_dir, tmp_path, monkeypatch):
    import slotguard.analysis as an
    good = _text(write_report([soak_dir], str(tmp_path / "good.md")))

    def boom(blocks):
        raise RuntimeError("no block files")
    monkeypatch.setattr(an, "chunk_audit", boom)
    bad = _text(write_report([soak_dir], str(tmp_path / "bad.md")))
    assert "chunk audit detail skipped: RuntimeError: no block files" in bad
    cut = good.index(HEADINGS[6])
    assert bad[:cut] == good[:cut] and bad.index(HEADINGS[6]) == cut
    assert bad[cut:].splitlines()[2] == "chunk audit detail skipped: RuntimeError: no block files"
