import json
import subprocess
import sys


def test_xproc_child_protocol_cpu(tmp_path):
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text("tenants: {matmul: {n: 128, rungs: [16, 128]}}\n")
    p = subprocess.run([sys.executable, "-m", "slotguard.xproc", "--tenant", "matmul",
                        "--device", "cpu", "--max-chunks", "5", "--config", str(cfgp)],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    lines = p.stdout.strip().splitlines()
    assert lines[0] == "READY"
    out = json.loads(lines[-1])
    assert out["chunks"] == 5 and out["rung"] == 128 and out["elapsed_s"] > 0
    assert set(out) == {"chunks", "elapsed_s", "work_units", "rung"}


def test_parent_side_start_and_stop_cpu(tmp_path):
    from slotguard.config import load_config
    from slotguard.experiment import start_xproc, stop_xproc
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text("tenants: {matmul: {n: 128, rungs: [16, 128]}}\n")
    child = start_xproc(load_config(str(cfgp)), str(cfgp), "cpu")
    import time
    time.sleep(0.5)
    out = stop_xproc(child)
    assert out is not None and out["chunks"] > 0 and out["rung"] == 128
