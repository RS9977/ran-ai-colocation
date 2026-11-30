"""GPU smoke tests (DESIGN 7.5, guide 5.4). Run on the GPU machine with: pytest -m gpu"""
import json
import subprocess
import sys

import numpy as np
import pytest

from slotguard.experiment import child_env

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")]


@pytest.fixture(scope="module")
def session():
    from slotguard.config import load_config
    from slotguard.experiment import make_session
    cfg = load_config(None)
    return make_session(cfg, "matmul", "torch")


def test_graph_checksum_matches_eager():
    from slotguard.ran import build_ran, checksum
    r = build_ran("M")
    r.graphs[0].replay()
    torch.cuda.synchronize()
    g = checksum(r.out[0])
    r.run_eager(0)
    torch.cuda.synchronize()
    assert g == pytest.approx(checksum(r.out[0]), rel=1e-4)


def test_alone_block_smallest_preset_keeps_up(session):
    from slotguard.dispatcher import run_block
    from slotguard.policy import NoAI
    # The smallest preset at T = 2 ms: no calibration yet, so only "it keeps up" is asserted
    # (preset M measured about 570 us of GPU time on the target laptop: more than a 500 us period).
    session.use_preset("XXS")
    with session.region():
        log = run_block(session.backend_for(False), session.clock, NoAI(), n_slots=2000,
                        period_ns=2_000_000)
    R = (log.s_done_ns - log.s_release_ns) / 1000.0
    assert log.completed and not log.s_dropped.any() and (log.s_done_ns >= 0).all()
    assert 10 <= np.median(R) <= 2000


@pytest.mark.parametrize("tenant", ["matmul", "mlp", "memcpy"])
def test_tenant_verify_after_slotguard_block(tenant, tmp_path):
    import gc

    from slotguard.calibrate import calibrate
    gc.collect()                    # drop the previous parametrisation's session and graphs
    torch.cuda.empty_cache()
    from slotguard.config import load_config
    from slotguard.experiment import Condition, make_session, run_block_condition
    s = make_session(load_config(None), tenant, "torch")
    calib = calibrate(s, short=True)
    meta = run_block_condition(s, calib, Condition("slotguard-b0", "slotguard", beta_us=0,
                                                   use_prio=True), 0, str(tmp_path), seconds=2,
                               order=0)
    assert meta["verify"]["ok"], meta


def test_probe_completes(tmp_path):
    p = subprocess.run([sys.executable, "-m", "slotguard", "probe", "--out",
                        str(tmp_path / "c.json")], capture_output=True, text=True, timeout=600,
                       env=child_env())
    assert p.returncode in (0, 2), p.stderr
    assert "RESULT:" in p.stdout


def test_xproc_child_starts():
    p = subprocess.Popen([sys.executable, "-m", "slotguard.xproc", "--tenant", "matmul",
                          "--max-chunks", "20"], stdout=subprocess.PIPE, text=True,
                         env=child_env())
    out, _ = p.communicate(timeout=120)
    lines = out.strip().splitlines()
    assert lines[0] == "READY" and json.loads(lines[-1])["chunks"] >= 20
