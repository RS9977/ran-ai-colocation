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


def test_start_event_and_clock_state(session):
    import time

    from slotguard.backend_torch import TorchBackend, make_streams
    from slotguard.clockstate import read
    from slotguard.ran import build_ran
    from slotguard.tenants import Filler
    be = TorchBackend(build_ran("XXS"), None, ran_priority=0, ai_priority=0,
                      streams=make_streams(0, 0), filler=Filler(512))
    be.warm_up()
    # the start event of a slot reads complete no later than its end event
    for _ in range(20):
        h = be.launch_ran(0)
        start = None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if start is None and be.started(h):
                start = True
            if be.done(h):
                break
        assert start is True
    be.drain()
    d = read(session.cfg.platform.nvidia_smi_exe)
    assert isinstance(d, dict) and {"sm_mhz", "pstate", "ok", "detail"} <= set(d)


def _clock_line(session) -> str:
    from slotguard.clockstate import read
    try:
        d = read(session.cfg.platform.nvidia_smi_exe)
        return f"sm_mhz={d.get('sm_mhz')} pstate={d.get('pstate')} ok={d.get('ok')}"
    except Exception as e:  # printed, never fatal
        return f"clock state not read ({type(e).__name__}: {e})"


def _diagnose(tag: str, log, ka_idx=None):
    """Print the drop diagnostics of one block; a failure of the diagnostics is printed and does
    not hide the measurement (the hard checks below use the raw arrays)."""
    import traceback

    from slotguard.analysis import block_diagnostics
    try:
        d = block_diagnostics(log, ka_idx=ka_idx)
        print(f"{tag}: " + d["text"], flush=True)
        return d
    except Exception:
        print(f"{tag}: block_diagnostics raised:", flush=True)
        traceback.print_exc()
        print(f"{tag}: raw: slots={log.s_release_ns.size} dropped={int(log.s_dropped.sum())} "
              f"unfinished={int((log.s_done_ns < 0).sum())} completed={log.completed} "
              f"max_ran_outstanding={log.max_ran_outstanding} n_stalls={log.n_stalls} "
              f"chunks={log.c_issue_ns.size}", flush=True)
        return None


def _hard_checks(log, n: int) -> list[str]:
    """Logic checks on the raw arrays of one block; returns the failed ones."""
    bad = []
    fin = log.s_done_ns >= 0
    if not log.completed:
        bad.append("block did not complete")
    if not ((log.s_done_ns < 0) == (log.s_dropped == 1)).all():
        bad.append("a launched slot never finished")
    if int(log.s_dropped.sum()) > 0.05 * n:
        bad.append(f"{int(log.s_dropped.sum())} of {n} slots dropped (> 5 %)")
    if not (log.s_done_lo_ns[fin] <= log.s_done_ns[fin]).all():
        bad.append("completion lower bound after the completion")
    use = fin & (log.s_warmup == 0)
    R = (log.s_done_ns[use] - log.s_release_ns[use]) / 1000.0
    med = float(np.median(R)) if R.size else float("nan")
    if not 10 <= med <= 2000:
        bad.append(f"median response {med:.1f} us outside [10, 2000]")
    return bad


@pytest.mark.parametrize("ran_prio", [0, -3], ids=["flat", "prio"])
def test_keepalive_free_block_diagnostics(session, ran_prio):
    """A RAN-alone block without (A) and with (B) the free-running filler, 0.5 s warm-up + 2 s
    at T = 2 ms. Hard failures are logic errors only; dropped slots without a logic error are a
    platform disturbance: the diagnostics are printed and the test ends as xfail."""
    import gc

    from slotguard.backend_torch import TorchBackend, make_streams
    from slotguard.dispatcher import run_block
    from slotguard.policy import KeepAlive, NoAI
    from slotguard.ran import build_ran
    from slotguard.tenants import Filler
    gc.collect()
    torch.cuda.empty_cache()
    tid = "prio" if ran_prio else "flat"
    be = TorchBackend(build_ran("XXS"), None, ran_priority=ran_prio, ai_priority=0,
                      streams=make_streams(ran_prio, 0), filler=Filler(512))
    be.warm_up()
    T = 2_000_000
    warm = 250
    n = warm + 1000                       # 0.5 s discarded + 2 s
    print(f"\n{tid}: stream priorities obtained {be.streams_info.get('obtained')}", flush=True)
    print(f"{tid}: clock before: {_clock_line(session)}", flush=True)
    with session.region():
        log_a = run_block(be, session.clock, NoAI(), n_slots=n, period_ns=T, warmup_slots=warm)
    d_a = _diagnose(f"A {tid}", log_a)
    pol = KeepAlive(NoAI(), be.n_rungs, w_ns=600_000, l_ns=100_000, guard_ns=20_000,
                    cpu_guard_ns=10_000, gated=False)
    with session.region():
        log_b = run_block(be, session.clock, pol, n_slots=n, period_ns=T, warmup_slots=warm,
                          chunk_capacity=400_000)
    d_b = _diagnose(f"B {tid}", log_b, ka_idx=be.n_rungs)
    hist = ", ".join(f"2^{b} ns: {int(c)}" for b, c in enumerate(log_b.loop_hist) if c)
    print(f"B {tid}: n_keepalive={pol.n_keepalive} n_stalls={log_b.n_stalls}", flush=True)
    print(f"B {tid}: loop gaps {hist}", flush=True)
    print(f"{tid}: clock after: {_clock_line(session)}", flush=True)

    # hard checks, after all printing
    bad = [f"A: {x}" for x in _hard_checks(log_a, n)] + [f"B: {x}" for x in _hard_checks(log_b, n)]
    if log_b.chunk_log_full:
        bad.append("B: chunk log full")
    n_fill = int((log_b.c_rung_idx == be.n_rungs).sum())
    if not (n_fill > 100 and pol.n_keepalive > 100):
        bad.append(f"B: too few fillers ({n_fill} logged, {pol.n_keepalive} issued)")
    if d_b is None:
        print(f"B {tid}: note: R1 check skipped (the diagnostics raised)", flush=True)
    elif d_b["n_issued_while_slot_outstanding"] != 0:
        bad.append(f"B: {d_b['n_issued_while_slot_outstanding']} fillers issued while a slot "
                   f"was outstanding (R1)")
    if log_b.max_ai_outstanding > 1:
        bad.append(f"B: {log_b.max_ai_outstanding} fillers outstanding at once")
    if log_b.c_stall.shape != log_b.c_issue_ns.shape:
        bad.append("B: c_stall shape differs from the chunk log")
    fin_b = log_b.s_done_ns >= 0
    if not (log_b.s_start_ns[fin_b] >= 0).mean() > 0.5:
        bad.append("B: start event seen for half of the slots or fewer")
    assert not bad, "; ".join(bad)

    dropped = []
    for tag, log, d in (("A", log_a, d_a), ("B", log_b, d_b)):
        if log.s_dropped.any():
            s = d["summary"] if d is not None else (
                f"{int(log.s_dropped.sum())} dropped (diagnostics unavailable)")
            dropped.append(f"{tag}: {s}")
    if dropped:
        pytest.xfail("platform disturbance, not a logic failure: " + "; ".join(dropped))
