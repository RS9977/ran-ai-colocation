import json
import signal
import subprocess
import sys
import tempfile
import time

from slotguard.experiment import XprocChild, _LineReader, child_env

KEYS = {"chunks", "elapsed_s", "work_units", "rung", "final"}


def _cfg(tmp_path, n=128):
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text(f"tenants: {{matmul: {{n: {n}, rungs: [16, {n}]}}}}\n")
    return cfgp


def _child(cfgp, *extra):
    return subprocess.run([sys.executable, "-m", "slotguard.xproc", "--tenant", "matmul",
                           "--device", "cpu", "--config", str(cfgp), *extra],
                          capture_output=True, text=True, timeout=120, env=child_env())


def test_xproc_child_protocol_cpu(tmp_path):
    p = _child(_cfg(tmp_path), "--max-chunks", "5")
    assert p.returncode == 0, p.stderr
    lines = p.stdout.strip().splitlines()
    assert lines[0] == "READY"
    out = json.loads(lines[-1])
    assert set(out) == KEYS and out["final"] is True
    assert out["chunks"] == 5 and out["rung"] == 128 and out["elapsed_s"] > 0


def test_xproc_child_writes_progress_lines(tmp_path):
    p = _child(_cfg(tmp_path, 512), "--max-chunks", "300", "--report-s", "0.02")
    assert p.returncode == 0, p.stderr
    lines = p.stdout.strip().splitlines()
    assert lines[0] == "READY"
    objs = [json.loads(ln) for ln in lines[1:]]
    assert all(set(o) == KEYS for o in objs)
    assert objs[-1]["final"] is True and objs[-1]["chunks"] == 300
    assert [o["final"] for o in objs[:-1]] == [False] * (len(objs) - 1) and len(objs) >= 2
    ch = [o["chunks"] for o in objs]
    assert ch == sorted(ch)


def test_parent_side_start_and_stop_cpu(tmp_path):
    from slotguard.config import load_config
    from slotguard.experiment import start_xproc, stop_xproc
    cfgp = _cfg(tmp_path)
    child = start_xproc(load_config(str(cfgp)), str(cfgp), "cpu")
    assert isinstance(child, XprocChild) and child.t_ready_s > 0
    time.sleep(0.5)
    out = stop_xproc(child)
    assert out["outcome"] == "final" and out["alive_at_stop"] is True
    assert out["result"]["chunks"] > 0 and out["result"]["rung"] == 128
    assert out["result"]["final"] is True and out["stop_s"] < 20
    assert not out["killed"] or out["result"] is not None
    assert set(out) >= {"result", "outcome", "alive_at_stop", "returncode", "killed", "stop_s",
                        "n_lines", "stderr_tail"}


def test_child_that_exited_before_the_stop(tmp_path):
    from slotguard.config import load_config
    from slotguard.experiment import start_xproc, stop_xproc
    cfgp = _cfg(tmp_path)
    child = start_xproc(load_config(str(cfgp)), str(cfgp), "cpu",
                        extra_args=("--max-chunks", "1"))
    child.proc.wait(timeout=60)
    out = stop_xproc(child)
    assert out["outcome"] == "exited_early" and out["alive_at_stop"] is False
    assert out["returncode"] == 0 and out["result"]["chunks"] == 1


def _fake(code: str) -> XprocChild:
    err = tempfile.TemporaryFile()
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=err)
    child = XprocChild(proc=proc, reader=_LineReader(proc.stdout.fileno()), stderr=err)
    line = child.reader.next_line(time.monotonic() + 30)
    assert line == b"READY", line
    return child


PROGRESS = {"chunks": 7, "elapsed_s": 1.0, "work_units": 7.0, "rung": 2048, "final": False}


def test_child_that_ignores_sigterm_keeps_its_progress_result():
    from slotguard.experiment import stop_xproc
    child = _fake("import json, signal, time\n"
                  "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                  "print('READY', flush=True)\n"
                  f"print(json.dumps({PROGRESS!r}), flush=True)\n"
                  "time.sleep(60)\n")
    t = time.monotonic()
    out = stop_xproc(child, timeout_s=1)
    assert time.monotonic() - t < 8
    assert out["outcome"] == "progress" and out["killed"] is True
    assert out["result"] == PROGRESS and out["alive_at_stop"] is True


def test_final_line_behind_many_buffered_progress_lines():
    from slotguard.experiment import stop_xproc
    final = dict(PROGRESS, chunks=500, final=True)
    child = _fake("import json, sys, time\n"
                  "print('READY', flush=True)\n"
                  f"p = {PROGRESS!r}\n"
                  "sys.stdout.write(''.join(json.dumps(dict(p, chunks=i)) + '\\n' "
                  "for i in range(500)))\n"
                  f"sys.stdout.write(json.dumps({final!r}) + '\\n')\n"
                  "sys.stdout.flush()\n"
                  "time.sleep(60)\n")
    time.sleep(0.5)
    out = stop_xproc(child)
    assert out["outcome"] == "final" and out["result"] == final and out["n_lines"] == 501


def test_child_that_dies_after_ready_leaves_its_stderr():
    from slotguard.experiment import stop_xproc
    child = _fake("print('READY', flush=True)\n"
                  "raise ZeroDivisionError('child failed')\n")
    child.proc.wait(timeout=30)
    out = stop_xproc(child)
    assert out["outcome"] == "exited_early" and out["result"] is None
    assert out["returncode"] == 1 and "ZeroDivisionError" in out["stderr_tail"]


def test_sigint_gives_the_final_line(tmp_path):
    from slotguard.config import load_config
    from slotguard.experiment import kill_xproc, start_xproc
    cfgp = _cfg(tmp_path)
    child = start_xproc(load_config(str(cfgp)), str(cfgp), "cpu")
    time.sleep(0.3)
    child.proc.send_signal(signal.SIGINT)
    last = None
    deadline = time.monotonic() + 20
    while True:
        ln = child.reader.next_line(deadline)
        if ln is None:
            break
        last = json.loads(ln)
        if last["final"]:
            break
    assert last is not None and last["final"] is True and last["chunks"] > 0
    assert child.proc.wait(timeout=20) == 0
    kill_xproc(child)


def test_orphaned_child_stops_and_writes_its_final_line(tmp_path):
    # an intermediate parent starts the child and exits; the child notices at its next progress
    # tick and stops instead of free-running for ever
    cfgp = _cfg(tmp_path)
    out = tmp_path / "child.out"
    code = ("import os, subprocess, sys, time\n"
            f"f = open({str(out)!r}, 'w')\n"
            "p = subprocess.Popen([sys.executable, '-m', 'slotguard.xproc', '--device', 'cpu',"
            f" '--config', {str(cfgp)!r}, '--report-s', '0.05'], stdout=f,"
            " stderr=subprocess.DEVNULL)\n"
            "t = time.monotonic() + 60\n"
            f"while 'READY' not in open({str(out)!r}).read() and time.monotonic() < t:\n"
            "    time.sleep(0.05)\n"
            "print(p.pid, flush=True)\n"
            "os._exit(0)\n")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=90,
                       env=child_env())
    pid = int(p.stdout.strip())
    deadline = time.monotonic() + 30
    final = None
    while time.monotonic() < deadline and final is None:
        lines = out.read_text().splitlines()
        objs = [json.loads(ln) for ln in lines[1:] if ln.startswith("{")]
        final = next((o for o in objs if o["final"]), None)
        time.sleep(0.1)
    assert pid > 0 and final is not None and final["chunks"] > 0


def test_child_env_replaces_the_intel_threading_layer(monkeypatch):
    # mkl-service exports MKL_THREADING_LAYER=INTEL when an MKL NumPy is imported; a child that
    # imports torch first then aborts ("incompatible with libgomp.so.1")
    monkeypatch.setenv("MKL_THREADING_LAYER", "INTEL")
    assert child_env()["MKL_THREADING_LAYER"] == "GNU"
    monkeypatch.delenv("MKL_THREADING_LAYER")
    assert child_env()["MKL_THREADING_LAYER"] == "GNU"
    monkeypatch.setenv("MKL_THREADING_LAYER", "SEQUENTIAL")
    env = child_env()
    assert env["MKL_THREADING_LAYER"] == "SEQUENTIAL" and env is not __import__("os").environ
    assert env["PATH"] == __import__("os").environ["PATH"]


def test_children_survive_an_intel_layer_in_the_parent_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MKL_THREADING_LAYER", "INTEL")
    p = subprocess.run([sys.executable, "-c", "import torch, numpy; print('OK')"],
                       capture_output=True, text=True, timeout=120, env=child_env())
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-500:]
