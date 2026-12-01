"""GPU clock state through the Windows-side nvidia-smi.exe: SM clock, P-state, power, temperature.

A one-shot `read`, a formatter, and a sampler child process that is bounded by a sample count (it
can never be left running). Reading only: nothing here changes a clock or a power limit. No torch
and no numpy import (the sampler child stays small).

    python -m slotguard.clockstate --exe PATH --n N --interval S [--avoid-core C]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

FIELDS = ("clocks.sm", "clocks.max.sm", "clocks.mem", "pstate", "power.draw",
          "temperature.gpu", "utilization.gpu")
KEYS = ("sm_mhz", "sm_max_mhz", "mem_mhz", "pstate", "power_w", "temp_c", "util_pct")
TIMEOUT_S = 10


def _run(cmd, timeout):
    """(returncode, stdout); -1 when the executable cannot be run or times out."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
        return p.returncode, p.stdout
    except (OSError, subprocess.SubprocessError) as e:
        return -1, str(e)


def _value(key: str, text: str):
    v = text.strip()
    if not v or v.startswith("[") or v.upper() in ("N/A", "NA"):
        return None
    if key == "pstate":
        return v
    try:
        return float(v)
    except ValueError:
        return None


def parse(line: str) -> dict:
    """One CSV line of the combined query (noheader, nounits) -> values by key (None if absent)."""
    parts = [p for p in line.strip().split(",")]
    out = {k: None for k in KEYS}
    if len(parts) != len(KEYS):
        return out
    for k, p in zip(KEYS, parts):
        out[k] = _value(k, p)
    return out


def _empty(detail: str) -> dict:
    d = {k: None for k in KEYS}
    d.update(ok=False, detail=detail)
    return d


def _first_line(out: str) -> str:
    lines = [ln for ln in (out or "").splitlines() if ln.strip()]
    return lines[0] if lines else ""


def read(exe: str, run=_run) -> dict:
    """One reading. Never raises: an unreachable executable gives ok = False and all None."""
    q = ["--format=csv,noheader,nounits"]
    rc, out = run([exe, "--query-gpu=" + ",".join(FIELDS)] + q, TIMEOUT_S)
    if rc == -1:
        return _empty(f"{exe} not reachable: {str(out).strip()[-200:]}")
    line = _first_line(out)
    if rc == 0 and len(line.split(",")) == len(KEYS):
        d = parse(line)
        ok = any(d[k] is not None for k in KEYS)
        d.update(ok=ok, detail="" if ok else "every field reported as not available")
        return d
    # the combined call failed (an unknown field fails the whole query): one field at a time
    d = {k: None for k in KEYS}
    bad = []
    for f, k in zip(FIELDS, KEYS):
        rc1, out1 = run([exe, "--query-gpu=" + f] + q, TIMEOUT_S)
        if rc1 == 0:
            d[k] = _value(k, _first_line(out1))
        if d[k] is None:
            bad.append(f)
    ok = any(d[k] is not None for k in KEYS)
    d.update(ok=ok, detail=("not readable: " + ", ".join(bad)) if bad else "")
    return d


def fmt(d: dict | None) -> str:
    if not d or not d.get("ok"):
        why = (d or {}).get("detail") or "no reading"
        return f"clock state not readable ({why})"
    parts = []
    if d.get("sm_mhz") is not None:
        s = f"SM clock {d['sm_mhz']:.0f} MHz"
        if d.get("sm_max_mhz") is not None:
            s += f" (max {d['sm_max_mhz']:.0f})"
        parts.append(s)
    if d.get("pstate") is not None:
        parts.append(str(d["pstate"]))
    if d.get("power_w") is not None:
        parts.append(f"{d['power_w']:.1f} W")
    if d.get("temp_c") is not None:
        parts.append(f"{d['temp_c']:.0f} C")
    return ", ".join(parts) if parts else "clock state not readable (no values)"


def summarize(samples: list) -> dict:
    """Pure: summary of sampler readings (None where nothing was readable)."""
    def vals(k):
        return [s[k] for s in samples if isinstance(s, dict) and s.get(k) is not None]
    sm, pw, tc = vals("sm_mhz"), vals("power_w"), vals("temp_c")
    return {"n": len(samples),
            "sm_mhz_p50": statistics.median(sm) if sm else None,
            "sm_mhz_min": min(sm) if sm else None,
            "sm_mhz_max": max(sm) if sm else None,
            "pstates": sorted(set(vals("pstate"))),
            "power_w_p50": statistics.median(pw) if pw else None,
            "temp_c_max": max(tc) if tc else None}


def fmt_summary(s: dict | None) -> str:
    if not s or s.get("sm_mhz_p50") is None:
        n = int((s or {}).get("n") or 0)
        return (f"clock not readable (0 of {n} samples; the sampler does not answer while the GPU "
                f"is saturated)")
    out = f"SM {s['sm_mhz_p50']:.0f} MHz"
    if s.get("pstates"):
        out += " " + "/".join(s["pstates"])
    if s.get("power_w_p50") is not None:
        out += f", {s['power_w_p50']:.1f} W"
    if s.get("temp_c_max") is not None:
        out += f", {s['temp_c_max']:.0f} C"
    return out


# ----------------------------------------------------------------------------- sampler child

def start_sampler(exe: str, n: int, interval_s: float, avoid_core: int | None = None):
    cmd = [sys.executable, "-m", "slotguard.clockstate", "--exe", exe, "--n", str(int(n)),
           "--interval", str(float(interval_s))]
    if avoid_core is not None:
        cmd += ["--avoid-core", str(int(avoid_core))]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)


def collect(p, timeout: float) -> list:
    """Wait for the sampler (kill it on timeout) and return its readings."""
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        out, _ = p.communicate()
    res = []
    for line in (out or "").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                res.append(json.loads(line))
            except ValueError:
                pass
    return res


def main(argv=None, run=_run, sleep=time.sleep) -> int:
    ap = argparse.ArgumentParser(prog="python -m slotguard.clockstate",
                                 description="bounded GPU clock-state sampler (read only)")
    ap.add_argument("--exe", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--interval", type=float, default=0.25)
    ap.add_argument("--avoid-core", type=int)
    a = ap.parse_args(argv)
    if a.avoid_core is not None and hasattr(os, "sched_setaffinity"):
        try:
            aff = os.sched_getaffinity(0) - {a.avoid_core}
            if aff:
                os.sched_setaffinity(0, aff)
        except OSError:
            pass
    for i in range(max(0, a.n)):
        t1 = time.monotonic()
        d = read(a.exe, run=run)
        d["t"] = (t1 + time.monotonic()) / 2.0      # system-wide monotonic clock (Linux)
        print(json.dumps(d), flush=True)
        if i + 1 < a.n:
            sleep(a.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
