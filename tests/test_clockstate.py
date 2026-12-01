import json

from slotguard import clockstate as cs

LINE = "1290, 2100, 6000, P2, 21.53, 64, 45\n"


def runner(answers):
    """Fake `run`: answers by the --query-gpu argument; records the calls."""
    calls = []

    def run(cmd, timeout):
        calls.append(cmd)
        q = next(a for a in cmd if a.startswith("--query-gpu="))[len("--query-gpu="):]
        rc_out = answers.get(q, answers.get("*", (0, "")))
        return rc_out
    run.calls = calls
    return run


def test_parse_normal_line_and_not_available_fields():
    d = cs.parse(LINE)
    assert d == {"sm_mhz": 1290.0, "sm_max_mhz": 2100.0, "mem_mhz": 6000.0, "pstate": "P2",
                 "power_w": 21.53, "temp_c": 64.0, "util_pct": 45.0}
    d = cs.parse("210, 2100, 405, P5, [N/A], 64, [Not Supported]")
    assert d["power_w"] is None and d["util_pct"] is None and d["sm_mhz"] == 210.0
    assert all(v is None for v in cs.parse("1, 2").values())         # wrong field count


def test_read_combined_call():
    run = runner({",".join(cs.FIELDS): (0, LINE + "999, 1, 1, P8, 1, 1, 1\n")})   # first GPU
    d = cs.read("smi.exe", run=run)
    assert d["ok"] is True and d["sm_mhz"] == 1290.0 and d["pstate"] == "P2"
    assert len(run.calls) == 1 and run.calls[0][0] == "smi.exe"
    assert "--format=csv,noheader,nounits" in run.calls[0]


def test_read_falls_back_to_one_field_at_a_time():
    answers = {",".join(cs.FIELDS): (6, "Field \"clocks.max.sm\" is not a valid field"),
               "clocks.sm": (0, "1290\n"), "clocks.max.sm": (6, "not valid"),
               "clocks.mem": (0, "6000\n"), "pstate": (0, "P2\n"), "power.draw": (0, "[N/A]\n"),
               "temperature.gpu": (0, "64\n"), "utilization.gpu": (0, "45\n")}
    run = runner(answers)
    d = cs.read("smi.exe", run=run)
    assert len(run.calls) == 1 + len(cs.FIELDS)
    assert d["ok"] is True and d["sm_mhz"] == 1290.0 and d["sm_max_mhz"] is None
    assert d["power_w"] is None and d["temp_c"] == 64.0
    assert "clocks.max.sm" in d["detail"] and "power.draw" in d["detail"]


def test_read_unreachable_never_raises():
    d = cs.read("smi.exe", run=lambda cmd, timeout: (-1, "No such file or directory"))
    assert d["ok"] is False and all(d[k] is None for k in cs.KEYS)
    assert "not reachable" in d["detail"]
    d = cs.read("/nonexistent/nvidia-smi.exe")                # the real runner
    assert d["ok"] is False and d["sm_mhz"] is None


def test_fmt():
    d = dict(cs.parse("210, 2100, 405, P5, 5.54, 64, 0"), ok=True, detail="")
    assert cs.fmt(d) == "SM clock 210 MHz (max 2100), P5, 5.5 W, 64 C"
    assert cs.fmt({"ok": False, "detail": "x not reachable"}) == \
        "clock state not readable (x not reachable)"
    assert cs.fmt(None).startswith("clock state not readable")


def test_summarize():
    s = cs.summarize([{"sm_mhz": 1000.0, "pstate": "P2", "power_w": 20.0, "temp_c": 60.0},
                      {"sm_mhz": 1400.0, "pstate": "P0", "power_w": 30.0, "temp_c": 66.0},
                      {"sm_mhz": None, "pstate": "P2", "power_w": None, "temp_c": None}])
    assert s == {"n": 3, "sm_mhz_p50": 1200.0, "sm_mhz_min": 1000.0, "sm_mhz_max": 1400.0,
                 "pstates": ["P0", "P2"], "power_w_p50": 25.0, "temp_c_max": 66.0}
    e = cs.summarize([])
    assert e["n"] == 0 and e["sm_mhz_p50"] is None and e["pstates"] == []
    assert cs.fmt_summary(e) == ("clock not readable (0 of 0 samples; the sampler does not "
                                 "answer while the GPU is saturated)")
    none = cs.summarize([{"sm_mhz": None, "pstate": None, "power_w": None, "temp_c": None}] * 3)
    assert cs.fmt_summary(none).startswith("clock not readable (0 of 3 samples;")
    assert cs.fmt_summary(s) == "SM 1200 MHz P0/P2, 25.0 W, 66 C"


def test_sampler_main_prints_n_json_lines(capsys):
    run = runner({"*": (0, LINE)})
    slept = []
    assert cs.main(["--exe", "smi.exe", "--n", "3", "--interval", "0.1"], run=run,
                   sleep=slept.append) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3 and slept == [0.1, 0.1]
    rows = [json.loads(x) for x in lines]
    assert all(r["sm_mhz"] == 1290.0 and r["ok"] for r in rows)
    assert rows[0]["t"] <= rows[1]["t"] <= rows[2]["t"]


def test_sampler_child_is_bounded_and_collected():
    # the real child process with an unreachable executable: N lines, then it exits
    p = cs.start_sampler("/nonexistent/nvidia-smi.exe", 2, 0.01)
    got = cs.collect(p, timeout=60)
    assert len(got) == 2 and all(g["ok"] is False for g in got) and p.returncode == 0


def test_no_numpy_or_torch_in_the_sampler(tmp_path):
    import subprocess
    import sys
    code = ("import sys, slotguard.clockstate\n"
            "assert 'numpy' not in sys.modules and 'torch' not in sys.modules\nprint('OK')\n")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=str(tmp_path), timeout=60)
    assert "OK" in p.stdout, p.stderr
