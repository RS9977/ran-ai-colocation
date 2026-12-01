"""Command-line entry point. Heavy modules are imported inside the command functions."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

from .config import RAN_PRESETS, TENANT_NAMES, load_config
from .errors import BadInput, GpuUnavailable, SlotguardError

BACKENDS = ("torch", "sim", "cpu")
TENANTS = list(TENANT_NAMES)


def _add_backend(p):
    p.add_argument("--backend", choices=BACKENDS, default="torch", help=argparse.SUPPRESS)


def _add_keepalive(p):
    p.add_argument("--keepalive", action="store_true",
                   help="opt-in: a free-running filler kernel keeps the GPU busy whenever no "
                        "slot and no AI chunk is running (changes the experiment; stated in every "
                        "output)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="slotguard", description="Bounded-blocking admission of AI "
                                 "work next to a periodic hard-deadline GPU workload.")
    ap.add_argument("--debug", action="store_true", help="show full tracebacks")
    sub = ap.add_subparsers(dest="cmd", required=True)
    # --debug is accepted before or after the command. SUPPRESS: a subparser default must not
    # overwrite a --debug given before the command.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--debug", action="store_true", default=argparse.SUPPRESS,
                        help="show full tracebacks")

    p = sub.add_parser("probe", parents=[common],
                       help="capability and timing checks P1 to P10")
    p.add_argument("--config")
    p.add_argument("--out", default="capabilities.json")
    p.add_argument("--greenctx", action="store_true", help="also run the green-context probe (P9)")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("calibrate", parents=[common],
                       help="measure the execution-time bounds")
    p.add_argument("--config")
    p.add_argument("--tenant", choices=TENANTS, default="matmul")
    p.add_argument("--short", action="store_true")
    p.add_argument("--out", default="calib.json")
    p.add_argument("--dry-run", action="store_true")
    _add_keepalive(p)
    _add_backend(p)
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("demo", parents=[common],
                       help="matmul, 10 s blocks, 1 repetition, demo.png")
    p.add_argument("--config")
    p.add_argument("--out", default="runs")
    p.add_argument("--dry-run", action="store_true")
    _add_keepalive(p)
    _add_backend(p)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("run", parents=[common],
                       help="one full session for one tenant")
    p.add_argument("--config")
    p.add_argument("--tenant", choices=TENANTS, required=True)
    p.add_argument("--modes", nargs="+")
    p.add_argument("--reps", type=int)
    p.add_argument("--no-soak", action="store_true")
    p.add_argument("--soak-min", type=float)
    p.add_argument("--soak-bmax", action="store_true")
    p.add_argument("--calib")
    p.add_argument("--out", default="runs")
    p.add_argument("--dry-run", action="store_true")
    _add_keepalive(p)
    _add_backend(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("analyze", parents=[common],
                       help="summary.csv and claims.json per run; combined in --out")
    p.add_argument("runs", nargs="+", metavar="RUN")
    p.add_argument("--out")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("report", parents=[common],
                       help="RESULTS.md per run (several runs: one file, needs --out)")
    p.add_argument("runs", nargs="+", metavar="RUN")
    p.add_argument("--out", metavar="FILE")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("plot", parents=[common],
                       help="the six figures per run")
    p.add_argument("runs", nargs="+", metavar="RUN")
    p.add_argument("--out")
    p.set_defaults(func=cmd_plot)

    p = sub.add_parser("sim", parents=[common],
                       help="CPU-only: the condition matrix on the simulated backend")
    p.add_argument("--config")
    p.add_argument("--out", default="runs")
    p.set_defaults(func=cmd_sim)
    return ap


# ----------------------------------------------------------------------------- helpers

def _nominal_calib(cfg) -> dict:
    t = cfg.timing
    rungs = getattr(cfg.tenants, "matmul").rungs
    return {"beta_max_us": t.deadline_us - 0.5 * t.period_us, "rungs": rungs,
            "w_hat_us": [1.0] * len(rungs), "timing": {"period_us": t.period_us}}


def _keepalive_line(cfg, src: str = "") -> str:
    on = "ON (free-running filler)" if cfg.platform.keepalive.enabled else "OFF"
    return f"keep-alive: {on}{src}"


def _apply_keepalive(cfg, a) -> None:
    if getattr(a, "keepalive", False):
        cfg.platform.keepalive.enabled = True


def _print_plan(cfg, tenant, *, demo, modes=None, reps=None, no_soak=False, soak_min=None,
                soak_bmax=False, calib_path=None, short=False):
    import yaml

    from .experiment import block_plan, condition_matrix, estimate_wall_time, load_calib
    print("resolved config:")
    print(yaml.safe_dump(cfg.to_dict(), sort_keys=False, default_flow_style=None).rstrip())
    print(_keepalive_line(cfg, " (from the calibration file)" if calib_path else ""))
    if calib_path:
        calib, src = load_calib(calib_path), f"from {calib_path}"
    else:
        calib, src = _nominal_calib(cfg), "nominal (beta_max = D - T/2 until calibrated)"
    c = cfg.copy()
    if demo:
        c.timing.block_s = 10
    conds = condition_matrix(c, calib, tenant, demo=demo, modes=modes)
    n_reps = 1 if demo else (reps or cfg.timing.reps)
    smin = 0 if (no_soak or demo) else (soak_min if soak_min is not None else cfg.timing.soak_min)
    plan = block_plan(c, conds, reps=n_reps, soak_min=smin, soak_bmax=soak_bmax, seed=cfg.seed)
    per_rep = sum(1 for pb in plan if pb.rep == 0 and not pb.cond.soak)
    print(f"plan for tenant {tenant} (beta values {src}): {len(plan)} blocks, "
          f"{per_rep} per repetition x {n_reps}, "
          f"{sum(1 for pb in plan if pb.cond.soak)} soak")
    for pb in plan:
        print(f"  {pb.order + 1:>3}  rep{pb.rep}  {pb.cond.cond_id:<24} {pb.seconds:>7.0f} s  "
              f"blocks/{pb.file}")
    cal_s = 0.0 if calib_path else _calib_seconds(cfg, tenant, short)
    total = estimate_wall_time(plan, c) + cal_s
    print(f"estimated wall time: {total / 60:.1f} min (calibration {cal_s / 60:.1f} min)")


def _calib_seconds(cfg, tenant, short) -> float:
    c = cfg.calib
    slots, reps, reh = (20000, 500, 10) if short else (c.ran_slots, c.chunk_reps, c.rehearsal_s)
    n_presets = len(RAN_PRESETS) if cfg.ran.preset == "auto" else 1     # upper limit
    alone = n_presets * (slots * cfg.timing.period_us / 1e6 + cfg.timing.warmup_s)
    rungs = len(getattr(cfg.tenants, tenant).rungs) * 2.0
    return alone + rungs + reh + cfg.timing.warmup_s + 30


def _session(cfg, tenant, backend):
    from .experiment import make_session, sim_config
    if backend == "sim":
        cfg = sim_config(cfg)
    return make_session(cfg, tenant, backend)


# ----------------------------------------------------------------------------- commands

def cmd_probe(a) -> int:
    try:
        from .probe import run_probe
    except ImportError as e:
        raise GpuUnavailable(f"PyTorch is not installed ({e}). Install a CUDA build of PyTorch "
                             f"on the GPU machine. You can still run: pytest -m \"not gpu\"; "
                             f"slotguard sim.") from None
    return run_probe(a.out, a.greenctx, a.dry_run, config=a.config)


def cmd_calibrate(a) -> int:
    cfg = load_config(a.config)
    _apply_keepalive(cfg, a)
    if a.dry_run:
        import yaml
        print(yaml.safe_dump(cfg.to_dict(), sort_keys=False, default_flow_style=None).rstrip())
        print(_keepalive_line(cfg))
        presets = list(RAN_PRESETS) if cfg.ran.preset == "auto" else [cfg.ran.preset]
        c = cfg.calib
        slots, reps, reh = (20000, 500, 10) if a.short else (c.ran_slots, c.chunk_reps,
                                                             c.rehearsal_s)
        print(f"calibration plan: presets {presets} (smallest first, until one does not "
              f"qualify) x {slots} alone slots; "
              f"{len(getattr(cfg.tenants, a.tenant).rungs)} rungs x up to {reps} chunks; "
              f"rehearsal {reh} s; estimated {_calib_seconds(cfg, a.tenant, a.short) / 60:.1f} min")
        return 0
    from .calibrate import calibrate
    from .experiment import _write_json
    s = _session(cfg, a.tenant, a.backend)
    calib = calibrate(s, short=a.short)
    _write_json(a.out, calib)
    print(f"written {a.out}")
    return 0


def cmd_demo(a) -> int:
    cfg = load_config(a.config)
    _apply_keepalive(cfg, a)
    cfg.timing.block_s = 10
    if a.dry_run:
        _print_plan(cfg, "matmul", demo=True, short=True)
        return 0
    from .experiment import run_session
    s = _session(cfg, "matmul", a.backend)
    rd = run_session(s, out_root=a.out, demo=True, config_path=a.config, argv=sys.argv)
    print(f"run directory: {rd}")
    return 0


def cmd_run(a) -> int:
    cfg = load_config(a.config)
    if a.modes:
        known = {"alone", "ai_alone", "naive", "naive_xproc", "prio", "chunk", "chunk_prio",
                 "static_tdm", "slotguard", "slotguard_auto"}
        bad = [m for m in a.modes if m not in known]
        if bad:
            raise BadInput(f"unknown mode(s) {bad}; known: {sorted(known)}")
    _apply_keepalive(cfg, a)
    if a.calib:
        # a run uses the keep-alive setting of its calibration (a file without the key: off)
        from .experiment import check_keepalive_mode, load_calib
        calib = load_calib(a.calib)
        check_keepalive_mode(calib)
        ka = calib.get("keepalive") or {"enabled": False}
        if a.keepalive and not ka.get("enabled"):
            raise BadInput(f"--keepalive given but {a.calib} was calibrated without keep-alive: "
                           f"recalibrate with --keepalive")
        k = cfg.platform.keepalive
        k.enabled = bool(ka.get("enabled"))
        if k.enabled:
            k.size = int(ka.get("size", k.size))
            k.min_interval_us = ka.get("min_interval_us", k.min_interval_us)
    if a.dry_run:
        _print_plan(cfg, a.tenant, demo=False, modes=a.modes, reps=a.reps, no_soak=a.no_soak,
                    soak_min=a.soak_min, soak_bmax=a.soak_bmax, calib_path=a.calib)
        return 0
    from .experiment import run_session
    s = _session(cfg, a.tenant, a.backend)
    rd = run_session(s, out_root=a.out, modes=a.modes, reps=a.reps, no_soak=a.no_soak,
                     soak_min=a.soak_min, soak_bmax=a.soak_bmax, calib_path=a.calib,
                     config_path=a.config, argv=sys.argv)
    print(f"run directory: {rd}")
    return 0


def cmd_analyze(a) -> int:
    from .analysis import analyze, result_lines
    claims = analyze(a.runs, a.out)
    for line in result_lines(claims):
        print(line)
    if a.out and len(a.runs) > 1:
        print(f"combined claims written to {os.path.join(a.out, 'claims.json')}")
    return 0


def cmd_report(a) -> int:
    from .report import write_report
    if len(a.runs) > 1 and not a.out:
        raise BadInput("several runs need --out FILE (one RESULTS.md with one section per run)")
    print(write_report(a.runs, a.out))
    return 0


def cmd_plot(a) -> int:
    from .plots import plot_combined, plot_run
    for rd in a.runs:
        if not os.path.isdir(rd):
            raise BadInput(f"{rd}: not a directory")
    paths = plot_combined(a.runs, a.out) if a.out else [p for rd in a.runs for p in plot_run(rd)]
    for p in paths:
        print(p)
    return 0


def cmd_sim(a) -> int:
    from .experiment import run_sim
    cfg = load_config(a.config)
    rd = run_sim(cfg, a.out)
    with open(os.path.join(rd, "claims.json"), encoding="utf-8") as fh:
        json.load(fh)
    print(f"run directory: {rd} (SIMULATED)")
    return 0


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    debug = a.debug or os.environ.get("SLOTGUARD_DEBUG") == "1"
    try:
        return int(a.func(a) or 0)
    except SlotguardError as e:
        if debug:
            traceback.print_exc()
        print(f"error: {e}", file=sys.stderr)
        return e.exit_code
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as e:
        if debug:
            raise
        print(f"unexpected error: {type(e).__name__}: {e} (rerun with --debug for the traceback)",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
