"""Sessions: condition matrix, block plan, block runner, run directory. No torch at module level."""

from __future__ import annotations

import contextlib
import gc
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import __version__
from .calibrate import ENV_CHECKLIST, calibrate, make_gated
from .config import Config, resolve_betas, resolve_rungs
from .dispatcher import chunk_capacity_for, levels_for, run_block
from .errors import BadInput
from .policy import FreeRun, KeepAlive, NoAI

KA_ON = "ON (free-running filler)"


# ----------------------------------------------------------------------------- environment probes

class EnvProbe:
    """Between-block environment readings. The null version is used on the simulator and CPU."""

    def between_blocks(self) -> None: ...
    def before_block(self) -> dict:
        return {"temp_start": None}

    def after_block(self) -> dict:
        return {"temp_end": None, "mem_peak_mb": None}

    def gpu_clients(self) -> dict:
        return {"status": "not applicable", "list": []}

    def device(self) -> dict:
        return {}

    def clock_state(self) -> dict | None:
        return None


def child_env() -> dict:
    """Environment for child Python processes that import torch.

    With an MKL build of NumPy (Anaconda), mkl-service exports MKL_THREADING_LAYER=INTEL into
    os.environ when NumPy is imported. A child that then imports torch first (which loads
    libgomp) and NumPy second aborts with "MKL_THREADING_LAYER=INTEL is incompatible with
    libgomp.so.1". The GNU layer works with libgomp; any other explicit choice is kept."""
    env = dict(os.environ)
    if env.get("MKL_THREADING_LAYER", "INTEL").upper() == "INTEL":
        env["MKL_THREADING_LAYER"] = "GNU"
    return env


def _run_quiet(cmd, timeout):
    try:
        # errors="replace": Windows-side tools may print non-UTF-8 bytes (process paths)
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
        return p.returncode, p.stdout
    except (OSError, subprocess.SubprocessError) as e:
        return -1, str(e)


def gpu_temperature() -> float | None:
    rc, out = _run_quiet(["nvidia-smi", "--query-gpu=temperature.gpu",
                          "--format=csv,noheader,nounits"], 5)
    try:
        return float(out.strip().splitlines()[0]) if rc == 0 else None
    except (ValueError, IndexError):
        return None


def windows_gpu_clients(exe: str) -> dict:
    rc, out = _run_quiet([exe, "--query-compute-apps=pid,process_name",
                          "--format=csv,noheader"], 10)
    if rc != 0:
        return {"status": "unchecked (A5): Windows-side nvidia-smi.exe not reachable", "list": [],
                "detail": out.strip()[-300:]}
    rc2, out2 = _run_quiet([exe], 10)
    procs = [ln.strip() for ln in out.splitlines() if ln.strip()]
    gfx = ([ln.strip() for ln in out2.splitlines() if " G " in ln or " C+G " in ln]
           if rc2 == 0 else [])
    return {"status": "checked" if not (procs or gfx) else "other clients listed",
            "list": procs + gfx,
            "note": "once CUDA is initialised this process itself may appear in the list"}


class TorchEnv(EnvProbe):
    # GPU-only: not exercised in CI
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def between_blocks(self) -> None:
        import torch
        torch.cuda.synchronize()
        time.sleep(2.0)

    def before_block(self) -> dict:
        import torch
        torch.cuda.reset_peak_memory_stats()
        return {"temp_start": gpu_temperature(), "clock_start": self.clock_state()}

    def after_block(self) -> dict:
        import torch
        torch.cuda.synchronize()
        return {"temp_end": gpu_temperature(),
                "mem_peak_mb": torch.cuda.max_memory_reserved() / 2 ** 20,
                "clock_end": self.clock_state()}

    def clock_state(self) -> dict | None:
        from .clockstate import read
        return read(self.cfg.platform.nvidia_smi_exe)

    def gpu_clients(self) -> dict:
        return windows_gpu_clients(self.cfg.platform.nvidia_smi_exe)

    def device(self) -> dict:
        import torch
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        return {"name": torch.cuda.get_device_name(0), "total_gib": total / 2 ** 30,
                "free_gib_start": free / 2 ** 30, "sm_count": p.multi_processor_count}


# ----------------------------------------------------------------------------- timed region

_PROCESS_INFO: dict = {"core": None, "affinity_ok": None, "sched": None}


def _fifo_refusal() -> str | None:
    """Why SCHED_FIFO must not be requested for the busy-spinning dispatcher, or None.

    Before Linux 6.12, real-time throttling (kernel.sched_rt_runtime_us, 950 ms per second by
    default) suspends a spinning SCHED_FIFO thread for 50 ms every second: 100 slot periods.
    """
    if os.environ.get("SLOTGUARD_NO_FIFO") == "1":
        return "disabled by SLOTGUARD_NO_FIFO=1"
    try:
        major, minor = (int(x) for x in platform.release().split(".")[:2])
        with open("/proc/sys/kernel/sched_rt_runtime_us", encoding="ascii") as fh:
            rt_runtime = int(fh.read().strip())
    except (OSError, ValueError):
        return None
    if (major, minor) < (6, 12) and rt_runtime >= 0:
        return (f"skipped: kernel {major}.{minor} real-time throttling "
                f"(sched_rt_runtime_us = {rt_runtime}) would stall a spinning thread")
    return None


def xproc_core(core: int) -> int:
    """A CPU for the naive_xproc child: not the dispatcher's CPU and, where the topology is
    visible, not its hyper-thread sibling (a spinning sibling would slow the dispatcher loop and
    be mistaken for GPU interference). Falls back to core + 1."""
    try:
        avail = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return core + 1
    sib = {core}
    try:
        with open(f"/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list",
                  encoding="ascii") as fh:
            for part in fh.read().strip().split(","):
                lo, _, hi = part.partition("-")
                sib.update(range(int(lo), int(hi or lo) + 1))
    except (OSError, ValueError):
        pass
    later = [c for c in avail if c > core and c not in sib]
    other = [c for c in avail if c not in sib]
    return later[0] if later else (other[0] if other else core + 1)


@contextmanager
def timed_region(cfg, *, realtime: bool = True):
    """Affinity, SCHED_FIFO attempt, gc.collect/freeze/disable; restored on exit."""
    old_aff = old_sched = None
    if realtime and hasattr(os, "sched_setaffinity"):
        try:
            old_aff = os.sched_getaffinity(0)
            core = cfg.timing.cpu_core if cfg.timing.cpu_core in old_aff else max(old_aff)
            os.sched_setaffinity(0, {core})
            _PROCESS_INFO.update(core=core, affinity_ok=core == cfg.timing.cpu_core)
        except OSError:
            _PROCESS_INFO.update(affinity_ok=False)
        refusal = _fifo_refusal()
        try:
            if refusal:
                raise OSError(refusal)
            old_sched = (os.sched_getscheduler(0), os.sched_getparam(0))
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(1))
            sched = "fifo"
        except (OSError, AttributeError):
            old_sched = None
            sched = f"other ({refusal})" if refusal else "other"
        if _PROCESS_INFO["sched"] != sched:        # printed once, never inside a block
            print(f"dispatcher scheduling class: {sched} (recorded in meta.json)")
        _PROCESS_INFO["sched"] = sched
    gc_was = gc.isenabled()
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        yield
    finally:
        if gc_was:
            gc.enable()
        gc.unfreeze()
        if old_sched is not None:
            with contextlib.suppress(OSError):
                os.sched_setscheduler(0, old_sched[0], old_sched[1])
        if old_aff is not None:
            with contextlib.suppress(OSError):
                os.sched_setaffinity(0, old_aff)


# ----------------------------------------------------------------------------- session

@dataclass
class Session:
    cfg: Config
    kind: str
    clock: Any
    tenant: Any
    backend_for: Callable[[bool], Any]
    env: EnvProbe
    simulated: bool
    timing: dict = field(default_factory=dict)
    preset: str | None = None
    use_preset: Callable[[str], None] = lambda p: None
    preset_info: Callable[[], dict] = dict
    slowed_backend: Callable[[], Any] | None = None
    streams_info: dict = field(default_factory=dict)
    keepalive: dict | None = None    # {"idx", "size", "min_interval_us"} when keep-alive is on

    def set_timing(self, timing: dict) -> None:
        self.timing = dict(timing)

    def with_keepalive(self, policy, w_us: float, l_us: float, gated: bool = False):
        """`policy` wrapped by the keep-alive filler (unchanged when keep-alive is off). The
        experiments use the free-running filler (`gated=False`): it is issued whenever no slot
        and no AI chunk is outstanding; `w_us` only feeds the static reservation's turn test."""
        if not self.keepalive:
            return policy
        sg = self.cfg.modes.slotguard
        return KeepAlive(policy, self.keepalive["idx"], w_ns=int(round(w_us * 1000)),
                         l_ns=int(round(l_us * 1000)), guard_ns=int(round(sg.guard_us * 1000)),
                         cpu_guard_ns=int(round(sg.cpu_guard_us * 1000)),
                         min_interval_ns=int(round(self.keepalive["min_interval_us"] * 1000)),
                         gated=gated)

    def region(self):
        return timed_region(self.cfg, realtime=self.kind == "torch")


def _keepalive_info(cfg, n_rungs: int) -> dict | None:
    ka = cfg.platform.keepalive
    if not ka.enabled:
        return None
    return {"idx": int(n_rungs), "size": int(ka.size), "min_interval_us": float(ka.min_interval_us)}


def _timing_from_cfg(cfg) -> dict:
    t = cfg.timing
    return {"period_us": float(t.period_us), "deadline_us": float(t.deadline_us),
            "tight_deadline_us": float(t.tight_deadline_us), "relaxed": False}


def make_session(cfg: Config, tenant_name: str | None, kind: str, *, sim_spec_fn=None) -> Session:
    tenant_name = tenant_name or "matmul"
    if kind == "sim":
        return _sim_session(cfg, tenant_name, sim_spec_fn)
    if kind in ("cpu", "torch"):
        return _torch_session(cfg, tenant_name, kind)
    raise ValueError(f"unknown session kind {kind!r}")


def _sim_session(cfg, tenant_name, sim_spec_fn) -> Session:
    from .backend_sim import SimBackend, default_spec, sim_tenant
    from .clock import FakeClock
    clock = FakeClock()
    cache: dict = {}
    state = {"preset": "M"}

    def spec(prio: bool, preset: str):
        s = default_spec(tenant_name, cfg, discipline="prio" if prio else "fifo", seed=cfg.seed,
                         preset=preset)
        return sim_spec_fn(s, preset) if sim_spec_fn else s

    def backend_for(prio: bool):
        key = (prio, state["preset"])
        if key not in cache:
            cache[key] = SimBackend(clock, spec(prio, state["preset"]))
        return cache[key]

    tenant = sim_tenant(tenant_name, cfg)
    sess = Session(cfg=cfg, kind="sim", clock=clock, tenant=tenant,
                   backend_for=backend_for, env=EnvProbe(), simulated=True,
                   timing=_timing_from_cfg(cfg), preset="M",
                   keepalive=_keepalive_info(cfg, len(tenant.rungs)))

    def use_preset(p):
        state["preset"] = p
        sess.preset = p

    def slowed():
        s = spec(True, state["preset"])
        s.slow_factor, s.slow_from = 2.0, 200
        return SimBackend(clock, s)

    sess.use_preset = use_preset
    sess.preset_info = lambda: {"n_kernels": None, "substitutions": []}
    sess.slowed_backend = slowed
    if cfg.ran.preset != "auto":
        use_preset(cfg.ran.preset)
    return sess


def _torch_session(cfg, tenant_name, kind) -> Session:
    try:
        from . import backend_torch as bt
    except ImportError as e:
        from .errors import GpuUnavailable
        raise GpuUnavailable(f"PyTorch is not installed ({e}). Install a CUDA build of PyTorch on "
                             f"the GPU machine. You can still run: pytest -m \"not gpu\"; "
                             f"slotguard sim.") from None
    from .clock import PerfClock
    from .ran import build_ran
    from .tenants import Filler, Slowed, build_tenant
    cpu = kind == "cpu"
    if not cpu:
        bt.require_cuda()
        print("initialising CUDA ...", flush=True)
        bt.setup_process(cfg)
    dev = "cpu" if cpu else "cuda"
    tenant = bt.guarded_build(lambda: build_tenant(tenant_name, cfg, device=dev, capture=not cpu),
                              f"tenant {tenant_name}", cfg, cpu)
    filler = None
    if cfg.platform.keepalive.enabled:      # one filler per session, shared by every backend
        filler = bt.guarded_build(lambda: Filler(cfg.platform.keepalive.size, device=dev,
                                                 seed=cfg.seed), "keep-alive filler", cfg, cpu)
    state: dict = {"ran": None, "cache": {}, "streams": {}}
    depth = max(cfg.modes.naive.depth, cfg.modes.prio.depth, 2)

    def make_backend(prio: bool, ten):
        if cpu:
            return bt.EagerCpuBackend(state["ran"], ten, filler=filler)
        if prio not in state["streams"]:   # one stream pair per priority setting per session
            state["streams"][prio] = bt.make_streams(cfg.ran.priority if prio else 0, 0)
        b = bt.TorchBackend(state["ran"], ten, ran_priority=cfg.ran.priority if prio else 0,
                            ai_priority=0, max_backlog=cfg.timing.max_backlog, depth=depth,
                            streams=state["streams"][prio], filler=filler)
        b.warm_up()
        sess.streams_info["prio" if prio else "flat"] = b.streams_info
        return b

    def backend_for(prio: bool):
        if prio not in state["cache"]:
            state["cache"][prio] = make_backend(prio, tenant)
        return state["cache"][prio]

    def use_preset(p):
        state["cache"].clear()
        state["ran"] = None
        if not cpu:
            bt.free_cuda_cache()
        state["ran"] = bt.guarded_build(
            lambda: build_ran(p, device=dev, capture=not cpu, seed=cfg.seed),
            f"RAN preset {p}", cfg, cpu)
        sess.preset = p
        if not cpu:   # warm both stream pairs now, outside any timed region
            backend_for(False)
            backend_for(True)

    def preset_info():
        r = state["ran"]
        return {"n_kernels": r.n_kernels, "substitutions": list(r.substitutions)}

    sess = Session(cfg=cfg, kind=kind, clock=PerfClock(), tenant=tenant, backend_for=backend_for,
                   env=EnvProbe() if cpu else TorchEnv(cfg), simulated=False,
                   timing=_timing_from_cfg(cfg),
                   keepalive=_keepalive_info(cfg, len(tenant.rungs)))
    sess.use_preset = use_preset
    sess.preset_info = preset_info
    sess.slowed_backend = lambda: make_backend(True, Slowed(tenant, from_chunk=200))
    use_preset(cfg.ran.preset if cfg.ran.preset != "auto" else "S" if cpu else "M")
    return sess


# ----------------------------------------------------------------------------- conditions

@dataclass
class Condition:
    cond_id: str
    mode: str
    rung: int | None = None        # rung value (files) ...
    rung_idx: int | None = None    # ... and index (policies)
    beta_us: int | None = None
    pattern: str = "U"
    soak: bool = False
    use_prio: bool = False


@dataclass
class PlannedBlock:
    order: int
    cond: Condition
    rep: int
    bracket: str | None
    seconds: float
    file: str


def cond_id_for(mode, *, rung=None, beta_us=None, pattern="U", soak=False) -> str:
    s = mode
    if mode in ("chunk", "chunk_prio") and rung is not None:
        s += f"-r{rung}"
    if mode == "slotguard" and beta_us is not None:
        s += f"-b{int(beta_us)}"
    if pattern != "U":
        s += f"-p{pattern}"
    if soak:
        s += "-soak"
    return s


def _cond(mode, *, rungs=None, rung_idx=None, beta_us=None, pattern="U", soak=False, prio=False):
    rung = rungs[rung_idx] if rung_idx is not None and rungs is not None else None
    return Condition(cond_id_for(mode, rung=rung, beta_us=beta_us, pattern=pattern, soak=soak),
                     mode, rung, rung_idx, beta_us, pattern, soak, prio)


def condition_matrix(cfg, calib, tenant: str, *, demo=False, modes=None, sim=False) -> list:
    rungs = list(getattr(cfg.tenants, tenant).rungs)
    top = len(rungs) - 1
    m = cfg.modes
    pat = cfg.ran.pattern
    out = [_cond("alone", pattern=pat), _cond("ai_alone", rungs=rungs, rung_idx=top)]
    xproc = (m.naive_xproc.enabled and tenant in m.naive_xproc.tenants and tenant == "matmul"
             and not sim)
    if demo:
        mid = len(rungs) // 2
        out += [_cond("naive", rungs=rungs, rung_idx=top, pattern=pat)]
        if xproc:
            out += [_cond("naive_xproc", rungs=rungs, rung_idx=top, pattern=pat)]
        out += [_cond("prio", rungs=rungs, rung_idx=top, pattern=pat, prio=True),
                _cond("chunk", rungs=rungs, rung_idx=mid, pattern=pat),
                _cond("static_tdm", pattern=pat, prio=True),
                _cond("slotguard", beta_us=0, pattern=pat, prio=True)]
    else:
        out.append(_cond("naive", rungs=rungs, rung_idx=top, pattern=pat))
        if xproc:
            out.append(_cond("naive_xproc", rungs=rungs, rung_idx=top, pattern=pat))
        out.append(_cond("prio", rungs=rungs, rung_idx=top, pattern=pat, prio=True))
        sel = m.chunk.rungs.get(tenant, m.chunk.rungs.get("default", ["min", "mid", "max"]))
        for r in resolve_rungs(sel, rungs):
            out.append(_cond("chunk", rungs=rungs, rung_idx=rungs.index(r), pattern=pat))
        if m.chunk_prio.enabled:
            for r in resolve_rungs(m.chunk_prio.rungs, rungs):
                out.append(_cond("chunk_prio", rungs=rungs, rung_idx=rungs.index(r), pattern=pat,
                                 prio=True))
        out.append(_cond("static_tdm", pattern=pat, prio=True))
        for b in resolve_betas(m.slotguard.beta_us, calib["beta_max_us"]):
            out.append(_cond("slotguard", beta_us=b, pattern=pat, prio=True))
        if m.slotguard_auto.enabled:
            out.append(_cond("slotguard_auto", pattern=pat, prio=True))
        vp = cfg.experiments.variable_load_pattern
        if vp != pat:
            out.append(_cond("static_tdm", pattern=vp, prio=True))
            out.append(_cond("slotguard", beta_us=0, pattern=vp, prio=True))
    if modes:
        keep = set(modes) | {"alone", "ai_alone"}
        out = [c for c in out if c.mode in keep]
    return out


def block_plan(cfg, conds, *, reps, soak_min, soak_bmax, seed) -> list:
    alone = next(c for c in conds if c.mode == "alone")
    others = [c for c in conds if c.mode != "alone"]
    plan: list = []

    def add(cond, rep, bracket, seconds):
        if cond.mode == "alone" and bracket == "end":
            fname = f"alone_rep{rep}_end.npz"
        else:
            fname = f"{cond.cond_id}_rep{rep}.npz"
        plan.append(PlannedBlock(len(plan), cond, rep, bracket, seconds, fname))

    for rep in range(reps):
        add(alone, rep, "start", cfg.timing.block_s)
        perm = np.random.default_rng(seed + rep).permutation(len(others))
        for i in perm:
            add(others[int(i)], rep, None, cfg.timing.block_s)
        add(alone, rep, "end", cfg.timing.block_s)
    if soak_min and soak_min > 0:
        sec = soak_min * 60.0
        pat = alone.pattern
        add(Condition(cond_id_for("alone", pattern=pat, soak=True), "alone", pattern=pat,
                      soak=True), 0, None, sec)
        sg = [c for c in others if c.mode == "slotguard" and c.pattern == pat]
        if any(c.beta_us == 0 for c in sg):
            add(Condition(cond_id_for("slotguard", beta_us=0, pattern=pat, soak=True), "slotguard",
                          beta_us=0, pattern=pat, soak=True, use_prio=True), 0, None, sec)
        if soak_bmax and sg:
            b = max(c.beta_us for c in sg)
            if b > 0:
                add(Condition(cond_id_for("slotguard", beta_us=b, pattern=pat, soak=True),
                              "slotguard", beta_us=b, pattern=pat, soak=True, use_prio=True),
                    0, None, sec)
    return plan


def estimate_wall_time(plan, cfg) -> float:
    per_block_overhead = cfg.timing.warmup_s + 2.0 + 0.5
    return float(sum(pb.seconds + per_block_overhead for pb in plan))


# ----------------------------------------------------------------------------- one block

def _policy_for(cond: Condition, cfg, calib, n_rungs: int):
    """The mode's policy (without keep-alive; `run_block_condition` wraps it when the
    calibration used keep-alive)."""
    top = n_rungs - 1
    m = cond.mode
    if m in ("alone", "naive_xproc"):
        return NoAI()
    if m == "ai_alone":
        return FreeRun(top, depth=2)
    if m == "naive":
        return FreeRun(top, depth=cfg.modes.naive.depth)
    if m == "prio":
        return FreeRun(top, depth=cfg.modes.prio.depth)
    if m in ("chunk", "chunk_prio"):
        return FreeRun(cond.rung_idx, depth=1)
    if m == "static_tdm":
        return make_gated(calib, cfg, beta_us=0, static=True)
    if m == "slotguard":
        return make_gated(calib, cfg, beta_us=cond.beta_us)
    if m == "slotguard_auto":
        return make_gated(calib, cfg, beta_us=0, adapt=True)
    raise ValueError(f"mode {m!r} is not runnable")


def _bound(cond, calib):
    c, j = calib["c_hat_us"], calib["j_hat_us"]
    if cond.mode in ("alone", "static_tdm"):
        return c + j
    if cond.mode == "slotguard":
        return c + float(cond.beta_us) + j
    if cond.mode == "slotguard_auto":
        return c + j
    return None


def _empty_arrays() -> dict:
    from .analysis import CHUNK_ARRAYS, SLOT_ARRAYS
    d = {k: np.zeros(0, dt) for k, dt in SLOT_ARRAYS.items()}
    d.update({k: np.zeros(0, dt) for k, dt in CHUNK_ARRAYS.items()})
    d["loop_hist"] = np.zeros(48, np.int64)
    return d


def _log_arrays(log, rungs) -> dict:
    rv = np.asarray(list(rungs) + [0], dtype=np.int32)    # index len(rungs) = keep-alive filler
    return {"s_level": log.s_level, "s_release_ns": log.s_release_ns,
            "s_submit_start_ns": log.s_submit_start_ns, "s_submit_done_ns": log.s_submit_done_ns,
            "s_done_ns": log.s_done_ns, "s_gpu_span_us": log.s_gpu_span_us.astype(np.float32),
            "s_ai_out": log.s_ai_out, "s_cpu_stall": log.s_cpu_stall, "s_dropped": log.s_dropped,
            "s_warmup": log.s_warmup, "s_start_ns": log.s_start_ns,
            "s_done_lo_ns": log.s_done_lo_ns,
            "c_rung": rv[log.c_rung_idx] if log.c_rung_idx.size else np.zeros(0, np.int32),
            "c_issue_ns": log.c_issue_ns, "c_launch_done_ns": log.c_launch_done_ns,
            "c_done_ns": log.c_done_ns, "c_wcet_us": log.c_wcet_us.astype(np.float32),
            "c_next_release_ns": log.c_next_release_ns, "c_planned_cross": log.c_planned_cross,
            "c_stall": log.c_stall, "loop_hist": log.loop_hist}


def write_block(path: str, arrays: dict, meta: dict) -> None:
    np.savez_compressed(path, meta_json=np.array(json.dumps(meta)), **arrays)


def drop_diag(log, ka_idx: int | None) -> dict:
    """`analysis.block_diagnostics` of a block with dropped slots; never raises (a failure of the
    diagnostics is recorded, the block is unaffected)."""
    from .analysis import block_diagnostics
    try:
        return block_diagnostics(log, ka_idx=ka_idx)
    except Exception as e:  # reported, never fatal
        return {"error": f"{type(e).__name__}: {e}"}


# Modes whose policy never issues AI work while a slot is outstanding (R1): a dropped slot there
# is not caused by the design and is diagnosed in the output. The baselines (naive, naive_xproc,
# prio, chunk, chunk_prio) drop slots by design; their diagnosis is kept in the block file only.
DIAGNOSED_MODES = ("alone", "static_tdm", "slotguard", "slotguard_auto")


def drop_lines(meta: dict, detailed: bool) -> list[str]:
    """Lines printed under a block line: the full diagnosis (`detailed`) or its summary, for a
    block of a `DIAGNOSED_MODES` mode with dropped slots outside the warm-up; nothing
    otherwise."""
    d = meta.get("drop_diag")
    if not d or meta.get("mode") not in DIAGNOSED_MODES:
        return []
    if "error" in d:
        return [f"    drops: diagnostics failed ({d['error']})"]
    if d.get("n_dropped", 0) <= d.get("n_dropped_warmup", 0):
        return []
    if detailed and d.get("text"):
        return ["    " + ln for ln in d["text"].splitlines()]
    return [f"    drops: {d.get('summary')}"]


def run_block_condition(session, calib, cond, rep, out_dir, *, seconds, order, bracket=None,
                        run_id="", demo=False, file=None, xproc_cfg_path=None) -> dict:
    cfg = session.cfg
    t = calib["timing"]
    T_us = float(t["period_us"])
    period_ns = int(round(T_us * 1000))
    warm = int(round(cfg.timing.warmup_s * 1e6 / T_us))
    n_slots = warm + int(round(seconds * 1e6 / T_us))
    tenant = session.tenant
    rungs = list(tenant.rungs)
    meta = {
        "run_id": run_id, "cond_id": cond.cond_id, "mode": cond.mode, "tenant": tenant.name,
        "rung": cond.rung, "beta_us": cond.beta_us, "pattern": cond.pattern, "rep": rep,
        "soak": cond.soak, "bracket": bracket, "order": order, "simulated": session.simulated,
        "demo": demo, "period_us": T_us, "deadline_us": float(t["deadline_us"]),
        "tight_deadline_us": float(t["tight_deadline_us"]), "c_hat_us": calib["c_hat_us"],
        "j_hat_us": calib["j_hat_us"], "bound_us": _bound(cond, calib),
        "guard_us": (cfg.modes.static_tdm.guard_us if cond.mode == "static_tdm"
                     else cfg.modes.slotguard.guard_us),
        "rungs": rungs, "work_units": [tenant.work_units(i) for i in range(len(rungs))],
        "stalls": None, "backoffs": None, "temp_start": None, "temp_end": None,
        "mem_peak_mb": None, "valid": False, "invalid_reason": None, "verify": None,
        "completed": False, "chunk_log_full": False, "xproc": None, "xproc_stop": None,
        "n_slots_total": n_slots, "warmup_slots": warm,
        "keepalive": calib.get("keepalive") or {"enabled": False}, "clock_start": None,
        "clock_end": None, "drop_diag": None,
    }
    ka = meta["keepalive"] if meta["keepalive"].get("enabled") else None
    path = os.path.join(out_dir, file or f"{cond.cond_id}_rep{rep}.npz")
    arrays = _empty_arrays()
    child = None
    try:
        if session.kind == "torch":
            session.env.between_blocks()
        meta.update(session.env.before_block())
        policy = _policy_for(cond, cfg, calib, len(rungs))
        # naive_xproc is not wrapped: its child process keeps the GPU busy, and an in-process
        # filler would add a second interference source to the cross-process condition
        if ka and cond.mode != "naive_xproc":
            if not session.keepalive:
                raise BadInput("the calibration used keep-alive but this session has no filler")
            policy = session.with_keepalive(policy, ka["w_hat_us"], ka["l_hat_us"])
        if cond.mode == "slotguard_auto":
            backend = session.slowed_backend()
        else:
            backend = session.backend_for(cond.use_prio)
        if cond.mode == "naive_xproc":
            child = start_xproc(cfg, xproc_cfg_path, "cpu" if session.kind == "cpu" else "cuda")
        # capacity: the free-running filler runs back to back, so its typical duration counts
        min_w = min((calib.get("w_hat_us") or [1.0]) + ([ka["w_p50_us"]] if ka else []))
        cap = chunk_capacity_for(n_slots, n_slots * period_ns, int(min_w * 1000))
        levels = levels_for(cond.pattern, n_slots)
        with session.region():
            log = run_block(backend, session.clock, policy, n_slots=n_slots, period_ns=period_ns,
                            levels=levels, warmup_slots=warm,
                            max_backlog=cfg.timing.max_backlog,
                            stall_ns=int(cfg.timing.stall_us * 1000),
                            ran_enabled=cond.mode != "ai_alone", chunk_capacity=cap)
        if child is not None:
            stop = stop_xproc(child)
            child = None
            meta["xproc"] = stop.get("result")
            meta["xproc_stop"] = {k: v for k, v in stop.items() if k != "result"}
        arrays = _log_arrays(log, rungs)
        if log.s_dropped.any():
            meta["drop_diag"] = drop_diag(log, len(rungs) if ka else None)
        meta.update(session.env.after_block())
        ver = tenant.verify() if log.c_issue_ns.size or cond.mode == "naive_xproc" else {"ok": True}
        meta.update(stalls=log.n_stalls, backoffs=log.n_backoff, completed=log.completed,
                    chunk_log_full=log.chunk_log_full, verify=ver)
        reasons = []
        if not log.completed:
            reasons.append("block did not complete (safety exit)")
        if log.chunk_log_full:
            reasons.append("chunk log full")
        if not ver.get("ok", False):
            reasons.append("tenant verify() failed")
        peak = meta.get("mem_peak_mb")
        if peak is not None and peak > cfg.memory.cap_gib * 1024:
            reasons.append(f"peak memory {peak:.0f} MB above the cap")
        if cond.mode == "naive_xproc":
            reasons += xproc_invalid_reasons(meta)
        meta["valid"] = not reasons
        meta["invalid_reason"] = "; ".join(reasons) or None
    except KeyboardInterrupt:
        meta["invalid_reason"] = "interrupted"
        write_block(path, arrays, meta)
        raise
    except Exception as e:  # recorded; the session continues
        meta["valid"] = False
        meta["invalid_reason"] = f"{type(e).__name__}: {e}"
    finally:
        if child is not None:
            kill_xproc(child)
    write_block(path, arrays, meta)
    return meta


# ----------------------------------------------------------------------------- xproc child

@dataclass
class XprocChild:
    """A running naive_xproc child: the process, a line reader on its stdout (binary pipe), the
    temporary file that receives its stderr, and the time it took to print READY."""
    proc: Any
    reader: Any
    stderr: Any
    t_ready_s: float = 0.0


class _LineReader:
    """Lines of a binary pipe, read with select + os.read and split here. (A text wrapper's
    readline() after select would hide lines already buffered in the wrapper from select.)"""

    def __init__(self, fd: int) -> None:
        self.fd = fd
        self.buf = b""
        self.eof = False

    def next_line(self, deadline: float) -> bytes | None:
        """The next complete line, or None at EOF or when `deadline` (monotonic) has passed."""
        import select
        while True:
            i = self.buf.find(b"\n")
            if i >= 0:
                line, self.buf = self.buf[:i], self.buf[i + 1:]
                return line
            if self.eof:
                if self.buf:
                    line, self.buf = self.buf, b""
                    return line
                return None
            rem = deadline - time.monotonic()
            if rem <= 0:
                return None
            try:
                r, _, _ = select.select([self.fd], [], [], rem)
            except (OSError, ValueError):
                self.eof = True
                continue
            if not r:
                return None
            try:
                data = os.read(self.fd, 65536)
            except OSError:
                data = b""
            if data:
                self.buf += data
            else:
                self.eof = True


def _stderr_tail(child, n: int = 800) -> str:
    try:
        f = child.stderr
        f.flush()
        f.seek(0)
        return f.read().decode("utf-8", errors="replace")[-n:]
    except Exception:  # a closed or missing file: nothing to show
        return ""


def xproc_invalid_reasons(meta: dict) -> list[str]:
    """A naive_xproc block is valid iff the child was alive at the stop and reported at least
    one completed chunk (a progress line is enough)."""
    st = meta.get("xproc_stop") or {}
    res = meta.get("xproc")
    if not st.get("alive_at_stop"):
        tail = (st.get("stderr_tail") or "").strip()[-300:]
        return [f"xproc child exited during the block (return code {st.get('returncode')}): "
                f"{tail}"]
    if not (isinstance(res, dict) and (res.get("chunks") or 0) > 0):
        return ["xproc child completed no chunk"]
    return []


def start_xproc(cfg, cfg_path, device="cuda", *, extra_args=(), ready_s=120.0) -> XprocChild:
    import tempfile
    core = cfg.timing.cpu_core
    cmd = [sys.executable, "-m", "slotguard.xproc", "--tenant", "matmul", "--core",
           str(xproc_core(core))]
    if device != "cuda":
        cmd += ["--device", device]
    if cfg_path:
        cmd += ["--config", cfg_path]
    cmd += [str(x) for x in extra_args]
    err = tempfile.TemporaryFile()
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, env=child_env())
    child = XprocChild(proc=proc, reader=_LineReader(proc.stdout.fileno()), stderr=err)
    deadline = t0 + float(ready_s)
    while True:
        line = child.reader.next_line(deadline)
        if line is None:
            break
        if line.strip() == b"READY":
            child.t_ready_s = time.monotonic() - t0
            return child
    with contextlib.suppress(Exception):
        proc.kill()
    with contextlib.suppress(Exception):
        proc.wait(timeout=5)
    tail = _stderr_tail(child)
    rc = proc.poll()
    kill_xproc(child)
    raise RuntimeError(f"xproc child did not print READY within {float(ready_s):g} s (return "
                       f"code {rc}); stderr tail: {tail}")


def stop_xproc(child, timeout_s: float = 20.0) -> dict:
    """Stop the child and collect its report; never returns None and never raises.

    SIGTERM, then lines are read until one with `"final": true`, EOF or `timeout_s`; the result
    is the last line that parsed as a JSON object (final or progress). Then the process gets 5 s
    to exit and is killed otherwise; the result is kept either way. `outcome`: `exited_early`
    (the child was no longer running at the stop), `final`, `progress` or `no_report`."""
    t0 = time.monotonic()
    out = {"result": None, "outcome": "no_report", "alive_at_stop": False, "returncode": None,
           "killed": False, "stop_s": 0.0, "n_lines": 0, "stderr_tail": ""}
    final = False
    try:
        proc = child.proc
        alive = proc.poll() is None
        out["alive_at_stop"] = alive
        if alive:
            with contextlib.suppress(Exception):
                proc.terminate()
        deadline = t0 + float(timeout_s)
        while True:
            line = child.reader.next_line(deadline)
            if line is None:
                break
            s = line.strip()
            if not s.startswith(b"{"):
                continue
            try:
                obj = json.loads(s.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            out["n_lines"] += 1
            out["result"] = obj
            if obj.get("final"):
                final = True
                break
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(Exception):
                proc.kill()
            out["killed"] = True
            with contextlib.suppress(Exception):
                proc.wait(timeout=5)
        out["returncode"] = proc.poll()
    except Exception as e:  # recorded, never raised: the block decides from the fields
        out["error"] = f"{type(e).__name__}: {e}"
    if not out["alive_at_stop"]:
        out["outcome"] = "exited_early"
    elif final:
        out["outcome"] = "final"
    elif out["result"] is not None:
        out["outcome"] = "progress"
    out["stderr_tail"] = _stderr_tail(child)
    out["stop_s"] = time.monotonic() - t0
    kill_xproc(child)
    return out


def kill_xproc(child) -> None:
    """Kill the child (if it still runs) and close its pipe and its stderr file."""
    proc = getattr(child, "proc", child)
    with contextlib.suppress(Exception):
        if proc.poll() is None:
            proc.kill()
    with contextlib.suppress(Exception):
        proc.wait(timeout=5)
    with contextlib.suppress(Exception):
        proc.stdout.close()
    with contextlib.suppress(Exception):
        child.stderr.close()


# ----------------------------------------------------------------------------- sessions

def _versions() -> dict:
    v = {"python": platform.python_version(), "numpy": np.__version__, "slotguard": __version__,
         "torch": None, "torch_cuda": None, "scipy": None}
    with contextlib.suppress(Exception):
        import scipy
        v["scipy"] = scipy.__version__
    if "torch" in sys.modules and sys.modules["torch"] is not None:
        tm = sys.modules["torch"]
        v["torch"] = getattr(tm, "__version__", None)
        v["torch_cuda"] = getattr(getattr(tm, "version", None), "cuda", None)
    return v


def _git_commit() -> str | None:
    rc, out = _run_quiet(["git", "-C", os.path.dirname(__file__), "rev-parse", "HEAD"], 5)
    return out.strip() if rc == 0 else None


def _driver_info() -> tuple[str | None, str | None]:
    rc, out = _run_quiet(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], 5)
    drv = out.strip() if rc == 0 else None
    return drv, platform.release()


def _write_json(path, obj):
    from .analysis import _jsonable
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(obj), fh, indent=2)


def load_calib(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            calib = json.load(fh)
    except (OSError, ValueError) as e:
        raise BadInput(f"cannot read calibration file {path}: {e}") from None
    for k in ("timing", "c_hat_us", "j_hat_us", "w_hat_us", "l_hat_us", "beta_max_us"):
        if k not in calib:
            raise BadInput(f"calibration file {path} lacks key {k!r}")
    return calib


def check_keepalive_mode(calib) -> None:
    """A keep-alive calibration must be one of the free-running filler."""
    ka = calib.get("keepalive") or {}
    if ka.get("enabled") and ka.get("mode") != "free":
        raise BadInput("calibrated with the gated keep-alive of an earlier version: recalibrate")


def check_keepalive(session, calib) -> None:
    """A run uses the keep-alive setting of its calibration."""
    check_keepalive_mode(calib)
    on = bool((calib.get("keepalive") or {}).get("enabled"))
    if on != bool(session.keepalive):
        raise BadInput(f"keep-alive is {'ON' if on else 'OFF'} in the calibration but "
                       f"{'ON' if session.keepalive else 'OFF'} in this session: recalibrate "
                       f"with the same setting")


def run_session(session, *, out_root, demo=False, modes=None, reps=None, no_soak=False,
                soak_min=None, soak_bmax=False, calib_path=None, config_path=None,
                argv=None) -> str:
    cfg = session.cfg
    tenant = session.tenant.name
    suffix = "-demo" if demo else ("-sim" if session.simulated else "")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{tenant}{suffix}"
    run_dir = os.path.join(out_root, run_id)
    os.makedirs(os.path.join(run_dir, "blocks"), exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if session.kind == "torch":
        print(f"environment checklist: {ENV_CHECKLIST}")
    if calib_path:
        calib = load_calib(calib_path)
        if calib.get("tenant") not in (None, tenant):
            raise BadInput(f"{calib_path} was calibrated for tenant {calib.get('tenant')!r}, "
                           f"not {tenant!r}")
        want = calib.get("ran", {}).get("preset")
        if want and session.preset != want:
            session.use_preset(want)
    else:
        calib = calibrate(session, short=demo)
    check_keepalive(session, calib)
    session.set_timing(calib["timing"])
    _write_json(os.path.join(run_dir, "calib.json"), calib)
    conds = condition_matrix(cfg, calib, tenant, demo=demo, modes=modes, sim=session.simulated)
    n_reps = 1 if demo else (reps or cfg.timing.reps)
    smin = 0 if (no_soak or demo) else (soak_min if soak_min is not None else cfg.timing.soak_min)
    plan = block_plan(cfg, conds, reps=n_reps, soak_min=smin, soak_bmax=soak_bmax, seed=cfg.seed)
    caps = None
    if os.path.exists("capabilities.json"):
        with contextlib.suppress(Exception), open("capabilities.json", encoding="utf-8") as fh:
            caps = json.load(fh)
    drv, wsl = _driver_info() if session.kind == "torch" else (None, platform.release())
    meta = {"schema": 1, "run_id": run_id, "kind": session.kind, "simulated": session.simulated,
            "demo": demo, "tenant": tenant, "seed": cfg.seed, "config": cfg.to_dict(),
            "calib": "calib.json", "capabilities": caps, "versions": _versions(),
            "git_commit": _git_commit(), "device": session.env.device(), "driver": drv,
            "wsl_kernel": wsl, "process": {}, "gpu_clients": session.env.gpu_clients(),
            "blocks": [{"order": pb.order, "cond_id": pb.cond.cond_id, "rep": pb.rep,
                        "file": f"blocks/{pb.file}"} for pb in plan],
            "started": started, "finished": None, "argv": argv or sys.argv,
            "streams": session.streams_info, "interrupted": False}
    _write_json(os.path.join(run_dir, "meta.json"), meta)
    print(f"keep-alive: {KA_ON if (calib.get('keepalive') or {}).get('enabled') else 'OFF'}"
          + (" (from the calibration file)" if calib_path else ""))
    print(f"run {run_id}: {len(plan)} blocks, about "
          f"{estimate_wall_time(plan, cfg) / 60:.1f} min" + (" of virtual time" if
                                                             session.simulated else ""))
    xcfg = config_path
    n_detailed = 0
    try:
        for pb in plan:
            bm = run_block_condition(session, calib, pb.cond, pb.rep,
                                     os.path.join(run_dir, "blocks"), seconds=pb.seconds,
                                     order=pb.order, bracket=pb.bracket, run_id=run_id, demo=demo,
                                     file=pb.file, xproc_cfg_path=xcfg)
            print(_block_line(pb, bm, os.path.join(run_dir, "blocks", pb.file)), flush=True)
            dl = drop_lines(bm, n_detailed < 3)
            if dl:
                n_detailed += 1
                print("\n".join(dl), flush=True)
    except KeyboardInterrupt:
        meta["interrupted"] = True
        print("interrupted: the blocks written so far stay valid; analysing the partial run")
    pr = dict(_PROCESS_INFO)
    pr["priorities"] = [cfg.ran.priority, 0]
    meta.update(process=pr, finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if session.kind == "torch":
        meta["gpu_clients_end"] = session.env.gpu_clients()
    _write_json(os.path.join(run_dir, "meta.json"), meta)
    finish_run(run_dir)
    return run_dir


def _block_line(pb, meta, path) -> str:
    from .analysis import load_block, summarize_block
    try:
        r = summarize_block(load_block(path), {})
        s = (f"slots={r['n_slots']} miss={r['n_miss']} miss_tight={r['n_miss_tight']} "
             f"drop={r['n_drop']} "
             f"p99.9={r['resp_p999'] if r['resp_p999'] != '' else '-'} chunks={r['n_chunks']}")
        if (meta.get("keepalive") or {}).get("enabled"):
            s += f" fillers={r['n_keepalive']}"
    except Exception as e:  # never fail the session on a report line
        s = f"(summary unavailable: {e})"
    st = meta.get("xproc_stop")
    if meta.get("mode") == "naive_xproc" and isinstance(st, dict):
        s += f" xproc={st.get('outcome')}"
        if float(st.get("stop_s") or 0.0) > 2.0:
            s += f" stop={float(st['stop_s']):.1f}s"
    v = "valid" if meta.get("valid") else f"INVALID ({meta.get('invalid_reason')})"
    return f"[{pb.order + 1:>3}] {pb.cond.cond_id:<24} rep{pb.rep} {s} {v}"


def finish_run(run_dir: str) -> None:
    from .analysis import analyze, result_lines
    claims = analyze([run_dir], None)
    for line in result_lines(claims):
        print(line)
    from .plots import plot_run
    plot_run(run_dir)
    try:   # like a figure: a failure of the report never fails the run
        from .report import write_report
        write_report([run_dir], None)
    except Exception as e:
        print(f"report skipped: {type(e).__name__}: {e}")


def sim_config(cfg: Config) -> Config:
    c = cfg.copy()
    c.timing.block_s = 1.0
    c.timing.warmup_s = 0.1
    c.calib.ran_slots = 4000
    c.calib.chunk_reps = 50
    c.calib.rehearsal_s = 1.0
    c.ran.priority = cfg.ran.priority
    return c


def run_sim(cfg, out_root) -> str:
    c = sim_config(cfg)
    session = make_session(c, "matmul", "sim")
    return run_session(session, out_root=out_root, reps=1, no_soak=True)
