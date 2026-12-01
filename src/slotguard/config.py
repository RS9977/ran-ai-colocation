"""Configuration: dataclasses mirroring configs/default.yaml one to one, loading and validation."""

from __future__ import annotations

import copy
import dataclasses
import math
import re
import typing
from dataclasses import dataclass, field
from importlib import resources

import yaml

from .errors import SlotguardError


class ConfigError(SlotguardError, ValueError):
    exit_code = 4


# RAN slot presets, smallest first (the order `calibrate` scans them in). Defined here, not in
# ran.py, so that modules that must not import torch can use the names.
RAN_PRESETS = ("XXS", "XS", "S", "M", "L")


@dataclass
class TimingCfg:
    period_us: float = 500
    deadline_us: float = 1500
    tight_deadline_us: float = 500
    warmup_s: float = 2
    block_s: float = 30
    reps: int = 3
    soak_min: float = 10
    max_backlog: int = 8
    stall_us: float = 100
    cpu_core: int = 2


@dataclass
class RanCfg:
    preset: str = "auto"
    pattern: str = "U"
    priority: int = -3


@dataclass
class CalibCfg:
    rho: float = 0.25
    k_out: float = 2.0
    quantile: float = 99.9
    ran_slots: int = 100000
    chunk_reps: int = 2000
    rehearsal_s: float = 30
    preset_load: float = 0.5
    rung_min_s: float = 1.0
    rung_warm_s: float = 0.5


@dataclass
class MatmulCfg:
    n: int = 2048
    rungs: list = field(default_factory=lambda: [16, 32, 64, 128, 256, 512, 1024, 2048])


@dataclass
class MlpCfg:
    d_in: int = 256
    hidden: int = 512
    d_out: int = 16
    lr: float = 0.01
    rungs: list = field(default_factory=lambda: [64, 256, 1024, 4096])


@dataclass
class MemcpyCfg:
    buffer_mb: int = 256
    rungs: list = field(default_factory=lambda: [2, 8, 32, 128, 256])


@dataclass
class TenantsCfg:
    matmul: MatmulCfg = field(default_factory=MatmulCfg)
    mlp: MlpCfg = field(default_factory=MlpCfg)
    memcpy: MemcpyCfg = field(default_factory=MemcpyCfg)


@dataclass
class DepthCfg:
    depth: int = 2


@dataclass
class NaiveXprocCfg:
    enabled: bool = True
    tenants: list = field(default_factory=lambda: ["matmul"])


@dataclass
class ChunkCfg:
    depth: int = 1
    rungs: dict = field(default_factory=lambda: {"matmul": "all", "default": ["min", "mid", "max"]})


@dataclass
class StaticTdmCfg:
    guard_us: float = 20


@dataclass
class SlotguardCfg:
    beta_us: list = field(default_factory=lambda: [0, 500, "max"])
    guard_us: float = 20
    cpu_guard_us: float = 10


@dataclass
class ChunkPrioCfg:
    enabled: bool = False
    depth: int = 1
    rungs: typing.Any = field(default_factory=lambda: ["min", "mid", "max"])


@dataclass
class SlotguardAutoCfg:
    enabled: bool = False
    backoff_init: int = 8
    backoff_max: int = 512


@dataclass
class GreenctxCfg:
    enabled: bool = False
    splits: list = field(default_factory=lambda: [[4, 16], [8, 12], [12, 8]])


@dataclass
class ModesCfg:
    naive: DepthCfg = field(default_factory=DepthCfg)
    naive_xproc: NaiveXprocCfg = field(default_factory=NaiveXprocCfg)
    prio: DepthCfg = field(default_factory=DepthCfg)
    chunk: ChunkCfg = field(default_factory=ChunkCfg)
    static_tdm: StaticTdmCfg = field(default_factory=StaticTdmCfg)
    slotguard: SlotguardCfg = field(default_factory=SlotguardCfg)
    chunk_prio: ChunkPrioCfg = field(default_factory=ChunkPrioCfg)
    slotguard_auto: SlotguardAutoCfg = field(default_factory=SlotguardAutoCfg)
    greenctx: GreenctxCfg = field(default_factory=GreenctxCfg)


@dataclass
class ExperimentsCfg:
    variable_load_pattern: str = "DDDDU"


@dataclass
class AnalysisCfg:
    episode_gap_slots: int = 16
    xg_spread_us: float = 50


@dataclass
class MemoryCfg:
    cap_gib: float = 1.5
    min_free_gib: float = 2.2


@dataclass
class KeepaliveCfg:
    enabled: bool = False
    size: int = 512
    min_interval_us: float = 0


@dataclass
class PlatformCfg:
    nvidia_smi_exe: str = "/mnt/c/Windows/System32/nvidia-smi.exe"
    keepalive: KeepaliveCfg = field(default_factory=KeepaliveCfg)


@dataclass
class Config:
    seed: int = 1
    timing: TimingCfg = field(default_factory=TimingCfg)
    ran: RanCfg = field(default_factory=RanCfg)
    calib: CalibCfg = field(default_factory=CalibCfg)
    tenants: TenantsCfg = field(default_factory=TenantsCfg)
    modes: ModesCfg = field(default_factory=ModesCfg)
    experiments: ExperimentsCfg = field(default_factory=ExperimentsCfg)
    analysis: AnalysisCfg = field(default_factory=AnalysisCfg)
    memory: MemoryCfg = field(default_factory=MemoryCfg)
    platform: PlatformCfg = field(default_factory=PlatformCfg)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def copy(self) -> Config:
        return copy.deepcopy(self)


TENANT_NAMES = ("matmul", "mlp", "memcpy")


def _build(cls, data, path: str):
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    for key in data:
        if key not in names:
            raise ConfigError(f"unknown key '{path + '.' if path else ''}{key}'")
    obj = cls()
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        key = f"{path + '.' if path else ''}{f.name}"
        tp = hints[f.name]
        val = data[f.name]
        if dataclasses.is_dataclass(tp):
            val = _build(tp, val, key)
        setattr(obj, f.name, val)
    return obj


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_rungs(rungs, key):
    if (not isinstance(rungs, list) or not rungs
            or not all(isinstance(r, int) and not isinstance(r, bool) and r > 0 for r in rungs)
            or any(b <= a for a, b in zip(rungs, rungs[1:]))):
        raise ConfigError(f"{key}: rungs must be a non-empty list of strictly ascending "
                          f"positive ints")


def _check_selector(sel, rungs, key):
    try:
        resolve_rungs(sel, rungs)
    except ValueError as e:
        raise ConfigError(f"{key}: {e}") from None


def validate(cfg: Config) -> None:
    t = cfg.timing
    for name in ("period_us", "deadline_us", "tight_deadline_us", "warmup_s", "block_s", "soak_min",
                 "stall_us"):
        v = getattr(t, name)
        if not _num(v) or v <= 0:
            raise ConfigError(f"timing.{name} must be a positive number, got {v!r}")
    for name in ("reps", "max_backlog"):
        v = getattr(t, name)
        if not isinstance(v, int) or v < 1:
            raise ConfigError(f"timing.{name} must be a positive int, got {v!r}")
    if not isinstance(t.cpu_core, int) or t.cpu_core < 0:
        raise ConfigError(f"timing.cpu_core must be a non-negative int, got {t.cpu_core!r}")
    if t.deadline_us < t.period_us:
        raise ConfigError("timing.deadline_us must be >= timing.period_us")
    if not isinstance(cfg.ran.pattern, str) or not re.fullmatch(r"[UD]+", cfg.ran.pattern):
        raise ConfigError(f"ran.pattern must match ^[UD]+$, got {cfg.ran.pattern!r}")
    pat = cfg.experiments.variable_load_pattern
    if not isinstance(pat, str) or not re.fullmatch(r"[UD]+", pat):
        raise ConfigError(f"experiments.variable_load_pattern must match ^[UD]+$, got {pat!r}")
    if cfg.ran.preset not in ("auto",) + RAN_PRESETS:
        raise ConfigError(f"ran.preset must be one of auto|{'|'.join(RAN_PRESETS)}, "
                          f"got {cfg.ran.preset!r}")
    if not isinstance(cfg.ran.priority, int) or not -3 <= cfg.ran.priority <= 0:
        raise ConfigError(f"ran.priority must be an int in -3..0, got {cfg.ran.priority!r}")
    c = cfg.calib
    if not _num(c.k_out) or c.k_out < 1:
        raise ConfigError(f"calib.k_out must be >= 1 (.inf allowed), got {c.k_out!r}")
    if not _num(c.rho) or c.rho < 0:
        raise ConfigError(f"calib.rho must be a non-negative number, got {c.rho!r}")
    for name in ("ran_slots", "chunk_reps", "rehearsal_s"):
        v = getattr(c, name)
        if not _num(v) or v <= 0:
            raise ConfigError(f"calib.{name} must be positive, got {v!r}")
    if not _num(c.quantile) or not 90 <= c.quantile <= 100:
        raise ConfigError(f"calib.quantile must be a percentile in [90, 100] (100 = maximum "
                          f"after the k_out rule), got {c.quantile!r}")
    # preset_load bounds the *typical* busy fraction of the period, p50(R) / T.
    if not _num(c.preset_load) or not 0 < c.preset_load <= 1.0:
        raise ConfigError(f"calib.preset_load must be in (0, 1], got {c.preset_load!r}")
    for name in ("rung_min_s", "rung_warm_s"):
        v = getattr(c, name)
        if not _num(v) or v < 0 or not math.isfinite(v):
            raise ConfigError(f"calib.{name} must be a non-negative number, got {v!r}")
    for tn in TENANT_NAMES:
        _check_rungs(getattr(cfg.tenants, tn).rungs, f"tenants.{tn}.rungs")
    m = cfg.modes
    for name in ("naive", "prio", "chunk", "chunk_prio"):
        d = getattr(m, name).depth
        if not isinstance(d, int) or d < 1:
            raise ConfigError(f"modes.{name}.depth must be a positive int, got {d!r}")
    if not isinstance(m.chunk.rungs, dict):
        raise ConfigError("modes.chunk.rungs must be a mapping of tenant (or 'default') "
                          "to selector")
    for tn, sel in m.chunk.rungs.items():
        if tn not in TENANT_NAMES + ("default",):
            raise ConfigError(f"unknown key 'modes.chunk.rungs.{tn}'")
        rungs = getattr(cfg.tenants, tn).rungs if tn != "default" else cfg.tenants.memcpy.rungs
        if tn == "default" and isinstance(sel, list) and any(not isinstance(s, str) for s in sel):
            raise ConfigError("modes.chunk.rungs.default: only all|min|mid|max are allowed")
        _check_selector(sel, rungs, f"modes.chunk.rungs.{tn}")
    sel = m.chunk_prio.rungs
    if sel != "all" and (not isinstance(sel, list)
                         or any(s not in ("min", "mid", "max") for s in sel)):
        raise ConfigError("modes.chunk_prio.rungs: only all or a list of min|mid|max is allowed")
    betas = m.slotguard.beta_us
    if not isinstance(betas, list) or not betas or any(
            not (b == "max" or (_num(b) and b >= 0 and math.isfinite(b))) for b in betas):
        raise ConfigError("modes.slotguard.beta_us entries must be non-negative numbers or 'max'")
    for key, v in (("modes.static_tdm.guard_us", m.static_tdm.guard_us),
                   ("modes.slotguard.guard_us", m.slotguard.guard_us),
                   ("modes.slotguard.cpu_guard_us", m.slotguard.cpu_guard_us)):
        if not _num(v) or v < 0:
            raise ConfigError(f"{key} must be a non-negative number, got {v!r}")
    for tn in m.naive_xproc.tenants:
        if tn not in TENANT_NAMES:
            raise ConfigError(f"modes.naive_xproc.tenants: unknown tenant {tn!r}")
    a = m.slotguard_auto
    if not (isinstance(a.backoff_init, int) and isinstance(a.backoff_max, int)
            and 1 <= a.backoff_init <= a.backoff_max):
        raise ConfigError("modes.slotguard_auto: need 1 <= backoff_init <= backoff_max (ints)")
    if m.greenctx.enabled:
        raise ConfigError("modes.greenctx.enabled: the green-context mode (M4) is not implemented; "
                          "only the probe exists ('slotguard probe --greenctx'). Set it to false.")
    if not isinstance(cfg.analysis.episode_gap_slots, int) or cfg.analysis.episode_gap_slots < 1:
        raise ConfigError("analysis.episode_gap_slots must be a positive int")
    v = cfg.analysis.xg_spread_us
    if not _num(v) or v <= 0:
        raise ConfigError(f"analysis.xg_spread_us must be a positive number (.inf turns the "
                          f"check off), got {v!r}")
    for name in ("cap_gib", "min_free_gib"):
        v = getattr(cfg.memory, name)
        if not _num(v) or v <= 0:
            raise ConfigError(f"memory.{name} must be positive, got {v!r}")
    ka = cfg.platform.keepalive
    if not isinstance(ka.enabled, bool):
        raise ConfigError(f"platform.keepalive.enabled must be true or false, got {ka.enabled!r}")
    if not (isinstance(ka.size, int) and not isinstance(ka.size, bool) and 64 <= ka.size <= 2048):
        raise ConfigError(f"platform.keepalive.size must be an int in [64, 2048], got {ka.size!r}")
    if not _num(ka.min_interval_us) or ka.min_interval_us < 0 or not math.isfinite(
            ka.min_interval_us):
        raise ConfigError(f"platform.keepalive.min_interval_us must be a non-negative number, "
                          f"got {ka.min_interval_us!r}")


def default_yaml_text() -> str:
    return resources.files("slotguard").joinpath("default.yaml").read_text(encoding="utf-8")


def load_config(path: str | None = None) -> Config:
    """Load a YAML file (or the packaged default). Missing keys take the default values."""
    if path is None:
        text, src = default_yaml_text(), "default.yaml"
    else:
        try:
            with open(path, encoding="utf-8") as fh:
                text, src = fh.read(), path
        except OSError as e:
            raise ConfigError(f"cannot read config {path}: {e}") from None
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{src}: invalid YAML: {e}") from None
    cfg = _build(Config, data, "")
    validate(cfg)
    return cfg


def resolve_rungs(selector, rungs: list[int]) -> list[int]:
    """'all', or a list of min|mid|max or explicit values -> rung values (deduplicated)."""
    if selector == "all":
        return list(rungs)
    if not isinstance(selector, list) or not selector:
        raise ValueError(f"rung selector must be 'all' or a non-empty list, got {selector!r}")
    out: list[int] = []
    for s in selector:
        if s == "min":
            v = rungs[0]
        elif s == "mid":
            v = rungs[len(rungs) // 2]
        elif s == "max":
            v = rungs[-1]
        elif isinstance(s, int) and not isinstance(s, bool) and s in rungs:
            v = s
        else:
            raise ValueError(f"invalid rung selector entry {s!r} (rungs are {rungs})")
        if v not in out:
            out.append(v)
    return out


def resolve_betas(beta_us: list, beta_max_us: float) -> list[int]:
    """Resolve 'max', clamp to beta_max, convert to int us, drop duplicates (order kept)."""
    bmax = int(math.floor(max(0.0, beta_max_us)))
    out: list[int] = []
    for b in beta_us:
        v = bmax if b == "max" else min(int(b), bmax)
        if v not in out:
            out.append(v)
    return out
