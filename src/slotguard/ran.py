"""Synthetic RAN slot: the shape of single-user PUSCH reception, captured as CUDA graphs.

Not a real physical layer: fixed shapes, random inputs, no real codeword. Level 0 (heavy) runs the
first `n_stages` stages of the preset (all five except for preset XXS); level 1 (light) runs
stages 1 to 3, or 1 to 2 for XXS. All state is allocated at build time and only written in place,
so every replay does the same work.

The GPU time of a slot is set mostly by its number of kernels, not by its tensor sizes (first
measurement on the target laptop: preset M, about 570 us). Presets XS and XXS therefore reduce the
kernel count: XS decodes with one iteration, XXS is the front end only (no demapper, no decoder).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from .config import RAN_PRESETS
from .dispatcher import levels_for  # noqa: F401  (re-exported; no torch needed)

# Smallest first. n_stages = number of leading STAGES in the heavy slot.
PRESETS = {"XXS": dict(n_bits=32768, n_iter=1, n_stages=3),
           "XS": dict(n_bits=32768, n_iter=1, n_stages=5),
           "S": dict(n_bits=32768, n_iter=2, n_stages=5),
           "M": dict(n_bits=65536, n_iter=3, n_stages=5),
           "L": dict(n_bits=131072, n_iter=4, n_stages=5)}
assert tuple(PRESETS) == RAN_PRESETS
STAGES = ("ofdm", "chest", "equalize", "demap", "ldpc")
N_ANT, N_SYM, N_FFT, N_SC = 4, 14, 4096, 3276
DMRS = slice(2, 12, 9)              # symbols 2 and 11
SUB_N = (64, 128, 256, 384, 512)    # candidate sizes of an equal-cost matmul substitute


def checksum(t) -> float:
    if t.is_complex():
        t = t.abs()
    return float(t.double().abs().sum())


class _Pipeline:
    """Tensors and stage functions. Stage functions take no arguments and allocate nothing that
    outlives them; outputs are written in place into tensors created here."""

    def __init__(self, preset: str, device: str, seed: int) -> None:
        p = PRESETS[preset]
        self.n_bits, self.n_iter = p["n_bits"], p["n_iter"]
        self.n_stages = p["n_stages"]
        g = torch.Generator().manual_seed(seed)
        cplx = torch.complex64

        def crandn(*shape):
            return torch.complex(torch.randn(*shape, generator=g),
                                 torch.randn(*shape, generator=g)).to(cplx).to(device)

        self.rx = crandn(N_ANT, N_SYM, N_FFT)
        self.pilots_conj = crandn(2, N_SC).conj().contiguous()
        self.w_smooth = (crandn(12, 12) / 12).contiguous()
        self.Y = torch.zeros(N_ANT, N_SYM, N_SC, dtype=cplx, device=device)
        self.H = torch.zeros(N_ANT, N_SC, dtype=cplx, device=device)
        self.xeq = torch.zeros(N_SYM - 2, N_SC, dtype=cplx, device=device)
        self.llr = torch.zeros((N_SYM - 2) * N_SC * 4, device=device)
        n_chk = self.n_bits // 2
        self.n_chk = n_chk
        perm = torch.randperm(3 * self.n_bits, generator=g)
        self.var_idx = torch.arange(self.n_bits).repeat(3)[perm].to(device)
        self.c2v = torch.zeros(3 * self.n_bits, device=device)
        self.total = torch.zeros(self.n_bits, device=device)
        self.lo = (N_FFT - N_SC) // 2
        self.amp = 2.0 / 10 ** 0.5
        self.fns = {"ofdm": self.ofdm, "chest": self.chest, "equalize": self.equalize,
                    "demap": self.demap, "ldpc": self.ldpc}
        self.sub_tensors: dict = {}

    def ofdm(self):
        f = torch.fft.fft(self.rx, dim=-1)
        self.Y.copy_(f[..., self.lo:self.lo + N_SC])

    def chest(self):
        ls = self.Y[:, DMRS, :] * self.pilots_conj                  # [4, 2, 3276]
        sm = torch.matmul(ls.reshape(2 * N_ANT, N_SC // 12, 12), self.w_smooth)
        self.H.copy_(sm.reshape(N_ANT, 2, N_SC).mean(dim=1))

    def equalize(self):
        data = torch.cat([self.Y[:, 0:2], self.Y[:, 3:11], self.Y[:, 12:14]], dim=1)
        hc = self.H.conj().unsqueeze(1)                              # [4, 1, 3276]
        num = (hc * data).sum(dim=0)                                 # [12, 3276]
        den = (self.H.real ** 2 + self.H.imag ** 2).sum(dim=0) + 0.1   # [3276]
        self.xeq.copy_(num / den)

    def demap(self):
        re, im = self.xeq.real, self.xeq.imag
        llr = torch.stack([re, self.amp - re.abs(), im, self.amp - im.abs()], dim=-1)
        self.llr.copy_(llr.reshape(-1) * 4.0)

    def ldpc(self):
        nb = self.n_bits
        self.c2v.zero_()
        self.total.copy_(self.llr[:nb])
        for _ in range(self.n_iter):
            v2c = self.total.index_select(0, self.var_idx) - self.c2v
            a = v2c.abs().view(self.n_chk, 6)
            m1 = a.amin(dim=1, keepdim=True)
            m2 = torch.where(a == m1, float("inf"), a).amin(dim=1, keepdim=True)
            mag = torch.where(a == m1, m2, m1)
            s = torch.where(v2c >= 0, 1.0, -1.0).view(self.n_chk, 6)
            sign = s.prod(dim=1, keepdim=True) * s
            self.c2v.copy_((0.75 * sign * mag).view(-1))
            self.total.copy_(self.llr[:nb])
            self.total.index_add_(0, self.var_idx, self.c2v)

    def substitute(self, name: str, n: int):
        dev = self.rx.device
        a = torch.randn(n, n, device=dev)
        b = torch.randn(n, n, device=dev)
        c = torch.zeros(n, n, device=dev)
        self.sub_tensors[name] = (a, b, c)
        self.fns[name] = lambda: torch.mm(a, b, out=c)

    def level_stages(self, level: int) -> tuple:
        n = self.n_stages if level == 0 else min(3, self.n_stages - 1)
        return STAGES[:n]

    def level_fn(self, level: int):
        fns = [self.fns[n] for n in self.level_stages(level)]

        def run():
            for f in fns:
                f()
        return run


@dataclass
class RanSlot:
    preset: str
    device: str
    graphs: list
    fns: list
    out: list
    n_kernels: int | None
    checksum: float
    substitutions: list = field(default_factory=list)
    pipeline: object = None

    def run_eager(self, level: int) -> None:
        self.fns[level]()


def _sync():
    # GPU-only: not exercised in CI
    torch.cuda.synchronize()


def _capture(fn):
    """Eager warm-up x5, synchronize, capture on the default capture stream, replay once."""
    # GPU-only: not exercised in CI
    for _ in range(5):
        fn()
    _sync()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    _sync()
    return g


def _eager_time_us(fn, reps: int = 20) -> float:
    # GPU-only: not exercised in CI
    fn()
    _sync()
    t = time.perf_counter_ns()
    for _ in range(reps):
        fn()
    _sync()
    return (time.perf_counter_ns() - t) / reps / 1000.0


def graph_span_us(g, reps: int = 200) -> float:
    """Median GPU time of one replay of graph `g` (CUDA events on the current stream)."""
    # GPU-only: not exercised in CI
    s = torch.cuda.current_stream()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    spans = []
    for _ in range(reps):
        e0.record(s)
        g.replay()
        e1.record(s)
        s.synchronize()
        spans.append(e0.elapsed_time(e1) * 1000.0)
    spans.sort()
    return float(spans[len(spans) // 2])


def capture_stage(name: str, preset: str, spans: dict | None = None) -> tuple[bool, str]:
    """For probe P3: try to capture one stage alone (inputs prepared by eager earlier stages).

    With `spans` (a dict), the median GPU time of the captured stage is stored in spans[name]."""
    # GPU-only: not exercised in CI
    try:
        p = _Pipeline(preset, "cuda", 0)
        for st in STAGES[:STAGES.index(name)]:
            p.fns[st]()
        fn = p.fns[name]
        for _ in range(5):
            fn()
        _sync()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        g.replay()
        _sync()
    except Exception as e:
        return False, f"stage {name}: {type(e).__name__}: {e}"
    msg = f"stage {name}: captured and replayed"
    if spans is not None:
        try:                # a failed timing must not be reported as a failed capture
            spans[name] = graph_span_us(g)
            msg += f"; GPU span p50 {spans[name]:.1f} us"
        except Exception as e:
            msg += f"; span not measured ({type(e).__name__}: {e})"
    return True, msg


def _outputs(p: _Pipeline):
    """Per level, the tensor written by the last stage of that level."""
    by_stage = {"ofdm": p.Y, "chest": p.H, "equalize": p.xeq, "demap": p.llr, "ldpc": p.total}
    return [by_stage[p.level_stages(lvl)[-1]] for lvl in (0, 1)]


def _build_graphs(p: _Pipeline):
    # GPU-only: not exercised in CI
    fns = [p.level_fn(0), p.level_fn(1)]
    ref = []
    for lvl, fn in enumerate(fns):
        for _ in range(5):
            fn()
        _sync()
        ref.append(checksum(_outputs(p)[lvl]))
    graphs = [_capture(fn) for fn in fns]
    for lvl, g in enumerate(graphs):
        g.replay()
        _sync()
        got = checksum(_outputs(p)[lvl])
        if abs(got - ref[lvl]) > 1e-4 * max(abs(ref[lvl]), 1e-12):
            raise RuntimeError(f"graph checksum {got} differs from eager {ref[lvl]} at level {lvl}")
    return fns, graphs, ref[0]


def build_ran(preset: str, *, device: str = "cuda", capture: bool = True, seed: int = 0,
              substitute: Sequence[str] = ()) -> RanSlot:
    if preset not in PRESETS:
        raise ValueError(f"unknown RAN preset {preset!r}")
    p = _Pipeline(preset, device, seed)
    subs: list[str] = []
    for name in substitute:
        _substitute_equal_cost(p, name, measure=capture)
        subs.append(name)
    if not capture:
        fns = [p.level_fn(0), p.level_fn(1)]
        fns[0]()
        return RanSlot(preset, device, [None, None], fns, _outputs(p), None,
                       checksum(_outputs(p)[0]), subs, p)
    # GPU-only below: not exercised in CI
    try:
        fns, graphs, ck = _build_graphs(p)
    except Exception as first:
        used = [n for n in p.level_stages(0) if n not in subs]
        report = [capture_stage(n, preset) for n in used]
        failing = [n for (ok, _), n in zip(report, used) if not ok]
        if not failing:
            raise RuntimeError(f"whole-slot capture failed ({first}) but every stage captures "
                               f"alone: {[m for _, m in report]}") from None
        for name in failing:
            print(f"stage {name} will be substituted by an equal-cost matmul (capture failed)")
            _substitute_equal_cost(p, name, measure=True)
            subs.append(name)
        try:
            fns, graphs, ck = _build_graphs(p)
        except Exception as second:
            raise RuntimeError(f"RAN graph capture failed twice ({second}); per-stage report: "
                               f"{[m for _, m in report]}") from None
    return RanSlot(preset, device, graphs, fns, _outputs(p), None, ck, subs, p)


def _substitute_equal_cost(p: _Pipeline, name: str, *, measure: bool) -> None:
    if not measure:
        p.substitute(name, 128)
        return
    # GPU-only: not exercised in CI
    target = _eager_time_us(p.fns[name])
    best, best_d = SUB_N[0], float("inf")
    for n in SUB_N:
        p.substitute(name + "_probe", n)
        d = abs(_eager_time_us(p.fns[name + "_probe"]) - target)
        if d < best_d:
            best, best_d = n, d
    p.fns.pop(name + "_probe", None)
    p.sub_tensors.pop(name + "_probe", None)
    p.substitute(name, best)
