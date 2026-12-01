"""Simulated GPU: one non-preemptive server in virtual time. No torch.

The service-time constants of `default_spec` are stand-ins chosen to resemble the target laptop;
they are not measurements. A simulated pass says nothing about whether a real GPU satisfies the
assumptions of the bound.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

from .clock import FakeClock

INF = 1 << 62

# Stand-in slot cost multipliers per RAN preset (the simulator default spec is preset M).
PRESET_SCALE = {"XXS": 0.3, "XS": 0.5, "S": 0.7, "M": 1.0, "L": 1.6}


@dataclass
class SimSpec:
    ran_service_us: list          # per level: (lo, hi), uniform, hi = hard cap
    ran_launch_us: tuple
    ai_service_us: list           # per rung index: (lo, hi)
    ai_launch_us: tuple
    discipline: str = "fifo"      # "fifo" | "prio"
    overlap_penalty: float = 0.0
    slow_factor: float = 1.0
    slow_from: int | None = None  # chunk ordinal from which slow_factor applies
    seed: int = 0
    ran_tail: tuple | None = None  # (probability, lo_us, hi_us): a platform disturbance that
    #                                adds to the service time of a RAN slot (own random stream)
    ka_service_us: tuple | None = None  # keep-alive filler (lo, hi); launch_ai(n_rungs) issues it
    ka_launch_us: tuple = (15, 20)
    dvfs: tuple | None = None     # (window_us, util_target, max_factor): load-following clock
    #                               model for tests; None = fixed clock (no effect, no draw)


class SimBackend:
    """Implements the dispatcher's Backend protocol on a FakeClock."""

    def __init__(self, clock: FakeClock, spec: SimSpec) -> None:
        if spec.discipline not in ("fifo", "prio"):
            raise ValueError(f"discipline must be fifo or prio, got {spec.discipline!r}")
        self.clock = clock
        self.spec = spec
        self.n_rungs = len(spec.ai_service_us)
        self._rng = random.Random(spec.seed)
        self._tail_rng = random.Random(spec.seed + 7919)
        self._arrival: list[int] = []
        self._service: list[int] = []
        self._start: list[int] = []
        self._finish: list[int] = []
        self._is_ran: list[int] = []
        self._pending_ran: deque[int] = deque()
        self._pending_ai: deque[int] = deque()
        self._free_at = 0
        self._ai_busy_until = -1
        self._n_chunks = 0
        self._dvfs = spec.dvfs
        self._recent: deque = deque()     # (start, nominal service) of recently started jobs
        self._recent_sum = 0

    def _draw(self, lo_hi) -> int:
        lo, hi = lo_hi
        return int(self._rng.uniform(lo, hi) * 1000)

    def _enqueue(self, service: int, ran: bool) -> int:
        h = len(self._arrival)
        self._arrival.append(self.clock.peek())
        self._service.append(service)
        self._start.append(INF)
        self._finish.append(INF)
        self._is_ran.append(int(ran))
        (self._pending_ran if ran else self._pending_ai).append(h)
        return h

    def launch_ran(self, level: int) -> int:
        self.clock.advance(self._draw(self.spec.ran_launch_us))
        now = self.clock.peek()
        self._settle(now)
        svc = self._draw(self.spec.ran_service_us[level])
        tail = self.spec.ran_tail
        if tail and self._tail_rng.random() < tail[0]:
            svc += int(self._tail_rng.uniform(tail[1], tail[2]) * 1000)
        if self.spec.overlap_penalty and (self._pending_ai or self._ai_busy_until > now):
            svc = int(svc * (1.0 + self.spec.overlap_penalty))
        return self._enqueue(svc, True)

    def launch_ai(self, rung_idx: int) -> int:
        if rung_idx == self.n_rungs:              # the keep-alive filler
            if self.spec.ka_service_us is None:
                raise ValueError("launch_ai(n_rungs) needs SimSpec.ka_service_us (keep-alive)")
            self.clock.advance(self._draw(self.spec.ka_launch_us))
            return self._enqueue(self._draw(self.spec.ka_service_us), False)
        self.clock.advance(self._draw(self.spec.ai_launch_us))
        svc = self._draw(self.spec.ai_service_us[rung_idx])
        if self.spec.slow_from is not None and self._n_chunks >= self.spec.slow_from:
            svc = int(svc * self.spec.slow_factor)
        self._n_chunks += 1
        return self._enqueue(svc, False)

    def _settle(self, now: int) -> None:
        pr, pa, arr = self._pending_ran, self._pending_ai, self._arrival
        while pr or pa:
            first = min(arr[pr[0]] if pr else INF, arr[pa[0]] if pa else INF)
            start = max(self._free_at, first)
            if start > now:
                return
            if self.spec.discipline == "fifo":
                take_ran = bool(pr) and (not pa or arr[pr[0]] <= arr[pa[0]])
            else:
                take_ran = bool(pr) and arr[pr[0]] <= start
            h = pr.popleft() if take_ran else pa.popleft()
            if self._dvfs is not None:
                self._scale(h, start)
            fin = start + self._service[h]
            self._start[h] = start
            self._finish[h] = fin
            self._free_at = fin
            if not take_ran:
                self._ai_busy_until = fin

    def _scale(self, h: int, start: int) -> None:
        """Load-following clock: the busy fraction of the trailing window (nominal service of the
        jobs started in it, this job excluded) sets the slow-down factor of this job."""
        window_us, target, fmax = self._dvfs
        w = int(window_us * 1000)
        rec = self._recent
        while rec and rec[0][0] <= start - w:
            self._recent_sum -= rec.popleft()[1]
        u = self._recent_sum / w
        f = fmax if u <= 0 else min(fmax, max(1.0, target / u))
        nominal = self._service[h]
        rec.append((start, nominal))
        self._recent_sum += nominal
        self._service[h] = int(nominal * f)

    def done(self, h: int) -> bool:
        now = self.clock.peek()
        self._settle(now)
        return self._finish[h] <= now

    def started(self, h: int) -> bool:
        now = self.clock.peek()
        self._settle(now)
        return self._start[h] <= now

    def gpu_span_us(self, h: int) -> float:
        return self._service[h] / 1000.0

    def drain(self) -> None:
        self._settle(INF - 1)
        last = self._free_at
        if last > self.clock.peek():
            self.clock.advance(last - self.clock.peek())

    # test helpers
    def trace(self) -> list[tuple[int, int, int, int]]:
        """(arrival, start, finish, is_ran) per job, in handle order."""
        return [(self._arrival[h], self._start[h], self._finish[h], self._is_ran[h])
                for h in range(len(self._arrival))]


class SimTenant:
    def __init__(self, name: str, rungs: list[int], unit: float) -> None:
        self.name = name
        self.rungs = list(rungs)
        self._unit = unit

    def work_units(self, rung_idx: int) -> float:
        return float(self.rungs[rung_idx]) * self._unit

    def verify(self) -> dict:
        return {"ok": True, "simulated": True}


def sim_tenant(name: str, cfg) -> SimTenant:
    t = getattr(cfg.tenants, name)
    unit = {"matmul": 2.0 * cfg.tenants.matmul.n ** 2, "mlp": 1.0, "memcpy": float(2 ** 20)}[name]
    return SimTenant(name, t.rungs, unit)


def ai_service_us(tenant: str, rung: int, matmul_n: int = 2048) -> float:
    """Stand-in nominal AI chunk durations (not measurements)."""
    if tenant == "matmul":
        return max(35.0, 5120.0 * rung / 2048 * (matmul_n / 2048) ** 2)
    if tenant == "mlp":
        return 90.0 + 0.7 * rung
    if tenant == "memcpy":
        return 20.0 + 9.0 * rung
    raise ValueError(f"unknown tenant {tenant!r}")


def default_spec(tenant: str, cfg, *, discipline: str, seed: int, preset: str = "M") -> SimSpec:
    s = PRESET_SCALE[preset]
    rungs = getattr(cfg.tenants, tenant).rungs
    ai = []
    for r in rungs:
        v = ai_service_us(tenant, r, cfg.tenants.matmul.n)
        ai.append((0.95 * v, v))
    ka = cfg.platform.keepalive
    kv = filler_service_us(ka.size)
    return SimSpec(ran_service_us=[(130 * s, 160 * s), (50 * s, 65 * s)], ran_launch_us=(15, 25),
                   ai_service_us=ai, ai_launch_us=(15, 20), discipline=discipline, seed=seed,
                   ka_service_us=(0.95 * kv, kv) if ka.enabled else None)


def filler_service_us(size: int) -> float:
    """Stand-in nominal duration of the keep-alive filler (a stand-in, not a measurement)."""
    return 80.0 * (size / 512) ** 3
