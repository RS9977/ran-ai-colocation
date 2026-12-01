"""AI admission policies. Integer nanoseconds, rung *indices*. No torch, no numpy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class Policy(Protocol):
    depth: int
    last_wcet_ns: int
    last_planned_cross: bool
    n_backoff: int

    def decide(self, now: int, r_next: int, ran_idle: bool, slot: int) -> int | None: ...
    def on_chunk_done(self, rung_idx: int, dur_ns: int, planned_cross: bool) -> None: ...
    def on_slot_done(self, slot: int, x_ns: int, j_ns: int, r_ns: int,
                     overlapped_ai: bool) -> None: ...


class _Base:
    depth = 1
    last_wcet_ns = -1
    last_planned_cross = False
    n_backoff = 0

    def on_chunk_done(self, rung_idx: int, dur_ns: int, planned_cross: bool) -> None:
        pass

    def on_slot_done(self, slot: int, x_ns: int, j_ns: int, r_ns: int, overlapped_ai: bool) -> None:
        pass


class NoAI(_Base):
    depth = 0

    def decide(self, now: int, r_next: int, ran_idle: bool, slot: int) -> int | None:
        return None


class FreeRun(_Base):
    """Issue the same rung whenever fewer than `depth` chunks are outstanding (not slot-aware)."""

    def __init__(self, rung_idx: int, depth: int = 1) -> None:
        self.rung_idx = int(rung_idx)
        self.depth = int(depth)

    def decide(self, now: int, r_next: int, ran_idle: bool, slot: int) -> int | None:
        return self.rung_idx


class Gated(_Base):
    """Bounded-blocking admission rule (rules R1 to R4; R0 is the dispatcher's depth test).

    A chunk of rung c may start at `now` only if the RAN stream is idle (R1), no back-off is
    active (R2), `now + W_hat[c] + guard <= r_next + beta` (R3), and the launch call returns
    before the release is due: `now + L_hat[c] + cpu_guard <= r_next` (R4).
    """

    depth = 1

    def __init__(self, *, w_hat_ns: Sequence[int], l_hat_ns: Sequence[int], c_hat_ns: int,
                 j_hat_ns: int, period_ns: int, deadline_ns: int, beta_ns: int = 0,
                 guard_ns: int = 20_000, cpu_guard_ns: int = 10_000, select: str = "largest",
                 static: bool = False, adapt: bool = False, rho: float = 0.25,
                 backoff_init: int = 8, backoff_max: int = 512,
                 clean_slots_to_decay: int = 4096) -> None:
        if select not in ("largest", "round_robin"):
            raise ValueError(f"select must be 'largest' or 'round_robin', got {select!r}")
        if len(w_hat_ns) != len(l_hat_ns) or not w_hat_ns:
            raise ValueError("w_hat_ns and l_hat_ns must be non-empty and of equal length")
        self.w_hat = [int(w) for w in w_hat_ns]
        self.l_hat = [int(x) for x in l_hat_ns]
        self.c_hat = int(c_hat_ns)
        self.j_hat = int(j_hat_ns)
        self.period = int(period_ns)
        self.deadline = int(deadline_ns)
        self.guard = int(guard_ns)
        self.cpu_guard = int(cpu_guard_ns)
        self.select = select
        self.static = bool(static)
        self.adapt = bool(adapt)
        self._rho_milli = int(round(rho * 1000))
        self.backoff_init = int(backoff_init)
        self.backoff_max = int(backoff_max)
        self.clean_slots_to_decay = int(clean_slots_to_decay)
        self.beta_max_ns = max(0, self.deadline - self.c_hat - self.j_hat)
        self.beta_ns = 0 if self.static else min(max(0, int(beta_ns)), self.beta_max_ns)
        gap = self.period - self.c_hat - self.j_hat - self.guard
        self.static_rung = None
        for c in range(len(self.w_hat) - 1, -1, -1):
            if self.w_hat[c] <= gap:
                self.static_rung = c
                break
        self.n_rungs = len(self.w_hat)
        self.last_wcet_ns = -1
        self.last_planned_cross = False
        self.n_backoff = 0
        self.backoff_len = 0
        self.backoff_until = -1
        self._clean = 0
        self._cur_slot = 0
        self._static_slot = -1
        self._rr_last = -1

    @property
    def r_bound_ns(self) -> int:
        return self.c_hat + self.beta_ns + self.j_hat

    def next_issue_ns(self, r_next: int, slot: int) -> int | None:
        """The time at which this policy plans to issue later in the current period, or None.
        Only the static reservation waits for a fixed offset; the dynamic rule issues as soon
        as a rung fits, and its budget only shrinks while the period runs."""
        if self.static and self.static_rung is not None and slot != self._static_slot:
            return r_next - self.period + self.c_hat + self.j_hat
        return None

    def decide(self, now: int, r_next: int, ran_idle: bool, slot: int) -> int | None:
        if not ran_idle:                                          # R1
            return None
        self._cur_slot = slot
        if slot < self.backoff_until:                             # R2
            return None
        w = self.w_hat
        if self.static:
            c = self.static_rung
            if c is None or slot == self._static_slot:
                return None
            if now < r_next - self.period + self.c_hat + self.j_hat:
                return None
            if w[c] > r_next - now - self.guard:                  # R3 with beta = 0
                return None
        else:
            budget = r_next + self.beta_ns - now - self.guard     # R3
            if self.select == "largest":
                c = self.n_rungs - 1
                while c >= 0 and w[c] > budget:
                    c -= 1
                if c < 0:
                    return None
            else:
                limit = r_next - now - self.cpu_guard
                n = self.n_rungs
                c = -1
                for step in range(1, n + 1):
                    i = (self._rr_last + step) % n
                    if w[i] <= budget and self.l_hat[i] <= limit:
                        c = i
                        break
                if c < 0:
                    return None
        if now + self.l_hat[c] + self.cpu_guard > r_next:          # R4
            return None
        self.last_wcet_ns = w[c]
        self.last_planned_cross = now + w[c] > r_next
        if self.static:
            self._static_slot = slot
        self._rr_last = c
        return c

    # online adaptation (only ever more conservative than calibration)
    def _grow(self, x: int) -> int:
        return x + x * self._rho_milli // 1000

    def _trigger_backoff(self) -> None:
        if self.backoff_len == 0:
            self.backoff_len = self.backoff_init
        else:
            self.backoff_len = min(2 * self.backoff_len, self.backoff_max)
        self.backoff_until = self._cur_slot + self.backoff_len
        self.n_backoff += 1
        self._clean = 0

    def on_chunk_done(self, rung_idx: int, dur_ns: int, planned_cross: bool) -> None:
        if not self.adapt:
            return
        if not planned_cross and dur_ns > self.w_hat[rung_idx]:
            self.w_hat[rung_idx] = self._grow(dur_ns)
            self._trigger_backoff()

    def on_slot_done(self, slot: int, x_ns: int, j_ns: int, r_ns: int, overlapped_ai: bool) -> None:
        if not self.adapt:
            return
        if slot + 1 > self._cur_slot:
            self._cur_slot = slot + 1
        if not overlapped_ai and self._grow(x_ns) > self.c_hat:
            self.c_hat = self._grow(x_ns)
        if self._grow(j_ns) > self.j_hat:
            self.j_hat = self._grow(j_ns)
        self.beta_max_ns = max(0, self.deadline - self.c_hat - self.j_hat)
        if self.beta_ns > self.beta_max_ns:
            self.beta_ns = self.beta_max_ns
        if r_ns > self.c_hat + self.beta_ns + self.j_hat:
            self._trigger_backoff()
        else:
            self._clean += 1
            if self._clean >= self.clean_slots_to_decay:
                self._clean = 0
                if self.backoff_len > self.backoff_init:
                    self.backoff_len = max(self.backoff_init, self.backoff_len // 2)


class KeepAlive(_Base):
    """Opt-in keep-alive: issue a small filler kernel (index `ka_idx`) when the wrapped policy
    issues nothing, so that a laptop GPU does not lower its clock in the idle part of the period.

    The wrapped policy is always asked first, a filler is never issued while a slot is
    outstanding (R1), and a filler is not issued if it could still run when the wrapped policy
    plans to issue later in the period (`next_issue_ns`, the static reservation's offset), so the
    filler never takes an AI turn. Filler completions are not passed to the wrapped policy (its
    adaptation judges AI chunks only).

    `gated=False` (free-running) is what calibrate, run, demo and probe use: the filler ignores
    the release, so the GPU is never idle between slots. The bound is unchanged: with a wrapped
    policy of depth 1 at most one chunk is outstanding at a release (an AI chunk, blocking at
    most beta by R3, or one filler), the blocking by a running filler and the contention with it
    are inside the measured `C_1`, and a release delayed by a filler launch call is inside `J_1`.
    `gated=True` admits the filler under the gated rules with beta = 0 (R1, R3 never planned to
    cross a release, R4). It is kept as a tested alternative that a GPU whose clock follows the
    load cannot use: its admission bound, measured on the slowed GPU, no longer fits the period,
    so the filler is not admitted and the clock stays slow (the threshold is circular)."""

    def __init__(self, inner, ka_idx: int, *, w_ns: int, l_ns: int, guard_ns: int,
                 cpu_guard_ns: int, min_interval_ns: int = 0, gated: bool = True) -> None:
        self.inner = inner
        self.ka_idx = int(ka_idx)
        self.w_ns = int(w_ns)
        self.l_ns = int(l_ns)
        self.guard_ns = int(guard_ns)
        self.cpu_guard_ns = int(cpu_guard_ns)
        self.min_interval_ns = int(min_interval_ns)
        self.gated = bool(gated)
        self.depth = max(1, int(inner.depth))
        self.last_wcet_ns = -1
        self.last_planned_cross = False
        self.last_issue = -(1 << 62)
        self.n_keepalive = 0
        self._next_issue = getattr(inner, "next_issue_ns", None)

    @property
    def n_backoff(self) -> int:
        return int(getattr(self.inner, "n_backoff", 0))

    def decide(self, now: int, r_next: int, ran_idle: bool, slot: int) -> int | None:
        inner = self.inner
        c = inner.decide(now, r_next, ran_idle, slot)
        if c is not None:
            self.last_wcet_ns = inner.last_wcet_ns
            self.last_planned_cross = inner.last_planned_cross
            return c
        if not ran_idle:                                          # R1
            return None
        if now - self.last_issue < self.min_interval_ns:
            return None
        if self.gated and (now + self.w_ns + self.guard_ns > r_next          # R3, beta = 0
                           or now + self.l_ns + self.cpu_guard_ns > r_next):  # R4
            return None
        nxt = self._next_issue(r_next, slot) if self._next_issue is not None else None
        if nxt is not None and now + self.w_ns + self.guard_ns > nxt:
            return None              # would still run when the wrapped policy wants its turn
        self.last_wcet_ns = self.w_ns if self.gated else -1
        self.last_planned_cross = False
        self.last_issue = now
        self.n_keepalive += 1
        return self.ka_idx

    def on_chunk_done(self, rung_idx: int, dur_ns: int, planned_cross: bool) -> None:
        if rung_idx != self.ka_idx:
            self.inner.on_chunk_done(rung_idx, dur_ns, planned_cross)

    def on_slot_done(self, slot: int, x_ns: int, j_ns: int, r_ns: int, overlapped_ai: bool) -> None:
        self.inner.on_slot_done(slot, x_ns, j_ns, r_ns, overlapped_ai)
