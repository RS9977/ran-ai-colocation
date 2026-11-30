"""Clocks in integer nanoseconds: the real one and a virtual one for the simulator."""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    def now(self) -> int: ...


class PerfClock:
    """`now` is the builtin `time.perf_counter_ns` itself (no wrapper frame)."""

    def __init__(self) -> None:
        self.now = time.perf_counter_ns


class FakeClock:
    """Virtual clock. Every `now()` returns the current time, then advances by `tick_ns`."""

    def __init__(self, tick_ns: int = 2_000, start_ns: int = 0) -> None:
        self.tick_ns = int(tick_ns)
        self._t = int(start_ns)
        self._stalls: list[list[int]] = []

    def now(self) -> int:
        if self._stalls and self._t >= self._stalls[0][0]:
            self._t += self._stalls.pop(0)[1]
        t = self._t
        self._t = t + self.tick_ns
        return t

    def peek(self) -> int:
        return self._t

    def advance(self, ns: int) -> None:
        self._t += int(ns)

    def add_stall(self, at_ns: int, dur_ns: int) -> None:
        """The first `now()` at or after `at_ns` jumps forward by `dur_ns`."""
        self._stalls.append([int(at_ns), int(dur_ns)])
        self._stalls.sort()
