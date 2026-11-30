from slotguard.clock import FakeClock, PerfClock


def test_fake_clock_ticks():
    c = FakeClock(tick_ns=2000, start_ns=10)
    assert c.now() == 10
    assert c.now() == 2010
    assert c.peek() == 4010
    assert c.peek() == 4010
    c.advance(5)
    assert c.now() == 4015


def test_fake_clock_stall_once():
    c = FakeClock(tick_ns=1000)
    c.add_stall(3000, 100_000)
    seen = [c.now() for _ in range(6)]
    gaps = [b - a for a, b in zip(seen, seen[1:])]
    assert gaps.count(1000) == 4 and gaps.count(101_000) == 1


def test_perf_clock_is_builtin():
    import time
    assert PerfClock().now is time.perf_counter_ns
