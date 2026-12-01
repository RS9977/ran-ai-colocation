from slotguard.policy import FreeRun, Gated, NoAI

US = 1000
T = 500 * US


def gated(**kw):
    args = dict(w_hat_ns=[50 * US, 100 * US, 200 * US, 400 * US],
                l_hat_ns=[20 * US] * 4, c_hat_ns=150 * US, j_hat_ns=30 * US, period_ns=T,
                deadline_ns=1500 * US, beta_ns=0, guard_ns=20 * US, cpu_guard_ns=10 * US)
    args.update(kw)
    return Gated(**args)


def test_noai_and_freerun():
    assert NoAI().decide(0, T, True, 0) is None and NoAI().depth == 0
    f = FreeRun(3, depth=2)
    assert f.decide(0, T, False, 0) == 3 and f.depth == 2 and f.last_wcet_ns == -1


def test_largest_fit_and_none_below_smallest():
    g = gated()
    # budget = r_next - now - guard
    assert g.decide(0, 210 * US, True, 1) == 1      # budget 190: 200 does not fit
    g = gated()
    assert g.decide(0, 240 * US, True, 1) == 2      # budget 220 >= 200
    assert gated().decide(0, 125 * US, True, 1) == 1  # budget 105 -> 100
    assert gated().decide(0, 69 * US, True, 1) is None  # budget 49 < 50


def test_largest_fit_non_monotone_scan_from_top():
    g = gated(w_hat_ns=[50 * US, 300 * US, 120 * US, 900 * US])
    assert g.decide(0, 160 * US, True, 1) == 2       # top-down: 900 no, 120 yes


def test_r1_alone_blocks():
    assert gated().decide(0, 1000 * US, False, 1) is None
    assert gated().decide(0, 1000 * US, True, 1) is not None


def test_r3_alone_blocks():
    g = gated()
    assert g.decide(0, 69 * US, True, 1) is None   # R3 fails; R4 would pass (20+10 <= 69)


def test_r4_alone_blocks():
    # beta large: R3 passes for rung 0, but the launch call would overlap the release
    g = gated(beta_ns=500 * US)
    assert g.decide(0, 25 * US, True, 1) is None          # 0 + 20 + 10 > 25
    assert gated(beta_ns=500 * US).decide(0, 31 * US, True, 1) is not None


def test_r4_tested_on_selected_rung_only():
    g = gated(beta_ns=500 * US, l_hat_ns=[1 * US, 1 * US, 1 * US, 60 * US])
    # budget = 50 + 500 - 20 = 530 -> rung 3 (400) selected; its L_hat fails R4 -> None
    assert g.decide(0, 50 * US, True, 1) is None


def test_planned_cross():
    g = gated(beta_ns=300 * US)
    c = g.decide(0, 100 * US, True, 1)
    assert c is not None and g.last_planned_cross is True and g.last_wcet_ns == g.w_hat[c]
    g = gated()
    c = g.decide(0, 500 * US, True, 1)
    assert g.last_planned_cross is False


def test_beta_clamped():
    g = gated(beta_ns=10_000 * US)
    assert g.beta_max_ns == 1500 * US - 150 * US - 30 * US
    assert g.beta_ns == g.beta_max_ns
    assert gated(beta_ns=-5).beta_ns == 0
    assert g.r_bound_ns == 1500 * US


def test_static_one_per_slot_offset_and_same_rung():
    g = gated(static=True)
    # static gap = 500 - 150 - 30 - 20 = 300 -> rung 2 (200)
    assert g.static_rung == 2
    r_next = 2 * T
    offset = r_next - T + 150 * US + 30 * US
    assert g.decide(offset - 1, r_next, True, 2) is None
    assert g.decide(offset, r_next, True, 2) == 2
    assert g.decide(offset + 1000, r_next, True, 2) is None    # one per slot
    assert g.decide(offset + T, r_next + T, True, 3) == 2
    issued = set()
    for slot in range(4, 50):
        r = slot * T
        c = g.decide(r - T + 180 * US, r, True, slot)
        issued.add(c)
    assert issued == {2}


def test_static_none_when_nothing_fits():
    g = gated(static=True, w_hat_ns=[400 * US, 500 * US], l_hat_ns=[1, 1])
    assert g.static_rung is None
    assert g.decide(180 * US, T, True, 1) is None


def test_round_robin_visits_every_fitting_rung():
    g = gated(select="round_robin")
    seen = [g.decide(0, 10_000 * US, True, i) for i in range(8)]
    assert set(seen) == {0, 1, 2, 3}
    g = gated(select="round_robin")
    seen = {g.decide(0, 240 * US, True, i) for i in range(8)}
    assert seen == {0, 1, 2}


def test_adapt_off_does_nothing():
    g = gated()
    g.on_chunk_done(0, 10**9, False)
    g.on_slot_done(5, 10**9, 10**9, 10**9, False)
    assert g.w_hat[0] == 50 * US and g.c_hat == 150 * US and g.n_backoff == 0


def test_adapt_monotone():
    g = gated(adapt=True, beta_ns=800 * US)
    w0, c0, j0, b0 = list(g.w_hat), g.c_hat, g.j_hat, g.beta_ns
    g.on_chunk_done(1, 130 * US, False)
    assert g.w_hat[1] == 130 * US * 1250 // 1000 and g.n_backoff == 1
    g.on_chunk_done(1, 10 * US, False)               # smaller: unchanged
    g.on_chunk_done(2, 10**9, True)                  # planned cross: not judged
    assert g.w_hat[2] == w0[2]
    g.on_slot_done(10, 400 * US, 100 * US, 500 * US, False)
    assert g.c_hat >= c0 and g.j_hat >= j0 and g.beta_ns <= b0
    assert g.beta_ns <= g.deadline - g.c_hat - g.j_hat
    assert all(a >= b for a, b in zip(g.w_hat, w0))


def test_overlapped_slot_does_not_change_c_hat():
    g = gated(adapt=True)
    g.on_slot_done(10, 900 * US, 1 * US, 901 * US, True)
    assert g.c_hat == 150 * US


def test_backoff_sequence_and_decay():
    g = gated(adapt=True, clean_slots_to_decay=4096)
    lens = []
    for _ in range(8):
        g.on_chunk_done(0, g.w_hat[0] + 1, False)
        lens.append(g.backoff_len)
    assert lens == [8, 16, 32, 64, 128, 256, 512, 512]
    assert g.decide(0, 10**9, True, g.backoff_until - 1) is None     # R2
    for s in range(4096):
        g.on_slot_done(1000 + s, 1, 1, 2, False)
    assert g.backoff_len == 256
    for s in range(4096 * 10):
        g.on_slot_done(10_000 + s, 1, 1, 2, False)
    assert g.backoff_len == 8


# ------------------------------------------------------------------ keep-alive wrapper

def keepalive(inner=None, **kw):
    from slotguard.policy import KeepAlive
    args = dict(w_ns=100 * US, l_ns=20 * US, guard_ns=20 * US, cpu_guard_ns=10 * US)
    args.update(kw)
    return KeepAlive(inner if inner is not None else NoAI(), 9, **args)


def test_keepalive_inner_first_and_r1():
    k = keepalive(FreeRun(3, depth=2))
    assert k.decide(0, T, True, 1) == 3 and k.depth == 2 and k.n_keepalive == 0
    assert k.last_wcet_ns == -1 and k.last_planned_cross is False
    g = gated(beta_ns=300 * US)
    k = keepalive(g)
    c = k.decide(0, 100 * US, True, 1)                 # the inner policy plans a crossing
    assert c is not None and k.last_planned_cross is True and k.last_wcet_ns == g.w_hat[c]
    k = keepalive()
    assert k.depth == 1                                  # NoAI has depth 0
    assert k.decide(0, 10 * T, False, 1) is None        # R1: RAN busy
    assert k.decide(0, 10 * T, True, 1) == 9 and k.n_keepalive == 1


def test_keepalive_r3_r4_boundaries():
    # R3 with beta = 0: now + W + guard <= r_next; equality issues, one ns later refuses
    k = keepalive()
    r = 120 * US
    assert k.decide(0, r, True, 1) == 9
    assert keepalive().decide(1, r, True, 1) is None
    assert k.last_wcet_ns == 100 * US and k.last_planned_cross is False
    # R4: now + L + cpu_guard <= r_next (L above W here so that R4 is the binding rule)
    k = keepalive(w_ns=1 * US, guard_ns=0, l_ns=50 * US)
    assert k.decide(0, 60 * US, True, 1) == 9
    assert keepalive(w_ns=1 * US, guard_ns=0, l_ns=50 * US).decide(1, 60 * US, True, 1) is None


def test_keepalive_min_interval_and_free():
    k = keepalive(min_interval_ns=50 * US)
    assert k.decide(0, 10 * T, True, 1) == 9
    assert k.decide(49 * US, 10 * T, True, 1) is None
    assert k.decide(50 * US, 10 * T, True, 1) == 9 and k.n_keepalive == 2
    f = keepalive(gated=False)
    assert f.decide(0, 1, True, 1) == 9                 # ignores the release
    assert f.last_wcet_ns == -1 and f.last_planned_cross is False
    assert f.decide(0, 1, False, 1) is None             # but never while the RAN runs


def test_keepalive_forwarding_and_backoff():
    g = gated(adapt=True)
    k = keepalive(g)
    k.on_chunk_done(9, 10**9, False)                    # filler: not forwarded
    assert g.n_backoff == 0 and g.w_hat[0] == 50 * US and k.n_backoff == 0
    k.on_chunk_done(0, g.w_hat[0] + 1, False)           # AI chunk: forwarded
    assert g.n_backoff == 1 and k.n_backoff == 1
    k.on_slot_done(10, 10**6, 1, 10**6, False)
    assert g.c_hat > 150 * US


def test_keepalive_leaves_the_static_reservation_its_turn():
    g = gated(static=True)                        # offset in the period: C_hat + J_hat = 180 us
    r_next = 2 * T
    off = r_next - T + 180 * US
    assert g.next_issue_ns(r_next, 2) == off and gated().next_issue_ns(r_next, 2) is None
    k = keepalive(gated(static=True))             # filler W + guard = 120 us
    assert k.decide(off - 119 * US, r_next, True, 2) is None    # would still run at the offset
    assert k.decide(off - 120 * US, r_next, True, 2) == 9       # ends in time
    assert k.decide(off, r_next, True, 2) == 2                  # the static chunk itself
    assert k.inner.next_issue_ns(r_next, 2) is None             # issued: fillers may follow
    assert k.decide(off + 200 * US, r_next, True, 2) == 9
