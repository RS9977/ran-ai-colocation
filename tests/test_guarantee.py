"""The bound R <= C_hat + beta + J_hat on the simulator (DESIGN 7.5 rows 2 to 4).

Bounds are built analytically from the simulator constants, plus a slack for loop granularity.
"""

import math
import random

import numpy as np
import pytest

from slotguard.analysis import Block, summarize_block
from slotguard.backend_sim import SimBackend, SimSpec, default_spec
from slotguard.clock import FakeClock
from slotguard.dispatcher import levels_for, run_block
from slotguard.policy import FreeRun, Gated

US = 1000
T = 500 * US
D = 1500 * US
SLACK = 16 * US          # 8 ticks of the FakeClock
N = 200


def bounds(sp: SimSpec):
    c_hat = int(sp.ran_service_us[0][1] * US) + SLACK
    j_hat = int(sp.ran_launch_us[1] * US) + SLACK
    l_hat = [int(sp.ai_launch_us[1] * US) + 2 * US for _ in sp.ai_service_us]
    w_hat = [int((sp.ai_launch_us[1] + hi) * US) + SLACK for _, hi in sp.ai_service_us]
    return c_hat, j_hat, w_hat, l_hat


def gated(sp, beta_ns=0, **kw):
    c, j, w, ll = bounds(sp)
    return Gated(w_hat_ns=w, l_hat_ns=ll, c_hat_ns=c, j_hat_ns=j, period_ns=T, deadline_ns=D,
                 beta_ns=beta_ns, **kw)


def run(sp, pol, levels=None, n=N):
    clk = FakeClock()
    return run_block(SimBackend(clk, sp), clk, pol, n_slots=n, period_ns=T, levels=levels)


def resp(log):
    fin = log.s_done_ns >= 0
    R = np.where(fin, log.s_done_ns - log.s_release_ns, np.iinfo(np.int64).max)
    J = log.s_submit_done_ns - log.s_release_ns
    X = log.s_done_ns - log.s_submit_done_ns
    return R, J, X


def audit(log, c_hat, j_hat):
    R, J, X = resp(log)
    assert J.max() <= j_hat, "A2 audit failed: increase SLACK only after counting now() calls"
    dur = log.c_done_ns - log.c_issue_ns
    unplanned = (log.c_planned_cross == 0) & (log.c_done_ns >= 0)
    assert (dur[unplanned] <= log.c_wcet_us[unplanned] * 1000).all(), "A1 (chunk) audit failed"
    prev_idle = np.ones(R.size, bool)
    prev_idle[1:] = (log.s_done_ns[:-1] >= 0) & (log.s_done_ns[:-1] <= log.s_submit_start_ns[1:])
    sel = (log.s_ai_out == 0) & prev_idle
    assert X[sel].max() <= c_hat, "A1 (slot) audit failed"


def random_spec(rng: random.Random, discipline: str, seed: int) -> SimSpec:
    c_hi = rng.uniform(60, 220)
    n = rng.randint(3, 8)
    hs = sorted(rng.uniform(20, 3000) for _ in range(n))
    return SimSpec(ran_service_us=[(0.8 * c_hi, c_hi), (0.3 * c_hi, 0.4 * c_hi)],
                   ran_launch_us=(10, rng.uniform(12, 30)),
                   ai_service_us=[(0.9 * h, h) for h in hs], ai_launch_us=(10, 20),
                   discipline=discipline, seed=seed)


@pytest.mark.parametrize("case", range(100))
def test_random_cases_bound_holds(case):
    rng = random.Random(1000 + case)
    sp = random_spec(rng, "fifo" if case % 2 else "prio", case)
    c, j, _, _ = bounds(sp)
    beta = int(rng.uniform(0, D - c - j))
    pol = gated(sp, beta)
    log = run(sp, pol)
    audit(log, c, j)
    R, _, _ = resp(log)
    assert R.max() <= c + pol.beta_ns + j
    assert (R <= D).all() and log.s_dropped.sum() == 0


@pytest.mark.parametrize("penalty", [0.5, 2.0])
@pytest.mark.parametrize("discipline", ["fifo", "prio"])
def test_beta0_holds_under_overlap_penalty(cfg, penalty, discipline):
    sp = default_spec("matmul", cfg, discipline=discipline, seed=7)
    sp.overlap_penalty = penalty
    c, j, _, _ = bounds(sp)
    log = run(sp, gated(sp, 0))
    assert log.s_ai_out.sum() == 0 and log.c_issue_ns.size > 0
    R, _, _ = resp(log)
    assert R.max() <= c + j


@pytest.mark.parametrize("discipline", ["fifo", "prio"])
def test_naive_long_chunk_misses(discipline):
    sp = SimSpec(ran_service_us=[(130, 160), (50, 65)], ran_launch_us=(15, 25),
                 ai_service_us=[(4900, 5000)], ai_launch_us=(15, 20), discipline=discipline)
    log = run(sp, FreeRun(0, depth=2))
    R, _, _ = resp(log)
    assert ((R > D) | (log.s_dropped == 1)).sum() > 0


def _meta_block(log, bound_us, c_hat, j_hat):
    arrays = {k: getattr(log, k) for k in ("s_level", "s_release_ns", "s_submit_start_ns",
                                           "s_submit_done_ns", "s_done_ns", "s_gpu_span_us",
                                           "s_ai_out", "s_cpu_stall", "s_dropped", "s_warmup")}
    arrays.update(c_rung=log.c_rung_idx, c_issue_ns=log.c_issue_ns,
                  c_launch_done_ns=log.c_launch_done_ns, c_done_ns=log.c_done_ns,
                  c_wcet_us=log.c_wcet_us, c_next_release_ns=log.c_next_release_ns,
                  c_planned_cross=log.c_planned_cross)
    meta = {"mode": "slotguard", "deadline_us": 1500.0, "tight_deadline_us": 500.0,
            "period_us": 500.0, "bound_us": bound_us, "c_hat_us": c_hat, "j_hat_us": j_hat,
            "rungs": [], "work_units": [], "valid": True}
    return Block("mem", arrays, meta, log.loop_hist)


def test_beta_positive_with_penalty_can_break_bound_and_is_counted(cfg):
    broke = 0
    for seed in range(6):
        sp = default_spec("matmul", cfg, discipline="prio", seed=seed)
        sp.overlap_penalty = 3.0
        c, j, _, _ = bounds(sp)
        pol = gated(sp, 800 * US)
        log = run(sp, pol)
        bound = (c + pol.beta_ns + j) / US
        row = summarize_block(_meta_block(log, bound, c / US, j / US), {})
        R, _, _ = resp(log)
        if R.max() > c + pol.beta_ns + j:
            broke += 1
            assert row["n_bound_viol"] > 0
    assert broke >= 1


def _overruns(log):
    dur = (log.c_done_ns - log.c_issue_ns) / 1000.0
    m = (log.c_planned_cross == 0) & (log.c_done_ns >= 0) & np.isfinite(log.c_wcet_us)
    return m & (dur > log.c_wcet_us)


def test_slow_tenant_overruns_and_adaptation(cfg):
    sp = default_spec("matmul", cfg, discipline="prio", seed=3)
    sp.slow_factor, sp.slow_from = 2.0, 0
    log = run(sp, gated(sp, 0), n=400)
    assert _overruns(log).sum() > 0
    pol = gated(sp, 0, adapt=True)
    log = run(sp, pol, n=400)
    assert pol.n_backoff > 0 and log.n_backoff == pol.n_backoff
    ov = _overruns(log)
    half = log.c_issue_ns >= log.s_release_ns[200]
    assert ov[half].sum() == 0


def test_beta_above_period_outstanding_slots(cfg):
    sp = default_spec("matmul", cfg, discipline="fifo", seed=4)
    c, j, _, _ = bounds(sp)
    beta = min(1200 * US, D - c - j)
    assert beta > T
    log = run(sp, gated(sp, beta))
    assert log.max_ran_outstanding <= math.ceil(beta / T) + 1
    R, _, _ = resp(log)
    assert R.max() <= c + beta + j


def test_static_bound_and_dynamic_beats_static_under_variable_load(cfg):
    sp = default_spec("matmul", cfg, discipline="prio", seed=5)
    c, j, _, _ = bounds(sp)
    lv = levels_for("DDDDU", N)
    st_pol = gated(sp, 0, static=True)
    st = run(sp, st_pol, levels=lv)
    dy = run(sp, gated(sp, 0), levels=lv)
    for log in (st, dy):
        R, _, _ = resp(log)
        assert R.max() <= c + j
    rungs = cfg.tenants.matmul.rungs

    def work(log):
        return sum(rungs[i] for i, d in zip(log.c_rung_idx, log.c_done_ns) if d >= 0)
    assert work(dy) > work(st)
    stU = run(sp, gated(sp, 0, static=True))
    R, _, _ = resp(stU)
    assert R.max() <= c + j


# ------------------------------------------------------------------ keep-alive (opt-in)

def _with_filler(sp, svc=(70, 80)):
    # one AI rung of 380 to 400 us: it never fits the gap at beta = 0 (as on the laptop, where
    # no rung fits), so the filler gets the idle part of the period; at beta > 0 both run
    sp.ai_service_us = [(380, 400)]
    sp.ka_service_us = svc
    return sp


def _ka(sp, inner, slow_factor=1.0):
    from slotguard.policy import KeepAlive
    hi = sp.ka_service_us[1] / slow_factor
    w = int((sp.ka_launch_us[1] + hi) * US) + SLACK
    return KeepAlive(inner, len(sp.ai_service_us), w_ns=w,
                     l_ns=int(sp.ka_launch_us[1] * US) + 2 * US, guard_ns=20 * US,
                     cpu_guard_ns=10 * US)


@pytest.mark.parametrize("discipline", ["fifo", "prio"])
@pytest.mark.parametrize("beta_us", [0, 200])
def test_keepalive_gated_keeps_the_bound(cfg, discipline, beta_us):
    sp = _with_filler(default_spec("matmul", cfg, discipline=discipline, seed=9))
    c, j, _, _ = bounds(sp)
    inner = gated(sp, beta_us * US)
    pol = _ka(sp, inner)
    log = run(sp, pol, n=400)
    ka = log.c_rung_idx == len(sp.ai_service_us)
    assert ka.sum() > 50 and pol.n_keepalive == ka.sum()
    if beta_us:
        assert (~ka).sum() > 10                         # AI chunks ran as well
    assert (log.c_planned_cross[ka] == 0).all()        # a filler is never planned to cross
    audit(log, c, j)                                    # includes the filler's own bound
    R, _, _ = resp(log)
    assert R.max() <= c + inner.beta_ns + j
    assert log.s_dropped.sum() == 0


def test_slow_filler_is_audited_apart_from_ai_chunks(cfg):
    sp = _with_filler(default_spec("matmul", cfg, discipline="prio", seed=10), (150, 160))
    pol = _ka(sp, gated(sp, 200 * US), slow_factor=2.0)   # bound computed for an 80 us filler
    log = run(sp, pol, n=400)
    ka = log.c_rung_idx == len(sp.ai_service_us)
    assert ka.sum() > 0 and (~ka).sum() > 0
    block = _meta_block(log, None, None, None)
    rungs = [256]
    block.arrays["c_rung"] = np.asarray(rungs + [0], np.int32)[log.c_rung_idx]
    block.meta.update(rungs=rungs, work_units=[3.0], warmup_slots=0, n_slots_total=400)
    row = summarize_block(block, {})
    assert row["n_ka_overrun"] > 0 and row["n_overrun"] == 0
    assert row["n_keepalive"] == int(ka.sum()) and row["n_chunks"] == int((~ka).sum())
    done = (log.c_done_ns >= 0) & (log.c_done_ns <= 400 * T) & ~ka
    assert row["ai_work_per_s"] == pytest.approx(3.0 * done.sum() / (400 * T / 1e9))


def test_keepalive_does_not_take_the_static_reservation_turn(cfg):
    sp = default_spec("matmul", cfg, discipline="prio", seed=5)
    sp.ka_service_us = (20, 25)          # short enough to fit after the static chunk
    c, j, _, _ = bounds(sp)
    plain = run(sp, gated(sp, 0, static=True))
    pol = _ka(sp, gated(sp, 0, static=True))
    log = run(sp, pol)
    ka = log.c_rung_idx == len(sp.ai_service_us)
    assert ka.sum() > 50
    assert (~ka).sum() == plain.c_issue_ns.size > 150         # one static chunk per slot
    R, _, _ = resp(log)
    assert R.max() <= c + j


@pytest.mark.parametrize("discipline", ["fifo", "prio"])
@pytest.mark.parametrize("beta_us", [0, 200])
def test_keepalive_free_keeps_the_bound_with_the_filler_inside_c_hat(cfg, discipline, beta_us):
    # The free-running filler (what calibrate / run / demo use) ignores the release. It is one
    # more non-preemptive chunk: at a release at most one chunk is outstanding (depth 1), either
    # an AI chunk (blocking <= beta by R3) or one filler, whose blocking is inside C_hat because
    # C_1 is measured with the filler running. C_hat := C + W_filler; a release delayed by a
    # filler launch call is inside J_hat := J + L_filler.
    from slotguard.policy import KeepAlive
    sp = _with_filler(default_spec("matmul", cfg, discipline=discipline, seed=9))
    c, j, w, ll = bounds(sp)
    c_hat = c + int(sp.ka_service_us[1] * US)
    j_hat = j + int(sp.ka_launch_us[1] * US)
    inner = Gated(w_hat_ns=w, l_hat_ns=ll, c_hat_ns=c_hat, j_hat_ns=j_hat, period_ns=T,
                  deadline_ns=D, beta_ns=beta_us * US)
    pol = KeepAlive(inner, len(sp.ai_service_us), w_ns=0, l_ns=0, guard_ns=20 * US,
                    cpu_guard_ns=10 * US, gated=False)
    log = run(sp, pol, n=400)
    ka = log.c_rung_idx == len(sp.ai_service_us)
    assert ka.sum() > 400 and pol.n_keepalive == ka.sum()          # several per slot
    if beta_us:
        assert (~ka).sum() > 10                                    # AI chunks ran as well
    assert np.isnan(log.c_wcet_us[ka]).all()                        # no admission bound
    # never two chunks outstanding: AI chunks are never outstanding together with a filler
    assert log.max_ai_outstanding == 1
    fin = log.c_done_ns >= 0
    assert (log.c_issue_ns[1:] >= log.c_done_ns[:-1])[fin[:-1]].all()
    # A1 for AI chunks; A1 for slots with the filler blocking inside C_hat; A2
    unplanned = ~ka & (log.c_planned_cross == 0) & fin
    dur = log.c_done_ns - log.c_issue_ns
    assert (dur[unplanned] <= log.c_wcet_us[unplanned] * 1000).all()
    R, J, X = resp(log)
    prev_idle = np.ones(R.size, bool)
    prev_idle[1:] = (log.s_done_ns[:-1] >= 0) & (log.s_done_ns[:-1] <= log.s_submit_start_ns[1:])
    assert X[prev_idle & (log.s_ai_out == 1)].size > 100            # launched next to a chunk
    if not beta_us:          # beta = 0: a chunk outstanding at a release can only be a filler
        assert X[prev_idle].max() <= c_hat
    assert J.max() <= j_hat
    assert R.max() <= c_hat + inner.beta_ns + j_hat
    assert log.s_dropped.sum() == 0
