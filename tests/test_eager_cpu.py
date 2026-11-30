"""EagerCpuBackend drives the real ran and tenants code through run_block (timings mean nothing)."""
import numpy as np

from slotguard.backend_torch import EagerCpuBackend
from slotguard.clock import PerfClock
from slotguard.dispatcher import run_block
from slotguard.policy import FreeRun
from slotguard.ran import build_ran
from slotguard.tenants import MatmulTenant


def test_eager_cpu_block():
    ran = build_ran("S", device="cpu", capture=False)
    tenant = MatmulTenant(256, [16, 64, 256], device="cpu")
    be = EagerCpuBackend(ran, tenant)
    log = run_block(be, PerfClock(), FreeRun(1, depth=1), n_slots=50, period_ns=50_000_000,
                    stall_ns=10**12, start_delay_ns=1_000_000)
    assert log.s_done_ns.shape == (50,) and (log.s_done_ns > 0).all()
    assert log.completed and log.c_issue_ns.size > 0 and (log.c_done_ns >= 0).all()
    assert np.isfinite(log.s_gpu_span_us).all()
    assert tenant.verify()["ok"]
