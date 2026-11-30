import torch

from slotguard.tenants import MatmulTenant, MemcpyTenant, MlpTenant, Slowed


def test_matmul_chunks_reproduce_product():
    t = MatmulTenant(64, [16, 32, 64], device="cpu")
    for _ in range(64 // 16):
        t.launch(0)
    assert torch.allclose(t.C, t.A @ t.B, rtol=1e-4, atol=1e-4)
    t.C.zero_()
    for _ in range(2):
        t.launch(1)
    assert torch.allclose(t.C, t.A @ t.B, rtol=1e-4, atol=1e-4)
    assert t.verify()["ok"]


def test_matmul_verify_detects_corruption():
    t = MatmulTenant(64, [16, 64], device="cpu")
    t.launch(1)
    assert t.verify()["ok"]
    t.C.add_(1.0)
    assert not t.verify()["ok"]


def test_work_units_additive():
    t = MatmulTenant(64, [16, 32, 64], device="cpu")
    assert 4 * t.work_units(0) == 2 * t.work_units(1) == t.work_units(2)
    m = MemcpyTenant(8, [2, 4, 8], device="cpu")
    assert 4 * m.work_units(0) == m.work_units(2)


def test_mlp_eager_steps_lower_loss():
    t = MlpTenant(256, 512, 16, 0.01, [64, 256], device="cpu", capture=False, n_data=4096)
    before = t.eval_loss()
    for i in range(200):
        t.launch(i % 2)
    v = t.verify()
    assert v["ok"] and v["loss_after"] < before and v["steps"] == 200
    assert t.work_units(1) == 256


def test_memcpy_copies_and_verifies():
    m = MemcpyTenant(8, [2, 8], device="cpu")
    assert m.verify()["ok"]
    m.launch(1)
    assert torch.equal(m.dst, m.src) and m.verify()["ok"]
    m.dst[4099 * 3] ^= 1
    assert not m.verify()["ok"]


class Recorder:
    name, rungs = "rec", [1, 2, 4]

    def __init__(self):
        self.calls = []

    def work_units(self, i):
        return float(self.rungs[i])

    def launch(self, i):
        self.calls.append(i)

    def verify(self):
        return {"ok": True}


def test_slowed_launches_next_rung_and_reports_requested():
    r = Recorder()
    s = Slowed(r, from_chunk=2)
    for _ in range(4):
        s.launch(0)
    s.launch(2)
    assert r.calls == [0, 0, 1, 1, 2]
    assert s.work_units(0) == 1.0 and s.verify()["ok"]
