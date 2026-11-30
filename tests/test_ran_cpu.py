import inspect
import re

import pytest
import torch

from slotguard import ran
from slotguard.ran import PRESETS, build_ran, checksum, levels_for


@pytest.mark.parametrize("preset", ["S", "M", "L"])
def test_presets_build_and_run(preset):
    r = build_ran(preset, device="cpu", capture=False)
    p = r.pipeline
    assert r.graphs == [None, None] and r.n_kernels is None
    assert p.Y.shape == (4, 14, 3276) and p.H.shape == (4, 3276)
    assert p.xeq.shape == (12, 3276) and p.llr.shape == (12 * 3276 * 4,)
    assert p.total.shape == (PRESETS[preset]["n_bits"],)
    assert p.c2v.shape == (3 * PRESETS[preset]["n_bits"],)
    r.run_eager(0)
    a = checksum(r.out[0])
    r.run_eager(0)
    assert checksum(r.out[0]) == pytest.approx(a, rel=1e-6)
    assert torch.isfinite(r.out[0]).all()


def test_light_level_does_not_touch_ldpc_state():
    r = build_ran("S", device="cpu", capture=False)
    r.run_eager(0)
    tot, c2v = r.pipeline.total.clone(), r.pipeline.c2v.clone()
    r.run_eager(1)
    assert torch.equal(tot, r.pipeline.total) and torch.equal(c2v, r.pipeline.c2v)


def test_ldpc_edges_layout():
    r = build_ran("S", device="cpu", capture=False)
    vi = r.pipeline.var_idx
    assert torch.equal(torch.bincount(vi), torch.full((PRESETS["S"]["n_bits"],), 3))


def test_substitution_cpu():
    r = build_ran("S", device="cpu", capture=False, substitute=["ldpc"])
    assert r.substitutions == ["ldpc"]
    r.run_eager(0)


def test_no_sync_ops_in_slot_functions():
    src = inspect.getsource(ran._Pipeline)
    for bad in ("torch.linalg", ".item(", "nonzero", "topk", "masked_select", ".cpu("):
        assert bad not in src, bad
    assert not re.search(r"\[[^\]]*(==|>|<)[^\]]*\]", src)   # no boolean-mask indexing


def test_levels_for():
    assert levels_for("DDDDU", 10).tolist() == [1, 1, 1, 1, 0, 1, 1, 1, 1, 0]
    assert levels_for("U", 3).tolist() == [0, 0, 0]
