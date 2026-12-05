"""CPU-only tests of the source-to-source pass (no GPU, no Triton import needed).

Run from prototypes/yield_matmul:  python -m pytest -q tests
"""
import ast
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location("yp_transform",
                                               os.path.join(ROOT, "yieldpass", "transform.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
EXAMPLES = open(os.path.join(ROOT, "yieldpass", "examples.py")).read()

TEMPLATE = '''
import triton
import triton.language as tl

@triton.jit
def k(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
{body}
'''


def gen(body, **kw):
    return T.transform_source(TEMPLATE.format(body=body), "k", **kw)


def test_matmul_classification():
    src, info = T.transform_source(EXAMPLES, "matmul_kernel")
    assert info["induction"] == ["a_ptrs", "b_ptrs"]
    assert info["state"] == ["accumulator"]
    assert info["grid_axes"] == [0]
    ast.parse(src)


def test_attention_classification():
    src, info = T.transform_source(EXAMPLES, "attn_fwd_kernel")
    assert info["induction"] == ["k_ptrs", "v_ptrs"]
    assert sorted(info["state"]) == ["acc", "l_i", "m_i"]
    assert info["state_shapes"]["acc"] == ["BLOCK_M", "HEAD_DIM"]
    assert info["grid_axes"] == [0, 1]
    assert "tl.program_id(1)" not in src           # 2-D grid flattened into the tile index


@pytest.mark.parametrize("kw", [dict(), dict(inner="split"), dict(restore="where"),
                                dict(save=False)])
def test_variants_parse(kw):
    for fn in ("matmul_kernel", "attn_fwd_kernel"):
        src, _ = T.transform_source(EXAMPLES, fn, **kw)
        ast.parse(src)


def test_induction_rebuilt_per_chunk_not_carried():
    src, _ = T.transform_source(EXAMPLES, "matmul_kernel")
    assert "_yp_ind_a_ptrs = a_ptr +" in src
    assert "a_ptrs = _yp_ind_a_ptrs + " in src


def test_poll_is_uniform_reduction():
    src, _ = T.transform_source(EXAMPLES, "matmul_kernel")
    assert "tl.max(f, 0)" in src and "volatile=True" in src


def test_loop_variant_increment_is_not_induction():
    body = ("    acc = tl.zeros([BLOCK], dtype=tl.float32)\n"
            "    p = x_ptr + tl.arange(0, BLOCK)\n"
            "    s = 1\n"
            "    for i in range(0, N):\n"
            "        acc += tl.load(p)\n"
            "        p += s\n"
            "        s = s + i\n"
            "    tl.store(y_ptr + pid * BLOCK + tl.arange(0, BLOCK), acc)\n")
    # p is bumped by s, which changes inside the loop: p is not an induction variable,
    # so it would have to be saved as state, and a pointer has no tl.zeros shape
    with pytest.raises(T.UnsupportedKernel, match="'p'"):
        gen(body)


def test_rejects_two_loops_and_return():
    two = ("    acc = tl.zeros([BLOCK], dtype=tl.float32)\n"
           "    for i in range(N):\n        acc += 1.0\n"
           "    for j in range(N):\n        acc += 1.0\n")
    with pytest.raises(T.UnsupportedKernel, match="exactly one"):
        gen(two)
    ret = "    if pid > 0:\n        return\n    for i in range(N):\n        pass\n"
    with pytest.raises(T.UnsupportedKernel, match="return"):
        gen(ret)


def test_rejects_kernel_without_state():
    body = ("    p = x_ptr + tl.arange(0, BLOCK)\n"
            "    for i in range(N):\n        tl.store(p, 1.0)\n        p += BLOCK\n")
    with pytest.raises(T.UnsupportedKernel, match="no loop-carried state"):
        gen(body)


LLM_KERNELS = open(os.path.join(ROOT, "llm", "kernels.py")).read()


def test_llm_linear_classification():
    src, info = T.transform_source(LLM_KERNELS, "linear_kernel")
    assert info["induction"] == ["w_ptrs", "x_ptrs"]
    assert info["state"] == ["acc"]
    assert "HAS_BIAS" in src                      # epilogue (bias) kept as written
    ast.parse(src)


def test_llm_causal_attention_classification():
    src, info = T.transform_source(LLM_KERNELS, "attn_causal_kernel")
    assert sorted(info["state"]) == ["acc", "l_i", "m_i"]
    assert info["induction"] == ["k_ptrs", "v_ptrs"]
    assert info["grid_axes"] == [0, 1]
    # the causal loop bound depends on the query block: computed per tile
    assert "_yp_niter = tl.cdiv((hi) - (0), BLOCK_N)" in src
    assert "kv_n" not in info["state"]            # assigned in the loop, not carried
