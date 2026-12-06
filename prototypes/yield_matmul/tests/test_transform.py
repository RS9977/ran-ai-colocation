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


def test_poll_is_uniform_and_per_sm():
    src, _ = T.transform_source(EXAMPLES, "matmul_kernel")
    poll = src[src.index("def _yp_poll"):src.index("def _yp_next")]
    # the flag and the mask entry are each reduced over the program (one value for all
    # warps); the mask is read only for a partial stop (flag 2), at this SM's id
    assert poll.count("tl.max(tl.load(") == 2 and "volatile=True" in poll
    assert "if f == 2:" in poll and "mask_ptr + _yp_smid()" in poll
    assert "%smid" in src
    assert "_yp_redo" not in src and "tl.program_id(0) * _yp_scratch_stride" not in src


def _main_body(src, name="matmul_kernel_yieldable"):
    return src[src.index(f"def {name}"):]


def test_save_publishes_after_state_and_barrier():
    body = _main_body(T.transform_source(EXAMPLES, "matmul_kernel")[0])
    save = body[body.index("_yp_s = tl.atomic_add(_yp_slots"):]
    order = [save.index(x) for x in ("tl.atomic_cas(_yp_slots + _yp_s, 0, 1)",
                                     "tl.store(_yp_scratch + _yp_s * _yp_scratch_stride",
                                     "tl.store(_yp_ctrl + 8 + _YP_NSLOT + _yp_s, _yp_ch)",
                                     "tl.debug_barrier()",
                                     "tl.atomic_xchg(_yp_ctrl + 8 + _yp_s, _yp_tile + 1)",
                                     "tl.atomic_add(_yp_ctrl + 2, 1)")]
    assert order == sorted(order)


def test_resume_reads_past_l1_then_releases_slot():
    for kw in (dict(), dict(restore="where")):
        body = _main_body(T.transform_source(EXAMPLES, "matmul_kernel", **kw)[0])
        assert "_yp_scratch + _yp_slot * _yp_scratch_stride" in body
        assert 'cache_modifier=".cg"' in body
        rel = body.index("tl.atomic_xchg(_yp_slots + _yp_slot, 0)")
        assert body.rindex("tl.debug_barrier()", 0, rel) > body.index('cache_modifier=".cg"')


def test_done_count_after_barrier_and_tiles_from_pool():
    for save in (True, False):
        body = _main_body(T.transform_source(EXAMPLES, "matmul_kernel", save=save)[0])
        i = body.index("tl.atomic_add(_yp_ctrl + 1, 1)")
        assert body[:i].rstrip().endswith("tl.debug_barrier()")
        # tiles come from _yp_next (saved tiles first, then the counter); only the
        # chunked form waits for the launch's last tiles and has a save path
        assert f"_YP_NSLOT, {int(save)})" in body
        assert ("_yp_s = tl.atomic_add(_yp_slots" in body) == save


def test_new_parameters():
    src, _ = T.transform_source(EXAMPLES, "attn_fwd_kernel")
    head = src[src.index("def attn_fwd_kernel_yieldable("):].split("\n")[0]
    for p_ in T.NEW_PARAMS:
        assert p_ in head
    for c in T.CONSTEXPR_PARAMS:
        assert f"{c}: tl.constexpr" in head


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


def test_live_count_keeps_a_launch_from_emptying():
    for save in (True, False):
        src = T.transform_source(EXAMPLES, "matmul_kernel", save=save)[0]
        body = _main_body(src)
        # every program counts itself in at the start and out at the end, unless it
        # already left through _yp_leave (gone)
        # (programs of the stream-ordered launch only; rejoin programs have _yp_aux = 1)
        assert body.index("tl.atomic_add(_yp_ctrl + 3, 1)") < body.index("_yp_next(")
        assert "tl.atomic_add(_yp_ctrl + 3, 1)\n        tl.atomic_add(_yp_ctrl + 4, 1)" in body
        assert ("if (_yp_gone == 0) & (_yp_aux == 0):\n        tl.atomic_add(_yp_ctrl + 3, -1)"
                in body)
        # a mask stop (2) goes through _yp_leave; a global stop (1) always stops
        nxt = src[src.index("def _yp_next"):]
        assert "elif (p == 2) & (stay == 0):" in nxt
        assert "_yp_leave(ctrl, slots, aux, expect, NSLOT)" in nxt
        if save:
            assert "elif (_yp_p == 2) & (_yp_stay == 0):" in body
    leave = src[src.index("def _yp_leave"):src.index("def _yp_next")]
    assert "if left == 1:" in leave and "tl.atomic_add(ctrl + 3, 1)" in leave
    assert "if aux == 0:" in leave and "if _yp_rd(ctrl + 4) >= expect:" in leave


def test_aux_is_not_specialized():
    src, _ = T.transform_source(EXAMPLES, "matmul_kernel")
    assert '@triton.jit(do_not_specialize=["_yp_aux", "_yp_expect"])' in src


def test_claims_spread_over_pending_tiles():
    # concurrent claimers take tickets so they do not all CAS the same entry
    src, _ = T.transform_source(EXAMPLES, "matmul_kernel")
    nxt = src[src.index("def _yp_next"):]
    assert "tl.atomic_add(ctrl + 5, 1) % cnt" in nxt
    assert "tl.cumsum(has, 0) == t + 1" in nxt
    assert "tl.argmax(v, 0)" not in nxt


def test_activation_escalates_and_host_releases_with_cas():
    import pathlib
    g = (pathlib.Path(__file__).parent.parent / "llm" / "guarded.py").read_text()
    act = g[g.index("def act_kernel"):]
    assert "_go_escalate(flag_ptr)" in act
    esc = g[g.index("def _go_escalate"):g.index("def release_partial_kernel")]
    assert "tl.atomic_cas(flag_ptr, 2, 1)" in esc
    rel = g[g.index("def release_partial_kernel"):g.index("def resnorm_kernel")]
    assert "tl.atomic_cas(flag_ptr, 2, 0)" in rel
    # the other short ops keep running under a partial stop
    for k in ("def resnorm_kernel", "def rope_kernel"):
        body = g[g.index(k):]
        body = body[:body.index("@triton.jit") if "@triton.jit" in body else len(body)]
        assert "_go(flag_ptr)" in body and "_go_escalate" not in body


def test_no_prune_while_a_partial_stop_is_up():
    # an escalated op exits early; its ended launch must not be taken as complete
    import pathlib
    p = (pathlib.Path(__file__).parent.parent / "llm" / "preempt.py").read_text()
    prune = p[p.index("def prune"):p.index("def raise_stop")]
    assert "if self.partial_up:\n            return []" in prune
    end = p[p.index("def end_partial"):p.index("def _rejoin")]
    assert end.index("self.partial_up = False") < end.index("check_and_reissue")
