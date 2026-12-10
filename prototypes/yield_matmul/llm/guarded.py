"""The LLM's short ops as stoppable Triton kernels (LLM step 2b).

Each program first reads the stop flag (the same device flag the yieldable kernels
poll, reduced so that all warps agree). If it is raised, the program exits without
doing anything. Otherwise, unless its own "done" mark is already set by an earlier
launch, it does its rows, sets its mark and adds 1 to the op's done counter. The op is
complete when the counter equals the number of programs.

A stopped op is launched again with the same marks, so only the programs that did not
run do their rows: an op longer than the window between two slots still progresses.
Every kernel writes out of place, so inputs are never overwritten. The arithmetic follows
the PyTorch / Hugging Face bf16 code: each rounding to bf16 happens where PyTorch rounds.

A global stop (flag 1) stops them. A partial stop (flag 2, the SMs of a mask) does not
stop resnorm and rope: a short op that skipped the rows of its programs on masked SMs
would leave its output incomplete while the next op, running on the other SMs, reads
it. Their programs last microseconds, and the slot's stream has the higher priority
when the block scheduler fills a freed SM.

The activation is different: at 4 x 2048 it streams ~440 MB (~0.5 ms) and saturates
memory bandwidth, which slows the slot on its freed SMs as much as sharing SMs would.
So if it starts while a partial stop is up, it escalates the stop to a global one
(flag 2 -> 1 with a compare-and-swap) and exits: every op behind it then stops too, and
the host re-issues them after the slot. The host lowers a partial stop with a
compare-and-swap as well (2 -> 0), so it cannot overwrite an escalation; it sees one
and re-issues instead of rejoining.
"""
import triton
import triton.language as tl


@triton.jit
def _go(flag_ptr):
    f = tl.load(flag_ptr + tl.zeros([128], dtype=tl.int32), volatile=True)
    return tl.max(f, 0) != 1


@triton.jit
def _go_escalate(flag_ptr):
    """_go for memory-bound ops: a partial stop (2) becomes a global one (1)."""
    f = tl.max(tl.load(flag_ptr + tl.zeros([128], dtype=tl.int32), volatile=True), 0)
    if f == 2:
        f = tl.atomic_cas(flag_ptr, 2, 1)      # the old value: 2 (escalated here), 0 or 1
        if f == 2:
            f = f - 1
    return f == 0


@triton.jit
def release_partial_kernel(flag_ptr, out_ptr):
    """Lower a partial stop (2 -> 0) unless it was escalated; out = the old value."""
    tl.store(out_ptr, tl.atomic_cas(flag_ptr, 2, 0))


@triton.jit
def resnorm_kernel(h_ptr, d_ptr, w_ptr, hout_ptr, x_ptr, M, N, eps, flag_ptr, done_ptr,
                   pdone_ptr, HAS_D: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    """hout = h + d (if HAS_D); x = rmsnorm(hout) * w, for ROWS rows per program."""
    pid = tl.program_id(0)
    if _go(flag_ptr) & (tl.load(pdone_ptr + pid, volatile=True) == 0):
        cols = tl.arange(0, BLOCK)
        m = cols < N
        w = tl.load(w_ptr + cols, mask=m, other=0.0)
        for i in range(ROWS):
            row = pid * ROWS + i
            if row < M:
                h = tl.load(h_ptr + row * N + cols, mask=m, other=0.0)
                if HAS_D:
                    d = tl.load(d_ptr + row * N + cols, mask=m, other=0.0)
                    h = (h.to(tl.float32) + d.to(tl.float32)).to(h_ptr.dtype.element_ty)
                    tl.store(hout_ptr + row * N + cols, h, mask=m)
                hf = h.to(tl.float32)
                var = tl.sum(hf * hf, 0) / N
                n = (hf * tl.rsqrt(var + eps)).to(h_ptr.dtype.element_ty)
                x = (w.to(tl.float32) * n.to(tl.float32)).to(h_ptr.dtype.element_ty)
                tl.store(x_ptr + row * N + cols, x, mask=m)
        tl.store(pdone_ptr + pid, 1)
        tl.atomic_add(done_ptr, 1)


@triton.jit
def rope_kernel(qkv_ptr, cos_ptr, sin_ptr, q_ptr, k_ptr, M, S, H, HKV, stride_qkv,
                flag_ptr, done_ptr, pdone_ptr, D: tl.constexpr, NH: tl.constexpr,
                ROWS: tl.constexpr):
    """q, k = rotary(q, k) for ROWS tokens per program; q, k taken from the fused QKV
    output. Follows HF: q*cos and rotate_half(q)*sin are each rounded, then added."""
    pid = tl.program_id(0)
    if _go(flag_ptr) & (tl.load(pdone_ptr + pid, volatile=True) == 0):
        hh = tl.arange(0, NH)[:, None]
        dd = tl.arange(0, D // 2)[None, :]
        mh = hh < H + HKV
        for i in range(ROWS):
            t = pid * ROWS + i
            if t < M:
                pos = t % S
                base = qkv_ptr + t * stride_qkv + hh * D
                x1 = tl.load(base + dd, mask=mh, other=0.0)
                x2 = tl.load(base + D // 2 + dd, mask=mh, other=0.0)
                c = tl.load(cos_ptr + pos * D + dd)
                s = tl.load(sin_ptr + pos * D + dd)
                ty = x1.dtype
                a1 = (x1.to(tl.float32) * c.to(tl.float32)).to(ty).to(tl.float32)
                b1 = (-x2.to(tl.float32) * s.to(tl.float32)).to(ty).to(tl.float32)
                a2 = (x2.to(tl.float32) * c.to(tl.float32)).to(ty).to(tl.float32)
                b2 = (x1.to(tl.float32) * s.to(tl.float32)).to(ty).to(tl.float32)
                o1 = (a1 + b1).to(ty)
                o2 = (a2 + b2).to(ty)
                isq = hh < H
                qo = q_ptr + t * H * D + hh * D + dd
                tl.store(qo, o1, mask=isq)
                tl.store(qo + D // 2, o2, mask=isq)
                isk = (hh >= H) & mh
                ko = k_ptr + t * HKV * D + (hh - H) * D + dd
                tl.store(ko, o1, mask=isk)
                tl.store(ko + D // 2, o2, mask=isk)
        tl.store(pdone_ptr + pid, 1)
        tl.atomic_add(done_ptr, 1)


@triton.jit
def act_kernel(gu_ptr, a_ptr, M, inter, stride_gu, flag_ptr, done_ptr, pdone_ptr,
               ROWS: tl.constexpr, BLOCK: tl.constexpr):
    """a = silu(gate) * up, with gate and up the two halves of the fused projection."""
    pid = tl.program_id(0)
    cb = tl.program_id(1)
    p = pid * tl.num_programs(1) + cb
    if _go_escalate(flag_ptr) & (tl.load(pdone_ptr + p, volatile=True) == 0):
        c = cb * BLOCK + tl.arange(0, BLOCK)
        m = c < inter
        for i in range(ROWS):
            r = pid * ROWS + i
            if r < M:
                g = tl.load(gu_ptr + r * stride_gu + c, mask=m, other=0.0)
                u = tl.load(gu_ptr + r * stride_gu + inter + c, mask=m, other=0.0)
                gf = g.to(tl.float32)
                sg = (gf * tl.sigmoid(gf)).to(g.dtype)
                tl.store(a_ptr + r * inter + c,
                         (sg.to(tl.float32) * u.to(tl.float32)).to(g.dtype), mask=m)
        tl.store(pdone_ptr + p, 1)
        tl.atomic_add(done_ptr, 1)


@triton.jit
def decode_attn_kernel(q_ptr, k_ptr, v_ptr, o_ptr, C, scale, H, G, s_kb, s_kc, s_kh,
                       flag_ptr, done_ptr, pdone_ptr, D: tl.constexpr, BLOCK_N: tl.constexpr):
    """Decode attention: one query token per sequence against keys [0, C) of the cache.
    q, o are [B, H, D]; k, v are the cache [B, C_max, Hkv, D]. One program per (b, h),
    with an online softmax over blocks of BLOCK_N keys (fp32), output rounded to bf16.
    It streams the whole KV cache (about 270 MB per layer at 128 x 2048) and saturates
    memory bandwidth like the activation, so it escalates a partial stop as well."""
    pid = tl.program_id(0)
    if _go_escalate(flag_ptr) & (tl.load(pdone_ptr + pid, volatile=True) == 0):
        b = pid // H
        h = pid % H
        kh = h // G
        d = tl.arange(0, D)
        q = tl.load(q_ptr + pid * D + d).to(tl.float32)
        m_i = tl.max(tl.full([BLOCK_N], -float("inf"), tl.float32), 0)
        l_i = tl.sum(tl.zeros([BLOCK_N], tl.float32), 0)
        acc = tl.zeros([D], tl.float32)
        for start in range(0, C, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            mn = n < C
            off = b * s_kb + n[:, None] * s_kc + kh * s_kh + d[None, :]
            k = tl.load(k_ptr + off, mask=mn[:, None], other=0.0).to(tl.float32)
            s = tl.sum(k * q[None, :], 1) * scale
            s = tl.where(mn, s, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(s, 0))
            p = tl.exp(s - m_new)
            alpha = tl.exp(m_i - m_new)
            v = tl.load(v_ptr + off, mask=mn[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, 0)
            l_i = l_i * alpha + tl.sum(p, 0)
            m_i = m_new
        tl.store(o_ptr + pid * D + d, (acc / l_i).to(o_ptr.dtype.element_ty))
        tl.store(pdone_ptr + pid, 1)
        tl.atomic_add(done_ptr, 1)


@triton.jit
def kv_write_kernel(k_ptr, qkv_ptr, ck_ptr, cv_ptr, M, v_off, stride_qkv, flag_ptr,
                    done_ptr, pdone_ptr, KV: tl.constexpr, ROWS: tl.constexpr):
    """Decode: write each token's rotated key k [M, KV] and its value (columns
    [v_off, v_off + KV) of the fused QKV output) to the cache rows ck, cv [M, KV]."""
    pid = tl.program_id(0)
    if _go(flag_ptr) & (tl.load(pdone_ptr + pid, volatile=True) == 0):
        c = tl.arange(0, KV)
        for i in range(ROWS):
            r = pid * ROWS + i
            if r < M:
                tl.store(ck_ptr + r * KV + c, tl.load(k_ptr + r * KV + c))
                tl.store(cv_ptr + r * KV + c, tl.load(qkv_ptr + r * stride_qkv + v_off + c))
        tl.store(pdone_ptr + pid, 1)
        tl.atomic_add(done_ptr, 1)
