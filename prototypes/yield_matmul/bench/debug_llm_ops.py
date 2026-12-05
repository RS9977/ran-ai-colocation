"""Host overhead vs GPU time of the LLM's long ops (yieldable kernels vs cuBLAS / SDPA).

GPU time: the GPU is held by a sleep kernel while the host queues N launches, so the
events measure kernel time only.  Host time: wall time of bind + start per launch
(and of the bare Triton launch).  Linear shapes are Qwen2.5-1.5B's, at several token
counts M and tile configurations.  Writes results/<tag>/llm_ops.json.
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
import triton

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from llm.qwen import load_kernels  # noqa: E402
from run_stage1 import env_info  # noqa: E402
from yieldpass import SharedState  # noqa: E402

NS = time.perf_counter_ns
CFGS = {"128x128": dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_M=8, num_warps=8,
                        num_stages=3),
        "64x128": dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=64, GROUP_M=8, num_warps=4,
                       num_stages=4),
        "128x64": dict(BLOCK_M=128, BLOCK_N=64, BLOCK_K=64, GROUP_M=8, num_warps=4,
                       num_stages=4),
        "64x64": dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, GROUP_M=8, num_warps=4,
                      num_stages=4)}
SHAPES = {"qkv": (2048, 1536), "o": (1536, 1536), "gate_up": (17920, 1536),
          "down": (1536, 8960)}             # (N, K): y[M, N] = x[M, K] @ W[N, K]^T


def gpu_us(enqueue, n=20):
    torch.cuda.synchronize()
    torch.cuda._sleep(int(2e8))             # hold the GPU while the host queues work
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    host = []
    for _ in range(n):
        t0 = NS()
        enqueue()
        host.append((NS() - t0) / 1e3)
    e.record()
    torch.cuda.synchronize()
    host.sort()
    return s.elapsed_time(e) * 1e3 / n, host[len(host) // 2]


def main():
    kernels = load_kernels()
    stream = torch.cuda.current_stream()
    shared = SharedState(torch.device("cuda"), stream)
    out = dict(env=env_info(), linear=[], attn=[])
    for M in (512, 2048, 8192):
        x = torch.randn(M, 8960, device="cuda", dtype=torch.bfloat16)
        for name, (N, K) in SHAPES.items():
            xs = x[:, :K].contiguous()
            w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
            y = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            row = dict(op=name, M=M, N=N, K=K)
            for _ in range(3):
                F.linear(xs, w)
            row["cublas_gpu_us"], row["cublas_host_us"] = gpu_us(lambda: F.linear(xs, w))
            for cname, c in CFGS.items():
                grid = (triton.cdiv(M, c["BLOCK_M"]) * triton.cdiv(N, c["BLOCK_N"]),)
                for poll in (None, 4):
                    tag = f"{cname}_{'L1' if poll is None else 'k4'}"

                    def bind(c=c, grid=grid, poll=poll):
                        return kernels["linear"].bind(
                            grid, xs, w, y, y, M, N, K, xs.stride(0), xs.stride(1),
                            w.stride(0), w.stride(1), y.stride(0), y.stride(1),
                            poll_every=poll, shared=shared, HAS_BIAS=False, **c)
                    try:
                        bind().start()             # compile
                        torch.cuda.synchronize()
                        g, h = gpu_us(lambda: bind().start())
                        lz = bind()
                        _, hl = gpu_us(lz._launch)
                        row[tag] = dict(gpu_us=g, host_bind_start_us=h, host_launch_us=hl,
                                        tiles=grid[0])
                    except Exception as ex:          # e.g. out of shared memory
                        row[tag] = dict(error=str(ex)[:200])
            ok = {k: v["gpu_us"] for k, v in row.items() if isinstance(v, dict) and "gpu_us" in v}
            best = min(ok, key=ok.get)
            print(f"M={M:5d} {name:8s} cublas {row['cublas_gpu_us']:7.1f} us "
                  f"(host {row['cublas_host_us']:.1f}) | best {best} {ok[best]:7.1f} us | "
                  + " ".join(f"{k}={v:.0f}" for k, v in ok.items()), flush=True)
            out["linear"].append(row)
    # attention (causal, 12 query heads, 2 KV heads, D=128)
    for B, S in ((1, 512), (1, 2048), (4, 2048)):
        H, Hkv, D = 12, 2, 128
        qq = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16)
        kk = torch.randn(B, S, Hkv, D, device="cuda", dtype=torch.bfloat16)
        vv = torch.randn(B, S, Hkv, D, device="cuda", dtype=torch.bfloat16)
        o = torch.empty_like(qq)
        row = dict(B=B, S=S)
        qt, kt, vt = (t.transpose(1, 2) for t in (qq, kk, vv))
        kr, vr = kt.repeat_interleave(6, 1), vt.repeat_interleave(6, 1)
        sdpa = lambda: F.scaled_dot_product_attention(qt, kr, vr, is_causal=True)  # noqa: E731
        sdpa()
        row["sdpa_gpu_us"], row["sdpa_host_us"] = gpu_us(sdpa)
        for bm, bn, nw, ns in ((128, 64, 8, 2), (64, 64, 4, 2), (128, 32, 8, 2)):
            for poll in (None, 4):
                tag = f"{bm}x{bn}w{nw}_{'L1' if poll is None else 'k4'}"
                grid = (triton.cdiv(S, bm), B * H)

                def bind(bm=bm, bn=bn, nw=nw, ns=ns, grid=grid, poll=poll):
                    return kernels["attn"].bind(
                        grid, qq, kk, vv, o, D ** -0.5, *qq.stride()[:3], *kk.stride()[:3],
                        *vv.stride()[:3], *o.stride()[:3], H, H // Hkv, S,
                        poll_every=poll, shared=shared, BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=D,
                        num_warps=nw, num_stages=ns)
                try:
                    bind().start()
                    torch.cuda.synchronize()
                    g, h = gpu_us(lambda: bind().start())
                    row[tag] = dict(gpu_us=g, host_bind_start_us=h)
                except Exception as ex:
                    row[tag] = dict(error=str(ex)[:200])
        print(json.dumps(row), flush=True)
        out["attn"].append(row)
    tag = f"{out['env']['gpu'].replace(' ', '_')}-{time.strftime('%Y%m%d-%H%M%S')}"
    d = os.path.join(HERE, "..", "results", tag)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "llm_ops.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.join(d, "llm_ops.json"))


if __name__ == "__main__":
    main()
