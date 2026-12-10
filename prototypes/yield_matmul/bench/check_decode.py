"""Decode through the preemptible stream: correct, and unchanged by stops? (GPU only)

One decode step for B sequences at position C - 1 of a KV cache (llm/preempt.py,
stage "decode") is compared with the PyTorch reference (cuBLAS, SDPA), then run again
with full stops and with partial stops at random moments; the logits must be
bit-identical to the run without stops.

    python bench/check_decode.py [--batches 8,32] [--ctx 2048]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from llm.preempt import (PreemptStream, run_pass_with_partial_stops,  # noqa: E402
                         run_pass_with_stops)
from llm.qwen import Qwen2, load_kernels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "..", "models", "Qwen2.5-1.5B"))
    ap.add_argument("--batches", default="8,32")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--real-ctx", type=int, default=64,
                    help="context of the accuracy test, whose cache is built token by token")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    model = Qwen2(args.model)
    kernels = load_kernels()
    n_sm = torch.cuda.get_device_properties(0).multi_processor_count
    ok_all = True
    for B in [int(b) for b in args.batches.split(",")]:
        ids = torch.randint(0, 150000, (B, 1), device="cuda")
        ps = PreemptStream(model, kernels, torch.cuda.Stream(), poll_every=4)
        ps.stage, ps.decode_ctx = "decode", args.ctx
        with torch.no_grad():
            base, _, _ = run_pass_with_stops(ps, ids)
            base = base.clone()
            again, _, _ = run_pass_with_stops(ps, ids)
            rng = np.random.default_rng(0)
            full = [run_pass_with_stops(ps, ids, rng, stop_us=(20, 300)) for _ in range(args.reps)]
            ps.enable_partial(list(range(n_sm)))
            part = [run_pass_with_partial_stops(ps, ids, rng, smids=range(n_sm))
                    for _ in range(args.reps)]
        # accuracy on a real cache: random keys make a 28-layer model chaotic, so build
        # the cache with the reference, token by token, then compare one step
        R = args.real_ctx
        psr = PreemptStream(model, kernels, torch.cuda.Stream(), poll_every=4)
        psr.stage, psr.decode_ctx = "decode", R
        kv = psr.kv_cache(B)
        with torch.no_grad():
            for t in range(R - 1):
                tok = torch.randint(0, 150000, (B, 1), device="cuda")
                model.decode_ref(tok, kv, t)
            snap = [(k.clone(), v.clone()) for k, v in kv]
            base_r, _, _ = run_pass_with_stops(psr, ids)
            ref = model.decode_ref(ids, snap, R - 1)
            # per-layer residual after the step, ours vs reference, for diagnosis
            k_err = max(float((a[R - 1].float() - b[R - 1].float()).abs().max()
                              / b[R - 1].float().abs().max())
                        for (a, _), (b, _) in zip(kv, snap))
        rel = float((base_r.float() - ref.float()).abs().max() / ref.float().abs().max())
        rec = dict(
            B=B, ctx=args.ctx,
            rel_err_vs_torch=rel,
            real_ctx=R, new_key_rel_err=k_err,
            argmax_agree=float((base_r.argmax(-1) == ref.argmax(-1)).float().mean()),
            repeat_identical=bool(torch.equal(again, base)),
            full_stops=sum(s for _, s, _ in full),
            full_identical=all(torch.equal(lg, base) for lg, _, _ in full),
            partial_stops=sum(s for _, s, _ in part),
            partial_identical=all(torch.equal(lg, base) for lg, _, _ in part))
        ok = (rec["repeat_identical"] and rec["full_identical"] and rec["partial_identical"]
              and rec["argmax_agree"] >= 0.95 and rel < 5e-2)   # bf16 level
        ok_all &= ok
        print(json.dumps(rec), "OK" if ok else "FAIL", flush=True)
    print("DECODE_OK" if ok_all else "DECODE_FAIL")


if __name__ == "__main__":
    main()
