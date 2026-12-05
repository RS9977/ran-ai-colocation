"""LLM step 1: Qwen2.5 running on yieldable kernels gives the same output.

Checks, on one GPU:
  1. our PyTorch-reference forward vs Hugging Face transformers (same weights)
  2. the yieldable kernels (L1 and every-4) vs our PyTorch reference
  3. the yieldable kernels with every long op stopped and resumed at random points
     vs the same kernels without stops (must be bit-identical)
  4. greedy generation: Hugging Face vs the yieldable kernels
and measures the prefill time per backend and the duration of every op, which
says which ops are long enough to need yielding.
Writes results/<tag>/llm_check.json.  Run on a GPU node only.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from llm.qwen import Qwen2, load_kernels, run_ops  # noqa: E402
from run_stage1 import env_info, q  # noqa: E402
from yieldpass import SharedState  # noqa: E402

PROMPTS = ["The capital of France is",
           "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
           "In a 5G base station, the physical layer must process each slot within"]


def cmp(a, b):
    a, b = a.float(), b.float()
    return dict(max_abs=float((a - b).abs().max()),
                rel=float((a - b).norm() / b.norm()),
                top1_agree=float((a.argmax(-1) == b.argmax(-1)).float().mean()))


def time_prefill(model, ids, reps, **kw):
    ts = []
    for _ in range(reps + 2):
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        run_ops(model.prefill_ops(ids), **kw)
        torch.cuda.synchronize()
        ts.append((time.perf_counter_ns() - t0) / 1e3)
    return q(ts[2:])


def op_durations(model, ids, reps, **kw):
    """GPU time of every op (CUDA events), grouped by op type."""
    groups = {}
    for _ in range(reps):
        evs = []

        def on_op(op, phase, evs=evs):
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            evs.append((op, phase, e))
        run_ops(model.prefill_ops(ids), on_op=on_op, **kw)
        torch.cuda.synchronize()
        for (op, _, e0), (_, _, e1) in zip(evs[0::2], evs[1::2]):
            key = op.name.split(".", 1)[-1] if op.name.startswith("L") else op.name
            groups.setdefault(key, dict(long=op.long, us=[]))["us"].append(
                e0.elapsed_time(e1) * 1e3)
    return {k: dict(long=v["long"], **q(v["us"])) for k, v in groups.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "..", "models", "Qwen2.5-1.5B"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gen-tokens", type=int, default=24)
    args = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    out = dict(env=env_info(), model=os.path.basename(os.path.normpath(args.model)))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                              attn_implementation="sdpa").cuda().eval()
    model = Qwen2(args.model)
    kernels = load_kernels()
    ai = torch.cuda.Stream()
    shared = SharedState(torch.device("cuda"), ai)
    torch.cuda.set_stream(ai)
    out["generated_kernels"] = dict(linear=kernels["linear"].info, attn=kernels["attn"].info)

    # 1-3: logits on real prompts and on random tokens (lengths not multiples of 128)
    cases = [("prompt0", tok(PROMPTS[0], return_tensors="pt").input_ids.cuda()),
             ("prompt2", tok(PROMPTS[2], return_tensors="pt").input_ids.cuda()),
             ("rand_B2_S700", torch.randint(0, 150000, (2, 700), device="cuda"))]
    if not args.quick:
        cases.append(("rand_B1_S2048", torch.randint(0, 150000, (1, 2048), device="cuda")))
    checks = []
    with torch.no_grad():
        for name, ids in cases:
            ref_hf = hf(ids).logits
            ref = run_ops(model.prefill_ops(ids, logits="all"))["logits"].view_as(ref_hf)
            row = dict(case=name, shape=list(ids.shape), ours_torch_vs_hf=cmp(ref, ref_hf))
            for poll in (None, 4):
                tag = "L1" if poll is None else f"k{poll}"
                y = run_ops(model.prefill_ops(ids, logits="all"), backend="yield",
                            kernels=kernels, shared=shared, poll_every=poll)["logits"]
                y = y.view_as(ref_hf)
                row[f"yield_{tag}_vs_torch"] = cmp(y, ref)
                row[f"yield_{tag}_vs_hf"] = cmp(y, ref_hf)
                st = run_ops(model.prefill_ops(ids, logits="all"), backend="yield",
                             kernels=kernels, shared=shared, poll_every=poll,
                             stop_after_us=(5, 60), rng=rng)
                row[f"yield_{tag}_stopped_bitwise_equal"] = bool(
                    torch.equal(st["logits"].view_as(ref_hf), y))
                row[f"yield_{tag}_stops"] = st["_stops"]
            checks.append(row)
            print(json.dumps(row), flush=True)
    out["logit_checks"] = checks

    # 4: greedy generation (no KV cache: the prefill is re-run on the growing sequence)
    gens = []
    with torch.no_grad():
        for p in PROMPTS:
            ids = tok(p, return_tensors="pt").input_ids.cuda()
            hf_ids = hf.generate(ids, max_new_tokens=args.gen_tokens, do_sample=False,
                                 attention_mask=torch.ones_like(ids))[0, ids.shape[1]:]
            cur = ids
            for _ in range(args.gen_tokens):
                lg = run_ops(model.prefill_ops(cur), backend="yield", kernels=kernels,
                             shared=shared, poll_every=4)["logits"]
                cur = torch.cat([cur, lg.argmax(-1).view(1, 1)], dim=1)
            ours = cur[0, ids.shape[1]:]
            n_same = int((ours == hf_ids).long().cumprod(0).sum())
            gens.append(dict(prompt=p, hf=tok.decode(hf_ids), yield_k4=tok.decode(ours),
                             identical_prefix_tokens=n_same, tokens=args.gen_tokens))
            print(json.dumps(gens[-1]), flush=True)
    out["generation"] = gens
    del hf
    torch.cuda.empty_cache()

    # timing: whole prefill per backend, and the duration of each op
    reps = 3 if args.quick else 10
    timing = []
    for B, S in ([(1, 512)] if args.quick else [(1, 512), (1, 2048), (4, 2048)]):
        ids = torch.randint(0, 150000, (B, S), device="cuda")
        row = dict(B=B, S=S)
        with torch.no_grad():
            row["torch_us"] = time_prefill(model, ids, reps)
            for poll in (None, 4, 16):
                tag = "L1" if poll is None else f"k{poll}"
                row[f"yield_{tag}_us"] = time_prefill(model, ids, reps, backend="yield",
                                                      kernels=kernels, shared=shared,
                                                      poll_every=poll)
            row["ops_torch"] = op_durations(model, ids, 2)
            row["ops_yield_k4"] = op_durations(model, ids, 2, backend="yield",
                                               kernels=kernels, shared=shared, poll_every=4)
        timing.append(row)
        print(json.dumps({k: row[k] for k in row if not k.startswith("ops")}), flush=True)
    out["timing"] = timing

    tag = f"{out['env']['gpu'].replace(' ', '_')}-{time.strftime('%Y%m%d-%H%M%S')}"
    d = os.path.join(HERE, "..", "results", tag)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "llm_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.join(d, "llm_check.json"))


if __name__ == "__main__":
    main()
