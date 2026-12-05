"""LLM step 2b check: the fully stoppable op stream gives the same output.

  1. last-token logits of the stoppable stream (guarded short kernels + yieldable long
     kernels) vs Hugging Face and vs our cuBLAS/SDPA reference
  2. the same pass with stops at random moments (the whole queue drained and the
     incomplete units re-issued) vs without stops: must be bit-identical
  3. greedy generation vs Hugging Face
  4. prefill time alone (queue 8 deep, no stops) vs cuBLAS/SDPA
Writes results/<tag>/llm_preempt_check.json.  Run on a GPU node only.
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
from llm.preempt import PreemptStream, run_pass_with_stops  # noqa: E402
from llm.qwen import Qwen2, load_kernels, run_ops  # noqa: E402
from run_llm_check import PROMPTS, cmp  # noqa: E402
from run_stage1 import env_info, q  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "..", "models", "Qwen2.5-1.5B"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    out = dict(env=env_info())
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                              attn_implementation="sdpa").cuda().eval()
    model = Qwen2(args.model)
    kernels = load_kernels()
    ai = torch.cuda.Stream()
    streams = {tag: PreemptStream(model, kernels, ai, poll_every=p)
               for tag, p in (("L1", None), ("k4", 4), ("k16", 16))}
    cases = [("prompt0", tok(PROMPTS[0], return_tensors="pt").input_ids.cuda()),
             ("prompt2", tok(PROMPTS[2], return_tensors="pt").input_ids.cuda()),
             ("rand_B2_S700", torch.randint(0, 150000, (2, 700), device="cuda"))]
    if not args.quick:
        cases.append(("rand_B4_S2048", torch.randint(0, 150000, (4, 2048), device="cuda")))
    checks = []
    with torch.no_grad():
        for name, ids in cases:
            ref_hf = hf(ids).logits[:, -1]
            torch.cuda.set_stream(ai)
            ref = run_ops(model.prefill_ops(ids))["logits"]
            row = dict(case=name, shape=list(ids.shape))
            for tag, ps in streams.items():
                y, _, _ = run_pass_with_stops(ps, ids)
                row[f"{tag}_vs_hf"] = cmp(y, ref_hf)
                row[f"{tag}_vs_torch"] = cmp(y, ref)
                ys, n_stops, n_re = run_pass_with_stops(ps, ids, rng=rng)
                row[f"{tag}_stopped_bitwise_equal"] = bool(torch.equal(ys, y))
                row[f"{tag}_stops"], row[f"{tag}_reissued"] = n_stops, n_re
            torch.cuda.set_stream(torch.cuda.default_stream())
            checks.append(row)
            print(json.dumps(row), flush=True)
    out["logit_checks"] = checks

    gens = []
    with torch.no_grad():
        for p in PROMPTS:
            ids = tok(p, return_tensors="pt").input_ids.cuda()
            hf_ids = hf.generate(ids, max_new_tokens=24, do_sample=False,
                                 attention_mask=torch.ones_like(ids))[0, ids.shape[1]:]
            cur = ids
            for _ in range(24):
                lg, _, _ = run_pass_with_stops(streams["k4"], cur, rng=rng)
                cur = torch.cat([cur, lg.argmax(-1).view(1, 1)], dim=1)
            ours = cur[0, ids.shape[1]:]
            n_same = int((ours == hf_ids).long().cumprod(0).sum())
            gens.append(dict(prompt=p, hf=tok.decode(hf_ids), stoppable_k4=tok.decode(ours),
                             identical_prefix_tokens=n_same, tokens=24))
            print(json.dumps(gens[-1]), flush=True)
    out["generation"] = gens
    del hf
    torch.cuda.empty_cache()

    timing = []
    reps = 3 if args.quick else 8
    with torch.no_grad():
        for B, S in ([(1, 2048)] if args.quick else [(1, 2048), (4, 2048)]):
            ids = torch.randint(0, 150000, (B, S), device="cuda")
            row = dict(B=B, S=S)
            torch.cuda.set_stream(ai)

            def t_torch():
                run_ops(model.prefill_ops(ids))

            for tag, fn in [("torch", t_torch)] + [
                    (t, (lambda ps=ps: run_pass_with_stops(ps, ids))) for t, ps in streams.items()]:
                ts = []
                for _ in range(reps + 1):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter_ns()
                    fn()
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter_ns() - t0) / 1e3)
                row[f"{tag}_us"] = q(ts[1:])
            torch.cuda.set_stream(torch.cuda.default_stream())
            timing.append(row)
            print(json.dumps({k: (v["p50"] if isinstance(v, dict) else v) for k, v in row.items()}),
                  flush=True)
    out["timing"] = timing
    tag = f"{out['env']['gpu'].replace(' ', '_')}-{time.strftime('%Y%m%d-%H%M%S')}"
    d = os.path.join(HERE, "..", "results", tag)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "llm_preempt_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.join(d, "llm_preempt_check.json"))


if __name__ == "__main__":
    main()
