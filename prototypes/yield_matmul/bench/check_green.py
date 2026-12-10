"""Does a CUDA green context confine Triton and cuBLAS work to its SMs? (GPU only)

For each SM count, a green context is created and a spinning Triton kernel with many
programs records the %smid of each program; a cuBLAS matmul is timed on the green
context's stream and on an ordinary stream.

    python bench/check_green.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_partial_check import smid_kernel  # noqa: E402


def matmul_ms(stream, n=8192, reps=10):
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    with torch.cuda.stream(stream):
        a @ a
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps):
            a @ a
        e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def main():
    from torch.cuda.green_contexts import GreenContext
    n_sm = torch.cuda.get_device_properties(0).multi_processor_count
    out = dict(n_sm=n_sm, contexts=[])
    plain = torch.cuda.Stream()
    out["matmul_ms_all_sms"] = matmul_ms(plain)
    for k in (n_sm - 28, n_sm - 56, 28):
        gc = GreenContext.create(num_sms=k)
        st = gc.Stream()
        ids = torch.full((8 * n_sm,), -1, dtype=torch.int32, device="cuda")
        with torch.cuda.stream(st):
            smid_kernel[(8 * n_sm,)](ids, 20_000)
        torch.cuda.synchronize()
        used = sorted(set(ids.tolist()))
        rec = dict(requested=k, sms_used=len(used), max_smid=max(used),
                   matmul_ms=matmul_ms(st), smids_used=used)
        out["contexts"].append(rec)
        print(json.dumps({x: rec[x] for x in ("requested", "sms_used", "matmul_ms")}),
              flush=True)
    print("matmul ms on all SMs:", round(out["matmul_ms_all_sms"], 3))
    ok = all(c["sms_used"] <= c["requested"] for c in out["contexts"])
    print("GREEN_OK" if ok else "GREEN_NOT_CONFINED", flush=True)


if __name__ == "__main__":
    main()
