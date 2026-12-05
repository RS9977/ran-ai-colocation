"""Debug: throughput of the pass's code-generation variants against the original kernels."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from run_stage1 import bench_ms  # noqa: E402
from run_stage2 import at_problem, mm_problem  # noqa: E402
from yieldpass import Yieldable  # noqa: E402
from yieldpass.examples import attn_fwd_kernel, matmul_kernel  # noqa: E402

VARIANTS = [dict(), dict(inner="split")]
for name, kern, prob in (("matmul", matmul_kernel, mm_problem(8192, 8192, 4096, seed=3)),
                         ("attention", attn_fwd_kernel, at_problem(4, 16, 4096, seed=3))):
    grid, args, kw, out, ref_fn, flop = prob
    ref = ref_fn()
    t0 = bench_ms(lambda: kern[grid](*args, **kw), 10)
    print(f"{name}: original {t0:.3f} ms", flush=True)
    for v in VARIANTS:
        yk = Yieldable(kern, **v)
        for poll in ([None] if v.get("save") is False else [None, 4, 16]):
            yl = yk.bind(grid, *args, poll_every=poll, **kw)
            t = bench_ms(yl.start, 10)
            err = float((out.float() - ref).abs().max() / ref.abs().max())
            pct = 100 * (t / t0 - 1)
            print(f"  {yk.info['variant']:22s} poll={poll}: {t:.3f} ms ({pct:+.0f} %)"
                  f"  err {err:.1e}", flush=True)
