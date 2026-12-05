# Yieldable matmul: stage 1 of the follow-on to SlotGuard

SlotGuard (the rest of this repository) admits AI chunks only when their
offline-measured duration fits before the next RAN slot. Session A showed that
those offline limits are the weak link (check C-iii failed). This prototype tests
the alternative: make the AI kernel **stop itself on request** within a bounded
time, so the scheduler no longer needs to predict chunk durations.

This is stage 1 of the plan: a hand-written kernel, no compiler work yet. It
answers one question before any compiler pass is built: *is the yield latency
reliably much smaller than SlotGuard's chunk durations (1 to 2 ms), at an
acceptable throughput cost?*

It is separate from the SlotGuard package: nothing under `src/`, `tests/` or
`configs/` uses it, and the repository's CI does not run it (it needs a GPU).

## How it works

`yieldmm/kernel.py` is a persistent Triton matmul (fp16 in, fp32 accumulate),
with one program per SM. Each program takes output tiles from an atomic counter.

| Level | Where it polls the stop flag | What a stop costs | Yield latency (expected) |
|---|---|---|---|
| L0 | never (baseline, same kernel) | n/a | the rest of the kernel |
| L1 | between output tiles | nothing; a started tile is finished | about one tile |
| L2/kN | also after every N k-steps | the fp32 accumulator is saved and resumed | about N k-steps |

- **The flag** is one int32 in device memory. The host raises it with a 4-byte
  host-to-device copy on a separate high-priority stream, which a copy engine
  executes while the matmul occupies the SMs; kernels read it with volatile loads.
  The obvious alternative, a flag in mapped pinned host memory written with a plain
  store, is kept as `flag="mapped"` for comparison: on the test GPU each poll of
  host memory cost about 0.6 ms, which makes it useless for this purpose.
- **Uniform polling.** Each poll is reduced across the whole program (`tl.max` over
  the per-thread reads). Without that, warps of one program can see different flag
  values; some exit while others wait at the next tile's barrier, and the kernel
  faults with an illegal instruction. This happened in the first version.
- **No lost work at L2.** On a stop the partial accumulator is saved per program
  (`scratch`, `redo`, `redo_k`) and the next launch resumes it. The first version
  restarted abandoned tiles from zero, which can livelock when stops come more
  often than one tile takes.
- **Pipelining.** The k-steps between two polls are a constant-trip `for` loop, so
  Triton still software-pipelines the loads. Triton does not pipeline a `while` loop.

`yieldmm/runtime.py` (`YieldMatmul`) provides `start`, `request_stop`, `wait`,
`resume` and `finished`.

## Running (on an SGE batch cluster)

```bash
# once, from this directory on a login node (module name is site-specific)
module load python3/3.12.4 && python3 -m venv .venv && . .venv/bin/activate
pip install torch numpy --index-url https://download.pytorch.org/whl/cu126
# measurements run as batch jobs on a GPU node, never on the login node
qsub -P <project> -l gpu_c=8.0 scripts/stage1.qsub           # full run
qsub -P <project> -l gpu_c=8.0 scripts/stage1.qsub --quick   # smoke test
qsub -P <project> -l gpu_c=8.0 scripts/debug.qsub            # mid-kernel stop/resume check
```

`bench/run_stage1.py` writes `results/<gpu>-<time>/stage1.json` and measures:

1. **correctness** of L0, L1 and L2 against `torch.matmul`, with and without repeated random stops;
2. **overhead**: throughput of cuBLAS and of the kernel at each level;
3. **yield latency**: the host-observed time from raising the flag to the kernel having exited,
   over many trials at random points in the kernel, counting only trials that really interrupted it.

## Results

See `RESULTS.md`.
