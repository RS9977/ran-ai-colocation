# Yieldable kernels: the follow-on to SlotGuard (stages 1, 1b and 2)

SlotGuard (the rest of this repository) admits AI chunks only when their
offline-measured duration fits before the next RAN slot. Session A showed that
those offline limits are the weak link (check C-iii failed). This prototype tests
the alternative: make the AI kernel **stop itself on request** within a bounded
time, so the scheduler no longer needs to predict chunk durations.

| Stage | What | Where |
|---|---|---|
| 1 | a hand-written yieldable matmul: is the yield latency small, at an acceptable cost? | `yieldmm/`, `bench/run_stage1.py` |
| 1b | a periodic slot kernel co-located with the AI matmul: unmanaged, chunk gate, yield gate | `bench/run_stage1b.py` |
| 2 | a source-to-source pass that makes ordinary Triton kernels yieldable automatically | `yieldpass/`, `bench/run_stage2.py` |

It is separate from the SlotGuard package: nothing under `src/`, `tests/` or
`configs/` uses it, and the repository's CI does not run it (it needs a GPU). The
pass has CPU-only tests in `tests/`.

## Stage 1: the hand-written kernel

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

## Stage 1b: co-location

`bench/run_stage1b.py` releases a slot every T (a CUDA graph of FFTs and small matmuls,
about 20 % of T, on a high-priority stream) and measures its response time while an AI
matmul is (a) not managed, (b) admitted in chunks by a simplified SlotGuard-style gate
using offline bounds, or (c) the yieldable kernel, stopped shortly before each release
and resumed after the slot.

## Stage 2: the pass (`yieldpass/`)

`yieldpass/transform.py` rewrites the Python AST of an ordinary Triton kernel, before
Triton's own compiler (it is not an MLIR pass). It accepts kernels with one output
tile per program and one top-level reduction loop, and generates:

1. **A persistent form.** One program per SM takes tiles from an atomic counter.
   `tl.program_id(axis)` is replaced by the tile's coordinates in the original grid
   (1-D to 3-D grids are flattened).
2. **Chunks with polls.** The reduction loop becomes chunks of N iterations, with a
   uniform poll of the stop flag after each chunk.
3. **Automatic classification of loop-carried variables.**
   - An *induction variable* is one whose every update is `x += <loop-invariant>`, such
     as the pointer bumps. It is not saved; it is rebuilt in closed form at the start of
     each chunk. Carrying such pointers across the chunk loop defeats Triton's
     pipelining and made the first version 3 to 4 times slower.
   - *State* is everything else, such as accumulators or the running max and sum. It is
     saved to a per-program scratch area on a stop and reloaded on resume. Its shape and
     dtype come from the `tl.zeros`/`tl.full` in its initializer.
4. **An L1 form** (stops only between tiles) that keeps the original loop unchanged.

Anything outside this form raises `UnsupportedKernel` with the reason. `yieldpass.Yieldable(kernel)`
generates both forms, writes them to `.yieldpass_generated/` (they are readable Python), and
`bind(grid, *args, poll_every=N, **meta)` returns a launch object with the same
`start / request_stop / wait / resume / finished` interface. `yieldpass/examples.py`
holds the two input kernels used in the measurements: the Triton tutorial matmul and a
FlashAttention-style forward pass. The generated code for both is saved with the results as `generated_*.py.txt`.

## Running (on an SGE batch cluster)

```bash
# once, from this directory on a login node (module name is site-specific)
module load python3/3.12.4 && python3 -m venv .venv && . .venv/bin/activate
pip install torch numpy --index-url https://download.pytorch.org/whl/cu126
# measurements run as batch jobs on a GPU node, never on the login node
qsub -P <project> -l gpu_type=L40S scripts/stage1.qsub    # stage 1 (add --quick for a smoke test)
qsub -P <project> -l gpu_type=L40S scripts/stage1b.qsub   # stage 1b
qsub -P <project> -l gpu_type=L40S scripts/stage2.qsub    # stage 2
qsub -P <project> -l gpu_type=L40S scripts/debug.qsub     # repeated, interleaved overhead run
# CPU-only tests of the pass (no GPU needed)
python -m pytest -q tests
```

Each benchmark writes `results/<gpu>-<time>/*.json`.

- **stage 1:** correctness with and without random stops; throughput at each level; yield latency.
- **stage 1b:** slot response quantiles, misses at T, skipped releases, AI TFLOPS per condition.
- **stage 2:** correctness of the generated kernels (with stops); yield latency; throughput
  against the original kernel. `bench/overhead_repeat.py` repeats the throughput measurement
  over interleaved rounds.

The debug scripts (`bench/debug_*.py`) are the checks used while developing:
- a mid-kernel stop/resume test;
- per-level timing;
- a comparison of the pass's code-generation variants.

## Results

![Summary of stages 1, 1b and 2](results/summary.png)

Details and tables in `RESULTS.md`; the figure is regenerated with `python bench/make_figure.py`.
