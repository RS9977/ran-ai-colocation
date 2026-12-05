# Results: yieldable kernels (stages 1, 1b and 2)

Stage 1 covers sections 1 to 6, stage 1b section 7 and stage 2 section 8.

![Summary of stages 1, 1b and 2](results/summary.png)

`results/summary.png` is generated from the committed result files by `bench/make_figure.py` (CPU only).

## Stage 1: hand-written yieldable matmul

One full run, `results/NVIDIA_L40S-20261204-230300/stage1.json`.
NVIDIA L40S (142 SMs), driver 610.57.04, PyTorch 2.14.1 (CUDA 12.6), Triton 3.8.0,
fp16 inputs with fp32 accumulation, tiles of 128 x 128 x 64. The GPU was a dedicated
batch-job GPU on a shared node. Every number comes from a single run.

## 1. Correctness

All 18 checks pass. Three sizes (1024^3, 3000 x 5000 x 2000, 4096 x 4096 x 8192) were
run at every level, both without stops and with repeated random stops (10 runs each,
up to 48 stop/resume cycles per run). The error relative to an fp32 reference is
identical with and without stops (for example 4.4e-4 at 4096 x 4096 x 8192).
A separate mid-kernel check (`bench/debug_midstop.py`) also passed: it stops a
4096 x 4096 x 16384 matmul part-way, parks up to 142 partial tiles, resumes, and
finds 0 bad tiles.

## 2. Throughput cost of polling

Median of 20 runs, without stops. The percentage is the overhead against the same
kernel with no polling (L0).

| | 4096^3 | 8192^3 |
|---|---|---|
| cuBLAS | 0.55 ms (249 TFLOPS) | 6.26 ms (176 TFLOPS) |
| L0, no polling | 0.72 ms (191 TFLOPS) | 6.34 ms (174 TFLOPS) |
| L1, between tiles | +2.2 % | -1.0 % |
| L2, poll every k-step | +29 % | +17 % |
| L2, every 4 k-steps | +11 % | +1.8 % |
| L2, every 16 k-steps | +4.5 % | -8.7 % |
| L1 with the flag in mapped host memory | +752 % | +273 % |

The run-to-run noise is several percent (the 8192^3 L2/k16 figure being faster than L0
is noise, not a gain). The persistent kernel itself is not tuned: it reaches 77 % of
cuBLAS at 4096^3 and 99 % at 8192^3.

## 3. Yield latency

Yield latency is the host-observed time from raising the flag to the kernel having
exited, so it includes issuing the flag copy and a stream synchronize (about 5 us on an
idle stream). There were 500 trials per row, each stopping at a random point between
10 % and 80 % of the kernel. Every trial at L1 and L2 really did interrupt the kernel.
For L0 the row shows how long the kernel kept running after the request; this is
what a scheduler that cannot preempt has to wait out today.

8192 x 8192 x 4096 (the whole kernel takes 2.97 ms):

| µs | p50 | p99 | p99.9 | max |
|---|---|---|---|---|
| L0, no yield (remaining runtime) | 1792 | 2834 | 2884 | 2885 |
| L1, between tiles | 89 | 124 | 157 | 185 |
| L2, every k-step | 22 | 27 | 40 | 49 |
| L2, every 4 k-steps | 26 | 32 | 58 | 72 |
| L2, every 16 k-steps | 45 | 51 | 116 | 175 |
| L1, mapped host flag | 556 | 745 | 773 | 775 |

8192 x 8192 x 16384 (the whole kernel takes 13.6 ms; each tile is 4 times longer):

| µs | p50 | p99 | p99.9 | max |
|---|---|---|---|---|
| L0, no yield (remaining runtime) | 7756 | 12147 | 12301 | 12314 |
| L1, between tiles | 259 | 491 | 521 | 547 |
| L2, every k-step | 25 | 31 | 109 | 154 |
| L2, every 4 k-steps | 30 | 37 | 149 | 193 |
| L2, every 16 k-steps | 51 | 57 | 102 | 142 |
| L1, mapped host flag | 794 | 983 | 1039 | 1067 |

## 4. Reading

- **Go criterion: met.** SlotGuard's chunk limits in session A were 0.8 to 1.4 ms, and
  they still overran. Here, L2 polling every 4 k-steps yields with a p99 of 32 to 37 µs
  and a worst case under 0.2 ms in 1000 trials, for about 2 to 11 % throughput.
  That latency does not depend on the matmul's size or depth.
- **L1 is not enough on its own.** Yielding between tiles costs nothing, but its latency
  is one tile, and a tile grows with K: the p99 went from 124 µs to 491 µs when K grew
  by 4 times. A bound that does not depend on the shape needs polls inside the
  reduction loop (L2).
- **Where the flag lives decides everything.** Polling mapped host memory cost about
  0.6 ms per poll on this machine and made the kernel 3.7 to 8.5 times slower. A device
  flag raised by a copy-engine transfer costs almost nothing.
- **Two traps the compiler pass must handle.** Both happened during development and are
  described in the README:
  - polls must give the same answer to every warp of a program, or the kernel faults;
  - stopping in the middle must save the partial result, or frequent stops livelock the matmul.
- **The tail is not explained yet.** The p99.9 and max values of L2 (100 to 190 µs) are
  3 to 6 times its p99. Host-side jitter (Python, the copy issue, the synchronize) is
  the likely cause, but it is unverified: these are host-side timings only.

## 5. Not shown (stage 1 alone; partly addressed by sections 7 and 8)

- Co-location with a periodic RAN-like kernel. The matmul ran alone here; stopping it
  frees the SMs, but nothing yet measures a slot running in the freed gap.
- Timestamps taken on the GPU (the latency split into the flag copy, poll detection
  and exit), and the cause of the tail.
- Other GPUs (A100, H100/H200), other shapes or dtypes, or attention kernels.
- Anything about a compiler pass; this kernel is hand-written.
- Repetition. Every number comes from one run on one GPU.

## 6. Next steps as planned after stage 1 (1 and 3 are done below)

1. **Stage 1b.** Drive the yieldable matmul from a SlotGuard-style loop with a periodic
   slot kernel: raise the flag shortly before each release, run the slot, then resume.
   Measure the slot response and the AI throughput against SlotGuard's chunk gate.
   Add GPU-side timestamps (`%globaltimer`) to split the yield latency into its parts.
2. Repeat stage 1 on an A100 and an H200.
3. Then stage 2: generate the L2 transformation (polls in a constant-trip inner loop,
   a uniform poll, a saved accumulator) as a Triton/MLIR pass instead of writing it by hand.

## 7. Stage 1b: co-location with a periodic slot kernel

`bench/run_stage1b.py`, results in `results/NVIDIA_L40S-20261204-235801/stage1b.json`
(same L40S model, one run, 20000 slots per condition).

**Setup.** A host loop releases a slot every T. The slot is a CUDA graph of FFTs and
small matmuls, scaled to about 20 % of T (203 µs at T = 1 ms, 104 µs at T = 0.5 ms),
and runs on a high-priority stream. The response time is measured from the release to
completion, on the host. The AI tenant is an 8192 x 8192 x 4096 fp16 matmul. If the
loop falls behind, it skips to the next release and counts the skipped releases.

Conditions:
- **free**: cuBLAS on a low-priority stream, unmanaged.
- **chunk gate**: a simplified SlotGuard gate. Chunks are cuBLAS calls of 256 to 2048
  rows, each with an offline bound of p99.9 x 1.25. After the slot, the gate launches
  the largest chunk that still ends 20 µs before the next release, one at a time.
- **yield L1 / yield L2k4**: the stage-1 kernel. It is stopped `lead` µs before each
  release (250 µs for L1, 80 µs for L2k4) and resumed after the slot completes.

T = 1 ms (deadline T):

| | slot p50 | p99 | p99.9 | max | misses | AI TFLOPS |
|---|---|---|---|---|---|---|
| alone | 212 | 214 | 239 | 1584 | 1 | – |
| free | 6693 | 7323 | 7415 | 7438 | 19999 (123956 releases skipped) | 153 |
| chunk gate | 234 | 237 | 343 | 426 | 0 | 155 |
| yield L1 | 223 | 226 | 231 | 263 | 0 | 110 |
| yield L2k4 | 224 | 226 | 246 | 270 | 0 | 110 |

T = 0.5 ms:

| | slot p50 | p99 | p99.9 | max | misses | AI TFLOPS |
|---|---|---|---|---|---|---|
| alone | 112 | 113 | 138 | 456 | 0 | – |
| free | 3770 | 7060 | 7190 | 7276 | 20000 (197009 skipped) | 152 |
| chunk gate | 113 | 122 | 193 | 296 | 0 | 130 |
| yield L1 | 113 | 114 | 118 | 146 | 0 | 58 |
| yield L2k4 | 113 | 114 | 119 | 465 | 0 | 92 |

Times are in µs. All units are µs except the AI throughput.

Reading:
- **Unmanaged co-location destroys the slot.** Responses take 3.8 to 7.4 ms, every slot
  misses, and most releases are skipped. This reproduces the laptop result on a
  datacenter GPU.
- **Both gates hold the deadline (0 misses), and the yield gate keeps the slot's
  distribution closest to its stand-alone shape.** It shifts the whole distribution by
  about 11 µs at T = 1 ms (p50 and p99) and by 1 to 2 µs at 0.5 ms. Its p99.9 is within
  7 µs of alone, or better. The chunk gate widens the tail: p99.9 is 343 µs against
  231 to 246 at T = 1 ms, and 193 µs against 118 at T = 0.5 ms.
  The likely reason is that cuBLAS chunks run right up to the release, so the slot
  starts behind their tail effects. The mechanism is not measured.
- **The chunk gate gets more AI throughput**: 155 against 110 TFLOPS at 1 ms, and 130
  against 58 to 92 at 0.5 ms. With the yield gate, the AI runs only 55 % (L1) or 65 %
  (L2k4) of the time at T = 1 ms, because of the lead time and relaunch costs, and it
  is slower while running (202 / 168 TFLOPS, against cuBLAS chunks). At 1 ms these two
  effects happen to cancel, which is why L1 and L2k4 show the same 110 TFLOPS. At
  0.5 ms, L2k4's shorter lead matters, and it reaches 92 against 58 TFLOPS.
- In this setup the chunk gate's offline bounds held: 1 chunk overran a release in
  20000 periods, at each T. Session A's failures came from a 5-minute soak on a
  noisier platform, so this does not contradict them.
- **The baseline "cuBLAS alone" throughput (120 TFLOPS) is unreliable**: it is lower
  than the free condition (153). The `ai_frac_of_cublas_alone` field in the json
  should not be used; the absolute TFLOPS are the numbers to compare.

Not shown: a lead time tuned to the measured yield latency (80 µs is conservative
for L2k4, whose yield p99 was 28 µs), repetition, other GPUs, and a real RAN workload.

## 8. Stage 2: the source-to-source pass

`yieldpass/` (see the README) turns ordinary Triton kernels into yieldable ones.
`bench/run_stage2.py` writes the results to `results/NVIDIA_L40S-20261204-235801/stage2.json`,
together with the generated sources (`generated_*.py.txt`). `bench/overhead_repeat.py` writes
to `results/NVIDIA_L40S-20261205-000214/overhead_repeat.json`.

Input kernels, unmodified and written in the usual style (`yieldpass/examples.py`):
- the Triton tutorial matmul, with an optional fused leaky-ReLU;
- a FlashAttention-style forward pass with online softmax and a 2-D grid.

The pass found the loop-carried variables without annotations:
- matmul: state `accumulator`, induction variables `a_ptrs` and `b_ptrs`;
- attention: state `acc`, `l_i` and `m_i`, induction variables `k_ptrs` and `v_ptrs`.

**Correctness: 24 of 24 checks pass.** The checks cover matmul (3 sizes, with and
without the activation) and attention (1 x 4 x 1024 and 2 x 8 x 4096, head dim 64), each
at L1, k4 and k16, with and without 6 runs of repeated random stops (up to 8 stops per
run). The error is identical with and without stops (at most 3.9e-4).

**Yield latency** (µs, host-observed, 300 trials):

| | p50 | p99 | p99.9 | max |
|---|---|---|---|---|
| matmul, generated L1 | 79 | 112 | 115 | 115 |
| matmul, generated k4 | 25 | 29 | 47 | 51 |
| matmul, generated k16 | 44 | 49 | 52 | 54 |
| matmul, hand-written k4 | 24 | 28 | 126 | 161 |
| attention, generated L1 | 69 | 121 | 138 | 138 |
| attention, generated k4 | 22 | 26 | 30 | 32 |
| attention, generated k16 | 37 | 43 | 79 | 92 |

**Throughput overhead** against the original kernel launched normally: median and
range over 7 interleaved rounds, each round the median of 20 runs.

| | matmul 8192 x 8192 x 4096 | attention 4 x 16 x 4096 x 64 |
|---|---|---|
| generated L1 | +9 % [+1, +15] | +29 % [+7, +35] |
| generated k4 | +30 % [+23, +40] | +52 % [+29, +76] |
| generated k16 | +14 % [-4, +23] | +29 % [+21, +41] |
| hand-written L1 / k4 / k16 | +17 / +23 / -1 % | – |
| cuBLAS | +8 % [-6, +21] | – |

The run-to-run spread on these shared nodes is 10 to 20 points, so differences
smaller than that are not resolved.

**What the pass had to get right.** The first generated version was correct but 3 to
4 times slower than the original (+308 % at L1, +394 % at k4 for the matmul). Variants
of the generated code isolated the cause (`bench/debug_stage2_variants.py`):
- Making the kernel persistent was not the cause: with the original loop kept, the cost was +2 %.
- Reloading the saved state in a branch was not the cause: `tl.where` made no difference.
- The cause was **carrying the pointer variables across the chunk loop**, which defeats
  Triton's software pipelining. The fix is an induction-variable rewrite: the
  prologue value is renamed, and the pointer is rebuilt in closed form at the start of
  each chunk. That brought the matmul from +394 % to +22 % (k4) in the same run.
  For L1, the pass now emits the original loop unchanged.

Reading:
- **Automated, correct, and as fast to stop as the hand-written kernel.** The generated
  kernels stop at about the same speed as the hand-written stage-1 kernel (matmul k4:
  p50 25 against 24 µs). For the matmul, the throughput cost is within the measurement
  noise of the hand-written kernel's. The same pass, unchanged, handles attention, whose
  state has three variables in two shapes.
- **The cost is higher for attention** (k4 about +50 %): its inner loop does more work
  per iteration around the state, and polling every 4 KV blocks is frequent. k16
  (+29 %) still yields with a p99 of 43 µs.

Limits of the pass:
- One reduction loop per kernel; no `return` or `break`.
- State initialized with `tl.zeros` / `tl.full`, 1-D or 2-D.
- Loop-carried variables are either induction variables or state; pointer variables
  with loop-variant bumps are rejected.
- Non-persistent input kernels only; no autotuning.
- It runs on the Python AST before Triton's compiler. It is not an MLIR pass, and
  porting it to MLIR is the next compiler step.
- Measured on one GPU model, with one full run per stage plus the repeated overhead run.
