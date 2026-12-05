# Stage 1 results: yieldable matmul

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

## 5. Not shown

- Co-location with a periodic RAN-like kernel. The matmul ran alone here; stopping it
  frees the SMs, but nothing yet measures a slot running in the freed gap.
- Timestamps taken on the GPU (the latency split into the flag copy, poll detection
  and exit), and the cause of the tail.
- Other GPUs (A100, H100/H200), other shapes or dtypes, or attention kernels.
- Anything about a compiler pass; this kernel is hand-written.
- Repetition. Every number comes from one run on one GPU.

## 6. Suggested next steps

1. **Stage 1b.** Drive the yieldable matmul from a SlotGuard-style loop with a periodic
   slot kernel: raise the flag shortly before each release, run the slot, then resume.
   Measure the slot response and the AI throughput against SlotGuard's chunk gate.
   Add GPU-side timestamps (`%globaltimer`) to split the yield latency into its parts.
2. Repeat stage 1 on an A100 and an H200.
3. Then stage 2: generate the L2 transformation (polls in a constant-trip inner loop,
   a uniform poll, a saved accumulator) as a Triton/MLIR pass instead of writing it by hand.
