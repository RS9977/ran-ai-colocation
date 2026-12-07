# SlotGuard on a laptop GPU (earlier study)

This is the complete record of the earlier, closed study in this repository. It was moved
here from the repository's [README](../README.md), which now leads with the
current work in [prototypes/yield_matmul/](../prototypes/yield_matmul/README.md).

A small measurement study of GPU sharing between a hard-deadline periodic workload (a
synthetic 5G RAN slot pipeline, one slot every 0.5 ms) and best-effort AI work, on a
single laptop GPU. It does three things:

- it reproduces the interference;
- it tests whether CUDA stream priorities are enough to remove it;
- it evaluates a slot-aware scheduler that admits AI work only in bounded chunks, so that
  the RAN response time has an analytic bound whose assumptions are audited in every run.

**Status: closed.** One session has been evaluated on the target laptop GPU, with claim C
failing. A second, pre-registered session did not run, because its calibration found that
the RAN alone did not hold the slot timing on this platform (see "Results"). The study is
closed in this state (see "Status and what would come next").

The GPU code paths are written but were developed without access to a GPU; run stages 1
to 3 below to validate them on your machine. The simulator, the scheduler, the dispatcher
loop and the analysis are tested on CPU (`python -m pytest -m "not gpu"`, `slotguard sim`).

Two probes on the target laptop shaped the method:

- **The slot's cost.** The default slot (preset `M`) needs about 570 us of GPU time, more
  than the 500 us period: its cost is set by its kernel count, not by its tensor sizes.
  Two smaller presets (`XS`, `XXS`) were added for that reason. Calibration decides by
  measurement which preset and which timing (0.5 ms / 1.5 ms, or relaxed to 1 ms / 3 ms)
  the machine supports.
- **The platform noise.** The RAN alone has a median service time of about 0.2 ms, a
  launch latency with a 1 % tail of more than 0.1 ms, and rare GPU-side disturbances of 1
  to 1.6 ms that no deadline of 1.5 ms can always absorb. The execution-time bound is
  therefore a declared quantile (p99.9 by default) plus a margin, not a maximum. The bound
  holds except at the platform's disturbance rate, which is measured with the RAN alone
  and reported next to every result.

The full design, including every definition and pass/fail criterion, is in
[docs/DESIGN.md](DESIGN.md).

Open points that only a run on the GPU can settle, each reported by `slotguard probe` or
by the session itself:

- whether every stage of the slot (cuFFT, complex matmul, `index_add_`) and the
  whole-network training step capture as CUDA graphs (a stage that does not is replaced by
  an equal-cost matmul, and that is recorded);
- whether the driver applies a stream's priority to a graph launched on it;
- whether the launch-to-start latency under WSL2 is stationary (its level and its tail are
  inside every measured execution time, hence inside the bound; a session is INCONCLUSIVE
  if the p50 or the p99 of the difference between the CPU-side and GPU-side spans of the
  RAN alone *drifts* between blocks by more than `analysis.xg_spread_us`, 50 us);
- whether the green-context driver calls work at all on this stack (optional probe,
  expected not to).

## The problem

GPU-accelerated 5G physical layers (for example NVIDIA Aerial cuPHY) process one slot every 0.5 ms
at 30 kHz subcarrier spacing, and uplink processing has to complete within roughly 1.5 ms. Operators
want to use the idle capacity of the same GPU for AI inference or training ("AI-RAN"). Published
systems report that a co-located AI workload makes the physical layer miss slot deadlines: CUDA
kernels are not preempted at fine granularity, so short RAN kernels wait behind long AI kernels
(head-of-line blocking), and even when they run concurrently they contend for SMs, L2 cache and
memory bandwidth. A missed slot deadline is a fronthaul timing violation. The physical layer is a hard
real-time workload, so a percentile latency target is the wrong success criterion; what is needed
is a bound.

| Mechanism | What it gives | What it does not give |
|---|---|---|
| MIG | Hard static partition | Reconfiguration needs an idle GPU and takes seconds; not on all GPUs |
| MPS thread percentage | SM share cap | No memory or bandwidth isolation |
| Stream priorities | Preference among pending work in one context | No preemption of running kernels |
| Green contexts | SM partition, fast switching between pre-created contexts | Immutable once created; no L2 / bandwidth isolation |

Related systems build on these: MPS partitioning (YinYangRAN), learned per-slot SM-demand
prediction with SM masks (Eunoia, arXiv 2610.15404), pre-created green-context pairs plus rewritten
ML kernels to guard memory bandwidth (Beaver, arXiv 2610.02522), ladders of green-context profiles
(ScaleRAN, arXiv 2610.23072), co-located foundation-model training (Weaver, arXiv 2609.35276). All
of them report empirical tail percentiles (p99, p99.9). Mechanism figures quoted in those papers
were measured on datacenter GPUs and are properties of those systems, not of the machines used here.

## The idea

One dispatcher thread releases a RAN slot (a pre-captured CUDA graph) every `T = 500 us` and is the
only code that submits GPU work. AI tenants expose a ladder of chunk sizes with measured duration
bounds `W_hat[c]`. A chunk may start at time `now` only if

- (R0) no other AI chunk is outstanding, (R1) the RAN stream is idle,
- (R3) `now + W_hat[c] + guard <= r_next + beta` (the largest rung that fits is chosen),
- (R4) its launch call returns before the next release is due.

With `C_hat` the slot execution bound and `J_hat` the release-jitter bound, both calibrated before
the run, the response time of every slot satisfies

```
R  <=  C_hat + beta + J_hat  <=  D      (beta <= beta_max = D - C_hat - J_hat)
```

under these assumptions, each of which is audited in every run:

- **A1** execution bounds: a slot on a GPU without AI work finishes within `C_hat`; a chunk issued
  into an idle GPU finishes within `W_hat[c]`.
- **A2** release jitter: every slot is launched by `r_k + J_hat`.
- **A3** sharing is no worse than serial execution (needed only for `beta > 0`; this is a hypothesis
  that the experiment tests, not a result of equal standing).
- **A4** stability: `C_hat <= T`.
- **A5** no other process submits GPU work.

With `beta = 0` the AI work only fills the idle gaps between slots (temporal isolation: no
head-of-line blocking, no SM or bandwidth contention, A3 unused). The bound is derived; its inputs
are measured, not proven, so a claim is always "no miss and no bound violation beyond the platform
floor in N slots, with A1 to A5 audited", never an unconditional statement.

What is dynamic: the chunk size is chosen at every decision from the time actually left, so the
scheduler uses slots that finish early and lighter slots in a variable-load pattern. The baseline
`static_tdm` is a classical time-division reservation with the same bound: one fixed chunk per slot
at a fixed offset, sized for the worst-case slot. (A static table that was *given* the light/heavy
pattern would recover part of the difference; the dynamic rule needs no such knowledge.) When the
worst-case slot bound leaves no room for even the smallest chunk (gap `T - C_hat - J_hat - guard`
below the smallest `W_hat`), the static reservation admits no AI work at all; check C-iv is then
labelled `degenerate` (not counted as evidence for the dynamic rule, and not a failure of claim C),
and `RESULTS.md` prints the gap, the smallest `W_hat` and the share `max(0, gap) / T` of the period
a static reservation could use at best. The fixed-knob competitor to compare with is then the
largest chunk size of the chunk sweep that has no miss, which `RESULTS.md` prints per deadline.

## Results

One session valid for claims has been run (run `20261201-181819-matmul`, commit `e648ed5`, 48
blocks, none invalid). **Claim A PASS, claim B PASS, claim C FAIL** (C-i PASS-relative, C-ii
PASS-relative, C-iii FAIL, C-iv degenerate, C-v PASS): the AI chunks exceeded the limits `W_hat`
that the response-time bound assumes more often than declared. Every number below holds only for
this setting: one laptop GPU under WSL2, T = 2000 us (4 times a 30 kHz slot; the calibration
relaxed the timing from 500 us because the smallest slot preset does not meet the conditions at
500 or 1000 us), D = 6000 us, D' = 2000 us, keep-alive filler on, preset `XXS`, tenant `matmul`,
2 x 20 s per condition, 5 min soaks. The generated report, `claims.json`, `summary.csv` and two
figures are in [`results/run_a/`](../results/run_a/) (report: [`RESULTS.md`](../results/run_a/RESULTS.md)).
The second session, registered below, did not run (see
[Second session: outcome (not run)](#second-session-outcome-not-run)); all numbers in the tables
are of the first session.

| Claim | Result | Numbers |
|---|---|---|
| A: co-location breaks slot deadlines | PASS, in-process and cross-process; attribution "contention-dominated" (slope 2.38, r2 0.50 over 6 rungs) | `naive` missed 19990 of 20000 slots at D, `naive_xproc` 3663 of 20000; RAN alone 0 of 40000 |
| B: stream priorities alone do not restore the RAN-alone behaviour | PASS (knob tested: stream priorities only) | `prio` missed 20000 of 20000 at D |
| C: gated admission stays within the platform floor, assumptions audited | **FAIL** through C-iii | 476 of 187165 chunks ran longer than their `W_hat` (0.25 %; declared limit 0.10 %), 466 of them in the 5 min soak (155948 chunks), 207 past the next release, largest excess 4915 us. RAN side of the soak: `slotguard-b0` 6 of 150000 slots missed D (2 not stall-flagged) against 12 of 150000 (12 not stall-flagged) for the RAN alone; bound violations 83 against 104 |
| Platform floor (RAN alone) | measured | 12 of 190000 slots missed D (all in the soak), 108 bound violations, R max 13260 us |

Fixed chunking (`chunk-r<rows>`, 2 x 20 s each) and gated admission (`b<beta in us>`, 2 x 20 s
each, then the two soaks); R in us, AI throughput relative to the AI tenant alone:

| rung | miss D | miss D' | R p50 | R p99.9 | AI thr |
|---|---|---|---|---|---|
| r16 | 0 / 20000 | 12 / 20000 | 574 | 1943 | 0.16 |
| r32 | 0 / 20000 | 11 / 20000 | 441 | 1881 | 0.29 |
| r64 | 0 / 20000 | 25 / 20000 | 572 | 2321 | 0.61 |
| r128 | 0 / 20000 | 30 / 20000 | 851 | 2392 | 0.75 |
| r256 | 284 / 20000 | 4275 / 20000 | 1509 | 11400 | 0.67 |
| r512 | 0 / 20000 | 14965 / 20000 | 2345 | 5171 | 0.84 |
| r1024 | 5435 / 20000 | 16198 / 20000 | 3442 | inf | 1.14 |
| r2048 | 19683 / 20000 | 19992 / 20000 | 29322 | inf | 0.98 |

| cond | bound | miss D | miss D' | R p50 | R p99.9 | AI thr | chunks | overruns |
|---|---|---|---|---|---|---|---|---|
| b0 | 2636 | 0 / 20000 | 7 / 20000 | 318 | 1697 | 0.48 | 31217 | 10 (cross 6) |
| b250 | 2886 | 0 / 20000 | 11 / 20000 | 325 | 1840 | 0.56 | 42249 | 23 (cross 17) |
| b500 | 3136 | 0 / 20000 | 17 / 20000 | 327 | 2003 | 0.67 | 40889 | 13 (cross 7) |
| b1000 | 3636 | 0 / 20000 | 3 / 20000 | 347 | 1387 | 0.89 | 27700 | 0 (cross 0) |
| b2000 | 4636 | 79 / 20000 | 475 / 20000 | 842 | 13772 | 0.78 | 21224 | 0 (cross 0) |
| b3364 | 6000 | 190 / 20000 | 5579 / 20000 | 1377 | 12403 | 0.79 | 14252 | 0 (cross 0) |
| static | 2636 | 0 / 20000 | 32 / 20000 | 327 | 2323 | 0.00 | 0 | 0 (cross 0) |
| alone-soak | 2636 | 12 / 150000 | 352 / 150000 | 343 | 2646 | - | 0 | 0 (cross 0) |
| slotguard-b0-soak | 2636 | 6 / 150000 | 264 / 150000 | 299 | 2638 | 0.42 | 155948 | 466 (cross 201) |

Throughput ceiling `1 - C_ran / T` = 0.90; bound at beta = 0: 2636 us (`C_hat` 994, `J_hat` 1642).

What this session supports, on this machine and at this timing:

- Unmanaged co-location breaks the deadline in nearly every slot; stream priorities do not help.
- Fixed chunking alone met D in 20000 slots for rungs 16 to 128 and 512 (throughput 0.16 to 0.84),
  but at 2.7 to 7.4 times the median response of the RAN alone (851 and 2345 us against 315 us)
  and with 14965 of 20000 misses at D' for rung 512; rung 256 missed 284 slots in one of its two
  blocks (a block with 3207 host stalls) and none in the other.
- Gated admission kept the median response at 318 to 347 us with 0 of 20000 misses at D for
  beta = 0 to 1000 us, at AI throughput 0.48 (beta = 0) to 0.89 (beta = 1000 us; two 20 s
  blocks, the best of six settings, not tested on its own: the second session, which contained a
  soak at this setting, did not run).
- At beta = 2000 and 3364 us one of two blocks each had misses (79 and 190) during a host-stall
  episode; the other had none at D.

What it does not support:

- No response-time bound is established: the bound assumes that chunks stay within `W_hat`, and
  that assumption failed its audit. The deadlines held at beta = 0 because the plan leaves the
  slack `D - C_hat - J_hat` = 3364 us unused, which is large here because the timing is relaxed.
- Not "no miss": the RAN alone misses on this platform.
- Not "better than the RAN alone": 6 against 12 misses at D in the soaks (2 against 12 not
  stall-flagged) are 2 against 3 episodes (p = 0.81).
- Not "dynamic beats static": the static reservation admitted no AI work (gap -656 us); C-iv is
  degenerate.
- Reported only, not part of C-iii: with the load pattern DDDDU the `beta = 0` blocks had 140 of
  26180 chunks above `W_hat` (127 past the release).
- One session, one machine; AI throughput ratios carry about +-0.1 of block-to-block variation (the
  `ai_alone` reference blocks themselves are 0.95 and 1.05 of their mean); the floor of the
  platform itself differed between the two sessions of the same day (see
  [Platform floor](#platform-floor)).

The general limits of the method are listed under "Limitations".

### Chunk audit detail of the first session (reported only)

Section 7 of [`results/run_a/RESULTS.md`](../results/run_a/RESULTS.md) breaks the chunk audit down
per rung, per 10 s of each soak, and per block; it was generated from the block files of the first
session without the GPU, after the run. No claim and no check uses it, and the observations below
are descriptions, not tests.

`slotguard-b0` soak (the block with 466 of the 476 overruns); durations in us, "past the release"
counts overruns that ended after the next slot release:

| rung | `W_hat` us | chunks | dur p50 / p99 / p99.9 us | above `W_hat` | rate | past the release | launch call p50 us, all / overruns |
|---|---|---|---|---|---|---|---|
| r32 | 786 | 639 | 332 / 1458 / 4175 | 16 | 2.5 % | 12 | 30.9 / 536 |
| r64 | 843 | 987 | 310 / 1524 / 5758 | 34 | 3.4 % | 13 | 43.1 / 696 |
| r128 | 977 | 8506 | 433 / 1089 / 1899 | 173 | 2.0 % | 51 | 31.0 / 574 |
| r256 | 1396 | 145816 | 1002 / 1196 / 1581 | 243 | 0.17 % | 125 | 40.6 / 46.3 |

- **By rung.** Rung 256 is 145816 of the 155948 chunks and has 243 of the 466 overruns (0.17 %,
  above the declared 0.10 % on its own); its `W_hat` lies between the p99 and the p99.9 of its
  duration in the soak, while in the two 20 s blocks its p99.9 was 1281 us and 5 of 20841 chunks
  (0.024 %) exceeded it. Rungs 32 to 128 are 10132 chunks with 223 overruns (2.2 %), although
  their `W_hat` is about twice their median duration or more; for these overruns the median launch
  call took 536 to 696 us against 31 to 43 us over all chunks of the rung, which is not the case
  for rung 256 (46 against 41 us).
- **In time.** 212 of the 466 overruns fall into one 10 s bin (140 s), together with 5 of the 6
  misses at D, 217 of the 264 misses at D', 415 stall-flagged slots (other bins: 3 to 78) and a
  filler count of 7484 against 15160 to 19943 in the bins from 10 s on; the slot's median GPU span
  in that bin was 376 us against 230 to 278 us in the other bins from 10 s on. The three bins with
  the most overruns hold 248 of 466.
- **Outside that bin the limit was still exceeded:** 254 overruns in 151641 chunks (0.17 %). The
  failed check is therefore not explained by the one disturbance.
- **The RAN alone had the same kind of episode.** In the `alone` soak all 12 misses at D and 164 of
  the 352 misses at D' are in the two bins at 20 and 30 s, which have 277 and 189 stall-flagged
  slots (other bins: 38 to 209).
- **Mixed load pattern (reported only, as before).** In the `slotguard-b0-pDDDDU` blocks rungs 32,
  64, 128 and 256 overran at 1.1 %, 1.4 %, 5.0 % and 0.11 % (16, 31, 69 and 24 chunks), with a
  median launch call of the overruns of 52 to 66 us and 127 of the 140 overruns past the next
  release.
- **Chunks planned to cross a release** are not judged against `W_hat`. Reported only: of those, 40
  of 19945 at `beta = 500 us` and 9 of 26183 at `beta = 1000 us` ended after `r_next + beta`.
- **Clock per block** (table 7c) is read with the GPU idle and shows 210 MHz at the start of 43 of
  the 48 blocks; it does not show the clock under load. The median GPU span of the four regular
  `alone` blocks was 208, 246, 225 and 275 us.

Read together: the limits `W_hat`, measured offline in a short calibration, were exceeded in
sustained operation for the most used rung, by slow launch calls for the small rungs, and during a
disturbance that also hit the RAN alone. This describes one soak; it was looked at after the run
and changes no result.

### Second session: protocol, fixed before the run

Commit `76b20e9` is the registration of this protocol: it was pushed at 2026-12-01T20:24:51Z,
before the first GPU command of the second session (20:31:54Z). The text below is unchanged.

- Purpose: repeat the procedure once, and test `beta = 1000 us` over a soak. The results of the
  first session above stay as published whatever the second session gives.
- Procedure: unchanged code path (no change to the scheduler, the calibration, the thresholds or
  the claim logic between the sessions; this commit adds reporting only). Fresh calibration with
  the timing pinned to T = 2000 us, D = 6000 us, D' = 2000 us, keep-alive on; if the calibration
  does not accept that timing, no session is run and that is reported. Config file `run_b.yaml`:

  ```yaml
  ran: {preset: XXS}
  timing: {period_us: 2000, deadline_us: 6000, tight_deadline_us: 2000, block_s: 20, reps: 2, soak_min: 5}
  modes:
    chunk: {rungs: {matmul: [128, 256, 512]}}
    slotguard: {beta_us: [0, 1000]}
  ```

  ```
  slotguard calibrate --tenant matmul --keepalive --config run_b.yaml --out calib_b.json
  slotguard run --tenant matmul --calib calib_b.json --config run_b.yaml --soak-bmax --out runs
  ```
- What is reported: claims A, B and C from the unchanged tool; the secondary checks for
  `beta = 1000` including its soak; section 7 of the generated `RESULTS.md`; everything under
  `results/run_b/`.
- Reading, fixed now: if C-iii fails again, the chunk-bound assumption failed in two of two
  sessions; if it passes, it failed in one of two, and claim C is not reported as passed. The
  `beta = 1000 us` soak is a secondary result (evidence about assumption A3). No further session
  is run for this README.
- Differences from the first session: chunk sweep reduced to rungs 128, 256 and 512; betas 0 and
  1000 only; a third soak (`beta = 1000 us`); timing pinned instead of relaxed by the calibration.

### Second session: outcome (not run)

**Not run: the calibration did not accept the registered timing, because the RAN alone, with no
AI work on the GPU, violated the slot timing.** The protocol provides for this case ("if the
calibration does not accept that timing, no session is run and that is reported"); nothing was
rerun, no second calibration was made, no timing was relaxed, and no rule was changed. GPU time
used: 4 min 11 s.

What the calibration measured (T = 2000 us, D = 6000 us, preset `XXS`, keep-alive on, RAN alone):
101000 slots (1000 warm-up); 184 slots dropped in 2 episodes, none in the warm-up, none after a
CPU stall; cause reported by the tool for the first episode: `gpu_wait` (at 17.060 s; the head
slot waited 24160 us to start on the GPU, response 24713 us, GPU span 504 us); worst response in
the block 373470 us (373 ms, 62 times D); largest service time 24662.1 us. The rest of the block
was ordinary: service time p50 / p99 / p99.9 / p99.99 = 201.1 / 356.1 / 630.5 / 1258.7 us,
`C_1` = 630.5 us, `J_1` = 861.5 us, median response 273.5 us; condition A4 and the bound against D
were met. The calibration requires in addition that the RAN-alone block drops no slot; that
condition failed, and with the timing pinned there was no further timing to try. The same rule
accepted T = 2000 us in the calibration of the first session. 1154 host stalls (580 slots flagged)
were recorded in the block; the clock readout after the block timed out (10 s); maximum
temperature 78 C. Nothing is known about the cause beyond `gpu_wait`; the environment checklist
was the same as for the first session. Complete output:
[`docs/session_b_calibration.txt`](session_b_calibration.txt).

How the registered reading applies:

- The reading fixed before the run names two cases for check C-iii: it fails again, or it passes.
  Neither occurred. C-iii was not evaluated in the second session, so the count is neither "two of
  two" nor "one of two": the chunk-bound assumption failed in the one session in which it was
  evaluated.
- Claim C stays FAIL. Claims A and B stay results of one session. The second session neither
  replicates nor contradicts any number of the first.
- The `beta = 1000 us` soak did not run; that setting remains two 20 s blocks, the best of six
  settings.
- The second session is evidence about one thing only, the platform floor (next subsection). It is
  not evidence about the scheduler in either direction.
- As registered, no further session is run for this README.

### Platform floor

| RAN alone, T = 2000 us, D = 6000 us, keep-alive on | slots measured | missed D or dropped | worst response |
|---|---|---|---|
| first session (4 blocks of 20 s and the 5 min soak) | 190000 | 12 | 13260 us |
| second session (calibration block) | 100000 | 184 (dropped) | 373470 us |

Both rows are the same machine, the same day, the same settings and no AI work. The bound used in
this study is a declared quantile (p99.9) plus a margin; it says nothing about how long an event
beyond the quantile lasts, and the events observed here lasted up to 13 ms and 373 ms.
Consequences:

- On this platform no scheduler, and not the RAN alone, supports a statement of the form "no
  deadline is missed".
- Every result of the first session is relative to a floor that was not stationary between the
  sessions, and describes the hour in which it was measured.
- A response-time guarantee would have to be established on a platform whose RAN-alone floor is
  first shown to be free of such events over a long run.

## Quick start: staged run plan

Installation on the GPU machine (clone inside the WSL filesystem, not under `/mnt/c`). PyTorch is
not a dependency of `pip install -e .`; the existing CUDA build of PyTorch is used:

```
git clone https://github.com/RS9977/ran-ai-colocation && cd ran-ai-colocation
pip install -e ".[dev]"
```

On a machine without a GPU, install the CPU build of PyTorch first (`pip install torch --index-url
https://download.pytorch.org/whl/cpu`); the simulator itself does not need PyTorch.

Environment checklist before any GPU stage: mains power; performance power profile; NVIDIA power
management "prefer maximum performance"; display driven by the integrated GPU; no other GPU clients;
no browser video. Do not go past a red stop condition.

| Stage | Command | Time | What you get | Stop if |
|---|---|---|---|---|
| 0. No GPU | `python -m pytest -m "not gpu"` then `slotguard sim` | 2 min | The bound holding (and breaking under a violated assumption) on the simulator; simulated plots | a test fails |
| 1. Probe | `slotguard probe` | 3 min 30 s (P10 alone about 1 min 30 s) | `capabilities.json`; one line per check P1 to P10, then the P10 `decision:` line (is the slot slower on the GPU side when the GPU idles between slots, and does the keep-alive fix it) | P1, P3 (whole slot) or P4 fails, P7 fails (no RAN preset meets the guarantee conditions at any timing), or P10 fails (completion detection artefact). P7 WARN and P10 WARN are not stops |
| 2. Calibrate | `slotguard calibrate --tenant matmul` (add `--keepalive` when P10 says `keepalive`) | 3 to 10 min | `calib.json`: RAN preset and timing (presets are tried smallest first; relaxed to `T = 1 ms`, `D = 3 ms`, then `T = 2 ms`, `D = 6 ms`, if none meets the guarantee conditions), `C_hat`, `J_hat`, `W_hat` per rung, disturbance rates, feasibility line | calibration infeasible (the message lists the service-time percentiles per preset and timing), or a failed check |
| 3. Demo | `slotguard demo` (with `--keepalive` when P10 says `keepalive`; a run uses the keep-alive setting of its calibration) | under 10 min | `runs/<id>/plots/demo.png` for `alone`, `naive`, `naive_xproc`, `prio`, `chunk`, `static_tdm`, `slotguard-b0` from 10 s blocks | neither `naive` nor `naive_xproc` separates from `alone`: stop and rethink |
| 4. First session | `slotguard run --tenant matmul` | about 1 h | All `matmul` conditions, 3 repetitions, both soaks, `claims.json`, six plots, `RESULTS.md` (section 7: chunk audit detail, reported only) | session INCONCLUSIVE: fix the environment and repeat |
| 5. Other tenants | `slotguard run --tenant mlp`, `slotguard run --tenant memcpy` | about 50 min each | Per-tenant results | as stage 4 |
| 6. Combine | `slotguard analyze runs/A runs/B runs/C --out runs/combined`, then `slotguard plot runs/A runs/B runs/C --out runs/combined` and `slotguard report runs/A runs/B runs/C --out runs/combined/RESULTS.md` | 1 min | Combined `claims.json`, figures, one `RESULTS.md` with one section per run | |
| 7. Optional | `--soak-bmax`, `--soak-min 60`, `slotguard_auto`, `chunk_prio`, `probe --greenctx` | as needed | Secondary results | |

After stage 1, `python -m pytest -m gpu` runs the GPU smoke tests (about 8 min: they include a full
probe and three short calibrations). The quick subset is
`python -m pytest -m gpu -k "keepalive_free or start_event" -s -rxs` (about 1 min): a RAN-alone block
without and with the free-running filler, at flat and at RAN-high stream priorities, with the drop
diagnostics printed for every block. There `xfailed` means "slots were dropped by a platform
disturbance; the printed diagnostics say where the time went" and `failed` means a logic error (a
filler issued while a slot was outstanding, a launched slot that never finished, more than 5 % of
the slots dropped, no filler run).

Every GPU command accepts `--dry-run`, which prints the resolved configuration, the ordered block
list and the estimated wall time without touching CUDA.

Commands without a GPU: `slotguard analyze RUN [RUN ...] [--out DIR]`
(`summary.csv`, `claims.json`), `slotguard plot RUN [RUN ...] [--out DIR]` (six figures),
`slotguard report RUN [RUN ...] [--out FILE]` (`RESULTS.md`: one run without `--out` writes
`RUN/RESULTS.md`; several runs need `--out` and give one section per run, no pooled statistics;
section 7 of each is the chunk audit detail, read from the block files),
`slotguard sim`.

Every run (`demo`, `run`, `sim`) writes its `RESULTS.md` and `plots/tradeoff.png` after the last
block; a failure there is printed and never fails the run.

Exit codes: 0 success, 2 a blocking check failed, 3 CUDA not available,
4 malformed input. `--debug` shows full tracebacks; it may be given before or after the command
(`slotguard --debug probe` or `slotguard probe --debug`).

Notes on the environment:

- Use `python -m pytest`, not a bare `pytest`: a `pytest` found on `PATH` may belong to another
  Python than the one of the virtual environment.
- Anaconda Python (MKL build of NumPy): child processes are started with `MKL_THREADING_LAYER=GNU`,
  because an inherited `INTEL` setting makes a child that imports PyTorch abort ("incompatible with
  libgomp.so.1"). If you start Python children of your own, export `MKL_THREADING_LAYER=GNU`.
- RAN presets, smallest first: `XXS` (front end only: OFDM demodulation, channel estimation,
  equalisation), `XS` (all five stages, one decoder iteration), `S`, `M`, `L`. A preset must meet
  the *guarantee conditions* `(1 + rho) * C_1 <= T` (assumption A4) and
  `(1 + rho) * (C_1 + J_1) <= D`; among those, calibration prefers the largest whose *typical* slot
  leaves room for AI work, `p50(R) <= calib.preset_load * T` (default 0.5). If no preset passes the
  load rule, the smallest one that meets the guarantee conditions is used and the output says that
  little time is left for AI. The timing is relaxed only when the guarantee conditions fail.
  `ran.preset` fixes one preset.
- "dispatcher scheduling class: other" means `SCHED_FIFO` was not permitted (the usual case for an
  unprivileged user under WSL2). The run is valid; the class is recorded in `meta.json`. To allow
  it for one shell: `sudo prlimit --pid $$ --rtprio=10:10` (kernel 6.12 or later only; the request
  is skipped on older kernels).

## Try it without a GPU

```
python -m pytest -m "not gpu"   # policy, dispatcher, simulator, guarantee tests, analysis, CLI
slotguard sim            # the in-process condition matrix on a simulated GPU, about 15 s
```

The simulator models the GPU as one non-preemptive server in virtual time with stand-in service
times. It shows that the bound holds when its assumptions hold and that it can break at `beta > 0`
when A3 is violated (`overlap_penalty > 0`). Every output is labelled SIMULATED; a simulated pass says
nothing about a real GPU, and the claim lines of a simulated run are computed from one short
repetition only. One rule goes beyond the episode test described below: a condition whose per-slot
miss rate is at least max(100 x floor, 1e-2) in every block counts as "above the floor" even if its
misses form a single unbroken episode (a block that misses all the time is one episode, which the
episode test alone cannot separate from the floor).

## How it is measured

- `r_k = t0 + k*T`: nominal release (absolute, no drift; the dispatcher busy-spins).
- Jitter `J_k`: release to the return of the slot's launch call. Execution span `X_k`: launch-call
  return to completion detection. Response `R_k = J_k + X_k`, the primary metric; completion is
  detected at most one loop iteration late, so `R_k` is conservative. Service time `S_k`: completion
  detection minus the later of the slot's launch and its predecessor's completion. `S_k` is what
  the execution bound `C_hat` bounds; `X_k` also contains the time queued behind the previous slot,
  so one long slot gives a run of long `X_k` but one long `S_k`. `G_k` (CUDA events) is a
  cross-check: `X_k - G_k` in the RAN-alone blocks is the platform's launch latency; its level and
  its spread are reported (both are inside `C_hat`), and the drift of its p50 and of its p99
  between blocks must stay below `analysis.xg_spread_us`.
- Split of `X_k`: the dispatcher also logs when it first sees the slot's start event
  (`t_start_seen`) and a lower bound of the completion time (the last poll that found the slot not
  done). For a slot launched onto an empty stream, `X_k` = launch-to-start + host execution, and
  host execution minus `G_k` is small when detection is prompt. The detection uncertainty
  `u_k = t_done_detect - t_done_lo` says how late a completion can have been seen. `calibrate` prints
  the split for every preset; `summary.csv` has `g_p50`, `g_first`, `g_last` (GPU span p50 in the
  first and last second) and `det_unc_p99`. A GPU span that grows while host execution minus `G_k`
  stays small is a GPU-side slow-down; a constant GPU span with a large host-side part or detection
  uncertainty is a measurement artefact; a growing launch-to-start is wake-up latency.
- Clock state: SM clock, P-state, power and temperature are read through the Windows-side
  `nvidia-smi.exe` before and after every block (with the GPU idle) and stored in `calib.json`
  output and in each block's metadata (`clk_sm_start`, `clk_sm_end` in `summary.csv`). Probe P10
  samples them during a block. Nothing here changes a clock or a power limit.
- Miss: `R_k > D`, or the slot was dropped (more than 8 slots outstanding), or unfinished. Every
  result is also evaluated at the tight deadline `D' = T`. Dropped and unfinished slots are censored
  (`+inf`), never left out.
- Episodes: misses cluster, so comparisons use episodes (runs of flagged slots fewer than 16 slots
  apart) and the conditional binomial test for two Poisson rates.
- Platform floor: the RAN running alone, bracketing every repetition and in a 10-minute soak. A
  session is INCONCLUSIVE if the floor is too noisy. The scheduler's claim is "no worse than the floor,
  and zero when the floor is zero".
- Invalid blocks: an invalid block of a baseline (`naive`, `naive_xproc`, `prio`, `chunk`,
  `chunk_prio`) is excluded from every statistic and listed (`excluded` in `claims.json`, a line in
  the output and in `RESULTS.md`); the part of a claim that needs it is "not evaluated" (claim A
  without a valid block at one location is evaluated at the other; without any, or claim B without
  a valid `prio` block, it is INCONCLUSIVE). An invalid `alone`, `ai_alone`, `static_tdm`,
  `slotguard` or `slotguard_auto` block (floor, normalisation, system under test) still makes the
  session INCONCLUSIVE. `summary.csv` keeps every block with its `valid` column.
- Cross-process baseline: the `naive_xproc` child writes a JSON line with its completed chunks once
  a second and a final line, flushed before any synchronize, when it is stopped (SIGTERM or
  SIGINT) or finds its parent gone; the parent reads lines for up to 20 s after SIGTERM, keeps the
  last one whatever happens afterwards, keeps the child's stderr, and records how the stop went
  (`xproc=final | progress | no_report | exited_early` on the block line, `xproc_stop` in the block
  file). The block is invalid only if the child exited during the block or completed no chunk.
- Reported-only columns of `summary.csv` (no claim uses them): `n_miss_tight_nostall` (misses at
  `D'` not stall-flagged), `n_overrun_cross` (of the overrunning chunks counted in `n_overrun`,
  those that ran past the next release; an overrun that ended before it delayed nothing),
  `overrun_excess_max_us` (largest duration above `W_hat`), `chunk_p50_us` (median AI chunk
  duration). Check C-iii counts `n_overrun` only. Block lines show `miss_tight=` next to `miss=`.
- Chunk audit detail (`RESULTS.md` section 7, reported only, computed from the block files): per
  rung of every gated condition (`W_hat`, chunk durations p50 / p99 / p99.9 / max, launch call,
  overruns with their rate, excess and launch call, chunks past the next release, stall-flagged
  chunks), per 10 s of every soak block (slots, misses at `D` and `D'`, stall-flagged slots,
  response and GPU span p50, chunks, overruns, fillers), and clock and temperature per block; it
  also counts the chunks planned to cross a release that ended after `r_next + beta`, which check
  C-iii does not judge.
- Disturbance rule: every bound is a declared quantile of the measured samples (`calib.quantile`,
  default p99.9) times `1 + rho`. Samples above the quantile are platform disturbances by
  declaration; their rate is at most `1 - quantile` in calibration and is measured again in every
  block (`n_exceed_c`, bound violations), with the RAN alone and with the scheduler. The claim is
  therefore: the response-time bound holds except at the disturbance rate of the RAN running alone,
  and the scheduler adds nothing to that rate. A disturbance costs a deadline only if it is longer
  than the slack `D - C_hat - J_hat - beta`, which at `beta = 0` is the slack of the RAN alone.
  `calib.quantile: 100` selects the older rule (maximum after excluding samples above
  `k_out * p99.9`).
- Stall flags: a slot or an AI / filler chunk carries the stall flag if the host did not observe it
  for more than `timing.stall_us` (100 us) at any point up to its completion timestamp: a gap of
  more than 100 us between dispatcher loop iterations (not explained by a launch call), or time lost
  inside a completion query (the vCPU descheduled by the Windows host, or the driver blocking in the
  event query), which delays the completion timestamp of the slot or chunk that was just found
  done. Such a stall flags every slot and chunk outstanding during it and every slot whose nominal
  release falls inside it. A long execution on the GPU is polled every microsecond and is never
  flagged by this. Stall-flagged slots and chunks are excluded from the calibrated bounds (`C_1`,
  `J_1`, `W_1`) and counted (`stall-flagged samples excluded`, `chunk samples excluded after a host
  stall`); in the results they are never removed: counts are reported with and without them
  (`n_miss_nostall`, `n_overrun_stall`), and the session-validity rule and claim C count only
  events that a host stall does not explain.
- Completion is polled before every release: a slot is dropped only if 8 slots are still outstanding
  after the poll, and a slot that finished just before a release is never counted as running.
- Dropped slots: a slot is dropped (never launched) when 8 slots are outstanding at its release; in
  a completed block a dropped slot is the only kind of unfinished slot. Every block with drops
  stores `drop_diag` in its metadata (`analysis.block_diagnostics`): counts, and per drop episode the
  oldest slot still outstanding at the first drop (the head) broken down into release lateness,
  launch call, launch-to-start, execution, response, GPU span and detection uncertainty, the chunks
  issued around it, and a cause hint. A run prints the diagnosis under the block line for the
  modes that never issue AI work while a slot is outstanding (`alone`, `static_tdm`, `slotguard`,
  `slotguard_auto`: in full for the first three such blocks with drops outside the warm-up, then as
  one `drops:` line); the baselines drop slots by design and keep it in the block file only. A
  calibration prints the one-line summary under a preset line whose RAN-alone block dropped slots.
  The cause hints (first that applies): `overload`, more than 100 drops in the episode or more than
  5 % of the block's slots dropped (the slot does not fit the period); `host_stall`, a slot of the
  episode carries the stall flag; `launch_call_blocked`, a slot or chunk launch call of 1 ms or more;
  `late_release`, a release late by a period or more without a stall flag or a long call;
  `gpu_exec`, the head's GPU span is at least half its response (it executed slowly);
  `gpu_wait`, its launch-to-start is at least half (it waited to start); `detected_late`, its
  execution as seen by the host is at least half but its GPU span below a quarter (the completion
  was seen late); `unknown` otherwise. A blocking launch call is counted as release jitter and is
  not covered by the stall flag (`last` is reset after every launch).
- Process setup: the dispatcher is pinned to one CPU (`timing.cpu_core`) and asks for `SCHED_FIFO`
  where that is permitted and safe for a busy-spinning thread (`SLOTGUARD_NO_FIFO=1` turns the
  request off); what was obtained is printed and recorded in `meta.json`.

## Keep-alive (opt-in)

`--keepalive` (on `calibrate`, `demo` and `run`; config `platform.keepalive`) runs a
**free-running filler**: a small kernel (a 512 x 512 matmul) issued whenever no slot and no AI chunk
is outstanding, in every in-process mode. The wrapped policy is always asked first, so the filler
never takes an AI turn (nor the static reservation's turn); `naive`, `prio`, `chunk` and `ai_alone`
keep the GPU busy with their own work and never issue a filler; `naive_xproc` is not wrapped (its
child process keeps the GPU busy).

Why: the clock of the reference laptop GPU follows the load (under WDDM, whatever the NVIDIA power
setting). RAN alone, the GPU span of the smallest slot was x1.6 / x3.1 / x6.3 of its back-to-back
value at `T` = 0.5 / 1 / 2 ms, so every mode that leaves the GPU idle (`alone`, `static_tdm`,
`slotguard`) is measured on a slow clock. A server GPU under load does not idle; the filler gives the
laptop that condition.

Why not a gated filler (admitted only if it finishes before the next release, like an AI chunk at
`beta = 0`): measured on the reference laptop, its admission bound, measured on a slowed GPU, no
longer fits the period, so it was never admitted at `T` <= 1000 us (0.00 fillers per slot), and where
it was admitted it left the span at x1.66. A slow clock makes the bound long and a long bound keeps
the clock slow. The gated variant is kept in the code and its tests, but no command uses it.

What it does to the claim: the results describe "this GPU with a background load that never lets
it idle", which is stated in the calibration output, in every block's metadata, in `summary.csv`
(`keepalive`, `n_keepalive`, `n_ka_overrun`), on every per-block line (`fillers=`) and in the claim
wording. The RAN-alone floor and the calibration are measured with the filler running. The bound
and its argument are unchanged: the filler is one more non-preemptive chunk; at a release at most
one chunk is outstanding (an AI chunk, blocking at most `beta`, or one filler), the blocking of a
slot by a running filler and the contention with it are inside the measured `C_1`, and a release
delayed by a filler launch call is inside `J_1`. An AI chunk waits for at most one running filler.
A run uses the keep-alive setting of its calibration; a calibration made with the gated filler of
an earlier version is rejected (recalibrate). Costs: power and heat. Probe P10 measures whether it
is needed and whether it works.

## Limitations

- **Synthetic L1.** Fixed shapes, no real decoding, no data-dependent early termination, one cell, no
  fronthaul. Real slot load varies per slot, which makes `C_ran` harder to bound.
- **Unrealistic slack.** The synthetic slot is sized by calibration to use at most half of its period
  (a sixth of its deadline) and never overlaps the next slot; a loaded real L1 uses most of its
  deadline. The tight-deadline column narrows this gap but does not close it. On the target laptop
  the smallest presets are a front end without a decoder, because per-kernel overhead under WSL2
  makes the full pipeline longer than a 0.5 ms period.
- **Measured, not proven, bounds.** A quantile plus a margin is not a worst case: by construction
  up to 0.1 % of the RAN-alone slots exceed it, and nothing in this study bounds how long such a
  disturbance can be. A ten-minute soak cannot exclude rare events. "Strong guarantee" here means
  that the scheduler provably adds no blocking beyond `beta` under its stated assumptions, not that
  the platform never misses.
- **Results are relative to a noisy platform.** Where the RAN alone already misses or exceeds the
  bound, the scheduler can only be shown to add nothing. On this platform the floor itself was not
  stable: 12 of 190000 slots missed D with the RAN alone in the first session (worst response
  13 ms), and in the calibration of the second session the RAN alone dropped 184 of 100000 slots
  with a worst response of 373 ms; see "Platform floor".
- **Only one existing knob is really tested:** stream priorities as PyTorch exposes them. MIG and MPS
  are not available on the machine; green contexts probably cannot be driven from this stack.
- **Cooperative AI tenant in the same process.** A real co-tenant is a separate, unmodified process;
  enforcing bounded chunks there needs kernel rewriting or driver support.
- **Single process as a stand-in for MPS.** The scheduler is never evaluated across processes;
  `naive_xproc` only observes driver time-slicing between processes.
- **Opaque platform scheduler.** Under WSL2 the GPU is scheduled by the Windows display driver model;
  a datacenter Linux host behaves differently.
- **Python dispatcher.** Tens of microseconds of launch overhead and loop jitter that a C++ dispatcher
  on an isolated core would not have; this inflates `J` and reduces AI throughput.
- **Throughput cost is structural.** Temporal isolation caps AI at `1 - C_ran/T` of GPU time; spatial
  sharing keeps more throughput but offers no bound of this kind.
- **Non-splittable workloads.** A training step longer than `beta_max` is never admitted.
- **Laptop GPU clock follows the load.** Without keep-alive the RAN-alone service time grows with the
  idle fraction of the period: on the reference laptop the GPU span of the smallest slot was x1.6 /
  x3.1 / x6.3 of its back-to-back value at `T` = 0.5 / 1 / 2 ms, and the median service time was
  about 0.45 T at every period. With keep-alive the results describe the platform with the filler
  load. The clock readout (`nvidia-smi.exe` through WSL interop) does not answer while the filler
  saturates the GPU ("clock not readable (0 of N samples ...)"); the GPU span is the evidence.
- **One GPU, one machine, one driver version.**
- **Offline chunk limits did not hold.** In the first session 476 of 187165 chunks (0.25 %) ran
  longer than their calibrated `W_hat` against a declared 0.10 %, 466 of them in the 5 min soak, so
  check C-iii failed; see "Results". The overruns were not confined to one disturbance (0.17 %
  outside the most disturbed 10 s of the soak) and differ by rung; see "Chunk audit detail of the
  first session".
- **One evaluated session.** The registered second session did not run; nothing here is
  replicated, and `beta = 1000 us` was measured for 40 s in total.

## Status and what would come next

**Status.** Closed. Two sessions were planned on the laptop; one was evaluated, one did not run. No
further run is planned on this machine.

Shown, on one laptop GPU under WSL2, at T = 2000 us, in one session:

- Unmanaged co-location breaks the slot deadline (19990 of 20000 slots in-process, 3663 of 20000
  across processes); stream priorities do not help (20000 of 20000).
- Gated admission kept the median response at 318 to 347 us with 0 of 20000 misses at D at AI
  throughput 0.48 (`beta = 0`) to 0.89 (`beta = 1000 us`), and in a 5 min soak at `beta = 0` the
  RAN was not worse than alone by the tool's tests (6 against 12 misses of 150000).
- Fixed chunking also met D for rungs 16 to 128 and 512, at a median response of 441 to 2345 us
  against 315 us.

Not shown:

- A response-time bound (the chunk-bound assumption failed its audit; the deadlines held through
  unused slack at a relaxed timing).
- "No miss".
- An advantage over the RAN alone.
- An advantage of the dynamic rule over a static reservation (degenerate here).
- A replication.
- Anything at the 0.5 ms slot, with a real L1, across processes for the scheduler, or against MPS,
  MIG or green contexts.

**What would come next.**

1. A platform whose floor is measured first: native Linux, the dispatcher in C++ on an isolated
   core in a real-time scheduling class (`SCHED_FIFO`), fixed GPU clocks, no display on the GPU.
   Gate before any co-location experiment: the RAN alone drops no slot and misses no deadline at
   the real timing over a long run (hours, not minutes).
2. A real PUSCH pipeline (cuPHY / pyAerial, or a Sionna-based receiver) with per-slot load known one
   slot ahead from the MAC schedule.
3. The dispatcher outside the tenant process: a C++ admission service on an isolated core, tenants
   under MPS that request a time budget before each chunk.
4. Chunk limits that are not a one-off offline measurement: `W_hat` estimated in situ and tracked
   online with a declared coverage, with a bounded fallback (no overlap, or no admission for a
   number of slots) on an overrun or on a detected platform disturbance. The first session shows
   why: limits from a short calibration did not hold over five minutes.
5. Bounded AI kernels without hand rewriting: a compiler pass that splits long kernels or inserts
   yield points, so that `W_hat` is enforced by construction rather than measured.
6. Temporal gating for the RAN's critical window combined with spatial sharing (green contexts) for
   the rest, with a measured memory-bandwidth interference term.
7. Probabilistic execution-time bounds (extreme-value analysis) and a bound on miss probability per
   hour of operation.
8. Several AI tenants with priorities and budgets, shedding the lowest priority first.

Items 2 and 5 have since been taken up, on a datacenter GPU, by the prototype in
[prototypes/yield_matmul/](../prototypes/yield_matmul/README.md).

Any such study should register its protocol before the run, as done here, and use several sessions
with RAN-alone and co-located blocks interleaved, so that time and condition are not confounded (in
the soaks of the first session they are: the order was fixed).

## Hardware and software

Developed for: NVIDIA GeForce RTX 3050 Ti Laptop GPU (Ampere, 20 SMs, 4 GiB), Windows with WSL2
(Ubuntu 22.04), PyTorch 2.4.1 built for CUDA 12.1, Python 3.12. CI runs CPU-only on Ubuntu with
Python 3.12. The design targets this one machine; numbers from it are not general.
