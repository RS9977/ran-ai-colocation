# Sharing a GPU between the 5G physical layer and an LLM

**No cuPHY slot missed its deadline, and the LLM kept 83–92% of its throughput.**

This repository (`ran-ai-colocation`) holds the code and measurements behind that result,
taken on an NVIDIA L40S server GPU (142 SMs).

## The question

In AI-RAN, the GPU that runs the 5G physical layer also serves AI workloads. A slot
arrives every 0.5 ms at 30 kHz subcarrier spacing, and its processing must finish before
the next slot starts. Once an AI kernel occupies the SMs, the GPU does not interrupt it
for a newly arrived PHY kernel.

Can changing only the AI side keep the RAN unaffected? Here cuPHY's GPU code is not
modified, and the LLM's outputs are unchanged.

## Approach

1. **Kernels that can pause.** A source-to-source compiler pass rewrites ordinary Triton
   kernels. Each rewritten kernel checks a flag in GPU memory, pauses within tens of
   microseconds, and resumes without redoing finished work.
2. **Partial pause.** The flag names 20 % of the SMs, and the LLM pauses only there. Two
   bandwidth-heavy ops, the output layer and the activation, get a full pause instead.
   Full pauses happen in 17–25 % of slots at batch size 4.
3. **The GPU sets the flag on time.** The host queues a small gate kernel in front of the
   receiver, about two slots ahead. The gate kernel waits on the GPU clock and sets the
   flag shortly before the slot; the receiver starts when it ends. After the receiver,
   the flag is cleared.

## Result

The unmodified cuPHY PUSCH receiver (through pyAerial; 100 MHz, 4 rx antennas, 1 layer,
MCS 27) ran in the same process as Qwen2.5-1.5B prefill (2048-token requests, batch 1 or
4), at T = 0.5 ms (the real slot rate) and 1 ms (relaxed), 5,000 slots per case.

- **Without control, most slots missed**, even with the receiver on a high-priority CUDA
  stream: 3,707 of 5,000 at T = 1 ms and 4,908 at 0.5 ms for batch 4, and 13,132 of
  20,000 over all four settings.
- **With the gate kernel, no slot missed** in either pause case, and every transport
  block decoded. That is 5,000 slots per case, 60,000 slots next to the LLM in total.
  Worst slot response: 247 µs.
- **Partial pause kept 83–92 % of the LLM's throughput** at batch 4, against 38–74 % for
  a full pause. At batch 1: 67–80 % against 30–61 %. Throughput is relative to the LLM
  alone in PyTorch.

![A real 5G uplink slot next to the LLM](prototypes/yield_matmul/results/cuphy_coloc.png)

**Limitations.** Zero misses is a measurement, not a guarantee. The workload is light:
one uplink configuration, one cell, one UE, no fronthaul or L2, one GPU type, one run per
setting. Slot timing comes from the test harness, not from radio sample arrival, and the
GPU clock is not synchronized to the network clock. The receiver shares the LLM's
process. A host delayed by more than about two slots can still queue a gate too late: on
a more heavily loaded node, the full pause missed 125 of 20,000. Prefill only.

**Names in the code.** The code and RESULTS.md say *whole-GPU stop* for a
full pause, *partial yield* for a partial pause, *yieldable* for a kernel that can pause,
and *GPU-timed release* for the gate kernel. Method and commands:
[prototypes/yield_matmul/README.md](prototypes/yield_matmul/README.md). Full tables:
[RESULTS.md, section 13](prototypes/yield_matmul/RESULTS.md#13-a-real-5g-uplink-slot-cuphy-pusch-receive-next-to-qwen25-prefill).

## Completed results by stage

All measured on the NVIDIA L40S. Sections refer to
[prototypes/yield_matmul/RESULTS.md](prototypes/yield_matmul/RESULTS.md).

| Stage | Result | Section |
|---|---|---|
| Pausable matmul, hand-written | pauses with a p99 of 32 to 37 µs, for about 2 to 11 % of throughput | 1 to 6 |
| Co-location with a synthetic slot | no control: slot responses of 3.8 to 7.4 ms; with pausing: 0 misses | 7 |
| Source-to-source pass | generated matmul stops as fast as the hand-written one (p50 25 against 24 µs) | 8 |
| Qwen2.5-1.5B on generated kernels | stop and resume bit-identical in all 8 cases | 9 |
| Fully pausable LLM, synthetic slot | 0 misses in 5000 slots per condition; AI kept 68 to 71 % at T = 1 ms, 40 to 49 % at 0.5 ms | 11 |
| Partial pause, synthetic slot | AI kept 78 to 87 %, against 46 to 67 % for a full pause | 12 |
| Real cuPHY PUSCH slot, gate kernel | no slot missed in 60,000 next to the LLM (13,132 of 20,000 without control), worst response 247 µs, LLM kept 83–92 % at batch 4 with a partial pause | 13 |

The LLM rows are for a 4 × 2048 prefill (batch × tokens).

## Running

Commands, setup and job scripts are in
[prototypes/yield_matmul/README.md](prototypes/yield_matmul/README.md#running).

## Repository layout

| Path | Contents |
|---|---|
| `prototypes/yield_matmul/` | the main work: pausable kernels, the pass, the LLM, the real cuPHY slot, and the L40S results |
| `src/`, `configs/`, `tests/`, `docs/`, `results/` | earlier exploratory study (SlotGuard): package, configuration, tests, write-up and report |

## Background

GPU-accelerated 5G physical layers (for example NVIDIA Aerial cuPHY) process one slot
every 0.5 ms at 30 kHz subcarrier spacing. CUDA kernels are not preempted at fine
granularity, so short RAN kernels wait behind long AI kernels, and a missed slot deadline
is a fronthaul timing violation.

The existing mechanisms each fall short: MIG is a static partition, MPS caps the SM share
without memory isolation, stream priorities do not preempt running kernels, and green
contexts partition SMs but not L2 or memory bandwidth. Related systems build on them:
YinYangRAN, Eunoia (arXiv 2610.15404), Beaver (arXiv 2610.02522), ScaleRAN
(arXiv 2610.23072) and Weaver (arXiv 2609.35276). The comparison table is in
[docs/SLOTGUARD_STUDY.md](docs/SLOTGUARD_STUDY.md#the-problem).

## License and citing related work

MIT, see [LICENSE](LICENSE). When referring to the related systems, cite them by their arXiv
identifiers: Eunoia (arXiv 2610.15404), Beaver (arXiv 2610.02522), ScaleRAN (arXiv 2610.23072),
Weaver (arXiv 2609.35276); YinYangRAN and NVIDIA Aerial cuPHY by name.

## Earlier exploratory study (SlotGuard)

An initial exploration of chunked admission: AI work is admitted only in chunks whose
offline-measured duration fits before the next slot. It showed that unmanaged co-location
breaks slot deadlines and that stream priorities do not help, but its own bound was not
established: 476 of 187165 chunks ran longer than their offline limit (0.25 %; declared
limit 0.10 %), and a second session did not run because the RAN alone did not hold the
slot timing on that platform. This motivated kernels that can pause, which need no offline
limits. Full record: [docs/SLOTGUARD_STUDY.md](docs/SLOTGUARD_STUDY.md).
