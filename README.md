# ran-ai-colocation: 5G RAN and AI on one server GPU

Sharing one GPU between hard-deadline 5G RAN slot processing and AI work, measured on an
NVIDIA L40S server GPU (142 SMs). A GPU that runs the physical layer is idle for most of
every slot, but a slot that waits behind a long AI kernel misses its deadline. Here the
AI kernels are yieldable: they poll a stop flag and leave the GPU within tens of
microseconds, on the whole GPU or only on the SMs the slot needs.

## Latest result

A real 5G uplink slot (NVIDIA cuPHY PUSCH receive, through pyAerial) next to
Qwen2.5-1.5B prefill, on one dedicated NVIDIA L40S, at slot periods T = 1 ms and 0.5 ms:

- **0 of 80,000 slots missed their deadline** (60,000 next to the LLM, 20,000 with the
  slot alone as a reference).
- Without control (the same AI never stopped, the slot on a high-priority stream):
  13,132 of 20,000 missed.
- Worst slot response: 247 µs.
- AI throughput kept, relative to the LLM alone: 60 to 92 % with partial yield, against
  30 to 74 % with a whole-GPU stop.

![A real 5G uplink slot next to the LLM](prototypes/yield_matmul/results/cuphy_coloc.png)

Partial yield stops only the AI programs on the SMs freed for the slot. The slot is
released by a kernel on the GPU clock, not by the host. One slot configuration, one run
of 5,000 slots per setting. On a more heavily loaded node, host stalls delayed some
gates and the whole-GPU stop missed 125 of 20,000. Method and limitations:
[prototypes/yield_matmul/README.md](prototypes/yield_matmul/README.md). Full tables:
[RESULTS.md, section 13](prototypes/yield_matmul/RESULTS.md#13-a-real-5g-uplink-slot-cuphy-pusch-receive-next-to-qwen25-prefill).

## Completed results by stage

All measured on the NVIDIA L40S. Sections refer to
[prototypes/yield_matmul/RESULTS.md](prototypes/yield_matmul/RESULTS.md).

| Stage | Result | Section |
|---|---|---|
| Yieldable matmul, hand-written | yields with a p99 of 32 to 37 µs, for about 2 to 11 % of throughput | 1 to 6 |
| Co-location with a synthetic slot | unmanaged: slot responses of 3.8 to 7.4 ms; with the yield gate: 0 misses | 7 |
| Source-to-source pass | generated matmul stops as fast as the hand-written one (p50 25 against 24 µs) | 8 |
| Qwen2.5-1.5B on generated kernels | stop and resume bit-identical in all 8 cases | 9 |
| Stoppable LLM stream, synthetic slot | 0 misses in 5000 slots per condition; AI kept 68 to 71 % at T = 1 ms, 40 to 49 % at 0.5 ms | 11 |
| Partial yield, synthetic slot | AI kept 78 to 87 %, against 46 to 67 % for a whole-GPU stop | 12 |
| Real cuPHY PUSCH slot, GPU-timed release | 0 of 80,000 missed (13,132 of 20,000 without control), worst response 247 µs, AI kept 60 to 92 % | 13 |

The LLM rows are for a 4 × 2048 prefill (batch × tokens), except the last, which also
covers 1 × 2048.

## Running

Commands, setup and job scripts are in
[prototypes/yield_matmul/README.md](prototypes/yield_matmul/README.md#running).

## Repository layout

| Path | Contents |
|---|---|
| `prototypes/yield_matmul/` | the main work: yieldable kernels, the pass, the LLM, the real cuPHY slot, and the L40S results |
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
slot timing on that platform. This motivated yieldable kernels, which need no offline
limits. Full record: [docs/SLOTGUARD_STUDY.md](docs/SLOTGUARD_STUDY.md).
