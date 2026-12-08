# Sharing a GPU between the 5G physical layer and an LLM: the prototype

**No cuPHY slot missed its deadline, and the LLM kept 83–92% of its throughput.**

In AI-RAN, the GPU that runs the 5G physical layer also serves AI workloads. A slot
arrives every 0.5 ms at 30 kHz subcarrier spacing and must finish before the next one
starts, but once an AI kernel occupies the SMs, the GPU does not interrupt it for a newly
arrived PHY kernel. This prototype changes only the AI side: the LLM's kernels can
**pause** on request within tens of microseconds. cuPHY's GPU code is not modified, and
the LLM's outputs are unchanged. All results are measured on an NVIDIA L40S server GPU
(142 SMs).

## Result

The unmodified cuPHY PUSCH receiver (through pyAerial) next to Qwen2.5-1.5B prefill, in
one process on one NVIDIA L40S, at T = 0.5 ms (the real slot rate) and 1 ms
(relaxed):

- **With the gate kernel, no slot missed its deadline** in either pause case, and no
  transport block failed to decode. That is 5,000 slots per case, 60,000 slots next to
  the LLM in total. Worst slot response: 247 µs.
- **Without control** (the same LLM never paused, the receiver on a high-priority
  stream), 13,132 of 20,000 slots missed.
- **LLM throughput kept with a partial pause on 20 % of the SMs:** 83–92 % at batch 4,
  against 38–74 % for a full pause. At batch 1: 67–80 % against 30–61 %.

![A real 5G uplink slot next to the LLM](results/cuphy_coloc.png)

| Prefill (batch × tokens), T | Misses, no control | Misses, with pausing | Worst response | AI kept: full pause | partial 20 % | partial 40 % |
|---|---|---|---|---|---|---|
| 4 × 2048, 1 ms | 3,707 | 0 | 247 µs | 74 % | 92 % | 79 % |
| 4 × 2048, 0.5 ms | 4,908 | 0 | 242 µs | 38 % | 83 % | 69 % |
| 1 × 2048, 1 ms | 1,286 | 0 | 159 µs | 61 % | 80 % | 71 % |
| 1 × 2048, 0.5 ms | 3,231 | 0 | 246 µs | 30 % | 67 % | 60 % |

5,000 slots per condition; "with pausing" covers the full pause and both partial
settings, and "worst response" is over those. No control is a separate run of the same
code on a busier node. The slot is a 100 MHz uplink (273 PRBs, 30 kHz), 4 rx
antennas, 1 layer, MCS 27, and takes 105 µs (p50) alone on the GPU. Full tables are in
[RESULTS.md](RESULTS.md), section 13.

## Completed results by stage

| Stage | Result | Code | RESULTS.md |
|---|---|---|---|
| 1. Pausable matmul, hand-written | pauses with a p99 of 32 to 37 µs, for about 2 to 11 % of throughput | `yieldmm/`, `bench/run_stage1.py` | 1 to 6 |
| 1b. Co-location, synthetic slot | no control: responses of 3.8 to 7.4 ms; with pausing: 0 misses | `bench/run_stage1b.py` | 7 |
| 2. Source-to-source pass | generated matmul stops as fast as the hand-written one (p50 25 against 24 µs) | `yieldpass/`, `bench/run_stage2.py` | 8 |
| LLM 1. Qwen2.5-1.5B on generated kernels | stop and resume bit-identical in all 8 cases | `llm/`, `bench/run_llm_check.py` | 9 |
| LLM 2, 2b. Fully pausable LLM | 0 misses in 5000 slots per condition; AI kept 68 to 71 % at T = 1 ms, 40 to 49 % at 0.5 ms (4 × 2048) | `llm/preempt.py`, `llm/guarded.py`, `bench/run_llm_coloc.py`, `bench/run_llm_preempt_check.py` | 10, 11 |
| Partial pause, synthetic slot | AI kept 78 to 87 %, against 46 to 67 % for a full pause (4 × 2048) | `bench/run_partial_check.py`, `bench/run_partial_coloc.py` | 12 |
| Real cuPHY slot, gate kernel | the result above | `bench/aerial_slot.py`, `bench/gpu_timed.py`, `aerial/` | 13 |

## Terms

The code, its flags and [RESULTS.md](RESULTS.md) use older names: *yield* or
*stop* for a pause, *whole-GPU stop* for a full pause, *partial yield* for a partial
pause, and *GPU-timed release* for the gate kernel.

| Term | Meaning here |
|---|---|
| slot, release | the periodic RAN workload; the instant it is due to start, every T |
| response, miss | slot finish minus its release; a miss is a response longer than T |
| pause | an AI kernel leaves the GPU on request and later resumes where it was |
| full pause | every AI program pauses for the slot |
| partial pause | only the AI programs on the SMs named by the flag pause (20 % or 40 % of the SMs) |
| gate kernel | a kernel on the GPU clock sets the flag and lets the slot start, instead of the host |
| lead | how long before the release the flag is set |
| AI kept | LLM throughput next to the slot, as a share of cuBLAS/SDPA prefill alone |

## How it works

**1. Kernels that can pause.** `yieldpass/` is a source-to-source pass that rewrites an
ordinary Triton kernel before Triton compiles it. The rewritten kernel checks a flag in
GPU memory between output tiles, and optionally every N steps of its inner loop (k4 =
every 4). On a pause it saves its partial result and later resumes without redoing
finished work. The LLM's matmul and attention kernels are written in plain Triton and
rewritten by the pass; its short ops check the flag on entry.

**2. Partial pause.** The flag can name a set of SMs. The LLM pauses only there and keeps
running on the rest. Two bandwidth-heavy ops slow the slot through memory bandwidth, so
they get a full pause: the host sets it in the slot's gate kernel for the output layer,
and the activation kernel turns a partial pause into a full one itself. Full pauses
happen in 17–25 % of slots at batch size 4.

**3. The GPU sets the flag on time.** The host queues a small gate kernel in front of the
receiver, about two slots ahead. It waits on the GPU clock and sets the flag shortly
before the slot; the receiver starts when it ends. After the receiver, the flag is
cleared. A late host therefore does not delay the slot.

## Running

On an SGE batch cluster. The model weights are not in the repository; download them once
on a login node:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-1.5B', local_dir='models/Qwen2.5-1.5B', allow_patterns=['*.json','*.safetensors','*.txt','LICENSE'])"
```

```bash
# once, from this directory on a login node (module name is site-specific)
module load python3/3.12.4 && python3 -m venv .venv && . .venv/bin/activate
pip install torch numpy --index-url https://download.pytorch.org/whl/cu126
# measurements run as batch jobs on a GPU node, never on the login node
qsub -P <project> -l gpu_type=L40S scripts/stage1.qsub    # stage 1 (add --quick for a smoke test)
qsub -P <project> -l gpu_type=L40S scripts/stage1b.qsub   # stage 1b
qsub -P <project> -l gpu_type=L40S scripts/stage2.qsub    # stage 2
qsub -P <project> -l gpu_type=L40S scripts/debug.qsub     # repeated, interleaved overhead run
pip install transformers safetensors huggingface_hub           # for the LLM steps
qsub -P <project> -l gpu_type=L40S scripts/llm_check.qsub  # LLM step 1 (output check, timing)
qsub -P <project> -l gpu_type=L40S scripts/llm_ops.qsub    # per-op GPU and host time
qsub -P <project> -l gpu_type=L40S scripts/llm_coloc.qsub  # LLM steps 2 and 2b (co-location)
qsub -P <project> -l gpu_type=L40S scripts/llm_preempt_check.qsub  # step 2b output check
qsub -P <project> -l gpu_type=L40S scripts/partial_check.qsub      # partial pause: output, placement
qsub -P <project> -l gpu_type=L40S scripts/partial_coloc.qsub --part matmul  # partial pause timing
qsub -P <project> -l gpu_type=L40S scripts/partial_coloc.qsub --part llm --fracs 0.2,0.4
qsub -P <project> -l gpu_type=L40S -v AERIAL_DIR=<dir> scripts/partial_coloc_cuphy.qsub --fracs 0.2,0.4 --release gpu  # real slot
# CPU-only tests of the pass (no GPU needed)
python -m pytest -q tests
```

The real-slot job runs in NVIDIA's Aerial container with a small patch to pyAerial
(`aerial/pyaerial_pusch_nogil.patch`); set it up once as in
[aerial/README.md](aerial/README.md). Each benchmark writes `results/<gpu>-<time>/*.json`.
The figures are regenerated with `python bench/make_figure.py`,
`python bench/make_llm_figure.py` and `python bench/make_cuphy_figure.py`.

## Layout

| Path | Contents |
|---|---|
| `yieldmm/` | hand-written pausable matmul and its runtime |
| `yieldpass/` | the source-to-source pass, its runtime and example kernels |
| `llm/` | Qwen2.5 as a stream of ops, its kernels, the stoppable stream |
| `bench/` | benchmarks, the real slot, the gate kernel, figure and debug scripts |
| `aerial/`, `scripts/`, `tests/` | Aerial setup and patch, SGE job scripts, CPU-only tests of the pass |
| `results/` | result files per run, and the figures |

This code is separate from the SlotGuard package of the earlier exploratory study;
nothing under `src/`, `tests/` or `configs/` at the root uses it, and the CI does not run
it.

## Limitations

- Zero misses is a measurement, not a guarantee.
- One slot configuration (single cell, single UE, fixed parameters, no fronthaul or L2),
  one GPU model, one run per setting. The slot is short (about 110 µs), so a slot that
  fills most of T is not tested.
- A host stall longer than the queue-ahead (about two periods) can still cost slots.
  Earlier full runs on busier nodes missed 1 and 4 slots, and a repeat of the full pause
  on a node at load 10 missed 125 of 20,000, all from late-started gates. A run with the
  whole node reserved (no other jobs) is pending.
- Slot timing comes from the test harness, not from radio sample arrival; the GPU clock
  is not synchronized to the network clock; the receiver shares the LLM's process.
- Prefill only; decode is not measured. The AI's re-issue path still runs in Python.
- The pass accepts kernels with one reduction loop.

## More

[RESULTS.md](RESULTS.md) has every table, the design details and the diagnostics.
Earlier summary figures: [stages 1, 1b and 2](results/summary.png),
[LLM co-location](results/llm_coloc.png).
