# Yieldable GPU kernels for RAN and AI on one GPU

A GPU that runs the 5G physical layer is idle for most of every slot, but one long AI
kernel still on the GPU when a slot arrives makes the slot miss its deadline. Here the AI
kernels are **yieldable**: they poll a stop flag and leave the GPU within tens of
microseconds, saving their partial work. The scheduler needs no prediction of how long
an AI kernel will run. All results are measured on an NVIDIA L40S server GPU (142 SMs).

## Result

A real uplink slot (NVIDIA cuPHY PUSCH receive, through pyAerial) next to Qwen2.5-1.5B
prefill on one dedicated NVIDIA L40S, at slot periods T = 1 ms and 0.5 ms:

- **0 of 80,000 slots missed their deadline** (60,000 next to the LLM, 20,000 with the
  slot alone as a reference), and no transport block failed to decode.
- Without control (the same AI never stopped, the slot on a high-priority stream),
  13,132 of 20,000 slots missed.
- Worst slot response: 247 µs.
- AI throughput kept: 60 to 92 % with partial yield, against 30 to 74 % with a whole-GPU
  stop.

![A real 5G uplink slot next to the LLM](results/cuphy_coloc.png)

| Prefill (batch × tokens), T | Misses, no control | Misses, with yield | Worst response | AI kept: whole-GPU stop | partial 20 % | partial 40 % |
|---|---|---|---|---|---|---|
| 4 × 2048, 1 ms | 3,707 | 0 | 247 µs | 74 % | 92 % | 79 % |
| 4 × 2048, 0.5 ms | 4,908 | 0 | 242 µs | 38 % | 83 % | 69 % |
| 1 × 2048, 1 ms | 1,286 | 0 | 159 µs | 61 % | 80 % | 71 % |
| 1 × 2048, 0.5 ms | 3,231 | 0 | 246 µs | 30 % | 67 % | 60 % |

5,000 slots per condition; "with yield" covers the whole-GPU stop and both partial
settings, and "worst response" is over those. No control is a separate run of the same
code on a busier node. The slot is a 100 MHz uplink (273 PRBs, 30 kHz), 4 rx
antennas, 1 layer, MCS 27, and takes 105 µs (p50) alone on the GPU. Full tables are in
[RESULTS.md](RESULTS.md), section 13.

## Completed results by stage

| Stage | Result | Code | RESULTS.md |
|---|---|---|---|
| 1. Yieldable matmul, hand-written | yields with a p99 of 32 to 37 µs, for about 2 to 11 % of throughput | `yieldmm/`, `bench/run_stage1.py` | 1 to 6 |
| 1b. Co-location, synthetic slot | unmanaged: responses of 3.8 to 7.4 ms; yield gate: 0 misses | `bench/run_stage1b.py` | 7 |
| 2. Source-to-source pass | generated matmul stops as fast as the hand-written one (p50 25 against 24 µs) | `yieldpass/`, `bench/run_stage2.py` | 8 |
| LLM 1. Qwen2.5-1.5B on generated kernels | stop and resume bit-identical in all 8 cases | `llm/`, `bench/run_llm_check.py` | 9 |
| LLM 2, 2b. Stoppable op stream | 0 misses in 5000 slots per condition; AI kept 68 to 71 % at T = 1 ms, 40 to 49 % at 0.5 ms (4 × 2048) | `llm/preempt.py`, `llm/guarded.py`, `bench/run_llm_coloc.py`, `bench/run_llm_preempt_check.py` | 10, 11 |
| Partial yield, synthetic slot | AI kept 78 to 87 %, against 46 to 67 % for a whole-GPU stop (4 × 2048) | `bench/run_partial_check.py`, `bench/run_partial_coloc.py` | 12 |
| Real cuPHY slot, GPU-timed release | the result above | `bench/aerial_slot.py`, `bench/gpu_timed.py`, `aerial/` | 13 |

## Terms

| Term | Meaning here |
|---|---|
| slot, release | the periodic RAN workload; the instant it is due to start, every T |
| response, miss | slot finish minus its release; a miss is a response longer than T |
| lead | how long before the release the AI is told to stop |
| whole-GPU stop | every AI program stops for the slot |
| partial yield | only the AI programs on the SMs freed for the slot stop (20 % or 40 % of the SMs) |
| GPU-timed release | a kernel on the GPU clock raises the stop and starts the slot, instead of the host |
| AI kept | AI throughput next to the slot, as a share of cuBLAS/SDPA prefill alone |

## How it works

**Yieldable kernels.** Each AI kernel is a persistent Triton kernel with one program per
SM, taking output tiles from a shared queue. It polls a stop flag in device memory
between tiles, and optionally every N steps of its inner loop (k4 = every 4). On a stop
it saves its partial result, and the next launch resumes it.

**The pass.** `yieldpass/` rewrites an ordinary Triton kernel into that form before
Triton compiles it. It works out which loop variables must be saved. The LLM's matmul
and attention kernels are generated this way, and its short ops check the flag on entry,
so the whole forward pass can be stopped and re-issued.

**Partial yield.** The stop can name a set of SMs. Programs on those SMs leave, the
others keep running, and extra programs rejoin after the slot. Memory-bound AI ops slow
the slot through memory bandwidth, so they get a whole-GPU stop instead.

**GPU-timed release.** The host queues each slot about two periods ahead, behind a gate
kernel that waits on the GPU clock. The gate stops the AI at the lead and lets the slot
start at its release. A late host therefore does not delay the slot.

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
qsub -P <project> -l gpu_type=L40S scripts/partial_check.qsub      # partial yield: output, placement
qsub -P <project> -l gpu_type=L40S scripts/partial_coloc.qsub --part matmul  # partial yield timing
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
| `yieldmm/` | hand-written yieldable matmul and its runtime |
| `yieldpass/` | the source-to-source pass, its runtime and example kernels |
| `llm/` | Qwen2.5 as a stream of ops, its kernels, the stoppable stream |
| `bench/` | benchmarks, the real slot, the GPU-timed release, figure and debug scripts |
| `aerial/`, `scripts/`, `tests/` | Aerial setup and patch, SGE job scripts, CPU-only tests of the pass |
| `results/` | result files per run, and the figures |

This code is separate from the SlotGuard package of the earlier exploratory study;
nothing under `src/`, `tests/` or `configs/` at the root uses it, and the CI does not run
it.

## Limitations

- One slot configuration (single cell, single UE, fixed parameters), one GPU model, one
  run per setting. The slot is short (about 110 µs), so a slot that fills most of T is
  not tested.
- A host stall longer than the queue-ahead (about two periods) can still cost slots.
  Earlier runs on busier nodes missed 1 and 4 of 80,000, and a repeat of the whole-GPU
  stop on a node at load 10 missed 125 of 20,000, all from late-started gates. A run
  on a dedicated node is pending.
- Prefill only; decode is not measured. The AI's re-issue path still runs in Python.
- The pass accepts kernels with one reduction loop.

## More

[RESULTS.md](RESULTS.md) has every table, the design details and the diagnostics.
Earlier summary figures: [stages 1, 1b and 2](results/summary.png),
[LLM co-location](results/llm_coloc.png).
