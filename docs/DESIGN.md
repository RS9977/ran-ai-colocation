# SlotGuard: design document

A small, rigorous toy study of GPU sharing between a hard-deadline periodic workload (a synthetic 5G RAN
slot pipeline) and best-effort AI workloads, on a single laptop GPU.

Status: the CORE parts are implemented (see "Implementation notes" at the end). The simulator,
the dispatcher, the policies and the analysis are tested on CPU; the GPU code paths were written
without access to a GPU and are unverified until the staged run plan (section 9) has been run.
No GPU result exists yet. Numbers marked *(est.)* are estimates to be replaced by calibration on
the target machine; numbers marked *(meas.)* were measured on the target machine. Items are tagged
**CORE** (must be implemented; the three claims depend on them) or **OPTIONAL** (implement only
after the core runs end to end; nothing core depends on them).

---

## 0. Summary of the design in one page

- **One process, one dispatcher thread, two CUDA streams.** The dispatcher is a busy-spinning event loop
  that is the only code that submits GPU work. It releases one RAN slot every 0.5 ms (a pre-captured CUDA
  graph) and decides when, and how large, the next piece of AI work may be.
- **AI work is expressed as bounded chunks.** Each AI tenant exposes a *ladder* of chunk sizes (rows of a
  matmul, training batch size, bytes of a copy). Each rung has a measured duration bound.
- **The proposed scheduler is one admission rule with one knob, the blocking budget `beta`:**
  an AI chunk `c` may be issued at time `s` only if the RAN stream is idle, no AI chunk is outstanding, and
  `s + W_c + guard <= r_next + beta`, where `r_next` is the next RAN release. The scheduler picks the
  largest rung that fits.
  - `beta = 0`: AI runs only inside the idle gaps between slots (temporal isolation). RAN never overlaps AI.
  - `0 < beta <= D - C_ran - J`: AI may run past a release and consume some of the deadline slack.
- **Guarantee (conditional, stated with assumptions):** worst-case RAN response time
  `R <= C_ran + beta + J <= D`. The bound is computed before the run from calibrated terms and every
  measured response is checked against it afterwards. The `beta = 0` form needs only execution-time and
  jitter bounds and is the primary result. The `beta > 0` form additionally assumes that sharing is no
  worse than serial execution; it is a hypothesis that the experiment tests, not a result of equal standing.
- **The bound is relative to the platform.** The terms are measured, not proven, and a laptop GPU under
  WSL2 has disturbances no scheduler in the guest can remove. The RAN running alone defines the platform
  floor (misses, bound violations); the scheduler's claim is "no worse than the floor, and zero when the
  floor is zero". Each execution-time term is a declared quantile (p99.9 by default) of the measured
  samples plus a margin, so the bound is stated as "holds except at the disturbance rate of the RAN
  alone", and that rate is re-measured in every block (section 4.6).
- **"Dynamic" is demonstrated, not asserted.** The gated scheduler is compared against a *static*
  slot-aware reservation with the same guarantee (fixed chunk at a fixed offset, sized for the worst case),
  under constant and under variable RAN load.
- **Everything is falsifiable.** Each claim has a numeric pass/fail criterion and "the existing knob was
  actually sufficient on this machine" is an allowed, reported outcome.
- **CPU-only CI.** The scheduler, the dispatcher loop and the analysis run against a simulated GPU backend
  with a virtual clock, so the guarantee argument is tested without a GPU.
- **Staged run plan (section 9).** probe (1 min) -> calibrate (3 min) -> `demo` (under 10 min, one
  figure) -> one session per tenant (about 1 h each).

### 0.1 Scope: CORE versus OPTIONAL

| Item | Status | Why |
|---|---|---|
| Dispatcher, gated policy, simulator, CPU tests | CORE | The guarantee and its test |
| Synthetic RAN slot as a CUDA graph, presets, light/heavy pattern | CORE | The victim workload |
| Tenants `matmul`, `mlp`, `memcpy` | CORE (`matmul` first; the other two only after the `matmul` session works) | Compute, training and bandwidth aggressors |
| Modes `alone`, `ai_alone`, `naive`, `naive_xproc`, `prio`, `chunk`, `static_tdm`, `slotguard` | CORE | Claims A, B, C |
| `probe`, two-stage calibration, `demo`, `run`, `analyze`, `plot`, `sim` | CORE | Run plan |
| Online adaptation (`adapt: true`) in the policy, tested on the simulator | CORE (about 40 lines) | Graceful degradation, shown in simulation |
| Fault injection on the GPU (E7, mode `slotguard_auto`) | OPTIONAL | Demonstration only; excluded from all criteria |
| `chunk_prio` (M3p) | OPTIONAL | Refines claim B; not needed for it |
| Soak at `beta = beta_max` | OPTIONAL (`--soak-bmax`) | Secondary result about A3 |
| Green contexts (M4, `greenctx.py`) | OPTIONAL, expected not to work on this stack | Second "existing knob" |

Everything OPTIONAL is off in `configs/default.yaml`.

---

## 1. Problem statement and claims

### 1.1 Problem

GPU-accelerated 5G physical layers (for example NVIDIA Aerial cuPHY) process one slot every 0.5 ms at
30 kHz subcarrier spacing, and uplink processing has to complete within roughly 1.5 ms. Operators want to
use the idle capacity of the same GPU for AI inference or training ("AI-RAN"). The published systems
cited below report that a co-located AI workload makes the physical layer miss slot deadlines: CUDA
kernels are not preempted at fine granularity, so short RAN kernels wait behind long AI kernels
(head-of-line blocking), and even when they run concurrently they contend for SMs, L2 cache and memory
bandwidth. A missed slot deadline is a fronthaul timing violation and can take the cell down. The
physical layer is a hard real-time workload, so percentile latency targets are the wrong success
criterion; what is needed is a bound.

Existing mechanisms each cover part of the problem:

| Mechanism | What it gives | What it does not give |
|---|---|---|
| MIG | Hard static partition | Reconfiguration needs an idle GPU and takes seconds; not on all GPUs |
| MPS thread percentage | SM share cap | No memory or bandwidth isolation |
| Stream priorities | Preference among pending work in one context | No preemption of running kernels |
| Green contexts | SM partition, fast switching between pre-created contexts | Immutable once created; no L2 / bandwidth isolation |

Recent systems build on these: MPS partitioning (YinYangRAN), learned per-slot SM-demand prediction with
SM masks (Eunoia, arXiv 2610.15404), pre-created green-context pairs plus rewritten ML kernels to guard
memory bandwidth (Beaver, arXiv 2610.02522), ladders of green-context profiles (ScaleRAN,
arXiv 2610.23072), co-located foundation-model training (Weaver, arXiv 2609.35276). All of them report
empirical tail percentiles (p99, p99.9). None states a response-time bound with explicit assumptions.

Bibliographic details are given by the arXiv identifiers; mechanism figures quoted from these papers were measured on
datacenter GPUs.

### 1.2 The idea being tested

The RAN slot schedule is periodic and known in advance. If (i) the RAN slot's execution time is bounded,
and (ii) every piece of AI work is bounded in duration and is only issued when a simple timing test passes,
then the blocking any slot can suffer is bounded, and classic non-preemptive response-time analysis gives

```
R  <=  C_ran + B_max + J  <=  D
```

where `C_ran` is the slot's worst-case execution time, `B_max` the worst-case blocking by AI work, `J` the
release jitter, and `D` the deadline. This is a scheduling-level guarantee that does not rely on the driver
honouring priorities or on SM partitioning.

One caveat shapes the whole design. Classic non-preemptive analysis assumes a uniprocessor that runs one
job at a time. A GPU does not: kernels from two streams of one context can execute concurrently and slow
each other down, and work from two processes is time-sliced by the driver. The analysis therefore applies
cleanly only when the scheduler prevents overlap altogether (`beta = 0`, temporal isolation). Allowing
overlap (`beta > 0`) needs an extra assumption about how the GPU shares, stated as A3 in section 5.3.

### 1.3 Claims the experiments must support

| ID | Claim | Kind of evidence |
|---|---|---|
| **A** | Co-locating AI work with the RAN slot pipeline on one GPU breaks slot deadlines, in the same process (two streams) and/or from a second process. Sub-result (attribution): whether the in-process damage behaves like head-of-line blocking (RAN tail grows one-for-one with the duration of the AI kernel) or like concurrent contention (proportional slowdown). | Miss rate vs platform floor; slope of tail response vs AI chunk duration |
| **B** | The existing knob *that can be exercised on this machine*, CUDA stream priorities as PyTorch exposes them, does not restore the RAN-alone behaviour for every AI tenant in the suite. MIG and MPS cannot be tested here and green contexts probably cannot; for those the README cites the literature and says "not evaluated". | Miss episodes per tenant vs platform floor |
| **C** | A dynamic, slot-aware scheduler with bounded-blocking AI execution gives a strong, explicitly conditional guarantee: the analytic bound `R <= C_ran + beta + J <= D` is computed in advance, every assumption behind it is audited in every run, and neither misses nor bound violations exceed the platform floor (zero when the floor is zero). It keeps more AI throughput than a static reservation with the same guarantee. | Bound check; assumption audit; soak of 1.2 M slots; throughput vs static reservation |

Claims A and B are empirical hypotheses about this machine. The design requires reporting them as
PASS / FAIL / INCONCLUSIVE; the write-up must follow the result (section 6.3).

What "strong guarantee" can and cannot mean here: a finite soak can only support a statistical statement
(zero misses in 1.2 M slots excludes a miss rate above 2.5e-6 per slot, i.e. it cannot exclude one miss
every few minutes). The strength of claim C comes from the bound plus the audit of its assumptions, not
from the soak length. The write-up must not say "guaranteed" without "under assumptions A1 to A5", and
must not present the bound as proven: the bound is derived, its inputs are measured.

### 1.4 Non-goals

- Not a real L1. The slot pipeline is synthetic and has the *shape* of PUSCH processing only.
- Not a reproduction of any cited system.
- No cross-process *scheduling*. There is no MPS on the target machine, so the scheduler and the AI tenant
  live in one process with two streams, which is the closest available analogue of MPS-style sharing
  (one context, concurrent kernels). The default no-MPS behaviour, driver time-slicing between two
  processes, is *observed* in one reproduction condition (`naive_xproc`) and not scheduled.
- No claim about datacenter GPUs. All results are for one laptop GPU under WSL2.

---

## 2. Target machine and what it implies

| Item | Value *(meas.)* | Design consequence |
|---|---|---|
| GPU | RTX 3050 Ti Laptop, Ampere, 20 SMs, 4 GiB, ~2.6 GiB free | Budget: ~0.4 GiB per CUDA context plus a 1.5 GiB allocator cap, enforced |
| OS | Windows + WSL2, Ubuntu 22.04 | GPU scheduling is WDDM-managed; the platform floor must be measured |
| CPU | i9-12900HK, 20 threads | One core spins as dispatcher |
| Software | PyTorch 2.4.1 (CUDA 12.1 runtime), Python 3.12, driver CUDA 13.2 | Green contexts only through the driver API (ctypes) |
| Tiny-kernel launch | 19 us | A slot of ~40 kernels launched eagerly costs ~0.8 ms of CPU. **CUDA graphs are mandatory for the RAN slot.** |
| matmul 2048 fp32 | 5.12 ms (3.4 TFLOP/s) | One such kernel spans 10 slot periods and 3.4 deadlines: the natural "long AI kernel" |
| matmul 2048 fp16 | 1.54 ms | Not used |
| FFT 64 x 4096 c64 | 33.8 us | OFDM demodulation stage fits easily |
| Device copy | 165 GB/s | Roughly 6 to 12 us per MB copied (it is not recorded whether the figure counts bytes copied or read-plus-write traffic; calibration settles it) |
| Stream priorities | 4 levels, 0 (lowest) to -3 (highest) | RAN stream at -3, AI stream at 0 (see below) |
| MIG / MPS | Not available | Out of scope |
| WDDM memory | Dedicated VRAM can silently spill into shared system memory | Over-allocation shows up as a slowdown, not an out-of-memory error; hence the hard cap and the start-up check |

Facts about PyTorch 2.4.1 that the design relies on (checked in the v2.4.1 source; the probe re-checks
each one empirically):

- `torch.cuda.Stream(priority=p)` takes a stream from a per-priority pool (up to 4 priority levels,
  32 streams per pool), created with `cudaStreamCreateWithPriority` and the **non-blocking** flag. Both
  streams of the experiment are pool streams obtained this way, also when both have priority 0. The
  default stream is never used in a timed region, so its legacy synchronisation rules never apply.
- `CUDAGraph.replay()` calls `cudaGraphLaunch(exec, getCurrentCUDAStream())`: a captured graph runs on
  whichever stream is current at replay. The extra `cudaDeviceSynchronize()` in `replay()` is only taken
  for drivers older than 11.4 and does not apply here.
- `torch.cuda.graph(g, stream=...)` synchronises, runs `gc.collect()` and empties the cache on entry.
  That is fine at build time and means captures must never happen inside a timed region.
- cuBLAS workspaces are allocated lazily, from PyTorch's allocator, per (handle, stream) pair. Every
  tenant is therefore warmed up **on the stream it will run on** before timing starts.
- `torch.cuda.Event` creates its CUDA event lazily at the first `record`. All events are recorded once at
  build time.

Not verifiable from source: whether the driver applies a stream's priority to the kernels of a graph
launched on it. CUDA documents stream priority as a hint for pending work. The `prio` mode therefore
tests "stream priorities as PyTorch exposes them, applied to a graph launch", and the write-up says so.

Timing parameters used throughout:

```
T = 500 us     slot period
D = 1500 us    relative deadline, measured from the nominal release time
D' = T         "tight" deadline, evaluated from the same logs
```

The synthetic slot runs for about 150 us, a tenth of the deadline, whereas a loaded real L1 uses most of
its 1.5 ms and overlaps consecutive slots. A slack ratio of 10 makes misses harder to provoke and the
bound easier to meet than in reality. Two measures keep this honest: (i) every result is also evaluated,
at no extra run time, at the implicit deadline `D' = T = 500 us` (the "tight-deadline" column), and
(ii) the slack ratio is listed as a limitation.

---

## 3. Workload models

All tensors live on the GPU. Nothing in a timed region allocates, synchronises, or copies to the host.

### 3.1 Synthetic RAN slot (`ran.py`) — CORE

A fixed pipeline with the shape of single-user PUSCH reception. All shapes are static and there is no
data-dependent control flow, so the whole slot is one CUDA graph.

Default preset `M` (target p50 alone ~150 us, acceptance band 100 to 300 us):

| # | Stage | Operation | Shapes (preset M) | Kernels *(est.)* | Time *(est.)* |
|---|---|---|---|---|---|
| 1 | OFDM demod | `torch.fft.fft` over last dim, then slice active subcarriers | `[4 ant, 14 sym, 4096]` c64 -> `[4, 14, 3276]` | 2 | 35 us |
| 2 | Channel estimation | LS: multiply 2 DMRS symbols by conjugate pilots; smoothing: complex matmul with a fixed interpolation matrix per PRB group | LS `[4, 2, 3276]`; smoothing `[8, 273, 12] @ [12, 12]` | 4 | 15 us |
| 3 | MMSE-like equalisation | Matched filter and closed-form per-subcarrier scaling, written with broadcasting and `sum` over the antenna dimension (no `torch.linalg`) | `[4, 12, 3276]` -> `[12, 3276]` | 6 | 25 us |
| 4 | Soft demapping | Max-log LLRs for 16-QAM using elementwise ops | -> `[12 * 3276 * 4]` = 157 k LLRs | 5 | 15 us |
| 5 | LDPC-like decoding | `n_iter` iterations of normalised min-sum on a fixed random regular (3,6) Tanner graph: `index_select`, `abs`, `amin`, second minimum by masking, sign product, `index_add_` | `n_bits = 65 536`, 196 608 edges, `n_iter = 3` | 10 per iteration | 60 to 90 us |

Details:

- Inputs are random complex baseband samples generated once. The output is not checked for communication
  correctness (there is no real codeword). A checksum of the output LLR tensor is compared between the eager
  and the captured-graph execution once, at build time, to prove that the graph does the same work.
- Operations to avoid because they synchronise or are not capturable: `torch.linalg.*`, `topk`, `nonzero`,
  boolean-mask indexing, `.item()`, anything that changes shape.
- `torch.fft` needs a warm cuFFT plan cache. Run the eager slot 5 times before capture.
- Capture: `g = torch.cuda.CUDAGraph(); with torch.cuda.graph(g): slot_fn()` (default capture stream).
  Replay: `torch.cuda.set_stream(s_ran); e_start.record(s_ran); g.replay(); e_end.record(s_ran);
  s_ran.query()`. The dispatcher switches streams with `torch.cuda.set_stream` instead of paying for a
  context manager on every launch.
- The kernel counts in the table are optimistic. Complex arithmetic and broadcasting in PyTorch often
  expand to more kernels than the formula suggests; 60 to 80 kernels and 200 to 300 us for preset `M`
  would not be surprising. The presets below exist to absorb this.
- `build_ran(preset)` returns a `RanSlot` with `.graphs[level]` (level 0 = heavy, 1 = light),
  `.n_kernels`, `.checksum`.
- **Calibration knob.** Presets `S`, `M`, `L` scale `n_bits` (32 768 / 65 536 / 131 072) and `n_iter`
  (2 / 3 / 4). Two smaller presets cut the *kernel count*, which is what sets the slot time on the
  target machine (see the note below): `XS` is preset `S` with one decoder iteration; `XXS` is the
  front end only (stages 1 to 3: no demapper, no decoder; its light level is stages 1 to 2).
  `slotguard calibrate` measures the presets alone, smallest first, and stops at the first one that
  does not qualify. Two different things are asked of a preset and they are kept apart. The
  **guarantee conditions** are what the bound needs: `(1 + rho) * C_1 <= T` (A4 with the margin) and
  `(1 + rho) * (C_1 + J_1) <= D`, and no dropped slot. The **typical-load rule** is what AI
  throughput needs, and it is a statement about the typical slot, not the worst one:
  `p50(R) <= preset_load * T` (`calib.preset_load`, default 0.5: half of a typical period stays
  free). A preset *qualifies* if it passes both; the largest qualifying preset is selected. If none
  passes the load rule, the smallest preset that meets the guarantee conditions is selected and the
  output says that little time is left for AI work (the bound is unaffected; the feasibility line
  gives the numbers). Only if no preset meets the guarantee conditions is the timing relaxed, first
  to `T = 1 ms`, `D = 3 ms` (the 15 kHz numerology; same ratios), then as a last resort to
  `T = 2 ms`, `D = 6 ms`, and every output says so. (A longer period is a weak remedy for platform
  disturbances: one that arrives at a rate per second hits a larger fraction of longer slots.) The
  selected preset and the measured numbers are stored in `calib.json`. Probe P7 applies the same
  rule to short blocks and prints the predicted choice. Until the second laptop run the rule was
  `C_1 + J_1 <= preset_load * T` with `C_1` a maximum; see the note at the end of section 4.6.
- **First measurement on the target laptop (preset `M`).** GPU span 573 us p50, not 150 us: the slot
  issues several times more kernels than the table estimates, and under WSL2 a kernel inside a CUDA
  graph costs several microseconds whatever its size. With `T = 500 us` that is a utilisation above 1:
  the RAN alone fell behind by about 70 us per slot, reached the backlog cap after about a dozen slots
  and missed 99.7 % of its deadlines. Presets `XS` and `XXS` and the per-preset and per-stage spans
  printed by probe P3 are the response.
- **Fallback.** If a stage cannot be captured (verified per stage by `slotguard probe`), the stage is
  replaced by an equal-cost matmul stage and the substitution is recorded in `meta.json`. If graph capture
  does not work at all, the project stops: eager launch at 19 us per kernel cannot meet a 0.5 ms period.
- **Variable load.** `ran.pattern` is a string over `{U, D}` repeated cyclically, default `"U"` (every
  slot heavy; used for claims A and B and for the primary claim-C runs). In `"DDDDU"` the `D` slots use
  the light graph (stages 1 to 3 only). It is used in experiment E6. The scheduler learns the pattern
  only through what it observes (the slot finished early), never through a lookahead, and `C_hat` is
  always the heavy-slot bound.

### 3.2 AI tenants (`tenants.py`) — CORE

Common interface:

```python
class Tenant(Protocol):
    name: str
    rungs: list[int]                      # ladder, ascending; meaning is tenant-specific
    def work_units(self, rung: int) -> float   # e.g. flops, samples, bytes
    def launch(self, rung: int) -> None        # asynchronous, on the current stream, returns at once
    def verify(self) -> dict                   # outside timed regions: proof that real work was done
```

`launch` must issue a bounded, known number of CUDA API calls (ideally one) and never synchronise. Slice
views used by `launch` are created once at build time, so a launch does no Python-side tensor construction.

| Tenant | Chunk = | Ladder | Long ("unchunked") size | Purpose |
|---|---|---|---|---|
| `matmul` | `torch.mm(A[i:i+r], B, out=C[i:i+r])`, `A, B` are 2048 x 2048 fp32, `i` advances cyclically | `r` in {16, 32, 64, 128, 256, 512, 1024, 2048}; duration ~ `5.12 ms * r / 2048` *(est.; small `r` is less efficient and floors near the launch cost)*, so roughly 40 us to 5.1 ms | `r = 2048` (5.1 ms) | Canonical long compute kernel; one launch per chunk; chunked result equals the full product (tested) |
| `mlp` | One full SGD step captured as a CUDA graph, one graph per batch size | batch in {64, 256, 1024, 4096} | batch 4096 (~3 ms *(est.)*) | A real training loop, and the "step that cannot be split further" case: its per-step floor shows the limit of chunking at the framework level |
| `memcpy` | `dst[:n].copy_(src[:n])` on a 256 MB buffer pair | `n` in {2, 8, 32, 128, 256} MB; 6 to 12 us per MB *(est.)* | 256 MB (1.5 to 3 ms) | Memory-bandwidth aggressor: stresses the channel that priorities and SM partitioning do not isolate. Every rung is far larger than the 2 MB L2 |

`mlp` details:

- Model: three bias-free linear layers `256 -> 512 -> 512 -> 16` with ReLU, ~0.4 M parameters, held as
  plain tensors with `requires_grad=True`. Small on purpose: the per-step fixed cost is dominated by the
  number of kernels (~25 *(est.)*), not by memory traffic.
- Data: a fixed synthetic regression set of 65 536 samples on the GPU, targets produced by a frozen random
  teacher. The batch is selected *inside the graph* with `data.index_select(0, idx)` followed by
  `idx.add_(b).remainder_(N)` (one `idx` tensor per graph), so one replay is one launch and no RNG is
  captured.
- The captured step is: forward, MSE loss, `loss.backward()`, then under `no_grad` `p.add_(p.grad,
  alpha=-lr)` and `p.grad = None` for each parameter. No `torch.optim` object: a hand-written SGD update
  removes optimiser state from the capture. Follow the whole-network capture recipe in the PyTorch
  CUDA-graphs notes: 3 eager warm-up steps on a side stream before each capture, one private memory pool
  per graph (the default), parameters shared and updated in place.
- After all graphs are built, each is replayed once and the loss is checked to be finite, which guards
  against one capture invalidating another.
- `verify()` reads the loss before and after the run (outside timed regions) and asserts it decreased.
- Expected floor: a training step has a minimum duration set by its kernel count, independent of batch size
  (~75 to 150 us *(est.)*). This floor is an expected finding, and is the reason `beta > 0` matters.

**Fault-injection wrapper** (CORE in the simulator, OPTIONAL on the GPU). `Slowed(tenant, from_chunk)`
wraps a tenant and, from a given chunk on, launches rung `c + 1` when asked for rung `c` (roughly doubling
the duration) while reporting rung `c`. About 15 lines. The simulator has the equivalent as a service-time
factor.

Memory budget: CUDA context and library handles ~0.4 GiB (not counted by PyTorch's allocator), RAN
< 100 MB, `matmul` 50 MB, `mlp` < 200 MB including all graph pools, `memcpy` 0.5 GiB. Only one tenant is
instantiated per session. `torch.cuda.set_per_process_memory_fraction` caps PyTorch's allocator at
1.5 GiB (it does not cover the context or cuFFT plans), and the run aborts at start if
`torch.cuda.mem_get_info()` reports less than 2.2 GiB free. Peak `torch.cuda.max_memory_reserved()` is
logged per block.

---

## 4. Timing methodology on WSL

### 4.1 Process setup

- Single process, single dispatcher thread (the main thread). No Python threads touch CUDA. This avoids
  GIL hand-off delays (default switch interval 5 ms, ten slot periods).
- `os.sched_setaffinity(0, {core})`, `torch.set_num_threads(1)`, `gc.disable()` and `gc.freeze()` during
  timed regions. Try `os.sched_setscheduler(SCHED_FIFO)` and continue silently if not permitted; record
  which was obtained. Under WSL2 the affinity pins a *virtual* CPU; the hypervisor may still place it on an
  efficiency core or preempt it, which is exactly what stall flagging (section 4.4) is for.
- All logs are preallocated NumPy arrays. No allocation, no printing, no file I/O in a timed region.

### 4.2 Clocks and timestamps

- **CPU clock:** `time.perf_counter_ns()` (monotonic, integer ns). Wrapped by `clock.py` so tests can
  inject a virtual clock.
- **Pacing:** absolute release times `r_k = t0 + k*T`, with `t0 = now + 5 ms`. The dispatcher spins; it
  never sleeps. No drift accumulates because releases are computed from `t0`, not from the previous release.
- **GPU timestamps:** a pair of `torch.cuda.Event(enable_timing=True)` per slot, recorded on the RAN stream
  immediately before and after the graph replay. `gpu_span = e_start.elapsed_time(e_end)`.
  Events come from a ring of 64 pre-created, pre-recorded pairs. `elapsed_time` is called once, when
  completion is detected. AI chunks get one end event each from a second ring.
- **Completion detection:** the dispatcher polls `e_end.query()` (non-blocking) every loop iteration and
  timestamps the first `True` with the CPU clock (`t_done_detect`). It also logs a lower bound
  `t_done_lo`: the loop-top time of the last poll that found the slot (as head of the RAN queue) not
  done, or its own `t_submit_done` if it was never polled not done, and never below the lower bound of
  the previous slot. The true completion lies in `(t_done_lo, t_done_detect]`.
- **Start detection:** while the head slot's start has not been seen, the dispatcher also polls
  `e_start.query()` (one more backend call per iteration, only until it is seen) and timestamps the
  first `True` (`t_start_seen`). Together this costs one extra clock read per slot, not per iteration.
- **Clock state:** `clockstate.py` reads the SM clock, the P-state, power and temperature through the
  Windows-side `nvidia-smi.exe` before and after every calibration and experiment block (with the GPU
  idle; stored in `calib.json` output and in the block metadata). Probe P10 also samples it *during* a
  block with a separate, count-bounded sampler process that avoids the dispatcher's CPU. Reading only:
  nothing in this project changes a clock or a power limit.
- **Flush:** on WDDM drivers, launches may be batched until the next query or synchronisation call, and the
  documented way to force submission is a stream query. Every launch is therefore followed immediately by
  `stream.query()` on the stream it was issued to. Whether batching happens at all under WSL2 is unknown;
  the probe measures launch-to-start latency with and without the query and the result is recorded.

### 4.3 Definitions

For slot `k`:

| Symbol | Definition | Source |
|---|---|---|
| `r_k` | nominal release time `t0 + k*T` | computed |
| `J_k` (jitter) | `t_submit_done - r_k`: time until the launch call for slot `k` has returned (includes the CPU cost of the graph launch) | CPU clock |
| `X_k` (execution span) | `t_done_detect - t_submit_done`: includes any blocking or contention, and any time queued behind slot `k-1` on the RAN stream | CPU clock |
| `S_k` (service time) | `t_done_detect - max(t_submit_done, t_done_detect of slot k-1)`: `X_k` without the time queued behind the previous slot. Equal to `X_k` when the slot is launched onto an empty RAN stream. This is the quantity A1 bounds | CPU clock |
| `R_k` (response time) | `t_done_detect - r_k = J_k + X_k` | CPU clock, **primary metric** |
| `G_k` | GPU-side span between the start and end events | CUDA events, cross-check |
| `a_k` (launch-to-start) | `t_start_seen - t_submit_done`: the time from the return of the launch call until the host sees that the GPU has reached the slot | CPU clock |
| `e_k` (host execution) | `t_done_detect - t_start_seen`: execution as the host sees it; `e_k - G_k` is the host-side part (polling delay, event overhead) | CPU clock |
| `u_k` (detection uncertainty) | `t_done_detect - t_done_lo`: how late the completion can have been seen | CPU clock |
| miss | `R_k > D`, or the slot was dropped (backlog cap), or it was unfinished at the end of the block | derived |

Properties to state in the write-up:

- `R_k` is **conservative**: completion is detected at most one loop iteration late, never early. The loop
  iteration time is logged as a histogram, and `u_k` bounds the over-estimate per slot.
- **Split of `X_k`.** For a slot launched onto an empty RAN stream whose start was seen,
  `X_k = a_k + e_k`, and `e_k - G_k` is small when detection is prompt. This separates the three
  explanations of a long service time: `G_k` grows (with the period, say) while `e_k - G_k` stays
  small: the GPU itself runs the slot slower (clock or power state); `G_k` stays put while `e_k - G_k`
  or `u_k` is large: a measurement artefact on the host side; `a_k` grows: the GPU is slower to start
  work (wake-up latency). `calibrate` prints the split for every preset (GPU span p10 / p50 and its
  p50 in the first and last second, launch-to-start, host execution minus GPU span, detection
  uncertainty); `summary.csv` carries `g_p50`, `g_first`, `g_last` and `det_unc_p99` per block.
- `G_k` excludes the launch latency and any time the start event waited behind a previous slot on the RAN
  stream, so `G_k <= X_k` is expected. It does *not* exclude waiting behind AI work on the other stream.
  `X_k - G_k` is therefore a validity check of the CPU-side measurement only for slots launched onto an
  empty RAN stream, and it is evaluated on the RAN-alone blocks only. `X_k - G_k` is the platform's
  launch-to-start latency. On the target machine it is not a constant: p50 about 40 to 70 us, p99
  about 170 to 200 us, and probe P5 sees the same tail on the GPU side (start event p99 173 us after
  the launch call returned), so it is a real delay of the slot and not an artefact of CPU-side
  polling. Both its level and its spread are part of every measured `S_k`, hence inside the quantile
  `C_1` and inside `C_hat`; they are reported and not judged. What invalidates a session is a latency
  that is not *stationary*: a drift of its p50 or of its p99 between the `alone` blocks by more than
  `analysis.xg_spread_us` (default 50 us, the size of the margin `rho * C_1` for `C_1` = 200 us),
  because calibration would then not describe the blocks it is applied to. (Before the second laptop
  run the within-block spread was judged as well; with the measured tail that rule would have
  declared every session INCONCLUSIVE for a property that the bound already contains.)
- A slot with a long `G_k` and no CPU stall is a *GPU-side* disturbance (platform scheduler, clock change).
  It is not flagged and not excused: it is a genuine sample and part of the platform floor.
- **Backlog:** if slot `k-1` is still running at `r_k`, slot `k` is still launched (it queues on the RAN
  stream). At most 8 slots may be outstanding. Beyond that, slots are *dropped* and counted as misses.
  This models the fact that a real RAN does not recover from a deep backlog.
- **Censoring.** Dropped and unfinished slots have no response time. For percentiles they are treated as
  `+inf` (so a percentile can be reported as "> D, censored"); they are never silently left out.
- **Episodes.** Misses are strongly clustered (one long kernel or one stall produces a run of late and
  dropped slots), so slots are not independent trials. An *episode* is a maximal run of flagged slots
  (misses, or bound violations) in which consecutive ones are fewer than 16 slots apart. Rates are
  reported per slot because that is what a RAN experiences; statistical *comparisons* use episode counts
  (section 6.3).

### 4.4 Stall flagging

A slot or a chunk (AI or keep-alive filler) carries the stall flag (`s_cpu_stall`, `c_stall`) if the
host did not observe it for more than `stall_us` (default 100 us) at any point up to its completion
timestamp. Two places detect this, with no extra clock read:

- the time between consecutive loop iterations: a gap larger than `stall_us` that is not explained by
  a launch call means the dispatcher thread itself was descheduled (WSL vCPU preemption, host
  activity). Every slot outstanding or released during the gap, and every chunk outstanding, is
  flagged;
- the time between the loop-top timestamp and the completion timestamp of a slot or chunk found done
  in that iteration: more than `stall_us` means the host lost time inside the completion query (vCPU
  descheduled, the driver blocking in the event query) while the slot or chunk had already finished.
  Without this rule such a slot was popped with a late timestamp and, no longer outstanding at the
  next loop top, never flagged: the stalls that outlast the slot, which are the long ones, inflated
  the service tails (detection uncertainty of 1 to 6 ms on the laptop) and could make an unflagged
  deadline miss. The slot or chunk is flagged, and so are the slots still outstanding, the slots not
  yet released whose nominal release is at or before the time the host resumed (one of them may be
  released late in the same iteration), and the chunks outstanding; the stall is counted once.

A long execution on the GPU is polled every microsecond and is never flagged by this.

Flagged slots are **never removed**. Every miss count is reported twice: all slots, and excluding flagged
slots. The pass/fail criteria compare against the RAN-alone floor, which is affected by stalls in the
same way.

### 4.5 Warm-up, run lengths, repetitions

| Unit | Length | Notes |
|---|---|---|
| Warm-up per block | 2 s (4000 slots) | Logged with `warmup = 1`, excluded from all statistics |
| Block | 30 s measured (60 000 slots) | One condition |
| Repetitions | 3 per condition by default (`--reps`), 180 000 slots per condition | An effect must appear in every repetition |
| Order | Conditions randomised within each repetition (seeded) | Decorrelates thermal drift from condition |
| Bracketing | Each repetition starts and ends with an `alone` block | Platform floor measured throughout the session |
| Soak | 10 min (1.2 M slots) each for `alone` and `slotguard` at `beta = 0`, at the end of the session; `--soak-min` changes the length, `--no-soak` skips, `--soak-bmax` adds `beta = beta_max` | Supports the "zero misses over N" statement |
| Between blocks | `torch.cuda.synchronize()`, 2 s idle, read GPU temperature via `nvidia-smi` | Never during a block |
| `demo` | 1 repetition, 10 s blocks, short calibration, no soak, `matmul` only | Section 9; results labelled as not valid for claims |

A session covers **one tenant**: its own calibration, its own bracketing baselines, all modes for that
tenant. This keeps a session at about an hour, limits thermal drift, and means a disturbed session costs
one tenant, not the whole study.

### 4.6 Execution-time bounds (`calibrate.py`) — CORE

All bounds are measurement-based. They are not proven worst cases, and every output says so.

Two things make this harder than "take the maximum". First, a quantity measured in isolation is not the
quantity the scheduler relies on: the dispatcher loop is longer when a policy runs, and a laptop GPU
changes clock and power state with its duty cycle. Hence two stages. Second, on this platform the RAN
running alone will occasionally be hit by a disturbance that has nothing to do with the workload (host
GPU scheduler, compositor, clock change). A bound that must cover such samples becomes larger than the
slot period and admits nothing; a bound that silently ignores them is not honest. Hence an explicit,
pre-declared disturbance rule.

**Disturbance rule.** For a set of unflagged samples `x` (stall-flagged slots and chunks are excluded
and counted: `n_stall_excluded`, `n_chunk_stall_excluded`; launch-call samples are not filtered),
`bound(x)` is the nearest-rank percentile `calib.quantile` of `x` (default 99.9). The samples above
it are *platform disturbances* by declaration; their rate `eps` is stored and is at most
`eps_target = 1 - quantile / 100`. With fewer than `1 / eps_target` samples the percentile is the
maximum. Unfinished slots count as `+inf`, so too many of them make the bound infinite. The quantile
is part of the claim: every statement of the bound carries "except at the disturbance rate", and that
rate is not taken from calibration but measured again in every block of the experiment (below).
`calib.quantile: 100` selects the older rule: the maximum after excluding samples above
`k_out * p99.9` (`k_out: inf` = plain maximum), with `eps_target` = 1e-3.

Why a quantile and not a maximum. (1) A maximum over `n` samples of a heavy-tailed quantity is not a
property of the platform: it grows with `n`, and with the exclusion threshold `k_out * p99.9` it
converges to that threshold. (2) The scheduler at `beta = 0` does not use `C_hat` in any decision
(rules R1, R3 and R4 use `W_hat`, `L_hat` and the release times). `C_hat` only states the bound and
sets `beta_max`. Choosing a quantile therefore does not change what the scheduler does to the RAN; it
changes what is *said* about it, to something that can be checked: "RAN alone, `S_k <= C_hat` for all
but a fraction `eps` of the slots".

The bound is taken on the **service time** `S_k`, not on `X_k` (section 4.3). `X_k` includes the time a
slot waits behind its predecessor, which A1 accounts for separately. The difference matters exactly when
a disturbance is longer than a period: the slots released during it queue up, each of them has a long
`X_k`, the fraction of long samples exceeds any small `eps`, and the percentile itself becomes a
queueing delay.

Stage 1, isolated:

- `C_1 = bound(S_k)` over 100 000 `alone` slots after warm-up. Also store p50, p99, p99.9, p99.99, max,
  `eps_C`, the fraction of slots above `(1 + rho) * C_1`, the number of slots launched behind a running
  one, and the median response `p50(R)` used by the typical-load rule.
- `W_1[c]` for each rung: run the rung alone, back to back at depth 1, measured from just before the
  launch call to completion detection. `W_1[c] = bound(...)`. Also store `L_1[c]`, the bound of the CPU
  time of the launch call, and the median `W p50` (printed next to `W_1`). The run starts with a warm
  prefix of `calib.rung_warm_s` (0.5 s) of chunks that are discarded, with no gap before the measured
  part, and the measured part is `max(n_old, rung_min_s / estimate)` chunks (at most 200 000), where
  `n_old` is the earlier rule (2000 repetitions, fewer for long rungs) and `calib.rung_min_s` is 1 s
  (0.5 s with `--short`). Without this, a short rung was measured in a run of about 50 ms right after
  the RAN-alone stage, on a GPU still at its idle clock, and its bound was the 5th largest of 500
  samples: on the laptop the 16-row rung came out at 896 us, above the 64-row rung (475 us). If a
  smaller rung still has a larger `W_1` than a larger one, calibration prints a note (short chunks are
  dominated by launch latency and clock state). On the simulator both durations are 0 (virtual time
  has no clock state unless the test clock model is on, section 7.2).

Stage 2, in situ ("rehearsal"): one 30 s block with the gated policy at `beta = 0`, provisional bounds
`2 * C_1` and `2 * W_1[c]`, and rung selection `round_robin` over the rungs that fit, so that every rung
that fits is observed in the position it will actually run in. From this block:

- `C_hat = (1 + rho) * max(C_1, bound(S_k in rehearsal))`, default `rho = 0.25`.
- `W_hat[c] = (1 + rho) * max(W_1[c], bound(duration of rung c in rehearsal))`, the duration being
  measured from the decision time; `L_hat[c]` likewise. Rungs too long to fit a gap cannot be rehearsed;
  for them `W_hat[c] = (1 + rho) * W_1[c]`, and they are only ever used with `beta > 0`.
- `J_hat = (1 + rho) * bound(J_k in rehearsal)`. Jitter is taken from the rehearsal, not from
  `alone`, because it must include completion polling for two streams and `policy.decide`.

**Keep-alive (opt-in, `--keepalive` or `platform.keepalive.enabled`).** A laptop GPU lowers its clock
when it is idle for most of the period (section 4.7). The keep-alive is a small filler kernel (an
`n x n` matmul, `n = 512`) that the dispatcher issues **free-running**: whenever no slot and no AI
chunk is outstanding (section 5.3), so that the GPU is never idle between slots. It changes the
experiment: the platform is then "this GPU with a background load that never lets it idle", and
every output says so. Calibration with keep-alive: stage 0 measures the filler like a rung (`W_1`,
`L_1`, `W p50` of the filler, reported); stage 1 runs the RAN alone with the free-running filler, so
`C_1` is measured with the filler running and contains the blocking of a slot by a running filler
(the service time starts at the launch of the slot); the rungs are measured free-running as before;
the rehearsal wraps the gated policy with the same keep-alive. The filler has no admission test, so
its bounds only feed the static reservation's turn test (a filler is not issued if it could still
run when the static chunk is due) and the chunk-log capacity, which is sized by the filler's `W p50`
(back-to-back fillers would overflow a log sized by a duration bound). Stored as `calib.json`
`keepalive`: `mode: "free"`, size, `W_1`, `L_1`, `W p50`, `W_hat = (1 + rho) * max(stage 0, stage
1, rehearsal)` (each `bound(...)`), `L_hat` likewise, fillers per measured slot (`{"enabled":
false}` without keep-alive). A run uses the keep-alive setting of its calibration; a calibration
with `enabled: true` and no `mode: "free"` (the gated filler of an earlier version) is rejected.
Chunk durations carry the stall rule of section 4.4: stall-flagged chunks are excluded from `W_1`,
the rehearsal bounds and the filler samples, and counted.

Why not the gated filler of the previous version (admitted only if `now + W + guard <= r_next`):
its threshold is circular on a GPU whose clock follows the load. On the laptop, the filler bound
measured on the slowed GPU was 1185.5 us (P10) or 807.6 us (calibration), more than the free time
after a slot at `T` = 0.5 and 1 ms, so the filler was never admitted there and the clock stayed
slow; at `T` = 2 ms it was admitted and still left the span at x1.66 (a filler that must finish
before the release leaves the GPU idle too long). The free-running filler restored the span at every
period (GPU span p10 about 155 us against 127 us back to back, launch-to-start 3 to 4 us instead of
36 to 205 us).

Checks at the end of calibration: `C_hat <= T` (assumption A4) and `C_hat + J_hat <= D` (both were
tested on the stage-1 numbers when the preset and the timing were chosen, section 3.1; they can still
fail if the rehearsal is slower than stage 1); disturbance rate `eps_C <= eps_target`. A failed check
makes the session INCONCLUSIVE. The feasibility line of section 5.3 is printed, with the typical free
time per period `T - p50(R)` next to the worst-case gap `T - C_hat - J_hat - guard`: the static
reservation can use only the second, the dynamic rule uses the first.

The exceedance count of each bound **during the experiments** is reported in the summary, for `alone`
blocks as well. In `alone` it is the platform's own rate of violating A1; in the scheduled modes it is
compared with that. Calibration is repeated at the start of every session and stored with the run.

**Note: what the second laptop run showed (RAN alone, preset `XXS`, 4000 slots per block).** Median
response 0.22 ms at `T = 0.5 ms` and 0.32 to 0.34 ms at `T = 1 ms` (the GPU is slower to start work
at the lower duty cycle); zero to two misses per block; but `C_1` under the old rule was 1.3 to 1.6 ms
at `T = 0.5 ms` and 0.5 to 0.55 ms at `T = 1 ms`, so nothing qualified. Two separate causes. First,
a measurement error: `C_1` was taken on `X_k`. A GPU-side disturbance of 1.3 to 1.6 ms is one event,
but at `T = 0.5 ms` the three or four slots released during it queue behind it and each has a long
`X_k`; a couple of such events in 4000 slots put more than 0.1 % of the samples in the tail, the
p99.9 became a queueing delay, and the `k_out * p99.9` threshold then excluded nothing. At
`T = 1 ms` a disturbance rarely spans a release, the p99.9 stayed ordinary, the disturbed slots were
excluded, and `C_1` was the largest ordinary sample below twice the p99.9. That is why the bound was
*larger* at the shorter period. Second, a rule that asked too much: the launch latency has a 1 % tail
of about 130 us, so the ordinary tail of `S_k` is wide, a maximum below `2 * p99.9` sits near that
threshold, and requiring `C_1 + J_1 <= 0.5 * T` of a worst-case figure asked for something the
guarantee does not need. The responses are the service-time definition, the quantile rule, and the
separation of the guarantee conditions from the typical-load rule (section 3.1).

**Note: what the third laptop run showed (preset `XXS`, after the second-run fixes).** Calibration was
infeasible, with a service-time p50 of 0.45 T, 0.47 T and 0.47 T at `T` = 0.5, 1 and 2 ms (GPU span of
the slot back to back: 138 us). A polling artefact would give a fixed phase, not a fixed *busy
fraction*: the dispatcher polls completion on every loop pass (about 1 us), independently of the
policy and of the next release. Probe P7, which runs the same code, already showed that the growth
was in the GPU span `G_k` (140 us at `T` = 0.5 ms, about 216 us at 1 ms) while `X_k - G_k` stayed at
about 47 us. A load-following clock governor produces exactly this. The responses: the split of
`X_k` and the clock-state readout above, probe P10 (one run decides between clock scaling, a
measurement artefact and wake-up latency, and whether the keep-alive restores the span), the
completion poll before every release (section 5.1), and the rung measurement rule above.

### 4.7 Handling WSL / WDDM noise honestly

- The **`alone` blocks are the platform floor**: their miss rate (two-sided 95 % Clopper-Pearson, with
  the caveat that clustering makes the interval optimistic), their miss episodes, and their violations of
  `C_hat + J_hat`. With zero events in `N` slots the one-sided 95 % upper limit is `3 / N` (2.5e-6 for
  the 1.2 M-slot soak); this is the only case in which a per-slot interval is used for a claim.
- A session is INCONCLUSIVE, and no claim is evaluated, if the pooled `alone` miss rate exceeds 1e-3 or
  there is on average more than one miss episode per `alone` block that is not explained by a host
  stall (episodes of misses without the stall flag, the rule C-i uses). (The threshold is on episodes
  because a single host stall of a few milliseconds produces a burst of misses; the rate limit counts
  all misses.)
- The README lists the environment checklist: mains power, performance power profile, NVIDIA power
  management set to "prefer maximum performance", display driven by the integrated GPU, no other GPU
  clients, no browser video.
- `meta.json` records the driver version, WSL kernel, the GPU process list, and GPU temperature before
  and after each block. The process list is taken from the Windows-side `nvidia-smi.exe` (reachable from
  WSL when interop is enabled; the path is configurable and a failure is recorded, not fatal), because
  the Linux-side tool does not see Windows clients of the GPU. This is the only check available for
  assumption A5, and it is weak: on a laptop the desktop compositor may use the same GPU.
- Results from this environment are described as "on a laptop GPU under WSL2", never as general.

---

## 5. Experimental conditions and the scheduler

### 5.1 The dispatcher (shared by all modes) — CORE

One loop serves every mode. Modes differ only in the admission policy and the stream priorities. The
dispatcher talks to a `Backend` (real: PyTorch; test: simulator) and a `Clock`.

```python
class Backend(Protocol):
    def launch_ran(self, level: int) -> Handle     # async; records start/end events; flushes
    def launch_ai(self, rung: int) -> Handle       # async; records end event; flushes
    def done(self, h: Handle) -> bool              # non-blocking
    def started(self, h: Handle) -> bool           # optional: start event complete; RAN handles only
    def gpu_span_us(self, h: Handle) -> float      # valid after done(h); RAN handles only
```

```
dispatch(policy, n_slots):
    t0 <- now() + 5 ms ; k <- 0 ; ran_out <- empty FIFO ; ai_out <- empty FIFO ; last <- now()
    loop:
        now <- clock.now()
        if now - last > stall_ns: flag_stall(last, now)        # slots and chunks (section 4.4)
        last <- now ; late <- 0

        # 1. RAN start and completions (FIFO on one stream: only the head can complete)
        if ran_out:
            if head start not yet seen and backend.started(ran_out.head):
                log_start(ran_out.head, clock.now())
            while ran_out:
                if not backend.done(ran_out.head):
                    nd <- now                                   # completion is later than this
                    break
                t <- clock.now()
                if t - now > stall_ns: flag this slot ; late <- t      # time lost inside the poll
                log_done(ran_out.pop(), t, lower_bound = max(nd, submit_done, previous))
                policy.on_slot_done(...)
            if late: count one stall; flag the slots outstanding, the slots not yet released
                     with r(j) <= late, the chunks outstanding; last <- late

        # 2. RAN release (before any AI work; completions were polled in this same pass)
        if k < n_slots and now >= r(k):
            if |ran_out| >= MAX_BACKLOG:  log_drop(k)
            else:
                h <- backend.launch_ran(level(k))
                log_submit(k, r(k), now, clock.now(), ai_outstanding = not ai_out.empty)
                ran_out.push(h)
            k <- k + 1
            last <- clock.now()
            continue

        # 3. AI completions
        while ai_out and backend.done(ai_out.head):
            t <- clock.now()
            if t - last > stall_ns: flag this chunk ; late <- t
            log_chunk_done(ai_out.pop(), t)
            policy.on_chunk_done(rung, duration, planned_cross)
        if late: as after step 1

        # 4. AI admission
        if |ai_out| < policy.depth:
            t <- clock.now()
            rung <- policy.decide(now = t, r_next = r(k), ran_idle = ran_out.empty, slot = k)
            if rung is not none:
                ai_out.push(backend.launch_ai(rung))
                log_chunk_issue(issue = t, ...)
                last <- clock.now()

        if k >= n_slots and ran_out.empty: break
```

Why completions come first. With the release first (the order before the third laptop run), a
release ended the pass, so after a CPU stall the overdue releases were launched in a burst without a
completion poll in between: the backlog test then saw a stale queue and dropped slots the GPU had
already finished. Also a slot that finished just before a release was timestamped after that
release's launch call (about 45 us late on the laptop) and the next slot counted as launched behind
a running one. Polling first costs the release one `done()` query (about 0.5 us of jitter) when a slot
is outstanding; a slot is dropped only if `MAX_BACKLOG` slots are still outstanding after the poll.

The stall test on a completion costs one integer comparison per completion and no clock read; the
rare path runs only when it fires. With no stall the loop draws exactly the same timestamps as
before (a seeded simulator trace is unchanged). `last` in step 3 is the loop-top time, or the time
the host resumed after a stall that step 1 already counted, so one stall is counted once.

`policy.depth` is 1 for every gated policy and 1 or 2 for free-running ones. The single-outstanding-chunk
property is rule R0 of section 5.3 and is enforced here, by the depth test, not inside the policy. A
chunk's *issue time* is `t`, the clock value passed to `decide`; all chunk durations are measured from it.

Dropped slots. A slot is dropped when `MAX_BACKLOG` (8) slots are outstanding at its release; the
loop leaves normally only with an empty RAN queue, so in a completed block a dropped slot is the only
kind of unfinished slot. `analysis.block_diagnostics` (pure, post hoc, no change to the loop) groups
the drops into episodes and breaks down the oldest outstanding slot at the first drop (release
lateness, launch call, launch-to-start, execution, GPU span, detection uncertainty, stall flag, the
chunks issued around it) with a cause hint (`overload`, `host_stall`, `launch_call_blocked`,
`late_release`, `gpu_exec`, `gpu_wait`, `detected_late`, `unknown`); it also counts chunks issued
while a slot was outstanding, which is 0 by construction under R1. Every block with drops stores it
as `drop_diag`. A launch call is not timed by the stall rule (`last` is reset after it): time lost
in a blocking launch call is release jitter, not a stall, and is named only by the cause hint.

### 5.2 Conditions

| ID | Mode (`mode` in config, CLI and CSV) | AI admission policy | Streams | Sweep | Status |
|---|---|---|---|---|---|
| M0 | `alone` | none | RAN only | | CORE |
| M0b | `ai_alone` | `FreeRun`, depth 2, largest rung; no RAN | AI only | | CORE (throughput reference) |
| M1 | `naive` | `FreeRun`, depth 2, largest rung | both priority 0 | | CORE |
| M1x | `naive_xproc` | the same free-running tenant in a **second process**; the parent runs `alone` | separate contexts, driver time-slicing | | CORE, `matmul` only |
| M2 | `prio` | as M1 | RAN at -3 (highest), AI at 0 (lowest) | | CORE |
| M3 | `chunk` | `FreeRun`, depth 1, fixed rung, not slot-aware | both priority 0 | rung: whole ladder for `matmul`; smallest, middle, largest otherwise | CORE |
| M3p | `chunk_prio` | as M3 | as M2 | rung: smallest, middle, largest | OPTIONAL |
| M3t | `static_tdm` | `Gated` with `static = true` (below) | as M2 | | CORE |
| M4 | `greenctx` | as M1 | RAN and AI streams in separate green contexts | SM split | OPTIONAL |
| M5 | `slotguard` | `Gated` (section 5.3) | as M2 | `beta` in {0, 500, beta_max} us | CORE |
| M5a | `slotguard_auto` | `Gated` with `adapt = true`, tenant wrapped in `Slowed` | as M2 | | OPTIONAL on the GPU |

Two policy classes implement all of this: `FreeRun(rung, depth)` and
`Gated(beta, select, static, adapt)`. In `ai_alone` the dispatcher runs the same loop with RAN launches
disabled. AI throughput is always the work of chunks *completed* inside the measured window; for
`naive_xproc` it comes from the child's JSON line.

Condition identifiers (`cond_id`, used in file names and `summary.csv`): the mode name, then `-r<rung>`
for `chunk`, `-b<beta_us>` for `slotguard`, `-p<pattern>` when the pattern is not `U`, and `-soak` for
soak blocks. Examples: `chunk-r256`, `slotguard-b0`, `slotguard-b0-pDDDDU`, `alone-soak`.

Notes:

- **M3** separates "AI kernels are short" from "AI kernels are issued at the right time". It is not an
  "existing knob": it already requires rewriting the AI workload.
- **M3t is the baseline that matters for the word "dynamic".** It is a classical time-division
  reservation, implemented as the gated policy with three restrictions: at most one chunk per slot, not
  before the fixed offset `r_k + C_hat + J_hat`, and always the same rung (the largest with
  `W_hat <= T - C_hat - J_hat - guard`). It passes the same admission test as M5 at `beta = 0` and
  therefore carries the same guarantee, but it plans for the worst-case slot and never adapts. The
  throughput ratio M5 / M3t is what dynamic admission buys. (A static table that was *given* the
  light/heavy pattern would recover part of the gap under variable load; the dynamic rule needs no such
  knowledge. The README says this.)
- **M1x** reproduces the situation as it is usually met in practice: an unrelated AI process on the same
  GPU, with no MPS. It is the condition most likely to show outright deadline misses on this machine,
  because the two contexts are time-sliced rather than run concurrently. A child process
  (`python -m slotguard.xproc`) builds the `matmul` tenant, prints `READY`, free-runs the largest rung,
  and on SIGTERM prints its chunk count and elapsed time as one JSON line. The parent waits for `READY`,
  runs an ordinary `alone` block, and terminates the child. The second context costs ~0.4 GiB, which the
  start-up memory check accounts for. M1x feeds claim A only: under WSL2 the two processes are scheduled
  by the Windows GPU scheduler, so the numbers describe this platform, and the gated scheduler is not
  evaluated across processes.
- **M4 (OPTIONAL) is expected not to work and is built last, if at all.** Green contexts entered the
  driver API with CUDA 12.4. PyTorch 2.4.1 ships the 12.1 runtime and launches every kernel through it
  in the primary context; handing it a stream created by `cuGreenCtxStreamCreate` via
  `torch.cuda.ExternalStream` is outside what either library documents, and may fail or silently ignore
  the SM partition. There is a second obstacle: the `ctypes` structure layouts (`CUdevResource` and
  friends) must match the installed 13.x driver, and the installed toolkit (11.8) has no header for
  them, so they have to be transcribed by hand from the public 13.x `cuda.h`. `greenctx.py` is therefore
  a *probe* only: it calls `cuDeviceGetDevResource`, `cuDevSmResourceSplitByCount`,
  `cuDevResourceGenerateDesc`, `cuGreenCtxCreate` (with `CU_GREEN_CTX_DEFAULT_STREAM`) and
  `cuGreenCtxStreamCreate` (non-blocking flag), checks every return code, and then runs an
  **effectiveness test**: a compute-bound kernel must slow down by roughly the SM ratio on a 4-SM stream
  versus a 16-SM stream. The M4 condition runs only if creation succeeds *and* the partition is shown to
  be effective; otherwise the README says "green contexts could not be evaluated on this stack" and
  claim B is stated for stream priorities only. No other condition depends on M4.
- Wall time per session with the defaults (3 repetitions, 36 s per block including warm-up and idle):
  `matmul` has 20 blocks per repetition (2 `alone`, `ai_alone`, `naive`, `naive_xproc`, `prio`, 8 `chunk`,
  `static_tdm`, 3 `slotguard`, 2 for E6): 36 min, plus 20 min of soak and 3 min of calibration, about 1 h.
  `mlp` and `memcpy` have 14 blocks per repetition: about 50 min each. All three: under 3 hours, in three
  sessions.

### 5.3 The proposed scheduler — CORE

#### Inputs (from `calib.json`, fixed before the run)

```
T, D            period and deadline
C_hat           RAN slot execution bound (heavy slot, no AI on the GPU), from launch-call return to detection
J_hat           release-jitter bound, measured with the gated policy running
W_hat[c]        duration bound of AI rung c issued into an idle GPU, from decision time to detection
L_hat[c]        CPU time bound of the launch call for rung c
guard           safety margin on the admission test (default 20 us)
g_cpu           CPU guard before a release (default 10 us)
beta            blocking budget, 0 <= beta <= beta_max
beta_max        D - C_hat - J_hat
```

#### Admission rule

```
decide(now, r_next, ran_idle, slot):
    if not ran_idle:                       return none     # (R1) RAN has work outstanding
    if slot < backoff_until:               return none     # (R2) degraded mode (adapt only)
    budget <- (r_next + beta) - now - guard                # (R3) latest allowed AI finish is r_next + beta
    c <- largest rung with W_hat[c] <= budget              # largest-fit: adaptive chunk size
    if c is none:                          return none
    if now + L_hat[c] + g_cpu > r_next:    return none     # (R4) CPU guard: the launch call must return
                                                           #      before the release is due
    return c
```

Stated plainly: (R1) never start AI while a slot is outstanding; (R3) only start a chunk that is predicted
to finish by `r_next + beta`; (R4) never be inside an AI launch call when a release is due; and the
dispatcher holds at most one AI chunk outstanding (R0). For `beta = 0`, R4 is implied by R3 because
`W_hat[c]` includes the launch call; it only matters for `beta > 0`. Because of R0 and R1 together, a
chunk is only ever issued into a GPU that is idle as far as the dispatcher can tell.

What is dynamic about it: the chunk size is chosen at every decision from the time actually available.
It adapts to the phase within the slot, to how early this particular slot finished (which a static
reservation sized for `C_hat` cannot use), and to a lighter slot in a variable-load pattern; several
small chunks can be packed into one gap.

`beta = 0` gives temporal isolation: every chunk is predicted to finish before the next release, so RAN
kernels never share the GPU with AI kernels. That removes head-of-line blocking, SM contention and
memory-bandwidth contention together, without partitioning.

**Overrun accounting.** At decision time the policy knows whether the chunk is *planned to cross* the
release: `planned_cross = (now + W_hat[c] > r_next)`, possible only when `beta > 0`. A chunk that was not
planned to cross has *overrun* if its duration exceeds `W_hat[c]`; that is a violation of A1. A chunk
planned to cross shares the GPU with RAN work and is not judged against `W_hat[c]`; the evidence about
sharing (A3) is taken on the RAN side, as bound violations of the slots it overlapped.

#### Keep-alive filler (opt-in)

The filler of section 4.6 is one more non-preemptive chunk class, issued **free-running** by a wrapper
around the mode's policy: the wrapped policy is asked first; if it issues nothing and no slot is
outstanding (R1), a filler is issued, whatever the time to the next release. A filler is not issued if
it could still run when the wrapped policy plans to issue later in the same period (the static
reservation's fixed offset), so it never takes an AI turn. For `naive`, `prio`, `chunk` and
`ai_alone` the wrapped `FreeRun` always issues, so no filler is ever launched: those modes keep the
GPU busy with their own work. `naive_xproc` is not wrapped (its child process keeps the GPU busy, and
an in-process filler would be a second interference source in the cross-process condition).

Why the bound is unchanged. R0 still holds for the wrapper (depth 1 with a gated policy), so at a
release at most one chunk is outstanding: either an AI chunk, whose blocking is at most `beta` by R3,
or one filler. The service time of a slot starts at its launch, so the blocking of a slot by a
running filler and the contention with it are inside `C_1`, which is measured with the filler
running (section 4.6); a release delayed by a filler launch call is inside `J_1`. Hence
`R_k <= C_hat + beta + J_hat` as before, at every `beta`; an AI chunk waits for at most one running
filler. The simulator test of section 7.5 checks it with `C_hat := C + W_filler` and
`J_hat := J + L_filler`. Fillers carry no admission bound (`c_wcet_us` is empty); they are counted
apart (`n_keepalive`, `n_ka_overrun` in `summary.csv`) and do not enter AI throughput, `n_chunks`,
`n_overrun` or the adaptation of section "Online adaptation".

The wrapper also has a gated setting (R1, R3 at `beta = 0`, R4: the filler is finished before the
next release). It is kept with its tests but no command uses it: on a GPU whose clock follows the load
its admission bound, measured on the slowed GPU, does not fit the period, so the filler is never
admitted and the clock stays slow (section 4.6).

#### Online adaptation (`adapt = true`; code CORE, GPU experiment OPTIONAL)

Adaptation is only ever allowed to make the scheduler *more* conservative than calibration. It is off in
every block used for a claim, so that the bound checked afterwards is the one computed before the run.

```
on_chunk_done(c, dur, planned_cross):
    if not planned_cross and dur > W_hat[c]:  W_hat[c] <- (1 + rho) * dur ; trigger_backoff()
on_slot_done(X, J, R, overlapped_ai):
    if not overlapped_ai and (1 + rho) * X > C_hat:  C_hat <- (1 + rho) * X      # e.g. thermal throttling
    if (1 + rho) * J > J_hat:                         J_hat <- (1 + rho) * J
    beta <- min(beta, D - C_hat - J_hat)                                          # keep the bound valid
    if R > C_hat + beta + J_hat:                      trigger_backoff()
trigger_backoff():
    backoff_len <- min(2 * backoff_len, backoff_max)      # 8 slots initially, 512 max
    backoff_until <- current_slot + backoff_len
    # backoff_len halves after 4096 consecutive clean slots
```

Back-off is graceful degradation: the AI tenant is throttled, the RAN keeps its slot. The `overlapped_ai`
guard matters: a slot that shared the GPU with a chunk must not inflate `C_hat`, or `beta > 0` would
ratchet itself down to zero. Overrun *counting* (without adaptation) is always on.

#### Guarantee and its assumptions

**Assumptions.**

- **A1 (execution bounds).** A RAN slot launched onto a GPU with no AI work on it completes within `C_hat`
  of its launch; if earlier slots are still queued, it completes within `C_hat` of the later of its launch
  and its predecessor's completion. An AI chunk of rung `c` issued into an idle GPU, and not joined by any
  RAN work, completes within `W_hat[c]` of its decision time.
- **A2 (release jitter).** Slot `k` is launched no later than `r_k + J_hat`. This covers everything the
  dispatcher may be doing when a release falls due: one loop iteration, completion polling, a policy
  decision, the RAN launch call itself. An AI launch call is excluded by R4.
- **A3 (sharing is no worse than serial; needed only for `beta > 0`).** Consider the interval from the
  issue of a chunk until the GPU is next completely idle. Define the *serial reference schedule* for that
  interval: the chunk runs alone and ends at `f = issue + W_hat[c]`; then the slots run one at a time in
  release order, slot `i` starting at `max(end of the previous job, r_i + J_hat)` and taking `C_hat`.
  A3 states that on the real GPU every one of those slots completes no later than it does in the serial
  reference schedule. Informally: the GPU may interleave or run the two streams concurrently however it
  likes, as long as it wastes no capacity doing so and does not make the RAN wait for more than the AI work
  that was in front of it.
- **A4 (stability).** `C_hat <= T`. With `C_hat` a quantile, A4 says that slots that are not hit by a
  disturbance cannot build a backlog; it says nothing about a disturbed slot (see "disturbances and the
  deadline" below).
- **A5 (single source of GPU work).** No other process or tenant submits work to the GPU.

A3 is a strong assumption and it is close to what the experiment is trying to find out. It holds for a
non-preemptive FIFO or priority uniprocessor. It can fail on a real GPU when concurrent execution causes
super-additive slowdown (cache and memory-bandwidth contention), which is precisely the case the `memcpy`
tenant is designed to provoke. The `beta > 0` bound is therefore presented as a *hypothesis with a test*,
never as a guarantee of the same standing as the `beta = 0` bound.

**Claim.** Under A1 to A5 and rules R0, R1, R3, R4, every slot satisfies
`R_k <= R_bound = C_hat + beta + J_hat`, and `R_bound <= D` because `beta <= beta_max`.

**Argument.**

1. By R0 and R1 a chunk is issued only into an idle GPU, and by R3 its serial-reference end satisfies
   `f <= r_j + beta - guard`, where `r_j` is the first release after its issue time. If `f <= r_j` the chunk
   has finished before any slot is launched (A1); otherwise it is still on the GPU when slot `j` arrives.
2. Slot `j` is launched by `r_j + J_hat` (A2, R4). Its completion `F_j` satisfies
   `F_j <= max(f, r_j + J_hat) + C_hat`: by A1 if the chunk had finished, by A3 otherwise. Hence
   `R_j <= max(beta - guard, J_hat) + C_hat <= R_bound`.
3. No further chunk is issued until the GPU is idle again (R0: the chunk has completed; R1: no slot is
   outstanding). Until then, each later slot satisfies
   `F_{j+i} <= max(F_{j+i-1}, r_{j+i} + J_hat) + C_hat` (A1 or A3; under A3 this holds even if the RAN
   stream momentarily empties while the chunk is still finishing, because the comparison is with the
   serial reference, in which the chunk went first). Subtracting `r_{j+i} = r_{j+i-1} + T` and using
   A4, `R_{j+i} <= max(R_{j+i-1} - T + C_hat, J_hat + C_hat) <= max(R_{j+i-1}, J_hat + C_hat) <= R_bound`
   by induction. This also covers `beta > T`, where one chunk spans several releases; the number of slots
   outstanding at once is then at most `ceil(beta / T) + 1 <= 4`, below the backlog cap.
4. Once the GPU is idle the argument restarts from step 1.

**Special case `beta = 0`.** Step 1 gives `f <= r_j - guard`: the chunk is finished before the release,
RAN and AI never overlap, A3 is not used, and `R_k <= C_hat + J_hat`. This is the strongest form of the
guarantee and the primary configuration for claim C. Its only platform dependence is that the GPU is
really idle when the completion event says so.

**What the guarantee is, exactly.** The argument is a derivation; its inputs are not proofs. A1 and A2
are measured bounds with a margin and an explicit disturbance rule (section 4.6), and the platform's GPU
scheduler is opaque. So:

- The claim is "an analytic bound, conditional on stated assumptions, each of which is audited in every
  run": A1 by overrun and exceedance counts, A2 by the jitter log, A3 by the bound check at `beta > 0`,
  A4 at calibration, A5 by the Windows-side process list (weakly).
- A1 is known to fail at the platform's disturbance rate, which is measured with the RAN alone. A slot
  hit by a disturbance can exceed the bound under any scheduler, including none. The scheduler's claim is
  that it adds nothing to that floor.
- **Disturbances and the deadline.** The bound and the deadline are different lines. Suppose a
  disturbance takes the GPU away from the RAN for at most `Delta`, at most once per busy period, and A1
  holds otherwise. It then acts like one more blocking term: the slot it hits finishes by
  `r_j + J_hat + beta + Delta + C_hat`, and by A4 the response times of the slots queued behind it do
  not grow (step 3 of the argument, unchanged). So `R_k <= C_hat + J_hat + beta + Delta`, and no
  deadline is missed as long as `Delta <= D - C_hat - J_hat - beta`, the *disturbance margin*. At
  `beta = 0` the margin is exactly that of the RAN running alone: this is the precise sense in which the
  scheduler adds nothing to the floor, for deadlines as well as for the bound. `beta > 0` buys AI
  throughput with disturbance margin, and `beta = beta_max` leaves none. Nothing in this study bounds
  `Delta`; it is observed (the service-time maximum is stored), not assumed.
- A violated assumption is reported as such, separately from a violated deadline. The audit can show
  that an assumption failed; it cannot show that it will always hold.

**Feasibility check (printed at the end of calibration and before every gated block).**
`gap = T - C_hat - J_hat - guard`. If `gap < min_c W_hat[c]`, the static reservation can never admit the
tenant and the dynamic rule at `beta = 0` can only do so when a slot finishes early; the run proceeds
and reports whatever throughput results, including zero.

**Throughput ceiling.** Under any policy that never lets AI overlap RAN, the AI tenant gets at most a
`1 - C_ran/T` share of GPU time (with `C_ran` the median `alone` span). The report shows measured
throughput against this ceiling, so that the cost of the guarantee (ceiling) is separated from the cost
of the implementation (packing loss, launch overhead).

### 5.4 Experiments

| ID | Question | Modes | Feeds claim | Status |
|---|---|---|---|---|
| E0 | Do graph capture, replay on a chosen stream, event polling and pacing work? Do two streams of one context overlap in time? | `probe`, `calibrate` | prerequisite | CORE |
| E1 | Platform floor | `alone`, including the soak | all | CORE |
| E2 | Does co-location break deadlines? | `alone`, `naive`, `naive_xproc` | A | CORE |
| E3 | Does tail latency scale with AI kernel duration? | `chunk` sweep over the ladder | A (attribution) | CORE |
| E4 | Does the existing knob fix it? | `prio` (and `chunk_prio`, `greenctx` if enabled) | B | CORE |
| E5 | Does the proposed scheduler hold the bound, and at what cost? | `slotguard` over `beta`, `static_tdm`, soak at `beta = 0` | C | CORE |
| E6 | Is dynamic admission worth more than a static reservation when RAN load varies? | `static_tdm` and `slotguard` (`beta = 0`) with pattern `DDDDU` | C (dynamic) | CORE |
| E7 | Does online adaptation contain a tenant that breaks its calibrated bound? | simulator test (CORE); on the GPU `slotguard_auto` with `Slowed`, 1 block (OPTIONAL) | C (degradation) | see left |

E7 is a demonstration, not a statistical claim, and its blocks are excluded from every pass/fail
criterion.

---

## 6. Metrics, outputs, pass/fail

### 6.1 Metrics per block

- RAN: number of slots, misses, drops, miss episodes; miss rate with 95 % Clopper-Pearson interval; the
  miss count excluding stall-flagged slots; the miss count at the tight deadline `D' = T`; response time
  p50, p99, p99.9, p99.99, max (censored values shown as such); jitter p99.99 and max; `X - G` p50 and p99
  (`alone` blocks only).
- AI: work units per second; normalised throughput (divided by the tenant's `ai_alone` value); ratio to
  the ceiling `1 - C_ran/T`; chunks issued; rung histogram; overrun count.
- Bound (`alone`, `static_tdm`, `slotguard`): `R_bound` (for `alone`: `C_hat + J_hat`); violations
  (`R_k > R_bound`, unflagged slots) and their episode count; tightness `max(R_k) / R_bound`; exceedances
  of `C_hat` and of `J_hat`; back-off events.
- Environment: GPU temperature before and after, loop-iteration p50 and p99.9, stall count, peak memory.

### 6.2 Files

```
runs/<run_id>/
  meta.json            config, calibration, capabilities, software versions, git commit, seed, environment
  calib.json
  blocks/<cond_id>_rep<r>.npz      slot arrays and chunk arrays for one block
  summary.csv          one row per block
  claims.json          PASS / FAIL / INCONCLUSIVE per claim, with the numbers used
  plots/*.png
```

Each block file is a NumPy `.npz` with two groups of equal-length arrays (written with
`np.savez_compressed`, no pandas dependency).

Slot arrays (one entry per slot), names prefixed `s_`:

| Array | Type | Meaning |
|---|---|---|
| `s_level` | int8 | RAN load level (0 = heavy, 1 = light) |
| `s_release_ns` | int64 | `r_k - t0` |
| `s_submit_start_ns`, `s_submit_done_ns`, `s_done_ns` | int64 | relative to `t0`; `s_done_ns = -1` if dropped or unfinished |
| `s_gpu_span_us` | float32 | `G_k` |
| `s_ai_out` | int8 | an AI chunk was outstanding when the slot was launched |
| `s_cpu_stall`, `s_dropped`, `s_warmup` | int8 | flags |

`J_k`, `X_k`, `R_k` and the miss flags (at `D` and at `D'`) are derived in `analysis.py` from these.

Chunk arrays (one entry per AI chunk), names prefixed `c_`:

| Array | Type | Meaning |
|---|---|---|
| `c_rung` | int32 | rung value |
| `c_issue_ns`, `c_launch_done_ns`, `c_done_ns` | int64 | relative to `t0` |
| `c_wcet_us` | float32 | `W_hat[c]` (NaN for free-running policies) |
| `c_next_release_ns` | int64 | `r_next` at decision time |
| `c_planned_cross` | int8 | as defined under "Overrun accounting" in section 5.3 |

`summary.csv`: `run_id, cond_id, mode, tenant, rung, beta_us, pattern, rep, soak, n_slots, n_miss,
n_drop, n_episodes, miss_rate, miss_ci_lo, miss_ci_hi, n_miss_nostall, n_miss_tight, resp_p50, resp_p99,
resp_p999, resp_p9999, resp_max, jit_p9999, jit_max, xg_p50, xg_p99, ai_work_per_s, ai_norm,
ai_vs_ceiling, n_chunks, n_overrun, bound_us, n_bound_viol, n_bound_episodes, tightness, n_exceed_c,
n_exceed_j, backoffs, c_hat_us, j_hat_us, temp_start, temp_end, mem_peak_mb, stalls, valid`, then the
later columns of `analysis.SUMMARY_COLUMNS`, ending with four reported-only columns:
`n_miss_tight_nostall` (misses at `D'` not stall-flagged), `n_overrun_cross` (overrunning chunks of
`n_overrun` that ran past the next release), `overrun_excess_max_us` (largest duration above
`W_hat`) and `chunk_p50_us` (median AI chunk duration). C-iii counts `n_overrun` only.

`valid` is 1 if the block ran to completion without an exception, peak memory stayed under the cap and
the tenant's `verify()` passed. A `naive_xproc` block is valid iff its child was alive when it was
stopped and reported at least one completed chunk. The child writes a JSON line with its completed
chunks once a second and a final line, flushed before any synchronize, on SIGTERM / SIGINT or when
its parent has gone; the parent reads lines for up to 20 s, keeps the last one, keeps the child's
stderr and stores how the stop went in `xproc_stop` (`final`, `progress`, `no_report`,
`exited_early`, also on the block line).

`RESULTS.md` (`report.py`, also `slotguard report`): one page per run built only from the run's own
files: setup, interference table (claim A), the `prio` line and the chunk sweep with the largest rung
without a miss at `D` and at `D'` (claim B), one row per `beta` plus `static` and the soak rows with
the computed floor, reserve, ceiling, static-reservation and C-iii audit lines (claim C), scope,
one row per block, and in a seventh section the chunk audit detail (reported only; no claim or check
reads it), computed from the block files by `analysis.chunk_audit` and `analysis.time_profile`: per
rung of every gated condition (`W_hat`, chunk durations, launch call, overruns with their rate and
excess, chunks past the next release, stall-flagged chunks, and the chunks planned to cross a
release that ended after `r_next + beta`, which C-iii does not judge), per 10 s of every soak block
(slots, misses at `D` and `D'`, stall-flagged slots, response and GPU span p50, chunks, overruns,
fillers; chunks issued in the warm-up count in the first bin), and clock and temperature per block.
A failure of that section replaces its body by one `chunk audit detail skipped:` line and leaves
the other six sections unchanged.

Plots (`plots.py`, matplotlib, deadlines `D` and `D'` drawn as reference lines where relevant):

1. `demo.png` (also the README figure): three panels for one tenant. Left: complementary CDF of response
   time, log y-axis, one line per mode (`alone`, `naive`, `naive_xproc`, `prio`, `chunk`, `static_tdm`,
   `slotguard-b0`), with the bound `C_hat + J_hat` marked. Middle: miss rate per mode at `D` and `D'`.
   Right: normalised AI throughput per mode with the ceiling.
2. `timeline.png`: 20-slot Gantt strip of RAN spans and AI chunks, `naive` vs `slotguard`.
3. `hol_slope.png`: p99.9 and max response vs AI chunk duration (`chunk`), with the reference line
   `y = C + x`.
4. `pareto.png`: miss rate (log, with the platform-floor band) vs normalised AI throughput, all modes.
5. `bound.png`: per `beta`, the analytic bound, measured max and p99.99 response, `D`, and normalised AI
   throughput with its ceiling on a second axis; `static_tdm` shown as a marker at `beta = 0`.
6. `tradeoff.png`: normalised AI throughput vs p99.9 response (log) for every chunk rung and every
   `beta` (each with a tick at its bound), single markers for `naive`, `prio`, `naive_xproc`,
   `static_tdm`; `D`, `D'` and the `alone` p99.9 as lines.

### 6.3 Pass/fail criteria

`slotguard analyze` takes one or more run directories (one per tenant session). Criteria that say "for
each tenant" are evaluated over the sessions given; a missing tenant is listed as "not run", never
assumed.

**Preconditions** per session: the platform-floor test of section 4.7; in the `alone` blocks, the drift
between blocks of the p50 and of the p99 of `X - G` both `<= analysis.xg_spread_us` (50 us; the level and
the within-block spread of `X - G` are reported, not judged, section 4.3); disturbance rate
`eps_C <= eps_target`; the calibration checks `C_hat <= T` and `C_hat + J_hat <= D` hold; every
`alone`, `ai_alone`, `static_tdm`, `slotguard` and `slotguard_auto` block is `valid`. Otherwise the
session is INCONCLUSIVE. An invalid baseline block (`naive`, `naive_xproc`, `prio`, `chunk`,
`chunk_prio`) does not void the session: it is excluded from every statistic and listed under
`excluded`.

Let `p0` be the pooled `alone` miss rate of the session (all `alone` blocks and the `alone` soak) and
`e0` its episode count over `n0` slots.

**Statistical comparison with the floor.** Because events cluster, a condition is compared with `alone`
on *episode* counts: given `e1` episodes in `n1` slots against `e0` in `n0`, the one-sided exact test is
the binomial test of `e1` out of `e0 + e1` with success probability `n1 / (n0 + n1)` (the conditional
test for two Poisson rates). "Not above the floor" means `e1 = 0`, or this test gives p > 0.05. "Above
the floor" means the effect appears in every repetition and the test gives p < 0.01.

**Evaluation deadline.** Claims B and C are evaluated at one deadline `D_eval`, fixed by the outcome of
claim A: `D_eval = D` if in-process interference (`naive`) breaks `D`; otherwise `D_eval = D'` if it
breaks `D'`; otherwise there is no in-process miss to fix and B and C are evaluated on bound violations
and response-time inflation only. At `D_eval = D'` only `beta` values with `C_hat + beta + J_hat <= D'`
count for claim C.

**Claim A (interference).**

- A-i: for the `matmul` tenant, miss rate >= max(100 * p0, 1e-2) in every repetition. Evaluated four
  times: `naive` and `naive_xproc`, each at `D` and at `D'`. The same statistic is reported for the other
  tenants (`naive` only).
- A-ii (attribution): in `chunk` for `matmul`, over the rungs that produced no dropped slots (at least 4,
  else "attribution not determinable"), ordinary least squares of p99.9 response on median chunk duration
  has slope >= 0.5 and R^2 >= 0.8.
- PASS if A-i holds for `naive` or `naive_xproc` at `D`. The result line states which: "in-process",
  "cross-process" or both. The in-process attribution is reported as "head-of-line-like" if A-ii holds
  and "contention-dominated" if it does not; the write-up must use the wording that matches.
- If A-i holds only at `D'`, the result is "interference reproduced only at a tight deadline", with the
  numbers, and the README says that sharing did not break a 10x-slack deadline on this machine.
- FAIL if A-i holds nowhere and `naive` was evaluated; the README then says the headline problem was
  not reproduced here. A location (`naive` in-process, `naive_xproc` cross-process) without a valid
  block is "not evaluated" (`not_evaluated`, with the reason), not "does not hold"; with no evaluated
  location the result is INCONCLUSIVE. Claim B without a valid `prio` block is INCONCLUSIVE.

**Claim B (the existing knob is insufficient alone).**

- For `prio` (and for `greenctx` only if its probe showed the partition to be effective) and each
  tenant, compare misses at `D_eval` with the floor.
- The knob is "insufficient" if for at least one tenant its misses are above the floor (as defined
  above) with a miss rate of at least max(10 * p0, 1e-5).
- PASS if the knob is insufficient. If it restores the floor for all tenants, the claim FAILS on this
  machine and the README states it. Claim C is still evaluated: what the gated scheduler adds is then
  the bound and its audit, and the comparison of interest becomes AI throughput at equal miss rate.
- NOT APPLICABLE if claim A passed only cross-process: stream priorities do not act across processes,
  which the README states as a fact about the knob, not as an experimental result.
- The claim is scoped to what was tested: "stream priorities alone were (not) sufficient on this
  machine". MIG, MPS and green contexts are discussed from the literature only. `chunk` (and
  `chunk_prio`) results are reported next to it as the answer to a different question: whether bounding
  kernel duration is enough without slot awareness.

**Claim C (bounded-blocking dynamic scheduler).** Primary configuration: `slotguard` at `beta = 0`, for
each tenant.

- C-i (deadlines): over the 1.2 M-slot soak, misses at `D_eval` among unflagged slots are not above the
  floor (the `alone` soak). If both soaks have zero misses the result is **PASS-clean** and is reported
  with "miss probability per slot below 3/N = 2.5e-6 (one-sided 95 %)" and, in the same sentence, what
  that does not exclude. If the `alone` soak itself has misses and `slotguard` is not above it, the
  result is **PASS-relative** and the README says the platform, not the scheduler, limits the result.
  Every miss is listed individually with its stall flag.
- C-ii (bound): violations of `R_bound` among unflagged slots are not above the floor (violations of
  `C_hat + J_hat` in `alone`), with the same clean / relative distinction. `R_bound` comes from
  `calib.json`, written before the run. Tightness is reported.
- C-iii (assumption audit): chunk overruns at most `eps_target` (1e-3 with the default quantile) of
  chunks; exceedances of `C_hat` (on the service time) and of `J_hat` not above their `alone`
  counterparts. All counts are reported.
- C-iv (dynamic vs static): normalised AI throughput of `slotguard-b0` is higher than that of
  `static_tdm` with non-overlapping ranges over the repetitions, under pattern `U` or under pattern
  `DDDDU`. Both ratios are reported, with the ratio to the ceiling. If it holds under neither, the
  write-up says that dynamic admission bought nothing measurable here. A pattern whose `static_tdm`
  blocks admitted no AI work at all is `degenerate` (no ratio); if every compared pattern is
  degenerate, C-iv is `degenerate`, which counts as held for the PASS of claim C but is not evidence
  for the dynamic rule: the wording says so, and the gap, the smallest `W_hat` and the share
  `max(0, gap) / T` are reported.
- C-v (sanity): the tenant reaches >= 5 % normalised throughput, unless the feasibility check said the
  smallest rung exceeds the gap, in which case the starvation is reported as a finding.
- PASS if C-i to C-iv hold (C-iv `PASS` or `degenerate`) for `matmul`, and C-i to C-iii for every
  other tenant that was run.
- Secondary, reported separately: the same checks for `beta > 0` from the regular blocks (180 000 slots
  per setting; the soak only with `--soak-bmax`). A failure there with a pass at `beta = 0` is an
  informative result about assumption A3, not a failure of the claim.
- A PASS is worded as "no miss and no bound violation beyond the platform floor in N slots, with
  assumptions A1 to A5 audited", never as an unconditional guarantee.

---

## 7. Repository

### 7.1 Layout

```
slotguard/
  README.md
  LICENSE                      MIT
  pyproject.toml               deps: numpy, scipy, matplotlib, pyyaml; extras: [gpu] torch, [dev] pytest, ruff
  configs/default.yaml
  src/slotguard/
    __init__.py
    config.py                  dataclasses, YAML loading, validation                      ~80 lines
    clock.py                   Clock protocol, PerfClock, FakeClock                        ~40
    clockstate.py              GPU clock-state readout and bounded sampler (nvidia-smi)    ~200   (no torch, no numpy)
    policy.py                  FreeRun, Gated (largest / round_robin, static, adapt),      ~250   (no torch import)
                               KeepAlive (opt-in filler wrapper)
    dispatcher.py              event loop, logging arrays, stall detection                 ~220   (no torch import)
    backend_sim.py             simulated GPU with virtual time                             ~110   (no torch import)
    backend_torch.py           streams, priorities, events, flush, handles                 ~140
    ran.py                     synthetic slot pipeline, graph capture, presets, pattern    ~190
    tenants.py                 matmul, mlp, memcpy, Slowed wrapper, keep-alive Filler      ~190
    probe.py                   capability and timing probes P1 to P10                      ~120
    calibrate.py               preset selection, disturbance rule, two-stage bounds        ~150
    experiment.py              condition matrix, block runner, demo, npz/CSV writing       ~210
    analysis.py                statistics, episodes, bound check, claims                   ~220   (no torch import)
    plots.py                   six figures                                                 ~200
    report.py                  RESULTS.md (seven sections) from a run's own files          ~600   (no torch, no matplotlib)
    cli.py                     argparse entry point                                        ~100
    xproc.py                   free-running tenant in a child process (naive_xproc),       ~100
                               progress and final JSON lines
    greenctx.py                OPTIONAL: ctypes probe and effectiveness test (M4)          ~120
  tests/
    test_policy.py  test_dispatcher_sim.py  test_guarantee.py  test_clockstate.py
    test_analysis.py  test_config.py  test_tenants_cpu.py  test_gpu_smoke.py
  docs/DESIGN.md               design document
  .gitignore                   runs/, calib.json, capabilities.json, notes/
  .github/workflows/ci.yml     ruff + pytest -m "not gpu" on CPU-only runners
```

About 1 950 lines without tests for the core. If something has to give during implementation, cut in
this order (each cut removes a result, none breaks the rest): plot 2, the `mlp` tenant, E6, the
`beta = 500` setting.

### 7.2 Simulated backend (for CI and for explaining the result) — CORE

`backend_sim.py` models the GPU as a non-preemptive single server with a virtual clock:

- Each `launch_*` call advances the clock by a configurable CPU cost and enqueues a job with a service time
  drawn from a seeded distribution capped at a configured maximum.
- Queueing discipline: `fifo` (no priority) or `prio` (RAN first among *pending* jobs; a running job is
  never preempted).
- `overlap_penalty` (default 0): a slot launched while an AI chunk is still running has its service time
  multiplied by `1 + overlap_penalty`. Zero satisfies assumption A3 by construction; a positive value
  violates it. This is the simplest model of super-additive contention.
- `slow_factor` and `slow_from`: AI service times are multiplied from a given chunk on (fault injection).
- `started(h)` (the job has started), and a keep-alive filler (`ka_service_us`, issued by
  `launch_ai(n_rungs)`; set from the config when keep-alive is on).
- `dvfs = (window_us, util_target, max_factor)`, off by default, used by tests only: a load-following
  clock model. When a job starts, `u` is the nominal service of the jobs started in the trailing window
  divided by the window, and the job's service is multiplied by `min(max_factor, max(1, util_target /
  u))`. A lone periodic slot of nominal cost `C` at period `T` then takes `util_target * T`, the
  signature of the third laptop run. With `dvfs` off and keep-alive off the simulator draws exactly the
  same values as before.
- `FakeClock.now()` advances by a fixed tick (2 us) per call, so the unmodified dispatcher loop
  terminates. Optional injected stalls. Simulated blocks are short (2 000 slots, about half a million
  loop iterations, a second or two each).
- The simulator can show both that the bound holds when the assumptions hold and that it can break at
  `beta > 0` when A3 does not. A simulated pass says nothing about whether the real GPU satisfies A3.
- `slotguard sim` runs the in-process condition matrix on the simulator in about a minute and produces
  the same files and plots, labelled as simulated.

### 7.3 CLI

```
slotguard probe      [--config C] [--out capabilities.json] [--greenctx]
slotguard calibrate  [--config C] [--tenant T] [--short] [--keepalive] [--out calib.json]
slotguard demo       [--config C] [--keepalive] [--out runs/]  matmul, 10 s blocks, 1 repetition
slotguard run        [--config C] --tenant T [--modes ...] [--reps N] [--no-soak] [--soak-min M]
                     [--soak-bmax] [--calib FILE] [--keepalive] [--out runs/]
slotguard analyze    RUN [RUN ...] [--out DIR]               summary.csv and claims.json per run;
                                                             combined claims.json in DIR if several
slotguard plot       RUN [RUN ...] [--out DIR]               the six figures per run
slotguard report     RUN [RUN ...] [--out FILE]              RESULTS.md (one run: RUN/RESULTS.md;
                                                             several runs need --out, one section each)
slotguard sim        [--config C] [--out runs/]              CPU-only, simulated backend
```

`--debug` (full tracebacks) is accepted before or after the command: `slotguard --debug probe` and
`slotguard probe --debug` are the same.

`--keepalive` turns the opt-in free-running keep-alive filler on (sections 4.6, 5.3): a filler kernel
keeps the GPU busy whenever no slot and no AI chunk is running. A run uses the keep-alive setting of
its calibration: with `--calib FILE` the setting is taken from the file (a file without it means off),
`--keepalive` with a file calibrated without it is an error, and a file calibrated with the gated
filler of an earlier version (`enabled: true` without `mode: "free"`) is rejected (exit 4,
recalibrate). Every run prints `keep-alive: ON (free-running filler)` or `keep-alive: OFF` before its
first block, and with keep-alive every per-block line ends its counts with `fillers=<n>`.

`run` and `demo` calibrate first (stored in the run directory) unless `--calib FILE` is given. `demo`
uses the short calibration. `run` calls `analyze`, `plot` and `report` on its own output at the end
(a failure of a figure or of the report is printed and never fails the run). Exit code of
`analyze` is 0 unless the files are malformed; claim outcomes are data, not errors.

`probe` (module `probe.py`) writes `capabilities.json` and prints one line per check:

| # | Check | Consequence if it fails |
|---|---|---|
| P1 | Environment: versions, device, free memory, both streams are pool streams (not the default stream) | abort |
| P2 | Cost of `perf_counter_ns`, `Event.query`, `Stream.query` (p50, p99.9) | if a loop iteration exceeds ~20 us, relax timing |
| P3 | Each RAN stage captures into a graph and matches the eager checksum; every preset captures; CPU cost of `replay()`; GPU span per preset (heavy / light) and per stage of preset `M` | per stage: substitute; whole slot: stop |
| P4 | Stream placement: an event recorded after a long graph on the same stream completes only after it; an event on the other stream completes at once | stop (priorities and gating would be meaningless) |
| P5 | Launch-to-start latency with and without the `stream.query()` flush, and the part of it that remains after the launch call has returned (only that part is in `X`) | choose and record |
| P6 | Overlap: a 5 ms matmul on the AI stream, then one RAN slot on the RAN stream. Does the slot finish before the matmul, and how much slower than alone? Repeated with priorities -3 / 0 | informational: early evidence for attribution and for claim B |
| P7 | Pacing with the preset rule of `calibrate`: 4000 `alone` slots per preset, smallest first, at `T = 500 us` and, if no preset meets the guarantee conditions, at the relaxed timings; `C_1`, `J_1`, the three conditions, service-time percentiles, slots launched behind a running one, misses, jitter, `X - G`, GPU span p50 in the first and last second, detection uncertainty, stalls; predicted preset and timing. A quick look: the GPU clock state may not have settled (see P10) | WARN: `calibrate` will relax the timing by itself, or the chosen preset leaves little room for AI. FAIL: no preset meets the guarantee conditions at any timing |
| P8 | Windows-side `nvidia-smi.exe` reachable; other GPU clients listed | warn; A5 recorded as unchecked |
| P9 | OPTIONAL (`--greenctx`): green-context creation and effectiveness test | skip M4 |
| P10 | Clock state (about 1 min 30 s). Smallest preset only. Hot reference: GPU span of back-to-back replays, clock sampled. Free-running filler durations (`W p50 / p99.9`, printed in the head line). Then at `T` = 500, 1000, 2000 us, keep-alive off / free (six conditions): 2 s idle, a 1 + 6 s RAN-alone block (all timing numbers) and a 3 s block with the clock sampled (clock numbers, and its own `G` p50 so that a disturbance by the sampler is visible). One row per period and setting (service p50 / p99.9, `G` p10 / p50 / first s / last s, launch-to-start, host execution minus `G`, detection uncertainty, queued, dropped, fillers per slot, clock), then `decision: <word>: <reason>` | FAIL `detection_artefact` (host execution minus `G` above `max(30, 0.2 G)` us or detection uncertainty p99 above 30 us with keep-alive off). WARN when the last-second `G` exceeds 1.25 x the hot reference at some period: `keepalive` (the free-running filler restores `G` p10 to within 1.25 x the hot reference at every period with a slow-down: calibrate and run with `--keepalive`), otherwise `keepalive_ineffective`; `undetermined` if rows are missing. PASS `not_needed`. Recorded as `decisions.keepalive`. The clock sampler does not answer while the filler saturates the GPU; the row then says `clock not readable (0 of N samples; ...)`, and the decision does not need it |

### 7.4 Config format (`configs/default.yaml`)

```yaml
seed: 1
timing:
  period_us: 500
  deadline_us: 1500
  tight_deadline_us: 500
  warmup_s: 2
  block_s: 30
  reps: 3
  soak_min: 10
  max_backlog: 8
  stall_us: 100
  cpu_core: 2
ran:
  preset: auto            # auto | XXS | XS | S | M | L
  pattern: "U"
  priority: -3            # used by prio, static_tdm, slotguard; 0 elsewhere
calib:
  rho: 0.25
  quantile: 99.9          # disturbance rule: bounds are this percentile of the samples (times
                          # 1 + rho); samples above it are platform disturbances, rate reported.
                          # 100 = maximum after the k_out rule
  k_out: 2.0              # only with quantile: 100; .inf = plain maximum
  ran_slots: 100000       # 20000 with --short
  chunk_reps: 2000        # 500 with --short
  rehearsal_s: 30         # 10 with --short
  preset_load: 0.5        # room for AI: prefer the largest preset with p50(R) <= preset_load * T
                          # (the guarantee conditions are (1+rho) C_1 <= T, (1+rho)(C_1+J_1) <= D)
  rung_min_s: 1.0         # each rung is measured for at least this long (0.5 with --short)
  rung_warm_s: 0.5        # free-running chunks discarded before a rung is measured
tenants:
  matmul: {n: 2048, rungs: [16, 32, 64, 128, 256, 512, 1024, 2048]}
  mlp:    {d_in: 256, hidden: 512, d_out: 16, lr: 0.01, rungs: [64, 256, 1024, 4096]}
  memcpy: {buffer_mb: 256, rungs: [2, 8, 32, 128, 256]}
modes:
  naive:          {depth: 2}
  naive_xproc:    {enabled: true, tenants: [matmul]}
  prio:           {depth: 2}
  chunk:          {depth: 1, rungs: {matmul: all, default: [min, mid, max]}}
  static_tdm:     {guard_us: 20}
  slotguard:      {beta_us: [0, 500, max], guard_us: 20, cpu_guard_us: 10}
  chunk_prio:     {enabled: false, depth: 1, rungs: [min, mid, max]}        # OPTIONAL
  slotguard_auto: {enabled: false, backoff_init: 8, backoff_max: 512}       # OPTIONAL (E7)
  greenctx:       {enabled: false, splits: [[4, 16], [8, 12], [12, 8]]}     # OPTIONAL (M4)
experiments:
  variable_load_pattern: "DDDDU"          # E6
analysis:
  episode_gap_slots: 16
  xg_spread_us: 50          # max drift of the p50 and of the p99 of X - G between alone blocks
memory:
  cap_gib: 1.5              # PyTorch allocator only
  min_free_gib: 2.2
platform:
  nvidia_smi_exe: /mnt/c/Windows/System32/nvidia-smi.exe
  keepalive:              # OPT-IN. A filler kernel keeps the GPU busy between slots so that a
    enabled: false        # laptop GPU does not lower its clock. It changes the experiment: the
    size: 512             # platform is then "GPU + filler load". Stated in every output.
    min_interval_us: 0    # minimum time between two filler launches (0 = back to back)
```

The filler is always free-running (issued whenever no slot and no AI chunk is outstanding); there is
no configuration key for the gated variant. `calib.json` records `keepalive.mode: "free"` and the
filler's `w_p50_us`, which sizes the chunk log.

A `beta_us` entry larger than `beta_max` is clamped to it and duplicates are dropped. Validation of the
new keys: `rung_min_s`, `rung_warm_s` and `min_interval_us` non-negative; `keepalive.enabled` a
boolean; `keepalive.size` an int in `[64, 2048]`.

### 7.5 Tests

CPU-only (run in CI, marker `not gpu`; plain seeded random cases, no property-testing dependency):

| Test | What it checks |
|---|---|
| `test_policy.py` | Largest-fit returns the largest rung within budget and none below the smallest; R1, R3, R4 each individually block admission; `planned_cross` and overrun classification; `beta` is clamped to `beta_max`; `static` issues at most one chunk per slot, not before its offset; with `adapt`, bounds only grow, back-off doubles and decays |
| `test_guarantee.py` | 100 seeded random cases (random ladder, `C`, jitter up to `J_hat`, `beta` in range, 200 slots each): the gated policy on the simulator yields `max R <= C_hat + beta + J_hat` and zero misses under `fifo` and `prio` with `overlap_penalty = 0`; and for `beta = 0` also with `overlap_penalty > 0` |
| same file, negative cases | `naive` with a 5 ms chunk produces misses under both disciplines; the gated policy at `beta > 0` with `overlap_penalty > 0` can exceed the bound and the excess is counted as bound violations; with `slow_factor = 2` the overruns are counted, and with `adapt` they trigger back-off and stop; with `beta > T` the outstanding-slot count never exceeds `ceil(beta/T) + 1` |
| same file, static vs dynamic | `static_tdm` also satisfies the bound; under pattern `DDDDU` the dynamic policy's throughput is >= the static one's |
| `test_dispatcher_sim.py` | Release times are exactly `t0 + k*T`; backlog cap drops slots; injected stalls set `cpu_stall`; time lost inside a completion query flags the slot (or chunk) found done, the slots released late because of it and the chunks outstanding, and counts one stall; a loop-top stall flags the outstanding chunk; no flag without a stall; logs have one entry per slot; unfinished slots count as misses; never more than `policy.depth` AI chunks outstanding |
| `test_guarantee.py`, keep-alive | the gated filler keeps the bound; the free-running filler keeps `R <= C_hat + beta + J_hat` with `C_hat := C + W_filler`, `J_hat := J + L_filler` at `beta = 0` and `beta > 0` under both disciplines, and an AI chunk is never outstanding together with a filler |
| `test_analysis.py` | Percentiles (including censored values) and Clopper-Pearson against known values; rule of three; episode grouping on hand-built sequences; the conditional binomial test against hand-checked values; OLS slope on synthetic data; the disturbance rule; `claims.json` logic on hand-built summaries, including INCONCLUSIVE, FAIL, PASS-clean, PASS-relative, "tight deadline only" and "cross-process only" |
| `test_config.py` | Defaults load; invalid values are rejected; `beta_us` clamping |
| `test_tenants_cpu.py` | With `device="cpu"` and eager execution: chunked matmul equals the full product; the MLP step lowers the loss over 200 steps; `work_units` is additive over chunks |

`test_dispatcher_sim.py`, drop diagnostics: with the free-running filler at `T = 2 ms` the RAN
queue never holds more than one slot (two on a cold clock) and no filler is issued while a slot is
outstanding; the cap of 8 is reached only with an injected outage, and the cause hint names it
(`gpu_exec` for one slot with 18 ms of extra GPU time, `host_stall` for a 25 ms host stall,
`launch_call_blocked` for a launch call that blocks for 25 ms, `overload` for a slot slower than the
period); `FreeRun` is detected; empty and degenerate logs do not raise.

GPU (marker `gpu`, run locally): graph checksum equals eager checksum; `alone` 2 s run has p50 in the
acceptance band; each tenant's `verify()` passes after a 2 s `slotguard` block; `probe` completes;
the start event of a slot reads complete no later than its end event and the clock state is
readable (`test_start_event_and_clock_state`); `test_keepalive_free_block_diagnostics[flat|prio]`
runs a RAN-alone block without (A) and with (B) the free-running filler (0.5 s warm-up + 2 s at
`T = 2 ms`) and prints the drop diagnostics of both. It fails only on a logic error (a filler
issued while a slot was outstanding, a launched slot never finished, more than 5 % dropped, no
filler run); dropped slots otherwise end as `xfail` with the summaries. The whole GPU suite takes
about 8 min; `-k "keepalive_free or start_event"` about 1 min.

### 7.6 README outline

1. What this is, in three sentences, and the one-figure result (`demo.png` from a full session).
2. The problem, generically, with citations.
3. The idea: bounded-blocking admission and the bound `R <= C + beta + J`, with assumptions A1 to A5
   stated next to it, and what is dynamic about it (versus a static reservation).
4. Results table from `claims.json`, including any claim that failed and the platform floor.
5. Reproduce: the run plan of section 9 with expected durations.
6. Try it without a GPU: `slotguard sim`.
7. How it is measured: definitions, platform floor, disturbance rule, stall flags.
8. Limitations (section 8 of this document, shortened).
9. Status and what would come next.
10. Hardware and software used. Licence (MIT). How to cite the related work.

### 7.7 Implementation order

1. `clock.py`, `policy.py`, `backend_sim.py`, `dispatcher.py`, `analysis.py`, CPU tests, `slotguard sim`.
   The guarantee is testable here, with no GPU.
2. `backend_torch.py`, `ran.py`, `probe.py`, `calibrate.py`. This is E0 and decides whether the project
   is viable.
3. `tenants.py` (`matmul` only), `xproc.py`, `experiment.py`, `plots.py`, `slotguard demo`. **Stop and
   look at `demo.png`.** If neither `naive` nor `naive_xproc` hurts the RAN at `D` or `D'`, rethink
   before going on.
4. `slotguard run --tenant matmul` end to end, including soak and claims.
5. `mlp`, `memcpy`, their sessions, combined analysis.
6. OPTIONAL, in this order: E7 on the GPU, `chunk_prio`, `--soak-bmax`, `greenctx.py`.

---

## 8. Risks, limitations, next step

### 8.1 Risks to the experiments

| Risk | Likelihood | Mitigation |
|---|---|---|
| CUDA graph capture fails for a stage (cuFFT, `index_add_`) | medium | Per-stage probe; substitute an equal-cost matmul stage; record it |
| Replay does not run on the intended stream | low | Verified in source; probe P4 |
| Stream priority is not applied to graph launches, so `prio` equals `naive` for a trivial reason | unknown | Cannot be distinguished from "priorities are ineffective" from user space; probe P6 gives early evidence; claim B is worded as "priorities as PyTorch exposes them" |
| WSL / WDDM stalls give RAN-alone misses | happened (first session: 12 of 190000 slots missed D with the RAN alone; calibration of the second session: 184 of 100000 slots dropped, worst response 373 ms, so that session did not run) | Platform floor, stall flags, disturbance rule, relative criteria, environment checklist, INCONCLUSIVE outcome |
| Platform disturbances inflate `C_hat` beyond `T`, so nothing is admissible | happened (second laptop run) | Bound on the service time, as a declared quantile with a reported and re-measured exceedance rate; guarantee conditions separated from the typical-load rule; relaxed timings |
| The laptop GPU lowers its clock when idle for most of the period, so the RAN-alone service time grows with the idle fraction | happened (third laptop run: service p50 about 0.45 T at every period; fourth run, P10: GPU span x1.56 / x3.13 / x6.31 of the 127 us back-to-back span at `T` = 0.5 / 1 / 2 ms, with host execution minus GPU span about 0, so not a measurement artefact) | Probe P10 decides it. The gated filler of the third patch did not work: its admission bound, measured on the slowed GPU, did not fit the period (0.00 fillers per slot at `T` <= 1 ms; x1.66 where admitted). The remedy is the opt-in free-running filler, which P10 showed restores the span at every period (G p10 about 155 us); the RAN-alone floor and the calibration are measured with it, and every output states it. Risks of the remedy: the filler adds power and heat (temperature logged per block; stop above 85 C); an AI chunk may wait for at most one running filler; the clock readout does not answer under the filler; the result describes a GPU with a background load, not an idle one |
| `query()` or the Python loop is too slow for 0.5 ms pacing | low | Probe P2 and P7. Fallback: `T = 1 ms`, `D = 3 ms` (same ratios), stated prominently |
| The GPU runs RAN and AI kernels concurrently, so the damage is contention, not head-of-line blocking | medium | Claim A has an attribution test and alternative wording. Gating with `beta = 0` covers both mechanisms |
| In-process co-location does not break a deadline with 10x slack | medium | Cross-process condition `naive_xproc` is core; tight-deadline evaluation from the same logs; `D_eval` rule; decision point after `demo` |
| Stream priorities alone already fix the `matmul` case | medium | Claim B is evaluated per tenant including `memcpy`; a FAIL is reported; claim C then rests on the bound and on throughput |
| Minimum training step exceeds the gap, so `mlp` starves at `beta = 0` | medium | Feasibility check; `beta > 0` settings; reported as a finding |
| Thermal throttling during a session inflates `C_ran` | medium | Sessions of about an hour, randomised order, bracketing baselines, temperature log, exceedance counts |
| Memory over-commit at 4 GiB (silent spill to shared memory under WDDM) | low | 1.5 GiB allocator cap, one tenant per session, start-up check, peak memory logged per block |
| Bounds calibrated in isolation are too small in the real loop | happened (first session: check C-iii failed, 476 of 187165 chunks above W_hat) | Two-stage calibration with an in-situ rehearsal |
| `beta > 0` bound fails because sharing is worse than serial (A3) | medium | Presented as a hypothesis with a test; `beta = 0` is the primary claim |
| Dynamic admission shows no gain over the static reservation | low to medium | Reported as such (C-iv); variable-load pattern E6 is where a gain is expected |
| Green contexts unusable from this stack | high | OPTIONAL, built last, probe with an effectiveness test; claim B is scoped to stream priorities |

### 8.2 Limitations to state in the README

- **Synthetic L1.** Fixed shapes, no real decoding, no data-dependent early termination, one cell, no
  fronthaul. Real slot load varies per slot, which makes `C_ran` harder to bound.
- **Unrealistic slack.** The synthetic slot uses about a tenth of its deadline and never overlaps the next
  slot. A loaded real L1 uses most of its deadline and keeps several slots in flight, which leaves far
  less room for temporal isolation. The tight-deadline column narrows this gap but does not close it.
- **Measured, not proven, bounds.** The guarantee is conditional. A quantile plus a margin is not a
  worst case: by construction a declared fraction of the RAN-alone slots exceeds it, the length of such
  a disturbance is observed but not bounded, and a ten-minute soak cannot exclude rare events.
- **Results are relative to a noisy platform.** Where the RAN alone already misses or exceeds the bound,
  the scheduler can only be shown to add nothing. On this platform the floor itself was not stable:
  12 of 190000 slots missed D with the RAN alone in the first session (worst response 13 ms), and in
  the calibration of the second session the RAN alone dropped 184 of 100000 slots with a worst
  response of 373 ms.
- **Only one existing knob is really tested.** Stream priorities, as PyTorch exposes them. MIG and MPS
  are not available on the machine and green contexts probably cannot be driven from this stack.
- **Cooperative AI tenant in the same process.** The AI workload is written against the chunk interface.
  A real co-tenant is a separate, unmodified process; enforcing bounded chunks there needs either kernel
  rewriting or driver support.
- **Single process as a stand-in for MPS.** The scheduler is never evaluated across processes. Within one
  context, kernels of two streams can run concurrently, so in-process interference is not the same
  phenomenon as the time-slicing between processes that an operator meets without MPS; `naive_xproc`
  only observes the latter.
- **Opaque platform scheduler.** Under WSL2 the GPU is scheduled by the Windows display driver model; a
  datacenter Linux host behaves differently. Stream-priority and time-slicing results do not transfer.
- **Python dispatcher.** Tens of microseconds of launch overhead and loop jitter that a C++ dispatcher on
  an isolated core would not have. This inflates `J` and reduces AI throughput.
- **Throughput cost is structural.** Temporal isolation caps AI at `1 - C_ran/T` of GPU time. Systems that
  share the GPU spatially keep more AI throughput but do not offer a bound of this kind.
- **Non-splittable workloads.** A training step whose minimum duration exceeds `beta_max` is never
  admitted. Bounding it requires splitting it below the framework level.
- **One GPU, one machine, one driver version.**
- **Offline chunk limits did not hold.** In the first session check C-iii failed; the overruns were
  not confined to one disturbance (0.17 % outside the most disturbed 10 s of the soak) and differ by
  rung.
- **One evaluated session.** The registered second session did not run; nothing here is replicated,
  and `beta = 1000 us` was measured for 40 s in total.

### 8.3 Natural next step on a real Aerial / datacenter GPU

1. A platform whose floor is measured first: native Linux, the dispatcher in C++ on an isolated core in
   a real-time scheduling class (`SCHED_FIFO`), fixed GPU clocks, no display on the GPU. Gate before
   any co-location experiment: the RAN alone drops no slot and misses no deadline at the real timing
   over a long run (hours, not minutes).
2. Replace the synthetic slot with a real PUSCH pipeline (cuPHY / pyAerial, or a Sionna-based receiver)
   driven by recorded or simulated traffic, with per-slot load known one slot ahead from the MAC schedule.
3. Move the dispatcher out of the tenant process: a C++ admission service on an isolated core, a shared
   slot clock in shared memory, tenants under MPS that request a time budget before each chunk.
4. Chunk limits that are not a one-off offline measurement: `W_hat` estimated in situ and tracked online
   with a declared coverage, with a bounded fallback (no overlap, or no admission for a number of
   slots) on an overrun or on a detected platform disturbance. The first session shows why: limits
   from a short calibration did not hold over five minutes.
5. Bound AI kernels without hand rewriting: a compiler pass (at the LLVM or PTX level, or in the framework's
   graph compiler) that splits long kernels or inserts yield points so that every kernel has a certified
   maximum duration. This turns `W_hat` from a measurement into a property enforced by construction.
6. Combine temporal and spatial sharing: use `beta = 0` gating for the RAN's critical window and
   pre-created green-context pairs to give AI a partial SM share during the rest, and extend the analysis
   with a measured interference term for memory bandwidth.
7. Replace maximum-plus-margin bounds by a probabilistic WCET (extreme-value analysis) and state the
   guarantee as a bound on miss probability per hour of operation.
8. Multiple AI tenants with priorities and budgets, and a degradation policy that sheds the lowest
   priority tenant first.

### 8.4 Outcome on the laptop

| RAN alone, T = 2000 us, D = 6000 us, keep-alive on | slots measured | missed D or dropped | worst response |
|---|---|---|---|
| first session (4 blocks of 20 s and the 5 min soak) | 190000 | 12 | 13260 us |
| second session (calibration block) | 100000 | 184 (dropped) | 373470 us |

The first session was evaluated: claim A PASS, claim B PASS, claim C FAIL through C-iii. The second,
pre-registered session was not run: the calibration did not accept the registered timing, because
the RAN alone, with no AI work on the GPU, violated the slot timing. In the registered terms, C-iii
was not evaluated in the second session: the chunk-bound assumption failed in the one session in
which it was evaluated (neither "two of two" nor "one of two"), and the second session is evidence
about the platform floor only. Numbers and wording: README "Results"; complete calibration output:
`docs/session_b_calibration.txt`.

---

## 9. Staged run plan on the laptop

Before starting: mains power, performance power profile, NVIDIA "prefer maximum performance", close
browsers and anything else that uses the GPU. Each stage has a stop condition; do not go on past a red
one.

| Stage | Command | Time | What you get | Stop if |
|---|---|---|---|---|
| 0. No GPU | `pytest -m "not gpu"` then `slotguard sim` | 2 min | The bound holding (and breaking under a violated assumption) on the simulator; simulated plots | a test fails |
| 1. Probe | `slotguard probe` | 3 min 30 s | `capabilities.json`; one line per check P1 to P10; the P10 `decision:` line says whether to calibrate and run with `--keepalive` (decision `keepalive`) | P1, P3 (whole slot) or P4 fails, or P7 fails (no preset meets the guarantee conditions at any timing). P7 WARN is not a stop: calibration relaxes the timing by itself |
| 2. Calibrate | `slotguard calibrate --tenant matmul` (`--keepalive` when P10 says `keepalive`) | 3 min | `calib.json`: chosen RAN preset, `C_hat`, `J_hat`, `W_hat` per rung, disturbance rates, the feasibility line | calibration infeasible (no preset meets the guarantee conditions at any timing; the message lists the service-time percentiles), or a failed check (fix the environment, retry) |
| 3. Demo | `slotguard demo` (`--keepalive` when P10 says `keepalive`) | under 10 min | `runs/<id>/plots/demo.png`: response-time CCDF, miss rates and AI throughput for `alone`, `naive`, `naive_xproc`, `prio`, `chunk`, `static_tdm`, `slotguard-b0`, from 10 s blocks | neither `naive` nor `naive_xproc` separates from `alone` in the CCDF: stop and rethink (section 7.7, step 3) |
| 4. First session | `slotguard run --tenant matmul` | about 1 h | All `matmul` conditions, 3 repetitions, both soaks, `claims.json`, all six plots, `RESULTS.md` | session INCONCLUSIVE: fix the environment and repeat |
| 5. Other tenants | `slotguard run --tenant mlp`, `slotguard run --tenant memcpy` | about 50 min each | Per-tenant results | as stage 4 |
| 6. Combine | `slotguard analyze runs/A runs/B runs/C --out runs/combined` then `slotguard plot ...` | 1 min | Combined `claims.json` and the figures for the README | |
| 7. OPTIONAL | `--soak-bmax`, `--soak-min 60`, E7, `chunk_prio`, `probe --greenctx` | as needed | Secondary results | |

The demo figure is designed to be worth looking at whatever the outcome: it shows the platform floor,
how far each sharing mode moves the tail relative to both deadlines, where the analytic bound sits, and
what AI throughput each mode keeps. It comes from 10 s blocks and is labelled "demo, not valid for
claims"; the same figure is regenerated from the full session in stage 4.

---

## Appendix: Implementation notes

Decisions taken while implementing this design, where the text above left a gap or an ambiguity.

- **Rung index versus value.** Policies, backends and the dispatcher work with the rung *index*
  (0 = smallest). Block files, `cond_id`s, the CLI and `summary.csv` use the rung *value*
  (`tenant.rungs[index]`). All dispatcher, policy, clock and backend times are integer nanoseconds;
  configuration and output files use microseconds.
- **Closing `alone` block of a repetition.** Each repetition has two `alone` blocks with the same
  `cond_id`. The opening one is written as `blocks/alone_rep<r>.npz`, the closing one as
  `blocks/alone_rep<r>_end.npz`; both carry `cond_id = "alone"` and a `bracket` field (`start` /
  `end`). Soak blocks use `rep0`.
- **Extra arrays in block files.** Besides the slot and chunk arrays of section 6.2, every block file
  holds `loop_hist` (int64[48], histogram of the loop-iteration time, bucket = `bit_length()` of the
  gap in ns) and `meta_json` (a JSON object with the block's condition, timing, calibrated bounds,
  rung ladder and work units, environment readings, validity and `verify()` result), so that
  `slotguard analyze` can rebuild `summary.csv` from the block files alone. `meta_json` also records
  `n_slots_total` and `warmup_slots`, which define the measured window for AI throughput.
- **Back-off sequence of the online adaptation.** The first back-off lasts `backoff_init` slots (8);
  each further trigger doubles the length up to `backoff_max` (512); the length halves (not below
  `backoff_init`) after 4096 consecutive slots without a trigger. Bounds only grow and `beta` only
  shrinks; the integer growth factor is `1 + rho`.
- **AI admission starts with the first release.** The dispatcher does not admit AI work during the
  start delay before `t0`, so that every chunk time is non-negative relative to `t0` (a negative time
  would collide with the `-1` "unfinished" marker).
- **CLI additions.** `--dry-run` on `probe`, `calibrate`, `demo` and `run` (no CUDA call; prints the
  resolved configuration, the ordered block list with `cond_id`s and the estimated wall time);
  `--out DIR` on `plot`; a global `--debug` (full tracebacks, also `SLOTGUARD_DEBUG=1`); and a hidden
  `--backend {torch,sim,cpu}` on `calibrate`, `demo` and `run`, used by the tests. Exit codes: 0
  success (claim outcomes are data), 2 a blocking check failed, 3 CUDA not available, 4 malformed
  input files or configuration.
- **Three backends.** `SimBackend` (virtual time, CI and `slotguard sim`), `TorchBackend` (CUDA) and
  `EagerCpuBackend`, which runs the real RAN and tenant code synchronously on the CPU so that tests
  can drive `ran -> tenants -> dispatcher -> experiment -> analysis` with real tensors; its timings
  mean nothing.
- **Simulator stand-ins.** The simulator's service times (heavy slot 130 to 160 us, light slot 50
  to 65 us, launch costs 15 to 25 us, AI chunk durations proportional to the rung) and its preset
  scale factors (S 0.7, M 1.0, L 1.6) are stand-ins, not measurements.
- **Second laptop run (sections 3.1, 4.3, 4.6, 5.3, 6.3).** `C_hat` bounds the service time `S_k`
  (`analysis.service_us`), not `X_k`; the dispatcher passes the service time to
  `policy.on_slot_done`. Bounds are a declared quantile (`calib.quantile`, default 99.9) times
  `1 + rho` (`calibrate.bound_of`); `quantile: 100` keeps the `k_out` rule. Preset selection
  separates the guarantee conditions from the typical-load rule (`calibrate.assess`), and the
  timing ladder has a second, last-resort rung (2 ms / 6 ms). `calib.json` gains `quantile`,
  `eps_target`, `eps_c_margin`, `r_p50_us`, `typical_gap_us`, `load_ok` and the check
  `bound_le_deadline`; a failed calibration check makes the session INCONCLUSIVE. The `X - G`
  precondition judges drift between `alone` blocks (p50 and p99), not the spread within a block.
  The chunk-overrun limit of C-iii is `eps_target`. The simulator has an optional disturbance
  (`SimSpec.ran_tail`), off by default.
- **`bound.png`.** The AI-throughput part of the figure is drawn as a second panel below the
  response-time panel, not on a second y-axis.
- **Green contexts.** Mode M4 is not implemented. `greenctx.py` is the probe only (`slotguard probe
  --greenctx`), and setting `modes.greenctx.enabled: true` is rejected at configuration validation.
- **Sustained failure versus the episode test (section 6.3).** A block that misses continuously
  forms a single episode, and one episode against none gives the conditional binomial test no
  power (p = n1 / (n0 + n1)). `compare_floor` therefore also reports a condition as "above the
  floor" when its per-slot event rate is at least max(100 * p0, 1e-2) in every block (the claim A-i
  threshold), whatever the episode count; the field `gross_rate` records when this rule decided.
  The rule can only move a verdict towards "above".
- **Chunk-log capacity.** `duration / max(10 us, min W_hat / 4) + 1024` entries, capped at 48
  million. A quarter (not half) of the smallest duration bound, because a bound is a maximum plus
  a margin and a free-running chunk is typically much shorter; and no `16 * n_slots` term, which
  would overflow under the relaxed 1 ms period. The arrays are lazily committed.
- **SCHED_FIFO.** Requested for timed regions only where it is safe for a busy-spinning thread: on
  kernels older than 6.12 with real-time throttling enabled (`kernel.sched_rt_runtime_us >= 0`) it
  is skipped, because throttling would suspend the dispatcher for 50 ms every second.
  `SLOTGUARD_NO_FIFO=1` disables the request. The class obtained is printed once and recorded.
- **CPU of the `naive_xproc` child.** The first available CPU after `cpu_core` that is not a
  hyper-thread sibling of it (from sysfs), `cpu_core + 1` if the topology is not visible.
- **One stream pair per priority setting per session.** Backends rebuilt for another RAN preset
  reuse the session's streams (each new stream that runs cuBLAS costs a workspace that is never
  freed). The dispatcher leaves the default stream current after every block.
- **Probe P4.** Both streams are warmed (cuBLAS workspace, event creation) before timing, and the
  idle-stream event is timed from its own record; PASS also requires that it completed before the
  busy stream did.
- **Free-memory check.** Memory already reserved by this process's own PyTorch allocator counts as
  free, so a second session in one process is judged like the first.
