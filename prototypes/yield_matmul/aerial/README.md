# A real 5G uplink slot: NVIDIA cuPHY through pyAerial

`bench/aerial_slot.py` replaces the synthetic slot with the PUSCH receiver of
[NVIDIA Aerial CUDA-Accelerated RAN](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)
(cuPHY, Apache 2.0): channel estimation, equalization, soft demapping, LDPC decoding and
CRC of one 100 MHz uplink slot (273 PRBs, 30 kHz). It runs on the slot stream, in the same
process as the LLM, and every slot's transport block is checked (CRC and bytes).

## Setup (once)

Everything runs inside NVIDIA's Aerial container (CUDA 13), here with Apptainer/Singularity.
`$A` is a directory with ~20 GB free.

1. Image: `singularity pull $A/aerial.sif docker://nvcr.io/nvidia/aerial/aerial-cuda-accelerated-ran:26-2-cubb`
2. Source: `git clone https://github.com/NVIDIA/aerial-cuda-accelerated-ran $A/src`. Without
   git-lfs, check out with `-c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false`
   and fetch the one LFS file the receiver needs,
   `testVectors/cuPhyChEstCoeffs.h5`, from `https://media.githubusercontent.com/media/NVIDIA/aerial-cuda-accelerated-ran/main/testVectors/cuPhyChEstCoeffs.h5`
   (check its sha256 against the LFS pointer).
3. Patch the PUSCH binding: `cd $A/src && patch -p1 < <this dir>/pyaerial_pusch_nogil.patch`.
   `run_pusch_rx` and `setup_pusch_rx`'s cuPHY calls then release the GIL, and
   `resetup_pusch_rx` re-runs setup phases 1 and 2 on the parameters already converted,
   entirely without the GIL. The patch also gives each pipeline a native worker thread:
   `resetup_pusch_rx_async` / `wait_setup` run the setup there (host-timed release), and
   `queue_gated_slot` runs the setup and then launches a gate kernel, the slot and a
   release kernel on the PUSCH stream (`--release gpu`; it links the CUDA driver library
   for `cuLaunchKernel`). `start_gated_series` / `wait_gated_series` go further: each
   pipeline's own thread runs all its slots (k = p, p + P, ...) for a whole run, with no
   per-slot handoff from Python. It waits for its last slot to end (on a blocking-sync
   event, so it sleeps rather than spins), checks that slot's decode (CRC and bytes)
   before the buffers are reused, runs setup, and queues the gate (raised at g0 + kT - L,
   released at g0 + kT), the slot and the release. Python only picks a whole or partial
   stop per slot, through a mode word tagged with the slot index; a choice that lands too
   late is ignored and the slot takes a whole stop. `gated_times` returns each slot's
   native timeline (wake, setup phase 1, phase 2, launch). Without the patch the
   per-slot setup (about 0.3 ms of C++ holding the GIL) stalls the scheduler thread, and
   AI throughput collapses.
4. Build (in the container; `TMPDIR=/tmp` because a batch job's TMPDIR is not mounted there):
   ```
   singularity exec -B $A/src:/opt/nvidia/cuBB $A/aerial.sif bash -c 'export TMPDIR=/tmp; cd /opt/nvidia/cuBB &&
     cmake --preset pyaerial-x86 -DCMAKE_CUDA_ARCHITECTURES=89 &&
     cmake --build --preset pyaerial-x86 --target _pycuphy -j 16 &&
     cp build-pyaerial-x86/pyaerial/_pycuphy*.so pyaerial/src/aerial/pycuphy/'
   ```
   (89 is the L40S; use your GPU's compute capability.)
5. A venv on the container's Python with the container's CuPy and cuda-python, plus torch
   and the prototype's packages (pip's temporary files on a large disk, the wheels are big):
   ```
   singularity exec -B $A:/work $A/aerial.sif bash -c 'export TMPDIR=/work/.piptmp; mkdir -p $TMPDIR;
     python3 -m venv --system-site-packages /work/venv && . /work/venv/bin/activate &&
     pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu132 &&
     pip install safetensors transformers pytest'
   ```
   This is a separate torch (CUDA 13.2, Triton 3.7) from the prototype's own venv; the tests
   and `run_partial_check.py` pass on it too.

## Run

`qsub -P <project> -l gpu_type=L40S -v AERIAL_DIR=$A scripts/partial_coloc_cuphy.qsub --fracs 0.2,0.4 --release gpu`
writes `results/<gpu>-<time>/partial_coloc_llm_cuphy_gpu.json` (GPU-timed release, three
pipelines; `--pipelines` changes the count). Without `--release gpu` the host times each
slot (`partial_coloc_llm_cuphy.json`; add `--cuphy-inline` to run the setup on the
scheduler thread).
