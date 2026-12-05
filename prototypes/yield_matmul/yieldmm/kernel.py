"""Persistent, yieldable Triton matmul (stage 1, hand-written).

C = A @ B with A (M, K) and B (K, N), fp16 in, fp32 accumulate, fp16 out.

The kernel is persistent: the grid has one program per SM, and every program
takes output tiles from an atomic tile counter until the work is done or a stop
flag is raised.  Yield levels:

  LEVEL = 0  never poll (the same persistent kernel, for the overhead baseline).
  LEVEL = 1  poll the flag between output tiles.  A grabbed tile is always
             finished, so no state is lost; the yield latency is about one tile.
  LEVEL = 2  additionally poll after every POLL_EVERY k-steps inside the reduction
             loop.  The k-steps between two polls are a plain `for` loop with a
             constant trip count, so Triton still software-pipelines them.  On a
             stop, the partial fp32 accumulator is saved to scratch[pid] together
             with the tile index and the next k-chunk (redo / redo_k); the next
             launch of program pid reloads it and continues.  No work is lost, so
             frequent stops cannot livelock the matmul.

The flag is one int32 read with volatile loads (in device memory by default, raised
by a copy-engine transfer; see runtime.DeviceFlag).  Every poll is reduced across the
program (see _poll) so that all warps take the same branch.
"""
import triton
import triton.language as tl


@triton.jit
def _poll(flag_ptr):
    """Read the stop flag so that the whole program (all warps) sees one value.

    A scalar tl.load is executed by every thread separately; if the host flips the
    flag in between, warps disagree, some leave the loop while others wait at a
    barrier of the next tile, and the kernel faults.  Reducing the per-thread reads
    with tl.max goes through shared memory and a barrier, so the result is uniform.
    """
    f = tl.load(flag_ptr + tl.zeros([256], dtype=tl.int32), volatile=True)
    return tl.max(f, 0)


@triton.jit
def _tile_coords(tile, num_pid_m, num_pid_n, GROUP_M: tl.constexpr):
    width = GROUP_M * num_pid_n
    group_id = tile // width
    first_m = group_id * GROUP_M
    group_size = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (tile % width) % group_size
    pid_n = (tile % width) // group_size
    return pid_m, pid_n


@triton.jit
def _compute_tile(a_ptr, b_ptr, c_ptr, M, N, K,
                  sam, sak, sbk, sbn, scm, scn, flag_ptr,
                  scratch_ptr, redo_ptr, redo_k_ptr, pid,
                  tile, pid_m, pid_n, chunk0, resume_acc,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  CHECK_K: tl.constexpr, POLL_EVERY: tl.constexpr):
    """Compute one tile from k-chunk chunk0; return 1 if stored, 0 if parked."""
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    n_k = tl.cdiv(K, BK)
    zero = pid * 0                       # int32 tensor zero (uniform loop-carried types)
    go = zero + 1
    if CHECK_K:
        s_ptrs = (scratch_ptr + pid * BM * BN
                  + tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :])
        if resume_acc != 0:
            acc = tl.load(s_ptrs)
        else:
            acc = tl.zeros((BM, BN), dtype=tl.float32)
        n_chunks = tl.cdiv(n_k, POLL_EVERY)
        ch = zero + chunk0
        while (ch < n_chunks) & (go != 0):
            k0 = ch * POLL_EVERY
            a_ptrs = a_ptr + rm[:, None] * sam + (k0 * BK + rk)[None, :] * sak
            b_ptrs = b_ptr + (k0 * BK + rk)[:, None] * sbk + rn[None, :] * sbn
            for kk in range(0, POLL_EVERY):
                kmask = ((k0 + kk) * BK + rk) < K
                a = tl.load(a_ptrs, mask=(rm[:, None] < M) & kmask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=kmask[:, None] & (rn[None, :] < N), other=0.0)
                acc = tl.dot(a, b, acc)
                a_ptrs += BK * sak
                b_ptrs += BK * sbk
            ch += 1
            if ch < n_chunks:
                if _poll(flag_ptr) != 0:
                    go = zero
        if go == 0:
            tl.store(s_ptrs, acc)
            tl.store(redo_ptr + pid, tile)
            tl.store(redo_k_ptr + pid, ch)
    else:
        a_ptrs = a_ptr + rm[:, None] * sam + rk[None, :] * sak
        b_ptrs = b_ptr + rk[:, None] * sbk + rn[None, :] * sbn
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for ki in range(0, n_k):
            kmask = (ki * BK + rk) < K
            a = tl.load(a_ptrs, mask=(rm[:, None] < M) & kmask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=kmask[:, None] & (rn[None, :] < N), other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK * sak
            b_ptrs += BK * sbk
    if go != 0:
        c_ptrs = c_ptr + rm[:, None] * scm + rn[None, :] * scn
        tl.store(c_ptrs, acc.to(tl.float16), mask=(rm[:, None] < M) & (rn[None, :] < N))
    return go


@triton.jit
def yield_matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                        sam, sak, sbk, sbn, scm, scn,
                        counter_ptr, redo_ptr, redo_k_ptr, scratch_ptr, flag_ptr, done_ptr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                        GROUP_M: tl.constexpr, LEVEL: tl.constexpr,
                        POLL_EVERY: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    n_tiles = num_pid_m * num_pid_n
    CHECK_K: tl.constexpr = LEVEL >= 2

    stop = pid * 0
    if LEVEL >= 1:
        stop = _poll(flag_ptr)

    # Level 2: first finish the tile this program parked in an earlier launch.
    if LEVEL >= 2:
        redo = tl.load(redo_ptr + pid)
        if (redo >= 0) & (stop == 0):
            pm, pn = _tile_coords(redo, num_pid_m, num_pid_n, GROUP_M)
            ok = _compute_tile(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
                               flag_ptr, scratch_ptr, redo_ptr, redo_k_ptr, pid,
                               redo, pm, pn, tl.load(redo_k_ptr + pid), 1,
                               BM, BN, BK, CHECK_K, POLL_EVERY)
            if ok != 0:
                tl.store(redo_ptr + pid, -1)
                tl.atomic_add(done_ptr, 1)
                stop = _poll(flag_ptr)
            else:
                stop = pid * 0 + 1

    tile = n_tiles
    if stop == 0:
        tile = tl.atomic_add(counter_ptr, 1)
    while tile < n_tiles:
        pm, pn = _tile_coords(tile, num_pid_m, num_pid_n, GROUP_M)
        ok = _compute_tile(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
                           flag_ptr, scratch_ptr, redo_ptr, redo_k_ptr, pid,
                           tile, pm, pn, 0, 0,
                           BM, BN, BK, CHECK_K, POLL_EVERY)
        if ok != 0:
            tl.atomic_add(done_ptr, 1)
            if LEVEL >= 1:
                stop = _poll(flag_ptr)
            if stop == 0:
                tile = tl.atomic_add(counter_ptr, 1)
            else:
                tile = n_tiles
        else:
            tile = n_tiles
