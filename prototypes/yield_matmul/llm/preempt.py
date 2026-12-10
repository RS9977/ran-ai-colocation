"""LLM step 2b: the whole op stream of a prefill pass can be stopped at any moment.

Every unit is one launch:
  long  : a yieldable kernel (projections, attention, LM-head parts); on a stop it saves
          its state and is resumed later
  short : a guarded Triton kernel (llm/guarded.py); on a stop its programs exit, and it
          is run again (it writes out of place)
  torch : the embedding gather, which reads only the token ids and is always complete

Each unit owns its counters, zeroed when it is first issued: (tile counter, tiles done)
for a long op; (programs done, one mark per program) for a short op. They are kept when
the unit is re-issued, so a re-issued unit continues; nothing is ever reset under a
live unit. After a stop the host gathers the done counts of the queued units with one
copy and re-issues, in order, every unit that is not complete. No duration bounds are
needed.
"""
import collections

import torch
import triton

from yieldpass import SharedState
from yieldpass.transform import CTRL_WORDS

from .guarded import (act_kernel, decode_attn_kernel, kv_write_kernel, release_partial_kernel,
                      resnorm_kernel, rope_kernel)
from .qwen import ATT_CFG, LIN_CFG, LIN_CFG_SMALL_M, SMALL_M

SHORT_ROWS = 4


class Unit:
    __slots__ = ("key", "kind", "issue_fn", "launch", "done", "target", "relaunch",
                 "ev_start")

    def __init__(self, key, kind):
        self.key, self.kind = key, kind
        self.launch = self.done = self.target = self.relaunch = self.ev_start = None


class PreemptStream:
    def __init__(self, model, kernels, stream, poll_every=None, lm_head_parts=8):
        self.m, self.k, self.stream, self.poll = model, kernels, stream, poll_every
        dev = torch.device("cuda")
        self.shared = SharedState(dev, stream)
        self.flag = self.shared.flag
        self.parts = lm_head_parts
        self._rope = {}
        self.partial = None                    # (rejoin programs, rejoin stream)
        self._old = self._old_h = None         # old flag value read when lowering a partial stop
        self.escalations = 0
        self.partial_up = False                # between raise_partial and end_partial
        # "prefill": a pass is a prefill over ids [B, S]; "decode": a pass is one decode
        # step of ids [B, 1] at position decode_ctx - 1 of a KV cache (steady state)
        self.stage = "prefill"
        self.decode_ctx = 2048
        self._kv = {}

    # ---- partial stops (flag 2): only the programs on the SMs of the mask stop
    def enable_partial(self, smids):
        """Partial stops free the SMs in `smids`; after the slot, programs for as many
        SMs rejoin the long op that is running."""
        self.shared.set_mask(smids)
        rs = getattr(self, "rejoin_stream", None)     # e.g. a green-context stream
        self.partial = (len(smids), rs if rs is not None else torch.cuda.Stream(priority=0))

    def post_mask(self, smids):
        """Change the mask without synchronizing (ordered on the flag's stream)."""
        self.shared.post_mask(smids)
        self.partial = (len(smids), self.partial[1])

    def raise_partial(self):
        self.partial_up = True
        self.flag.post(2)

    def end_partial(self, queue):
        """Lower the flag (2 -> 0, compare-and-swap) and send programs back to the freed
        SMs: they join the first unfinished unit if it is a long op (later ops launch on
        every SM anyway). If a memory-bound op escalated the stop to a global one, the
        stream has stopped: re-issue instead, in place in `queue`.
        Returns (rejoined, units completed when escalated, else None)."""
        if self._old is None:
            self._old = torch.zeros(1, dtype=torch.int32, device="cuda")
            self._old_h = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        side = self.flag.side
        with torch.cuda.stream(side):
            release_partial_kernel[(1,)](self.flag.t, self._old, num_warps=1)
            self._old_h.copy_(self._old, non_blocking=True)
        side.synchronize()
        self.partial_up = False
        if int(self._old_h[0]) == 1:
            self.flag.raised = True
            self.escalations += 1
            done, again = self.check_and_reissue(queue)
            queue.clear()
            queue.extend(again)
            return False, done
        self.flag.raised = False
        ev = torch.cuda.Event()
        ev.record(side)
        return self._rejoin(queue, ev), None

    def _rejoin(self, queue, ev):
        for u, e in queue:
            if not e.query():
                if u.kind == "long" and u.ev_start is not None:
                    n, rs = self.partial
                    rs.wait_event(ev)
                    rs.wait_event(u.ev_start)
                    u.launch.rejoin(n, rs)
                    # the rejoin may run after the unit is finished and dropped: its
                    # control block must not be reused before then
                    u.launch.ctrl.record_stream(rs)
                    return True
                return False
        return False

    def zeros(self, n):
        return torch.zeros(n, dtype=torch.int32, device="cuda")

    # ---- issuing
    def issue(self, u):
        u.issue_fn(u)

    def reissue(self, u):
        if u.kind == "long":
            u.launch._launch()                 # continues where it stopped
        elif u.kind == "short":
            u.relaunch()                       # programs already done skip their rows
        else:
            u.issue_fn(u)

    # ---- unit builders
    # issue functions take the unit as an argument instead of capturing it: a closure
    # that refers to its own unit is a reference cycle, which keeps a finished pass's
    # activations alive until the cyclic garbage collector runs (and its pauses delay
    # the host's stops)
    def _long(self, key, make):
        u = Unit(key, "long")

        def fn(u):
            ctrl = self.zeros(CTRL_WORDS)
            u.launch = make(ctrl)
            u.done, u.target = ctrl[1:2], u.launch.n_tiles
            if self.partial is not None:       # a rejoin waits for this point
                u.ev_start = torch.cuda.Event()
                u.ev_start.record(self.stream)
            u.launch.start(clear_flag=False)   # the flag belongs to the scheduler
        u.issue_fn = fn
        return u

    def _short(self, key, prepare):
        """prepare() allocates outputs, returns (launch(done, pdone), n_programs)."""
        u = Unit(key, "short")

        def fn(u):
            launch, n = prepare()
            buf = self.zeros(1 + n)
            done, pdone = buf[0:1], buf[1:]
            u.done, u.target = done, n
            u.relaunch = lambda: launch(done, pdone)
            u.relaunch()
        u.issue_fn = fn
        return u

    def linear(self, key, st, x_of, w, b, out, y_of=None):
        def make(ctrl):
            x = x_of()
            M, K = x.shape
            N = w.shape[0]
            if y_of is None:
                y = torch.empty(M, N, dtype=x.dtype, device=x.device)
                st[out] = y
            else:
                y = y_of()
            c = LIN_CFG_SMALL_M if M <= SMALL_M else LIN_CFG
            grid = (triton.cdiv(M, c["BLOCK_M"]) * triton.cdiv(N, c["BLOCK_N"]),)
            return self.k["linear"].bind(
                grid, x, w, b if b is not None else y, y, M, N, K,
                x.stride(0), x.stride(1), w.stride(0), w.stride(1), y.stride(0), y.stride(1),
                poll_every=self.poll, shared=self.shared, ctrl=ctrl,
                HAS_BIAS=b is not None, **c)
        return self._long(key, make)

    def attention(self, st, B, S):
        H, Hkv, D = self.m.H, self.m.Hkv, self.m.D

        def make(ctrl):
            q, k, v = st["q"], st["k"], st["v"]
            o = torch.empty(B, S, H, D, dtype=q.dtype, device=q.device)
            st["ao"] = o.view(B * S, H * D)
            grid = (triton.cdiv(S, ATT_CFG["BLOCK_M"]), B * H)
            return self.k["attn"].bind(
                grid, q, k, v, o, D ** -0.5, *q.stride()[:3], *k.stride()[:3],
                *v.stride()[:3], *o.stride()[:3], H, H // Hkv, S,
                poll_every=self.poll, shared=self.shared, ctrl=ctrl, HEAD_DIM=D, **ATT_CFG)
        return self._long("attn", make)

    def resnorm(self, key, st, d_key, w, M):
        N = self.m.cfg["hidden_size"]

        def prepare():
            h = st["h"]
            d = st[d_key] if d_key else None
            x = torch.empty_like(h)
            hout = torch.empty_like(h) if d is not None else h
            st["x"], st["h"] = x, hout
            grid = (triton.cdiv(M, SHORT_ROWS),)

            def launch(done, pdone):
                resnorm_kernel[grid](h, d if d is not None else h, w, hout, x, M, N,
                                     self.m.eps, self.flag, done, pdone, HAS_D=d is not None,
                                     ROWS=SHORT_ROWS, BLOCK=triton.next_power_of_2(N),
                                     num_warps=4)
            return launch, grid[0]
        return self._short(key, prepare)

    def rope(self, st, B, S):
        H, Hkv, D, M = self.m.H, self.m.Hkv, self.m.D, B * S
        if S not in self._rope:
            cos, sin = self.m.rope(S)
            self._rope[S] = (cos.reshape(S, D).contiguous(), sin.reshape(S, D).contiguous())
        cos, sin = self._rope[S]

        def prepare():
            qkv = st["qkv"]
            q = torch.empty(B, S, H, D, dtype=qkv.dtype, device=qkv.device)
            k = torch.empty(B, S, Hkv, D, dtype=qkv.dtype, device=qkv.device)
            st["q"], st["k"] = q, k
            st["v"] = qkv.view(B, S, H + 2 * Hkv, D)[:, :, H + Hkv:]
            grid = (triton.cdiv(M, SHORT_ROWS),)

            def launch(done, pdone):
                rope_kernel[grid](qkv, cos, sin, q, k, M, S, H, Hkv, qkv.stride(0),
                                  self.flag, done, pdone, D=D, NH=triton.next_power_of_2(H + Hkv),
                                  ROWS=SHORT_ROWS, num_warps=4)
            return launch, grid[0]
        return self._short("rope", prepare)

    def act(self, st, M):
        inter = self.m.I

        def prepare():
            gu = st["gu"]
            a = torch.empty(M, inter, dtype=gu.dtype, device=gu.device)
            st["a"] = a
            grid = (triton.cdiv(M, SHORT_ROWS), triton.cdiv(inter, 2048))

            def launch(done, pdone):
                act_kernel[grid](gu, a, M, inter, gu.stride(0), self.flag, done, pdone,
                                 ROWS=SHORT_ROWS, BLOCK=2048, num_warps=4)
            return launch, grid[0] * grid[1]
        return self._short("act", prepare)

    def kv_cache(self, B):
        """Per-layer KV cache [C, B, Hkv, D], position-major so that the rows of one
        position are contiguous (filled with fixed random values: the decode step's
        cost depends on C, not on what the cached keys are)."""
        C = self.decode_ctx
        m = self.m
        if not hasattr(m, "kv"):             # one cache per (B, C), shared by every stream
            m.kv = {}
        self._kv = m.kv
        if (B, C) not in self._kv:
            g = torch.Generator(device="cuda").manual_seed(1)
            self._kv[(B, C)] = [
                tuple(torch.randn(C, B, m.Hkv, m.D, device="cuda", dtype=m.dtype,
                                  generator=g) for _ in range(2)) for _ in m.layers]
        return self._kv[(B, C)]

    def decode_attention(self, st, B, ck, cv):
        H, Hkv, D, C = self.m.H, self.m.Hkv, self.m.D, self.decode_ctx

        def prepare():
            q = st["q"]
            o = torch.empty(B, H, D, dtype=q.dtype, device=q.device)
            st["ao"] = o.view(B, H * D)

            def launch(done, pdone):
                decode_attn_kernel[(B * H,)](q, ck, cv, o, C, D ** -0.5, H, H // Hkv,
                                             ck.stride(1), ck.stride(0), ck.stride(2),
                                             self.flag, done, pdone, D=D, BLOCK_N=64,
                                             num_warps=4)
            return launch, B * H
        return self._short("dattn", prepare)

    def _decode_units(self, ids, st):
        """Units of one decode step for ids [B, 1] at position p = decode_ctx - 1: the
        new K, V are written to the cache at p and the query attends to [0, p]."""
        m = self.m
        B = ids.shape[0]
        D, C = m.D, self.decode_ctx
        p = C - 1
        if ("dec", C) not in self._rope:
            cos, sin = m.rope(C)
            self._rope[("dec", C)] = (cos.reshape(C, D)[p:p + 1].contiguous(),
                                      sin.reshape(C, D)[p:p + 1].contiguous())
        cos, sin = self._rope[("dec", C)]
        kv = self.kv_cache(B)

        def embed(u):
            st["h"] = m.embed[ids.view(-1)].clone()
        u = Unit("embed", "torch")
        u.issue_fn = embed
        yield u
        yield self.resnorm("norm", st, None, m.layers[0]["ln1"], B)
        n = len(m.layers)
        for i, L in enumerate(m.layers):
            ck, cv = kv[i]
            yield self.linear("qkv", st, lambda: st["x"], L["wqkv"], L["bqkv"], "qkv")
            yield self._rope_rows(st, B, cos, sin)
            yield self._kv_write(st, B, ck[p], cv[p])
            yield self.decode_attention(st, B, ck, cv)
            yield self.linear("o", st, lambda: st["ao"], L["wo"], None, "op")
            yield self.resnorm("resnorm", st, "op", L["ln2"], B)
            yield self.linear("gate_up", st, lambda: st["x"], L["wgu"], None, "gu")
            yield self.act(st, B)
            yield self.linear("down", st, lambda: st["a"], L["wd"], None, "md")
            nxt = m.layers[i + 1]["ln1"] if i + 1 < n else m.norm
            yield self.resnorm("resnorm", st, "md", nxt, B)
        yield from self._lm_head(st, B, lambda: st["x"])

    def _kv_write(self, st, M, ck_row, cv_row):
        H, Hkv, D = self.m.H, self.m.Hkv, self.m.D

        def prepare():
            qkv, k = st["qkv"], st["k"]
            grid = (triton.cdiv(M, SHORT_ROWS),)

            def launch(done, pdone):
                kv_write_kernel[grid](k, qkv, ck_row, cv_row, M, (H + Hkv) * D, qkv.stride(0),
                                      self.flag, done, pdone, KV=Hkv * D, ROWS=SHORT_ROWS,
                                      num_warps=4)
            return launch, grid[0]
        return self._short("kvw", prepare)

    def _rope_rows(self, st, M, cos, sin):
        """Rotary embedding of M tokens that all sit at the position of the 1-row
        cos/sin tables (decode)."""
        H, Hkv, D = self.m.H, self.m.Hkv, self.m.D

        def prepare():
            qkv = st["qkv"]
            q = torch.empty(M, 1, H, D, dtype=qkv.dtype, device=qkv.device)
            k = torch.empty(M, 1, Hkv, D, dtype=qkv.dtype, device=qkv.device)
            st["q"], st["k"] = q, k
            grid = (triton.cdiv(M, SHORT_ROWS),)

            def launch(done, pdone):
                rope_kernel[grid](qkv, cos, sin, q, k, M, 1, H, Hkv, qkv.stride(0),
                                  self.flag, done, pdone, D=D, NH=triton.next_power_of_2(H + Hkv),
                                  ROWS=SHORT_ROWS, num_warps=4)
            return launch, grid[0]
        return self._short("rope", prepare)

    def _lm_head(self, st, B, last):
        m = self.m
        V = m.lm_head.shape[0]
        step = -(-V // self.parts)

        def logits():
            if "logits" not in st:
                st["logits"] = torch.empty(B, V, dtype=m.dtype, device=m.device)
            return st["logits"]
        for a in range(0, V, step):
            yield self.linear("lm_head_part", st, last, m.lm_head[a:a + step], None, None,
                              y_of=lambda a=a: logits()[:, a:a + step])

    def pass_units(self, ids, st):
        """Units of one pass (prefill, or one decode step if self.stage == "decode");
        st["logits"] holds the result [B, vocab]."""
        if self.stage == "decode":
            yield from self._decode_units(ids, st)
            return
        m = self.m
        B, S = ids.shape
        M = B * S

        def embed(u):
            st["h"] = m.embed[ids].view(M, -1)
        u = Unit("embed", "torch")
        u.issue_fn = embed
        yield u
        yield self.resnorm("norm", st, None, m.layers[0]["ln1"], M)
        n = len(m.layers)
        for i, L in enumerate(m.layers):
            yield self.linear("qkv", st, lambda: st["x"], L["wqkv"], L["bqkv"], "qkv")
            yield self.rope(st, B, S)
            yield self.attention(st, B, S)
            yield self.linear("o", st, lambda: st["ao"], L["wo"], None, "op")
            yield self.resnorm("resnorm", st, "op", L["ln2"], M)
            yield self.linear("gate_up", st, lambda: st["x"], L["wgu"], None, "gu")
            yield self.act(st, M)
            yield self.linear("down", st, lambda: st["a"], L["wd"], None, "md")
            nxt = m.layers[i + 1]["ln1"] if i + 1 < n else m.norm
            yield self.resnorm("resnorm", st, "md", nxt, M)
        yield from self._lm_head(st, B, lambda: st["x"].view(B, S, -1)[:, -1])

    # ---- the queue of issued units, each with an event recorded after it
    def push(self, queue, u, reissue=False):
        (self.reissue if reissue else self.issue)(u)
        e = torch.cuda.Event()
        e.record(self.stream)
        queue.append((u, e))

    def prune(self, queue):
        """Drop finished units from the front; returns them.  A unit whose launch has
        ended is complete only if no stop made it exit early: valid while the flag is
        down. While a partial stop is up nothing is dropped, because the activation may
        escalate it to a global stop at any moment (end_partial sorts it out)."""
        if self.partial_up:
            return []
        done = []
        while queue and queue[0][1].query():
            done.append(queue.popleft()[0])
        return done

    def raise_stop(self, queue):
        """Raise the flag if anything is still queued; returns True if it was raised."""
        if queue and not queue[-1][1].query():
            self.flag.set(1)
            return True
        return False

    def drained(self, queue):
        return not queue or queue[-1][1].query()

    def check_and_reissue(self, queue):
        """After a stop: wait for the queue to drain, read every counter with one copy,
        clear the flag, re-issue the incomplete units in order. Returns (the completed
        units, the new queue)."""
        while not self.drained(queue):
            pass
        self.flag.sync()
        counted = [u for u, _ in queue if u.kind != "torch"]
        counts = torch.cat([u.done for u in counted]).tolist() if counted else []
        got = {id(u): c for u, c in zip(counted, counts)}
        self.flag.set(0)                         # cleared on the stream, before re-issues
        done, again = [], collections.deque()
        for u, _ in queue:
            if u.kind == "torch" or got[id(u)] >= u.target:
                done.append(u)
            else:
                self.push(again, u, reissue=True)
        return done, again


def run_pass_with_partial_stops(ps, ids, rng, fracs=(0.1, 0.4), gap_us=(20, 400),
                                hold_us=(20, 200), smids=None, depth=8):
    """One prefill pass with partial stops at random moments: each frees a random set
    of 10-40 % of the SMs for a random time, then programs rejoin. Returns (logits,
    number of partial stops, number of rejoin launches)."""
    import time
    ns = time.perf_counter_ns
    smids = list(smids)
    st = {}
    queue = collections.deque()
    stops = rejoins = 0
    state = {"t": ns() + int(rng.uniform(*gap_us) * 1e3), "up": False}

    def step():
        nonlocal stops, rejoins
        if ns() < state["t"]:
            return
        if not state["up"]:
            k = max(1, int(round(rng.uniform(*fracs) * len(smids))))
            ps.post_mask(rng.choice(smids, size=k, replace=False).tolist())
            ps.raise_partial()
            stops += 1
            state.update(up=True, t=ns() + int(rng.uniform(*hold_us) * 1e3))
        else:
            rejoins += ps.end_partial(queue)[0]     # escalations re-issue in place
            state.update(up=False, t=ns() + int(rng.uniform(*gap_us) * 1e3))

    with torch.cuda.stream(ps.stream):
        for u in ps.pass_units(ids, st):
            while len(queue) >= depth:
                ps.prune(queue)
                step()
            ps.push(queue, u)
        while queue:
            ps.prune(queue)
            step()
        if state["up"]:
            ps.end_partial(queue)
    torch.cuda.synchronize()
    return st["logits"], stops, rejoins


def run_pass_with_stops(ps, ids, rng=None, stop_us=(20, 400), depth=8):
    """One prefill pass through the stoppable stream, with stops at random moments (or
    none). Returns (logits, number of stops, number of re-issued units)."""
    import time
    ns = time.perf_counter_ns
    st = {}
    queue = collections.deque()
    stops = reissued = 0
    t_next = None if rng is None else ns() + int(rng.uniform(*stop_us) * 1e3)

    def maybe_stop():
        nonlocal queue, stops, reissued, t_next
        if t_next is not None and ns() >= t_next:
            if ps.raise_stop(queue):
                _, queue = ps.check_and_reissue(queue)
                stops += 1
                reissued += len(queue)
            t_next = ns() + int(rng.uniform(*stop_us) * 1e3)

    with torch.cuda.stream(ps.stream):
        for u in ps.pass_units(ids, st):
            while len(queue) >= depth:
                ps.prune(queue)
                maybe_stop()
            ps.push(queue, u)
        while queue:
            ps.prune(queue)
            maybe_stop()
    torch.cuda.synchronize()
    return st["logits"], stops, reissued
