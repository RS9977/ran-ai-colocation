"""AI tenants with a ladder of bounded chunk sizes. `launch(idx)` issues work on the current stream
and returns at once: it never allocates, synchronises, reads back, or builds a tensor or view.
"""

from __future__ import annotations

from typing import Protocol

import torch


class Tenant(Protocol):
    name: str
    rungs: list[int]

    def work_units(self, rung_idx: int) -> float: ...
    def launch(self, rung_idx: int) -> None: ...
    def verify(self) -> dict: ...


def _sync(device: str) -> None:
    if device != "cpu":
        torch.cuda.synchronize()  # GPU-only: not exercised in CI


class MatmulTenant:
    """Chunk = torch.mm(A[i:i+r], B, out=C[i:i+r]); i advances cyclically per rung."""

    name = "matmul"

    def __init__(self, n: int, rungs: list[int], *, device: str = "cuda", seed: int = 0) -> None:
        self.n, self.rungs, self.device = n, list(rungs), device
        g = torch.Generator().manual_seed(seed)
        self.A = torch.randn(n, n, generator=g).to(device)
        self.B = torch.randn(n, n, generator=g).to(device)
        self.C = torch.zeros(n, n, device=device)
        self._views = [[(self.A[i:i + r], self.C[i:i + r]) for i in range(0, n, r)]
                       for r in self.rungs]
        self._cur = [0] * len(self.rungs)
        self._mm = torch.mm

    def work_units(self, rung_idx: int) -> float:
        return 2.0 * self.rungs[rung_idx] * self.n * self.n

    def launch(self, rung_idx: int) -> None:
        views = self._views[rung_idx]
        cur = self._cur[rung_idx]
        a, c = views[cur]
        self._mm(a, self.B, out=c)
        cur += 1
        self._cur[rung_idx] = 0 if cur == len(views) else cur

    def verify(self) -> dict:
        _sync(self.device)
        g = torch.Generator().manual_seed(1234)
        rows = torch.randint(0, self.n, (3,), generator=g).tolist()
        bad = []
        for i in rows:
            ci = self.C[i]
            expect = self.A[i] @ self.B
            zero = bool((ci == 0).all())
            if not zero and not torch.allclose(ci, expect, rtol=1e-3, atol=1e-3):
                bad.append(i)
        return {"ok": not bad, "rows_checked": rows, "rows_bad": bad}


class MlpTenant:
    """One full SGD step per chunk (one CUDA graph per batch size on the GPU)."""

    name = "mlp"

    def __init__(self, d_in: int, hidden: int, d_out: int, lr: float, rungs: list[int], *,
                 device: str = "cuda", capture: bool = True, n_data: int = 65536,
                 seed: int = 0) -> None:
        self.rungs, self.device, self.lr, self.capture = list(rungs), device, lr, capture
        g = torch.Generator().manual_seed(seed)

        def w(i, o):
            return (torch.randn(i, o, generator=g) * (2.0 / i) ** 0.5).to(device)

        self.params = [w(d_in, hidden), w(hidden, hidden), w(hidden, d_out)]
        for p in self.params:
            p.requires_grad_(True)
        teacher = [w(d_in, hidden), w(hidden, d_out)]
        self.N = n_data
        self.X = torch.randn(n_data, d_in, generator=g).to(device)
        with torch.no_grad():
            self.Y = torch.relu(self.X @ teacher[0]) @ teacher[1]
        self.idx = {b: torch.arange(b, device=device) for b in self.rungs}
        self.n_steps = 0
        self.loss0 = self.eval_loss()
        self._graphs: dict = {}
        self._loss: dict = {}
        if capture:
            self._capture_all()  # GPU-only: not exercised in CI

    def _forward(self, x):
        w1, w2, w3 = self.params
        return torch.relu(torch.relu(x @ w1) @ w2) @ w3

    def eval_loss(self) -> float:
        with torch.no_grad():
            n = min(1024, self.N)
            loss = ((self._forward(self.X[:n]) - self.Y[:n]) ** 2).mean()
        return float(loss)

    def _step(self, b: int, reset_grad: bool = True):
        idx = self.idx[b]
        if reset_grad:
            for p in self.params:
                p.grad = None
        with torch.enable_grad():
            x = self.X.index_select(0, idx)
            y = self.Y.index_select(0, idx)
            loss = ((self._forward(x) - y) ** 2).mean()
            loss.backward()
        with torch.no_grad():
            for p in self.params:
                p.add_(p.grad, alpha=-self.lr)
            idx.add_(b).remainder_(self.N)
        return loss

    def _capture_all(self) -> None:
        # GPU-only: not exercised in CI
        side = torch.cuda.Stream()
        for b in self.rungs:
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._step(b)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            # Whole-network capture recipe: grads are set to None BEFORE the capture (not inside
            # it), so that backward() allocates .grad from this graph's private pool; the SGD
            # update is part of the graph. Each graph keeps its own gradient buffers, which is
            # what lets several graphs share the parameters.
            for p in self.params:
                p.grad = None
            with torch.cuda.graph(g):
                self._loss[b] = self._step(b, reset_grad=False)
            self._graphs[b] = g
        for b in self.rungs:
            self._graphs[b].replay()
        torch.cuda.synchronize()
        for b in self.rungs:
            v = float(self._loss[b])
            if not v == v or v in (float("inf"), float("-inf")):
                raise RuntimeError(f"mlp graph for batch {b} gives a non-finite loss after capture")
        self._replays = [self._graphs[b].replay for b in self.rungs]

    def work_units(self, rung_idx: int) -> float:
        return float(self.rungs[rung_idx])

    def launch(self, rung_idx: int) -> None:
        self.n_steps += 1
        if self.capture:
            self._replays[rung_idx]()
        else:
            self._step(self.rungs[rung_idx])

    def verify(self) -> dict:
        _sync(self.device)
        now = self.eval_loss()
        ok = self.n_steps == 0 or now < self.loss0
        return {"ok": bool(ok), "loss_before": self.loss0, "loss_after": now,
                "steps": self.n_steps}


class MemcpyTenant:
    """Chunk = dst[:n].copy_(src[:n]) on a buffer pair: the memory-bandwidth aggressor."""

    name = "memcpy"

    def __init__(self, buffer_mb: int, rungs: list[int], *, device: str = "cuda",
                 seed: int = 0) -> None:
        self.rungs, self.device = list(rungs), device
        n = buffer_mb * 2 ** 20
        g = torch.Generator().manual_seed(seed)
        self.src = torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g).to(device)
        self.dst = torch.zeros(n, dtype=torch.uint8, device=device)
        self._pairs = [(self.dst[:r * 2 ** 20], self.src[:r * 2 ** 20]) for r in self.rungs]
        self._max_used = -1

    def work_units(self, rung_idx: int) -> float:
        return float(self.rungs[rung_idx] * 2 ** 20)

    def launch(self, rung_idx: int) -> None:
        d, s = self._pairs[rung_idx]
        d.copy_(s)
        if rung_idx > self._max_used:
            self._max_used = rung_idx

    def verify(self) -> dict:
        _sync(self.device)
        if self._max_used < 0:
            return {"ok": True, "bytes_checked": 0}
        n = self.rungs[self._max_used] * 2 ** 20
        ok = bool(torch.equal(self.dst[:n:4099], self.src[:n:4099]))
        return {"ok": ok, "bytes_checked": n}


class Filler:
    """Keep-alive filler (opt-in): one n x n matmul per launch, issued between RAN slots so that a
    laptop GPU does not lower its clock. Not an AI tenant: it does no useful work and is not
    verified. `nominal_us` is the simulator's stand-in duration, not a measurement."""

    name = "keepalive"

    def __init__(self, n: int, *, device: str = "cuda", seed: int = 0) -> None:
        self.n, self.device = int(n), device
        g = torch.Generator().manual_seed(seed)
        self.A = torch.randn(n, n, generator=g).to(device)
        self.B = torch.randn(n, n, generator=g).to(device)
        self.C = torch.zeros(n, n, device=device)
        self.nominal_us = 80.0 * (self.n / 512) ** 3
        self._mm = torch.mm

    def launch(self) -> None:
        self._mm(self.A, self.B, out=self.C)


class Slowed:
    """Fault injection: from chunk `from_chunk` on, launch rung idx+1 when asked for idx."""

    def __init__(self, tenant, from_chunk: int) -> None:
        self.tenant, self.from_chunk = tenant, int(from_chunk)
        self.name, self.rungs = tenant.name, tenant.rungs
        self._top = len(tenant.rungs) - 1
        self.n = 0

    def work_units(self, rung_idx: int) -> float:
        return self.tenant.work_units(rung_idx)

    def launch(self, rung_idx: int) -> None:
        if self.n >= self.from_chunk and rung_idx < self._top:
            rung_idx += 1
        self.n += 1
        self.tenant.launch(rung_idx)

    def verify(self) -> dict:
        return self.tenant.verify()


def build_tenant(name: str, cfg, *, device: str = "cuda", capture: bool = True):
    t = cfg.tenants
    if name == "matmul":
        return MatmulTenant(t.matmul.n, t.matmul.rungs, device=device, seed=cfg.seed)
    if name == "mlp":
        m = t.mlp
        return MlpTenant(m.d_in, m.hidden, m.d_out, m.lr, m.rungs, device=device,
                         capture=capture, seed=cfg.seed)
    if name == "memcpy":
        return MemcpyTenant(t.memcpy.buffer_mb, t.memcpy.rungs, device=device, seed=cfg.seed)
    raise ValueError(f"unknown tenant {name!r}")
