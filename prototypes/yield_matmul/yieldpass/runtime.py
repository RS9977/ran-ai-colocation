"""Load a kernel transformed by yieldpass.transform and drive it (start / stop / resume)."""
import contextlib
import hashlib
import importlib.util
import inspect
import math
import os
import sys

import torch

from .transform import CTRL_WORDS, NSLOT, transform_source

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from yieldmm.runtime import DeviceFlag  # noqa: E402

GEN_DIR = os.path.join(os.path.dirname(__file__), "..", ".yieldpass_generated")
L1_POLL = 1 << 20          # one chunk per tile: poll only between tiles
SCRATCH_STRIDE_MAX = 17408  # floats per scratch slot (a 128x128 fp32 tile plus rows)
MASK_WORDS = 1024           # per-SM stop mask, indexed by %smid


_POOLS = {}


def pool(device):
    """Scratch slots shared by every launch on a device: (busy flags + pick counter,
    scratch).  A slot is reserved atomically by the program that saves into it and
    released by the program that resumes from it, so launches running at the same time
    on different streams can share the pool."""
    key = torch.device(device).index or 0
    if key not in _POOLS:
        _POOLS[key] = (torch.zeros(NSLOT + 2, dtype=torch.int32, device=device),
                       torch.empty(NSLOT * SCRATCH_STRIDE_MAX, dtype=torch.float32,
                                   device=device))
    return _POOLS[key]


def stays(device="cuda", reset=False):
    """Programs that ignored a mask stop because they were the last of their launch."""
    sl = pool(device)[0]
    torch.cuda.synchronize(device)
    v = int(sl[NSLOT + 1].item())
    if reset:
        sl[NSLOT + 1].zero_()
        torch.cuda.synchronize(device)
    return v


def _on(stream):
    """Stream context, skipped when the stream is already current (saves host time)."""
    if torch.cuda.current_stream(stream.device) == stream:
        return contextlib.nullcontext()
    return torch.cuda.stream(stream)


class Yieldable:
    """Wraps a @triton.jit kernel; the transformed kernel is generated on construction."""

    def __init__(self, jit_fn, gen_dir=GEN_DIR, **variant):
        """Generates two kernels: the chunked form (polls inside the reduction loop, state
        saved on a stop) and the L1 form (original loop kept, polls between tiles only)."""
        fn = jit_fn.fn
        name = fn.__name__
        module_src = inspect.getsource(sys.modules[fn.__module__])
        self.source, self.info = transform_source(module_src, name, **variant)
        self.source_l1, self.info_l1 = transform_source(module_src, name, save=False)
        self.kernel, self.path = self._load(fn, name, self.source, self.info, gen_dir)
        self.kernel_l1, self.path_l1 = self._load(fn, name, self.source_l1, self.info_l1,
                                                  gen_dir)
        self.param_names = list(inspect.signature(fn).parameters)
        self.stride_code = compile(self.info["scratch_stride_expr"], "<scratch_stride>", "eval")

    @staticmethod
    def _load(fn, name, source, info, gen_dir):
        os.makedirs(gen_dir, exist_ok=True)
        h = hashlib.sha1(source.encode()).hexdigest()[:10]
        path = os.path.join(gen_dir, f"yp_{name}_{h}.py")
        with open(path, "w") as f:
            f.write(source)
        spec = importlib.util.spec_from_file_location(f"yp_{name}_{h}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for k, v in fn.__globals__.items():   # helpers / constants the kernel refers to
            if not k.startswith("__") and k not in mod.__dict__:
                mod.__dict__[k] = v
        return getattr(mod, info["kernel"]), path

    def bind(self, grid, *args, poll_every=4, programs=None, stream=None, shared=None,
             ctrl=None, **kwargs):
        """ctrl: optional control block (CTRL_WORDS int32), already zero, owned by the
        caller."""
        return YieldLaunch(self, grid, args, kwargs, poll_every, programs, stream, shared, ctrl)


class SharedState:
    """Control buffers, stop flag and SM mask shared by many launches on one stream.

    A model runs hundreds of yieldable kernels one after another on the same stream;
    they share the flag, the mask and the scratch pool, and take their control blocks
    from a ring (or the caller gives one per launch).
    """

    RING = 512

    def __init__(self, device, stream, programs=None):
        self.programs = programs or torch.cuda.get_device_properties(device).multi_processor_count
        self.stream = stream
        # one control block per launch, in a ring: a scheduler can check after a stop
        # that every earlier launch ran to completion (column 1) with one copy
        self.ctrl = torch.zeros(self.RING, CTRL_WORDS, dtype=torch.int32, device=device)
        self.next_row = 0
        self.slots, self.scratch = pool(device)
        self.flag = DeviceFlag(device, stream)
        self.mask = torch.zeros(MASK_WORDS, dtype=torch.int32, device=device)
        self.trace = torch.zeros(8, dtype=torch.int64, device=device)
        self.tracing = False

    def set_mask(self, smids):
        """SMs whose programs stop while the flag is 2 (partial stop)."""
        m = torch.zeros(MASK_WORDS, dtype=torch.int32)
        m[list(smids)] = 1
        self.mask.copy_(m)
        torch.cuda.synchronize()

    def post_mask(self, smids):
        """Change the mask without synchronizing, ordered on the flag's stream (before
        a later flag.post).  The pinned copy is kept until the next change."""
        m = torch.zeros(MASK_WORDS, dtype=torch.int32)
        m[list(smids)] = 1
        self._mask_host = m.pin_memory()
        with torch.cuda.stream(self.flag.side):
            self.mask.copy_(self._mask_host, non_blocking=True)

    def enable_trace(self, rows=1 << 16):
        """Every program writes one row: SM id, start, end (ns), 2*tiles + saved."""
        self.trace = torch.zeros(8 + 4 * rows, dtype=torch.int64, device=self.mask.device)
        self.tracing = True

    def read_trace(self):
        t = self.trace.cpu()
        n = int(t[0])
        return t[8:8 + 4 * n].view(n, 4).numpy()


class YieldLaunch:
    """One grid's worth of work that can be stopped and resumed any number of times,
    wholly (flag 1) or on the SMs of the mask (flag 2)."""

    def __init__(self, yk, grid, args, kwargs, poll_every, programs, stream, shared=None,
                 ctrl=None):
        self.yk, self.args, self.kwargs = yk, args, dict(kwargs)
        grid = tuple(grid) + (1,) * (3 - len(grid))
        self.g0, self.g1 = int(grid[0]), int(grid[1])
        self.n_tiles = int(grid[0] * grid[1] * grid[2])
        dev = next(a.device for a in args if isinstance(a, torch.Tensor))
        self.poll = L1_POLL if poll_every in (None, 0) else int(poll_every)
        self.kernel = yk.kernel_l1 if self.poll == L1_POLL else yk.kernel
        env = dict(zip(yk.param_names, args))
        env.update(self.kwargs)
        stride = eval(yk.stride_code, {"math": math}, env)   # noqa: S307
        self.scratch_stride = int(stride)
        assert self.scratch_stride <= SCRATCH_STRIDE_MAX, "scratch slot too small"
        self.launches = 0
        if shared is None:
            shared = SharedState(dev, stream or torch.cuda.current_stream(dev), programs)
        self.shared = shared
        self.programs, self.stream = shared.programs, shared.stream
        self.slots, self.scratch, self.flag = shared.slots, shared.scratch, shared.flag
        self.prezeroed = ctrl is not None
        if ctrl is None:
            self.row = shared.next_row
            shared.next_row = (shared.next_row + 1) % shared.RING
            ctrl = shared.ctrl[self.row]
        self.ctrl = ctrl
        self.counter, self.done = self.ctrl[0:1], self.ctrl[1:2]
        self.track_start, self.ev_start = False, None
        self.expect = 0

    def _launch(self, programs=None, stream=None, aux=0):
        sh = self.shared
        if not aux:                            # arrivals the launch's programs expect
            self.expect += programs or self.programs
        with _on(stream or self.stream):
            self.compiled = self.kernel[(programs or self.programs,)](
                *self.args, **self.kwargs,
                _yp_ctrl=self.ctrl, _yp_slots=self.slots, _yp_scratch=self.scratch,
                _yp_flag=self.flag, _yp_mask=sh.mask, _yp_trace=sh.trace,
                _yp_n_tiles=self.n_tiles, _yp_g0=self.g0, _yp_g1=self.g1,
                _yp_scratch_stride=self.scratch_stride, _yp_aux=aux, _yp_expect=self.expect,
                _YP_POLL=self.poll,
                _YP_NSLOT=NSLOT, _YP_TRACE=sh.tracing)
        self.launches += 1

    def start(self, clear_flag=True):
        if not self.prezeroed:
            with _on(self.stream):
                self.ctrl.zero_()
        self.expect = 0
        if self.track_start:                   # a rejoin may start from here on
            self.ev_start = torch.cuda.Event()
            self.ev_start.record(self.stream)
        if clear_flag:
            self.flag.set(0)
        self.launches = 0
        self._launch()

    def rejoin(self, programs, stream):
        """More programs for this launch, e.g. on SMs freed after a partial stop.  They
        take tiles from the same pool; if the launch is already complete they exit at
        once.  The caller orders `stream` after the launch's start.  They are not part
        of the stream-ordered launch: they may leave at any partial stop, while that
        launch keeps at least one program until every tile is done."""
        self._launch(programs, stream, aux=1)

    def request_stop(self):
        self.flag.set(1)

    def wait(self):
        self.stream.synchronize()
        self.flag.sync()

    def resume(self):
        self.flag.set(0)
        self._launch()

    def tiles_done(self):
        self.wait()
        return int(self.done.item())

    def finished(self):
        return self.tiles_done() >= self.n_tiles
