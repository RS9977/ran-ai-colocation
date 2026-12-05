"""Load a kernel transformed by yieldpass.transform and drive it (start / stop / resume)."""
import contextlib
import hashlib
import importlib.util
import inspect
import math
import os
import sys

import torch

from .transform import transform_source

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from yieldmm.runtime import DeviceFlag  # noqa: E402

GEN_DIR = os.path.join(os.path.dirname(__file__), "..", ".yieldpass_generated")
L1_POLL = 1 << 20          # one chunk per tile: poll only between tiles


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
        """ctrl: optional (counter, done) int32 pair, already zero, owned by the caller."""
        return YieldLaunch(self, grid, args, kwargs, poll_every, programs, stream, shared, ctrl)


class SharedState:
    """Control buffers and stop flag shared by many launches on one stream.

    A model runs hundreds of yieldable kernels one after another on the same stream;
    only one is in flight at a time, so they can share the tile counter, the resume
    records, the scratch area and the flag instead of allocating them per launch.
    """

    RING = 512

    def __init__(self, device, stream, programs=None, scratch_floats=1 << 22):
        self.programs = programs or torch.cuda.get_device_properties(device).multi_processor_count
        self.stream = stream
        # (tile counter, tiles done) per launch, in a ring: a scheduler can check after a
        # stop that every earlier launch ran to completion, with one device-to-host copy
        self.ctrl = torch.zeros(self.RING, 2, dtype=torch.int32, device=device)
        self.next_row = 0
        self.redo = torch.full((self.programs,), -1, dtype=torch.int32, device=device)
        self.redo_k = torch.zeros(self.programs, dtype=torch.int32, device=device)
        self.scratch = torch.empty(scratch_floats, dtype=torch.float32, device=device)
        self.flag = DeviceFlag(device, stream)
        # True while a launch may have saved state that was never resumed; a launch that
        # ran to completion leaves every resume record at -1, so the next start() need
        # not reset them.  A scheduler that always resumes what it stopped turns the reset
        # off: a start() queued behind a launch that is stopped again would erase its state
        self.dirty = False
        self.reset_redo = True


class YieldLaunch:
    """One grid's worth of work that can be stopped and resumed any number of times."""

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
        self.launches = 0
        self.shared = shared
        if shared is not None:
            self.programs, self.stream = shared.programs, shared.stream
            assert shared.scratch.numel() >= self.programs * self.scratch_stride, "scratch"
            for k in ("redo", "redo_k", "scratch", "flag"):
                setattr(self, k, getattr(shared, k))
            self.prezeroed = ctrl is not None
            if ctrl is None:
                self.row = shared.next_row
                shared.next_row = (shared.next_row + 1) % shared.RING
                ctrl = shared.ctrl[self.row]
            self.ctrl = ctrl
            self.counter, self.done = self.ctrl[0:1], self.ctrl[1:2]
            return
        self.programs = programs or torch.cuda.get_device_properties(dev).multi_processor_count
        self.stream = stream or torch.cuda.current_stream(dev)
        self.counter = torch.zeros(1, dtype=torch.int32, device=dev)
        self.done = torch.zeros(1, dtype=torch.int32, device=dev)
        self.redo = torch.full((self.programs,), -1, dtype=torch.int32, device=dev)
        self.redo_k = torch.zeros(self.programs, dtype=torch.int32, device=dev)
        self.scratch = torch.empty(self.programs * self.scratch_stride, dtype=torch.float32,
                                   device=dev)
        self.flag = DeviceFlag(dev, self.stream)
        self.launches = 0

    def _launch(self):
        with _on(self.stream):
            self.kernel[(self.programs,)](
                *self.args, **self.kwargs,
                _yp_counter=self.counter, _yp_done=self.done, _yp_redo=self.redo,
                _yp_redo_k=self.redo_k, _yp_scratch=self.scratch, _yp_flag=self.flag,
                _yp_n_tiles=self.n_tiles, _yp_g0=self.g0, _yp_g1=self.g1,
                _yp_scratch_stride=self.scratch_stride, _YP_POLL=self.poll)
        self.launches += 1

    def start(self):
        sh = self.shared
        with _on(self.stream):
            if sh is not None:
                if not self.prezeroed:
                    self.ctrl.zero_()              # counter and done in one kernel
                if sh.dirty and sh.reset_redo:
                    self.redo.fill_(-1)
                    sh.dirty = False
            else:
                self.counter.zero_()
                self.done.zero_()
                self.redo.fill_(-1)
        self.flag.set(0)
        self.launches = 0
        self._launch()

    def request_stop(self):
        if self.shared is not None:
            self.shared.dirty = True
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
