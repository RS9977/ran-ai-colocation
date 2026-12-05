"""Load a kernel transformed by yieldpass.transform and drive it (start / stop / resume)."""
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

    def bind(self, grid, *args, poll_every=4, programs=None, stream=None, **kwargs):
        return YieldLaunch(self, grid, args, kwargs, poll_every, programs, stream)


class YieldLaunch:
    """One grid's worth of work that can be stopped and resumed any number of times."""

    def __init__(self, yk, grid, args, kwargs, poll_every, programs, stream):
        self.yk, self.args, self.kwargs = yk, args, dict(kwargs)
        grid = tuple(grid) + (1,) * (3 - len(grid))
        self.g0, self.g1 = int(grid[0]), int(grid[1])
        self.n_tiles = int(grid[0] * grid[1] * grid[2])
        dev = next(a.device for a in args if isinstance(a, torch.Tensor))
        self.programs = programs or torch.cuda.get_device_properties(dev).multi_processor_count
        self.poll = L1_POLL if poll_every in (None, 0) else int(poll_every)
        self.kernel = yk.kernel_l1 if self.poll == L1_POLL else yk.kernel
        self.stream = stream or torch.cuda.current_stream(dev)
        env = dict(zip(yk.param_names, args))
        env.update(self.kwargs)
        stride = eval(yk.info["scratch_stride_expr"], {"math": math}, env)   # noqa: S307
        self.scratch_stride = int(stride)
        self.counter = torch.zeros(1, dtype=torch.int32, device=dev)
        self.done = torch.zeros(1, dtype=torch.int32, device=dev)
        self.redo = torch.full((self.programs,), -1, dtype=torch.int32, device=dev)
        self.redo_k = torch.zeros(self.programs, dtype=torch.int32, device=dev)
        self.scratch = torch.empty(self.programs * self.scratch_stride, dtype=torch.float32,
                                   device=dev)
        self.flag = DeviceFlag(dev, self.stream)
        self.launches = 0

    def _launch(self):
        with torch.cuda.stream(self.stream):
            self.kernel[(self.programs,)](
                *self.args, **self.kwargs,
                _yp_counter=self.counter, _yp_done=self.done, _yp_redo=self.redo,
                _yp_redo_k=self.redo_k, _yp_scratch=self.scratch, _yp_flag=self.flag,
                _yp_n_tiles=self.n_tiles, _yp_g0=self.g0, _yp_g1=self.g1,
                _yp_scratch_stride=self.scratch_stride, _YP_POLL=self.poll)
        self.launches += 1

    def start(self):
        with torch.cuda.stream(self.stream):
            self.counter.zero_()
            self.done.zero_()
            self.redo.fill_(-1)
        self.flag.set(0)
        self.launches = 0
        self._launch()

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
