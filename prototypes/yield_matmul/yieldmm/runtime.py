"""Host side of the yieldable matmul: stop flag, tile counter, launch / yield / resume."""
import ctypes

import torch

from .kernel import yield_matmul_kernel

DEFAULT_CFG = dict(BM=128, BN=128, BK=64, GROUP_M=8, num_warps=8, num_stages=3)


class HostFlag:
    """One int32 in mapped, pinned host memory (cudaHostAllocMapped).

    The host writes it with a plain store; kernels read it through the device
    alias with a volatile load.  Passed to Triton like a tensor (data_ptr, dtype).
    """

    dtype = torch.int32

    def __init__(self):
        from cuda.bindings import runtime as rt
        self._rt = rt
        err, self._host = rt.cudaHostAlloc(4, rt.cudaHostAllocMapped)
        assert err == rt.cudaError_t.cudaSuccess, err
        err, self._dev = rt.cudaHostGetDevicePointer(self._host, 0)
        assert err == rt.cudaError_t.cudaSuccess, err
        self._cell = ctypes.c_int32.from_address(int(self._host))
        self._cell.value = 0

    def data_ptr(self):
        return int(self._dev)

    def set(self, v):
        self._cell.value = v

    def get(self):
        return self._cell.value

    def __del__(self):
        try:
            self._rt.cudaFreeHost(self._host)
        except Exception:
            pass


class DeviceFlag:
    """One int32 in device memory, raised by a 4-byte host-to-device copy.

    The copy is issued on its own high-priority stream, so it is executed by a copy
    engine while the matmul kernel occupies the SMs; kernels poll device memory
    (an L2 hit), which is far cheaper than polling mapped host memory.
    Clearing is done on the compute stream, ordered before the next launch.
    """

    dtype = torch.int32

    def __init__(self, device, compute_stream):
        self.t = torch.zeros(1, dtype=torch.int32, device=device)
        self._one = torch.ones(1, dtype=torch.int32, pin_memory=True)
        self._vals = torch.tensor([0, 1, 2], dtype=torch.int32).pin_memory()
        self.side = torch.cuda.Stream(device=device, priority=-1)
        self.compute = compute_stream
        self.raised = False

    def data_ptr(self):
        return self.t.data_ptr()

    def set(self, v):
        if v:
            self.raised = True
            with torch.cuda.stream(self.side):
                self.t.copy_(self._one, non_blocking=True)
        else:
            if not self.raised:               # still 0 on the device: nothing to clear
                return
            self.raised = False
            self.side.synchronize()          # no stale "raise" may land after the clear
            with torch.cuda.stream(self.compute):
                self.t.zero_()

    def post(self, v):
        """Write v (0, 1 or 2) through the side stream, not ordered after the compute
        stream: used for partial stops, where the compute stream keeps running."""
        self.raised = v != 0
        with torch.cuda.stream(self.side):
            self.t.copy_(self._vals[v:v + 1], non_blocking=True)

    def sync(self):
        self.side.synchronize()


class YieldMatmul:
    """One matmul C = A @ B that can be stopped and resumed any number of times.

    start()          reset the state, clear the flag, launch
    request_stop()   raise the flag (a plain store to pinned host memory)
    wait()           block until the running launch has exited
    resume()         clear the flag and launch again; continues where it stopped
    finished()       True when every tile has been stored (syncs)
    """

    def __init__(self, a, b, c=None, *, level=1, poll_every=4, programs=None,
                 stream=None, flag="device", **cfg):
        assert a.is_cuda and b.is_cuda and a.dtype == b.dtype == torch.float16
        self.a, self.b = a, b
        self.M, self.K = a.shape
        self.N = b.shape[1]
        self.c = c if c is not None else torch.empty((self.M, self.N), device=a.device,
                                                       dtype=torch.float16)
        self.cfg = {**DEFAULT_CFG, **cfg}
        self.level, self.poll_every = level, poll_every
        props = torch.cuda.get_device_properties(a.device)
        self.programs = programs or props.multi_processor_count
        self.n_tiles = (-(-self.M // self.cfg["BM"])) * (-(-self.N // self.cfg["BN"]))
        self.stream = stream or torch.cuda.current_stream(a.device)
        dev = a.device
        self.flag_kind = flag
        self.flag = DeviceFlag(dev, self.stream) if flag == "device" else HostFlag()
        self.counter = torch.zeros(1, dtype=torch.int32, device=dev)
        self.done = torch.zeros(1, dtype=torch.int32, device=dev)
        self.redo = torch.full((self.programs,), -1, dtype=torch.int32, device=dev)
        self.redo_k = torch.zeros(self.programs, dtype=torch.int32, device=dev)
        if level >= 2:   # one saved fp32 accumulator per program
            self.scratch = torch.empty((self.programs, self.cfg["BM"], self.cfg["BN"]),
                                       dtype=torch.float32, device=dev)
        else:
            self.scratch = torch.empty(1, dtype=torch.float32, device=dev)
        self.launches = 0

    def _launch(self):
        cfg = self.cfg
        with torch.cuda.stream(self.stream):
            yield_matmul_kernel[(self.programs,)](
                self.a, self.b, self.c, self.M, self.N, self.K,
                self.a.stride(0), self.a.stride(1), self.b.stride(0), self.b.stride(1),
                self.c.stride(0), self.c.stride(1),
                self.counter, self.redo, self.redo_k, self.scratch, self.flag, self.done,
                BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"], GROUP_M=cfg["GROUP_M"],
                LEVEL=self.level, POLL_EVERY=self.poll_every,
                num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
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

    def clear_stop(self):
        self.flag.set(0)

    def wait(self):
        self.stream.synchronize()
        if hasattr(self.flag, "sync"):
            self.flag.sync()

    def resume(self):
        self.clear_stop()
        self._launch()

    def tiles_done(self):
        self.wait()
        return int(self.done.item())

    def finished(self):
        return self.tiles_done() >= self.n_tiles

    def run_to_completion(self):
        """Start (or continue) and let it finish without stops."""
        self.clear_stop()
        if self.launches == 0:
            self._launch()
        while not self.finished():
            self._launch()
        return self.c
