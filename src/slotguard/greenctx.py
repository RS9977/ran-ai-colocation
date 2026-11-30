"""OPTIONAL probe for CUDA green contexts (mode M4 is NOT implemented). Expected not to work here.

Runs in a subprocess (`python -m slotguard.greenctx`) because a ctypes mistake can crash the
interpreter. The prototypes and constants below are transcribed from the public CUDA driver API
reference and are UNVERIFIED: no header for the installed driver was available. Resource
structures are handled as zero-initialised opaque 4096-byte buffers, never as ctypes.Structure
layouts, and the split uses nbGroups = 1 plus `remaining`, so no array stride is needed.
"""

from __future__ import annotations

import ctypes
import json
import sys
import time

CU_DEV_RESOURCE_TYPE_SM = 1
CU_GREEN_CTX_DEFAULT_STREAM = 0x1
CU_STREAM_NON_BLOCKING = 0x1
BUF = 4096
UNVERIFIED = "driver API prototypes transcribed from public docs, unverified on this stack"

P, Int, U = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
SIGNATURES = {
    "cuInit": [U],
    "cuCtxGetCurrent": [ctypes.POINTER(P)],
    "cuCtxGetDevice": [ctypes.POINTER(Int)],
    "cuDeviceGetDevResource": [Int, P, Int],
    "cuDevSmResourceSplitByCount": [P, ctypes.POINTER(U), P, P, U, U],
    "cuDevResourceGenerateDesc": [ctypes.POINTER(P), P, U],
    "cuGreenCtxCreate": [ctypes.POINTER(P), P, Int, U],
    "cuGreenCtxStreamCreate": [ctypes.POINTER(P), P, U, Int],
    "cuStreamDestroy_v2": [P],
    "cuGreenCtxDestroy": [P],
}


def _load():
    for name in ("libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def probe() -> dict:
    res = {"status": "unavailable", "step": "load", "cuda_error": None, "detail": UNVERIFIED}
    try:
        import torch
        if not torch.cuda.is_available():
            res["detail"] = "CUDA not available to PyTorch"
            return res
        torch.cuda.init()
    except Exception as e:
        res.update(status="error", detail=f"torch: {type(e).__name__}: {e}")
        return res
    lib = _load()
    if lib is None:
        res["detail"] = "libcuda.so.1 not found"
        return res
    fns = {}
    missing = []
    for name, args in SIGNATURES.items():
        f = getattr(lib, name, None)
        if f is None:
            missing.append(name)
            continue
        f.argtypes = args
        f.restype = ctypes.c_int
        fns[name] = f
    if missing:
        res.update(step="symbols", detail=f"missing driver symbols: {missing}")
        return res
    created: list = []

    def call(name, *args):
        rc = fns[name](*args)
        if rc != 0:
            raise _CuError(name, rc)

    try:
        call("cuInit", 0)
        ctx = P()
        call("cuCtxGetCurrent", ctypes.byref(ctx))
        dev = Int()
        call("cuCtxGetDevice", ctypes.byref(dev))
        full = ctypes.create_string_buffer(BUF)
        call("cuDeviceGetDevResource", dev, full, CU_DEV_RESOURCE_TYPE_SM)
        small = ctypes.create_string_buffer(BUF)
        rest = ctypes.create_string_buffer(BUF)
        nb = U(1)
        call("cuDevSmResourceSplitByCount", small, ctypes.byref(nb), full, rest, 0, 4)
        streams = []
        for buf in (small, rest):
            desc = P()
            call("cuDevResourceGenerateDesc", ctypes.byref(desc), buf, 1)
            g = P()
            call("cuGreenCtxCreate", ctypes.byref(g), desc, dev, CU_GREEN_CTX_DEFAULT_STREAM)
            created.append(("ctx", g))
            s = P()
            call("cuGreenCtxStreamCreate", ctypes.byref(s), g, CU_STREAM_NON_BLOCKING, 0)
            created.append(("stream", s))
            streams.append(s)
        res.update(status="created_not_effective", step="created")
        try:
            t_small, t_rest = (_time_matmul(torch, s.value) for s in streams)
            res["detail"] = f"matmul ms: small partition {t_small:.2f}, rest {t_rest:.2f}"
            sms = torch.cuda.get_device_properties(0).multi_processor_count
            need = max(1.0, (sms - 4) / 4 / 2)        # at least half the SM ratio
            if t_small >= need * t_rest:
                res["status"] = "effective"
        except Exception as e:
            res["detail"] = f"effectiveness test failed: {type(e).__name__}: {e}"
    except _CuError as e:
        res.update(status="error", step=e.name, cuda_error=e.rc,
                   detail=f"{e.name} returned CUDA error {e.rc}; {UNVERIFIED}")
    finally:
        for kind, h in reversed(created):
            try:
                fns["cuStreamDestroy_v2" if kind == "stream" else "cuGreenCtxDestroy"](h)
            except Exception:
                pass
    return res


class _CuError(Exception):
    def __init__(self, name, rc):
        super().__init__(f"{name}: {rc}")
        self.name, self.rc = name, rc


def _time_matmul(torch, handle) -> float:
    s = torch.cuda.ExternalStream(handle)
    a = torch.randn(2048, 2048, device="cuda")
    with torch.cuda.stream(s):
        torch.mm(a, a)
        s.synchronize()
        t = time.perf_counter()
        for _ in range(5):
            torch.mm(a, a)
        s.synchronize()
    return (time.perf_counter() - t) / 5 * 1000


if __name__ == "__main__":
    out = probe()
    print(json.dumps(out), flush=True)
    sys.exit(0)
