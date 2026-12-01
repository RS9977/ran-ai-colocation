"""Every torch.cuda name the code uses exists in the installed torch (written for 2.4.1)."""
import inspect
import os
import re

import pytest
import torch

NAMES = ["is_available", "get_device_name", "get_device_properties", "mem_get_info",
         "set_per_process_memory_fraction", "max_memory_reserved", "reset_peak_memory_stats",
         "synchronize", "empty_cache", "Stream", "set_stream", "current_stream", "default_stream",
         "Event", "CUDAGraph", "graph", "ExternalStream", "OutOfMemoryError", "init",
         "is_initialized", "memory_allocated", "memory_reserved", "stream"]
ALLOWED = set(NAMES)
PY_STREAM = ("query", "synchronize", "wait_stream")   # defined in Python (torch/cuda/streams.py)
C_STREAM = ("cuda_stream", "priority")                # properties of torch._C._CudaStreamBase
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src",
                   "slotguard")


def test_names_exist():
    for n in NAMES:
        assert hasattr(torch.cuda, n), n
    for n in PY_STREAM:
        assert hasattr(torch.cuda.Stream, n), n
    for n in ("record", "query", "elapsed_time"):
        assert hasattr(torch.cuda.Event, n), n
    assert hasattr(torch.cuda.CUDAGraph, "replay")


def test_stream_c_level_names():
    assert issubclass(torch.cuda.Stream, torch._C._CudaStreamBase)
    if not torch.backends.cuda.is_built():
        pytest.skip("CPU-only build of torch: the C base of torch.cuda.Stream is a placeholder; "
                    "checked on CUDA builds")
    for n in C_STREAM:
        assert hasattr(torch.cuda.Stream, n), n


def test_stream_accepts_priority():
    sig = inspect.signature(torch.cuda.Stream.__new__)
    assert "priority" in sig.parameters
    assert "enable_timing" in inspect.signature(torch.cuda.Event.__new__).parameters


def test_code_uses_only_listed_names():
    used = set()
    for f in os.listdir(SRC):
        if f.endswith(".py"):
            used |= set(re.findall(r"torch\.cuda\.(\w+)", open(os.path.join(SRC, f)).read()))
    assert used <= ALLOWED, used - ALLOWED
