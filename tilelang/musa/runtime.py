"""MUSA runtime device hooks."""

from __future__ import annotations

import atexit

import torch

from tilelang import tvm
from tilelang.backend.runtime_device import RuntimeDevice, register_runtime_device


def _current_device() -> torch.device:
    return torch.device("musa", torch.musa.current_device())


def _device_guard(device: torch.device):
    return torch.musa.device(device)


def _tvm_device(device_id: int):
    return tvm.musa(device_id)


def _benchmark(*args, **kwargs):
    from .profiler import do_bench

    return do_bench(*args, **kwargs)


def _synchronize():
    torch.musa.synchronize()


register_runtime_device(
    RuntimeDevice(
        target_kind="musa",
        current_device=_current_device,
        device_guard=_device_guard,
        tvm_device=_tvm_device,
        is_available=lambda: torch.musa.is_available(),
        synchronize=_synchronize,
        benchmark=_benchmark,
        priority=100,
        event=torch.musa.Event,
        manual_seed_all=lambda seed: torch.musa.manual_seed_all(seed),
    ),
    override=True,
)


# Runtime registration happens after common utilities are imported by JIT.
from tilelang.utils.device import _refresh_runtime_defaults  # noqa: E402

_refresh_runtime_defaults()


def _mark_runtime_shutdown() -> None:
    try:
        mark_shutdown = tvm.get_global_func("runtime.musa.mark_shutdown", allow_missing=True)
        if mark_shutdown is not None:
            mark_shutdown()
    except Exception:
        # Interpreter shutdown must not fail because the optional runtime is gone.
        pass


atexit.register(_mark_runtime_shutdown)
