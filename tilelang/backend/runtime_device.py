"""Backend-owned runtime device integration for generic JIT adapters."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

from tvm.target import Target

CurrentDeviceFunc = Callable[[], Any]
DeviceGuardFunc = Callable[[Any], AbstractContextManager[Any]]
TVMDeviceFunc = Callable[[int], Any]


@dataclass(frozen=True, slots=True)
class RuntimeDevice:
    """Runtime hooks owned by one device backend."""

    target_kind: str
    current_device: CurrentDeviceFunc
    device_guard: DeviceGuardFunc
    tvm_device: TVMDeviceFunc
    # Optional profiling hooks; backend implementations own device APIs.
    is_available: Callable[[], bool] | None = None
    synchronize: Callable[[], None] | None = None
    benchmark: Callable[..., Any] | None = None
    # Positive priorities may select backend-owned defaults before legacy APIs.
    priority: int = 0
    event: Callable[..., Any] | None = None
    manual_seed_all: Callable[[int], None] | None = None

    def normalize_device(self, device: Any | None) -> Any:
        if device is None or getattr(device, "index", None) is None:
            return self.current_device()
        return device


_RUNTIME_DEVICES: dict[str, RuntimeDevice] = {}


def register_runtime_device(runtime_device: RuntimeDevice, *, override: bool = False) -> RuntimeDevice:
    target_kind = runtime_device.target_kind
    if target_kind in _RUNTIME_DEVICES and not override:
        raise ValueError(f"Runtime device for target kind {target_kind!r} is already registered")
    _RUNTIME_DEVICES[target_kind] = runtime_device
    return runtime_device


def resolve_runtime_device(target: str | Target, *, allow_missing: bool = False) -> RuntimeDevice | None:
    target_kind = target if isinstance(target, str) else target.kind.name
    runtime_device = _RUNTIME_DEVICES.get(target_kind)
    if runtime_device is None and not allow_missing:
        raise ValueError(f"No runtime device registered for target kind {target_kind!r}")
    return runtime_device


def available_benchmark_device() -> RuntimeDevice | None:
    """Find an explicitly registered, available timing backend."""
    for runtime in sorted(_RUNTIME_DEVICES.values(), key=lambda item: item.priority, reverse=True):
        if runtime.benchmark is not None and runtime.is_available is not None and runtime.is_available():
            return runtime
    return None


def preferred_runtime_device() -> RuntimeDevice | None:
    """Return an available registration that opts into default selection."""
    for runtime in sorted(_RUNTIME_DEVICES.values(), key=lambda item: item.priority, reverse=True):
        if runtime.priority > 0 and runtime.is_available is not None and runtime.is_available():
            return runtime
    return None
