from __future__ import annotations

from tilelang.backend.execution_backend import ExecutionBackendSpec


def _cython_adapter():
    from .adapter import MUSACythonKernelAdapter

    return MUSACythonKernelAdapter


EXECUTION_BACKENDS = (
    ExecutionBackendSpec("tvm_ffi", enable_host_codegen=True, enable_device_compile=True),
    ExecutionBackendSpec("cython", adapter_factory=_cython_adapter),
)
