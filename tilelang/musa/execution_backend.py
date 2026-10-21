from __future__ import annotations

from tilelang.backend.execution_backend import ExecutionBackendSpec


def _cython_adapter():
    from .adapter import MUSACythonKernelAdapter

    return MUSACythonKernelAdapter


def _tvm_ffi_adapter():
    from .adapter import MUSATVMFFIKernelAdapter

    return MUSATVMFFIKernelAdapter


EXECUTION_BACKENDS = (
    ExecutionBackendSpec("tvm_ffi", enable_host_codegen=True, enable_device_compile=True, adapter_factory=_tvm_ffi_adapter),
    ExecutionBackendSpec("cython", adapter_factory=_cython_adapter),
)
