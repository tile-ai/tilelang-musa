from __future__ import annotations

from functools import lru_cache

from tilelang.backend.execution_backend import ExecutionBackendSpec


def _cython_adapter():
    from .adapter import MUSACythonKernelAdapter

    return MUSACythonKernelAdapter


def _tvm_ffi_adapter():
    from .adapter import MUSATVMFFIKernelAdapter

    return MUSATVMFFIKernelAdapter


def _mtrtc_adapter():
    from .adapter.mtrtc import MTRTCKernelAdapter

    return MTRTCKernelAdapter


def _mtrtc_available():
    from .adapter.mtrtc import is_mtrtc_available

    return is_mtrtc_available()


@lru_cache(maxsize=1)
def _mtrtc_cache():
    from .adapter.mtrtc.kernel_cache import MTRTCKernelCache

    return MTRTCKernelCache()


EXECUTION_BACKENDS = (
    ExecutionBackendSpec("tvm_ffi", enable_host_codegen=True, enable_device_compile=True, adapter_factory=_tvm_ffi_adapter),
    ExecutionBackendSpec("cython", adapter_factory=_cython_adapter),
    ExecutionBackendSpec("mtrtc", is_available=_mtrtc_available, adapter_factory=_mtrtc_adapter, cache_factory=_mtrtc_cache),
)
