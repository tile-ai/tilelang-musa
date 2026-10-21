"""Backend-neutral adapter construction and cached-load extension points."""

from types import SimpleNamespace
import importlib

import pytest

from tilelang import tvm
from tilelang.backend.execution_backend import ExecutionBackendSpec
from tilelang.jit.kernel import JITKernel


@pytest.mark.parametrize("backend", ["cython", "tvm_ffi"])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_adapter_factory(backend, cached, custom, monkeypatch):
    events = []

    class Adapter:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        @classmethod
        def from_database(cls, **kwargs):
            events.append("cached")
            return cls(**kwargs)

    def factory():
        events.append("factory")
        return Adapter

    if not custom:
        symbol = "CythonKernelAdapter" if backend == "cython" else "TVMFFIKernelAdapter"
        monkeypatch.setattr(importlib.import_module("tilelang.jit.kernel"), symbol, Adapter)
    kernel = JITKernel.__new__(JITKernel)
    kernel.execution_backend = backend
    kernel.execution_backend_spec = ExecutionBackendSpec(backend, adapter_factory=factory if custom else None)
    kernel.target = tvm.target.Target("c")
    kernel.verbose = False
    kernel.pass_configs = {}
    kernel.compile_flags = ["-DUNIT_FACTORY=1"]
    if cached:
        result = kernel._create_adapter_from_database(
            params=[],
            result_idx=[],
            target=kernel.target,
            func_or_mod=None,
            host_kernel_source="host",
            device_kernel_source="device",
            kernel_lib_path="kernel.so",
            pass_configs={},
            compile_flags=kernel.compile_flags,
        )
    else:
        artifact = SimpleNamespace(params=[], host_mod=None, device_mod=None, rt_mod=object(), kernel_source="source")
        result = kernel._create_adapter_from_artifact(None, [], artifact, {}, {})
    assert isinstance(result, Adapter)
    assert result.kwargs["compile_flags"] == kernel.compile_flags
    assert events == (["factory"] if custom else []) + (["cached"] if cached else [])


def test_tvm_ffi_invocation_hook_preserves_arguments_and_result():
    from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter

    adapter = TVMFFIKernelAdapter.__new__(TVMFFIKernelAdapter)
    first, second, result = object(), object(), object()

    def executable(*args):
        assert args == (first, second)
        return result

    assert adapter._invoke_executable(executable, [first, second]) is result


def test_tvm_ffi_invocation_hook_preserves_exceptions():
    from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter

    adapter = TVMFFIKernelAdapter.__new__(TVMFFIKernelAdapter)

    def executable():
        raise ValueError("invocation error")

    with pytest.raises(ValueError, match="invocation error"):
        adapter._invoke_executable(executable, [])


def test_resource_initialization_hook():
    events = []
    allocator = object()

    class Adapter:
        def initialize(self, value, stream=None):
            events.append((value, stream))

    kernel = JITKernel.__new__(JITKernel)
    kernel.adapter = Adapter()
    assert kernel.initialize(allocator) is None
    assert kernel.initialize(allocator, stream=123) is None
    assert events == [(allocator, None), (allocator, 123)]


def test_resource_initialization_preserves_errors():
    from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter

    kernel = JITKernel.__new__(JITKernel)
    kernel.adapter = TVMFFIKernelAdapter.__new__(TVMFFIKernelAdapter)
    with pytest.raises(NotImplementedError, match="initialization"):
        kernel.initialize(object())

    class Adapter:
        def initialize(self, allocator, stream=None):
            raise ValueError("invalid resource")

    kernel.adapter = Adapter()
    with pytest.raises(ValueError, match="invalid resource"):
        kernel.initialize(object(), stream=1)
