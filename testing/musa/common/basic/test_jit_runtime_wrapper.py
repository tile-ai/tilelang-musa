from dataclasses import dataclass
from contextlib import nullcontext
import threading
import os
import random
import gc
import weakref
import ast
import warnings
import importlib.metadata
import importlib.util
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest
import torch

import tilelang.testing
import tilelang
import tilelang.language as T
from tilelang import tvm
from tvm import tirx
from tilelang.jit.adapter import TVMFFIKernelAdapter
from tilelang.backend.runtime_device import resolve_runtime_device


@tilelang.testing.requires_musa
def test_default_tensor_supply_uses_registered_runtime(monkeypatch):
    from tilelang.engine.param import KernelParam
    from tilelang.utils import device as device_utils
    from tilelang.utils.tensor import TensorSupplyType, get_tensor_supply

    monkeypatch.setattr(device_utils, "IS_CUDA", False)
    monkeypatch.setattr(device_utils, "IS_NPU", False)
    monkeypatch.setattr(device_utils, "IS_MPS", False)
    current = resolve_runtime_device("musa").current_device()
    assert device_utils.get_current_device() == current
    param = KernelParam(dtype=tvm.DataType("float32"), shape=[128])
    tensor = get_tensor_supply(TensorSupplyType.One)(param)
    assert tensor.device == current
    assert tensor.shape == (128,)
    torch.testing.assert_close(tensor.cpu(), torch.ones(128))


@T.prim_func
def _copy_one(A: T.Tensor((1,), "float32"), B: T.Tensor((1,), "float32")):
    with T.Kernel(1, threads=32):
        B[0] = A[0]


@tilelang.testing.requires_musa
def test_musa_runtime_device_is_backend_owned():
    runtime_device = resolve_runtime_device(tvm.target.Target({"kind": "musa"}))

    assert runtime_device.target_kind == "musa"
    assert runtime_device.current_device.__module__ == "tilelang.musa.runtime"


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "command,expected",
    [
        (
            ["mcc", "-O2", "-o", "kernel.mubin", "kernel.mu"],
            ["mcc", "-O2", "-UOLD", "-DNAME=hello world", "-DVALUE=7", "-o", "kernel.mubin", "kernel.mu"],
        ),
        (
            ["mcc", "-O2", "kernel.mu"],
            ["mcc", "-O2", "kernel.mu", "-UOLD", "-DNAME=hello world", "-DVALUE=7"],
        ),
    ],
    ids=["explicit-output", "default-output"],
)
def test_musa_compile_callback_preserves_device_flag_order(monkeypatch, command, expected):
    from tilelang.musa import compiler

    original = list(command)
    calls = []
    monkeypatch.setattr(compiler, "run_compiler", lambda *args, **kwargs: calls.append((args, kwargs)))
    with tvm.transform.PassContext(config={"tl.device_compile_flags": ["-UOLD", "-DNAME='hello world' -DVALUE=7"]}):
        compiler._run_compiler(command, "source", "target")
    assert command == original
    assert calls[0][0] == (expected, "source", "target")


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_device_compile_flags_reach_musa_kernel(backend):
    prelude = """
#ifndef MUSA_TEST_CONFIG_FLAG
#define MUSA_TEST_CONFIG_FLAG -1
#endif
#ifndef MUSA_TEST_JIT_FLAG
#define MUSA_TEST_JIT_FLAG -1
#endif
__device__ __forceinline__ int musa_test_device_flag_value() {
  return MUSA_TEST_CONFIG_FLAG + MUSA_TEST_JIT_FLAG;
}
"""

    @T.prim_func
    def program(output: T.Tensor((1,), T.int32)):
        with T.Kernel(1, threads=32):
            T.import_source(prelude)
            if T.get_thread_binding() == 0:
                output[0] = T.call_extern("int32", "musa_test_device_flag_value")

    kernel = tilelang.compile(
        program,
        target="musa",
        out_idx=[0],
        execution_backend=backend,
        pass_configs={"tl.device_compile_flags": ["-DMUSA_TEST_CONFIG_FLAG=19"]},
        compile_flags=["-DMUSA_TEST_JIT_FLAG=23"],
    )
    assert kernel().item() == 42


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
@pytest.mark.parametrize(
    "enable_fast_math,device_flags,compile_flags,env_flags,expected",
    [
        (False, None, None, None, 0),
        (True, None, None, None, 1),
        (True, ["-fno-fast-math"], None, None, 0),
        (True, None, ["-fno-fast-math"], None, 0),
        (True, None, None, "-fno-fast-math", 0),
        (False, ["-ffast-math"], None, None, 1),
    ],
    ids=[
        "default-off",
        "fast-math-on",
        "device-flags-override-off",
        "compile-flags-override-off",
        "env-flags-override-off",
        "device-flags-override-on",
    ],
)
def test_fast_math_flag_forwarding_and_precedence(
    monkeypatch,
    backend,
    enable_fast_math,
    device_flags,
    compile_flags,
    env_flags,
    expected,
):
    from tilelang.musa import compiler

    prelude = """
__device__ __forceinline__ int musa_test_fast_math_enabled() {
#ifdef __FAST_MATH__
  return 1;
#else
  return 0;
#endif
}
"""

    @T.prim_func
    def program(output: T.Tensor((1,), T.int32)):
        with T.Kernel(1, threads=32):
            T.import_source(prelude)
            if T.get_thread_binding() == 0:
                output[0] = T.call_extern("int32", "musa_test_fast_math_enabled")

    if env_flags is None:
        monkeypatch.delenv("TVM_MUSA_FLAGS", raising=False)
    else:
        monkeypatch.setenv("TVM_MUSA_FLAGS", env_flags)

    seen_commands = []
    if backend == "tvm_ffi":
        orig_run = compiler.run_compiler

        def _spy(command, code, target, *, verbose=False):
            seen_commands.append([str(arg) for arg in command])
            return orig_run(command, code, target, verbose=verbose)

        monkeypatch.setattr(compiler, "run_compiler", _spy)

    pass_configs = {"tl.enable_fast_math": enable_fast_math}
    if device_flags is not None:
        pass_configs["tl.device_compile_flags"] = device_flags

    kwargs = {"pass_configs": pass_configs}
    if compile_flags is not None:
        kwargs["compile_flags"] = compile_flags

    with tilelang.testing.without_kernel_cache():
        kernel = tilelang.compile(
            program,
            target="musa",
            out_idx=[0],
            execution_backend=backend,
            **kwargs,
        )

    if backend == "tvm_ffi":
        assert seen_commands
        cmd = seen_commands[-1]
        if enable_fast_math:
            assert "-ffast-math" in cmd
            if "-fno-fast-math" in cmd:
                assert cmd.index("-ffast-math") < cmd.index("-fno-fast-math")
        elif device_flags is None and compile_flags is None and env_flags is None:
            assert "-ffast-math" not in cmd

    assert kernel().item() == expected


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_profiler_uses_backend_supply_sync_and_timing(backend):
    @T.prim_func
    def program(A: T.Tensor((256,), T.float32), B: T.Tensor((256,), T.float32)):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(256):
                B[i] = A[i] + 1

    kernel = tilelang.compile(program, target="musa", out_idx=[1], execution_backend=backend)
    profiler = kernel.get_profiler()
    inputs = profiler._get_inputs()
    assert inputs[0].device == torch.device("musa", torch.musa.current_device())
    profiler.assert_allclose(lambda a: a + 1, input_tensors=inputs, rtol=0, atol=0)
    profiler.manual_assert_close(
        lambda a: a + 1,
        input_tensors=inputs,
        manual_check_prog=lambda result, reference: torch.testing.assert_close(result[0], reference[0], rtol=0, atol=0),
    )
    before = torch.musa.current_device()
    assert profiler.do_bench(input_tensors=inputs, device=0, n_warmup=1, n_repeat=3) > 0
    assert torch.musa.current_device() == before


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["event", "wall"])
@pytest.mark.parametrize("quantiles", [None, [], [0.5], [0.25, 0.75]])
def test_public_do_bench_dispatches_registered_musa(backend, quantiles):
    from tilelang.profiler import do_bench

    a = torch.ones(128, device="musa")
    before = torch.musa.current_device()
    result = do_bench(lambda: a.add_(1), device=a.device, backend=backend, _n_warmup=1, _n_repeat=3, cache_size=1, quantiles=quantiles)
    values = result if isinstance(result, list) else [result]
    assert len(values) == (len(quantiles) if quantiles is not None else 1)
    assert all(value > 0 for value in values)
    assert values == sorted(values)
    assert torch.musa.current_device() == before


@tilelang.testing.requires_musa
def test_public_do_bench_uses_current_musa_device():
    from tilelang.profiler import do_bench

    a = torch.ones(128, device="musa")
    assert do_bench(lambda: a.add_(1), _n_warmup=1, _n_repeat=2, cache_size=1) > 0


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "options, message",
    [
        ({"backend": "cudagraph"}, "not supported on MUSA"),
        ({"warmup": float("nan")}, "finite"),
        ({"rep": -1}, "non-negative"),
        ({"_n_repeat": -1}, "non-negative"),
        ({"quantiles": [1.1]}, "quantiles"),
        ({"cache_size": -1}, "cache_size"),
    ],
)
def test_musa_timing_rejects_invalid_options(options, message):
    from tilelang.musa.profiler import do_bench

    with pytest.raises(ValueError, match=message):
        do_bench(lambda: None, **options)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_dynamic_shared_bytes_vary_across_calls(backend):
    length = T.dynamic("length")

    @T.prim_func
    def program(output: T.Tensor((length,), T.int32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((length,), T.int32)
            T.clear(shared)
            T.copy(shared, output)

    compiled = tilelang.compile(program, target="musa", execution_backend=backend)
    for size in (100, 200, 200, 100):
        output = torch.randint(0, 100, (size,), device="musa", dtype=torch.int32)
        compiled(output)
        torch.musa.synchronize()
        assert torch.equal(output.cpu(), torch.zeros(size, dtype=torch.int32))


@tilelang.testing.requires_musa
def test_musa_tvm_ffi_jit_wrapper():
    kernel = tilelang.compile(
        _copy_one,
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    assert kernel.execution_backend == "tvm_ffi"
    assert isinstance(kernel.adapter, TVMFFIKernelAdapter)
    assert kernel.adapter.target.kind.name == "musa"
    assert "__global__" in kernel.get_kernel_source()

    a_cpu = torch.tensor([3.25], dtype=torch.float32)
    a = a_cpu.to("musa")
    b = kernel(a)
    torch.musa.synchronize()

    assert b.device.type == "musa"
    torch.testing.assert_close(b.cpu(), a_cpu)


@tilelang.jit
def _eager_binding_copy(A, B, block: int = 64, dtype: T.dtype = T.float32):
    M, N = T.const("M N")
    A: T.Tensor[[M, N], dtype]
    B: T.Tensor[[M, N], dtype]

    with T.Kernel(T.ceildiv(M, block), T.ceildiv(N, block), threads=128) as (pid_m, pid_n):
        T.copy(A[pid_m * block, pid_n * block], B[pid_m * block, pid_n * block])


@tilelang.testing.requires_musa
def test_eager_jit_phase2_matchers_cache_buffer_and_packed_dtype_metadata():
    a = torch.empty(8, 8)
    b = torch.empty(8, 8)

    old_mode = _eager_binding_copy.mode
    old_func_mode = _eager_binding_copy.func.mode
    _eager_binding_copy.mode = "eager"
    _eager_binding_copy.func.set_mode("eager")
    try:
        _eager_binding_copy.func.parse_args(a, b)
        template = next(iter(_eager_binding_copy.func.p1_cache.values()))

        assert template.matcher
        buffers = tuple(template.prim_func.buffer_map.values())
        for _, _, _, _, buffer, is_packed in template.matcher.values():
            assert any(buffer.same_as(candidate) for candidate in buffers)
            assert is_packed is False

        _, kernel_args = _eager_binding_copy.func.parse_args(a, b)
        assert kernel_args == {"A": a, "B": b}
    finally:
        _eager_binding_copy.mode = old_mode
        _eager_binding_copy.func.set_mode(old_func_mode)


@tilelang.testing.requires_musa
def test_eager_jit_hot_call_reuses_kernel_with_current_tensors(monkeypatch):
    a = torch.empty(8, 8)
    b = torch.empty(8, 8)
    a_next = torch.empty_like(a)
    b_next = torch.empty_like(b)
    calls = []

    def sentinel_kernel(*args):
        calls.append(args)
        return "sentinel"

    old_mode = _eager_binding_copy.mode
    old_func_mode = _eager_binding_copy.func.mode
    old_kernel_cache = _eager_binding_copy._kernel_cache
    old_eager_cache = _eager_binding_copy._eager_call_cache
    _eager_binding_copy.mode = "eager"
    _eager_binding_copy.func.set_mode("eager")
    _eager_binding_copy._kernel_cache = {}
    _eager_binding_copy._eager_call_cache = old_eager_cache.__class__()
    try:
        key, _ = _eager_binding_copy.func.parse_args(a, b, 64, T.float32)
        _eager_binding_copy._kernel_cache[key] = sentinel_kernel
        assert _eager_binding_copy(a, b, 64, T.float32) == "sentinel"

        def fail_parse_args(*args, **kwargs):
            raise AssertionError("eager hot-call cache hit should skip parse_args")

        monkeypatch.setattr(_eager_binding_copy.func, "parse_args", fail_parse_args)
        assert _eager_binding_copy(a_next, b_next, 64, T.float32) == "sentinel"
        assert calls[-1] == (a_next, b_next)
    finally:
        _eager_binding_copy.mode = old_mode
        _eager_binding_copy.func.set_mode(old_func_mode)
        _eager_binding_copy._kernel_cache = old_kernel_cache
        _eager_binding_copy._eager_call_cache = old_eager_cache


@tilelang.testing.requires_musa
def test_eager_jit_hot_call_rechecks_metadata_after_in_place_resize(monkeypatch):
    a = torch.empty(8, 8)
    b = torch.empty(8, 8)

    def sentinel_kernel(*args):
        return args

    old_mode = _eager_binding_copy.mode
    old_func_mode = _eager_binding_copy.func.mode
    old_kernel_cache = _eager_binding_copy._kernel_cache
    old_eager_cache = _eager_binding_copy._eager_call_cache
    _eager_binding_copy.mode = "eager"
    _eager_binding_copy.func.set_mode("eager")
    _eager_binding_copy._kernel_cache = {}
    _eager_binding_copy._eager_call_cache = old_eager_cache.__class__()
    try:
        key, _ = _eager_binding_copy.func.parse_args(a, b, 64, T.float32)
        _eager_binding_copy._kernel_cache[key] = sentinel_kernel
        _eager_binding_copy(a, b, 64, T.float32)
        a.resize_(4, 16)
        b.resize_(4, 16)

        def mark_parse_args(*args, **kwargs):
            raise RuntimeError("normal argument binding reached")

        monkeypatch.setattr(_eager_binding_copy.func, "parse_args", mark_parse_args)
        with pytest.raises(RuntimeError, match="normal argument binding reached"):
            _eager_binding_copy(a, b, 64, T.float32)
    finally:
        _eager_binding_copy.mode = old_mode
        _eager_binding_copy.func.set_mode(old_func_mode)
        _eager_binding_copy._kernel_cache = old_kernel_cache
        _eager_binding_copy._eager_call_cache = old_eager_cache


@tilelang.testing.requires_musa
def test_eager_hot_cache_does_not_retain_runtime_tensors(monkeypatch):
    old_mode = _eager_binding_copy.mode
    old_func_mode = _eager_binding_copy.func.mode
    monkeypatch.setattr(_eager_binding_copy, "_kernel_cache", {})
    monkeypatch.setattr(_eager_binding_copy, "_eager_call_cache", type(_eager_binding_copy._eager_call_cache)())
    _eager_binding_copy.mode = "eager"
    _eager_binding_copy.func.set_mode("eager")
    try:
        a, b = torch.empty(8, 8), torch.empty(8, 8)
        key, tensor_args = _eager_binding_copy.func.parse_args(a, b, 64, T.float32)
        del tensor_args
        _eager_binding_copy._kernel_cache[key] = lambda *args: None
        _eager_binding_copy(a, b, 64, T.float32)
        references = weakref.ref(a), weakref.ref(b)
        del a, b
        gc.collect()
        assert all(reference() is None for reference in references)
    finally:
        _eager_binding_copy.mode = old_mode
        _eager_binding_copy.func.set_mode(old_func_mode)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("change", ["storage", "nullable"])
def test_eager_hot_cache_rebinds_storage_and_nullable_changes(monkeypatch, change):
    old_mode = _eager_binding_copy.mode
    old_func_mode = _eager_binding_copy.func.mode
    monkeypatch.setattr(_eager_binding_copy, "_kernel_cache", {})
    monkeypatch.setattr(_eager_binding_copy, "_eager_call_cache", type(_eager_binding_copy._eager_call_cache)())
    _eager_binding_copy.mode = "eager"
    _eager_binding_copy.func.set_mode("eager")
    try:
        a, b = torch.empty(8, 8), torch.empty(8, 8)
        key, _ = _eager_binding_copy.func.parse_args(a, b, 64, T.float32)
        _eager_binding_copy._kernel_cache[key] = lambda *args: None
        _eager_binding_copy(a, b, 64, T.float32)
        if change == "storage":
            version = a._version
            a.data = torch.empty(4, 16)
            assert a._version == version
        else:
            a = None

        def normal_binding(*args, **kwargs):
            raise RuntimeError("normal binding reached")

        monkeypatch.setattr(_eager_binding_copy.func, "parse_args", normal_binding)
        with pytest.raises(RuntimeError, match="normal binding reached"):
            _eager_binding_copy(a, b, 64, T.float32)
    finally:
        _eager_binding_copy.mode = old_mode
        _eager_binding_copy.func.set_mode(old_func_mode)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "make_args",
    [
        lambda a, b: (torch.empty(4, 16), torch.empty(4, 16), 64, T.float32),
        lambda a, b: (torch.empty(8, 16)[:, ::2], torch.empty(8, 16)[:, ::2], 64, T.float32),
        lambda a, b: (torch.empty(8, 8, dtype=torch.float64), torch.empty(8, 8, dtype=torch.float64), 64, T.float32),
        lambda a, b: (a, b, 32, T.float32),
    ],
    ids=["shape", "stride", "dtype", "compile-argument"],
)
def test_eager_jit_hot_call_rebinds_when_metadata_changes(monkeypatch, make_args):
    a = torch.empty(8, 8)
    b = torch.empty(8, 8)

    def sentinel_kernel(*args):
        return args

    old_mode = _eager_binding_copy.mode
    old_func_mode = _eager_binding_copy.func.mode
    old_kernel_cache = _eager_binding_copy._kernel_cache
    old_eager_cache = _eager_binding_copy._eager_call_cache
    _eager_binding_copy.mode = "eager"
    _eager_binding_copy.func.set_mode("eager")
    _eager_binding_copy._kernel_cache = {}
    _eager_binding_copy._eager_call_cache = old_eager_cache.__class__()
    try:
        key, _ = _eager_binding_copy.func.parse_args(a, b, 64, T.float32)
        _eager_binding_copy._kernel_cache[key] = sentinel_kernel
        _eager_binding_copy(a, b, 64, T.float32)

        def mark_parse_args(*args, **kwargs):
            raise RuntimeError("normal argument binding reached")

        monkeypatch.setattr(_eager_binding_copy.func, "parse_args", mark_parse_args)
        with pytest.raises(RuntimeError, match="normal argument binding reached"):
            _eager_binding_copy(*make_args(a, b))
    finally:
        _eager_binding_copy.mode = old_mode
        _eager_binding_copy.func.set_mode(old_func_mode)
        _eager_binding_copy._kernel_cache = old_kernel_cache
        _eager_binding_copy._eager_call_cache = old_eager_cache


def _mock_ffi_adapter(monkeypatch):
    adapter = TVMFFIKernelAdapter.__new__(TVMFFIKernelAdapter)
    adapter.target = tvm.target.Target("musa")
    adapter.executable = None
    adapter._executables_by_device = {}
    adapter._last_executable_by_device = None
    adapter._executable_lock = threading.Lock()
    created = []

    def make_executable():
        executable = object()
        created.append(executable)
        return executable

    monkeypatch.setattr(adapter, "_make_executable", make_executable)
    return adapter, created


@tilelang.testing.requires_musa
def test_tvm_ffi_executable_cache_tracks_input_device(monkeypatch):
    adapter, created = _mock_ffi_adapter(monkeypatch)
    musa0 = torch.device("musa", 0)
    musa1 = torch.device("musa", 1)
    device_guards = []

    def device_guard(device):
        device_guards.append(device)
        return nullcontext()

    monkeypatch.setattr(torch.musa, "device", device_guard)

    first = adapter._get_executable(musa0)
    assert adapter._get_executable(musa0) is first
    second = adapter._get_executable(musa1)
    assert second is not first
    assert adapter._get_executable(musa0) is first

    assert created == [first, second]
    assert device_guards == [musa0, musa1]
    assert set(adapter._executables_by_device) == {musa0, musa1}


@tilelang.testing.requires_musa
def test_tvm_ffi_executable_cache_avoids_global_device_query(monkeypatch):
    adapter, _ = _mock_ffi_adapter(monkeypatch)

    def fail_current_device():
        raise AssertionError("an indexed input device should avoid a global device query")

    monkeypatch.setattr(torch.musa, "current_device", fail_current_device)
    adapter._get_executable(torch.device("musa", 0))


@tilelang.testing.requires_musa
def test_tvm_ffi_restored_executable_bypasses_per_device_cache(monkeypatch):
    adapter, created = _mock_ffi_adapter(monkeypatch)
    restored = object()
    adapter.executable = restored

    assert adapter._get_executable(torch.device("musa", 0)) is restored
    assert created == []


@tilelang.jit
def _eager_fill_scalar(fill, M):
    X = T.empty((M), dtype="float32")
    with T.Kernel(1, threads=M) as _:
        for i in T.Parallel(M):
            X[i] = fill
    return X


@tilelang.testing.requires_musa
@tilelang.testing.requires_musa
def test_eager_fill_returns_output():
    """Regression test for issue #1846.

    Calling an eager-style @tilelang.jit function (builder pattern with T.empty)
    should compile and execute the kernel, returning the output tensor directly.
    """

    M = 32
    fill = 1.0

    out = _eager_fill_scalar(fill=fill, M=M)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (M,)
    torch.testing.assert_close(out, torch.full((M,), fill, device=out.device, dtype=out.dtype))


@tilelang.jit
def _zero_grid_dynamic_grid():
    num_tokens = T.dynamic("num_tokens")

    @T.prim_func
    def kernel(out: T.Tensor[(num_tokens,), T.float32]):
        with T.Kernel(num_tokens, threads=1) as pid:
            out[pid] = T.float32(1.0)

    return kernel


@tilelang.jit
def _zero_grid_static_grid():
    @T.prim_func
    def kernel(out: T.Tensor[(4,), T.float32]):
        with T.Kernel(0, threads=1) as pid:
            out[pid] = T.float32(1.0)

    return kernel


@tilelang.testing.requires_musa
@tilelang.testing.requires_musa
def test_dynamic_zero_grid_dim():
    """Regression test for issue #1993.

    When a dynamic grid dimension resolves to 0 at runtime, the runtime
    should raise an error instead of silently clamping to 1 and launching
    the kernel (which would write through a NULL pointer and crash with
    MUSA illegal-address error).
    """
    kernel = _zero_grid_dynamic_grid()

    # Positive case: should work correctly
    out = torch.zeros(4, dtype=torch.float32, device="musa")
    kernel(out)
    torch.musa.synchronize()
    assert out.eq(1.0).all()

    # Zero case: should raise an error, not crash with illegal memory access
    out_empty = torch.zeros(0, dtype=torch.float32, device="musa")
    with pytest.raises(Exception):  # noqa: B017
        kernel(out_empty)
        torch.musa.synchronize()


@tilelang.testing.requires_musa
@tilelang.testing.requires_musa
def test_static_zero_grid_dim():
    """Regression test for issue #1993.

    When T.Kernel(0) is used with a static constant, the runtime should
    raise an error instead of silently clamping to 1 and executing a
    spurious CTA.
    """
    kernel = _zero_grid_static_grid()

    out = torch.zeros(4, dtype=torch.float32, device="musa")
    with pytest.raises(Exception):  # noqa: B017
        kernel(out)
        torch.musa.synchronize()

    # Buffer should remain untouched
    assert out.eq(0.0).all()


@tilelang.testing.requires_musa
def test_nullable_shared_shape():
    """Test that buffers sharing a shape variable can be nullable."""

    @tilelang.jit
    def get_kernel():
        m = T.dynamic("m")

        @T.prim_func
        def test_kernel(
            a: T.Tensor[(m,), T.int32],
            b: T.Tensor[(m,), T.int32],
            c: T.Tensor[(m,), T.int32],
        ):
            with T.Kernel(1, threads=64):
                tx = T.get_thread_binding()
                if tx == 0:
                    T.print(m)

        return test_kernel

    m = 200
    kernel = get_kernel()

    # Create test tensors
    tensor_a = torch.randn((m,), device="musa", dtype=torch.float32).to(torch.int32)
    tensor_b = torch.randn((m,), device="musa", dtype=torch.float32).to(torch.int32)
    tensor_c = torch.randn((m,), device="musa", dtype=torch.float32).to(torch.int32)

    print("Test 1: All tensors provided")
    kernel(tensor_a, tensor_b, tensor_c)
    print("✓ PASS: All tensors provided")

    print("\nTest 2: Only first tensor provided")
    kernel(tensor_a, None, None)
    print("✓ PASS: Only first tensor provided")

    print("\nTest 3: Only middle tensor provided")
    kernel(None, tensor_b, None)
    print("✓ PASS: Only middle tensor provided")

    print("\nTest 4: Only last tensor provided")
    kernel(None, None, tensor_c)
    print("✓ PASS: Only last tensor provided")

    print("\nTest 5: First and last tensors provided")
    kernel(tensor_a, None, tensor_c)
    print("✓ PASS: First and last tensors provided")

    print("\nTest 6: All tensors are None (should fail)")
    with pytest.raises(RuntimeError, match="at least one non-null buffer"):
        kernel(None, None, None)
    print("✓ PASS: Correctly rejected when all tensors are None")

    print("\n" + "=" * 60)
    print("All tests passed!")


@tilelang.testing.requires_musa
def test_nullable_single_source_shape():
    """Test that a single buffer with a symbolic shape var must be non-null.

    This guards against the previous segfault when binding m from x.shape[0]
    with x == None.
    """

    @tilelang.jit
    def get_kernel():
        m = T.dynamic("m")

        @T.prim_func
        def sample_kernel(x: T.Tensor[(m,), T.int32]):
            with T.Kernel(1, threads=1):
                tx = T.get_thread_binding()
                if tx == 0:
                    T.print(m)

        return sample_kernel

    m = 16
    kernel = get_kernel()

    # Provide a valid tensor: should run
    x = torch.randn((m,), device="musa", dtype=torch.float32).to(torch.int32)
    kernel(x)

    # Passing None should not segfault; m binds to 0 and kernel is a no-op
    kernel(None)


@tilelang.testing.requires_musa
def test_nullable_shared_shape_with_no_source_buffers_but_other_tensor_present():
    """Test that unused buffers sharing a symbolic shape var can both be None.

    Repro for:
      - Two (or more) unused buffers have shape (m,)
      - All buffers that mention `m` are passed as None
      - Another (non-null) tensor argument exists, but does not mention `m`

    TVM requires at least one non-null buffer to bind `m` when it appears in multiple
    buffers. TileLang should handle this gracefully for truly-unused nullable buffers.
    """

    @tilelang.jit(execution_backend="tvm_ffi")
    def get_kernel():
        m = T.dynamic("m")

        @T.prim_func
        def test_kernel(
            a: T.Tensor[(m,), T.float16],
            b: T.Tensor[(m,), T.float16],
            out: T.Tensor[(1,), T.float16],
        ):
            with T.Kernel(1, threads=32):
                fragment = T.alloc_fragment((1,), T.float32)
                T.copy(out[0], fragment)
                T.copy(fragment, out[0])

        return test_kernel

    kernel = get_kernel()

    out = torch.randn((1,), device="musa", dtype=torch.float16)
    out_ref = out.clone()

    # Both `a` and `b` are None; they also share the symbolic shape var `m`.
    # This should run because `a`/`b` are unused by the kernel body.
    kernel(None, None, out)
    torch.testing.assert_close(out, out_ref)


@tilelang.testing.requires_musa
def test_seed_fixture_reproducible_python():
    seq1 = [random.random() for _ in range(4)]
    random.seed(int(os.environ.get("TL_TEST_SEED", "0")))
    seq2 = [random.random() for _ in range(4)]
    assert seq1 == seq2


@tilelang.testing.requires_musa
def test_seed_fixture_reproducible_numpy():
    np = pytest.importorskip("numpy")
    seq1 = np.random.rand(4)
    np.random.seed(int(os.environ.get("TL_TEST_SEED", "0")))
    seq2 = np.random.rand(4)
    assert np.array_equal(seq1, seq2)


@tilelang.testing.requires_musa
def test_seed_fixture_reproducible_torch():
    torch = pytest.importorskip("torch")
    seq1 = torch.rand(4)
    torch.manual_seed(int(os.environ.get("TL_TEST_SEED", "0")))
    seq2 = torch.rand(4)
    assert torch.equal(seq1, seq2)


@tilelang.testing.requires_musa
def test_torch_backend_fixture():
    torch = pytest.importorskip("torch")
    assert torch.backends.cudnn.benchmark is False
    assert torch.backends.mudnn.deterministic is True
    assert torch.backends.mudnn.allow_tf32 is False


def _load_runtime_compute_version(module_file: Path):
    source_path = Path(tilelang.__file__).resolve().parent.parent / "tilelang" / "__init__.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    function_node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_compute_version")
    function_module = ast.Module(body=[function_node], type_ignores=[])
    ast.fix_missing_locations(function_module)
    namespace = {
        "Path": Path,
        "warnings": warnings,
        "__file__": str(module_file),
    }
    exec(compile(function_module, str(source_path), "exec"), namespace)
    return namespace["_compute_version"]


@tilelang.testing.requires_musa
def test_installed_package_uses_tilelang_musa_distribution_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    requested_distributions = []

    def fake_version(distribution_name: str) -> str:
        requested_distributions.append(distribution_name)
        return "1.2.3+musa"

    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    compute_version = _load_runtime_compute_version(tmp_path / "site-packages" / "tilelang" / "__init__.py")

    assert compute_version() == "1.2.3+musa"
    assert requested_distributions == ["tilelang_musa"]


@pytest.fixture
def musa_cuda_alias(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("MUSA automatic selection called a CUDA API")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("_lazy_init", "current_device", "current_stream", "manual_seed_all", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, unexpected)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
@pytest.mark.parametrize("output_only", [False, True])
def test_musa_runtime_priority_launch(musa_cuda_alias, backend, output_only):
    if output_only:
        @T.prim_func
        def program(B: T.Tensor((128,), T.float32)):
            with T.Kernel(1, threads=128):
                B[T.get_thread_binding()] = 17
        kernel = tilelang.compile(program, target="auto", execution_backend=backend, out_idx=[0])
    else:
        @T.prim_func
        def program(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
            with T.Kernel(1, threads=128):
                tx = T.get_thread_binding()
                B[tx] = A[tx] + 1
        kernel = tilelang.compile(program, target="auto", execution_backend=backend, out_idx=[1])
    assert kernel.target.kind.name == "musa"
    stream = torch.musa.Stream()
    with torch.musa.stream(stream):
        actual = kernel() if output_only else kernel(torch.arange(128, dtype=torch.float32, device="musa"))
    stream.synchronize()
    expected = torch.full((128,), 17.) if output_only else torch.arange(128).float() + 1
    assert actual.device.type == "musa"
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_musa_runtime_priority_defaults(musa_cuda_alias, monkeypatch):
    from tilelang.utils import device as device_utils
    from tilelang.backend.runtime_device import preferred_runtime_device
    assert preferred_runtime_device().target_kind == "musa"
    assert device_utils.GPUEvent is torch.musa.Event
    assert tilelang.GPUEvent is torch.musa.Event
    assert device_utils.get_current_device() == torch.device("musa", torch.musa.current_device())
    device_utils.device_synchronize()
    device_utils.device_synchronize(torch.device("musa", torch.musa.current_device()))
    calls = []
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(torch.musa, "manual_seed_all", calls.append)
    tilelang.testing.set_random_seed(17)
    assert calls == [17]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("private_init_fails", [False, True])
def test_musa_runtime_priority_functors(musa_cuda_alias, monkeypatch, private_init_fails):
    from types import SimpleNamespace
    from tilelang.musa.adapter import MUSATVMFFIKernelAdapter
    torch.musa._lazy_init()
    if private_init_fails:
        def unavailable():
            raise RuntimeError("private initialization unavailable")
        monkeypatch.setattr(torch.musa, "_lazy_init", unavailable)
        monkeypatch.setattr(torch.musa, "current_device", lambda: 0)
        monkeypatch.setattr(torch.musa, "current_stream", lambda device=None: SimpleNamespace(musa_stream=123))
        assert MUSATVMFFIKernelAdapter.get_current_device_functor()() == torch.device("musa", 0)
        assert MUSATVMFFIKernelAdapter.get_current_stream_functor()() == 123
    else:
        stream = torch.musa.Stream()
        with torch.musa.stream(stream):
            assert MUSATVMFFIKernelAdapter.get_current_stream_functor()() == int(stream.musa_stream)
            assert MUSATVMFFIKernelAdapter.get_current_device_functor()() == torch.device("musa", torch.musa.current_device())


@tilelang.testing.requires_musa
@pytest.mark.parametrize("target,kind", [("auto", "musa"), ("musa", "musa"), ("cuda", None), ("llvm", None)])
def test_musa_runtime_priority_autotuner(musa_cuda_alias, target, kind):
    from tilelang.autotuner import AutoTuner
    from tilelang.autotuner.param import CompileArgs
    tuner = AutoTuner(lambda: None, [])
    tuner.compile_args = CompileArgs(target=target)
    runtime = tuner._selected_runtime_device()
    assert (None if runtime is None else runtime.target_kind) == kind
    if kind == "musa":
        multi, devices = tuner._resolve_benchmark_devices(False, None, kind)
        assert not multi and devices == [torch.musa.current_device()]


def _pruned_params(kernel):
    return [{param.name for param in func.params} for func in kernel.artifact.device_mod.functions.values()]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["cython", "tvm_ffi"])
@pytest.mark.parametrize("use_grid_in_body", [False, True])
def test_pruned_dynamic_grid(backend, use_grid_in_body):
    @T.prim_func
    def main(A: T.Tensor((1024,), T.int32), grid: T.int32, value: T.int32):
        with T.Kernel(grid, threads=32) as bx:
            tx = T.get_thread_binding()
            A[bx * 32 + tx] = value + (grid if use_grid_in_body else 0)

    kernel = tilelang.compile(main, target="musa", execution_backend=backend)
    params = _pruned_params(kernel)[0]
    assert ("grid" in params) == use_grid_in_body
    assert "value" in params
    for grid in [1, 3, 9]:
        a = torch.full((1024,), -1, dtype=torch.int32, device="musa")
        kernel(a, grid, 7)
        expected = torch.full_like(a, -1)
        expected[: grid * 32] = 7 + (grid if use_grid_in_body else 0)
        torch.testing.assert_close(a, expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["cython", "tvm_ffi"])
def test_pruned_shape_stride_and_body_scalars(backend):
    n, stride = T.dynamic("n, stride")

    @T.prim_func
    def main(A: T.StridedTensor((n, 32), (stride, 1), T.int32), B: T.Tensor((n, 32), T.int32), bias: T.int32):
        with T.Kernel(n, threads=32) as bx:
            tx = T.get_thread_binding()
            B[bx, tx] = A[bx, tx] + n + bias

    kernel = tilelang.compile(main, target="musa", execution_backend=backend)
    assert {"n", "stride", "bias"} <= _pruned_params(kernel)[0]
    for rows in [1, 5]:
        a = torch.arange(rows * 48, dtype=torch.int32, device="musa").reshape(rows, 48)[:, :32]
        b = torch.empty((rows, 32), dtype=torch.int32, device="musa")
        kernel(a, b, 11)
        torch.testing.assert_close(b, a + rows + 11, atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["cython", "tvm_ffi"])
def test_pruned_inferred_shape_and_three_dimensional_grid(backend):
    batch = T.dynamic("batch")

    @T.prim_func
    def main(A: T.Tensor((batch, 512), T.int32), tile_count: T.int32):
        with T.Kernel(T.ceildiv(tile_count, 2), 1, batch, threads=32) as (bx, by, bz):
            tx = T.get_thread_binding()
            A[bz, bx * 32 + tx] = bz + 1

    kernel = tilelang.compile(main, target="musa", execution_backend=backend)
    assert {"batch", "tile_count"}.isdisjoint(_pruned_params(kernel)[0])
    for rows, tiles in [(1, 1), (3, 5)]:
        a = torch.full((rows, 512), -1, dtype=torch.int32, device="musa")
        kernel(a, tiles)
        expected = torch.full_like(a, -1)
        expected[:, : ((tiles + 1) // 2) * 32] = torch.arange(1, rows + 1, device="musa")[:, None]
        torch.testing.assert_close(a, expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["cython", "tvm_ffi"])
def test_pruned_multiple_kernels(backend):
    @T.prim_func
    def main(A: T.Tensor((1024,), T.int32), first_grid: T.int32, second_grid: T.int32):
        with T.Kernel(first_grid, threads=32) as bx:
            tx = T.get_thread_binding()
            A[bx * 32 + tx] = 3
        with T.Kernel(second_grid, threads=32) as bx:
            tx = T.get_thread_binding()
            A[bx * 32 + tx] = A[bx * 32 + tx] + second_grid

    kernel = tilelang.compile(main, target="musa", execution_backend=backend)
    params = _pruned_params(kernel)
    assert len(params) == 2
    assert all("first_grid" not in values for values in params)
    assert sum("second_grid" in values for values in params) == 1
    for first, second in [(5, 2), (3, 7)]:
        a = torch.zeros((1024,), dtype=torch.int32, device="musa")
        kernel(a, first, second)
        expected = torch.zeros_like(a)
        expected[: first * 32] = 3
        expected[: second * 32] += second
        torch.testing.assert_close(a, expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_pruned_source_kernel_signature_is_opaque():
    """Source-only scalars must survive the launch-lowering integration."""
    from tilelang.musa.transform import LowerDeviceKernelLaunch

    a = tirx.Var("a", "handle")
    n = tirx.Var("n", "int32")
    bx = tirx.IterVar(tvm.ir.Range(0, n), "bx", tirx.IterVar.ThreadIndex, "blockIdx.x")
    func = tirx.PrimFunc([a, n], tirx.AttrStmt(bx, "thread_extent", n, tirx.Evaluate(0))).with_attrs(
        {
            "target": tvm.target.Target("musa"),
            "global_symbol": "source_kernel",
            "code_block_source": 'extern "C" __global__ void source_kernel(int* a, int n) { a[0] = n; }',
        }
    )
    kernel_var = tvm.ir.GlobalVar("source_kernel")
    host = tirx.PrimFunc([a, n], tirx.Evaluate(tirx.Call("int32", kernel_var, [a, n]))).with_attr("target", tvm.target.Target("llvm"))
    mod = LowerDeviceKernelLaunch()(tvm.IRModule({kernel_var: func, "host": host}))
    assert [param.name for param in mod["source_kernel"].params] == ["a", "n"]
    expected_call = tirx.call_packed("source_kernel", a, n, n)
    tvm.ir.assert_structural_equal(mod["host"].body.value, expected_call)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("prune", [False, True])
def test_pruned_launch_tail_and_repeated_calls(prune):
    """Substitute launch expressions using the full old ABI before pruning."""
    from tilelang.musa.transform import LowerDeviceKernelLaunch

    a = tirx.Var("a", tvm.ir.PointerType(tvm.ir.PrimType("int32"), "global"))
    grid = tirx.Var("grid", "int32")
    value = tirx.Var("value", "int32")
    threads = tirx.Var("threads", "int32")
    smem = tirx.Var("smem", "int32")
    buffer = tirx.decl_buffer((1024,), "int32", data=a)
    shared = tirx.decl_buffer((smem,), "uint8", scope="shared.dyn")
    bx = tirx.IterVar(tvm.ir.Range(0, grid), "bx", tirx.IterVar.ThreadIndex, "blockIdx.x")
    tx = tirx.IterVar(tvm.ir.Range(0, threads), "tx", tirx.IterVar.ThreadIndex, "threadIdx.x")
    pointer = tirx.call_intrin("handle", "tirx.tvm_access_ptr", tirx.type_annotation("int32"), a, bx.var, grid, 2)
    body = tirx.AttrStmt(
        bx,
        "thread_extent",
        grid,
        tirx.AttrStmt(
            tx,
            "thread_extent",
            threads,
            tirx.SeqStmt(
                [
                    tirx.AllocBuffer(shared),
                    tirx.Evaluate(tirx.call_extern("int32", "use_ptr", pointer)),
                    tirx.BufferStore(buffer, value, [bx.var]),
                ]
            ),
        ),
    )
    func = tirx.PrimFunc([a, grid, value, threads, smem], body).with_attrs({"target": tvm.target.Target("musa"), "global_symbol": "kernel"})
    kernel_var = tvm.ir.GlobalVar("kernel")
    calls = [
        tirx.Evaluate(tirx.Call("int32", kernel_var, [a, grid, value, 32, 128])),
        tirx.Evaluate(tirx.Call("int32", kernel_var, [a, grid + 1, value + 1, 64, 256])),
    ]
    host = tirx.PrimFunc([a, grid, value], tirx.SeqStmt(calls)).with_attr("target", tvm.target.Target("llvm"))
    lower = LowerDeviceKernelLaunch() if prune else tilelang.transform.LowerDeviceKernelLaunch()
    mod = lower(tvm.IRModule({kernel_var: func, "host": host}))
    expected_params = ["a", "value", "threads", "smem"] if prune else ["a", "grid", "value", "threads", "smem"]
    assert [param.name for param in mod["kernel"].params] == expected_params
    expected_calls = []
    for launch_grid, launch_value, block, shared_bytes in [(grid, value, 32, 128), (grid + 1, value + 1, 64, 256)]:
        kernel_args = [a, launch_value, block, shared_bytes] if prune else [a, launch_grid, launch_value, block, shared_bytes]
        expected_calls.append(tirx.Evaluate(tirx.call_packed("kernel", *kernel_args, launch_grid, block, shared_bytes)))
    tvm.ir.assert_structural_equal(mod["host"].body, tirx.SeqStmt(expected_calls))


@tilelang.testing.requires_musa
def test_pruned_descriptor_attribute_keeps_scalar():
    from tilelang.musa.transform import LowerDeviceKernelLaunch

    grid = tirx.Var("grid", "int32")
    descriptor_size = tirx.Var("descriptor_size", "int32")
    bx = tirx.IterVar(tvm.ir.Range(0, grid), "bx", tirx.IterVar.ThreadIndex, "blockIdx.x")
    func = tirx.PrimFunc([grid, descriptor_size], tirx.AttrStmt(bx, "thread_extent", grid, tirx.Evaluate(0))).with_attrs(
        {"target": tvm.target.Target("musa"), "tma_descriptor_args": {"desc": [descriptor_size]}}
    )
    kernel_var = tvm.ir.GlobalVar("kernel")
    host = tirx.PrimFunc([grid, descriptor_size], tirx.Evaluate(tirx.Call("int32", kernel_var, [grid, descriptor_size]))).with_attr(
        "target", tvm.target.Target("llvm")
    )
    mod = LowerDeviceKernelLaunch()(tvm.IRModule({kernel_var: func, "host": host}))
    assert [param.name for param in mod["kernel"].params] == ["descriptor_size"]
    tvm.ir.assert_structural_equal(mod["host"].body.value, tirx.call_packed("kernel", descriptor_size, grid))


@tilelang.testing.requires_musa
def test_pruned_host_descriptor_metadata_is_preserved():
    """Host descriptor maps retain Var keys after device maps use strings."""
    from tilelang.musa.transform import LowerDeviceKernelLaunch

    grid = tirx.Var("grid", "int32")
    size = tirx.Var("size", "int32")
    descriptor = tirx.Var("descriptor", "handle")
    bx = tirx.IterVar(tvm.ir.Range(0, grid), "bx", tirx.IterVar.ThreadIndex, "blockIdx.x")
    kernel = tirx.PrimFunc([grid, size], tirx.AttrStmt(bx, "thread_extent", grid, tirx.Evaluate(0))).with_attrs(
        {"target": tvm.target.Target("musa"), "tma_descriptor_args": {"descriptor": [size]}}
    )
    kernel_var = tvm.ir.GlobalVar("kernel")
    host = tirx.PrimFunc([grid, size, descriptor], tirx.Evaluate(tirx.Call("int32", kernel_var, [grid, size]))).with_attrs(
        {"target": tvm.target.Target("llvm"), "tma_descriptor_args": {descriptor: [size]}}
    )
    mod = LowerDeviceKernelLaunch()(tvm.IRModule({kernel_var: kernel, "host": host}))
    assert [param.name for param in mod["kernel"].params] == ["size"]
    assert [param.name for param in mod["host"].params] == ["grid", "size", "descriptor"]
    tvm.ir.assert_structural_equal(mod["host"].attrs["tma_descriptor_args"], host.attrs["tma_descriptor_args"])
    tvm.ir.assert_structural_equal(mod["host"].body.value, tirx.call_packed("kernel", size, grid))



@tilelang.jit
def _lazy_kernel_factory(hidden: int, token_stride: int, sf_only: bool = False, cast_only: bool = False):
    @T.prim_func
    def kernel():
        T.evaluate(0)

    return kernel


@tilelang.testing.requires_musa
def test_lazy_jit_cache_key_canonicalizes_defaults_and_call_forms():
    positional_defaults_key, _ = _lazy_kernel_factory.func.parse_args(512, 512)
    positional_explicit_key, _ = _lazy_kernel_factory.func.parse_args(512, 512, False, False)
    kwargs_key, _ = _lazy_kernel_factory.func.parse_args(
        hidden=512,
        token_stride=512,
        sf_only=False,
        cast_only=False,
    )
    reordered_kwargs_key, _ = _lazy_kernel_factory.func.parse_args(
        cast_only=False,
        sf_only=False,
        token_stride=512,
        hidden=512,
    )

    expected = ((512, 512, False, False), None)
    assert positional_defaults_key == expected
    assert positional_explicit_key == expected
    assert kwargs_key == expected
    assert reordered_kwargs_key == expected


@tilelang.testing.requires_musa
def test_lazy_jit_call_form_cache_skips_rebinding(monkeypatch):
    sentinel_kernel = object()
    canonical_key, _ = _lazy_kernel_factory.func.parse_args(
        hidden=512,
        token_stride=512,
    )
    _lazy_kernel_factory.mode = "lazy"
    _lazy_kernel_factory.func.set_mode("lazy")
    _lazy_kernel_factory._kernel_cache[canonical_key] = sentinel_kernel
    _lazy_kernel_factory._call_form_cache.clear()

    assert _lazy_kernel_factory(hidden=512, token_stride=512) is sentinel_kernel

    def fail_parse_args(*args, **kwargs):
        raise AssertionError("call-form cache hit should skip parse_args")

    monkeypatch.setattr(_lazy_kernel_factory.func, "parse_args", fail_parse_args)
    assert _lazy_kernel_factory(hidden=512, token_stride=512) is sentinel_kernel


@tilelang.testing.requires_musa
def test_lazy_jit_call_form_cache_requires_hashable_arguments():
    _lazy_kernel_factory.mode = "lazy"
    _lazy_kernel_factory.func.set_mode("lazy")
    _lazy_kernel_factory._call_form_cache.clear()

    with pytest.raises(TypeError, match="unhashable"):
        _lazy_kernel_factory(hidden=512, token_stride=512, opts=[1, 2])


@tilelang.testing.requires_musa
def test_jit_argument_binding_reports_python_call_errors():
    with pytest.raises(TypeError, match="multiple values"):
        _lazy_kernel_factory.func.parse_args(512, hidden=512, token_stride=512)

    with pytest.raises(TypeError, match="missing a required argument"):
        _lazy_kernel_factory.func.parse_args(hidden=512)

    extra_const_key, _ = _lazy_kernel_factory.func.parse_args(
        hidden=512,
        token_stride=512,
        M=1024,
    )
    assert extra_const_key == ((512, 512, False, False, (("M", 1024),)), None)


@tilelang.jit
def _lazy_var_keyword_factory(M: int, **kwargs):
    @T.prim_func
    def kernel():
        T.evaluate(0)

    return kernel


@tilelang.testing.requires_musa
def test_lazy_jit_var_keyword_kwargs_are_flattened_and_hashable():
    key, kernel_args = _lazy_var_keyword_factory.func.parse_args(
        128,
        N=64,
        opts=(1, 2),
    )
    hash(key)
    assert kernel_args == {}

    p1_key, tensor_args, compile_kwargs = _lazy_var_keyword_factory.func._parse_phase1_key(
        128,
        N=64,
        opts=(1, 2),
    )
    hash(p1_key)
    assert tensor_args == {}
    assert compile_kwargs == {"M": 128, "N": 64, "opts": (1, 2)}
    assert "kwargs" not in compile_kwargs


@dataclass
class _UnhashableConfig:
    axis: int


_UNHASHABLE_VALUES = [
    pytest.param({"value": 1}, id="dict"),
    pytest.param([1, 2], id="list"),
    pytest.param({1, 2}, id="set"),
    pytest.param(({"value": 1},), id="nested-tuple"),
    pytest.param(_UnhashableConfig(axis=0), id="dataclass"),
]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("default", _UNHASHABLE_VALUES)
@pytest.mark.parametrize("keyword_only", [False, True])
def test_jit_rejects_unhashable_defaults(default, keyword_only):
    if keyword_only:

        def make_kernel(*, options=default):
            @T.prim_func
            def kernel():
                T.evaluate(0)

            return kernel

    else:

        def make_kernel(options=default):
            @T.prim_func
            def kernel():
                T.evaluate(0)

            return kernel

    with pytest.raises(TypeError, match="Default value for JIT compile-time parameter 'options' must be hashable"):
        tilelang.jit(make_kernel)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("value", _UNHASHABLE_VALUES)
@pytest.mark.parametrize("call_form", ["positional", "keyword", "tuning", "parse_args", "get_tir"])
def test_lazy_jit_rejects_unhashable_arguments(value, call_form):
    @tilelang.jit
    def make_kernel(options=None):
        raise AssertionError("unhashable arguments must be rejected before calling the factory")

    with pytest.raises(TypeError, match="JIT compile-time arguments must be hashable"):
        if call_form == "positional":
            make_kernel(value)
        elif call_form == "keyword":
            make_kernel(options=value)
        elif call_form == "tuning":
            make_kernel(__tune_params={"options": value})
        elif call_form == "parse_args":
            make_kernel.func.parse_args(value)
        else:
            make_kernel.get_tir(value)


@tilelang.testing.requires_musa
def test_lazy_jit_rejects_unhashable_varargs_and_kwargs():
    @tilelang.jit
    def make_kernel(*options):
        @T.prim_func
        def kernel():
            T.evaluate(0)

        return kernel

    for parse in (make_kernel.func.parse_args, make_kernel.func._parse_phase1_key):
        with pytest.raises(TypeError, match="JIT compile-time arguments must be hashable"):
            parse([1, 2])

    for parse in (_lazy_var_keyword_factory.func.parse_args, _lazy_var_keyword_factory.func._parse_phase1_key):
        with pytest.raises(TypeError, match="JIT compile-time arguments must be hashable"):
            parse(128, opts={"axis": [1, 2]})


@tilelang.testing.requires_musa
def test_eager_jit_phase1_key_excludes_tensor_args_and_applies_defaults():
    a = torch.empty(8, 8)
    b = torch.empty(8, 8)

    p1_key, tensor_args, compile_kwargs = _eager_binding_copy.func._parse_phase1_key(a, b)

    assert p1_key == (64, T.float32)
    assert tensor_args == {"A": a, "B": b}
    assert compile_kwargs == {"block": 64, "dtype": T.float32}


@tilelang.jit
def _copy_kernel_with_var_keywords(A, B, block: int = 64, **metadata):
    M, N = T.const("M N")
    A: T.Tensor[[M, N], T.float32]
    B: T.Tensor[[M, N], T.float32]

    with T.Kernel(T.ceildiv(M, block), T.ceildiv(N, block), threads=128) as (pid_m, pid_n):
        T.copy(A[pid_m * block, pid_n * block], B[pid_m * block, pid_n * block])


@tilelang.testing.requires_musa
def test_eager_jit_var_keyword_compile_kwargs_are_flattened():
    a = torch.empty(8, 8)
    b = torch.empty(8, 8)

    p1_key, tensor_args, compile_kwargs = _copy_kernel_with_var_keywords.func._parse_phase1_key(
        a,
        b,
        opts=(1, 2),
    )

    hash(p1_key)
    assert tensor_args == {"A": a, "B": b}
    assert compile_kwargs == {"block": 64, "opts": (1, 2)}
    assert "metadata" not in compile_kwargs


_VERSION_PROVIDER_ROOT = Path(__file__).resolve().parents[4]


def _clear_version_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CUDA_VERSION",
        "NO_GIT_VERSION",
        "NO_TOOLCHAIN_VERSION",
        "NO_VERSION_LABEL",
        "TILELANG_BUILD_WHEEL_WITH_DATE",
        "USE_CUDA",
        "USE_ROCM",
    ):
        monkeypatch.delenv(name, raising=False)


def _load_provider(root: Path):
    spec = importlib.util.spec_from_file_location(
        f"_tilelang_test_version_provider_{uuid.uuid4().hex}",
        root / "version_provider.py",
    )
    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_provider_tree(root: Path) -> None:
    shutil.copy(_VERSION_PROVIDER_ROOT / "version_provider.py", root / "version_provider.py")
    (root / "VERSION").write_text("1.2.3\n", encoding="utf-8")


@tilelang.testing.requires_musa
def test_extracted_sdist_uses_plain_version_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _clear_version_env(monkeypatch)
    _make_provider_tree(tmp_path)
    (tmp_path / ".git_commit.txt").write_text("abcdef1234567890\n", encoding="utf-8")

    provider = _load_provider(tmp_path)

    assert provider.dynamic_metadata("version") == "1.2.3"


@tilelang.testing.requires_musa
def test_extracted_sdist_can_opt_into_version_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _clear_version_env(monkeypatch)
    monkeypatch.setenv("NO_VERSION_LABEL", "OFF")
    monkeypatch.setenv("NO_TOOLCHAIN_VERSION", "ON")
    _make_provider_tree(tmp_path)
    (tmp_path / ".git_commit.txt").write_text("abcdef1234567890\n", encoding="utf-8")

    provider = _load_provider(tmp_path)

    assert provider.dynamic_metadata("version") == "1.2.3+gitabcdef12"


@tilelang.testing.requires_musa
@pytest.mark.skipif(shutil.which("git") is None, reason="git is required for checkout version test")
def test_git_checkout_uses_version_label_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _clear_version_env(monkeypatch)
    monkeypatch.setenv("NO_TOOLCHAIN_VERSION", "ON")
    _make_provider_tree(tmp_path)

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "TileLang Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "tilelang-test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "VERSION", "version_provider.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        encoding="utf-8",
    ).stdout.strip()

    provider = _load_provider(tmp_path)

    assert provider.dynamic_metadata("version") == f"1.2.3+git{commit[:8]}"
    assert (tmp_path / ".git_commit.txt").read_text(encoding="utf-8") == commit


@tilelang.testing.requires_musa
def test_jit_construction_does_not_retain_unrelated_tensors():
    import gc
    import weakref

    @tilelang.jit(target="musa", pass_configs={"tl.disable_warp_specialized": True})
    def build():
        @T.prim_func
        def kernel(a: T.Tensor((1,), T.float32)):
            with T.Kernel(1):
                a[0] = 1
        return kernel

    value = torch.randn(1, 1024)
    reference = weakref.ref(value)
    compiled = build()
    assert compiled is not None
    del value
    torch.musa.empty_cache()
    gc.collect()
    torch.musa.empty_cache()
    assert reference() is None


@tilelang.testing.requires_musa
def test_ffi_exception_does_not_create_reference_cycle():
    import gc
    import weakref
    import tvm_ffi

    class Probe:
        pass

    def trigger_error():
        try:
            tvm_ffi.Map({})["missing"]
        except KeyError:
            pass

    def probe_lifetime():
        value = Probe()
        trigger_error()
        return weakref.ref(value)

    enabled = gc.isenabled()
    gc.disable()
    try:
        assert probe_lifetime()() is None
    finally:
        if enabled:
            gc.enable()
