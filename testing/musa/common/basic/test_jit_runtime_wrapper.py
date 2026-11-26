from contextlib import nullcontext
import threading
import os
import random
import gc
import weakref
import ast
import warnings
import importlib.metadata
from pathlib import Path

import pytest
import torch

import tilelang.testing
import tilelang
import tilelang.language as T
from tilelang import tvm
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
