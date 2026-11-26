"""Per-invocation MUSA L2 annotations and runtime restoration."""

import ctypes

import pytest
import torch
import tvm_ffi

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


def _kernel(dtype="float32", hit_ratio=0.5, dynamic=False, multiple=False):
    size = T.dynamic("n") if dynamic else 256

    @T.prim_func
    def kernel(A: T.Tensor((size,), dtype), O: T.Tensor((size,), dtype)):
        with T.Kernel(1, threads=128):
            if multiple:
                T.annotate_l2_hit_ratio({A: hit_ratio, O: 0.25})
            else:
                T.annotate_l2_hit_ratio({A: hit_ratio})
            for i in T.Parallel(size):
                O[i] = A[i] + 1

    return kernel


@tilelang.testing.requires_musa
def test_tvm_ffi_l2_annotation_with_allocated_output():
    @tilelang.jit(target="musa", out_idx=-1, execution_backend="tvm_ffi")
    def factory():
        @T.prim_func
        def program(
            A: T.Tensor((1024, 1024), T.float32),
            B: T.Tensor((1024, 1024), T.float32),
            C: T.Tensor((1024, 1024), T.float32),
        ):
            with T.Kernel(4096, threads=256) as bx:
                T.annotate_l2_hit_ratio({B: 0.8})
                # Give each element one writer rather than the frozen test's
                # identical serial stores from every thread in the block.
                for i in T.Parallel(256):
                    index = bx * 256 + i
                    C[index // 1024, index % 1024] = A[index // 1024, index % 1024] + B[index // 1024, index % 1024]

        return program

    compiled = factory()
    source = compiled.get_host_source()
    assert "__tvm_musa_l2_scope_begin_packed" in source
    assert "__tvm_musa_l2_set_window_packed" in source
    assert "__tvm_musa_l2_scope_end_packed" in source
    a, b = [torch.randn(1024, 1024, dtype=torch.float32, device="musa") for _ in range(2)]
    tilelang.testing.torch_assert_close(compiled(a, b), a + b, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("hit_ratio", [0.0, 0.5, 1.0])
@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["tvm_ffi", "mtrtc"])
def test_l2_persistent_kernel(dtype, dynamic, hit_ratio, backend):
    a = torch.arange(256, dtype=torch.float32).to(getattr(torch, dtype)).to("musa")
    get_limit = tvm.ffi.get_global_func("__tvm_musa_l2_get_limit")
    previous = get_limit()
    func = tilelang.compile(_kernel(dtype, hit_ratio, dynamic), out_idx=[1], target="musa", execution_backend=backend)
    for _ in range(2):
        out = func(a)
        torch.musa.synchronize()
        torch.testing.assert_close(out.cpu(), (a.cpu() + 1), rtol=0, atol=0)
        assert get_limit() == previous
    source = func.get_host_source()
    if backend == "mtrtc":
        assert "set_l2_persistent_window(stream," in source
        assert "end_l2_persistent(stream," in source
    else:
        assert "__tvm_musa_l2_set_window" in source
        assert "__tvm_musa_l2_scope_end" in source
    assert "__tvm_musa_l2_set_window" not in func.get_kernel_source()


@tilelang.testing.requires_musa
def test_l2_multiple_annotations_restore_original_limit():
    a = torch.arange(256, dtype=torch.float32, device="musa")
    get_limit = tvm.ffi.get_global_func("__tvm_musa_l2_get_limit")
    previous = get_limit()
    func = tilelang.compile(_kernel(multiple=True), out_idx=[1], target="musa")
    out = func(a)
    torch.musa.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu() + 1, rtol=0, atol=0)
    assert get_limit() == previous


@pytest.mark.parametrize("hit_ratio", [-0.1, 1.1, float("nan"), float("inf")])
@tilelang.testing.requires_musa
def test_l2_rejects_invalid_hit_ratio_before_launch(hit_ratio):
    with pytest.raises(Exception, match="hit_ratio must be finite"):
        tilelang.compile(_kernel(hit_ratio=hit_ratio), target="musa", out_idx=[1])


@tilelang.testing.requires_musa
def test_l2_runtime_uses_ffi_stream_and_cleans_window():
    a = torch.ones(256, device="musa", dtype=torch.float32)
    stream = torch.musa.Stream()
    get_limit = tvm.ffi.get_global_func("__tvm_musa_l2_get_limit")
    set_window = tvm.ffi.get_global_func("__tvm_musa_l2_set_window")
    reset_window = tvm.ffi.get_global_func("__tvm_musa_l2_reset_window")
    previous = get_limit()
    driver = ctypes.CDLL("libmusa.so.1")

    def window_size():
        # Public MUstreamAttrValue is a 64-byte union. AccessPolicyWindow's
        # num_bytes follows its base pointer (both pointer-sized on this host).
        data = ctypes.create_string_buffer(64)
        if hasattr(driver, "muStreamGetAttribute"):
            result = driver.muStreamGetAttribute(ctypes.c_void_p(stream.musa_stream), 1, ctypes.byref(data))
            assert result == 0
            return ctypes.c_size_t.from_buffer(data, ctypes.sizeof(ctypes.c_void_p)).value
        return None

    with tvm_ffi.use_raw_stream(tvm_ffi.device("ext_dev", torch.musa.current_device()), int(stream.musa_stream)):
        try:
            set_window(ctypes.c_void_p(a.data_ptr()), a.numel() * a.element_size(), 0.5)
            assert window_size() in (None, a.numel() * a.element_size())
        finally:
            reset_window(previous)
        assert get_limit() == previous
        assert window_size() in (None, 0)


@tilelang.testing.requires_musa
def test_l2_capacity_and_window_have_independent_limits():
    torch.empty(1, device="musa")
    driver = ctypes.CDLL("libmusa.so.1")
    device, capacity = ctypes.c_int(), ctypes.c_int()
    assert driver.muCtxGetDevice(ctypes.byref(device)) == 0
    assert driver.muDeviceGetAttribute(ctypes.byref(capacity), 108, device) == 0
    size = capacity.value + (4 << 20)
    a = torch.empty(size, device="musa", dtype=torch.uint8)
    get_limit = tvm.ffi.get_global_func("__tvm_musa_l2_get_limit")
    set_window = tvm.ffi.get_global_func("__tvm_musa_l2_set_window")
    reset_window = tvm.ffi.get_global_func("__tvm_musa_l2_reset_window")
    previous = get_limit()
    try:
        set_window(ctypes.c_void_p(a.data_ptr()), size, 0.5)
        assert get_limit() == capacity.value
        if hasattr(driver, "muStreamGetAttribute"):
            window = ctypes.create_string_buffer(64)
            assert driver.muStreamGetAttribute(ctypes.c_void_p(), 1, ctypes.byref(window)) == 0
            assert ctypes.c_size_t.from_buffer(window, ctypes.sizeof(ctypes.c_void_p)).value == size
    finally:
        reset_window(previous)
    assert get_limit() == previous


@tilelang.testing.requires_musa
def test_l2_invocation_restores_nonzero_previous_limit():
    outer = torch.empty(1 << 20, device="musa", dtype=torch.float32)
    get_limit = tvm.ffi.get_global_func("__tvm_musa_l2_get_limit")
    set_window = tvm.ffi.get_global_func("__tvm_musa_l2_set_window")
    reset_window = tvm.ffi.get_global_func("__tvm_musa_l2_reset_window")
    previous = get_limit()
    try:
        set_window(ctypes.c_void_p(outer.data_ptr()), outer.numel() * outer.element_size(), 0.5)
        outer_limit = get_limit()
        assert outer_limit > 0
        func = tilelang.compile(_kernel(multiple=True), out_idx=[1], target="musa")
        a = torch.arange(256, dtype=torch.float32, device="musa")
        out = func(a)
        torch.musa.synchronize()
        torch.testing.assert_close(out.cpu(), a.cpu() + 1, rtol=0, atol=0)
        assert get_limit() == outer_limit
    finally:
        reset_window(previous)
    assert get_limit() == previous


@tilelang.testing.requires_musa
def test_l2_persistent_float16_host_stub_uses_opaque_pointer():
    @T.prim_func
    def minimal(A: T.Tensor((1,), T.float16)):
        with T.Kernel():
            T.annotate_l2_hit_ratio({A: 0.9})
            T.evaluate(0)

    kernel = tilelang.compile(minimal, execution_backend="tvm_ffi", target="musa")
    source = kernel.get_host_source()
    for name in ("__tvm_musa_l2_scope_begin_packed", "__tvm_musa_l2_set_window_packed", "__tvm_musa_l2_scope_end_packed"):
        assert name in source
    assert "half*" not in source
    assert "((half*)" not in source
