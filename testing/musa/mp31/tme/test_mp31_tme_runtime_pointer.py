import ctypes

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


TARGET = {"kind": "musa", "arch": "mp_31"}
POLICIES = [
    {},
    {"inner_cache_policy": "cache_none", "outer_cache_policy": "cache_persist"},
]


def _compile(kernel, disable_ws=False):
    return tilelang.compile(
        kernel,
        target=TARGET,
        execution_backend="tvm_ffi",
        pass_configs={"tl.disable_warp_specialized": disable_ws},
    )


def _lower(kernel):
    target = tvm.target.Target(TARGET)
    with target:
        return tilelang.lower(kernel, target=target, enable_device_compile=False)


def _pointer_table_kernel(api, direction, dtype, policies, padded=False):
    copy_op = getattr(T, api)
    options = {"prefer_instruction": "tma"} if api == "copy" else {}
    options.update(policies)
    rows = 1 if padded else 2
    strides = (48, 1) if padded else None

    @T.prim_func
    def kernel(ptrs: T.Tensor((3,), T.ptr), data: T.Tensor((3, rows, 32), dtype)):
        with T.Kernel(3, threads=128) as bx:
            view = T.make_tensor(ptrs[bx], (8, 32), dtype, strides=strides)
            shared = T.alloc_shared((4, 32), dtype)
            if direction == "load":
                if api == "copy":
                    T.copy(view[2 : 2 + rows, :], shared[1 : 1 + rows, :], **options)
                else:
                    barrier = T.alloc_barrier(128)
                    copy_op(view[2 : 2 + rows, :], shared[1 : 1 + rows, :], barrier=barrier, **options)
                    T.barrier_arrive(barrier)
                    T.barrier_wait(barrier, 0)
                T.copy(shared[1 : 1 + rows, :], data[bx, :, :], prefer_instruction="sync")
            else:
                T.copy(data[bx, :, :], shared[1 : 1 + rows, :], prefer_instruction="sync")
                T.sync_threads()
                copy_op(shared[1 : 1 + rows, :], view[2 : 2 + rows, :], **options)
                if api != "copy":
                    T.tma_store_wait(0)

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("api", ["copy", "tma_copy"])
@pytest.mark.parametrize("direction", ["load", "store"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "uint8"])
@pytest.mark.parametrize("policies", POLICIES)
def test_mp31_tme_runtime_pointer_table(api, direction, dtype, policies):
    kernel = _compile(_pointer_table_kernel(api, direction, dtype, policies))
    source = kernel.get_kernel_source()
    assert f"tl::tme_{direction}" in source
    assert "MUtensorDescriptor" not in source
    assert "tl::prefetch_tma_descriptor" not in source
    assert "tl::SwizzleLayout" not in source
    if policies:
        assert "tl::CacheHint::CACHE_NONE, tl::CacheHint::CACHE_PERSIST" in source
    if api == "copy":
        assert ("tl::tme_barrier_wait" if direction == "load" else "tl::tme_store_read_wait") in source

    torch_dtype = getattr(torch, dtype)
    backing = [((torch.arange(256).reshape(8, 32) + i * 7) % 127).to(torch_dtype).to("musa") for i in range(3)]
    ptrs = torch.tensor([x.data_ptr() for x in backing], dtype=torch.int64, device="musa")
    if direction == "load":
        data = torch.empty((3, 2, 32), dtype=torch_dtype, device="musa")
        kernel(ptrs, data)
        torch.testing.assert_close(data.cpu(), torch.stack([x[2:4].cpu() for x in backing]), rtol=0, atol=0)
    else:
        data = torch.stack([x[4:6] for x in backing])
        expected = [x.clone() for x in backing]
        for i in range(3):
            expected[i][2:4] = data[i]
        kernel(ptrs, data)
        torch.musa.synchronize()
        for actual, ref in zip(backing, expected):
            torch.testing.assert_close(actual.cpu(), ref.cpu(), rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("direction", ["load", "store"])
def test_mp31_tme_runtime_pointer_padded_single_row(direction):
    kernel = _compile(_pointer_table_kernel("tma_copy", direction, "float32", {}, padded=True))
    backing = [torch.arange(384, dtype=torch.float32, device="musa").reshape(8, 48) + i * 1000 for i in range(3)]
    ptrs = torch.tensor([x.data_ptr() for x in backing], dtype=torch.int64, device="musa")
    data = torch.zeros((3, 1, 32), dtype=torch.float32, device="musa")
    expected = [x.clone() for x in backing]
    kernel(ptrs, data)
    torch.musa.synchronize()
    if direction == "load":
        torch.testing.assert_close(data.cpu(), torch.stack([x[2:3, :32].cpu() for x in backing]), rtol=0, atol=0)
    else:
        for actual, ref in zip(backing, expected):
            ref[2, :32] = 0
            torch.testing.assert_close(actual.cpu(), ref.cpu(), rtol=0, atol=0)


def _raw_pointer_kernel(direction, materialize):
    @T.prim_func
    def kernel(ptr: T.ptr(T.float32), data: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            if materialize:
                view = T.make_tensor_from_addr(ptr, (128,), T.float32)
            else:
                view = T.make_tensor(ptr, (128,), T.float32)
            shared = T.alloc_shared((128,), T.float32)
            if direction == "load":
                T.copy(view, shared, prefer_instruction="tma")
                T.copy(shared, data, prefer_instruction="sync")
            else:
                T.copy(data, shared, prefer_instruction="sync")
                T.sync_threads()
                T.copy(shared, view, prefer_instruction="tma")

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("direction", ["load", "store"])
@pytest.mark.parametrize("materialize", [True, False])
def test_mp31_tme_raw_pointer_argument(direction, materialize):
    kernel = _compile(_raw_pointer_kernel(direction, materialize))
    source = kernel.get_kernel_source()
    # Both forms describe contiguous in-bounds storage, so even the host-visible
    # parameter view can use descriptor-free block TME.
    assert "MUtensorDescriptor" not in source
    assert "tl::SwizzleLayout" not in source
    data = torch.arange(128, dtype=torch.float32, device="musa")
    other = torch.zeros_like(data)
    backing = data if direction == "load" else other
    pointer = ctypes.c_void_p(backing.data_ptr()) if materialize else backing
    kernel(pointer, other if direction == "load" else data)
    torch.testing.assert_close(other.cpu(), data.cpu(), rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("direction", ["load", "store"])
def test_tme_parameter_view_noncontiguous_tile_keeps_descriptor(direction):
    @T.prim_func
    def kernel(A: T.Tensor((8, 64), T.float32), B: T.Tensor((8, 64), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((8, 32), T.float32)
            if direction == "load":
                barrier = T.alloc_barrier(128)
                T.tma_copy(A[:, 0:32], shared, barrier=barrier)
                T.barrier_arrive(barrier)
                T.barrier_wait(barrier, 0)
                T.copy(shared, B[:, 0:32], prefer_instruction="sync")
            else:
                T.copy(A[:, 0:32], shared, prefer_instruction="sync")
                T.sync_threads()
                T.tma_copy(shared, B[:, 0:32])
                T.tma_store_wait()

    compiled = _compile(kernel)
    source = compiled.get_kernel_source()
    assert "MUtensorDescriptor" in source and "tl::SwizzleLayout" in source
    a = torch.arange(512, dtype=torch.float32).reshape(8, 64)
    b = torch.full_like(a, -17)
    output = b.to("musa")
    compiled(a.to("musa"), output)
    b[:, :32] = a[:, :32]
    torch.testing.assert_close(output.cpu(), b, rtol=0, atol=0)


def _invalid_region_kernel(case, api="tma_copy"):
    copy_op = getattr(T, api)
    options = {"prefer_instruction": "tma"} if api == "copy" else {}

    @T.prim_func
    def kernel(ptrs: T.Tensor((1,), T.ptr)):
        with T.Kernel(1, threads=128):
            view = T.make_tensor(ptrs[0], (8, 32), T.float32)
            barrier = T.alloc_barrier(128)
            if case == "gap":
                shared = T.alloc_shared((2, 16), T.float32)
                if api == "copy":
                    T.copy(view[2:4, :16], shared, **options)
                else:
                    copy_op(view[2:4, :16], shared, barrier=barrier)
            elif case == "oob":
                shared = T.alloc_shared((2, 32), T.float32)
                copy_op(view[7:9, :], shared, barrier=barrier)
            elif case == "offset":
                shared = T.alloc_shared((1, 16), T.float32)
                copy_op(view[0:1, 1:17], shared, barrier=barrier)
            elif case == "size":
                shared = T.alloc_shared((1, 15), T.float32)
                copy_op(view[0:1, :15], shared, barrier=barrier)
            elif case == "layout":
                shared = T.alloc_shared((2, 32), T.float32)
                T.annotate_layout({shared: T.Layout((2, 32), lambda i, j: (j, i))})
                copy_op(view[2:4, :], shared, barrier=barrier)

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("case", ["gap", "oob", "offset", "size", "layout"])
def test_mp31_tme_runtime_pointer_invalid_regions(case):
    with pytest.raises(tvm.TVMError, match="Runtime-pointer TME requires"):
        _lower(_invalid_region_kernel(case))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_runtime_pointer_invalid_preferred_copy():
    with pytest.raises(tvm.TVMError, match="Runtime-pointer TME requires"):
        _lower(_invalid_region_kernel("gap", "copy"))


def _pipeline_kernel(explicit, force_tme=True):
    @T.prim_func
    def kernel(ptrs: T.Tensor((1,), T.ptr), dst: T.Tensor((4, 128), T.float32)):
        with T.Kernel(1, threads=128):
            view = T.make_tensor(ptrs[0], (4, 128), T.float32)
            shared = T.alloc_shared((128,), T.float32)
            if explicit:
                barrier = T.alloc_barrier(128)
                for k in T.serial(4):
                    T.tma_copy(view[k, :], shared, barrier=barrier)
                    T.barrier_arrive(barrier)
                    T.barrier_wait(barrier, k % 2)
                    T.copy(shared, dst[k, :], prefer_instruction="sync")
                    T.sync_threads()
            else:
                for k in T.Pipelined(4, num_stages=2):
                    if force_tme:
                        T.copy(view[k, :], shared, inner_cache_policy="cache_none", outer_cache_policy="cache_persist")
                    else:
                        T.copy(view[k, :], shared)
                    T.copy(shared, dst[k, :], prefer_instruction="sync")

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    "explicit,disable_ws,force_tme",
    [(True, False, True), (False, False, True), (False, True, True), (False, False, False)],
)
def test_mp31_tme_runtime_pointer_pipeline(explicit, disable_ws, force_tme):
    kernel = _compile(_pipeline_kernel(explicit, force_tme), disable_ws=disable_ws)
    source = kernel.get_kernel_source()
    assert "MUtensorDescriptor" not in source
    if not explicit and not disable_ws:
        assert "((int)threadIdx.x) < 128" in source or "128 <= ((int)threadIdx.x)" in source
    values = torch.arange(512, dtype=torch.float32, device="musa").reshape(4, 128)
    ptrs = torch.tensor([values.data_ptr()], dtype=torch.int64, device="musa")
    output = torch.empty_like(values)
    kernel(ptrs, output)
    torch.testing.assert_close(output.cpu(), values.cpu(), rtol=0, atol=0)


@T.prim_func
def _address_view_kernel(src: T.Tensor((160,), T.float32), dst: T.Tensor((2, 2, 32), T.float32)):
    with T.Kernel(1, threads=128):
        view = T.make_tensor(T.address_of(src[16]), (2, 2, 32), T.float32)
        shared = T.alloc_shared((2, 2, 32), T.float32)
        T.copy(view, shared, prefer_instruction="tma")
        T.copy(shared, dst, prefer_instruction="sync")


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_runtime_pointer_address_view():
    kernel = _compile(_address_view_kernel)
    source = kernel.get_kernel_source()
    assert "MUtensorDescriptor" not in source
    assert "tl::tme_load(" in source
    values = torch.arange(160, dtype=torch.float32, device="musa")
    output = torch.empty((2, 2, 32), dtype=torch.float32, device="musa")
    kernel(values, output)
    torch.testing.assert_close(output.flatten().cpu(), values[16:144].cpu(), rtol=0, atol=0)


def _noncontiguous_copy_kernel(direction):
    @T.prim_func
    def kernel(ptrs: T.Tensor((1,), T.ptr), data: T.Tensor((2, 16), T.float32)):
        with T.Kernel(1, threads=128):
            view = T.make_tensor(ptrs[0], (8, 32), T.float32)
            shared = T.alloc_shared((2, 16), T.float32)
            if direction == "load":
                T.copy(view[2:4, :16], shared)
                T.copy(shared, data, prefer_instruction="sync")
            else:
                T.copy(data, shared, prefer_instruction="sync")
                T.copy(shared, view[2:4, :16])

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("direction", ["load", "store"])
def test_mp31_tme_runtime_pointer_noncontiguous_copy_fallback(direction):
    kernel = _compile(_noncontiguous_copy_kernel(direction))
    source = kernel.get_kernel_source()
    assert "MUtensorDescriptor" not in source
    assert "tl::tme_load(" not in source and "tl::tme_store(" not in source
    values = torch.arange(256, dtype=torch.float32, device="musa").reshape(8, 32)
    ptrs = torch.tensor([values.data_ptr()], dtype=torch.int64, device="musa")
    data = torch.zeros((2, 16), dtype=torch.float32, device="musa")
    expected = values.clone()
    kernel(ptrs, data)
    torch.musa.synchronize()
    if direction == "load":
        torch.testing.assert_close(data.cpu(), values[2:4, :16].cpu(), rtol=0, atol=0)
    else:
        expected[2:4, :16] = 0
        torch.testing.assert_close(values.cpu(), expected.cpu(), rtol=0, atol=0)
