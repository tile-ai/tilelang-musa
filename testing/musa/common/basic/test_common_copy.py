import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm

_M = 32
_N = 32


@tilelang.testing.requires_musa
def test_annotated_nonzero_safe_value_for_shifted_rows():
    @T.prim_func
    def kernel(A: T.Tensor((1024, 1024), T.float16), B: T.Tensor((1024, 1024), T.float16)):
        with T.Kernel(8, 8, threads=128) as (bx, by):
            shared = T.alloc_shared((128, 128), T.float16)
            T.annotate_safe_value({A: 10})
            for i, j in T.Parallel(128, 128):
                shared[i, j] = A[by * 128 + i - 10, bx * 128 + j]
            for i, j in T.Parallel(128, 128):
                B[by * 128 + i, bx * 128 + j] = shared[i, j]

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1], pass_configs={"tl.disable_warp_specialized": True})
    # Eight FP16 lanes retain the original 128-bit nonzero padding broadcast.
    assert "tl::make_vector<uint4, half>" in compiled.get_kernel_source()
    values = torch.randn((1024, 1024), device="musa", dtype=torch.float16)
    expected = torch.full_like(values, 10)
    expected[10:] = values[:-10]
    torch.testing.assert_close(compiled(values), expected, atol=1e-2, rtol=1e-2)


def _torch_dtype(tilelang_dtype):
    return {
        T.float32: torch.float32,
        T.float16: torch.float16,
        T.bfloat16: torch.bfloat16,
        T.float8_e4m3fn: torch.float8_e4m3fn,
        T.int32: torch.int32,
    }[tilelang_dtype]


def _make_copy_kernel(dtype):
    @T.prim_func
    def kernel(
        src: T.Tensor((_M, _N), dtype),
        dst: T.Tensor((_M, _N), dtype),
    ):
        with T.Kernel(1, threads=128):
            smem = T.alloc_shared((_M, _N), dtype)
            T.copy(src, smem)
            T.copy(smem, dst)

    return kernel


def _copy_prefer_async_kernel(dtype):
    @T.prim_func
    def kernel(
        src: T.Tensor((_M,), dtype),
        dst: T.Tensor((_M,), dtype),
    ):
        with T.Kernel(1, threads=128):
            smem = T.alloc_shared((_M,), dtype)
            T.copy(src, smem, prefer_instruction="cp_async")
            T.copy(smem, dst)

    return kernel


@T.prim_func
def _pipeline_copy_kernel(
    src: T.Tensor((4, _M), T.float32),
    dst: T.Tensor((4, _M), T.float32),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((_M,), T.float32)
        for k in T.Pipelined(4, num_stages=2):
            T.copy(src[k, :], smem)
            T.copy(smem, dst[k, :])


@T.prim_func
def _prefer_async_unsupported_kernel(
    src: T.Tensor((128,), T.float16),
    dst: T.Tensor((128,), T.float16),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((128,), T.float16)
        T.copy(src, smem, prefer_instruction="cp_async")
        T.copy(smem, dst, disable_tma=True)


@T.prim_func
def _pipeline_async_fallback_kernel(
    src: T.Tensor((2, 128), T.float16),
    dst: T.Tensor((2, 128), T.float16),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((128,), T.float16)
        for k in T.Pipelined(2, num_stages=2):
            T.copy(src[k, :], smem, disable_tma=True)
            T.copy(smem, dst[k, :], disable_tma=True)


@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16, T.float8_e4m3fn, T.int32])
@tilelang.testing.requires_musa
def test_musa_copy_codegen(dtype):
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _make_copy_kernel(dtype),
            target=target,
            enable_device_compile=False,
        )

    assert artifact.kernel_source is not None
    assert "__global__" in artifact.kernel_source


@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16, T.float8_e4m3fn, T.int32])
@tilelang.testing.requires_musa
def test_musa_copy_runtime_values(dtype):
    kernel = tilelang.compile(
        _make_copy_kernel(dtype),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    src_cpu = torch.arange(_M * _N, dtype=torch.float32).reshape(_M, _N)
    if dtype is T.float8_e4m3fn:
        src_cpu = (src_cpu % 8).to(torch.float8_e4m3fn)
    else:
        src_cpu = src_cpu.to(_torch_dtype(dtype))
    dst = kernel(src_cpu.to("musa"))
    torch.musa.synchronize()

    torch.testing.assert_close(dst.cpu(), src_cpu, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_musa_copy_prefer_async_codegen_and_runtime():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _copy_prefer_async_kernel(T.float32),
            target=target,
            enable_device_compile=False,
        )

    source = artifact.kernel_source
    assert "tl::cp_async_gs<4>" in source
    assert "tl::cp_async_commit()" in source
    assert "tl::cp_async_wait<0>()" in source

    kernel = tilelang.compile(
        _copy_prefer_async_kernel(T.float32),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )
    src = torch.arange(_M, dtype=torch.float32)
    dst = kernel(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(dst.cpu(), src, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_musa_pipeline_copy_selects_async_codegen():
    target = tvm.target.Target({"kind": "musa"})
    pass_configs = {"tl.disable_warp_specialized": True}
    with target, tvm.transform.PassContext(config=pass_configs):
        artifact = tilelang.lower(
            _pipeline_copy_kernel,
            target=target,
            enable_device_compile=False,
        )

    source = artifact.kernel_source
    assert "tl::cp_async_gs<4>" in source
    assert "tl::cp_async_commit()" in source
    assert "tl::cp_async_wait<0>()" in source

    kernel = tilelang.compile(
        _pipeline_copy_kernel,
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
        pass_configs=pass_configs,
    )
    src = torch.arange(4 * _M, dtype=torch.float32).reshape(4, _M)
    dst = kernel(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(dst.cpu(), src, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_musa_copy_prefer_async_rejects_unsupported_copy():
    target = tvm.target.Target({"kind": "musa"})
    with (
        target,
        pytest.raises(
            tvm.TVMError,
            match='T.copy\\(prefer_instruction="cp_async"\\).*no SIMT fallback',
        ),
    ):
        tilelang.lower(
            _prefer_async_unsupported_kernel,
            target=target,
            enable_device_compile=False,
        )


@tilelang.testing.requires_musa
def test_musa_pipeline_async_falls_back_to_simt():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _pipeline_async_fallback_kernel,
            target=target,
            enable_device_compile=False,
        )
    assert "cp_async_gs" not in artifact.kernel_source

    kernel = tilelang.compile(_pipeline_async_fallback_kernel, out_idx=[1])
    src = torch.randn((2, 128), dtype=torch.float16)
    dst = kernel(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(dst.cpu(), src, atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("manual_store", [False, True])
def test_copy_to_thread_local_buffer(manual_store):
    @tilelang.jit(target="musa", pass_configs={"tl.disable_warp_specialized": True})
    def copy_to_local(scales):
        scales: T.Tensor((4,), T.float32)
        output = T.empty((256,), T.float32)
        with T.Kernel(1, threads=256):
            local = T.alloc_local((4,), T.float32)
            if manual_store:
                # Local indices are per-thread in the current dialect.
                for i in T.serial(4):
                    local[i] = scales[i]
            else:
                T.copy(scales, local)
            tx = T.get_thread_binding()
            output[tx] = local[tx // 64]
        return output

    kernel = copy_to_local.compile()
    source = kernel.get_kernel_source()
    assert not ("if (((int)threadIdx.x) < 4)" in source and "local[((int)threadIdx.x)] = scales[((int)threadIdx.x)]" in source)
    values = torch.tensor([1.0, -2.0, 3.0, -4.0], device="musa")
    torch.testing.assert_close(kernel(values), values.repeat_interleave(64), atol=0, rtol=0)


def _region_copy_kernel(m, n, block_m, block_n, dtype, scalar=False):
    @T.prim_func
    def kernel(A: T.Tensor((m, n), dtype), B: T.Tensor((m, n), dtype)):
        with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=128) as (bx, by):
            if scalar:
                for i, j in T.Parallel(block_m, block_n):
                    T.copy(A[by * block_m + i, bx * block_n + j], B[by * block_m + i, bx * block_n + j])
            else:
                T.copy(
                    A[by * block_m : (by + 1) * block_m, bx * block_n : (bx + 1) * block_n],
                    B[by * block_m : (by + 1) * block_m, bx * block_n : (bx + 1) * block_n],
                )

    return kernel


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "m,n,block_m,block_n,dtype,scalar",
    [
        (1024, 1024, 128, 128, "float16", False),
        (1024, 576, 32, 576, "float16", False),
        (1024, 576, 32, 576, "float32", False),
        (1024, 1024, 128, 128, "float16", True),
    ],
)
def test_region_and_scalar_copy(m, n, block_m, block_n, dtype, scalar):
    kernel = tilelang.compile(
        _region_copy_kernel(m, n, block_m, block_n, dtype, scalar),
        target="musa",
        out_idx=[1],
        pass_configs={"tl.disable_warp_specialized": True},
    )
    values = torch.randn((m, n), dtype=getattr(torch, dtype), device="musa")
    torch.testing.assert_close(kernel(values), values, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa
def test_copy_rejects_region_larger_than_buffer():
    with pytest.raises(ValueError, match="larger than the whole source buffer"):
        _region_copy_kernel(7, 7, 128, 128, "float16")


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dynamic_stride", [False, True])
def test_copy_strided_input(dynamic_stride):
    stride = T.dynamic("stride") if dynamic_stride else 2048

    @T.prim_func
    def kernel(A: T.StridedTensor((1024, 1024), (stride, 1), T.float16), B: T.Tensor((1024, 1024), T.float16)):
        with T.Kernel(8, 8, threads=128) as (bx, by):
            for i, j in T.Parallel(128, 128):
                B[by * 128 + i, bx * 128 + j] = A[by * 128 + i, bx * 128 + j]

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1], pass_configs={"tl.disable_warp_specialized": True})
    values = torch.randn((1024, 2048), dtype=torch.float16, device="musa")[:, :1024]
    torch.testing.assert_close(compiled(values), values, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa
def test_scalar_copy_to_local_index_compiles():
    @T.prim_func
    def kernel(indices: T.Tensor((128,), T.int32), values: T.Tensor((128,), T.float16)):
        with T.Kernel(128, threads=32) as block:
            index = T.alloc_local((1,), T.int32)
            T.copy(indices[block], index[0])
            values[index[0]] += 1

    # This source regression has concurrent writes and is compile-only.
    tilelang.compile(kernel, target="musa", out_idx=[1], pass_configs={"tl.disable_warp_specialized": True})


@tilelang.testing.requires_musa
def test_copy_mismatched_region_extents():
    @T.prim_func
    def kernel(A: T.Tensor((128, 128), T.float16), B: T.Tensor((128, 128), T.float16)):
        with T.Kernel(1, threads=128):
            T.copy(A[:, :2], B[:, :3])

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1], pass_configs={"tl.disable_warp_specialized": True})
    values = torch.randn((128, 128), dtype=torch.float16, device="musa")
    torch.testing.assert_close(compiled(values)[:, :1], values[:, :1], rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa
def test_copy_fp8_e8m0_bits():
    compiled = tilelang.compile(
        _region_copy_kernel(1024, 1024, 128, 128, "float8_e8m0fnu"),
        target="musa",
        out_idx=[1],
    )
    assert "fp8_e8" in compiled.get_kernel_source()
    values = torch.randint(0, 100, (1024, 1024), dtype=torch.int8, device="musa").view(torch.float8_e8m0fnu)
    torch.testing.assert_close(compiled(values).view(torch.int8), values.view(torch.int8), rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("use_copy", [False, True])
@pytest.mark.parametrize("thread_base", [0, 128])
def test_copy_from_masked_thread_range(use_copy, thread_base):
    @T.prim_func
    def kernel(A: T.Tensor((1024, 1024), T.float16), B: T.Tensor((1024, 1024), T.float16)):
        with T.Kernel(8, 8, threads=256) as (bx, by):
            shared = T.alloc_shared((128, 128), T.float16)
            tx = T.get_thread_binding()
            if tx >= thread_base and tx < thread_base + 128:
                if use_copy:
                    T.copy(A[by * 128, bx * 128], shared)
                else:
                    for i, j in T.Parallel(128, 128):
                        shared[i, j] = A[by * 128 + i, bx * 128 + j]
            T.copy(shared, B[by * 128, bx * 128])

    compiled = tilelang.compile(
        kernel, target="musa", out_idx=[1], pass_configs={"tl.disable_warp_specialized": True, "tl.enable_async_copy": False}
    )
    values = torch.randn((1024, 1024), dtype=torch.float16, device="musa")
    torch.testing.assert_close(compiled(values), values, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa
def test_symbolic_copy_region_builds_without_static_extent():
    length = T.dynamic("length", dtype=T.int32)

    @T.prim_func
    def kernel(src: T.Tensor((length,), T.int32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((1024,), T.int32)
            T.copy(src[0:length], shared)

    # This is a frontend construction contract, not an arbitrary-size launch.
    assert isinstance(kernel, tvm.tirx.PrimFunc)
    calls = []

    def visit(node):
        if isinstance(node, tvm.tirx.Call) and isinstance(node.op, tvm.ir.Op) and node.op.name == "tl.tileop.copy":
            calls.append(node)

    tvm.tirx.stmt_functor.post_order_visit(kernel.body, visit)
    assert len(calls) == 1
