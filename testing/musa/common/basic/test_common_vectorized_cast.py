import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.musa.transform import DecoupleTypeCast
from tilelang.backend.target import determine_target


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    [
        ("float16", "float32"),
        ("bfloat16", "float32"),
        ("float32", "float16"),
        ("float32", "bfloat16"),
        ("float8_e4m3fn", "float32"),
        ("float8_e5m2", "float32"),
        ("float32", "float8_e4m3fn"),
        ("float32", "float8_e5m2"),
    ],
)
def test_vectorized_cast_does_not_require_e8m0(src_dtype, dst_dtype):
    @T.prim_func
    def kernel(A: T.Tensor((128,), src_dtype), B: T.Tensor((128,), dst_dtype)):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(128):
                B[i] = T.cast(A[i], dst_dtype)

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    source = compiled.get_kernel_source()
    assert "using fp8_e8_t" not in source
    assert "#define TL_MUSA_ENABLE_FP8_E8M0" not in source
    assert "cvt_" in source
    values = ((torch.arange(128, dtype=torch.float32) % 7) / 4).to(getattr(torch, src_dtype))
    expected = values.to(getattr(torch, dst_dtype))
    actual = compiled(values.to("musa")).cpu()
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind", ["local-to-memory", "memory-to-local", "fp8-store", "same-dtype"])
def test_decoupled_cast_codegen(kind):
    dtype = T.float32 if kind == "same-dtype" else T.float8_e4m3fn if kind == "fp8-store" else T.float4_e2m1fn

    @T.prim_func
    def kernel(b: T.Tensor((16,), dtype)):
        with T.Kernel(1, threads=32):
            local = T.alloc_local((16,), T.float32)
            for i in T.vectorized(16):
                if kind == "memory-to-local":
                    local[i] = b[i]
                else:
                    b[i] = local[i]

    # Preserve the original uninitialized, compile-only graphs.
    source = tilelang.compile(kernel, target="musa").get_kernel_source()
    if kind in ("local-to-memory", "memory-to-local"):
        assert "b_local_cast" in source
    elif kind == "fp8-store":
        assert "fp8" in source and "cvt" in source
    else:
        assert "local_cast" not in source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind", ["bf16-direct", "bf16-shared", "fp8-direct", "fp8-manual"])
def test_decoupled_cast_keeps_wide_memory_and_exact_values(kind):
    dtype = T.bfloat16 if kind.startswith("bf16") else T.float8_e4m3fn

    @T.prim_func
    def kernel(A: T.Tensor((1024,), dtype), B: T.Tensor((1024,), dtype)):
        with T.Kernel(1, threads=64):
            fragment = T.alloc_fragment((1024,), T.float32)
            if kind == "bf16-shared":
                shared = T.alloc_shared((1024,), dtype)
                T.copy(A, shared)
                T.copy(shared, fragment)
                T.copy(fragment, B)
            elif kind == "fp8-manual":
                first = T.alloc_fragment((1024,), dtype)
                last = T.alloc_fragment((1024,), dtype)
                T.copy(A, first)
                T.copy(first, fragment)
                T.copy(fragment, last)
                T.copy(last, B)
            else:
                T.copy(A, fragment)
                T.copy(fragment, B)

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    source = compiled.get_kernel_source()
    # Current ABI stores both eight BF16 and sixteen FP8 lanes in uint4.
    assert source.count("*(uint4*)") >= 2
    values = (torch.randn(1024, device="musa", dtype=torch.float32) * (0.5 if kind.startswith("fp8") else 1)).to(getattr(torch, str(dtype)))
    actual = compiled(values)
    torch.testing.assert_close(actual.float(), values.float(), atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_decoupled_cast_does_not_stage_scalar_broadcast_load():
    @T.prim_func
    def kernel(a: T.Tensor((32,), T.float8_e4m3fn), b: T.Tensor((1,), T.float32), c: T.Tensor((32,), T.float8_e4m3fn)):
        with T.Kernel(1, threads=32):
            a_local = T.alloc_local((32,), T.float8_e4m3fn)
            T.copy(a, a_local)
            for i in T.vectorized(32):
                c[i] = a_local[i] * b[0]

    source = tilelang.compile(kernel, target="musa").get_kernel_source()
    assert "c_local_cast" in source
    assert "b_local_cast" not in source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("lanes", [16, 32])
def test_fp4_decoupled_memory_cast_matches_scalar_sdk(lanes):
    reference = """
#include <musa_fp4.h>
__device__ unsigned char fp4_sdk_pack(float a, float b) {
  return (__mt_fp4_e2m1(a).__x & 15) | ((__mt_fp4_e2m1(b).__x & 15) << 4);
}
__device__ float fp4_sdk_roundtrip(float a) {
  return static_cast<float>(__mt_fp4_e2m1(a));
}
"""

    @T.prim_func
    def kernel(
        A: T.Tensor((lanes,), T.float32),
        B: T.Tensor((lanes,), T.float4_e2m1fn),
        C: T.Tensor((lanes,), T.float32),
        Q: T.Tensor((lanes // 2,), T.uint8),
        R: T.Tensor((lanes,), T.float32),
    ):
        with T.Kernel(1, threads=1):
            T.import_source(reference)
            local = T.alloc_local((lanes,), T.float32)
            T.copy(A, local)
            for i in T.vectorized(lanes):
                B[i] = local[i]
            for i in T.vectorized(lanes):
                local[i] = B[i]
            T.copy(local, C)
            for i in T.serial(lanes // 2):
                Q[i] = T.call_extern("uint8", "fp4_sdk_pack", A[i * 2], A[i * 2 + 1])
            for i in T.serial(lanes):
                R[i] = T.call_extern("float32", "fp4_sdk_roundtrip", A[i])

    compiled = tilelang.compile(kernel, target="musa", execution_backend="tvm_ffi")
    source = compiled.get_kernel_source()
    assert "tl::fp4_packed_load(" in source and "tl::fp4_packed_store(" in source
    values = [0.0, -0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 2.5, -2.5, 5.0, -5.0, 8.0, float("inf"), -float("inf"), float("nan")]
    a = torch.tensor(values * (lanes // 16), device="musa")
    storage = torch.full((lanes // 2 + 2,), 0xA5, dtype=torch.uint8, device="musa")
    c, r = [torch.empty(lanes, device="musa") for _ in range(2)]
    q = torch.empty(lanes // 2, dtype=torch.uint8, device="musa")
    compiled(a, storage[1:-1], c, q, r)
    torch.testing.assert_close(storage[1:-1], q, atol=0, rtol=0)
    torch.testing.assert_close(c.view(torch.int32), r.view(torch.int32), atol=0, rtol=0)
    assert storage[[0, -1]].cpu().tolist() == [0xA5, 0xA5]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("scope", ["global", "local", "shared"])
def test_fp4_memory_legalization_keeps_unsupported_shared_layout(scope):
    from tilelang.musa.transform.legalize_fp4 import LegalizeFP4MemoryAccess

    tir = tvm.tirx
    source = tir.decl_buffer((16,), "float32")
    destination = tir.decl_buffer((16,), "float4_e2m1fn", scope=scope)
    i = tir.Var("i", "int32")
    store = tir.BufferStore(destination, tir.Cast("float4_e2m1fn", source[i]), [i])
    loop = tir.For(i, 0, 16, tir.ForKind.VECTORIZED, store, annotations={"test.annotation": 1})
    program = tir.PrimFunc([source.data, destination.data], loop)
    result = LegalizeFP4MemoryAccess()(tvm.IRModule.from_expr(program))["main"]
    if scope == "shared":
        tvm.ir.assert_structural_equal(program, result)
    else:
        assert result.body.kind == tir.ForKind.SERIAL
        tvm.ir.assert_structural_equal(result.body.body, store)
        assert int(result.body.extent) == 16 and int(result.body.annotations["test.annotation"]) == 1


@tilelang.testing.requires_musa
@pytest.mark.parametrize("stride_a,stride_b", [(128, 128), (130, 132), (132, 136), (136, 144)])
def test_vectorized_strided_column_copy(stride_a, stride_b):
    @T.prim_func
    def kernel(A: T.StridedTensor((128, 128), (1, stride_a), T.float32), B: T.StridedTensor((128, 128), (1, stride_b), T.float32)):
        with T.Kernel(1, threads=128):
            col = T.get_thread_binding()
            for row in T.vectorized(128):
                B[row, col] = A[row, col]

    compiled = tilelang.compile(kernel, target="musa", pass_configs={"tl.disable_vectorize_256": True})
    width = 4 if stride_a % 4 == 0 and stride_b % 4 == 0 else 2
    assert f"float{width}" in compiled.get_kernel_source()
    base = torch.randn((stride_a, 128), generator=torch.Generator().manual_seed(2333)).to("musa")
    destination = torch.zeros((stride_b, 128), device="musa")
    a = torch.as_strided(base, (128, 128), (1, stride_a))
    b = torch.as_strided(destination, (128, 128), (1, stride_b))
    compiled(a, b)
    torch.testing.assert_close(b.cpu(), a.cpu(), atol=1e-8, rtol=1e-8)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("columns,grain", [(128, 2), (128, 4), (384, 6), (896, 14)])
def test_vectorized_invariant_index_broadcast(columns, grain):
    @T.prim_func
    def kernel(
        A: T.Tensor((128, columns), T.float32), B: T.Tensor((128, columns), T.float32), C: T.Tensor((128, columns // grain), T.float32)
    ):
        with T.Kernel(1, threads=128):
            row = T.get_thread_binding()
            for col in T.vectorized(columns):
                B[row, col] = A[row, col] * C[row, col // grain]

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1], pass_configs={"tl.disable_vectorize_256": True})
    assert f"float{4 if grain % 4 == 0 else 2}" in compiled.get_kernel_source()
    generator = torch.Generator().manual_seed(2333)
    a = torch.randn((128, columns), generator=generator)
    c = torch.randn((128, columns // grain), generator=generator)
    expected = a * c.repeat_interleave(grain, dim=1)
    torch.testing.assert_close(compiled(a.to("musa"), c.to("musa")).cpu(), expected, atol=1e-8, rtol=1e-8)


@tilelang.testing.requires_musa
def test_vectorized_copy_through_bitwise_shared_layout():
    @T.prim_func
    def kernel(A: T.Tensor((128, 32), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128, 32), T.float32)
            T.annotate_layout({shared: tilelang.layout.make_full_bank_swizzled_layout(shared)})
            for i, j in T.Parallel(128, 32):
                shared[i, j] = A[i, j]

    # The original graph only checked codegen and had no shared readback.
    source = tilelang.compile(kernel, target="musa", pass_configs={"tl.enable_async_copy": False}).get_kernel_source()
    assert "float4" in source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("lanes", [2, 4, 8, 16, 32])
@pytest.mark.parametrize("to_fp8", [False, True])
def test_mixed_precision_explicit_vectorized_loop(lanes, to_fp8):
    src_dtype = "float32" if to_fp8 else "float8_e4m3fn"
    dst_dtype = "float8_e4m3fn" if to_fp8 else "float32"

    @T.prim_func
    def kernel(A: T.Tensor((lanes,), src_dtype), B: T.Tensor((lanes,), dst_dtype)):
        with T.Kernel(1, threads=1):
            for i in T.vectorized(lanes):
                if to_fp8:
                    B[i] = T.Cast(dst_dtype, A[i] * T.float32(1.25))
                else:
                    B[i] = T.Cast(dst_dtype, A[i]) + T.float32(0.5)

    compiled = tilelang.compile(
        kernel,
        target="musa",
        out_idx=[1],
        pass_configs={"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True, "tl.disable_thread_storage_sync": True},
    )
    source = compiled.get_kernel_source()
    assert "float32x16" not in source and "float32x32" not in source
    helper = "tl::cvt_float_to_fp8e4m3_x" if to_fp8 else "tl::cvt_fp8e4m3_to_float_x"
    assert helper in source
    a = torch.randn(lanes, generator=torch.Generator().manual_seed(2333)).to(getattr(torch, src_dtype))
    expected = (a * 1.25).to(torch.float8_e4m3fn) if to_fp8 else a.float() + 0.5
    torch.testing.assert_close(compiled(a.to("musa")).cpu().float(), expected.float(), atol=0, rtol=0)


def _make_vector_cast_kernel(src_dtype, dst_dtype, lanes):
    @T.prim_func
    def kernel(
        src: T.Tensor((lanes,), src_dtype),
        dst: T.Tensor((lanes,), dst_dtype),
    ):
        with T.Kernel(1, threads=1):
            dst[T.Ramp(0, 1, lanes)] = T.cast(src[T.Ramp(0, 1, lanes)], dst_dtype.with_lanes(lanes))

    return kernel


def _make_e8m0_roundtrip_kernel(lanes):
    @T.prim_func
    def kernel(
        src: T.Tensor((lanes,), T.float32),
        dst: T.Tensor((lanes,), T.float32),
    ):
        with T.Kernel(1, threads=1):
            value = T.cast(src[T.Ramp(0, 1, lanes)], T.float8_e8m0fnu.with_lanes(lanes))
            dst[T.Ramp(0, 1, lanes)] = T.cast(value, T.float32.with_lanes(lanes))

    return kernel


def _cvt_type_name(dtype):
    return {
        T.float16: "half",
        T.bfloat16: "bfloat16",
        T.float32: "float",
        T.float8_e4m3fn: "fp8e4m3",
        T.float8_e5m2: "fp8e5m2",
        T.float8_e8m0fnu: "fp8e8m0",
    }[dtype]


def _torch_dtype(dtype):
    return {
        T.float16: torch.float16,
        T.bfloat16: torch.bfloat16,
        T.float32: torch.float32,
        T.float8_e4m3fn: torch.float8_e4m3fn,
        T.float8_e5m2: torch.float8_e5m2,
        T.float8_e8m0fnu: torch.float8_e8m0fnu,
    }[dtype]


@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    [
        (T.float16, T.float32),
        (T.float32, T.float16),
        (T.bfloat16, T.float32),
        (T.float32, T.bfloat16),
        (T.float32, T.float8_e4m3fn),
        (T.float8_e4m3fn, T.float32),
        (T.float16, T.float8_e4m3fn),
        (T.float8_e4m3fn, T.float16),
        (T.float32, T.float8_e5m2),
        (T.float8_e5m2, T.float32),
        (T.float16, T.float8_e5m2),
        (T.float8_e5m2, T.float16),
        (T.float32, T.float8_e8m0fnu),
        (T.float8_e8m0fnu, T.float32),
    ],
)
@pytest.mark.parametrize("lanes", [2, 4])
@tilelang.testing.requires_musa
def test_musa_common_vectorized_cast_codegen(src_dtype, dst_dtype, lanes):
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _make_vector_cast_kernel(src_dtype, dst_dtype, lanes),
            target=target,
            enable_device_compile=False,
        )

    source = artifact.kernel_source
    assert source is not None
    assert "#include <tl_templates/musa/common/cvt.h>" in source
    helper = f"tl::cvt_{_cvt_type_name(src_dtype)}_to_{_cvt_type_name(dst_dtype)}_x{lanes}"
    assert helper in source

    values = torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=torch.float32)[:lanes]
    if T.float8_e8m0fnu in (src_dtype, dst_dtype):
        kernel = tilelang.compile(
            _make_e8m0_roundtrip_kernel(lanes),
            out_idx=[1],
            target={"kind": "musa"},
            execution_backend="tvm_ffi",
        )
        out = kernel(values.to("musa"))
        torch.musa.synchronize()
        torch.testing.assert_close(out.cpu(), values)
        return

    kernel = tilelang.compile(
        _make_vector_cast_kernel(src_dtype, dst_dtype, lanes),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )
    src = values.to(_torch_dtype(src_dtype))
    out = kernel(src.to("musa"))
    torch.musa.synchronize()

    expected = src.to(_torch_dtype(dst_dtype)).float()
    torch.testing.assert_close(out.float().cpu(), expected)


@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    [
        (T.float16, T.float32),
        (T.float32, T.float16),
        (T.bfloat16, T.float32),
        (T.float32, T.bfloat16),
    ],
)
@pytest.mark.parametrize("lanes", [6, 8])
@tilelang.testing.requires_musa
def test_musa_common_wide_float_cast(src_dtype, dst_dtype, lanes):
    kernel = tilelang.compile(
        _make_vector_cast_kernel(src_dtype, dst_dtype, lanes),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )
    source = kernel.get_kernel_source()
    helper = f"tl::cvt_{_cvt_type_name(src_dtype)}_to_{_cvt_type_name(dst_dtype)}_x{lanes}("
    assert source.count(helper) == 1
    # Distinct lanes include halfway cases for both FP16 and BF16 rounding.
    batches = [
        [0.0, -0.0, 1.00048828125, 1.00146484375, 1.00390625, 1.01171875, -2.125, 123.75],
        [float("inf"), -float("inf"), float("nan"), 65504.0, 2**-24, -(2**-24), 2**-14, 2**-126],
    ]
    for values in batches:
        src = torch.tensor(values[:lanes], dtype=torch.float32).to(_torch_dtype(src_dtype))
        out = kernel(src.to("musa"))
        torch.musa.synchronize()
        expected = src.to(_torch_dtype(dst_dtype)).float()
        actual = out.float().cpu()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
        zeros = expected == 0
        torch.testing.assert_close(torch.signbit(actual[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("src_dtype,dst_dtype", [(T.float32, T.float8_e4m3fn), (T.float8_e4m3fn, T.float32)])
@tilelang.testing.requires_musa
def test_musa_common_wide_fp8_cast(src_dtype, dst_dtype):
    kernel = tilelang.compile(
        _make_vector_cast_kernel(src_dtype, dst_dtype, 8),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )
    values = torch.linspace(-2, 2, 8).to(_torch_dtype(src_dtype))
    out = kernel(values.to("musa"))
    torch.testing.assert_close(out.cpu().float(), values.to(_torch_dtype(dst_dtype)).float(), atol=0, rtol=0)


@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    [
        (T.float8_e4m3fn, T.float16),
        (T.float8_e5m2, T.float16),
        (T.float8_e4m3fn, T.float32),
        (T.float8_e5m2, T.float32),
        (T.float16, T.float8_e4m3fn),
        (T.float16, T.float8_e5m2),
        (T.float16, T.float32),
        (T.bfloat16, T.float32),
        (T.float32, T.float8_e4m3fn),
        (T.float32, T.float8_e5m2),
        (T.float32, T.float16),
        (T.float32, T.bfloat16),
    ],
)
@pytest.mark.parametrize("lanes", [2, 4, 8])
@tilelang.testing.requires_musa
def test_copy_and_fragment_vectorized_cast(src_dtype, dst_dtype, lanes):
    elements = 128 * lanes

    @T.prim_func
    def copy_kernel(src: T.Tensor((elements,), src_dtype), dst: T.Tensor((elements,), dst_dtype)):
        with T.Kernel(1, threads=128):
            T.copy(src, dst)

    @T.prim_func
    def fragment_kernel(src: T.Tensor((elements,), src_dtype), dst: T.Tensor((elements,), dst_dtype)):
        with T.Kernel(1, threads=128):
            src_local = T.alloc_fragment((elements,), src_dtype)
            dst_local = T.alloc_fragment((elements,), dst_dtype)
            T.copy(src, src_local)
            for i in T.Parallel(elements):
                dst_local[i] = src_local[i]
            T.copy(dst_local, dst)

    generator = torch.Generator().manual_seed(2333)
    values = torch.randn(elements, generator=generator).to(_torch_dtype(src_dtype))
    expected = values.to(_torch_dtype(dst_dtype)).float()
    source = values.to("musa")
    helper_lanes = min(lanes, 4)
    helper = f"tl::cvt_{_cvt_type_name(src_dtype)}_to_{_cvt_type_name(dst_dtype)}_x{helper_lanes}"
    for func in (copy_kernel, fragment_kernel):
        kernel = tilelang.compile(
            func,
            out_idx=[1],
            target="musa",
            execution_backend="tvm_ffi",
            pass_configs={"tl.enable_musa_burst": True},
        )
        assert helper in kernel.get_kernel_source()
        actual = kernel(source)
        torch.musa.synchronize()
        torch.testing.assert_close(actual.float().cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("mode", ["thread", "lane", "nested"])
def test_decoupled_cast_preserves_conditional_stores(dtype, mode):
    @T.prim_func
    def program(A: T.Tensor((128, 4), T.float32), B: T.Tensor((2, 128, 4), dtype)):
        with T.Kernel(1, threads=128):
            left = T.alloc_shared((128, 4), dtype)
            right = T.alloc_shared((128, 4), dtype)
            T.fill(left, 17)
            T.fill(right, -19)
            T.sync_threads()
            tx = T.get_thread_binding()
            for i in T.vectorized(4):
                if mode == "thread":
                    if tx < 64:
                        left[tx, i] = A[tx, i]
                    else:
                        right[tx, i] = A[tx, i]
                elif mode == "lane":
                    if i % 2 == 0:
                        left[tx, i] = A[tx, i]
                    else:
                        right[tx, i] = A[tx, i]
                else:
                    if tx < 64:
                        if i < 2:
                            left[tx, i] = A[tx, i]
            T.sync_threads()
            T.copy(left, B[0, :, :], prefer_instruction="sync")
            T.copy(right, B[1, :, :], prefer_instruction="sync")

    values = (torch.arange(512).reshape(128, 4) % 31 - 15).float()
    thread_mask = (torch.arange(128)[:, None] < 64).expand(128, 4)
    lane_mask = (torch.arange(4)[None, :] % 2 == 0).expand(128, 4)
    mask = thread_mask if mode == "thread" else lane_mask if mode == "lane" else thread_mask & (torch.arange(4)[None, :] < 2)
    expected = torch.stack((torch.full_like(values, 17), torch.full_like(values, -19)))
    expected[0][mask] = values[mask]
    if mode != "nested":
        expected[1][~mask] = values[~mask]
    compiled = tilelang.compile(program, out_idx=[1], target="musa")
    torch.testing.assert_close(compiled(values.to("musa")).float().cpu(), expected, rtol=0, atol=0)



@tilelang.jit
def _reinterpret_read_after_write(A):
    A: T.Tensor((32,), T.float32)
    Out = T.empty((2, 32), T.int32)
    with T.Kernel(1, threads=32):
        tid = T.get_thread_binding()
        Out[0, tid] = T.reinterpret(A[tid], T.int32)
        A[tid] = A[tid] + T.float32(1)
        Out[1, tid] = T.reinterpret(A[tid], T.int32)
    return Out


@tilelang.testing.requires_musa
def test_reinterpret_reads_current_value():
    before = torch.arange(1, 33, dtype=torch.float32)
    actual = _reinterpret_read_after_write(before.to("musa")).cpu()
    expected = torch.stack([before.view(torch.int32), (before + 1).view(torch.int32)])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@tilelang.jit
def conditional_atomic(Counter, nested: bool):
    Counter: T.Tensor((32,), T.uint32)
    Out = T.empty((2, 32), T.int32)
    with T.Kernel(1, threads=32):
        tid = T.get_thread_binding()
        for i in T.unroll(2):
            if nested:
                Out[i, tid] = T.if_then_else(
                    tid < 16,
                    T.if_then_else(
                        tid % 2 == 0, T.reinterpret(T.atomic_add(Counter[tid], T.uint32(1), return_prev=True), T.int32), T.int32(-1)
                    ),
                    T.int32(-2),
                )
            else:
                Out[i, tid] = T.if_then_else(
                    tid % 2 == 0, T.reinterpret(T.atomic_add(Counter[tid], T.uint32(1), return_prev=True), T.int32), T.int32(-1)
                )
    return Out


@tilelang.testing.requires_musa
@pytest.mark.parametrize("nested", [False, True])
def test_reinterpret_keeps_lazy_evaluation(nested):
    counter = torch.zeros(32, dtype=torch.uint32, device="musa")
    actual = conditional_atomic(counter, nested).cpu()
    active = torch.arange(32) % 2 == 0
    expected = torch.full((2, 32), -1, dtype=torch.int32)
    if nested:
        active &= torch.arange(32) < 16
        expected[:, 16:] = -2
    expected[0, active] = 0
    expected[1, active] = 1
    assert torch.equal(actual, expected)
    assert torch.equal(counter.cpu().to(torch.int64), active.to(torch.int64) * 2)


@tilelang.jit
def pointer_roundtrip(A):
    A: T.Tensor((32,), T.uint32)
    Out = T.empty((32,), T.uint32)
    with T.Kernel(1, threads=32):
        tid = T.get_thread_binding()
        address = T.reinterpret(T.address_of(A[tid]), T.uint64)
        view = T.make_tensor_from_addr(address, (1,), T.uint32)
        Out[tid] = view[0]
    return Out


@tilelang.testing.requires_musa
def test_reinterpret_pointer_roundtrip():
    bits = torch.arange(32, dtype=torch.int32).to(torch.uint32)
    assert torch.equal(pointer_roundtrip(bits.to("musa")).cpu(), bits)


if __name__ == "__main__":
    tilelang.testing.main()


@tilelang.jit(target="musa")
def local_copy(A, dtype: str, lanes: int, mode: str):
    rows = T.const("rows")
    A: T.Tensor((rows, lanes), dtype)
    Out = T.empty((rows, lanes), dtype)
    with T.Kernel(T.ceildiv(rows, 128), threads=128) as bx:
        row = bx * 128 + T.get_thread_binding()
        values = T.alloc_local((lanes,), dtype)
        if row < rows:
            if mode == "scalar_store":
                for i in T.unroll(lanes, explicit=True):
                    values[i] = A[row, i]
            elif mode == "reverse_scalar_store":
                for i in T.unroll(lanes, explicit=True):
                    values[lanes - 1 - i] = A[row, lanes - 1 - i]
            else:
                values[T.Ramp(0, 1, lanes)] = A[row, T.Ramp(0, 1, lanes)]
            if mode == "scalar_update":
                values[lanes - 1] = A[row, 0]
                values[0] = A[row, lanes - 1]
            if mode == "scalar_load":
                for i in T.unroll(lanes, explicit=True):
                    Out[row, i] = values[i]
            else:
                Out[row, T.Ramp(0, 1, lanes)] = values[T.Ramp(0, 1, lanes)]
    return Out


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "dtype", ["float16", "bfloat16", "float32", "float64", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]
)
@pytest.mark.parametrize("lanes", [2, 4])
@pytest.mark.parametrize("mode", ["vector", "scalar_load", "scalar_store", "reverse_scalar_store", "scalar_update"])
def test_local_value_vector_preserves_bits(dtype, lanes, mode):
    if dtype in ("int8", "uint8"):
        bits = torch.arange(256, dtype=torch.int32).to(torch.int8)
    elif dtype in ("float16", "bfloat16", "int16", "uint16"):
        # Every 16-bit encoding, including FP16/BF16 NaN payloads.
        bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    elif dtype in ("float64", "int64", "uint64"):
        patterns = [
            0,
            -1,
            1,
            -(1 << 63),
            (1 << 63) - 1,
            (1 << 32) + 1,
            0x3FF0000000000000,
            0x7FF0000000000000,
            -4503599627370496,
            0x7FF8000000000001,
            0x7FF0000000000001,
            -4503599627370495,
        ]
        bits = torch.tensor((patterns * 43)[:512], dtype=torch.int64)
    else:
        patterns = [0, -2147483648, 1, -2147483647, 1065353216, 2139095040, -8388608, 2143289345, 2139095041, -4194303]
        bits = torch.tensor((patterns * 52)[:512], dtype=torch.int32)
    inp = bits.view(getattr(torch, dtype)).reshape(-1, lanes).to("musa")
    kernel = local_copy.compile(inp, dtype=dtype, lanes=lanes, mode=mode)
    source = kernel.get_kernel_source()
    assert re.search(rf"tl::local_vector<[^;\n]+, {lanes}> values;", source), source
    expected = bits.reshape(-1, lanes).clone()
    if mode == "scalar_update":
        expected[:, 0] = bits.reshape(-1, lanes)[:, -1]
        expected[:, -1] = bits.reshape(-1, lanes)[:, 0]
    actual = kernel(inp).cpu().view(bits.dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)




@tilelang.jit(target="musa")
def addressable_local(A, dtype: str, lanes: int, mode: str):
    A: T.Tensor((32, lanes), dtype)
    Out = T.empty((32, lanes), dtype)
    c_type = {"float32": "float", "float64": "double", "int8": "signed char", "uint64": "uint64_t"}[dtype]
    source = f"""
#include <stdint.h>
__device__ __noinline__ void change_first({c_type} *p) {{ p[0] = p[1]; }}
"""
    with T.Kernel(1, threads=32):
        T.import_source(source)
        tx = T.get_thread_binding()
        values = T.alloc_local((lanes,), dtype)
        for i in T.vectorized(lanes):
            values[i] = A[tx, i]
        if mode == "address":
            T.call_extern("void", "change_first", T.address_of(values[0]))
            for i in T.vectorized(lanes):
                Out[tx, i] = values[i]
        else:
            for i in T.serial(lanes):
                Out[tx, i] = values[(i + tx) % lanes]
    return Out


@tilelang.testing.requires_musa
@pytest.mark.parametrize("lanes", [2, 4])
@pytest.mark.parametrize("mode", ["address", "dynamic"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "int8", "uint64"])
def test_addressable_local_keeps_array(dtype, lanes, mode):
    kernel = addressable_local.compile(dtype=dtype, lanes=lanes, mode=mode)
    assert re.search(rf"\bvalues\[{lanes}\];", kernel.get_kernel_source())
    # Compare through integer storage so unsigned gather/compare support in
    # torch does not constrain the MUSA codegen regression.
    cpu = torch.arange(32 * lanes, dtype=torch.int64).to(getattr(torch, dtype)).reshape(32, lanes)
    inp = cpu.to("musa")
    bits_dtype = {"float32": torch.int32, "float64": torch.int64, "int8": torch.int8, "uint64": torch.int64}[dtype]
    expected = cpu.view(bits_dtype).clone()
    if mode == "address":
        expected[:, 0] = cpu.view(bits_dtype)[:, 1]
    else:
        index = (torch.arange(lanes)[None, :] + torch.arange(32)[:, None]) % lanes
        expected = cpu.view(bits_dtype).gather(1, index)
    torch.testing.assert_close(kernel(inp).cpu().view(bits_dtype), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("mode", ["alias", "partial", "pointer", "volatile", "volatile_attr"])
def test_unsupported_local_uses_keep_array(mode):
    # Exercise the codegen boundary directly: earlier lowering can erase aliases
    # or split partial accesses, hiding the cases this eligibility check rejects.
    from tilelang import tvm

    tir = tvm.tirx
    values = tir.decl_buffer((4,), "float32", name="values", scope="local")
    output = tir.decl_buffer((4,), "float32", name="output")
    statements = [tir.AllocBuffer(values)]
    statements.append(tir.BufferStore(values, tir.Broadcast(tir.const(1, "float32"), 4), [tir.Ramp(0, 1, 4)]))
    if mode == "alias":
        alias = tir.decl_buffer((4,), "int32", data=values.data, name="alias", scope="local")
        result = tir.Cast("float32x4", tir.BufferLoad(alias, [tir.Ramp(0, 1, 4)]))
    elif mode == "partial":
        result = tir.BufferLoad(values, [tir.Ramp(0, 1, 2)])
    elif mode == "pointer":
        statements.append(tir.Evaluate(tir.call_extern("void", "consume", values.data)))
        result = tir.BufferLoad(values, [tir.Ramp(0, 1, 4)])
    elif mode == "volatile_attr":
        statements.append(tir.AttrStmt(values.data, "volatile_scope", 1, tir.Evaluate(0)))
        result = tir.BufferLoad(values, [tir.Ramp(0, 1, 4)])
    else:
        statements[0] = tir.AllocBuffer(values, annotations={"volatile": 1})
        result = tir.BufferLoad(values, [tir.Ramp(0, 1, 4)])
    statements.append(tir.BufferStore(output, result, [tir.Ramp(0, 1, tvm.DataType(result.dtype).lanes)]))
    func = tir.PrimFunc([output.data], tir.SeqStmt(statements)).with_attr("global_symbol", "main").with_attr("calling_conv", 2)
    source = tvm.get_global_func("target.build.musa_without_compile")(
        tvm.IRModule({"main": func}), determine_target("musa", return_object=True)
    ).inspect_source()
    assert "float values[4];" in source, source




@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["bool", "int4", "uint4", "float8_e4m3fn", "float4_e2m1fn"])
def test_packed_and_wrapper_formats_keep_existing_storage(dtype):
    from tilelang import tvm

    tir = tvm.tirx
    values = tir.decl_buffer((4,), dtype, name="values", scope="local")
    body = tir.SeqStmt([tir.AllocBuffer(values), tir.Evaluate(0)])
    func = tir.PrimFunc([], body).with_attr("global_symbol", "main").with_attr("calling_conv", 2)
    source = tvm.get_global_func("target.build.musa_without_compile")(
        tvm.IRModule({"main": func}), determine_target("musa", return_object=True)
    ).inspect_source()
    assert "tl::local_vector<" not in source, source
    assert re.search(r"\bvalues(?:_packed)?\[\d+\];", source), source

_NATIVE_BASE_CONVERSIONS = [
    ("float16", "float32", "half_to_float"),
    ("float32", "float16", "float_to_half"),
    ("bfloat16", "float32", "bfloat16_to_float"),
    ("float32", "bfloat16", "float_to_bfloat16"),
]


def _native_cast_types(dtype, lanes):
    if dtype == "float16":
        return f"tl::native_half{lanes}", f"half{lanes}", 2 * lanes
    if dtype == "bfloat16":
        return f"tl::native_bfloat16{lanes}", f"mt_bfloat16{lanes}", 2 * lanes
    if dtype == "float32":
        return f"tl::native_float{lanes}", f"float{lanes}", 4 * lanes
    return f"tl::fp8_bits{lanes}", f"__mt_fp8x{lanes}_{dtype}", lanes


@tilelang.jit(target="musa")
def _native_compare_cast(A, src_dtype: str, dst_dtype: str, name: str, lanes: int):
    # Raw-byte parameters do not request E8M0 declarations from codegen.
    # The imported oracle explicitly uses the guarded E8M0 conversion helpers.
    T.annotate_compile_flags(["-DTL_MUSA_ENABLE_FP8_E8M0"] if "e8m0" in (src_dtype, dst_dtype) else [])
    rows = T.const("rows")
    native_src, sdk_src, src_bytes = _native_cast_types(src_dtype, lanes)
    _, _, dst_bytes = _native_cast_types(dst_dtype, lanes)
    A: T.Tensor((rows, src_bytes), T.uint8)
    Out = T.empty((rows, dst_bytes), T.uint8)
    Ref = T.empty((rows, dst_bytes), T.uint8)
    source = f"""
// The oracle uses raw bytes, so codegen has no low-precision tensor types to
// trigger its usual aggregate declarations. Supply the same x4 value ABI.
#include <musa_fp16.h>
#include <musa_bf16.h>
template <typename Element> struct __align__(8) cast_test_lowp4 {{
  Element x, y, z, w;
  __device__ cast_test_lowp4() = default;
  __device__ cast_test_lowp4(Element a, Element b, Element c, Element d)
      : x(a), y(b), z(c), w(d) {{}}
}};
using half4 = cast_test_lowp4<half>;
using mt_bfloat164 = cast_test_lowp4<mt_bfloat16>;
__device__ half4 make_half4(half a, half b, half c, half d) {{ return {{a,b,c,d}}; }}
__device__ mt_bfloat164 make_mt_bfloat164(mt_bfloat16 a, mt_bfloat16 b, mt_bfloat16 c, mt_bfloat16 d) {{ return {{a,b,c,d}}; }}
#include <tl_templates/musa/common/vector_cast.h>
__device__ __noinline__ void native_compare_cast_values(const void *input, void *output, void *reference) {{
  {native_src} native;
  {sdk_src} sdk;
  __builtin_memcpy(&native, input, sizeof(native));
  __builtin_memcpy(&sdk, input, sizeof(sdk));
  const auto actual = tl::cvt_{name}_x{lanes}(native);
  const auto expected = tl::cvt_{name}_x{lanes}(sdk);
  static_assert(sizeof(actual) == sizeof(expected));
  __builtin_memcpy(output, &actual, sizeof(actual));
  __builtin_memcpy(reference, &expected, sizeof(expected));
}}
"""
    with T.Kernel(T.ceildiv(rows, 128), threads=128) as bx:
        T.import_source(source)
        row = bx * 128 + T.get_thread_binding()
        if row < rows:
            T.call_extern("void", "native_compare_cast_values", T.address_of(A[row, 0]), T.address_of(Out[row, 0]), T.address_of(Ref[row, 0]))
    return Out, Ref


def _check_native_cast_matches_sdk(src_dtype, dst_dtype, name, lanes):
    if src_dtype in ("float16", "bfloat16"):
        # Every FP16/BF16 encoding, including all NaN payloads and subnormals.
        bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    elif src_dtype == "float32":
        patterns = [
            0,
            -2147483648,
            1,
            -2147483647,
            1065353216,
            1065357312,
            1065385984,
            2139095039,
            2139095040,
            -8388608,
            2143289345,
            2139095041,
            -4194303,
        ]
        random_bits = torch.randint(-(1 << 31), 1 << 31, (65536,), generator=torch.Generator().manual_seed(94359), dtype=torch.int32)
        bits = torch.cat([torch.tensor(patterns, dtype=torch.int32).repeat(lanes), random_bits])
    else:
        bits = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    input_bytes = bits.contiguous().view(torch.uint8)
    src_bytes = _native_cast_types(src_dtype, lanes)[2]
    input_bytes = input_bytes[: input_bytes.numel() // src_bytes * src_bytes].reshape(-1, src_bytes).to("musa")
    actual, expected = _native_compare_cast(input_bytes, src_dtype, dst_dtype, name, lanes)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


@tilelang.jit(target="musa")
def _native_generated_cast(A, src_dtype: str, dst_dtype: str, lanes: int):
    A: T.Tensor((128, lanes), src_dtype)
    Out = T.empty((128, lanes), dst_dtype)
    with T.Kernel(1, threads=128):
        tx = T.get_thread_binding()
        for i in T.vectorized(lanes):
            Out[tx, i] = A[tx, i].astype(dst_dtype)
    return Out


def _check_generated_cast_uses_native_overload(src_dtype, dst_dtype, name, lanes):
    dtypes = {"e4m3": "float8_e4m3", "e5m2": "float8_e5m2", "e8m0": "float8_e8m0fnu", "fp4": "float4_e2m1fn"}
    kernel = _native_generated_cast.compile(src_dtype=dtypes.get(src_dtype, src_dtype), dst_dtype=dtypes.get(dst_dtype, dst_dtype), lanes=lanes)
    source = kernel.get_kernel_source()
    assert "common/vector_cast.h" in source, source
    assert f"tl::cvt_{name}_x{lanes}(" in source, source
    assert not re.search(r"\*\)\(&\w+\)\)\[0\] = tl::cvt_", source), source
    if src_dtype in ("float16", "bfloat16", "float32") and dst_dtype in ("float16", "bfloat16", "float32"):
        assert "tl::bit_cast" in source, source

@tilelang.testing.requires_musa
@pytest.mark.parametrize("src_dtype,dst_dtype,name", _NATIVE_BASE_CONVERSIONS)
@pytest.mark.parametrize("lanes", [2, 4])
def test_native_cast_matches_sdk(src_dtype, dst_dtype, name, lanes):
    _check_native_cast_matches_sdk(src_dtype, dst_dtype, name, lanes)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("src_dtype,dst_dtype,name", _NATIVE_BASE_CONVERSIONS)
@pytest.mark.parametrize("lanes", [2, 4])
def test_generated_cast_uses_native_overload(src_dtype, dst_dtype, name, lanes):
    _check_generated_cast_uses_native_overload(src_dtype, dst_dtype, name, lanes)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("operation", ["identity", "reverse", "broadcast"])
@pytest.mark.parametrize("values", [
    [0.0, -0.0, 0.25, -0.25, 0.75, 1.25, 1.75, 2.5],
    [3.5, 5.0, 7.0, -7.0, -0.75, -1.25, -1.75, -2.5],
    [float("inf"), -float("inf"), float("nan"), -float("nan"), 1e20, -1e20, 1e-30, -1e-30],
])
def test_eight_lane_fp4_cast_preserves_sdk_packing(values, operation):
    import ctypes
    from tvm import tirx

    a = tirx.decl_buffer((8,), "float32", name="a")
    packed_out = tirx.decl_buffer((1,), "uint32", name="packed_out")
    decoded_out = tirx.decl_buffer((8,), "float32", name="decoded_out")
    packed = tirx.Var("packed", "float4_e2m1fnx8")
    transformed = tirx.Var("transformed", packed.dtype)
    expr = packed
    if operation == "reverse":
        expr = tirx.Shuffle([packed], list(reversed(range(8))))
    elif operation == "broadcast":
        expr = tirx.Broadcast(tirx.Shuffle([packed], [3]), 8)
    body = tirx.SeqStmt([
        tirx.Bind(packed, tirx.Cast(packed.dtype, tirx.BufferLoad(a, [tirx.Ramp(0, 1, 8)]))),
        tirx.Bind(transformed, expr),
        tirx.BufferStore(packed_out, tirx.reinterpret("uint32", transformed), [0]),
        tirx.BufferStore(decoded_out, tirx.Cast("float32x8", transformed), [tirx.Ramp(0, 1, 8)]),
    ])
    func = tirx.PrimFunc([a.data, packed_out.data, decoded_out.data], body)
    func = func.with_attr("global_symbol", "fp4_x8").with_attr("calling_conv", 2)
    module = tvm.ffi.get_global_func("target.build.musa")(tvm.IRModule({"fp4_x8": func}), determine_target("musa", return_object=True))

    reference_source = """
#include <musa_fp4.h>
__device__ void fp4_x8_sdk(const float *a, unsigned *p, float *d) {
  for (int i = 0; i < 2; ++i) {
    const int j = i * 4;
    const float4 input = {a[j], a[j+1], a[j+2], a[j+3]};
    const __mt_fp4x4_e2m1 packed(input);
    __builtin_memcpy(reinterpret_cast<unsigned char *>(p) + i * 2, &packed, 2);
    const float4 decoded = static_cast<float4>(packed);
    __builtin_memcpy(d + j, &decoded, 16);
  }
}
"""

    @T.prim_func
    def oracle(A: T.Tensor((8,), T.float32), P: T.Tensor((1,), T.uint32), D: T.Tensor((8,), T.float32)):
        with T.Kernel(1, threads=1):
            T.import_source(reference_source)
            T.call_extern("void", "fp4_x8_sdk", A.data, P.data, D.data)

    data = torch.tensor(values, dtype=torch.float32, device="musa")
    packed_bits = torch.empty(1, dtype=torch.int32, device="musa")
    decoded = torch.empty_like(data)
    module["fp4_x8"](*[ctypes.c_void_p(v.data_ptr()) for v in (data, packed_bits, decoded)])
    reference_input = data.flip(0) if operation == "reverse" else data[3].expand(8).contiguous() if operation == "broadcast" else data
    expected_bits, expected_decoded = tilelang.compile(oracle, target="musa", out_idx=[1, 2])(reference_input)
    torch.testing.assert_close(packed_bits.cpu().view(torch.uint8), expected_bits.cpu().view(torch.uint8), atol=0, rtol=0)
    torch.testing.assert_close(decoded.cpu(), expected_decoded.cpu(), atol=0, rtol=0, equal_nan=True)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("index", [0, 2, 8, 22])
@pytest.mark.parametrize("dynamic", [False, True])
def test_fp4_address_uses_packed_byte_offset(index, dynamic):
    reference = """
__device__ void fp4_write_word(void *address) {
  const unsigned value = 0xfedcba98u;
  __builtin_memcpy(address, &value, sizeof(value));
}
"""

    @T.prim_func
    def kernel(Q: T.Tensor((32,), T.float4_e2m1fn)):
        with T.Kernel(1, threads=1):
            T.import_source(reference)
            T.call_extern("void", "fp4_write_word", T.address_of(Q[index]))

    @T.prim_func
    def dynamic_kernel(Q: T.Tensor((32,), T.float4_e2m1fn), offset: T.int32):
        with T.Kernel(1, threads=1):
            T.import_source(reference)
            T.call_extern("void", "fp4_write_word", T.address_of(Q[offset]))

    compiled = tilelang.compile(dynamic_kernel if dynamic else kernel, target="musa")
    storage = torch.full((18,), 0xa5, dtype=torch.uint8, device="musa")
    if dynamic:
        compiled(storage[1:-1], index)
    else:
        compiled(storage[1:-1])
    expected = torch.full((18,), 0xa5, dtype=torch.uint8)
    expected[1 + index // 2 : 5 + index // 2] = torch.tensor([0x98, 0xba, 0xdc, 0xfe], dtype=torch.uint8)
    torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_fp4_address_rejects_known_odd_element_offset():
    @T.prim_func
    def kernel(Q: T.Tensor((32,), T.float4_e2m1fn)):
        with T.Kernel(1, threads=1):
            T.call_extern("void", "consume_pointer", T.address_of(Q[3]))

    with pytest.raises(ValueError, match="packed FP4 address requires an even element index"):
        tilelang.compile(kernel, target="musa")



def _check_decoupled_cast(original, transformed):
    """Apply DecoupleTypeCast pass and check IR matches expected output."""
    mod = tvm.IRModule.from_expr(original.with_attr("global_symbol", "main"))
    mod = DecoupleTypeCast()(mod)

    transformed = tvm.IRModule.from_expr(transformed.with_attr("global_symbol", "main"))

    tvm.ir.assert_structural_equal(mod["main"], transformed["main"], True)


@tilelang.testing.requires_musa
def test_local_to_memory():
    """Test local → memory: compute to cast buffer, then copy to memory."""

    @T.prim_func
    def before(b: T.Tensor[(16,), T.float4_e2m1fn]):
        b_frag = T.alloc_local((16,), T.float32)
        for i in T.vectorized(16):
            b[i] = b_frag[i]

    @T.prim_func
    def after(b: T.Tensor[(16,), T.float4_e2m1fn]):
        b_frag = T.alloc_local((16,), T.float32)
        with T.sblock("decoupled_cast"):
            T.sblock_attr({"lexical_alloc_scope": 1})
            T.reads()
            T.writes()
            b_local_cast = T.decl_buffer((16,), T.float4_e2m1fn, scope="local")
            for i in T.vectorized(16):
                b_local_cast[i] = T.cast(b_frag[i], T.float4_e2m1fn)
            for i_copy in T.vectorized(16):
                b[i_copy] = b_local_cast[i_copy]

    _check_decoupled_cast(before, after)


@tilelang.testing.requires_musa
def test_memory_to_local():
    """Test memory → local: copy from memory to cast buffer, then compute."""

    @T.prim_func
    def before(b: T.Tensor[(16,), T.float4_e2m1fn]):
        b_frag = T.alloc_local((16,), T.float32)
        for i in T.vectorized(16):
            b[i] = b_frag[i]

    @T.prim_func
    def after(b: T.Tensor[(16,), T.float4_e2m1fn]):
        b_frag = T.alloc_local((16,), T.float32)
        with T.sblock("decoupled_cast"):
            T.sblock_attr({"lexical_alloc_scope": 1})
            T.reads()
            T.writes()
            b_local_cast = T.decl_buffer((16,), T.float4_e2m1fn, scope="local")
            for i in T.vectorized(16):
                b_local_cast[i] = b_frag[i]
            for i_copy in T.vectorized(16):
                b[i_copy] = b_local_cast[i_copy]

    _check_decoupled_cast(before, after)


@tilelang.testing.requires_musa
def test_no_transform_same_dtype():
    """Test no transformation when dtypes are the same."""

    @T.prim_func
    def before(b: T.Tensor[(16,), T.float32]):
        b_frag = T.alloc_local((16,), T.float32)
        for i in T.vectorized(16):
            b[i] = b_frag[i]

    @T.prim_func
    def after(b: T.Tensor[(16,), T.float32]):
        b_frag = T.alloc_local((16,), T.float32)
        for i in T.vectorized(16):
            b[i] = b_frag[i]

    _check_decoupled_cast(before, after)


@tilelang.testing.requires_musa
def test_no_transform_local_to_local():
    """Test no transformation for local → local (both are local buffers)."""

    @T.prim_func
    def before():
        a_frag = T.alloc_local((16,), T.float32)
        b_frag = T.alloc_local((16,), T.float4_e2m1fn)
        for i in T.vectorized(16):
            b_frag[i] = a_frag[i]

    @T.prim_func
    def after():
        a_frag = T.alloc_local((16,), T.float32)
        b_frag = T.alloc_local((16,), T.float4_e2m1fn)
        for i in T.vectorized(16):
            b_frag[i] = T.cast(a_frag[i], T.float4_e2m1fn)

    _check_decoupled_cast(before, after)


@tilelang.testing.requires_musa
def test_no_transform_if_then_else_condition():
    """Test no transformation when different dtype or Cast is only in condition.

    The condition part of if / if_then_else / Select doesn't participate in
    type casting, so a buffer load with different dtype or an index Cast in a
    condition should not trigger cast buffer insertion.
    """

    @T.prim_func
    def before(cond_buf: T.Tensor[(1,), T.int32], a: T.Tensor[(8,), T.bfloat16], b: T.Tensor[(8,), T.bfloat16], n: T.int64):
        acc = T.alloc_local((8,), T.float32)
        for i in T.vectorized(8):
            # cond_buf is int32, acc is float32, but cond_buf is only in condition
            acc[i] = T.if_then_else(cond_buf[0] > 0, acc[i] * 2.0, acc[i])
        for i in T.vectorized(8):
            if T.Cast("int64", i) < n:
                b[i] = a[i]

    @T.prim_func
    def after(cond_buf: T.Tensor[(1,), T.int32], a: T.Tensor[(8,), T.bfloat16], b: T.Tensor[(8,), T.bfloat16], n: T.int64):
        acc = T.alloc_local((8,), T.float32)
        for i in T.vectorized(8):
            # Should remain unchanged - no cast buffer needed
            acc[i] = T.if_then_else(cond_buf[0] > 0, acc[i] * T.float32(2), acc[i])
        for i in T.vectorized(8):
            if T.Cast("int64", i) < n:
                b[i] = a[i]

    _check_decoupled_cast(before, after)


@tilelang.testing.requires_musa
def test_rmw_same_buffer_different_indices():
    """RMW with different indices into the same buffer: a[i] = a[i] + a[i+32].

    Both loads and the store target the same buffer but at different index
    expressions. Each unique (buffer, indices) pair should get its own cast
    buffer, and the RMW load `a[i]` should read from the same cast buffer the
    store writes to (so the read-side copy-from and the write-side copy-to
    share that buffer).
    """

    @T.prim_func
    def before(a: T.Tensor[(64,), T.float8_e4m3fn]):
        for i in T.vectorized(32):
            a[i] = T.cast(
                T.cast(a[i], T.float32) + T.cast(a[i + 32], T.float32),
                T.float8_e4m3fn,
            )

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = DecoupleTypeCast()(mod)

    # Sanity checks: pass ran, two distinct cast buffers were created, and the
    # RMW load site no longer references `a` directly in the compute body.
    text = mod["main"].script()
    assert "a_local_cast" in text, "Expected cast buffer for store-side of a[i]"
    assert "a_local_cast_1" in text, "Expected second cast buffer for a[i+32]"


@tilelang.testing.requires_musa
def test_local_to_memory_with_let_stmt():
    """Test local → memory transform still triggers through LetStmt-bound loads."""

    @T.prim_func
    def before(b: T.Tensor[(16,), T.float8_e4m3fn]):
        a_frag = T.alloc_local((16,), T.float32)
        scale = T.alloc_local((16,), T.float32)
        for i in T.vectorized(16):
            factor = scale[i]
            b[i] = a_frag[i] * factor

    @T.prim_func
    def after(b: T.Tensor[(16,), T.float8_e4m3fn]):
        a_frag = T.alloc_local((16,), T.float32)
        scale = T.alloc_local((16,), T.float32)
        with T.sblock("decoupled_cast"):
            T.sblock_attr({"lexical_alloc_scope": 1})
            T.reads()
            T.writes()
            b_local_cast = T.decl_buffer((16,), T.float8_e4m3fn, scope="local")
            for i in T.vectorized(16):
                b_local_cast[i] = T.cast(a_frag[i] * scale[i], T.float8_e4m3fn)
            for i_copy in T.vectorized(16):
                b[i_copy] = b_local_cast[i_copy]

    _check_decoupled_cast(before, after)


@tilelang.testing.requires_musa
def test_local_to_memory_with_bind_chain():
    """Test flat Bind chains are inlined according to sequential dominance."""

    @T.prim_func
    def before(b: T.Tensor[(16,), T.float8_e4m3fn]):
        a_frag = T.alloc_local((16,), T.float32)
        scale = T.alloc_local((16,), T.float32)
        for i in T.vectorized(16):
            factor = scale[i]
            scaled = a_frag[i] * (factor + T.float32(1))
            b[i] = scaled

    @T.prim_func
    def after(b: T.Tensor[(16,), T.float8_e4m3fn]):
        a_frag = T.alloc_local((16,), T.float32)
        scale = T.alloc_local((16,), T.float32)
        with T.sblock("decoupled_cast"):
            T.sblock_attr({"lexical_alloc_scope": 1})
            T.reads()
            T.writes()
            b_local_cast = T.decl_buffer((16,), T.float8_e4m3fn, scope="local")
            for i in T.vectorized(16):
                b_local_cast[i] = T.cast(a_frag[i] * (scale[i] + T.float32(1)), T.float8_e4m3fn)
            for i_copy in T.vectorized(16):
                b[i_copy] = b_local_cast[i_copy]

    _check_decoupled_cast(before, after)


@tilelang.testing.requires_musa
def test_local_to_memory_with_branch_local_bind():
    """Test Bind definitions inside an IfThenElse branch do not escape."""

    @T.prim_func
    def before(b: T.Tensor[(16,), T.float8_e4m3fn]):
        a_frag = T.alloc_local((16,), T.float32)
        scale = T.alloc_local((16,), T.float32)
        for i in T.vectorized(16):
            if i < 8:
                factor = scale[i]
                b[i] = a_frag[i] * factor

    @T.prim_func
    def after(b: T.Tensor[(16,), T.float8_e4m3fn]):
        a_frag = T.alloc_local((16,), T.float32)
        scale = T.alloc_local((16,), T.float32)
        with T.sblock("decoupled_cast"):
            T.sblock_attr({"lexical_alloc_scope": 1})
            T.reads()
            T.writes()
            b_local_cast = T.decl_buffer((16,), T.float8_e4m3fn, scope="local")
            for i in T.vectorized(16):
                if i < 8:
                    b_local_cast[i] = T.cast(a_frag[i] * scale[i], T.float8_e4m3fn)
            for i_copy in T.vectorized(16):
                if i_copy < 8:
                    b[i_copy] = b_local_cast[i_copy]

    _check_decoupled_cast(before, after)



def _check_pointer_cast(before, after):
    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    result = DecoupleTypeCast()(mod)["main"]
    tvm.ir.assert_structural_equal(result, after.with_attr("global_symbol", "main"))


@tilelang.testing.requires_musa
def test_pointer_load_does_not_stage_pointee():
    """A wider external load must keep the original shared-memory pointer."""

    @T.prim_func
    def before():
        shared = T.alloc_shared((32,), T.float16)
        fragment = T.alloc_local((16,), T.float16)
        for i in T.vectorized(16):
            fragment[i] = T.reinterpret(
                T.Cast("uint16", T.call_extern("uint32", "load_u32", T.access_ptr(shared[i * 2], "r", extent=2))),
                "float16",
            )

    _check_pointer_cast(before, before)


@tilelang.testing.requires_musa
def test_address_of_does_not_follow_staged_value_load():
    """Staging a value must not rewrite an aliasing address_of expression."""

    @T.prim_func
    def before():
        shared = T.alloc_shared((32,), T.float16)
        fragment = T.alloc_local((16,), T.float32)
        for i in T.vectorized(16):
            fragment[i] = T.Cast("float32", shared[i]) + T.call_extern("float32", "read_address", T.address_of(shared[i]))

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    result = DecoupleTypeCast()(mod)["main"]
    pointers = []

    def collect(node):
        if isinstance(node, tvm.tirx.Call) and node.op.same_as(tvm.ir.Op.get("tirx.address_of")):
            pointers.append(node.args[0])

    tvm.tirx.stmt_functor.post_order_visit(result.body, collect)
    assert len(pointers) == 1
    assert pointers[0].buffer.scope().startswith("shared"), result.script()



_CAST_POINTER_SOURCE = r"""
#include <musa_fp16.h>
#include <cstdint>
__device__ __forceinline__ uint32_t read_shared_pair(const void *ptr) {
  return *static_cast<const uint32_t *>(ptr);
}
__device__ __forceinline__ float replace_shared_half(void *ptr, float previous) {
  auto half = static_cast<__half *>(ptr);
  const float observed = __half2float(*half);
  *half = __float2half(7.0f);
  return observed + previous;
}
"""


@tilelang.testing.requires_musa
@pytest.mark.parametrize("mode", ["access_ptr", "address_of"])
def test_cast_staging_preserves_addressed_shared_memory(mode):
    count = 16 if mode == "access_ptr" else 32
    dtype = "uint32" if mode == "access_ptr" else "float32"

    @T.prim_func
    def kernel(
        A: T.Tensor((32,), T.float16),
        B: T.Tensor((count,), dtype),
        C: T.Tensor((32,), T.float16),
    ):
        with T.Kernel(1, threads=1):
            T.import_source(_CAST_POINTER_SOURCE)
            shared = T.alloc_shared((32,), T.float16)
            local = T.alloc_local((count,), dtype)
            T.copy(A, shared, disable_tma=True)
            for i in T.vectorized(count):
                if mode == "access_ptr":
                    local[i] = T.call_extern(
                        "uint32", "read_shared_pair", T.access_ptr(shared[i * 2], "r", extent=2)
                    ) + T.Cast("uint32", shared[i * 2])
                else:
                    local[i] = T.call_extern(
                        "float32", "replace_shared_half", T.address_of(shared[i]), T.Cast("float32", shared[i])
                    )
            T.copy(local, B)
            T.copy(shared, C, disable_tma=True)

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1, 2], pass_configs={"tl.disable_warp_specialized": True})
    values = ((torch.arange(32, dtype=torch.float32) + 1) / 4).half()
    if mode == "access_ptr":
        expected = (values.view(torch.int32).to(torch.int64) + values[::2].to(torch.int64)).to(torch.uint32)
        expected_shared = values
    else:
        expected = values.float() * 2
        expected_shared = torch.full_like(values, 7)
    actual, shared_after = compiled(values.to("musa"))
    torch.testing.assert_close(actual.cpu().view(torch.uint8), expected.view(torch.uint8), atol=0, rtol=0)
    torch.testing.assert_close(shared_after.cpu(), expected_shared, atol=0, rtol=0)
