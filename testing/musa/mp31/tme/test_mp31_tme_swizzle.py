import math
import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.layout import Layout, make_sqmma_swizzled_layout
from tilelang.musa.layout import make_mp31_sqmma_shared_ab


@pytest.mark.parametrize("k_major", [True, False])
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_tme_swizzle_load(k_major):
    @T.prim_func
    def main(
        A: T.Tensor((64, 128), "float16"),
        C: T.Tensor((64, 128), "float16"),
    ):
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared((64, 128), "float16")
            mbar = T.alloc_barrier(128)
            T.annotate_layout({A_shared: make_mp31_sqmma_shared_ab(A_shared, k_major=k_major)})
            T.tma_copy(A, A_shared, barrier=mbar)
            T.barrier_arrive(mbar)
            T.barrier_wait(mbar, 0)
            T.copy(A_shared, C)

    kernel = tilelang.compile(
        main,
        out_idx=-1,
        target="musa",
        execution_backend="tvm_ffi",
    )
    A = torch.randn((64, 128), dtype=torch.float16, device="musa")
    C = kernel(A)
    torch.testing.assert_close(C, A)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("static_shared", [False, True])
@pytest.mark.parametrize("store", [False, True])
def test_tme_swizzle_small_buffer_bases(static_shared, store):
    scope = "shared" if static_shared else "shared.dyn"

    @T.prim_func
    def main(A: T.Tensor((32, 32), T.float16), B: T.Tensor((32, 32), T.float16), C: T.Tensor((2, 32, 32), T.float16)):
        with T.Kernel(1, threads=128):
            a = T.alloc_shared((32, 32), T.float16, scope=scope)
            b = T.alloc_shared((32, 32), T.float16, scope=scope)
            barrier = T.alloc_barrier(128)
            T.annotate_layout({a: make_mp31_sqmma_shared_ab(a, k_major=True), b: make_mp31_sqmma_shared_ab(b, k_major=True)})
            if store:
                T.copy(A, a, prefer_instruction="sync")
                T.copy(B, b, prefer_instruction="sync")
                T.tma_copy(a, C[0, :, :])
                T.tma_copy(b, C[1, :, :])
                T.tma_store_arrive()
                T.tma_store_wait(0)
            else:
                T.tma_copy(A, a, barrier=barrier)
                T.tma_copy(B, b, barrier=barrier)
                T.barrier_arrive(barrier)
                T.barrier_wait(barrier, 0)
                T.copy(a, C[0, :, :], prefer_instruction="sync")
                T.copy(b, C[1, :, :], prefer_instruction="sync")

    compiled = tilelang.compile(main, out_idx=[2], target="musa", execution_backend="tvm_ffi")
    a = torch.arange(1024, dtype=torch.float32).reshape(32, 32).half().to("musa")
    b = -a - 1
    actual = compiled(a, b)
    torch.musa.synchronize()
    torch.testing.assert_close(actual.cpu(), torch.stack((a.cpu(), b.cpu())), atol=0, rtol=0)


@pytest.mark.parametrize("k_major", [True, False])
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_tme_swizzle_store(k_major):
    @T.prim_func
    def main(
        A: T.Tensor((64, 128), "float16"),
        C: T.Tensor((64, 128), "float16"),
    ):
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared((64, 128), "float16")
            T.annotate_layout({A_shared: make_mp31_sqmma_shared_ab(A_shared, k_major=k_major)})
            T.copy(A, A_shared)
            T.tma_copy(A_shared, C)
            T.tma_store_arrive()
            T.tma_store_wait(0)

    kernel = tilelang.compile(
        main,
        out_idx=-1,
        target="musa",
        execution_backend="tvm_ffi",
    )
    A = torch.randn((64, 128), dtype=torch.float16, device="musa")
    C = kernel(A)
    torch.testing.assert_close(C, A)


PASS_CONFIGS = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
DTYPE_BYTES = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float8_e4m3fn": 1,
    "int8": 1,
    "uint8": 1,
    "int16": 2,
    "int32": 4,
}
# Keep a complete SG16 cycle per matrix while varying rank, row count, and
# row bytes. Singleton and non-power-of-two leading dimensions are intentional.
TILE_CASES = [
    pytest.param((), 16, 256, id="rank2-wide-row"),
    pytest.param((3,), 32, 128, id="rank3-odd-batch"),
    pytest.param((1, 3), 16, 256, id="rank4-singleton"),
    pytest.param((2, 1, 2), 64, 64, id="rank5-narrow-row"),
    pytest.param((2, 1), 32, 256, id="rank4-double-cycle"),
]


def native_granularity(dtype, k_major):
    return 16 if k_major or DTYPE_BYTES[dtype] == 1 else DTYPE_BYTES[dtype] * 16


def make_input(shape, dtype):
    values = (torch.arange(math.prod(shape), dtype=torch.int32) * 17 + 3) % 97
    return values.reshape(shape).to(getattr(torch, dtype))


def assert_same_bits(actual, expected):
    # FP8 CPU equality is not implemented by all PyTorch builds. A byte
    # comparison also makes the exact-copy contract explicit for every dtype.
    torch.testing.assert_close(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8), rtol=0, atol=0)


@tilelang.jit(pass_configs=PASS_CONFIGS)
def copy_shared(
    A,
    shape,
    k_major=True,
    granularity=16,
    layout_kind="sqmma",
    slice_shared=False,
    explicit=True,
    dtype="float16",
    slice_indices=(),
    prefer_instruction="tma",
):
    A: T.Tensor(shape, dtype)
    shared_shape = shape[-2:] if slice_shared else shape
    C = T.empty(shared_shape, dtype)
    with T.Kernel(1, threads=128):
        shared = T.alloc_shared(shared_shape, dtype)
        if layout_kind == "sqmma":
            T.annotate_layout({shared: make_sqmma_swizzled_layout(shared, k_major=k_major, swizzle_granularity=granularity)})
        elif layout_kind == "linear":
            T.annotate_layout({shared: Layout(shared_shape, lambda *idx: list(idx))})
        else:
            T.annotate_layout({shared: Layout(shared_shape, lambda *idx: list(idx[:-1]) + [idx[-1] ^ 8])})
        if slice_shared:
            prefix = slice_indices if slice_indices else (0,) * (len(shape) - 2)
            source = A[prefix + (slice(None), slice(None))]
        else:
            source = A
        if explicit:
            ready = T.alloc_barrier(128)
            T.tma_copy(source, shared, barrier=ready)
            T.barrier_arrive(ready)
            T.barrier_wait(ready, 0)
        else:
            T.copy(source, shared, prefer_instruction=prefer_instruction)
        T.copy(shared, C, disable_tma=True)
    return C


def check_copy(shape, expected_swizzle, **kwargs):
    kernel = copy_shared.compile(shape=shape, **kwargs)
    source = kernel.get_kernel_source()
    if expected_swizzle is None:
        assert "tl::tme_load(" not in source
    elif expected_swizzle == "NONE":
        # Contiguous identity layouts select descriptor-free bulk TME.
        assert "tl::tme_load(" in source
        assert "tl::SwizzleLayout{" not in source
        assert "source_desc" not in source
    else:
        sg, ss, sl = expected_swizzle if isinstance(expected_swizzle, tuple) else (int(expected_swizzle[1:]), 256, 256)
        assert "tl::tme_load(" in source
        assert f"tl::SwizzleLayout{{{sg}, {ss}, {sl}}}" in source
    host = make_input(shape, kwargs.get("dtype", "float16"))
    prefix = kwargs.get("slice_indices") or (0,) * (len(shape) - 2)
    expected = host[prefix + (slice(None), slice(None))] if kwargs.get("slice_shared") else host
    actual = kernel(host.to("musa")).cpu()
    assert_same_bits(actual, expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", DTYPE_BYTES)
@pytest.mark.parametrize("prefix,rows,row_bytes", TILE_CASES)
@pytest.mark.parametrize("k_major", [True, False])
@pytest.mark.parametrize("explicit_granularity", [True, False])
def test_tme_sqmma_high_rank(dtype, prefix, rows, row_bytes, k_major, explicit_granularity):
    granularity = native_granularity(dtype, k_major)
    check_copy(
        prefix + (rows, row_bytes // DTYPE_BYTES[dtype]),
        f"B{granularity}",
        dtype=dtype,
        k_major=k_major,
        granularity=granularity if explicit_granularity else 0,
    )


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", DTYPE_BYTES)
def test_tme_linear_rank4(dtype):
    check_copy((2, 3, 32, 128 // DTYPE_BYTES[dtype]), "NONE", dtype=dtype, layout_kind="linear")


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", DTYPE_BYTES)
@pytest.mark.parametrize("k_major", [True, False])
def test_tme_rank4_global_to_rank2_shared(dtype, k_major):
    granularity = native_granularity(dtype, k_major)
    check_copy(
        (2, 3, 32, 128 // DTYPE_BYTES[dtype]),
        f"B{granularity}",
        dtype=dtype,
        k_major=k_major,
        granularity=granularity,
        slice_shared=True,
        slice_indices=(1, 2),
    )


UNSUPPORTED_LAYOUTS = [
    pytest.param(
        (2, 3, 32, 128 // width),
        {"dtype": dtype, "layout_kind": "custom"},
        "MP31 TME load requires a linear or supported hardware-swizzled shared layout",
        id=f"custom-{dtype}",
    )
    for dtype, width in DTYPE_BYTES.items()
] + [
    pytest.param(
        (2, 16, 128 // width),
        {"dtype": dtype},
        "MP31 TME load requires a linear or supported hardware-swizzled shared layout",
        id=f"partial-cycle-{dtype}",
    )
    for dtype, width in DTYPE_BYTES.items()
    if width > 1
]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("shape,kwargs,message", UNSUPPORTED_LAYOUTS)
def test_tme_rejects_unencodable_layout(shape, kwargs, message):
    with pytest.raises(Exception, match=message):
        copy_shared.compile(shape=shape, **kwargs)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("shape,kwargs,message", UNSUPPORTED_LAYOUTS)
def test_copy_handles_unencodable_tme_layout(shape, kwargs, message):
    check_copy(shape, None, explicit=False, prefer_instruction=None, **kwargs)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("shape,kwargs,message", UNSUPPORTED_LAYOUTS)
def test_copy_rejects_preferred_tme_unencodable_layout(shape, kwargs, message):
    with pytest.raises(Exception, match=message):
        copy_shared.compile(shape=shape, explicit=False, **kwargs)


@tilelang.jit(pass_configs=PASS_CONFIGS)
def gemm_with_layout_hints(A, B, shared_rank, dtype="float16", M=32, N=64, K=64):
    A: T.Tensor((M, K), dtype)
    B: T.Tensor((K, N), dtype)
    C = T.empty((M, N), dtype)
    with T.Kernel(1, threads=128):
        if shared_rank == 4:
            AS = T.alloc_shared((1, 1, M, K), dtype)
            BS = T.alloc_shared((1, 1, K, N), dtype)
        else:
            AS = T.alloc_shared((M, K), dtype)
            BS = T.alloc_shared((K, N), dtype)
        accum = T.alloc_fragment((M, N), T.float32)
        T.clear(accum)
        if shared_rank == 4:
            T.copy(A, AS[0, 0, :, :], prefer_instruction="tma")
            T.copy(B, BS[0, 0, :, :], prefer_instruction="tma")
            T.gemm(AS[0, 0, :, :], BS[0, 0, :, :], accum)
        else:
            T.copy(A, AS, prefer_instruction="tma")
            T.copy(B, BS, prefer_instruction="tma")
            T.gemm(AS, BS, accum)
        T.copy(accum, C)
    return C


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("shared_rank", [2, 4])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("M,N,K", [(32, 64, 64), (64, 32, 128)])
def test_tme_gemm_layout_hints(shared_rank, dtype, M, N, K):
    kernel = gemm_with_layout_hints.compile(shared_rank=shared_rank, dtype=dtype, M=M, N=N, K=K)
    source = kernel.get_kernel_source()
    assert "tl::SwizzleLayout{16, 256, 256}" in source
    assert "tl::SwizzleLayout{32, 256, 256}" in source
    torch.manual_seed(42)
    a = torch.randn((M, K), device="musa", dtype=getattr(torch, dtype)) * 0.1
    b = torch.randn((K, N), device="musa", dtype=getattr(torch, dtype)) * 0.1
    torch.testing.assert_close(kernel(a, b), a @ b, rtol=1e-2, atol=1e-2)


@tilelang.jit(pass_configs=PASS_CONFIGS)
def copy_shared_panel(A, dtype, rows, cols, k_major, use_alias, store):
    A: T.Tensor((rows, cols), dtype)
    C = T.empty((3, rows, cols), dtype)
    with T.Kernel(1, threads=128):
        backing = T.alloc_shared((3, rows, cols), dtype)
        T.annotate_layout({backing: make_sqmma_swizzled_layout(backing, k_major=k_major)})
        T.fill(backing, 7)
        T.sync_threads()
        if use_alias:
            panel = T.alias_buffer(backing, (rows, cols), elem_offset=rows * cols)
        else:
            panel = backing[1, :, :]
        if store:
            T.copy(A, panel, prefer_instruction="sync")
            T.tma_copy(panel, C[1, :, :])
            T.tma_store_arrive()
            T.tma_store_wait(0)
            T.copy(backing[0, :, :], C[0, :, :], prefer_instruction="sync")
            T.copy(backing[2, :, :], C[2, :, :], prefer_instruction="sync")
        else:
            ready = T.alloc_barrier(128)
            T.tma_copy(A, panel, barrier=ready)
            T.barrier_arrive(ready)
            T.barrier_wait(ready, 0)
            T.copy(backing, C, disable_tma=True)
    return C


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int8"])
@pytest.mark.parametrize("k_major", [True, False])
@pytest.mark.parametrize("use_alias", [True, False])
@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize("row_bytes", [128, 512])
def test_tme_nonzero_shared_panel(dtype, k_major, use_alias, store, row_bytes):
    rows, cols = 32, row_bytes // DTYPE_BYTES[dtype]
    kernel = copy_shared_panel.compile(dtype=dtype, rows=rows, cols=cols, k_major=k_major, use_alias=use_alias, store=store)
    source = kernel.get_kernel_source()
    assert ("tl::tme_store(" if store else "tl::tme_load(") in source
    assert f"tl::SwizzleLayout{{{native_granularity(dtype, k_major)}, 256, 256}}" in source
    host = make_input((rows, cols), dtype)
    expected = torch.full((3, rows, cols), 7, dtype=getattr(torch, dtype))
    expected[1] = host
    assert_same_bits(kernel(host.to("musa")).cpu(), expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int16", "int32"])
@pytest.mark.parametrize("explicit_granularity", [True, False])
def test_tme_mn_subcycle(dtype, explicit_granularity):
    # A 2KB matrix is below SG16's 4KB cycle, but contains complete native
    # SG32/SG64 cycles. It must remain encodable for MN-major operands.
    granularity = native_granularity(dtype, False)
    check_copy(
        (3, 16, 128 // DTYPE_BYTES[dtype]),
        f"B{granularity}",
        dtype=dtype,
        k_major=False,
        granularity=granularity if explicit_granularity else 0,
    )


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int8"])
@pytest.mark.parametrize("prefix", [(3,), (2, 1), (2, 1, 2)])
@pytest.mark.parametrize("k_major", [True, False])
def test_copy_sqmma_high_rank(dtype, prefix, k_major):
    # Exercise T.copy's internally allocated barrier as well as T.tma_copy's
    # explicit barrier, including canonical recovery without an SG hint.
    check_copy(
        prefix + (32, 128 // DTYPE_BYTES[dtype]),
        f"B{native_granularity(dtype, k_major)}",
        dtype=dtype,
        k_major=k_major,
        granularity=0,
        explicit=False,
    )


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_tme_explicit_physical_granularity(dtype):
    # A copy-only buffer may use any physically encodable SG, independently
    # of the native SQMMA operand major mode.
    check_copy((2, 2, 16, 128), "B64", dtype=dtype, k_major=False, granularity=64)


@tilelang.jit(pass_configs=PASS_CONFIGS)
def copy_with_independent_gemm(A, B, D, dtype, copy_major):
    A: T.Tensor((64, 64), dtype)
    B: T.Tensor((64, 64), dtype)
    D: T.Tensor((64, 64), dtype)
    accum_dtype = "int32" if dtype == "int8" else "float32"
    C = T.empty((64, 64), accum_dtype)
    R = T.empty((64, 64), dtype)
    with T.Kernel(1, threads=128):
        left = T.alloc_shared((64, 64), dtype)
        right = T.alloc_shared((64, 64), dtype)
        copy_only = T.alloc_shared((64, 64), dtype)
        result_fragment = T.alloc_fragment((64, 64), accum_dtype)
        T.annotate_layout({copy_only: make_sqmma_swizzled_layout(copy_only, k_major=copy_major)})
        T.clear(result_fragment)
        T.copy(A, left, prefer_instruction="tma")
        T.copy(B, right, prefer_instruction="tma")
        T.gemm(left, right, result_fragment)
        T.copy(result_fragment, C)
        ready = T.alloc_barrier(128)
        T.tma_copy(D, copy_only, barrier=ready)
        T.barrier_arrive(ready)
        T.barrier_wait(ready, 0)
        T.copy(copy_only, R, disable_tma=True)
    return C, R


def _integer_inputs(dtype, shape):
    return ((torch.arange(math.prod(shape), dtype=torch.int32) % 7) - 3).reshape(shape).to(getattr(torch, dtype))


def _assert_copy_and_gemm(kernel, dtype, copy_shape):
    a = _integer_inputs(dtype, (64, 64))
    b = _integer_inputs(dtype, (64, 64))
    data = _integer_inputs(dtype, copy_shape)
    output, copied = kernel(a.to("musa"), b.to("musa"), data.to("musa"))
    expected = a.float() @ b.float()
    torch.testing.assert_close(output.cpu().float(), expected, rtol=0, atol=0)
    torch.testing.assert_close(copied.cpu().view(torch.uint8), data.view(torch.uint8), rtol=0, atol=0)


def check_independent_major_origins(dtype, copy_major):
    kwargs = {"dtype": dtype, "copy_major": copy_major}
    _assert_copy_and_gemm(copy_with_independent_gemm.compile(**kwargs), dtype, (64, 64))


@tilelang.jit(pass_configs=PASS_CONFIGS)
def copy_after_gemm_reannotation(A, B, D, dtype, copy_major):
    A: T.Tensor((64, 64), dtype)
    B: T.Tensor((64, 64), dtype)
    D: T.Tensor((2, 64, 64), dtype)
    C = T.empty((64, 64), T.float32)
    R = T.empty((2, 64, 64), dtype)
    with T.Kernel(1, threads=128):
        reused = T.alloc_shared((2, 64, 64), dtype)
        right = T.alloc_shared((64, 64), dtype)
        result_fragment = T.alloc_fragment((64, 64), T.float32)
        T.annotate_layout({reused: make_sqmma_swizzled_layout(reused, k_major=True)}, allow_reannotation=True)
        T.clear(result_fragment)
        T.copy(A, reused[0, :, :], prefer_instruction="tma")
        T.copy(B, right, prefer_instruction="tma")
        T.gemm(reused[0, :, :], right, result_fragment)
        T.copy(result_fragment, C)
        T.annotate_layout({reused: make_sqmma_swizzled_layout(reused, k_major=copy_major)}, allow_reannotation=True)
        ready = T.alloc_barrier(128)
        T.tma_copy(D, reused, barrier=ready)
        T.barrier_arrive(ready)
        T.barrier_wait(ready, 0)
        T.copy(reused, R, disable_tma=True)
    return C, R


def check_major_after_gemm_reannotation(dtype, copy_major):
    kwargs = {"dtype": dtype, "copy_major": copy_major}
    _assert_copy_and_gemm(copy_after_gemm_reannotation.compile(**kwargs), dtype, (2, 64, 64))


CONFLICT_CONFIG = {**PASS_CONFIGS, tilelang.PassConfigKey.TL_ENABLE_ASYNC_COPY: False}


@tilelang.jit(pass_configs=CONFLICT_CONFIG)
def gemm_with_constructor_major(A, B, dtype, copy_kind, conflict, use_fma):
    M = 64 if dtype in ("int8", "float8_e4m3fn") else 32
    accum_dtype = "int32" if dtype == "int8" else "float32"
    A: T.Tensor((M, 64), dtype)
    B: T.Tensor((64, 64), dtype)
    N = 12 if use_fma else 64
    C = T.empty((M, N), accum_dtype)
    with T.Kernel(1, threads=128):
        left = T.alloc_shared((M, 64), dtype)
        right = T.alloc_shared((64, 64), dtype)
        result_fragment = T.alloc_fragment((M, N), accum_dtype)
        T.annotate_layout(
            {left: make_sqmma_swizzled_layout(left, k_major=not conflict), right: make_sqmma_swizzled_layout(right, k_major=conflict)},
            allow_reannotation=True,
        )
        T.clear(result_fragment)
        if copy_kind == "explicit":
            a_ready = T.alloc_barrier(128)
            b_ready = T.alloc_barrier(128)
            T.tma_copy(A, left, barrier=a_ready)
            T.barrier_arrive(a_ready)
            T.barrier_wait(a_ready, 0)
            T.tma_copy(B, right, barrier=b_ready)
            T.barrier_arrive(b_ready)
            T.barrier_wait(b_ready, 0)
        else:
            T.copy(A, left, prefer_instruction=copy_kind)
            T.copy(B, right, prefer_instruction=copy_kind)
        T.gemm(left, right[:, :N], result_fragment)
        T.copy(result_fragment, C)
    return C


def check_constructor_consumer_compatibility(dtype, copy_kind, conflict, use_fma):
    kwargs = {"dtype": dtype, "copy_kind": copy_kind, "conflict": conflict, "use_fma": use_fma}
    if conflict and not use_fma:
        with pytest.raises(ValueError, match="SQMMA operand layout is incompatible with its MP31 descriptor swizzle"):
            gemm_with_constructor_major.compile(**kwargs)
        return
    kernel = gemm_with_constructor_major.compile(**kwargs)
    source = kernel.get_kernel_source()
    if use_fma:
        assert "tl::sqmma_ss<" not in source
        assert " ^ " in source
        if copy_kind == "sync":
            assert "tl::tme_load(" not in source
        else:
            assert "tl::SwizzleLayout{16, 256, 256}" in source
            assert "tl::SwizzleLayout{32, 256, 256}" in source
    else:
        assert "tl::SwizzleLayout{16, 256, 256}" in source
        assert "tl::SwizzleLayout{32, 256, 256}" in source
    a = _integer_inputs(dtype, (32, 64))
    b = _integer_inputs(dtype, (64, 64))
    expected = a.float() @ b[:, : 12 if use_fma else 64].float()
    torch.testing.assert_close(kernel(a.to("musa"), b.to("musa")).cpu(), expected, rtol=0, atol=0)


def check_equivalent_constructor_majors(dtype, copy_kind):
    # Eight-bit K/MN-major defaults have the same physical SG16 mapping.
    # Different semantic booleans must not be rejected when encoding agrees.
    kernel = gemm_with_constructor_major.compile(dtype=dtype, copy_kind=copy_kind, conflict=True, use_fma=False)
    source = kernel.get_kernel_source()
    assert "tl::sqmma_ss<" in source
    assert "tl::SwizzleLayout{16, 256, 256}" in source
    assert "tl::SwizzleLayout{32, 256, 256}" not in source
    a = _integer_inputs(dtype, (64, 64))
    b = _integer_inputs(dtype, (64, 64))
    torch.testing.assert_close(kernel(a.to("musa"), b.to("musa")).cpu().float(), a.float() @ b.float(), rtol=0, atol=0)


@tilelang.jit(pass_configs=PASS_CONFIGS)
def copy_to_swizzled_store(A, dtype, shape, k_major):
    A: T.Tensor(shape, dtype)
    C = T.empty(shape, dtype)
    with T.Kernel(1, threads=128):
        shared = T.alloc_shared(shape, dtype)
        T.annotate_layout({shared: make_sqmma_swizzled_layout(shared, k_major=k_major)})
        T.copy(A, shared, disable_tma=True)
        T.copy(shared, C, prefer_instruction="tma")
    return C


def check_swizzled_store(dtype, shape, k_major):
    kernel = copy_to_swizzled_store.compile(dtype=dtype, shape=shape, k_major=k_major)
    granularity = 16 if k_major else 32
    source = kernel.get_kernel_source()
    assert "tl::tme_store(" in source
    assert f"tl::SwizzleLayout{{{granularity}, 256, 256}}" in source
    host = _integer_inputs(dtype, shape)
    actual = kernel(host.to("musa")).cpu()
    torch.testing.assert_close(actual.view(torch.uint8), host.view(torch.uint8), rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["int8", "float8_e4m3fn"])
@pytest.mark.parametrize("copy_major", [True, False])
def test_tme_independent_equal_geometry_layouts(dtype, copy_major):
    check_independent_major_origins(dtype, copy_major)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("copy_major", [True, False])
def test_tme_layout_after_gemm_reannotation(dtype, copy_major):
    check_major_after_gemm_reannotation(dtype, copy_major)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("copy_kind", ["sync", "tma", "explicit"])
def test_fma_conflicting_constructor_major(dtype, copy_kind):
    check_constructor_consumer_compatibility(dtype, copy_kind, conflict=True, use_fma=True)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("copy_kind", ["tma", "explicit"])
@pytest.mark.parametrize("conflict", [True, False])
def test_sqmma_constructor_major_compatibility(dtype, copy_kind, conflict):
    check_constructor_consumer_compatibility(dtype, copy_kind, conflict, use_fma=False)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["int8", "float8_e4m3fn"])
@pytest.mark.parametrize("copy_kind", ["tma", "explicit"])
def test_sqmma_equivalent_constructor_majors(dtype, copy_kind):
    check_equivalent_constructor_majors(dtype, copy_kind)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("shape", [(16, 128), (2, 16, 128), (2, 1, 16, 128), (2, 1, 2, 16, 128)])
@pytest.mark.parametrize("k_major", [True, False])
def test_tme_swizzled_store(dtype, shape, k_major):
    check_swizzled_store(dtype, shape, k_major)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "int8", "uint8"])
@pytest.mark.parametrize("explicit", [False, True])
def test_tme_partial_cycle_with_physical_stride(dtype, explicit):
    # These byte layouts have a valid SS128 encoding even though their
    # per-plane extent is shorter than the default SG16/SS256 cycle.
    check_copy((2, 16, 128), (16, 128, 256), dtype=dtype, explicit=explicit)


@tilelang.jit(pass_configs=PASS_CONFIGS)
def copy_unencodable_store(A, dtype, instruction):
    A: T.Tensor((32, 64), dtype)
    C = T.empty((32, 64), dtype)
    with T.Kernel(1, threads=128):
        shared = T.alloc_shared((32, 64), dtype)
        T.annotate_layout({shared: Layout((32, 64), lambda i, j: (i, j ^ 8))})
        T.copy(A, shared, prefer_instruction="sync")
        if instruction == "explicit":
            T.tma_copy(shared, C)
            T.tma_store_arrive()
            T.tma_store_wait(0)
        else:
            T.copy(shared, C, prefer_instruction=instruction)
    return C


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("instruction", [None, "tma", "explicit"])
def test_tme_unencodable_store(dtype, instruction):
    if instruction is not None:
        with pytest.raises(Exception, match="MP31 TME store requires a linear or supported hardware-swizzled shared layout"):
            copy_unencodable_store.compile(dtype=dtype, instruction=instruction)
        return
    kernel = copy_unencodable_store.compile(dtype=dtype, instruction=None)
    assert "tl::tme_store(" not in kernel.get_kernel_source()
    host = make_input((32, 64), dtype)
    assert_same_bits(kernel(host.to("musa")).cpu(), host)


_STRIDED_ALIAS_PASS_CONFIGS = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}


@tilelang.jit(target="musa", pass_configs=_STRIDED_ALIAS_PASS_CONFIGS)
def staged_alias_copy(Input, Readback, Snapshot, Storeback, dtype="bfloat16", columns=128, offset=0, stage_rows=96, row_offset=0):
    Input: T.Tensor((2, 64, columns), dtype)
    Readback: T.Tensor((2, 64, 128), dtype)
    Snapshot: T.Tensor((2, 2, stage_rows, 128), dtype)
    Storeback: T.Tensor((2, 64, columns), dtype)
    with T.Kernel(2, threads=128) as stage:
        backing = T.alloc_shared((2, stage_rows, 128), dtype)
        view = T.alias_buffer(backing, (2, 64 + row_offset, 128), (stage_rows * 128, 128, 1), elem_offset=offset)
        if columns != 128:
            T.annotate_layout(
                {backing: tilelang.layout.Layout((2, stage_rows, 128), lambda s, r, c: (s, r, c))},
                allow_reannotation=True,
            )
        barrier = T.alloc_barrier(128)
        T.fill(backing, -7)
        T.sync_threads()
        T.tma_copy(Input[stage, :, 0:128], view[stage, row_offset : row_offset + 64, :], barrier=barrier)
        T.barrier_arrive(barrier)
        T.barrier_wait(barrier, 0)
        for i, j in T.Parallel(64, 128):
            Readback[stage, i, j] = view[stage, i + row_offset, j]
        T.sync_threads()
        if columns == 128:
            T.tma_copy(view[stage, row_offset : row_offset + 64, :], Storeback[stage, :, 0:128])
            T.tma_store_wait()
        else:
            T.copy(view[stage, row_offset : row_offset + 64, :], Storeback[stage, :, 0:128], disable_tma=True)
        for s, i, j in T.Parallel(2, stage_rows, 128):
            Snapshot[stage, s, i, j] = backing[s, i, j]


def _strided_alias_source(dtype, columns, offset, stage_rows, row_offset):
    target = tvm.target.Target("musa")
    with target, tvm.transform.PassContext(opt_level=3, config=_STRIDED_ALIAS_PASS_CONFIGS):
        result = tilelang.lower(
            staged_alias_copy.get_tir(dtype=dtype, columns=columns, offset=offset, stage_rows=stage_rows, row_offset=row_offset),
            target=target,
            enable_device_compile=False,
        )
    return str(result.kernel_source)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize(
    "columns,offset,row_offset",
    [(192, 0, 0), (192, 0, 1)],
    ids=["tensor", "tensor-region-offset"],
)
@pytest.mark.parametrize("stage_rows", [80, 96])
def test_staged_alias_tma_bytes(dtype, columns, offset, row_offset, stage_rows):
    torch.manual_seed(92376)
    torch_dtype = getattr(torch, dtype)
    source = _strided_alias_source(dtype, columns, offset, stage_rows, row_offset)
    loads = [line for line in source.splitlines() if "tl::tme_load(" in line]
    assert loads
    assert all(f"* {stage_rows * 128}" in line for line in loads)
    assert all(("tl::SwizzleLayout" in line) == (columns != 128) for line in loads)
    if columns == 128:
        stores = [line for line in source.splitlines() if "tl::tme_store(" in line]
        assert stores
        assert all(f"* {stage_rows * 128}" in line for line in stores)
    kernel = staged_alias_copy.compile(dtype=dtype, columns=columns, offset=offset, stage_rows=stage_rows, row_offset=row_offset)
    inputs = torch.randn((2, 64, columns), dtype=torch_dtype)
    readback = torch.empty((2, 64, 128), device="musa", dtype=torch_dtype)
    snapshot = torch.empty((2, 2, stage_rows, 128), device="musa", dtype=torch_dtype)
    storeback = torch.full((2, 64, columns), -11, device="musa", dtype=torch_dtype)
    kernel(inputs.to("musa"), readback, snapshot, storeback)
    expected_store = torch.full_like(inputs, -11)
    expected_store[:, :, :128] = inputs[:, :, :128]
    torch.testing.assert_close(storeback.cpu(), expected_store, rtol=0, atol=0)
    torch.testing.assert_close(readback.cpu(), inputs[:, :, :128], rtol=0, atol=0)
    expected = torch.full((2, 2 * stage_rows * 128), -7, dtype=torch_dtype)
    for stage in range(2):
        begin = offset + stage * stage_rows * 128 + row_offset * 128
        expected[stage, begin : begin + 8192] = inputs[stage, :, :128].flatten()
    torch.testing.assert_close(snapshot.cpu().flatten(1), expected, rtol=0, atol=0)


@tilelang.jit(target="musa", pass_configs=_STRIDED_ALIAS_PASS_CONFIGS)
def alias_origin_snapshot(Input, Snapshot, dtype="bfloat16", tile_columns=128, offset=128):
    Input: T.Tensor((2, 64, tile_columns + 64), dtype)
    Snapshot: T.Tensor((2, 2, 96, 128), dtype)
    with T.Kernel(2, threads=128) as stage:
        backing = T.alloc_shared((2, 96, 128), dtype)
        view = T.alias_buffer(backing, (2, 64, tile_columns), (12288, tile_columns, 1), elem_offset=offset)
        T.annotate_layout(
            {backing: tilelang.layout.Layout((2, 96, 128), lambda s, r, c: (s, r, c))},
            allow_reannotation=True,
        )
        barrier = T.alloc_barrier(128)
        T.fill(backing, -7)
        T.sync_threads()
        T.tma_copy(Input[stage, :, 0:tile_columns], view[stage, :, :], barrier=barrier)
        T.barrier_arrive(barrier)
        T.barrier_wait(barrier, 0)
        # Inspect producer writes independently of alias consumer remapping.
        for s, i, j in T.Parallel(2, 96, 128):
            Snapshot[stage, s, i, j] = backing[s, i, j]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("tile_columns,offset", [(128, 128), (64, 8192)], ids=["offset", "d192-tail"])
def test_descriptor_alias_origin_snapshot(dtype, tile_columns, offset):
    torch.manual_seed(92376)
    torch_dtype = getattr(torch, dtype)
    inputs = torch.randn((2, 64, tile_columns + 64), dtype=torch_dtype)
    snapshot = torch.empty((2, 2, 96, 128), device="musa", dtype=torch_dtype)
    kernel = alias_origin_snapshot.compile(dtype=dtype, tile_columns=tile_columns, offset=offset)
    assert "tl::tme_load(" in kernel.get_kernel_source()
    assert "tl::SwizzleLayout{0, 256, 256}" in kernel.get_kernel_source()
    kernel(inputs.to("musa"), snapshot)
    expected = torch.full((2, 24576), -7, dtype=torch_dtype)
    for stage in range(2):
        begin = offset + stage * 12288
        expected[stage, begin : begin + 64 * tile_columns] = inputs[stage, :, :tile_columns].flatten()
    torch.testing.assert_close(snapshot.cpu().flatten(1), expected, rtol=0, atol=0)


@tilelang.jit(target="musa", pass_configs={"tl.disable_warp_specialized": True})
def non_k_major_tma(A, B, granularity=0):
    A: T.Tensor((64, 64), T.bfloat16)
    B: T.Tensor((64, 64), T.bfloat16)
    output = T.empty((64, 64), T.float32)
    with T.Kernel(1, threads=128):
        a = T.alloc_shared((64, 64), T.bfloat16)
        b = T.alloc_shared((64, 64), T.bfloat16)
        accum = T.alloc_fragment((64, 64), T.float32)
        barrier = T.alloc_barrier(128)
        T.annotate_layout(
            {
                a: make_sqmma_swizzled_layout(a, k_major=True, swizzle_granularity=16),
                b: make_sqmma_swizzled_layout(b, k_major=False, swizzle_granularity=granularity),
            },
            allow_reannotation=True,
        )
        T.tma_copy(A, a, barrier=barrier)
        T.tma_copy(B, b, barrier=barrier)
        T.barrier_arrive(barrier)
        T.barrier_wait(barrier, 0)
        T.gemm(a, b, accum, clear_accum=True)
        T.copy(accum, output)
    return output

def _check_non_k_major_tma(granularity):
    torch.manual_seed(92377)
    a = torch.randn((64, 64), dtype=torch.bfloat16)
    b = torch.randn((64, 64), dtype=torch.bfloat16)
    kernel = non_k_major_tma.compile(granularity=granularity)
    loads = re.findall(r"tl::tme_load\(([^\n]*)", kernel.get_kernel_source())
    assert len(loads) == 2
    if granularity:
        assert f"tl::SwizzleLayout{{{granularity}, 256, 256}}" in loads[1]
    actual = kernel(a.to("musa"), b.to("musa")).cpu()
    torch.testing.assert_close(actual, a.float() @ b.float(), rtol=1e-5, atol=1e-5)

@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("granularity", [0, 32], ids=["native", "explicit-sg32"])
def test_non_k_major_tma_honors_explicit_granularity(granularity):
    _check_non_k_major_tma(granularity)
