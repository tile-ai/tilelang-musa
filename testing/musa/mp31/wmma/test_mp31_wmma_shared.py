import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from testing.musa.mp31.wmma.test_mp31_wmma import _run_wmma_pipeline_contract, _wmma_pipeline_cases


_TARGET = {"kind": "musa", "arch": "mp_31"}


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("size,dtype,tile,threads,stages,transpose,disable", _wmma_pipeline_cases(shared=True))
def test_wmma_shared_pipeline_contract(size, dtype, tile, threads, stages, transpose, disable):
    _run_wmma_pipeline_contract(size, dtype, tile, threads, stages, transpose, disable, shared=True)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("k", [8, 16])
@pytest.mark.parametrize("transpose", [False, True])
def test_wmma_shared_single_warp_stage_reuse(dtype, k, transpose):
    source = _run_wmma_pipeline_contract(256, dtype, (16, 8, k), 32, 2, transpose, False, shared=True, repeats=20)
    # develop excludes K16; repeated NN execution also exposes K8 failures.
    assert "tl::tme_load" not in source
    assert "tl::tme_barrier_record" not in source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("transpose", [False, True])
def test_wmma_shared_tf32_multi_warp_stage_reuse(transpose):
    source = _run_wmma_pipeline_contract(128, "float32", (32, 32, 64), 128, 2, transpose, False, shared=True, repeats=20)
    assert "tl::tme_load" not in source
    assert "tl::tme_barrier_record" not in source


_PAIRS = [
    ("float16", "float16"),
    ("bfloat16", "bfloat16"),
    ("int8", "int8"),
    ("uint8", "uint8"),
    ("float8_e4m3fn", "float8_e4m3fn"),
    ("float8_e5m2", "float8_e5m2"),
    ("float8_e4m3fn", "float8_e5m2"),
    ("float8_e5m2", "float8_e4m3fn"),
    ("float16", "int8"),
    ("int8", "float16"),
    ("bfloat16", "int8"),
    ("int8", "bfloat16"),
]


def _kernel(a_dtype, b_dtype, transpose_a=False, transpose_b=False, clear=True, shape=(16, 16, 32, 32, 0), accum_dtype=None):
    m, n, k, threads, offset = shape
    a_shape = (k, m) if transpose_a else (m, k)
    b_shape = (n, k) if transpose_b else (k, n)
    accum_dtype = accum_dtype or ("int32" if a_dtype in ("int8", "uint8") and b_dtype == a_dtype else "float32")

    @T.prim_func
    def kernel(A: T.Tensor(a_shape, a_dtype), B: T.Tensor(b_shape, b_dtype), C: T.Tensor((m, n), accum_dtype)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            if tx >= offset:
                sa = T.alloc_shared(a_shape, a_dtype)
                sb = T.alloc_shared(b_shape, b_dtype)
                local = T.alloc_fragment((m, n), accum_dtype)
                T.copy(A, sa, prefer_instruction="sync")
                T.copy(B, sb, prefer_instruction="sync")
                if not clear:
                    T.fill(local, 3)
                T.wmma_gemm(sa, sb, local, transpose_A=transpose_a, transpose_B=transpose_b, clear_accum=clear)
                T.copy(local, C, prefer_instruction="sync")

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("a_dtype,b_dtype", _PAIRS)
@pytest.mark.parametrize("transpose_a,transpose_b", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("shape", [(16, 16, 32, 32, 0), (64, 32, 64, 128, 0), (32, 32, 32, 96, 32)])
def test_wmma_shared(a_dtype, b_dtype, transpose_a, transpose_b, clear, shape):
    m, n, k, _, _ = shape
    compiled = tilelang.compile(
        _kernel(a_dtype, b_dtype, transpose_a, transpose_b, clear, shape),
        out_idx=[2],
        target=_TARGET,
        execution_backend="tvm_ffi",
    )
    source = compiled.get_kernel_source()
    assert "tl::wmma_rr<" in source and "tl::wmma_load_bits<" in source
    assert "sqmma" not in source
    generator = torch.Generator().manual_seed(23)
    # Exactly representable integers exercise the instruction/load mapping
    # without conflating FP8 rounding with accumulator numerical behavior.
    a = torch.randint(0 if a_dtype == "uint8" else -3, 4, (m, k), generator=generator).to(getattr(torch, a_dtype))
    b = torch.randint(0 if b_dtype == "uint8" else -3, 4, (k, n), generator=generator).to(getattr(torch, b_dtype))
    reference = a.float() @ b.float() + (0 if clear else 3)
    a = a.T.contiguous() if transpose_a else a
    b = b.T.contiguous() if transpose_b else b
    result = compiled(a.to("musa"), b.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu().float(), reference, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("transpose_a,transpose_b", [(False, False), (False, True), (True, False), (True, True)])
def test_wmma_shared_fractional(dtype, transpose_a, transpose_b):
    compiled = tilelang.compile(
        _kernel(dtype, dtype, transpose_a, transpose_b, shape=(32, 32, 32, 128, 0)),
        out_idx=[2],
        target=_TARGET,
        execution_backend="tvm_ffi",
    )
    generator = torch.Generator().manual_seed(29)
    a = torch.randn((32, 32), generator=generator).to(getattr(torch, dtype))
    b = torch.randn((32, 32), generator=generator).to(getattr(torch, dtype))
    result = compiled((a.T.contiguous() if transpose_a else a).to("musa"), (b.T.contiguous() if transpose_b else b).to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), (a.double() @ b.double()).float(), atol=2e-5, rtol=3e-6)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("transpose_a,transpose_b", [(False, False), (False, True), (True, False), (True, True)])
def test_wmma_shared_regions(transpose_a, transpose_b):
    a_shape = (40, 24) if transpose_a else (24, 40)
    b_shape = (24, 40) if transpose_b else (40, 24)

    @T.prim_func
    def kernel(A: T.Tensor(a_shape, T.float16), B: T.Tensor(b_shape, T.float16), C: T.Tensor((16, 16), T.float32)):
        with T.Kernel(1, threads=32):
            sa = T.alloc_shared((2, *a_shape), T.float16)
            sb = T.alloc_shared((2, *b_shape), T.float16)
            local = T.alloc_fragment((16, 16), T.float32)
            T.copy(A, sa[1, :, :], prefer_instruction="sync")
            T.copy(B, sb[1, :, :], prefer_instruction="sync")
            if transpose_a:
                if transpose_b:
                    T.wmma_gemm(sa[1, 3:35, 2:18], sb[1, 5:21, 4:36], local, transpose_A=True, transpose_B=True, clear_accum=True)
                else:
                    T.wmma_gemm(sa[1, 3:35, 2:18], sb[1, 4:36, 5:21], local, transpose_A=True, clear_accum=True)
            else:
                if transpose_b:
                    T.wmma_gemm(sa[1, 2:18, 3:35], sb[1, 5:21, 4:36], local, transpose_B=True, clear_accum=True)
                else:
                    T.wmma_gemm(sa[1, 2:18, 3:35], sb[1, 4:36, 5:21], local, clear_accum=True)
            T.copy(local, C, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, out_idx=[2], target=_TARGET, execution_backend="tvm_ffi")
    generator = torch.Generator().manual_seed(37)
    a = torch.randint(-3, 4, a_shape, generator=generator).half()
    b = torch.randint(-3, 4, b_shape, generator=generator).half()
    aa, bb = (a.T if transpose_a else a), (b.T if transpose_b else b)
    reference = aa[2:18, 3:35].float() @ bb[4:36, 5:21].float()
    result = compiled(a.to("musa"), b.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), reference, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("disable_ws", [False, True])
def test_wmma_shared_tme_pipeline(disable_ws):
    @T.prim_func
    def kernel(A: T.Tensor((32, 96), T.float16), B: T.Tensor((96, 32), T.float16), C: T.Tensor((32, 32), T.float32)):
        with T.Kernel(1, threads=128):
            sa = T.alloc_shared((32, 32), T.float16)
            sb = T.alloc_shared((32, 32), T.float16)
            local = T.alloc_fragment((32, 32), T.float32)
            T.clear(local)
            for k in T.Pipelined(3, num_stages=2):
                T.copy(A[:, k * 32 : (k + 1) * 32], sa)
                T.copy(B[k * 32 : (k + 1) * 32, :], sb)
                T.wmma_gemm(sa, sb, local)
            T.copy(local, C, prefer_instruction="sync")

    compiled = tilelang.compile(
        kernel,
        out_idx=[2],
        target=_TARGET,
        execution_backend="tvm_ffi",
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: disable_ws},
    )
    generator = torch.Generator().manual_seed(41)
    a = torch.randint(-3, 4, (32, 96), generator=generator).half()
    b = torch.randint(-3, 4, (96, 32), generator=generator).half()
    aa, bb = a.to("musa"), b.to("musa")
    for _ in range(10):
        result = compiled(aa, bb)
        torch.musa.synchronize()
        torch.testing.assert_close(result.cpu(), a.float() @ b.float(), atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("transpose_a,transpose_b", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("m,n,k", [(16, 16, 16), (16, 8, 8), (16, 8, 4)])
def test_wmma_shared_tf32(transpose_a, transpose_b, m, n, k):
    a_shape = (k, m) if transpose_a else (m, k)
    b_shape = (n, k) if transpose_b else (k, n)

    @T.prim_func
    def kernel(A: T.Tensor(a_shape, T.float32), B: T.Tensor(b_shape, T.float32), C: T.Tensor((m, n), T.float32)):
        with T.Kernel(1, threads=32):
            sa = T.alloc_shared(a_shape, T.tfloat32)
            sb = T.alloc_shared(b_shape, T.tfloat32)
            local = T.alloc_fragment((m, n), T.float32)
            T.copy(A, sa, prefer_instruction="sync")
            T.copy(B, sb, prefer_instruction="sync")
            T.wmma_gemm(sa, sb, local, transpose_A=transpose_a, transpose_B=transpose_b, clear_accum=True)
            T.copy(local, C, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, out_idx=[2], target=_TARGET, execution_backend="tvm_ffi")
    generator = torch.Generator().manual_seed(43)
    a = torch.randint(-3, 4, a_shape, generator=generator).float()
    b = torch.randint(-3, 4, b_shape, generator=generator).float()
    result = compiled(a.to("musa"), b.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), (a.T if transpose_a else a) @ (b.T if transpose_b else b), atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    "dtype,shape",
    [
        ("float16", (16, 8, 8, 32, 0)),
        ("bfloat16", (16, 8, 8, 32, 0)),
        ("float16", (8, 16, 16, 32, 0)),
        ("bfloat16", (8, 16, 16, 32, 0)),
        ("int8", (8, 16, 16, 32, 0)),
        ("float8_e4m3fn", (8, 16, 16, 32, 0)),
    ],
)
@pytest.mark.parametrize("transpose_a,transpose_b", [(False, False), (False, True), (True, False), (True, True)])
def test_wmma_shared_small_native_shapes(dtype, shape, transpose_a, transpose_b):
    test_wmma_shared(dtype, dtype, transpose_a, transpose_b, True, shape)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_wmma_shared_unsigned_accumulator():
    compiled = tilelang.compile(
        _kernel("uint8", "uint8", accum_dtype="uint32"),
        out_idx=[2],
        target=_TARGET,
        execution_backend="tvm_ffi",
    )
    a = torch.full((16, 32), 255, dtype=torch.uint8, device="musa")
    b = torch.full((32, 16), 255, dtype=torch.uint8, device="musa")
    result = compiled(a, b)
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu().to(torch.int64), torch.full((16, 16), 255 * 255 * 32, dtype=torch.int64))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_wmma_shared_rejects_low_precision_accumulator():
    with pytest.raises(Exception, match="32-bit accumulator"):
        tilelang.compile(_kernel("float16", "float16", accum_dtype="float16"), out_idx=[2], target=_TARGET)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("partial_c", [False, True])
def test_wmma_shared_rejects_unsupported_scopes_and_c_regions(partial_c):
    alloc_a = T.alloc_shared if partial_c else T.alloc_fragment

    @T.prim_func
    def kernel(A: T.Tensor((16, 32), T.float16), B: T.Tensor((32, 16), T.float16), C: T.Tensor((32, 32), T.float32)):
        with T.Kernel(1, threads=32):
            sa = alloc_a((16, 32), T.float16)
            sb = T.alloc_shared((32, 16), T.float16)
            local = T.alloc_fragment((32, 32), T.float32)
            T.copy(A, sa, prefer_instruction="sync")
            T.copy(B, sb, prefer_instruction="sync")
            T.wmma_gemm(sa, sb, local[7:23, 11:27], clear_accum=True)
            T.copy(local, C, prefer_instruction="sync")

    message = "full 2D C fragment" if partial_c else "shared/shared or fragment/fragment"
    with pytest.raises(Exception, match=message):
        tilelang.compile(kernel, out_idx=[2], target=_TARGET)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_wmma_shared_region_copy_sync():
    @T.prim_func
    def kernel(A: T.Tensor((32, 32), T.float16), B: T.Tensor((32, 32), T.float16), C: T.Tensor((32, 32), T.float32)):
        with T.Kernel(1, threads=128):
            sa = T.alloc_shared((96, 96), T.float16)
            sb = T.alloc_shared((96, 96), T.float16)
            local = T.alloc_fragment((32, 32), T.float32)
            T.copy(A, sa[32:64, 48:80], prefer_instruction="sync")
            T.copy(B, sb[48:80, 32:64], prefer_instruction="sync")
            T.wmma_gemm(sa[32:64, 48:80], sb[48:80, 32:64], local, clear_accum=True)
            T.copy(local, C, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, out_idx=[2], target=_TARGET, execution_backend="tvm_ffi")
    assert "__syncthreads()" in compiled.get_kernel_source()
    generator = torch.Generator().manual_seed(47)
    a = torch.randint(-3, 4, (32, 32), generator=generator).half()
    b = torch.randint(-3, 4, (32, 32), generator=generator).half()
    aa, bb = a.to("musa"), b.to("musa")
    for _ in range(10):
        result = compiled(aa, bb)
        torch.musa.synchronize()
        torch.testing.assert_close(result.cpu(), a.float() @ b.float(), atol=0, rtol=0)
