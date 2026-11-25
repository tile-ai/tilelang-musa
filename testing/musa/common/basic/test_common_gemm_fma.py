import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.transform import simplify_prim_func
from tilelang.transform.simplify import apply_simplify


_TARGET = {"kind": "musa", "arch": "mp_31"}


@tilelang.jit(target="musa")
def _simt_fma_relu(A, B, block_M, block_N, block_K):
    M, N, K = T.const("M N K")
    A: T.Tensor((M, K), T.float16)
    B: T.Tensor((K, N), T.float16)
    C = T.empty((M, N), T.float16)
    threads_m, threads_n = block_M // 8, block_N // 8
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads_m * threads_n) as (bx, by):
        a = T.alloc_shared((block_M, block_K), T.float16)
        b = T.alloc_shared((block_K, block_N), T.float16)
        c = T.alloc_local((8, 8), T.float32)
        tid = T.get_thread_binding()
        lane_m, lane_n = tid % threads_m, tid // threads_m
        T.clear(c)
        for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
            T.copy(A[by * block_M, ko * block_K], a)
            T.copy(B[ko * block_K, bx * block_N], b)
            for kk in T.serial(T.min(block_K, K - ko * block_K)):
                for i in T.serial(8):
                    av = T.cast(a[lane_m * 8 + i, kk], T.float32)
                    for j in T.serial(8):
                        bv = T.cast(b[kk, lane_n * 8 + j], T.float32)
                        c[i, j] += av * bv
        for i, j in T.grid(8, 8):
            row, col = by * block_M + lane_m * 8 + i, bx * block_N + lane_n * 8 + j
            if row < M and col < N:
                C[row, col] = T.max(c[i, j], T.float32(0))
    return C


@tilelang.testing.requires_musa
def test_handwritten_simt_fma_relu():
    compiled = _simt_fma_relu.compile(M=1024, N=1024, K=1024, block_M=128, block_N=128, block_K=32)
    a, b = [torch.randn((1024, 1024), device="musa", dtype=torch.float16) for _ in range(2)]
    torch.testing.assert_close(compiled(a, b), torch.relu(a @ b), rtol=1e-2, atol=1e-2)


@simplify_prim_func
def _handwritten_simt_matmul(m, n, k, dtype, out_dtype, accum_dtype):
    micro_k = 128 // tvm.DataType(dtype).bits
    use_dp4a = dtype == "int8" and accum_dtype == "int32"

    @T.prim_func
    def main(A: T.Tensor((m, k), dtype), B: T.Tensor((n, k), dtype), C: T.Tensor((m, n), out_dtype)):
        with T.Kernel(T.ceildiv(n, 128), T.ceildiv(m, 128), threads=256) as (bx, by):
            a = T.alloc_shared((128, 16), dtype, scope="shared")
            b = T.alloc_shared((128, 16), dtype, scope="shared")
            al = T.alloc_local((8, micro_k), dtype)
            bl = T.alloc_local((8, micro_k), dtype)
            c = T.alloc_local((64,), accum_dtype)
            tid = T.get_thread_binding()
            warp_m, warp_n = tid % 16, tid // 16
            T.clear(c)
            for ko in T.serial(k // 16):
                for i, j in T.Parallel(128, 16):
                    a[i, j] = A[by * 128 + i, ko * 16 + j]
                for i, j in T.Parallel(128, 16):
                    b[i, j] = B[bx * 128 + i, ko * 16 + j]
                for ki in T.serial(16 // micro_k):
                    for i in T.serial(8):
                        for v in T.vectorized(micro_k):
                            al[i, v] = a[warp_m * 8 + i, ki * micro_k + v]
                    for i in T.serial(8):
                        for v in T.vectorized(micro_k):
                            bl[i, v] = b[warp_n * 8 + i, ki * micro_k + v]
                    for i, j in T.grid(8, 8):
                        for mk in T.serial(micro_k // 4):
                            if use_dp4a:
                                T.dp4a(al[i, mk * 4], bl[j, mk * 4], c[i * 8 + j])
                            else:
                                for v in T.serial(4):
                                    c[i * 8 + j] += al[i, mk * 4 + v] * bl[j, mk * 4 + v]
            for i, j in T.grid(8, 8):
                C[by * 128 + warp_m * 8 + i, bx * 128 + warp_n * 8 + j] = c[i * 8 + j]

    return main


def _check_handwritten_simt_matmul(m, n, k, dtype, out_dtype, accum_dtype):
    compiled = tilelang.compile(_handwritten_simt_matmul(m, n, k, dtype, out_dtype, accum_dtype), target="musa", out_idx=[2])
    assert compiled.get_kernel_source()
    if dtype == "int8":
        a, b = [torch.randint(-128, 127, shape, device="musa", dtype=torch.int8) for shape in ((m, k), (n, k))]
    else:
        a, b = [torch.rand(shape, device="musa", dtype=getattr(torch, dtype)) for shape in ((m, k), (n, k))]
    actual = compiled(a, b)
    assert compiled.get_profiler().do_bench() is not None
    reference = (a.float() @ b.T.float()).to(getattr(torch, out_dtype))
    torch.testing.assert_close(actual, reference, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa
def test_handwritten_simt_matmul_half():
    _check_handwritten_simt_matmul(128, 128, 128, "float16", "float16", "float32")
    _check_handwritten_simt_matmul(128, 256, 256, "float16", "float32", "float32")


@tilelang.testing.requires_musa
def test_handwritten_simt_matmul_dp4a():
    _check_handwritten_simt_matmul(128, 256, 256, "int8", "int32", "int32")


def _handwritten_simt_gemv(dtype, out_dtype, accum_dtype):
    micro_k = 128 // tvm.DataType(dtype).bits
    block_k = 32 * micro_k
    use_dp4a = dtype == "int8" and accum_dtype == "int32"

    @T.prim_func
    def main(
        A: T.Tensor((1, 1024), dtype),
        B: T.Tensor((1024, 1024), dtype),
        Bias: T.Tensor((1024,), out_dtype),
        C: T.Tensor((1, 1024), out_dtype),
    ):
        with T.Kernel(256, 1, threads=(32, 4)) as (bx, by):
            a = T.alloc_local((micro_k,), dtype)
            b = T.alloc_local((micro_k,), dtype)
            accum = T.alloc_local((1,), accum_dtype)
            reduced = T.alloc_local((1,), accum_dtype)
            kr, ni = T.get_thread_binding(0), T.get_thread_binding(1)
            T.clear(accum)
            for ko in T.serial(T.ceildiv(1024, block_k)):
                for v in T.vectorized(micro_k):
                    a[v] = A[by, ko * block_k + kr * micro_k + v]
                for v in T.vectorized(micro_k):
                    b[v] = B[bx * 4 + ni, ko * block_k + kr * micro_k + v]
                if use_dp4a:
                    for ki in T.serial(micro_k // 4):
                        T.dp4a(a[ki * 4], b[ki * 4], accum[0])
                else:
                    for ki in T.serial(micro_k):
                        accum[0] += a[ki].astype(accum_dtype) * b[ki].astype(accum_dtype)
            with T.attr(
                T.comm_reducer(lambda x, y: x + y, [T.cast(0, accum_dtype)]),
                "reduce_scope",
                T.reinterpret(T.uint64(0), dtype="handle"),
            ):
                T.evaluate(T.tvm_thread_allreduce(T.uint32(1), accum[0], True, reduced[0], kr, dtype="handle"))
            if kr == 0:
                C[by, bx * 4 + ni] = reduced[0]

    return apply_simplify(main)


def _check_handwritten_simt_gemv(dtype, out_dtype, accum_dtype):
    compiled = tilelang.compile(_handwritten_simt_gemv(dtype, out_dtype, accum_dtype), target="musa")
    torch_dtype = getattr(torch, dtype)
    if dtype == "int8":
        a, b = [torch.randint(-128, 128, shape, dtype=torch.int8).to("musa") for shape in ((1, 1024), (1024, 1024))]
    elif dtype.startswith("float8"):
        a, b = [torch.randn(shape).to(torch_dtype).to("musa") for shape in ((1, 1024), (1024, 1024))]
    else:
        a, b = [torch.randn(shape).to(torch_dtype).to("musa") - 0.5 for shape in ((1, 1024), (1024, 1024))]
    c = torch.zeros((1, 1024), device="musa", dtype=getattr(torch, out_dtype))
    # apply_simplify removes the unused bias before compilation. Preserve the
    # resulting three-argument signature, not an adapter-side argument filter.
    assert len(compiled.prim_func.params) == 3
    compiled(a, b, c)
    reference = (a.float() @ b.T.float()).to(getattr(torch, out_dtype))
    tilelang.testing.torch_assert_close(c, reference, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa
def test_handwritten_simt_gemv_half_and_dp4a():
    _check_handwritten_simt_gemv("float16", "float16", "float16")
    _check_handwritten_simt_gemv("int8", "int32", "int32")


def _kernel(m=16, n=16, k=16, threads=128, transpose_a=False, transpose_b=False, clear=True, offset=0):
    a_shape = (k, m) if transpose_a else (m, k)
    b_shape = (n, k) if transpose_b else (k, n)

    @T.prim_func
    def kernel(A: T.Tensor(a_shape, T.float32), B: T.Tensor(b_shape, T.float32), C: T.Tensor((m, n), T.float32)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            if tx >= offset:
                shared_a = T.alloc_shared(a_shape, T.float32)
                shared_b = T.alloc_shared(b_shape, T.float32)
                local_c = T.alloc_fragment((m, n), T.float32)
                T.copy(A, shared_a, prefer_instruction="sync")
                T.copy(B, shared_b, prefer_instruction="sync")
                if not clear:
                    T.fill(local_c, 3.0)
                T.gemm(shared_a, shared_b, local_c, transpose_A=transpose_a, transpose_B=transpose_b, clear_accum=clear)
                T.copy(local_c, C, prefer_instruction="sync")

    return kernel


@tilelang.testing.requires_musa
@pytest.mark.parametrize("transpose_a,transpose_b", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("shape", [(16, 16, 16, 128, 0), (13, 19, 17, 64, 0), (16, 32, 23, 96, 32)])
def test_gemm_fma_fp32(shape, clear, transpose_a, transpose_b):
    m, n, k, threads, offset = shape
    compiled = tilelang.compile(
        _kernel(m, n, k, threads, transpose_a, transpose_b, clear, offset),
        out_idx=[2],
        target=_TARGET,
        execution_backend="tvm_ffi",
    )
    source = compiled.get_kernel_source()
    assert "sqmma" not in source and "wmma" not in source
    assert "tfloat32" not in source and "tf32" not in source
    generator = torch.Generator().manual_seed(17)
    a = torch.randn((m, k), generator=generator)
    b = torch.randn((k, n), generator=generator)
    a = a.T.contiguous() if transpose_a else a
    b = b.T.contiguous() if transpose_b else b
    reference = (a.T if transpose_a else a).double() @ (b.T if transpose_b else b).double()
    if not clear:
        reference += 3
    result = compiled(a.to("musa"), b.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), reference.float(), atol=1e-5, rtol=2e-6)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("clear", [False, True])
def test_gemm_fma_regions_preserve_surroundings(clear):
    @T.prim_func
    def kernel(A: T.Tensor((20, 24), T.float32), B: T.Tensor((24, 40), T.float32), C: T.Tensor((32, 64), T.float32)):
        with T.Kernel(1, threads=128):
            sa = T.alloc_shared((20, 24), T.float32)
            sb = T.alloc_shared((24, 40), T.float32)
            local = T.alloc_fragment((32, 64), T.float32)
            T.copy(A, sa, prefer_instruction="sync")
            T.copy(B, sb, prefer_instruction="sync")
            T.fill(local, 3.0)
            T.gemm(sa[2:18, 3:20], sb[4:21, 5:37], local[7:23, 11:43], clear_accum=clear)
            T.copy(local, C, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, out_idx=[2], target=_TARGET, execution_backend="tvm_ffi")
    generator = torch.Generator().manual_seed(19)
    a = torch.randn((20, 24), generator=generator)
    b = torch.randn((24, 40), generator=generator)
    reference = torch.full((32, 64), 3.0)
    reference[7:23, 11:43] = (a[2:18, 3:20].double() @ b[4:21, 5:37].double()).float() + (0 if clear else 3)
    result = compiled(a.to("musa"), b.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), reference, atol=1e-5, rtol=2e-6)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("stage", [0, 1])
def test_gemm_fma_leading_dimensions(stage):
    @T.prim_func
    def kernel(A: T.Tensor((2, 13, 17), T.float32), B: T.Tensor((2, 17, 19), T.float32), C: T.Tensor((2, 13, 19), T.float32)):
        with T.Kernel(1, threads=64):
            sa = T.alloc_shared((2, 13, 17), T.float32)
            sb = T.alloc_shared((2, 17, 19), T.float32)
            local = T.alloc_fragment((2, 13, 19), T.float32)
            T.copy(A, sa, prefer_instruction="sync")
            T.copy(B, sb, prefer_instruction="sync")
            T.fill(local, 7.0)
            T.gemm(sa[stage, :, :], sb[stage, :, :], local[stage, :, :], clear_accum=True)
            T.copy(local, C, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, out_idx=[2], target=_TARGET, execution_backend="tvm_ffi")
    generator = torch.Generator().manual_seed(29)
    a = torch.randn((2, 13, 17), generator=generator)
    b = torch.randn((2, 17, 19), generator=generator)
    reference = torch.full((2, 13, 19), 7.0)
    reference[stage] = (a[stage].double() @ b[stage].double()).float()
    result = compiled(a.to("musa"), b.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), reference, atol=1e-5, rtol=2e-6)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("disable_ws", [False, True])
def test_gemm_fma_pipeline(disable_ws):
    @T.prim_func
    def kernel(A: T.Tensor((16, 48), T.float32), B: T.Tensor((48, 32), T.float32), C: T.Tensor((16, 32), T.float32)):
        with T.Kernel(1, threads=128):
            sa = T.alloc_shared((16, 16), T.float32)
            sb = T.alloc_shared((16, 32), T.float32)
            local = T.alloc_fragment((16, 32), T.float32)
            T.clear(local)
            for k in T.Pipelined(3, num_stages=2):
                T.copy(A[:, k * 16 : (k + 1) * 16], sa)
                T.copy(B[k * 16 : (k + 1) * 16, :], sb)
                T.gemm(sa, sb, local)
            T.copy(local, C, prefer_instruction="sync")

    config = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: disable_ws}
    compiled = tilelang.compile(kernel, out_idx=[2], target=_TARGET, execution_backend="tvm_ffi", pass_configs=config)
    if not disable_ws:
        # Two pure TME loads share one forward group: one producer arrival
        # and one consumer release, never an extra producer back-pressure arrive.
        assert compiled.get_kernel_source().count("tl::tme_barrier_arrive(") == 2
    generator = torch.Generator().manual_seed(31)
    a = torch.randn((16, 48), generator=generator)
    b = torch.randn((48, 32), generator=generator)
    device_a, device_b = a.to("musa"), b.to("musa")
    reference = (a.double() @ b.double()).float()
    for _ in range(20):
        result = compiled(device_a, device_b)
        torch.musa.synchronize()
        torch.testing.assert_close(result.cpu(), reference, atol=2e-5, rtol=3e-6)


@tilelang.testing.requires_musa
def test_gemm_fma_preserves_fp32_inputs():
    compiled = tilelang.compile(_kernel(16, 16, 32), out_idx=[2], target=_TARGET, execution_backend="tvm_ffi")
    a = 1 + (torch.arange(16 * 32, dtype=torch.float32).reshape(16, 32) % 7 + 1) * 2**-13
    b = 1 + (torch.arange(32 * 16, dtype=torch.float32).reshape(32, 16) % 5 + 1) * 2**-14
    result = compiled(a.to("musa"), b.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), (a.double() @ b.double()).float(), atol=1e-5, rtol=2e-7)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("instruction", ["sqmma", "wmma"])
def test_explicit_matrix_instruction_does_not_fall_back_to_fma(instruction):
    gemm = T.sqmma_gemm if instruction == "sqmma" else T.wmma_gemm

    @T.prim_func
    def kernel(A: T.Tensor((16, 16), T.float32), B: T.Tensor((16, 16), T.float32), C: T.Tensor((16, 16), T.float32)):
        with T.Kernel(1, threads=128):
            sa = T.alloc_shared((16, 16), T.float32)
            sb = T.alloc_shared((16, 16), T.float32)
            local = T.alloc_fragment((16, 16), T.float32)
            T.copy(A, sa, prefer_instruction="sync")
            T.copy(B, sb, prefer_instruction="sync")
            gemm(sa, sb, local, clear_accum=True)
            if instruction == "sqmma":
                T.wait_sqmma()
            T.copy(local, C, prefer_instruction="sync")

    with pytest.raises(Exception, match="[Ss][Qq][Mm][Mm][Aa]|[Ww][Mm][Mm][Aa]"):
        tilelang.compile(kernel, out_idx=[2], target=_TARGET, execution_backend="tvm_ffi")
