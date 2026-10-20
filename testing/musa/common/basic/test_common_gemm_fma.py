import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


_TARGET = {"kind": "musa", "arch": "mp_31"}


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
