import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


FP8_DTYPES = [
    (torch.float8_e4m3fn, "float8_e4m3fn"),
    (torch.float8_e5m2, "float8_e5m2"),
]


def _make_tme_fp8_copy(dtype):
    @T.prim_func
    def kernel(A: T.Tensor((128,), dtype), C: T.Tensor((128,), dtype)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128,), dtype)
            barrier = T.alloc_barrier(128)
            T.tma_copy(A[0], shared, barrier=barrier)
            T.barrier_arrive(barrier)
            T.barrier_wait(barrier, 0)
            T.tma_copy(shared, C[0])
            T.tma_store_wait(0)

    return kernel


@pytest.mark.parametrize("torch_dtype, tilelang_dtype", FP8_DTYPES)
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_fp8_load_store(torch_dtype, tilelang_dtype):
    kernel = tilelang.compile(
        _make_tme_fp8_copy(tilelang_dtype),
        out_idx=-1,
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    values = torch.randn((128,), dtype=torch.float16, device="musa").to(torch_dtype)
    result = kernel(values)
    torch.musa.synchronize()
    torch.testing.assert_close(
        result.cpu().to(torch.float32),
        values.cpu().to(torch.float32),
        rtol=0.0,
        atol=0.0,
    )


def _make_pipelined_fp8_gemm(M, N, K, block_M, block_N, block_K, dtype, trans_b):
    @T.prim_func
    def kernel(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((N, K) if trans_b else (K, N), dtype),
        C: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=256) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_N, block_K) if trans_b else (block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), "float32")
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                T.copy(A[by * block_M, k * block_K], A_shared)
                if trans_b:
                    T.copy(B[bx * block_N, k * block_K], B_shared)
                    T.gemm(A_shared, B_shared, C_local, transpose_B=True)
                else:
                    T.copy(B[k * block_K, bx * block_N], B_shared)
                    T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return kernel


@pytest.mark.parametrize("torch_dtype, tilelang_dtype", FP8_DTYPES)
@pytest.mark.parametrize("trans_b", [True, False])
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_fp8_pipelined_ws_gemm(torch_dtype, tilelang_dtype, trans_b):
    M, N, K = 256, 256, 256
    kernel = tilelang.compile(
        _make_pipelined_fp8_gemm(M, N, K, 128, 128, 128, tilelang_dtype, trans_b),
        out_idx=-1,
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    src = kernel.get_kernel_source()
    assert "tl::tme_load(" in src
    assert "tl::sqmma_ss<" in src
    assert "cp_async" not in src

    torch.manual_seed(0)
    a = (torch.randn((M, K), dtype=torch.float16, device="musa") * 0.1).to(torch_dtype)
    b = (torch.randn((N, K) if trans_b else (K, N), dtype=torch.float16, device="musa") * 0.1).to(torch_dtype)
    out = kernel(a, b)
    torch.musa.synchronize()
    b_ref = b.t() if trans_b else b
    ref = torch.matmul(a.to(torch.float16), b_ref.to(torch.float16))
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)
