"""Compare pipelined FP16 GEMM with torch.mm on MP31."""

import pytest
import torch
import torch_musa  # noqa: F401

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.profiler import do_bench


SIZE_CASES = [(8192, 7168, 2048), (8192, 7168, 4096), (8192, 7168, 8192), (8192, 7168, 16384)]
BLOCK_M, BLOCK_N, BLOCK_K = 256, 256, 64
NUM_STAGES = 3
THREADS = 512


@tilelang.jit(
    target="musa",
    execution_backend="cython",
    pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False},
)
def matmul(A, B, block_M, block_N, block_K, num_stages, threads):
    M, N, K = T.const("M N K")
    A: T.Tensor((M, K), "float16")
    B: T.Tensor((K, N), "float16")
    C = T.empty((M, N), "float16")

    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
        T.use_swizzle(panel_size=4, order="column")
        A_shared = T.alloc_shared((block_M, block_K), "float16")
        B_shared = T.alloc_shared((block_K, block_N), "float16")
        C_local = T.alloc_fragment((block_M, block_N), "float32")
        T.clear(C_local)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
            T.copy(A[by * block_M, k * block_K], A_shared)
            T.copy(B[k * block_K, bx * block_N], B_shared)
            T.gemm(A_shared, B_shared, C_local, policy=T.GemmWarpPolicy.Square)
        T.copy(C_local, C[by * block_M, bx * block_N])

    return C


def get_tflops(latency_ms, M, N, K):
    return 2.0 * M * N * K / (latency_ms * 1e-3) / 1e12


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.perf
@pytest.mark.parametrize("M,N,K", SIZE_CASES)
def test_dense_fp16_gemm(M, N, K):
    torch.manual_seed(0)
    A = torch.randn((M, K), dtype=torch.float16, device="musa")
    B = torch.randn((K, N), dtype=torch.float16, device="musa")
    kernel = matmul.compile(
        M=M,
        N=N,
        K=K,
        block_M=BLOCK_M,
        block_N=BLOCK_N,
        block_K=BLOCK_K,
        num_stages=NUM_STAGES,
        threads=THREADS,
    )
    ref_out = torch.mm(A, B)
    C = kernel(A, B)
    torch.testing.assert_close(C, ref_out, rtol=1.25e-1, atol=1.25e-1)
    del C, ref_out

    ms_torch = do_bench(lambda: torch.mm(A, B), warmup=25, rep=100)
    ms_tilelang = do_bench(lambda: kernel(A, B), warmup=25, rep=100)
    print(
        f"\nelem_type={A.dtype}, M={M}, N={N}, K={K}, "
        f"BLOCK_M={BLOCK_M}, BLOCK_N={BLOCK_N}, BLOCK_K={BLOCK_K}, "
        f"num_stages={NUM_STAGES}, threads={THREADS}"
    )
    print(f"torch latency: {ms_torch:.4f} ms")
    print(f"tilelang kernel latency: {ms_tilelang:.4f} ms")
    print(f"torch tflops: {get_tflops(ms_torch, M, N, K):.4f}")
    print(f"tilelang kernel tflops: {get_tflops(ms_tilelang, M, N, K):.4f}")
    print(f"tilelang2torch speed_up: {ms_torch / ms_tilelang:.6f}")
