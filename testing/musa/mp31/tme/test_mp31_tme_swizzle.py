import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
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
        target={"kind": "musa", "arch": "mp_31"},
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

    compiled = tilelang.compile(main, out_idx=[2], target={"kind": "musa", "arch": "mp_31"}, execution_backend="tvm_ffi")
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
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    A = torch.randn((64, 128), dtype=torch.float16, device="musa")
    C = kernel(A)
    torch.testing.assert_close(C, A)
