import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


_TARGET = {"kind": "musa", "arch": "mp_31"}
_CONFIG = {
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}


def _nested_kernel():
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.int32), B: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128,), T.int32)
            barriers = T.alloc_barrier([64, 64])
            tx = T.get_thread_binding()
            for step in T.serial(5):
                shared[tx] = A[tx] + step
                T.call_extern("void", "__threadfence_block")
                # Runtime indexing selects one of two independent warp groups.
                T.barrier_arrive(barriers[tx // 64])
                T.barrier_wait(barriers[tx // 64], 0)
                B[tx] = shared[tx ^ 32]
                T.call_extern("void", "__threadfence_block")
                T.barrier_arrive(barriers[tx // 64])
                T.barrier_wait(barriers[tx // 64], 1)
            with T.sblock():
                nested = T.alloc_barrier(32)
                if tx < 32:
                    T.barrier_arrive(nested[0])
                T.barrier_wait(nested[0], 0)

    return kernel


def _lower(func):
    target = tvm.target.Target(_TARGET)
    with target, tvm.transform.PassContext(config=_CONFIG):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_shared_barrier_nested_dynamic_index():
    func = _nested_kernel()
    source = _lower(func)
    assert source.count("tl::tme_barrier_record(") == 1
    assert "tl::tme_barrier_record(3);" in source
    assert "tl::tme_barrier_init_arrival(1," in source
    assert "tl::tme_barrier_init_arrival(2," in source
    assert "tl::tme_barrier_init_arrival(3," in source
    assert "barrier_alloc" not in source
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi", pass_configs=_CONFIG)
    src = (torch.arange(128, dtype=torch.int32) * 17 - 91).to("musa")
    for _ in range(3):
        dst = compiled(src)
        torch.musa.synchronize()
        torch.testing.assert_close(dst.cpu(), src.cpu()[torch.arange(128, dtype=torch.int64) ^ 32] + 4, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_shared_barrier_multiple_kernels():
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.int32), B: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            barrier = T.alloc_barrier(128)
            B[tx] = A[tx] + 1
            T.barrier_arrive(barrier[0])
            T.barrier_wait(barrier[0], 0)
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            barrier2 = T.alloc_barrier([128, 128])
            B[tx] = B[tx] + 2
            T.barrier_arrive(barrier2[1])
            T.barrier_wait(barrier2[1], 0)

    source = _lower(kernel)
    assert source.count("tl::tme_barrier_record(") == 2
    assert "tl::tme_barrier_record(1);" in source
    assert "tl::tme_barrier_record(2);" in source
    assert "barrier_alloc" not in source
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi", pass_configs=_CONFIG)
    src = torch.arange(128, dtype=torch.int32).to("musa")
    dst = compiled(src)
    torch.musa.synchronize()
    torch.testing.assert_close(dst.cpu(), src.cpu() + 3, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("index", [-3, 2])
def test_shared_barrier_reject_static_oob(index):
    @T.prim_func
    def kernel(B: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            barriers = T.alloc_barrier([128, 128])
            T.barrier_arrive(barriers[index])
            T.barrier_wait(barriers[index], 0)
            B[T.get_thread_binding()] = 0

    with pytest.raises(Exception, match="barrier index out of range"):
        _lower(kernel)
