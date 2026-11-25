import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.backend.target import determine_target
from tvm import tirx


_TARGET = "musa"
_CONFIG = {
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dynamic", [False, True])
def test_shared_barrier_lowered_ids(dynamic):
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=128):
            barriers = T.alloc_barrier([128, 128, 128, 128] if dynamic else [128, 256])
            if dynamic:
                for k in T.serial(2):
                    T.barrier_arrive(barriers[k % 2])
                    T.ptx_arrive_barrier_expect_tx(barriers[k % 2 + 2], 64)
            else:
                T.barrier_arrive(barriers[0])
                T.ptx_arrive_barrier_expect_tx(barriers[1], 64)

    target = determine_target(_TARGET, return_object=True)
    with target, tvm.transform.PassContext(config=_CONFIG):
        artifact = tilelang.lower(kernel, target=target, enable_device_compile=False)
    source = artifact.kernel_source
    assert f"tl::tme_barrier_record({4 if dynamic else 2});" in source
    assert "barrier_alloc" not in source
    calls = []

    def visit(node):
        if isinstance(node, tirx.Call):
            calls.append(node)
        if isinstance(node, tirx.AllocBuffer):
            assert node.buffer.scope() != "shared.barrier"

    for function in artifact.device_mod.functions.values():
        tirx.stmt_functor.post_order_visit(function.body, visit)
    arrivals = [
        call
        for call in calls
        if getattr(call.op, "name", "")
        in {
            "tirx.ptx_arrive_barrier",
            "tirx.ptx_arrive_barrier_expect_tx",
        }
    ]
    assert len(arrivals) == 2
    assert all(not isinstance(call.args[0], tirx.BufferLoad) for call in arrivals)
    if dynamic:
        assert any(isinstance(call.args[0], tirx.Add) for call in arrivals)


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
    target = determine_target(_TARGET, return_object=True)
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

    # The common negative-index pass rejects an unwrappable index before
    # MUSA barrier lowering validates the remaining positive indices.
    error_type = ValueError if index < 0 else Exception
    message = (
        "LegalizeNegativeIndex: negative index -3 is out of range for extent 2"
        if index < 0
        else "barrier index out of range"
    )
    with pytest.raises(error_type, match=message):
        _lower(kernel)
