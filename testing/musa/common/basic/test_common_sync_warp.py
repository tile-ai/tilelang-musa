import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.language.builtin as common_builtin
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tilelang.musa.language import builtin
from tvm import tirx


_N = 256
# Isolate the explicit primitive: automatic block barriers could hide a missing
# warp sync. These settings are a test choice, not a requirement of the API.
_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    # Automatic G2S conversion owns its waits independently of sync_warp.
    tilelang.PassConfigKey.TL_ENABLE_ASYNC_COPY: False,
}


@tilelang.testing.requires_musa
def test_single_warp_global_exchange():
    @T.prim_func
    def kernel(A: T.Tensor((1,), T.int32), B: T.Tensor((1,), T.int32)):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            if tx == 0:
                T.call_extern("void", "__nanosleep", 100)
                A[0] = -1
            T.sync_warp()
            if tx == 1:
                B[0] = A[0]

    compiled = tilelang.compile(kernel, target="musa", pass_configs=_PASS_CONFIGS)
    _check_source(compiled.get_kernel_source())
    a = torch.zeros((1,), dtype=torch.int32, device="musa")
    b = torch.full_like(a, 777)
    compiled(a, b)
    torch.testing.assert_close(b.cpu(), torch.tensor([-1], dtype=torch.int32), rtol=0, atol=0)


def _exchange_kernel(mask=None, kind="musa", only_first_warp=False):
    @T.prim_func
    def kernel(
        src: T.Tensor((_N,), T.int32),
        dst: T.Tensor((_N,), T.int32),
    ):
        with T.Kernel(1, threads=_N):
            shared = T.alloc_shared((_N,), T.int32)
            tx = T.get_thread_binding()
            if not only_first_warp or T.get_warp_idx() == 0:
                shared[tx] = src[tx]
                if kind == "storage":
                    T.tvm_storage_sync("warp")
                elif kind == "common":
                    common_builtin.sync_warp(mask)
                else:
                    T.sync_warp(mask)
                # Adjacent lanes belong to the same native warp on MP22/MP31.
                dst[tx] = shared[tx ^ 1]
            else:
                dst[tx] = src[tx]

    return kernel


@T.prim_func
def _dynamic_mask_kernel(
    src: T.Tensor((_N,), T.int32),
    dst: T.Tensor((_N,), T.int32),
    mask: T.uint32,
):
    with T.Kernel(1, threads=_N):
        shared = T.alloc_shared((_N,), T.int32)
        tx = T.get_thread_binding()
        shared[tx] = src[tx]
        T.sync_warp(mask)
        dst[tx] = shared[tx ^ 1]


def _lower(func):
    target = tvm.target.Target({"kind": "musa"})
    with target, tvm.transform.PassContext(config=_PASS_CONFIGS):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _check_source(source):
    assert "#include <tl_templates/musa/common/builtin.h>" in source
    assert source.count("tl::sync_warp(") == 1
    assert "__syncthreads" not in source
    assert "__syncwarp" not in source
    assert "wait_sqmma" not in source
    assert "cp_async_wait" not in source


def _run_exchange(func, *args, only_first_warp=False):
    kernel = tilelang.compile(
        func,
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
        pass_configs=_PASS_CONFIGS,
    )
    src = torch.arange(_N, dtype=torch.int32) * 7 + 3
    dst = kernel(src.to("musa"), *args)
    torch.musa.synchronize()
    indices = torch.arange(_N, dtype=torch.int64)
    if only_first_warp:
        major, _ = torch.musa.get_device_capability()
        warp_size = 128 if major <= 2 else 32
        indices[:warp_size] ^= 1
    else:
        indices ^= 1
    torch.testing.assert_close(dst.cpu(), src[indices], atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_musa_sync_warp_dialect_export():
    assert T.sync_warp is M.sync_warp is builtin.sync_warp
    assert "sync_warp" in M.__all__
    assert M.sync_warp is not common_builtin.sync_warp
    for mask in (None, 0xFFFFFFFF, 0xFFFF):
        call = T.sync_warp(mask)
        assert call.op.name == "tl.sync_warp"
        tvm.ir.assert_structural_equal(call, common_builtin.sync_warp(mask))
        assert len(call.args) == (0 if mask is None else 1)
        if mask is not None:
            assert int(call.args[0]) == mask
    mask = tirx.Var("mask", "uint32")
    assert T.sync_warp(mask).args[0].same_as(mask)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("mask", [None, 0xFFFFFFFF, 0xFFFF])
def test_musa_sync_warp_codegen(mask):
    # Partial masks are tested for argument forwarding only, not lane selection:
    # MTCC 5.2/5.3 ignores the SDK mask argument.
    source = _lower(_exchange_kernel(mask))
    _check_source(source)
    if mask is None:
        assert "tl::sync_warp();" in source
    else:
        assert str(mask) in source.split("tl::sync_warp(", 1)[1].split(";", 1)[0]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("mask", [None, 0xFFFFFFFF])
def test_musa_sync_warp_runtime(mask):
    _run_exchange(_exchange_kernel(mask))


@tilelang.testing.requires_musa
def test_musa_sync_warp_dynamic_mask():
    source = _lower(_dynamic_mask_kernel)
    _check_source(source)
    assert "tl::sync_warp(mask)" in source
    _run_exchange(_dynamic_mask_kernel, 0xFFFFFFFF)


@tilelang.testing.requires_musa
def test_musa_warp_storage_sync():
    func = _exchange_kernel(kind="storage")
    source = _lower(func)
    _check_source(source)
    assert "tl::sync_warp();" in source
    _run_exchange(func)


@tilelang.testing.requires_musa
def test_musa_sync_warp_common_frontend():
    func = _exchange_kernel(kind="common")
    _check_source(_lower(func))
    _run_exchange(func)


@tilelang.testing.requires_musa
def test_musa_sync_warp_does_not_wait_for_other_warps():
    # Only one native warp enters the branch, so a block barrier is invalid.
    func = _exchange_kernel(only_first_warp=True)
    _check_source(_lower(func))
    _run_exchange(func, only_first_warp=True)


if __name__ == "__main__":
    tilelang.testing.main()


@tilelang.testing.requires_musa
def test_single_warp_divergent_shared_access_has_no_block_barrier():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            shared = T.alloc_shared((32,), T.float32, scope="shared")
            if tx % 2 == 0:
                value = shared[tx]
                shared[tx ^ 1] = value

    # Preserve the original compile-only, intentionally uninitialized graph.
    compiled = tilelang.compile(kernel, target="musa")
    assert "__syncthreads" not in compiled.get_kernel_source()


@tilelang.testing.requires_musa
def test_shared_producer_guard_keeps_block_barrier_outside_branch():
    @T.prim_func
    def kernel(out: T.Tensor((512,), T.float32)):
        with T.Kernel(1, threads=512):
            first = T.alloc_shared((32,), T.float32)
            second = T.alloc_shared((32,), T.float32)
            tid = T.get_thread_binding()
            if tid < 32:
                first[tid] = tid
                second[tid] = tid
            out[tid] = first[tid % 32]

    compiled = tilelang.compile(kernel, target="musa", out_idx=[0])
    source = compiled.get_kernel_source()
    body = source[source.rfind('extern "C" __global__'):]
    assert "__syncthreads" in body
    # No CTA barrier may execute only in the 32-thread producer branch.
    import re

    assert not re.search(r"if\s*\([^{}]*\)\s*\{[^{}]*__syncthreads", body)
    torch.testing.assert_close(compiled().cpu(), torch.arange(512).remainder(32).float(), rtol=0, atol=0)
