import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tvm import tirx


_CONFIG = {
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
}


def _kernel(threads=128, aliases=False):
    n = threads * 4

    @T.prim_func
    def kernel(A: T.Tensor((4, n), T.float32), B: T.Tensor((4, n), T.float32), enabled: T.int32):
        with T.Kernel(4, threads=threads) as block:
            first = T.alloc_shared((n,), T.float32)
            second = T.alloc_shared((n,), T.float32)
            tx = T.get_thread_binding()
            for iteration in T.serial(2):
                T.async_copy(A[block, 0:n], first)
                if aliases:
                    T.ldlms_crossbb_commit_0()
                else:
                    T.async_copy_commit_group(7)
                T.sched_boundary()
                T.async_copy(A[block, 0:n], second)
                if aliases:
                    T.ldlms_crossbb_commit_1()
                    T.ldlms_crossbb_wait_0()
                else:
                    T.async_copy_commit_group(19)
                    T.async_copy_wait_group(7)
                # Group waits are thread-local; consumers below read values
                # written by adjacent threads, so use an explicit block barrier.
                T.sync_threads()
                for i in T.serial(4):
                    B[block, tx + i * threads] = first[(tx ^ 1) + i * threads] * T.float32(enabled) + T.float32(iteration)
                if aliases:
                    T.ldlms_crossbb_wait_1()
                else:
                    T.async_copy_wait_group(19)
                T.sync_threads()
                for i in T.serial(4):
                    B[block, tx + i * threads] += second[tx + i * threads]
                T.sync_threads()

    return kernel


def _lower(func):
    target = tvm.target.Target({"kind": "musa"})
    with target, tvm.transform.PassContext(config=_CONFIG):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


@tilelang.testing.requires_musa
def test_async_schedule_exports():
    assert T.sched_boundary is M.sched_boundary
    assert T.sched_boundary().op.name == "tl.musa.sched_boundary"
    for name in ("async_copy_commit_group", "async_copy_wait_group"):
        assert getattr(T, name) is getattr(M, name)
        for group in (0, 1, 17, 0x7FFFFFFF, tirx.IntImm("int32", 3)):
            call = getattr(T, name)(group)
            assert call.op.name == "tl.musa." + name
            assert int(call.args[0]) == int(group)
    for group in (0, 1):
        for action in ("commit", "wait"):
            alias = getattr(T, f"ldlms_crossbb_{action}_{group}")
            assert alias is getattr(M, f"ldlms_crossbb_{action}_{group}")
            tvm.ir.assert_structural_equal(alias(), getattr(T, f"async_copy_{action}_group")(group))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", ["async_copy_commit_group", "async_copy_wait_group"])
@pytest.mark.parametrize("group", [True, False, 1.5, "0", None, tirx.Var("id", "int32"), tirx.IntImm("bool", 1)])
def test_async_schedule_reject_noninteger(name, group):
    with pytest.raises(TypeError, match="compile-time integer"):
        getattr(T, name)(group)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", ["async_copy_commit_group", "async_copy_wait_group"])
@pytest.mark.parametrize("group", [-1, 2**31, tirx.IntImm("int64", 2**32)])
def test_async_schedule_reject_out_of_range(name, group):
    with pytest.raises(ValueError, match="group_id must be in"):
        getattr(T, name)(group)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("threads", [32, 128, 256])
@pytest.mark.parametrize("aliases", [False, True])
@pytest.mark.parametrize("enabled", [0, 1])
def test_async_schedule_runtime(threads, aliases, enabled):
    func = _kernel(threads, aliases)
    source = _lower(func)
    assert "#include <tl_templates/musa/common/builtin.h>" in source
    assert "#include <tl_templates/musa/common/async_copy.h>" in source
    assert "tl::sched_boundary();" in source
    groups = (0, 1) if aliases else (7, 19)
    for group in groups:
        assert f"tl::async_copy_commit_group<{group}>();" in source
        assert f"tl::async_copy_wait_group<{group}>();" in source
    kernel = tilelang.compile(func, out_idx=[1], target={"kind": "musa"}, execution_backend="tvm_ffi", pass_configs=_CONFIG)
    src = torch.arange(4 * threads * 4, dtype=torch.float32).reshape(4, -1)
    dst = kernel(src.to("musa"), enabled)
    torch.musa.synchronize()
    partner = torch.arange(threads * 4, dtype=torch.int64) ^ 1
    expected = src + (src[:, partner] if enabled else 0) + 1
    torch.testing.assert_close(dst.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_sched_boundary_is_not_wait_or_barrier():
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.int32), B: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            B[tx] = A[tx]
            T.sched_boundary()

    source = _lower(kernel)
    assert source.count("tl::sched_boundary();") == 1
    assert "__syncthreads" not in source
    assert "cp_async_wait" not in source
    assert "fence_sys" not in source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("enabled", [0, 1])
def test_async_schedule_uniform_guard(enabled):
    @T.prim_func
    def kernel(A: T.Tensor((512,), T.float32), B: T.Tensor((512,), T.float32), active: T.int32):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((512,), T.float32)
            # Guard the complete non-empty group, not just its copy. In
            # particular, no commit is executed on the path with no async copy.
            if active != 0:
                T.async_copy(A, shared)
                T.async_copy_commit_group(3)
                T.sched_boundary()
                T.async_copy_wait_group(3)
            else:
                T.clear(shared)
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, out_idx=[1], target={"kind": "musa"}, execution_backend="tvm_ffi", pass_configs=_CONFIG)
    src = torch.arange(512, dtype=torch.float32)
    out = compiled(src.to("musa"), enabled)
    torch.musa.synchronize()
    torch.testing.assert_close(out.cpu(), src * enabled, atol=0, rtol=0)
