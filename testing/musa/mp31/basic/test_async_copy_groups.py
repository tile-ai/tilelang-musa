import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tvm import tirx


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("tail", [False, True])
def test_legacy_async_copy_user_groups_inside_vector_loop(tail):
    size = 127 if tail else 128

    @T.prim_func
    def program(A: T.Tensor((size,), T.int32), B: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), T.int32)
            T.fill(shared, 0)
            T.sync_threads()
            tx = T.get_thread_binding()
            for v in T.vectorized(4):
                if tx * 4 + v < size:
                    T.copy(A[tx * 4 + v], shared[tx * 4 + v], force_async_copy=True)
                    T.async_copy_commit_group(4)
                    T.async_copy_wait_group(4)
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    kernel = tilelang.compile(
        program, target="musa", out_idx=[1],
        pass_configs={"tl.disable_thread_storage_sync": True, "tl.disable_warp_specialized": True},
    )
    source = kernel.get_kernel_source()
    assert ("tl::cp_async_gs<4>" if tail else "tl::cp_async_gs<16>") in source
    assert "tl::async_copy_commit_group<4>" in source
    assert "tl::async_copy_wait_group<4>" in source
    assert "tl::cp_async_wait<" not in source
    values = torch.arange(size, dtype=torch.int32, device="musa")
    expected = torch.zeros(128, dtype=torch.int32, device="musa")
    expected[:size] = values
    torch.testing.assert_close(kernel(values), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("robust", [False, True])
def test_legacy_async_copy_vector_packet_with_user_group(robust):
    @T.prim_func
    def program(A: T.Tensor((256,), T.float16), B: T.Tensor((256,), T.float16)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((256,), T.float16)
            tx = T.get_thread_binding()
            desc = T.make_robust_desc(T.address_of(A[0]), 256)
            for v in T.vectorized(8):
                T.copy(A[tx * 8 + v], shared[tx * 8 + v], force_async_copy=True,
                       src_robust_desc=desc if robust else None)
            T.async_copy_commit_group(0)
            T.async_copy_wait_group(0)
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    kernel = tilelang.compile(
        program, target="musa", out_idx=[1],
        pass_configs={"tl.disable_thread_storage_sync": True, "tl.disable_warp_specialized": True},
    )
    source = kernel.get_kernel_source()
    assert ("tl::cp_async_gs_robust<16>" if robust else "tl::cp_async_gs<16>") in source
    assert "tl::cp_async_wait<" not in source
    values = torch.arange(256, dtype=torch.float16, device="musa")
    expected = values.clone()
    if robust:
        expected[128:] = 0
    torch.testing.assert_close(kernel(values), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("mutation", ["none", "direct", "alias", "escaped", "access_ptr", "shared", "volatile"])
def test_async_copy_guard_merge_requires_invariant_private_state(mutation):
    state = tirx.decl_buffer((1,), "int32", "state", scope="shared" if mutation == "shared" else "local")
    same_data = tirx.decl_buffer((1,), "int32", "alias", data=state.data, scope="local")
    condition = state[0] > 0
    group = tirx.Evaluate(T.async_copy_commit_group(0))
    first = (
        tirx.BufferStore(same_data if mutation == "alias" else state, 0, [0])
        if mutation in ("direct", "alias") else tirx.Evaluate(0)
    )
    body = tirx.SeqStmt([
        tirx.IfThenElse(condition, first, None),
        tirx.IfThenElse(condition, group, None),
    ])
    if mutation in ("escaped", "access_ptr"):
        pointer = T.address_of(state[0]) if mutation == "escaped" else T.access_ptr(state[0], "rw", 1)
        body = tirx.SeqStmt([tirx.Evaluate(tirx.call_extern("void", "escape", pointer)), body])
    if mutation == "volatile":
        body = tirx.AttrStmt(state.data, "volatile_scope", 1, body)
    target = tvm.target.Target({"kind": "musa"})
    mod = tvm.IRModule({"main": tirx.PrimFunc([], body).with_attr("target", target)})
    result = tilelang.musa.transform.MergeAsyncCopyGuards()(mod)
    if mutation == "none":
        assert isinstance(result["main"].body, tirx.IfThenElse)
    else:
        tvm.ir.assert_structural_equal(result, mod)
