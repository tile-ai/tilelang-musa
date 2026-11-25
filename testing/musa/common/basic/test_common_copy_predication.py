"""Unsafe predicate controls affect generated Copy checks, not user guards."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


COPY_FLAG = "tl.disable_safe_copy_predication"
ROBUST_FLAG = "tl.disable_safe_robust_copy_predication"
BASE_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}


def _compile(program, configs=None, out_idx=None):
    return tilelang.compile(
        program,
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
        out_idx=[1] if out_idx is None else out_idx,
        pass_configs={**BASE_CONFIGS, **(configs or {})},
    )


def _tail(dtype, mode, robust=True):
    element_bytes = 2 if dtype == "float16" else 4

    @T.prim_func
    def kernel(A: T.Tensor((18, 8), dtype), B: T.Tensor((32, 8), dtype)):
        with T.Kernel(2, threads=16) as pid:
            shared = T.alloc_shared((16, 8), dtype)
            if robust:
                desc = T.make_robust_desc(T.address_of(A[0, 0]), 18 * 8 * element_bytes)
                if mode == "async":
                    T.async_copy(A[pid * 16 : (pid + 1) * 16, :], shared, src_robust_desc=desc)
                else:
                    T.copy(A[pid * 16 : (pid + 1) * 16, :], shared, prefer_instruction=mode, src_robust_desc=desc)
            else:
                if mode == "async":
                    T.async_copy(A[pid * 16 : (pid + 1) * 16, :], shared)
                else:
                    T.copy(A[pid * 16 : (pid + 1) * 16, :], shared, prefer_instruction=mode)
            if mode == "async":
                T.ptx_wait_group(0)
            T.sync_threads()
            T.copy(shared, B[pid * 16 : (pid + 1) * 16, :], prefer_instruction="sync")

    return kernel


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("mode", ["sync", "cp_async", "async"])
@pytest.mark.parametrize("copy_off,robust_off", [(False, False), (True, False), (False, True), (True, True)])
def test_robust_descriptor_still_zero_fills(dtype, mode, copy_off, robust_off):
    kernel = _compile(_tail(dtype, mode), {COPY_FLAG: copy_off, ROBUST_FLAG: robust_off})
    source = kernel.get_kernel_source()
    if mode != "sync":
        conditional = "tl::cp_async_gs_robust_conditional<" in source
        assert conditional == (not copy_off and not robust_off)
        name = "tl::cp_async_gs_robust_conditional" if conditional else "tl::cp_async_gs_robust"
        assert f"{name}<16>" in source
    else:
        assert "tl::robust_load<" in source
    values = torch.arange(1, 145).reshape(18, 8).to(getattr(torch, dtype))
    expected = torch.zeros((32, 8), dtype=values.dtype)
    expected[:18] = values
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("mode", ["sync", "cp_async", "async"])
def test_robust_flag_does_not_remove_nonrobust_bounds(mode):
    program = _tail("float32", mode, robust=False)
    default = _compile(program)
    disabled = _compile(program, {ROBUST_FLAG: True})
    assert disabled.get_kernel_source() == default.get_kernel_source()
    values = torch.arange(1, 145, dtype=torch.float32).reshape(18, 8)
    expected = torch.zeros((32, 8))
    expected[:18] = values
    torch.testing.assert_close(disabled(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("mode", ["sync", "cp_async", "async"])
def test_predicate_control_defaults_are_false(mode):
    program = _tail("float32", mode)
    assert _compile(program).get_kernel_source() == _compile(program, {COPY_FLAG: False, ROBUST_FLAG: False}).get_kernel_source()


def _conditional_index(mode, robust):
    @T.prim_func
    def kernel(A: T.Tensor((512,), T.float16), B: T.Tensor((256,), T.float16), flag: T.int32):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((256,), T.float16)
            start = T.if_then_else(flag != 0, 1, 0) * 256
            if robust:
                desc = T.make_robust_desc(T.address_of(A[0]), 512 * 2)
                T.copy(A[start : start + 256], shared, prefer_instruction=mode, src_robust_desc=desc)
            else:
                T.copy(A[start : start + 256], shared, prefer_instruction=mode)
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    return kernel


@tilelang.testing.requires_musa
@pytest.mark.parametrize("mode", ["sync", "cp_async"])
@pytest.mark.parametrize("robust", [False, True])
@pytest.mark.parametrize("copy_off", [False, True])
def test_user_conditional_in_address_is_preserved(mode, robust, copy_off):
    kernel = _compile(_conditional_index(mode, robust), {COPY_FLAG: copy_off})
    values = torch.arange(512, dtype=torch.float16)
    for flag in (0, 1):
        actual = kernel(values.to("musa"), flag).cpu()
        torch.testing.assert_close(actual, values[flag * 256 : (flag + 1) * 256], rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("copy_off", [False, True])
def test_thread_padding_guard_is_preserved(copy_off):
    @T.prim_func
    def program(A: T.Tensor((137,), T.float32), B: T.Tensor((137,), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((137,), T.float32)
            T.copy(A, shared, prefer_instruction="sync")
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    kernel = _compile(program, {COPY_FLAG: copy_off}, out_idx=[])
    assert "if (" in kernel.get_kernel_source()
    a_backing = torch.full((145,), -333.0, device="musa")
    b_backing = torch.full((145,), -777.0, device="musa")
    a_backing[4:141] = torch.arange(137, device="musa", dtype=torch.float32)
    kernel(a_backing[4:141], b_backing[4:141])
    torch.testing.assert_close(b_backing[4:141], a_backing[4:141], rtol=0, atol=0)
    assert torch.all(b_backing[:4] == -777).item()
    assert torch.all(b_backing[141:] == -777).item()


@tilelang.testing.requires_musa
@pytest.mark.parametrize("copy_off", [False, True])
def test_outer_user_control_flow_is_preserved(copy_off):
    @T.prim_func
    def program(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32), flag: T.int32):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), T.float32)
            if flag != 0:
                T.copy(A, shared, prefer_instruction="sync")
                T.sync_threads()
                T.copy(shared, B, prefer_instruction="sync")

    kernel = _compile(program, {COPY_FLAG: copy_off}, out_idx=[])
    values = torch.arange(128, device="musa", dtype=torch.float32)
    output = torch.full_like(values, -777)
    kernel(values, output, 0)
    assert torch.all(output == -777).item()
    kernel(values, output, 1)
    torch.testing.assert_close(output, values, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("copy_off", [False, True])
def test_generated_destination_check_can_be_omitted(copy_off):
    @T.prim_func
    def program(A: T.Tensor((32, 8), T.float32), B: T.Tensor((18, 8), T.float32)):
        # Each tile fits B's shape; only the second block crosses its boundary.
        with T.Kernel(2, threads=16) as pid:
            shared = T.alloc_shared((16, 8), T.float32)
            T.copy(A[pid * 16 : (pid + 1) * 16, :], shared, prefer_instruction="sync")
            T.sync_threads()
            T.copy(shared, B[pid * 16 : (pid + 1) * 16, :], prefer_instruction="sync")

    kernel = _compile(program, {COPY_FLAG: copy_off}, out_idx=[])
    values = torch.arange(256, device="musa", dtype=torch.float32).reshape(32, 8)
    # The option is unsafe: provide physical storage for all writes, even
    # though B's logical extent is only 18. Never issue an actual OOB store.
    backing = torch.full((32, 8), -777.0, device="musa")
    kernel(values, backing[:18])
    torch.testing.assert_close(backing[:18], values[:18], rtol=0, atol=0)
    if copy_off:
        torch.testing.assert_close(backing[18:], values[18:], rtol=0, atol=0)
    else:
        assert torch.all(backing[18:] == -777).item()


@tilelang.testing.requires_musa
@pytest.mark.parametrize("copy_off", [False, True])
def test_local_copy_keeps_per_thread_ownership(copy_off):
    @T.prim_func
    def program(A: T.Tensor((64,), T.float32), B: T.Tensor((64,), T.float32)):
        with T.Kernel(1, threads=16):
            tid = T.get_thread_binding()
            local = T.alloc_local((4,), T.float32)
            T.copy(A[tid * 4 : tid * 4 + 4], local, prefer_instruction="sync")
            T.copy(local, B[tid * 4 : tid * 4 + 4], prefer_instruction="sync")

    kernel = _compile(program, {COPY_FLAG: copy_off})
    values = torch.arange(64, dtype=torch.float32, device="musa")
    torch.testing.assert_close(kernel(values), values, rtol=0, atol=0)
