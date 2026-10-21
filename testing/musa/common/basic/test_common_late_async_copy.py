"""Late conversion of ordinary copy loops, distinct from explicit Copy APIs."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


AUTO = "tl.enable_async_copy"
PREDICATED = "tl.disable_predicated_async_copy"
BASE = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}


def _compile(program, configs=None, out_idx=None):
    return tilelang.compile(
        program,
        out_idx=[1] if out_idx is None else out_idx,
        target="musa",
        execution_backend="tvm_ffi",
        pass_configs={**BASE, **(configs or {})},
    )


def _plain(dtype):
    @T.prim_func
    def program(A: T.Tensor((128,), dtype), B: T.Tensor((128,), dtype)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), dtype)
            for i in T.Parallel(128):
                shared[i] = A[i]
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    return program


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64", "int8", "int32", "int64"])
@pytest.mark.parametrize("enabled", [False, True])
def test_plain_loop_auto_async_copy(dtype, enabled):
    kernel = _compile(_plain(dtype), {AUTO: enabled})
    source = kernel.get_kernel_source()
    assert ("tl::cp_async_gs<" in source) == enabled
    if enabled:
        assert source.count("tl::cp_async_commit()") == 1
        assert source.count("tl::cp_async_wait<0>()") == 1
        assert source.index("tl::cp_async_wait<0>()") < source.index("__syncthreads()")
    values = (torch.arange(128) % 61).to(getattr(torch, dtype)).to("musa")
    torch.testing.assert_close(kernel(values), values, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_plain_loop_auto_async_copy_defaults_on():
    program = _plain("float32")
    assert _compile(program).get_kernel_source() == _compile(program, {AUTO: True}).get_kernel_source()


@tilelang.testing.requires_musa
def test_boolean_copy_keeps_storage_conversion():
    kernel = _compile(_plain("bool"))
    assert "tl::cp_async_gs" not in kernel.get_kernel_source()
    values = (torch.arange(128, device="musa") % 2) != 0
    torch.testing.assert_close(kernel(values), values, rtol=0, atol=0)


def _api(mode):
    @T.prim_func
    def program(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), T.float32)
            if mode == "async":
                T.async_copy(A, shared)
                T.ptx_wait_group(0)
            else:
                T.copy(A, shared, prefer_instruction=mode)
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    return program


@tilelang.testing.requires_musa
@pytest.mark.parametrize("mode", ["sync", "cp_async", "async"])
@pytest.mark.parametrize("enabled", [False, True])
def test_explicit_instruction_choices_are_preserved(mode, enabled):
    kernel = _compile(_api(mode), {AUTO: enabled})
    source = kernel.get_kernel_source()
    assert ("tl::cp_async_gs<" in source) == (mode != "sync")
    assert "disable_auto_async_copy" not in source
    if mode != "sync":
        assert source.count("tl::cp_async_wait<0>()") == 1
    values = torch.arange(128, device="musa", dtype=torch.float32)
    torch.testing.assert_close(kernel(values), values, rtol=0, atol=0)


def _predicate(uniform):
    @T.prim_func
    def program(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32), flag: T.int32):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), T.float32)
            for i in T.Parallel(128):
                if uniform:
                    shared[i] = T.if_then_else(flag != 0, A[i], 0)
                else:
                    shared[i] = T.if_then_else(i // 4 < 16, A[i], 0)
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    return program


@tilelang.testing.requires_musa
@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("disable_predicated", [False, True])
def test_uniform_and_per_thread_copy_predicates(uniform, disable_predicated):
    kernel = _compile(_predicate(uniform), {PREDICATED: disable_predicated})
    source = kernel.get_kernel_source()
    asynchronous = "tl::cp_async_gs" in source
    assert asynchronous == (uniform or not disable_predicated)
    values = torch.arange(128, dtype=torch.float32)
    for flag in (0, 1):
        expected = values.clone()
        if uniform:
            if flag == 0:
                expected.zero_()
        else:
            expected[64:] = 0
        torch.testing.assert_close(kernel(values.to("musa"), flag).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_default_predicate_policy_is_enabled():
    program = _predicate(False)
    assert _compile(program).get_kernel_source() == _compile(program, {PREDICATED: True}).get_kernel_source()


@tilelang.testing.requires_musa
def test_uniform_outer_branch_preserves_skipped_output():
    @T.prim_func
    def program(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32), flag: T.int32):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), T.float32)
            if flag != 0:
                for i in T.Parallel(128):
                    shared[i] = A[i]
                T.sync_threads()
                T.copy(shared, B, prefer_instruction="sync")

    kernel = _compile(program, out_idx=[])
    assert "tl::cp_async_gs<" in kernel.get_kernel_source()
    values = torch.arange(128, device="musa", dtype=torch.float32)
    output = torch.full_like(values, -777)
    kernel(values, output, 0)
    assert torch.all(output == -777).item()
    kernel(values, output, 1)
    torch.testing.assert_close(output, values, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("case", ["cast", "arithmetic", "unaligned", "partial_lanes"])
@pytest.mark.parametrize("disable_predicated", [False, True])
def test_plain_loop_fallback_and_scalar_tail_semantics(case, disable_predicated):
    dtype = "uint8" if case == "unaligned" else "float32"

    @T.prim_func
    def program(A: T.Tensor((132,), dtype), B: T.Tensor((128,), dtype)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), dtype)
            for i in T.Parallel(128):
                if case == "cast":
                    shared[i] = T.cast(T.cast(A[i], T.int32), T.float32)
                elif case == "arithmetic":
                    shared[i] = A[i] + 1
                elif case == "unaligned":
                    shared[i] = A[i + 1]
                else:
                    shared[i] = T.if_then_else(i < 123, A[i], 0)
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    kernel = _compile(program, {PREDICATED: disable_predicated})
    source = kernel.get_kernel_source()
    if case == "partial_lanes" and not disable_predicated:
        # The earlier vectorizer scalarizes this tail. Each 4-byte transfer
        # has its own predicate; it is not a masked wide transfer.
        assert "tl::cp_async_gs_conditional<4>" in source
        assert "tl::cp_async_gs_conditional<16>" not in source
    else:
        assert "tl::cp_async_gs" not in source
    values = torch.arange(132).to(getattr(torch, dtype))
    expected = values[1:129] if case == "unaligned" else values[:128].clone()
    if case == "arithmetic":
        expected += 1
    elif case == "partial_lanes":
        expected[123:] = 0
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("rounds", [2, 8, 64])
@pytest.mark.parametrize("enabled", [False, True])
def test_repeated_plain_loop_writes_preserve_final_value(rounds, enabled):
    @T.prim_func
    def program(A: T.Tensor((rounds, 4096), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), T.float32)
            for k in T.serial(rounds):
                for i in T.Parallel(128):
                    shared[i] = A[k, i]
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    kernel = _compile(program, {AUTO: enabled})
    values = torch.arange(rounds * 4096, dtype=torch.float32).reshape(rounds, 4096).to("musa")
    for _ in range(10):
        torch.testing.assert_close(kernel(values), values[-1, :128], rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_adjacent_plain_copy_regions_preserve_last_writer():
    @T.prim_func
    def program(A: T.Tensor((2, 128), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), T.float32)
            for i in T.Parallel(128):
                shared[i] = A[0, i]
            for i in T.Parallel(128):
                shared[i] = A[1, i]
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    kernel = _compile(program)
    values = torch.arange(256, dtype=torch.float32, device="musa").reshape(2, 128)
    for _ in range(10):
        torch.testing.assert_close(kernel(values), values[1], rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("scope", ["loop", "branch", "nested_loop"])
def test_copy_before_internally_completed_scope(scope):
    @T.prim_func
    def program(A: T.Tensor((4, 4096), T.float32), B: T.Tensor((128,), T.float32), flag: T.int32):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), T.float32)
            for i in T.Parallel(128):
                shared[i] = A[0, i]
            if scope == "loop":
                for k in T.serial(3):
                    for i in T.Parallel(128):
                        shared[i] = A[k + 1, i]
            elif scope == "nested_loop":
                for k in T.serial(2):
                    for j in T.serial(2):
                        for i in T.Parallel(128):
                            shared[i] = A[k * 2 + j, i]
            else:
                if flag != 0:
                    for i in T.Parallel(128):
                        shared[i] = A[1, i]
                else:
                    for i in T.Parallel(128):
                        shared[i] = A[2, i]
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    kernel = _compile(program)
    values = torch.arange(4 * 4096, dtype=torch.float32, device="musa").reshape(4, 4096)
    for flag in (0, 1):
        expected = values[1 if flag else 2, :128] if scope == "branch" else values[3, :128]
        for _ in range(10):
            torch.testing.assert_close(kernel(values, flag), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_raw_copy_completes_before_partial_group_wait():
    @T.prim_func
    def program(A: T.Tensor((2, 128), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), T.float32)
            for i in T.Parallel(128):
                shared[i] = A[0, i]
            T.ptx_wait_group(1)
            for i in T.Parallel(128):
                shared[i] = A[1, i]
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    kernel = _compile(program)
    source = kernel.get_kernel_source()
    assert source.index("tl::cp_async_wait<0>()") < source.index("tl::cp_async_wait<1>()")
    values = torch.arange(256, dtype=torch.float32, device="musa").reshape(2, 128)
    for _ in range(10):
        torch.testing.assert_close(kernel(values), values[1], rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_two_shared_destinations_remain_correct():
    @T.prim_func
    def program(A: T.Tensor((2, 128), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            first = T.alloc_shared((128,), T.float32)
            second = T.alloc_shared((128,), T.float32)
            for i in T.Parallel(128):
                first[i] = A[0, i]
            for i in T.Parallel(128):
                second[i] = A[1, i]
            T.sync_threads()
            for i in T.Parallel(128):
                B[i] = first[i] + second[i]

    kernel = _compile(program)
    values = torch.arange(256, dtype=torch.float32, device="musa").reshape(2, 128)
    torch.testing.assert_close(kernel(values), values[0] + values[1], rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("disable_predicated", [False, True])
def test_negative_zero_padding_is_not_replaced_by_zero_bits(dtype, enabled, disable_predicated):
    @T.prim_func
    def program(A: T.Tensor((128,), dtype), B: T.Tensor((128,), dtype), flag: T.int32):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), dtype)
            for i in T.Parallel(128):
                shared[i] = T.if_then_else(flag != 0, A[i], T.cast(-0.0, dtype))
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    kernel = _compile(program, {AUTO: enabled, PREDICATED: disable_predicated})
    assert "tl::cp_async_gs" not in kernel.get_kernel_source()
    values = torch.arange(128).to(getattr(torch, dtype))
    integer = {"float16": torch.int16, "bfloat16": torch.int16, "float32": torch.int32, "float64": torch.int64}[dtype]
    for flag in (0, 1):
        expected = values if flag else torch.full_like(values, -0.0)
        actual = kernel(values.to("musa"), flag).cpu()
        assert torch.equal(actual.view(integer), expected.view(integer))
