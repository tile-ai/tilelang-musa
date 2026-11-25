"""Form wide global accesses without requiring a contiguous shared side."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


DISABLE = "tl.disable_vectorize_single_side"
ENABLE = "tl.enable_lower_ldgstg"
DTYPES = ["uint8", "int8", "int16", "int32", "float8_e4m3fn", "float16", "bfloat16", "float32", "float64", "int64"]


def _scalar_loop(dtype, width, direction, offset=0):
    @T.prim_func
    def program(A: T.Tensor((512,), dtype), B: T.Tensor((512,), dtype)):
        shared = T.alloc_buffer((512,), dtype, scope="shared")
        for tid in T.thread_binding(8, "threadIdx.x"):
            for i in T.unroll(width):
                if direction == "load":
                    shared[tid * (width + 1) + i] = A[tid * width + i + offset]
                else:
                    B[tid * width + i + offset] = shared[tid * (width + 1) + i]

    return program


def _apply(program, configs=None, lower=False, target="musa"):
    mod = tvm.IRModule.from_expr(program.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(tvm.target.Target(target))(mod)
    mod = tilelang.transform.FlattenBuffer()(mod)
    mod = tilelang.transform.VectorizeLoop()(mod)
    with tvm.transform.PassContext(config={ENABLE: True, **(configs or {})}):
        mod = tilelang.musa.transform.VectorizeSingleSide()(mod)
        if lower:
            mod = tilelang.musa.transform.LowerLDGSTG()(mod)
    return mod


def _wide_accesses(mod):
    result = []

    def visit(node):
        if (
            isinstance(node, (tvm.tirx.BufferLoad, tvm.tirx.BufferStore))
            and node.buffer.scope() == "global"
            and isinstance(node.indices[0], tvm.tirx.Ramp)
        ):
            result.append(node)

    tvm.tirx.stmt_functor.post_order_visit(mod["main"].body, visit)
    return result


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", [4, 8, 32])
@pytest.mark.parametrize("direction", ["load", "store"])
def test_single_side_vector_ir_and_ldgstg(dtype, width, direction):
    program = _scalar_loop(dtype, width, direction)
    mod = _apply(program)
    accesses = _wide_accesses(mod)
    assert len(accesses) == 1
    if direction == "store":
        assert isinstance(accesses[0].value, tvm.tirx.Shuffle)
    bits = min(128 if dtype == "int16" else 256, width * tvm.DataType(dtype).bits)
    assert accesses[0].indices[0].dtype.lanes * tvm.DataType(dtype).bits == bits
    assert "tl.ldg" not in mod.script() and "tl.stg" not in mod.script()
    intrinsic = ("ldg" if direction == "load" else "stg") + str(bits)
    assert intrinsic in _apply(program, lower=True).script()


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["uint8", "float8_e4m3fn"])
@pytest.mark.parametrize("direction", ["load", "store"])
@pytest.mark.parametrize("configs", [{ENABLE: False}, {DISABLE: True}, {"tirx.disable_vectorize": True}])
def test_single_side_controls_keep_scalar_copy(dtype, direction, configs):
    assert not _wide_accesses(_apply(_scalar_loop(dtype, 4, direction), configs))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["uint8", "float8_e4m3fn"])
@pytest.mark.parametrize("direction", ["load", "store"])
def test_single_side_rejects_unaligned_global_access(dtype, direction):
    program = _scalar_loop(dtype, 4, direction, offset=1)
    assert not _wide_accesses(_apply(program))
    lowered = _apply(program, lower=True).script()
    assert "ldg32" not in lowered and "stg32" not in lowered


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["uint8", "float8_e4m3fn"])
def test_single_side_does_not_handle_other_targets_or_global_to_global(dtype):
    assert not _wide_accesses(_apply(_scalar_loop(dtype, 4, "store"), target="llvm"))

    @T.prim_func
    def program(A: T.Tensor((64,), dtype), B: T.Tensor((64,), dtype)):
        for tid in T.thread_binding(8, "threadIdx.x"):
            for i in T.unroll(8):
                B[tid * 8 + i] = A[tid * 8 + i]

    assert not _wide_accesses(_apply(program))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["uint8", "float8_e4m3fn"])
def test_single_side_uses_existing_alignment_assumptions(dtype):
    @T.prim_func
    def program(B: T.Tensor((1024,), dtype), stride: T.int32):
        T.assume(stride % 4 == 0)
        shared = T.alloc_buffer((128,), dtype, scope="shared")
        for tid in T.thread_binding(8, "threadIdx.x"):
            for i in T.unroll(8):
                B[tid * stride + i] = shared[tid * 13 + i // 4 * 8 + i % 4]

    mod = tvm.IRModule.from_expr(program.with_attr("global_symbol", "main"))
    program = tilelang.transform.InjectAssumes()(mod)["main"]
    accesses = _wide_accesses(_apply(program))
    assert accesses
    assert any(isinstance(node, tvm.tirx.BufferStore) and isinstance(node.value, tvm.tirx.Shuffle) for node in accesses)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("scope", ["volatile_scope", "tl.musa.source_robust_desc", "musa.lsu_copy_hints"])
def test_single_side_preserves_volatile_and_robust_regions(scope):
    program = _scalar_loop("float32", 4, "load")
    buffer = program.buffer_map[program.params[0]]
    value = tvm.tirx.const(1)
    if scope == "tl.musa.source_robust_desc":
        address = tvm.tirx.call_intrin("handle", "tirx.address_of", tvm.tirx.BufferLoad(buffer, [0]))
        value = T.make_robust_desc(address, 512 * 4)
    node = buffer.data
    if scope == "musa.lsu_copy_hints":
        node = [buffer.data, *(tvm.tirx.const(i) for i in (4, 2, 0, 0, 1))]
    body = tvm.tirx.AttrStmt(node, scope, value, program.body)
    assert not _wide_accesses(_apply(program.with_body(body)))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("guarded", [False, True])
def test_single_side_only_matches_unconditional_pure_copies(guarded):
    @T.prim_func
    def program(B: T.Tensor((64,), T.float32)):
        shared = T.alloc_buffer((96,), T.float32, scope="shared")
        for tid in T.thread_binding(8, "threadIdx.x"):
            for i in T.unroll(4):
                if guarded:
                    if i < 3:
                        B[tid * 4 + i] = shared[tid * 5 + i]
                else:
                    B[tid * 4 + i] = shared[tid * 5 + i] + 1

    assert not _wide_accesses(_apply(program))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["bool", "handle", "int4", "uint4", "float4_e2m1fn"])
def test_single_side_does_not_form_opaque_or_boolean_vectors(dtype):
    assert not _wide_accesses(_apply(_scalar_loop(dtype, 4, "load")))


def _runtime(dtype, width, direction):
    source_size = 8 * (width + 1) if direction == "store" else 8 * width

    @T.prim_func
    def program(A: T.Tensor((source_size,), dtype), B: T.Tensor((8 * width,), dtype)):
        with T.Kernel(1, threads=8):
            shared = T.alloc_shared((8 * (width + 1),), dtype)
            tid = T.get_thread_binding()
            if direction == "store":
                T.copy(A, shared, prefer_instruction="sync")
            else:
                for i in T.unroll(width):
                    shared[tid * (width + 1) + i] = A[tid * width + i]
            T.sync_threads()
            for i in T.unroll(width):
                B[tid * width + i] = shared[tid * (width + 1) + i]

    return program, source_size


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", [4, 8, 32])
@pytest.mark.parametrize("direction", ["load", "store"])
def test_single_side_runtime(dtype, width, direction):
    program, size = _runtime(dtype, width, direction)
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        target="musa",
        execution_backend="tvm_ffi",
        pass_configs={ENABLE: True, tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    source = kernel.get_kernel_source()
    bits = min(128 if dtype == "int16" else 256, width * tvm.DataType(dtype).bits)
    helper = "tl::load_global_" if direction == "load" else "tl::store_global_"
    assert helper + str(bits) + "(" in source
    values = (torch.arange(size) * 31 + 129) % 256 if dtype == "uint8" else torch.arange(size) % 61
    if dtype != "uint8":
        values -= 30
    values = values.to(getattr(torch, dtype))
    expected = values.reshape(8, width + 1)[:, :width].flatten() if direction == "store" else values
    actual = kernel(values.to("musa")).cpu()
    if dtype == "float8_e4m3fn":
        torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["uint8", "int8", "float8_e4m3fn", "float32"])
def test_gather_shuffle_reloads_after_shared_overwrite(dtype):
    @T.prim_func
    def program(A: T.Tensor((2, 40), dtype), B: T.Tensor((2, 32), dtype)):
        with T.Kernel(1, threads=8):
            shared = T.alloc_shared((40,), dtype)
            tid = T.get_thread_binding()
            T.copy(A[0, :], shared, prefer_instruction="sync")
            T.sync_threads()
            for i in T.unroll(4):
                B[0, tid * 4 + i] = shared[tid * 5 + i]
            T.sync_threads()
            T.copy(A[1, :], shared, prefer_instruction="sync")
            T.sync_threads()
            for i in T.unroll(4):
                B[1, tid * 4 + i] = shared[tid * 5 + i]

    kernel = tilelang.compile(
        program,
        out_idx=[1],
        target="musa",
        execution_backend="tvm_ffi",
        pass_configs={ENABLE: True, tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    values = torch.arange(80).reshape(2, 40).to(getattr(torch, dtype))
    actual = kernel(values.to("musa")).cpu()
    if dtype == "float8_e4m3fn":
        expected = values.view(torch.uint8).reshape(2, 8, 5)[:, :, :4].reshape(2, 32)
        assert torch.equal(actual.view(torch.uint8), expected)
    else:
        expected = values.reshape(2, 8, 5)[:, :, :4].reshape(2, 32)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_predicated_ldg_does_not_replace_negative_zero_padding(dtype):
    @T.prim_func
    def program(A: T.Tensor((128,), dtype), B: T.Tensor((128,), dtype), flag: T.int32):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), dtype)
            for i in T.Parallel(128):
                shared[i] = T.if_then_else(flag != 0, A[i], T.cast(-0.0, dtype))
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    kernel = tilelang.compile(
        program,
        out_idx=[1],
        target="musa",
        execution_backend="tvm_ffi",
        pass_configs={ENABLE: True, "tl.enable_lower_ldgstg_predicated": True},
    )
    assert "_conditional" not in kernel.get_kernel_source()
    integer = {"float16": torch.int16, "bfloat16": torch.int16, "float32": torch.int32, "float64": torch.int64}[dtype]
    values = torch.arange(128).to(getattr(torch, dtype)).to("musa")
    for flag in (0, 1):
        expected = values.cpu() if flag else torch.full((128,), -0.0, dtype=getattr(torch, dtype))
        actual = kernel(values, flag).cpu()
        assert torch.equal(actual.view(integer), expected.view(integer))
