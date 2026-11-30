
import tilelang

import pytest
import torch
from tvm import ir, tirx
from tvm.ir.transform import PassContext

import tilelang.language as T
import tilelang.testing
from tilelang import PassConfigKey, tvm
from tilelang.language import builtin
from tilelang.transform.pass_config import normalize_pass_configs

_NUM_THREADS = 1024
_DEFAULT_WARPS_PER_GROUP = 4
_SHUFFLE_ELECT_GROUP_THREADS = 256


def _make_empty_kernel():
    @T.prim_func
    def main():
        with T.Kernel(1, threads=1):
            T.evaluate(0)

    return main


@T.prim_func
def _intrin_kernel(A: T.Tensor((_NUM_THREADS, 6), "int32")):
    with T.Kernel(1, threads=_NUM_THREADS):
        tx = T.get_thread_binding()
        A[tx, 0] = T.get_lane_idx()
        A[tx, 1] = T.get_warp_idx_sync()
        A[tx, 2] = T.get_warp_idx()
        A[tx, 3] = T.get_warp_group_idx()
        A[tx, 4] = T.if_then_else(T.shuffle_elect(0), 1, 0)
        A[tx, 5] = T.if_then_else(T.shuffle_elect(_SHUFFLE_ELECT_GROUP_THREADS), 1, 0)


@tilelang.testing.requires_musa
def test_musa_common_intrin_template_codegen():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(_make_empty_kernel(), target=target, enable_device_compile=False)

    assert artifact.kernel_source is not None
    assert "#include <musa.h>" in artifact.kernel_source
    assert "#include <tl_templates/musa/common/intrin.h>" in artifact.kernel_source
    assert "__global__" in artifact.kernel_source


@tilelang.testing.requires_musa
def test_musa_common_intrin_runtime_values():
    kernel = tilelang.compile(
        _intrin_kernel,
        out_idx=[0],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    out = kernel()
    torch.musa.synchronize()

    warp_idx = out[:, 1].cpu()
    warp_size = int((warp_idx == 0).sum().item())

    idx = torch.arange(_NUM_THREADS, dtype=torch.int32)
    ref = torch.stack(
        [
            idx % warp_size,
            idx // warp_size,
            idx // warp_size,
            idx // (warp_size * _DEFAULT_WARPS_PER_GROUP),
        ],
        dim=1,
    )
    out_cpu = out.cpu()
    torch.testing.assert_close(out_cpu[:, :4], ref)

    block_elect = out_cpu[:, 4]
    assert int(block_elect.sum().item()) == 1
    assert torch.all((block_elect == 0) | (block_elect == 1))

    group_elect = out_cpu[:, 5].reshape(-1, _SHUFFLE_ELECT_GROUP_THREADS)
    torch.testing.assert_close(
        group_elect.sum(dim=1),
        torch.ones(_NUM_THREADS // _SHUFFLE_ELECT_GROUP_THREADS, dtype=torch.int64),
    )
    assert torch.all((group_elect == 0) | (group_elect == 1))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("operation", ["all", "any"])
@pytest.mark.parametrize("scope", ["global", "shared", "local"])
@pytest.mark.parametrize("count", [0, 1, 7])
def test_buffer_logical_predicate(operation, scope, count):
    predicate = T.all_of if operation == "all" else T.any_of

    @T.prim_func
    def kernel(A: T.Tensor((3, 9), T.bool), B: T.Tensor((3,), T.int32)):
        with T.Kernel(3, threads=32) as block:
            shared = T.alloc_shared((9,), T.bool)
            local = T.alloc_local((9,), T.bool)
            if scope == "shared":
                T.copy(A[block, :], shared, prefer_instruction="sync")
                T.sync_threads()
            if scope == "local":
                for i in T.serial(9):
                    local[i] = A[block, i]
            if T.get_thread_binding() == 0:
                if scope == "global":
                    B[block] = predicate(A[block, 1 : count + 1])
                elif scope == "shared":
                    B[block] = predicate(shared[1 : count + 1])
                else:
                    B[block] = predicate(local[1 : count + 1])

    compiled = tilelang.compile(kernel, out_idx=[1], target="musa")
    source = compiled.get_kernel_source()
    assert ("tl::All" if operation == "all" else "tl::Any") in source
    values = torch.ones((3, 9), dtype=torch.bool)
    values[1] = False
    values[2, 4] = False
    selected = values[:, 1 : count + 1]
    expected = (selected.all(dim=-1) if operation == "all" else selected.any(dim=-1)).int()
    torch.testing.assert_close(compiled(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "operation,threads,warp_size,warps_per_group",
    [
        ("lane", 128, None, None),
        ("lane", 256, 64, None),
        ("warp_sync", 128, None, None),
        ("warp_sync", 256, 16, None),
        ("warp", 128, None, None),
        ("warp", 320, 20, None),
        ("group", 128, None, None),
        ("group", 512, 32, 5),
        ("elect", 256, 64, None),
        ("elect", 128, 0, None),
    ],
)
def test_custom_warp_coordinates(operation, threads, warp_size, warps_per_group):
    @T.prim_func
    def kernel(output: T.Tensor((threads,), T.int32)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            if operation == "lane":
                output[tx] = T.get_lane_idx(warp_size)
            elif operation == "warp_sync":
                output[tx] = T.get_warp_idx_sync(warp_size)
            elif operation == "warp":
                output[tx] = T.get_warp_idx(warp_size)
            elif operation == "group":
                output[tx] = T.get_warp_group_idx(warp_size, warps_per_group)
            else:
                output[tx] = T.shuffle_elect(warp_size)

    compiled = tilelang.compile(kernel, target="musa", out_idx=[0])
    indices = torch.arange(threads, dtype=torch.int32)
    native_width = 128 if torch.musa.get_device_capability()[0] <= 2 else 32
    width = native_width if warp_size is None else warp_size
    if operation == "lane":
        expected = indices % width
    elif operation in ("warp", "warp_sync"):
        expected = indices // width
    elif operation == "group":
        expected = indices // (width * (4 if warps_per_group is None else warps_per_group))
    else:
        expected = ((indices == 0) if width == 0 else (indices % width == 0)).int()
    torch.testing.assert_close(compiled().cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_musa_mbarrier_exports_build_existing_intrinsics():
    barrier = tirx.decl_buffer((1,), "uint64", scope="shared.barrier")
    ir.assert_structural_equal(T.mbarrier_arrive(barrier[0]), builtin.barrier_arrive(barrier[0]))
    ir.assert_structural_equal(T.mbarrier_wait_parity(barrier[0], 0), builtin.barrier_wait(barrier[0], 0))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("width", [8, 32])
@pytest.mark.parametrize("dtype", ["float32", "int32"])
def test_legacy_mask_first_shuffle_matches_value_first(width, dtype):
    value = tirx.decl_buffer((1,), dtype)[0]
    ir.assert_structural_equal(
        T.shfl_sync(0xFFFFFFFF, value, 3, width),
        T.shfl_sync(value, 3, width=width, mask=0xFFFFFFFF),
    )


@tilelang.testing.requires_musa
def test_legacy_shuffle_default_width():
    value = tirx.Var("value", "float32")
    ir.assert_structural_equal(T.shfl_sync(0xFFFFFFFF, value, 0), T.shfl_sync(value, 0))


@tilelang.testing.requires_musa
def test_value_first_shuffle_accepts_literal():
    ir.assert_structural_equal(T.shfl_sync(7, 0), T.shfl_sync(tirx.IntImm("int32", 7), 0))


@tilelang.testing.requires_musa
def test_value_first_literal_with_variable_lane():
    lane = tirx.Var("lane", "int32")
    ir.assert_structural_equal(T.shfl_sync(7, lane), T.shfl_sync(tirx.IntImm("int32", 7), lane))


@tilelang.testing.requires_musa
def test_value_first_full_mask_literal_is_not_reinterpreted_as_mask():
    lane = tirx.Var("lane", "int32")
    ir.assert_structural_equal(T.shfl_sync(0xFFFFFFFF, lane), T.shfl_sync(tirx.IntImm("int64", 0xFFFFFFFF), lane))


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "key",
    [
        PassConfigKey.TL_ENABLE_MUSA_BURST,
        PassConfigKey.TL_ENABLE_REDUCE_BURST,
        PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION,
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
def test_musa_pass_config_reaches_backend(key, enabled):
    configs = normalize_pass_configs({key: enabled})
    with PassContext(config=configs) as ctx:
        assert bool(ctx.config[key.value]) == enabled


@tilelang.testing.requires_musa
@pytest.mark.parametrize("extent,offset,allowed", [(16, 0, True), (32, 0, False), (16, 4, False)])
def test_musa_local_projection_validation_is_backend_specific(extent, offset, allowed):
    from tilelang.musa.analysis import is_thread_local_projection

    i = tirx.Var("i", "int32")
    local = tirx.decl_buffer((4,), "float32", scope="local")
    out = tirx.decl_buffer((32,), "float32")
    body = tirx.For(i, offset, extent, tirx.ForKind.PARALLEL, tirx.BufferStore(out, local[i // 4], [i]))
    program = tirx.PrimFunc([out.data], body, buffer_map={out.data: out})
    mod = tvm.IRModule.from_expr(program)
    message = "Local buffer.*is indexed by T.Parallel loop variable"
    with pytest.raises(ValueError, match=message):
        tilelang.analysis.ParallelLocalIndexChecker()(mod)
    if allowed:
        tilelang.analysis.ParallelLocalIndexChecker(is_thread_local_projection)(mod)
    else:
        with pytest.raises(ValueError, match=message):
            tilelang.analysis.ParallelLocalIndexChecker(is_thread_local_projection)(mod)


@tilelang.jit
def _builtin_assumption(Output, topk: T.int32, mode: str):
    Output: T.Tensor((32, 4), T.int32)
    with T.Kernel(1, threads=32):
        tx = T.get_thread_binding()
        if mode == "branch":
            if topk > 0:
                T.builtin_assume(topk >= 64)
                for i in T.unroll(4):
                    Output[tx, i] = topk + tx + i
            else:
                for i in T.unroll(4):
                    Output[tx, i] = topk - tx - i
        elif mode == "loop":
            for i in T.serial(4):
                value = topk + i
                T.builtin_assume(value >= 64)
                Output[tx, i] = value + tx
        else:
            if mode == "tir":
                T.assume(topk >= 64)
            elif mode != "trailing":
                T.builtin_assume(topk >= 64)
                if mode == "both":
                    T.assume(topk >= 64)
            for i in T.unroll(4):
                if mode == "only":
                    Output[tx, i] = tx + i
                else:
                    Output[tx, i] = T.if_then_else(topk >= 64, topk + tx + i, -777)
            if mode == "trailing":
                T.builtin_assume(topk >= 64)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("mode", ["builtin", "tir", "both", "branch", "loop", "trailing", "only"])
def test_musa_builtin_assume(mode):
    output = torch.empty((32, 4), dtype=torch.int32, device="musa")
    kernel = _builtin_assumption.compile(output, 64, mode)
    source = kernel.get_kernel_source()
    assert ("__builtin_assume(" in source) == (mode != "tir"), source
    if mode in ["builtin", "tir", "both"]:
        # Only T.assume lets TileLang eliminate the impossible alternative.
        assert ("-777" in source) == (mode == "builtin"), source
    if mode == "branch":
        assert source.index("if (") < source.index("__builtin_assume(") < source.index("} else {"), source
    if mode == "only":
        assert any(p.name == "topk" for f in kernel.artifact.device_mod.functions.values() for p in f.params)
    tx = torch.arange(32, dtype=torch.int32, device="musa")[:, None]
    i = torch.arange(4, dtype=torch.int32, device="musa")[None, :]
    for topk in [64, 97, 0, -17] if mode == "branch" else [64, 97]:
        kernel(output, topk)
        expected = tx + i if mode == "only" else topk + tx + i
        if mode == "branch" and topk <= 0:
            expected = topk - tx - i
        torch.testing.assert_close(output, expected, atol=0, rtol=0)


@tilelang.jit
def _memory_assumption(Input, Output):
    Input: T.Tensor((32,), T.int32)
    Output: T.Tensor((32,), T.int32)
    with T.Kernel(1, threads=32):
        tx = T.get_thread_binding()
        T.builtin_assume(Input[tx] >= 64)
        Output[tx] = Input[tx] - 64


@tilelang.testing.requires_musa
def test_builtin_assume_memory_condition():
    inputs = torch.arange(32, dtype=torch.int32, device="musa") + 64
    output = torch.empty_like(inputs)
    kernel = _memory_assumption.compile(inputs, output)
    assert "__builtin_assume(" in kernel.get_kernel_source()
    kernel(inputs, output)
    torch.testing.assert_close(output, inputs - 64, atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("condition", [True, False])
def test_builtin_assume_frontend(condition):
    call = T.builtin_assume(condition)
    assert call.dtype.bits == 0 and call.dtype.lanes == 0
    assert call.op == tvm.ir.Op.get("tirx.call_extern")
    assert call.args[0].value == "__builtin_assume"
    assert call.args[1].dtype == "bool" and bool(call.args[1].value) == condition


@tilelang.testing.requires_musa
@pytest.mark.parametrize("condition", [1, 1.5, tirx.Broadcast(tirx.const(True, "bool"), 4)])
def test_builtin_assume_requires_boolean_scalar(condition):
    with pytest.raises(ValueError, match="scalar boolean"):
        T.builtin_assume(condition)

@tilelang.jit
def _vector_extern(A, Count, dtype: str, lanes: int):
    A: T.Tensor((32, lanes), dtype)
    Count: T.Tensor((32,), T.int32)
    Out = T.empty((32, lanes), dtype)
    vector_dtype = f"{dtype}x{lanes}"
    source = f"""
using extern_vec = {"_Float16" if dtype == "float16" else "float"}
    __attribute__((ext_vector_type({lanes})));
__device__ extern_vec extern_identity(const void *input, void *count) {{
  extern_vec result;
  __builtin_memcpy(&result, input, sizeof(result));
  *static_cast<int *>(count) += 1;
  return result;
}}
"""
    with T.Kernel(1, threads=32):
        T.import_source(source)
        tx = T.get_thread_binding()
        local = T.alloc_local((lanes,), dtype)
        vector = T.view(local, (1,), vector_dtype)
        vector[0] = T.call_extern(vector_dtype, "extern_identity", T.address_of(A[tx, 0]), T.address_of(Count[tx]))
        for i in T.unroll(lanes):
            Out[tx, i] = local[i]
    return Out


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("lanes", [2, 4])
def test_vector_extern_bits_and_call_count(dtype, lanes):
    # Include signed zero, infinities, subnormals and NaN payloads. Compare bits
    # so that conversion through float cannot hide a changed representation.
    if dtype == "float16":
        patterns = [0, -32768, 1, -32767, 15360, -17408, 31744, -1024, 32257, -511]
        bits_dtype, value_dtype = torch.int16, torch.float16
    else:
        patterns = [0, -2147483648, 1, -2147483647, 1065353216, -1082130432, 2139095040, -8388608, 2143289345, -4194303]
        bits_dtype, value_dtype = torch.int32, torch.float32
    bits = torch.tensor((patterns * (32 * lanes))[: 32 * lanes], dtype=bits_dtype).reshape(32, lanes)
    inp = bits.view(value_dtype).to("musa")
    count = torch.zeros(32, dtype=torch.int32, device="musa")
    actual = _vector_extern(inp, count, dtype, lanes)
    torch.testing.assert_close(actual.cpu().view(bits_dtype), bits, rtol=0, atol=0)
    torch.testing.assert_close(count.cpu(), torch.ones(32, dtype=torch.int32), rtol=0, atol=0)

@tilelang.jit
def multiply_high(A, B):
    N = T.const("N")
    A: T.Tensor((N,), T.uint32)
    B: T.Tensor((N,), T.uint32)
    Out = T.empty((N,), T.uint32)
    with T.Kernel(T.ceildiv(N, 128), threads=128) as bx:
        i = bx * 128 + T.get_thread_binding()
        if i < N:
            Out[i] = T.mulhi(A[i], B[i])
    return Out


@tilelang.testing.requires_musa
def test_unsigned_multiply_high():
    patterns = [0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x10001, 0x12345678]
    pairs = [(a, b) for a in patterns for b in patterns]
    a = torch.tensor([p[0] for p in pairs], dtype=torch.uint32, device="musa")
    b = torch.tensor([p[1] for p in pairs], dtype=torch.uint32, device="musa")
    expected = torch.tensor([(a * b) >> 32 for a, b in pairs], dtype=torch.uint32)
    kernel = multiply_high.compile(N=len(pairs))
    assert "tl::mulhi(" in kernel.get_kernel_source()
    torch.testing.assert_close(kernel(a, b).cpu(), expected, rtol=0, atol=0)


@tilelang.jit
def fragment_memcpy(Bits, dtype: str, whole: bool):
    Bits: T.Tensor((256, 8), T.uint32)
    Out = T.empty((256, 8), T.uint32)
    Packed = T.empty((64, 64), dtype)
    with T.Kernel(1, threads=256):
        tid = T.get_thread_binding()
        row, lane = tid // 4, tid % 4
        words = T.alloc_local((8,), T.uint32)
        back = T.alloc_local((8,), T.uint32)
        packed = T.alloc_fragment((64, 64), dtype)
        T.annotate_layout(
            {
                packed: T.Fragment(
                    (64, 64), forward_thread_fn=lambda i, j: i * 4 + j % 8 // 2, forward_index_fn=lambda i, j: j // 8 * 2 + j % 2
                )
            }
        )
        for r in T.unroll(8):
            words[r] = Bits[tid, r]
        if whole:
            T.memcpy(T.access_ptr(packed[row, lane * 2], "w", 16), T.access_ptr(words[0], "r", 8), 32)
        else:
            for r in T.unroll(8):
                T.memcpy(T.access_ptr(packed[row, r * 8 + lane * 2], "w", 2), T.access_ptr(words[r], "r", 1), 4)
        T.memcpy(T.access_ptr(back[0], "w", 8), T.access_ptr(packed[row, lane * 2], "r", 16), 32)
        for r in T.unroll(8):
            Out[tid, r] = back[r]
        T.copy(packed, Packed)
    return Out, Packed


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("whole", [False, True])
def test_mate_local_to_fragment_memcpy(dtype, whole):
    # Raw halves include NaN payloads, subnormals and signed zero.
    patterns = [0, 0x80000000, 0x00010001, 0x7FC17F81, 0xFFFFFFFF, 0x80017FFF, 0x0001FFFF, 0x12345678]
    bits = torch.tensor(patterns * 256, dtype=torch.uint32).reshape(256, 8)
    out, packed = fragment_memcpy(bits.to("musa"), dtype, whole)
    torch.testing.assert_close(out.cpu(), bits, rtol=0, atol=0)
    expected = bits.reshape(64, 4, 8).permute(0, 2, 1).contiguous().reshape(64, 32)
    torch.testing.assert_close(packed.cpu().view(torch.uint32), expected, rtol=0, atol=0)


@tilelang.jit
def unaligned_memcpy(A, Count, Out):
    A: T.Tensor((32, 64), T.uint8)
    Count: T.Tensor((1,), T.int32)
    Out: T.Tensor((32, 64), T.uint8)
    with T.Kernel(1, threads=32):
        tid = T.get_thread_binding()
        T.memcpy(T.access_ptr(Out[tid, 3], "w", 48), T.access_ptr(A[tid, 1], "r", 48), Count[0])


@tilelang.testing.requires_musa
@pytest.mark.parametrize("nbytes", [0, 17, 36])
def test_memcpy_dynamic_byte_count_and_canaries(nbytes):
    a = torch.arange(32 * 64).remainder(251).to(torch.uint8).reshape(32, 64)
    result = torch.full((32, 64), 0xA5, dtype=torch.uint8, device="musa")
    unaligned_memcpy(a.to("musa"), torch.tensor([nbytes], dtype=torch.int32, device="musa"), result)
    expected = torch.full((32, 64), 0xA5, dtype=torch.uint8)
    expected[:, 3 : 3 + nbytes] = a[:, 1 : 1 + nbytes]
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)



@tilelang.jit
def _volatile_memory(A, dtype: str, scope: str):
    A: T.Tensor((32,), dtype)
    Out = T.empty((32,), dtype)
    with T.Kernel(1, threads=32):
        tid = T.get_thread_binding()
        if scope == "global":
            Out[tid] = T.load_volatile(A[(tid + 1) % 32])
        else:
            shared = T.alloc_shared((32,), dtype, scope=scope)
            for stage in T.serial(2):
                shared[tid] = A[(tid + stage) % 32]
                T.sync_threads()
                Out[tid] = T.load_volatile(shared[(tid + 1) % 32])
                T.sync_threads()
    return Out


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("scope", ["global", "shared", "shared.dyn"])
def test_volatile_memory(dtype, scope):
    a = torch.arange(32).to(getattr(torch, dtype))
    kernel = _volatile_memory.compile(dtype=dtype, scope=scope)
    assert "tl::load_volatile<" in kernel.get_kernel_source()
    actual = kernel(a.to("musa")).cpu()
    torch.testing.assert_close(actual, a.roll(-1 if scope == "global" else -2), rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_memory_operation_validation():
    from tvm import tirx

    with pytest.raises(ValueError, match="uint32"):
        T.mulhi(tirx.const(1, "int32"), tirx.const(2, "uint32"))
    with pytest.raises(ValueError, match="pointers"):
        T.memcpy(0, 0, 4)
    pointer = tirx.Var("pointer", "handle")
    with pytest.raises(ValueError, match="nonnegative"):
        T.memcpy(pointer, pointer, -1)
    with pytest.raises(ValueError, match="BufferLoad"):
        T.load_volatile(tirx.const(1, "int32"))

@tilelang.jit
def constrained_registers(A, lanes: int, distinct: bool, inputs: int, dtype: str):
    A: T.Tensor((32, lanes), dtype)
    Out = T.empty((32, lanes), dtype)
    with T.Kernel(1, threads=32):
        tx = T.get_thread_binding()
        values = T.alloc_local((lanes,), dtype)
        other = T.alloc_local((8, lanes), dtype)
        vector = T.view(values, (1,), dtype if lanes == 1 else f"{dtype}x{lanes}")
        deps = T.view(other, (8,), dtype if lanes == 1 else f"{dtype}x{lanes}")
        for i in T.unroll(lanes):
            values[i] = A[tx, i]
            for j in T.unroll(8):
                other[j, i] = A[(tx + j + 1) % 32, i]
        T.sched_boundary(vector[0], deps[0], deps[1], deps[2], deps[3], deps[4], deps[5], deps[6])
        if inputs == 0:
            vector[0] = T.depend(vector[0], distinct=distinct)
        elif inputs == 2:
            vector[0] = T.depend(vector[0], deps[0], deps[1], distinct=distinct)
        else:
            vector[0] = T.depend(vector[0], deps[0], deps[1], deps[2], deps[3], deps[4], deps[5], deps[6], deps[7], distinct=distinct)
        T.sched_boundary()
        for i in T.unroll(lanes):
            Out[tx, i] = values[i]
    return Out


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float32", "int32", "uint32"])
@pytest.mark.parametrize("lanes", [1, 2, 4])
@pytest.mark.parametrize("distinct", [False, True])
@pytest.mark.parametrize("inputs", [0, 2, 8])
def test_register_dependency(lanes, distinct, inputs, dtype):
    patterns = [0, -2147483648, 1, -2147483647, 1065353216, 2139095040, -8388608, 2143289345]
    bits = torch.tensor((patterns * (32 * lanes))[: 32 * lanes], dtype=torch.int32).reshape(32, lanes)
    kernel = constrained_registers.compile(lanes=lanes, distinct=distinct, inputs=inputs, dtype=dtype)
    source = kernel.get_kernel_source()
    assert "tl::sched_boundary(" in source
    assert "tl::sched_boundary();" in source
    assert f"tl::depend<{str(distinct).lower()}>" in source
    actual = kernel(bits.view(getattr(torch, dtype)).to("musa"))
    torch.testing.assert_close(actual.cpu().view(torch.int32), bits, rtol=0, atol=0)



@tilelang.testing.requires_musa
def test_register_dependency_validation():
    with pytest.raises(ValueError, match="register operands"):
        T.depend(T.float16(1))
    with pytest.raises(ValueError, match="distinct"):
        T.depend(T.float32(1), distinct=1)
    with pytest.raises(ValueError, match="eight"):
        T.depend(T.float32(1), *[T.float32(1)] * 9)
    with pytest.raises(ValueError, match="eight"):
        T.sched_boundary(*[T.float32(1)] * 9)
    with pytest.raises(TypeError):
        T.sched_boundary(tag=1)

@tilelang.jit
def physical_access(A, dtype: str, lanes: int):
    A: T.Tensor((32, 64), dtype)
    Out = T.empty((128, lanes), dtype)
    Changed = T.empty((32, 64), dtype)
    with T.Kernel(1, threads=128):
        tid = T.get_thread_binding()
        values = T.alloc_fragment((32, 64), dtype)
        local = T.alloc_local((4,), dtype)
        T.annotate_layout(
            {values: T.Fragment((32, 64), forward_thread_fn=lambda i, j: i * 4 + j % 4, forward_index_fn=lambda i, j: j // 4)}
        )
        T.copy(A, values)
        read = T.local_load(values, 4, lanes=lanes)
        T.local_store(local, 0, read)
        for j in T.serial(lanes):
            Out[tid, j] = local[j]
        T.local_store(values, 4, read + (T.Broadcast(T.cast(1, dtype), lanes) if lanes > 1 else T.cast(1, dtype)))
        T.copy(values, Changed)
    return Out, Changed


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float32", "int32"])
@pytest.mark.parametrize("lanes", [1, 2, 4])
def test_local_fragment_read_write(dtype, lanes):
    torch_dtype = torch.float32 if dtype == "float32" else torch.int32
    data = torch.arange(32 * 64, dtype=torch_dtype).reshape(32, 64)
    kernel = physical_access.compile(dtype=dtype, lanes=lanes)
    actual, changed = kernel(data.to("musa"))
    expected = torch.stack([data[tid // 4, 16 + tid % 4 : 16 + tid % 4 + lanes * 4 : 4] for tid in range(128)])
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    expected_changed = data.clone()
    expected_changed[:, 16 : 16 + lanes * 4] += 1
    torch.testing.assert_close(changed.cpu(), expected_changed, rtol=0, atol=0)
    source = kernel.get_kernel_source()
    assert "tl::local_load" in source and "tl::local_store" in source


@tilelang.testing.requires_musa
def test_reject_invalid_local_accesses():
    from tvm import tirx as tir

    shared = tir.decl_buffer((16,), "float32", scope="shared")
    local = tir.decl_buffer((16,), "float32", scope="local")
    with pytest.raises(ValueError, match="local"):
        T.local_load(shared, 0, lanes=4)
    with pytest.raises(ValueError, match="lanes"):
        T.local_load(local, 0, lanes=3)
    with pytest.raises(ValueError, match="nonnegative"):
        T.local_load(local, -1)
    with pytest.raises(ValueError, match="integer scalar"):
        T.local_load(local, 0.5)
    with pytest.raises(ValueError, match="dtypes"):
        T.local_store(local, 0, T.int32(1))


@tilelang.jit
def register_reduction(A, count: int, batch: int, group: int, op: str, permutation: str):
    A: T.Tensor((32, batch * count), T.float32)
    Out = T.empty((32, batch), T.float32)
    with T.Kernel(1, threads=32):
        tid = T.get_thread_binding()
        values = T.alloc_fragment((32, batch * count), T.float32)
        result = T.alloc_local((batch,), T.float32)
        T.annotate_layout({values: T.Fragment((32, batch * count), forward_thread_fn=lambda i, j: i, forward_index_fn=lambda i, j: j)})
        T.copy(A, values)
        T.reduce_registers(values, result, count=count, batch=batch, op=op, group_size=group, leaf_permutation=permutation)
        for j in T.serial(batch):
            Out[tid, j] = result[j]
    return Out


@tilelang.testing.requires_musa
@pytest.mark.parametrize("count,batch,group", [(4, 1, 1), (8, 1, 4), (16, 2, 4), (32, 2, 4), (32, 2, 1), (64, 4, 32)])
@pytest.mark.parametrize("op", ["sum", "max"])
def test_register_reduction(count, batch, group, op):
    data = torch.arange(32 * batch * count, dtype=torch.float32).remainder(29).reshape(32, batch, count) - 14
    kernel = register_reduction.compile(count=count, batch=batch, group=group, op=op, permutation="identity")
    actual = kernel(data.reshape(32, batch * count).to("musa"))
    local = data.sum(dim=2) if op == "sum" else data.max(dim=2).values
    grouped = local.reshape(32 // group, group, batch)
    expected = grouped.sum(dim=1) if op == "sum" else grouped.max(dim=1).values
    expected = expected[:, None, :].expand(-1, group, -1).reshape(32, batch)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_register_max_leaf_permutation():
    data = torch.arange(32 * 64, dtype=torch.float32).remainder(23).reshape(32, 64) - 11
    kernel = register_reduction.compile(count=32, batch=2, group=4, op="max", permutation="rotate")
    actual = kernel(data.to("musa"))
    local = data.reshape(32, 2, 32).max(dim=2).values.reshape(8, 4, 2).max(dim=1).values
    expected = local[:, None, :].expand(-1, 4, -1).reshape(32, 2)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float32", "uint32"])
def test_fragment_copy_preserves_storage_bits(dtype):
    @T.prim_func
    def kernel(A: T.Tensor((128,), dtype), B: T.Tensor((128,), dtype)):
        with T.Kernel(1, threads=128):
            fragment = T.alloc_fragment((128,), dtype)
            T.copy(A, fragment)
            T.copy(fragment, B)

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    if dtype == "float32":
        expected = (torch.arange(128, dtype=torch.float32) - 64) * 0.25
    else:
        expected = torch.tensor(
            [0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x12345678, 0x80000001, 0xABCDEF01] * 16, dtype=torch.uint32
        )
    actual = compiled(expected.to("musa")).cpu()
    torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float32", "uint32"])
def test_cuda_register_fence_is_unavailable_in_musa_frontend(dtype, monkeypatch):
    from tilelang.musa import compiler

    def unexpected_compile(*args, **kwargs):
        pytest.fail("A CUDA-only frontend call must not reach MCC")

    monkeypatch.setattr(compiler, "run_compiler", unexpected_compile)
    with pytest.raises(AttributeError, match="warpgroup_fence_operand"):

        @T.prim_func
        def kernel(A: T.Tensor((128,), dtype), B: T.Tensor((128,), dtype)):
            with T.Kernel(1, threads=128):
                fragment = T.alloc_fragment((128,), dtype)
                T.copy(A, fragment)
                T.warpgroup_fence_operand(fragment, num_regs=1)
                T.copy(fragment, B)

        tilelang.compile(kernel, target="musa")


@tilelang.testing.requires_musa
def test_access_ptr_builds_tl_access_ptr_from_bufferload_1d():
    buf = tirx.decl_buffer((64,), "uint8", name="A")
    load = tirx.BufferLoad(buf, [tirx.IntImm("int32", 16)])

    ptr = T.access_ptr(load, "r", 16)

    assert isinstance(ptr, tirx.Call)
    assert ptr.op.same_as(tvm.ir.Op.get("tl.access_ptr"))
    assert len(ptr.args) == 3
    # args: (base_load, extent, rw_mask)
    assert isinstance(ptr.args[0], tirx.BufferLoad)
    assert isinstance(ptr.args[1], tirx.IntImm)
    assert int(ptr.args[1].value) == 16
    assert isinstance(ptr.args[2], tirx.IntImm)
    assert int(ptr.args[2].value) == 1


@tilelang.testing.requires_musa
def test_access_ptr_defaults_to_element_extent_for_bufferload():
    buf = tirx.decl_buffer((64,), "float16", name="A")
    load = tirx.BufferLoad(buf, [tirx.IntImm("int32", 7)])

    ptr = T.access_ptr(load, "rw")

    assert isinstance(ptr, tirx.Call)
    assert ptr.op.same_as(tvm.ir.Op.get("tl.access_ptr"))
    assert isinstance(ptr.args[0], tirx.BufferLoad)
    assert isinstance(ptr.args[1], tirx.IntImm)
    assert int(ptr.args[1].value) == 1
    assert isinstance(ptr.args[2], tirx.IntImm)
    assert int(ptr.args[2].value) == 3


@tilelang.testing.requires_musa
def test_access_ptr_multiplies_extents_for_2d_load():
    buf = tirx.decl_buffer((8, 8), "float16", name="A")
    load = tirx.BufferLoad(buf, [tirx.IntImm("int32", 2), tirx.IntImm("int32", 3)])

    ptr = T.access_ptr(load, "w", 4, 5)

    assert isinstance(ptr, tirx.Call)
    assert ptr.op.same_as(tvm.ir.Op.get("tl.access_ptr"))
    assert isinstance(ptr.args[0], tirx.BufferLoad)
    # extent = 4*5 = 20
    assert isinstance(ptr.args[1], tirx.IntImm)
    assert int(ptr.args[1].value) == 20
    assert isinstance(ptr.args[2], tirx.IntImm)
    assert int(ptr.args[2].value) == 2


@tilelang.testing.requires_musa
def test_lower_access_ptr_rewrites_to_tvm_access_ptr():
    buf = tirx.decl_buffer((8, 8), "float16", name="A")
    load = tirx.BufferLoad(buf, [tirx.IntImm("int32", 2), tirx.IntImm("int32", 3)])
    ptr = T.access_ptr(load, "w", 4, 5)

    func = tirx.PrimFunc([buf.data], tirx.Evaluate(ptr), buffer_map={buf.data: buf})
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    lowered = tilelang.transform.LowerAccessPtr()(mod)

    calls: list[tirx.Call] = []

    def _collect(e):
        if isinstance(e, tirx.Call):
            calls.append(e)

    tirx.stmt_functor.post_order_visit(lowered["main"].body, _collect)
    assert any(c.op.same_as(tvm.ir.Op.get("tirx.tvm_access_ptr")) for c in calls)
    assert not any(c.op.same_as(tvm.ir.Op.get("tl.access_ptr")) for c in calls)

    # Check the lowered tvm_access_ptr carries the expected linear offset/extents.
    acc = [c for c in calls if c.op.same_as(tvm.ir.Op.get("tirx.tvm_access_ptr"))][0]
    assert len(acc.args) == 5
    analyzer = tvm.arith.Analyzer()
    offset = analyzer.simplify(acc.args[2])
    extent = analyzer.simplify(acc.args[3])
    assert isinstance(offset, tirx.IntImm)
    assert int(offset.value) == 19
    assert isinstance(extent, tirx.IntImm)
    assert int(extent.value) == 20
    assert isinstance(acc.args[4], tirx.IntImm)
    assert int(acc.args[4].value) == 2
