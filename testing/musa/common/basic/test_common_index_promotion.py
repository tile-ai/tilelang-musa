"""Develop-compatible unsafe index-promotion opt-out, isolated to MUSA."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


FLAG = "tl.disable_index_type_promotion"


def _blocksparse_attention_with_index_width(batch, heads, seq_len, dim, downsample_len, is_causal):
    block_M = 64
    block_N = 64
    num_stages = 0
    threads = 128
    scale = (1.0 / dim) ** 0.5 * 1.44269504  # log2(e)

    batch = T.int32(batch)
    heads = T.int32(heads)
    seq_len = T.int32(seq_len)
    dim = T.int32(dim)
    downsample_len = T.int32(downsample_len)
    shape = [batch, heads, seq_len, dim]
    block_mask_shape = [batch, heads, downsample_len, downsample_len]

    dtype = T.bfloat16
    accum_dtype = T.float32
    block_mask_dtype = "bool"

    def kernel_func(block_M, block_N, num_stages, threads):
        @T.macro
        def MMA0(
            K: T.Tensor(shape, dtype),
            Q_shared: T.Tensor([block_M, dim], dtype),
            K_shared: T.Tensor([block_N, dim], dtype),
            acc_s: T.Tensor([block_M, block_N], accum_dtype),
            k: T.int32,
            bx: T.int32,
            by: T.int32,
            bz: T.int32,
        ):
            T.copy(K[bz, by, k * block_N : (k + 1) * block_N, :], K_shared)
            if is_causal:
                for i, j in T.Parallel(block_M, block_N):
                    acc_s[i, j] = T.if_then_else(bx * block_M + i >= k * block_N + j, 0, -T.infinity(acc_s.dtype))
            else:
                T.clear(acc_s)
            T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

        @T.macro
        def MMA1(
            V: T.Tensor(shape, dtype),
            V_shared: T.Tensor([block_M, dim], dtype),
            acc_s_cast: T.Tensor([block_M, block_N], dtype),
            acc_o: T.Tensor([block_M, dim], accum_dtype),
            k: T.int32,
            by: T.int32,
            bz: T.int32,
        ):
            T.copy(V[bz, by, k * block_N : (k + 1) * block_N, :], V_shared)
            T.gemm(acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

        @T.macro
        def Softmax(
            acc_s: T.Tensor([block_M, block_N], accum_dtype),
            acc_s_cast: T.Tensor([block_M, block_N], dtype),
            scores_max: T.Tensor([block_M], accum_dtype),
            scores_max_prev: T.Tensor([block_M], accum_dtype),
            scores_scale: T.Tensor([block_M], accum_dtype),
            scores_sum: T.Tensor([block_M], accum_dtype),
            logsum: T.Tensor([block_M], accum_dtype),
        ):
            T.copy(scores_max, scores_max_prev)
            T.fill(scores_max, -T.infinity(accum_dtype))
            T.reduce_max(acc_s, scores_max, dim=1, clear=False)
            for i in T.Parallel(block_M):
                scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
            # To do causal softmax, we need to set the scores_max to 0 if it is -inf
            # This process is called Check_inf in FlashAttention3 code, and it only need to be done
            # in the first ceil_div(kBlockM, kBlockN) steps.
            # for i in T.Parallel(block_M):
            #     scores_max[i] = T.if_then_else(scores_max[i] == -T.infinity(accum_dtype), 0, scores_max[i])
            for i in T.Parallel(block_M):
                scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
            for i, j in T.Parallel(block_M, block_N):
                # Instead of computing exp(x - max), we compute exp2(x * log_2(e) -
                # max * log_2(e)) This allows the compiler to use the ffma
                # instruction instead of fadd and fmul separately.
                acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
            T.reduce_sum(acc_s, scores_sum, dim=1)
            for i in T.Parallel(block_M):
                logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
            T.copy(acc_s, acc_s_cast)

        @T.macro
        def Rescale(
            acc_o: T.Tensor([block_M, dim], accum_dtype),
            scores_scale: T.Tensor([block_M], accum_dtype),
        ):
            for i, j in T.Parallel(block_M, dim):
                acc_o[i, j] *= scores_scale[i]

        @T.prim_func
        def main(
            Q: T.Tensor(shape, dtype),
            K: T.Tensor(shape, dtype),
            V: T.Tensor(shape, dtype),
            BlockSparseMask: T.Tensor(block_mask_shape, block_mask_dtype),
            Output: T.Tensor(shape, dtype),
        ):
            with T.Kernel(T.ceildiv(seq_len, block_M), heads, batch, threads=threads) as (bx, by, bz):
                Q_shared = T.alloc_shared([block_M, dim], dtype)
                K_shared = T.alloc_shared([block_N, dim], dtype)
                V_shared = T.alloc_shared([block_N, dim], dtype)
                O_shared = T.alloc_shared([block_M, dim], dtype)
                acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
                acc_s_cast = T.alloc_shared([block_M, block_N], dtype)
                acc_o = T.alloc_fragment([block_M, dim], accum_dtype)
                scores_max = T.alloc_fragment([block_M], accum_dtype)
                scores_max_prev = T.alloc_fragment([block_M], accum_dtype)
                scores_scale = T.alloc_fragment([block_M], accum_dtype)
                scores_sum = T.alloc_fragment([block_M], accum_dtype)
                logsum = T.alloc_fragment([block_M], accum_dtype)
                block_mask = T.alloc_local([downsample_len], block_mask_dtype)

                T.copy(Q[bz, by, bx * block_M : (bx + 1) * block_M, :], Q_shared)
                T.fill(acc_o, 0)
                T.fill(logsum, 0)
                T.fill(scores_max, -T.infinity(accum_dtype))

                for vj in T.serial(downsample_len):
                    block_mask[vj] = BlockSparseMask[bz, by, bx, vj]

                loop_range = (
                    T.min(T.ceildiv(seq_len, block_N), T.ceildiv((bx + 1) * block_M, block_N)) if is_causal else T.ceildiv(seq_len, block_N)
                )

                for k in T.Pipelined(loop_range, num_stages=num_stages):
                    MMA0(K, Q_shared, K_shared, acc_s, k, bx, by, bz)
                    Softmax(acc_s, acc_s_cast, scores_max, scores_max_prev, scores_scale, scores_sum, logsum)
                    Rescale(acc_o, scores_scale)
                    MMA1(V, V_shared, acc_s_cast, acc_o, k, by, bz)
                for i, j in T.Parallel(block_M, dim):
                    acc_o[i, j] /= logsum[i]
                T.copy(acc_o, O_shared)
                T.copy(O_shared, Output[bz, by, bx * block_M : (bx + 1) * block_M, :])

        return main

    return kernel_func(block_M, block_N, num_stages, threads)


@tilelang.testing.requires_musa
def test_attention_codegen_with_requested_64bit_indices():
    # Config
    BATCH, N_HEADS, SEQ_LEN, D_HEAD = 1, 24, 82944, 128

    # Create sparse mask (downsampled to block level)
    tile_size = (4, 8, 8)
    BLOCK = tile_size[0] * tile_size[1] * tile_size[2]
    downsample_factor = BLOCK
    downsample_len = (SEQ_LEN + downsample_factor - 1) // downsample_factor
    program = _blocksparse_attention_with_index_width(BATCH, N_HEADS, SEQ_LEN, D_HEAD, downsample_len, is_causal=True)
    kernel = tilelang.compile(program, target="musa", out_idx=[4], pass_configs={"tl.config_index_bitwidth": 64})

    musa_source = kernel.get_kernel_source()

    assert "int64_t" in musa_source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
def test_runtime_row_addresses_accept_both_index_widths(index_dtype):
    @T.prim_func
    def kernel(Position: T.Tensor((10,), index_dtype), Value: T.Tensor((10, 2), T.float32), Cache: T.Tensor((10, 2), T.float32)):
        with T.Kernel(10, threads=128) as bx:
            slot = Position[bx]
            for i in T.Parallel(2):
                Cache[slot, i] = Value[bx, i]

    compiled = tilelang.compile(kernel, target="musa")
    values = torch.rand((10, 2), device="musa")
    cache = torch.rand_like(values)
    positions = torch.arange(10, dtype=getattr(torch, index_dtype), device="musa")
    compiled(positions, values, cache)
    torch.testing.assert_close(cache, values)


def _visit(func, kind):
    nodes = []
    tvm.tirx.stmt_functor.post_order_visit(func.body, lambda n: nodes.append(n) if isinstance(n, kind) else None)
    return nodes


def _flatten(program, disabled):
    mod = tvm.IRModule.from_expr(program.with_attr("global_symbol", "main"))
    transform = tilelang.musa.transform.FlattenBufferWithoutPromotion if disabled else tilelang.transform.FlattenBuffer
    return transform()(mod)["main"]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_access_pointer_offsets_keep_requested_width(disabled, large, sign):
    extent = 1 << (30 if large else 20)

    @T.prim_func
    def program(A: T.Tensor((1,), T.float16)):
        for i in T.serial(extent):
            T.evaluate(T.tvm_access_ptr(T.type_annotation(T.float16), A.data, i * (4 * sign), 1, 1))

    # IR-only overflow checks: never execute an overflowing address.
    lowered = _flatten(program, disabled)
    calls = [n for n in _visit(lowered, tvm.tirx.Call) if n.op == tvm.ir.Op.get("tirx.tvm_access_ptr")]
    assert len(calls) == 1
    assert str(calls[0].args[2].dtype) == ("int64" if large and not disabled else "int32")


@tilelang.testing.requires_musa
@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("large", [False, True])
def test_multidimensional_accesses_flatten_without_optional_promotion(disabled, large):
    extent = 65536 if large else 128

    @T.prim_func
    def program(A: T.Tensor((extent, extent), T.float32), B: T.Tensor((extent, extent), T.float32)):
        for i in T.serial(extent):
            for j in T.serial(extent):
                B[i, j] = A[i, j]

    if large and disabled:
        # The opt-out does not promise that overflowing int32 iteration maps
        # compile: the neutral TVM simplifier rejects the 2**32 range literal.
        with pytest.raises(ValueError, match="exceeds maximum of int32"):
            _flatten(program, disabled)
        return
    lowered = _flatten(program, disabled)
    accesses = _visit(lowered, tvm.tirx.BufferLoad) + _visit(lowered, tvm.tirx.BufferStore)
    assert len(accesses) == 2
    for node in accesses:
        assert len(node.buffer.shape) == len(node.indices) == 1
        assert str(node.indices[0].dtype) == ("int64" if large and not disabled else "int32")
    # Shape validation remains multidimensional, exactly like the neutral pass.
    assert all(len(buffer.shape) == 2 for buffer in lowered.buffer_map.values())


@tilelang.testing.requires_musa
@pytest.mark.parametrize("disabled", [False, True])
def test_dynamic_strided_buffer_access_can_keep_int32(disabled):
    tir = tvm.tirx
    stride = tir.Var("stride", "int32")
    buffer = tir.decl_buffer((8, 8), "float32", strides=(stride, 1), name="dynamic_stride")
    i, j = tir.Var("i", "int32"), tir.Var("j", "int32")
    body = tir.For(i, 0, 8, tir.ForKind.SERIAL, tir.For(j, 0, 8, tir.ForKind.SERIAL, tir.BufferStore(buffer, tir.const(1.0), [i, j])))
    program = tir.PrimFunc([buffer.data, stride], body, buffer_map={buffer.data: buffer})
    store = _visit(_flatten(program, disabled), tir.BufferStore)[0]
    assert str(store.indices[0].dtype) == ("int32" if disabled else "int64")


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float32", "bool"])
def test_flattened_offset_is_folded_once_and_bool_storage_is_retained(dtype):
    tir = tvm.tirx
    buffer = tir.decl_buffer((4, 8), dtype, strides=(16, 1), elem_offset=7, name="offset_buffer")
    i, j = tir.Var("i", "int32"), tir.Var("j", "int32")
    value = tir.const(True, "bool") if dtype == "bool" else tir.const(3.0, dtype)
    body = tir.For(i, 0, 4, tir.ForKind.SERIAL, tir.For(j, 0, 8, tir.ForKind.SERIAL, tir.BufferStore(buffer, value, [i, j])))
    program = tir.PrimFunc([buffer.data], body, buffer_map={buffer.data: buffer})
    lowered = _flatten(program, True)
    store = _visit(lowered, tir.BufferStore)[0]
    assert int(store.buffer.elem_offset) == 0
    assert tvm.arith.Analyzer().can_prove_equal(store.indices[0], i * 16 + j + 7)
    assert str(store.buffer.dtype) == ("int8" if dtype == "bool" else dtype)


@tilelang.testing.requires_musa
def test_explicit_int64_indices_are_not_demoted():
    tir = tvm.tirx
    buffer = tir.decl_buffer((65536, 65536), "float32", name="wide_indices")
    i, j = tir.Var("i", "int64"), tir.Var("j", "int64")
    body = tir.For(
        i,
        tir.const(0, "int64"),
        tir.const(65536, "int64"),
        tir.ForKind.SERIAL,
        tir.BufferStore(buffer, tir.const(1.0), [i, j]),
    )
    program = tir.PrimFunc([buffer.data, j], body, buffer_map={buffer.data: buffer})
    assert str(_visit(_flatten(program, True), tir.BufferStore)[0].indices[0].dtype) == "int64"


def _small(dtype):
    @T.prim_func
    def program(A: T.Tensor((8, 64), dtype), B: T.Tensor((8, 64), dtype)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((8, 64), dtype)
            T.copy(A, shared, prefer_instruction="sync")
            T.sync_threads()
            for i, j in T.Parallel(8, 64):
                B[i, j] = shared[i, j] + T.cast(1, dtype)

    return program


def _compile(program, configs=None):
    return tilelang.compile(
        program,
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True, **(configs or {})},
    )


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int32"])
@pytest.mark.parametrize("disabled", [False, True])
def test_safe_runtime_indices(dtype, disabled):
    kernel = _compile(_small(dtype), {FLAG: disabled})
    values = torch.arange(512).reshape(8, 64).to(getattr(torch, dtype)).to("musa")
    torch.testing.assert_close(kernel(values), values + 1, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_default_keeps_neutral_passes_and_opt_out_skips_width_configuration(monkeypatch):
    # This test observes pass execution, not cache hits for equivalent configs.
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    calls = []
    for namespace, name in (
        (tilelang.transform, "FlattenBuffer"),
        (tilelang.transform, "ConfigIndexBitwidth"),
        (tilelang.musa.transform, "FlattenBufferWithoutPromotion"),
    ):
        original = getattr(namespace, name)

        def wrapped(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(namespace, name, wrapped)
    program = _small("float32")
    default = _compile(program)
    assert calls == ["FlattenBuffer", "ConfigIndexBitwidth"]
    calls.clear()
    explicit = _compile(program, {FLAG: False})
    assert calls == ["FlattenBuffer", "ConfigIndexBitwidth"]
    assert default.get_kernel_source() == explicit.get_kernel_source()
    calls.clear()
    disabled = _compile(program, {FLAG: True, "tl.config_index_bitwidth": 64})
    assert calls == ["FlattenBufferWithoutPromotion"]
    values = torch.arange(512, dtype=torch.float32, device="musa").reshape(8, 64)
    torch.testing.assert_close(disabled(values), values + 1, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_local_var_initial_value_survives_opt_out():
    @T.prim_func
    def program(A: T.Tensor((32,), T.int32), B: T.Tensor((32,), T.int32)):
        with T.Kernel(1, threads=32):
            tid = T.get_thread_binding()
            value = T.alloc_var(T.int32, init=7)
            value += A[tid]
            B[tid] = value

    kernel = _compile(program, {FLAG: True})
    values = torch.arange(32, dtype=torch.int32, device="musa")
    torch.testing.assert_close(kernel(values), values + 7, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("mode", ["sync", "cp_async"])
def test_robust_multidimensional_copy_with_opt_out(mode):
    @T.prim_func
    def program(A: T.Tensor((2, 8, 16), T.float16), B: T.Tensor((2, 8, 16), T.float16)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((2, 8, 16), T.float16)
            desc = T.make_robust_desc(T.address_of(A[0, 0, 4]), 20 * 2)
            T.copy(A, shared, prefer_instruction=mode, src_robust_desc=desc)
            T.copy(shared, B, prefer_instruction="sync")

    kernel = _compile(program, {FLAG: True})
    values = torch.arange(256, dtype=torch.float16).reshape(2, 8, 16)
    expected = torch.zeros_like(values).flatten()
    expected[4:24] = values.flatten()[4:24]
    torch.testing.assert_close(kernel(values.to("musa")).cpu().flatten(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_fragment_reduction_with_opt_out(dtype):
    @T.prim_func
    def program(A: T.Tensor((4, 256), dtype), B: T.Tensor((4,), dtype)):
        with T.Kernel(1, threads=128):
            fragment = T.alloc_fragment((4, 256), dtype)
            reduced = T.alloc_fragment((4,), dtype)
            T.copy(A, fragment)
            T.reduce_sum(fragment, reduced, dim=1)
            T.copy(reduced, B)

    kernel = _compile(program, {FLAG: True})
    values = (torch.arange(1024).reshape(4, 256) % 3).to(getattr(torch, dtype))
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), values.sum(dim=1), rtol=0, atol=0)


def _pipeline_indirect_index(M, N):
    dtype = T.bfloat16

    @T.prim_func
    def fwd_main(KV: T.Tensor((M, N), dtype), ids: T.Tensor((4,), T.int32)):
        with T.Kernel(4, threads=1):
            A = T.alloc_shared([N], dtype)
            B = T.alloc_shared([N], dtype)

            # Regression for a bug where InjectSoftwarePipeline left the loop
            # variable as a free var, causing MakePackedAPI to fail
            for i in T.Pipelined(4, num_stages=1):
                _id = ids[i]
                T.copy(KV[_id, :], A)
                T.clear(B)

    return fwd_main


def _pipeline_indirect_index_if(M, N):
    dtype = T.bfloat16

    @T.prim_func
    def fwd_main(KV: T.Tensor((M, N), dtype), ids: T.Tensor((4,), T.int32)):
        with T.Kernel(4, threads=1):
            A = T.alloc_shared([N], dtype)
            B = T.alloc_shared([N], dtype)

            # Regression for a bug where InjectSoftwarePipeline left the loop
            # variable as a free var, causing MakePackedAPI to fail
            for i in T.Pipelined(4, num_stages=1):
                if i > 1:
                    _id = ids[i]
                    T.copy(KV[_id, :], A)
                    T.clear(B)

    return fwd_main


@tilelang.testing.requires_musa
def test_make_packed_api_no_free_loop_var():
    func, func_if_cond = _pipeline_indirect_index(4, 4), _pipeline_indirect_index_if(4, 4)
    # Keep warp-specialization/TMA disabled to match the original repro
    cfg = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    tilelang.compile(func, pass_configs=cfg)
    tilelang.compile(func_if_cond, pass_configs=cfg)
