"""Develop-compatible fragment defaults and independent late burst planning."""

from types import SimpleNamespace
from unittest.mock import patch
import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.musa.transform.fragment_vectorize import disable_fragment_vectorize
from tilelang.musa.transform.shared_update_vectorize import GroupSharedUpdates
from tvm import tirx


@pytest.mark.parametrize("version,disabled", [("5.2.0", True), ("5.3.0", False), ("5.10.0", False)])
@tilelang.testing.requires_musa
def test_fragment_vectorize_version_default(version, disabled):
    with patch("tilelang.musa.transform.fragment_vectorize.subprocess.check_output", return_value="mcc version " + version):
        assert disable_fragment_vectorize(SimpleNamespace(config={})) == disabled


@pytest.mark.parametrize("disabled", [False, True])
@tilelang.testing.requires_musa
def test_fragment_vectorize_explicit_override(disabled):
    with patch("tilelang.musa.transform.fragment_vectorize.subprocess.check_output", side_effect=AssertionError("must not probe")):
        assert disable_fragment_vectorize(SimpleNamespace(config={"tl.disable_fragment_vectorize": disabled})) == disabled


@tilelang.testing.requires_musa
def test_fragment_vectorize_unknown_version_warns():
    with (
        patch("tilelang.musa.transform.fragment_vectorize.subprocess.check_output", side_effect=OSError("missing")),
        pytest.warns(UserWarning, match="disabling fragment-only"),
    ):
        assert disable_fragment_vectorize(SimpleNamespace(config={}))


def _fragment_kernel(kind):
    @T.prim_func
    def kernel(A: T.Tensor((128, 32), "float32"), S: T.Tensor((128, 2), "float32"), O: T.Tensor((128, 32), "float32")):
        with T.Kernel(1, threads=128):
            F = T.alloc_fragment((128, 32), "float32")
            T.annotate_layout({F: T.Fragment((128, 32), lambda i, j: (i, j))})
            T.copy(A, F)
            if kind == "fragment":
                SF = T.alloc_fragment((128, 2), "float32")
                T.annotate_layout({SF: T.Fragment((128, 2), lambda i, j: (i, j))})
                T.copy(S, SF)
                for i, j in T.Parallel(128, 32):
                    F[i, j] = F[i, j] * SF[i, j // 16]
            elif kind == "local":
                SL = T.alloc_local((2,), "float32")
                tx = T.get_thread_binding()
                for j in T.serial(2):
                    SL[j] = S[tx, j]
                # Current dialect keeps local indices independent of Parallel
                # variables. Each private scale still updates its 16 columns.
                for group in T.serial(2):
                    for i, j in T.Parallel(128, 16):
                        F[i, group * 16 + j] = F[i, group * 16 + j] * SL[group]
            else:
                for i, j in T.Parallel(128, 32):
                    F[i, j] = F[i, j] * S[i, j // 16]
            T.copy(F, O)

    return kernel


@pytest.mark.parametrize("kind", ["fragment", "local", "global"])
@pytest.mark.parametrize("burst", [False, True])
@tilelang.testing.requires_musa
def test_fragment_vectorize_policy(kind, burst):
    a = torch.linspace(-4, 4, 4096, dtype=torch.float32).reshape(128, 32)
    scale = torch.tensor([-2.0, -1.0, 0.5, 2.0]).repeat(64).reshape(128, 2)
    expected = a * scale.repeat_interleave(16, dim=1)
    sources = {}
    for disabled in (None, False, True):
        configs = {"tl.enable_musa_burst": burst, "tl.disable_warp_specialized": True}
        if disabled is not None:
            configs["tl.disable_fragment_vectorize"] = disabled
        func = tilelang.compile(
            _fragment_kernel(kind),
            out_idx=[2],
            target="musa",
            pass_configs=configs,
        )
        out = func(a.to("musa"), scale.to("musa")).cpu()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        sources[disabled] = func.get_kernel_source()
        assert "musa.scalar_fragment_loop" not in sources[disabled]
    if kind == "fragment":
        assert "tl::mul2" in sources[False] or "tl::mul4" in sources[False]
        assert "tl::mul2" not in sources[True] and "tl::mul4" not in sources[True]
    else:
        assert sources[None] == sources[False] == sources[True]


def _late_kernel(kind, dtype):
    @T.prim_func
    def kernel(A: T.Tensor((8,), "float32"), O: T.Tensor((8,), dtype)):
        with T.Kernel(1, threads=1):
            if kind == "cast":
                for i in T.serial(8):
                    O[i] = T.cast(A[i], dtype)
            elif kind == "broadcast":
                for i in T.serial(8):
                    O[i] = T.exp2(A[i] - A[0])
            elif kind == "fixed":
                for i in T.serial(8):
                    O[0] = T.exp2(A[i])
            elif kind == "explicit":
                for i in T.vectorized(4):
                    O[i] = T.exp2(A[i])
                    O[i + 4] = T.exp2(A[i + 4])
            else:
                for i in T.serial(8):
                    O[i] = T.exp2(A[i])

    return kernel


@pytest.mark.parametrize(
    "kind,dtype", [("exp2", "float32"), ("broadcast", "float32"), ("explicit", "float32"), ("cast", "float16"), ("cast", "bfloat16")]
)
@pytest.mark.parametrize("burst", [False, True])
@tilelang.testing.requires_musa
def test_late_vectorize_elementwise(kind, dtype, burst):
    a = torch.linspace(-2, 2, 8, dtype=torch.float32)
    func = tilelang.compile(_late_kernel(kind, dtype), target="musa", out_idx=[1], pass_configs={"tl.enable_musa_burst": burst})
    out = func(a.to("musa")).cpu()
    expected = a.to(getattr(torch, dtype)) if kind == "cast" else torch.exp2(a - a[0] if kind == "broadcast" else a)
    torch.testing.assert_close(out, expected, rtol=1e-5 if dtype == "float32" else 0, atol=1e-6 if dtype == "float32" else 0)
    source = func.get_kernel_source()
    if kind != "cast":
        assert ("tl::vec_exp2_f" in source) == (burst or kind == "explicit")


@pytest.mark.parametrize("burst", [False, True])
@tilelang.testing.requires_musa
def test_late_vectorize_preserves_inplace_dependency(burst):
    @T.prim_func
    def kernel(A: T.Tensor((9,), "float32")):
        with T.Kernel(1, threads=1):
            for i in T.serial(8):
                A[i + 1] = T.exp2(A[i] - 2)

    a = torch.full((9,), -1.0, dtype=torch.float32)
    expected = a.clone()
    for i in range(8):
        expected[i + 1] = torch.exp2(expected[i] - 2)
    func = tilelang.compile(kernel, target="musa", pass_configs={"tl.enable_musa_burst": burst})
    out = a.to("musa")
    func(out)
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-6, atol=1e-6)
    assert "tl::vec_exp2_f" not in func.get_kernel_source()


@tilelang.testing.requires_musa
def test_late_vectorize_fixed_store_is_not_elementwise():
    func = tilelang.compile(_late_kernel("fixed", "float32"), target="musa", out_idx=[1], pass_configs={"tl.enable_musa_burst": True})
    a = torch.linspace(-2, 2, 8, dtype=torch.float32, device="musa")
    out = func(a)
    torch.testing.assert_close(out[0].cpu(), torch.tensor(4.0))
    assert "tl::vec_exp2_f" not in func.get_kernel_source()


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind", ["recurrence", "overwrite", "broadcast", "cast"])
def test_late_vectorize_two_element_dependencies(kind):
    dtype = "bfloat16" if kind == "cast" else "float32"
    count = 1 if kind in ("recurrence", "overwrite") else 2

    @T.prim_func
    def kernel(A: T.Tensor((2,), T.float32), O: T.Tensor((count,), dtype)):
        with T.Kernel(1, threads=1):
            if kind in ("recurrence", "overwrite"):
                values = T.alloc_local((2,), T.float32)
                maximum = T.alloc_local((1,), T.float32)
                result = T.alloc_local((1,), T.float32)
                values[0] = A[0]
                values[1] = A[1]
                maximum[0] = T.max(values[0], values[1])
                result[0] = 0.0
                for i in T.unroll(2):
                    if kind == "recurrence":
                        result[0] += T.exp2(values[i] - maximum[0])
                    else:
                        result[0] = T.exp2(values[i] - maximum[0])
                O[0] = result[0]
            elif kind == "broadcast":
                for i in T.unroll(2):
                    O[i] = T.exp2(A[i] - A[0])
            else:
                for i in T.unroll(2):
                    O[i] = T.Cast(T.bfloat16, A[i])

    compiled = tilelang.compile(
        kernel,
        target="musa",
        out_idx=[1],
        pass_configs={
            "tl.enable_musa_burst": True,
            "tl.disable_tma_lower": True,
            "tl.disable_warp_specialized": True,
            "tl.disable_thread_storage_sync": True,
        },
    )
    source = compiled.get_kernel_source()
    if kind in ("recurrence", "overwrite"):
        assert "float result[1];" in source
        assert "tl::vec_exp2_f" not in source
    elif kind == "broadcast":
        assert "tl::vec_exp2_f2" in source
    else:
        assert "tl::cvt_float_to_bfloat16_x2" in source
    a = torch.tensor([1.5, -0.5])
    if kind in ("recurrence", "overwrite"):
        values = torch.exp2(a - a.max())
        expected = values.sum().reshape(1) if kind == "recurrence" else values[-1:]
    else:
        expected = torch.exp2(a - a[0]) if kind == "broadcast" else a.bfloat16()
    torch.testing.assert_close(compiled(a.to("musa")).cpu(), expected, rtol=1e-6, atol=1e-6)


@tilelang.testing.requires_musa
def test_late_vectorize_preserves_nested_explicit_eight_lanes():
    @T.prim_func
    def kernel(A: T.Tensor((32,), T.float32), O: T.Tensor((32,), T.float32)):
        with T.Kernel(1, threads=1):
            for i in T.serial(4):
                for j in T.vectorized(8):
                    O[i * 8 + j] = T.exp2(A[i * 8 + j])

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1], pass_configs={"tl.enable_musa_burst": True})
    assert "tl::vec_exp2_f" in compiled.get_kernel_source()
    a = torch.linspace(-2, 2, 32)
    torch.testing.assert_close(compiled(a.to("musa")).cpu(), torch.exp2(a), rtol=1e-5, atol=1e-6)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("valid_len", [None, 0, 13, 200, 600], ids=["static", "zero", "thirteen", "partial", "clamped"])
def test_parallel_static_and_dynamic_extent(valid_len):
    size = 256 if valid_len is None else 512
    if valid_len is None:

        @T.prim_func
        def kernel(A: T.Tensor((256,), T.float32), B: T.Tensor((256,), T.float32)):
            with T.Kernel(1, threads=256):
                for i in T.Parallel(256):
                    B[i] = A[i] + 1.0
    else:

        @T.prim_func
        def kernel(A: T.Tensor((512,), T.float32), B: T.Tensor((512,), T.float32), valid: T.int32):
            with T.Kernel(1, threads=256):
                for i in T.Parallel(512):
                    B[i] = 0.0
                span = T.min(valid, 512)
                for i in T.Parallel(span):
                    B[i] = A[i] - 1.0

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    a = torch.linspace(-2, 2, size)
    if valid_len is None:
        actual, expected = compiled(a.to("musa")).cpu(), a + 1
    else:
        actual = compiled(a.to("musa"), valid_len).cpu()
        expected = torch.zeros_like(a)
        expected[: min(valid_len, size)] = a[: min(valid_len, size)] - 1
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_parallel_fragment_and_scalar_var_remain_scalar():
    @T.prim_func
    def kernel():
        with T.Kernel(1):
            x = T.alloc_fragment((256,), T.float32)
            y = T.alloc_fragment((256,), T.float32)
            z = T.alloc_var(T.float32)
            for i in T.parallel(256):
                y[i] = x[i] * z

    # Same uninitialized, compile-only graph as the original regression.
    source = tilelang.compile(kernel, target="musa").get_kernel_source()
    assert "float2" not in source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind", ["bounded", "unbounded", "strided"])
def test_vectorized_store_uses_proven_thread_bounds(kind):
    if kind == "unbounded":

        @T.prim_func
        def kernel(B: T.Tensor((16384,), T.float32), worker: T.int32):
            for lane in T.vectorized(8):
                B[T.if_then_else(worker < 640, worker * 8 + lane, worker * 16 + lane * 2)] = 1.0
    else:

        @T.prim_func
        def kernel(B: T.Tensor((16384,), T.float32)):
            for worker in T.thread_binding(640, thread="threadIdx.x"):
                for lane in T.vectorized(8):
                    if kind == "strided":
                        B[worker * 16 + lane * 2] = 1.0
                    else:
                        B[T.if_then_else(worker < 640, worker * 8 + lane, worker * 16 + lane * 2)] = 1.0

    mod = tvm.IRModule.from_expr(kernel.with_attr("global_symbol", "main"))
    transformed = tilelang.transform.VectorizeLoop()(mod)["main"]
    stores = []
    tirx.stmt_functor.post_order_visit(transformed.body, lambda node: stores.append(node) if isinstance(node, tirx.BufferStore) else None)
    assert len(stores) == 1
    index = stores[0].indices[0]
    if kind == "unbounded":
        assert not isinstance(index, tirx.Ramp)
    else:
        assert isinstance(index, tirx.Ramp) and int(index.lanes) == 8
        assert tirx.analysis.expr_deep_equal(index.stride, 1) == (kind == "bounded")


@tilelang.testing.requires_musa
def test_vectorized_access_splits_to_legal_width():
    @T.prim_func
    def before(A: T.Tensor((64, 64, 8), T.float32)):
        with T.Kernel(1, 1, threads=64):
            shared = T.alloc_shared((64, 64, 8), T.float32)
            tid = T.get_thread_binding()
            for j in T.serial(64):
                for v in T.vectorized(8):
                    shared[tid, j, v] = A[tid, j, v]

    @T.prim_func
    def expected(A: T.Tensor((64, 64, 8), T.float32)):
        with T.Kernel(1, 1, threads=64):
            shared = T.alloc_shared((64, 64, 8), T.float32)
            tid = T.get_thread_binding()
            for j, group in T.grid(64, 2):
                for v in T.vectorized(4):
                    shared[tid, j, group * 4 + v] = A[tid, j, group * 4 + v]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    with tvm.target.Target({"kind": "musa", "arch": "mp_31"}):
        transformed = tilelang.transform.LegalizeVectorizedLoop()(mod)
    tvm.ir.assert_structural_equal(transformed["main"].body, expected.body)


@tilelang.testing.requires_musa
def test_swizzled_tail_access_retains_eight_lanes():
    @T.prim_func
    def kernel(K: T.handle):
        Kb = T.match_buffer(K, (1024, 1, 292), T.bfloat16, strides=(292, 292, 1))
        shared = T.alloc_shared((64, 256), T.bfloat16)
        p = T.alloc_local((1,), T.int32)
        ty = T.alloc_local((1,), T.int32)
        kk = T.alloc_local((4,), T.int32)
        p[0] = 0
        ty[0] = 0
        kk[0] = 0
        for r in T.unroll(4):
            for v in T.vectorized(8):
                shared[
                    (p[0] * 8 + v + 192) // 128 * 32 + (r * 16 + ty[0]) // 2,
                    (r * 16 + ty[0]) % 2 * 128
                    + T.bitwise_xor((p[0] * 8 + v + 192) % 128 // 8, (r * 16 + ty[0]) % 16) * 8
                    + (p[0] * 8 + v + 192) % 8,
                ] = Kb[kk[r], 0, p[0] * 8 + v + 224]

    # This is an IR-only alignment proof, not a fully initialized kernel.
    mod = tvm.IRModule.from_expr(kernel)
    with tvm.target.Target({"kind": "musa", "arch": "mp_31"}):
        transformed = tilelang.transform.LegalizeVectorizedLoop()(mod)
    script = transformed.script()
    assert "T.vectorized" in script and "for v in range(8):" not in script


def _shared_update_ir(kind):
    i = tirx.Var("i", "int32")
    shared = tirx.decl_buffer(
        (128,),
        "float16",
        name="shared",
        scope="shared",
        strides=[2] if kind == "buffer_stride" else None,
        elem_offset=1 if kind == "buffer_offset" else 8 if kind == "aligned_offset" else 0,
        data_alignment=2 if kind == "buffer_alignment" else 64,
    )
    fragment = tirx.decl_buffer((64,), "float32", name="fragment", scope="local")
    index, local_index = i // 8 * 16 + i % 8, i * 2
    if kind == "permuted":
        index, local_index = i % 2 * 16 + i // 2, i
    elif kind == "four_lanes":
        index = i // 4 * 16 + i % 4
    elif kind == "broadcast_store":
        index = tirx.const(0)
    elif kind == "repeated_store":
        index = i % 8
    elif kind == "strided_store":
        index = i * 2
    elif kind == "unaligned":
        index += 1
    elif kind == "contiguous_local":
        local_index = i
    elif kind == "overlapping_splits":
        index = i // 8 * 4 + i % 8
    elif kind == "indirect":
        index = tirx.Cast("int32", fragment[i])
    load_buffer, load_index = shared, index
    if kind == "recurrence":
        load_index = index + 1
    elif kind == "alias":
        load_buffer = tirx.decl_buffer((128,), "float16", name="alias", data=shared.data, scope="shared")
        load_index = index + 1
    load = load_buffer[load_index]
    if kind == "predicated_load":
        load = tirx.BufferLoad(load_buffer, [load_index], predicate=i < 8)
    value = tirx.Cast("float32", load) - fragment[local_index]
    if kind == "call":
        value = tirx.call_extern("float32", "unknown", value)
    store = tirx.BufferStore(shared, tirx.Cast("float16", value), [index], predicate=i < 8 if kind == "predicated_store" else None)
    if kind == "conditional":
        body = tirx.IfThenElse(i < 7, store, None)
    elif kind == "multiple_stores":
        body = tirx.SeqStmt([store, tirx.BufferStore(fragment, value, [i])])
    else:
        body = store
    loop = tirx.For(
        i,
        1 if kind == "nonzero_min" else 0,
        15 if kind == "partial_extent" else 16,
        tirx.ForKind.UNROLLED,
        body,
        annotations={"unknown_annotation": 1} if kind == "annotated" else None,
        step=2 if kind == "nonunit_step" else None,
    )
    return tirx.PrimFunc([], tirx.SeqStmt([tirx.AllocBuffer(shared), tirx.AllocBuffer(fragment), loop]))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind,width", [("contiguous", 8), ("permuted", 8), ("four_lanes", 4), ("aligned_offset", 8)])
def test_shared_update_vector_copies_and_scalar_compute(kind, width):
    func = _shared_update_ir(kind).with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)
    with tvm.target.Target({"kind": "musa", "arch": "mp_31"}):
        mod = GroupSharedUpdates()(mod)
        mod = tilelang.transform.DecoupleTypeCast()(mod)
        mod = tilelang.transform.LegalizeVectorizedLoop()(mod)
    loops = []
    tirx.stmt_functor.post_order_visit(mod["main"].body, lambda node: loops.append(node) if isinstance(node, tirx.For) else None)
    vector_loops = [loop for loop in loops if loop.kind == tirx.ForKind.VECTORIZED]
    assert len(vector_loops) == 2
    assert all(int(loop.extent) == width for loop in vector_loops)
    assert any(loop.kind == tirx.ForKind.SERIAL and int(loop.extent) == width for loop in loops)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "kind",
    [
        "broadcast_store",
        "repeated_store",
        "strided_store",
        "unaligned",
        "contiguous_local",
        "recurrence",
        "alias",
        "call",
        "conditional",
        "multiple_stores",
        "overlapping_splits",
        "indirect",
        "predicated_load",
        "predicated_store",
        "nonzero_min",
        "partial_extent",
        "nonunit_step",
        "annotated",
        "buffer_stride",
        "buffer_offset",
        "buffer_alignment",
    ],
)
def test_shared_update_preserves_unsupported_or_dependent_loops(kind):
    func = _shared_update_ir(kind).with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)
    transformed = tilelang.transform.DecoupleTypeCast()(GroupSharedUpdates()(mod))
    tvm.ir.assert_structural_equal(mod, transformed)


def _broadcast_constants_kernel(dtype, single_writer):
    @T.prim_func
    def kernel(
        A: T.Tensor((32,), dtype),
        B: T.Tensor((16,), dtype),
        C: T.Tensor((8,), dtype),
        D: T.Tensor((4,), dtype),
        E: T.Tensor((2,), dtype),
    ):
        with T.Kernel(1, threads=32):
            if not single_writer or T.get_thread_binding() == 0:
                value = T.alloc_var(dtype, 1.0)
                for i in T.vectorized(32):
                    A[i] = value
                for i in T.vectorized(16):
                    B[i] = 13.5
                for i in T.vectorized(8):
                    C[i] = 3.14
                for i in T.vectorized(4):
                    D[i] = 2.72
                for i in T.vectorized(2):
                    E[i] = 430

    return kernel


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2", "float16"])
def test_hoist_broadcast_constants_codegen_and_values(dtype):
    # Keep the original overlapping-thread graph for compile-only checking.
    source = tilelang.compile(_broadcast_constants_kernel(dtype, False), target="musa").get_kernel_source()
    assert len(re.findall(r"\b\w+\s+broadcast_var(?:_\d+)?\s*=", source)) == 4
    # The numerical graph has a single writer, avoiding redundant races from
    # 32 threads executing the same explicit vectorized global stores.
    compiled = tilelang.compile(_broadcast_constants_kernel(dtype, True), target="musa", out_idx=list(range(5)))
    for actual, size, value in zip(compiled(), (32, 16, 8, 4, 2), (1.0, 13.5, 3.14, 2.72, 430.0)):
        expected = torch.full((size,), value).to(getattr(torch, dtype))
        torch.testing.assert_close(actual.cpu().float(), expected.float(), atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_hoist_fp8_zero_broadcast():
    @T.prim_func
    def kernel(A: T.Tensor((8,), T.float8_e4m3fn)):
        with T.Kernel(1, threads=32):
            for i in T.vectorized(8):
                A[i] = 0

    # Same compile-only, overlapping-thread graph as the original issue.
    source = tilelang.compile(kernel, target="musa").get_kernel_source()
    assert len(re.findall(r"\b\w+\s+broadcast_var(?:_\d+)?\s*=", source)) == 1


@tilelang.testing.requires_musa
def test_hoist_broadcast_preserves_store_predicate():
    buffer = tirx.decl_buffer((4,), "float32")
    valid = tirx.Var("valid", "bool")
    predicate = tirx.Broadcast(valid, 4)
    store = tirx.BufferStore(buffer, tirx.Broadcast(tirx.const(1.0, "float32"), 4), [tirx.Ramp(0, 1, 4)], predicate=predicate)
    func = tirx.PrimFunc([buffer.data, valid], store).with_attr("global_symbol", "main")
    mod = tilelang.transform.HoistBroadcastValues()(tvm.IRModule.from_expr(func))
    stores = []
    tirx.stmt_functor.post_order_visit(mod["main"].body, lambda node: stores.append(node) if isinstance(node, tirx.BufferStore) else None)
    assert len(stores) == 1
    assert stores[0].predicate is not None
    tvm.ir.assert_structural_equal(stores[0].predicate, predicate)


@tilelang.testing.requires_musa
def test_parallel_repeat_with_non_variable_iteration_mark():
    @T.prim_func
    def kernel(A: T.Tensor((16, 14), T.int32), B: T.Tensor((16, 448), T.int32)):
        with T.Kernel(1, threads=128):
            A_local = T.alloc_fragment((16, 14), T.int32)
            B_local = T.alloc_fragment((16, 448), T.int32)
            T.copy(A, A_local)
            T.copy(B, B_local)
            for i, j in T.Parallel(16, 448):
                B[i, j] += A_local[i, j // 32]

    compiled = tilelang.compile(kernel, target="musa")
    a = torch.arange(16 * 14, dtype=torch.int32).reshape(16, 14)
    b = -torch.arange(16 * 448, dtype=torch.int32).reshape(16, 448)
    actual = b.to("musa")
    compiled(a.to("musa"), actual)
    torch.testing.assert_close(actual.cpu(), b + a.repeat_interleave(32, dim=1), atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_parallel_scalar_variable_assignment_stays_scalar():
    @T.prim_func
    def kernel(Data: T.Tensor((2048,), T.int32)):
        with T.Kernel(1, threads=64):
            idx = T.alloc_var(T.int32)
            for i in T.Parallel(2048):
                idx = i
                Data[i] = idx

    compiled = tilelang.compile(kernel, target="musa")
    source = compiled.get_kernel_source()
    assert re.search(r"for \(int \w+ = 0; \w+ < 32; \+\+\w+\)", source), source
    assert "int2" not in source and "int4" not in source
    data = torch.full((2048,), -17, dtype=torch.int32, device="musa")
    compiled(data)
    torch.testing.assert_close(data.cpu(), torch.arange(2048, dtype=torch.int32), atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_dynamic_block_dependent_serial_bound_lowering():
    num_tokens = T.dynamic("num_tokens")

    @T.prim_func
    def kernel(A: T.Tensor((num_tokens,), T.float32)):
        with T.Kernel(num_tokens) as sm_id:
            stop = sm_id + 1
            for block_idx in T.serial(sm_id, stop):
                _pid_x, _pid_y = (block_idx, 1)

    tilelang.compile(kernel, target="musa")


@tilelang.testing.requires_musa
def test_fragment_row_predicate_is_hoisted_outside_loop():
    @T.prim_func
    def kernel(A: T.Tensor((2, 512), T.float32), B: T.Tensor((2, 512), T.float32), C: T.Tensor((2,), T.float32)):
        with T.Kernel(1, threads=256):
            A_local = T.alloc_fragment((2, 512), T.float32)
            B_local = T.alloc_fragment((2, 512), T.float32)
            C_local = T.alloc_fragment((2,), T.float32)
            T.copy(A, A_local)
            T.copy(C, C_local)
            for i, j in T.Parallel(2, 512):
                if C_local[i] >= 0:
                    B_local[i, j] = A_local[i, j]
            T.copy(B_local, B)

    # Original negative rows are uninitialized: this is compile-only.
    source = tilelang.compile(kernel, target="musa").get_kernel_source()
    if_pos, loop_pos = source.find("if ("), source.find("for (")
    assert if_pos >= 0 and (loop_pos < 0 or if_pos < loop_pos), source


@tilelang.testing.requires_musa
def test_serial_column_copy_from_small_fragment():
    @T.prim_func
    def kernel(S: T.Tensor((8,), T.bfloat16), D: T.Tensor((4, 64), T.bfloat16)):
        with T.Kernel(1, threads=128):
            S_shared = T.alloc_shared((8,), T.bfloat16)
            S_fragment = T.alloc_fragment((8,), T.float32)
            D_shared = T.alloc_shared((4, 64), T.bfloat16)
            T.copy(S, S_shared)
            T.copy(S_shared, S_fragment)
            for k in T.serial(64):
                for i in T.Parallel(4):
                    D_shared[i, k] = S_fragment[i]
            T.copy(D_shared, D)

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1], pass_configs={"tl.disable_warp_specialized": True})
    values = torch.randn(8, generator=torch.Generator().manual_seed(2333)).bfloat16()
    expected = values[:4, None].repeat(1, 64)
    torch.testing.assert_close(compiled(values.to("musa")).cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "shape,sm_num", [((4, n), 3) for n in (1, 2, 4, 8, 9, 10, 11, 12)] + [((4, 9), 36), ((7, 11), 5), ((3, 5, 10), 4), ((2, 3), 16)]
)
def test_persistent_iterator_visits_every_tile_once(shape, sm_num):
    if len(shape) == 2:

        @T.prim_func
        def kernel(Visited: T.Tensor(shape, T.int32)):
            with T.Kernel(sm_num, threads=1) as block_id:
                for i, j in T.Persistent(list(shape), sm_num, block_id):
                    Visited[i, j] += 1
    else:

        @T.prim_func
        def kernel(Visited: T.Tensor(shape, T.int32)):
            with T.Kernel(sm_num, threads=1) as block_id:
                for i, j, k in T.Persistent(list(shape), sm_num, block_id):
                    Visited[i, j, k] += 1

    compiled = tilelang.compile(kernel, target="musa")
    visited = torch.zeros(shape, dtype=torch.int32, device="musa")
    compiled(visited)
    torch.testing.assert_close(visited.cpu(), torch.ones(shape, dtype=torch.int32), atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_loop_unswitch_with_multiple_bound_values_compiles():
    @T.prim_func
    def kernel(indices: T.Tensor((1,), T.int32)):
        with T.Kernel(1):
            temporary = T.alloc_shared((1,), T.int32)
            for i in T.serial(0, 4, 2):
                index = indices[i]
                T.assume(0 <= index < 1)
                if index != -1:
                    T.atomic_add(temporary[index], 1)

    # Preserve the original compile-only graph, including its short input
    # shape and uninitialized shared atomic target. It must not be executed.
    tilelang.compile(kernel, target="musa")


@tilelang.jit
def _proof_store(B, kind: str):
    B: T.Tensor((16384,), T.float32)
    with T.Kernel(1, threads=640):
        worker = T.get_thread_binding()
        for lane in T.vectorized(8):
            if kind == "bounded":
                B[
                    T.if_then_else(
                        worker < 640,
                        worker * 8 + lane,
                        worker * 16 + lane * 2,
                    )
                ] = T.float32(1)
            elif kind == "strided":
                B[worker * 16 + lane * 2] = T.float32(1)
            else:
                B[worker * 8 + lane] = T.float32(1)


def _proof_vectorized_index(kind, disable):
    config = {}
    if disable is not None:
        config[tilelang.PassConfigKey.TL_DISABLE_ENHANCED_VECTORIZE_PROOF] = disable
    func = _proof_store.get_tir(kind=kind)
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    with tvm.transform.PassContext(config=config):
        mod = tilelang.transform.MaterializeKernelLaunch()(mod)
        mod = tilelang.transform.VectorizeLoop()(mod)

    stores = []

    def visit(node):
        if isinstance(node, tirx.BufferStore):
            stores.append(node)

    tirx.stmt_functor.post_order_visit(mod["main"].body, visit)
    assert len(stores) == 1
    return stores[0].indices[0]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("disable", [None, False, True])
def test_vectorize_proof_can_be_disabled(disable):
    index = _proof_vectorized_index("bounded", disable)
    if disable is True:
        assert not isinstance(index, tirx.Ramp)
    else:
        assert isinstance(index, tirx.Ramp)
        assert index.lanes == 8
        assert tirx.analysis.expr_deep_equal(index.stride, 1)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("disable", [None, False, True])
def test_disabling_vectorize_proof_preserves_ordinary_vectorization(disable):
    index = _proof_vectorized_index("contiguous", disable)
    assert isinstance(index, tirx.Ramp)
    assert index.lanes == 8
    assert tirx.analysis.expr_deep_equal(index.stride, 1)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("disable", [None, False, True])
def test_non_contiguous_proof_store_is_not_proved_contiguous(disable):
    index = _proof_vectorized_index("strided", disable)
    assert isinstance(index, tirx.Ramp)
    assert not tirx.analysis.expr_deep_equal(index.stride, 1)




@tilelang.testing.requires_musa
@pytest.mark.parametrize("disable", [False, True])
@pytest.mark.parametrize("kind", ["bounded", "contiguous", "strided"])
def test_optional_vectorize_proof_preserves_values(disable, kind):
    kernel = tilelang.compile(_proof_store.get_tir(kind=kind), target="musa", pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_ENHANCED_VECTORIZE_PROOF: disable,
    })
    values = torch.full((16384,), -3.0, device="musa")
    kernel(values)
    expected = torch.full((16384,), -3.0)
    if kind == "strided":
        expected[:640 * 16:2] = 1
    else:
        expected[:640 * 8] = 1
    torch.testing.assert_close(values.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "start,extent,operation",
    [
        (start, extent, operation)
        for start in (0, 1, 4)
        for extent in (4, 8)
        for operation in ("mul", "exp2", "cast")
        # The zero-based eight-element exp2/cast cases are exercised by
        # test_late_vectorize_elementwise above.
        if (start, extent, operation) not in ((0, 8, "exp2"), (0, 8, "cast"))
    ],
)
def test_late_vectorize_loop_minimum(start, extent, operation):
    dtype = "bfloat16" if operation == "cast" else "float32"

    @T.prim_func
    def program(src: T.Tensor((start + extent,), T.float32), output: T.Tensor((extent,), dtype)):
        with T.Kernel(1, threads=1):
            for index in T.serial(start, start + extent):
                if operation == "mul":
                    output[index - start] = src[index] * T.float32(2)
                elif operation == "exp2":
                    output[index - start] = T.exp2(src[index])
                else:
                    output[index - start] = T.cast(src[index], T.bfloat16)

    kernel = tilelang.compile(
        program, target="musa", out_idx=[1],
        pass_configs={
            "tl.enable_musa_burst": True,
            "tl.disable_warp_specialized": True,
            "tl.disable_tma_lower": True,
            "tl.disable_thread_storage_sync": True,
        },
    )
    values = torch.arange(start + extent, dtype=torch.float32, device="musa")
    sliced = values[start:start + extent]
    expected = sliced * 2 if operation == "mul" else torch.exp2(sliced) if operation == "exp2" else sliced.bfloat16()
    tolerance = dict(rtol=1e-5, atol=1e-6) if operation == "exp2" else dict(rtol=0, atol=0)
    torch.testing.assert_close(kernel(values), expected, **tolerance)


_late_scope_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
}


@tilelang.jit(target="musa", pass_configs=_late_scope_PASS_CONFIGS)
def _late_scope_kernel_with_scaled_fragment(A, Scale, group_size=16, divide=False):
    A: T.Tensor((128,), T.float32)
    Scale: T.Tensor((128,), T.float32)
    Out = T.empty((128,), T.float32)

    with T.Kernel(1, threads=1):
        values = T.alloc_local((128,), T.float32)
        for i in T.unroll(128):
            values[i] = A[i]
        for i in T.unroll(128):
            if divide:
                values[i] *= Scale[i // group_size] / Scale[127]
            else:
                values[i] *= Scale[i // group_size]
        for i in T.unroll(128):
            Out[i] = values[i]

    return Out


@tilelang.jit(target="musa", pass_configs=_late_scope_PASS_CONFIGS)
def _late_scope_kernel_with_local_mul_recurrence(A):
    A: T.Tensor((1,), T.float32)
    Out = T.empty((1,), T.float32)

    with T.Kernel(1, threads=1):
        values = T.alloc_local((5,), T.float32)
        values[0] = A[0]
        for i in T.unroll(4):
            values[i + 1] = values[i] * T.float32(2)
        Out[0] = values[4]

    return Out


@tilelang.jit(target="musa", pass_configs=_late_scope_PASS_CONFIGS)
def _late_scope_kernel_with_loop_local_softplus_binding(A, Scale):
    N = T.dynamic("N")
    A: T.Tensor((N, 4), T.float32)
    Scale: T.Tensor((1,), T.float32)
    Out = T.empty((N, 4), T.float32)

    with T.Kernel(1, threads=1):
        scale = -T.exp2(Scale[0] * T.float32(1.4426950408889634))
        values = T.alloc_local((4,), T.float32)
        for step in T.serial(N):
            for i in T.unroll(4):
                values[i] = A[step, i]
            for i in T.unroll(4):
                x = values[i]
                softplus_x = T.if_then_else(
                    x <= 20,
                    T.log(1 + T.exp2(x * T.float32(1.4426950408889634))),
                    values[i],
                )
                values[i] = scale * softplus_x
            for i in T.unroll(4):
                Out[step, i] = values[i]

    return Out


@tilelang.testing.requires_musa
def test_loop_local_softplus_binding_keeps_scalar_scope():
    kernel = _late_scope_kernel_with_loop_local_softplus_binding.compile()
    inp = torch.tensor(
        [[-30, -4, 0, 1], [19, 20, 21, 40]], device="musa", dtype=torch.float32
    )
    scale = torch.tensor([0.7], device="musa")
    expected = -torch.exp(scale) * torch.where(
        inp <= 20, torch.log1p(torch.exp(inp)), inp
    )
    torch.testing.assert_close(kernel(inp, scale), expected, rtol=1e-5, atol=1e-6)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("divide", [False, True])
def test_row_scaled_fragment_uses_burst_mul(divide):
    kernel = _late_scope_kernel_with_scaled_fragment.compile(divide=divide)
    assert "tl::mul4(" in kernel.get_kernel_source()

    inp = torch.linspace(-2, 2, 128, device="musa")
    scale = torch.linspace(0.25, 1.25, 128, device="musa")
    expected = inp * scale[torch.arange(128, device="musa") // 16]
    if divide:
        expected /= scale[127]
    torch.testing.assert_close(kernel(inp, scale), expected, rtol=1e-6, atol=1e-6)


@tilelang.testing.requires_musa
def test_mul_scale_boundary_is_preserved():
    kernel = _late_scope_kernel_with_scaled_fragment.compile(group_size=3)
    assert "tl::mul4(" not in kernel.get_kernel_source()

    inp = torch.linspace(-2, 2, 128, device="musa")
    scale = torch.linspace(0.25, 1.25, 128, device="musa")
    expected = inp * scale[torch.arange(128, device="musa") // 3]
    torch.testing.assert_close(kernel(inp, scale), expected, rtol=1e-6, atol=1e-6)


@tilelang.jit(target="musa", pass_configs=_late_scope_PASS_CONFIGS)
def _late_scope_kernel_with_lane_varying_call(A, B):
    A: T.Tensor((128,), T.float32)
    B: T.Tensor((128,), T.float32)
    Out = T.empty((128,), T.float32)

    with T.Kernel(1, threads=1):
        values = T.alloc_local((128,), T.float32)
        factors = T.alloc_local((128,), T.float32)
        for i in T.unroll(128):
            values[i] = A[i]
            factors[i] = B[i]
        for i in T.unroll(128):
            values[i] *= T.sqrt(factors[i])
        for i in T.unroll(128):
            Out[i] = values[i]

    return Out


@tilelang.testing.requires_musa
def test_lane_varying_call_keeps_scalar_mul():
    kernel = _late_scope_kernel_with_lane_varying_call.compile()
    assert "tl::mul4(" not in kernel.get_kernel_source()

    inp = torch.linspace(-2, 2, 128, device="musa")
    factors = torch.linspace(0.25, 1.25, 128, device="musa")
    torch.testing.assert_close(
        kernel(inp, factors), inp * torch.sqrt(factors), rtol=1e-6, atol=1e-6
    )


@tilelang.testing.requires_musa
def test_local_mul_recurrence_is_not_late_vectorized():
    kernel = _late_scope_kernel_with_local_mul_recurrence.compile()
    assert "tl::mul4(" not in kernel.get_kernel_source()

    inp = torch.tensor([1.5], device="musa")
    torch.testing.assert_close(kernel(inp), inp * 16, rtol=0, atol=0)


def _check_hoisted_broadcast(original, transformed):
    target = tilelang.backend.target.determine_target("musa", return_object=True)
    mod = tvm.IRModule.from_expr(original.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.HoistBroadcastValues()(mod)

    transformed = tvm.IRModule.from_expr(transformed.with_attr("global_symbol", "main"))
    transformed = tvm.tirx.transform.BindTarget(target)(transformed)

    tvm.ir.assert_structural_equal(mod["main"], transformed["main"], True)


@tilelang.testing.requires_musa
def test_transform_hoist():
    @T.prim_func
    def before():
        with T.Kernel(8):
            A_shared = T.decl_buffer((256), T.float8_e4m3fn, scope="shared.dyn")
            A_shared[0:8] = T.Broadcast(T.float8_e4m3fn(1.2), 8) + T.Broadcast(T.float8_e4m3fn(3.4), 8)

    @T.prim_func
    def after():
        with T.Kernel(8):
            A_shared = T.decl_buffer((256), T.float8_e4m3fn, scope="shared.dyn")
            broadcast_var: T.float8_e4m3fn = T.float8_e4m3fn(1.2)
            broadcast_var_1: T.float8_e4m3fn = T.float8_e4m3fn(3.4)
            A_shared[0:8] = T.Broadcast(broadcast_var, 8) + T.Broadcast(broadcast_var_1, 8)

    _check_hoisted_broadcast(before, after)


@tilelang.testing.requires_musa
def test_transform_hoist_let_stmt():
    @T.prim_func
    def before():
        with T.Kernel(8):
            A_shared = T.decl_buffer((256), T.float8_e4m3fn, scope="shared.dyn")
            val: T.float8_e4m3fnx8 = T.Broadcast(T.float8_e4m3fn(1.2), 8) + T.Broadcast(T.float8_e4m3fn(3.4), 8)
            A_shared[0:8] = val

    @T.prim_func
    def after():
        with T.Kernel(8):
            A_shared = T.decl_buffer((256), T.float8_e4m3fn, scope="shared.dyn")
            broadcast_var: T.float8_e4m3fn = T.float8_e4m3fn(1.2)
            broadcast_var_1: T.float8_e4m3fn = T.float8_e4m3fn(3.4)
            val: T.float8_e4m3fnx8 = T.Broadcast(broadcast_var, 8) + T.Broadcast(broadcast_var_1, 8)
            A_shared[0:8] = val

    _check_hoisted_broadcast(before, after)


@tilelang.testing.requires_musa
def test_transform_hoist_let_stmt_with_nested_bufferstore_broadcasts():
    """Test case for the bug where BufferStore in LetStmt body clears pending_defs.

    This test validates that broadcasts hoisted from a LetStmt's value expression
    are preserved even when the body contains a BufferStore with additional broadcasts.
    """

    @T.prim_func
    def before():
        with T.Kernel(8):
            A_shared = T.decl_buffer((256), T.float8_e4m3fn, scope="shared.dyn")
            # LetStmt value has broadcasts
            val: T.float8_e4m3fnx8 = T.Broadcast(T.float8_e4m3fn(1.2), 8) + T.Broadcast(T.float8_e4m3fn(3.4), 8)
            # Body is a BufferStore with additional broadcasts
            A_shared[0:8] = val + T.Broadcast(T.float8_e4m3fn(5.6), 8)

    @T.prim_func
    def after():
        with T.Kernel(8):
            A_shared = T.decl_buffer((256), T.float8_e4m3fn, scope="shared.dyn")
            # Hoisted from LetStmt value
            broadcast_var: T.float8_e4m3fn = T.float8_e4m3fn(1.2)
            broadcast_var_1: T.float8_e4m3fn = T.float8_e4m3fn(3.4)
            val: T.float8_e4m3fnx8 = T.Broadcast(broadcast_var, 8) + T.Broadcast(broadcast_var_1, 8)
            # Hoisted from BufferStore
            broadcast_var_2: T.float8_e4m3fn = T.float8_e4m3fn(5.6)
            A_shared[0:8] = val + T.Broadcast(broadcast_var_2, 8)

    _check_hoisted_broadcast(before, after)
