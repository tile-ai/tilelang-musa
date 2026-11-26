
import tilelang

import pytest
import torch
from tvm import ir, tirx

import tilelang.language as T
import tilelang.testing
from tilelang import tvm


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind", ["offset", "float16-vector", "int4-vector"])
def test_access_pointer_async_transfer_byte_counts(kind):
    dtype, size = (T.int4, 128) if kind == "int4-vector" else (T.float16, 64) if kind == "float16-vector" else (T.uint8, 64)

    @T.prim_func
    def kernel(A: T.Tensor((size,), dtype), B: T.Tensor((size,), dtype)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((size,), dtype)
            if kind == "offset":
                T.ptx_cp_async(T.access_ptr(shared[8], "w", 16), T.access_ptr(A[16], "r", 16), 16)
                B[0] = shared[8]
            else:
                for i in T.vectorized(32 if kind == "int4-vector" else 4):
                    T.ptx_cp_async(T.access_ptr(shared[i], "w", 1), T.access_ptr(A[i], "r", 1), 1)
                T.ptx_commit_group()
                T.ptx_wait_group(0)
                if kind == "float16-vector":
                    B[0] = shared[0]

    # The source graphs overlap across threads and only inspect lowering.
    source = tilelang.compile(kernel, target="musa").get_kernel_source()
    assert f"tl::cp_async_gs<{8 if kind == 'float16-vector' else 16}>" in source
    if kind == "float16-vector":
        assert "tl::cp_async_gs<2>" not in source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("tail", [False, True])
def test_explicit_async_copy_codegen_has_no_implicit_wait(tail):
    rows, cols, block = (130, 32, 128) if tail else (4, 1, 4)

    @T.prim_func
    def kernel(A: T.Tensor((rows, cols), T.float16), B: T.Tensor((rows, cols), T.float16)):
        with T.Kernel(T.ceildiv(rows, block), threads=128 if tail else 1) as bx:
            shared = T.alloc_shared((block, cols), T.float16)
            T.async_copy(A[bx * block : (bx + 1) * block, :], shared)
            if tail:
                B[0, 0] = A[0, 0]
            else:
                T.copy(shared, B)

    # No wait in either original graph: compile, never execute.
    source = tilelang.compile(kernel, target="musa").get_kernel_source()
    assert "tl::cp_async_gs_conditional<" in source if tail else "tl::cp_async_gs<8>" in source
    assert "tl::cp_async_wait<0>" not in source


@tilelang.testing.requires_musa
def test_async_copy_rejects_shared_to_shared_scope():
    @T.prim_func
    def kernel(A: T.Tensor((4,), T.float16), B: T.Tensor((4,), T.float16)):
        with T.Kernel(1, threads=1):
            src = T.alloc_shared((4,), T.float16)
            dst = T.alloc_shared((4,), T.float16)
            T.copy(A, src)
            T.async_copy(src, dst)
            T.copy(dst, B)

    with pytest.raises(tvm.error.InternalError, match=r"T\.async_copy only supports global-to-shared copies"):
        tilelang.compile(kernel, target="musa")


@tilelang.testing.requires_musa
def test_parallel_copy_can_disable_automatic_async_instruction():
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128,), T.float32)
            for i in T.Parallel(128):
                shared[i] = A[i]
            B[0] = shared[0]

    compiled = tilelang.compile(kernel, target="musa", pass_configs={"tl.enable_async_copy": False})
    assert "cp_async_gs<" not in compiled.get_kernel_source()


@tilelang.testing.requires_musa
def test_async_copy_tail_predicate_configuration():
    @T.prim_func
    def kernel(A: T.Tensor((130, 32), T.float16), B: T.Tensor((130, 32), T.float16)):
        with T.Kernel(2, threads=128) as bx:
            shared = T.alloc_shared((128, 32), T.float16)
            T.copy(A[bx * 128 : (bx + 1) * 128, :], shared)
            T.copy(shared, B[bx * 128 : (bx + 1) * 128, :], prefer_instruction="sync")

    sources = []
    for config in ({}, {"tl.disable_predicated_async_copy": False}):
        with tvm.transform.PassContext(config=config):
            sources.append(tilelang.lower(kernel, target="musa", enable_device_compile=False).kernel_source)
    assert "cp_async_gs_conditional<" not in sources[0]
    assert "cp_async_gs_conditional<" in sources[1]


_M = 1024


@pytest.mark.parametrize("src_index_dtype", ["int32", "int64"])
@pytest.mark.parametrize("dst_index_dtype", ["int32", "int64"])
@tilelang.testing.requires_musa
def test_automatic_async_copy_index_types(src_index_dtype, dst_index_dtype):
    from tvm import tirx

    from tilelang.musa.transform import LowerAsyncCopy

    source = tirx.decl_buffer((16,), "float32", name="source")
    shared = tirx.decl_buffer((16,), "float32", name="shared", scope="shared")
    src_offset = tirx.Var("src_offset", src_index_dtype)
    dst_offset = tirx.Var("dst_offset", dst_index_dtype)
    src_index = tirx.Ramp(src_offset * 4, tirx.const(1, src_index_dtype), 4)
    dst_index = tirx.Ramp(dst_offset * 4, tirx.const(1, dst_index_dtype), 4)
    body = tirx.BufferStore(shared, tirx.BufferLoad(source, [src_index]), [dst_index])
    major, minor = torch.musa.get_device_capability()
    target = tvm.target.Target({"kind": "musa", "arch": f"mp_{major}{minor}"})
    func = tirx.PrimFunc([source.data, shared.data, src_offset, dst_offset], body).with_attr("target", target)
    lowered = LowerAsyncCopy()(tvm.IRModule({"main": func}))["main"]
    calls = []

    def collect(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, tvm.ir.Op) and node.op.name == "tl.ptx_cp_async":
            calls.append(node)

    tirx.stmt_functor.post_order_visit(lowered.body, collect)
    assert len(calls) == 1
    assert int(calls[0].args[2]) == 4
    assert str(calls[0].args[0].args[0].indices[0].dtype) == dst_index_dtype
    assert str(calls[0].args[1].args[0].indices[0].dtype) == src_index_dtype


def _async_copy_kernel(dtype):
    @T.prim_func
    def kernel(
        src: T.Tensor((_M,), dtype),
        dst: T.Tensor((_M,), dtype),
    ):
        with T.Kernel(1, threads=128):
            smem = T.alloc_shared((_M,), dtype)
            T.async_copy(src, smem)
            T.ptx_wait_group(0)
            T.sync_threads()
            T.copy(smem, dst)

    return kernel


@T.prim_func
def _async_copy_conditional_kernel(
    src: T.Tensor((100,), T.float32),
    dst: T.Tensor((128,), T.float32),
):
    """The larger destination forces a source-boundary predicate."""
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((128,), T.float32)
        T.async_copy(src[0:100], smem)
        T.ptx_wait_group(0)
        T.sync_threads()
        T.copy(smem, dst)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", [T.float32, T.float8_e4m3fn])
def test_musa_async_copy_codegen(dtype):
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _async_copy_kernel(dtype),
            target=target,
            enable_device_compile=False,
        )

    source = artifact.kernel_source
    assert "#include <tl_templates/musa/common/async_copy.h>" in source
    expected_bytes = 8 if dtype is T.float8_e4m3fn else 16
    assert f"tl::cp_async_gs<{expected_bytes}>" in source
    assert "tl::cp_async_commit()" in source
    assert "tl::cp_async_wait<0>()" in source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", [T.float32, T.float8_e4m3fn])
def test_musa_async_copy_runtime_values(dtype):
    kernel = tilelang.compile(
        _async_copy_kernel(dtype),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    src_cpu = torch.arange(_M, dtype=torch.float32)
    if dtype is T.float8_e4m3fn:
        src_cpu = (src_cpu % 8).to(torch.float8_e4m3fn)
    dst = kernel(src_cpu.to("musa"))
    torch.musa.synchronize()

    torch.testing.assert_close(dst.cpu(), src_cpu, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_musa_async_copy_conditional_codegen_and_runtime():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _async_copy_conditional_kernel,
            target=target,
            enable_device_compile=False,
        )

    source = artifact.kernel_source
    assert "tl::cp_async_gs_conditional<4>" in source

    kernel = tilelang.compile(
        _async_copy_conditional_kernel,
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )
    src = torch.arange(100, dtype=torch.float32)
    dst = kernel(src.to("musa"))
    torch.musa.synchronize()
    expected = torch.zeros(128, dtype=torch.float32)
    expected[:100] = src
    torch.testing.assert_close(dst.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("explicit", [False, True])
def test_vectorized_scalar_async_copy(explicit):
    @T.prim_func
    def kernel(src: T.Tensor((4,), T.float32), out: T.Tensor((4,), T.float32)):
        with T.Kernel(1, threads=1):
            shared = T.alloc_shared((4,), T.float32)
            if explicit:
                T.async_copy(src, shared)
            else:
                for v in T.vectorized(4):
                    T.copy(src[v], shared[v], prefer_instruction="cp_async")
            if explicit:
                T.ptx_wait_group(0)
            T.copy(shared, out, prefer_instruction="sync")

    compiled = tilelang.compile(
        kernel,
        target="musa",
        out_idx=[1],
        pass_configs={"tl.disable_warp_specialized": True, "tl.disable_thread_storage_sync": explicit},
    )
    source = compiled.get_kernel_source()
    assert "tl::cp_async_gs<16>" in source
    assert source.count("tl::cp_async_wait<0>();") == 1
    values = torch.tensor([1.0, -2.0, 3.0, -4.0], device="musa")
    torch.testing.assert_close(compiled(values), values, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_explicit_vectorized_scalar_copy_has_no_automatic_wait():
    @T.prim_func
    def kernel(src: T.Tensor((4,), T.float32), out: T.Tensor((4,), T.float32)):
        with T.Kernel(1, threads=1):
            shared = T.alloc_shared((4,), T.float32)
            for v in T.vectorized(4):
                T.async_copy(src[v], shared[v])
            T.copy(shared, out, prefer_instruction="sync")

    # Inspect only: the explicit API requires a user wait before consumption.
    target = tvm.target.Target("musa")
    with target, tvm.transform.PassContext(config={"tl.disable_thread_storage_sync": True}):
        source = tilelang.lower(kernel, target=target, enable_device_compile=False).kernel_source
    assert "tl::cp_async_gs<4>" in source
    assert "tl::cp_async_wait<0>();" not in source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("robust", [False, True])
@pytest.mark.parametrize("lowered_pointer", [False, True])
@pytest.mark.parametrize("varying_predicate", [False, True])
@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("completion", ["none", "sync", "commit"])
def test_merge_async_copy_loops(robust, lowered_pointer, varying_predicate, offset, completion):
    from tvm import tirx

    @T.prim_func
    def before(A: T.Tensor((16,), T.float16), B: T.Tensor((16,), T.float16)):
        shared = T.alloc_buffer((16,), T.float16, scope="shared")
        descriptor = T.make_robust_desc(T.address_of(A[0]), 32)
        for v in T.unroll(2):
            if robust:
                T.attr(A.data, "tl.musa.source_robust_desc", descriptor)
                T.evaluate(
                    T.call_intrin(
                        "handle",
                        tirx.op.Op.get("tl.musa.cp_async_robust"),
                        T.access_ptr(shared[v * 4 + offset], "w", 4),
                        T.access_ptr(A[v * 4 + offset], "r", 4),
                        4,
                        descriptor,
                        v == 0 if varying_predicate else T.bool(True),
                    )
                )
            else:
                T.evaluate(
                    T.ptx_cp_async(
                        T.access_ptr(shared[v * 4 + offset], "w", 4),
                        T.access_ptr(A[v * 4 + offset], "r", 4),
                        4,
                        v == 0 if varying_predicate else T.bool(True),
                    )
                )
            if completion != "none":
                T.ptx_commit_group()
            if completion == "sync":
                T.ptx_wait_group(0)
                T.sync_threads()
        B[0] = shared[0]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    if lowered_pointer:
        mod = tilelang.transform.LowerAccessPtr()(mod)
    mod = tilelang.musa.transform.MergeAsyncCopy()(mod)
    calls, loops = [], []

    def visit(node):
        if isinstance(node, tirx.Call) and getattr(node.op, "name", "") in {"tl.ptx_cp_async", "tl.musa.cp_async_robust"}:
            calls.append(node)
        if isinstance(node, tirx.For):
            loops.append(node)

    tirx.stmt_functor.post_order_visit(mod["main"].body, visit)
    assert len(calls) == 1
    mergeable = not varying_predicate and offset == 0 and completion != "commit"
    assert len(loops) == (0 if mergeable else 1)
    assert int(calls[0].args[2]) == 4 * (2 if mergeable else 1)
    assert len(calls[0].args) == (5 if robust else 4)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_merged_robust_copy_uses_element_counts(dtype):
    from tvm import tirx

    elements = 16 // (tvm.DataType(dtype).bits // 8)
    per_copy = elements // 2

    @T.prim_func
    def kernel(A: T.Tensor((elements,), dtype), B: T.Tensor((elements,), dtype)):
        with T.Kernel(1, threads=1):
            shared = T.alloc_shared((elements,), dtype)
            descriptor = T.make_robust_desc(T.address_of(A[1]), (elements - 2) * (16 // elements))
            for v in T.serial(2):
                T.evaluate(
                    T.call_intrin(
                        "handle",
                        tirx.op.Op.get("tl.musa.cp_async_robust"),
                        T.access_ptr(shared[v * per_copy], "w", per_copy),
                        T.access_ptr(A[v * per_copy], "r", per_copy),
                        per_copy,
                        descriptor,
                    )
                )
            T.ptx_commit_group()
            T.ptx_wait_group(0)
            T.copy(shared, B, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    assert "tl::cp_async_gs_robust<16>" in compiled.get_kernel_source()
    values = torch.arange(1, elements + 1).to(getattr(torch, dtype))
    expected = values.clone()
    expected[0] = expected[-1] = 0
    torch.testing.assert_close(compiled(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("robust", [False, True])
def test_legacy_force_async_scalar_copy(parallel, robust):
    @T.prim_func
    def kernel(A: T.Tensor((256,), T.float16), B: T.Tensor((256,), T.float16)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((256,), T.float16)
            desc = T.make_robust_desc(T.address_of(A[0]), 128 * 2)
            if parallel:
                for i in T.Parallel(256):
                    T.copy(A[i], shared[i], force_async_copy=True, src_robust_desc=desc if robust else None)
            else:
                tid = T.get_thread_binding()
                for v in T.vectorized(8):
                    T.copy(A[tid * 8 + v], shared[tid * 8 + v], force_async_copy=True, src_robust_desc=desc if robust else None)
            T.ptx_wait_group(0)
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    source = compiled.get_kernel_source()
    assert "tl::cp_async_gs_robust<" in source if robust else "tl::cp_async_gs<" in source
    assert "tl::cp_async_gs<2>" not in source
    values = torch.arange(256, dtype=torch.float16, device="musa")
    expected = values.clone()
    if robust:
        expected[128:] = 0
    torch.testing.assert_close(compiled(values), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", [T.float16, T.float32])
def test_scalar_robust_copy_in_parallel(dtype):
    @T.prim_func
    def kernel(A: T.Tensor((256,), dtype), B: T.Tensor((256,), dtype)):
        with T.Kernel(1, threads=32):
            desc = T.make_robust_desc(T.address_of(A[0]), 128 * (2 if dtype == T.float16 else 4))
            for i in T.Parallel(256):
                T.copy(A[i], B[i], src_robust_desc=desc)

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    values = torch.arange(256, dtype=getattr(torch, dtype), device="musa")
    expected = values.clone()
    expected[128:] = 0
    torch.testing.assert_close(compiled(values), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("disable_sync", [False, True])
def test_legacy_async_copy_visibility_tracks_thread_sync(disable_sync):
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), T.float32)
            T.copy(A, shared, force_async_copy=True)
            T.copy(shared, B, prefer_instruction="sync")

    # The caller-managed variant deliberately has no wait: inspect it only.
    compiled = tilelang.compile(kernel, target="musa", pass_configs={"tl.disable_thread_storage_sync": disable_sync})
    source = compiled.get_kernel_source()
    assert "tl::cp_async_gs<" in source
    assert ("tl::cp_async_wait<0>" in source) == (not disable_sync)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("scope", ["shared", "shared.dyn"])
def test_legacy_scalar_async_copy_preserves_elementwise_store_and_bounds(scope):
    src = tirx.decl_buffer((16,), "float16")
    dst = tirx.decl_buffer((16,), "float16", scope=scope)
    desc = T.make_robust_desc(T.address_of(src[0]), 16)
    stmt = T.copy(src[0], dst[0], force_async_copy=True, src_robust_desc=desc)
    assert isinstance(stmt, tirx.AttrStmt)
    assert stmt.attr_key == "tl.musa.force_async_copy"
    assert stmt.body.attr_key == "tl.musa.source_robust_desc"
    ir.assert_structural_equal(stmt.body.value, desc)
    ir.assert_structural_equal(stmt.body.body, tirx.BufferStore(dst, src[0], [0]))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("robust", [False, True])
def test_legacy_scalar_async_copy_is_inserted_in_prim_func(robust):
    @T.prim_func
    def kernel(A: T.Tensor((256,), T.float16)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((256,), T.float16)
            desc = T.make_robust_desc(T.address_of(A[0]), 256)
            for i in T.Parallel(256):
                T.copy(A[i], shared[i], force_async_copy=True, src_robust_desc=desc if robust else None)

    attrs, stores = [], []

    def visit(node):
        if isinstance(node, tirx.AttrStmt):
            attrs.append(node.attr_key)
        if isinstance(node, tirx.BufferStore):
            stores.append(node)

    tirx.stmt_functor.post_order_visit(kernel.body, visit)
    assert attrs.count("tl.musa.force_async_copy") == 1
    assert attrs.count("tl.musa.source_robust_desc") == int(robust)
    assert len(stores) == 1


@tilelang.testing.requires_musa
def test_scalar_robust_copy_stays_elementwise_in_parallel():
    @T.prim_func
    def kernel(A: T.Tensor((256,), T.float32), B: T.Tensor((256,), T.float16)):
        with T.Kernel(1, threads=32):
            desc = T.make_robust_desc(T.address_of(A[0]), 128 * 4)
            for i in T.Parallel(256):
                T.copy(A[i], B[i], src_robust_desc=desc)

    attrs, stores, calls = [], [], []

    def visit(node):
        if isinstance(node, tirx.AttrStmt):
            attrs.append(node.attr_key)
        if isinstance(node, tirx.BufferStore):
            stores.append(node)
        if isinstance(node, tirx.Call):
            calls.append(getattr(node.op, "name", ""))

    tirx.stmt_functor.post_order_visit(kernel.body, visit)
    assert attrs.count("tl.musa.source_robust_desc") == 1
    assert len(stores) == 1
    assert isinstance(stores[0].value, tirx.Cast)
    assert "tl.tileop.copy" not in calls

@tilelang.jit
def per_thread_copy(A, dtype: str, width: int, robust: bool, active: int, elems: int):
    A: T.Tensor((32 * elems,), dtype)
    Out = T.empty((32 * elems,), dtype)
    with T.Kernel(1, threads=32):
        tid = T.get_thread_binding()
        shared = T.alloc_shared((32 * elems,), dtype)
        for i in T.unroll(elems):
            shared[tid * elems + i] = T.Cast(dtype, 97)
        T.sync_threads()
        if tid < active:
            if robust:
                bounds = T.make_robust_desc(A.data, 19 * width)
                T.thread_async_copy(A[tid * elems], shared[tid * elems], bytes=width, src_robust_desc=bounds)
            else:
                T.thread_async_copy(A[tid * elems], shared[tid * elems], bytes=width)
        T.ptx_commit_group()
        T.ptx_wait_group(0)
        T.sync_threads()
        for i in T.unroll(elems):
            Out[tid * elems + i] = shared[tid * elems + i]
    return Out


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype,bits", [("uint8", 8), ("bfloat16", 16), ("float32", 32)])
@pytest.mark.parametrize("width", [4, 8, 16])
@pytest.mark.parametrize("robust,active", [(False, 32), (False, 16), (True, 32)])
def test_per_thread_async_copy(dtype, bits, width, robust, active):
    elems = width * 8 // bits
    a = torch.arange(32 * elems).remainder(97).to(getattr(torch, dtype))
    kernel = per_thread_copy.compile(dtype=dtype, width=width, robust=robust, active=active, elems=elems)
    source = kernel.get_kernel_source()
    assert f"tl::cp_async_gs{'_robust' if robust else ''}<{width}>" in source
    assert source.count("tl::cp_async_commit();") == 1
    assert source.count("tl::cp_async_wait<0>();") == 1
    out = kernel(a.to("musa"))
    expected = a.clone()
    expected[active * elems :] = 97
    if robust:
        expected[19 * elems : active * elems] = 0
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)



@tilelang.testing.requires_musa
def test_thread_async_copy_validation():
    from tvm import tirx

    for width in (0, 2, 32, True, tirx.Var("width", "int32")):
        with pytest.raises(ValueError, match="4, 8 or 16"):
            T.thread_async_copy(None, None, bytes=width)
    with pytest.raises(ValueError, match="global BufferLoad"):
        T.thread_async_copy(tirx.const(1, "int32"), None, bytes=4)
