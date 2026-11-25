"""MUSA parameter qualifiers, allocation lifetime and shared memory lowering."""

import re
import numpy as np

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tvm import tirx
from tvm.script import tirx as CT


@tilelang.testing.requires_musa
@pytest.mark.parametrize("nonrestrict", [False, True])
def test_parameter_restrict_qualifiers(nonrestrict):
    @T.prim_func
    def kernel(x: T.Tensor((128,), T.float32), y: T.Tensor((128,), T.float32)):
        with T.Kernel(128, threads=32) as pid:
            if nonrestrict:
                T.annotate_restrict_buffers(x, y)
            y[pid] = x[pid] + 1.0

    artifact = tilelang.lower(kernel, target="musa")
    signature = next(line for line in artifact.kernel_source.splitlines() if line.startswith('extern "C" __global__ void'))
    assert ("__restrict__" in signature) is not nonrestrict
    if not nonrestrict:
        assert re.search(r"const float\s*\*\s*__restrict__\s+x\b", signature)
        assert re.search(r"(?<!const )float\s*\*\s*__restrict__\s+y\b", signature)
        functions = [func for func in artifact.device_mod.functions.values() if isinstance(func, tvm.tirx.PrimFunc)]
        assert functions
        readonly = functions[0].attrs.get("tl.readonly_param_indices")
        assert readonly is not None and 0 in list(map(int, readonly)) and 1 not in list(map(int, readonly))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("pure", [False, True])
def test_extern_pointer_readonly_analysis(alias, pure):
    pointer_type = tvm.ir.PointerType(tvm.ir.PrimType("int32"), "global")
    data = tirx.Var("data", pointer_type)
    pointer = tirx.Var("alias", pointer_type) if alias else data
    call = tirx.call_pure_extern if pure else tirx.call_extern
    body = tirx.Evaluate(call("int32", "external_function", pointer))
    if alias:
        body = tirx.SeqStmt([tirx.Bind(pointer, data), body])
    module = tvm.IRModule({"main": tirx.PrimFunc([data], body)})
    function = tilelang.transform.AnnotateReadOnlyParams()(module)["main"]
    readonly = function.attrs.get("tl.readonly_param_indices", []) if function.attrs else []
    assert (0 in list(map(int, readonly))) is pure


_EXTERN_POINTER_SOURCE = """
__device__ __forceinline__ void write_external(int *out, int value) {
  out[0] = value + 1;
}
__device__ __forceinline__ int read_external(const int *input) {
  return input[0] + 1;
}
"""


@tilelang.testing.requires_musa
@pytest.mark.parametrize("mode", ["data", "address", "access", "read_access", "pure"])
def test_extern_pointer_qualifiers_and_values(mode):
    @T.prim_func
    def kernel(A: T.Tensor((1,), T.int32), B: T.Tensor((32,), T.int32)):
        with T.Kernel(1, threads=32):
            T.import_source(_EXTERN_POINTER_SOURCE)
            if T.get_thread_binding() == 0:
                if mode == "pure":
                    B[0] = T.call_pure_extern("int32", "read_external", A.data)
                elif mode == "read_access":
                    B[0] = T.call_extern("int32", "read_external", A.access_ptr("r"))
                elif mode == "data":
                    T.call_extern("handle", "write_external", B.data, A[0])
                elif mode == "address":
                    T.call_extern("handle", "write_external", T.address_of(B[0]), A[0])
                else:
                    T.call_extern("handle", "write_external", B.access_ptr("w"), A[0])

    compiled = tilelang.compile(kernel, target="musa")
    source = compiled.get_kernel_source()
    signature = next(line for line in source.splitlines() if line.startswith('extern "C" __global__ void'))
    assert re.search(r"const int\s*\*\s*__restrict__\s+A\b", signature)
    assert re.search(r"(?<!const )int\s*\*\s*__restrict__\s+B\b", signature)
    values = torch.tensor([41], dtype=torch.int32, device="musa")
    output = torch.full((32,), -7, dtype=torch.int32, device="musa")
    compiled(values, output)
    expected = torch.full((32,), -7, dtype=torch.int32)
    expected[0] = 42
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_dynamic_shared_merge_keeps_named_aliases():
    @T.prim_func
    def kernel(A: T.Tensor((32,), T.float16), B: T.Tensor((32,), T.float16), C: T.Tensor((32,), T.float16)):
        with T.Kernel(1, threads=32):
            A_shared = T.alloc_shared((32,), T.float16)
            B_shared = T.alloc_shared((32,), T.float16)
            A_shared[0] = A[0]
            B_shared[0] = B[0]
            T.sync_threads()
            C[0] = A_shared[0] + B_shared[0]

    # Preserve the original compile-only graph, including its overlapping
    # identical scalar writes. It is not an execution/synchronization test.
    source = tilelang.lower(kernel, target="musa").kernel_source
    assert "extern __shared__ __align__(4096) uchar buf_dyn_shmem[];" in source
    assert "void* A_shared = ((void*)((char*)buf_dyn_shmem + 0));" in source
    assert "void* B_shared = ((void*)((char*)buf_dyn_shmem + 64));" in source
    assert "((half_t*)buf_dyn_shmem)" not in source


@tilelang.testing.requires_musa
def test_storage_rewrite_detect_inplace_toggle():
    num_tokens = T.dynamic("num_tokens")

    @T.prim_func
    def kernel(x: T.Tensor((num_tokens,), T.float32)):
        with T.Kernel(num_tokens, threads=32) as pid:
            read = T.alloc_var(T.int32)
            read = x[pid]
            write = T.alloc_var(T.int32)
            write = read * 2
            x[pid] = write

    sources = []
    for enabled in (False, True):
        with tvm.transform.PassContext(config={"tl.storage_rewrite_detect_inplace": enabled}):
            sources.append(tilelang.lower(kernel, target="musa").kernel_source)
    # local.var is represented by a one-element array in this backend.
    assert "read[0] = (read[0] * 2);" not in sources[0]
    assert "write[0] = (read[0] * 2);" in sources[0]
    assert "read[0] = (read[0] * 2);" in sources[1]


@tilelang.testing.requires_musa
def test_disabling_shared_reuse_preserves_sum():
    @T.prim_func
    def kernel(
        A: T.Tensor((1024,), T.float16), B: T.Tensor((1024,), T.float16), C: T.Tensor((1024,), T.float16), D: T.Tensor((1024,), T.float16)
    ):
        with T.Kernel(1, threads=128):
            a_shared = T.alloc_shared((1024,), T.float16)
            b_shared = T.alloc_shared((1024,), T.float16)
            c_shared = T.alloc_shared((1024,), T.float16)
            d_frag = T.alloc_fragment((1024,), T.float16)
            T.copy(A, a_shared)
            T.copy(B, b_shared)
            T.copy(C, c_shared)
            for i in T.Parallel(1024):
                d_frag[i] = a_shared[i] + b_shared[i] + c_shared[i]
            T.copy(d_frag, D)

    compiled = tilelang.compile(
        kernel,
        target="musa",
        out_idx=[3],
        pass_configs={"tl.disable_shared_memory_reuse": True, "tl.disable_tma_lower": True, "tl.disable_warp_specialized": True},
    )
    values = [torch.randn(1024, device="musa", dtype=torch.float16) for _ in range(3)]
    torch.testing.assert_close(compiled(*values), values[0] + values[1] + values[2], atol=1e-3, rtol=1e-3)


@tilelang.testing.requires_musa
def test_disabling_shared_reuse_separates_sequential_allocations():
    @T.prim_func
    def kernel(
        A: T.Tensor((1024,), T.float16),
        B: T.Tensor((1024,), T.float16),
        A_out: T.Tensor((1024,), T.float16),
        B_out: T.Tensor((1024,), T.float16),
    ):
        with T.Kernel(1, threads=128):
            a_shared = T.alloc_shared((1024,), T.float16)
            T.copy(A, a_shared)
            T.copy(a_shared, A_out)
            b_shared = T.alloc_shared((1024,), T.float16)
            T.copy(B, b_shared)
            T.copy(b_shared, B_out)

    a, b = [torch.randn(1024, device="musa", dtype=torch.float16) for _ in range(2)]
    for disabled in (False, True):
        compiled = tilelang.compile(
            kernel,
            target="musa",
            out_idx=[2, 3],
            pass_configs={"tl.disable_shared_memory_reuse": disabled, "tl.disable_tma_lower": True, "tl.disable_warp_specialized": True},
        )
        actual_a, actual_b = compiled(a, b)
        torch.testing.assert_close(actual_a, a, atol=0, rtol=0)
        torch.testing.assert_close(actual_b, b, atol=0, rtol=0)
        source = compiled.get_kernel_source()
        offsets = set(re.findall(r"void\*\s+\w+\s*=\s*\(\(void\*\)\(\(char\*\)buf_dyn_shmem\s*\+\s*(\d+)\)\);", source))
        assert len(offsets) >= 2 if disabled else len(offsets) == 1


def _nodes(stmt, kind):
    found = []
    tvm.tirx.stmt_functor.post_order_visit(stmt, lambda node: found.append(node) if isinstance(node, kind) else None)
    return found


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind", ["marked", "unmarked", "empty", "local.var", "fragment", "top-level", "storage-rewrite"])
def test_lexical_allocation_scope_ir(kind):
    target = tvm.target.Target("musa")

    @T.prim_func
    def kernel(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        T.func_attr({"global_symbol": "main", "target": target})
        T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        if kind == "top-level":
            with T.sblock():
                T.sblock_attr({"lexical_alloc_scope": 1})
                S = T.alloc_buffer((128,), T.float32, scope="local")
                S[tx] = A[tx]
                B[tx] = S[tx]
        else:
            for _ in T.serial(4):
                with T.sblock():
                    if kind in ("marked", "storage-rewrite"):
                        T.sblock_attr({"lexical_alloc_scope": 1})
                    if kind == "empty":
                        B[tx] = A[tx]
                    elif kind == "local.var":
                        idx = T.alloc_var(T.int32)
                        idx = tx
                        B[tx] = A[idx]
                    else:
                        S = T.alloc_buffer((128,), T.float32, scope="local.fragment" if kind == "fragment" else "local")
                        S[tx] = A[tx]
                        B[tx] = S[tx]

    mod = tilelang.transform.LowerOpaqueBlock()(tvm.IRModule.from_expr(kernel))
    if kind == "storage-rewrite":
        for transform in (
            tilelang.transform.Simplify(),
            tilelang.transform.FlattenBuffer(),
            tilelang.transform.VectorizeLoop(),
            tilelang.transform.StorageRewrite(),
        ):
            mod = transform(mod)
    scopes = [node for node in _nodes(mod["main"].body, tvm.tirx.AttrStmt) if node.attr_key == "lexical_alloc_scope"]
    if kind in ("marked", "top-level", "storage-rewrite"):
        assert scopes
        if kind == "marked":
            assert any(_nodes(scope.body, tvm.tirx.AllocBuffer) for scope in scopes)
    else:
        assert not scopes


@tilelang.testing.requires_musa
@pytest.mark.parametrize("top_level", [False, True])
def test_lexical_allocation_codegen_braces(top_level):
    @T.prim_func
    def kernel(A: T.Tensor((128, 4), T.float32), B: T.Tensor((128, 4), T.float32)):
        with T.Kernel(1, threads=128):
            if top_level:
                C = T.alloc_fragment((128,), T.float32)
                T.clear(C)
                for k in T.serial(4):
                    with T.sblock():
                        T.sblock_attr({"lexical_alloc_scope": 1})
                        S = T.alloc_buffer((128,), T.float32, scope="local")
                        S[T.get_thread_binding()] = A[T.get_thread_binding(), k]
                        C[T.get_thread_binding()] = S[T.get_thread_binding()]
                    C[T.get_thread_binding()] = C[T.get_thread_binding()] + T.float32(1)
                for k in T.serial(4):
                    B[T.get_thread_binding(), k] = C[T.get_thread_binding()]
            else:
                for k in T.serial(4):
                    with T.sblock():
                        T.sblock_attr({"lexical_alloc_scope": 1})
                        S = T.alloc_buffer((128,), T.float32, scope="local")
                        S[T.get_thread_binding()] = A[T.get_thread_binding(), k]
                        B[T.get_thread_binding(), k] = S[T.get_thread_binding()]
                    # The current codegen elides scopes equal to an entire
                    # loop body; retain a sibling to test a nonredundant scope.
                    B[T.get_thread_binding(), k] = B[T.get_thread_binding(), k] + T.float32(1)

    source = tilelang.compile(kernel, target="musa", out_idx=[1]).get_kernel_source()
    assert any(line.strip() == "{" for line in source.splitlines())
    if top_level:
        assert re.search(r"^\s*float [A-Za-z_]\w*\[\d+\];\s*$", source, re.MULTILINE)
        signature = re.search(r'extern "C" __global__ void(?: __launch_bounds__\([^)]*\))? [A-Za-z_]\w*_kernel\(', source)
        assert signature
        opening = source.find("{", signature.start())
        assert opening >= 0
        first = next(line.strip() for line in source[opening + 1 :].splitlines() if line.strip())
        assert first != "{"


@tilelang.testing.requires_musa
def test_allocation_planner_keeps_loop_header_local_variables_in_outer_scope():
    @T.prim_func
    def kernel(x: T.Tensor((256,), T.int64)):
        with T.Kernel(256, threads=128):
            a, b = T.alloc_var(T.int32), T.alloc_var(T.int32)
            T.fill(x[a:b], 0)

    target = tvm.target.Target("musa")
    mod = tvm.IRModule.from_expr(kernel.with_attr("global_symbol", "main"))
    with target:
        for transform in (
            tvm.tirx.transform.BindTarget(target),
            tilelang.transform.MaterializeKernelLaunch(),
            tilelang.transform.AddWrapperForSingleBufStore(),
            tilelang.transform.LegalizeNegativeIndex(),
            tilelang.transform.InjectAssumes(),
            tilelang.transform.Simplify(),
            tilelang.transform.IfStmtBinding(),
            tilelang.transform.PipelinePlanning(),
            tilelang.transform.InjectSoftwarePipeline(),
            tilelang.transform.LayoutInference(),
            tilelang.transform.LowerTileOp(),
            tilelang.transform.IfStmtBinding(),
            tilelang.transform.PlanAndUpdateBufferAllocationLocation(),
        ):
            mod = transform(mod)
    # Pass-only: the intentionally uninitialized bounds must not be executed.
    roots = [node for node in _nodes(mod["main"].body, tvm.tirx.SBlock) if node.name_hint == "tilelang_root"]
    assert len(roots) == 1
    outer = {buffer.name for buffer in roots[0].alloc_buffers if buffer.scope() == "local.var"}
    assert {"a", "b"} <= outer
    loop = _nodes(mod["main"].body, tvm.tirx.For)[0]
    inner = {buffer.name for block in _nodes(loop.body, tvm.tirx.SBlock) for buffer in block.alloc_buffers if buffer.scope() == "local.var"}
    assert "b" not in inner
