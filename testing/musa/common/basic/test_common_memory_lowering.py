"""MUSA parameter qualifiers, allocation lifetime and shared memory lowering."""

import re
import numpy as np

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tvm.script import tirx as HostT, ir as HostI
from tilelang.testing.ir import collect_calls, collect_nodes
from tvm.tirx.stmt_functor import ir_transform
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


def _split_run_split_host_device_passes(func: tvm.tirx.PrimFunc):
    """Run the necessary passes before and including SplitHostDevice."""
    mod = tvm.IRModule({func.attrs["global_symbol"]: func})
    mod = tvm.tirx.transform.BindTarget(tvm.target.Target("musa", "c"))(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    mod = tilelang.transform.InjectAssumes()(mod)
    mod = tilelang.transform.AnnotateDeviceRegions()(mod)
    mod = tilelang.transform.SplitHostDevice()(mod)
    return mod


def _split_get_device_func(mod: tvm.IRModule):
    """Get the device kernel function from the module."""
    for gvar, func in mod.functions.items():
        if "kernel" in gvar.name_hint:
            return func
    return None


def _split_get_host_func(mod: tvm.IRModule):
    """Get the host function from the module."""
    for gvar, func in mod.functions.items():
        if "kernel" not in gvar.name_hint:
            return func
    return None


def _split_collect_assume_vars(func: tvm.tirx.PrimFunc):
    """Collect all variables used in assume statements."""
    assume_vars = set()
    assume_nodes = []

    def collect_assumes(stmt):
        if isinstance(stmt, tirx.AttrStmt) and stmt.attr_key == "tl.assume":
            assume_nodes.append(stmt.node)

    tirx.stmt_functor.post_order_visit(func.body, collect_assumes)

    # Now collect variables from assume nodes
    def collect_vars_from_expr(expr):
        if isinstance(expr, tirx.Var):
            assume_vars.add(expr)

    for node in assume_nodes:
        tirx.stmt_functor.post_order_visit(node, collect_vars_from_expr)

    return assume_vars


def _split_get_var_name(var):
    """Get the name of a Var, handling different TVM versions."""
    if hasattr(var, "name_hint"):
        return var.name_hint
    elif hasattr(var, "name"):
        return var.name
    else:
        # Try to get name from string representation
        return str(var).split(":")[0].strip()


def _split_get_param_by_name(func: tvm.tirx.PrimFunc, name: str):
    """Get a parameter by name_hint."""
    for param in func.params:
        if _split_get_var_name(param) == name:
            return param
    return None


@tilelang.testing.requires_musa
def test_split_host_device_freshens_duplicate_decl_buffer():
    """Storage-rewritten branch-local views must remain valid buffer SSA."""
    scratch = tirx.decl_buffer((1,), "float32", name="scratch", scope="local")
    device_body = tirx.SeqStmt(
        [
            tirx.DeclBuffer(scratch),
            tirx.BufferStore(scratch, tirx.const(1, "float32"), [0]),
            tirx.DeclBuffer(scratch),
            tirx.BufferStore(scratch, tirx.const(2, "float32"), [0]),
        ]
    )
    device_region = tirx.AttrStmt(tvm.target.Target("musa"), "target", 0, device_body)
    func = tirx.PrimFunc([], device_region).with_attr("global_symbol", "main")
    mod = tilelang.transform.SplitHostDevice()(tvm.IRModule({"main": func}))

    device_func = _split_get_device_func(mod)
    assert device_func is not None
    declarations = []
    stores = []

    def collect_decl_buffer(stmt):
        if isinstance(stmt, tirx.DeclBuffer):
            declarations.append(stmt.buffer)
        if isinstance(stmt, tirx.BufferStore):
            stores.append(stmt.buffer)

    tirx.stmt_functor.post_order_visit(device_func.body, collect_decl_buffer)
    assert len(declarations) == 2
    assert len(stores) == 2
    assert not declarations[0].same_as(declarations[1])
    assert declarations[0].data.same_as(declarations[1].data)
    assert stores[0].same_as(declarations[0])
    assert stores[1].same_as(declarations[1])


@tilelang.testing.requires_musa
def test_split_host_device_with_user_assume():
    """Test that user-defined assumes are correctly copied to device function
    with proper variable substitution.

    This test verifies that:
    1. Assumes are copied from host to device function
    2. Variables in assumes refer to the device function parameters (not dangling)
    3. Host function correctly calls the kernel with original variables
    """
    n = T.dynamic("n")

    @T.prim_func
    def main(a: T.Tensor[(n,), T.int32]):
        T.assume(n >= 233 and n <= 1000)
        with T.Kernel(1, threads=128):
            for i in T.serial(T.ceildiv(n - 233, 123)):
                a[i] = 1

    mod = _split_run_split_host_device_passes(main)

    # Check that we have both host and device functions
    assert len(mod.functions) == 2, "Expected 2 functions (host and device)"

    device_func = _split_get_device_func(mod)
    host_func = _split_get_host_func(mod)

    assert device_func is not None, "Device function not found"
    assert host_func is not None, "Host function not found"

    # Check that device function has assume statements
    device_str = str(device_func)
    assert "tl.assume" in device_str, "Device function should have assume statements"

    # Check that assume variables are the same objects as function parameters
    # (not dangling variables like n_1)
    assume_vars = _split_collect_assume_vars(device_func)
    param_n = _split_get_param_by_name(device_func, "n")

    assert param_n is not None, "Device function should have parameter 'n'"

    # All 'n' variables in assumes should be the same object as the parameter
    for var in assume_vars:
        if _split_get_var_name(var) == "n":
            assert var.same_as(param_n), (
                f"Assume variable 'n' (id={id(var)}) should be the same object "
                f"as parameter 'n' (id={id(param_n)}). "
                "This indicates a variable substitution bug in SplitHostDevice."
            )


@tilelang.testing.requires_musa
def test_split_host_device_with_buffer_shape_assume():
    """Test that buffer shape assumes (auto-generated) are correctly handled."""
    n = T.dynamic("n")
    m = T.dynamic("m")

    @T.prim_func
    def main(a: T.Tensor[(n, m), T.float32]):
        with T.Kernel(1, threads=128):
            for i in T.serial(n):
                for j in T.serial(m):
                    a[i, j] = 1.0

    mod = _split_run_split_host_device_passes(main)

    device_func = _split_get_device_func(mod)
    assert device_func is not None

    # Check that assumes exist
    device_str = str(device_func)
    assert "tl.assume" in device_str, "Device function should have assume statements"

    # Check that assume variables match parameters
    assume_vars = _split_collect_assume_vars(device_func)
    param_n = _split_get_param_by_name(device_func, "n")
    param_m = _split_get_param_by_name(device_func, "m")

    for var in assume_vars:
        if _split_get_var_name(var) == "n" and param_n is not None:
            assert var.same_as(param_n), "Assume 'n' should match parameter 'n'"
        elif _split_get_var_name(var) == "m" and param_m is not None:
            assert var.same_as(param_m), "Assume 'm' should match parameter 'm'"


@tilelang.testing.requires_musa
def test_split_host_device_multiple_assumes():
    """Test with multiple user assumes on the same variable."""
    n = T.dynamic("n")

    @T.prim_func
    def main(a: T.Tensor[(n,), T.int32]):
        T.assume(n > 0)
        T.assume(n < 10000)
        T.assume(n % 128 == 0)
        with T.Kernel(1, threads=128):
            for i in T.serial(n):
                a[i] = i

    mod = _split_run_split_host_device_passes(main)

    device_func = _split_get_device_func(mod)
    assert device_func is not None

    device_str = str(device_func)
    # Should have multiple assume statements
    assert device_str.count("tl.assume") >= 3, "Should have at least 3 assume statements"

    # All assumes should use the parameter, not dangling variables
    assume_vars = _split_collect_assume_vars(device_func)
    param_n = _split_get_param_by_name(device_func, "n")

    assert param_n is not None
    for var in assume_vars:
        if _split_get_var_name(var) == "n":
            assert var.same_as(param_n), "All assume variables should match parameter"


@tilelang.testing.requires_musa
def test_split_host_device_no_dangling_vars():
    """Verify that no dangling variable declarations (like n_1 = T.int32())
    appear in the device function due to incorrect variable handling.
    """
    n = T.dynamic("n")

    @T.prim_func
    def main(a: T.Tensor[(n,), T.int32]):
        T.assume(n >= 100)
        with T.Kernel(1, threads=128):
            for i in T.serial(n):
                a[i] = 1

    mod = _split_run_split_host_device_passes(main)

    device_func = _split_get_device_func(mod)
    assert device_func is not None

    device_str = str(device_func)

    # Check for common patterns of dangling variables
    # These patterns indicate that ConvertSSA created separate variables
    # for assumes that should have used the function parameters
    import re

    # Look for patterns like "n_1 = T.int32()" which indicate dangling vars
    # Filter out legitimate uses (like in blocks that might have their own scope)
    # We're specifically looking for dangling declarations at function level
    lines = device_str.split("\n")
    dangling_decls = []
    for line in lines:
        # Check if this is a top-level dangling declaration
        # (not inside a block's T.reads()/T.writes())
        stripped = line.strip()
        if re.match(r"^n_\d+\s*=\s*T\.int32\(\)$", stripped):
            dangling_decls.append(stripped)
    assert not dangling_decls

    # If assume is immediately followed by a dangling var declaration, that's the bug
    assume_indices = [i for i, line in enumerate(lines) if "tl.assume" in line]
    for idx in assume_indices:
        # Check if line before assume has dangling var
        if idx > 0:
            prev_line = lines[idx - 1].strip()
            if re.match(r"^n_\d+\s*=\s*T\.int32\(\)$", prev_line):
                raise AssertionError(
                    f"Found dangling variable declaration '{prev_line}' before assume. "
                    "This indicates SplitHostDevice did not properly substitute variables."
                )


@tilelang.testing.requires_musa
def test_c_host_call_with_wrong_argument_count():
    """Argument counts must be checked before accessing the type codes"""

    @CT.prim_func
    def func(
        A: CT.Buffer([16, 16], "int32"),
        B: CT.Buffer([16, 16], "int32"),
        C: CT.Buffer([16, 16], "int32"),
        D: CT.Buffer([16, 16], "int32"),
    ):
        pass

    built = tvm.compile(func, target="c")

    with pytest.raises(tvm.TVMError):
        built()


@tilelang.testing.requires_musa
def test_c_host_call_with_wrong_type_code():
    """Type codes must be checked before accessing the arguments"""

    @CT.prim_func
    def func(A: CT.Buffer([16, 16], "int32")):
        pass

    built = tvm.compile(func, target="c")

    with pytest.raises(tvm.TVMError):
        built(0)


@tilelang.testing.requires_musa
def test_c_host_call_with_null_data_pointer():
    """The data pointer must be checked before accessing the array"""

    @CT.prim_func
    def func(A: CT.Buffer([16, 16], "int32"), B: CT.Buffer([16, 16], "int32")):
        for i, j in CT.grid(16, 16):
            B[i, j] = A[i, j]

    built = tvm.compile(func, target="c")

    A = tvm.runtime.tensor(np.zeros([16], dtype="int32"))
    B = tvm.runtime.empty([16, 16], "int32", tvm.cpu())

    with pytest.raises(tvm.TVMError):
        built(A, B)


@tilelang.testing.requires_musa
def test_c_host_call_with_wrong_dimensionality():
    """The dimensionality must be checked before validating the shape"""

    @CT.prim_func
    def func(A: CT.Buffer([16, 16], "int32"), B: CT.Buffer([16, 16], "int32")):
        for i, j in CT.grid(16, 16):
            B[i, j] = A[i, j]

    built = tvm.compile(func, target="c")

    A = tvm.runtime.tensor(np.zeros([16], dtype="int32"))
    B = tvm.runtime.empty([16], "int32", tvm.cpu())

    with pytest.raises(tvm.TVMError):
        built(A, B)


def _check_negative_index(original, expected):
    """Helper function to verify structural equality after transformations"""
    func = original
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = tilelang.transform.LegalizeNegativeIndex()(mod)
    expected = tvm.IRModule.from_expr(expected.with_attr("global_symbol", "main"))
    tvm.ir.assert_structural_equal(mod["main"], expected["main"], True)


@tilelang.testing.requires_musa
def test_buffer_load_negative_index_legalized():
    """
    Test that negative indices are legalized by adding buffer extent.
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32)):
        value = A[-1]
        B = T.alloc_buffer((1,), T.float32)
        B[0] = value

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32)):
        value = A[1023]  # A[-1] becomes A[1023]
        B = T.alloc_buffer((1,), T.float32)
        B[0] = value

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_load_mixed_negative_positive_indices():
    """
    Test mixed negative and positive indices - only negative ones are legalized.
    """

    @T.prim_func
    def before(A: T.Tensor((1024, 512), T.float32)):
        value = A[-1, 10]
        B = T.alloc_buffer((1,), T.float32)
        B[0] = value

    @T.prim_func
    def after(A: T.Tensor((1024, 512), T.float32)):
        value = A[1023, 10]  # A[-1, 10] becomes A[1023, 10]
        B = T.alloc_buffer((1,), T.float32)
        B[0] = value

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_load_multiple_negative_indices():
    """
    Test multiple negative indices in different dimensions.
    """

    @T.prim_func
    def before(A: T.Tensor((1024, 512, 256), T.float32)):
        value = A[-1, -2, -3]
        B = T.alloc_buffer((1,), T.float32)
        B[0] = value

    @T.prim_func
    def after(A: T.Tensor((1024, 512, 256), T.float32)):
        value = A[1023, 510, 253]  # -1+1024=1023, -2+512=510, -3+256=253
        B = T.alloc_buffer((1,), T.float32)
        B[0] = value

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_load_negative_index_in_expression():
    """
    Test negative index as part of a larger expression.
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32)):
        B = T.alloc_buffer((1024,), T.float32)
        for i in T.serial(1, 1024):
            value = A[-i]
            B[-i] = value

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32)):
        B = T.alloc_buffer((1024,), T.float32)
        for i in T.serial(1, 1024):
            value = A[1024 - i]
            B[1024 - i] = value

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_load_non_negative_index_unchanged():
    """
    Test that non-negative indices remain unchanged.
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32)):
        value = A[0]
        B = T.alloc_buffer((1,), T.float32)
        B[0] = value

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32)):
        # No changes expected for non-negative indices
        value = A[0]
        B = T.alloc_buffer((1,), T.float32)
        B[0] = value

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_load_unknown_sign_index_warning():
    """
    Test that indices with unknown sign trigger warnings but are processed.
    This test mainly checks that the pass doesn't crash on unknown signs.
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32)):
        i = T.Var("i", T.int32)
        value = A[i]
        B = T.alloc_buffer((1,), T.float32)
        B[0] = value

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32)):
        i = T.Var("i", T.int32)
        # Unknown sign indices should remain unchanged
        value = A[i]
        B = T.alloc_buffer((1,), T.float32)
        B[0] = value

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_load_vector_index_negative_broadcast():
    """
    Test negative indices in vectorized operations (broadcast case).
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32)):
        vec = T.Broadcast(-1, 4)
        value = A[vec]
        B = T.alloc_buffer((4,), T.float32)
        B[T.Ramp(0, 1, 4)] = value

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32)):
        # vec is unused and can be delimed by Simplify.
        vec = T.Broadcast(-1, 4)  # noqa: F841
        value = A[T.Broadcast(1023, 4)]
        B = T.alloc_buffer((4,), T.float32)
        B[T.Ramp(0, 1, 4)] = value

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_load_vector_index_negative_ramp():
    """
    Test negative indices in vectorized operations (ramp case).
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32)):
        vec = T.Ramp(-4, 1, 4)  # indices: [-4, -3, -2, -1]
        value = A[vec]
        B = T.alloc_buffer((4,), T.float32)
        B[T.Ramp(0, 1, 4)] = value

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32)):
        # vec is unused and can be delimed by Simplify.
        vec = T.Ramp(-4, 1, 4)  # noqa: F841
        value = A[T.Ramp(1020, 1, 4)]
        B = T.alloc_buffer((4,), T.float32)
        B[T.Ramp(0, 1, 4)] = value

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_load_vector_index_mixed_sign_ramp():
    """
    Test vectorized ramp indices that mix Python-negative and non-negative
    lanes.
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32)):
        vec = T.Ramp(-2, 1, 4)  # indices: [-2, -1, 0, 1]
        value = A[vec]
        B = T.alloc_buffer((4,), T.float32)
        B[T.Ramp(0, 1, 4)] = value

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32)):
        vec = T.Ramp(-2, 1, 4)  # noqa: F841
        value = A[T.Shuffle([1022, 1023, 0, 1], [0, 1, 2, 3])]
        B = T.alloc_buffer((4,), T.float32)
        B[T.Ramp(0, 1, 4)] = value

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_load_vector_index_mixed_sign_ramp_preserves_int64_extent():
    """
    Test mixed-sign ramp legalization preserves the buffer extent dtype.
    """

    @T.prim_func
    def before(A: T.Tensor((T.int64(3000000000),), T.float32)):
        vec = T.Ramp(T.int32(-2), T.int32(1), 4)
        value = A[vec]
        B = T.alloc_buffer((4,), T.float32)
        B[T.Ramp(0, 1, 4)] = value

    @T.prim_func
    def after(A: T.Tensor((T.int64(3000000000),), T.float32)):
        vec = T.Ramp(T.int32(-2), T.int32(1), 4)  # noqa: F841
        value = A[
            T.Shuffle(
                [
                    T.int64(2999999998),
                    T.int64(2999999999),
                    T.int64(0),
                    T.int64(1),
                ],
                [0, 1, 2, 3],
            )
        ]
        B = T.alloc_buffer((4,), T.float32)
        B[T.Ramp(0, 1, 4)] = value

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_load_vector_index_mixed_sign_ramp_in_kernel():
    """
    Test a sliding-window KV-cache style vector load that crosses a ring-buffer
    boundary inside a kernel body.
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32), B: T.Tensor((4,), T.float32)):
        with T.Kernel(1, threads=1) as _:
            vec = T.Ramp(-2, 1, 4)  # indices: [-2, -1, 0, 1]
            B[T.Ramp(0, 1, 4)] = A[vec]

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32), B: T.Tensor((4,), T.float32)):
        with T.Kernel(1, threads=1) as _:
            vec = T.Ramp(-2, 1, 4)  # noqa: F841
            B[T.Ramp(0, 1, 4)] = A[T.Shuffle([1022, 1023, 0, 1], [0, 1, 2, 3])]

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_load_nested_buffer_loads():
    """
    Test legalization with nested buffer load expressions.
    """

    @T.prim_func
    def before(A: T.Tensor((1024, 512), T.float32)):
        inner_val = A[-1, 10]
        outer_val = A[inner_val.astype(T.int32), -2]
        B = T.alloc_buffer((1,), T.float32)
        B[0] = outer_val

    @T.prim_func
    def after(A: T.Tensor((1024, 512), T.float32)):
        inner_val = A[1023, 10]
        outer_val = A[inner_val.astype(T.int32), 510]
        B = T.alloc_buffer((1,), T.float32)
        B[0] = outer_val

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_store_negative_index():
    """
    Test negative indices in buffer store operations are legalized.
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32)):
        A[-1] = 42.0

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32)):
        A[1023] = 42.0

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_store_mixed_negative_positive_indices():
    """
    Test mixed negative and positive indices in buffer store.
    """

    @T.prim_func
    def before(A: T.Tensor((1024, 512), T.float32)):
        A[-1, 10] = 42.0

    @T.prim_func
    def after(A: T.Tensor((1024, 512), T.float32)):
        A[1023, 10] = 42.0

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_store_multiple_negative_indices():
    """
    Test multiple negative indices in different dimensions for buffer store.
    """

    @T.prim_func
    def before(A: T.Tensor((1024, 512, 256), T.float32)):
        A[-1, -2, -3] = 42.0

    @T.prim_func
    def after(A: T.Tensor((1024, 512, 256), T.float32)):
        A[1023, 510, 253] = 42.0  # -1+1024=1023, -2+512=510, -3+256=253

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_store_negative_index_in_expression():
    """
    Test negative index as part of a larger expression in buffer store.
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32)):
        for i in T.serial(1, 1024):
            A[-i] = i * 2.0

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32)):
        for i in T.serial(1, 1024):
            A[1024 - i] = i * 2.0

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_store_vector_index_negative_broadcast():
    """
    Test negative indices in vectorized store operations (broadcast case).
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32)):
        vec = T.Broadcast(-1, 4)
        values = T.Broadcast(42.0, 4)
        A[vec] = values

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32)):
        # vec is unused and can be delimed by Simplify.
        vec = T.Broadcast(-1, 4)  # noqa: F841
        values = T.Broadcast(42.0, 4)
        A[T.Broadcast(1023, 4)] = values

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_store_vector_index_negative_ramp():
    """
    Test negative indices in vectorized store operations (ramp case).
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32)):
        vec = T.Ramp(-4, 1, 4)  # indices: [-4, -3, -2, -1]
        values = T.Ramp(0.0, 1.0, 4)  # values: [0.0, 1.0, 2.0, 3.0]
        A[vec] = values

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32)):
        # vec is unused and can be delimed by Simplify.
        vec = T.Ramp(-4, 1, 4)  # noqa: F841
        values = T.Ramp(0.0, 1.0, 4)
        A[T.Ramp(1020, 1, 4)] = values

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_store_vector_index_mixed_sign_ramp():
    """
    Test vectorized store ramp indices that mix Python-negative and
    non-negative lanes.
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32)):
        vec = T.Ramp(-2, 1, 4)  # indices: [-2, -1, 0, 1]
        values = T.Ramp(0.0, 1.0, 4)
        A[vec] = values

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32)):
        vec = T.Ramp(-2, 1, 4)  # noqa: F841
        values = T.Ramp(0.0, 1.0, 4)
        A[T.Shuffle([1022, 1023, 0, 1], [0, 1, 2, 3])] = values

    _check_negative_index(before, after)


@tilelang.testing.requires_musa
def test_buffer_store_nested_in_condition():
    """
    Test negative index buffer store within conditional statements.
    """

    @T.prim_func
    def before(A: T.Tensor((1024,), T.float32), flag: T.int32):
        if flag > 0:
            if flag <= 0:
                A[-1025] = 0.0
            else:
                A[-1] = 42.0
        else:
            A[-2] = 24.0

    @T.prim_func
    def after(A: T.Tensor((1024,), T.float32), flag: T.int32):
        if flag > 0:
            A[1023] = 42.0
        else:
            A[1022] = 24.0

    _check_negative_index(before, after)


def _safe_strip_block_reads_writes(stmt, strip_annotations: bool = False):
    """Strip non-behavioral block metadata before structural comparison."""

    def _postorder(op):
        if isinstance(op, tvm.tirx.SBlock):
            annotations = {} if strip_annotations else op.annotations
            return tvm.tirx.SBlock(
                op.iter_vars,
                [],
                [],
                op.name_hint,
                op.body,
                op.init,
                op.alloc_buffers,
                op.match_buffers,
                annotations,
            )

    return ir_transform(stmt, None, _postorder)


def _safe_materialize_launch(func):
    """Run the launch materialization the pipeline performs before
    LegalizeSafeMemoryAccess, so thread indices carry their extents."""
    mod = tvm.IRModule({func.attrs["global_symbol"]: func})
    mod = tvm.tirx.transform.BindTarget(tvm.target.Target("musa"))(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    return mod[func.attrs["global_symbol"]]


def _safe_is_call_to(expr, op_name):
    return isinstance(expr, tvm.tirx.Call) and isinstance(expr.op, tvm.ir.Op) and str(expr.op.name) == op_name


def _safe_is_int_zero(expr):
    return isinstance(expr, tvm.tirx.IntImm) and int(expr.value) == 0


def _safe_assert_tl_access_ptr_bases_are_buffer_loads(stmt):
    for call in collect_calls(stmt, op="tl.access_ptr"):
        assert isinstance(call.args[0], tvm.tirx.BufferLoad)


def _safe_assert_legalize_matches_expected(before, expected, strip_annotations: bool = False):
    mod = tvm.IRModule({before.attrs["global_symbol"]: before})
    transformed = tilelang.transform.LegalizeSafeMemoryAccess()(mod)

    _safe_assert_tl_access_ptr_bases_are_buffer_loads(before.body)
    _safe_assert_tl_access_ptr_bases_are_buffer_loads(transformed["main"].body)
    tvm.ir.assert_structural_equal(
        _safe_strip_block_reads_writes(transformed["main"].body, strip_annotations),
        _safe_strip_block_reads_writes(expected.body, strip_annotations),
    )


def _safe_vectorize_access_legalize(M: int = 64, N: int = 64, M_offset: int = 2, N_offset: int = 2):
    dtype = T.float32

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype=dtype),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            A_shared = T.alloc_shared((M, N), dtype=dtype)
            tid = T.get_thread_binding()
            for j in T.serial(N):
                A_shared[tid, j] = A[tid + M_offset, j + N_offset]

    @T.prim_func
    def expected(
        A: T.Tensor((M, N), dtype=dtype),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            A_shared = T.alloc_shared((M, N), dtype=dtype)
            tid = T.get_thread_binding()

            for j in T.serial(N):
                A_shared[tid, j] = T.if_then_else(tid < M - M_offset and j < N - N_offset, A[tid + M_offset, j + N_offset], T.float32(0))

    return main, expected


def _safe_assert_vectorize_access(M: int = 64, N: int = 64):
    func, expected = _safe_vectorize_access_legalize(M, N)
    func, expected = _safe_materialize_launch(func), _safe_materialize_launch(expected)
    mod = tvm.IRModule({func.attrs["global_symbol"]: func})
    transformed = tilelang.transform.LegalizeSafeMemoryAccess()(mod)

    tvm.ir.assert_structural_equal(
        _safe_strip_block_reads_writes(transformed["main"].body),
        _safe_strip_block_reads_writes(expected.body),
    )


def _safe_vectorize_access_with_atmoic_add_legalize(M: int = 64, N: int = 64, M_offset: int = 2, N_offset: int = 2):
    dtype = T.float32

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype=dtype),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            A_shared = T.alloc_shared((M, N), dtype=dtype)
            tid = T.get_thread_binding()
            for j in T.serial(N):
                A_shared[tid, j] = A[tid + M_offset, j + N_offset]
                T.atomic_add(A[tid + M_offset, j + N_offset], 1)

    @T.prim_func
    def expected(
        A: T.Tensor((M, N), dtype=dtype),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            A_shared = T.alloc_shared((M, N), dtype=dtype)
            tid = T.get_thread_binding()

            for j in T.serial(N):
                A_shared[tid, j] = T.if_then_else(tid < M - M_offset and j < N - N_offset, A[tid + M_offset, j + N_offset], T.float32(0))
                # Nest if-then-else is expected, do not flatten it to pass structural equal check
                if j + N_offset < N:  # noqa: SIM102
                    if tid + M_offset < M:
                        T.atomic_add(A[tid + M_offset, j + N_offset], 1)

    return main, expected


def _safe_assert_vectorize_access_with_atmoic_add(M: int = 64, N: int = 64):
    func, expected = _safe_vectorize_access_with_atmoic_add_legalize(M, N)
    func, expected = _safe_materialize_launch(func), _safe_materialize_launch(expected)
    mod = tvm.IRModule({func.attrs["global_symbol"]: func})
    transformed = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    print(transformed)
    print(expected)
    tvm.ir.assert_structural_equal(
        _safe_strip_block_reads_writes(transformed["main"].body),
        _safe_strip_block_reads_writes(expected.body),
    )


def _safe_oob_store_legalize(M: int = 64, N: int = 64, M_offset: int = 2, N_offset: int = 2):
    dtype = T.float32

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype=dtype),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            tid = T.get_thread_binding()
            for j in T.serial(N):
                A[tid + M_offset, j + N_offset] = 1

    @T.prim_func
    def expected(
        A: T.Tensor((M, N), dtype=dtype),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            tid = T.get_thread_binding()
            for j in T.serial(N):
                if tid < M - M_offset and j < N - N_offset:
                    A[tid + M_offset, j + N_offset] = T.float32(1.0)

    return main, expected


def _safe_assert_oob_store_legalize(M: int = 64, N: int = 64):
    func, expected = _safe_oob_store_legalize(M, N)
    func, expected = _safe_materialize_launch(func), _safe_materialize_launch(expected)
    mod = tvm.IRModule({func.attrs["global_symbol"]: func})
    transformed = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    tvm.ir.assert_structural_equal(
        _safe_strip_block_reads_writes(transformed["main"].body),
        _safe_strip_block_reads_writes(expected.body),
    )


def _safe_cp_async_access_ptr_legalize():
    dtype = T.float16

    @T.prim_func
    def main(
        A: T.Tensor((16,), dtype=dtype),
    ):
        A_shared = T.alloc_buffer((16,), dtype=dtype, scope="shared")
        for i in T.serial(4):
            T.ptx_cp_async(
                T.access_ptr(A_shared[i * 4], "w", 4),
                T.access_ptr(A[i * 4 + 8], "r", 4),
                4,
            )
        T.ptx_commit_group()
        T.ptx_wait_group(0)

    @T.prim_func
    def expected(
        A: T.Tensor((16,), dtype=dtype),
    ):
        A_shared = T.alloc_buffer((16,), dtype=dtype, scope="shared")
        for i in T.serial(4):
            T.ptx_cp_async(
                T.access_ptr(A_shared[i * 4], "w", 4),
                T.access_ptr(A[i * 4 + 8], "r", 4),
                4,
                i < 2,
            )
        T.ptx_commit_group()
        T.ptx_wait_group(0)

    return main, expected


def _safe_assert_cp_async_access_ptr_legalize():
    func, expected = _safe_cp_async_access_ptr_legalize()
    mod = tvm.IRModule({func.attrs["global_symbol"]: func})
    transformed = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    body = transformed["main"].body
    cp_async_calls = collect_calls(body, op="tirx.ptx_cp_async") + collect_calls(body, op="tl.ptx_cp_async")
    assert len(cp_async_calls) > 0
    assert all(len(call.args) == 4 for call in cp_async_calls)
    _safe_assert_legalize_matches_expected(func, expected)


def _safe_cp_async_access_ptr_nonzero_safe_value_legalize():
    dtype = T.float16

    @T.prim_func
    def main(
        A: T.Tensor((16,), dtype=dtype),
    ):
        with T.sblock("root"):
            T.reads()
            T.writes()
            T.sblock_attr({"safe_value_map": {A.data: T.float16(3)}})
            A_shared = T.sblock_alloc_buffer((16,), dtype=dtype, scope="shared")
            for i in T.serial(4):
                T.ptx_cp_async(
                    T.access_ptr(A_shared[i * 4], "w", 4),
                    T.access_ptr(A[i * 4 + 8], "r", 4),
                    4,
                )
            T.ptx_commit_group()
            T.ptx_wait_group(0)

    @T.prim_func
    def expected(
        A: T.Tensor((16,), dtype=dtype),
    ):
        with T.sblock("root"):
            T.reads()
            T.writes()
            T.sblock_attr({"safe_value_map": {A.data: T.float16(3)}})
            A_shared = T.sblock_alloc_buffer((16,), dtype=dtype, scope="shared")
            for i in T.serial(4):
                if i < 2:
                    T.ptx_cp_async(
                        T.access_ptr(A_shared[i * 4], "w", 4),
                        T.access_ptr(A[i * 4 + 8], "r", 4),
                        4,
                    )
                else:
                    A_shared[i * 4] = T.float16(3)
            T.ptx_commit_group()
            T.ptx_wait_group(0)

    return main, expected


def _safe_atomic_load_access_ptr_legalize():
    dtype = T.int32

    @T.prim_func
    def main(
        A: T.Tensor((16,), dtype=dtype),
        out: T.Tensor((4,), dtype=dtype),
    ):
        for i in T.serial(4):
            out[i] = T.atomic_load(A[i * 4 + 10], memory_order="acquire")

    @T.prim_func
    def expected(
        A: T.Tensor((16,), dtype=dtype),
        out: T.Tensor((4,), dtype=dtype),
    ):
        for i in T.serial(4):
            out[i] = T.if_then_else(
                i < 2,
                T.atomic_load(A[i * 4 + 10], memory_order="acquire"),
                T.int32(0),
            )

    return main, expected


def _safe_atomic_add_return_access_ptr_legalize():
    dtype = T.int32

    @T.prim_func
    def main(
        A: T.Tensor((16,), dtype=dtype),
        out: T.Tensor((4,), dtype=dtype),
    ):
        for i in T.serial(4):
            out[i] = T.atomic_add(A[i * 4 + 10], T.int32(1), return_prev=True)

    @T.prim_func
    def expected(
        A: T.Tensor((16,), dtype=dtype),
        out: T.Tensor((4,), dtype=dtype),
    ):
        for i in T.serial(4):
            out[i] = T.if_then_else(
                i < 2,
                T.atomic_add(A[i * 4 + 10], T.int32(1), return_prev=True),
                T.int32(0),
            )

    return main, expected


def _safe_atomic_store_access_ptr_legalize():
    dtype = T.int32

    @T.prim_func
    def main(
        A: T.Tensor((16,), dtype=dtype),
    ):
        for i in T.serial(4):
            T.atomic_store(A[i * 4 + 10], T.int32(1), memory_order="release")

    @T.prim_func
    def expected(
        A: T.Tensor((16,), dtype=dtype),
    ):
        for i in T.serial(4):
            if i * 4 + 10 < 16:
                T.atomic_store(A[i * 4 + 10], T.int32(1), memory_order="release")

    return main, expected


def _safe_call_extern_access_ptr_mask_legalize(access_type: str):
    dtype = T.int32

    @T.prim_func
    def main(
        A: T.Tensor((16,), dtype=dtype),
    ):
        for i in T.serial(4):
            T.call_extern(
                "handle",
                "use_ptr",
                T.access_ptr(A[i * 4 + 10], access_type, 1),
            )

    @T.prim_func
    def expected(
        A: T.Tensor((16,), dtype=dtype),
    ):
        for i in T.serial(4):
            if i * 4 + 10 < 16:
                T.call_extern(
                    "handle",
                    "use_ptr",
                    T.access_ptr(A[i * 4 + 10], access_type, 1),
                )

    return main, expected


def _safe_call_extern_multiple_access_ptrs_legalize():
    dtype = T.int32

    @T.prim_func
    def main(
        A: T.Tensor((16,), dtype=dtype),
        B: T.Tensor((12,), dtype=dtype),
    ):
        for i in T.serial(4):
            T.call_extern(
                "handle",
                "use_two_ptrs",
                T.access_ptr(A[i * 4 + 10], "r", 1),
                T.access_ptr(B[i * 4 + 6], "w", 1),
            )

    @T.prim_func
    def expected(
        A: T.Tensor((16,), dtype=dtype),
        B: T.Tensor((12,), dtype=dtype),
    ):
        for i in T.serial(4):
            if i * 4 + 6 < 12:  # noqa: SIM102
                if i * 4 + 10 < 16:
                    T.call_extern(
                        "handle",
                        "use_two_ptrs",
                        T.access_ptr(A[i * 4 + 10], "r", 1),
                        T.access_ptr(B[i * 4 + 6], "w", 1),
                    )

    return main, expected


def _safe_assert_cp_async_access_ptr_nonzero_safe_value_legalize():
    func, expected = _safe_cp_async_access_ptr_nonzero_safe_value_legalize()
    mod = tvm.IRModule({func.attrs["global_symbol"]: func})
    transformed = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    body = transformed["main"].body
    cp_async_calls = collect_calls(body, op="tirx.ptx_cp_async") + collect_calls(body, op="tl.ptx_cp_async")
    assert len(cp_async_calls) > 0
    assert all(len(call.args) == 3 for call in cp_async_calls)
    assert collect_nodes(body, tvm.tirx.IfThenElse)
    _safe_assert_legalize_matches_expected(func, expected, strip_annotations=True)


def _safe_assert_atomic_load_access_ptr_legalize():
    func, expected = _safe_atomic_load_access_ptr_legalize()
    mod = tvm.IRModule({func.attrs["global_symbol"]: func})
    transformed = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    body = transformed["main"].body

    _safe_assert_tl_access_ptr_bases_are_buffer_loads(body)
    if_then_else_calls = collect_calls(body, op="tirx.if_then_else")
    assert any(
        len(call.args) == 3 and _safe_is_call_to(call.args[1], "tl.atomic_load_elem_op") and _safe_is_int_zero(call.args[2])
        for call in if_then_else_calls
    )
    _safe_assert_legalize_matches_expected(func, expected)


def _safe_assert_atomic_add_return_access_ptr_legalize():
    func, expected = _safe_atomic_add_return_access_ptr_legalize()
    _safe_assert_legalize_matches_expected(func, expected)


def _safe_assert_atomic_store_access_ptr_legalize():
    func, expected = _safe_atomic_store_access_ptr_legalize()
    _safe_assert_legalize_matches_expected(func, expected)


def _safe_assert_call_extern_access_ptr_mask_legalize(access_type: str):
    func, expected = _safe_call_extern_access_ptr_mask_legalize(access_type)
    mod = tvm.IRModule({func.attrs["global_symbol"]: func})
    transformed = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    body = transformed["main"].body

    _safe_assert_tl_access_ptr_bases_are_buffer_loads(body)
    assert collect_nodes(body, tvm.tirx.IfThenElse)
    _safe_assert_legalize_matches_expected(func, expected)


def _safe_assert_call_extern_multiple_access_ptrs_legalize():
    func, expected = _safe_call_extern_multiple_access_ptrs_legalize()
    _safe_assert_legalize_matches_expected(func, expected)


@tilelang.testing.requires_musa
def test_vectorize_access():
    _safe_assert_vectorize_access(64, 64)


@tilelang.testing.requires_musa
def test_vectorize_access_with_atmoic_add():
    _safe_assert_vectorize_access_with_atmoic_add(64, 64)


@tilelang.testing.requires_musa
def test_oob_store():
    _safe_assert_oob_store_legalize(64, 64)


@tilelang.testing.requires_musa
def test_cp_async_access_ptr_oob():
    _safe_assert_cp_async_access_ptr_legalize()


@tilelang.testing.requires_musa
def test_cp_async_access_ptr_nonzero_safe_value_oob():
    _safe_assert_cp_async_access_ptr_nonzero_safe_value_legalize()


@tilelang.testing.requires_musa
def test_atomic_load_access_ptr_oob():
    _safe_assert_atomic_load_access_ptr_legalize()


@tilelang.testing.requires_musa
def test_atomic_add_return_access_ptr_oob():
    _safe_assert_atomic_add_return_access_ptr_legalize()


@tilelang.testing.requires_musa
def test_atomic_store_access_ptr_oob():
    _safe_assert_atomic_store_access_ptr_legalize()


@tilelang.testing.requires_musa
def test_call_extern_access_ptr_read_mask_oob():
    _safe_assert_call_extern_access_ptr_mask_legalize("r")


@tilelang.testing.requires_musa
def test_call_extern_access_ptr_write_mask_oob():
    _safe_assert_call_extern_access_ptr_mask_legalize("w")


@tilelang.testing.requires_musa
def test_call_extern_access_ptr_readwrite_mask_oob():
    _safe_assert_call_extern_access_ptr_mask_legalize("rw")


@tilelang.testing.requires_musa
def test_call_extern_multiple_access_ptrs_oob():
    _safe_assert_call_extern_multiple_access_ptrs_legalize()


def _find_compute_scope(func):
    result = None

    def _visitor(stmt):
        if isinstance(stmt, tirx.AttrStmt) and stmt.attr_key == "compute_scope":
            nonlocal result
            result = stmt

    tirx.stmt_functor.post_order_visit(func.body, _visitor)

    return result


@tilelang.testing.requires_musa
@pytest.mark.parametrize("use_global_symbol", [False])
def test_no_op_when_global_symbol_is_absent(use_global_symbol):
    func_attr = {"target": tvm.target.Target("llvm", host="llvm")}

    @HostT.prim_func(private=True)
    def before():
        HostT.func_attr(func_attr)
        HostT.evaluate(0)

    if use_global_symbol:
        before = before.with_attr("global_symbol", "main")

    after = tilelang.transform.MakePackedAPI()(tvm.IRModule.from_expr(before))["main"]
    if use_global_symbol:
        assert len(after.params) == 4
    else:
        tvm.ir.assert_structural_equal(before, after)


@tilelang.testing.requires_musa
def test_target_host_removed():
    """After MakePackedAPI, host-side target should be the host

    MakePackedAPI is the last transform that requires both the device
    and the host.  After MakePackedAPI, the target attribute should
    only contain the host-side target.
    """

    host = tvm.target.Target("llvm")

    @HostI.ir_module
    class before:
        @HostT.prim_func
        def main(A: HostT.Buffer(1, "float32")):
            HostT.func_attr({"global_symbol": "main", "target": HostT.target("musa", host=host)})
            HostT.evaluate(0)

    after = tilelang.transform.MakePackedAPI()(before)
    target_attr = after["main"].attrs["target"]
    assert str(host) == str(target_attr)


@tilelang.testing.requires_musa
def test_internal_subroutine_call():
    """Internal subroutines should not use the PackedFunc API

    A subroutine without the "global_symbol" attribute is an internal
    subroutine, and is not directly exposed to a user of the generated
    `runtime.Module`.  Therefore, it doesn't need to follow the
    PackedFunc API.
    """

    @HostI.ir_module
    class before:
        @HostT.prim_func
        def main(A: HostT.Buffer(1, "float32")):
            HostT.func_attr({"target": HostT.target("llvm", host="llvm")})
            before.subroutine(A.data)

        # this test fails if it's made public
        @HostT.prim_func(private=True)
        def subroutine(A_data: HostT.handle("float32")):
            HostT.func_attr({"target": HostT.target("llvm")})
            HostT.evaluate(A_data)

    after = tilelang.transform.MakePackedAPI()(before)
    tvm.ir.assert_structural_equal(before["subroutine"], after["subroutine"])

    compute_scope = _find_compute_scope(after["main"])
    subroutine_call_op = compute_scope.body.value.op
    assert isinstance(subroutine_call_op, tvm.ir.GlobalVar), (
        f"The main function's CallNode should use the subroutine's GLobalVar as the operation, "
        f"but instead has an operation of type {subroutine_call_op}"
    )


@tilelang.testing.requires_musa
def test_subroutine_call_to_externally_visible_subroutine():
    """Externally-visible subroutines should use the PackedFunc API

    Because the subroutine may be called directly by a user, it must
    use the PackedFunc API.  Its signature should be updated to the
    PackedFunc signature, and call sites should be updated to use
    `T.tvm_call_cpacked`.
    """

    @HostI.ir_module
    class before:
        @HostT.prim_func
        def main(A: HostT.Buffer(1, "float32")):
            HostT.func_attr({"global_symbol": "main", "target": HostT.target("llvm", host="llvm")})
            before.subroutine(A.data)

        @HostT.prim_func
        def subroutine(A_data: HostT.handle("float32")):
            HostT.func_attr({"global_symbol": "subroutine", "target": HostT.target("llvm", host="llvm")})
            HostT.evaluate(A_data)

    after = tilelang.transform.MakePackedAPI()(before)

    main_compute_scope = _find_compute_scope(after["main"])
    assert main_compute_scope is not None
    subroutine_compute_scope = _find_compute_scope(after["subroutine"])
    assert subroutine_compute_scope is not None

    subroutine_call_op = main_compute_scope.body.value.op
    assert isinstance(subroutine_call_op, tvm.ir.Op) and subroutine_call_op.name == "tirx.tvm_call_cpacked", (
        f"The main function's CallNode should be lowered to the builtin 'tirx.tvm_call_cpacked', "
        f"but instead has an operation of type {subroutine_call_op}"
    )
