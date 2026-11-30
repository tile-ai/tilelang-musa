import inspect
import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.language.loop as common_loop
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tvm import tirx


def _lower(func):
    target = tvm.target.Target({"kind": "musa", "arch": "mp_31"})
    with target:
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _pragmas(source):
    return re.findall(r"^\s*#pragma unroll(?: (\d+))?\s*$", source, re.MULTILINE)


@tilelang.testing.requires_musa
def test_musa_nonzero_local_loop_bounds_codegen_and_values():
    @T.prim_func
    def program(starts: T.Tensor((32,), T.int32), stops: T.Tensor((32,), T.int32), output: T.Tensor((32, 24), T.int32)):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            bounds = T.alloc_local((2,), T.int32)
            bounds[0] = starts[tx]
            bounds[1] = stops[tx]
            for j in range(bounds[0], bounds[1]):
                output[tx, j + 8] = tx * 100 + j

    kernel = tilelang.compile(program, target="musa", execution_backend="tvm_ffi")
    starts = torch.arange(32, dtype=torch.int32) % 5 - 2
    stops = starts + torch.arange(32, dtype=torch.int32) % 6
    result = torch.full((32, 24), -117, dtype=torch.int32, device="musa")
    kernel(starts.to("musa"), stops.to("musa"), result)
    expected = torch.full((32, 24), -117, dtype=torch.int32)
    for tx in range(32):
        for j in range(int(starts[tx]), int(stops[tx])):
            expected[tx, j + 8] = tx * 100 + j
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def _kernel(factor=None, *, alias=False, start=0, stop=10, step=None, dynamic=False, annotations=None, explicit=False):
    loop = T.Unroll if alias else T.unroll

    @T.prim_func
    def kernel(a: T.Tensor((128, 32), T.float32), out: T.Tensor((128, 32), T.float32), n: T.int32):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            for j in loop(start, n if dynamic else stop, step, unroll_factor=factor, explicit=explicit, annotations=annotations):
                out[tx, j] = a[tx, j] + 1.0

    return kernel


@tilelang.testing.requires_musa
def test_musa_unroll_exports():
    assert T.unroll is M.unroll
    assert T.Unroll is M.Unroll
    assert M.unroll is not common_loop.unroll
    assert {"unroll", "Unroll"}.issubset(M.__all__)
    assert "unroll_factor" not in inspect.signature(common_loop.unroll).parameters


@pytest.mark.parametrize("factor", [None, 1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize("alias", [False, True])
@tilelang.testing.requires_musa
def test_musa_unroll_factor_codegen_and_values(factor, alias):
    func = _kernel(factor, alias=alias)
    assert _pragmas(_lower(func)) == ["" if factor is None else str(factor)]
    compiled = tilelang.compile(func, target="musa", execution_backend="tvm_ffi")
    a = torch.arange(128 * 32, dtype=torch.float32).reshape(128, 32)
    out = torch.full_like(a, -17.0, device="musa")
    compiled(a.to("musa"), out, 10)
    expected = torch.full_like(a, -17.0)
    expected[:, :10] = a[:, :10] + 1
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dynamic,start,stop,step", [(True, 0, 10, None), (True, 2, 17, 3), (False, 2, 17, 3), (False, 5, 14, 1)])
@tilelang.testing.requires_musa
def test_musa_unroll_dynamic_and_nonzero_range(dynamic, start, stop, step):
    func = _kernel(4, dynamic=dynamic, start=start, stop=stop, step=step)
    assert _pragmas(_lower(func)) == ["4"]
    compiled = tilelang.compile(func, target="musa", execution_backend="tvm_ffi")
    a = torch.arange(128 * 32, dtype=torch.float32).reshape(128, 32)
    out = torch.full_like(a, -17.0, device="musa")
    compiled(a.to("musa"), out, stop)
    expected = torch.full_like(a, -17.0)
    expected[:, start : stop : step or 1] = a[:, start : stop : step or 1] + 1
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("alias", [False, True])
@tilelang.testing.requires_musa
def test_musa_unroll_annotation_precedence_and_no_mutation(alias):
    annotations = {"pragma_unroll_factor": 3}
    func = _kernel(4, alias=alias, annotations=annotations)
    assert annotations == {"pragma_unroll_factor": 3}
    assert _pragmas(_lower(func)) == ["3"]


@tilelang.testing.requires_musa
def test_musa_unroll_common_annotation_path():
    @T.prim_func
    def kernel(a: T.Tensor((128, 16), T.float32)):
        with T.Kernel(1, threads=128):
            for j in common_loop.unroll(16, annotations={"pragma_unroll_factor": 4}):
                a[T.get_thread_binding(), j] = 1

    assert _pragmas(_lower(kernel)) == ["4"]


@tilelang.testing.requires_musa
def test_unroll_factor_coalesced_tiles():
    @T.prim_func
    def kernel(A: T.Tensor((4096,), T.float32), B: T.Tensor((4096,), T.float32)):
        with T.Kernel(2, threads=256) as bx:
            for i in T.Parallel(256):
                base = (bx * 256 + i) * 8
                for j in T.unroll(0, 8, unroll_factor=4):
                    B[base + j] = A[base + j] + 1.0

    compiled = tilelang.compile(kernel, out_idx=[1], target="musa")
    assert "4" in _pragmas(compiled.get_kernel_source())
    a = torch.linspace(-2, 2, 4096)
    torch.testing.assert_close(compiled(a.to("musa")).cpu(), a + 1, atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("form", ["step", "factor", "extent"])
def test_unroll_syntax_codegen(form):
    if form == "extent":

        @T.prim_func
        def kernel(A: T.Tensor((512,), T.float32)):
            with T.Kernel(1, threads=512):
                tid = T.get_thread_binding()
                for i in T.unroll(tid % 32):
                    A[i] = i
    else:

        @T.prim_func
        def kernel(A: T.Tensor((16, 16), T.float32)):
            with T.Kernel(1, threads=128):
                if form == "step":
                    for i in T.unroll(0, 16, step=4):
                        A[0, i] = 1.0
                else:
                    for i in T.unroll(0, 16, unroll_factor=4):
                        A[0, i] = 1.0

    # Preserve the original compile-only, overlapping-thread store graphs.
    # They check syntax/pragma lowering, not a race-free numerical kernel.
    source = tilelang.compile(kernel, target="musa").get_kernel_source()
    assert _pragmas(source) == (["4"] if form == "factor" else [""])


@pytest.mark.parametrize("factor", [tirx.IntImm("int32", 4), tirx.IntImm("int64", 3)])
@tilelang.testing.requires_musa
def test_musa_unroll_integer_immediate(factor):
    assert _pragmas(_lower(_kernel(factor))) == [str(int(factor))]


@pytest.mark.parametrize("via_annotation", [False, True])
@pytest.mark.parametrize("value", [0, -1, -4, 1.5, "4", True, tirx.IntImm("bool", 1), tirx.Var("factor", "int32")])
@tilelang.testing.requires_musa
def test_musa_unroll_rejects_invalid_factor(via_annotation, value):
    args = {"annotations": {"pragma_unroll_factor": value}} if via_annotation else {"unroll_factor": value}
    error = ValueError if isinstance(value, int) and not isinstance(value, bool) and value <= 0 else TypeError
    with pytest.raises(error, match="unroll_factor must be"):
        T.unroll(16, **args)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"unroll_factor": 4, "explicit": True},
        {"unroll_factor": 1, "explicit": True},
        {"annotations": {"pragma_unroll_factor": 4}, "explicit": True},
        {"unroll_factor": 4, "annotations": {"pragma_unroll_explicit": True}},
    ],
)
@tilelang.testing.requires_musa
def test_musa_unroll_explicit_factor_conflict(kwargs):
    with pytest.raises(ValueError, match="mutually exclusive"):
        T.unroll(16, **kwargs)


@tilelang.testing.requires_musa
def test_musa_unroll_explicit_without_factor():
    func = _kernel(explicit=True, stop=4)
    source = _lower(func)
    assert not _pragmas(source)
    assert "for (" not in source
    compiled = tilelang.compile(func, target="musa", execution_backend="tvm_ffi")
    a = torch.arange(128 * 32, dtype=torch.float32).reshape(128, 32)
    out = torch.full_like(a, -17.0, device="musa")
    compiled(a.to("musa"), out, 4)
    expected = torch.full_like(a, -17.0)
    expected[:, :4] = a[:, :4] + 1
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_musa_unroll_nested_and_sibling_factors():
    @T.prim_func
    def kernel(a: T.Tensor((128, 8, 8), T.float32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            for i in T.unroll(8, unroll_factor=2):
                for j in T.Unroll(8, unroll_factor=4):
                    a[tx, i, j] = 1
            for i in T.unroll(8):
                a[tx, i, 0] = 2

    assert _pragmas(_lower(kernel)) == ["2", "4", ""]
    compiled = tilelang.compile(kernel, target="musa", execution_backend="tvm_ffi")
    out = torch.zeros((128, 8, 8), device="musa")
    compiled(out)
    expected = torch.ones((128, 8, 8))
    expected[:, :, 0] = 2
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_musa_unroll_with_vectorized_inner_loop():
    @T.prim_func
    def kernel(a: T.Tensor((128, 8, 4), T.float32), out: T.Tensor((128, 8, 4), T.float32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            for i in T.unroll(8, unroll_factor=2):
                for j in T.vectorized(4):
                    out[tx, i, j] = a[tx, i, j] + 1

    assert _pragmas(_lower(kernel)) == ["2"]
    compiled = tilelang.compile(kernel, out_idx=[1], target="musa", execution_backend="tvm_ffi")
    a = torch.arange(128 * 8 * 4, dtype=torch.float32).reshape(128, 8, 4)
    torch.testing.assert_close(compiled(a.to("musa")).cpu(), a + 1, atol=0, rtol=0)


@pytest.mark.parametrize("value", [0, -1, 1.5])
@tilelang.testing.requires_musa
def test_musa_unroll_codegen_rejects_invalid_raw_annotation(value):
    @T.prim_func
    def kernel(a: T.Tensor((128, 8), T.float32)):
        with T.Kernel(1, threads=128):
            for j in common_loop.unroll(8, annotations={"pragma_unroll_factor": value}):
                a[T.get_thread_binding(), j] = j

    with pytest.raises(Exception, match="pragma_unroll_factor must be a positive integer constant"):
        _lower(kernel)


@tilelang.testing.requires_musa
def test_unrolled_buffer_definitions_have_fresh_identity():
    from tvm.script import ir as UI, tirx as UT

    @UI.ir_module
    class Before:
        @UT.prim_func
        def main(A: UT.Buffer((16,), "float32")):
            for i in UT.unroll(2):
                view = UT.decl_buffer((16,), "float32", data=A.data)
                view[0] = UT.float32(i)

    # The current pass defaults to emitting a pragma; request IR expansion.
    with tvm.transform.PassContext(config={"tl.UnrollLoop": {"explicit_unroll": True}}):
        body = tilelang.transform.UnrollLoop()(Before)["main"].body
    definitions = [stmt for stmt in body.seq if isinstance(stmt, tirx.DeclBuffer)]
    stores = [stmt for stmt in body.seq if isinstance(stmt, tirx.BufferStore)]
    assert len(definitions) == len(stores) == 2
    assert not definitions[0].buffer.same_as(definitions[1].buffer)
    assert definitions[0].buffer.data.same_as(definitions[1].buffer.data)
    for definition, store in zip(definitions, stores):
        assert store.buffer.same_as(definition.buffer)
