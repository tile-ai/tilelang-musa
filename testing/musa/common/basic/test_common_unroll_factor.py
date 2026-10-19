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
