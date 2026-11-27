import inspect

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.language.reduce_op as common_reduce
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tvm import tirx


_OPS = ("reduce_max", "reduce_min", "reduce_absmax")
_DTYPES = ("float16", "bfloat16")
_TARGET = {"kind": "musa", "arch": "mp_31"}
_ROWS = 8


@pytest.mark.parametrize(
    "rows,name,dtype",
    [
        (128, "reduce_max", "float16"),
        (128, "reduce_max", "bfloat16"),
        (128, "reduce_min", "float16"),
        (128, "reduce_min", "bfloat16"),
        (128, "reduce_absmax", "float16"),
        (64, "reduce_max", "float16"),
        (64, "reduce_max", "bfloat16"),
    ],
)
@tilelang.testing.requires_musa
def test_nan_reduce_large_shapes(rows, name, dtype):
    operation = getattr(T, name)

    @T.prim_func
    def program(src: T.Tensor((rows, 128), dtype), out: T.Tensor((rows,), dtype)):
        with T.Kernel(1, threads=256):
            values = T.alloc_fragment((rows, 128), dtype)
            result = T.alloc_fragment((rows,), dtype)
            T.copy(src, values)
            operation(values, result, dim=1, nan_propagate=True)
            T.copy(result, out)

    kernel = tilelang.compile(program, target="musa", execution_backend="tvm_ffi", out_idx=[1])
    reducer = "MinOpNan" if name == "reduce_min" else "MaxOpNan"
    code = kernel.get_kernel_source()
    assert reducer in code
    assert f"tl::{'min2_nan' if name == 'reduce_min' else 'max2_nan'}(" in code
    values = torch.arange(128, dtype=torch.float32).to(getattr(torch, dtype)).repeat(rows, 1)
    nan_row = 2 if rows == 64 else 1 if name == "reduce_min" else 0
    values[nan_row, 13 if name == "reduce_min" else 7] = float("nan")
    if name == "reduce_absmax":
        values[3, 17] = -150
    expected = values.amin(1) if name == "reduce_min" else values.abs().amax(1) if name == "reduce_absmax" else values.amax(1)
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", _DTYPES)
@tilelang.testing.requires_musa
def test_scalar_warp_reduce_nan_selection(name, dtype):
    operation = getattr(T, name)
    values = torch.arange(64, dtype=torch.float32).to(getattr(torch, dtype))
    values[13 if name == "reduce_min" else 7] = float("nan")

    def make_program(propagate):
        @T.prim_func
        def program(src: T.Tensor((64,), dtype), out: T.Tensor((1,), dtype)):
            with T.Kernel(1, threads=32):
                fragment = T.alloc_fragment((64,), dtype)
                result = T.alloc_fragment((1,), dtype)
                T.copy(src, fragment)
                operation(fragment, result, nan_propagate=propagate)
                T.copy(result, out)

        return program

    for propagate in (False, True):
        kernel = tilelang.compile(make_program(propagate), out_idx=[1], target="musa", execution_backend="tvm_ffi")
        code = kernel.get_kernel_source()
        reducer = "MinOp" if name == "reduce_min" else "MaxOp"
        assert f"tl::AllReduce<tl::{reducer}{'Nan' if propagate else ''}," in code
        comparisons = ("min_nan", "max_nan", "min2_nan", "max2_nan")
        assert any(f"tl::{comparison}(" in code for comparison in comparisons) is propagate
        assert "mutlass::" not in code and "mute::" not in code
        actual = kernel(values.to("musa")).cpu()
        if propagate:
            assert actual.isnan().all()
        else:
            expected = values[~values.isnan()]
            expected = expected.min() if name == "reduce_min" else expected.abs().max()
            torch.testing.assert_close(actual, expected.reshape(1), atol=0, rtol=0)


def _lower(func):
    target = tvm.target.Target(_TARGET)
    with target:
        artifact = tilelang.lower(func, target=target, enable_device_compile=False)

    def check(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, tvm.ir.Op):
            assert node.op.name not in {"tl.max_nan", "tl.min_nan", "tl.max2_nan", "tl.min2_nan"}

    for function in artifact.device_mod.functions.values():
        tirx.stmt_functor.post_order_visit(function.body, check)
    return artifact.kernel_source


def _kernel(name, dtype="float16", scope="warp", clear=True, nan_propagate=None, batch=1, annotations=None, common=False):
    operation = getattr(common_reduce if common else T, name)
    kwargs = {"annotations": annotations} if nan_propagate is None else {"annotations": annotations, "nan_propagate": nan_propagate}
    threads = 32 if scope == "warp" else 128
    columns = 8 if scope == "local" else threads * 4
    shape = (threads, _ROWS, columns) if scope == "local" else (_ROWS, columns)
    out_shape = (threads, _ROWS) if scope == "local" else (_ROWS,)

    @T.prim_func
    def kernel(a: T.Tensor(shape, dtype), seed: T.Tensor((_ROWS,), dtype), out: T.Tensor(out_shape, dtype)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            if scope == "local":
                values = T.alloc_local((_ROWS, columns), dtype)
                result = T.alloc_local((_ROWS,), dtype)
                for i in T.serial(_ROWS):
                    for j in T.serial(columns):
                        values[i, j] = a[tx, i, j]
                    if not clear:
                        result[i] = seed[i]
                operation(values, result, dim=-1, clear=clear, batch=batch, **kwargs)
                for i in T.serial(_ROWS):
                    out[tx, i] = result[i]
            else:
                values = T.alloc_fragment((_ROWS, columns), dtype)
                result = T.alloc_fragment((_ROWS,), dtype)
                T.annotate_layout(
                    {
                        values: T.Fragment(values.shape, forward_fn=lambda i, j: (j % threads, i * (columns // threads) + j // threads)),
                        result: T.Fragment(result.shape, forward_fn=lambda i, rep: (rep, i), replicate=threads),
                    }
                )
                T.copy(a, values)
                if not clear:
                    T.copy(seed, result)
                operation(values, result, dim=-1, clear=clear, batch=batch, **kwargs)
                T.copy(result, out)

    return kernel, columns


def _values(dtype, columns):
    values = (torch.arange(_ROWS * columns).reshape(_ROWS, columns) % 17 - 8).to(getattr(torch, dtype))
    values[1, 0] = float("nan")
    values[2, -1] = float("nan")
    values[3, min(33, columns // 2)] = float("nan")
    values[4] = float("nan")
    values[5, 0], values[5, -1] = float("inf"), -float("inf")
    values[6] = 0.0
    values[6, ::2] = -0.0
    minimum_subnormal = 2**-24 if dtype == "float16" else 2**-133
    values[7] = minimum_subnormal
    values[7, ::2] = -minimum_subnormal
    seed = torch.tensor([float("nan"), 9, 10, -float("inf"), 11, float("inf"), -0.0, 15], dtype=getattr(torch, dtype))
    return values, seed


def _expected(name, values, seed, clear):
    reduced = values.abs() if name == "reduce_absmax" else values
    reduced = reduced.amin(-1) if name == "reduce_min" else reduced.amax(-1)
    if clear:
        return reduced
    return torch.minimum(seed, reduced) if name == "reduce_min" else torch.maximum(seed, reduced)


def _run(func, name, dtype, scope, clear, columns):
    values, seed = _values(dtype, columns)
    expected = _expected(name, values, seed, clear)
    if scope == "local":
        values = values.unsqueeze(0).repeat(128, 1, 1)
        expected = expected.unsqueeze(0).repeat(128, 1)
    compiled = tilelang.compile(func, out_idx=[2], target=_TARGET, execution_backend="tvm_ffi")
    actual = compiled(values.to("musa"), seed.to("musa"))
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0, equal_nan=True)


def _reduce_calls(func):
    calls = []

    def collect(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, tvm.ir.Op) and node.op.name == "tl.tileop.reduce":
            calls.append(node)

    tirx.stmt_functor.post_order_visit(func.body, collect)
    return calls


@tilelang.testing.requires_musa
def test_reduce_nan_musa_exports():
    for name in _OPS:
        assert getattr(T, name) is getattr(M, name)
        assert getattr(T, name) is not getattr(common_reduce, name)
        assert name in M.__all__
        assert "nan_propagate" not in inspect.signature(getattr(common_reduce, name)).parameters


@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize(
    "flag,annotation,enabled",
    [(None, None, False), (False, None, False), (True, None, True), (True, False, False), (False, True, True)],
)
@tilelang.testing.requires_musa
def test_reduce_nan_annotations_and_precedence(name, flag, annotation, enabled):
    annotations = None if annotation is None else {"nan_propagate": annotation}
    saved = None if annotations is None else dict(annotations)
    func, _ = _kernel(name, nan_propagate=flag, annotations=annotations)
    calls = _reduce_calls(func)
    assert len(calls) == 1
    assert bool(calls[0].annotations.get("nan_propagate", False)) is enabled
    source = _lower(func)
    assert ("OpNan" in source) is enabled
    assert annotations == saved
    assert bool(calls[0].annotations.get("nan_propagate", False)) is enabled


@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("value", [1, "true", None, tirx.IntImm("bool", 1), tirx.Var("flag", "bool")])
@tilelang.testing.requires_musa
def test_reduce_nan_rejects_non_bool_keyword(name, value):
    buffer = tirx.decl_buffer((8, 8), "float16", scope="local")
    out = tirx.decl_buffer((8,), "float16", scope="local")
    with pytest.raises(TypeError, match="nan_propagate must be bool"):
        getattr(T, name)(buffer, out, nan_propagate=value)


@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", ["float32", "float64", "int32"])
@tilelang.testing.requires_musa
def test_reduce_nan_rejects_unsupported_output(name, dtype):
    with pytest.raises(Exception, match="requires float16 or bfloat16 output"):
        _lower(_kernel(name, dtype=dtype, nan_propagate=True)[0])


@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("scope", ["local", "warp", "block"])
@pytest.mark.parametrize("clear", [False, True])
@tilelang.testing.requires_musa
def test_reduce_nan_codegen_and_values(name, dtype, scope, clear):
    func, columns = _kernel(name, dtype, scope, clear, nan_propagate=True)
    source = _lower(func)
    comparison = "min_nan" if name == "reduce_min" else "max_nan"
    assert f"tl::{comparison}(" in source
    if scope == "local":
        assert "tl::AllReduce<" not in source
    else:
        reducer = "MinOpNan" if name == "reduce_min" else "MaxOpNan"
        threads = 32 if scope == "warp" else 128
        assert f"tl::AllReduce<tl::{reducer}, {threads}," in source
    _run(func, name, dtype, scope, clear, columns)


@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("scope", ["warp", "block"])
@tilelang.testing.requires_musa
def test_reduce_nan_batched_allreduce(name, dtype, scope):
    func, columns = _kernel(name, dtype, scope, nan_propagate=True, batch=2)
    source = _lower(func)
    assert "::run_batch(" in source
    assert "OpNan" in source
    _run(func, name, dtype, scope, True, columns)


@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("scope", ["local", "warp", "block"])
@tilelang.testing.requires_musa
def test_reduce_nan_common_annotation_path(name, scope):
    func, columns = _kernel(name, scope=scope, annotations={"nan_propagate": True}, common=True)
    _run(func, name, "float16", scope, True, columns)


@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", _DTYPES)
@tilelang.testing.requires_musa
def test_reduce_nan_default_and_explicit_false_unchanged(name, dtype):
    source_default = _lower(_kernel(name, dtype)[0])
    source_false = _lower(_kernel(name, dtype, nan_propagate=False)[0])
    source_common = _lower(_kernel(name, dtype, common=True)[0])
    assert source_default == source_false == source_common
    assert "_nan(" not in source_default and "OpNan" not in source_default
    values, seed = _values(dtype, 128)
    results = []
    for common in (False, True):
        func, _ = _kernel(name, dtype, common=common)
        compiled = tilelang.compile(func, out_idx=[2], target=_TARGET, execution_backend="tvm_ffi")
        results.append(compiled(values.to("musa"), seed.to("musa")).cpu())
    torch.testing.assert_close(results[0].view(torch.int16), results[1].view(torch.int16), atol=0, rtol=0)


@pytest.mark.parametrize("name", ["max_nan", "min_nan"])
@pytest.mark.parametrize("dtype", _DTYPES)
@tilelang.testing.requires_musa
def test_reduce_nan_comparison_bits_match_sdk(name, dtype):
    scalar = "half" if dtype == "float16" else "mt_bfloat16"
    sdk = "__hmax_nan" if name == "max_nan" else "__hmin_nan"
    native = f"""
#include <musa_fp16.h>
#include <musa_bf16.h>
__device__ __forceinline__ void sdk_nan_compare(
    const void *a, const void *b, void *out, int tx) {{
  static_cast<{scalar} *>(out)[tx] = {sdk}(
      static_cast<const {scalar} *>(a)[tx], static_cast<const {scalar} *>(b)[tx]);
}}
"""

    @T.prim_func
    def kernel(a: T.Tensor((128,), dtype), b: T.Tensor((128,), dtype), out: T.Tensor((128,), dtype), ref: T.Tensor((128,), dtype)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            T.import_source(native)
            out[tx] = tirx.call_pure_extern(dtype, "tl::" + name, a[tx], b[tx])
            T.call_extern("handle", "sdk_nan_compare", a.data, b.data, ref.data, tx)

    patterns = (
        [0, 0x8000, 0x7E11, 0xFE23, 0x7C00, 0xFC00, 1, 0x8001, 0x3FF, 0x400, 0x3C00, 0xBC00]
        if dtype == "float16"
        else [0, 0x8000, 0x7FC1, 0xFFC3, 0x7F80, 0xFF80, 1, 0x8001, 0x7F, 0x80, 0x3F80, 0xBF80]
    )
    bits = torch.tensor([value if value < 0x8000 else value - 0x10000 for value in patterns], dtype=torch.int16)
    a = bits.repeat(11)[:128].view(getattr(torch, dtype)).to("musa")
    b = bits.roll(1).repeat(11)[:128].view(getattr(torch, dtype)).to("musa")
    compiled = tilelang.compile(kernel, out_idx=[2, 3], target=_TARGET, execution_backend="tvm_ffi")
    actual, expected = compiled(a, b)
    torch.testing.assert_close(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16), atol=0, rtol=0)


@pytest.mark.parametrize("value", [float("inf"), -float("inf"), float("nan")])
@tilelang.testing.requires_musa
def test_reduce_nan_bfloat16_nonfinite_literals(value):
    @T.prim_func
    def kernel(out: T.Tensor((128,), T.bfloat16)):
        with T.Kernel(1, threads=128):
            out[T.get_thread_binding()] = tirx.FloatImm("bfloat16", value)

    source = _lower(kernel)
    assert "MUSART_" in source
    assert "inff" not in source and "nanf" not in source
    compiled = tilelang.compile(kernel, out_idx=[0], target=_TARGET, execution_backend="tvm_ffi")
    torch.testing.assert_close(compiled().cpu(), torch.full((128,), value, dtype=torch.bfloat16), atol=0, rtol=0, equal_nan=True)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("lanes", [1, 2])
@pytest.mark.parametrize("operation", ["max", "min"])
def test_nan_comparison_without_optional_sdk_interfaces(dtype, lanes, operation, monkeypatch, tmp_path):
    from tilelang.musa import compiler

    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    run_compiler = compiler.run_compiler
    compilations = []
    # Load ordinary SDK declarations before hiding optional NaN functions.
    # Preinclude the mask so it also covers codegen's generated headers.
    flag = "TL_MUSA_ENABLE_FP16" if dtype == "float16" else "TL_MUSA_ENABLE_BF16"
    prefix = f"#define {flag} 1\n#include <musa_fp16.h>\n#include <musa_bf16.h>\n"
    for name in ("__hmax_nan", "__hmin_nan", "__hmax2_nan", "__hmin2_nan"):
        prefix += f"#define {name} tl_test_missing_{name}\n"
    prefix += "#include <tl_templates/musa/common/math.h>\n"
    header = tmp_path / "missing_nan_interfaces.h"
    header.write_text(prefix)

    def compile_without_optional_interfaces(command, code, target, **kwargs):
        command = list(command)
        command[1:1] = ["-include", str(header)]
        compilations.append(code)
        return run_compiler(command, code, target, **kwargs)

    monkeypatch.setattr(compiler, "run_compiler", compile_without_optional_interfaces)
    name = f"tl::{operation}{'2' if lanes == 2 else ''}_nan"
    return_type = dtype if lanes == 1 else f"{dtype}x2"

    @T.prim_func
    def kernel(a: T.Tensor((256,), dtype), b: T.Tensor((256,), dtype), out: T.Tensor((256,), dtype)):
        with T.Kernel(2 // lanes, threads=128) as block:
            thread = block * 128 + T.get_thread_binding()
            if lanes == 1:
                out[thread] = tirx.call_pure_extern(return_type, name, a[thread], b[thread])
            else:
                indices = T.Ramp(thread * 2, 1, 2)
                out[indices] = tirx.call_pure_extern(return_type, name, a[indices], b[indices])

    patterns = (
        [0, 0x8000, 0x7E11, 0xFE23, 0x7C00, 0xFC00, 1, 0x8001, 0x3FF, 0x400, 0x3C00, 0xBC00, 0x7D01, 0xFD01, 0x7BFF, 0xFBFF]
        if dtype == "float16"
        else [0, 0x8000, 0x7FC1, 0xFFC3, 0x7F80, 0xFF80, 1, 0x8001, 0x7F, 0x80, 0x3F80, 0xBF80, 0x7F81, 0xFF81, 0x7F7F, 0xFF7F]
    )
    bits = torch.tensor([value if value < 0x8000 else value - 0x10000 for value in patterns], dtype=torch.int16)
    values = bits.view(getattr(torch, dtype))
    # Shift the column values so packed pairs include one NaN and one number.
    a, b = values.repeat_interleave(16), values.roll(1).repeat(16)
    compiled = tilelang.compile(kernel, out_idx=[2], target="musa", execution_backend="tvm_ffi")
    assert len(compilations) == 1
    actual = compiled(a.to("musa"), b.to("musa")).cpu()
    expected = torch.maximum(a, b) if operation == "max" else torch.minimum(a, b)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    assert torch.all(actual[a.isnan() | b.isnan()].view(torch.int16) == 0x7FFF)
