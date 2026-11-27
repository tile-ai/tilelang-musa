"""Compile unary math in isolation so unrelated operators cannot supply headers."""

import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


_DTYPES = ("float16", "bfloat16", "float32", "float64")
_STANDARD_OPS = (
    "exp",
    "exp2",
    "exp10",
    "log",
    "log2",
    "log10",
    "sin",
    "cos",
    "tan",
    "sinh",
    "cosh",
    "tanh",
    "atan",
    "sqrt",
    "rsqrt",
    "erf",
    "floor",
    "ceil",
    "trunc",
    "nearbyint",
)
_FAST_OPS = ("__exp", "__exp10", "__log", "__log2", "__log10", "__tan", "__cos", "__sin")


@tilelang.testing.requires_musa
@pytest.mark.parametrize("hide_optional_interfaces", [False, True])
def test_math_header_optional_sdk_interfaces(hide_optional_interfaces):
    # Model older SDK headers after importing their ordinary math declarations.
    # No template in math.h should need an unused optional SDK interface.
    hidden_names = ("fmax_nan", "fmin_nan", "__frcp_rz", "__frcp_rd")
    defines = "\n".join(f"#define {name} tl_test_missing_{name}" for name in hidden_names) if hide_optional_interfaces else ""
    undefs = "\n".join(f"#undef {name}" for name in hidden_names) if hide_optional_interfaces else ""
    source = f"""
#include <musa_runtime.h>
{defines}
#include <tl_templates/musa/common/math.h>
{undefs}
TL_DEVICE float header_max(float a, float b) {{ return tl::max_nan(a, b); }}
TL_DEVICE float header_min(float a, float b) {{ return tl::min_nan(a, b); }}
TL_DEVICE float header_sqrt(float a) {{ return tl::ieee_fsqrt_rn(a); }}
"""

    @T.prim_func
    def kernel(
        A: T.Tensor((32,), T.float32),
        B: T.Tensor((32,), T.float32),
        C: T.Tensor((32,), T.float32),
        D: T.Tensor((32,), T.float32),
        E: T.Tensor((32,), T.float32),
    ):
        with T.Kernel(1, threads=32):
            T.import_source(source)
            tx = T.get_thread_binding()
            C[tx] = T.call_extern("float32", "header_max", A[tx], B[tx])
            D[tx] = T.call_extern("float32", "header_min", A[tx], B[tx])
            E[tx] = T.call_extern("float32", "header_sqrt", B[tx])

    compiled = tilelang.compile(kernel, target="musa", out_idx=[2, 3, 4])
    a = torch.tensor([-0.0, 0.0, -3, 4, float("nan"), 3, float("nan"), float("inf")]).repeat(4)
    b = torch.tensor([0.0, -0.0, 2, 4, 3, float("nan"), float("nan"), float("inf")]).repeat(4)
    actual = compiled(a.to("musa"), b.to("musa"))
    expected = [torch.maximum(a, b), torch.minimum(a, b), b.sqrt()]
    for output, reference in zip(actual, expected):
        torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0, equal_nan=True)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("name", ["max_nan", "min_nan"])
def test_nan_intrinsic_preserves_nan(dtype, name):
    operation = tvm.ir.Op.get("tl." + name)

    @T.prim_func
    def kernel(A: T.Tensor((256,), dtype), B: T.Tensor((256,), dtype), C: T.Tensor((256,), dtype)):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(256):
                C[i] = T.call_intrin(dtype, operation, A[i], B[i])

    compiled = tilelang.compile(kernel, target="musa", out_idx=[2])
    assert "tl::" + name in compiled.get_kernel_source()
    a = torch.tensor([-0.0, 0.0, -0.0, 0.0, float("nan"), 3, float("nan"), float("inf")], dtype=getattr(torch, dtype)).repeat(32)
    b = torch.tensor([0.0, -0.0, -0.0, 0.0, 3, float("nan"), float("nan"), -float("inf")], dtype=a.dtype).repeat(32)
    expected = (torch.maximum if name == "max_nan" else torch.minimum)(a, b).reshape(-1, 8)
    actual = compiled(a.to("musa"), b.to("musa")).cpu().reshape(-1, 8)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def _check_math_selection(source, name, fast):
    stem = name.lstrip("_")
    accelerated = re.search(rf"\b__{stem}f?\s*\(", source)
    if fast:
        assert accelerated, source
    else:
        assert accelerated is None, source
        assert re.search(rf"(?<![\w])(?:{stem}f?|(?:tl::)?vec_{stem}_f[24])\s*\(", source), source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", _STANDARD_OPS + _FAST_OPS)
def test_tiled_math_instruction_selection(name):
    operation = getattr(T, name)
    fast = name.startswith("__")

    @T.prim_func
    def kernel(A: T.Tensor((128, 128), T.float32), B: T.Tensor((128, 128), T.float32)):
        with T.Kernel(4, 4, threads=128) as (bx, by):
            for i, j in T.Parallel(32, 32):
                B[by * 32 + i, bx * 32 + j] = operation(A[by * 32 + i, bx * 32 + j])

    compiled = tilelang.compile(kernel, out_idx=[1], target="musa", pass_configs={"tl.enable_fast_math": fast})
    _check_math_selection(compiled.get_kernel_source(), name, fast)
    values = torch.linspace(0.125, 0.75, 128 * 128, dtype=torch.float32).reshape(128, 128)
    stem = name.lstrip("_")
    if stem == "exp10":
        expected = torch.pow(10.0, values)
    elif stem == "nearbyint":
        expected = torch.round(values)
    else:
        expected = getattr(torch, stem)(values)
    tolerance = 1e-3 if fast else 1e-5
    torch.testing.assert_close(compiled(values.to("musa")).cpu(), expected, rtol=tolerance, atol=tolerance)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", ["pow", "fmod"])
def test_tiled_binary_math_ignores_fastmath(name):
    operation = getattr(T, name)

    @T.prim_func
    def kernel(A: T.Tensor((128, 128), T.float32), B: T.Tensor((128, 128), T.float32), C: T.Tensor((128, 128), T.float32)):
        with T.Kernel(4, 4, threads=128) as (bx, by):
            for i, j in T.Parallel(32, 32):
                C[by * 32 + i, bx * 32 + j] = operation(A[by * 32 + i, bx * 32 + j], B[by * 32 + i, bx * 32 + j])

    a = torch.linspace(0.1 if name == "pow" else -3.0, 3.0, 128 * 128).reshape(128, 128)
    b = torch.linspace(-3.0 if name == "pow" else 0.2, 3.0 if name == "pow" else 2.5, 128 * 128).reshape(128, 128)
    expected = getattr(torch, name)(a, b)
    outputs = []
    for fast in (False, True):
        compiled = tilelang.compile(kernel, out_idx=[2], target="musa", pass_configs={"tl.enable_fast_math": fast})
        _check_math_selection(compiled.get_kernel_source(), name, False)
        outputs.append(compiled(a.to("musa"), b.to("musa")).cpu())
        torch.testing.assert_close(outputs[-1], expected, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(outputs[0], outputs[1], rtol=1e-3, atol=1e-3)


@tilelang.testing.requires_musa
def test_tiled_abs_uses_standard_fabs():
    @T.prim_func
    def kernel(A: T.Tensor((128, 128), T.float32), B: T.Tensor((128, 128), T.float32)):
        with T.Kernel(4, 4, threads=128) as (bx, by):
            for i, j in T.Parallel(32, 32):
                B[by * 32 + i, bx * 32 + j] = T.abs(A[by * 32 + i, bx * 32 + j])

    compiled = tilelang.compile(kernel, out_idx=[1], target="musa", pass_configs={"tl.enable_fast_math": False})
    _check_math_selection(compiled.get_kernel_source(), "fabs", False)
    values = torch.linspace(-3, 3, 128 * 128).reshape(128, 128)
    torch.testing.assert_close(compiled(values.to("musa")).cpu(), values.abs(), rtol=1e-5, atol=1e-5)


def _inputs(dtype, size, op):
    torch_dtype = getattr(torch, dtype)
    # Include signed zeros, exceptional values, subnormals and both sides of
    # representable half-integers. Build references from the rounded input.
    values = torch.tensor(
        [-6.0, -3.0, -1.57, -1.0, -0.0, 0.0, 1.0, 1.57, 3.0, 6.0, float("inf"), float("-inf"), float("nan")],
        dtype=torch_dtype,
    )
    halves = torch.arange(-3.5, 4.0, 1.0).to(torch_dtype)
    lower = torch.nextafter(halves, torch.full_like(halves, float("-inf")))
    upper = torch.nextafter(halves, torch.full_like(halves, float("inf")))
    tiny = torch.nextafter(torch.zeros(1, dtype=torch_dtype), torch.ones(1, dtype=torch_dtype))
    values = torch.cat((values, halves, lower, upper, tiny, -tiny, torch.linspace(-4, 4, 129).to(torch_dtype)))
    if op != "tan":
        largest = torch.tensor([torch.finfo(torch_dtype).max], dtype=torch_dtype)
        values = torch.cat((values, largest, -largest))
    return values.repeat((size + len(values) - 1) // len(values))[:size]


@pytest.mark.parametrize("dtype,lanes", [(d, n) for d in _DTYPES for n in (1, 2, 4, 8) if d != "float64" or n <= 4])
@pytest.mark.parametrize("op", ["nearbyint", "tan", "round"])
@tilelang.testing.requires_musa
def test_standalone_unary_math(dtype, lanes, op):
    size = 2 * 128 * lanes

    @T.prim_func
    def kernel(src: T.Tensor((size,), dtype), dst: T.Tensor((size,), dtype)):
        with T.Kernel(2, threads=128) as bx:
            tx = bx * 128 + T.get_thread_binding()
            if lanes == 1:
                idx = tx
            else:
                idx = T.Ramp(tx * lanes, 1, lanes)
            if op == "nearbyint":
                dst[idx] = T.nearbyint(src[idx])
            elif op == "tan":
                dst[idx] = T.tan(src[idx])
            else:
                dst[idx] = T.round(src[idx])

    compiled = tilelang.compile(kernel, target={"kind": "musa"}, execution_backend="tvm_ffi", out_idx=[1])
    source = compiled.get_kernel_source()
    if dtype in ("float16", "bfloat16"):
        if op == "tan":
            assert "#include <tl_templates/musa/common/math.h>" in source
            assert "htan(" in source
        else:
            assert "hrint(" in source
            assert "hnearbyint(" not in source
    elif op == "tan":
        assert ("tanf(" if dtype == "float32" else "tan(") in source
    else:
        assert ("nearbyintf(" if dtype == "float32" else "nearbyint(") in source

    src = _inputs(dtype, size, op)
    actual = compiled(src.to("musa")).cpu()
    work = src.to(torch.float64 if dtype == "float64" else torch.float32)
    expected = (torch.tan(work) if op == "tan" else torch.round(work)).to(src.dtype)
    tolerance = {"float16": 2e-3, "bfloat16": 1e-2, "float32": 1e-5, "float64": 1e-12}[dtype] if op == "tan" else 0
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance, equal_nan=True)
    zeros = (actual == 0) & (expected == 0)
    if dtype == "float64" and op != "tan":
        # Native MUSA C nearbyint(-0.5) can return +0 rather than CPU -0.
        # Keep numeric rounding checks, but only require input zero signs here;
        # this regression does not redefine unchanged SDK FP64 behavior.
        zeros &= src == 0
    torch.testing.assert_close(torch.signbit(actual[zeros]), torch.signbit(expected[zeros]), atol=0, rtol=0)
