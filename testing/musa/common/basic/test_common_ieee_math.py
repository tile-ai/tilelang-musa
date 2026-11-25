"""Explicit MUSA IEEE rounding: supported SDK matrix, vectors, and rejections."""

from itertools import product

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


_TARGET = {"kind": "musa", "arch": "mp_31"}
_MODES = ["rn", "rz", "ru", "rd"]
_OPS = ["ieee_add", "ieee_sub", "ieee_mul", "ieee_fmaf", "ieee_fdiv", "ieee_frcp", "ieee_fsqrt", "ieee_frsqrt"]
_BINARY = {"ieee_add", "ieee_sub", "ieee_mul", "ieee_fdiv"}
_ARITY = {name: 3 if name == "ieee_fmaf" else 2 if name in _BINARY else 1 for name in _OPS}
_VALID = [
    (name, dtype, mode)
    for name, dtype, mode in product(_OPS, ["float32", "float64"], _MODES)
    if (name != "ieee_frsqrt" or mode == "rn")
    and not (dtype == "float32" and name == "ieee_sub" and mode != "rn")
    and not (dtype == "float64" and name in ("ieee_fdiv", "ieee_frcp", "ieee_fsqrt", "ieee_frsqrt"))
]
_UNSUPPORTED = [("ieee_sub", "float32", mode) for mode in _MODES[1:]] + [
    (name, "float64", mode)
    for name in ("ieee_fdiv", "ieee_frcp", "ieee_fsqrt", "ieee_frsqrt")
    for mode in (["rn"] if name == "ieee_frsqrt" else _MODES)
]


@tilelang.testing.requires_musa
def test_ieee_invalid_rounding_modes():
    for name, arguments, mode in [
        ("ieee_add", (1.0, 2.0), "invalid_mode"),
        ("ieee_mul", (1.0, 2.0), "xy"),
        ("ieee_fsqrt", (4.0,), "bad_mode"),
    ]:
        with pytest.raises(ValueError, match="Invalid rounding mode"):
            getattr(T, name)(*arguments, rounding_mode=mode)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name,mode", [(name, mode) for name, dtype, mode in _VALID if dtype == "float32"])
def test_tiled_ieee_math_matches_sdk(name, mode):
    prelude = _oracle_source(name, "float32", mode)

    @T.prim_func
    def kernel(
        A: T.Tensor((32, 32), T.float32),
        B: T.Tensor((32, 32), T.float32),
        C: T.Tensor((32, 32), T.float32),
        D: T.Tensor((32, 32), T.float32),
        E: T.Tensor((32, 32), T.float32),
    ):
        with T.Kernel(2, 2, threads=128) as (bx, by):
            T.import_source(prelude)
            for i, j in T.Parallel(16, 16):
                row, col = by * 16 + i, bx * 16 + j
                D[row, col] = _apply(name, A[row, col], B[row, col], C[row, col], mode)
                E[row, col] = T.call_extern(T.float32, "ieee_sdk_reference", A[row, col], B[row, col], C[row, col])

    compiled = tilelang.compile(kernel, target="musa", out_idx=[3, 4], pass_configs={"tl.enable_fast_math": False})
    assert f"tl::{name}_{mode}(" in compiled.get_kernel_source()
    actual, expected = compiled(*[value.reshape(32, 32).to("musa") for value in _inputs("float32", 1024)])
    _assert_bits(actual, expected)


def _apply(name, x, y, z, mode):
    op = getattr(T, name)
    if name == "ieee_frsqrt":
        return op(x)
    if _ARITY[name] == 1:
        return op(x, rounding_mode=mode)
    if _ARITY[name] == 2:
        return op(x, y, rounding_mode=mode)
    return op(x, y, z, rounding_mode=mode)


def _oracle_source(name, dtype, mode):
    c_type = "double" if dtype == "float64" else "float"
    stem = {
        "ieee_add": "dadd" if dtype == "float64" else "fadd",
        "ieee_sub": "dsub" if dtype == "float64" else "fsub",
        "ieee_mul": "dmul" if dtype == "float64" else "fmul",
        "ieee_fmaf": "fma" if dtype == "float64" else "fmaf",
        "ieee_fdiv": "fdiv",
        "ieee_frcp": "frcp",
        "ieee_fsqrt": "fsqrt",
        "ieee_frsqrt": "frsqrt",
    }[name]
    arguments = ", ".join(["x", "y", "z"][: _ARITY[name]])
    return f"""
#include <musa_runtime.h>
__device__ __forceinline__ {c_type} ieee_sdk_reference({c_type} x, {c_type} y, {c_type} z) {{
  return ::__{stem}_{mode}({arguments});
}}
"""


def _kernel(name, dtype, mode, width):
    n = 64 * width
    vector_dtype = dtype if width == 1 else f"{dtype}x{width}"
    prelude = _oracle_source(name, dtype, mode)

    @T.prim_func
    def kernel(
        A: T.Tensor((n,), dtype), B: T.Tensor((n,), dtype), C: T.Tensor((n,), dtype), D: T.Tensor((n,), dtype), E: T.Tensor((n,), dtype)
    ):
        with T.Kernel(1, threads=64):
            T.import_source(prelude)
            tx = T.get_thread_binding()
            index = tx if width == 1 else T.Ramp(tx * width, 1, width)
            D[index] = _apply(name, A[index], B[index], C[index], mode)
            E[index] = T.call_extern(vector_dtype, "ieee_sdk_reference", A[index], B[index], C[index])

    return kernel


def _inputs(dtype, count):
    info = torch.finfo(getattr(torch, dtype))
    precision = 24 if dtype == "float32" else 53
    values = torch.tensor(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1 + info.eps,
            -1 - info.eps,
            2**-precision,
            -(2**-precision),
            info.tiny,
            -info.tiny,
            info.tiny * info.eps,
            -info.tiny * info.eps,
            info.max,
            -info.max,
            float("inf"),
            -float("inf"),
            float("nan"),
            3.0,
            -3.0,
            0.25,
            -0.25,
            1.5,
            -1.5,
            17.0,
        ],
        dtype=getattr(torch, dtype),
    )
    return [values.roll(offset).repeat((count + len(values) - 1) // len(values))[:count].contiguous() for offset in (0, 5, 11)]


def _assert_bits(actual, expected):
    dtype = torch.int64 if actual.element_size() == 8 else torch.int32
    torch.testing.assert_close(actual.cpu().contiguous().view(dtype), expected.cpu().contiguous().view(dtype), atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name,dtype,mode", _VALID)
@pytest.mark.parametrize("width", [1, 2, 4])
def test_ieee_math_matches_public_sdk(name, dtype, mode, width):
    compiled = tilelang.compile(_kernel(name, dtype, mode, width), out_idx=[3, 4], target=_TARGET, execution_backend="tvm_ffi")
    source = compiled.get_kernel_source()
    assert source.count(f"tl::{name}_{mode}(") == width
    assert "tl_templates/musa/common/math.h" in source
    assert "__dfadd" not in source and "__dfmaf" not in source
    actual, expected = compiled(*[value.to("musa") for value in _inputs(dtype, 64 * width)])
    torch.musa.synchronize()
    _assert_bits(actual, expected)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("mode", _MODES)
def test_ieee_add_rounding_direction(dtype, mode):
    compiled = tilelang.compile(_kernel("ieee_add", dtype, mode, 1), out_idx=[3, 4], target=_TARGET, execution_backend="tvm_ffi")
    precision = 24 if dtype == "float32" else 53
    x = torch.tensor([1.0, -1.0], dtype=getattr(torch, dtype)).repeat(32)
    y = torch.tensor([2**-precision, -(2**-precision)], dtype=getattr(torch, dtype)).repeat(32)
    expected = x.clone()
    if mode == "ru":
        expected[::2] = torch.nextafter(x[::2], torch.full_like(x[::2], float("inf")))
    if mode == "rd":
        expected[1::2] = torch.nextafter(x[1::2], torch.full_like(x[1::2], -float("inf")))
    actual, _ = compiled(x.to("musa"), y.to("musa"), torch.zeros_like(x).to("musa"))
    torch.musa.synchronize()
    _assert_bits(actual, expected)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name,dtype,mode", _UNSUPPORTED)
def test_ieee_math_rejects_missing_sdk_binding(name, dtype, mode):
    with pytest.raises(Exception, match="No public MUSA SDK IEEE binding"):
        tilelang.compile(_kernel(name, dtype, mode, 1), out_idx=[3, 4], target=_TARGET)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float8_e4m3fn", "int32"])
def test_ieee_math_rejects_non_fp32_fp64(name, dtype):
    with pytest.raises(Exception, match="requires float32/float64"):
        tilelang.compile(_kernel(name, dtype, "rn", 1), out_idx=[3, 4], target=_TARGET)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", sorted(_BINARY | {"ieee_fmaf"}))
def test_ieee_math_rejects_mixed_operands(name):
    @T.prim_func
    def kernel(A: T.Tensor((64,), T.float32), B: T.Tensor((64,), T.float64), C: T.Tensor((64,), T.float32)):
        with T.Kernel(1, threads=64):
            tx = T.get_thread_binding()
            C[tx] = _apply(name, A[tx], B[tx], A[tx], "rn")

    with pytest.raises(Exception, match="matching operand dtypes"):
        tilelang.compile(kernel, out_idx=[2], target=_TARGET)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_ieee_math_parallel_loop(dtype):
    @T.prim_func
    def kernel(A: T.Tensor((256,), dtype), B: T.Tensor((256,), dtype), C: T.Tensor((256,), dtype)):
        with T.Kernel(1, threads=64):
            for i in T.Parallel(256):
                C[i] = T.ieee_add(A[i], B[i], rounding_mode="ru")

    compiled = tilelang.compile(kernel, out_idx=[2], target=_TARGET, execution_backend="tvm_ffi")
    a = torch.ones(256, dtype=getattr(torch, dtype))
    b = torch.full_like(a, 2 ** (-24 if dtype == "float32" else -53))
    expected = torch.nextafter(a, torch.full_like(a, float("inf")))
    actual = compiled(a.to("musa"), b.to("musa"))
    torch.musa.synchronize()
    _assert_bits(actual, expected)
