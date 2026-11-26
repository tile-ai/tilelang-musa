import itertools

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.language.math_intrinsics as common_math
import tilelang.musa.language.math_intrinsics as musa_math
import tilelang.testing
from tilelang import tvm
from tvm import tirx


_OPS = ("add2", "sub2", "mul2", "fma2", "max2", "min2", "abs2")
_DTYPES = ("float16", "bfloat16")
_TARGET = {"kind": "musa"}


@tilelang.testing.requires_musa
def test_fma2_signature_matrix():
    dtypes = ["float32", "float16", "bfloat16", "float32x2", "float16x2", "bfloat16x2", "int32x2", "float32x4"]
    supported = {(dtype,) * 3 for dtype in ("float32x2", "float16x2", "bfloat16x2")}
    for signature in itertools.product(dtypes, repeat=3):
        arguments = [tirx.Var(name, dtype) for name, dtype in zip("abc", signature)]
        if signature in supported:
            result = T.fma2(*arguments)
            assert result.op.name == "tl.fma2" and str(result.dtype) == signature[0]
            assert tuple(str(arg.dtype) for arg in result.args) == signature
        else:
            with pytest.raises(ValueError):
                T.fma2(*arguments)


def _lower(func, configs=None):
    target = tvm.target.Target(_TARGET)
    with target, tvm.transform.PassContext(config=configs or {}):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _compile(func, out_idx=(3,), configs=None):
    return tilelang.compile(func, out_idx=list(out_idx), target=_TARGET, execution_backend="tvm_ffi", pass_configs=configs or {})


def _apply(name, a, b, c):
    op = getattr(T, name)
    if name == "abs2":
        return op(a)
    if name == "fma2":
        return op(a, b, c)
    return op(a, b)


def _kernel(name, dtype, raw=False):
    def apply(a, b, c):
        if raw:
            args = (a,) if name == "abs2" else (a, b, c) if name == "fma2" else (a, b)
            return tirx.call_intrin(a.dtype, tirx.op.Op.get("tl." + name), *args)
        return _apply(name, a, b, c)

    @T.prim_func
    def kernel(a: T.Tensor((256,), dtype), b: T.Tensor((256,), dtype), c: T.Tensor((256,), dtype), out: T.Tensor((256,), dtype)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 2, 1, 2)
            out[idx] = apply(a[idx], b[idx], c[idx])

    return kernel


def _inputs(dtype, count=256, pattern="random"):
    dtype = getattr(torch, dtype)
    if pattern == "random":
        generator = torch.Generator().manual_seed(20261016)
        return [torch.randn(count, generator=generator).to(dtype) for _ in range(3)]
    # Exactly representable normal values, cancellation, overflow and ties.
    values = torch.tensor([0.0, -0.0, 1.0, -1.0, 0.5, -2.0, 16.0, -16.0, 65504.0, -65504.0, 2**-7, -(2**-7)])
    return [values.roll(shift).repeat((count + len(values) - 1) // len(values))[:count].to(dtype) for shift in (0, 3, 7)]


def _expected(name, a, b, c):
    dtype = a.dtype
    a, b, c = a.double(), b.double(), c.double()
    if name == "add2":
        result = a + b
    elif name == "sub2":
        result = a - b
    elif name == "mul2":
        result = a * b
    elif name == "fma2":
        result = a * b + c
    elif name == "max2":
        result = torch.maximum(a, b)
    elif name == "min2":
        result = torch.minimum(a, b)
    else:
        result = a.abs()
    return result.to(dtype)


def _assert_numeric(actual, expected):
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0, equal_nan=True)


def _assert_bits(actual, expected):
    torch.testing.assert_close(actual.cpu().contiguous().view(torch.int16), expected.cpu().contiguous().view(torch.int16), atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_packed_common_frontend_and_ir():
    for name in _OPS:
        op = getattr(T, name)
        assert op is (musa_math.fma2 if name == "fma2" else getattr(common_math, name))
        for dtype in _DTYPES:
            a, b, c = [tirx.Var(label, dtype + "x2") for label in ("a", "b", "c")]
            call = _apply(name, a, b, c)
            assert call.op.name == "tl." + name
            assert call.dtype == dtype + "x2"


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("pattern", ["random", "edges"])
def test_packed_codegen_and_values(name, dtype, pattern):
    func = _kernel(name, dtype)
    source = _lower(func)
    assert source.count("#include <tl_templates/musa/common/math.h>") == 1
    assert source.count("tl::" + name + "(") == 1
    assert ("half2" if dtype == "float16" else "mt_bfloat162") in source
    assert "__syncthreads" not in source
    assert "cp_async_wait" not in source
    inputs = _inputs(dtype, pattern=pattern)
    actual = _compile(func)(*[value.to("musa") for value in inputs])
    _assert_numeric(actual, _expected(name, *inputs))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("blocks,threads", [(1, 32), (1, 128), (3, 32)])
def test_packed_combined_multiple_blocks(dtype, blocks, threads):
    size = blocks * threads * 2

    @T.prim_func
    def kernel(a: T.Tensor((size,), dtype), b: T.Tensor((size,), dtype), c: T.Tensor((size,), dtype), out: T.Tensor((7, size), dtype)):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = T.get_thread_binding()
            idx = T.Ramp((bx * threads + tx) * 2, 1, 2)
            out[0, idx] = T.add2(a[idx], b[idx])
            out[1, idx] = T.sub2(a[idx], b[idx])
            out[2, idx] = T.mul2(a[idx], b[idx])
            out[3, idx] = T.fma2(a[idx], b[idx], c[idx])
            out[4, idx] = T.max2(a[idx], b[idx])
            out[5, idx] = T.min2(a[idx], b[idx])
            out[6, idx] = T.abs2(a[idx])

    inputs = _inputs(dtype, count=size)
    actual = _compile(kernel)(*[value.to("musa") for value in inputs])
    _assert_numeric(actual, torch.stack([_expected(name, *inputs) for name in _OPS]))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", _DTYPES)
def test_packed_and_scalar_math_share_header(dtype):
    @T.prim_func
    def kernel(
        a: T.Tensor((256,), dtype),
        b: T.Tensor((256,), dtype),
        scale: T.Tensor((128,), T.float32),
        out: T.Tensor((256,), dtype),
        reciprocal: T.Tensor((128,), T.float32),
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 2, 1, 2)
            out[idx] = T.add2(a[idx], b[idx])
            reciprocal[tx] = T.fast_rcp(scale[tx])

    source = _lower(kernel)
    assert source.count("#include <tl_templates/musa/common/math.h>") == 1
    a, b, c = _inputs(dtype)
    scale = torch.tensor([0.25, 0.5, 1.0, 2.0] * 32)
    actual, reciprocal = _compile(kernel, out_idx=(3, 4))(a.to("musa"), b.to("musa"), scale.to("musa"))
    _assert_numeric(actual, _expected("add2", a, b, c))
    _assert_numeric(reciprocal, scale.reciprocal())


@tilelang.testing.requires_musa
def test_packed_fp16_and_bf16_share_header():
    @T.prim_func
    def kernel(
        a: T.Tensor((256,), T.float16),
        b: T.Tensor((256,), T.bfloat16),
        out_a: T.Tensor((256,), T.float16),
        out_b: T.Tensor((256,), T.bfloat16),
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 2, 1, 2)
            out_a[idx] = T.mul2(a[idx], a[idx])
            out_b[idx] = T.add2(b[idx], b[idx])

    source = _lower(kernel)
    assert source.count("#include <tl_templates/musa/common/math.h>") == 1
    assert "#define TL_MUSA_ENABLE_FP16" in source
    assert "#define TL_MUSA_ENABLE_BF16" in source
    a = _inputs("float16")[0]
    b = _inputs("bfloat16")[0]
    out_a, out_b = _compile(kernel, out_idx=(2, 3))(a.to("musa"), b.to("musa"))
    _assert_numeric(out_a, _expected("mul2", a, a, a))
    _assert_numeric(out_b, _expected("add2", b, b, b))


def _native_reference(name, dtype):
    native_type = "half2" if dtype == "float16" else "mt_bfloat162"
    sdk_name = "__h" + name
    args = "av" if name == "abs2" else "av, bv, cv" if name == "fma2" else "av, bv"
    prelude = f"""
#include <musa_fp16.h>
#include <musa_bf16.h>
__device__ __forceinline__ void packed_sdk_reference(
    const void *a, const void *b, const void *c, void *out, int tx) {{
  auto av = reinterpret_cast<const {native_type} *>(a)[tx];
  auto bv = reinterpret_cast<const {native_type} *>(b)[tx];
  auto cv = reinterpret_cast<const {native_type} *>(c)[tx];
  reinterpret_cast<{native_type} *>(out)[tx] = {sdk_name}({args});
}}
"""

    @T.prim_func
    def kernel(a: T.Tensor((256,), dtype), b: T.Tensor((256,), dtype), c: T.Tensor((256,), dtype), out: T.Tensor((256,), dtype)):
        with T.Kernel(1, threads=128):
            T.import_source(prelude)
            tx = T.get_thread_binding()
            T.call_extern("handle", "packed_sdk_reference", a.data, b.data, c.data, out.data, tx)

    return kernel


def _special_inputs(dtype):
    # Include both zero signs, distinct positive/negative NaN payloads,
    # infinities, subnormal/normal boundaries and both operand orders.
    if dtype == "float16":
        bits = [0, 0x8000, 0x7E11, 0xFE23, 0x7C00, 0xFC00, 1, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00]
    else:
        bits = [0, 0x8000, 0x7FC1, 0xFFC3, 0x7F80, 0xFF80, 1, 0x8001, 0x007F, 0x0080, 0x3F80, 0xBF80]
    raw = torch.tensor([value if value < 0x8000 else value - 0x10000 for value in bits], dtype=torch.int16)
    return [raw.roll(shift).repeat(22)[:256].view(getattr(torch, dtype)) for shift in (0, 1, 5)]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_packed_special_bits_match_native_sdk(name, dtype):
    # Compare directly to public MUSA C, not a TileLang software fallback or
    # a different backend's assumptions about NaNs/zeros/denormal handling.
    inputs = [value.to("musa") for value in _special_inputs(dtype)]
    actual = _compile(_kernel(name, dtype))(*inputs)
    native = _compile(_native_reference(name, dtype))(*inputs)
    _assert_bits(actual, native)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", _DTYPES)
def test_packed_fma_is_fused(dtype):
    delta = 2 ** (-10 if dtype == "float16" else -7)
    a, b, c = [torch.full((256,), value, dtype=getattr(torch, dtype)) for value in (1 + delta, 1 - delta, -1)]
    actual = _compile(_kernel("fma2", dtype))(*[value.to("musa") for value in (a, b, c)])
    expected = _expected("fma2", a, b, c)
    assert not torch.equal(expected, a * b + c)
    _assert_bits(actual, expected)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", _DTYPES)
def test_packed_abs_preserves_payload_and_clears_sign(dtype):
    inputs = _special_inputs(dtype)
    actual = _compile(_kernel("abs2", dtype))(*[value.to("musa") for value in inputs])
    expected = (inputs[0].view(torch.int16) & 0x7FFF).view(getattr(torch, dtype))
    _assert_bits(actual, expected)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("non_predicated", [False, True])
def test_packed_predicated_store(dtype, enabled, non_predicated):
    @T.prim_func
    def kernel(
        a: T.Tensor((256,), dtype), b: T.Tensor((256,), dtype), c: T.Tensor((256,), dtype), out: T.Tensor((256,), dtype), flag: T.int32
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 2, 1, 2)
            if flag != 0 and tx % 2 == 0:
                out[idx] = T.fma2(a[idx], b[idx], c[idx])

    configs = {
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: non_predicated,
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
    }
    inputs = _inputs(dtype)
    actual = torch.full((256,), -17, dtype=getattr(torch, dtype), device="musa")
    _compile(kernel, out_idx=(), configs=configs)(*[value.to("musa") for value in inputs], actual, int(enabled))
    torch.musa.synchronize()
    expected = torch.full((256,), -17, dtype=getattr(torch, dtype))
    if enabled:
        expected.reshape(-1, 2)[::2] = _expected("fma2", *inputs).reshape(-1, 2)[::2]
    _assert_bits(actual, expected)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", ["float16x4", "bfloat16x4", "int32x2"])
def test_packed_frontend_rejects_unsupported_type(name, dtype):
    value = tirx.Var("value", dtype)
    with pytest.raises(ValueError, match="Expected dtype"):
        _apply(name, value, value, value)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", _OPS[:-1])
def test_packed_frontend_rejects_mixed_types(name):
    a = tirx.Var("a", "float16x2")
    b = tirx.Var("b", "bfloat16x2")
    with pytest.raises(ValueError, match="same dtype"):
        _apply(name, a, b, a)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", _OPS)
def test_packed_musa_rejects_raw_float64x2(name):
    # Bypass the public frontend check to exercise MUSA's own dtype guard.
    with pytest.raises(Exception, match="MUSA packed x2 intrinsics require"):
        _lower(_kernel(name, "float64", raw=True))
