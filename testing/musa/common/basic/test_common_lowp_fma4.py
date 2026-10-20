"""Explicit FP16/BF16 x4 FMA with independent public SDK references."""

import os

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tvm import tirx


_DTYPES = ("float16", "bfloat16")


def _compile(func, outputs=(3,), configs=None):
    return tilelang.compile(func, out_idx=list(outputs), target={"kind": "musa"}, execution_backend="tvm_ffi", pass_configs=configs or {})


def _sdk_reference(dtype, ordinary=False):
    scalar = "__half" if dtype == "float16" else "__mt_bfloat16"
    if ordinary:
        pair = "__half2" if dtype == "float16" else "__mt_bfloat162"
        operation = f"""
  auto lo = __hadd2(__hmul2({pair}(a[i0], a[i1]), {pair}(b[i0], b[i1])),
                   {pair}(c[i0], c[i1]));
  auto hi = __hadd2(__hmul2({pair}(a[i2], a[i3]), {pair}(b[i2], b[i3])),
                   {pair}(c[i2], c[i3]));
  out[i0] = lo.x; out[i1] = lo.y;
  out[i2] = hi.x; out[i3] = hi.y;
"""
    elif dtype == "float16":
        operation = """
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  __half4 av(a[i0], a[i1], a[i2], a[i3]);
  __half4 bv(b[i0], b[i1], b[i2], b[i3]);
  __half4 cv(c[i0], c[i1], c[i2], c[i3]);
  auto result = ::fma(av, bv, cv);
  out[i0] = result.x; out[i1] = result.y;
  out[i2] = result.z; out[i3] = result.w;
#else
  out[i0] = __hfma(a[i0], b[i0], c[i0]);
  out[i1] = __hfma(a[i1], b[i1], c[i1]);
  out[i2] = __hfma(a[i2], b[i2], c[i2]);
  out[i3] = __hfma(a[i3], b[i3], c[i3]);
#endif
"""
    else:
        operation = """
  auto lo = __hfma2(__mt_bfloat162(a[i0], a[i1]),
                   __mt_bfloat162(b[i0], b[i1]),
                   __mt_bfloat162(c[i0], c[i1]));
  auto hi = __hfma2(__mt_bfloat162(a[i2], a[i3]),
                   __mt_bfloat162(b[i2], b[i3]),
                   __mt_bfloat162(c[i2], c[i3]));
  out[i0] = lo.x; out[i1] = lo.y;
  out[i2] = hi.x; out[i3] = hi.y;
"""
    return f"""
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <musa_bf16.h>
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
#include <musa_burst.h>
#endif
__device__ __forceinline__ void lowp_fma4_sdk(
    const void *ap, const void *bp, const void *cp, void *op,
    int base, int stride, int size) {{
  auto a = static_cast<const {scalar} *>(ap);
  auto b = static_cast<const {scalar} *>(bp);
  auto c = static_cast<const {scalar} *>(cp);
  auto out = static_cast<{scalar} *>(op) + size;
  const int i0 = base, i1 = base + stride;
  const int i2 = base + stride * 2, i3 = base + stride * 3;
  {operation}
}}
"""


def _kernel(dtype, form="contiguous", blocks=1, threads=128, sdk=False):
    size = blocks * threads * 4
    planes = 2 if sdk else 1

    @T.prim_func
    def kernel(
        a: T.Tensor((size,), dtype),
        b: T.Tensor((size,), dtype),
        c: T.Tensor((size,), dtype),
        out: T.Tensor((planes, size), dtype),
    ):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = bx * threads + T.get_thread_binding()
            if form == "contiguous":
                base, stride = tx * 4, 1
            else:
                base, stride = tx // 4 * 16 + tx % 4, 4
            idx = T.Ramp(base, stride, 4)
            out[0, idx] = T.fma4(a[idx], b[idx], c[idx])
            if sdk:
                T.import_source(_sdk_reference(dtype))
                T.call_extern("handle", "lowp_fma4_sdk", a.data, b.data, c.data, out.data, base, stride, size)

    return kernel


def _inputs(dtype, size, pattern="random"):
    torch_dtype = getattr(torch, dtype)
    if pattern == "cancellation":
        # Both results are nonzero, exactly representable normal numbers.
        values = (32.03125, 32.03125, -1026.0) if dtype == "float16" else (1 + 2**-7, 1 + 2**-7, -(1 + 2**-6))
        return [torch.full((size,), value, dtype=torch_dtype) for value in values]
    if pattern == "special":
        bits = [0, 0x8000, 0x3C00, 0xBC00, 1, 0x8001, 0x03FF, 0x0400, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E13, 0xFE26, 0x7C01]
        if dtype == "bfloat16":
            bits = [0, 0x8000, 0x3F80, 0xBF80, 1, 0x8001, 0x007F, 0x0080, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC3, 0xFFC6, 0x7F81]
        raw = torch.tensor(bits, dtype=torch.int32).to(torch.int16)
        return [raw.roll(shift).repeat((size + len(raw) - 1) // len(raw))[:size].view(torch_dtype) for shift in (0, 4, 9)]
    generator = torch.Generator().manual_seed(20261020)
    return [(torch.rand(size, generator=generator) * 4 - 2).to(torch_dtype) for _ in range(3)]


def _assert_bits(actual, expected):
    torch.testing.assert_close(actual.cpu().contiguous().view(torch.int16), expected.cpu().contiguous().view(torch.int16), atol=0, rtol=0)


def _reference(dtype, inputs):
    # Bounded, quantized inputs keep the product and sum exact in FP64.
    a, b, c = [value.double() for value in inputs]
    exact = a * b + c
    rounded = exact.to(getattr(torch, dtype))
    if dtype == "float16" and torch.musa.get_device_capability() >= (3, 1):
        # The MP31 SDK half4 FMA is RTZ, unlike scalar MP22 __hfma.
        toward_zero = torch.nextafter(rounded, torch.zeros_like(rounded))
        rounded = torch.where(rounded.double().abs() > exact.abs(), toward_zero, rounded)
    return rounded


def _check_source(source, dtype):
    native = "__half4" if dtype == "float16" else "__mt_bfloat164"
    assert source.count("tl::fma4<" + native + ">(") == 1
    assert source.count("#include <tl_templates/musa/common/math.h>") == 1
    assert "mute::" not in source and "mutlass::" not in source


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("form", ["contiguous", "strided"])
@pytest.mark.parametrize("blocks,threads", [(1, 32), (3, 128)])
@tilelang.testing.requires_musa
def test_lowp_fma4_values(dtype, form, blocks, threads):
    compiled = _compile(_kernel(dtype, form, blocks, threads))
    _check_source(compiled.get_kernel_source(), dtype)
    inputs = _inputs(dtype, blocks * threads * 4)
    actual = compiled(*[value.to("musa") for value in inputs])[0]
    _assert_bits(actual, _reference(dtype, inputs))


@pytest.mark.parametrize("dtype", _DTYPES)
@tilelang.testing.requires_musa
def test_lowp_fma4_is_fused(dtype):
    inputs = _inputs(dtype, 512, "cancellation")
    actual = _compile(_kernel(dtype))(*[value.to("musa") for value in inputs])[0]
    expected = torch.full((512,), 2**-10 if dtype == "float16" else 2**-14, dtype=getattr(torch, dtype))
    _assert_bits(actual, expected)
    a, b, c = inputs
    assert torch.equal((a * b) + c, torch.zeros_like(a))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("pattern", ["random", "cancellation", "special"])
@pytest.mark.parametrize("form", ["contiguous", "strided"])
@tilelang.testing.requires_musa
def test_lowp_fma4_matches_sdk(dtype, pattern, form):
    compiled = _compile(_kernel(dtype, form, sdk=True))
    _check_source(compiled.get_kernel_source(), dtype)
    result = compiled(*[value.to("musa") for value in _inputs(dtype, 512, pattern)])
    _assert_bits(result[0], result[1])


@pytest.mark.parametrize("dtype", _DTYPES)
@tilelang.testing.requires_musa
def test_lowp_fma4_matrix_buffer(dtype):
    @T.prim_func
    def kernel(a: T.Tensor((128, 4), dtype), b: T.Tensor((128, 4), dtype), c: T.Tensor((128, 4), dtype), out: T.Tensor((128, 4), dtype)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(0, 1, 4)
            out[tx, idx] = T.fma4(a[tx, idx], b[tx, idx], c[tx, idx])

    inputs = [value.reshape(128, 4) for value in _inputs(dtype, 512)]
    actual = _compile(kernel)(*[value.to("musa") for value in inputs])
    _assert_bits(actual, _reference(dtype, inputs))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("non_predicated", [False, True])
@tilelang.testing.requires_musa
def test_lowp_fma4_predicated_store(dtype, enabled, non_predicated):
    @T.prim_func
    def kernel(
        a: T.Tensor((512,), dtype), b: T.Tensor((512,), dtype), c: T.Tensor((512,), dtype), out: T.Tensor((512,), dtype), flag: T.int32
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 4, 1, 4)
            if flag != 0 and tx % 2 == 0:
                out[idx] = T.fma4(a[idx], b[idx], c[idx])

    configs = {
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: non_predicated,
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
    }
    inputs = _inputs(dtype, 512)
    actual = torch.full((512,), -17, device="musa", dtype=getattr(torch, dtype))
    _compile(kernel, outputs=(), configs=configs)(*[value.to("musa") for value in inputs], actual, int(enabled))
    expected = torch.full((512,), -17, dtype=getattr(torch, dtype))
    if enabled:
        values = _reference(dtype, inputs).reshape(-1, 4)
        expected.reshape(-1, 4)[::2] = values[::2]
    _assert_bits(actual, expected)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", ["result", "mixed", "svs", "width", "arity"])
@tilelang.testing.requires_musa
def test_lowp_fma4_invalid_ir(dtype, kind):
    raw_op = tirx.op.Op.get("tl.musa.fma4")

    @T.prim_func
    def kernel(a: T.Tensor((512,), dtype), out: T.Tensor((512,), dtype)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 4, 1, 4)
            if kind == "result":
                out[idx] = T.cast(T.call_intrin("float32x4", raw_op, a[idx], a[idx], a[idx]), dtype + "x4")
            elif kind == "mixed":
                out[idx] = T.call_intrin(dtype + "x4", raw_op, T.cast(a[idx], "float32x4"), a[idx], a[idx])
            elif kind == "svs":
                out[idx] = T.call_intrin(dtype + "x4", raw_op, a[0], a[idx], a[0])
            elif kind == "width":
                idx2 = T.Ramp(T.get_thread_binding() * 4, 1, 2)
                out[idx2] = T.call_intrin(dtype + "x2", raw_op, a[idx2], a[idx2], a[idx2])
            else:
                out[idx] = T.call_intrin(dtype + "x4", raw_op, a[idx], a[idx])

    with pytest.raises(tvm.error.InternalError):
        tilelang.lower(kernel, target={"kind": "musa"}, enable_device_compile=False)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", ["svs", "mixed", "fp32_accum", "x2", "x8"])
@tilelang.testing.requires_musa
def test_lowp_fma4_invalid_frontend(dtype, kind):
    packed = dtype + "x4"
    types = {
        "svs": (dtype, packed, dtype),
        "mixed": (packed, "bfloat16x4" if dtype == "float16" else "float16x4", packed),
        "fp32_accum": (packed, packed, "float32x4"),
        "x2": (dtype + "x2",) * 3,
        "x8": (dtype + "x8",) * 3,
    }[kind]
    with pytest.raises(ValueError, match="MUSA T.fma4 supports"):
        T.fma4(*[tirx.Var(label, ty) for label, ty in zip("abc", types)])


@pytest.mark.parametrize("dtype", _DTYPES)
@tilelang.testing.requires_musa
def test_lowp_fma4_no_auto_contraction(dtype, monkeypatch):
    @T.prim_func
    def kernel(a: T.Tensor((512,), dtype), b: T.Tensor((512,), dtype), c: T.Tensor((512,), dtype), out: T.Tensor((2, 512), dtype)):
        with T.Kernel(1, threads=128):
            base = T.get_thread_binding() * 4
            idx = T.Ramp(base, 1, 4)
            out[0, idx] = a[idx] * b[idx] + c[idx]
            T.import_source(_sdk_reference(dtype, ordinary=True))
            T.call_extern("handle", "lowp_fma4_sdk", a.data, b.data, c.data, out.data, base, 1, 512)

    monkeypatch.setenv("TVM_MUSA_FLAGS", os.environ.get("TVM_MUSA_FLAGS", "") + " -ffp-contract=off")
    compiled = _compile(kernel)
    assert "tl::fma4" not in compiled.get_kernel_source() and "tl::fma2" not in compiled.get_kernel_source()
    # Do not impose CPU two-rounding semantics on existing SDK helpers:
    # MTCC may fuse their internals independently of TileLang codegen.
    actual = compiled(*[value.to("musa") for value in _inputs(dtype, 512, "cancellation")])
    _assert_bits(actual[0], actual[1])


@pytest.mark.parametrize("dtype", _DTYPES)
@tilelang.testing.requires_musa
def test_lowp_fma4_unused_result(dtype):
    @T.prim_func
    def kernel(a: T.Tensor((512,), dtype), out: T.Tensor((512,), dtype)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 4, 1, 4)
            T.evaluate(T.fma4(a[idx], a[idx], a[idx]))
            out[idx] = a[idx]

    source = tilelang.lower(kernel, target={"kind": "musa"}, enable_device_compile=False).kernel_source
    assert "tl::fma4" not in source


@pytest.mark.parametrize("dtype", _DTYPES)
@tilelang.testing.requires_musa
def test_lowp_fma4_broadcast(dtype):
    @T.prim_func
    def kernel(a: T.Tensor((512,), dtype), out: T.Tensor((512,), dtype)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 4, 1, 4)
            out[idx] = T.fma4(a[idx], T.Broadcast(T.cast(0.5, dtype), 4), T.Broadcast(T.cast(-1, dtype), 4))

    inputs = _inputs(dtype, 512)[0]
    compiled = _compile(kernel, outputs=(1,))
    _check_source(compiled.get_kernel_source(), dtype)
    expected = _reference(dtype, [inputs, torch.full_like(inputs, 0.5), torch.full_like(inputs, -1)])
    _assert_bits(compiled(inputs.to("musa")), expected)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("sign", [-1, 1])
@tilelang.testing.requires_musa
def test_lowp_fma4_rounding(dtype, sign):
    epsilon = 2**-10 if dtype == "float16" else 2**-7
    torch_dtype = getattr(torch, dtype)
    inputs = [torch.full((512,), value, dtype=torch_dtype) for value in (sign * (1 + epsilon), 1, sign * 0.75 * epsilon)]
    actual = _compile(_kernel(dtype))(*[value.to("musa") for value in inputs])[0]
    rtz = dtype == "float16" and torch.musa.get_device_capability() >= (3, 1)
    expected = torch.full((512,), sign * (1 + (1 if rtz else 2) * epsilon), dtype=torch_dtype)
    _assert_bits(actual, expected)
