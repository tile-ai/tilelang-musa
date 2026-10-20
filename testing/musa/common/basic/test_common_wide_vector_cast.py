"""Raw vector casts, compared bit-for-bit with independent SDK conversions."""

import ctypes
import itertools

import pytest
import torch

import tilelang.testing
from tilelang import tvm
from tvm import tirx


_WIDTHS = {
    "float32": (2, 4, 6, 8),
    "float16": (2, 4, 6, 8, 12, 16),
    "bfloat16": (2, 4, 6, 8, 12, 16),
    "float8_e4m3fn": (2, 4, 8, 16, 32),
    "float8_e5m2": (2, 4, 8, 16, 32),
    "float8_e8m0fnu": (2, 4, 8, 16, 32),
}
_CASES = [(src, dst, lanes) for src, dst in itertools.permutations(_WIDTHS, 2) for lanes in _WIDTHS[src] if lanes in _WIDTHS[dst]]
_SDK_TYPES = {
    "float32": "float",
    "float16": "__half",
    "bfloat16": "__mt_bfloat16",
    "float8_e4m3fn": "__mt_fp8_e4m3",
    "float8_e5m2": "__mt_fp8_e5m2",
    "float8_e8m0fnu": "__mt_fp8_e8m0",
}


def _function(src_dtype, dst_dtype, lanes):
    a = tirx.decl_buffer((lanes,), src_dtype, name="a")
    out = tirx.decl_buffer((lanes * 2,), dst_dtype, name="out")
    src = tirx.Var("src", src_dtype + "x" + str(lanes))
    result = tirx.Var("result", dst_dtype + "x" + str(lanes))
    body = tirx.SeqStmt(
        [
            tirx.Bind(src, tirx.BufferLoad(a, [tirx.Ramp(0, 1, lanes)])),
            tirx.Bind(result, tirx.Cast(result.dtype, src)),
            *[tirx.BufferStore(out, tirx.Shuffle([result], [i]), [i]) for i in range(lanes)],
            tirx.Evaluate(tirx.call_extern("handle", "wide_cast_sdk_reference", a.data, out.data)),
        ]
    )
    # Compare the matching public SDK path, not TileLang helpers or a second
    # cast lowered by the code under test. E8M0 scalar and packed conversions
    # have different special-value behavior; do not patch the SDK semantics.
    conversion = f"out[i] = static_cast<{_SDK_TYPES[dst_dtype]}>(static_cast<float>(a[i]));"
    step = 1
    if src_dtype == "float8_e8m0fnu" and dst_dtype == "float16":
        conversion = "out[i] = static_cast<__half>(a[i]);"
    elif src_dtype == "float8_e8m0fnu" and dst_dtype in ("float32", "bfloat16"):
        step = 2 if lanes == 2 else 4
        conversion = f"auto value = static_cast<float{step}>(*reinterpret_cast<const __mt_fp8x{step}_e8m0 *>(a + i));"
        for lane, field in enumerate("xyzw"[:step]):
            conversion += f"out[i + {lane}] = static_cast<{_SDK_TYPES[dst_dtype]}>(value.{field});"
        if dst_dtype == "bfloat16" and step == 2:
            conversion = """
auto value = static_cast<float2>(*reinterpret_cast<const __mt_fp8x2_e8m0 *>(a + i));
auto pair = __float22bfloat162_rn(value);
out[i] = pair.x; out[i + 1] = pair.y;
"""
    reference = f"""
#include <musa_fp16.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
__device__ __forceinline__ void wide_cast_sdk_reference(const void *ap, void *op) {{
  auto a = static_cast<const {_SDK_TYPES[src_dtype]} *>(ap);
  auto out = static_cast<{_SDK_TYPES[dst_dtype]} *>(op) + {lanes};
  for (int i = 0; i < {lanes}; i += {step}) {{
    {conversion}
  }}
}}
"""
    body = tirx.AttrStmt(tirx.const(0, "int32"), "pragma_import_c", tirx.StringImm(reference), body)
    func = tirx.PrimFunc([a.data, out.data], body)
    return func.with_attr("global_symbol", "wide_cast").with_attr("calling_conv", 2)


def _build(src, dst, lanes):
    major, minor = torch.musa.get_device_capability()
    target = tvm.target.Target({"kind": "musa", "arch": f"mp_{major}{minor}"})
    return tvm.ffi.get_global_func("target.build.musa")(
        tvm.IRModule({"wide_cast": _function(src, dst, lanes)}),
        target,
    )


def _inputs(dtype, lanes):
    if dtype.startswith("float8"):
        # Exhaust the byte encoding space, including NaNs and special values.
        raw = torch.arange(256, dtype=torch.int16).to(torch.uint8)
        for offset in range(0, 256, lanes):
            yield raw.roll(-offset)[:lanes].clone()
        return
    torch_dtype = getattr(torch, dtype)
    values = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        1.0625,
        1.1875,
        0.5,
        448.0,
        2**-24,
        -(2**-24),
        2**-14,
        2**-126,
        65504.0,
        -65504.0,
        float("inf"),
        -float("inf"),
        float("nan"),
        1.00048828125,
        1.00390625,
    ]
    # Rotate so even the narrow regression cases see every special input.
    for offset in range(0, len(values), lanes):
        rotated = values[offset:] + values[:offset]
        yield torch.tensor((rotated * 2)[:lanes], dtype=torch.float32).to(torch_dtype)


@pytest.mark.parametrize("src,dst,lanes", _CASES)
@tilelang.testing.requires_musa
def test_wide_vector_cast_sdk_bits(src, dst, lanes):
    module = _build(src, dst, lanes)
    source = module.inspect_source("musa")
    assert "mute::" not in source and "mutlass::" not in source
    itemsize = tvm.DataType(dst).bits // 8
    for values in _inputs(src, lanes):
        device_input = values.to("musa")
        output = torch.empty(2 * lanes * itemsize, dtype=torch.uint8, device="musa")
        module["wide_cast"](ctypes.c_void_p(device_input.data_ptr()), ctypes.c_void_p(output.data_ptr()))
        torch.musa.synchronize()
        actual, reference = output.cpu().reshape(2, -1)
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)


@pytest.mark.parametrize("src,dst", [("float32", "float8_e4m3fn"), ("float8_e5m2", "float32")])
@tilelang.testing.requires_musa
def test_wide_cast_keeps_unsupported_raw_fp32_widths(src, dst):
    with pytest.raises(tvm.error.InternalError, match="Cannot convert type float32x16"):
        _build(src, dst, 16)
