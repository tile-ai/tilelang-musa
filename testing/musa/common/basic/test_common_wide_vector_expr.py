"""Wide MUSA expressions tested without vector-width legalization masking gaps."""

import ctypes

import pytest
import torch

import tilelang
import tilelang.testing
from tilelang import tvm
from tvm import tirx


# Actual raw codegen representations in develop, not nominal loop widths that
# its legalizer splits before codegen. Narrower widths remain regression cases.
_MATRIX = (
    [(dtype, lanes) for dtype in ("float16", "bfloat16") for lanes in (6, 8, 12, 16)]
    + [("float32", lanes) for lanes in (6, 8)]
    + [(dtype, lanes) for dtype in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu") for lanes in (2, 4, 8, 16, 32)]
    + [(dtype, 32) for dtype in ("int8", "uint8")]
    + [("int32", lanes) for lanes in (16, 32)]
)
_TORCH_DTYPES = {"float8_e8m0fnu": torch.uint8}


def _extract(value, lane):
    return tirx.Shuffle([value], [lane])


def _function(dtype, lanes, operation):
    a = tirx.decl_buffer((lanes,), dtype, name="a")
    b = tirx.decl_buffer((lanes,), dtype, name="b")
    out = tirx.decl_buffer((lanes,), dtype, name="out")
    scalar_flag = tirx.Var("flag", "int32")
    va = tirx.Var("va", dtype + "x" + str(lanes))
    vb = tirx.Var("vb", va.dtype)
    result = tirx.Var("result", va.dtype)
    if operation == "broadcast":
        expr = tirx.Broadcast(a[0], lanes)
    elif operation == "reverse":
        expr = tirx.Shuffle([va], list(reversed(range(lanes))))
    elif operation == "concat":
        expr = tirx.Shuffle([va, vb], [i if i % 2 == 0 else lanes + i for i in range(lanes)])
    elif operation == "select":
        expr = tirx.Select(scalar_flag != 0, va, vb)
    elif operation == "vector_select":
        condition = tirx.And(va > vb, tirx.Broadcast(scalar_flag != 0, lanes))
        expr = tirx.Select(condition, va, vb)
    elif operation == "mask_select":
        condition = tirx.Shuffle([scalar_flag == i % 2 for i in range(lanes)], list(range(lanes)))
        expr = tirx.Select(condition, va, vb)
    elif operation == "narrow_shuffle":
        width = min(lanes, 4)
        narrow = tirx.Shuffle([va], [lanes - 1, 0, lanes // 2, 1][:width])
        expr = tirx.Shuffle([narrow] * ((lanes + width - 1) // width), [i % width for i in range(lanes)])
    elif operation == "construct":
        expr = tirx.Shuffle([a[i] for i in range(lanes)], list(range(lanes)))
    elif operation == "arithmetic":
        expr = va + vb
    elif operation == "ramp":
        expr = tirx.Ramp(a[0], tirx.const(3, dtype), lanes)
    else:
        raise ValueError(operation)
    stores = tirx.SeqStmt([tirx.BufferStore(out, _extract(result, i), [i]) for i in range(lanes)])
    body = tirx.SeqStmt(
        [
            tirx.Bind(va, tirx.BufferLoad(a, [tirx.Ramp(0, 1, lanes)])),
            tirx.Bind(vb, tirx.BufferLoad(b, [tirx.Ramp(0, 1, lanes)])),
            tirx.Bind(result, expr),
            stores,
        ]
    )
    # No pipeline: raw vector nodes must reach MUSA codegen unchanged. A single
    # device thread writes scalar outputs; no new vector-memory policy is used.
    func = tirx.PrimFunc([a.data, b.data, out.data, scalar_flag], body)
    return func.with_attr("global_symbol", "wide_expr").with_attr("calling_conv", 2)


def _build(func):
    major, minor = torch.musa.get_device_capability()
    target = tvm.target.Target({"kind": "musa", "arch": f"mp_{major}{minor}"})
    return tvm.ffi.get_global_func("target.build.musa")(tvm.IRModule({"wide_expr": func}), target)


def _data(dtype, lanes, special=False):
    torch_dtype = _TORCH_DTYPES.get(dtype, getattr(torch, dtype, None))
    if dtype.startswith("float8"):
        values = [0, 0x80, 0x38, 0xB8, 1, 0x81, 0x7E, 0xFE, 0x7F, 0xFF, 0x40, 0x20, 0x7C]
        raw = torch.tensor(values, dtype=torch.uint8).repeat(3)[:lanes]
        return raw if dtype == "float8_e8m0fnu" else raw.view(torch_dtype)
    if special and dtype in ("float16", "bfloat16", "float32"):
        bits = {
            "float16": [0, 0x8000, 0x7E13, 0xFE26, 0x7C01, 0x7C00, 0xFC00, 1, 0x8001, 0x7BFF, 0xFBFF],
            "bfloat16": [0, 0x8000, 0x7FC3, 0xFFC6, 0x7F81, 0x7F80, 0xFF80, 1, 0x8001, 0x7F7F, 0xFF7F],
            "float32": [0, 0x80000000, 0x7FC00123, 0xFFC00456, 0x7F800001, 0x7F800000, 0xFF800000, 1],
        }[dtype]
        integer = torch.int32 if dtype == "float32" else torch.int16
        return torch.tensor(bits, dtype=torch.int64).to(integer).repeat(4)[:lanes].view(torch_dtype)
    if dtype == "int32":
        return torch.tensor([-(2**31), 2**31 - 1, -17, 0, 1, 0x12345678, -0x12345678, 257] * 4, dtype=torch_dtype)[:lanes]
    return (torch.arange(lanes, dtype=torch.int32) * 7 - 97).to(torch_dtype)


def _bits(value):
    return value.cpu().contiguous().view(torch.uint8)


def _run(module, a, b, flag):
    device_a, device_b = a.to("musa"), b.to("musa")
    out = torch.empty_like(device_a)
    module["wide_expr"](*[ctypes.c_void_p(value.data_ptr()) for value in (device_a, device_b, out)], flag)
    torch.musa.synchronize()
    return out


@pytest.mark.parametrize("dtype,lanes", _MATRIX)
@pytest.mark.parametrize("operation", ["broadcast", "reverse", "concat", "select", "construct", "mask_select", "narrow_shuffle"])
@tilelang.testing.requires_musa
def test_wide_vector_expressions(dtype, lanes, operation):
    module = _build(_function(dtype, lanes, operation))
    source = module.inspect_source("musa")
    assert source.count("#include <tl_templates/musa/common/vector.h>") == 1
    assert "mute::" not in source and "mutlass::" not in source
    a = _data(dtype, lanes, special=True)
    b = a.roll(3)
    for flag in (0, 1) if operation in ("select", "mask_select") else (1,):
        actual = _run(module, a, b, flag)
        expected = {
            "broadcast": _bits(a[:1]).repeat(lanes),
            "reverse": _bits(a).reshape(lanes, -1).flip(0).flatten(),
            "concat": torch.stack(
                [_bits(a).reshape(lanes, -1)[i] if i % 2 == 0 else _bits(b).reshape(lanes, -1)[i] for i in range(lanes)]
            ).flatten(),
            "select": _bits(a if flag else b),
            "construct": _bits(a),
            "mask_select": torch.stack([_bits(a if flag == i % 2 else b).reshape(lanes, -1)[i] for i in range(lanes)]).flatten(),
            "narrow_shuffle": _bits(a)
            .reshape(lanes, -1)[[[lanes - 1, 0, lanes // 2, 1][i % min(lanes, 4)] for i in range(lanes)]]
            .flatten(),
        }[operation]
        torch.testing.assert_close(_bits(actual), expected, atol=0, rtol=0)
    if operation == "broadcast":
        # Exercise every input bit pattern, including signed zero,
        # subnormals, infinities, and NaN payloads, in the constructor.
        for lane in range(lanes):
            shifted = a.roll(lane)
            actual = _run(module, shifted, b, 1)
            torch.testing.assert_close(_bits(actual), _bits(shifted[:1]).repeat(lanes), atol=0, rtol=0)


@pytest.mark.parametrize("lanes", [16, 32])
@tilelang.testing.requires_musa
def test_wide_int32_ramp(lanes):
    module = _build(_function("int32", lanes, "ramp"))
    a = torch.arange(lanes, dtype=torch.int32) - 100
    actual = _run(module, a, a, 0)
    torch.testing.assert_close(actual.cpu(), a[0] + 3 * torch.arange(lanes, dtype=torch.int32), atol=0, rtol=0)


@pytest.mark.parametrize(
    "dtype,lanes",
    [(dtype, lanes) for dtype in ("float16", "bfloat16") for lanes in (6, 8, 12, 16)]
    + [("float32", 6), ("float32", 8), ("int32", 16), ("int32", 32), ("int8", 32), ("uint8", 32)],
)
@tilelang.testing.requires_musa
def test_wide_vector_arithmetic_lane_access(dtype, lanes):
    a = torch.arange(lanes).to(getattr(torch, dtype))
    b = torch.full_like(a, 3)
    actual = _run(_build(_function(dtype, lanes, "arithmetic")), a, b, 0)
    torch.testing.assert_close(actual.cpu(), a + b, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int32"])
@pytest.mark.parametrize("lanes", [2, 4])
@tilelang.testing.requires_musa
def test_narrow_vector_select_regression(dtype, lanes):
    module = _build(_function(dtype, lanes, "select"))
    a = _data(dtype, lanes, special=True)
    b = a.roll(1)
    for flag in (0, 1):
        actual = _run(module, a, b, flag)
        torch.testing.assert_close(_bits(actual), _bits(a if flag else b), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int32"])
@pytest.mark.parametrize("lanes", [2, 4])
@tilelang.testing.requires_musa
def test_vector_predicate_select_regression(dtype, lanes):
    a = torch.arange(lanes).to(getattr(torch, dtype))
    b = a.flip(0)
    module = _build(_function(dtype, lanes, "vector_select"))
    for flag in (0, 1):
        actual = _run(module, a, b, flag)
        torch.testing.assert_close(actual.cpu(), torch.maximum(a, b) if flag else b, atol=0, rtol=0)


@pytest.mark.parametrize("dtype,lanes", [(dtype, lanes) for dtype, lanes in _MATRIX if not dtype.startswith("float8")])
@tilelang.testing.requires_musa
def test_wide_vector_predicate_select(dtype, lanes):
    a = torch.arange(lanes).to(getattr(torch, dtype))
    b = a.flip(0)
    module = _build(_function(dtype, lanes, "vector_select"))
    for flag in (0, 1):
        actual = _run(module, a, b, flag)
        torch.testing.assert_close(actual.cpu(), torch.maximum(a, b) if flag else b, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", ["float32x16", "float32x32", "float16x32", "bfloat16x32", "uint32x16", "uint32x32"])
@tilelang.testing.requires_musa
def test_wide_vector_does_not_add_unsupported_raw_types(dtype):
    # A typed buffer reference forces PrintType, rather than undefined-var or
    # dead-code behavior being mistaken for a dtype rejection.
    buffer = tirx.decl_buffer((1,), dtype, name="out")
    element, lanes = dtype.split("x")
    func = tirx.PrimFunc([buffer.data], tirx.BufferStore(buffer, tirx.Broadcast(tirx.const(0, element), int(lanes)), [0]))
    func = func.with_attr("global_symbol", "wide_expr").with_attr("calling_conv", 2)
    with pytest.raises(tvm.error.InternalError):
        _build(func)


@pytest.mark.parametrize("lanes", [6, 8, 12, 16, 32])
@tilelang.testing.requires_musa
def test_wide_predicate_bool_buffer_storage(lanes):
    a = torch.arange(lanes) % 3 == 0
    b = ~a
    module = _build(_function("bool", lanes, "reverse"))
    actual = _run(module, a, b, 0)
    torch.testing.assert_close(actual.cpu(), a.flip(0), atol=0, rtol=0)
