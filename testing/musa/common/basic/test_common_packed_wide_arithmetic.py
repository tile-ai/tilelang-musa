"""Native packed arithmetic, scalar sources, composition and mutable inputs."""

import ctypes
import operator

import pytest
import torch

import tilelang.testing
from tilelang import tvm
from tvm import tirx
from testing.musa.common.basic.packed_math_utils import sdk_math


_OPS = {"add": operator.add, "sub": operator.sub, "mul": operator.mul}
_WIDTHS = {"float32": (2, 4, 6, 8), "float16": (2, 4, 6, 8, 12, 16), "bfloat16": (2, 4, 6, 8, 12, 16)}
_CASES = [(d, n, op, "vv") for d, ns in _WIDTHS.items() for n in ns for op in _OPS]
_CASES += [("float32", n, "mul", form) for n in _WIDTHS["float32"] for form in ("sv", "vs", "ss")]
_CASES += [(d, n, op, "vv") for d, ns in _WIDTHS.items() for n in ns for op in ("nested", "cancel")]


def _build(dtype, lanes, op, form, mutate=False):
    a, b = [tirx.decl_buffer((lanes,), dtype, name=name) for name in ("a", "b")]
    out = tirx.decl_buffer((lanes * 2,), dtype, name="out")
    av, bv, result = [tirx.Var(name, dtype + "x" + str(lanes)) for name in ("av", "bv", "result")]
    lhs = tirx.Broadcast(a[0], lanes) if form in ("sv", "ss") else av
    rhs = tirx.Broadcast(b[0], lanes) if form in ("vs", "ss") else bv

    def apply(lhs, rhs):
        if op == "nested":
            return (lhs + tirx.const(1.5, dtype)) * rhs - lhs
        if op == "cancel":
            return lhs * rhs + tirx.const(-1, dtype)
        return _OPS[op](lhs, rhs)

    body = tirx.SeqStmt(
        [
            tirx.Bind(av, tirx.BufferLoad(a, [tirx.Ramp(0, 1, lanes)])),
            tirx.Bind(bv, tirx.BufferLoad(b, [tirx.Ramp(0, 1, lanes)])),
            tirx.Bind(result, apply(lhs, rhs)),
            *[tirx.BufferStore(out, tirx.Shuffle([result], [i]), [i]) for i in range(lanes)],
            tirx.Evaluate(tirx.call_extern("handle", "packed_math_sdk", a.data, b.data, b.data, out.data, 0, 1, lanes)),
        ]
    )
    if mutate:
        # Avoid pre-binding the loads: both expressions must reload mutable
        # storage, rather than correctly reusing an immutable TIR vector Var.
        lhs = tirx.Broadcast(a[0], lanes) if form == "sv" else tirx.BufferLoad(a, [tirx.Ramp(0, 1, lanes)])
        rhs = tirx.Broadcast(b[0], lanes) if form == "vs" else tirx.BufferLoad(b, [tirx.Ramp(0, 1, lanes)])
        first = tirx.Var("first", result.dtype)
        body = tirx.SeqStmt(
            [
                tirx.Bind(first, apply(lhs, rhs)),
                *[tirx.BufferStore(out, tirx.Shuffle([first], [i]), [i]) for i in range(lanes)],
                *[tirx.BufferStore(b if form == "vs" else a, tirx.const(-3, dtype), [i]) for i in range(lanes)],
                tirx.Bind(result, apply(lhs, rhs)),
                *[tirx.BufferStore(out, tirx.Shuffle([result], [i]), [i + lanes]) for i in range(lanes)],
            ]
        )
    reference = sdk_math(dtype, lanes, op, form)
    body = tirx.AttrStmt(tirx.const(0, "int32"), "pragma_import_c", tirx.StringImm(reference), body)
    func = tirx.PrimFunc([a.data, b.data, out.data], body).with_attr("global_symbol", "packed").with_attr("calling_conv", 2)
    major, minor = torch.musa.get_device_capability()
    return tvm.ffi.get_global_func("target.build.musa")(
        tvm.IRModule({"packed": func}),
        tvm.target.Target({"kind": "musa", "arch": f"mp_{major}{minor}"}),
    )


def _inputs(dtype, lanes):
    bits = {
        "float16": [0, 0x8000, 0x7E11, 0xFE23, 0x7C00, 0xFC00, 1, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF],
        "bfloat16": [0, 0x8000, 0x7FC1, 0xFFC3, 0x7F80, 0xFF80, 1, 0x8001, 0x007F, 0x0080, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F],
        "float32": [
            0,
            0x80000000,
            0x7FC00123,
            0xFFC00456,
            0x7F800000,
            0xFF800000,
            1,
            0x80000001,
            0x007FFFFF,
            0x00800000,
            0x3F800000,
            0xBF800000,
            0x7F7FFFFF,
            0xFF7FFFFF,
        ],
    }[dtype]
    integer = torch.int32 if dtype == "float32" else torch.int16
    raw = torch.tensor(bits, dtype=torch.int64).to(integer)
    for offset in range(0, len(bits), lanes):
        yield [raw.roll(offset + shift).repeat(2)[:lanes].view(getattr(torch, dtype)) for shift in (0, 1)]
    epsilon = 2 ** -{"float16": 10, "bfloat16": 7, "float32": 23}[dtype]
    yield [torch.full((lanes,), value, dtype=getattr(torch, dtype)) for value in (1 + epsilon, 1 - epsilon)]
    rng = torch.Generator().manual_seed(20261020)
    yield [(torch.randn(lanes, generator=rng) * 2).to(getattr(torch, dtype)) for _ in range(2)]


@pytest.mark.parametrize("dtype,lanes,op,form", _CASES)
@tilelang.testing.requires_musa
def test_packed_wide_arithmetic_matches_sdk(dtype, lanes, op, form):
    module = _build(dtype, lanes, op, form)
    source = module.inspect_source("musa")
    width = 2 if lanes in (2, 6) else 4
    for operation in _OPS if op == "nested" else ("mul", "add") if op == "cancel" else (op,):
        assert "tl::" + operation + str(width) in source
    assert "tl::fma" not in source
    for inputs in _inputs(dtype, lanes):
        a, b = [v.to("musa") for v in inputs]
        out = torch.empty((2, lanes), dtype=getattr(torch, dtype), device="musa")
        module["packed"](*[ctypes.c_void_p(v.data_ptr()) for v in (a, b, out)])
        torch.musa.synchronize()
        bits = out.cpu().view(torch.uint8).reshape(2, -1)
        torch.testing.assert_close(bits[0], bits[1], atol=0, rtol=0)


@pytest.mark.parametrize("dtype,lanes", [(d, n) for d in _WIDTHS for n in (2, 8)] + [("float16", 16), ("bfloat16", 16)])
@tilelang.testing.requires_musa
def test_packed_mutable_operands_are_reloaded(dtype, lanes):
    forms = ("vv", "sv", "vs") if dtype == "float32" else ("vv",)
    for form in forms:
        module = _build(dtype, lanes, "mul", form, mutate=True)
        a = torch.full((lanes,), 5, dtype=getattr(torch, dtype), device="musa")
        b = torch.full_like(a, 2)
        out = torch.empty((2, lanes), dtype=a.dtype, device="musa")
        module["packed"](*[ctypes.c_void_p(v.data_ptr()) for v in (a, b, out)])
        torch.musa.synchronize()
        torch.testing.assert_close(out[0].cpu(), torch.full((lanes,), 10, dtype=a.dtype), atol=0, rtol=0)
        expected = -15 if form == "vs" else -6
        torch.testing.assert_close(out[1].cpu(), torch.full((lanes,), expected, dtype=a.dtype), atol=0, rtol=0)
