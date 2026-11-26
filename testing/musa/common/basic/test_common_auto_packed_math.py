import operator
import os
import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tvm import tirx
from testing.musa.common.basic.packed_math_utils import sdk_math


_DTYPES = ("float16", "bfloat16", "float32")
_OPS = {"add": operator.add, "sub": operator.sub, "mul": operator.mul}
_TARGET = {"kind": "musa"}
_PACKED_WIDTHS = {"float16": (2, 4, 8, 12, 16), "bfloat16": (2, 4, 8, 12, 16), "float32": (2, 4, 6, 8)}


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "dtype,lanes,subtract,scalar_operands",
    [(dtype, lanes, False, (False, False, False)) for dtype in _DTYPES for lanes in (2, 4)]
    + [
        ("float32", 4, True, flags)
        for flags in [(False, False, False), (True, False, True), (False, True, True), (True, True, False), (False, True, False)]
    ],
    ids=[f"{dtype}x{lanes}-add-vvv" for dtype in _DTYPES for lanes in (2, 4)]
    + [f"float32x4-sub-{form}" for form in ("vvv", "svs", "vss", "ssv", "vsv")],
)
def test_parallel_multiply_add_subtract(dtype, lanes, subtract, scalar_operands):
    a_scalar, b_scalar, c_scalar = scalar_operands

    @T.prim_func
    def kernel(
        A: T.Tensor((128, 1 if a_scalar else lanes), dtype),
        B: T.Tensor((128, 1 if b_scalar else lanes), dtype),
        C: T.Tensor((128, 1 if c_scalar else lanes), dtype),
        D: T.Tensor((128, lanes), dtype),
    ):
        with T.Kernel(1, 1, threads=128):
            for i, v in T.Parallel(128, lanes):
                product = A[i, 0 if a_scalar else v] * B[i, 0 if b_scalar else v]
                if subtract:
                    D[i, v] = product - C[i, 0 if c_scalar else v]
                else:
                    D[i, v] = product + C[i, 0 if c_scalar else v]

    compiled = _compile(kernel, out_idx=(3,))
    source = compiled.get_kernel_source()
    assert "tl::fma" not in source
    _check_packed_source(source, "sub" if subtract else "add")
    if not (a_scalar and b_scalar):
        _check_packed_source(source, "mul")
    generator = torch.Generator().manual_seed(2333)
    values = [torch.randn((128, 1 if scalar else lanes), generator=generator).to(getattr(torch, dtype)) for scalar in scalar_operands]
    a, b, c = [value.double() for value in values]
    expected = (a * b - c if subtract else a * b + c).to(values[0].dtype)
    actual = compiled(*[value.to("musa") for value in values]).cpu()
    if dtype == "float32":
        torch.testing.assert_close(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-1)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype,lanes", [("float16", 4), ("bfloat16", 4), ("float32", 4), ("float32", 8)])
@pytest.mark.parametrize("name", ["min", "max"])
def test_ordinary_vector_min_max_values(dtype, lanes, name):
    operation = getattr(T, name)

    @T.prim_func
    def kernel(A: T.Tensor((128, lanes), dtype), B: T.Tensor((128, lanes), dtype), C: T.Tensor((128, lanes), dtype)):
        with T.Kernel(1, 1, threads=128):
            if lanes == 8:
                tx = T.get_thread_binding()
                index = T.Ramp(0, 1, lanes)
                C[tx, index] = operation(A[tx, index], B[tx, index])
            else:
                for i, v in T.Parallel(128, lanes):
                    C[i, v] = operation(A[i, v], B[i, v])

    compiled = _compile(kernel)
    source = compiled.get_kernel_source()
    assert all(f"tl::{name}{width}(" not in source for width in (2, 4, 8))
    a, b = [value.reshape(128, lanes) for value in _inputs(dtype, 128 * lanes)]
    expected = (torch.minimum if name == "min" else torch.maximum)(a, b)
    torch.testing.assert_close(compiled(a.to("musa"), b.to("musa")).cpu(), expected, atol=0, rtol=0)


def _lower(func):
    target = tvm.target.Target(_TARGET)
    with target:
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _compile(func, out_idx=(2,), configs=None):
    return tilelang.compile(func, out_idx=list(out_idx), target=_TARGET, execution_backend="tvm_ffi", pass_configs=configs or {})


def _kernel(name, dtype, form="ramp", lanes=2, blocks=1, threads=128):
    size = blocks * threads * lanes
    shape = (blocks * threads, lanes) if form == "matrix" else (size,)
    apply = _OPS[name]
    coalesced_width = tirx.IntImm("int32", lanes)

    @T.prim_func
    def kernel(a: T.Tensor(shape, dtype), b: T.Tensor(shape, dtype), out: T.Tensor(shape, dtype)):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = T.get_thread_binding()
            if form == "ramp":
                idx = T.Ramp((bx * threads + tx) * lanes, 1, lanes)
                out[idx] = apply(a[idx], b[idx])
            elif form == "vectorized":
                for j in T.vectorized(lanes):
                    idx = (bx * threads + tx) * lanes + j
                    out[idx] = apply(a[idx], b[idx])
            elif form == "matrix":
                for row, col in T.Parallel(threads, lanes):
                    index = bx * threads + row
                    out[index, col] = apply(a[index, col], b[index, col])
            else:
                for j in T.Parallel(threads * lanes, coalesced_width=coalesced_width):
                    idx = bx * threads * lanes + j
                    out[idx] = apply(a[idx], b[idx])

    return kernel


def _inputs(dtype, size=256):
    generator = torch.Generator().manual_seed(20261019)
    return [(torch.randn(size, generator=generator) * 2).to(getattr(torch, dtype)) for _ in range(2)]


def _assert_bits(actual, expected):
    integer = torch.int32 if expected.dtype == torch.float32 else torch.int16
    torch.testing.assert_close(actual.cpu().contiguous().view(integer), expected.cpu().contiguous().view(integer), atol=0, rtol=0)


def _packed_calls(source, name):
    return len(re.findall(r"tl::" + name + r"[24](?:<[^>]+>)?\(", source))


def _check_packed_source(source, name):
    assert source.count("#include <tl_templates/musa/common/math.h>") == 1
    assert _packed_calls(source, name) > 0
    assert "tl::fma2(" not in source
    assert "__syncthreads" not in source
    assert "tl::sync_warp" not in source


@pytest.mark.parametrize(
    "dtype,lanes,name,form",
    [
        pytest.param(dtype, lanes, name, form, id=f"{form}-{lanes}-{name}-{dtype}")
        for form in ("ramp", "vectorized", "parallel", "matrix")
        for dtype, widths in _PACKED_WIDTHS.items()
        for lanes in widths
        if form != "matrix" or lanes in (2, 4)
        for name in _OPS
    ],
)
@tilelang.testing.requires_musa
def test_auto_packed_codegen_and_values(dtype, name, lanes, form):
    func = _kernel(name, dtype, form, lanes=lanes)
    source = _lower(func)
    assert "\x00" not in source
    _check_packed_source(source, name)
    calls = _packed_calls(source, name)
    if form == "ramp":
        assert calls == lanes // (2 if lanes in (2, 6) else 4)
    elif form != "matrix":
        # Existing vectorization may keep a loop over smaller vectors, e.g.
        # two float32x4 iterations for vectorized(8). Do not change that policy.
        assert 1 <= calls <= lanes // 2
    # Matrix loops can coalesce adjacent rows; their inner dimension does not
    # constrain the automatically chosen per-thread width. Ramp cases above
    # separately verify the exact native chunk widths.
    a, b = _inputs(dtype, size=128 * lanes)
    if form == "matrix":
        a, b = a.reshape(128, lanes), b.reshape(128, lanes)
    actual = _compile(func)(a.to("musa"), b.to("musa"))
    expected = _OPS[name](a.double(), b.double()).to(a.dtype)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("lanes", [2, 4, 8])
@pytest.mark.parametrize("blocks,threads", [(1, 32), (3, 128)])
@tilelang.testing.requires_musa
def test_auto_packed_multiple_blocks(dtype, lanes, blocks, threads):
    size = blocks * threads * lanes
    a, b = _inputs(dtype, size)
    func = _kernel("add", dtype, lanes=lanes, blocks=blocks, threads=threads)
    _check_packed_source(_lower(func), "add")
    _assert_bits(_compile(func)(a.to("musa"), b.to("musa")), (a.double() + b.double()).to(a.dtype))


def _special_inputs(dtype, size=256):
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
    width = 32 if dtype == "float32" else 16
    raw = torch.tensor([v if v < 1 << (width - 1) else v - (1 << width) for v in bits], dtype=getattr(torch, "int" + str(width)))
    return [raw.roll(shift).repeat((size + len(raw) - 1) // len(raw))[:size].view(getattr(torch, dtype)) for shift in (0, 1)]


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("lanes", [2, 4, 8])
@tilelang.testing.requires_musa
def test_auto_packed_special_bits_match_explicit(dtype, name, lanes):
    explicit = getattr(T, name + "2")
    size = 128 * lanes

    @T.prim_func
    def reference(a: T.Tensor((size,), dtype), b: T.Tensor((size,), dtype), out: T.Tensor((size,), dtype)):
        with T.Kernel(1, threads=128):
            for pair in T.serial(lanes // 2):
                idx = T.Ramp(T.get_thread_binding() * lanes + pair * 2, 1, 2)
                out[idx] = explicit(a[idx], b[idx])

    # Existing explicit-intrinsic tests independently compare these helpers
    # against the SDK. Here verify automatic mapping preserves the same bits.
    inputs = [v.to("musa") for v in _special_inputs(dtype, size)]
    _assert_bits(_compile(_kernel(name, dtype, lanes=lanes))(*inputs), _compile(reference)(*inputs))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("lanes", [1])
@pytest.mark.parametrize("name", _OPS)
@tilelang.testing.requires_musa
def test_auto_packed_leaves_other_widths_unchanged(dtype, lanes, name):
    func = _kernel(name, dtype, form="vectorized", lanes=lanes)
    source = _lower(func)
    assert "tl::" + name + "2(" not in source
    a, b = _inputs(dtype, size=128 * lanes)
    torch.testing.assert_close(
        _compile(func)(a.to("musa"), b.to("musa")).cpu(), _OPS[name](a.double(), b.double()).to(a.dtype), atol=0, rtol=0
    )


@pytest.mark.parametrize("dtype", ["int32", "float64"])
@pytest.mark.parametrize("name", _OPS)
@tilelang.testing.requires_musa
def test_auto_packed_leaves_other_dtypes_unchanged(dtype, name):
    func = _kernel(name, dtype)
    source = _lower(func)
    assert "tl::" + name + "2(" not in source
    a = torch.arange(256).to(getattr(torch, dtype))
    b = torch.full_like(a, 2)
    torch.testing.assert_close(_compile(func)(a.to("musa"), b.to("musa")).cpu(), _OPS[name](a, b), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", _DTYPES)
@tilelang.testing.requires_musa
def test_auto_packed_x2_broadcast_and_nested_arithmetic(dtype, monkeypatch):
    @T.prim_func
    def kernel(a: T.Tensor((256,), dtype), b: T.Tensor((256,), dtype), out: T.Tensor((256,), dtype)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 2, 1, 2)
            out[idx] = (a[idx] + T.cast(1.5, dtype)) * b[idx] - a[idx]

    source = _lower(kernel)
    for name in _OPS:
        _check_packed_source(source, name)
    a, b = _inputs(dtype)
    expected = (((a.double() + 1.5).to(a.dtype).double() * b.double()).to(a.dtype).double() - a.double()).to(a.dtype)
    # This backend's TVM FFI compiler reads TVM_MUSA_FLAGS, not the generic
    # device-compile-flags pass config. Scope the override to this test only.
    monkeypatch.setenv("TVM_MUSA_FLAGS", os.environ.get("TVM_MUSA_FLAGS", "") + " -ffp-contract=off")
    torch.testing.assert_close(_compile(kernel)(a.to("musa"), b.to("musa")).cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", _DTYPES)
@tilelang.testing.requires_musa
def test_auto_packed_x2_does_not_introduce_fma(dtype, monkeypatch):
    @T.prim_func
    def kernel(a: T.Tensor((256,), dtype), b: T.Tensor((256,), dtype), c: T.Tensor((256,), dtype), out: T.Tensor((256,), dtype)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 2, 1, 2)
            out[idx] = a[idx] * b[idx] + c[idx]

    @T.prim_func
    def reference(a: T.Tensor((256,), dtype), b: T.Tensor((256,), dtype), c: T.Tensor((256,), dtype), out: T.Tensor((256,), dtype)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 2, 1, 2)
            out[idx] = T.add2(T.mul2(a[idx], b[idx]), c[idx])

    source = _lower(kernel)
    _check_packed_source(source, "mul")
    _check_packed_source(source, "add")
    delta = 2 ** -{"float16": 10, "bfloat16": 7, "float32": 23}[dtype]
    a, b, c = [torch.full((256,), v, dtype=getattr(torch, dtype)) for v in (1 + delta, 1 - delta, -1)]
    monkeypatch.setenv("TVM_MUSA_FLAGS", os.environ.get("TVM_MUSA_FLAGS", "") + " -ffp-contract=off")
    expected = ((a.double() * b.double()).to(a.dtype).double() + c.double()).to(a.dtype)
    fused = (a.double() * b.double() + c.double()).to(a.dtype)
    assert not torch.equal(expected, fused)
    inputs = [v.to("musa") for v in (a, b, c)]
    actual = _compile(kernel, out_idx=(3,))(*inputs)
    _assert_bits(actual, _compile(reference, out_idx=(3,))(*inputs))
    # BF16 SDK builtins can still be combined by MTCC with contraction off.
    # Check the unchanged native composition, not a new software FP policy.
    if dtype != "bfloat16":
        _assert_bits(actual, expected)


@pytest.mark.parametrize("dtype", _DTYPES)
@tilelang.testing.requires_musa
def test_auto_packed_x2_leaves_div_min_max_unchanged(dtype):
    @T.prim_func
    def kernel(a: T.Tensor((256,), dtype), b: T.Tensor((256,), dtype), out: T.Tensor((3, 256), dtype)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 2, 1, 2)
            out[0, idx] = a[idx] / b[idx]
            out[1, idx] = T.max(a[idx], b[idx])
            out[2, idx] = T.min(a[idx], b[idx])

    source = _lower(kernel)
    for name in ("div2", "min2", "max2"):
        assert "tl::" + name + "(" not in source
    a, _ = _inputs(dtype)
    # Division is unchanged and need not be correctly rounded by MTCC.
    # Powers of two keep this boundary check exact without a new FP policy.
    b = torch.tensor([1, 2, 4, 8] * 64, dtype=getattr(torch, dtype))
    expected = torch.stack([(a.double() / b.double()).to(a.dtype), torch.maximum(a, b), torch.minimum(a, b)])
    torch.testing.assert_close(_compile(kernel)(a.to("musa"), b.to("musa")).cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("flag", [0, 1])
@tilelang.testing.requires_musa
def test_auto_packed_x2_predicated_store(dtype, flag):
    @T.prim_func
    def kernel(a: T.Tensor((256,), dtype), b: T.Tensor((256,), dtype), out: T.Tensor((256,), dtype), enabled: T.int32):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 2, 1, 2)
            if enabled != 0 and tx % 2 == 0:
                out[idx] = a[idx] + b[idx]

    _check_packed_source(_lower(kernel), "add")
    a, b = _inputs(dtype)
    actual = torch.full_like(a, -17, device="musa")
    configs = {tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True}
    _compile(kernel, out_idx=(), configs=configs)(a.to("musa"), b.to("musa"), actual, flag)
    expected = torch.full_like(a, -17)
    if flag:
        expected.reshape(128, 2)[::2] = (a.double() + b.double()).to(a.dtype).reshape(128, 2)[::2]
    _assert_bits(actual, expected)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("lanes", [4, 8])
@tilelang.testing.requires_musa
def test_auto_packed_wide_nested_arithmetic_and_broadcast(dtype, lanes):
    size = 128 * lanes

    @T.prim_func
    def kernel(a: T.Tensor((size,), dtype), b: T.Tensor((size,), dtype), out: T.Tensor((2, size), dtype)):
        with T.Kernel(1, threads=128):
            base = T.get_thread_binding() * lanes
            idx = T.Ramp(base, 1, lanes)
            out[0, idx] = (a[idx] + T.cast(1.5, dtype)) * b[idx] - a[idx]
            T.import_source(sdk_math(dtype, lanes, "nested"))
            T.call_extern("handle", "packed_math_sdk", a.data, b.data, b.data, out.data, base, 1, size)

    source = _lower(kernel)
    for name in _OPS:
        _check_packed_source(source, name)
        assert _packed_calls(source, name) == lanes // 4
    a, b = _inputs(dtype, size)
    actual = _compile(kernel)(a.to("musa"), b.to("musa"))
    _assert_bits(actual[0], actual[1])


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("lanes", [4, 8])
@tilelang.testing.requires_musa
def test_auto_packed_wide_scalar_broadcast_on_both_sides(dtype, lanes):
    size = 128 * lanes

    @T.prim_func
    def kernel(a: T.Tensor((size,), dtype), out: T.Tensor((6, size), dtype)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * lanes, 1, lanes)
            out[0, idx] = a[idx] + T.cast(1.5, dtype)
            out[1, idx] = T.cast(1.5, dtype) + a[idx]
            out[2, idx] = a[idx] - T.cast(1.5, dtype)
            out[3, idx] = T.cast(1.5, dtype) - a[idx]
            out[4, idx] = a[idx] * T.cast(1.5, dtype)
            out[5, idx] = T.cast(1.5, dtype) * a[idx]

    source = _lower(kernel)
    for name in _OPS:
        _check_packed_source(source, name)
    a, _ = _inputs(dtype, size)
    wide = a.double()
    expected = torch.stack([wide + 1.5, 1.5 + wide, wide - 1.5, 1.5 - wide, wide * 1.5, 1.5 * wide]).to(a.dtype)
    _assert_bits(_compile(kernel, out_idx=(1,))(a.to("musa")), expected)


@pytest.mark.parametrize("dtype,lanes", [("int32", 4), ("int32", 8), ("float64", 4)])
@pytest.mark.parametrize("name", _OPS)
@tilelang.testing.requires_musa
def test_auto_packed_wide_preserves_other_dtypes(dtype, lanes, name):
    func = _kernel(name, dtype, lanes=lanes)
    source = _lower(func)
    assert "tl::" + name + "2(" not in source
    a = torch.arange(128 * lanes).to(getattr(torch, dtype))
    b = torch.full_like(a, 2)
    torch.testing.assert_close(_compile(func)(a.to("musa"), b.to("musa")).cpu(), _OPS[name](a, b), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("name", _OPS)
@tilelang.testing.requires_musa
def test_auto_packed_wide_x6_uses_pairs(dtype, name):
    func = _kernel(name, dtype, lanes=6)
    source = _lower(func)
    assert source.count("tl::" + name + "2(") == 3
    a, b = _inputs(dtype, size=128 * 6)
    torch.testing.assert_close(
        _compile(func)(a.to("musa"), b.to("musa")).cpu(), _OPS[name](a.double(), b.double()).to(a.dtype), atol=0, rtol=0
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("lanes", [4, 8])
@tilelang.testing.requires_musa
def test_auto_packed_wide_does_not_introduce_fma(dtype, lanes):
    size = 128 * lanes

    @T.prim_func
    def kernel(a: T.Tensor((size,), dtype), b: T.Tensor((size,), dtype), c: T.Tensor((size,), dtype), out: T.Tensor((2, size), dtype)):
        with T.Kernel(1, threads=128):
            base = T.get_thread_binding() * lanes
            idx = T.Ramp(base, 1, lanes)
            out[0, idx] = a[idx] * b[idx] + c[idx]
            T.import_source(sdk_math(dtype, lanes, "mul_add"))
            T.call_extern("handle", "packed_math_sdk", a.data, b.data, c.data, out.data, base, 1, size)

    source = _lower(kernel)
    assert "tl::fma" not in source
    for name in ("add", "mul"):
        _check_packed_source(source, name)
        assert _packed_calls(source, name) == lanes // 4
    delta = 2 ** -{"float16": 10, "bfloat16": 7, "float32": 23}[dtype]
    values = [torch.full((size,), v, dtype=getattr(torch, dtype), device="musa") for v in (1 + delta, 1 - delta, -1)]
    # Match the same-width native SDK composition, not the older x2 path.
    actual = _compile(kernel, out_idx=(3,))(*values)
    _assert_bits(actual[0], actual[1])


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("lanes", [4, 8])
@pytest.mark.parametrize("flag", [0, 1])
@tilelang.testing.requires_musa
def test_auto_packed_wide_predicated_store(dtype, lanes, flag):
    size = 128 * lanes

    @T.prim_func
    def kernel(a: T.Tensor((size,), dtype), b: T.Tensor((size,), dtype), out: T.Tensor((size,), dtype), enabled: T.int32):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * lanes, 1, lanes)
            if enabled != 0 and tx % 2 == 0:
                out[idx] = a[idx] + b[idx]

    _check_packed_source(_lower(kernel), "add")
    a, b = _inputs(dtype, size)
    actual = torch.full_like(a, -17, device="musa")
    configs = {tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True}
    _compile(kernel, out_idx=(), configs=configs)(a.to("musa"), b.to("musa"), actual, flag)
    expected = torch.full_like(a, -17)
    if flag:
        expected.reshape(128, lanes)[::2] = (a.double() + b.double()).to(a.dtype).reshape(128, lanes)[::2]
    _assert_bits(actual, expected)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("lanes", [4])
@tilelang.testing.requires_musa
def test_auto_packed_wide_strided_input(dtype, lanes):
    # Existing non-unit-stride gathers allow at most four lanes. This change
    # does not extend load/store lowering; contiguous x8 is tested separately.
    size = 128 * lanes

    @T.prim_func
    def kernel(a: T.Tensor((size * 2,), dtype), b: T.Tensor((size * 2,), dtype), out: T.Tensor((size,), dtype)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            src = T.Ramp(tx * lanes * 2, 2, lanes)
            dst = T.Ramp(tx * lanes, 1, lanes)
            out[dst] = a[src] + b[src]

    _check_packed_source(_lower(kernel), "add")
    a, b = _inputs(dtype, size * 2)
    _assert_bits(_compile(kernel)(a.to("musa"), b.to("musa")), (a[::2].double() + b[::2].double()).to(a.dtype))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("lanes", [4, 8])
@tilelang.testing.requires_musa
def test_auto_packed_wide_reuses_operands_without_modifying_them(dtype, lanes):
    size = 128 * lanes

    @T.prim_func
    def kernel(a: T.Tensor((size,), dtype), b: T.Tensor((size,), dtype), out: T.Tensor((3, size), dtype)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * lanes, 1, lanes)
            out[0, idx] = a[idx] + b[idx]
            out[1, idx] = a[idx] - b[idx]
            out[2, idx] = (a[idx] + b[idx]) * (a[idx] - b[idx])

    source = _lower(kernel)
    for name in _OPS:
        _check_packed_source(source, name)
    a = (torch.arange(size) % 8 - 4).to(getattr(torch, dtype))
    b = torch.ones_like(a)
    before_a, before_b = a.to("musa"), b.to("musa")
    expected = torch.stack([a + b, a - b, (a + b) * (a - b)])
    _assert_bits(_compile(kernel)(before_a, before_b), expected)
    _assert_bits(before_a, a)
    _assert_bits(before_b, b)


@tilelang.testing.requires_musa
def test_packed_float4_subtraction_special_values():
    a = torch.tensor([
        0.0, -0.0, 0.0, -0.0, 1.0, -1.0, float("inf"), -float("inf"),
        float("nan"), 2.0**24, 1.0, 2.0, -1.0, -2.0, 2.0**24 + 2, -2.0**24 - 2,
    ], dtype=torch.float32).repeat(32)
    b = torch.tensor([
        0.0, 0.0, -0.0, -0.0, 1.0, -1.0, float("inf"), -float("inf"),
        1.0, 1.0, -float("inf"), float("inf"), float("nan"), 3.0, -1.0, 1.0,
    ], dtype=torch.float32).repeat(32)
    compiled = _compile(_kernel("sub", "float32", "ramp", lanes=4))
    assert "tl::sub4(" in compiled.get_kernel_source()
    actual = compiled(a.to("musa"), b.to("musa")).cpu()
    expected = a - b
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert zeros.any()
    torch.testing.assert_close(actual[zeros].view(torch.int32), expected[zeros].view(torch.int32), rtol=0, atol=0)
