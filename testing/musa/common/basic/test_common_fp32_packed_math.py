import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.language.math_intrinsics as common_math
import tilelang.testing
from tilelang import tvm
from tvm import tirx


_OPS = ("add2", "sub2", "mul2", "fma2", "max2", "min2", "abs2")
_TARGET = {"kind": "musa"}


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


def _kernel(name):
    @T.prim_func
    def kernel(
        a: T.Tensor((256,), T.float32), b: T.Tensor((256,), T.float32), c: T.Tensor((256,), T.float32), out: T.Tensor((256,), T.float32)
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 2, 1, 2)
            out[idx] = _apply(name, a[idx], b[idx], c[idx])

    return kernel


def _check_source(source, name):
    assert source.count("#include <tl_templates/musa/common/math.h>") == 1
    assert "#include <tl_templates/musa/mp31/math.h>" not in source
    assert source.count("tl::" + name + "(") == 1
    assert "float2" in source
    assert "__syncthreads" not in source
    assert "tl::sync_warp" not in source
    assert "cp_async_wait" not in source
    assert "wait_sqmma" not in source


def _inputs(size=256, pattern="random"):
    if pattern == "random":
        # Keep exponents close so FP64 represents product+sum exactly. This
        # makes the RTZ reference independent of double-rounding accidents.
        generator = torch.Generator().manual_seed(20261016)
        return [
            (torch.rand(size, generator=generator) + 0.5) * (torch.randint(0, 2, (size,), generator=generator) * 2 - 1) for _ in range(3)
        ]
    values = torch.tensor([0.0, -0.0, 1.0, -1.0, 0.5, -2.0, 16.0, -16.0, 65504.0, -65504.0, 2**-7, -(2**-7)])
    return [values.roll(shift).repeat((size + len(values) - 1) // len(values))[:size] for shift in (0, 3, 7)]


def _oracle(name, a, b, c):
    a, b, c = a.double(), b.double(), c.double()
    if name == "add2":
        result = a + b
    elif name == "sub2":
        result = a - b
    elif name == "mul2":
        result = a * b
    elif name == "fma2":
        result = a * b + c
        nearest = result.float()
        if torch.musa.get_device_capability() < (3, 1):
            return nearest
        toward_zero = torch.nextafter(nearest, torch.zeros_like(nearest))
        return torch.where(nearest.double().abs() > result.abs(), toward_zero, nearest)
    elif name == "max2":
        result = torch.maximum(a, b)
    elif name == "min2":
        result = torch.minimum(a, b)
    else:
        result = a.abs()
    return result.float()


def _assert_numeric(actual, expected):
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0, equal_nan=True)


def _assert_bits(actual, expected):
    torch.testing.assert_close(actual.cpu().contiguous().view(torch.int32), expected.cpu().contiguous().view(torch.int32), atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_fp32_packed_common_frontend_and_ir():
    for name in _OPS:
        op = getattr(T, name)
        assert op is getattr(common_math, name)
        a, b, c = [tirx.Var(label, "float32x2") for label in ("a", "b", "c")]
        call = _apply(name, a, b, c)
        assert call.op.name == "tl." + name
        assert call.dtype == "float32x2"


@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("pattern", ["random", "edges"])
@tilelang.testing.requires_musa
def test_fp32_packed_codegen_and_values(name, pattern):
    func = _kernel(name)
    _check_source(_lower(func), name)
    inputs = _inputs(pattern=pattern)
    actual = _compile(func)(*[value.to("musa") for value in inputs])
    _assert_numeric(actual, _oracle(name, *inputs))


def _native_reference(name):
    expression = {
        "add2": "__musa_add_f_bst2_vv(av, bv)",
        "sub2": "av - bv",
        "mul2": "__musa_mul_f_bst2_vv(av, bv)",
        "fma2": "__musa_fma_f_bst2_vvv(av, bv, cv)",
        "max2": "__musa_max_f_bst2_vv(av, bv)",
        "min2": "__builtin_elementwise_min(av, bv)",
        "abs2": "__builtin_elementwise_abs(av)",
    }[name]
    fallback = {
        "add2": "ReferenceFloat2{av[0] + bv[0], av[1] + bv[1]}",
        "mul2": "ReferenceFloat2{av[0] * bv[0], av[1] * bv[1]}",
        "fma2": "ReferenceFloat2{fmaf(av[0], bv[0], cv[0]), fmaf(av[1], bv[1], cv[1])}",
        "max2": "ReferenceFloat2{fmaxf(av[0], bv[0]), fmaxf(av[1], bv[1])}",
    }.get(name, expression)
    # Self-contained native reference: do not include the product math helper.
    # Public __fadd2_rn etc. are not available on MP31 in this SDK.
    prelude = f"""
#include <musa_runtime.h>
using ReferenceFloat2 = float __attribute__((ext_vector_type(2)));
__device__ __forceinline__ void fp32_native_reference(
    const void *a, const void *b, const void *c, void *out, int tx) {{
  ReferenceFloat2 av, bv, cv;
  __builtin_memcpy(&av, static_cast<const float *>(a) + tx * 2, sizeof(av));
  __builtin_memcpy(&bv, static_cast<const float *>(b) + tx * 2, sizeof(bv));
  __builtin_memcpy(&cv, static_cast<const float *>(c) + tx * 2, sizeof(cv));
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  ReferenceFloat2 result = {expression};
#else
  ReferenceFloat2 result = {fallback};
#endif
  __builtin_memcpy(static_cast<float *>(out) + tx * 2, &result, sizeof(result));
}}
"""

    @T.prim_func
    def kernel(
        a: T.Tensor((256,), T.float32), b: T.Tensor((256,), T.float32), c: T.Tensor((256,), T.float32), out: T.Tensor((256,), T.float32)
    ):
        with T.Kernel(1, threads=128):
            T.import_source(prelude)
            tx = T.get_thread_binding()
            T.call_extern("handle", "fp32_native_reference", a.data, b.data, c.data, out.data, tx)

    return kernel


def _special_inputs():
    bits = [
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
    ]
    raw = torch.tensor([value if value < 1 << 31 else value - (1 << 32) for value in bits], dtype=torch.int32)
    return [raw.roll(shift).repeat(19)[:256].view(torch.float32) for shift in (0, 1, 5)]


@pytest.mark.parametrize("name", _OPS)
@tilelang.testing.requires_musa
def test_fp32_packed_special_bits_match_native(name):
    # Native comparison covers payloads, signed zeros, overflow, subnormals
    # and differing min/max NaN semantics without redefining compiler behavior.
    inputs = [value.to("musa") for value in _special_inputs()]
    actual = _compile(_kernel(name))(*inputs)
    native = _compile(_native_reference(name))(*inputs)
    _assert_bits(actual, native)


@pytest.mark.parametrize("blocks,threads", [(1, 32), (1, 128), (3, 128)])
@tilelang.testing.requires_musa
def test_fp32_packed_combined_multiple_blocks(blocks, threads):
    size = blocks * threads * 2

    @T.prim_func
    def kernel(
        a: T.Tensor((size,), T.float32),
        b: T.Tensor((size,), T.float32),
        c: T.Tensor((size,), T.float32),
        out: T.Tensor((7, size), T.float32),
    ):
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

    source = _lower(kernel)
    for name in _OPS:
        _check_source(source, name)
    inputs = _inputs(size=size)
    actual = _compile(kernel)(*[value.to("musa") for value in inputs])
    _assert_numeric(actual, torch.stack([_oracle(name, *inputs) for name in _OPS]))


@tilelang.testing.requires_musa
def test_fp32_packed_fma_is_fused():
    a, b, c = [torch.full((256,), value) for value in (1 + 2**-23, 1 - 2**-23, -1.0)]
    actual = _compile(_kernel("fma2"))(*[value.to("musa") for value in (a, b, c)])
    expected = torch.full((256,), -(2**-46))
    assert not torch.equal(expected, a * b + c)
    _assert_bits(actual, expected)


@tilelang.testing.requires_musa
def test_fp32_packed_abs_preserves_payload_and_clears_sign():
    inputs = _special_inputs()
    actual = _compile(_kernel("abs2"))(*[value.to("musa") for value in inputs])
    _assert_bits(actual, (inputs[0].view(torch.int32) & 0x7FFFFFFF).view(torch.float32))


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("non_predicated", [False, True])
@tilelang.testing.requires_musa
def test_fp32_packed_predicated_store(enabled, non_predicated):
    @T.prim_func
    def kernel(
        a: T.Tensor((256,), T.float32),
        b: T.Tensor((256,), T.float32),
        c: T.Tensor((256,), T.float32),
        out: T.Tensor((256,), T.float32),
        flag: T.int32,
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
    inputs = _inputs()
    actual = torch.full((256,), -17.0, device="musa")
    _compile(kernel, out_idx=(), configs=configs)(*[value.to("musa") for value in inputs], actual, int(enabled))
    torch.musa.synchronize()
    expected = torch.full((256,), -17.0)
    if enabled:
        expected.reshape(-1, 2)[::2] = _oracle("fma2", *inputs).reshape(-1, 2)[::2]
    _assert_bits(actual, expected)


@tilelang.testing.requires_musa
def test_fp32_packed_coexists_with_fp16_bf16_and_scalar_math():
    @T.prim_func
    def kernel(
        a: T.Tensor((256,), T.float32),
        h: T.Tensor((256,), T.float16),
        b: T.Tensor((256,), T.bfloat16),
        out: T.Tensor((256,), T.float32),
        out_h: T.Tensor((256,), T.float16),
        out_b: T.Tensor((256,), T.bfloat16),
        reciprocal: T.Tensor((128,), T.float32),
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 2, 1, 2)
            out[idx] = T.mul2(a[idx], a[idx])
            out_h[idx] = T.add2(h[idx], h[idx])
            out_b[idx] = T.add2(b[idx], b[idx])
            reciprocal[tx] = T.fast_rcp(a[tx])

    source = _lower(kernel)
    assert "#include <tl_templates/musa/mp31/math.h>" not in source
    assert source.count("#include <tl_templates/musa/common/math.h>") == 1
    a = torch.tensor([0.25, 0.5, 1.0, 2.0] * 64)
    h, b = a.half(), a.bfloat16()
    actual, out_h, out_b, reciprocal = _compile(kernel, out_idx=(3, 4, 5, 6))(a.to("musa"), h.to("musa"), b.to("musa"))
    _assert_bits(actual, a * a)
    _assert_numeric(out_h, h + h)
    _assert_numeric(out_b, b + b)
    _assert_bits(reciprocal, a[:128].reciprocal())


@tilelang.testing.requires_musa
def test_ordinary_fp32_vector_add_uses_packed_helper():
    @T.prim_func
    def kernel(a: T.Tensor((256,), T.float32), b: T.Tensor((256,), T.float32), out: T.Tensor((256,), T.float32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 2, 1, 2)
            out[idx] = a[idx] + b[idx]

    source = _lower(kernel)
    assert "#include <tl_templates/musa/mp31/math.h>" not in source
    assert source.count("#include <tl_templates/musa/common/math.h>") == 1
    assert source.count("tl::add2(") == 1
    a, b, _ = _inputs()
    _assert_bits(_compile(kernel, out_idx=(2,))(a.to("musa"), b.to("musa")), a + b)


@pytest.mark.parametrize("name", _OPS)
@tilelang.testing.requires_musa
def test_fp32_packed_constants(name):
    a2, b2, c2 = [tirx.Broadcast(tirx.const(value, "float32"), 2) for value in (1.5, -2.0, 0.5)]

    @T.prim_func
    def kernel(out: T.Tensor((256,), T.float32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            out[T.Ramp(tx * 2, 1, 2)] = _apply(name, a2, b2, c2)

    a, b, c = [torch.full((256,), value) for value in (1.5, -2.0, 0.5)]
    _assert_numeric(_compile(kernel, out_idx=(0,))(), _oracle(name, a, b, c))


@pytest.mark.parametrize("dtype", ["float32x4", "float64x2", "int32x2"])
@tilelang.testing.requires_musa
def test_fp32_packed_frontend_rejects_unsupported_dtype(dtype):
    value = tirx.Var("value", dtype)
    with pytest.raises(ValueError, match="Expected dtype"):
        T.add2(value, value)
