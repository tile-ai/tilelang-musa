"""Explicit FP32 x4 FMA and signature validation, without auto contraction."""

import itertools
import os

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.language.math_intrinsics as common_math
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tvm import tirx


def _compile(func, outputs=(3,), configs=None):
    return tilelang.compile(func, out_idx=list(outputs), target={"kind": "musa"}, execution_backend="tvm_ffi", pass_configs=configs or {})


def _lower(func):
    target = tvm.target.Target({"kind": "musa"})
    with target:
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _kernel(mode, form="contiguous", blocks=1, threads=128, native=False):
    groups = blocks * threads
    size = groups * 4
    ac_size = groups if mode == "svs" else size
    planes = 2 if native else 1

    @T.prim_func
    def kernel(
        a: T.Tensor((ac_size,), "float32"),
        b: T.Tensor((size,), "float32"),
        c: T.Tensor((ac_size,), "float32"),
        out: T.Tensor((planes, size), "float32"),
    ):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = bx * threads + T.get_thread_binding()
            if form == "contiguous":
                idx = T.Ramp(tx * 4, 1, 4)
            else:
                idx = T.Ramp(tx // 4 * 16 + tx % 4, 4, 4)
            if mode == "svs":
                out[0, idx] = T.fma4(a[tx], b[idx], c[tx])
            else:
                out[0, idx] = T.fma4(a[idx], b[idx], c[idx])
            if native:
                T.import_source(_SDK_REFERENCE)
                T.call_extern("handle", "fma4_sdk_reference", a.data, b.data, c.data, out.data, tx, size, mode == "svs")

    return kernel


def _check_source(source):
    assert source.count("#include <tl_templates/musa/common/math.h>") == 1
    assert source.count("tl::fma4(") == 1
    assert "mute::" not in source and "mutlass::" not in source
    assert "__syncthreads" not in source and "tl::sync_warp" not in source


def _inputs(mode, groups, pattern="random"):
    size = groups * 4
    ac_size = groups if mode == "svs" else size
    if pattern == "cancellation":
        return [torch.full((n,), v) for n, v in zip((ac_size, size, ac_size), (1 + 2**-23, 1 - 2**-23, -1.0))]
    generator = torch.Generator().manual_seed(20261020)
    return [
        (torch.rand(n, generator=generator) + 0.5) * (torch.randint(0, 2, (n,), generator=generator) * 2 - 1)
        for n in (ac_size, size, ac_size)
    ]


def _reference(mode, inputs, form="contiguous"):
    a, b, c = [v.double() for v in inputs]
    if mode == "svs":
        if form == "contiguous":
            a, c = [v.repeat_interleave(4) for v in (a, c)]
        else:
            a, c = [v.reshape(-1, 4).repeat_interleave(4, dim=0).flatten() for v in (a, c)]
    # These bounded operands keep product+sum exact in FP64, avoiding a
    # double-rounding oracle for arbitrary exponents.
    exact = a * b + c
    nearest = exact.float()
    return nearest


def _assert_bits(actual, expected):
    torch.testing.assert_close(actual.cpu().contiguous().view(torch.int32), expected.cpu().contiguous().view(torch.int32), atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_fma4_dialect_and_ir():
    assert T.fma4 is M.fma4 and "fma4" in M.__all__
    assert not hasattr(common_math, "fma4")
    for types in (("float16x4",) * 3, ("bfloat16x4",) * 3, ("float32x4",) * 3, ("float32", "float32x4", "float32")):
        args = [tirx.Var(name, dtype) for name, dtype in zip("abc", types)]
        call = T.fma4(*args)
        assert call.op.name == "tl.musa.fma4" and call.dtype == types[1]
        assert all(x.same_as(y) for x, y in zip(call.args, args))
    call = T.fma4(1.25, tirx.Var("b", "float32x4"), -0.5)
    assert [str(arg.dtype) for arg in call.args] == ["float32", "float32x4", "float32"]


@tilelang.testing.requires_musa
def test_fma4_signature_matrix():
    dtypes = ["float32", "float16", "bfloat16", "float32x4", "float16x4", "bfloat16x4", "int32x4", "float32x2"]
    supported = {(dtype,) * 3 for dtype in ("float32x4", "float16x4", "bfloat16x4")}
    supported.update({("float32", "float32x4", "float32"), ("float32x4", "float32", "float32x4"), ("float32", "float32x4", "float32x4")})
    for signature in itertools.product(dtypes, repeat=3):
        arguments = [tirx.Var(name, dtype) for name, dtype in zip("abc", signature)]
        if signature in supported:
            result = T.fma4(*arguments)
            assert result.op.name == "tl.musa.fma4"
            expected = (signature[1], signature[0], signature[2]) if signature == ("float32", "float32x4", "float32x4") else signature
            assert str(result.dtype) == next(dtype for dtype in signature if dtype.endswith("x4"))
            assert tuple(str(arg.dtype) for arg in result.args) == expected
        else:
            with pytest.raises(ValueError):
                T.fma4(*arguments)


@pytest.mark.parametrize(
    "types",
    [
        ("float16", "float16x4", "float16"),
        ("bfloat16", "bfloat16x4", "bfloat16"),
        ("float64x4",) * 3,
        ("float32x2",) * 3,
        ("float32x8",) * 3,
        ("int32x4",) * 3,
        ("float32",) * 3,
        ("float32x4", "float32x4", "float32"),
        ("float32x4", "float64x4", "float32x4"),
        ("float64", "float32x4", "float32"),
        ("float32", "float32x4", "float64"),
        ("float16", "float32x4", "float32"),
    ],
)
@tilelang.testing.requires_musa
def test_fma4_rejects_other_signatures(types):
    with pytest.raises(ValueError, match="MUSA T.fma4 supports"):
        T.fma4(*[tirx.Var(name, dtype) for name, dtype in zip("abc", types)])


@tilelang.testing.requires_musa
def test_fma4_rejects_non_expression():
    with pytest.raises(TypeError, match="PrimExpr"):
        T.fma4([], tirx.Var("b", "float32x4"), tirx.Var("c", "float32x4"))


@pytest.mark.parametrize("mode", ["vvv", "svs"])
@pytest.mark.parametrize("form", ["contiguous", "strided"])
@pytest.mark.parametrize("blocks,threads", [(1, 32), (3, 128)])
@tilelang.testing.requires_musa
def test_fma4_codegen_and_values(mode, form, blocks, threads):
    compiled = _compile(_kernel(mode, form, blocks, threads))
    _check_source(compiled.get_kernel_source())
    inputs = _inputs(mode, blocks * threads)
    actual = compiled(*[v.to("musa") for v in inputs]).cpu()[0]
    _assert_bits(actual, _reference(mode, inputs, form))


@pytest.mark.parametrize("mode", ["vvv", "svs"])
@tilelang.testing.requires_musa
def test_fma4_is_fused(mode):
    inputs = _inputs(mode, 128, "cancellation")
    actual = _compile(_kernel(mode))(*[v.to("musa") for v in inputs]).cpu()[0]
    expected = torch.full((512,), -(2**-46))
    _assert_bits(actual, expected)
    assert not torch.equal(actual, torch.zeros_like(actual))


_SDK_REFERENCE = r"""
#include <musa_runtime.h>
#include <math.h>
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
#include <musa_burst.h>
#endif
__device__ __forceinline__ void fma4_sdk_reference(
    const void *ap, const void *bp, const void *cp, void *output,
    int tx, int size, bool svs) {
  auto a = static_cast<const float *>(ap);
  auto b = static_cast<const float *>(bp);
  auto c = static_cast<const float *>(cp);
  auto out = static_cast<float *>(output) + size + tx * 4;
  float4 av, bv, cv, result;
  __builtin_memcpy(&bv, b + tx * 4, sizeof(bv));
  if (svs) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310 && __has_builtin(__musa_fma_rn_f_bst4_svs)
    using Packed = float __attribute__((ext_vector_type(4)));
    Packed packed_b;
    __builtin_memcpy(&packed_b, &bv, sizeof(packed_b));
    const auto value = __musa_fma_rn_f_bst4_svs(a[tx], packed_b, c[tx]);
    __builtin_memcpy(&result, &value, sizeof(result));
#else
    result = float4{fmaf(a[tx], bv.x, c[tx]), fmaf(a[tx], bv.y, c[tx]),
                    fmaf(a[tx], bv.z, c[tx]), fmaf(a[tx], bv.w, c[tx])};
#endif
  } else {
    __builtin_memcpy(&av, a + tx * 4, sizeof(av));
    __builtin_memcpy(&cv, c + tx * 4, sizeof(cv));
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310 && __has_builtin(__musa_fma_rn_f_bst4_vvv)
    using Packed = float __attribute__((ext_vector_type(4)));
    Packed pa, pb, pc;
    __builtin_memcpy(&pa, &av, sizeof(pa));
    __builtin_memcpy(&pb, &bv, sizeof(pb));
    __builtin_memcpy(&pc, &cv, sizeof(pc));
    const auto value = __musa_fma_rn_f_bst4_vvv(pa, pb, pc);
    __builtin_memcpy(&result, &value, sizeof(result));
#else
    result = float4{fmaf(av.x, bv.x, cv.x), fmaf(av.y, bv.y, cv.y),
                    fmaf(av.z, bv.z, cv.z), fmaf(av.w, bv.w, cv.w)};
#endif
  }
  __builtin_memcpy(out, &result, sizeof(result));
}
"""


@pytest.mark.parametrize("mode", ["vvv", "svs"])
@pytest.mark.parametrize("pattern", ["random", "cancellation", "special"])
@tilelang.testing.requires_musa
def test_fma4_matches_sdk_bits(mode, pattern):
    compiled = _compile(_kernel(mode, native=True))
    _check_source(compiled.get_kernel_source())
    if pattern == "special":
        bits = [
            0,
            0x80000000,
            0x7FC00123,
            0xFFC00456,
            0x7F800001,
            0x7F800000,
            0xFF800000,
            1,
            0x80000001,
            0x7F7FFFFF,
            0xFF7FFFFF,
            0x3F800000,
            0xBF800000,
        ]
        values = torch.tensor([v if v < 2**31 else v - 2**32 for v in bits], dtype=torch.int32).view(torch.float32)
        inputs = [
            values.roll(shift).repeat((size + len(values) - 1) // len(values))[:size]
            for shift, size in zip((0, 3, 7), (128 if mode == "svs" else 512, 512, 128 if mode == "svs" else 512))
        ]
    else:
        inputs = _inputs(mode, 128, pattern)
    actual, native = compiled(*[v.to("musa") for v in inputs]).cpu()
    _assert_bits(actual, native)


@pytest.mark.parametrize("mode", ["vvv", "svs"])
@tilelang.testing.requires_musa
def test_fma4_2d_buffers(mode):
    ac_rows = 128

    @T.prim_func
    def kernel(
        a: T.Tensor((ac_rows, 4), "float32"),
        b: T.Tensor((ac_rows, 4), "float32"),
        c: T.Tensor((ac_rows, 4), "float32"),
        out: T.Tensor((ac_rows, 4), "float32"),
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(0, 1, 4)
            if mode == "svs":
                out[tx, idx] = T.fma4(a[tx, 0], b[tx, idx], c[tx, 0])
            else:
                out[tx, idx] = T.fma4(a[tx, idx], b[tx, idx], c[tx, idx])

    inputs = [v.reshape(128, 4) for v in _inputs("vvv", 128)]
    reference_inputs = [inputs[0][:, 0], inputs[1].flatten(), inputs[2][:, 0]] if mode == "svs" else [v.flatten() for v in inputs]
    compiled = _compile(kernel)
    _check_source(compiled.get_kernel_source())
    _assert_bits(compiled(*[v.to("musa") for v in inputs]).cpu().flatten(), _reference(mode, reference_inputs))


@pytest.mark.parametrize("mode", ["vvv", "svs"])
@tilelang.testing.requires_musa
def test_fma4_constants_and_broadcast(mode):
    @T.prim_func
    def kernel(b: T.Tensor((512,), "float32"), out: T.Tensor((512,), "float32")):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 4, 1, 4)
            if mode == "svs":
                out[idx] = T.fma4(1.25, b[idx], -0.5)
            else:
                out[idx] = T.fma4(T.Broadcast(T.float32(1.25), 4), b[idx], T.Broadcast(T.float32(-0.5), 4))

    b = torch.linspace(0.5, 1.5, 512)
    compiled = _compile(kernel, outputs=(1,))
    _check_source(compiled.get_kernel_source())
    expected = _reference("svs", [torch.full((128,), 1.25), b, torch.full((128,), -0.5)])
    _assert_bits(compiled(b.to("musa")), expected)


@pytest.mark.parametrize("mode", ["vvv", "svs"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("non_predicated", [False, True])
@tilelang.testing.requires_musa
def test_fma4_predicated_store(mode, enabled, non_predicated):
    ac_size = 128 if mode == "svs" else 512

    @T.prim_func
    def kernel(
        a: T.Tensor((ac_size,), "float32"),
        b: T.Tensor((512,), "float32"),
        c: T.Tensor((ac_size,), "float32"),
        out: T.Tensor((512,), "float32"),
        flag: T.int32,
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 4, 1, 4)
            if flag != 0 and tx % 2 == 0:
                if mode == "svs":
                    out[idx] = T.fma4(a[tx], b[idx], c[tx])
                else:
                    out[idx] = T.fma4(a[idx], b[idx], c[idx])

    configs = {
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: non_predicated,
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
    }
    inputs = _inputs(mode, 128)
    out = torch.full((512,), -17.0, device="musa")
    _compile(kernel, outputs=(), configs=configs)(*[v.to("musa") for v in inputs], out, int(enabled))
    expected = torch.full((512,), -17.0)
    if enabled:
        expected.reshape(-1, 4)[::2] = _reference(mode, inputs).reshape(-1, 4)[::2]
    _assert_bits(out, expected)


@pytest.mark.parametrize("mode", ["vvv", "svs"])
@tilelang.testing.requires_musa
def test_fma4_does_not_enable_automatic_contraction(mode, monkeypatch):
    ac_size = 128 if mode == "svs" else 512

    @T.prim_func
    def kernel(
        a: T.Tensor((ac_size,), "float32"),
        b: T.Tensor((512,), "float32"),
        c: T.Tensor((ac_size,), "float32"),
        out: T.Tensor((512,), "float32"),
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 4, 1, 4)
            if mode == "svs":
                out[idx] = a[tx] * b[idx] + c[tx]
            else:
                out[idx] = a[idx] * b[idx] + c[idx]

    monkeypatch.setenv("TVM_MUSA_FLAGS", os.environ.get("TVM_MUSA_FLAGS", "") + " -ffp-contract=off")
    compiled = _compile(kernel)
    source = compiled.get_kernel_source()
    assert "tl::fma4(" not in source and "tl::fma2(" not in source
    actual = compiled(*[v.to("musa") for v in _inputs(mode, 128, "cancellation")])
    _assert_bits(actual, torch.zeros((512,)))


@pytest.mark.parametrize("kind", ["result", "first", "middle", "third", "arity"])
@tilelang.testing.requires_musa
def test_fma4_raw_ir_validation(kind):
    raw_op = tirx.op.Op.get("tl.musa.fma4")

    @T.prim_func
    def kernel(a: T.Tensor((512,), "float32"), out: T.Tensor((512,), "float32")):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 4, 1, 4)
            if kind == "result":
                out[idx] = T.cast(T.call_intrin("float16x4", raw_op, a[idx], a[idx], a[idx]), "float32x4")
            elif kind == "first":
                out[idx] = T.call_intrin("float32x4", raw_op, a[0], a[idx], a[idx])
            elif kind == "middle":
                # FP32 VSV is valid; a low-precision middle scalar is not.
                out[idx] = T.call_intrin("float32x4", raw_op, a[idx], T.cast(a[0], T.float16), a[idx])
            elif kind == "third":
                out[idx] = T.call_intrin("float32x4", raw_op, a[idx], a[idx], a[0])
            else:
                out[idx] = T.call_intrin("float32x4", raw_op, a[idx], a[idx])

    with pytest.raises(tvm.error.InternalError):
        _lower(kernel)


@tilelang.testing.requires_musa
def test_fma4_unused_result_eliminated():
    @T.prim_func
    def kernel(a: T.Tensor((512,), "float32"), out: T.Tensor((512,), "float32")):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 4, 1, 4)
            T.evaluate(T.fma4(a[idx], a[idx], a[idx]))
            out[idx] = a[idx]

    assert "tl::fma4(" not in _lower(kernel)
