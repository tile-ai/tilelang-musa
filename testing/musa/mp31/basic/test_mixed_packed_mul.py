import math

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tvm import tirx


def _kernel(mode="ramp", blocks=1, threads=128):
    count = blocks * threads
    shape = (count, 4) if mode == "row" else (count * 8 + 3,) if mode == "strided" else (count * 4,)

    @T.prim_func
    def kernel(a: T.Tensor(shape, T.float16), b: T.Tensor(shape, T.float32), out: T.Tensor(shape, T.bfloat16)):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = bx * threads + T.get_thread_binding()
            if mode == "row":
                out[tx, 0:4] = T.mul_half_float_to_bfloat16_x4(a[tx, 0:4], b[tx, 0:4])
            elif mode == "slice":
                out[tx * 4 : tx * 4 + 4] = T.mul_half_float_to_bfloat16_x4(a[tx * 4 : tx * 4 + 4], b[tx * 4 : tx * 4 + 4])
            else:
                idx = T.Ramp(tx * 8 + 1, 2, 4) if mode == "strided" else T.Ramp(tx * 4, 1, 4)
                out[idx] = T.mul_half_float_to_bfloat16_x4(a[idx], b[idx])

    return kernel, shape


def _compile(func, out_idx=(2,), configs=None):
    return tilelang.compile(func, out_idx=list(out_idx), target="musa", execution_backend="tvm_ffi", pass_configs=configs or {})


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("mode", ["ordinary", "slice", "ramp"])
def test_small_mixed_multiply_forms(mode):
    if mode == "ordinary":

        @T.prim_func
        def func(A: T.Tensor((4,), T.float16), B: T.Tensor((4,), T.float32), C: T.Tensor((4,), T.bfloat16)):
            with T.Kernel(1, threads=1):
                for i in T.Parallel(4):
                    C[i] = T.Cast(T.bfloat16, A[i] * B[i])
    else:
        func, _ = _kernel(mode=mode, blocks=1, threads=1)

    compiled = _compile(func, configs={"tl.enable_musa_burst": True, "tl.enable_fast_math": False})
    if mode != "ordinary":
        assert "tl::mul_half_float_to_bfloat16_x4<" in compiled.get_kernel_source()
    generator = torch.Generator().manual_seed(2333)
    a = torch.randn(4, generator=generator).half()
    b = torch.randn(4, generator=generator)
    inputs = (a.to("musa"), b.to("musa"))
    actual = compiled(*inputs).cpu()
    if mode == "ordinary":
        expected = (a.float() * b).bfloat16()
    else:

        @T.prim_func
        def native(A: T.Tensor((4,), T.float16), B: T.Tensor((4,), T.float32), C: T.Tensor((4,), T.bfloat16)):
            with T.Kernel(1, threads=1):
                T.import_source(_NATIVE)
                T.call_extern("handle", "native_mixed_mul", A.data, B.data, C.data, 0)

        # The native API rounds the product directly to BF16. FP32 multiply
        # followed by a BF16 cast is not a valid oracle for all of its inputs.
        expected = _compile(native)(*inputs).cpu()
    torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("burst", [False, True])
def test_mixed_rounding_requires_explicit_interface(burst):
    @T.prim_func
    def ordinary(A: T.Tensor((4,), T.float16), B: T.Tensor((4,), T.float32), C: T.Tensor((4,), T.bfloat16)):
        with T.Kernel(1, threads=1):
            for i in T.Parallel(4):
                C[i] = T.Cast(T.bfloat16, A[i] * B[i])

    @T.prim_func
    def native(A: T.Tensor((4,), T.float16), B: T.Tensor((4,), T.float32), C: T.Tensor((4,), T.bfloat16)):
        with T.Kernel(1, threads=1):
            T.import_source(_NATIVE)
            T.call_extern("handle", "native_mixed_mul", A.data, B.data, C.data, 0)

    configs = {"tl.enable_musa_burst": burst, "tl.enable_fast_math": False}
    compiled = _compile(ordinary, configs=configs)
    assert "tl::mul_half_float_to_bfloat16_x4<" not in compiled.get_kernel_source()
    a = torch.full((4,), 1.2353515625, dtype=torch.float16)
    b = torch.full((4,), 0.7446640133857727, dtype=torch.float32)
    inputs = (a.to("musa"), b.to("musa"))
    actual = compiled(*inputs).cpu()
    explicit = _compile(_kernel(blocks=1, threads=1)[0], configs=configs)(*inputs).cpu()
    sdk = _compile(native, configs=configs)(*inputs).cpu()
    # These inputs distinguish an FP32 intermediate from direct mixed rounding.
    torch.testing.assert_close(actual, (a.float() * b).bfloat16(), atol=0, rtol=0)
    torch.testing.assert_close(actual, torch.full_like(actual, 0.921875), atol=0, rtol=0)
    torch.testing.assert_close(explicit.view(torch.int16), sdk.view(torch.int16), atol=0, rtol=0)
    torch.testing.assert_close(explicit, torch.full_like(explicit, 0.91796875), atol=0, rtol=0)


def _inputs(shape, pattern):
    size = math.prod(shape)
    generator = torch.Generator().manual_seed(20261016)
    if pattern == "random":
        a = torch.randn(size, generator=generator).half()
        # Products fit FP32 exactly, avoiding an assumed intermediate-rounding
        # convention when checking the mathematical result against native MUL.
        b = torch.randint(-1024, 1024, (size,), generator=generator).float() / 128
    elif pattern == "edges":
        a = torch.tensor([0.0, -0.0, 1.0, -1.0, 65504.0, -65504.0, 2**-14, -(2**-14)]).half().repeat((size + 7) // 8)[:size]
        b = torch.tensor([1.0, -1.0, 2.0, 32.0, 0.5, -2.0, 1.0, 16.0]).repeat((size + 7) // 8)[:size]
    else:
        a = torch.ones(size, dtype=torch.float16)
        values = torch.tensor([1 + 2**-8 + 2**-14, 1 + 3 * 2**-8 - 2**-14, -(1 + 2**-8 + 2**-14), -(1 + 3 * 2**-8 - 2**-14)])
        b = values.repeat((size + 3) // 4)[:size]
        assert not torch.equal(b.bfloat16(), b.half().float().bfloat16())
    return a.reshape(shape), b.reshape(shape)


@pytest.mark.parametrize("mode", ["ramp", "slice", "row", "strided"])
@pytest.mark.parametrize("pattern", ["random", "edges", "rounding"])
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mixed_packed_mul_values(mode, pattern):
    func, shape = _kernel(mode)
    a, b = _inputs(shape, pattern)
    actual = _compile(func)(a.to("musa"), b.to("musa")).cpu()
    expected = (a.float() * b).bfloat16()
    if mode == "strided":
        actual, expected = actual[1:1025:2], expected[1:1025:2]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("blocks,threads", [(1, 32), (3, 128), (2, 256)])
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mixed_packed_mul_multiple_blocks(blocks, threads):
    func, shape = _kernel(blocks=blocks, threads=threads)
    a, b = _inputs(shape, "random")
    actual = _compile(func)(a.to("musa"), b.to("musa"))
    torch.testing.assert_close(actual.cpu(), (a.float() * b).bfloat16(), atol=0, rtol=0)


_NATIVE = """
using NativeHalf4 = _Float16 __attribute__((ext_vector_type(4)));
using NativeFloat4 = float __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void native_mixed_mul(
    const void *a, const void *b, void *out, int tx) {
  NativeHalf4 av;
  NativeFloat4 bv;
  __builtin_memcpy(&av, static_cast<const char *>(a) + tx * 8, sizeof(av));
  __builtin_memcpy(&bv, static_cast<const char *>(b) + tx * 16, sizeof(bv));
  auto value = __musa_mul_bhf_bst4_vv(av, bv);
  __builtin_memcpy(static_cast<char *>(out) + tx * 8, &value, sizeof(value));
}
"""


@pytest.mark.parametrize("pattern", ["special", "raw_bits", "full_precision"])
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mixed_packed_mul_bits_match_native(pattern):
    @T.prim_func
    def native(a: T.Tensor((512,), T.float16), b: T.Tensor((512,), T.float32), out: T.Tensor((512,), T.bfloat16)):
        with T.Kernel(1, threads=128):
            T.import_source(_NATIVE)
            T.call_extern("handle", "native_mixed_mul", a.data, b.data, out.data, T.get_thread_binding())

    if pattern == "special":
        h = [0, 0x8000, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7E01, 0xFE55, 1, 0x8001, 0x3FF, 0x400, 0x7BFF, 0xFBFF]
        f = [0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00123, 1, 0x80000001, 0x7F7FFFFF, 0x3F800000, 0xBF800000]
        a = torch.tensor(
            [h[index % len(h)] if h[index % len(h)] < 32768 else h[index % len(h)] - 65536 for index in range(512)], dtype=torch.int16
        ).view(torch.float16)
        b = torch.tensor(
            [f[index % len(f)] if f[index % len(f)] < 2**31 else f[index % len(f)] - 2**32 for index in range(512)], dtype=torch.int32
        ).view(torch.float32)
    else:
        generator = torch.Generator().manual_seed(20261016)
        if pattern == "raw_bits":
            a = torch.randint(-(2**15), 2**15, (512,), generator=generator, dtype=torch.int16).view(torch.float16)
            b = torch.randint(-(2**31), 2**31, (512,), generator=generator, dtype=torch.int32).view(torch.float32)
        else:
            a = torch.randn(512, generator=generator).half()
            b = torch.randn(512, generator=generator)
    inputs = (a.to("musa"), b.to("musa"))
    actual = _compile(_kernel()[0])(*inputs)
    expected = _compile(native)(*inputs)
    torch.testing.assert_close(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16), atol=0, rtol=0)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("lower_store", [False, True])
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mixed_packed_mul_predicated_store(enabled, lower_store):
    @T.prim_func
    def kernel(a: T.Tensor((512,), T.float16), b: T.Tensor((512,), T.float32), out: T.Tensor((512,), T.bfloat16), flag: T.int32):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if flag != 0 and tx % 2 == 0:
                idx = T.Ramp(tx * 4, 1, 4)
                out[idx] = T.mul_half_float_to_bfloat16_x4(a[idx], b[idx])

    a, b = _inputs((512,), "random")
    actual = torch.full((512,), -17.0, dtype=torch.bfloat16, device="musa")
    configs = {
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: lower_store,
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
    }
    _compile(kernel, out_idx=(), configs=configs)(a.to("musa"), b.to("musa"), actual, int(enabled))
    expected = torch.full((512,), -17.0, dtype=torch.bfloat16)
    if enabled:
        expected.reshape(-1, 4)[::2] = (a.float() * b).bfloat16().reshape(-1, 4)[::2]
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mixed_packed_mul_constants_and_codegen():
    a = tirx.Broadcast(tirx.const(1.5, "float16"), 4)
    b = tirx.Broadcast(tirx.const(2.25, "float32"), 4)

    @T.prim_func
    def kernel(out: T.Tensor((512,), T.bfloat16)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 4, 1, 4)
            out[idx] = T.mul_half_float_to_bfloat16_x4(a, b)

    # Use existing TVM Broadcast nodes without extending the language surface.
    compiled = _compile(kernel, out_idx=(0,))
    torch.testing.assert_close(compiled().cpu(), torch.full((512,), 3.375, dtype=torch.bfloat16), atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mixed_packed_mul_coexists_with_math_and_builtin():
    @T.prim_func
    def kernel(
        a: T.Tensor((512,), T.float16),
        b: T.Tensor((512,), T.float32),
        out: T.Tensor((512,), T.bfloat16),
        other: T.Tensor((256,), T.float32),
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 4, 1, 4)
            out[idx] = T.mul_half_float_to_bfloat16_x4(a[idx], b[idx])
            idx2 = T.Ramp(tx * 2, 1, 2)
            other[idx2] = T.add2(b[idx2], b[idx2])
            T.sync_warp()

    target = tvm.target.Target({"kind": "musa", "arch": "mp_31"})
    with target:
        source = tilelang.lower(kernel, target=target, enable_device_compile=False).kernel_source
    assert source.count("#include <tl_templates/musa/common/builtin.h>") == 1
    assert source.count("#include <tl_templates/musa/common/math.h>") == 1
    a, b = _inputs((512,), "random")
    out, other = _compile(kernel, out_idx=(2, 3))(a.to("musa"), b.to("musa"))
    torch.testing.assert_close(out.cpu(), (a.float() * b).bfloat16(), atol=0, rtol=0)
    torch.testing.assert_close(other.cpu(), b[:256] + b[:256], atol=0, rtol=0)


@tilelang.jit(target="musa", pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def _mixed_native_forms(A, B):
    A: T.Tensor[[4], T.float16]
    B: T.Tensor[[4], T.float32]
    C = T.empty((4,), "bfloat16")
    H = T.empty((4,), "float16")
    E = T.empty((4,), "bfloat16")
    S = T.empty((4,), "bfloat16")
    D2 = T.empty((2,), "bfloat16")
    D4 = T.empty((4,), "bfloat16")
    with T.Kernel(1, threads=32):
        if T.get_thread_binding() == 0:
            C[0:4] = T.mixed_mul(A[0:4], B[0:4], "bfloat16")
            H[0:4] = T.mixed_exp2(B[0:4], "float16")
            E[0:4] = T.mixed_exp2(B[0:4], "bfloat16")
            S[0:4] = T.mixed_mul(A[0:4], B[0], "bfloat16")
            D2[0:2] = T.mixed_mul(B[0], B[0:2], "bfloat16")
            D4[0:4] = T.mixed_mul(B[0], B[0:4], "bfloat16")
    return C, H, E, S, D2, D4


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mixed_native_forms():
    a = torch.tensor([0.5, -1.5, 2.0, -4.0], dtype=torch.float16, device="musa")
    b = torch.tensor([-2.0, -1.0, 0.0, 2.0], dtype=torch.float32, device="musa")
    c, h, e, s, d2, d4 = _mixed_native_forms(a, b)
    torch.testing.assert_close(c.cpu(), (a.cpu().double() * b.cpu().double()).bfloat16(), atol=0, rtol=0)
    torch.testing.assert_close(h.cpu(), torch.exp2(b.cpu().double()).half(), atol=0, rtol=0)
    torch.testing.assert_close(e.cpu(), torch.exp2(b.cpu().double()).bfloat16(), atol=0, rtol=0)
    torch.testing.assert_close(s.cpu(), (a.cpu().double() * b.cpu()[0].double()).bfloat16(), atol=0, rtol=0)
    expected = (b.cpu()[0].double() * b.cpu().double()).bfloat16()
    torch.testing.assert_close(d2.cpu(), expected[:2], atol=0, rtol=0)
    torch.testing.assert_close(d4.cpu(), expected, atol=0, rtol=0)


@tilelang.jit(target="musa", pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def _mixed_vectorized_scalar_calls(A, B):
    A: T.Tensor[[256], T.float16]
    B: T.Tensor[[256], T.float32]
    C = T.empty((256,), "bfloat16")
    H = T.empty((256,), "float16")
    with T.Kernel(1, threads=32):
        for i in T.Parallel(256):
            C[i] = T.mixed_mul(A[i], B[i], "bfloat16")
            H[i] = T.mixed_exp2(B[i], "float16")
    return C, H


@tilelang.jit(target="musa", pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def _mixed_wide_native_calls(A, B):
    A: T.Tensor[[256], T.float16]
    B: T.Tensor[[256], T.float32]
    C = T.empty((256,), "bfloat16")
    H = T.empty((256,), "float16")
    with T.Kernel(1, threads=32):
        idx = T.Ramp(T.get_thread_binding() * 8, 1, 8)
        # Exercise the internal wide call produced by loop vectorization.
        C[idx] = T.call_pure_extern("bfloat16x8", "tl::musa::mixed_mul", A[idx], B[idx])
        H[idx] = T.call_pure_extern("float16x8", "tl::musa::exp2", B[idx])
    return C, H


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("kernel", [_mixed_vectorized_scalar_calls, _mixed_wide_native_calls], ids=["scalar_loop", "wide_chunks"])
def test_mixed_vectorized_scalar_calls(kernel):
    a = (torch.arange(-128, 128, dtype=torch.float32) / 16).half().to("musa")
    b = torch.tensor([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=torch.float32).repeat(32).to("musa")
    c, h = kernel(a, b)
    torch.testing.assert_close(c.cpu(), (a.cpu().double() * b.cpu().double()).bfloat16(), atol=0, rtol=0)
    torch.testing.assert_close(h.cpu(), torch.exp2(b.cpu().double()).half(), atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("src_format", ["e4m3", "e5m2"])
def test_packed_fp8_to_fp16(src_format):
    @T.prim_func
    def kernel(Packed: T.Tensor((64,), T.uint32), Out: T.Tensor((256,), T.float16)):
        with T.Kernel(1, threads=64):
            tx = T.get_thread_binding()
            Out[tx * 4 : tx * 4 + 4] = T.fp8_to_fp16(Packed[tx], src_format)

    compiled = _compile(kernel, out_idx=(1,))
    source = compiled.get_kernel_source()
    assert f"tl::fp8_to_fp16<{1 if src_format == 'e4m3' else 2}," in source
    # Cover every encoding, permuting the bytes so lane order is observable.
    raw = torch.arange(256, dtype=torch.int64).reshape(64, 4)[:, [2, 0, 3, 1]]
    packed = sum(raw[:, i] << (8 * i) for i in range(4)).to(torch.uint32)
    fp8_dtype = torch.float8_e4m3fn if src_format == "e4m3" else torch.float8_e5m2
    expected = raw.flatten().to(torch.uint8).view(fp8_dtype).half()
    actual = compiled(packed.to("musa")).cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    finite = ~torch.isnan(expected)
    torch.testing.assert_close(actual[finite].view(torch.int16), expected[finite].view(torch.int16), rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype,src_format", [("int32", "e4m3"), ("uint16", "e5m2"), ("uint32x2", "e4m3"), ("uint32", "e8m0")])
def test_packed_fp8_input_validation(dtype, src_format):
    with pytest.raises(ValueError):
        T.fp8_to_fp16(tirx.Var("packed", dtype), src_format)


_NATIVE_FP8_CONVERSIONS = [
    (wide, fmt, f"{stem}_to_fp8{fmt}")
    for fmt in ("e4m3", "e5m2")
    for wide, stem in (("float16", "half"), ("float32", "float"))
] + [
    (fmt, wide, f"fp8{fmt}_to_{stem}")
    for fmt in ("e4m3", "e5m2")
    for wide, stem in (("float16", "half"), ("float32", "float"))
] + [
    ("bfloat16", "e8m0", "bfloat16_to_fp8e8m0"),
    ("float32", "e8m0", "float_to_fp8e8m0"),
    ("e8m0", "bfloat16", "fp8e8m0_to_bfloat16"),
]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("src_dtype,dst_dtype,name", _NATIVE_FP8_CONVERSIONS)
@pytest.mark.parametrize("lanes", [2, 4])
def test_native_fp8_cast_matches_sdk(src_dtype, dst_dtype, name, lanes):
    from testing.musa.common.basic.test_common_vectorized_cast import _check_native_cast_matches_sdk

    _check_native_cast_matches_sdk(src_dtype, dst_dtype, name, lanes)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("src_dtype,dst_dtype,name", _NATIVE_FP8_CONVERSIONS)
@pytest.mark.parametrize("lanes", [2, 4])
def test_generated_fp8_cast_uses_native_overload(src_dtype, dst_dtype, name, lanes):
    from testing.musa.common.basic.test_common_vectorized_cast import _check_generated_cast_uses_native_overload

    _check_generated_cast_uses_native_overload(src_dtype, dst_dtype, name, lanes)
