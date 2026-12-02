"""Migrate develop's FP32 x2/x4 exp2 dispatch without changing vectorization."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tvm import tirx


def _compile(func):
    return tilelang.compile(func, target={"kind": "musa"}, execution_backend="tvm_ffi", out_idx=[1])


def _lower(func):
    target = tvm.target.Target({"kind": "musa"})
    with target:
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _kernel(lanes, form="ramp", dtype="float32", blocks=3, threads=128):
    size = blocks * threads * lanes
    width = tirx.IntImm("int32", lanes)

    @T.prim_func
    def kernel(src: T.Tensor((size,), dtype), dst: T.Tensor((size,), dtype)):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = T.get_thread_binding()
            if form == "ramp":
                if lanes == 1:
                    idx = bx * threads + tx
                else:
                    idx = T.Ramp((bx * threads + tx) * lanes, 1, lanes)
                dst[idx] = T.exp2(src[idx])
            elif form == "vectorized":
                for j in T.vectorized(lanes):
                    idx = (bx * threads + tx) * lanes + j
                    dst[idx] = T.exp2(src[idx])
            else:
                for j in T.Parallel(threads * lanes, coalesced_width=width):
                    idx = bx * threads * lanes + j
                    dst[idx] = T.exp2(src[idx])

    return kernel


def _check_source(source, lanes=None):
    assert source.count("#include <tl_templates/musa/common/math.h>") == 1
    assert "tl::vec_exp2_f" in source
    if lanes is not None:
        assert source.count(f"tl::vec_exp2_f{lanes}(") == 1
    assert "mute::" not in source and "mutlass::" not in source
    assert "__syncthreads" not in source and "tl::fma2(" not in source


@pytest.mark.parametrize("lanes", [2, 4])
@pytest.mark.parametrize("form", ["ramp", "vectorized", "parallel"])
@pytest.mark.parametrize("pattern", ["random", "powers"])
@tilelang.testing.requires_musa
def test_packed_exp2_codegen_and_values(lanes, form, pattern):
    compiled = _compile(_kernel(lanes, form))
    _check_source(compiled.get_kernel_source(), lanes if form == "ramp" else None)
    size = 3 * 128 * lanes
    if pattern == "random":
        src = torch.rand(size, generator=torch.Generator().manual_seed(20261020)) * 120 - 60
    else:
        src = torch.arange(-126, 128, dtype=torch.float32).repeat((size + 253) // 254)[:size]
    actual = compiled(src.to("musa")).cpu()
    expected = torch.exp2(src.double()).float()
    torch.testing.assert_close(actual, expected, atol=0, rtol=1e-5 if pattern == "random" else 0)


@pytest.mark.parametrize("lanes", [2, 4])
@pytest.mark.parametrize("blocks,threads", [(1, 32), (5, 128)])
@tilelang.testing.requires_musa
def test_packed_exp2_launch_shapes(lanes, blocks, threads):
    compiled = _compile(_kernel(lanes, blocks=blocks, threads=threads))
    _check_source(compiled.get_kernel_source(), lanes)
    src = torch.linspace(-10, 10, blocks * threads * lanes)
    torch.testing.assert_close(compiled(src.to("musa")).cpu(), torch.exp2(src.double()).float(), atol=0, rtol=1e-5)


@pytest.mark.parametrize(
    "dtype,lanes", [(d, n) for d in ("float16", "bfloat16", "float64") for n in (1, 2, 4)] + [("float32", 1), ("float32", 8)]
)
@tilelang.testing.requires_musa
def test_exp2_other_dtypes_and_widths_unchanged(dtype, lanes):
    compiled = _compile(_kernel(lanes, dtype=dtype))
    source = compiled.get_kernel_source()
    assert "tl::vec_exp2_f" not in source
    assert ("hexp2(" if dtype in ("float16", "bfloat16") else "exp2(" if dtype == "float64" else "exp2f(") in source
    src = torch.linspace(-4, 4, 3 * 128 * lanes).to(getattr(torch, dtype))
    expected = torch.exp2(src.double()).to(src.dtype)
    tolerance = {"float16": 2e-3, "bfloat16": 1e-2, "float32": 1e-5, "float64": 1e-12}[dtype]
    torch.testing.assert_close(compiled(src.to("musa")).cpu(), expected, atol=0, rtol=tolerance)


@pytest.mark.parametrize("lanes", [2, 4])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@tilelang.testing.requires_musa
def test_packed_exp2_existing_casts(lanes, dtype):
    size = 128 * lanes
    wide_dtype = f"{dtype}x{lanes}"
    fp32_dtype = f"float32x{lanes}"

    @T.prim_func
    def kernel(src: T.Tensor((size,), dtype), dst: T.Tensor((size,), dtype)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * lanes, 1, lanes)
            dst[idx] = T.cast(T.exp2(T.cast(src[idx], fp32_dtype)), wide_dtype)

    compiled = _compile(kernel)
    _check_source(compiled.get_kernel_source(), lanes)
    src = torch.linspace(-4, 4, size).to(getattr(torch, dtype))
    torch.testing.assert_close(compiled(src.to("musa")).cpu(), torch.exp2(src.double()).to(src.dtype), atol=0, rtol=1e-2)


_SDK_REFERENCE = r"""
#include <musa_runtime.h>
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
#include <musa_burst.h>
#endif
__device__ __forceinline__ void exp2_sdk_reference(
    const void *input, void *output, int tx, int size, int lanes) {
  auto src = static_cast<const float *>(input) + tx * lanes;
  auto dst = static_cast<float *>(output) + size + tx * lanes;
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  if (lanes == 2) {
    float2 a;
    __builtin_memcpy(&a, src, sizeof(a));
    float2 result = __exp2f(a);
    __builtin_memcpy(dst, &result, sizeof(result));
  } else {
    float4 a;
    __builtin_memcpy(&a, src, sizeof(a));
    float4 result = __exp2f(a);
    __builtin_memcpy(dst, &result, sizeof(result));
  }
#else
  for (int j = 0; j < lanes; ++j) dst[j] = exp2f(src[j]);
#endif
}
"""


@pytest.mark.parametrize("lanes", [2, 4])
@pytest.mark.parametrize("form", ["ramp", "vectorized"])
@pytest.mark.parametrize("pattern", ["random", "special"])
@tilelang.testing.requires_musa
def test_packed_exp2_matches_sdk_bits(lanes, form, pattern):
    size = 128 * lanes

    @T.prim_func
    def kernel(src: T.Tensor((size,), "float32"), dst: T.Tensor((2, size), "float32")):
        with T.Kernel(1, threads=128):
            T.import_source(_SDK_REFERENCE)
            tx = T.get_thread_binding()
            if form == "ramp":
                idx = T.Ramp(tx * lanes, 1, lanes)
                dst[0, idx] = T.exp2(src[idx])
            else:
                for j in T.vectorized(lanes):
                    dst[0, tx * lanes + j] = T.exp2(src[tx * lanes + j])
            T.call_extern("handle", "exp2_sdk_reference", src.data, dst.data, tx, size, lanes)

    compiled = _compile(kernel)
    _check_source(compiled.get_kernel_source(), lanes if form == "ramp" else None)
    if pattern == "random":
        src = torch.rand(size, generator=torch.Generator().manual_seed(20261020)) * 300 - 160
    else:
        bits = [0, 0x80000000, 1, 0x80000001, 0x7F800000, 0xFF800000, 0x7FC00123, 0xFFC00456, 0x7F800001, 0x7F7FFFFF, 0xFF7FFFFF]
        special = torch.tensor([v if v < 2**31 else v - 2**32 for v in bits], dtype=torch.int32).view(torch.float32)
        values = torch.cat((special, torch.tensor([-151, -150, -149, -148, -127, -126, -125, -1, 1, 126, 127, 128, 129])))
        src = values.repeat((size + len(values) - 1) // len(values))[:size]
    actual, native = compiled(src.to("musa")).cpu()
    # SDK behavior at NaNs and underflow is intentionally not repaired here.
    torch.testing.assert_close(actual.view(torch.int32), native.view(torch.int32), atol=0, rtol=0)


@pytest.mark.parametrize("lanes", [2, 4])
@tilelang.testing.requires_musa
def test_packed_exp2_broadcast(lanes):
    size = 128 * lanes

    @T.prim_func
    def kernel(src: T.Tensor((1,), "float32"), dst: T.Tensor((size,), "float32")):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * lanes, 1, lanes)
            dst[idx] = T.exp2(T.Broadcast(src[0], lanes))

    compiled = _compile(kernel)
    _check_source(compiled.get_kernel_source(), lanes)
    src = torch.tensor([0.375])
    torch.testing.assert_close(compiled(src.to("musa")).cpu(), torch.exp2(src).expand(size), atol=0, rtol=1e-5)


@tilelang.testing.requires_musa
def test_exp2_scalar_recurrence_unchanged():
    @T.prim_func
    def kernel(src: T.Tensor((8,), "float32"), dst: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=1):
            acc = T.alloc_local((1,), "float32")
            acc[0] = 0
            for j in T.serial(8):
                acc[0] += T.exp2(src[j])
            dst[0] = acc[0]

    compiled = _compile(kernel)
    assert "tl::vec_exp2_f" not in compiled.get_kernel_source()
    src = torch.linspace(-2, 2, 8)
    torch.testing.assert_close(compiled(src.to("musa")).cpu(), torch.exp2(src).sum().reshape(1), atol=0, rtol=1e-5)


@pytest.mark.parametrize("mode", ["dtype", "lanes", "scalar_arg", "no_args", "two_args"])
@tilelang.testing.requires_musa
def test_packed_exp2_malformed_extern_rejected(mode):
    @T.prim_func
    def kernel(src: T.Tensor((512,), "float32"), dst: T.Tensor((512,), "float32")):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 2, 1, 2)
            if mode == "dtype":
                dst[idx] = T.cast(T.call_pure_extern("float16x2", "tl::vec_exp2_f2", T.cast(src[idx], "float16x2")), "float32x2")
            elif mode == "lanes":
                idx4 = T.Ramp(T.get_thread_binding() * 4, 1, 4)
                dst[idx4] = T.call_pure_extern("float32x4", "tl::vec_exp2_f2", src[idx4])
            elif mode == "scalar_arg":
                dst[idx] = T.call_pure_extern("float32x2", "tl::vec_exp2_f2", src[0])
            elif mode == "no_args":
                dst[idx] = T.call_pure_extern("float32x2", "tl::vec_exp2_f2")
            else:
                dst[idx] = T.call_pure_extern("float32x2", "tl::vec_exp2_f2", src[idx], src[idx])

    with pytest.raises(tvm.error.InternalError):
        _lower(kernel)


@tilelang.testing.requires_musa
def test_packed_exp2_unused_result_eliminated():
    @T.prim_func
    def kernel(src: T.Tensor((256,), "float32"), dst: T.Tensor((256,), "float32")):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 2, 1, 2)
            T.evaluate(T.exp2(src[idx]))
            dst[idx] = src[idx]

    source = _lower(kernel)
    assert "tl::vec_exp2_f" not in source



def _mixed_api_var(dtype):
    return tirx.Var("value", dtype)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("x,dst", [("float16", "bfloat16"), ("float32x8", "float16"), ("float32x4", "float16x2"), ("float32", "float32")])
def test_explicit_invalid_exp2_rejected(x, dst):
    with pytest.raises(ValueError):
        T.mixed_exp2(_mixed_api_var(x), dst)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("dst", ["float16", "bfloat16"])
def test_explicit_mixed_exp2_preserves_standard_exp2(n, dst):
    x = _mixed_api_var("float32" if n == 1 else f"float32x{n}")
    standard = T.exp2(x)
    mixed = T.mixed_exp2(x, dst)
    assert standard.op.name == "tirx.exp2"
    assert standard.dtype == x.dtype
    assert mixed.op.name == "tl.musa.mixed_exp2"
    assert str(mixed.dtype) == (dst if n == 1 else f"{dst}x{n}")


def _burst_expression(value, op):
    if op == "exp2_negate":
        return T.exp2(-value * 1.4426950408889634)
    if op == "exp2_coefficient":
        return T.exp2(value * -1.4426950408889634)
    if op == "native_mix":
        return T.exp2(value * -1.4426950408889634) + T.call_pure_extern(
            value.dtype, "__tanhf", value
        )
    raise ValueError(op)

def _burst_math_kernel(op, explicit_vector):
    @T.prim_func
    def kernel(x: T.Tensor((1024,), T.float32), y: T.Tensor((1024,), T.float32)):
        with T.Kernel(1, threads=128):
            base = T.get_thread_binding() * 8
            values = T.alloc_local((8,), T.float32)
            result = T.alloc_local((8,), T.float32)
            for i in T.vectorized(8):
                values[i] = x[base + i]
            if explicit_vector:
                for chunk in T.unroll(2):
                    lanes = T.Ramp(chunk * 4, 1, 4)
                    result[lanes] = _burst_expression(values[lanes], op)
            else:
                for i in T.vectorized(8):
                    result[i] = _burst_expression(values[i], op)
            for i in T.vectorized(8):
                y[base + i] = result[i]

    return kernel

def _burst_math_source(operation, explicit_vector):
    target = tvm.target.Target({"kind": "musa"})
    with target, tvm.transform.PassContext(config={"tl.enable_musa_burst": True, "tl.enable_fast_math": False}):
        return tilelang.lower(
            _burst_math_kernel(operation, explicit_vector), target=target, enable_device_compile=False
        ).kernel_source


@tilelang.testing.requires_musa
def test_pure_extern_keeps_neighboring_math_vectorizable():
    # Current loop legality treats arbitrary pure extern calls conservatively.
    # Explicit four-lane chunks preserve the scalar extern ABI and packed math.
    source = _burst_math_source("native_mix", True)
    assert "tl::vec_exp2_f4" in source
    assert "__tanhf" in source
    assert "for (int i_1 = 0; i_1 < 8; ++i_1)" not in source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("operation", ["exp2_negate", "exp2_coefficient"])
def test_exp2_coefficient_keeps_packed_multiply(operation):
    source = _burst_math_source(operation, True)
    assert "tl::mul4(" in source
    if operation == "exp2_coefficient":
        assert source.count("tl::mul4(") == 1
    # Strict arithmetic need not reassociate (-x) * c into x * (-c).


@tilelang.testing.requires_musa
@pytest.mark.parametrize("operation", ["native_mix", "exp2_negate", "exp2_coefficient"])
def test_exp2_and_pure_extern_vector_values(operation):
    kernel = tilelang.compile(
        _burst_math_kernel(operation, True), target="musa", out_idx=[1],
        pass_configs={"tl.enable_musa_burst": True, "tl.enable_fast_math": False},
    )
    values = torch.linspace(-2, 2, 1024)
    expected = torch.exp2(-values * 1.4426950408889634)
    if operation == "native_mix":
        expected += torch.tanh(values)
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, atol=1e-6, rtol=1e-5)


@tilelang.testing.requires_musa
def test_scalar_exp2_fast_math_lowers_to_sfu_and_forwards_flag(monkeypatch):
    import tilelang.musa.compiler as musa_compiler

    seen_cmds = []
    orig_run = musa_compiler.run_compiler

    def _spy(command, code, target, *, verbose=False):
        seen_cmds.append([str(a) for a in command])
        return orig_run(command, code, target, verbose=verbose)

    monkeypatch.setattr(musa_compiler, "run_compiler", _spy)
    tilelang.disable_cache()
    compiled = tilelang.compile(
        _kernel(1, form="ramp", dtype="float32"),
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
        out_idx=[1],
        pass_configs={"tl.enable_fast_math": True},
    )
    source = compiled.get_kernel_source()
    assert source.count("#include <tl_templates/musa/common/math.h>") == 1
    assert "tl::exp2_f1(" in source
    assert "exp2f(" not in source
    assert seen_cmds and "-ffast-math" in seen_cmds[-1]

    src = torch.linspace(-10, 10, 3 * 128)
    actual = compiled(src.to("musa")).cpu()
    expected = torch.exp2(src.double()).float()
    torch.testing.assert_close(actual, expected, atol=0, rtol=1e-5)
