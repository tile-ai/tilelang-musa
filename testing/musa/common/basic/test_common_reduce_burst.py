"""Opt-in FP32 SIMD reduction planning, rounding tree and safe fallbacks."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


_CONFIG = "tl.enable_reduce_burst"


def _kernel(kind, rows, threads, owned, clear=True, layout="contiguous", batch=1, dtype="float32"):
    columns = threads * owned
    operation = {"sum": T.reduce_sum, "max": T.reduce_max, "min": T.reduce_min, "absmax": T.reduce_absmax}.get(kind)
    # The neutral Copy search cannot choose a layout for six outputs and a
    # four-thread CTA. Its existing explicit loop-layout API handles it.
    out_loop_layout = T.Fragment((rows,), lambda i, rep: (rep, i), replicate=threads) if threads == 4 and rows == 6 else None

    def src_layout(i, j):
        index = i * owned + j // threads
        if layout == "strided":
            index = (j // threads) * rows + i
        elif layout == "shifted":
            index = index + 1
        elif layout == "aligned_shift":
            index = index + 4
        return j % threads, index

    def dst_layout(i, rep):
        return rep, i

    @T.prim_func
    def kernel(A: T.Tensor((rows, columns), dtype), S: T.Tensor((rows,), dtype), O: T.Tensor((rows,), dtype)):
        with T.Kernel(1, threads=threads):
            values = T.alloc_fragment((rows, columns), dtype)
            result = T.alloc_fragment((rows,), dtype)
            T.annotate_layout(
                {
                    values: T.Fragment(values.shape, src_layout),
                    result: T.Fragment(result.shape, dst_layout, replicate=threads),
                }
            )
            T.copy(A, values, prefer_instruction="sync")
            if not clear:
                T.copy(S, result, prefer_instruction="sync", loop_layout=out_loop_layout)
            if kind == "abssum":
                T.reduce(values, result, "abssum", 1, clear, batch=batch)
            else:
                operation(values, result, dim=1, clear=clear, batch=batch)
            T.copy(result, O, prefer_instruction="sync", loop_layout=out_loop_layout)

    return kernel


def _compile(kernel, enabled=True):
    configs = {} if enabled is None else {_CONFIG: enabled}
    return tilelang.compile(kernel, target="musa", out_idx=[2], pass_configs=configs)


def _inputs(rows, threads, owned):
    generator = torch.Generator().manual_seed(20261021)
    return torch.randn((rows, threads * owned), generator=generator), torch.linspace(-0.25, 0.25, rows)


def _oracle(owned, seed, kind, clear, packed):
    # owned is [logical output, owned input position, participating thread].
    rows, count, threads = owned.shape

    def combine(a, b):
        return (a.double() + b.double()).float() if kind == "sum" else torch.fmax(a, b)

    identity = 0.0 if kind == "sum" else -float("inf")
    accumulator = torch.full((rows, threads), identity)
    if packed:
        for group in range(count // 8):
            offset = group * 8
            four = combine(owned[:, offset : offset + 4], owned[:, offset + 4 : offset + 8])
            two = combine(four[:, :2], four[:, 2:])
            scalar = combine(two[:, 0], two[:, 1])
            accumulator = scalar if count == 8 else combine(accumulator, scalar)
    else:
        for i in range(count):
            accumulator = combine(accumulator, owned[:, i])
    offset = threads // 2
    while offset:
        accumulator = combine(accumulator, accumulator[:, torch.arange(threads) ^ offset])
        offset //= 2
    result = accumulator[:, 0]
    return result if clear else combine(seed, result)


def _check_source(source, kind, local, warp):
    if local or warp:
        assert "#include <tl_templates/musa/common/reduce.h>" in source
    assert ("tl::reduce_burst_" + kind + "4(" in source) is local
    assert ("tl::AllReduce<tl::ReduceBurst" in source) is warp
    assert "mute::" not in source and "mutlass::" not in source


@pytest.mark.parametrize("kind", ["sum", "max"])
@pytest.mark.parametrize("rows", [2, 4, 6, 8])
@pytest.mark.parametrize("owned", [4, 8, 16])
@pytest.mark.parametrize("threads", [4, 32, 128])
@pytest.mark.parametrize("clear", [False, True])
@tilelang.testing.requires_musa
def test_reduce_burst_values(kind, rows, owned, threads, clear):
    compiled = _compile(_kernel(kind, rows, threads, owned, clear))
    _check_source(compiled.get_kernel_source(), kind, owned >= 8, clear and threads <= 32)
    a, seed = _inputs(rows, threads, owned)
    actual = compiled(a.to("musa"), seed.to("musa")).cpu()
    expected = _oracle(a.reshape(rows, owned, threads), seed, kind, clear, packed=owned >= 8)
    if kind == "sum":
        torch.testing.assert_close(actual.view(torch.int32), expected.contiguous().view(torch.int32), atol=0, rtol=0)
    else:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["sum", "max"])
@pytest.mark.parametrize("layout", ["strided", "shifted", "aligned_shift", "contiguous"])
@pytest.mark.parametrize("threads", [32, 128])
@tilelang.testing.requires_musa
def test_reduce_burst_layout_fallbacks(kind, layout, threads):
    rows, owned = 4, 8
    compiled = _compile(_kernel(kind, rows, threads, owned, layout=layout))
    local = layout in ("contiguous", "aligned_shift")
    _check_source(compiled.get_kernel_source(), kind, local, threads == 32)
    a, seed = _inputs(rows, threads, owned)
    expected = _oracle(a.reshape(rows, owned, threads), seed, kind, True, packed=local)
    actual = compiled(a.to("musa"), seed.to("musa")).cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["sum", "max"])
@pytest.mark.parametrize("threads", [32, 128])
@tilelang.testing.requires_musa
def test_reduce_burst_batch_keeps_existing_collective(kind, threads):
    rows, owned = 8, 16
    compiled = _compile(_kernel(kind, rows, threads, owned, batch=4))
    _check_source(compiled.get_kernel_source(), kind, local=True, warp=False)
    a, seed = _inputs(rows, threads, owned)
    expected = _oracle(a.reshape(rows, owned, threads), seed, kind, True, packed=True)
    torch.testing.assert_close(compiled(a.to("musa"), seed.to("musa")).cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["sum", "max"])
@tilelang.testing.requires_musa
def test_reduce_burst_defaults_to_disabled(kind):
    kernel = _kernel(kind, 4, 32, 8)
    default, disabled = _compile(kernel, None), _compile(kernel, False)
    assert default.get_kernel_source() == disabled.get_kernel_source()
    _check_source(default.get_kernel_source(), kind, local=False, warp=False)
    a, seed = _inputs(4, 32, 8)
    expected = _oracle(a.reshape(4, 8, 32), seed, kind, True, packed=False)
    torch.testing.assert_close(default(a.to("musa"), seed.to("musa")).cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "dtype,kind",
    [("float16", "sum"), ("bfloat16", "max"), ("int32", "sum"), ("float32", "min"), ("float32", "abssum"), ("float32", "absmax")],
)
@tilelang.testing.requires_musa
def test_reduce_burst_leaves_other_paths_unchanged(dtype, kind):
    kernel = _kernel(kind, 4, 32, 8, dtype=dtype)
    enabled, disabled = _compile(kernel), _compile(kernel, False)
    assert enabled.get_kernel_source() == disabled.get_kernel_source()


@pytest.mark.parametrize("owned", [8, 16])
@tilelang.testing.requires_musa
def test_reduce_burst_signed_zero_tree(owned):
    reference = """
#include <musa_runtime.h>
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
#include <musa_burst.h>
#endif
namespace independent_reduce {
__device__ __forceinline__ float4 add4(float4 a, float4 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::add(a, b);
#else
  return float4{a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w};
#endif
}
__device__ __forceinline__ float2 add2(float2 a, float2 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::add(a, b);
#else
  return float2{a.x+b.x, a.y+b.y};
#endif
}
}
// Independent SDK composition, with no TileLang template dependency. Zero
// sign is an SDK/compiler behavior, not a new software IEEE policy here.
__device__ __forceinline__ void zero_reduce_sdk(const float *a, float *out, int owned) {
  float result[4];
  int tx = threadIdx.x;
#pragma unroll
  for (int row = 0; row < 4; ++row) {
    float value = 0.0f;
#pragma unroll
    for (int group = 0; group < owned / 8; ++group) {
      int base = row * 32 * owned + group * 8 * 32 + tx;
      float4 first{a[base], a[base+32], a[base+64], a[base+96]};
      float4 second{a[base+128], a[base+160], a[base+192], a[base+224]};
      auto four = independent_reduce::add4(first, second);
      auto two = independent_reduce::add2(float2{four.x, four.y}, float2{four.z, four.w});
      float scalar = two.x + two.y;
      value = owned == 8 ? scalar : value + scalar;
    }
    result[row] = value;
  }
  float4 value{result[0], result[1], result[2], result[3]};
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) {
    float4 other{__shfl_xor_sync(0xffffffff, value.x, offset),
                 __shfl_xor_sync(0xffffffff, value.y, offset),
                 __shfl_xor_sync(0xffffffff, value.z, offset),
                 __shfl_xor_sync(0xffffffff, value.w, offset)};
    value = independent_reduce::add4(value, other);
  }
  if (tx == 0) { out[4]=value.x; out[5]=value.y; out[6]=value.z; out[7]=value.w; }
}
"""

    @T.prim_func
    def kernel(A: T.Tensor((4, 32 * owned), "float32"), O: T.Tensor((2, 4), "float32")):
        with T.Kernel(1, threads=32):
            values = T.alloc_fragment((4, 32 * owned), "float32")
            result = T.alloc_fragment((4,), "float32")
            T.annotate_layout(
                {
                    values: T.Fragment(values.shape, lambda i, j: (j % 32, i * owned + j // 32)),
                    result: T.Fragment(result.shape, lambda i, rep: (rep, i), replicate=32),
                }
            )
            T.copy(A, values, prefer_instruction="sync")
            T.reduce_sum(values, result, dim=1)
            T.copy(result, O[0, :], prefer_instruction="sync")
            T.import_source(reference)
            T.call_extern("handle", "zero_reduce_sdk", A.data, O.data, owned)

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1], pass_configs={_CONFIG: True})
    actual = compiled(torch.full((4, 32 * owned), -0.0, device="musa")).cpu().view(torch.int32)
    torch.testing.assert_close(actual[0], actual[1], atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["sum", "max"])
@tilelang.testing.requires_musa
def test_reduce_burst_reference_layout(kind):
    # The actual develop fixture: 512 threads, two outputs per thread,
    # 16 consecutive owned inputs and four adjacent threads per output.
    operation = T.reduce_sum if kind == "sum" else T.reduce_max

    @T.prim_func
    def kernel(A: T.Tensor((256, 64), "float32"), S: T.Tensor((256,), "float32"), O: T.Tensor((256,), "float32")):
        with T.Kernel(1, threads=512):
            values = T.alloc_fragment((256, 64), "float32")
            result = T.alloc_fragment((256,), "float32")
            T.annotate_layout({values: T.Fragment(values.shape, lambda i, j: ((i // 2) * 4 + j // 16, (i % 2) * 16 + j % 16))})
            T.copy(A, values, prefer_instruction="sync")
            operation(values, result, dim=1)
            T.copy(result, O, prefer_instruction="sync")

    compiled = _compile(kernel)
    _check_source(compiled.get_kernel_source(), kind, local=True, warp=True)
    assert "float2" in compiled.get_kernel_source()
    a, seed = _inputs(256, 4, 16)
    owned = a.reshape(256, 4, 16).transpose(1, 2)
    expected = _oracle(owned, seed, kind, True, packed=True)
    torch.testing.assert_close(compiled(a.to("musa"), seed.to("musa")).cpu(), expected, atol=0, rtol=0)
