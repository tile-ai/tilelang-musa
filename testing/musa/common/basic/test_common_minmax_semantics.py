"""MUSA min/max follow scalar SDK behavior, including exceptional inputs."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


_DTYPES = ("float16", "bfloat16", "float32", "float64")
_NATIVE = {
    "float16": ("half", "__hmax", "__hmin"),
    "bfloat16": ("mt_bfloat16", "__hmax", "__hmin"),
    "float32": ("float", "fmaxf", "fminf"),
    "float64": ("double", "fmax", "fmin"),
}


def _compile(func, outputs=(2,)):
    return tilelang.compile(func, target={"kind": "musa"}, execution_backend="tvm_ffi", out_idx=list(outputs))


def _assert_bits(actual, expected):
    integer = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32, torch.float64: torch.int64}[
        actual.dtype
    ]
    torch.testing.assert_close(actual.contiguous().view(integer), expected.contiguous().view(integer), atol=0, rtol=0)


def _pairs(dtype, size):
    # Cartesian pairs exercise both argument orders, both zero signs, distinct
    # quiet/signaling NaNs, infinities and subnormal/normal boundaries.
    bits = {
        "float16": [0, 0x8000, 0x3C00, 0xBC00, 0x7E11, 0xFE23, 0x7C01, 0x7C00, 0xFC00, 1, 0x8001, 0x03FF, 0x0400],
        "bfloat16": [0, 0x8000, 0x3F80, 0xBF80, 0x7FC1, 0xFFC3, 0x7F81, 0x7F80, 0xFF80, 1, 0x8001, 0x007F, 0x0080],
        "float32": [
            0,
            0x80000000,
            0x3F800000,
            0xBF800000,
            0x7FC00123,
            0xFFC00456,
            0x7F800001,
            0x7F800000,
            0xFF800000,
            1,
            0x80000001,
            0x007FFFFF,
            0x00800000,
        ],
        "float64": [
            0,
            0x8000000000000000,
            0x3FF0000000000000,
            0xBFF0000000000000,
            0x7FF8000000000123,
            0xFFF8000000000456,
            0x7FF0000000000001,
            0x7FF0000000000000,
            0xFFF0000000000000,
            1,
            0x8000000000000001,
            0x000FFFFFFFFFFFFF,
            0x0010000000000000,
        ],
    }[dtype]
    width = torch.finfo(getattr(torch, dtype)).bits
    integer = getattr(torch, "int" + str(width))
    pattern = torch.tensor([v if v < 1 << (width - 1) else v - (1 << width) for v in bits], dtype=integer).view(getattr(torch, dtype))
    values = (pattern.repeat_interleave(len(bits)), pattern.repeat(len(bits)))
    return [v.repeat((size + len(v) - 1) // len(v))[:size] for v in values]


def _native_prelude(dtype, warp=False):
    native, maximum, minimum = _NATIVE[dtype]
    if warp:
        # Match the existing half shuffle transport, not a new NaN-payload
        # policy. Arithmetic itself calls the SDK independently of tl::.
        shuffle = (
            "static_cast<U>(__shfl_xor_sync(0xffffffffu, static_cast<float>(v), offset))"
            if dtype in _DTYPES[:2]
            else "__shfl_xor_sync(0xffffffffu, v, offset)"
        )
        body = f"""
  U hi = a[tx], lo = hi;
  for (int offset = 16; offset > 0; offset >>= 1) {{
    U v = hi;
    hi = {maximum}(hi, {shuffle});
    v = lo;
    lo = {minimum}(lo, {shuffle});
  }}
  out[2 * size + tx] = hi;
  out[3 * size + tx] = lo;
"""
    else:
        body = f"""
  for (int j = 0; j < lanes; ++j) {{
    int i = tx * lanes + j;
    out[2 * size + i] = {maximum}(a[i], b[i]);
    out[3 * size + i] = {minimum}(a[i], b[i]);
  }}
"""
    return f"""
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <musa_bf16.h>
__device__ __forceinline__ void minmax_sdk_reference(
    const void *ap, const void *bp, void *output, int tx, int size, int lanes) {{
  using U = {native};
  auto a = static_cast<const U *>(ap);
  auto b = static_cast<const U *>(bp);
  auto out = static_cast<U *>(output);
  {body}
}}
"""


@pytest.mark.parametrize("dtype,lanes", [(d, n) for d in _DTYPES for n in (1, 2, 4, 8) if d != "float64" or n <= 4])
@pytest.mark.parametrize("form", ["ramp", "vectorized"])
@tilelang.testing.requires_musa
def test_ordinary_minmax_matches_sdk_bits(dtype, lanes, form):
    size = 2 * 128 * lanes
    prelude = _native_prelude(dtype)

    @T.prim_func
    def kernel(a: T.Tensor((size,), dtype), b: T.Tensor((size,), dtype), out: T.Tensor((4, size), dtype)):
        with T.Kernel(2, threads=128) as bx:
            T.import_source(prelude)
            tx = bx * 128 + T.get_thread_binding()
            if form == "ramp":
                if lanes == 1:
                    idx = tx
                else:
                    idx = T.Ramp(tx * lanes, 1, lanes)
                out[0, idx] = T.max(a[idx], b[idx])
                out[1, idx] = T.min(a[idx], b[idx])
            else:
                for j in T.vectorized(lanes):
                    idx = tx * lanes + j
                    out[0, idx] = T.max(a[idx], b[idx])
                    out[1, idx] = T.min(a[idx], b[idx])
            T.call_extern("handle", "minmax_sdk_reference", a.data, b.data, out.data, tx, size, lanes)

    compiled = _compile(kernel)
    source = compiled.get_kernel_source()
    assert "tl::max2(" not in source and "tl::min2(" not in source
    if dtype in _DTYPES[:2]:
        assert "return __hmax(a, b);" in source and "return __hmin(a, b);" in source
        assert "return __hgt(" not in source and "return __hlt(" not in source
    a, b = _pairs(dtype, size)
    actual = compiled(a.to("musa"), b.to("musa")).cpu()
    _assert_bits(actual[:2], actual[2:])


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("threads", [32, 128])
@pytest.mark.parametrize("pattern", ["one_nan", "all_nan", "zeros", "infinities"])
@tilelang.testing.requires_musa
def test_warp_minmax_matches_sdk(dtype, threads, pattern):
    prelude = _native_prelude(dtype, warp=True)

    @T.prim_func
    def kernel(a: T.Tensor((threads,), dtype), out: T.Tensor((4, threads), dtype)):
        with T.Kernel(1, threads=threads):
            T.import_source(prelude)
            tx = T.get_thread_binding()
            out[0, tx] = T.warp_reduce_max(a[tx])
            out[1, tx] = T.warp_reduce_min(a[tx])
            T.call_extern("handle", "minmax_sdk_reference", a.data, a.data, out.data, tx, threads, 1)

    a = torch.ones(threads, dtype=getattr(torch, dtype))
    if pattern == "one_nan":
        a[31::32] = float("nan")
    elif pattern == "all_nan":
        a.fill_(float("nan"))
    elif pattern == "zeros":
        a.zero_()
        a[::2] = -0.0
    else:
        a[::32], a[31::32] = float("-inf"), float("inf")
    actual = _compile(kernel, (1,))(a.to("musa")).cpu()
    _assert_bits(actual[:2], actual[2:])
    if pattern == "one_nan":
        torch.testing.assert_close(actual[:2], torch.ones_like(actual[:2]), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("scope", ["shared", "fragment"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("pattern", ["negative_inf", "mixed", "one_nan"])
@tilelang.testing.requires_musa
def test_cummax_float_edges(dtype, scope, reverse, pattern):
    # Cross segment boundaries and cover the tail of a partial warp.
    size = 65

    @T.prim_func
    def kernel(a: T.Tensor((size,), dtype), out: T.Tensor((size,), dtype)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((size,), dtype)
            for i in T.Parallel(size):
                shared[i] = a[i]
            if scope == "fragment":
                fragment = T.alloc_fragment((size,), dtype)
                T.copy(shared, fragment)
                T.cummax(fragment, dim=0, reverse=reverse)
                T.copy(fragment, out)
            else:
                T.cummax(shared, dim=0, reverse=reverse)
                for i in T.Parallel(size):
                    out[i] = shared[i]

    a = torch.full((size,), -float("inf"), dtype=getattr(torch, dtype))
    if pattern != "negative_inf":
        a[8:56] = (torch.arange(48) % 13 - 7).to(a.dtype)
        a[40] = float("inf")
        if pattern == "one_nan":
            a[23], a[47] = float("nan"), float("nan")
    work = a.flip(0) if reverse else a
    # The native ordinary max family ignores a single NaN. Do not use
    # torch.cummax's NaN-propagating contract as an unrelated oracle.
    expected = torch.cummax(torch.where(torch.isnan(work), -float("inf"), work), 0).values
    if reverse:
        expected = expected.flip(0)
    actual = _compile(kernel, (1,))(a.to("musa")).cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("reverse", [False, True])
@tilelang.testing.requires_musa
def test_cummax_integer_identity_unchanged(dtype, reverse):
    size = 65

    @T.prim_func
    def kernel(a: T.Tensor((size,), dtype), out: T.Tensor((size,), dtype)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((size,), dtype)
            for i in T.Parallel(size):
                shared[i] = a[i]
            T.cummax(shared, dim=0, reverse=reverse)
            for i in T.Parallel(size):
                out[i] = shared[i]

    a = torch.full((size,), torch.iinfo(getattr(torch, dtype)).min, dtype=getattr(torch, dtype))
    actual = _compile(kernel, (1,))(a.to("musa")).cpu()
    torch.testing.assert_close(actual, a, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", _DTYPES[:2])
@pytest.mark.parametrize("name", ["reduce_max", "reduce_min", "reduce_absmax"])
@pytest.mark.parametrize("nan_propagate", [False, True])
@tilelang.testing.requires_musa
def test_local_reduce_nan_policy(dtype, name, nan_propagate):
    operation = getattr(T, name)

    @T.prim_func
    def kernel(a: T.Tensor((4, 8), dtype), out: T.Tensor((128, 4), dtype)):
        with T.Kernel(1, threads=128):
            values = T.alloc_local((4, 8), dtype)
            result = T.alloc_local((4,), dtype)
            for i in T.serial(4):
                for j in T.serial(8):
                    values[i, j] = a[i, j]
            operation(values, result, dim=1, nan_propagate=nan_propagate)
            for i in T.serial(4):
                out[T.get_thread_binding(), i] = result[i]

    a = torch.ones((4, 8), dtype=getattr(torch, dtype))
    a[0, -1], a[1, 0] = float("nan"), float("nan")
    a[2, 0], a[2, -1] = -float("inf"), float("inf")
    a[3].fill_(0)
    a[3, ::2] = -0.0
    work = a.abs() if name == "reduce_absmax" else a
    if not nan_propagate:
        identity = float("inf") if name == "reduce_min" else -float("inf")
        work = torch.where(torch.isnan(work), identity, work)
    expected = work.amin(1) if name == "reduce_min" else work.amax(1)
    actual = _compile(kernel, (1,))(a.to("musa")).cpu()
    torch.testing.assert_close(actual, expected.repeat(128, 1), atol=0, rtol=0, equal_nan=True)
