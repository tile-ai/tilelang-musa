import tilelang.language as T
"""Wide MUSA expressions tested without vector-width legalization masking gaps."""

import ctypes

import pytest
import torch

import tilelang
import tilelang.language as T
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


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["int16", "uint16"])
def test_parallel_short_broadcast_bitwise_not(dtype):
    mask = -1 if dtype == "int16" else 65535

    @T.prim_func
    def kernel(A: T.Tensor((4096,), dtype), B: T.Tensor((4096,), dtype)):
        with T.Kernel(1, threads=512):
            for i in T.Parallel(4096):
                B[i] = T.bitwise_xor(A[i], T.cast(mask, dtype))

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    assert "tl::make_vector<" in compiled.get_kernel_source()
    values = torch.arange(-2048, 2048, dtype=torch.int32).to(getattr(torch, dtype))
    expected = torch.bitwise_not(values.to(torch.int32)).to(values.dtype)
    torch.testing.assert_close(compiled(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_parallel_uint8x16_bitwise_codegen_and_values():
    @T.prim_func
    def kernel(A: T.Tensor((4096,), T.uint8), B: T.Tensor((4096,), T.uint8), C: T.Tensor((4096,), T.uint8)):
        with T.Kernel(1, threads=256):
            for index in T.Parallel(4096):
                C[index] = T.bitwise_and(A[index], B[index])

    compiled = tilelang.compile(kernel, target="musa", out_idx=[2])
    source = compiled.get_kernel_source()
    assert "uint4" in source
    assert "tl::robust_desc_t" not in source
    generator = torch.Generator().manual_seed(2333)
    a, b = [torch.randint(0, 256, (4096,), generator=generator, dtype=torch.uint8) for _ in range(2)]
    torch.testing.assert_close(compiled(a.to("musa"), b.to("musa")).cpu(), torch.bitwise_and(a, b), rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "dtype,lanes",
    [("float8_e4m3fn", width) for width in (2, 4, 8, 16, 32)]
    + [(dtype, width) for dtype in ("float16", "float32") for width in (2, 4, 8, 16)],
)
def test_explicit_vectorized_add_lanes(dtype, lanes):
    @T.prim_func
    def kernel(A: T.Tensor((lanes,), dtype), B: T.Tensor((lanes,), dtype)):
        with T.Kernel(1, threads=1):
            for i in T.vectorized(lanes):
                B[i] = A[i] + A[i]

    compiled = tilelang.compile(
        kernel,
        target="musa",
        out_idx=[1],
        pass_configs={"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True, "tl.disable_thread_storage_sync": True},
    )
    source = compiled.get_kernel_source()
    assert "float32x16" not in source and "float32x32" not in source
    a = torch.randn(lanes, generator=torch.Generator().manual_seed(2333)).to(getattr(torch, dtype))
    expected = (a.float() + a.float()).to(a.dtype)
    torch.testing.assert_close(compiled(a.to("musa")).cpu().float(), expected.float(), atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("lanes", [4, 32])
def test_nonconstant_int8_broadcast_in_explicit_loop(lanes):
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=128):
            a = T.alloc_local((64,), T.int8)
            b = T.alloc_var(T.int8)
            for i in T.vectorized(lanes):
                a[i] = b

    # Keep the original non-literal local Broadcast compile-only contract.
    tilelang.compile(kernel, target="musa")


@tilelang.testing.requires_musa
def test_explicit_vectorized_infinity_codegen():
    @T.prim_func
    def kernel(A: T.Tensor((4,), T.float32)):
        with T.Kernel(1, threads=128):
            for i in T.vectorized(4):
                A[i] = T.infinity(T.float32)

    source = tilelang.compile(kernel, target="musa").get_kernel_source()
    assert "float4" in source


def _vectorized_prefix_kernel(dtype, lanes, single_writer):
    @T.prim_func
    def kernel(A: T.Tensor((64,), dtype)):
        with T.Kernel(1, threads=256):
            if not single_writer or T.get_thread_binding() == 0:
                for i in T.vectorized(lanes):
                    A[i] = T.cast(i + 1, dtype)

    return kernel


_E8_PREFIX_REFERENCE = """
#include <musa_fp8.h>
__device__ __forceinline__ void e8_prefix_reference(unsigned char *out, int lanes) {
  for (int i = 0; i < 64; ++i) {
    out[i] = 0xa5;
    if (i < lanes) {
      __mt_fp8_e8m0 value(static_cast<float>(i + 1));
      static_assert(sizeof(value) == 1, "FP8 storage must occupy one byte");
      __builtin_memcpy(out + i, &value, 1);
    }
  }
}
"""


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["uint8", "uint64", "int8", "int64", "float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu"])
@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
def test_vectorized_prefix_store_all_dtypes(dtype, lanes):
    # Retain the original 256-thread overlapping-store graph, compile only.
    tilelang.compile(_vectorized_prefix_kernel(dtype, lanes, False), target="musa")
    compiled = tilelang.compile(_vectorized_prefix_kernel(dtype, lanes, True), target="musa")
    torch_dtype = getattr(torch, dtype)
    data = torch.empty((64,), dtype=torch_dtype, device="musa")
    data.view(torch.uint8).fill_(0xA5)
    compiled(data)
    actual = data.view(torch.uint8).cpu()
    if dtype == "float8_e8m0fnu":

        @T.prim_func
        def native(O: T.Tensor((64,), T.uint8)):
            with T.Kernel(1, threads=1):
                T.import_source(_E8_PREFIX_REFERENCE)
                T.call_extern("handle", "e8_prefix_reference", O.data, lanes)

        # Do not assume PyTorch's E8M0 rounding matches the SDK constructor.
        expected = tilelang.compile(native, target="musa", out_idx=[0])().cpu()
    else:
        expected = torch.full((64 * data.element_size(),), 0xA5, dtype=torch.uint8)
        expected.view(torch_dtype)[:lanes] = torch.arange(1, lanes + 1).to(torch_dtype)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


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


@pytest.mark.parametrize("lanes", [8, 16, 32])
@tilelang.testing.requires_musa
def test_wide_int32_ramp(lanes):
    module = _build(_function("int32", lanes, "ramp"))
    a = torch.arange(lanes, dtype=torch.int32) - 100
    actual = _run(module, a, a, 0)
    torch.testing.assert_close(actual.cpu(), a[0] + 3 * torch.arange(lanes, dtype=torch.int32), atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_eight_lane_unsigned_ramp_preserves_wraparound_bits():
    # The raw module takes addresses, so int32 tensors carry uint32 bits
    # without depending on torch's unsigned GPU arithmetic support.
    module = _build(_function("uint32", 8, "ramp"))
    values = torch.full((8,), -1, dtype=torch.int32)
    actual = _run(module, values, values, 0)
    expected = ((2**32 - 1 + 3 * torch.arange(8, dtype=torch.int64)) & 0xFFFFFFFF).to(torch.int32)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", ["int32", "uint32"])
@tilelang.testing.requires_musa
def test_eight_lane_integer_arithmetic_storage(dtype):
    a = torch.arange(8, dtype=torch.int32) - 100 if dtype == "int32" else torch.full((8,), -1, dtype=torch.int32)
    b = torch.full((8,), 3, dtype=torch.int32)
    actual = _run(_build(_function(dtype, 8, "arithmetic")), a, b, 0)
    expected = (a.to(torch.int64) + b.to(torch.int64)).to(torch.int32)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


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


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
@pytest.mark.parametrize("operation", ["ramp", "arithmetic", "reverse", "broadcast"])
@tilelang.testing.requires_musa
def test_eight_lane_64bit_index_expressions(dtype, operation):
    # Keep addresses above 32 bits so truncated index arithmetic is observable.
    a = torch.arange(8, dtype=torch.int64) + 2**40
    b = torch.full((8,), 7, dtype=torch.int64)
    module = _build(_function(dtype, 8, operation))
    source = module.inspect_source("musa")
    assert f"tl::{dtype}x8" in source
    actual = _run(module, a, b, 0).cpu()
    expected = {
        "ramp": a[0] + 3 * torch.arange(8, dtype=torch.int64),
        "arithmetic": a + b,
        "reverse": a.flip(0),
        "broadcast": a[0].expand(8),
    }[operation]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["uint32", "int8", "uint8"])
@pytest.mark.parametrize("lanes", [2, 4])
def test_integer_vector_select(dtype, lanes):
    @T.prim_func
    def kernel(
        predicate: T.Tensor((128, lanes), T.int32),
        lhs: T.Tensor((128, lanes), dtype),
        rhs: T.Tensor((128, lanes), dtype),
        output: T.Tensor((128, lanes), dtype),
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            index = T.Ramp(0, 1, lanes)
            output[tx, index] = T.Select(predicate[tx, index] != 0, lhs[tx, index], rhs[tx, index])

    compiled = tilelang.compile(kernel, target="musa", out_idx=[3])
    source = compiled.get_kernel_source()
    widths = []

    def collect_store(node):
        if isinstance(node, tirx.BufferStore) and node.buffer.scope() == "global":
            widths.append(tvm.DataType(node.value.dtype).lanes)

    for func in compiled.artifact.device_mod.functions.values():
        tirx.stmt_functor.post_order_visit(func.body, collect_store)
    assert widths == [lanes]
    assert source.count("?") >= lanes
    indices = torch.arange(128 * lanes, dtype=torch.int64).reshape(128, lanes)
    a = (indices * 7 - 97).to(getattr(torch, dtype))
    b = (indices * -3 + 5).to(a.dtype)
    predicate = (indices % 3 == 1).to(torch.int32)
    # UInt32 comparisons/where are not provided by every Torch build. Its
    # complete value range fits Int64, preserving all candidate result bits.
    expected = torch.where(predicate != 0, a.to(torch.int64), b.to(torch.int64)).to(a.dtype)
    actual = compiled(predicate.to("musa"), a.to("musa"), b.to("musa")).cpu()
    torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_scalar_select_preserves_nested_lazy_expression():
    @T.prim_func
    def kernel(source: T.Tensor((128,), T.float32), output: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            output[tx] = T.Select(source[tx] > 0, T.if_then_else(source[tx] < 2, source[tx], 2.0), -1.0)

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    source = compiled.get_kernel_source()
    assert "select_vec" not in source and " ? " in source
    values = torch.tensor([-3.0, -0.0, 0.0, 0.5, 1.0, 2.0, 3.0, float("inf")]).repeat(16)
    expected = torch.where(values > 0, values.clamp_max(2.0), -1.0)
    torch.testing.assert_close(compiled(values.to("musa")).cpu(), expected, rtol=0, atol=0)
