import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.language.builtin as common_builtin
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tilelang.backend.target import determine_target
from tvm import tirx


_OPS = {
    "shfl_sync": "shfl_sync",
    "shfl_up": "shfl_up_sync",
    "shfl_down": "shfl_down_sync",
    "shfl_xor": "shfl_xor_sync",
}
_DTYPES = (
    "bool",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
)
_TARGET = "musa"


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_single_warp_broadcast_and_legacy_xor():
    @T.prim_func
    def kernel(output: T.Tensor((32, 2), T.int32)):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            output[tx, 0] = T.shfl_sync(tx * 10, 31)
            output[tx, 1] = T.shfl_xor(tx, 1)

    compiled = tilelang.compile(kernel, target=_TARGET, out_idx=[0])
    source = compiled.get_kernel_source()
    assert "tl::shfl_sync<" in source
    assert "tl::shfl_xor_sync<" in source
    expected = torch.stack([torch.full((32,), 310, dtype=torch.int32), torch.arange(32, dtype=torch.int32) ^ 1], dim=1)
    torch.testing.assert_close(compiled().cpu(), expected, rtol=0, atol=0)


def _lower(func, pass_configs=None):
    target = determine_target(_TARGET, return_object=True)
    with target, tvm.transform.PassContext(config=pass_configs or {}):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _check_source(source, name):
    assert "#include <tl_templates/musa/common/builtin.h>" in source
    assert source.count(f"tl::{_OPS[name]}<") == 1
    assert "__syncthreads" not in source
    assert "tl::sync_warp(" not in source
    assert "wait_sqmma" not in source
    assert "cp_async_wait" not in source


def _assert_bits(actual, expected):
    torch.testing.assert_close(actual.cpu().view(torch.uint8), expected.contiguous().view(torch.uint8), atol=0, rtol=0)


def _input(dtype, threads=128):
    # Floating-point payloads include signed zero, infinities and NaNs. Compare
    # raw bytes: shuffle must move bits, not numerically convert the value.
    if dtype in ("float16", "bfloat16"):
        bits = [0, -32768, 1, 0x3555, 0x7C00, 0x7E35, 0x7F80, 0x7FC5]
        values = torch.tensor([bits[i % len(bits)] for i in range(threads)], dtype=torch.int16)
        return values.view(getattr(torch, dtype))
    if dtype == "float32":
        bits = [0, -(1 << 31), 1, 0x3F800000, 0x7F800000, 0x7FC12345, -1, 0x12345678]
        return torch.tensor([bits[i % len(bits)] for i in range(threads)], dtype=torch.int32).view(torch.float32)
    if dtype == "float64":
        bits = [0, -(1 << 63), 1, 0x3FF0000000000000, 0x7FF0000000000000, 0x7FF8123456789ABC, -1, 0x123456789ABC]
        return torch.tensor([bits[i % len(bits)] for i in range(threads)], dtype=torch.int64).view(torch.float64)
    if dtype == "bool":
        return torch.tensor([i % 3 == 0 for i in range(threads)], dtype=torch.bool)
    bits = torch.iinfo(getattr(torch, dtype)).bits
    unsigned = dtype.startswith("uint")
    values = [(1 << (bits - 1)) + i if unsigned else i - threads for i in range(threads)]
    if bits == 8:
        values = [value % 256 if unsigned else (value + 128) % 256 - 128 for value in values]
    elif bits == 64 and not unsigned:
        values = [-(1 << 50) + i * 0x1234567 for i in range(threads)]
    return torch.tensor(values, dtype=getattr(torch, dtype))


def _expected(name, src, width=32, arg=1):
    indices = []
    for tx in range(src.numel()):
        lane = tx % width
        base = tx - lane
        if name == "shfl_sync":
            other = arg % width
        elif name == "shfl_up":
            other = lane - arg if lane >= arg else lane
        elif name == "shfl_down":
            other = lane + arg if lane + arg < width else lane
        else:
            other = lane ^ arg
            other = other if other < width else lane
        indices.append(base + other)
    # CPU index_select is not implemented for all unsigned dtypes. Gather
    # bytes instead, preserving the exact scalar representations.
    itemsize = src.element_size()
    byte_indices = torch.tensor([index * itemsize + byte for index in indices for byte in range(itemsize)])
    return src.view(torch.uint8).index_select(0, byte_indices).view(src.dtype)


def _kernel(name, dtype="int32", threads=128, width=None, arg=1):
    shuffle = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((threads,), dtype), dst: T.Tensor((threads,), dtype)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            if width is None:
                dst[tx] = shuffle(src[tx], arg)
            else:
                dst[tx] = shuffle(src[tx], arg, width=width)

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_warp_shuffle_common_export():
    for name, intrinsic in _OPS.items():
        shuffle = getattr(T, name)
        assert shuffle is getattr(M, name)
        common_shuffle = getattr(common_builtin, name)
        assert name in M.__all__
        for dtype in _DTYPES:
            value = tirx.Var("value", dtype)
            call = shuffle(value, 1)
            # A MUSA compatibility wrapper may be a distinct callable, but
            # the common signature must still produce the same intrinsic.
            tvm.ir.assert_structural_equal(call, common_shuffle(value, 1))
            if name == "shfl_sync" and dtype.startswith(("float", "bfloat")):
                legacy_call = shuffle(0xFFFFFFFF, value, 1)
                tvm.ir.assert_structural_equal(legacy_call, call)
            assert call.op.name == f"tl.{intrinsic}"
            assert str(call.dtype) == dtype
            assert int(call.args[0]) == 0xFFFFFFFF
            assert str(call.args[0].dtype) == "uint32"
            assert int(call.args[3]) == 32
            mask = tirx.Var("mask", "uint32")
            lane = tirx.Var("lane", "int32")
            width = tirx.Var("width", "int32")
            call = shuffle(value, lane, width=width, mask=mask)
            assert call.args[0].same_as(mask)
            assert call.args[2].same_as(lane)
            assert call.args[3].same_as(width)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_warp_shuffle_scalar_types(name, dtype):
    func = _kernel(name, dtype)
    _check_source(_lower(func), name)
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input(dtype)
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    _assert_bits(actual, _expected(name, src))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("width", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("threads", [32, 256])
def test_warp_shuffle_subgroups(name, width, threads):
    # For XOR use a source within the subgroup. MTCC 5.3 has different
    # constant/dynamic-width behavior for XOR offsets beyond that subgroup;
    # this thin binding forwards the SDK rather than imposing a fallback.
    arg = 0 if name == "shfl_xor" and width == 1 else 1
    func = _kernel(name, threads=threads, width=width, arg=arg)
    _check_source(_lower(func), name)
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input("int32", threads)
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    _assert_bits(actual, _expected(name, src, width, arg))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("arg", [0, 7, 31])
def test_warp_shuffle_offsets(name, arg):
    func = _kernel(name, arg=arg)
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input("int32")
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    _assert_bits(actual, _expected(name, src, arg=arg))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
def test_warp_shuffle_dynamic_arguments(name):
    shuffle = getattr(T, name)

    @T.prim_func
    def kernel(
        src: T.Tensor((128,), T.int64),
        dst: T.Tensor((128,), T.int64),
        masks: T.Tensor((4,), T.uint32),
        args: T.Tensor((4,), T.int32),
        widths: T.Tensor((4,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            warp = tx // 32
            dst[tx] = shuffle(src[tx], args[warp], width=widths[warp], mask=masks[warp])

    _check_source(_lower(kernel), name)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input("int64")
    args = [0, 1, 3, 7]
    widths = [4, 8, 16, 32]
    actual = compiled(
        src.to("musa"),
        torch.full((4,), 0xFFFFFFFF, dtype=torch.uint32, device="musa"),
        torch.tensor(args, dtype=torch.int32, device="musa"),
        torch.tensor(widths, dtype=torch.int32, device="musa"),
    )
    torch.musa.synchronize()
    expected = torch.cat([_expected(name, src[i * 32 : (i + 1) * 32], widths[i], args[i]) for i in range(4)])
    _assert_bits(actual, expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dynamic_mask", [False, True])
def test_warp_shuffle_partial_active_warp(name, dynamic_mask):
    shuffle = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), T.int32), masks: T.Tensor((4,), T.uint32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if tx % 32 < 16:
                if dynamic_mask:
                    dst[tx] = shuffle(src[tx], 1, width=16, mask=masks[tx // 32])
                else:
                    dst[tx] = shuffle(src[tx], 1, width=16, mask=0xFFFF)
            else:
                dst[tx] = -999

    source = _lower(kernel)
    _check_source(source, name)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input("int32")
    actual = compiled(src.to("musa"), torch.full((4,), 0xFFFF, dtype=torch.uint32, device="musa"))
    torch.musa.synchronize()
    expected = _expected(name, src, 16)
    for warp in range(4):
        expected[warp * 32 + 16 : (warp + 1) * 32] = -999
    _assert_bits(actual, expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("lower_non_predicated", [False, True])
def test_predicated_store_keeps_warp_shuffle_in_branch(name, enabled, lower_non_predicated):
    shuffle = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), T.int32), flag: T.int32):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if flag != 0 and tx < 32:
                dst[tx] = shuffle(src[tx], 1)

    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: lower_non_predicated,
    }
    source = _lower(kernel, pass_configs)
    _check_source(source, name)
    assert source.rfind("if (", 0, source.index(f"tl::{_OPS[name]}<")) != -1
    compiled = tilelang.compile(kernel, out_idx=[], target=_TARGET, execution_backend="tvm_ffi", pass_configs=pass_configs)
    src = _input("int32")
    expected = torch.full((128,), -999, dtype=torch.int32)
    actual = expected.to("musa")
    compiled(src.to("musa"), actual, int(enabled))
    torch.musa.synchronize()
    if enabled:
        expected[:32] = _expected(name, src)[:32]
    _assert_bits(actual, expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
def test_unused_warp_shuffle_is_preserved(name):
    shuffle = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            shuffle(src[tx], 1)
            dst[tx] = src[tx]

    _check_source(_lower(kernel), name)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input("int32")
    _assert_bits(compiled(src.to("musa")), src)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("width", [0, 3, 256])
def test_warp_shuffle_rejects_invalid_constant_width(name, width):
    with pytest.raises(Exception, match="shuffle width must be a power of two"):
        _lower(_kernel(name, width=width))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", ["int32x2", "float32x2", "float8_e4m3fn"])
def test_warp_shuffle_rejects_unsupported_value(name, dtype):
    with pytest.raises(Exception, match="MUSA shuffle requires a supported scalar"):
        _lower(_kernel(name, dtype=dtype))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["int32", "int64", "float16", "bfloat16", "float64"])
def test_warp_shuffle_combined(dtype):
    @T.prim_func
    def kernel(src: T.Tensor((128,), dtype), dst: T.Tensor((4, 128), dtype)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            dst[0, tx] = T.shfl_sync(src[tx], 1)
            dst[1, tx] = T.shfl_up(src[tx], 1)
            dst[2, tx] = T.shfl_down(src[tx], 1)
            dst[3, tx] = T.shfl_xor(src[tx], 1)

    source = _lower(kernel)
    for name in _OPS:
        _check_source(source, name)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input(dtype)
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    expected = torch.stack([_expected(name, src) for name in _OPS])
    _assert_bits(actual, expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
def test_warp_shuffle_coexists_with_legacy_tir_shuffle(name):
    shuffle = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            legacy = T.tvm_warp_shuffle(T.uint32(0xFFFFFFFF), src[tx], 0, 32, 32)
            dst[tx] = shuffle(legacy, 1)

    source = _lower(kernel)
    _check_source(source, name)
    assert "#define __shfl_sync" in source
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input("int32")
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    _assert_bits(actual, _expected(name, _expected("shfl_sync", src, arg=0)))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("control", ["mask", "lane", "width"])
def test_warp_shuffle_rejects_float_controls(name, control):
    shuffle = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if control == "mask":
                dst[tx] = shuffle(src[tx], 1, mask=T.float32(1))
            elif control == "lane":
                dst[tx] = shuffle(src[tx], T.float32(1))
            else:
                dst[tx] = shuffle(src[tx], 1, width=T.float32(32))

    with pytest.raises(Exception, match="mask, lane/delta and width must be scalar integers"):
        _lower(kernel)
