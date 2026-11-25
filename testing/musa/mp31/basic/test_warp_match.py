import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.language.builtin as common_builtin
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tvm import tirx


_OPS = ("match_any_sync", "match_all_sync")
_DTYPES = ("int32", "uint32", "int64", "uint64", "float32", "float64")
_MASKS = (0xFFFFFFFF, 0xFFFF, 0x55555555, 0x80000001, 0x80000000, 0)
_TARGET = {"kind": "musa", "arch": "mp_31"}
_SENTINEL = 0x12345678


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_single_warp_match_halves_and_all():
    @T.prim_func
    def kernel(output: T.Tensor((32, 3), T.int32)):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            output[tx, 0] = T.Cast(T.int32, T.match_any_sync(T.if_then_else(tx < 16, 1, 2)))
            output[tx, 1] = T.Cast(T.int32, T.match_all_sync(7))
            output[tx, 2] = T.Cast(T.int32, T.match_all_sync(tx))

    compiled = tilelang.compile(kernel, target=_TARGET, out_idx=[0])
    source = compiled.get_kernel_source()
    assert "tl::match_any_sync<" in source
    assert "tl::match_all_sync<" in source
    expected = torch.tensor([[0xFFFF if i < 16 else -0x10000, -1, 0] for i in range(32)], dtype=torch.int32)
    torch.testing.assert_close(compiled().cpu(), expected, rtol=0, atol=0)


def _lower(func, pass_configs=None):
    target = tvm.target.Target(_TARGET)
    with target, tvm.transform.PassContext(config=pass_configs or {}):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _check_source(source, name):
    assert "#include <tl_templates/musa/common/builtin.h>" in source
    assert source.count(f"tl::{name}<") == 1
    assert "__syncthreads" not in source
    assert "tl::sync_warp(" not in source
    assert "wait_sqmma" not in source
    assert "cp_async_wait" not in source


def _assert_bits(actual, expected):
    torch.testing.assert_close(actual.cpu().view(torch.uint8), expected.contiguous().view(torch.uint8), atol=0, rtol=0)


def _input(dtype="int32", threads=128, pattern="groups"):
    width = torch.empty((), dtype=getattr(torch, dtype)).element_size() * 8
    values = []
    for tx in range(threads):
        group = 0 if pattern == "same" else tx % 32 if pattern == "unique" else tx % 4
        key = tx // 32 * 32 + group
        if dtype == "float32":
            value = 0x3F800000 + key
        elif dtype == "float64":
            # Distinguish values solely in their high 32 bits.
            value = 0x3FF0000000001234 + (key << 32)
        elif width == 64:
            value = (1 << 63) | (key << 40) | 0x1234
        else:
            value = (1 << 31) | key
        if value >= 1 << (width - 1):
            value -= 1 << width
        values.append(value)
    raw = torch.tensor(values, dtype=torch.int32 if width == 32 else torch.int64)
    return raw.view(getattr(torch, dtype))


def _expected(name, src, masks=None, active_masks=None):
    # Oracle for MP31 native 32-lane warps only. Compare raw representations,
    # including NaN payloads and signed zeros, as the SDK float overloads do.
    width = src.element_size() * 8
    raw = src.view(torch.int32 if width == 32 else torch.int64).tolist()
    keys = [value & ((1 << width) - 1) for value in raw]
    masks = masks if masks is not None else [0xFFFFFFFF] * (len(raw) // 32)
    active_masks = active_masks if active_masks is not None else [0xFFFFFFFF] * len(masks)
    result = []
    for warp, (mask, active) in enumerate(zip(masks, active_masks)):
        selected = mask & active
        for lane in range(32):
            if not active & (1 << lane):
                result.append(_SENTINEL)
            elif not selected & (1 << lane):
                # Current SDK wrappers return zero in mask-excluded lanes.
                result.append(0)
            else:
                matches = sum(
                    1 << other for other in range(32) if selected & (1 << other) and keys[warp * 32 + lane] == keys[warp * 32 + other]
                )
                result.append(matches if name == "match_any_sync" else selected if matches == selected else 0)
    return torch.tensor(result, dtype=torch.uint32)


def _kernel(name, dtype="int32", threads=128, mask=None):
    match = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((threads,), dtype), dst: T.Tensor((threads,), T.uint32)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            if mask is None:
                dst[tx] = match(src[tx])
            else:
                dst[tx] = match(src[tx], mask=mask)

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_warp_match_dialect_export():
    for name in _OPS:
        match = getattr(T, name)
        assert match is getattr(M, name) is getattr(common_builtin, name)
        assert name in M.__all__
        for dtype in _DTYPES:
            value = tirx.Var("value", dtype)
            call = match(value)
            assert call.op.name == f"tl.{name}"
            assert call.dtype == "uint32"
            assert int(call.args[0]) == 0xFFFFFFFF
            assert str(call.args[0].dtype) == "uint32"
            mask = tirx.Var("mask", "uint32")
            assert match(value, mask=mask).args[0].same_as(mask)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("pattern", ["same", "unique", "groups"])
def test_warp_match_scalar_types(name, dtype, pattern):
    func = _kernel(name, dtype)
    _check_source(_lower(func), name)
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input(dtype, pattern=pattern)
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    _assert_bits(actual, _expected(name, src))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("threads", [32, 128, 256])
def test_warp_match_native_warps(name, threads):
    func = _kernel(name, threads=threads)
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input(threads=threads)
    _assert_bits(compiled(src.to("musa")), _expected(name, src))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("mask", _MASKS)
@pytest.mark.parametrize("pattern", ["same", "groups"])
def test_warp_match_static_mask(name, mask, pattern):
    func = _kernel(name, mask=mask)
    _check_source(_lower(func), name)
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input(pattern=pattern)
    _assert_bits(compiled(src.to("musa")), _expected(name, src, [mask] * 4))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", ["int32", "uint64"])
def test_warp_match_dynamic_per_warp_mask(name, dtype):
    match = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), dtype), dst: T.Tensor((128,), T.uint32), masks: T.Tensor((4,), T.uint32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            dst[tx] = match(src[tx], mask=masks[tx // 32])

    _check_source(_lower(kernel), name)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input(dtype)
    masks = [0xFFFFFFFF, 0xFFFF, 0x55555555, 0x80000001]
    actual = compiled(src.to("musa"), torch.tensor(masks, dtype=torch.uint32, device="musa"))
    _assert_bits(actual, _expected(name, src, masks))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("mask", [0xFFFF, 0x55555555, 0x80000001, 0x80000000, 0])
@pytest.mark.parametrize("pattern", ["same", "groups"])
def test_warp_match_partial_active_lanes(name, mask, pattern):
    match = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int64), dst: T.Tensor((128,), T.uint32), members: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if members[tx] != 0:
                dst[tx] = match(src[tx])

    _check_source(_lower(kernel), name)
    compiled = tilelang.compile(kernel, out_idx=[], target=_TARGET, execution_backend="tvm_ffi")
    src = _input("int64", pattern=pattern)
    active = [mask, mask & 0xFFFF, mask & 0x80000001, 0]
    members = torch.tensor([int(bits & (1 << lane) != 0) for bits in active for lane in range(32)], dtype=torch.int32)
    actual = torch.full((128,), _SENTINEL, dtype=torch.uint32, device="musa")
    compiled(src.to("musa"), actual, members.to("musa"))
    torch.musa.synchronize()
    _assert_bits(actual, _expected(name, src, active_masks=active))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("pattern", ["mixed", "same_nan", "mixed_nan", "signed_zero"])
def test_warp_match_float_bit_patterns(name, dtype, pattern):
    if dtype == "float32":
        bits = [0, 1 << 31, 0x7FC00123, 0x7FC00123, 0x7FC00124, 0x7F800000, 0xFF800000, 0x3F800000]
        width = 32
    else:
        bits = [
            0,
            1 << 63,
            0x7FF8000012345678,
            0x7FF8000012345678,
            0x7FF8000112345678,
            0x7FF0000000000000,
            0xFFF0000000000000,
            0x3FF0000000000000,
        ]
        width = 64
    if pattern == "same_nan":
        bits = [bits[2]]
    elif pattern == "mixed_nan":
        bits = [bits[2], bits[4]]
    elif pattern == "signed_zero":
        bits = bits[:2]
    bits = [value if value < 1 << (width - 1) else value - (1 << width) for value in bits]
    src = torch.tensor([bits[i % len(bits)] for i in range(128)], dtype=torch.int32 if width == 32 else torch.int64).view(
        getattr(torch, dtype)
    )
    func = _kernel(name, dtype)
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    _assert_bits(compiled(src.to("musa")), _expected(name, src))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("non_predicated", [False, True])
def test_predicated_store_keeps_warp_match_in_branch(name, enabled, non_predicated):
    match = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), T.uint32), flag: T.int32):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if flag != 0 and tx % 32 == 31:
                dst[tx] = match(src[tx])

    configs = {
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: non_predicated,
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
    }
    source = _lower(kernel, configs)
    _check_source(source, name)
    assert source.rfind("if (", 0, source.index(f"tl::{name}<")) != -1
    compiled = tilelang.compile(kernel, out_idx=[], target=_TARGET, execution_backend="tvm_ffi", pass_configs=configs)
    src = _input(pattern="same")
    actual = torch.full((128,), _SENTINEL, dtype=torch.uint32, device="musa")
    compiled(src.to("musa"), actual, int(enabled))
    torch.musa.synchronize()
    _assert_bits(actual, _expected(name, src, active_masks=[0x80000000 if enabled else 0] * 4))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["int32", "float64"])
def test_warp_match_combined(dtype):
    @T.prim_func
    def kernel(src: T.Tensor((128,), dtype), dst: T.Tensor((2, 128), T.uint32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            dst[0, tx] = T.match_any_sync(src[tx])
            dst[1, tx] = T.match_all_sync(src[tx])

    source = _lower(kernel)
    for name in _OPS:
        _check_source(source, name)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input(dtype)
    _assert_bits(compiled(src.to("musa")), torch.stack([_expected(name, src) for name in _OPS]))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
def test_unused_warp_match_is_preserved(name):
    match = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            match(src[tx])
            dst[tx] = src[tx]

    _check_source(_lower(kernel), name)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input()
    _assert_bits(compiled(src.to("musa")), src)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", ["bool", "int8", "uint16", "float16", "bfloat16", "int32x2", "float64x2"])
def test_warp_match_rejects_unsupported_dtype(name, dtype):
    with pytest.raises(Exception, match="MUSA warp match requires a scalar 32-bit or 64-bit"):
        _lower(_kernel(name, dtype))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
def test_warp_match_rejects_float_mask(name):
    with pytest.raises(Exception, match="MUSA warp match mask must be a scalar integer"):
        _lower(_kernel(name, mask=tirx.const(1, "float32")))
