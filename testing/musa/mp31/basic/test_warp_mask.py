import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.language.builtin as common_builtin
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tvm import tirx


_TARGET = {"kind": "musa", "arch": "mp_31"}
_OPS = ("ballot", "activemask")
_MASKS = (0xFFFFFFFF, 0xFFFF, 0x55555555, 0x80000001, 0x80000000, 0)
_SENTINEL = 1 << 48


def _lower(func, pass_configs=None):
    target = tvm.target.Target(_TARGET)
    with target, tvm.transform.PassContext(config=pass_configs or {}):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _check_source(source, name):
    helper = "ballot_sync" if name == "ballot" else "activemask"
    assert "#include <tl_templates/musa/common/builtin.h>" in source
    assert source.count(f"tl::{helper}(") == 1
    if name == "ballot":
        assert "tl::ballot_sync(0xffffffffu," in source
    assert "__syncthreads" not in source
    assert "tl::sync_warp(" not in source
    assert "wait_sqmma" not in source
    assert "cp_async_wait" not in source


def _assert_bits(actual, expected):
    torch.testing.assert_close(actual.cpu().view(torch.uint8), expected.contiguous().view(torch.uint8), atol=0, rtol=0)


def _input(dtype="int32", threads=128, pattern="mixed"):
    values = []
    for tx in range(threads):
        if pattern == "none":
            value = 0
        elif pattern == "all":
            value = 1
        elif pattern == "high_bit":
            value = int(tx % 32 == 31)
        else:
            value = int((tx + tx // 32) % 3 == 0)
        if value and dtype == "int64":
            value = -(1 << 40)
        elif value and dtype == "uint64":
            value = 1 << 63
        elif value and dtype.startswith("int"):
            value = -7
        values.append(value)
    return torch.tensor(values, dtype=getattr(torch, dtype))


def _expected(name, src, masks=None):
    # This oracle describes MP31 native 32-lane warps. MP22 wrappers are
    # compile-checked, not emulated as independent software 32-lane warps.
    values = src.tolist()
    if masks is None:
        masks = [0xFFFFFFFF] * (len(values) // 32)
    result = []
    for warp, active in enumerate(masks):
        bits = (
            active
            if name == "activemask"
            else sum(1 << lane for lane in range(32) if active & (1 << lane) and values[warp * 32 + lane] != 0)
        )
        result.extend(bits if active & (1 << lane) else _SENTINEL for lane in range(32))
    return torch.tensor(result, dtype=torch.uint64)


def _full_kernel(name, threads=128, dtype="int32"):
    @T.prim_func
    def kernel(src: T.Tensor((threads,), dtype), dst: T.Tensor((threads,), T.uint64)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            if name == "ballot":
                dst[tx] = T.ballot(src[tx])
            else:
                dst[tx] = T.activemask()

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_warp_mask_common_export():
    for name in _OPS:
        frontend = getattr(T, name)
        assert frontend is getattr(M, name) is getattr(common_builtin, name)
        assert name in M.__all__
    call = T.activemask()
    assert call.op.name == "tl.activemask"
    assert call.dtype == "uint64"
    assert len(call.args) == 0
    for predicate in (True, -7, tirx.Var("predicate", "int64"), tirx.Var("predicate", "uint64")):
        call = T.ballot(predicate)
        assert call.op.name == "tl.ballot"
        assert call.dtype == "uint64"
        assert len(call.args) == 1


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("threads", [32, 128, 256])
@pytest.mark.parametrize("pattern", ["none", "all", "mixed", "high_bit"])
def test_ballot_default_mask(threads, pattern):
    func = _full_kernel("ballot", threads)
    _check_source(_lower(func), "ballot")
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input(threads=threads, pattern=pattern)
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    _assert_bits(actual, _expected("ballot", src))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["bool", "int8", "uint32", "int64", "uint64"])
def test_ballot_predicate_types(dtype):
    func = _full_kernel("ballot", dtype=dtype)
    _check_source(_lower(func), "ballot")
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input(dtype)
    _assert_bits(compiled(src.to("musa")), _expected("ballot", src))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("threads", [32, 128, 256])
def test_activemask_full_native_warps(threads):
    func = _full_kernel("activemask", threads)
    _check_source(_lower(func), "activemask")
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input(threads=threads)
    _assert_bits(compiled(src.to("musa")), _expected("activemask", src))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("mask", _MASKS)
def test_warp_mask_partial_active_lanes(name, mask):
    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int64), dst: T.Tensor((128,), T.uint64), members: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if members[tx] != 0:
                if name == "ballot":
                    dst[tx] = T.ballot(src[tx])
                else:
                    dst[tx] = T.activemask()

    source = _lower(kernel)
    _check_source(source, name)
    compiled = tilelang.compile(kernel, out_idx=[], target=_TARGET, execution_backend="tvm_ffi")
    src = _input("int64")
    # Only the first three warps participate, with distinct branch masks.
    masks = [mask, mask & 0xFFFF, mask & 0x80000001, 0]
    members = torch.tensor([int(active & (1 << lane) != 0) for active in masks for lane in range(32)], dtype=torch.int32)
    actual = torch.full((128,), _SENTINEL, dtype=torch.uint64, device="musa")
    compiled(src.to("musa"), actual, members.to("musa"))
    torch.musa.synchronize()
    _assert_bits(actual, _expected(name, src, masks))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("lower_non_predicated", [False, True])
def test_predicated_store_keeps_warp_mask_in_branch(name, enabled, lower_non_predicated):
    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), T.uint64), flag: T.int32):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if flag != 0 and tx % 32 == 31:
                if name == "ballot":
                    dst[tx] = T.ballot(src[tx])
                else:
                    dst[tx] = T.activemask()

    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: lower_non_predicated,
    }
    source = _lower(kernel, pass_configs)
    _check_source(source, name)
    helper = "ballot_sync" if name == "ballot" else "activemask"
    assert source.rfind("if (", 0, source.index(f"tl::{helper}(")) != -1
    compiled = tilelang.compile(kernel, out_idx=[], target=_TARGET, execution_backend="tvm_ffi", pass_configs=pass_configs)
    src = _input(pattern="all")
    actual = torch.full((128,), _SENTINEL, dtype=torch.uint64, device="musa")
    compiled(src.to("musa"), actual, int(enabled))
    torch.musa.synchronize()
    masks = [0x80000000 if enabled else 0] * 4
    _assert_bits(actual, _expected(name, src, masks))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_activemask_used_as_ballot_sync_mask():
    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((3, 128), T.uint64), members: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if members[tx] != 0:
                active = T.activemask()
                dst[0, tx] = active
                dst[1, tx] = T.ballot(src[tx])
                dst[2, tx] = T.ballot_sync(src[tx], mask=active)

    source = _lower(kernel)
    assert source.count("tl::activemask()") == 1
    assert source.count("tl::ballot_sync(") == 2
    compiled = tilelang.compile(kernel, out_idx=[], target=_TARGET, execution_backend="tvm_ffi")
    src = _input()
    masks = [0xFFFFFFFF, 0xFFFF, 0x55555555, 0x80000001]
    members = torch.tensor([int(active & (1 << lane) != 0) for active in masks for lane in range(32)], dtype=torch.int32)
    actual = torch.full((3, 128), _SENTINEL, dtype=torch.uint64, device="musa")
    compiled(src.to("musa"), actual, members.to("musa"))
    torch.musa.synchronize()
    expected = torch.stack([_expected("activemask", src, masks), _expected("ballot", src, masks), _expected("ballot", src, masks)])
    _assert_bits(actual, expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
def test_unused_warp_mask_is_preserved(name):
    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if name == "ballot":
                T.ballot(src[tx])
            else:
                T.activemask()
            dst[tx] = src[tx]

    _check_source(_lower(kernel), name)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input()
    torch.testing.assert_close(compiled(src.to("musa")).cpu(), src, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("predicate", [1.5, tirx.Var("predicate", "float32")])
def test_ballot_rejects_float_predicate(predicate):
    with pytest.raises(TypeError, match="integer or boolean predicate"):
        T.ballot(predicate)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("pattern", ["none", "all", "mixed", "high_bit"])
def test_ffs_of_ballot(pattern):
    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            dst[tx] = T.__ffs(T.ballot(src[tx]))

    source = _lower(kernel)
    assert "tl::ffsll(" in source
    assert "tl::ballot_sync(0xffffffffu," in source
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input(pattern=pattern)
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    expected = torch.tensor([(bits & -bits).bit_length() for bits in _expected("ballot", src).tolist()], dtype=torch.int32)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
