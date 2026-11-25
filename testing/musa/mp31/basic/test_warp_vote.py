import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.language.builtin as common_builtin
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tvm import tirx


_OPS = ("any_sync", "all_sync", "ballot_sync")
_TARGET = {"kind": "musa", "arch": "mp_31"}
_FULL_MASK = 0xFFFFFFFF


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("operation", ["any", "all", "ballot", "ffs"])
def test_single_warp_vote_and_first_set_lane(operation):
    @T.prim_func
    def kernel(output: T.Tensor((32,), T.int64)):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            if operation == "any":
                output[tx] = T.any_sync(tx == 0)
            elif operation == "all":
                output[tx] = T.all_sync(1)
            elif operation == "ballot":
                output[tx] = T.ballot_sync(tx == 0)
            else:
                output[tx] = T.__ffs(T.ballot_sync(tx >= 7)) - 1

    compiled = tilelang.compile(kernel, target=_TARGET, out_idx=[0])
    source = compiled.get_kernel_source()
    name = {"any": "any_sync", "all": "all_sync", "ballot": "ballot_sync", "ffs": "ffsll"}[operation]
    assert f"tl::{name}(" in source
    expected = torch.full((32,), 7 if operation == "ffs" else 1, dtype=torch.int64)
    torch.testing.assert_close(compiled().cpu(), expected, rtol=0, atol=0)


def _dtype(name):
    return "uint64" if name == "ballot_sync" else "int32"


def _lower(func, pass_configs=None):
    target = tvm.target.Target(_TARGET)
    with target, tvm.transform.PassContext(config=pass_configs or {}):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _check_source(source, name):
    assert "#include <tl_templates/musa/common/builtin.h>" in source
    assert source.count(f"tl::{name}(") == 1
    assert "__syncthreads" not in source
    assert "tl::sync_warp(" not in source
    assert "wait_sqmma" not in source
    assert "cp_async_wait" not in source


def _assert_bits(actual, expected):
    torch.testing.assert_close(actual.cpu().view(torch.uint8), expected.contiguous().view(torch.uint8), atol=0, rtol=0)


def _expected(name, src, masks=_FULL_MASK):
    # This oracle intentionally describes MP31's native 32-lane warp. MP22's
    # wider native warp is not emulated; its SDK wrapper is compile-checked.
    values = src.tolist()
    masks = [masks] * (len(values) // 32) if isinstance(masks, int) else masks
    expected = []
    for warp, mask in enumerate(masks):
        mask &= _FULL_MASK
        bits = sum(1 << lane for lane in range(32) if mask & (1 << lane) and values[warp * 32 + lane] != 0)
        if name == "ballot_sync":
            result = bits
        elif name == "any_sync":
            result = int(bits != 0)
        else:
            result = int(bits == mask)
        # MTCC's public wrappers return zero in lanes excluded by the mask.
        expected.extend(result if mask & (1 << lane) else 0 for lane in range(32))
    return torch.tensor(expected, dtype=getattr(torch, _dtype(name)))


def _input(threads=128, dtype="int32", pattern="mixed"):
    if pattern == "none":
        values = [0] * threads
    elif pattern == "all":
        values = [1] * threads
    else:
        values = []
        for i in range(threads):
            warp_pattern = i // 32 % 4
            if warp_pattern == 0:
                values.append(0)
            elif warp_pattern == 1:
                values.append(1)
            elif warp_pattern == 2:
                values.append(int(i % 2 == 0))
            else:
                values.append(int(i % 32 in (0, 31)))
    if dtype == "int64":
        values = [-(1 << 40) if value else 0 for value in values]
    elif dtype == "uint64":
        values = [1 << 63 if value else 0 for value in values]
    elif dtype != "bool":
        values = [-7 if value else 0 for value in values]
    return torch.tensor(values, dtype=getattr(torch, dtype))


def _vote_kernel(name, threads=128, dtype="int32", mask=None):
    vote = getattr(T, name)
    output_dtype = _dtype(name)

    @T.prim_func
    def kernel(src: T.Tensor((threads,), dtype), dst: T.Tensor((threads,), output_dtype)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            if mask is None:
                dst[tx] = vote(src[tx])
            else:
                dst[tx] = vote(src[tx], mask=mask)

    return kernel


def _run_vote(name, src, mask=None):
    func = _vote_kernel(name, src.numel(), str(src.dtype).removeprefix("torch."), mask)
    _check_source(_lower(func), name)
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    _assert_bits(actual, _expected(name, src, _FULL_MASK if mask is None else mask))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_warp_vote_common_export():
    for name in _OPS:
        frontend = getattr(T, name)
        assert frontend is getattr(M, name) is getattr(common_builtin, name)
        assert name in M.__all__
        for predicate in (True, -7, tirx.Var("predicate", "int64")):
            call = frontend(predicate)
            assert call.op.name == f"tl.{name}"
            assert call.dtype == _dtype(name)
            assert int(call.args[0]) == _FULL_MASK
            assert str(call.args[0].dtype) == "uint32"
        mask = tirx.Var("mask", "uint32")
        assert frontend(True, mask=mask).args[0].same_as(mask)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_warp_vote_combined():
    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), flags: T.Tensor((128, 2), T.int32), bits: T.Tensor((128,), T.uint64)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            flags[tx, 0] = T.any_sync(src[tx])
            flags[tx, 1] = T.all_sync(src[tx])
            bits[tx] = T.ballot_sync(src[tx])

    source = _lower(kernel)
    for name in _OPS:
        _check_source(source, name)
    compiled = tilelang.compile(kernel, out_idx=[1, 2], target=_TARGET, execution_backend="tvm_ffi")
    src = _input()
    flags, bits = compiled(src.to("musa"))
    torch.musa.synchronize()
    expected_flags = torch.stack([_expected("any_sync", src), _expected("all_sync", src)], dim=1)
    _assert_bits(flags, expected_flags)
    _assert_bits(bits, _expected("ballot_sync", src))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("threads", [32, 128, 256])
@pytest.mark.parametrize("pattern", ["none", "all", "mixed"])
def test_warp_vote_runtime(name, threads, pattern):
    _run_vote(name, _input(threads, pattern=pattern))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("mask", [0xFFFF, 0x80000001, 0x55555555, 0x80000000, 0])
def test_warp_vote_static_mask(name, mask):
    _run_vote(name, _input(), mask)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", ["bool", "int8", "int64", "uint64"])
def test_warp_vote_predicate_types(name, dtype):
    _run_vote(name, _input(dtype=dtype))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
def test_warp_vote_dynamic_per_warp_mask(name):
    vote = getattr(T, name)
    output_dtype = _dtype(name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), output_dtype), masks: T.Tensor((4,), T.uint32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            dst[tx] = vote(src[tx], mask=masks[tx // 32])

    _check_source(_lower(kernel), name)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input()
    masks = [_FULL_MASK, 0xFFFF, 0x55555555, 0x80000001]
    actual = compiled(src.to("musa"), torch.tensor(masks, dtype=torch.uint32, device="musa"))
    torch.musa.synchronize()
    _assert_bits(actual, _expected(name, src, masks))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
def test_warp_vote_does_not_require_other_warps(name):
    vote = getattr(T, name)
    output_dtype = _dtype(name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), output_dtype)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if tx < 32:
                dst[tx] = vote(src[tx])
            else:
                dst[tx] = 0

    _check_source(_lower(kernel), name)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input(pattern="all")
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    expected = _expected(name, src)
    expected[32:] = 0
    _assert_bits(actual, expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
def test_warp_vote_partial_active_warp(name):
    vote = getattr(T, name)
    output_dtype = _dtype(name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), output_dtype)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if tx % 32 < 16:
                dst[tx] = vote(src[tx], mask=0xFFFF)
            else:
                dst[tx] = 0

    _check_source(_lower(kernel), name)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input()
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    _assert_bits(actual, _expected(name, src, 0xFFFF))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("lower_non_predicated", [False, True])
def test_predicated_store_keeps_warp_vote_in_branch(name, enabled, lower_non_predicated):
    vote = getattr(T, name)
    output_dtype = _dtype(name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), output_dtype), flag: T.int32):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if flag != 0 and tx < 32:
                dst[tx] = vote(src[tx])

    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: lower_non_predicated,
    }
    source = _lower(kernel, pass_configs)
    _check_source(source, name)
    assert source.rfind("if (", 0, source.index(f"tl::{name}(")) != -1
    compiled = tilelang.compile(kernel, out_idx=[], target=_TARGET, execution_backend="tvm_ffi", pass_configs=pass_configs)
    src = _input()
    sentinel = (1 << 40) if name == "ballot_sync" else -7
    expected = torch.full((128,), sentinel, dtype=getattr(torch, output_dtype))
    dst = expected.to("musa")
    compiled(src.to("musa"), dst, int(enabled))
    torch.musa.synchronize()
    if enabled:
        expected[:32] = _expected(name, src)[:32]
    _assert_bits(dst, expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
def test_unused_warp_vote_is_preserved(name):
    vote = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            T.evaluate(vote(src[tx]))
            dst[tx] = src[tx]

    _check_source(_lower(kernel), name)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = _input()
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    _assert_bits(actual, src)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("predicate", [1.5, tirx.Var("predicate", "float32")])
def test_warp_vote_rejects_float_predicate(name, predicate):
    with pytest.raises(TypeError, match="integer or boolean"):
        getattr(T, name)(predicate)


if __name__ == "__main__":
    tilelang.testing.main()
