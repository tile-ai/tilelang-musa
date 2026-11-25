import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.language.builtin as common_builtin
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tvm import tirx


_OPS = ("syncthreads_count", "syncthreads_and", "syncthreads_or")
_TARGET = {"kind": "musa"}
# Disable automatic barriers only to isolate the explicit collective in the
# shared-memory tests. These options are not requirements of the public API.
_EXPLICIT_ONLY = {
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
}


def _vote_kernel(name, threads=128, dtype="int32"):
    vote = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((threads,), dtype), dst: T.Tensor((threads,), T.int32)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            dst[tx] = vote(src[tx])

    return kernel


def _lower(func, pass_configs=None):
    target = tvm.target.Target(_TARGET)
    with target, tvm.transform.PassContext(config=pass_configs or {}):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _check_source(source, name, explicit_only=False):
    assert "#include <tl_templates/musa/common/builtin.h>" in source
    assert source.count(f"tl::{name}(") == 1
    assert "__syncthreads_count(" not in source
    assert "__syncthreads_and(" not in source
    assert "__syncthreads_or(" not in source
    assert "wait_sqmma" not in source
    assert "cp_async_wait" not in source
    if explicit_only:
        assert "__syncthreads();" not in source


def _expected_vote(name, src):
    # Torch CPU count_nonzero does not support uint64 on all versions.
    count = sum(value != 0 for value in src.tolist())
    if name == "syncthreads_count":
        return count
    if name == "syncthreads_and":
        return int(count == src.numel())
    return int(count != 0)


def _run_vote(name, src):
    func = _vote_kernel(name, src.numel(), str(src.dtype).removeprefix("torch."))
    _check_source(_lower(func), name)
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    expected = torch.full((src.numel(),), _expected_vote(name, src), dtype=torch.int32)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_musa_block_predicate_sync_common_export():
    for name in _OPS:
        frontend = getattr(T, name)
        assert frontend is getattr(M, name) is getattr(common_builtin, name)
        assert name in M.__all__
        for predicate in (True, 0, -7, tirx.Var("predicate", "int64")):
            expr = frontend(predicate)
            assert expr.op.name == f"tl.{name}"
            assert expr.dtype == "int32"
            assert len(expr.args) == 1


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "name,pattern,expected",
    [
        ("syncthreads_count", "half", 16),
        ("syncthreads_and", "all", 1),
        ("syncthreads_and", "all_but_first", 0),
        ("syncthreads_or", "first", 1),
        ("syncthreads_or", "none", 0),
    ],
)
def test_single_warp_block_predicates(name, pattern, expected):
    vote = getattr(T, name)

    @T.prim_func
    def kernel(output: T.Tensor((32,), T.int32)):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            if pattern == "half":
                output[tx] = vote(tx < 16)
            elif pattern == "all":
                output[tx] = vote(1)
            elif pattern == "all_but_first":
                output[tx] = vote(tx != 0)
            elif pattern == "first":
                output[tx] = vote(tx == 0)
            else:
                output[tx] = vote(0)

    compiled = tilelang.compile(kernel, target=_TARGET, out_idx=[0])
    _check_source(compiled.get_kernel_source(), name)
    torch.testing.assert_close(compiled().cpu(), torch.full((32,), expected, dtype=torch.int32), rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("threads", [32, 128, 256])
@pytest.mark.parametrize("pattern", ["none", "all", "mixed"])
def test_musa_block_predicate_sync_runtime(name, threads, pattern):
    if pattern == "none":
        src = torch.zeros(threads, dtype=torch.int32)
    elif pattern == "all":
        src = torch.full((threads,), -7, dtype=torch.int32)
    else:
        src = torch.tensor([0, -3, 0, 7], dtype=torch.int32).repeat(threads // 4)
    _run_vote(name, src)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("dtype", ["bool", "int8", "int64", "uint64"])
def test_musa_block_predicate_sync_predicate_types(name, dtype):
    if dtype == "int64":
        values = [0, 1 << 32, -(1 << 40), 1 << 48]
    elif dtype == "uint64":
        values = [0, 1 << 32, 1 << 40, 1 << 63]
    else:
        values = [0, 1, 0, 1]
    src = torch.tensor(values, dtype=getattr(torch, dtype)).repeat(32)
    _run_vote(name, src)


def _exchange_kernel(name, unused):
    vote = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((256,), T.int32), dst: T.Tensor((256,), T.int32)):
        with T.Kernel(1, threads=256):
            shared = T.alloc_shared((256,), T.int32)
            tx = T.get_thread_binding()
            shared[tx] = src[tx]
            if unused:
                T.evaluate(vote(tx % 2))
                dst[tx] = shared[tx ^ 128]
            else:
                result = vote(tx % 2)
                dst[tx] = shared[tx ^ 128] + result

    return kernel


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("unused", [False, True])
@pytest.mark.parametrize("automatic_sync", [False, True])
def test_musa_block_predicate_sync_shared_visibility(name, unused, automatic_sync):
    # Isolate the collective from automatic G2S conversion and its own waits.
    # Keep the automatic ThreadSync axis independent of this copy optimization.
    pass_configs = {tilelang.PassConfigKey.TL_ENABLE_ASYNC_COPY: False}
    if not automatic_sync:
        pass_configs.update(_EXPLICIT_ONLY)
    func = _exchange_kernel(name, unused)
    _check_source(_lower(func, pass_configs), name, explicit_only=not automatic_sync)
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi", pass_configs=pass_configs)
    src = torch.arange(256, dtype=torch.int32) * 7 + 3
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    expected = src[torch.arange(256) ^ 128]
    if not unused:
        expected += _expected_vote(name, torch.arange(256) % 2)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("enabled", [False, True])
def test_musa_block_predicate_sync_uniform_branch(name, enabled):
    vote = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), T.int32), flag: T.int32):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if flag != 0:
                dst[tx] = vote(src[tx])
            else:
                dst[tx] = -1

    _check_source(_lower(kernel), name)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = torch.arange(128, dtype=torch.int32) % 3
    actual = compiled(src.to("musa"), int(enabled))
    torch.musa.synchronize()
    value = _expected_vote(name, src) if enabled else -1
    torch.testing.assert_close(actual.cpu(), torch.full((128,), value, dtype=torch.int32), atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("lower_non_predicated", [False, True])
def test_musa_predicated_store_keeps_collective_in_branch(name, enabled, lower_non_predicated):
    vote = getattr(T, name)

    @T.prim_func
    def kernel(src: T.Tensor((128,), T.int32), dst: T.Tensor((128,), T.int32), flag: T.int32):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if flag != 0:
                dst[tx] = vote(src[tx])

    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: lower_non_predicated,
    }
    source = _lower(kernel, pass_configs)
    _check_source(source, name)
    assert source.rfind("if (", 0, source.index(f"tl::{name}(")) != -1
    compiled = tilelang.compile(kernel, out_idx=[], target=_TARGET, execution_backend="tvm_ffi", pass_configs=pass_configs)
    src = torch.arange(128, dtype=torch.int32) % 3
    dst = torch.full((128,), -1, dtype=torch.int32, device="musa")
    compiled(src.to("musa"), dst, int(enabled))
    torch.musa.synchronize()
    value = _expected_vote(name, src) if enabled else -1
    torch.testing.assert_close(dst.cpu(), torch.full((128,), value, dtype=torch.int32), atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", _OPS)
@pytest.mark.parametrize("predicate", [1.5, tirx.Var("predicate", "float32")])
def test_musa_block_predicate_sync_rejects_float(name, predicate):
    with pytest.raises(TypeError, match="integer or boolean"):
        getattr(T, name)(predicate)


if __name__ == "__main__":
    tilelang.testing.main()
