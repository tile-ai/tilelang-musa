import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


_TARGET = {"kind": "musa", "arch": "mp_31"}
_CONFIG = {
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
}


def _kernel(with_pool=False, first_id=0, second_id=10000):
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.int32), B: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128,), T.int32)
            tx = T.get_thread_binding()
            if with_pool:
                barrier = T.alloc_barrier(32)
                if tx < 32:
                    T.barrier_arrive(barrier[0])
                T.barrier_wait(barrier[0], 0)
            for step in T.serial(5):
                shared[tx] = A[tx] + step
                if tx < 64:
                    T.sync_threads(first_id, 64)
                    B[tx] = shared[tx ^ 32]
                    # Reuse the same logical id at another static call site.
                    # Its phase must be shared, not independently reset per site.
                    T.sync_threads(first_id, 64)
                else:
                    T.sync_threads(second_id, 64)
                    B[tx] = shared[tx ^ 32]
                    T.sync_threads(second_id, 64)

    return kernel


def _lower(func, config):
    target = tvm.target.Target(_TARGET)
    with target, tvm.transform.PassContext(config=config):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("with_pool", [False, True])
@pytest.mark.parametrize("disable_ws", [False, True])
@pytest.mark.parametrize("ids", [(0, 1), (5, 10000)])
def test_partial_sync_independent_groups(with_pool, disable_ws, ids):
    config = {**_CONFIG, tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: disable_ws}
    func = _kernel(with_pool, *ids)
    source = _lower(func, config)
    assert source.count("tl::tme_barrier_record(") == 1
    assert f"tl::tme_barrier_record({3 if with_pool else 2});" in source
    # Only the initialization prologue uses a CTA barrier. No CTA-wide barrier
    # may replace sync inside the mutually exclusive participant branches.
    assert source.count("__syncthreads();") == (2 if with_pool else 1)
    assert "__musa_partial_barrier_phase_" in source
    assert "tl::tme_barrier_arrive(" in source
    assert "tl::tme_barrier_wait(" in source
    assert "__threadfence_block" in source
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi", pass_configs=config)
    src = torch.arange(128, dtype=torch.int32) * 13 - 41
    for _ in range(3):
        dst = compiled(src.to("musa"))
        torch.musa.synchronize()
        torch.testing.assert_close(dst.cpu(), src[torch.arange(128, dtype=torch.int64) ^ 32] + 4, atol=0, rtol=0)


def _invalid_kernel(first_id, first_count, second_count=None):
    @T.prim_func
    def kernel(B: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            T.sync_threads(first_id, first_count)
            if second_count is not None:
                T.sync_threads(first_id, second_count)
            B[tx] = tx

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("barrier_id", [-1, 2**31])
def test_partial_sync_reject_invalid_id(barrier_id):
    with pytest.raises(Exception, match="non-negative int32 barrier id"):
        _lower(_invalid_kernel(barrier_id, 128), _CONFIG)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("count", [0, -32, 1, 33, 2**31])
def test_partial_sync_reject_invalid_count(count):
    with pytest.raises(Exception, match="whole native warps"):
        _lower(_invalid_kernel(0, count), _CONFIG)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_partial_sync_reject_count_mismatch():
    with pytest.raises(Exception, match="different thread counts"):
        _lower(_invalid_kernel(0, 128, 64), _CONFIG)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("computed", [False, True])
def test_variable_partial_sync_codegen(computed):
    @T.prim_func
    def kernel(output: T.Tensor((1,), T.int32)):
        with T.Kernel(1, threads=256):
            tx = T.get_thread_binding()
            logical_id = tx % 4 if computed else T.int32(1)
            if not computed:
                T.sync_threads(logical_id)
            T.sync_threads(logical_id, 256 if computed else 128)
            if tx == 0:
                output[0] = 1

    # These develop cases inspect codegen only: their declared counts do not
    # describe valid independent participant groups, so do not execute them.
    compiled = tilelang.compile(kernel, target=_TARGET, out_idx=[0])
    source = compiled.get_kernel_source()
    assert f"tl::tme_barrier_record({4 if computed else 1});" in source
    assert "tl::tme_barrier_arrive(" in source
    assert "tl::tme_barrier_wait(" in source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("with_pool", [False, True])
def test_dynamic_partial_sync_independent_groups(with_pool):
    @T.prim_func
    def kernel(A: T.Tensor((256,), T.int32), B: T.Tensor((256,), T.int32)):
        with T.Kernel(1, threads=256):
            tx = T.get_thread_binding()
            shared = T.alloc_shared((256,), T.int32)
            if with_pool:
                pool = T.alloc_barrier(32)
                if tx < 32:
                    T.barrier_arrive(pool[0])
                T.barrier_wait(pool[0], 0)
            for step in T.serial(5):
                shared[tx] = A[tx] + step
                T.sync_threads(tx // 64, 64)
                B[tx] = shared[tx ^ 32]
                T.sync_threads(tx // 64, 64)

    source = _lower(kernel, _CONFIG)
    assert f"tl::tme_barrier_record({5 if with_pool else 4});" in source
    assert "__musa_partial_barrier_phase_3" in source
    for index in range(4):
        assert f"__musa_partial_barrier_phase_{index}[0] = 0;" in source
    compiled = tilelang.compile(kernel, target=_TARGET, out_idx=[1], pass_configs=_CONFIG)
    values = (torch.arange(256, dtype=torch.int32) * 13 - 41).to("musa")
    expected = values.cpu()[torch.arange(256, dtype=torch.int64) ^ 32] + 4
    for _ in range(3):
        torch.testing.assert_close(compiled(values).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("kind", ["unbounded", "too_many", "negative"])
def test_dynamic_partial_sync_reject_unbounded_ids(kind):
    @T.prim_func
    def kernel(output: T.Tensor((256,), T.int32), selector: T.int32):
        with T.Kernel(1, threads=256):
            tx = T.get_thread_binding()
            logical_id = selector if kind == "unbounded" else tx % 33 if kind == "too_many" else tx - 1
            T.sync_threads(logical_id, 64)
            output[tx] = 1

    expected = "at most 32 bounded dynamic ids" if kind == "too_many" else "non-negative int32 barrier id"
    with pytest.raises(Exception, match=expected):
        _lower(kernel, _CONFIG)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_named_barrier_arrive_musa_guard():
    # A MUSA-only build need not register the CUDA named-barrier opcode.
    with pytest.raises((AttributeError, tvm.TVMError), match="named_barrier_arrive"):

        @T.prim_func
        def kernel(inp: T.Tensor((1,), T.int32), out: T.Tensor((1,), T.int32)):
            with T.Kernel(1, threads=64):
                T.named_barrier_arrive(10, 64)
                T.copy(inp, out)

        tilelang.compile(kernel, target=_TARGET, out_idx=[1])


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("operation", ["cumsum", "cummax"])
@pytest.mark.parametrize("reverse", [False, True])
def test_scan_in_nonzero_thread_group(operation, reverse):
    @T.prim_func
    def kernel(A: T.Tensor((65,), T.int32), B: T.Tensor((65,), T.int32)):
        with T.Kernel(1, threads=256):
            shared = T.alloc_shared((65,), T.int32)
            T.copy(A, shared, prefer_instruction="sync")
            T.sync_threads()
            with T.ws(1):
                if operation == "cumsum":
                    T.cumsum(shared, dim=0, reverse=reverse)
                else:
                    T.cummax(shared, dim=0, reverse=reverse)
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    values = torch.arange(65, dtype=torch.int32) - 10
    ordered = values.flip(0) if reverse else values
    expected = ordered.cumsum(0).to(torch.int32) if operation == "cumsum" else ordered.cummax(0).values
    if reverse:
        expected = expected.flip(0)
    actual = compiled(values.to("musa"))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
