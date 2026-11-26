"""MUSA Cython metadata initialization and explicit signal waits."""

import gc
import os
from pathlib import Path
import subprocess
import sys
import weakref

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.musa.distributed import get_allocator, tensor


def _rank_kernel():
    @T.prim_func
    def kernel(output: T.Tensor((32,), "int32")):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            output[tx] = T.get_rank() + tx

    return kernel


@tilelang.testing.requires_musa
@pytest.mark.parametrize("explicit_stream", [False, True])
def test_metadata_initialize_device_and_stream(explicit_stream):
    compiled = tilelang.compile(_rank_kernel(), target="musa", execution_backend="cython")
    previous = torch.musa.current_device()
    for device in range(torch.musa.device_count()):
        with get_allocator(1024, device=f"musa:{device}", is_distributed=False) as arena:
            arena.table[0] = 17 + device
            output = torch.empty(32, dtype=torch.int32, device=f"musa:{device}")
            with pytest.raises(RuntimeError, match="initialize"):
                compiled(output)
            stream = torch.musa.Stream(device=device) if explicit_stream else torch.musa.default_stream(device)
            compiled.initialize(arena, stream=int(stream.musa_stream) if explicit_stream else None)
            assert torch.musa.current_device() == previous
            compiled(output, stream=int(stream.musa_stream))
            stream.synchronize()
            assert torch.equal(output.cpu(), torch.arange(32, dtype=torch.int32) + 17 + device)
        with pytest.raises(RuntimeError, match="initialize"):
            compiled(output)


@tilelang.testing.requires_musa
def test_metadata_resource_validation():
    compiled = tilelang.compile(_rank_kernel(), target="musa", execution_backend="cython")
    with pytest.raises(ValueError):
        compiled.initialize(object())
    with get_allocator(1024, is_distributed=False) as arena:
        for stream in (-1, True, 1.5):
            with pytest.raises((TypeError, ValueError)):
                compiled.initialize(arena, stream=stream)
        table = arena._table
        try:
            arena._table = torch.zeros(1025, dtype=torch.uint64)
            with pytest.raises(ValueError):
                compiled.initialize(arena)
        finally:
            arena._table = table
        ffi_kernel = tilelang.compile(_rank_kernel(), target="musa", execution_backend="tvm_ffi")
        with pytest.raises(NotImplementedError):
            ffi_kernel.initialize(arena)
    with pytest.raises(ValueError):
        compiled.initialize(arena)


@tilelang.testing.requires_musa
def test_metadata_retains_resource_owner():
    compiled = tilelang.compile(_rank_kernel(), target="musa", execution_backend="cython")
    arena = get_allocator(1024, is_distributed=False)
    observed = weakref.ref(arena)
    compiled.initialize(arena)
    del arena
    gc.collect()
    assert observed() is not None
    output = torch.empty(32, dtype=torch.int32, device="musa")
    compiled(output, stream=0)
    torch.musa.synchronize()
    assert torch.equal(output.cpu(), torch.arange(32, dtype=torch.int32))
    observed().close()


@tilelang.testing.requires_musa
def test_initialize_non_distributed_kernel_is_noop():
    @T.prim_func
    def program(output: T.Tensor((32,), "int32")):
        with T.Kernel(1, threads=32):
            output[T.get_thread_binding()] = 11

    compiled = tilelang.compile(program, target="musa", execution_backend="cython")
    output = torch.empty(32, dtype=torch.int32, device="musa")
    with get_allocator(1024, is_distributed=False) as arena:
        compiled.initialize(arena)
        compiled(output, stream=0)
        torch.musa.synchronize()
        assert torch.equal(output.cpu(), torch.full((32,), 11, dtype=torch.int32))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["int32", "uint32", "int64", "uint64"])
def test_wait_eq_typed_signal(dtype):
    @T.prim_func
    def kernel(signal: T.Tensor((1,), dtype), output: T.Tensor((32,), "int32")):
        with T.Kernel(1, threads=32):
            T.wait_eq(signal[0], T.cast(9, dtype))
            output[T.get_thread_binding()] = 7

    compiled = tilelang.compile(kernel, target="musa", execution_backend="cython")
    signal = torch.full((1,), 9, dtype=getattr(torch, dtype), device="musa")
    output = torch.zeros(32, dtype=torch.int32, device="musa")
    with get_allocator(1024, is_distributed=False) as arena:
        compiled.initialize(arena)
        compiled(signal, output)
        torch.musa.synchronize()
        assert torch.equal(output.cpu(), torch.full((32,), 7, dtype=torch.int32))


def _metadata_worker(rank, rendezvous):
    from datetime import timedelta
    import torch.distributed as dist

    torch.musa.set_device(rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:

        @T.prim_func
        def consumer(signal: T.Tensor((1,), "int32"), output: T.Tensor((32,), "int32")):
            with T.Kernel(1, threads=32):
                T.wait_eq(signal[0], 1)
                output[T.get_thread_binding()] = T.get_rank() + T.get_thread_binding()

        @T.prim_func
        def producer(signal: T.Tensor((1,), "int32")):
            with T.Kernel(1, threads=32):
                if T.get_thread_binding() == 0:
                    signal[0] = 1
                    T.fence_sys()

        wait = tilelang.compile(consumer, target="musa", execution_backend="cython")
        publish = tilelang.compile(producer, target="musa", execution_backend="cython")
        with get_allocator(4096, device=f"musa:{rank}", local_rank=rank, num_local_ranks=2, group=dist.group.WORLD) as arena:
            signals = tensor((1,), torch.int32, allocator=arena, return_peers=True)
            output = tensor((32,), torch.int32, allocator=arena)
            signals[rank].zero_()
            output.zero_()
            torch.musa.synchronize()
            wait_stream, publish_stream = torch.musa.Stream(), torch.musa.Stream()
            wait.initialize(arena, stream=int(wait_stream.musa_stream))
            dist.barrier()
            wait(signals[rank], output, stream=int(wait_stream.musa_stream))
            # Launch returns while the consumer is still polling zero. Both
            # ranks reach this host barrier before publishing on other streams.
            dist.barrier()
            publish(signals[1 - rank], stream=int(publish_stream.musa_stream))
            publish_stream.synchronize()
            wait_stream.synchronize()
            assert torch.equal(output.cpu(), torch.arange(32, dtype=torch.int32) + rank)
    finally:
        dist.destroy_process_group()


@tilelang.testing.requires_musa
def test_metadata_real_rank_and_remote_signal(tmp_path):
    if torch.musa.device_count() < 2:
        pytest.skip("requires two visible MUSA devices")
    repo = Path(__file__).resolve().parents[4]
    script = """
import sys
sys.meta_path = [f for f in sys.meta_path if type(f).__name__ != 'ScikitBuildRedirectingFinder']
from testing.musa.common.distributed.test_common_metadata import _metadata_worker
_metadata_worker(int(sys.argv[1]), sys.argv[2])
"""
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(rank), "file://" + str(tmp_path / "group")],
            cwd=repo,
            env={**os.environ, "PYTHONPATH": str(repo)},
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for rank in (0, 1)
    ]
    try:
        for rank, worker in enumerate(workers):
            output, error = worker.communicate(timeout=120)
            assert worker.returncode == 0, f"rank {rank}: {output}\n{error}"
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
            worker.communicate()


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["int32", "uint32", "int64", "uint64"])
def test_remote_integer_signals_same_rank(dtype):
    @T.prim_func
    def program(signals: T.Tensor((4,), dtype), output: T.Tensor((2,), dtype)):
        with T.Kernel(1, threads=32):
            if T.get_thread_binding() == 0:
                T.remote_store(T.address_of(signals[1]), T.cast(37, dtype), 0)
                T.remote_add(T.address_of(signals[1]), T.cast(5, dtype), 0)
                T.fence_sys_noflush()
                T.wait_eq(signals[1], T.cast(42, dtype))
                output[0] = signals[1]
                T.remote_add(T.address_of(signals[2]), T.cast(7, dtype), 0)
                output[1] = signals[2]

    compiled = tilelang.compile(program, target="musa", execution_backend="cython")
    with get_allocator(4096, is_distributed=False) as arena:
        signals = tensor((4,), getattr(torch, dtype), allocator=arena)
        signals.fill_(11)
        output = torch.zeros(2, dtype=getattr(torch, dtype), device="musa")
        with pytest.raises(RuntimeError, match="initialize"):
            compiled(signals, output)
        compiled.initialize(arena)
        compiled(signals, output)
        torch.musa.synchronize()
        assert output.cpu().tolist() == [42, 18]
        assert signals.cpu().tolist() == [11, 42, 18, 11]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("initial,expected", [(0, 0), (9, 7), (0x80000000, 0x7fffffff), (0xffffffff, 0xffffffff)])
def test_wait_ge_unsigned_signal(initial, expected):
    @T.prim_func
    def program(signal: T.Tensor((1,), T.uint32), output: T.Tensor((32,), T.int32)):
        with T.Kernel(1, threads=32):
            T.wait_ge(T.address_of(signal[0]), T.uint32(expected))
            output[T.get_thread_binding()] = 7

    compiled = tilelang.compile(program, target="musa", execution_backend="cython")
    signal = torch.full((1,), initial, dtype=torch.uint32, device="musa")
    output = torch.zeros(32, dtype=torch.int32, device="musa")
    with get_allocator(1024, is_distributed=False) as arena:
        compiled.initialize(arena)
        compiled(signal, output)
        torch.musa.synchronize()
        assert output.cpu().tolist() == [7] * 32


@tilelang.testing.requires_musa
@pytest.mark.parametrize("width", [1, 8, 31, 128, 257])
@pytest.mark.parametrize("src_dtype,dst_dtype", [
    ("float16", "float16"), ("bfloat16", "bfloat16"), ("float32", "float32"),
    ("int8", "int8"), ("uint8", "uint8"), ("int32", "int32"),
    ("float32", "float16"), ("float32", "bfloat16"),
])
def test_putmem_warp_same_rank(width, src_dtype, dst_dtype):
    size = width + 16
    @T.prim_func
    def program(src: T.Tensor((size,), src_dtype), dst: T.Tensor((size,), dst_dtype)):
        with T.Kernel(1, threads=(8, 4)):
            T.putmem_warp(width, T.address_of(src[8]), T.address_of(dst[8]), T.get_rank())

    compiled = tilelang.compile(program, target="musa", execution_backend="cython")
    values = ((torch.arange(size) % 17).float() / 2).to(getattr(torch, src_dtype))
    with get_allocator(8192, is_distributed=False) as arena:
        dst = tensor((size,), getattr(torch, dst_dtype), allocator=arena)
        dst.fill_(3)
        src = values.to("musa")
        compiled.initialize(arena)
        compiled(src, dst)
        torch.musa.synchronize()
        expected = torch.full((size,), 3, dtype=getattr(torch, dst_dtype))
        expected[8:8+width] = values[8:8+width].to(expected.dtype)
        torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)


def _putmem_warp_worker(rank, rendezvous):
    from datetime import timedelta
    import torch.distributed as dist
    torch.musa.set_device(rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        @T.prim_func
        def program(src: T.Tensor((144,), T.float16), dst: T.Tensor((144,), T.float16)):
            with T.Kernel(1, threads=32):
                T.putmem_warp(128, T.address_of(src[8]), T.address_of(dst[8]), 1 - T.get_rank())
                T.fence_sys()

        compiled = tilelang.compile(program, target="musa", execution_backend="cython")
        with get_allocator(8192, device=f"musa:{rank}", local_rank=rank, num_local_ranks=2, group=dist.group.WORLD) as arena:
            dst = tensor((144,), torch.float16, allocator=arena)
            dst.fill_(-1)
            src = (torch.arange(144, device="musa") + 100 * rank).half()
            compiled.initialize(arena)
            torch.musa.synchronize()
            dist.barrier()
            compiled(src, dst)
            torch.musa.synchronize()
            dist.barrier()
            expected = torch.full((144,), -1, dtype=torch.float16)
            expected[8:136] = torch.arange(8, 136).half() + 100 * (1 - rank)
            torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
            dist.barrier()
    finally:
        dist.destroy_process_group()


@tilelang.testing.requires_musa
def test_putmem_warp_remote_rank(tmp_path):
    if torch.musa.device_count() < 2:
        pytest.skip("requires two visible MUSA devices")
    repo = Path(__file__).resolve().parents[4]
    script = """
import sys
from testing.musa.common.distributed.test_common_metadata import _putmem_warp_worker
_putmem_warp_worker(int(sys.argv[1]), sys.argv[2])
"""
    workers = [subprocess.Popen(
        [sys.executable, "-c", script, str(rank), "file://" + str(tmp_path / "group")],
        cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) for rank in (0, 1)]
    try:
        for rank, worker in enumerate(workers):
            output, error = worker.communicate(timeout=120)
            assert worker.returncode == 0, f"rank {rank}: {output}\n{error}"
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
            worker.communicate()
