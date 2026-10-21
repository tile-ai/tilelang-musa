"""Explicit peer instructions, local reduction topology, and real IPC I/O."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tvm import tirx


def _copy_kernel(dtype, size=512, release=False):
    lanes = 16 // torch.empty((), dtype=getattr(torch, dtype)).element_size()

    @T.prim_func
    def kernel(src: T.Tensor((size,), dtype), dst: T.Tensor((size,), dtype)):
        with T.Kernel(T.ceildiv(size, lanes * 128), threads=128) as block:
            index = (block * 128 + T.get_thread_binding()) * lanes
            if index < size:
                value = T.ldg128_peer(src[index : index + lanes])
                T.stg128_peer(dst[index : index + lanes], value)
            if release:
                T.peer_release_fence()

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int32"])
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
@pytest.mark.parametrize("release", [False, True])
def test_peer_lsu_values(dtype, backend, release):
    compiled = tilelang.compile(_copy_kernel(dtype, release=release), target="musa", execution_backend=backend)
    source = compiled.get_kernel_source()
    assert "tl::load_global_128_peer(" in source
    assert "tl::store_global_128_peer(" in source
    assert ("tl::peer_release_fence()" in source) == release
    expected = torch.arange(512, dtype=torch.int32).to(getattr(torch, dtype))
    src, dst = expected.to("musa"), torch.empty(512, dtype=getattr(torch, dtype), device="musa")
    compiled(src, dst)
    torch.musa.synchronize()
    assert torch.equal(dst.cpu().view(torch.uint8), expected.view(torch.uint8))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("threads", [64, 128, 256])
def test_peer_packed_eight_contribution_reduction(dtype, threads):
    lanes = 4 if dtype == "float32" else 8
    size = threads // 64 * 8 * lanes

    @T.prim_func
    def kernel(src: T.Tensor((8, size), dtype), dst: T.Tensor((size,), dtype)):
        with T.Kernel(1, threads=threads):
            scratch = T.alloc_shared((threads // 32 * 8 * lanes,), "float32")
            tx = T.get_thread_binding()
            warp, lane = tx // 32, tx % 32
            peer = (warp % 2) * 4 + lane // 8
            index = (warp // 2 * 8 + lane % 8) * lanes
            value = T.ldg128_peer(src[peer, index : index + lanes])
            reduced = T.peer_warp_reduce128(value, scratch, dtype)
            if warp % 2 == 0 and lane < 8:
                T.stg128_peer(dst[index : index + lanes], reduced)

    values = (torch.arange(8 * size).reshape(8, size) % 13 - 6).float().to(getattr(torch, dtype))
    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    result = compiled(values.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), values.float().sum(0).to(values.dtype), atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_peer_frontend_validation():
    global_buffer = tirx.decl_buffer((32,), "float32")
    shared_buffer = tirx.decl_buffer((128,), "float32", scope="shared")
    packed = tirx.Broadcast(tirx.IntImm("uint32", 0), 4)
    assert T.ldg128_peer(global_buffer).op.name == "tl.musa.ldg128_peer"
    assert T.peer_warp_reduce128(packed, shared_buffer, "float32").op.name == "tl.musa.peer_warp_reduce128"
    for function in (T.ldg128_peer,):
        with pytest.raises(TypeError):
            function(1)
        with pytest.raises(ValueError):
            function(shared_buffer)
    with pytest.raises(TypeError):
        T.stg128_peer(global_buffer, 1)
    with pytest.raises(ValueError):
        T.peer_warp_reduce128(packed, shared_buffer, "float64")
    with pytest.raises(ValueError):
        T.peer_warp_reduce128(packed, global_buffer, "float32")


def _peer_worker(rank, rendezvous, backend):
    from datetime import timedelta
    import torch.distributed as dist
    from tilelang.musa.distributed import build_musa_ipc_peer_table

    torch.musa.set_device(rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        src = torch.arange(512, dtype=torch.int32, device=f"musa:{rank}") + rank * 1000
        dst = torch.zeros_like(src)
        compiled = tilelang.compile(_copy_kernel("int32", release=True), target="musa", execution_backend=backend)
        torch.musa.synchronize()
        with build_musa_ipc_peer_table(dst) as table:
            compiled(src, table.peer_tensor(1 - rank, (512,), torch.int32))
            torch.musa.synchronize()
            dist.barrier()
            assert torch.equal(dst.cpu(), torch.arange(512, dtype=torch.int32) + (1 - rank) * 1000)
        # Exercise remote loads separately, without concurrent writes.
        with build_musa_ipc_peer_table(src) as table:
            compiled(table.peer_tensor(1 - rank, (512,), torch.int32), dst)
            torch.musa.synchronize()
            assert torch.equal(dst.cpu(), torch.arange(512, dtype=torch.int32) + (1 - rank) * 1000)
    finally:
        dist.destroy_process_group()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_peer_lsu_real_two_process_memory(backend, tmp_path):
    if torch.musa.device_count() < 2:
        pytest.skip("requires two visible devices")
    repo = Path(__file__).resolve().parents[4]
    script = """
import sys
sys.meta_path = [f for f in sys.meta_path if type(f).__name__ != 'ScikitBuildRedirectingFinder']
from testing.musa.mp31.distributed.test_peer_memory import _peer_worker
_peer_worker(int(sys.argv[1]), sys.argv[2], sys.argv[3])
"""
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(rank), "file://" + str(tmp_path / "group"), backend],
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
