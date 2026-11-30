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


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_peer_ldg128_streaming_stg128_codegen():
    """Peer-qualified LSU128 intrinsics preserve values and cache hints."""

    @tilelang.jit
    def peer_lsu128_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[N], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(N // 4, threads=32) as pid:
            value = T.ldg128_peer(X[pid * 4 : pid * 4 + 4])
            T.stg128_peer(Y[pid * 4 : pid * 4 + 4], value)

    X = torch.randn(128, dtype=torch.float32, device="musa")
    Y = torch.empty_like(X)
    peer_lsu128_kernel(X, Y)
    source = peer_lsu128_kernel.get_kernel_source(N=128)
    assert "tl::load_global_128_peer(" in source
    assert "tl::store_global_128_peer(" in source
    torch.testing.assert_close(Y, X, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_peer_warp_reduce128_codegen_and_values():
    """Eight lane-group loads reduce to one exact BF16 vector per stripe."""

    @tilelang.jit
    def peer_warp_reduce_kernel(A0, A1, A2, A3, A4, A5, A6, A7, Y):
        N = T.const("N")
        A0: T.Tensor[[N], T.bfloat16]
        A1: T.Tensor[[N], T.bfloat16]
        A2: T.Tensor[[N], T.bfloat16]
        A3: T.Tensor[[N], T.bfloat16]
        A4: T.Tensor[[N], T.bfloat16]
        A5: T.Tensor[[N], T.bfloat16]
        A6: T.Tensor[[N], T.bfloat16]
        A7: T.Tensor[[N], T.bfloat16]
        Y: T.Tensor[[N], T.bfloat16]

        with T.Kernel(1, threads=1024):
            scratch = T.alloc_shared((32 * 8 * 8,), "float32")
            thread = T.get_thread_binding()
            warp = thread // 32
            lane = thread % 32
            peer = (warp % 2) * 4 + lane // 8
            vector = (warp // 2) * 8 + lane % 8
            index = vector * 8
            packed = T.alloc_var("uint32x4")
            packed = T.Broadcast(T.uint32(0), 4)
            if peer == 0:
                packed = T.ldg128_peer(A0[index : index + 8])
            if peer == 1:
                packed = T.ldg128_peer(A1[index : index + 8])
            if peer == 2:
                packed = T.ldg128_peer(A2[index : index + 8])
            if peer == 3:
                packed = T.ldg128_peer(A3[index : index + 8])
            if peer == 4:
                packed = T.ldg128_peer(A4[index : index + 8])
            if peer == 5:
                packed = T.ldg128_peer(A5[index : index + 8])
            if peer == 6:
                packed = T.ldg128_peer(A6[index : index + 8])
            if peer == 7:
                packed = T.ldg128_peer(A7[index : index + 8])
            reduced = T.peer_warp_reduce128(packed, scratch, "bfloat16")
            if warp % 2 == 0 and lane < 8:
                T.stg128(Y[index : index + 8], reduced)

    inputs = [torch.full((1024,), rank + 1, dtype=torch.bfloat16, device="musa") for rank in range(8)]
    output = torch.full((1024,), -1, dtype=torch.bfloat16, device="musa")
    peer_warp_reduce_kernel(*inputs, output)
    source = peer_warp_reduce_kernel.get_kernel_source(N=1024)
    assert "tl::peer_warp_reduce128<mt_bfloat16, 8>" in source
    assert "tl::load_global_128_peer(" in source
    torch.testing.assert_close(output, torch.full_like(output, 36), atol=0, rtol=0)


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
    assert tirx.op.Op.get("tl.musa.multirank_sync").num_inputs == 4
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


@tilelang.jit(
    target="musa",
    execution_backend="cython",
    pass_configs={"tl.disable_thread_storage_sync": True},
)
def grid_subset_sync(state, output, first_thread, participants, rounds):
    state: T.Tensor((3,), "int32")
    output: T.Tensor((rounds,), "int32")
    with T.Kernel(2, threads=256) as block:
        barriers = T.alloc_barrier([participants, participants])
        thread = T.get_thread_binding()
        if thread >= first_thread and thread < first_thread + participants:
            for step in T.serial(rounds):
                if thread == first_thread:
                    if block == 0:
                        T.wait_ge(T.address_of(state[1]), step + 1)
                        start = T.call_extern("uint64", "clock64")
                        while T.call_extern("uint64", "clock64") - start < T.uint64(2000000):
                            T.evaluate(0)
                        state[0] = 41 + step
                    else:
                        T.atomic_add(state[1], 1)
                T.sync_grid_mbarrier(T.address_of(state[2]), 2, barriers)
                if block == 1 and thread == first_thread:
                    output[step] = state[0] + 1
                T.sync_grid_mbarrier(T.address_of(state[2]), 2, barriers[0], barriers[1])


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("first_thread,participants", [(0, 32), (32, 32), (64, 64), (128, 128)])
def test_grid_sync_participating_subset(first_thread, participants):
    rounds = 4
    kernel = grid_subset_sync.compile(first_thread=first_thread, participants=participants, rounds=rounds)
    state = torch.zeros(3, dtype=torch.int32, device="musa")
    output = torch.full((rounds,), -1, dtype=torch.int32, device="musa")
    kernel(state, output)
    torch.testing.assert_close(output.cpu(), torch.arange(42, 42 + rounds, dtype=torch.int32), rtol=0, atol=0)
    assert state[2].item() == 0



@tilelang.jit(
    target="musa",
    execution_backend="cython",
    pass_configs={"tl.disable_thread_storage_sync": True},
)
def rank_subset_sync(state, output, first_thread, participants, rounds):
    state: T.Tensor((3,), "int32")
    output: T.Tensor((rounds,), "int32")
    with T.Kernel(1, threads=256):
        barriers = T.alloc_barrier([participants, participants])
        thread = T.get_thread_binding()
        if thread >= first_thread and thread < first_thread + participants:
            for step in T.serial(rounds):
                if thread == first_thread:
                    if T.get_rank() == 0:
                        start = T.call_extern("uint64", "clock64")
                        while T.call_extern("uint64", "clock64") - start < T.uint64(2000000):
                            T.evaluate(0)
                    state[2] = 41 + step + T.Cast("int32", T.get_rank())
                T.fence_sys_noflush()
                T.mbarrier_arrive(barriers[1])
                T.mbarrier_wait_parity(barriers[1], step % 2)
                T.multirank_sync(T.address_of(state[0]), 2, barriers[0], 0)
                if thread == first_thread:
                    output[step] = (
                        T.call_extern(
                            "int32",
                            "atomicAdd_system",
                            T.call_extern("handle", "tl::remote_ptr", T.address_of(state[2]), 1 - T.get_rank()),
                            0,
                        )
                        + 1
                    )
                T.multirank_sync(T.address_of(state[1]), 2, barriers[0], 1)


def _rank_rendezvous_worker(rank, rendezvous, first_thread, participants):
    from datetime import timedelta
    import torch.distributed as dist
    from tilelang.musa.distributed import get_allocator, tensor

    torch.musa.set_device(rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        rounds = 4
        compiled = rank_subset_sync.compile(first_thread=first_thread, participants=participants, rounds=rounds)
        with get_allocator(4096, device=f"musa:{rank}", local_rank=rank, num_local_ranks=2, group=dist.group.WORLD) as arena:
            state = tensor((3,), torch.int32, allocator=arena)
            output = torch.full((rounds,), -1, dtype=torch.int32, device=f"musa:{rank}")
            state.zero_()
            compiled.initialize(arena)
            torch.musa.synchronize()
            dist.barrier()
            compiled(state, output)
            torch.musa.synchronize()
            expected = torch.arange(43 - rank, 43 - rank + rounds, dtype=torch.int32)
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
            torch.testing.assert_close(state[:2].cpu(), torch.zeros(2, dtype=torch.int32), rtol=0, atol=0)
            dist.barrier()
    finally:
        dist.destroy_process_group()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("first_thread,participants", [(0, 32), (32, 32), (128, 128)])
def test_multirank_sync_participating_subset(first_thread, participants, tmp_path):
    if torch.musa.device_count() < 2:
        pytest.skip("requires two visible MUSA devices")
    repo = Path(__file__).resolve().parents[4]
    script = """
import sys
from testing.musa.mp31.distributed.test_peer_memory import _rank_rendezvous_worker
_rank_rendezvous_worker(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
"""
    workers = [subprocess.Popen(
        [sys.executable, "-c", script, str(rank), "file://" + str(tmp_path / "group"), str(first_thread), str(participants)],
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
