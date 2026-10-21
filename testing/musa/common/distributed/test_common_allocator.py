"""Symmetric arena bounds, ownership, and real two-rank IPC exchange."""

import gc
import os
from pathlib import Path
import subprocess
import sys
import weakref

import pytest
import torch

import tilelang.testing
from tilelang.musa.distributed import BaseAllocator, build_musa_ipc_peer_table, get_allocator, tensor


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "dtype",
    [
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "bool",
        "float8_e4m3fn",
        "float8_e5m2",
    ],
)
def test_arena_dtypes_alignment_and_bounds(dtype):
    dtype = getattr(torch, dtype)
    with get_allocator(1024, is_distributed=False) as arena:
        first = tensor((3, 5), dtype, allocator=arena)
        second = tensor((3, 5), dtype, allocator=arena, return_peers=True)[0]
        assert first.dtype == second.dtype == dtype
        assert second.data_ptr() - first.data_ptr() == 256
        first.view(torch.uint8).fill_(11)
        second.view(torch.uint8).fill_(22)
        assert torch.all(first.view(torch.uint8).cpu() == 11)
        assert torch.all(second.view(torch.uint8).cpu() == 22)
        assert arena.peer_ptrs([first]) == [first.data_ptr()]
        assert arena.table.cpu().tolist() == [0, 1, first.data_ptr()]
        assert arena.table_size == 3
        with pytest.raises(MemoryError):
            tensor((1024,), torch.float32, allocator=arena)
        assert arena._offset == 512
    assert not arena.initialized()
    assert arena.table_size == 0
    with pytest.raises(RuntimeError, match="closed"):
        arena.peer_ptrs(first)
    arena.close()


@tilelang.testing.requires_musa
def test_arena_owner_survives_derived_storage():
    arena = get_allocator(1024, is_distributed=False)
    value = tensor((32,), torch.float32, allocator=arena)
    value.fill_(17)
    detached = value.detach()
    observed = weakref.ref(arena)
    del arena, value
    gc.collect()
    assert observed() is not None
    assert torch.equal(detached.cpu(), torch.full((32,), 17.0))
    del detached
    gc.collect()
    assert observed() is None


@tilelang.testing.requires_musa
def test_arena_explicit_zero_device_restores_context():
    if torch.musa.device_count() < 2:
        pytest.skip("requires two devices")
    previous = torch.musa.current_device()
    try:
        torch.musa.set_device(1)
        with get_allocator(1024, device="musa:0", is_distributed=False) as arena:
            assert arena.device == 0
            value = tensor((32,), torch.float32, allocator=arena)
            value.fill_(5)
            assert value.device.index == 0
            assert torch.musa.current_device() == 1
        assert torch.musa.current_device() == 1
    finally:
        torch.musa.set_device(previous)


@tilelang.testing.requires_musa
def test_arena_validation_and_empty_views():
    for arguments in ({"size": 0}, {"size": 32, "align": 0}, {"size": 32, "local_rank": 1}, {"size": 32, "device": "cpu"}):
        with pytest.raises(ValueError):
            BaseAllocator(is_distributed=False, **arguments)
    for option in ("use_vmm", "mumem", "use_mumem", "mcast_size"):
        with pytest.raises(NotImplementedError):
            BaseAllocator(1024, is_distributed=False, **{option: True})
    with get_allocator(1024, is_distributed=False) as arena:
        with pytest.raises(ValueError):
            tensor((-1,), torch.float32, allocator=arena)
        with pytest.raises(TypeError):
            tensor((1.5,), torch.float32, allocator=arena)
        with pytest.raises(ValueError):
            tensor((1,), torch.float32, device="cpu", allocator=arena)
        with pytest.raises(ValueError):
            arena.peer_ptrs(torch.empty(1, device="musa"))
        with pytest.raises(NotImplementedError):
            arena._allocate_tensor((1,), torch.float32, take_ownership=True)
        assert arena._offset == 0
        assert tensor((0, 3), torch.float32, allocator=arena).numel() == 0
        assert arena._offset == 0
    with pytest.raises(ValueError):
        tensor((1,), torch.float32, return_peers=False)
    assert tensor((4,), torch.float32).device.type == "musa"


def _allocator_worker(rank, rendezvous, scenario):
    from datetime import timedelta
    import torch.distributed as dist
    from tilelang.musa.distributed import musa_ipc

    torch.musa.set_device(rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        if scenario in ("bad_local", "mismatch", "import_failure"):
            local = torch.ones(32 if scenario != "mismatch" or rank == 0 else 16, device=f"musa:{rank}")
            if scenario == "bad_local" and rank == 0:
                local = local.cpu()
            original_open = musa_ipc._open_ipc_handle
            if scenario == "import_failure" and rank == 0:

                def fail(_handle):
                    raise RuntimeError("injected IPC import failure")

                musa_ipc._open_ipc_handle = fail
            try:
                with pytest.raises((ValueError, RuntimeError)):
                    build_musa_ipc_peer_table(local)
            finally:
                musa_ipc._open_ipc_handle = original_open
            # All ranks can proceed after failure; successfully imported peer
            # mappings on other ranks must have been rolled back.
            dist.barrier()
            with build_musa_ipc_peer_table(torch.ones(32, device=f"musa:{rank}")) as table:
                assert table.peer_ptr(1 - rank)
            return

        if scenario == "table":
            owner = torch.full((64,), -3.0, device=f"musa:{rank}")
            owner[8:40] = torch.arange(32, device=f"musa:{rank}") + rank * 100
            torch.musa.synchronize()
            with build_musa_ipc_peer_table(owner[8:40]) as table:
                peer = table.peer_tensor(1 - rank, (4, 8), torch.float32)
                assert torch.equal(peer.cpu().reshape(-1), torch.arange(32) + (1 - rank) * 100)
                peer.add_(1000)
                torch.musa.synchronize()
                dist.barrier()
                assert torch.equal(owner[8:40].cpu(), torch.arange(32) + rank * 100 + 1000)
                assert torch.all(owner[:8].cpu() == -3) and torch.all(owner[40:].cpu() == -3)
                with pytest.raises(ValueError):
                    table.peer_tensor(1 - rank, (33,), torch.float32)
                with pytest.raises(IndexError):
                    table.peer_ptr(2)
                with pytest.raises(ValueError):
                    table.peer_tensor(1 - rank, (32,), torch.int32)
            with pytest.raises(RuntimeError, match="closed"):
                table.peer_ptr(rank)
            table.close()
        else:
            with get_allocator(4096, device=f"musa:{rank}", local_rank=rank, num_local_ranks=2, group=dist.group.WORLD) as arena:
                peers = tensor((32,), torch.float32, allocator=arena, return_peers=True)
                guard = tensor((32,), torch.int32, allocator=arena)
                guard.fill_(-7)
                peers[rank].fill_(rank + 1)
                torch.musa.synchronize()
                dist.barrier()
                assert arena.peer_ptrs(peers) == [view.data_ptr() for view in peers]
                assert arena.table.cpu().tolist()[:2] == [rank, 2]
                assert torch.all(peers[1 - rank].cpu() == 2 - rank)
                peers[1 - rank].add_(100)
                torch.musa.synchronize()
                dist.barrier()
                assert torch.all(peers[rank].cpu() == rank + 101)
                assert torch.all(guard.cpu() == -7)
    finally:
        dist.destroy_process_group()


@tilelang.testing.requires_musa
@pytest.mark.parametrize("scenario", ["table", "allocator", "bad_local", "mismatch", "import_failure"])
def test_symmetric_two_process_exchange(scenario, tmp_path):
    if torch.musa.device_count() < 2:
        pytest.skip("requires two visible devices")
    repo = Path(__file__).resolve().parents[4]
    script = """
import sys
sys.meta_path = [f for f in sys.meta_path if type(f).__name__ != 'ScikitBuildRedirectingFinder']
from testing.musa.common.distributed.test_common_allocator import _allocator_worker
_allocator_worker(int(sys.argv[1]), sys.argv[2], sys.argv[3])
"""
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(rank), "file://" + str(tmp_path / "group"), scenario],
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
            output, error = worker.communicate(timeout=90)
            assert worker.returncode == 0, f"rank {rank}: {output}\n{error}"
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
            worker.communicate()
