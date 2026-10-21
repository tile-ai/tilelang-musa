"""Collective MUSA IPC peer-pointer tables for same-host process groups."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from math import prod
import operator
from collections.abc import Sequence

import torch
import torch.distributed as dist

from ._tensor import _musa_tensor_from_ptr
from .dlpack import get_musa_dlpack_device
from .shared_memory import _close_ipc_handle, _create_ipc_handle, _open_ipc_handle

__all__ = ["MUSAIpcPeerTable", "build_musa_ipc_peer_table"]


def _collective_check(stage, error, group, size):
    status = None if error is None else f"{type(error).__name__}: {error}"
    statuses = [None] * size
    dist.all_gather_object(statuses, status, group=group)
    failures = [f"rank {rank}: {value}" for rank, value in enumerate(statuses) if value is not None]
    if failures:
        raise RuntimeError(f"MUSA IPC peer-table stage '{stage}' failed ({'; '.join(failures)})")


@dataclass
class MUSAIpcPeerTable:
    """Keep the local allocation and every imported mapping alive.

    Creation and close are collective. Close before destroying the group, and
    do not use any peer view after close. Tensor views retain this owner through
    their storage, including views produced by detach/reshape.
    """

    rank: int
    group_size: int
    local_tensor: torch.Tensor
    peer_ptrs: torch.Tensor
    opened_ptrs: list[int]
    group: dist.ProcessGroup
    _closed: bool = False

    def peer_ptr(self, rank: int) -> int:
        if self._closed:
            raise RuntimeError("cannot access a closed IPC peer table")
        rank = operator.index(rank)
        if not 0 <= rank < self.group_size:
            raise IndexError(f"peer rank must be in [0, {self.group_size})")
        return int(self.peer_ptrs[rank].item())

    def peer_tensor(self, rank: int, shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
        if dtype != self.local_tensor.dtype:
            raise ValueError("peer dtype must match the symmetric allocation dtype")
        shape = tuple(operator.index(dim) for dim in shape)
        if any(dim < 0 for dim in shape):
            raise ValueError("peer tensor dimensions must be non-negative")
        if prod(shape) > self.local_tensor.numel():
            raise ValueError("peer view exceeds the symmetric allocation")
        pointer = self.peer_ptr(rank)
        device_type, device = get_musa_dlpack_device(self.local_tensor)
        with torch.musa.device(self.local_tensor.device):
            return _musa_tensor_from_ptr(pointer, shape, dtype, device_type, device, owner=self)

    def close(self) -> None:
        if self._closed:
            return
        error = None
        try:
            torch.musa.synchronize(self.local_tensor.device)
        except Exception as caught:
            error = caught
        _collective_check("synchronize device work", error, self.group, self.group_size)
        error = None
        with torch.musa.device(self.local_tensor.device):
            for rank, pointer in enumerate(self.opened_ptrs):
                if rank != self.rank and pointer:
                    # The native closer consumes its registry entry even if
                    # the driver reports an error. Never retry that pointer.
                    self.opened_ptrs[rank] = 0
                    try:
                        _close_ipc_handle(pointer)
                    except Exception as caught:
                        if error is None:
                            error = caught
        _collective_check("close imported IPC mappings", error, self.group, self.group_size)
        dist.barrier(group=self.group)
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def build_musa_ipc_peer_table(local_tensor, *, group=None, device_ids=None) -> MUSAIpcPeerTable:
    """Export symmetric contiguous allocations and import all remote ranks.

    Every rank must see the devices in ``device_ids``. Errors are exchanged
    before advancing a collective stage, so one invalid local tensor cannot
    strand the remaining ranks in the next all-gather.
    """
    if not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized before building an IPC table")
    group = dist.group.WORLD if group is None else group
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    error, record = None, None
    try:
        if not isinstance(local_tensor, torch.Tensor) or local_tensor.device.type != "musa":
            raise ValueError("local_tensor must live on a MUSA device")
        if not local_tensor.is_contiguous() or local_tensor.numel() == 0:
            raise ValueError("local_tensor must be non-empty and contiguous")
        devices = list(range(size)) if device_ids is None else [operator.index(d) for d in device_ids]
        if len(devices) != size or len(set(devices)) != size:
            raise ValueError("device_ids must contain one unique device per rank")
        if any(not 0 <= d < torch.musa.device_count() for d in devices):
            raise ValueError("device_ids contains an unavailable MUSA device")
        if local_tensor.device.index != devices[rank]:
            raise ValueError("local tensor device does not match device_ids[rank]")
        with torch.musa.device(local_tensor.device):
            record = {
                "handle": bytes(_create_ipc_handle(local_tensor.data_ptr())),
                "shape": tuple(local_tensor.shape),
                "dtype": str(local_tensor.dtype),
                "devices": devices,
            }
    except Exception as caught:
        error = caught
    _collective_check("export local allocation", error, group, size)
    records = [None] * size
    dist.all_gather_object(records, record, group=group)
    expected = {key: record[key] for key in ("shape", "dtype", "devices")}
    for peer, entry in enumerate(records):
        if {key: entry[key] for key in expected} != expected:
            raise ValueError(f"rank {peer} allocation or device list is not symmetric")

    opened = [0] * size
    opened[rank] = local_tensor.data_ptr()
    error, peer_ptrs = None, None
    try:
        with torch.musa.device(local_tensor.device):
            for peer, entry in enumerate(records):
                if peer != rank:
                    opened[peer] = int(_open_ipc_handle(entry["handle"]))
            peer_ptrs = torch.tensor(opened, dtype=torch.uint64, device=local_tensor.device)
    except Exception as caught:
        error = caught
    try:
        _collective_check("import peer allocations", error, group, size)
    except Exception:
        with torch.musa.device(local_tensor.device):
            for peer, pointer in enumerate(opened):
                if peer != rank and pointer:
                    with suppress(Exception):
                        _close_ipc_handle(pointer)
        raise
    return MUSAIpcPeerTable(rank, size, local_tensor, peer_ptrs, opened, group)
