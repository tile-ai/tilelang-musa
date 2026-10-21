"""IPC-backed symmetric bump arenas for MUSA communication kernels."""

from __future__ import annotations

from math import prod
import operator
import threading

import torch
import torch.distributed as dist

from .dlpack import get_musa_dlpack_device
from ._tensor import _musa_tensor_from_ptr
from .musa_ipc import build_musa_ipc_peer_table

__all__ = ["BaseAllocator", "get_allocator"]


class BaseAllocator:
    """Allocate equally aligned offsets from one byte arena per rank.

    Ranks must issue the same allocations in the same order. IPC construction
    and close are collective; allocation is local. VMM/multicast allocators are
    intentionally unsupported, matching the develop allocator policy.
    """

    def __init__(
        self,
        size,
        device="musa",
        is_distributed=True,
        local_rank=0,
        num_local_ranks=1,
        group=None,
        align=256,
        use_vmm=None,
        mcast_size=None,
        mumem=None,
        use_mumem=None,
    ):
        if use_vmm or mcast_size is not None or mumem or use_mumem:
            raise NotImplementedError("MUMEM/VMM/multicast allocation is not implemented; use the IPC path")
        requested = torch.device(device)
        if requested.type != "musa":
            raise ValueError("MUSA allocator requires a MUSA device")
        self.size, self.align = operator.index(size), operator.index(align)
        self.local_rank, self.num_local_ranks = operator.index(local_rank), operator.index(num_local_ranks)
        if self.size <= 0 or self.align <= 0:
            raise ValueError("size and align must be positive")
        if not 0 <= self.local_rank < self.num_local_ranks:
            raise ValueError("local_rank must be in [0, num_local_ranks)")
        self.device = torch.musa.current_device() if requested.index is None else requested.index
        self.group = group
        if is_distributed:
            if group is None or not dist.is_initialized():
                raise RuntimeError("an initialized process group is required for a distributed allocator")
            if (dist.get_rank(group), dist.get_world_size(group)) != (self.local_rank, self.num_local_ranks):
                raise ValueError("allocator rank/world does not match the process group")
        elif (self.local_rank, self.num_local_ranks) != (0, 1):
            raise ValueError("non-distributed allocators require rank 0 and world size 1")
        self._offset, self._closed, self._initialized = 0, False, False
        self._lock = threading.RLock()
        self._peer_table = None
        self._base_tensor = torch.empty(self.size, dtype=torch.uint8, device=f"musa:{self.device}")
        if is_distributed and self.num_local_ranks > 1:
            self._peer_table = build_musa_ipc_peer_table(self._base_tensor, group=group)
        pointers = self._pointers()
        self._table = torch.tensor([self.local_rank, self.num_local_ranks, *pointers], dtype=torch.uint64, device="cpu")
        self._initialized = True

    def _pointers(self):
        if self._peer_table is None:
            return [self._base_tensor.data_ptr()]
        return [self._peer_table.peer_ptr(rank) for rank in range(self.num_local_ranks)]

    def initialized(self):
        return self._initialized and not self._closed

    def _allocate_tensor(self, shape, dtype, return_peers=False, take_ownership=False):
        if take_ownership:
            raise NotImplementedError("ownership transfer is not implemented")
        if not self.initialized():
            raise RuntimeError("cannot allocate from a closed or uninitialized allocator")
        if not isinstance(dtype, torch.dtype):
            dtype = dtype.as_torch()
        shape = (shape,) if isinstance(shape, int) else shape
        shape = tuple(operator.index(dim) for dim in shape)
        if any(dim < 0 for dim in shape):
            raise ValueError("shape dimensions must be non-negative")
        needed = prod(shape) * torch.empty((), dtype=dtype).element_size()
        allocated = ((needed + self.align - 1) // self.align) * self.align
        proxy = {torch.uint16: torch.int16, torch.uint32: torch.int32, torch.uint64: torch.int64}.get(dtype, dtype)
        if dtype in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)):
            proxy = torch.uint8
        with self._lock:
            if self._offset + allocated > self.size:
                raise MemoryError(f"allocation needs {allocated} bytes, only {self.size - self._offset} remain")
            offset = self._offset
            views = []
            device_type, device = get_musa_dlpack_device(self._base_tensor)
            with torch.musa.device(self.device):
                for pointer in self._pointers():
                    view = _musa_tensor_from_ptr(pointer + offset, shape, proxy, device_type, device, owner=self)
                    if proxy != dtype:
                        view = view.view(dtype)
                    view._tilelang_allocator = self
                    view._tilelang_allocator_offset = offset
                    view._tilelang_allocator_nbytes = needed
                    views.append(view)
            # Failed view construction must not consume an arena allocation.
            self._offset += allocated
        return views if return_peers else views[self.local_rank]

    def peer_ptrs(self, value):
        if not self.initialized():
            raise RuntimeError("cannot access a closed allocator")
        values = list(value) if isinstance(value, (list, tuple)) else [value]
        if not values or not all(isinstance(t, torch.Tensor) for t in values):
            raise TypeError("peer_ptrs expects a MUSA tensor or list of tensors")
        if len(values) > 1 and len(values) != self.num_local_ranks:
            raise ValueError("peer list must contain num_local_ranks tensors")
        if any(t.device.type != "musa" or getattr(t, "_tilelang_allocator", None) is not self for t in values):
            raise ValueError("tensor is not owned by this allocator")
        return [t.data_ptr() for t in values]

    def close(self):
        if self._closed:
            return
        if self._peer_table is not None:
            self._peer_table.close()
            self._peer_table = None
        else:
            torch.musa.synchronize(self.device)
        self._base_tensor = self._table = None
        self._closed = True

    @property
    def table(self):
        return self._table

    @property
    def table_size(self):
        return 0 if self._table is None else self._table.numel()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def get_allocator(
    size=2**30,
    device="musa",
    is_distributed=True,
    local_rank=0,
    num_local_ranks=1,
    group=None,
    use_vmm=None,
    mcast_size=None,
    mumem=None,
    use_mumem=None,
):
    return BaseAllocator(
        size,
        device,
        is_distributed,
        local_rank,
        num_local_ranks,
        group,
        use_vmm=use_vmm,
        mcast_size=mcast_size,
        mumem=mumem,
        use_mumem=use_mumem,
    )
