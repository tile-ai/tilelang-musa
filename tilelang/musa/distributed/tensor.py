"""Tensor construction on ordinary or symmetric MUSA storage."""

import torch

from .allocator import BaseAllocator

__all__ = ["tensor"]


def tensor(shape, dtype, device=None, allocator=None, return_peers=None):
    if not isinstance(dtype, torch.dtype):
        dtype = dtype.as_torch()
    if allocator is None:
        if return_peers is not None:
            raise ValueError("return_peers requires an allocator")
        return torch.empty(shape, dtype=dtype, device=device or "musa")
    if not isinstance(allocator, BaseAllocator) or not allocator.initialized():
        raise ValueError("allocator must be an initialized MUSA BaseAllocator")
    if device is not None:
        requested = torch.device(device)
        if requested.type != "musa" or (requested.index is not None and requested.index != allocator.device):
            raise ValueError("tensor device does not match allocator device")
    return allocator._allocate_tensor(shape, dtype, bool(return_peers))
