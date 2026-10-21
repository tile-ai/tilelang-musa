"""MUSA distributed resources and device interoperability helpers."""

from .dlpack import MUSA_DLPACK_DEVICE_TYPE, get_musa_dlpack_device
from .allocator import BaseAllocator, get_allocator
from .musa_ipc import MUSAIpcPeerTable, build_musa_ipc_peer_table
from .tensor import tensor

__all__ = [
    "MUSA_DLPACK_DEVICE_TYPE",
    "get_musa_dlpack_device",
    "BaseAllocator",
    "get_allocator",
    "MUSAIpcPeerTable",
    "build_musa_ipc_peer_table",
    "tensor",
]
