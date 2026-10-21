"""MUSA IPC and optional fabric-VMM transport primitives."""

import operator

import torch
import tvm_ffi

from ._tensor import _musa_tensor_from_ptr
from .dlpack import MUSA_DLPACK_DEVICE_TYPE


def _transport(name, capability=False):
    def call(*args):
        function = tvm_ffi.get_global_func("tl.musa.shared_memory." + name, allow_missing=True)
        if function is None:
            if capability:
                return False
            raise RuntimeError(f"MUSA shared-memory runtime function {name!r} is unavailable; build with USE_MUSA enabled")
        return function(*args)

    return call


_vmm_malloc = _transport("vmm_malloc")
_vmm_free = _transport("vmm_free")
_create_vmm_handle = _transport("create_vmm_handle")
_open_vmm_handle = _transport("open_vmm_handle")
_close_vmm_handle = _transport("close_vmm_handle")
_open_vmm_handles_contiguous = _transport("open_vmm_handles_contiguous")
_close_vmm_handles_contiguous = _transport("close_vmm_handles_contiguous")
_sync_vmm_handles_raw = _transport("sync_vmm_handles")
_create_ipc_handle = _transport("create_ipc_handle")
_open_ipc_handle = _transport("open_ipc_handle")
_close_ipc_handle = _transport("close_ipc_handle")
_sync_ipc_handles_raw = _transport("sync_ipc_handles")
_supports_vmm_fabric = _transport("supports_vmm_fabric", capability=True)
_supports_multicast = _transport("supports_multicast", capability=True)

_DTYPES = {
    "float32": torch.float32,
    "float": torch.float32,
    "float16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "double": torch.float64,
    "int32": torch.int32,
    "int": torch.int32,
    "int64": torch.int64,
    "long": torch.int64,
    "uint8": torch.uint8,
    "byte": torch.uint8,
    "uint16": torch.uint16,
    "int16": torch.int16,
    "uint32": torch.uint32,
    "uint64": torch.uint64,
    "int8": torch.int8,
    "bool": torch.bool,
}


def tensor_from_ptr(ptr_val, shape, dtype_str="float32", device=0, take_ownership=False, _owner=None):
    """View external MUSA memory without taking ownership of its allocation.

    The optional owner is retained by the storage, including derived views.
    Callers without an owner must keep the underlying allocation alive.
    """
    if take_ownership:
        raise NotImplementedError("tensor_from_ptr does not support ownership transfer")
    ptr_val = operator.index(ptr_val)
    if ptr_val <= 0:
        raise RuntimeError("Received null or negative pointer")
    if dtype_str not in _DTYPES:
        raise ValueError(f"Unsupported dtype string: {dtype_str!r}")
    shape = (shape,) if isinstance(shape, int) else shape
    shape = tuple(operator.index(dim) for dim in shape)
    if any(dim < 0 for dim in shape):
        raise ValueError("shape dimensions must be non-negative")
    dtype = _DTYPES[dtype_str]
    proxy = {torch.uint16: torch.int16, torch.uint32: torch.int32, torch.uint64: torch.int64}.get(dtype, dtype)
    with torch.musa.device(device):
        tensor = _musa_tensor_from_ptr(ptr_val, shape, proxy, MUSA_DLPACK_DEVICE_TYPE, device, owner=_owner)
    return tensor if proxy == dtype else tensor.view(dtype)


def _create_tensor(shape, dtype):
    return torch.empty(shape, dtype=dtype, device="musa")


def _sync_ipc_handles(rank, device_ids, buffer_ptrs_gpu_addr, all_gathered_handles, root_unique_id_opt=None):
    return _sync_ipc_handles_raw(rank, len(device_ids), buffer_ptrs_gpu_addr, b"".join(bytes(x) for x in all_gathered_handles))


def _sync_vmm_handles(rank, device_ids, buffer_ptrs_gpu_addr, all_gathered_handles):
    return _sync_vmm_handles_raw(rank, len(device_ids), buffer_ptrs_gpu_addr, b"".join(bytes(x) for x in all_gathered_handles))


def create_host_device_tensor(shape, dtype):
    raise NotImplementedError("MUSA managed host/device allocation is unavailable; use IPC or optional VMM handles")
