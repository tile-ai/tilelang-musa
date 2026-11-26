"""MUSA device/stream integration for the common Cython call ABI."""

import ctypes

import torch

from tilelang.jit.adapter.cython import CythonKernelAdapter

from .libgen import MUSALibraryGenerator
from .wrapper import MUSAWrapper


def _device_providers():
    def current_device():
        return torch.device("musa", torch.musa.current_device())

    def current_stream(device):
        if device.type != "musa":
            raise ValueError(f"MUSA kernel expects MUSA tensors, got {device}")
        return int(torch.musa.current_stream(device).musa_stream)

    return current_device, current_stream


class MUSACythonKernelAdapter(CythonKernelAdapter):
    def initialize(self, allocator, stream=None):
        from tilelang.musa.distributed import BaseAllocator

        if not isinstance(allocator, BaseAllocator) or not allocator.initialized():
            raise ValueError("allocator must be an initialized MUSA BaseAllocator")
        table = allocator.table
        if table is None or not 3 <= allocator.table_size <= 1024:
            raise ValueError("allocator metadata table must contain 3 to 1024 entries")
        stream = 0 if stream is None else stream
        if isinstance(stream, bool) or not isinstance(stream, int):
            raise TypeError("stream must be a raw integer pointer")
        if stream < 0:
            raise ValueError("stream must be non-negative")
        if not hasattr(self.lib, "init_table"):
            # As in develop, initialization of a kernel without distributed
            # metadata is a no-op; still validate the supplied resource.
            return
        self.lib.init_table.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self.lib.init_table.restype = ctypes.c_int
        with torch.musa.device(allocator.device):
            result = self.lib.init_table(ctypes.c_void_p(table.data_ptr()), allocator.table_size, ctypes.c_void_p(stream))
        if result != 0:
            raise RuntimeError("Distributed kernel initialization failed: " + self.lib.get_last_error().decode("utf-8"))
        if not hasattr(self, "_metadata_owners"):
            self._metadata_owners = {}
        # Keep both the mappings and the host copy source alive. Explicit
        # collective close invalidates the resource and is checked at launch.
        self._metadata_owners[allocator.device] = (allocator, table)

    def _create_source_wrapper(self):
        return MUSAWrapper(self.target, self.dynamic_symbolic_map)

    def _create_library_generator(self):
        return MUSALibraryGenerator(self.target, verbose=self.verbose)

    def _get_device_providers(self):
        return _device_providers()

    def _process_buffer_device(self):
        return {
            buffer.name: (index, torch.device("musa"))
            for index, param in enumerate(self.prim_func.params)
            if (buffer := self.prim_func.buffer_map.get(param)) is not None
        }

    def _convert_torch_func(self):
        forward = super()._convert_torch_func()
        source = self.get_kernel_source(kernel_only=True)
        requires_metadata = any(name in source for name in (
            "tl::get_rank(", "tl::remote_ptr(", "tl::remote_store(", "tl::remote_add(", "tl::putmem_warp<", "tl::multirank_sync(",
        ))

        def call(*args, stream=-1, skip_tensor_validation=False):
            device = next((value.device for value in args if isinstance(value, torch.Tensor)), None)
            if device is not None and device.type != "musa":
                raise ValueError(f"MUSA kernel expects MUSA tensors, got {device}")
            with torch.musa.device(device):
                if requires_metadata:
                    owner = getattr(self, "_metadata_owners", {}).get(torch.musa.current_device())
                    if owner is None or not owner[0].initialized():
                        raise RuntimeError("initialize this distributed kernel with a live MUSA allocator before launch")
                if stream == -1:
                    active_stream = torch.musa.current_stream(device)
                elif stream == 0:
                    # A zero ExternalStream pointer creates a new stream in
                    # torch_musa; select the actual default stream explicitly.
                    active_stream = torch.musa.default_stream(device)
                else:
                    active_stream = torch.musa.ExternalStream(stream, device=device)
                with torch.musa.stream(active_stream):
                    try:
                        return forward(*args, stream=int(active_stream.musa_stream), skip_tensor_validation=skip_tensor_validation)
                    finally:
                        # A multi-launch call can fail after earlier launches
                        # were queued; keep their input storage alive as well.
                        for value in args:
                            if isinstance(value, torch.Tensor) and value.device.type == "musa":
                                value.record_stream(active_stream)

        return call
