"""MUSA device/stream integration for the common Cython call ABI."""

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

        def call(*args, stream=-1, skip_tensor_validation=False):
            device = next((value.device for value in args if isinstance(value, torch.Tensor)), None)
            if device is not None and device.type != "musa":
                raise ValueError(f"MUSA kernel expects MUSA tensors, got {device}")
            with torch.musa.device(device):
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
