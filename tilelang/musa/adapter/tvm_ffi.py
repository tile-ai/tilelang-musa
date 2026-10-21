"""MUSA stream scopes and DLPack argument exchange for TVM-FFI kernels."""

import torch
import tvm_ffi

from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter


class MUSATVMFFIKernelAdapter(TVMFFIKernelAdapter):
    def _invoke_executable(self, executable, args):
        # Convert inside the selected FFI stream scope, as in develop. This
        # also supports Torch builds whose fast tensor exchange is CUDA-only.
        return executable(*[tvm_ffi.from_dlpack(value) if isinstance(value, torch.Tensor) else value for value in args])

    def _convert_torch_func(self):
        forward = super()._convert_torch_func()

        def call(*inputs, stream=None):
            if stream is not None:
                if isinstance(stream, bool) or not isinstance(stream, int):
                    raise TypeError("stream must be a raw integer pointer")
                if stream < 0:
                    raise ValueError("stream must be non-negative")
            device = next((value.device for value in inputs if isinstance(value, torch.Tensor)), None)
            if device is not None and device.type != "musa":
                raise ValueError(f"MUSA kernel expects MUSA tensors, got {device}")
            with torch.musa.device(device):
                device_id = torch.musa.current_device()
                if stream is None:
                    active = torch.musa.current_stream()
                elif stream == 0:
                    # torch_musa.ExternalStream(0) creates a new stream rather
                    # than wrapping the default stream on supported Torch builds.
                    active = torch.musa.default_stream(device_id)
                else:
                    active = torch.musa.ExternalStream(stream, device=device_id)
                ffi_device = tvm_ffi.device("ext_dev", device_id)
                with torch.musa.stream(active), tvm_ffi.use_raw_stream(ffi_device, int(active.musa_stream)):
                    try:
                        return forward(*inputs)
                    finally:
                        for value in inputs:
                            if isinstance(value, torch.Tensor) and value.device.type == "musa":
                                value.record_stream(active)

        return call
