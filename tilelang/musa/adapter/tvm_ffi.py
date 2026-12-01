"""MUSA stream scopes and DLPack argument exchange for TVM-FFI kernels."""

from contextlib import nullcontext
from contextvars import ContextVar

import torch
import tvm_ffi

from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter


# Calls may be reentrant or concurrent. Keep the conversion policy call-local.
_manual_dlpack = ContextVar("tilelang_musa_manual_dlpack", default=True)


class MUSATVMFFIKernelAdapter(TVMFFIKernelAdapter):
    @staticmethod
    def get_current_device_functor():
        from ..runtime import _current_device
        return _current_device

    @staticmethod
    def get_current_stream_functor(device=None):
        return lambda: int(torch.musa.current_stream(device).musa_stream)

    def _invoke_executable(self, executable, args):
        if not _manual_dlpack.get():
            return executable(*args)
        # Explicit overrides need FFI tensors so native Torch exchange cannot
        # replace the selected stream while unpacking the call arguments.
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
                implicit = stream is None and device is not None
                if stream is None:
                    active = torch.musa.current_stream()
                elif stream == 0:
                    # torch_musa.ExternalStream(0) creates a new stream rather
                    # than wrapping the default stream on supported Torch builds.
                    active = torch.musa.default_stream(device_id)
                else:
                    active = torch.musa.ExternalStream(stream, device=device_id)
                # Native FFI obtains/restores the current Torch stream during
                # tensor unpacking. No Python stream scope is needed there.
                torch_scope = nullcontext() if implicit else torch.musa.stream(active)
                ffi_scope = nullcontext() if implicit else tvm_ffi.use_raw_stream(
                    tvm_ffi.device("ext_dev", device_id), int(active.musa_stream)
                )
                with torch_scope, ffi_scope:
                    token = _manual_dlpack.set(not implicit)
                    try:
                        # Caller-owned outputs already occupy their native FFI
                        # argument slots; no allocation or repacking is needed.
                        if implicit and not self.result_idx:
                            expected_inputs = len(self.params)
                            if len(inputs) != expected_inputs:
                                raise ValueError(f"Kernel expected {expected_inputs} inputs, but {len(inputs)} are provided.")
                            self._invoke_executable(self._get_executable(device), inputs)
                            return []
                        return forward(*inputs)
                    finally:
                        _manual_dlpack.reset(token)
                        for value in inputs:
                            if isinstance(value, torch.Tensor) and value.device.type == "musa":
                                value.record_stream(active)

        return call
