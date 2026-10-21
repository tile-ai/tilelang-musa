from __future__ import annotations

from tilelang.backend.device_codegen import DeviceCodegen, global_func_device_codegen


_build_musa = global_func_device_codegen("target.build.musa")
_build_musa_source = global_func_device_codegen("target.build.musa_without_compile")


DEVICE_CODEGEN = DeviceCodegen(
    "musa",
    build=_build_musa,
    build_without_compile=_build_musa_source,
)
