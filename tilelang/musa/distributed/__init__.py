"""MUSA distributed resources and device interoperability helpers."""

from .dlpack import MUSA_DLPACK_DEVICE_TYPE, get_musa_dlpack_device

__all__ = ["MUSA_DLPACK_DEVICE_TYPE", "get_musa_dlpack_device"]
