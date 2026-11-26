"""MTRTC execution backend for TileLang.

MTRTC (MUSA Runtime Compilation) compiles MUSA device source at runtime, which
is the MUSA counterpart of the CUDA/NVRTC backend.  This package provides the
runtime compiler binding, the Python launcher generator, the kernel adapter and
the disk cache integration.

``libmtrtc.so`` is a large compiler library, so availability probing is lazy:
importing this package never loads it, only :func:`is_mtrtc_available` (called
when the execution backend is resolved) does.
"""

import logging

__all__ = [
    "MTRTCKernelAdapter",
    "MTRTCWrapper",
    "MTRTCLibraryGenerator",
    "is_mtrtc_available",
    "check_mtrtc_available",
]

logger = logging.getLogger(__name__)

MTRTC_UNAVAILABLE_MESSAGE = (
    "MTRTC backend is unavailable: libmtrtc.so and/or the MUSA driver library "
    "cannot be loaded. Install a MUSA toolkit with MTRTC support, or use "
    "execution_backend='tvm_ffi'."
)

_probe_result: bool | None = None


def is_mtrtc_available() -> bool:
    """Return whether libmtrtc and the MUSA driver can be loaded.

    The first call loads ``libmtrtc.so``; the result is cached afterwards.
    """
    global _probe_result
    if _probe_result is None:
        try:
            from tilelang.musa.mtrtc import is_mtrtc_available as _mtrtc_library_available

            from .driver import is_musa_driver_available

            _probe_result = bool(_mtrtc_library_available() and is_musa_driver_available())
        except Exception as err:  # pragma: no cover - depends on the installed toolkit
            logger.debug("MTRTC backend probe failed: %s", err)
            _probe_result = False
    return _probe_result


def check_mtrtc_available():
    """Raise ``ImportError`` when the MTRTC backend cannot be used."""
    if not is_mtrtc_available():
        raise ImportError(MTRTC_UNAVAILABLE_MESSAGE)


# Imported after the availability helpers: ``adapter`` imports them from this
# package during its own initialization.
from .adapter import MTRTCKernelAdapter  # noqa: E402
from .libgen import MTRTCLibraryGenerator  # noqa: E402
from .wrapper import MTRTCWrapper  # noqa: E402
