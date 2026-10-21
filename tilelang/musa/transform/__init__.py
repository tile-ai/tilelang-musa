"""MUSA-specific transformation frontends."""

from .. import _ffi_api


def LowerLDGSTG():
    """Lower global memory load/store to MUSA ldg/stg intrinsics."""
    return _ffi_api.LowerLDGSTG()  # type: ignore


def LowerLSUCopyHints():
    """Bind copy cache hints to global reads after cast/layout legalization."""
    return _ffi_api.LowerLSUCopyHints()  # type: ignore


def LowerRobustCopy():
    """Lower robust source reads and prepare host-evaluable descriptors."""
    return _ffi_api.LowerRobustCopy()  # type: ignore


def LowerFastDivmod():
    """Lower explicit MUSA fast integer division operations."""
    return _ffi_api.LowerFastDivmod()  # type: ignore


def LowerTMEIntrin():
    """Lower MP31 TME descriptors and barrier handles."""
    return _ffi_api.LowerTMEIntrin()  # type: ignore


def AnnotateRuntimePointerTMECopies():
    """Preserve raw-pointer copy provenance before layout/pipeline rewriting."""
    return _ffi_api.AnnotateRuntimePointerTMECopies()  # type: ignore


def ProducerConsumerWarpSpecialized():
    """Split eligible MP31 TME pipelines into producer and consumer warps."""
    return _ffi_api.ProducerConsumerWarpSpecialized()  # type: ignore


def LowerPartialThreadSync():
    """Lower partial shared-memory sync to MP31 TME barriers."""
    return _ffi_api.LowerPartialThreadSync()  # type: ignore


def LateVectorizePlanner():
    """Plan develop-compatible exp2/cast vectors in elementwise loops."""
    return _ffi_api.LateVectorizePlanner()  # type: ignore


def LowerL2Persistent():
    """Prepare per-invocation L2 access-policy windows on the launch stream."""
    return _ffi_api.LowerL2Persistent()  # type: ignore


def FlattenBufferWithoutPromotion():
    """Flatten buffers without implicitly widening indices (unsafe opt-out)."""
    return _ffi_api.FlattenBufferWithoutPromotion()  # type: ignore


def LowerAsyncCopy():
    """Convert remaining eligible copy loops, preserving explicit sync choices."""
    return _ffi_api.LowerAsyncCopy()  # type: ignore


def VectorizeSingleSide():
    """Form wide global accesses in pure copy loops when LDGSTG is enabled."""
    return _ffi_api.VectorizeSingleSide()  # type: ignore


__all__ = [
    "LowerLDGSTG",
    "LowerLSUCopyHints",
    "LowerRobustCopy",
    "LowerFastDivmod",
    "LowerTMEIntrin",
    "AnnotateRuntimePointerTMECopies",
    "LowerPartialThreadSync",
    "LateVectorizePlanner",
    "LowerL2Persistent",
    "FlattenBufferWithoutPromotion",
    "LowerAsyncCopy",
    "VectorizeSingleSide",
    "ProducerConsumerWarpSpecialized",
]
