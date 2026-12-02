"""MUSA-specific transformation frontends."""

from .. import _ffi_api
from .conjugate_bridge import (
    ConjugateBridge,
    LowerMaskedConsumerBarrier,
    PruneDisjointSharedSync,
    VectorizeLocalMaxMerge,
)
from .prepare_wmma_layouts import PrepareWmmaLayouts
from .decouple_type_cast import DecoupleTypeCast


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


def LowerExplicitAsyncCopy():
    """Resolve scalar async requests with their enclosing vectorized loops."""
    return _ffi_api.LowerExplicitAsyncCopy()  # type: ignore


def LowerLegacyAsyncCopy():
    """Lower legacy force-async hints after lane vectorization."""
    return _ffi_api.LowerLegacyAsyncCopy()  # type: ignore


def MergeAsyncCopyGuards():
    """Merge invariant private-buffer guards around tagged copy groups."""
    return _ffi_api.MergeAsyncCopyGuards()  # type: ignore


def VectorizeSingleSide():
    """Form wide global accesses in pure copy loops when LDGSTG is enabled."""
    return _ffi_api.VectorizeSingleSide()  # type: ignore


def MergeAsyncCopy():
    """Merge contiguous narrow MUSA async copies with invariant predicates."""
    return _ffi_api.MergeAsyncCopy()  # type: ignore


__all__ = [
    "ConjugateBridge",
    "DecoupleTypeCast",
    "LowerLDGSTG",
    "LowerMaskedConsumerBarrier",
    "PrepareWmmaLayouts",
    "PruneDisjointSharedSync",
    "VectorizeLocalMaxMerge",
    "LowerLSUCopyHints",
    "PrepareLSUCacheHint",
    "LowerLSUCacheHint",
    "LowerRobustCopy",
    "LowerFastDivmod",
    "LowerTMEIntrin",
    "AnnotateRuntimePointerTMECopies",
    "LowerPartialThreadSync",
    "LateVectorizePlanner",
    "LowerL2Persistent",
    "FlattenBufferWithoutPromotion",
    "LowerAsyncCopy",
    "LowerExplicitAsyncCopy",
    "LowerLegacyAsyncCopy",
    "MergeAsyncCopyGuards",
    "MergeAsyncCopy",
    "VectorizeSingleSide",
    "ProducerConsumerWarpSpecialized",
]


def PrepareLSUCacheHint():
    """Preserve typed LSU accesses during memory analysis and vectorization."""
    return _ffi_api.PrepareLSUCacheHint()


def LowerLSUCacheHint():
    """Restore hinted scalar/vector accesses after vectorization."""
    return _ffi_api.LowerLSUCacheHint()


def LowerDeviceKernelLaunch():
    """Lower launches while omitting unused device scalar parameters."""
    return _ffi_api.LowerDeviceKernelLaunch()


def LowerIEEEReciprocal():
    """Keep explicit FP32 RN reciprocals vectorizable without changing rounding."""
    return _ffi_api.LowerIEEEReciprocal()
