"""MUSA GEMM compatibility for kernels with explicit SQMMA scheduling."""

from tvm import tirx

from tilelang._typing import BufferLikeType
from tilelang.language.gemm_op import GemmWarpPolicy
from tilelang.language.gemm_op import gemm as _common_gemm

from .sqmma import sqmma_gemm, wait_sqmma

__all__ = ["gemm", "wait_wgmma", "warpgroup_commit_batch", "warpgroup_wait", "lma_wait"]


def gemm(
    A: BufferLikeType,
    B: BufferLikeType,
    C: BufferLikeType,
    transpose_A: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    clear_accum: bool = False,
    annotations: dict | None = None,
    *,
    wg_wait: int = 0,
) -> tirx.PrimExpr:
    """Accept the legacy deferred SQMMA keyword on the MUSA dialect.

    ``wg_wait=-1`` selects explicit SQMMA; the caller must wait before using
    the accumulator or reusing shared operands. The default remains synchronous.
    """
    if wg_wait == -1:
        if annotations:
            raise ValueError("Deferred SQMMA does not support additional GEMM annotations")
        return sqmma_gemm(A, B, C, transpose_A, transpose_B, policy, clear_accum)
    if wg_wait != 0:
        raise ValueError("MP31 SQMMA supports only wg_wait=-1 or 0")
    return _common_gemm(A, B, C, transpose_A, transpose_B, policy, clear_accum, annotations)


def wait_wgmma(id: int) -> tirx.Call:
    """Accept the legacy wait spelling for MP31 SQMMA completion."""
    if id != 0:
        raise ValueError("MP31 SQMMA supports only waiting for all operations (0)")
    return wait_sqmma()


# SDK 5 exposes TCE group control and LMA waiting as compiler builtins;
# there are no MUSA C wrappers for these operations yet.
def warpgroup_commit_batch() -> tirx.Call:
    """Commit prior TCE operations on MP31 with SDK 5 or newer.

    Matches develop's MUSA warpgroup commit; this is separate from the
    SQMMA wait-all API and from asynchronous memory-copy groups.
    """
    return tirx.call_extern("void", "__musa_tce_commit_group")


def warpgroup_wait(num_mma: int) -> tirx.Call:
    """Wait until at most num_mma committed TCE groups remain (SDK 5+)."""
    if not isinstance(num_mma, int) or isinstance(num_mma, bool) or num_mma < 0:
        raise ValueError("num_mma must be a non-negative compile-time integer")
    return tirx.call_extern("void", "__musa_tce_wait_group", num_mma)


def lma_wait() -> tirx.Call:
    """Wait for prior LMA operations on MP31 with SDK 5 or newer."""
    return tirx.call_extern("void", "__musa_lma_wait")
