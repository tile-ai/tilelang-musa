from __future__ import annotations

from tvm import tirx

from tilelang.language.gemm_op import GemmWarpPolicy, _gemm_impl
from tilelang.language.utils import BufferLikeType


def wmma_gemm(
    A: BufferLikeType,
    B: BufferLikeType,
    C: BufferLikeType,
    transpose_A: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    clear_accum: bool = False,
) -> tirx.Call:
    """Perform explicit MP31 WMMA GEMM on shared/shared or fragment operands.

    A and B must both be shared buffers or both be fragments; C must be a
    fragment. Shared operands are loaded into WMMA registers before executing
    the synchronous instruction. The shared/shared path requires a full 2D
    32-bit accumulator and uses linear shared layouts. The operation uses
    32-thread warps and never silently falls back to scalar GEMM.
    """
    return _gemm_impl(
        "tl.tileop.wmma_gemm",
        A,
        B,
        C,
        transpose_A,
        transpose_B,
        policy,
        clear_accum,
        annotations={"wg_wait": 0},
    )


__all__ = ["wmma_gemm"]
