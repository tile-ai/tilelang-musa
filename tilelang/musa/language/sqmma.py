from __future__ import annotations

from tvm import tirx

from tilelang.language.gemm_op import GemmWarpPolicy, _gemm_impl
from tilelang.language.utils import BufferLikeType


def sqmma_gemm(
    A: BufferLikeType,
    B: BufferLikeType,
    C: BufferLikeType,
    transpose_A: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    clear_accum: bool = False,
) -> tirx.Call:
    """Issue an explicit MP31 SQMMA operation without an implicit wait.

    Call :func:`wait_sqmma` before accessing the accumulator outside SQMMA, or
    reusing the input shared buffers. All threads in the participating squads
    must execute the issue and wait operations convergently.

    Use ``T.gemm`` for automatic instruction selection and implicit waiting.
    Automatic TME pipelines retain warp specialization and release each shared
    stage only after an explicit wait in the same iteration. Manually
    specialized kernels keep their user-provided synchronization.
    """
    return _gemm_impl(
        "tl.tileop.sqmma_gemm",
        A,
        B,
        C,
        transpose_A,
        transpose_B,
        policy,
        clear_accum,
        annotations={"wg_wait": -1},
    )


def wait_sqmma() -> tirx.Call:
    """Wait for all preceding MP31 SQMMA operations in the calling squad.

    This waits for SQMMA computation only; asynchronous copies and cross-squad
    shared-memory reuse still require their own synchronization.
    """
    return tirx.call_intrin("handle", tirx.op.Op.get("tl.musa.wait_sqmma"))


__all__ = ["sqmma_gemm", "wait_sqmma"]
