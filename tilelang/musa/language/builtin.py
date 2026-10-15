"""Thin bindings to MUSA C functions and function templates."""

from tvm import tirx


def fence_sys() -> tirx.Call:
    """Issue a system-scope memory fence in the calling thread.

    Maps to ``tl::fence_sys()``, a thin wrapper for MUSA C
    ``__threadfence_system()``. This is not a thread barrier or a wait for
    asynchronous copies or SQMMA operations.
    """
    return tirx.call_intrin("handle", tirx.op.Op.get("tl.musa.fence_sys"))


def sync_warp(mask: int | tirx.PrimExpr | None = None) -> tirx.Call:
    """Synchronize a native MUSA warp through the SDK's ``__syncwarp``.

    ``mask`` is forwarded for compatibility with the common interface and
    ``develop``. MTCC 5.2/5.3 accepts but ignores it: do not rely on a partial
    mask to select participating lanes. This follows the SDK's native warp
    semantics, without emulating a 32-lane warp on MP22 or a masked barrier.
    This is not a wait for asynchronous copies or SQMMA operations.

    This explicit operation does not disable automatic ThreadSync or suppress
    additional storage barriers inserted by the compiler.
    """
    if mask is not None:
        return tirx.call_intrin("void", tirx.op.Op.get("tl.sync_warp"), mask)
    return tirx.call_intrin("void", tirx.op.Op.get("tl.sync_warp"))


__all__ = ["fence_sys", "sync_warp"]
