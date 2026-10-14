"""Thin bindings to MUSA C functions and function templates."""

from tvm import tirx


def fence_sys() -> tirx.Call:
    """Issue a system-scope memory fence in the calling thread.

    Maps to ``tl::fence_sys()``, a thin wrapper for MUSA C
    ``__threadfence_system()``. This is not a thread barrier or a wait for
    asynchronous copies or SQMMA operations.
    """
    return tirx.call_intrin("handle", tirx.op.Op.get("tl.musa.fence_sys"))


__all__ = ["fence_sys"]
