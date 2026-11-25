"""Explicit 128-thread warp-group scopes used by legacy MUSA kernels.

Adapted from develop 7a73a4cf tilelang/language/warpgroup.py.
"""

from tvm.ffi import register_object
from tvm.tirx.script.builder.frame import TIRFrame

from tilelang import _ffi_api
from tilelang.language.kernel import get_thread_bindings, get_thread_extents


@register_object("tl.WarpSpecializeFrame")
class WarpSpecializeFrame(TIRFrame):
    """
    WarpSpecializeFrame is a custom TIRFrame that manages warp group indices
    and handles the entry and exit of the kernel launch scope.
    """


def WarpSpecialize(*warp_group_idx) -> WarpSpecializeFrame:
    """Limit a scope to the requested groups of 128 linearized threads.

    For example, ``T.ws(1, 3)`` selects threads 128..255 and 384..511.
    Group IDs must be non-negative compile-time integers.
    """
    if not warp_group_idx or any(not isinstance(i, int) or isinstance(i, bool) or i < 0 for i in warp_group_idx):
        raise ValueError("warp_group_idx must contain non-negative integer group IDs")
    id_x, id_y, id_z = get_thread_bindings()
    ex_x, ex_y, ex_z = get_thread_extents()
    tid = id_x
    if ex_y > 1:
        tid = id_y * ex_x + tid
    if ex_z > 1:
        tid = id_z * (ex_y * ex_x) + tid

    # Preserve the legacy MATE grouping of four 32-thread warps.
    warp_group_size = 128

    return _ffi_api.WarpSpecialize(list(warp_group_idx), tid, warp_group_size)


# Alias for WarpSpecialize for more concise usage
ws = WarpSpecialize

__all__ = ["WarpSpecialize", "ws"]
