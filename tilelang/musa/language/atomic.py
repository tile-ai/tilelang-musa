"""MUSA integer atomics, including tile-region SIMT lowering."""

from tvm import ir, tirx

from tilelang.language.atomic import _MEMORY_ORDER_ID_MAP
from tilelang.language.builtin import access_ptr
from tilelang.language.utils import get_extent
from tilelang.utils.language import legalize_pairwise_extents, to_buffer_region

__all__ = ["atomic_and", "atomic_or", "atomic_xor", "atomic_inc", "atomic_dec"]


def _atomic(name, dst, value, memory_order, use_tma):
    src_extent, dst_extent = get_extent(value), get_extent(dst)
    order = _MEMORY_ORDER_ID_MAP[memory_order] if memory_order else 0
    if dst_extent is None and src_extent is None:
        pointer = access_ptr(dst, "rw")
        value = tirx.Cast(pointer.args[0].dtype, value)
        return tirx.call_intrin("handle", tirx.op.Op.get(f"tl.musa.atomic_{name}_elem_op"), pointer, value, order)
    if isinstance(dst, tirx.Buffer) and isinstance(value, tirx.Buffer):
        ir.assert_structural_equal(dst.shape, value.shape)
    if src_extent:
        value = to_buffer_region(value, access_type="r", extents=src_extent)
    src_extent = list(src_extent) if src_extent else [1] * len(dst_extent)
    dst_extent = list(dst_extent) if dst_extent else [1] * len(src_extent)
    src_extent, dst_extent = legalize_pairwise_extents(src_extent, dst_extent)
    dst = to_buffer_region(dst, access_type="w", extents=dst_extent)
    annotations = {"use_tma": 1} if use_tma else {}
    if memory_order is not None:
        annotations["memory_order"] = order
    return tirx.call_intrin("handle", tirx.op.Op.get(f"tl.musa.tileop.atomic{name}"), value, dst, annotations=annotations)


def atomic_and(dst, value, memory_order: str | None = None, use_tma: bool = False):
    """Atomically bitwise-and into an integer address or region.

    Like develop, memory_order is accepted but ignored by the device wrapper.
    use_tma is an annotation; these integer operations use SIMT on MP31.
    No previous-value result is returned.
    """
    return _atomic("and", dst, value, memory_order, use_tma)


def atomic_or(dst, value, memory_order: str | None = None, use_tma: bool = False):
    """Atomically bitwise-or; see atomic_and for ordering and tile semantics."""
    return _atomic("or", dst, value, memory_order, use_tma)


def atomic_xor(dst, value, memory_order: str | None = None, use_tma: bool = False):
    """Atomically bitwise-xor; see atomic_and for ordering and tile semantics."""
    return _atomic("xor", dst, value, memory_order, use_tma)


def atomic_inc(dst, value, memory_order: str | None = None, use_tma: bool = False):
    """Increment an unsigned 32-bit word, wrapping to zero at value (inclusive).

    int32 storage is interpreted as unsigned bits, matching develop and the SDK.
    memory_order is accepted but ignored; tile regions use SIMT.
    """
    return _atomic("inc", dst, value, memory_order, use_tma)


def atomic_dec(dst, value, memory_order: str | None = None, use_tma: bool = False):
    """Decrement an unsigned 32-bit word, replacing zero or >value with value.

    int32 storage is interpreted as unsigned bits, matching develop and the SDK.
    memory_order is accepted but ignored; tile regions use SIMT.
    """
    return _atomic("dec", dst, value, memory_order, use_tma)
