"""Bounds descriptors for MUSA robust global-memory reads."""

from tvm import DataType, tirx


def make_robust_desc(base: tirx.PrimExpr, size_bytes: int | tirx.PrimExpr) -> tirx.PrimExpr:
    """Describe the readable byte range ``[base, base + size_bytes)``.

    Use with ``T.copy(..., src_robust_desc=desc)``. Reads outside this
    range return zero; destination bounds and copy synchronization are
    unchanged. The base must be a global-memory address, not a buffer value.
    Base and size must be uniform across the block; thread-dependent ranges
    are rejected because hardware descriptors use scalar registers.
    ``size_bytes`` must be in ``[0, 2**32 - 1]`` (the SDK's supported range).
    """
    base, size_bytes = tirx.convert(base), tirx.convert(size_bytes)
    if base.dtype != "handle":
        raise TypeError("make_robust_desc base must be a pointer, e.g. T.address_of(src[0])")
    size_dtype = DataType(size_bytes.dtype)
    if size_dtype.lanes != 1 or size_dtype.type_code not in (0, 1):
        raise TypeError("make_robust_desc size_bytes must be a scalar integer")
    if isinstance(size_bytes, tirx.IntImm) and size_bytes.value < 0:
        raise ValueError("make_robust_desc size_bytes must be non-negative")
    if isinstance(size_bytes, tirx.IntImm) and size_bytes.value > 0xFFFFFFFF:
        raise ValueError("make_robust_desc size_bytes must fit in 32 bits")
    return tirx.call_intrin("handle", tirx.op.Op.get("tl.musa.make_robust_desc"), base, size_bytes)


__all__ = ["make_robust_desc"]
