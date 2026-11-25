"""MUSA local-storage ownership rules used by pre-lowering validation."""

from tvm import tirx


def is_thread_local_projection(buffer, loop, index) -> bool:
    """Accept the bounded quotient indexing used by legacy per-thread arrays."""
    if len(buffer.shape) != 1 or not isinstance(index, tirx.FloorDiv):
        return False
    if index.a != loop.loop_var or not isinstance(index.b, tirx.IntImm):
        return False
    if not all(isinstance(value, tirx.IntImm) for value in (buffer.shape[0], loop.min, loop.extent)):
        return False
    local_extent, divisor, extent = int(buffer.shape[0]), int(index.b), int(loop.extent)
    return (
        int(loop.min) == 0
        and local_extent > 0
        and divisor == local_extent
        and 0 < extent <= divisor * local_extent
        and extent % divisor == 0
    )
