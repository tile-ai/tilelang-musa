from __future__ import annotations

from typing import TYPE_CHECKING

import tvm
from tvm import tirx

from tilelang import _ffi_api
from tilelang._typing import BufferLikeType, BufferLikeTypeTuple
from tilelang.layout.layout import Layout

if TYPE_CHECKING:
    from tilelang.layout import Fragment, Layout


def _get_buffer_info(buffer_or_load_or_region: BufferLikeType) -> tuple[tirx.Buffer, list[int], str]:
    if isinstance(buffer_or_load_or_region, tirx.Buffer):
        return buffer_or_load_or_region, list(buffer_or_load_or_region.shape), buffer_or_load_or_region.dtype
    if isinstance(buffer_or_load_or_region, tirx.BufferRegion):
        buf = buffer_or_load_or_region.buffer
        return buf, [r.extent for r in buffer_or_load_or_region.region], buf.dtype
    if isinstance(buffer_or_load_or_region, BufferLikeTypeTuple):
        buf = buffer_or_load_or_region.buffer
        return buf, list(buf.shape), buf.dtype
    raise TypeError(f"Expected BufferLikeType, got {type(buffer_or_load_or_region)}")


def make_mp31_sqmma_shared_ab(
    buffer: BufferLikeType,
    k_major: bool = True,
) -> Layout:
    """Create the MP31 SQMMA shared-memory operand layout."""

    buf, _, _ = _get_buffer_info(buffer)
    return _ffi_api.make_mp31_sqmma_shared_ab(buf, bool(k_major))


def make_mp31_sqmma_fragment_c(
    buffer: BufferLikeType,
    warp_m: int,
    warp_n: int,
    inst_shape: tuple[int, int, int] | list[int] | None = None,
) -> Fragment:
    """Create the MP31 SQMMA accumulator fragment layout."""

    _, buffer_shape, _ = _get_buffer_info(buffer)
    if not buffer_shape:
        raise ValueError("make_mp31_sqmma_fragment_c expects a non-scalar buffer")
    if inst_shape is None:
        inst_shape = []
    return _ffi_api.make_mp31_sqmma_fragment_c(buffer_shape, int(warp_m), int(warp_n), list(inst_shape))


def make_mp31_wmma_fragment_a(
    buffer: BufferLikeType,
    warp_m: int,
    warp_n: int,
    element_size: int,
    transposed: bool,
    inst_shape: tuple[int, int, int] | list[int],
) -> Fragment:
    """Create the MP31 WMMA A fragment layout."""

    _, buffer_shape, _ = _get_buffer_info(buffer)
    return _ffi_api.make_mp31_wmma_fragment_a(buffer_shape, int(warp_m), int(warp_n), int(element_size), bool(transposed), list(inst_shape))


def make_mp31_wmma_fragment_b(
    buffer: BufferLikeType,
    warp_m: int,
    warp_n: int,
    element_size: int,
    transposed: bool,
    inst_shape: tuple[int, int, int] | list[int],
) -> Fragment:
    """Create the MP31 WMMA B fragment layout."""

    _, buffer_shape, _ = _get_buffer_info(buffer)
    return _ffi_api.make_mp31_wmma_fragment_b(buffer_shape, int(warp_m), int(warp_n), int(element_size), bool(transposed), list(inst_shape))


def make_mp31_wmma_fragment_c(
    buffer: BufferLikeType,
    warp_m: int,
    warp_n: int,
    inst_shape: tuple[int, int, int] | list[int],
) -> Fragment:
    """Create the MP31 WMMA accumulator fragment layout."""

    _, buffer_shape, _ = _get_buffer_info(buffer)
    return _ffi_api.make_mp31_wmma_fragment_c(buffer_shape, int(warp_m), int(warp_n), list(inst_shape))


class _LegacySQMMALayout(Layout):
    """Mark the legacy operand factory for MUSA annotation compatibility."""


def make_sqmma_swizzled_layout(buffer: BufferLikeType, continuity: int = None, k_major: bool = True, swizzle_granularity: int = 0):
    """Build the legacy SQMMA operand layout, including continuity panels.

    This preserves the mapping used by MATE at develop 7a73a4cf. Unlike
    make_mp31_sqmma_shared_ab, continuity can request sub-row panels.
    """
    if isinstance(buffer, tirx.BufferRegion):
        shape = [int(r.extent) for r in buffer.region]
        if any(dim != 1 for dim in shape[:-2]):
            raise ValueError("SQMMA regions require leading singleton dimensions")
        backing = buffer.buffer
        target_shape = list(backing.shape)
    else:
        backing, shape, _ = _get_buffer_info(buffer)
        shape = list(map(int, shape))
        target_shape = shape
    if len(shape) < 2:
        raise ValueError("SQMMA layout requires at least two dimensions")
    rows, cols = shape[-2:]
    bits = int(tvm.DataType(backing.dtype).bits)
    if bits not in (4, 8, 16, 32):
        raise ValueError(f"Unsupported SQMMA element size: {bits}")
    granule = 16 if k_major else max(16, bits * 2)
    if swizzle_granularity:
        if not k_major and bits == 16:
            granule = swizzle_granularity
        if swizzle_granularity != granule or granule not in (16, 32, 64, 128):
            raise ValueError("Unsupported SQMMA swizzle granularity")
    continuity = cols if continuity is None else int(continuity)
    if not 0 < continuity <= cols:
        raise ValueError("SQMMA continuity must be positive and no greater than the row")
    if len(target_shape) == 2 and shape == list(map(int, target_shape)) and continuity == cols and not swizzle_granularity and bits >= 8:
        # Reuse the canonical MP31 expression for the equivalent full view so
        # descriptor validation recognizes the layout without algebraic guessing.
        layout = make_mp31_sqmma_shared_ab(backing, k_major=k_major)
        return _LegacySQMMALayout(target_shape, lambda *indices: layout.map_forward_index(indices))
    panel_cols = continuity if continuity < cols else min(cols, 2048 // bits)
    if panel_cols > 2048 // bits or cols % panel_cols:
        raise ValueError("SQMMA row must be divisible by its panel width (at most 256 bytes)")
    panel_bytes = rows * panel_cols * bits // 8
    cycle_bytes = 256 * (256 // granule)
    if panel_bytes <= 0 or (panel_bytes < cycle_bytes and cycle_bytes % panel_bytes):
        raise ValueError("SQMMA panel byte size must divide the swizzle cycle")

    # Use the equivalent element-unit expression when the view covers the
    # backing matrix and every leading plane has the same hardware XOR phase.
    # Byte multiply/divide expressions obscure consecutive vector lanes after
    # ordered reannotation, preventing explicit async-copy lowering.
    plane_bytes = rows * cols * bits // 8
    panel_phase_matches = panel_bytes < cycle_bytes or panel_bytes % cycle_bytes == 0
    if (
        bits >= 8
        and shape[-2:] == list(map(int, target_shape[-2:]))
        and panel_phase_matches
        and (len(target_shape) == 2 or plane_bytes % cycle_bytes == 0)
    ):
        layout = _ffi_api.make_musa_swizzled_panel_layout(backing, panel_cols, granule)
        return _LegacySQMMALayout(target_shape, lambda *indices: layout.map_forward_index(indices))

    def forward(*indices):
        row, col = indices[-2:]
        panel, inner_col = col // panel_cols, col % panel_cols
        address_bits = (row * panel_cols + inner_col) * bits
        address = address_bits // 8
        # Panels shorter than a cycle start partway through the hardware XOR
        # cycle. Larger panels are cycle-aligned.
        base_line = (panel % (cycle_bytes // panel_bytes)) * panel_bytes // 256 if panel_bytes < cycle_bytes else 0
        line = address // 256
        offset = address % 256
        swizzled = line * 256 + ((offset // granule) ^ ((line + base_line) % (256 // granule))) * granule + offset % granule
        element = (swizzled * 8 + address_bits % 8) // bits
        linear = panel * rows * panel_cols + element
        return [*indices[:-2], linear // cols, linear % cols]

    return _LegacySQMMALayout(target_shape, forward)
