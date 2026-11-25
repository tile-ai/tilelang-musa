"""Compatibility annotations for the MUSA language dialect."""

from tvm import tirx
from tvm.tirx.script.builder.ir import sblock_attr

from tilelang.language.annotations import _layout_steps
from tilelang.language.annotations import annotate_layout as _annotate_layout
from tilelang.musa.layout import _LegacySQMMALayout


def annotate_layout(layout_map: dict, allow_reannotation: bool = False, allow_buffer_region: bool = False):
    """Annotate layouts, retaining the legacy SQMMA initial storage layout.

    For the legacy SQMMA factory, the first ordered declaration also supplies
    the initial shared layout when no block-wide declaration exists. Later
    declarations still reinterpret storage in statement order. Other layout
    factories retain the common annotation semantics.
    """
    result = _annotate_layout(layout_map, allow_reannotation, allow_buffer_region)
    if allow_reannotation:
        legacy = {}
        for buffer, layout in layout_map.items():
            if isinstance(layout, _LegacySQMMALayout):
                if isinstance(buffer, tirx.BufferRegion):
                    buffer = buffer.buffer
                legacy[buffer.data] = layout
        if legacy:
            sblock_attr({"musa.legacy_sqmma_layouts": {str(_layout_steps.next - 1): legacy}})
    return result
