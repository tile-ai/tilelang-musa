"""MUSA explicit-coordinate im2col loads for MP31 convolution tiles."""

from __future__ import annotations

from tvm import tirx

from tilelang._typing import BufferLikeType
from tilelang.language.builtin import _mbar_to_buffer_load
from tilelang.language.utils import _normalize_annotations, buffer_region_to_tile_region
from tilelang.utils.language import to_buffer_region

from .copy_op import CachePolicy, _annotate_tme_cache

__all__ = ["c2d_im2col_1d", "c2d_im2col_2d", "c2d_im2col_3d"]


def _explicit_im2col(img, col, spatial_rank, args, barrier, inner_cache_policy, outer_cache_policy, annotations):
    src = to_buffer_region(img)
    dst = to_buffer_region(col)
    if len(src.buffer.shape) != spatial_rank + 2:
        raise ValueError(f"MP31 {spatial_rank}D im2col requires a rank-{spatial_rank + 2} input")
    if src.buffer.dtype != dst.buffer.dtype:
        raise ValueError("MP31 im2col requires matching source and destination dtypes")
    ann = dict(annotations) if annotations is not None else {}
    _annotate_tme_cache(ann, inner_cache_policy, outer_cache_policy)
    if barrier is not None and "barrier" not in ann:
        ann["barrier"] = _mbar_to_buffer_load(barrier)
    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get(f"tl.tileop.musa_im2col_{spatial_rank}d"),
        buffer_region_to_tile_region(src, "r", [r.extent for r in src.region]),
        buffer_region_to_tile_region(dst, "w", [r.extent for r in dst.region]),
        *args,
        annotations=_normalize_annotations(ann),
    )


def c2d_im2col_1d(
    img: BufferLikeType,
    col: BufferLikeType,
    coord_c: tirx.PrimExpr,
    coord_w: tirx.PrimExpr,
    coord_n: tirx.PrimExpr,
    dim_c: tirx.PrimExpr,
    dim_nw: tirx.PrimExpr,
    offset_s: tirx.PrimExpr,
    output_w: tirx.PrimExpr,
    kernel: int,
    stride: int,
    dilation: int,
    pad: int,
    *,
    barrier=None,
    inner_cache_policy: CachePolicy | int | None = None,
    outer_cache_policy: CachePolicy | int | None = None,
    annotations: dict | None = None,
) -> tirx.PrimExpr:
    """Load an explicit NWC im2col tile on MP31.

    Coordinates are C/W/N and offset_s selects the convolution tap.
    A supplied barrier is user-managed, as for the 2D/3D interfaces.
    output_w and convolution parameters must be host-evaluable.
    """
    return _explicit_im2col(
        img, col, 1,
        (coord_c, coord_w, coord_n, dim_c, dim_nw, offset_s, output_w,
         kernel, stride, dilation, pad),
        barrier, inner_cache_policy, outer_cache_policy, annotations,
    )


def c2d_im2col_2d(
    img: BufferLikeType,
    col: BufferLikeType,
    coord_c: tirx.PrimExpr,
    coord_w: tirx.PrimExpr,
    coord_h: tirx.PrimExpr,
    coord_n: tirx.PrimExpr,
    dim_c: tirx.PrimExpr,
    dim_nhw: tirx.PrimExpr,
    offset_h: tirx.PrimExpr,
    offset_w: tirx.PrimExpr,
    output_w: tirx.PrimExpr,
    output_h: tirx.PrimExpr,
    stride_w: tirx.PrimExpr,
    stride_h: tirx.PrimExpr,
    dilation_w: tirx.PrimExpr,
    dilation_h: tirx.PrimExpr,
    pad_w: tirx.PrimExpr,
    pad_h: tirx.PrimExpr,
    *,
    barrier=None,
    inner_cache_policy: CachePolicy | int | None = None,
    outer_cache_policy: CachePolicy | int | None = None,
    annotations: dict | None = None,
) -> tirx.PrimExpr:
    """Load an explicit NHWC im2col tile; a supplied barrier is user-managed.

    Coordinates are C/W/H/N. Kernel offsets are H/W; output extents,
    strides, dilations and paddings use W/H order, as in develop.
    Output extents and convolution parameters must be host-evaluable.
    """
    return _explicit_im2col(
        img,
        col,
        2,
        (
            coord_c,
            coord_w,
            coord_h,
            coord_n,
            dim_c,
            dim_nhw,
            offset_h,
            offset_w,
            output_w,
            output_h,
            stride_w,
            stride_h,
            dilation_w,
            dilation_h,
            pad_w,
            pad_h,
        ),
        barrier,
        inner_cache_policy,
        outer_cache_policy,
        annotations,
    )


def c2d_im2col_3d(
    img: BufferLikeType,
    col: BufferLikeType,
    coord_c: tirx.PrimExpr,
    coord_w: tirx.PrimExpr,
    coord_h: tirx.PrimExpr,
    coord_d: tirx.PrimExpr,
    coord_n: tirx.PrimExpr,
    dim_c: tirx.PrimExpr,
    dim_nhwd: tirx.PrimExpr,
    offset_d: tirx.PrimExpr,
    offset_h: tirx.PrimExpr,
    offset_w: tirx.PrimExpr,
    output_w: tirx.PrimExpr,
    output_h: tirx.PrimExpr,
    output_d: tirx.PrimExpr,
    stride_w: tirx.PrimExpr,
    stride_h: tirx.PrimExpr,
    stride_d: tirx.PrimExpr,
    dilation_w: tirx.PrimExpr,
    dilation_h: tirx.PrimExpr,
    dilation_d: tirx.PrimExpr,
    pad_w: tirx.PrimExpr,
    pad_h: tirx.PrimExpr,
    pad_d: tirx.PrimExpr,
    *,
    barrier=None,
    inner_cache_policy: CachePolicy | int | None = None,
    outer_cache_policy: CachePolicy | int | None = None,
    annotations: dict | None = None,
) -> tirx.PrimExpr:
    """Load an explicit NDHWC im2col tile; a supplied barrier is user-managed.

    Coordinates are C/W/H/D/N. Kernel offsets are D/H/W; output extents,
    strides, dilations and paddings use W/H/D order, as in develop.
    Output extents and convolution parameters must be host-evaluable.
    """
    return _explicit_im2col(
        img,
        col,
        3,
        (
            coord_c,
            coord_w,
            coord_h,
            coord_d,
            coord_n,
            dim_c,
            dim_nhwd,
            offset_d,
            offset_h,
            offset_w,
            output_w,
            output_h,
            output_d,
            stride_w,
            stride_h,
            stride_d,
            dilation_w,
            dilation_h,
            dilation_d,
            pad_w,
            pad_h,
            pad_d,
        ),
        barrier,
        inner_cache_policy,
        outer_cache_policy,
        annotations,
    )
