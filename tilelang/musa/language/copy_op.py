"""MUSA dialect of the copy operators: common ops plus MUSA copy hints."""

from __future__ import annotations

from typing import Any

from tvm import tirx

from tilelang._typing import BufferLikeType
from tilelang.language.copy_op import async_copy as _common_async_copy, copy as _common_copy
from tilelang.language.frame import has_let_value, get_let_value

__all__ = ["copy", "async_copy"]


def _annotate_robust_source(
    src: BufferLikeType,
    dst: BufferLikeType,
    ann: dict,
    src_robust_desc: tirx.PrimExpr | None,
) -> None:
    desc = ann.get("src_robust_desc", src_robust_desc)
    if isinstance(desc, tirx.Var) and has_let_value(desc):
        desc = get_let_value(desc)
    if desc is not None:
        if not (isinstance(desc, tirx.Call) and desc.op.same_as(tirx.op.Op.get("tl.musa.make_robust_desc")) and len(desc.args) == 2):
            raise ValueError("src_robust_desc must be created by T.make_robust_desc(base, size_bytes)")
        ann["src_robust_desc"] = desc
        if isinstance(src, tirx.BufferLoad) and isinstance(dst, tirx.BufferLoad):
            # Adding bounds must not turn a per-thread scalar assignment into
            # a cooperative tile copy executed by only the first thread.
            ann["musa.scalar_robust_copy"] = True


def copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    disable_tma: bool = False,
    prefer_instruction: str | None = None,
    src_robust_desc: tirx.PrimExpr | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> tirx.PrimExpr | tirx.Stmt:
    """Copy data with optional MUSA instruction-selection hints.

    This has the same semantics as :func:`tilelang.language.copy_op.copy`;
    ``disable_tma`` prevents automatic TME selection, while
    ``prefer_instruction`` selects a MUSA copy instruction category when the
    requested copy is eligible.

    ``src_robust_desc``, created with ``T.make_robust_desc(base, size_bytes)``,
    restricts global source reads to a byte range and zero-fills out-of-range
    reads. It supports synchronous and cp_async copies, not TME copies.
    """

    ann: dict = dict(annotations) if annotations is not None else {}
    if "disable_tma" not in ann and disable_tma:
        ann["disable_tma"] = disable_tma
    if "prefer_instruction" not in ann and prefer_instruction is not None:
        ann["prefer_instruction"] = tirx.StringImm(prefer_instruction)
    _annotate_robust_source(src, dst, ann, src_robust_desc)

    return _common_copy(
        src,
        dst,
        coalesced_width=coalesced_width,
        annotations=ann or None,
        loop_layout=loop_layout,
    )


def async_copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    src_robust_desc: tirx.PrimExpr | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> tirx.PrimExpr | tirx.Stmt:
    """Issue a MUSA global-to-shared async copy with optional robust bounds.

    This has the same explicit synchronization semantics as the common
    :func:`tilelang.language.copy_op.async_copy`: it commits the copy group
    but does not wait. The caller must arrange a wait before consuming shared
    data, plus thread-block synchronization when other threads consume it.

    ``src_robust_desc``, created with ``T.make_robust_desc(base, size_bytes)``,
    restricts global source reads to a byte range and zero-fills out-of-range
    reads. It may also be supplied in ``annotations``; annotation values take
    precedence over the corresponding keyword argument.
    """
    ann: dict = dict(annotations) if annotations is not None else {}
    _annotate_robust_source(src, dst, ann, src_robust_desc)
    return _common_async_copy(
        src,
        dst,
        coalesced_width=coalesced_width,
        annotations=ann or None,
        loop_layout=loop_layout,
    )
