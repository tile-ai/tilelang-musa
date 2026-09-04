"""MUSA dialect of the copy operator: the common op plus MUSA copy hints."""

from __future__ import annotations

from typing import Any

from tvm import tirx

from tilelang._typing import BufferLikeType
from tilelang.language.copy_op import copy as _common_copy

__all__ = ["copy"]


def copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    disable_tma: bool = False,
    prefer_instruction: str | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> tirx.PrimExpr | tirx.Stmt:
    """Copy data with optional MUSA instruction-selection hints.

    This has the same semantics as :func:`tilelang.language.copy_op.copy`;
    ``disable_tma`` prevents automatic TME selection, while
    ``prefer_instruction`` selects a MUSA copy instruction category when the
    requested copy is eligible.
    """

    ann: dict = dict(annotations) if annotations is not None else {}
    if "disable_tma" not in ann and disable_tma:
        ann["disable_tma"] = disable_tma
    if "prefer_instruction" not in ann and prefer_instruction is not None:
        ann["prefer_instruction"] = tirx.StringImm(prefer_instruction)

    return _common_copy(
        src,
        dst,
        coalesced_width=coalesced_width,
        annotations=ann or None,
        loop_layout=loop_layout,
    )
