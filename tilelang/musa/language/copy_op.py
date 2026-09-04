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
    prefer_instruction: str | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> tirx.PrimExpr | tirx.Stmt:
    """Copy data with an optional MUSA instruction-selection hint.

    This has the same semantics as :func:`tilelang.language.copy_op.copy`;
    ``prefer_instruction`` selects a MUSA copy instruction category when the
    requested copy is eligible.
    """

    ann: dict = dict(annotations) if annotations is not None else {}
    if "prefer_instruction" not in ann and prefer_instruction is not None:
        ann["prefer_instruction"] = tirx.StringImm(prefer_instruction)

    return _common_copy(
        src,
        dst,
        coalesced_width=coalesced_width,
        annotations=ann or None,
        loop_layout=loop_layout,
    )
