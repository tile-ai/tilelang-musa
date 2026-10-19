"""MUSA loop constructs with compiler unroll-factor hints."""

from __future__ import annotations

from typing import Any

from tvm import tirx
from tvm.tirx.script.builder import frame

from tilelang.language.loop import unroll as _common_unroll

__all__ = ["unroll", "Unroll"]


def unroll(
    start: tirx.PrimExpr,
    stop: tirx.PrimExpr | None = None,
    step: tirx.PrimExpr | None = None,
    *,
    explicit: bool = False,
    unroll_factor: int | None = None,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """Construct an unrolled loop, optionally emitting MUSA ``#pragma unroll N``.

    Reuse the common loop/range semantics. ``unroll_factor`` must be a
    positive integer constant; 1 requests no compiler unrolling.
    It is mutually exclusive with explicit IR expansion (``explicit=True``).
    Values in ``annotations`` take precedence; the caller's dict is not changed.
    This is a compiler hint, not a guarantee about the final instruction count.
    """
    ann = dict(annotations) if annotations is not None else {}
    if unroll_factor is not None:
        ann.setdefault("pragma_unroll_factor", unroll_factor)
    factor = ann.get("pragma_unroll_factor")
    if factor is not None:
        if (
            isinstance(factor, bool)
            or not isinstance(factor, (int, tirx.IntImm))
            or (isinstance(factor, tirx.IntImm) and str(factor.dtype) == "bool")
        ):
            raise TypeError("MUSA unroll_factor must be a positive integer constant")
        if int(factor) <= 0:
            raise ValueError("MUSA unroll_factor must be positive")
        ann["pragma_unroll_factor"] = int(factor)
    return _common_unroll(start, stop, step, explicit=explicit, annotations=ann or None)


def Unroll(
    start: tirx.PrimExpr,
    stop: tirx.PrimExpr | None = None,
    step: tirx.PrimExpr | None = None,
    *,
    explicit: bool = False,
    unroll_factor: int | None = None,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """Alias of the MUSA dialect's :func:`unroll`."""
    return unroll(start, stop, step, explicit=explicit, unroll_factor=unroll_factor, annotations=annotations)
