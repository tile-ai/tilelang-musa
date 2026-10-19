"""MUSA reductions with explicit FP16/BF16 NaN propagation."""

from __future__ import annotations

from tvm import tirx

from tilelang.language.reduce_op import (
    reduce_absmax as _common_reduce_absmax,
    reduce_max as _common_reduce_max,
    reduce_min as _common_reduce_min,
)

__all__ = ["reduce_absmax", "reduce_max", "reduce_min"]


def _with_nan_propagate(annotations: dict | None, nan_propagate: bool) -> dict | None:
    if not isinstance(nan_propagate, bool):
        raise TypeError("MUSA nan_propagate must be bool")
    if not nan_propagate:
        return annotations
    ann = dict(annotations) if annotations is not None else {}
    ann.setdefault("nan_propagate", True)
    return ann


def reduce_max(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    nan_propagate: bool = False,
    annotations: dict | None = None,
) -> None:
    """Reduce max, optionally propagating NaNs with MUSA C ``__hmax_nan``.

    NaN propagation requires float16/bfloat16 output. The default reduction,
    range, clear and batch semantics are unchanged. Annotation values take
    precedence, and the caller's annotations dict is not modified.
    """
    _common_reduce_max(buffer, out, dim, clear, batch=batch, annotations=_with_nan_propagate(annotations, nan_propagate))


def reduce_min(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    nan_propagate: bool = False,
    annotations: dict | None = None,
) -> None:
    """Reduce min; see :func:`reduce_max` for the NaN-propagation contract."""
    _common_reduce_min(buffer, out, dim, clear, batch=batch, annotations=_with_nan_propagate(annotations, nan_propagate))


def reduce_absmax(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    nan_propagate: bool = False,
    annotations: dict | None = None,
) -> None:
    """Reduce absolute max with optional FP16/BF16 NaN propagation."""
    _common_reduce_absmax(buffer, out, dim, clear, batch=batch, annotations=_with_nan_propagate(annotations, nan_propagate))
