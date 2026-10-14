"""MUSA dialect of the copy operators: common ops plus MUSA copy hints."""

from __future__ import annotations

from typing import Any, Literal

from tvm import tirx

from tilelang._typing import BufferLikeType
from tilelang.language.copy_op import async_copy as _common_async_copy, copy as _common_copy, tma_copy as _common_tma_copy
from tilelang.language.frame import has_let_value, get_let_value

__all__ = ["copy", "async_copy", "tma_copy"]

CachePolicy = Literal["cache_none", "cache_once", "cache_normal", "cache_persist"]
_CACHE_POLICY_IDS = {"cache_none": 0, "cache_once": 1, "cache_normal": 2, "cache_persist": 3}


def _normalize_policy(value, name: str, choices: dict[str, int]) -> int:
    if isinstance(value, tirx.StringImm):
        value = value.value
    if isinstance(value, str) and value in choices:
        return choices[value]
    if isinstance(value, tirx.IntImm):
        value = int(value.value)
    if isinstance(value, int) and not isinstance(value, bool) and value in choices.values():
        return value
    raise ValueError(f"{name} must be one of {tuple(choices)} or its integer encoding, got {value!r}")


def _annotate_tme_cache(ann: dict, inner_cache_policy, outer_cache_policy) -> None:
    for name, value, choices in (
        ("inner_cache_policy", inner_cache_policy, _CACHE_POLICY_IDS),
        ("outer_cache_policy", outer_cache_policy, _CACHE_POLICY_IDS),
    ):
        if name not in ann and value is not None:
            ann[name] = value
        if name in ann:
            ann[name] = _normalize_policy(ann[name], name, choices)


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
    inner_cache_policy: CachePolicy | int | None = None,
    outer_cache_policy: CachePolicy | int | None = None,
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

    ``inner_cache_policy`` and ``outer_cache_policy`` select MP31 TME cache
    hints and require a TME copy. Omitted policies use ``cache_normal``.
    Annotation values take precedence over the corresponding keywords.
    """

    ann: dict = dict(annotations) if annotations is not None else {}
    if "disable_tma" not in ann and disable_tma:
        ann["disable_tma"] = disable_tma
    if "prefer_instruction" not in ann and prefer_instruction is not None:
        ann["prefer_instruction"] = tirx.StringImm(prefer_instruction)
    _annotate_robust_source(src, dst, ann, src_robust_desc)
    _annotate_tme_cache(ann, inner_cache_policy, outer_cache_policy)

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


def tma_copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    barrier=None,
    cluster_mask: int | None = None,
    leader_scope_threads: int | None = None,
    inner_cache_policy: CachePolicy | int | None = None,
    outer_cache_policy: CachePolicy | int | None = None,
    annotations: dict | None = None,
) -> tirx.PrimExpr | tirx.Stmt:
    """Issue an MP31 TME copy with user-managed synchronization.

    Loads require ``barrier`` and issue expect_tx plus the load; the caller
    must arrange barrier arrival and wait. Stores issue the store and commit;
    the caller must wait before consuming global data or reusing shared data.

    Cache policies accept ``cache_none``, ``cache_once``, ``cache_normal`` and
    ``cache_persist`` (or encodings 0--3); omitted policies use cache_normal.
    Values in ``annotations`` take precedence over the corresponding keywords.

    Views whose addresses are defined in device code (e.g. pointer-table
    entries) use block TME without a tensor descriptor. Their copy regions must be
    in-bounds, contiguous on both sides, and use a linear shared layout. Global
    base pointers, region offsets and byte counts must be 16-byte aligned;
    the byte count must fit uint32. The view itself may be multidimensional.
    Parameter-backed views retain the existing tensor descriptor path.

    Parameters shared with the common operation retain their existing lowering
    behavior; the MUSA wrapper adds inner/outer cache-policy annotations.
    """
    ann: dict = dict(annotations) if annotations is not None else {}
    _annotate_tme_cache(ann, inner_cache_policy, outer_cache_policy)
    return _common_tma_copy(
        src,
        dst,
        barrier=barrier,
        cluster_mask=cluster_mask,
        leader_scope_threads=leader_scope_threads,
        annotations=ann or None,
    )
