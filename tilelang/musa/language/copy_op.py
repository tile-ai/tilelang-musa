"""MUSA dialect of the copy operators: common ops plus MUSA copy hints."""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any, Literal

from tvm import arith, tirx
from tvm.script.ir_builder import IRBuilder
from tvm.tirx.script import builder as tir_builder

from tilelang._typing import BufferLikeType
from tilelang.language.copy_op import async_copy as _common_async_copy
from tilelang.language.copy_op import copy as _common_copy
from tilelang.language.copy_op import tma_copy as _common_tma_copy
from tilelang.language.frame import get_let_value, has_let_value
from tilelang.language.utils import get_extent
from tilelang.utils.language import legalize_pairwise_extents

from .builtin import _LSU_CHRNT, _LSU_INNER_PERSISTENCE, _LSU_L2_POLICY, _LSU_OUTER_PERSISTENCE, _normalize_lsu_hint

__all__ = ["copy", "async_copy", "tma_copy"]

CachePolicy = Literal["cache_none", "cache_once", "cache_normal", "cache_persist"]
LsuInnerCachePolicy = Literal["cache_none", "cache_once", "cache_normal", "cache_persist", "no_override", "last_use"]
_CACHE_POLICY_IDS = {"cache_none": 0, "cache_once": 1, "cache_normal": 2, "cache_persist": 3}
_EVICTION_POLICY_IDS = {"evict_normal": 0, "evict_first": 1, "evict_last": 2}


def _check_copy_tile_extents(src: BufferLikeType, dst: BufferLikeType) -> None:
    src_extent, dst_extent = get_extent(src), get_extent(dst)
    if src_extent is None and dst_extent is None:
        return
    src_extent = list(src_extent) if src_extent is not None else [1] * len(dst_extent)
    dst_extent = list(dst_extent) if dst_extent is not None else [1] * len(src_extent)
    extents = legalize_pairwise_extents(src_extent, dst_extent)
    analyzer = arith.Analyzer()
    for data, extent, role in zip((src, dst), extents, ("source", "destination")):
        if not isinstance(data, (tirx.Buffer, tirx.BufferLoad, tirx.BufferRegion)):
            continue
        buffer = data if isinstance(data, tirx.Buffer) else data.buffer
        extent = [tirx.IntImm("int32", 1)] * max(0, len(buffer.shape) - len(extent)) + list(extent)
        if len(extent) != len(buffer.shape):
            continue
        for dim, (size, bound) in enumerate(zip(extent, buffer.shape)):
            if analyzer.can_prove(size > bound):
                raise ValueError(
                    f"T.copy tile extent is larger than the whole {role} buffer on dim {dim}: "
                    f"buffer `{buffer.name}` has shape {list(buffer.shape)}, but copy tile extents are {extent}."
                )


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


def _annotate_lsu_cache(ann: dict, inner, outer, chrnt, l2, is_volatile) -> bool:
    inner = ann.get("inner_cache_policy", inner)
    outer = ann.get("outer_cache_policy", outer)
    chrnt = ann.get("lsu_chrnt", ann.get("chrnt", chrnt))
    l2 = ann.get("lsu_l2", ann.get("l2", l2))
    is_volatile = ann.get("lsu_volatile", ann.get("is_volatile", is_volatile))
    flag = ann.get("lsu_cache_hint", False)
    if isinstance(flag, tirx.IntImm):
        flag = int(flag)
    if not isinstance(flag, (int, bool)) or flag not in (0, 1):
        raise ValueError("lsu_cache_hint must be a boolean immediate")
    if isinstance(inner, tirx.StringImm):
        inner = inner.value
    if isinstance(inner, tirx.IntImm):
        inner = int(inner)
    lsu_only_inner = isinstance(inner, (str, int)) and inner in ("no_override", "last_use", 4, 5)
    lsu_mode = bool(flag) or chrnt is not None or l2 is not None or is_volatile is not None or lsu_only_inner
    if not lsu_mode:
        return False
    if isinstance(is_volatile, tirx.IntImm) and int(is_volatile) in (0, 1):
        is_volatile = bool(int(is_volatile))
    if is_volatile is not None and not isinstance(is_volatile, bool):
        raise TypeError("is_volatile must be bool")
    ann["lsu_cache_hint"] = True
    ann["inner_cache_policy"] = _normalize_lsu_hint(4 if inner is None else inner, "inner_cache_policy", _LSU_INNER_PERSISTENCE, 5)
    ann["outer_cache_policy"] = _normalize_lsu_hint(2 if outer is None else outer, "outer_cache_policy", _LSU_OUTER_PERSISTENCE, 3)
    ann["lsu_chrnt"] = _normalize_lsu_hint(0 if chrnt is None else chrnt, "chrnt", _LSU_CHRNT, 1)
    ann["lsu_l2"] = _normalize_lsu_hint(0 if l2 is None else l2, "l2", _LSU_L2_POLICY, 1)
    ann["lsu_volatile"] = bool(is_volatile)
    return True


def copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    disable_tma: bool = False,
    force_async_copy: bool = False,
    prefer_instruction: str | None = None,
    src_robust_desc: tirx.PrimExpr | None = None,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | int | None = None,
    inner_cache_policy: LsuInnerCachePolicy | int | None = None,
    outer_cache_policy: CachePolicy | int | None = None,
    chrnt: str | int | None = None,
    l2: str | int | None = None,
    is_volatile: bool | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> tirx.PrimExpr | tirx.Stmt:
    """Copy data with optional MUSA instruction-selection hints.

    This has the same semantics as :func:`tilelang.language.copy_op.copy`;
    ``disable_tma`` prevents automatic TME selection, while
    ``prefer_instruction`` selects a MUSA copy instruction category when the
    requested copy is eligible.

    ``force_async_copy`` preserves the legacy instruction-selection hint.
    With ``tl.disable_thread_storage_sync=True``, it leaves commit and wait
    ownership to the caller. Otherwise the compiler preserves synchronous
    copy semantics. ``async_copy`` has its own explicit commit contract.

    ``src_robust_desc``, created with ``T.make_robust_desc(base, size_bytes)``,
    restricts global source reads to a byte range and zero-fills out-of-range
    reads. It supports synchronous and cp_async copies, not TME copies.

    ``inner_cache_policy`` and ``outer_cache_policy`` select MP31 TME cache
    hints and require a TME copy. Omitted policies use ``cache_normal``.
    Annotation values take precedence over the corresponding keywords.

    ``eviction_policy`` accepts the legacy TME cache hint. It is applied only
    when a copy selects TME, and does not force TME selection. It cannot be
    combined with explicit inner/outer policies or LSU hints.

    Supplying ``chrnt``, ``l2`` or ``is_volatile`` (even False), selecting
    inner ``no_override``/``last_use``, or setting annotation
    ``lsu_cache_hint=True`` selects synchronous MP31 LSU loads instead.
    LSU defaults are inner=no_override, outer=cache_normal, chrnt=mcu,
    l2=new_alloc. Only global source reads are hinted; stores are unchanged.
    LSU hints cannot be combined with TME, cp_async or robust descriptors.
    """

    annotations = dict(annotations) if annotations is not None else {}
    if "eviction_policy" not in annotations and eviction_policy is not None:
        annotations["eviction_policy"] = eviction_policy
    if "eviction_policy" in annotations:
        annotations["eviction_policy"] = _normalize_policy(annotations["eviction_policy"], "eviction_policy", _EVICTION_POLICY_IDS)
        if any(hint is not None for hint in (inner_cache_policy, outer_cache_policy, chrnt, l2, is_volatile)) or any(
            key in annotations
            for key in ("inner_cache_policy", "outer_cache_policy", "lsu_cache_hint", "lsu_chrnt", "lsu_l2", "lsu_volatile")
        ):
            raise ValueError("eviction_policy cannot be combined with inner/outer cache policies or LSU hints")
    if force_async_copy:
        if prefer_instruction not in (None, "cp_async") or any(
            hint is not None for hint in (inner_cache_policy, outer_cache_policy, chrnt, l2, is_volatile)
        ):
            raise ValueError("force_async_copy cannot be combined with synchronous or TME hints")
        if isinstance(src, tirx.BufferLoad) and isinstance(dst, tirx.BufferLoad) and get_extent(src) is None and get_extent(dst) is None:
            if src.buffer.scope() != "global" or dst.buffer.scope() not in ("shared", "shared.dyn") or src.dtype != dst.dtype:
                raise ValueError("force_async_copy requires matching global-to-shared element types")
            ann = dict(annotations) if annotations is not None else {}
            _annotate_robust_source(src, dst, ann, src_robust_desc)
            body = tirx.BufferStore(dst.buffer, src, dst.indices)
            if "src_robust_desc" in ann:
                body = tirx.AttrStmt(src.buffer.data, "tl.musa.source_robust_desc", ann["src_robust_desc"], body)
            # Preserve per-thread stores through layout inference, then lower
            # after vectorization without moving caller-owned commit/wait.
            stmt = tirx.AttrStmt(dst.buffer.data, "tl.musa.force_async_copy", 1, body)
            if IRBuilder.is_in_scope():
                # Both language parsers accept returned BufferStore nodes,
                # but do not insert returned AttrStmt nodes. Emit the scoped
                # store explicitly so its instruction marker reaches lowering.
                with ExitStack() as scopes:
                    while isinstance(stmt, tirx.AttrStmt):
                        scopes.enter_context(tir_builder.attr(stmt.node, stmt.attr_key, stmt.value))
                        stmt = stmt.body
                    tir_builder.buffer_store(stmt.buffer, stmt.value, stmt.indices, stmt.predicate)
                return None
            return stmt
        ann = dict(annotations) if annotations is not None else {}
        _annotate_robust_source(src, dst, ann, src_robust_desc)
        ann["force_async_copy"] = True
        ann["disable_tma"] = True
        return _common_copy(
            src,
            dst,
            coalesced_width=coalesced_width,
            annotations=ann,
            loop_layout=loop_layout,
        )
    _check_copy_tile_extents(src, dst)
    ann: dict = dict(annotations) if annotations is not None else {}
    if "disable_tma" not in ann and disable_tma:
        ann["disable_tma"] = disable_tma
    if "prefer_instruction" not in ann and prefer_instruction is not None:
        ann["prefer_instruction"] = tirx.StringImm(prefer_instruction)
    _annotate_robust_source(src, dst, ann, src_robust_desc)
    if _annotate_lsu_cache(ann, inner_cache_policy, outer_cache_policy, chrnt, l2, is_volatile):
        if isinstance(src, tirx.BufferLoad) and isinstance(dst, tirx.BufferLoad):
            ann["musa.scalar_lsu_copy"] = True
    else:
        _annotate_tme_cache(ann, inner_cache_policy, outer_cache_policy)

    if (
        ann.get("musa.scalar_robust_copy")
        and get_extent(src) is None
        and get_extent(dst) is None
        and set(ann) <= {"src_robust_desc", "musa.scalar_robust_copy", "disable_tma"}
        and loop_layout is None
        and coalesced_width is None
    ):
        # Preserve elementwise semantics in Parallel loops while retaining
        # the robust read bounds for the MUSA lowering pass.
        value = src if src.dtype == dst.dtype else tirx.Cast(dst.dtype, src)
        body = tirx.BufferStore(dst.buffer, value, dst.indices)
        stmt = tirx.AttrStmt(src.buffer.data, "tl.musa.source_robust_desc", ann["src_robust_desc"], body)
        if IRBuilder.is_in_scope():
            with tir_builder.attr(stmt.node, stmt.attr_key, stmt.value):
                tir_builder.buffer_store(body.buffer, body.value, body.indices, body.predicate)
            return None
        return stmt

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
    # Keep scalar copies as tile ops: the common no-annotation fast path is
    # a synchronous BufferStore and would lose explicit wait ownership.
    ann["is_async_copy"] = True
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
    Contiguous, in-bounds parameter-backed regions with a linear shared layout
    may also use descriptor-free block TME. Other parameter-backed views retain
    the tensor descriptor path (including descriptor bounds/zero-fill).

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
