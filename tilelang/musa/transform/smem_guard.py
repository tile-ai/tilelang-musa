"""Compile-time shared memory budget guard for MUSA MP31 (192 KiB hard ceiling)."""

from __future__ import annotations

import warnings

from tvm import IRModule, tirx

MP31_MAX_SMEM_BYTES = 192 * 1024


def _estimate_shared_bytes(func: tirx.PrimFunc) -> tuple[int, int]:
    """Return `(dyn_alloc_bytes, static_alloc_bytes)` from TIR buffer allocations."""
    dyn_alloc = [0]
    static_alloc = [0]
    alloc_types = tuple(
        c for c in (getattr(tirx, "Allocate", None), getattr(tirx, "AllocBuffer", None)) if c is not None
    )

    def _visit(node):
        if alloc_types and isinstance(node, alloc_types):
            try:
                if hasattr(node, "buffer"):
                    scope = node.buffer.scope()
                    if scope in ("shared", "shared.dyn"):
                        elems = 1
                        for ext in node.buffer.shape:
                            if isinstance(ext, tirx.IntImm):
                                elems *= int(ext.value)
                        nbytes = elems * (tirx.DataType(node.buffer.dtype).bits // 8)
                        if scope == "shared.dyn":
                            dyn_alloc[0] = max(dyn_alloc[0], nbytes)
                        else:
                            static_alloc[0] += nbytes
            except Exception:
                pass

    tirx.stmt_functor.post_order_visit(func.body, _visit)
    return dyn_alloc[0], static_alloc[0]


def CheckMP31SmemBudget(strict: bool = False, limit_bytes: int = MP31_MAX_SMEM_BYTES):
    """Return an IRModule transform auditing post-merge dynamic + static SMEM against MP31 limits."""

    def _transform(mod: IRModule) -> IRModule:
        for gvar, fn in mod.functions.items():
            if not isinstance(fn, tirx.PrimFunc) or not fn.attrs:
                continue
            is_device_or_entry = bool(
                fn.attrs.get("tirx.is_global_func", False)
                or fn.attrs.get("tirx.is_entry_func", False)
                or ("dyn_shared_memory_buf" in fn.attrs)
                or ("thread_extent" in fn.attrs)
            )
            if not is_device_or_entry:
                continue
            dyn_raw = fn.attrs.get("dyn_shared_memory_buf", 0)
            dyn_attr_bytes = int(dyn_raw.value) if hasattr(dyn_raw, "value") else int(dyn_raw or 0)
            dyn_alloc_bytes, static_bytes = _estimate_shared_bytes(fn)
            dyn_bytes = max(dyn_attr_bytes, dyn_alloc_bytes)
            total_bytes = dyn_bytes + static_bytes
            if total_bytes > limit_bytes:
                excess = total_bytes - limit_bytes
                msg = (
                    f"[TileLang MUSA MP31 SMEM Guard] Kernel `{gvar.name_hint}` requires "
                    f"{total_bytes} B shared memory (dyn={dyn_bytes} B, static={static_bytes} B), "
                    f"exceeding MP31 limit {limit_bytes} B (192 KiB) by +{excess} B. "
                    f"Reduce num_stages or tile dimensions before launch."
                )
                if strict:
                    raise ValueError(msg)
                warnings.warn(msg, ResourceWarning, stacklevel=2)
        return mod

    return _transform
