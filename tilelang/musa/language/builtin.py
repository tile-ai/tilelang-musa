"""Thin bindings to MUSA C functions and function templates."""

from tvm import tirx

from tilelang.language.builtin import (
    _DEFAULT_SHFL_WIDTH,
    _FULL_WARP_MASK,
)
from tilelang.language.builtin import (
    shfl_sync as _common_shfl_sync,
)

_LSU_INNER_PERSISTENCE = {
    "cache_none": 0,
    "cache_once": 1,
    "cache_normal": 2,
    "cache_persist": 3,
    "no_override": 4,
    "last_use": 5,
}
_LSU_OUTER_PERSISTENCE = {name: value for name, value in _LSU_INNER_PERSISTENCE.items() if value <= 3}
_LSU_CHRNT = {"mcu": 0, "slc": 1, "l1": 0, "l2_l3": 1}
_LSU_L2_POLICY = {"new_alloc": 0, "new": 0, "bypass": 1}
_LSU_SCALAR_DTYPES = {
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
}


def shfl_sync(
    value: int | tirx.PrimExpr,
    srcLane: int | tirx.PrimExpr,
    width: int | tirx.PrimExpr = _DEFAULT_SHFL_WIDTH,
    mask: int | tirx.PrimExpr = _FULL_WARP_MASK,
):
    """Support MUSA's legacy mask-first form alongside the common signature.

    Only buffer values and floating expressions disambiguate the legacy form;
    an integer expression in the lane slot keeps the common interpretation.
    """
    legacy_value = isinstance(srcLane, tirx.BufferLoad) or (
        isinstance(srcLane, tirx.PrimExpr) and str(srcLane.dtype).startswith(("float", "bfloat"))
    )
    if isinstance(value, int) and value == 0xFFFFFFFF and legacy_value:
        old_mask = value
        value, srcLane = srcLane, width
        width = mask if mask is not _FULL_WARP_MASK else _DEFAULT_SHFL_WIDTH
        mask = old_mask
    return _common_shfl_sync(tirx.convert(value), srcLane, width, mask)


def _normalize_lsu_hint(value: str | int | tirx.IntImm, name: str, mapping: dict[str, int], maximum: int) -> int:
    if isinstance(value, tirx.IntImm):
        value = int(value.value)
    elif isinstance(value, int) and not isinstance(value, bool):
        value = int(value)
    elif isinstance(value, str):
        if value not in mapping:
            raise ValueError(f"Unsupported {name} {value!r}; expected one of: {', '.join(sorted(mapping))}")
        value = mapping[value]
    else:
        raise TypeError(f"{name} must be an integer immediate or policy string, got {type(value)}")
    if not 0 <= value <= maximum:
        raise ValueError(f"{name} must be in [0, {maximum}], got {value}")
    return value


def builtin_assume(condition: tirx.PrimExpr) -> tirx.PrimExpr:
    """Emit MTCC ``__builtin_assume(condition)`` inside a device kernel.

    Unlike ``T.assume``, this does not add TileLang analysis constraints.
    The caller must provide a true, side-effect-free scalar boolean condition.
    This is an optimization hint, not a runtime check. To feed both compilers,
    call this before ``T.assume`` with the same condition.
    """
    condition = tirx.convert(condition)
    if str(condition.dtype) != "bool":
        raise ValueError("builtin_assume expects a scalar boolean condition")
    return tirx.call_extern("void", "__builtin_assume", condition)


def _musa_call(dtype, name, *args):
    return tirx.call_intrin(dtype, tirx.op.Op.get("tl.musa." + name), *args)


def mulhi(a: tirx.PrimExpr, b: tirx.PrimExpr) -> tirx.PrimExpr:
    """Return bits [63:32] of the unsigned uint32 x uint32 product."""
    a, b = tirx.convert(a), tirx.convert(b)
    if str(a.dtype) != "uint32" or str(b.dtype) != "uint32":
        raise ValueError("mulhi requires two uint32 scalars")
    return _musa_call("uint32", "mulhi", a, b)


def memcpy(dst_ptr: tirx.PrimExpr, src_ptr: tirx.PrimExpr, nbytes: int | tirx.PrimExpr) -> tirx.PrimExpr:
    """Copy nbytes without numerical conversion, using per-thread pointers.

    Pointers should carry read/write extents via T.access_ptr. The caller
    owns allocation bounds, physical contiguity, alignment and thread
    ownership, including fragment layout. Regions must not overlap.
    nbytes is a byte count; access_ptr extents remain element counts.
    """
    dst_ptr, src_ptr = tirx.convert(dst_ptr), tirx.convert(src_ptr)
    if str(dst_ptr.dtype) != "handle" or str(src_ptr.dtype) != "handle":
        raise ValueError("memcpy expects destination and source pointers, such as T.access_ptr(...)")
    nbytes = tirx.convert(nbytes)
    if str(nbytes.dtype) not in ("int32", "uint32", "int64", "uint64"):
        raise ValueError("memcpy nbytes must be an integer scalar")
    if isinstance(nbytes, tirx.IntImm) and nbytes.value < 0:
        raise ValueError("memcpy nbytes must be nonnegative")
    return _musa_call("void", "memcpy", dst_ptr, src_ptr, nbytes)


def load_volatile(src: tirx.BufferLoad) -> tirx.PrimExpr:
    """Load one shared/global scalar with volatile semantics.

    Supported scalar widths are 8/16/32/64 bits. This operation does not
    synchronize producers, issue a fence or wait for asynchronous engines.
    """
    from tvm import DataType
    from tilelang.language.builtin import access_ptr

    if not isinstance(src, tirx.BufferLoad) or src.buffer.scope() not in ("global", "shared", "shared.dyn"):
        raise ValueError("load_volatile expects a shared/global scalar BufferLoad")
    dt = DataType(src.dtype)
    if dt.lanes != 1 or dt.bits not in (8, 16, 32, 64):
        raise ValueError("load_volatile requires an 8/16/32/64-bit scalar")
    return _musa_call(src.dtype, "load_volatile", access_ptr(src, "r", extent=1), int(src.buffer.scope() != "global"))


def thread_async_copy(src: tirx.BufferLoad, dst: tirx.BufferLoad, *, bytes: int, src_robust_desc=None) -> tirx.PrimExpr:
    """Issue one per-thread global-to-shared transfer of 4/8/16 bytes.

    src/dst identify first elements. Byte width is per executing thread;
    callers own disjoint destination addresses, bounds and width alignment.
    No thread partition, leader election, commit or wait is inserted.
    Optional robust bounds describe the source allocation in bytes.
    """
    from tvm import DataType
    from tilelang.language.builtin import access_ptr

    if not isinstance(bytes, int) or isinstance(bytes, bool) or bytes not in (4, 8, 16):
        raise ValueError("thread_async_copy bytes must be a constant 4, 8 or 16")
    if not isinstance(src, tirx.BufferLoad) or src.buffer.scope() != "global":
        raise ValueError("thread_async_copy source must be a global BufferLoad")
    if not isinstance(dst, tirx.BufferLoad) or dst.buffer.scope() not in ("shared", "shared.dyn"):
        raise ValueError("thread_async_copy destination must be a shared BufferLoad")
    for value in (src, dst):
        dt = DataType(value.dtype)
        if dt.lanes != 1 or dt.bits not in (8, 16, 32, 64) or bytes * 8 % dt.bits:
            raise ValueError("thread_async_copy requires byte-addressable scalar elements dividing the transfer width")
        if any(isinstance(index, tirx.Ramp) for index in value.indices):
            raise ValueError("thread_async_copy expects scalar start indices")
    args = [
        access_ptr(dst, "w", extent=bytes * 8 // DataType(dst.dtype).bits),
        access_ptr(src, "r", extent=bytes * 8 // DataType(src.dtype).bits),
        bytes,
    ]
    if src_robust_desc is not None:
        args.append(src_robust_desc)
    return _musa_call("void", "thread_async_copy", *args)


def barrier_arrive_noret(barrier) -> tirx.PrimExpr:
    """Notify a barrier arrival without returning its phase on MP31.

    Wait parity remains caller-owned. Like barrier_arrive, order preceding
    shared-memory accesses before publishing the arrival.
    """
    from tilelang.language.builtin import _mbar_to_buffer_load

    return _musa_call("void", "barrier_arrive_noret", _mbar_to_buffer_load(barrier))


def _buffer_region_to_load(region: tirx.BufferRegion) -> tirx.BufferLoad:
    indices = []
    for range_ in region.region:
        extent = range_.extent
        if isinstance(extent, tirx.IntImm) and extent.value == 1:
            indices.append(range_.min)
        else:
            indices.append(tirx.Ramp(range_.min, 1, extent))
    return tirx.BufferLoad(region.buffer, indices)


def _register_value(value):
    from tvm import DataType

    value = _buffer_region_to_load(value) if isinstance(value, tirx.BufferRegion) else tirx.convert(value)
    dt = DataType(value.dtype)
    if dt.bits != 32 or dt.lanes not in (1, 2, 4) or not str(value.dtype).startswith(("float32", "int32", "uint32")):
        raise ValueError("register operands require float32/int32/uint32 scalars or x2/x4 vectors")
    return value


def depend(value: tirx.PrimExpr, *dependencies: tirx.PrimExpr, distinct: bool = False) -> tirx.PrimExpr:
    """Return value unchanged through an opaque read/write register boundary.

    Up to eight dependency operands are read at the boundary. All operands
    must be float32/int32/uint32 scalars or x2/x4 vectors. distinct=True adds
    early-clobber constraints separating the output from dependency inputs
    at this operation, without constraining their entire lifetimes.
    This is a compiler dependency, not a hardware fence or asynchronous wait.
    """
    if not isinstance(distinct, bool):
        raise ValueError("depend distinct must be bool")
    if len(dependencies) > 8:
        raise ValueError("depend supports up to eight dependencies")
    value = _register_value(value)
    return _musa_call(value.dtype, "depend", int(distinct), value, *[_register_value(v) for v in dependencies])


def _local_operand(buffer, offset, lanes):
    from tvm import DataType
    from tilelang.language.builtin import access_ptr

    if not isinstance(buffer, tirx.Buffer) or buffer.scope() not in ("local", "local.fragment"):
        raise ValueError("local_load/store expects a local or local.fragment buffer")
    dt = DataType(buffer.dtype)
    if dt.lanes != 1 or str(buffer.dtype) not in ("float32", "int32", "uint32"):
        raise ValueError("local_load/store currently supports scalar float32/int32/uint32 storage")
    if not isinstance(lanes, int) or isinstance(lanes, bool) or lanes not in (1, 2, 4):
        raise ValueError("local_load/store lanes must be 1, 2 or 4")
    offset = tirx.convert(offset)
    if offset.dtype not in ("int32", "uint32", "int64", "uint64"):
        raise ValueError("local_load/store offset must be an integer scalar")
    if isinstance(offset, tirx.IntImm) and offset.value < 0:
        raise ValueError("local_load/store offset must be nonnegative")
    # Keep the physical element offset separate from the logical Fragment
    # address. Only the zero base is transformed by layout lowering.
    return offset, access_ptr(buffer, "rw", extent=1)


def local_load(buffer, offset=0, *, lanes=1):
    """Read a scalar/x2/x4 from this thread's physical local-buffer storage.

    offset is a flat scalar-element offset AFTER Fragment layout lowering.
    No thread partition, redistribution, conversion or synchronization occurs.
    The caller owns the Fragment layout, physical bounds, vector alignment,
    active threads and initialization. This does not guarantee register allocation.
    """
    offset, pointer = _local_operand(buffer, offset, lanes)
    dtype = str(buffer.dtype) + ("x" + str(lanes) if lanes != 1 else "")
    return _musa_call(dtype, "local_load", pointer, offset)


def local_store(buffer, offset, value):
    """Write a scalar/x2/x4 into this thread's physical local-buffer storage.

    The same physical-storage contract as local_load applies. Different
    lane-owned partials must be combined before logical Fragment reads that
    assume replicated values agree. No memory allocation is introduced.
    """
    from tvm import DataType

    value = _register_value(value)
    if str(value.dtype).split("x")[0] != str(buffer.dtype):
        raise ValueError("local_store value and buffer element dtypes must match")
    offset, pointer = _local_operand(buffer, offset, DataType(value.dtype).lanes)
    return _musa_call("void", "local_store", pointer, offset, value)


def reduce_registers(src, dst, *, count, batch=1, op="sum", group_size=1, leaf_permutation=None):
    """Reduce contiguous physical register rows, optionally across lane groups.

    Each thread reads batch rows of count FP32 values and writes batch values.
    group_size=1 retains lane-owned partials; larger power-of-two groups use
    XOR shuffles inside each aligned warp subgroup. No layout inference,
    redistribution, allocation or block synchronization is introduced.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 4 or count & (count - 1):
        raise ValueError("reduce_registers count must be a power of two >= 4")
    if not isinstance(batch, int) or batch not in (1, 2, 4) or isinstance(batch, bool):
        raise ValueError("reduce_registers batch must be 1, 2 or 4")
    if (
        not isinstance(group_size, int)
        or isinstance(group_size, bool)
        or group_size < 1
        or group_size > 32
        or group_size & (group_size - 1)
    ):
        raise ValueError("reduce_registers group_size must be a power of two in [1, 32]")
    if op not in ("sum", "max"):
        raise ValueError("reduce_registers op must be 'sum' or 'max'")
    if leaf_permutation is None or leaf_permutation == "identity":
        permutation = (0, 1, 2, 3)
    elif leaf_permutation == "rotate":
        permutation = (1, 2, 3, 0)
    elif isinstance(leaf_permutation, (tuple, list)) and sorted(leaf_permutation) == [0, 1, 2, 3]:
        permutation = tuple(leaf_permutation)
    else:
        raise ValueError("reduce_registers leaf_permutation must permute (0,1,2,3), or be 'identity'/'rotate'")
    _, source = _local_operand(src, 0, 1)
    _, destination = _local_operand(dst, 0, 1)
    if str(src.dtype) != "float32" or str(dst.dtype) != "float32":
        raise ValueError("reduce_registers supports float32 storage")
    return _musa_call("void", "reduce_registers", source, destination, count, batch, group_size, int(op == "max"), *permutation)


def tce_commit_group(group_id: int):
    """Commit a MUSA SQMMA/CONV batch under a logical ID across basic blocks.

    Requires MP31 or later and MTCC tagged TCE support. ``group_id`` is a
    non-negative compile-time int32 value. Pair it with
    ``T.tce_wait_group(group_id)`` before reusing that ID on the same
    path. The ID does not count outstanding batches; TCE and LDLMS IDs are
    independent. All participating lanes must follow a consistent protocol.
    Do not mix this API with legacy TCE commit/wait or SQMMA waits in one kernel.
    For ``T.gemm``, use ``wg_wait=-1`` and wait explicitly with the tagged API.
    """
    group_id = _async_copy_group_id(group_id)
    return tirx.call_intrin("void", tirx.op.Op.get("tl.musa.tce_commit_group"), group_id)


def tce_wait_group(group_id: int):
    """Wait for the tagged MUSA TCE batch with this logical ID across the CFG.

    ``group_id`` follows ``T.tce_commit_group``'s rules. This waits for
    the named batch, not for all but N batches. Place waits at branch joins as
    needed to close groups before reuse in a loop. Each wait must have a
    matching commit on a reachable path; a path without pending work may join
    that wait. No CTA barrier is inserted.
    """
    group_id = _async_copy_group_id(group_id)
    return tirx.call_intrin("void", tirx.op.Op.get("tl.musa.tce_wait_group"), group_id)


def __ffs(value: int | tirx.PrimExpr) -> tirx.PrimExpr:
    """Return the one-based lowest set bit, or zero for an all-zero input.

    Accept scalar int32/uint32/int64/uint64. Maps through ``tl::ffs`` or
    ``tl::ffsll`` to the public MUSA C SDK without a software fallback.
    The IR is MUSA-owned: the existing ``tl.__ffs`` is registered by CUDA,
    not the backend-neutral common dialect. This is not synchronization.
    """
    value = tirx.convert(value)
    if str(value.dtype) not in ("int32", "uint32", "int64", "uint64"):
        raise TypeError(f"MUSA T.__ffs requires a scalar 32-bit or 64-bit integer, got {value.dtype}")
    return tirx.call_intrin("int32", tirx.op.Op.get("tl.musa.ffs"), value)


def mul_half_float_to_bfloat16_x4(x: tirx.PrimExpr | tirx.BufferRegion, y: tirx.PrimExpr | tirx.BufferRegion) -> tirx.PrimExpr:
    """Multiply float16x4 by float32x4 and return bfloat16x4.

    Accept vector expressions or four-element innermost buffer regions. This explicit
    MUSA operation preserves the native mixed-precision builtin's rounding
    and special-value behavior; it does not enable automatic vectorization.
    The current MTCC native path requires MP31 or newer, with no software
    fallback on MP22. Scalar broadcasting and wider vectors are not accepted.
    """

    def operand(value, expected):
        if isinstance(value, tirx.BufferRegion):
            extents = [region.extent for region in value.region]
            if (
                not all(isinstance(extent, tirx.IntImm) and int(extent) in (1, 4) for extent in extents)
                or sum(int(extent) == 4 for extent in extents) != 1
                or int(extents[-1]) != 4
            ):
                raise ValueError("T.mul_half_float_to_bfloat16_x4 requires a four-element vector region along the innermost dimension")
            indices = [region.min if int(region.extent) == 1 else tirx.Ramp(region.min, 1, 4) for region in value.region]
            value = tirx.BufferLoad(value.buffer, indices)
        else:
            value = tirx.convert(value)
        if str(value.dtype) != expected:
            raise ValueError(f"T.mul_half_float_to_bfloat16_x4 expected {expected}, got {value.dtype}")
        return value

    return tirx.call_intrin(
        "bfloat16x4",
        tirx.op.Op.get("tl.musa.mul_half_float_to_bfloat16_x4"),
        operand(x, "float16x4"),
        operand(y, "float32x4"),
    )


def fence_sys() -> tirx.Call:
    """Issue a system-scope memory fence in the calling thread.

    Maps to ``tl::fence_sys()``, a thin wrapper for MUSA C
    ``__threadfence_system()``. This is not a thread barrier or a wait for
    asynchronous copies or SQMMA operations.
    """
    return tirx.call_intrin("handle", tirx.op.Op.get("tl.musa.fence_sys"))


def sched_boundary(*values) -> tirx.Call:
    """Emit a compiler memory scheduling boundary, not a hardware fence.

    Up to eight optional float32/int32/uint32 scalar or x2/x4 register values
    are read at the boundary. With no operands, MTCC 5.3+ receives an empty
    volatile assembly with a memory clobber.
    Older SDKs receive no marker because their fence pass cannot handle it
    safely. This does not wait for copies, synchronize threads, or disable
    TileLang's automatic synchronization passes.
    """
    if len(values) > 8:
        raise ValueError("sched_boundary supports up to eight register operands")
    return _musa_call("void", "sched_boundary", *[_register_value(value) for value in values])


def _async_copy_group_id(group_id: int | tirx.IntImm) -> int:
    if isinstance(group_id, tirx.IntImm) and str(group_id.dtype) != "bool":
        group_id = int(group_id)
    if not isinstance(group_id, int) or isinstance(group_id, bool):
        raise TypeError("group_id must be a non-negative compile-time integer")
    if not 0 <= group_id <= 0x7FFFFFFF:
        raise ValueError("group_id must be in [0, 2**31 - 1]")
    return group_id


def async_copy_commit_group(group_id: int | tirx.IntImm) -> tirx.Call:
    """Commit a logical asynchronous-copy group across basic blocks.

    Forward to the SDK's tagged LDLMS compiler primitive on MP31+ when
    available. Older SDKs and MP22 use an empty commit and a wait-all fallback
    in async_copy_wait_group. IDs are compile-time, non-negative int32 values,
    not a hardware outstanding-group count. Does not synchronize threads.
    Every committed path must contain actual async copies: current MTCC rejects
    an empty group, including a commit after a branch that may skip the copy.
    """
    return tirx.call_intrin("void", tirx.op.Op.get("tl.musa.async_copy_commit_group"), _async_copy_group_id(group_id))


def async_copy_wait_group(group_id: int | tirx.IntImm) -> tirx.Call:
    """Wait for a previously committed logical copy group in this thread.

    MP22 and SDKs without tagged groups wait for all preceding async copies.
    Use a separate thread barrier before consuming other threads' shared
    writes. This explicit interface does not change ordinary T.copy waits.
    """
    return tirx.call_intrin("void", tirx.op.Op.get("tl.musa.async_copy_wait_group"), _async_copy_group_id(group_id))


def ldlms_crossbb_commit_0() -> tirx.Call:
    """Compatibility spelling for async_copy_commit_group(0)."""
    return async_copy_commit_group(0)


def ldlms_crossbb_wait_0() -> tirx.Call:
    """Compatibility spelling for async_copy_wait_group(0)."""
    return async_copy_wait_group(0)


def ldlms_crossbb_commit_1() -> tirx.Call:
    """Compatibility spelling for async_copy_commit_group(1)."""
    return async_copy_commit_group(1)


def ldlms_crossbb_wait_1() -> tirx.Call:
    """Compatibility spelling for async_copy_wait_group(1)."""
    return async_copy_wait_group(1)


def sync_warp(mask: int | tirx.PrimExpr | None = None) -> tirx.Call:
    """Synchronize a native MUSA warp through the SDK's ``__syncwarp``.

    ``mask`` is forwarded for compatibility with the common interface and
    ``develop``. MTCC 5.2/5.3 accepts but ignores it: do not rely on a partial
    mask to select participating lanes. This follows the SDK's native warp
    semantics, without emulating a 32-lane warp on MP22 or a masked barrier.
    This is not a wait for asynchronous copies or SQMMA operations.

    This explicit operation does not disable automatic ThreadSync or suppress
    additional storage barriers inserted by the compiler.
    """
    if mask is not None:
        return tirx.call_intrin("void", tirx.op.Op.get("tl.sync_warp"), mask)
    return tirx.call_intrin("void", tirx.op.Op.get("tl.sync_warp"))


def lsu_ld_cache_hint(
    src: tirx.BufferLoad,
    inner_persistence: str | int = 4,
    outer_persistence: str | int = 2,
    chrnt: str | int = 0,
    l2: str | int = 0,
    is_volatile: bool = False,
) -> tirx.PrimExpr:
    """Load one scalar global element with MP31 LSU cache hints.

    ``src`` must be a flattened 1D BufferLoad of an 8/16/32/64-bit integer
    or float16/bfloat16/float32/float64. Policies must be compile-time values.
    Inner persistence accepts cache_none/once/normal/persist, no_override and
    last_use (0..5); outer accepts the first four (0..3). ``chrnt`` accepts
    mcu/l1 (0) or slc/l2_l3 (1); ``l2`` accepts new_alloc/new (0) or bypass (1).

    ``is_volatile`` selects the SDK's volatile load, not a different public
    interface. The SDK must provide that form; no non-volatile fallback is
    used. This is an ordinary global-to-register load, not an asynchronous
    copy, fence, or cache-residency guarantee. It does not change T.copy.
    """
    if not isinstance(src, tirx.BufferLoad):
        raise TypeError("T.lsu_ld_cache_hint expects a one-dimensional BufferLoad, such as x[i].")
    if len(src.indices) != 1:
        raise ValueError("T.lsu_ld_cache_hint currently supports flattened 1D buffer accesses only.")
    if src.buffer.scope() != "global":
        raise ValueError("T.lsu_ld_cache_hint requires a global-memory BufferLoad.")
    if str(src.dtype) not in _LSU_SCALAR_DTYPES:
        raise TypeError(f"T.lsu_ld_cache_hint does not support dtype {src.dtype}; expected a supported scalar dtype.")
    if not isinstance(is_volatile, bool):
        raise TypeError(f"is_volatile must be bool, got {type(is_volatile)}")
    inner = _normalize_lsu_hint(inner_persistence, "inner_persistence", _LSU_INNER_PERSISTENCE, 5)
    outer = _normalize_lsu_hint(outer_persistence, "outer_persistence", _LSU_OUTER_PERSISTENCE, 3)
    coherence = _normalize_lsu_hint(chrnt, "chrnt", _LSU_CHRNT, 1)
    l2_policy = _normalize_lsu_hint(l2, "l2", _LSU_L2_POLICY, 1)
    name = "tl.musa.lsu_ld_volatile_cache_hint" if is_volatile else "tl.musa.lsu_ld_cache_hint"
    return tirx.call_intrin(str(src.dtype), tirx.op.Op.get(name), src, inner, outer, coherence, l2_policy)


__all__ = [
    "tce_commit_group",
    "tce_wait_group",
    "local_load",
    "local_store",
    "reduce_registers",
    "depend",
    "barrier_arrive_noret",
    "thread_async_copy",
    "mulhi",
    "memcpy",
    "load_volatile",
    "builtin_assume",
    "shfl_sync",
    "__ffs",
    "mul_half_float_to_bfloat16_x4",
    "fence_sys",
    "sched_boundary",
    "async_copy_commit_group",
    "async_copy_wait_group",
    "ldlms_crossbb_commit_0",
    "ldlms_crossbb_wait_0",
    "ldlms_crossbb_commit_1",
    "ldlms_crossbb_wait_1",
    "sync_warp",
    "lsu_ld_cache_hint",
]
