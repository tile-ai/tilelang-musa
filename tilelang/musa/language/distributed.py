"""Explicit MUSA communication operations, separate from local builtins."""

from tvm import tirx

from tilelang.language.builtin import _mbar_to_buffer_load
from tilelang._typing import BufferLikeTypeTuple
from tilelang.utils.language import retrieve_ptr

__all__ = ["ldg128_peer", "stg128_peer", "peer_warp_reduce128", "peer_release_fence", "get_rank", "wait_eq", "fence_sys_noflush", "wait_ge", "remote_store", "remote_add", "sync_grid_mbarrier", "multirank_sync", "putmem_warp"]


def get_rank():
    """Read this device's local rank from initialized kernel metadata."""
    return tirx.call_intrin("int32", tirx.op.Op.get("tl.musa.get_rank"))


def wait_eq(value, expected):
    """Poll a global signal until it equals the expected value.

    32-bit integer signals use system-scope atomic polling. Other types
    retain volatile polling.

    This is an explicit protocol primitive, not a grid barrier or an implicit
    acquire operation. The caller supplies publication, ordering and forward
    progress, and must not create a cycle of waiting kernels.
    """
    if not isinstance(value, tirx.BufferLoad) or value.buffer.scope() != "global":
        raise TypeError("wait_eq requires a scalar global BufferLoad signal")
    expected = tirx.Cast(value.dtype, tirx.convert(expected))
    return tirx.call_intrin("void", tirx.op.Op.get("tl.musa.wait_eq"), tirx.address_of(value), expected)


def _pointer(value, access, scope):
    if not isinstance(value, BufferLikeTypeTuple):
        raise TypeError("peer memory operations require a Buffer, BufferRegion, or BufferLoad")
    buffer = value if isinstance(value, tirx.Buffer) else value.buffer
    if buffer.scope().split(".", 1)[0] != scope:
        raise ValueError(f"peer operation requires {scope} storage, got {buffer.scope()}")
    return retrieve_ptr(value, access_type=access)


def ldg128_peer(src):
    """Load 16 aligned bytes with MP31 communication cache hints."""
    return tirx.call_intrin("uint32x4", tirx.op.Op.get("tl.musa.ldg128_peer"), _pointer(src, "r", "global"))


def stg128_peer(dst, value):
    """Store 16 aligned bytes with MP31 streaming peer cache hints."""
    value = tirx.convert(value)
    if str(value.dtype) != "uint32x4":
        raise TypeError("stg128_peer requires a uint32x4 bit-pattern value")
    return tirx.call_intrin("void", tirx.op.Op.get("tl.musa.stg128_peer"), _pointer(dst, "w", "global"), value)


def peer_warp_reduce128(value, scratch, dtype):
    """Sum eight packed contributions across each pair of MP31 warps.

    Every block thread must participate. The block's x dimension must be a
    multiple of 64, with y=z=1. Contributions are assigned by
    ``peer=(warp%2)*4+lane//8`` and ``stripe=lane%8``. Results are valid only
    for even warps with lane<8. FP16/BF16 use FP32 accumulation and return
    eight lanes; FP32 returns four. Shared float32 scratch requires
    ``num_warps*8*lanes`` elements. This is not a collective launch or wait.
    """
    codes = {"float16": 0, "bfloat16": 1, "float32": 2}
    if dtype not in codes:
        raise ValueError(f"unsupported peer reduction dtype {dtype!r}")
    value = tirx.convert(value)
    if str(value.dtype) != "uint32x4":
        raise TypeError("peer_warp_reduce128 requires uint32x4 packed input")
    buffer = scratch if isinstance(scratch, tirx.Buffer) else getattr(scratch, "buffer", None)
    if buffer is None or str(buffer.dtype) != "float32":
        raise TypeError("peer reduction scratch must be a float32 shared buffer")
    return tirx.call_intrin(
        "uint32x4",
        tirx.op.Op.get("tl.musa.peer_warp_reduce128"),
        value,
        _pointer(scratch, "rw", "shared"),
        tirx.IntImm("int32", codes[dtype]),
    )


def peer_release_fence():
    """Collectively fence MP31 peer writes before publishing a ready flag.

    Contains block barriers: all threads must participate. The caller still
    supplies the store/signal/poll protocol; this does not signal a peer.
    """
    return tirx.call_intrin("void", tirx.op.Op.get("tl.musa.peer_release_fence"))


def fence_sys_noflush():
    """Publish MUSA system-scope writes without a cache flush."""
    return tirx.call_extern("void", "tl::fence_sys_noflush")


def wait_ge(ptr, expected):
    """Poll a global 32-bit counter until its unsigned value is >= expected."""
    return tirx.call_extern("void", "tl::wait_ge", ptr, expected)


def remote_store(local_ptr, value, dst_rank):
    """Atomically store an integer into a peer's symmetric allocation.

    local_ptr specifies the same offset in this rank's allocation. Metadata
    must be initialized; callers supply publication and forward progress.
    """
    return tirx.call_extern("void", "tl::remote_store", local_ptr, value, dst_rank)


def remote_add(local_ptr, value, dst_rank):
    """Atomically add to a peer-relative 32- or 64-bit integer."""
    return tirx.call_extern("void", "tl::remote_add", local_ptr, value, dst_rank)


def sync_grid_mbarrier(counter, expected_blocks, barrier, exit_barrier=None):
    """Grid-wide rendezvous reached by a warp-specialized thread subset.

    The device helper arrives and waits on both barriers.  Completion phases
    come back from MUSA, so the caller does not pass a phase.  A two-slot
    buffer supplies both barriers; two independently allocated barriers are
    passed as ``barrier`` and ``exit_barrier``. Participating threads elect
    their leader and do not need to include physical thread zero. All
    ``expected_blocks`` CTAs must be able to run concurrently.

        T.sync_grid_mbarrier(counter, num_mps, sync_pair)
        T.sync_grid_mbarrier(counter, num_mps, sync0, sync1)
    """
    if exit_barrier is None:
        if isinstance(barrier, tirx.BufferLoad):
            buffer = barrier.buffer
            base = barrier.indices[0]
        elif isinstance(barrier, tirx.Buffer):
            buffer = barrier
            base = 0
        else:
            raise TypeError(f"barrier must be a Buffer or BufferLoad, but got {type(barrier)}")
        enter_barrier = buffer[base]
        leave_barrier = buffer[base + 1]
    else:
        enter_barrier = _mbar_to_buffer_load(barrier)
        leave_barrier = _mbar_to_buffer_load(exit_barrier)
    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.musa.sync_grid_mbarrier"),
        counter,
        expected_blocks,
        enter_barrier,
        leave_barrier,
    )


def multirank_sync(global_ptr, num_ranks, barrier, phase):
    """Cross-rank (MTLink) rendezvous of an expert-parallel rank group.

    ``sync_grid``/``sync_grid_mbarrier`` only cover the CTAs of one rank.  This
    entry point adds the inter-rank handshake of the MegaMoE dispatch: every
    rank signals the others through a ping-pong pair of peer-visible counters
    and waits for its own counter to be completed::

        signal = ...                        # selected zeroed uint32 slot
        sync_pair = T.alloc_barrier([128, 128])
        with T.ws(0):
            if bid == 0:
                T.multirank_sync(
                    T.address_of(signal[5, 0]),
                    num_ranks, sync_pair[0], phase,
                )

    The caller must have made its payloads visible first (a system fence plus
    one grid rendezvous per rank) and must advance ``phase`` identically on
    every rank, exactly as for ``sync_grid_mbarrier``.

    Args:
        global_ptr: Address of the caller-selected peer-visible signal slot.
        num_ranks: Ranks in the group. An elected participating warp signals
            every rank; physical thread zero need not participate.
        barrier: Caller-selected CTA barrier sized to the participating
            threads.
        phase: Phase to wait on after arriving at ``barrier``.
    """
    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.musa.multirank_sync"),
        global_ptr,
        num_ranks,
        _mbar_to_buffer_load(barrier),
        phase,
    )


def putmem_warp(width: int, src, dst, rank):
    """Cooperatively copy width elements to a peer-relative symmetric address.

    All lanes of the calling warp participate; src/dst provide typed pointers.
    Copies do not publish a signal or wait for a remote consumer.
    """
    if not isinstance(width, int):
        raise TypeError("putmem_warp width must be a compile-time integer")
    return tirx.call_extern("void", f"tl::putmem_warp<{width}>", src, dst, rank)
