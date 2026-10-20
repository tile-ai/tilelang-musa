"""Per-thread MUSA random generators backed by the public murand device API."""

from __future__ import annotations

from tvm import DataType, tirx


_GENERATORS = {name: name for name in ("murandStatePhilox4_32_10_t", "murandStateMRG32k3a_t", "murandStateXORWOW_t")}
# Accept develop's spelling without importing a CUDA language module.
_GENERATORS.update({name.replace("murand", "curand"): name for name in tuple(_GENERATORS)})


def _counter(value, name):
    if isinstance(value, int) and value >= 0:
        if value >= 1 << 64:
            raise ValueError(f"{name} does not fit uint64")
        return tirx.const(value, "uint64")
    expr = tirx.convert(value)
    dtype = DataType(expr.dtype)
    if dtype.lanes != 1 or not str(expr.dtype).startswith(("int", "uint")):
        raise TypeError(f"{name} must be a scalar integer")
    return tirx.Cast("uint64", expr)


def rng_init(seed, seq=None, off=0, generator="murandStatePhilox4_32_10_t") -> tirx.PrimExpr:
    """Initialize the implicit per-thread RNG in the current lexical scope.

    ``seq=None`` uses the actual flattened 3D block/thread index on device,
    including backend-selected launch dimensions. ``off`` is the SDK's sequence
    offset. Native murand and develop's equivalent curand names are accepted.
    """
    if generator not in _GENERATORS:
        raise ValueError(f"Unsupported MUSA random generator: {generator}")
    if seq is None:
        seq = tirx.call_pure_extern("uint64", "tl::rng_sequence")
    return tirx.call_intrin(
        "void",
        tirx.op.Op.get("tl.rng_init"),
        _counter(seed, "seed"),
        _counter(seq, "seq"),
        _counter(off, "off"),
        _GENERATORS[generator],
    )


def rng_rand() -> tirx.PrimExpr:
    """Return the next uint32 value and advance the current per-thread state."""
    return tirx.call_intrin("uint32", tirx.op.Op.get("tl.rng_rand"))


def rng_rand_float(bit=32, dist="uniform") -> tirx.PrimExpr:
    """Return an SDK uniform or normal float32/float64 sample and advance state."""
    if bit not in (32, 64):
        raise ValueError("rng_rand_float supports bit=32 or 64")
    if dist not in ("uniform", "normal"):
        raise ValueError("rng_rand_float supports uniform or normal distributions")
    return tirx.call_intrin(f"float{bit}", tirx.op.Op.get("tl.rng_rand_float"), dist)


__all__ = ("rng_init", "rng_rand", "rng_rand_float")
