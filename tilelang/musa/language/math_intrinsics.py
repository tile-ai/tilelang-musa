"""Explicit math operations provided by the MUSA language dialect."""

from tvm import tirx


def fma4(x: tirx.PrimExpr, y: tirx.PrimExpr, z: tirx.PrimExpr) -> tirx.PrimExpr:
    """Compute an explicit fused FP32 x4 multiply-add.

    Accept three float32x4 operands, or float32 scalar / float32x4 vector /
    float32 scalar. Scalars in the latter form are not broadcast in the IR.
    MP31 uses the SDK's native packed RTZ FMA; MP22 uses four scalar fused fmaf
    calls, as in develop. Native rounding and special-value behavior are
    preserved per architecture. This does not enable automatic contraction.
    """
    args = [tirx.convert(arg) for arg in (x, y, z)]
    if not all(isinstance(arg, tirx.PrimExpr) for arg in args):
        raise TypeError("MUSA T.fma4 expects PrimExpr operands")
    signature = tuple(str(arg.dtype) for arg in args)
    if signature not in (("float32x4", "float32x4", "float32x4"), ("float32", "float32x4", "float32")):
        raise ValueError(f"MUSA T.fma4 supports FP32 x4 VVV or FP32 SVS operands, got {signature}")
    return tirx.call_intrin("float32x4", tirx.op.Op.get("tl.musa.fma4"), *args)


__all__ = ["fma4"]
