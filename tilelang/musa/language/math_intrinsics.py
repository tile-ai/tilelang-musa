"""Explicit math operations provided by the MUSA language dialect."""

from tvm import tirx


def fma4(x: tirx.PrimExpr, y: tirx.PrimExpr, z: tirx.PrimExpr) -> tirx.PrimExpr:
    """Compute an explicit fused x4 multiply-add.

    Accept three matching float16x4, bfloat16x4 or float32x4 operands, or
    float32 scalar / float32x4 vector / float32 scalar. The result retains the
    vector dtype; the scalar form is not broadcast in the IR. FP16 uses native
    x4 RTZ FMA on MP31 and scalar fused FMA on MP22. BF16 uses two SDK x2 FMAs.
    FP32 retains native packed RTZ on MP31 and scalar fused fmaf on MP22.
    SDK rounding and special values are preserved without automatic contraction.
    """
    args = [tirx.convert(arg) for arg in (x, y, z)]
    if not all(isinstance(arg, tirx.PrimExpr) for arg in args):
        raise TypeError("MUSA T.fma4 expects PrimExpr operands")
    signature = tuple(str(arg.dtype) for arg in args)
    if signature not in (
        ("float16x4",) * 3,
        ("bfloat16x4",) * 3,
        ("float32x4",) * 3,
        ("float32", "float32x4", "float32"),
    ):
        raise ValueError(f"MUSA T.fma4 supports matching FP16/BF16/FP32 x4 VVV or FP32 SVS operands, got {signature}")
    return tirx.call_intrin(args[1].dtype, tirx.op.Op.get("tl.musa.fma4"), *args)


__all__ = ["fma4"]
