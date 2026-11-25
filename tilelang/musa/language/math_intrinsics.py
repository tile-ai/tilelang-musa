"""Explicit math operations provided by the MUSA language dialect."""

from tvm import DataType, DataTypeCode, tirx
import tilelang.language as T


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


_NON_FLOAT_TYPE_CODES = (DataTypeCode.INT, DataTypeCode.UINT, DataTypeCode.BOOL, DataTypeCode.HANDLE)


def clamp(dst: tirx.PrimExpr, min_val: tirx.PrimExpr, max_val: tirx.PrimExpr) -> tirx.PrimExpr:
    """Clamps the input value dst between [min_val, max_val]

    Floating-point ``NaN`` values in the input or either bound propagate to
    the result. When ``min_val > max_val``, the result is ``max_val`` (unless
    an operand is ``NaN``), matching ``torch.clamp``. Each operand is evaluated
    once, and vector operands are clamped independently in each lane.

    Args:
        dst: Input value to be clamped
        min_val: Minimum value
        max_val: Maximum value

    Returns:
        Value clamped to the specified range
    """
    dst, min_val, max_val = (tirx.convert(value) for value in (dst, min_val, max_val))
    clamped = T.min(T.max(dst, min_val), max_val)
    dtype = DataType(clamped.dtype)
    if dtype.type_code in _NON_FLOAT_TYPE_CODES:
        return clamped
    # Match min/max's type promotion, including scalar bounds on vector inputs.
    lanes = max(DataType(value.dtype).lanes for value in (dst, min_val, max_val))
    dtype = dtype.with_lanes(lanes)
    args = []
    for value in (dst, min_val, max_val):
        if DataType(value.dtype).lanes == 1 and lanes != 1:
            value = tirx.Broadcast(value, lanes)
        args.append(T.cast(value, dtype))
    return T.call_intrin(dtype, tirx.op.Op.get("tl.musa.clamp"), *args)



__all__ = ["fma4", "clamp"]
