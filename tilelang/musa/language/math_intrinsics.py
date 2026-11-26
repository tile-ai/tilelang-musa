"""Explicit math operations provided by the MUSA language dialect."""

from tvm import DataType, DataTypeCode, tirx
import tilelang.language as T


from tilelang.language.math_intrinsics import fma2 as _common_fma2


def _fma_rounding(dtype, mode):
    if mode is not None:
        if not isinstance(mode, str) or mode not in ("rn", "rz"):
            raise ValueError(f"Invalid rounding mode {mode!r}; expected 'rn' or 'rz'")
        if not str(dtype).startswith("float32"):
            raise ValueError("rounding_mode is only supported for packed fp32 FMA")
    if not str(dtype).startswith("float32"):
        return {}
    return {"musa_fma_rounding_mode": tirx.StringImm(mode or "rn")}


def fma2(x: tirx.PrimExpr, y: tirx.PrimExpr, z: tirx.PrimExpr, rounding_mode=None) -> tirx.PrimExpr:
    """Explicit packed x2 FMA, with selectable RN/RZ for FP32.

    FP32 defaults to round-to-nearest; 'rz' selects round-toward-zero.
    FP16/BF16 retain SDK rounding and must leave rounding_mode unset.
    No ordinary multiply/add expression is contracted automatically.
    """
    call = _common_fma2(x, y, z)
    return tirx.call_intrin(call.dtype, call.op, *call.args, annotations=_fma_rounding(call.dtype, rounding_mode))


def fma4(x: tirx.PrimExpr, y: tirx.PrimExpr, z: tirx.PrimExpr, rounding_mode=None) -> tirx.PrimExpr:
    """Compute an explicit fused x4 multiply-add.

    Accept three matching float16x4, bfloat16x4 or float32x4 operands, or
    FP32 SVS/VSV/SVV operands. SVV is normalized to VSV by swapping the
    multiplicands, preserving scalar operands. FP32 defaults to RN
    and accepts rounding_mode='rn'/'rz'. FP16/BF16 keep their native SDK
    rounding and must leave rounding_mode unset. Scalar operands remain
    scalar in the IR; ordinary multiply/add expressions are not contracted.
    """
    args = [tirx.convert(arg) for arg in (x, y, z)]
    if not all(isinstance(arg, tirx.PrimExpr) for arg in args):
        raise TypeError("MUSA T.fma4 expects PrimExpr operands")
    signature = tuple(str(arg.dtype) for arg in args)
    if signature == ("float32", "float32x4", "float32x4"):
        # Preserve the native VSV operand layout without broadcasting.
        args[0], args[1] = args[1], args[0]
        signature = ("float32x4", "float32", "float32x4")
    if signature not in (
        ("float16x4",) * 3,
        ("bfloat16x4",) * 3,
        ("float32x4",) * 3,
        ("float32", "float32x4", "float32"),
        ("float32x4", "float32", "float32x4"),
    ):
        raise ValueError(f"MUSA T.fma4 supports matching FP16/BF16/FP32 x4 VVV or FP32 SVS/VSV/SVV operands, got {signature}")
    vector_dtype = next(arg.dtype for arg in args if DataType(arg.dtype).lanes == 4)
    return tirx.call_intrin(
        vector_dtype, tirx.op.Op.get("tl.musa.fma4"), *args, annotations=_fma_rounding(vector_dtype, rounding_mode)
    )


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



__all__ = ["fma2", "fma4", "clamp"]
