"""Explicit math operations provided by the MUSA language dialect."""

import re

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


def _mixed_value(value):
    if isinstance(value, tirx.BufferRegion):
        extents = [r.extent for r in value.region]
        if not extents or not all(isinstance(e, tirx.IntImm) for e in extents):
            raise ValueError("MUSA intrinsic buffer regions require constant extents")
        sizes = [int(e) for e in extents]
        if any(e != 1 for e in sizes[:-1]) or sizes[-1] not in (1, 2, 4):
            raise ValueError("MUSA intrinsic regions must contain 1, 2 or 4 contiguous innermost elements")
        indices = [r.min for r in value.region]
        if sizes[-1] > 1:
            indices[-1] = tirx.Ramp(indices[-1], 1, sizes[-1])
        return tirx.BufferLoad(value.buffer, indices)
    return tirx.convert(value)


def _mixed_float_type(dtype):
    match = re.fullmatch(r"(float16|bfloat16|float32)(?:x([124]))?", str(dtype))
    if not match:
        raise ValueError(f"Expected FP16, BF16 or FP32 with 1, 2 or 4 lanes, got {dtype}")
    return match.group(1), int(match.group(2) or 1)


def _mixed_result_type(dtype, lanes):
    base, requested_lanes = _mixed_float_type(dtype)
    if base == "float32":
        raise ValueError("MUSA mixed arithmetic output must be float16 or bfloat16")
    if requested_lanes not in (1, lanes):
        raise ValueError(f"Output lane count must match {lanes}, got {dtype}")
    return base if lanes == 1 else f"{base}x{lanes}"


def mixed_mul(x, y, out_dtype):
    """Multiply FP16/BF16/FP32 inputs, directly producing FP16 or BF16.

    Inputs may be scalars or contiguous two/four-element vector expressions or
    buffer regions. A scalar first operand uses the native broadcast form.
    A scalar second operand is broadcast explicitly, preserving operand order.
    ``out_dtype`` names the output element type, optionally with matching lanes.
    Native rounding and special-value behavior apply; no intermediate cast is
    introduced. On MP31 the native forms are FP16x4 * FP32x4 -> BF16x4
    and FP32 scalar * FP32x2/x4 -> BF16x2/x4. Scalar calls must be
    vectorized to a supported packed form.
    """
    x, y = _mixed_value(x), _mixed_value(y)
    _, nx = _mixed_float_type(x.dtype)
    _, ny = _mixed_float_type(y.dtype)
    if nx != ny and nx != 1 and ny != 1:
        raise ValueError("MUSA mixed_mul vector lane counts must match")
    lanes = max(nx, ny)
    if ny == 1 and nx > 1:
        y = tirx.Broadcast(y, lanes)
    return tirx.call_intrin(_mixed_result_type(out_dtype, lanes), tirx.op.Op.get("tl.musa.mixed_mul"), x, y)


def mixed_exp2(x, out_dtype):
    """Compute native EXP2 from FP32 to FP16/BF16, with 1, 2 or 4 lanes.

    ``out_dtype`` specifies the output element type. MP31 supports packed
    x2/x4 inputs. Scalar calls must be vectorized to a supported packed form.
    """
    x = _mixed_value(x)
    base, lanes = _mixed_float_type(x.dtype)
    if base != "float32":
        raise ValueError("MUSA mixed exp2 input must be float32")
    return tirx.call_intrin(_mixed_result_type(out_dtype, lanes), tirx.op.Op.get("tl.musa.mixed_exp2"), x)



def fp8_to_fp16(packed, src_format="e4m3"):
    """Unpack four FP8 bytes from uint32 into FP16 with native MP31 BST4.

    ``src_format`` is "e4m3" or "e5m2". The least significant byte produces
    lane zero. This explicit packed API complements normal typed casts.
    """
    if src_format not in ("e4m3", "e5m2"):
        raise ValueError("FP8 format must be e4m3 or e5m2")
    packed = _mixed_value(packed)
    if str(packed.dtype) != "uint32":
        raise ValueError("FP8 BST4 input must be uint32")
    return tirx.call_intrin("float16x4", tirx.op.Op.get("tl.musa.fp8_to_fp16"),
                           packed, 1 if src_format == "e4m3" else 2)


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



__all__ = ["fma2", "fma4", "mixed_mul", "mixed_exp2", "fp8_to_fp16", "clamp"]
