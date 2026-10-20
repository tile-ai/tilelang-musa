"""MUSA casts with explicit SDK rounding for TF32 constants."""

from tvm import tirx

from tilelang.language.tir.ir import cast as _common_cast


def cast(value, dtype, round: str = "", sat: bool = True, rbits=None, span=None):
    """Cast using the common API, preserving TF32 constant conversion.

    TF32 uses the SDK's default conversion, not PTX rounding annotations.
    Other dtypes retain the common cast implementation unchanged.
    """
    target_tf32 = str(dtype) in ("tfloat32", "custom[tfloat32]")
    source_tf32 = isinstance(value, tirx.FloatImm) and str(value.dtype) == "custom[tfloat32]"
    if target_tf32 and (round or not sat or rbits is not None):
        raise ValueError("MUSA TF32 casts do not support rounding annotations")
    if source_tf32:
        value = tirx.call_pure_extern(value.dtype, "mtmusa::wmma::__float_to_tf32", tirx.FloatImm("float32", value.value))
    if target_tf32:
        value = tirx.convert(value)
        if isinstance(value, (tirx.FloatImm, tirx.IntImm)):
            return tirx.call_pure_extern("custom[tfloat32]", "mtmusa::wmma::__float_to_tf32", tirx.Cast("float32", value))
    return _common_cast(value, dtype, round=round, sat=sat, rbits=rbits, span=span)
