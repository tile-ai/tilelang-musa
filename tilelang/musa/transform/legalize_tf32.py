"""Preserve SDK rounding of TF32 constants before generic constant folding."""

from tvm import tirx


@tirx.transform.prim_func_pass(opt_level=0, name="musa.LegalizeTF32Constants")
def LegalizeTF32Constants(func, _mod, _ctx):
    if func.body is None:
        return func

    def rewrite(expr):
        if isinstance(expr, tirx.FloatImm) and str(expr.dtype) == "custom[tfloat32]":
            return tirx.call_pure_extern(expr.dtype, "mtmusa::wmma::__float_to_tf32", tirx.FloatImm("float32", expr.value))
        if isinstance(expr, tirx.Cast) and str(expr.dtype) == "custom[tfloat32]" and isinstance(expr.value, tirx.FloatImm):
            return tirx.call_pure_extern(expr.dtype, "mtmusa::wmma::__float_to_tf32", tirx.Cast("float32", expr.value))
        return None

    return func.with_body(tirx.stmt_functor.ir_transform(func.body, None, rewrite))
