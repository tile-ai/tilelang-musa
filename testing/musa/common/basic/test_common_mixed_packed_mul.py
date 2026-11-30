import itertools

import pytest

import tilelang
import tilelang.language as T
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tvm import tirx


_NAME = "mul_half_float_to_bfloat16_x4"
_IR = "tl.musa." + _NAME


def _lower(func, arch="mp_31"):
    target = tvm.target.Target({"kind": "musa", "arch": arch})
    with target:
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


@tilelang.testing.requires_musa
def test_mixed_packed_mul_export_and_ir():
    assert T.mul_half_float_to_bfloat16_x4 is M.mul_half_float_to_bfloat16_x4
    assert _NAME in M.__all__
    a, b = tirx.Var("a", "float16x4"), tirx.Var("b", "float32x4")
    call = T.mul_half_float_to_bfloat16_x4(a, b)
    assert call.op.name == _IR
    assert call.dtype == "bfloat16x4"
    assert call.args[0].same_as(a)
    assert call.args[1].same_as(b)


@pytest.mark.parametrize("dtype", ["float16", "float16x2", "float16x8", "float32x4", "bfloat16x4", "int16x4"])
@tilelang.testing.requires_musa
def test_mixed_packed_mul_rejects_lhs(dtype):
    with pytest.raises(ValueError, match="expected float16x4"):
        T.mul_half_float_to_bfloat16_x4(tirx.Var("a", dtype), tirx.Var("b", "float32x4"))


@pytest.mark.parametrize("dtype", ["float32", "float32x2", "float32x8", "float16x4", "bfloat16x4", "int32x4"])
@tilelang.testing.requires_musa
def test_mixed_packed_mul_rejects_rhs(dtype):
    with pytest.raises(ValueError, match="expected float32x4"):
        T.mul_half_float_to_bfloat16_x4(tirx.Var("a", "float16x4"), tirx.Var("b", dtype))


@pytest.mark.parametrize("shape,axis", [((16,), 0), ((4, 8), 1)])
@tilelang.testing.requires_musa
def test_mixed_packed_mul_buffer_regions(shape, axis):
    a, b = [tirx.decl_buffer(shape, dtype) for dtype in ("float16", "float32")]
    region = [tvm.ir.Range.from_min_extent(1, 4 if index == axis else 1) for index in range(len(shape))]
    call = T.mul_half_float_to_bfloat16_x4(tirx.BufferRegion(a, region), tirx.BufferRegion(b, region))
    assert call.dtype == "bfloat16x4"
    assert isinstance(call.args[0], tirx.BufferLoad)
    assert isinstance(call.args[0].indices[axis], tirx.Ramp)
    assert int(call.args[0].indices[axis].base) == 1


@pytest.mark.parametrize("extent", [0, 1, 2, 8, "dynamic"])
@tilelang.testing.requires_musa
def test_mixed_packed_mul_rejects_region_size(extent):
    a = tirx.decl_buffer((16,), "float16")
    extent = tirx.Var("extent", "int32") if extent == "dynamic" else extent
    region = tirx.BufferRegion(a, [tvm.ir.Range.from_min_extent(0, extent)])
    with pytest.raises(ValueError, match="four-element vector region"):
        T.mul_half_float_to_bfloat16_x4(region, tirx.Var("b", "float32x4"))


@tilelang.testing.requires_musa
def test_mixed_packed_mul_rejects_two_vector_axes():
    a = tirx.decl_buffer((2, 2), "float16")
    region = tirx.BufferRegion(a, [tvm.ir.Range.from_min_extent(0, 2)] * 2)
    with pytest.raises(ValueError, match="four-element vector region"):
        T.mul_half_float_to_bfloat16_x4(region, tirx.Var("b", "float32x4"))


@tilelang.testing.requires_musa
def test_mixed_packed_mul_rejects_non_innermost_region():
    a = tirx.decl_buffer((8, 4), "float16")
    region = tirx.BufferRegion(a, [tvm.ir.Range.from_min_extent(1, 4), tvm.ir.Range.from_min_extent(1, 1)])
    with pytest.raises(ValueError, match="innermost dimension"):
        T.mul_half_float_to_bfloat16_x4(region, tirx.Var("b", "float32x4"))


@pytest.mark.parametrize("mode", ["ramp", "slice"])
@tilelang.testing.requires_musa
def test_mixed_packed_mul_codegen(mode):
    @T.prim_func
    def kernel(a: T.Tensor((512,), T.float16), b: T.Tensor((512,), T.float32), out: T.Tensor((512,), T.bfloat16)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if mode == "slice":
                out[tx * 4 : tx * 4 + 4] = T.mul_half_float_to_bfloat16_x4(a[tx * 4 : tx * 4 + 4], b[tx * 4 : tx * 4 + 4])
            else:
                idx = T.Ramp(tx * 4, 1, 4)
                out[idx] = T.mul_half_float_to_bfloat16_x4(a[idx], b[idx])

    source = _lower(kernel)
    assert source.count("#include <tl_templates/musa/common/builtin.h>") == 1
    assert source.count("tl::mul_half_float_to_bfloat16_x4<mt_bfloat164>") == 1
    assert "half4" in source and "float4" in source
    assert "__syncthreads" not in source
    assert "cp_async_wait" not in source
    assert "wait_sqmma" not in source


@pytest.mark.parametrize(
    "lhs,rhs,out_dtype,lanes",
    [
        ("float32", "float32", "bfloat16", 4),
        ("float16", "float16", "bfloat16", 4),
        ("float16", "float32", "float16", 4),
        ("bfloat16", "float32", "bfloat16", 4),
        ("float16", "float32", "bfloat16", 8),
    ],
)
@tilelang.testing.requires_musa
def test_mixed_packed_mul_raw_ir_dtype_guard(lhs, rhs, out_dtype, lanes):
    dtype = out_dtype + "x" + str(lanes)

    @T.prim_func
    def kernel(a: T.Tensor((1024,), lhs), b: T.Tensor((1024,), rhs), out: T.Tensor((1024,), out_dtype)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * lanes, 1, lanes)
            out[idx] = tirx.call_intrin(dtype, tirx.op.Op.get(_IR), a[idx], b[idx])

    with pytest.raises(Exception, match="requires float16x4"):
        _lower(kernel)


@tilelang.testing.requires_musa
def test_mixed_packed_mul_unused_result_is_pure():
    @T.prim_func
    def kernel(a: T.Tensor((512,), T.float16), b: T.Tensor((512,), T.float32)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 4, 1, 4)
            T.evaluate(T.mul_half_float_to_bfloat16_x4(a[idx], b[idx]))

    assert "tl::mul_half_float_to_bfloat16_x4<" not in _lower(kernel)


@tilelang.testing.requires_musa
def test_mixed_packed_mul_does_not_rewrite_ordinary_expression():
    @T.prim_func
    def kernel(a: T.Tensor((512,), T.float16), b: T.Tensor((512,), T.float32), out: T.Tensor((512,), T.bfloat16)):
        with T.Kernel(1, threads=128):
            idx = T.Ramp(T.get_thread_binding() * 4, 1, 4)
            out[idx] = T.Cast("bfloat16x4", T.Cast("float32x4", a[idx]) * b[idx])

    assert "tl::mul_half_float_to_bfloat16_x4<" not in _lower(kernel)



def _mixed_api_var(dtype):
    return tirx.Var("value", dtype)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "dst,a,b", itertools.product(("float16", "bfloat16"), ("float16", "bfloat16", "float32"), ("float16", "bfloat16", "float32"))
)
@pytest.mark.parametrize("n,scalar_side", [(1, None), (2, None), (4, None), (4, "left"), (4, "right")])
def test_explicit_mixed_mul_types_and_broadcast(dst, a, b, n, scalar_side):
    def dtype(base, scalar):
        return base if n == 1 or scalar else f"{base}x{n}"

    call = T.mixed_mul(_mixed_api_var(dtype(a, scalar_side == "left")), _mixed_api_var(dtype(b, scalar_side == "right")), dst)
    assert str(call.dtype) == dtype(dst, False)
    assert call.op.name == "tl.musa.mixed_mul"
    if n > 1 and scalar_side == "right":
        assert isinstance(call.args[1], tirx.Broadcast)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "x,y,dst",
    [
        ("int32", "float32", "float16"),
        ("float64", "float32", "float16"),
        ("float16x8", "float32x8", "bfloat16"),
        ("float16x2", "float32x4", "bfloat16"),
        ("float16x4", "float32x4", "float32"),
        ("float16x4", "float32x4", "bfloat16x2"),
    ],
)
def test_explicit_invalid_mul_rejected(x, y, dst):
    with pytest.raises(ValueError):
        T.mixed_mul(_mixed_api_var(x), _mixed_api_var(y), dst)


@tilelang.testing.requires_musa
def test_explicit_buffer_regions():
    a = tirx.decl_buffer((2, 8), "float16")
    b = tirx.decl_buffer((8,), "float32")
    from tvm.ir import Range

    x = tirx.BufferRegion(a, [Range.from_min_extent(1, 1), Range.from_min_extent(2, 4)])
    y = tirx.BufferRegion(b, [Range.from_min_extent(2, 4)])
    call = T.mixed_mul(x, y, "bfloat16")
    assert str(call.dtype) == "bfloat16x4"
    bad = tirx.BufferRegion(a, [Range.from_min_extent(0, 2), Range.from_min_extent(0, 2)])
    with pytest.raises(ValueError, match="innermost"):
        T.mixed_mul(bad, y, "bfloat16")
