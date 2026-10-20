import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


@tilelang.testing.requires_musa
@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_tf32_cast_uses_sdk_rounding(width):
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32), R: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            T.import_source(
                "#include <mma.h>\n__device__ float tl_test_tf32(float value) { return mtmusa::wmma::__float_to_tf32(value); }\n"
            )
            tx = T.get_thread_binding()
            values = T.alloc_local((width,), T.tfloat32)
            for base in T.serial(T.ceildiv(128, 32 * width)):
                for lane in T.vectorized(width):
                    index = base * 32 * width + tx * width + lane
                    if index < 128:
                        values[lane] = T.cast(A[index], T.tfloat32)
                        B[index] = T.cast(values[lane], T.float32)
                for lane in T.serial(width):
                    index = base * 32 * width + tx * width + lane
                    if index < 128:
                        R[index] = T.call_extern("float32", "tl_test_tf32", A[index])

    compiled = tilelang.compile(kernel, out_idx=[1, 2], target={"kind": "musa", "arch": "mp_31"}, execution_backend="tvm_ffi")
    # Both sides of TF32 ties, signed values, specials, and payloads are
    # checked against the installed SDK rather than inventing rounding rules.
    bits = torch.tensor(
        [
            0,
            -2147483648,
            1,
            -2147483647,
            0x3F800001,
            0x3F800FFF,
            0x3F801000,
            0x3F801001,
            0x3F801FFF,
            0x3F802000,
            -1082130433,
            -1082126336,
            0x7F800000,
            -8388608,
            0x7FC12345,
            -4119739,
        ],
        dtype=torch.int32,
    ).repeat(8)
    result, reference = compiled(bits.view(torch.float32).to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu().view(torch.int32), reference.cpu().view(torch.int32), atol=0, rtol=0)
    assert not torch.equal(result.cpu().view(torch.int32), bits)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("lanes", [2, 4, 6, 8])
def test_raw_tf32_vector_cast(lanes):
    import ctypes

    from tilelang import tvm
    from tvm import tirx

    a = tirx.decl_buffer((lanes,), "float32", name="a")
    out = tirx.decl_buffer((2 * lanes,), "float32", name="out")
    source = tirx.Var("source", f"float32x{lanes}")
    rounded = tirx.Var("rounded", f"custom[tfloat32]x{lanes}")
    result = tirx.Var("result", f"float32x{lanes}")
    body = tirx.SeqStmt(
        [
            tirx.Bind(source, tirx.BufferLoad(a, [tirx.Ramp(0, 1, lanes)])),
            tirx.Bind(rounded, tirx.Cast(rounded.dtype, source)),
            tirx.Bind(result, tirx.Cast(result.dtype, rounded)),
            *[tirx.BufferStore(out, tirx.Shuffle([result], [i]), [i]) for i in range(lanes)],
            tirx.Evaluate(tirx.call_extern("handle", "tf32_vector_sdk", a.data, out.data)),
        ]
    )
    reference = f"""
#include <mma.h>
__device__ void tf32_vector_sdk(const float *a, float *out) {{
  for (int i = 0; i < {lanes}; ++i)
    out[{lanes} + i] = mtmusa::wmma::__float_to_tf32(a[i]);
}}
"""
    body = tirx.AttrStmt(tirx.const(0, "int32"), "pragma_import_c", tirx.StringImm(reference), body)
    func = tirx.PrimFunc([a.data, out.data], body).with_attr("global_symbol", "tf32_vector").with_attr("calling_conv", 2)
    major, minor = torch.musa.get_device_capability()
    target = tvm.target.Target({"kind": "musa", "arch": f"mp_{major}{minor}"})
    module = tvm.ffi.get_global_func("target.build.musa")(tvm.IRModule({"tf32_vector": func}), target)
    assert "tf32_cast" in module.inspect_source("musa")
    values = torch.tensor(
        [0, -2147483648, 1, -2147483647, 0x3F800001, 0x3F801000, 0x3F801001, -1082126336, 0x7F800000, -8388608, 0x7FC12345, -4119739],
        dtype=torch.int32,
    )
    for offset in range(len(values)):
        device_input = values.roll(offset)[:lanes].clone().view(torch.float32).to("musa")
        output = torch.empty((2 * lanes,), dtype=torch.float32, device="musa")
        module["tf32_vector"](ctypes.c_void_p(device_input.data_ptr()), ctypes.c_void_p(output.data_ptr()))
        torch.musa.synchronize()
        actual = output.cpu().view(torch.int32)
        torch.testing.assert_close(actual[:lanes], actual[lanes:], atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("value", [1 + 2**-14, 1 + 2**-11, -1 - 2**-11])
def test_tf32_constant_uses_sdk_rounding(value):
    from tvm import tirx

    constant = tirx.FloatImm("custom[tfloat32]", value)

    @T.prim_func
    def kernel(B: T.Tensor((2,), T.float32)):
        with T.Kernel(1, threads=32):
            T.import_source("#include <mma.h>\n")
            if T.get_thread_binding() == 0:
                B[0] = T.cast(constant, T.float32)
                B[1] = T.call_extern("float32", "mtmusa::wmma::__float_to_tf32", T.float32(value))

    compiled = tilelang.compile(kernel, out_idx=[0], target={"kind": "musa", "arch": "mp_31"}, execution_backend="tvm_ffi")
    result = compiled()
    torch.musa.synchronize()
    bits = result.cpu().view(torch.int32)
    torch.testing.assert_close(bits[0], bits[1], atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("value", [1 + 2**-14, 1 + 2**-11, -1 - 2**-11])
def test_tf32_stored_constant_uses_sdk_rounding(value):
    from tvm import tirx

    constant = tirx.FloatImm("custom[tfloat32]", value)

    @T.prim_func
    def kernel(B: T.Tensor((32,), T.float32), R: T.Tensor((32,), T.float32)):
        with T.Kernel(1, threads=32):
            T.import_source("#include <mma.h>\n")
            shared = T.alloc_shared((32,), T.tfloat32)
            for i in T.Parallel(32):
                shared[i] = constant
                R[i] = T.call_extern("float32", "mtmusa::wmma::__float_to_tf32", T.float32(value))
            T.copy(shared, B, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, out_idx=[0, 1], target={"kind": "musa", "arch": "mp_31"}, execution_backend="tvm_ffi")
    result, reference = compiled()
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu().view(torch.int32), reference.cpu().view(torch.int32), atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("options", [{"round": "rn"}, {"sat": False}, {"round": "rs", "rbits": 1}])
def test_tf32_rejects_ptx_rounding_annotations(options):
    from tilelang.musa.language import cast

    with pytest.raises(ValueError, match="TF32 casts do not support rounding annotations"):
        cast(T.float32(1), T.tfloat32, **options)
