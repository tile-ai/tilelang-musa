import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


@pytest.mark.parametrize("sign", [1, -1])
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_fp32_packed_fma_rounds_toward_zero(sign):
    @T.prim_func
    def kernel(
        a: T.Tensor((256,), T.float32),
        b: T.Tensor((256,), T.float32),
        c: T.Tensor((256,), T.float32),
        out: T.Tensor((256,), T.float32),
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 2, 1, 2)
            out[idx] = T.fma2(a[idx], b[idx], c[idx], rounding_mode="rz")

    a, b, c = [torch.full((256,), value) for value in (sign * (1 + 2**-23), 1.0, sign * 3 * 2**-25)]
    compiled = tilelang.compile(kernel, out_idx=[3], target={"kind": "musa"}, execution_backend="tvm_ffi")
    actual = compiled(*[value.to("musa") for value in (a, b, c)])
    nearest = (a.double() * b.double() + c.double()).float()
    expected = torch.nextafter(nearest, torch.zeros_like(nearest))
    assert not torch.equal(expected, nearest)
    torch.testing.assert_close(actual.cpu().view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["vvv", "svs"])
@pytest.mark.parametrize("sign", [1, -1])
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_fp32_fma4_rounds_toward_zero(mode, sign):
    ac_size = 128 if mode == "svs" else 512

    @T.prim_func
    def kernel(
        a: T.Tensor((ac_size,), T.float32),
        b: T.Tensor((512,), T.float32),
        c: T.Tensor((ac_size,), T.float32),
        out: T.Tensor((512,), T.float32),
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            idx = T.Ramp(tx * 4, 1, 4)
            if mode == "svs":
                out[idx] = T.fma4(a[tx], b[idx], c[tx], rounding_mode="rz")
            else:
                out[idx] = T.fma4(a[idx], b[idx], c[idx], rounding_mode="rz")

    a, b, c = [torch.full((size,), value) for size, value in zip((ac_size, 512, ac_size), (sign * (1 + 2**-23), 1.0, sign * 3 * 2**-25))]
    compiled = tilelang.compile(kernel, out_idx=[3], target={"kind": "musa"}, execution_backend="tvm_ffi")
    actual = compiled(*[v.to("musa") for v in (a, b, c)]).cpu()
    nearest = torch.full((512,), (sign * (1 + 2**-23) + sign * 3 * 2**-25)).float()
    expected = torch.nextafter(nearest, torch.zeros_like(nearest))
    assert not torch.equal(expected, nearest)
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)

# 1.5 * (1 + 2^-23) + 2^-30 sits just above the midpoint between the two fp32
# neighbours 1.5 + 2^-23 and 1.5 + 2^-22: RN rounds up, RZ truncates.
_A = 1.5
_B = 1.0 + 2.0**-23
_C = 2.0**-30
_EXPECTED = {
    "rn": 1.5 + 2.0**-22,
    "rz": 1.5 + 2.0**-23,
}


@tilelang.jit
def vector_fma(A, B, C, width, rounding_mode=None):
    A: T.Tensor[(128, width), "float32"]
    B: T.Tensor[(128, width), "float32"]
    C: T.Tensor[(128, width), "float32"]
    D = T.empty((128, width), "float32")
    with T.Kernel(1, threads=128):
        tid = T.get_thread_binding()
        lanes = T.Ramp(0, 1, width)
        if width == 2:
            D[tid, lanes] = T.fma2(
                A[tid, lanes], B[tid, lanes], C[tid, lanes], rounding_mode=rounding_mode
            )
        else:
            D[tid, lanes] = T.fma4(
                A[tid, lanes], B[tid, lanes], C[tid, lanes], rounding_mode=rounding_mode
            )
    return D


@tilelang.jit
def vector_fma_svs(A, B, C, rounding_mode=None):
    A: T.Tensor[(128,), "float32"]
    B: T.Tensor[(128, 4), "float32"]
    C: T.Tensor[(128,), "float32"]
    D = T.empty((128, 4), "float32")
    with T.Kernel(1, threads=128):
        tid = T.get_thread_binding()
        lanes = T.Ramp(0, 1, 4)
        D[tid, lanes] = T.fma4(A[tid], B[tid, lanes], C[tid], rounding_mode=rounding_mode)
    return D


def _check_fma_rounding(result, mode):
    expected = torch.full(result.shape, _EXPECTED[mode], dtype=torch.float32)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def _fma_rounding_probe(width):
    a = torch.full((128, width), _A, dtype=torch.float32)
    b = torch.full((128, width), _B, dtype=torch.float32)
    c = torch.full((128, width), _C, dtype=torch.float32)
    ref = (a.double() * b.double() + c.double()).float()
    assert torch.all(ref == _EXPECTED["rn"])
    return a.to("musa"), b.to("musa"), c.to("musa")


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("width", [2, 4])
@pytest.mark.parametrize("mode", ["rn", "rz"])
def test_vector_fma_rounding(width, mode):
    kernel = vector_fma.compile(width=width, rounding_mode=mode)
    src = kernel.get_kernel_source()
    if mode == "rz":
        assert f"tl::fma{width}_rz(" in src, src
    else:
        assert f"tl::fma{width}_rz(" not in src, src
        assert f"tl::fma{width}(" in src, src

    result = kernel(*_fma_rounding_probe(width))
    _check_fma_rounding(result, mode)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_vector_fma_defaults_to_rn():
    kernel = vector_fma.compile(width=4)
    src = kernel.get_kernel_source()
    assert "tl::fma4_rz(" not in src, src
    assert "tl::fma4(" in src, src

    result = kernel(*_fma_rounding_probe(4))
    _check_fma_rounding(result, "rn")


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("mode", ["rn", "rz"])
def test_vector_fma_svs_rounding(mode):
    kernel = vector_fma_svs.compile(rounding_mode=mode)
    src = kernel.get_kernel_source()
    assert ("tl::fma4_rz(" in src) == (mode == "rz"), src

    a = torch.full((128,), _A, dtype=torch.float32).to("musa")
    b = torch.full((128, 4), _B, dtype=torch.float32).to("musa")
    c = torch.full((128,), _C, dtype=torch.float32).to("musa")
    result = kernel(a, b, c)
    _check_fma_rounding(result, mode)




@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("operation", ["fma2", "fma4"])
def test_packed_fma_rounding_validation(operation):
    from tvm import tirx

    width = 2 if operation == "fma2" else 4
    args = [tirx.Var(name, f"float32x{width}") for name in "abc"]
    with pytest.raises(ValueError, match="Invalid rounding mode"):
        getattr(T, operation)(*args, rounding_mode="ru")
    args = [tirx.Var(name, f"float16x{width}") for name in "abc"]
    with pytest.raises(ValueError, match="only supported for packed fp32"):
        getattr(T, operation)(*args, rounding_mode="rn")

@tilelang.jit
def vector_fma_vsv(A, B, C, rounding_mode="rn"):
    A: T.Tensor[(128, 4), "float32"]
    B: T.Tensor[(128,), "float32"]
    C: T.Tensor[(128, 4), "float32"]
    D = T.empty((128, 4), "float32")
    with T.Kernel(1, threads=128):
        tid = T.get_thread_binding()
        lanes = T.Ramp(0, 1, 4)
        D[tid, lanes] = T.fma4(
            A[tid, lanes], B[tid], C[tid, lanes], rounding_mode=rounding_mode
        )
    return D


@tilelang.jit
def vector_fma_svv(A, B, C, rounding_mode="rn"):
    A: T.Tensor[(128,), "float32"]
    B: T.Tensor[(128, 4), "float32"]
    C: T.Tensor[(128, 4), "float32"]
    D = T.empty((128, 4), "float32")
    with T.Kernel(1, threads=128):
        tid = T.get_thread_binding()
        lanes = T.Ramp(0, 1, 4)
        # SVV is normalized to VSV by T.fma4; without normalization the
        # generated tl::fma4(scalar, vector, vector) would not compile.
        D[tid, lanes] = T.fma4(
            A[tid], B[tid, lanes], C[tid, lanes], rounding_mode=rounding_mode
        )
    return D


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("mode", ["rn", "rz"])
def test_vector_fma_vsv_rounding(mode):
    kernel = vector_fma_vsv.compile(rounding_mode=mode)
    src = kernel.get_kernel_source()
    assert ("tl::fma4_rz(" in src) == (mode == "rz"), src

    a = torch.full((128, 4), _A, dtype=torch.float32).to("musa")
    b = torch.full((128,), _B, dtype=torch.float32).to("musa")
    c = torch.full((128, 4), _C, dtype=torch.float32).to("musa")
    result = kernel(a, b, c)
    _check_fma_rounding(result, mode)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("mode", ["rn", "rz"])
def test_vector_fma_svv_rounding(mode):
    kernel = vector_fma_svv.compile(rounding_mode=mode)
    src = kernel.get_kernel_source()
    assert ("tl::fma4_rz(" in src) == (mode == "rz"), src

    a = torch.full((128,), _A, dtype=torch.float32).to("musa")
    b = torch.full((128, 4), _B, dtype=torch.float32).to("musa")
    c = torch.full((128, 4), _C, dtype=torch.float32).to("musa")
    result = kernel(a, b, c)
    _check_fma_rounding(result, mode)
