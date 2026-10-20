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
            out[idx] = T.fma2(a[idx], b[idx], c[idx])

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
                out[idx] = T.fma4(a[tx], b[idx], c[tx])
            else:
                out[idx] = T.fma4(a[idx], b[idx], c[idx])

    a, b, c = [torch.full((size,), value) for size, value in zip((ac_size, 512, ac_size), (sign * (1 + 2**-23), 1.0, sign * 3 * 2**-25))]
    compiled = tilelang.compile(kernel, out_idx=[3], target={"kind": "musa"}, execution_backend="tvm_ffi")
    actual = compiled(*[v.to("musa") for v in (a, b, c)]).cpu()
    nearest = torch.full((512,), (sign * (1 + 2**-23) + sign * 3 * 2**-25)).float()
    expected = torch.nextafter(nearest, torch.zeros_like(nearest))
    assert not torch.equal(expected, nearest)
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)
