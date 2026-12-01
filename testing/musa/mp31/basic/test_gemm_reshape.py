"""Compact reshape views must retain ordinary MP31 GEMM selection."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


def _reshape_gemm(dtype, rank, implementation, iterations):
    m, n, bk, threads = {
        "sqmma": (64, 128, 64, 128),
        "wmma": (32, 32, 32, 128),
        "fma": (13, 19, 17, 64),
    }[implementation]
    k = bk * iterations
    a_shape = (1, 1, m, bk) if rank == 4 else (m, bk)
    b_shape = (1, bk, 1, n) if rank == 4 else (bk, n)

    @T.prim_func
    def kernel(A: T.Tensor((m, k), dtype), B: T.Tensor((1, k, 1, n), dtype), C: T.Tensor((m, n), dtype)):
        with T.Kernel(1, threads=threads):
            a_shared = T.alloc_shared(a_shape, dtype)
            b_shared = T.alloc_shared(b_shape, dtype)
            a_matrix = T.reshape(a_shared, (m, bk))
            b_matrix = T.reshape(b_shared, (bk, n))
            c = T.alloc_fragment((m, n), "float32")
            T.clear(c)
            for step in T.Pipelined(iterations, num_stages=2):
                T.copy(A[:, step * bk : (step + 1) * bk], a_shared)
                T.copy(B[0, step * bk : (step + 1) * bk, 0, :], b_shared)
                T.gemm(a_matrix, b_matrix, c)
            T.copy(c, C)

    configs = {
        "sqmma": {},
        "wmma": {"tl.disable_sqmma": True},
        "fma": {"tl.disable_sqmma": True, "tl.disable_wmma": True},
    }[implementation]
    return kernel, configs, (m, n, k)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("rank", [2, 4])
@pytest.mark.parametrize("implementation", ["sqmma", "wmma", "fma"])
def test_compact_shared_reshape_gemm(dtype, rank, implementation):
    kernel, configs, (m, n, k) = _reshape_gemm(dtype, rank, implementation, 1)
    compiled = tilelang.compile(kernel, out_idx=[2], target="musa", pass_configs=configs)
    source = compiled.get_kernel_source()
    assert ("tl::sqmma_ss<" in source) == (implementation == "sqmma")
    assert ("tl::wmma_rr<" in source) == (implementation == "wmma")
    # Small integer inputs give an exactly representable reference in both
    # output dtypes, so a layout or pipeline error cannot hide in a tolerance.
    generator = torch.Generator().manual_seed(96126)
    a = torch.randint(-1, 2, (m, k), generator=generator).to(getattr(torch, dtype))
    b = torch.randint(-1, 2, (k, n), generator=generator).to(getattr(torch, dtype))
    expected = (a.float() @ b.float()).to(a.dtype)
    actual = compiled(a.to("musa"), b.reshape(1, k, 1, n).to("musa"))
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("strides", [(136, 1), (256, 2)])
def test_noncompact_ordinary_view_is_not_selected(strides):
    @T.prim_func
    def kernel(C: T.Tensor((64, 128), "float32")):
        with T.Kernel(1, threads=128):
            a = T.alloc_shared((64, 64), "bfloat16")
            storage = T.alloc_shared((64, 256), "bfloat16")
            b = T.StridedTensor((64, 128), strides, "bfloat16", data=storage.data, scope="shared.dyn")
            c = T.alloc_fragment((64, 128), "float32")
            T.clear(a)
            T.clear(storage)
            T.gemm(a, b, c, clear_accum=True)
            T.copy(c, C)

    with pytest.raises(Exception, match="no applicable SQMMA, WMMA or shared/shared FMA implementation"):
        tilelang.compile(kernel, out_idx=[0], target="musa")
