"""Compact reshape views must retain ordinary MP31 GEMM selection."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.layout import make_sqmma_swizzled_layout


def _reshape_gemm(dtype, rank, implementation, iterations, num_stages=2, reshape_a=True, k_tail=0):
    m, n, bk, threads = {
        "sqmma": (64, 128, 64, 128),
        "wmma": (32, 32, 32, 128),
        "fma": (13, 19, 17, 64),
    }[implementation]
    if implementation == "sqmma" and num_stages > 2:
        m, n = 32, 64
    k = bk * iterations - k_tail
    a_shape = (1,) * (rank - 2) + (m, bk) if reshape_a else (m, bk)
    b_shape = (1,) * (rank - 3) + (bk, 1, n) if rank > 2 else (bk, n)

    @T.prim_func
    def kernel(A: T.Tensor((m, k), dtype), B: T.Tensor((1, k, 1, n), dtype), C: T.Tensor((m, n), dtype)):
        with T.Kernel(1, threads=threads):
            a_shared = T.alloc_shared(a_shape, dtype)
            b_shared = T.alloc_shared(b_shape, dtype)
            a_matrix = T.reshape(a_shared, (m, bk)) if reshape_a else a_shared
            b_matrix = T.reshape(b_shared, (bk, n))
            c = T.alloc_fragment((m, n), "float32")
            T.clear(c)
            for step in T.Pipelined(iterations, num_stages=num_stages):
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


def _check_reshape_gemm(dtype, rank, implementation, iterations, num_stages=2, reshape_a=True, k_tail=0):
    kernel, configs, (m, n, k) = _reshape_gemm(dtype, rank, implementation, iterations, num_stages, reshape_a, k_tail)
    compiled = tilelang.compile(kernel, out_idx=[2], target="musa", pass_configs=configs)
    source = compiled.get_kernel_source()
    assert ("tl::sqmma_ss<" in source) == (implementation == "sqmma")
    assert ("tl::wmma_rr<" in source) == (implementation == "wmma")
    _check_gemm_result(compiled, dtype, m, n, k)
    return source


def _check_gemm_result(compiled, dtype, m, n, k, repeats=1):
    # Small integer inputs give an exactly representable reference in both
    # output dtypes, so a layout or pipeline error cannot hide in a tolerance.
    generator = torch.Generator().manual_seed(96126)
    a = torch.randint(-1, 2, (m, k), generator=generator).to(getattr(torch, dtype))
    b = torch.randint(-1, 2, (k, n), generator=generator).to(getattr(torch, dtype))
    expected = ((a.float() @ b.float()) * repeats).to(a.dtype)
    actual = compiled(a.to("musa"), b.reshape(1, k, 1, n).to("musa"))
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("rank", [2, 4])
@pytest.mark.parametrize("implementation", ["sqmma", "wmma", "fma"])
def test_compact_shared_reshape_gemm(dtype, rank, implementation):
    _check_reshape_gemm(dtype, rank, implementation, 1)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("rank", [2, 3, 4, 5])
@pytest.mark.parametrize("iterations,num_stages", [(5, 2), (60, 2), (7, 3), (9, 4), (7, 1)])
@pytest.mark.parametrize("reshape_a", [False, True])
def test_compact_shared_reshape_pipeline(dtype, rank, iterations, num_stages, reshape_a):
    source = _check_reshape_gemm(dtype, rank, "sqmma", iterations, num_stages, reshape_a)
    # Keep the TME producer/consumer pipeline: serial fallback would conceal
    # missing stage offsets on views that share an allocation.
    assert "__launch_bounds__(256," in source
    assert "tl::tme_load" in source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("num_stages", [2, 3])
def test_shared_reshape_pipeline_partial_k(dtype, num_stages):
    # The last TME load must zero-fill its K tail instead of retaining data
    # from the preceding iteration that used the same physical stage.
    source = _check_reshape_gemm(dtype, 4, "sqmma", 7, num_stages, k_tail=13)
    assert "__launch_bounds__(256," in source
    assert "tl::tme_load" in source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("num_stages", [1, 2, 3])
@pytest.mark.parametrize(
    "view_kind", ["chained", "inside_loop", "write_view", "two_views", "annotated_root", "annotated_view", "explicit_alias", "view"]
)
def test_shared_pipeline_view_uses(dtype, num_stages, view_kind):
    m, n, bk, iterations = 32, 64, 64, 7
    k = bk * iterations

    @T.prim_func
    def kernel(A: T.Tensor((m, k), dtype), B: T.Tensor((1, k, 1, n), dtype), C: T.Tensor((m, n), dtype)):
        with T.Kernel(1, threads=128):
            a_shared = T.alloc_shared((m, bk), dtype)
            b_shared = T.alloc_shared((1, 1, bk, n), dtype)
            b_matrix = T.reshape(b_shared, (bk, n))
            if view_kind == "chained":
                b_intermediate = T.reshape(b_shared, (1, bk, n))
                b_matrix = T.reshape(b_intermediate, (bk, n))
            if view_kind == "explicit_alias":
                b_matrix = T.alias_buffer(b_shared, (bk, n))
            if view_kind == "view":
                b_matrix = T.view(b_shared, shape=(bk, n))
            if view_kind == "two_views":
                b_second = T.reshape(b_shared, (bk, n))
            if view_kind == "annotated_root":
                T.annotate_layout({b_shared: make_sqmma_swizzled_layout(b_shared, k_major=False)})
            if view_kind == "annotated_view":
                T.annotate_layout({b_matrix: make_sqmma_swizzled_layout(b_matrix, k_major=False)})
            c = T.alloc_fragment((m, n), "float32")
            T.clear(c)
            for step in T.Pipelined(iterations, num_stages=num_stages):
                if view_kind == "inside_loop":
                    b_matrix = T.reshape(b_shared, (bk, n))
                T.copy(A[:, step * bk : (step + 1) * bk], a_shared)
                if view_kind == "write_view":
                    T.copy(B[0, step * bk : (step + 1) * bk, 0, :], b_matrix)
                    T.gemm(a_shared, b_shared, c)
                else:
                    T.copy(B[0, step * bk : (step + 1) * bk, 0, :], b_shared)
                    T.gemm(a_shared, b_matrix, c)
                if view_kind == "two_views":
                    T.gemm(a_shared, b_second, c)
            T.copy(c, C)

    compiled = tilelang.compile(kernel, out_idx=[2], target="musa")
    source = compiled.get_kernel_source()
    assert "tl::sqmma_ss<" in source
    assert "__launch_bounds__(256," in source
    assert "tl::tme_load" in source
    _check_gemm_result(compiled, dtype, m, n, k, repeats=2 if view_kind == "two_views" else 1)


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
