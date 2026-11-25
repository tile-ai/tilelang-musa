"""Reduction results must follow the annotated destination register mapping."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


@tilelang.testing.requires_musa
def test_bfloat16_noncontiguous_reshape_absmax():
    hidden = 2560

    @T.prim_func
    def program(src: T.Tensor((64, hidden), T.bfloat16), out: T.Tensor((64,), T.float32)):
        with T.Kernel(64, threads=128) as row:
            fragment = T.alloc_fragment((1, hidden), T.bfloat16)
            result = T.alloc_fragment((1, 1), T.bfloat16)
            T.annotate_layout(
                {
                    fragment: T.Fragment(
                        (1, hidden),
                        lambda i, j: (
                            (i * hidden + j) // 4 % 128,
                            (i * hidden + j) // 512 * 4 + (i * hidden + j) % 4,
                        ),
                    ),
                }
            )
            T.copy(src[row, 0], fragment, disable_tma=True)
            reshaped = T.reshape(fragment, (1, 1, hidden))
            T.reduce_absmax(reshaped, result, dim=2)
            if T.get_thread_binding() == 0:
                out[row] = T.cast(result[0, 0], T.float32)

    kernel = tilelang.compile(program, target="musa", execution_backend="tvm_ffi", out_idx=[1])
    values = torch.zeros((64, hidden), dtype=torch.bfloat16)
    values[:, 512] = -10
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), values.abs().amax(1).float(), atol=0, rtol=0)


def _kernel(kind, dtype, layout, clear, threads, batch, nan_propagate=False):
    def destination(i, rep):
        if layout == "reverse":
            return rep, 3 - i
        if layout == "shifted":
            return rep, i + 1
        if layout in ("output_gaps", "combined"):
            return rep, 2 * i + 1
        return rep, i

    def source(i, j):
        return j % threads, i * (9 if layout in ("source_gaps", "combined") else 8) + j // threads

    @T.prim_func
    def kernel(A: T.Tensor((4, threads * 8), dtype), S: T.Tensor((4,), dtype), O: T.Tensor((4,), dtype)):
        with T.Kernel(1, threads=threads):
            values = T.alloc_fragment((4, threads * 8), dtype)
            result = T.alloc_fragment((4,), dtype)
            T.annotate_layout(
                {
                    values: T.Fragment(values.shape, source),
                    result: T.Fragment(result.shape, destination, replicate=threads),
                }
            )
            T.copy(A, values, prefer_instruction="sync")
            if not clear:
                T.copy(S, result, prefer_instruction="sync")
            T.reduce(values, result, kind, 1, clear, batch=batch, annotations={"nan_propagate": nan_propagate})
            T.copy(result, O, prefer_instruction="sync")

    return kernel


_CASES = [
    ("sum", "float32", 32, 1),
    ("sum", "float32", 32, 2),
    ("sum", "float32", 128, 2),
    ("max", "float32", 32, 1),
    ("min", "float32", 128, 1),
    ("sum", "float16", 32, 1),
    ("max", "bfloat16", 32, 2),
    ("sum", "int32", 32, 2),
    ("bitand", "int32", 32, 1),
    ("bitor", "int32", 32, 2),
    ("bitxor", "int32", 128, 1),
]


@pytest.mark.parametrize("kind,dtype,threads,batch", _CASES)
@pytest.mark.parametrize("layout", ["contiguous", "reverse", "shifted", "output_gaps", "source_gaps", "combined"])
@pytest.mark.parametrize("clear", [False, True])
@tilelang.testing.requires_musa
def test_reduce_destination_register_layout(kind, dtype, threads, batch, layout, clear):
    compiled = tilelang.compile(
        _kernel(kind, dtype, layout, clear, threads, batch),
        target="musa",
        execution_backend="tvm_ffi",
        out_idx=[2],
        pass_configs={"tl.enable_reduce_burst": False},
    )
    torch_dtype = getattr(torch, dtype)
    values = torch.tensor([1, -2, 3, -4], dtype=torch_dtype)[:, None].expand(4, threads * 8).contiguous()
    seed = torch.tensor([4, 8, 12, 16], dtype=torch_dtype)
    if kind == "bitxor":
        values.zero_()
        values[:, -1] = torch.tensor([1, 2, 4, 8], dtype=torch_dtype)
    if kind == "sum":
        expected = values.sum(dim=1).to(torch_dtype)
        if not clear:
            expected = expected + seed
    elif kind == "max":
        expected = values.max(dim=1).values
        if not clear:
            expected = torch.maximum(expected, seed)
    elif kind == "min":
        expected = values.min(dim=1).values
        if not clear:
            expected = torch.minimum(expected, seed)
    else:
        operation = {"bitand": torch.bitwise_and, "bitor": torch.bitwise_or, "bitxor": torch.bitwise_xor}[kind]
        expected = values[:, 0] if kind != "bitxor" else values[:, -1]
        if not clear:
            expected = operation(expected, seed)
    actual = compiled(values.to("musa"), seed.to("musa")).cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("count", [128, 130])
@pytest.mark.parametrize("stride,offset", [(1, 1), (2, 0), (2, 1)])
@tilelang.testing.requires_musa
def test_padded_parallel_layout_executes_each_point_once(count, stride, offset):
    layout = T.Fragment((count,), lambda i: (i % 32, (i // 32) * stride + offset))

    @T.prim_func
    def kernel(C: T.Tensor((count,), "int32")):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(count, loop_layout=layout):
                T.atomic_add(C[i], 1)

    compiled = tilelang.compile(kernel, target="musa", execution_backend="tvm_ffi")
    counts = torch.zeros(count, device="musa", dtype=torch.int32)
    compiled(counts)
    torch.testing.assert_close(counts.cpu(), torch.ones(count, dtype=torch.int32), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("kind", ["max", "min", "absmax"])
@pytest.mark.parametrize("layout", ["reverse", "combined"])
@tilelang.testing.requires_musa
def test_reduce_padded_layout_preserves_nan_propagation(dtype, kind, layout):
    compiled = tilelang.compile(
        _kernel(kind, dtype, layout, True, 32, 1, nan_propagate=True),
        target="musa",
        execution_backend="tvm_ffi",
        out_idx=[2],
        pass_configs={"tl.enable_reduce_burst": False},
    )
    values = torch.arange(1024).reshape(4, 256).remainder(17).sub(8).to(getattr(torch, dtype))
    values *= torch.arange(1, 5, dtype=values.dtype)[:, None]
    values[1, 0], values[2, -1] = float("nan"), float("nan")
    seed = torch.zeros(4, dtype=values.dtype)
    reduced = values.abs() if kind == "absmax" else values
    expected = reduced.amin(dim=1) if kind == "min" else reduced.amax(dim=1)
    actual = compiled(values.to("musa"), seed.to("musa")).cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("kind", ["sum", "max"])
@pytest.mark.parametrize("layout", ["reverse", "combined"])
@tilelang.testing.requires_musa
def test_reduce_padded_layout_with_burst_enabled(kind, layout):
    compiled = tilelang.compile(
        _kernel(kind, "float32", layout, True, 32, 1),
        target="musa",
        execution_backend="tvm_ffi",
        out_idx=[2],
        pass_configs={"tl.enable_reduce_burst": True},
    )
    values = torch.arange(1024, dtype=torch.float32).reshape(4, 256)
    seed = torch.zeros(4)
    expected = values.sum(dim=1) if kind == "sum" else values.amax(dim=1)
    actual = compiled(values.to("musa"), seed.to("musa")).cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_reduce_rank_three_fragment_consumed_by_division():
    @tilelang.jit(target="musa")
    def main(M: int, N: int):
        with T.Kernel():
            tmp1 = T.alloc_fragment((N, M), T.float32)
            tmp2 = T.alloc_fragment((N, M), T.float32)
            tmp3 = T.alloc_fragment((N, M, M), T.float32)
            for i, j, k in T.Parallel(N, M, M):
                tmp3[i, j, k] = 1
            T.reduce_sum(tmp3, tmp2, dim=1)
            for i, k in T.Parallel(N, M):
                tmp2[i, k] /= tmp1[i, k]

    compiled = main.compile(M=4, N=32)
    assert "tmp2[(((int)threadIdx.x) & 3)]" not in compiled.get_kernel_source()


@tilelang.testing.requires_musa
def test_reduce_two_rows_single_warp_eager():
    @tilelang.jit(target="musa")
    def main(A):
        M, N = T.const("M N")
        A: T.Tensor((M, N), T.float32)
        B = T.empty((M,), T.float32)
        with T.Kernel(1, threads=32):
            a = T.alloc_fragment((M, N), T.float32)
            b = T.alloc_fragment((M,), T.float32)
            T.copy(A, a)
            T.reduce_sum(a, b, dim=1)
            T.copy(b, B)
        return B

    compiled = main.compile(M=2, N=128)
    a = torch.randn((2, 128), device="musa")
    torch.testing.assert_close(compiled(a), a.sum(dim=1), atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_musa
def test_reduce_dead_single_row_fragment_compiles():
    @tilelang.jit(target="musa")
    def main(A):
        N = T.const("N")
        A: T.Tensor((1, N), T.float32)
        with T.Kernel(1, threads=32):
            a = T.alloc_fragment((1, N), T.float32)
            b = T.alloc_fragment((1,), T.float32)
            T.copy(A, a)
            T.reduce_sum(a, b, dim=1)

    assert main.compile(N=128).get_kernel_source()


@tilelang.testing.requires_musa
def test_reduce_scalar_fragment_compiles():
    @tilelang.jit(target="musa")
    def main():
        with T.Kernel():
            a = T.alloc_fragment((1,), T.float32)
            b = T.alloc_fragment((1,), T.float32)
            a[0] = 1
            T.reduce_sum(a, b)
            b[0]

    assert main.compile().get_kernel_source()


@tilelang.testing.requires_musa
def test_reduce_max_then_copy_row_layout_compiles():
    @tilelang.jit(target="musa")
    def main():
        with T.Kernel(threads=32):
            a = T.alloc_fragment((1, 32), T.float16)
            b = T.alloc_fragment((32,), T.float32)
            c = T.alloc_fragment((32,), T.float32)
            maximum = T.alloc_fragment((32,), T.float32)
            T.reduce_max(a, maximum, dim=0)
            T.copy(a[0, :], b)
            for i in T.Parallel(32):
                c[i] += b[i] - maximum[i]

    assert main.compile().get_kernel_source()
