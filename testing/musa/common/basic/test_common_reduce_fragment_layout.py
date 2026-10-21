"""Reduction results must follow the annotated destination register mapping."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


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
