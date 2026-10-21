"""SDK x2 local/fragment reductions, scalar fallbacks and packed batches."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


_OPS = {
    "sum": T.reduce_sum,
    "abssum": T.reduce_abssum,
    "max": T.reduce_max,
    "min": T.reduce_min,
    "absmax": T.reduce_absmax,
}


def _local(dtype, kind, extent, dim, clear):
    shape = (extent, 3) if dim == 0 else (3, extent)
    operation = _OPS[kind]

    @T.prim_func
    def kernel(A: T.Tensor((128, *shape), dtype), S: T.Tensor((128, 3), dtype), O: T.Tensor((128, 3), dtype)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            values = T.alloc_local(shape, dtype)
            result = T.alloc_local((3,), dtype)
            T.copy(A[tx, :, :], values, prefer_instruction="sync")
            if not clear:
                T.copy(S[tx, :], result, prefer_instruction="sync")
            if kind == "abssum":
                T.reduce(values, result, "abssum", dim, clear)
            else:
                operation(values, result, dim=dim, clear=clear)
            T.copy(result, O[tx, :], prefer_instruction="sync")

    return kernel, shape


def _fragment(dtype, kind, threads, batch, clear, extent=4):
    columns = threads * extent
    operation = _OPS[kind]

    @T.prim_func
    def kernel(A: T.Tensor((16, columns), dtype), S: T.Tensor((16,), dtype), O: T.Tensor((16,), dtype)):
        with T.Kernel(1, threads=threads):
            values = T.alloc_fragment((16, columns), dtype)
            result = T.alloc_fragment((16,), dtype)
            T.annotate_layout(
                {
                    values: T.Fragment((16, columns), lambda i, j: (j % threads, i * extent + j // threads)),
                    result: T.Fragment((16,), lambda i, rep: (rep, i), replicate=threads),
                }
            )
            T.copy(A, values, prefer_instruction="sync")
            if not clear:
                T.copy(S, result, prefer_instruction="sync")
            if kind == "abssum":
                T.reduce(values, result, "abssum", 1, clear, batch=batch)
            else:
                operation(values, result, dim=1, clear=clear, batch=batch)
            T.copy(result, O, prefer_instruction="sync")

    return kernel, columns


def _expected(values, seed, kind, dim, clear):
    source = values.abs() if kind in ("absmax", "abssum") else values
    if kind in ("sum", "abssum"):
        result = source.double().sum(dim).to(values.dtype)
        return result if clear else result + seed
    if kind == "min":
        result = source.amin(dim)
        return result if clear else torch.minimum(seed, result)
    result = source.amax(dim)
    return result if clear else torch.maximum(seed, result)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("kind", _OPS)
@pytest.mark.parametrize("extent", [3, 4, 8])
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("clear", [False, True])
@tilelang.testing.requires_musa
def test_packed_local_reduce(dtype, kind, extent, dim, clear):
    kernel, shape = _local(dtype, kind, extent, dim, clear)
    a = (torch.arange(128 * 3 * extent) % 5 - 2).reshape(128, *shape).to(getattr(torch, dtype))
    seed = torch.full((128, 3), 1, dtype=a.dtype)
    compiled = tilelang.compile(kernel, target="musa", out_idx=[2])
    actual = compiled(a.to("musa"), seed.to("musa"))
    torch.testing.assert_close(actual.cpu(), _expected(a, seed, kind, dim + 1, clear), rtol=0, atol=0)
    if clear and extent % 2 == 0:
        helper = {"sum": "add", "abssum": "add", "absmax": "max"}.get(kind, kind)
        assert "tl::" + helper + "2(" in compiled.get_kernel_source()


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("kind", _OPS)
@pytest.mark.parametrize("threads", [32, 128])
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("clear", [False, True])
@tilelang.testing.requires_musa
def test_packed_fragment_reduce(dtype, kind, threads, batch, clear):
    kernel, columns = _fragment(dtype, kind, threads, batch, clear)
    a = (torch.arange(16 * columns) % 3 - 1).reshape(16, columns).to(getattr(torch, dtype))
    seed = torch.full((16,), 1, dtype=a.dtype)
    compiled = tilelang.compile(kernel, target="musa", out_idx=[2])
    actual = compiled(a.to("musa"), seed.to("musa"))
    torch.testing.assert_close(actual.cpu(), _expected(a, seed, kind, 1, clear), rtol=0, atol=0)
    if batch == 4:
        assert ("_fp16x2," if dtype == "float16" else "_bf16x2,") in compiled.get_kernel_source()


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("threads", [32, 128])
@pytest.mark.parametrize("batch", [1, 4])
@tilelang.testing.requires_musa
def test_packed_sum_rounding_tree(dtype, threads, batch):
    kernel, columns = _fragment(dtype, "sum", threads, batch, True, extent=8)
    generator = torch.Generator().manual_seed(20261021)
    a = (torch.rand((16, columns), generator=generator) * 0.5 - 0.25).to(getattr(torch, dtype))
    seed = torch.zeros((16,), dtype=a.dtype)
    # Each lane accumulates even/odd owned positions separately with x2 SDK
    # addition, collapses the pair, then follows the existing XOR butterfly.
    owned = a.reshape(16, 8, threads)
    even, odd = torch.zeros((16, threads), dtype=a.dtype), torch.zeros((16, threads), dtype=a.dtype)
    for i in range(4):
        even = (even.double() + owned[:, i * 2].double()).to(a.dtype)
        odd = (odd.double() + owned[:, i * 2 + 1].double()).to(a.dtype)
    expected = (even.double() + odd.double()).to(a.dtype)
    offset = threads // 2
    while offset:
        expected = (expected.double() + expected[:, torch.arange(threads) ^ offset].double()).to(a.dtype)
        offset //= 2
    compiled = tilelang.compile(kernel, target="musa", out_idx=[2])
    actual = compiled(a.to("musa"), seed.to("musa"))
    torch.testing.assert_close(actual.cpu().view(torch.int16), expected[:, 0].contiguous().view(torch.int16), rtol=0, atol=0)
