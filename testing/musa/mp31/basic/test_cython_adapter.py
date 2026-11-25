"""MP31 native instructions through the MUSA Cython host launcher."""

import math

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from testing.musa.mp31.tme.test_mp31_tme_im2col import _make_all_taps_kernel, _reference
from testing.musa.mp31.tme.test_mp31_tme_load import _make_tme_load_copy
from testing.musa.mp31.tme.test_mp31_tme_store import _make_tme_store
from testing.musa.mp31.tme.test_mp31_tme_warp_specialization import _warp_specialized_copy, _warp_specialized_gemm
from testing.musa.mp31.sqmma.test_mp31_sqmma import matmul
from testing.musa.mp31.wmma.test_mp31_wmma_shared import _kernel as _wmma_kernel


def _compile(program, out_idx):
    return tilelang.compile(program, target={"kind": "musa", "arch": "mp_31"}, execution_backend="cython", out_idx=out_idx)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize("shape", [(128,), (8, 32), (4, 8, 32), (2, 4, 8, 32), (2, 2, 4, 8, 32)])
def test_cython_tme_ranks(shape, store):
    program = _make_tme_store(shape) if store else _make_tme_load_copy(shape)
    kernel = _compile(program, 1)
    values = torch.arange(math.prod(shape), dtype=torch.float32, device="musa").reshape(shape)
    assert torch.equal(kernel(values), values)
    # Dense regions use bulk TME even when the logical tensor has more axes.
    assert "tl::cython::descriptor(" not in kernel.adapter.host_kernel_source
    assert ("tl::tme_store(" if store else "tl::tme_load(") in kernel.get_kernel_source()


def _make_tme_tensor_region(shape, store):
    wide_shape = (*shape[:-1], shape[-1] * 2)
    source_shape = shape if store else wide_shape
    destination_shape = wide_shape if store else shape
    starts = (0,) * len(shape)

    @T.prim_func
    def kernel(A: T.Tensor(source_shape, T.float32), C: T.Tensor(destination_shape, T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared(shape, T.float32)
            if store:
                T.copy(A, shared, prefer_instruction="sync")
                T.sync_threads()
                T.tma_copy(shared, C[starts])
                T.tma_store_wait(0)
            else:
                barrier = T.alloc_barrier(128)
                T.tma_copy(A[starts], shared, barrier=barrier)
                T.barrier_arrive(barrier)
                T.barrier_wait(barrier, 0)
                T.sync_threads()
                T.copy(shared, C, prefer_instruction="sync")

    return kernel, source_shape, destination_shape


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize("shape", [(8, 32), (4, 8, 32), (2, 4, 8, 32), (2, 2, 4, 8, 32)])
def test_cython_tme_tensor_regions(shape, store):
    program, source_shape, destination_shape = _make_tme_tensor_region(shape, store)
    kernel = _compile(program, [])
    values = torch.arange(math.prod(source_shape), dtype=torch.float32).reshape(source_shape)
    destination = torch.full(destination_shape, -17.0, dtype=torch.float32, device="musa")
    kernel(values.to("musa"), destination)
    if store:
        expected = torch.full(destination_shape, -17.0, dtype=torch.float32)
        expected[..., : shape[-1]] = values
    else:
        expected = values[..., : shape[-1]]
    torch.testing.assert_close(destination.cpu(), expected, rtol=0, atol=0)
    # The gaps between rows require a tensor descriptor rather than bulk TME.
    assert "tl::cython::descriptor(" in kernel.adapter.host_kernel_source
    assert ("tl::tme_store(" if store else "tl::tme_load(") in kernel.get_kernel_source()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "int8", "float8_e4m3fn"])
def test_cython_sqmma(dtype):
    integral = dtype == "int8"
    out_dtype = "int32" if integral else "float32"
    program = matmul(64, 64, 128, 64, 64, 64, 128, dtype, out_dtype, out_dtype)
    kernel = _compile(program, 2)
    a = ((torch.arange(64 * 128).reshape(64, 128) % 5) - 2).to(getattr(torch, dtype))
    b = ((torch.arange(64 * 128).reshape(64, 128) % 3) - 1).to(getattr(torch, dtype))
    actual = kernel(a.to("musa"), b.to("musa")).cpu()
    expected = (a.float() @ b.float().T).to(getattr(torch, out_dtype))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("gemm", [False, True])
def test_cython_warp_specialization(gemm):
    if gemm:
        kernel = _compile(_warp_specialized_gemm, 2)
        a = torch.ones((128, 128), dtype=torch.float16, device="musa")
        b = torch.ones_like(a)
        expected = torch.full((128, 128), 128, dtype=torch.float32, device="musa")
        assert torch.equal(kernel(a, b), expected)
    else:
        kernel = _compile(_warp_specialized_copy, 1)
        values = torch.arange(512, dtype=torch.float32, device="musa").reshape(4, 128)
        assert torch.equal(kernel(values), values)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_cython_im2col():
    program = _make_all_taps_kernel(input_size=4, channels=8, kernel_size=3, stride=1, dilation=1, padding=1, dtype="float32")
    kernel = _compile(program, 1)
    values = torch.arange(4 * 4 * 8, dtype=torch.float32).reshape(1, 4, 4, 8)
    actual = kernel(values.to("musa")).cpu()
    torch.testing.assert_close(actual, _reference(values, 3, 1, 1, 1), rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "int8", "float8_e4m3fn"])
def test_cython_wmma(dtype):
    kernel = _compile(_wmma_kernel(dtype, dtype), 2)
    a = torch.ones((16, 32), dtype=getattr(torch, dtype), device="musa")
    b = torch.ones((32, 16), dtype=getattr(torch, dtype), device="musa")
    assert torch.equal(kernel(a, b).float(), torch.full((16, 16), 32.0, device="musa"))
