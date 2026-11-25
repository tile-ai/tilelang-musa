import tilelang
import tilelang.language as T
import tilelang.testing
import torch
import pytest
from tilelang import tvm


def _rank_tme_add_one(shape):
    rank = len(shape)
    tile_shape = shape if rank <= 2 else shape[-2:]
    blocks = 1
    for extent in shape[:-2]:
        blocks *= extent

    @T.prim_func
    def kernel(A: T.Tensor(shape, T.float32), C: T.Tensor(shape, T.float32)):
        with T.Kernel(blocks, threads=128) as bx:
            shared = T.alloc_shared(tile_shape, T.float32)
            barrier = T.alloc_barrier(128)
            if rank <= 2:
                T.tma_copy(A, shared, barrier=barrier)
            elif rank == 3:
                T.tma_copy(A[bx, 0, 0], shared, barrier=barrier)
            elif rank == 4:
                T.tma_copy(A[bx // shape[1], bx % shape[1], 0, 0], shared, barrier=barrier)
            else:
                T.tma_copy(A[bx // (shape[1] * shape[2]), bx // shape[2] % shape[1], bx % shape[2], 0, 0], shared, barrier=barrier)
            T.barrier_arrive(barrier)
            T.barrier_wait(barrier, 0)
            if rank == 1:
                for i in T.Parallel(tile_shape[0]):
                    shared[i] += 1
            else:
                for i, j in T.Parallel(*tile_shape):
                    shared[i, j] += 1
            T.sync_threads()
            if rank <= 2:
                T.copy(shared, C)
            elif rank == 3:
                T.copy(shared, C[bx, 0, 0])
            elif rank == 4:
                T.copy(shared, C[bx // shape[1], bx % shape[1], 0, 0])
            else:
                T.copy(shared, C[bx // (shape[1] * shape[2]), bx // shape[2] % shape[1], bx % shape[2], 0, 0])

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("shape", [(1024,), (32, 64), (8, 16, 32), (4, 8, 8, 8), (2, 4, 8, 4, 4)], ids=["1d", "2d", "3d", "4d", "5d"])
def test_tme_rank_load_store_add_one_contract(shape):
    compiled = tilelang.compile(_rank_tme_add_one(shape), out_idx=[1], target="musa")
    source = compiled.get_kernel_source()
    assert "tl::tme_load" in source and "tl::tme_store" in source
    assert "tl::tme_store_commit()" in source and "tl::tme_store_read_wait()" in source
    a = torch.randn(shape, device="musa", dtype=torch.float32)
    torch.testing.assert_close(compiled(a).cpu(), (a + 1).cpu(), rtol=1e-6, atol=1e-6)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("stages", [2, 3])
def test_tme_explicit_store_gemm_pipeline(stages):
    from testing.musa.mp31.tme.test_mp31_tme_load import _explicit_tme_gemm

    compiled = tilelang.compile(
        _explicit_tme_gemm(stages, False, True), out_idx=[2], target="musa", pass_configs={"tl.disable_warp_specialized": True}
    )
    assert "tl::tme_store_commit()" in compiled.get_kernel_source()
    a = torch.randn((256, 1024), device="musa", dtype=torch.float16)
    b = torch.randn((1024, 256), device="musa", dtype=torch.float16)
    torch.testing.assert_close(compiled(a, b).cpu(), (a.float() @ b.float()).half().cpu(), rtol=1e-2, atol=1e-2)


def _make_tme_store(rank_shape):
    shape = tuple(rank_shape)
    starts = (0,) * len(shape)

    @T.prim_func
    def kernel(A: T.Tensor(shape, "float32"), C: T.Tensor(shape, "float32")):
        with T.Kernel(1, threads=128):
            smem = T.alloc_shared(shape, "float32")
            if len(shape) == 1:
                for i0 in T.Parallel(shape[0]):
                    smem[i0] = A[i0]
            elif len(shape) == 2:
                for i0, i1 in T.Parallel(shape[0], shape[1]):
                    smem[i0, i1] = A[i0, i1]
            elif len(shape) == 3:
                for i0, i1, i2 in T.Parallel(shape[0], shape[1], shape[2]):
                    smem[i0, i1, i2] = A[i0, i1, i2]
            elif len(shape) == 4:
                for i0, i1, i2, i3 in T.Parallel(shape[0], shape[1], shape[2], shape[3]):
                    smem[i0, i1, i2, i3] = A[i0, i1, i2, i3]
            else:
                for i0, i1, i2, i3, i4 in T.Parallel(shape[0], shape[1], shape[2], shape[3], shape[4]):
                    smem[i0, i1, i2, i3, i4] = A[i0, i1, i2, i3, i4]
            T.sync_threads()
            T.tma_copy(smem, C[starts])
            T.tma_store_wait(0)

    return kernel


@T.prim_func
def _tme_store_nonzero_outer_slice(
    A: T.Tensor((8, 16), "float32"),
    C: T.Tensor((2, 10, 8, 16), "float32"),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((2, 10, 8, 16), "float32")
        for i, j in T.Parallel(8, 16):
            smem[1, 0, i, j] = A[i, j]
        T.sync_threads()
        T.tma_copy(smem[1, 0, 0:8, 0:16], C[1, 0, 0:8, 0:16])
        T.tma_store_wait(0)


@T.prim_func
def _tme_store_singleton_aligned_regions(
    A: T.Tensor((8, 16), "float32"),
    C: T.Tensor((2, 8, 3, 16), "float32"),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((8, 16), "float32")
        for i, j in T.Parallel(8, 16):
            smem[i, j] = A[i, j]
        T.sync_threads()
        T.tma_copy(smem, C[1, 0:8, 2:3, 0:16])
        T.tma_store_wait(0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_store_ranks_codegen():
    target = tvm.target.Target({"kind": "musa", "arch": "mp_31"})
    shapes = [(128,), (8, 32), (4, 8, 32), (2, 4, 8, 32), (2, 2, 4, 8, 32)]
    for shape in shapes:
        with target:
            artifact = tilelang.lower(_make_tme_store(shape), target=target, enable_device_compile=False)
        source = artifact.kernel_source
        assert "tl::tme_store(" in source
        assert "tl::tme_store_commit()" in source
        assert "tl::tme_store_read_wait()" in source
        assert "tl_templates/musa/mp31/tme.h" in source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_store_data_consistency():
    shapes = [(128,), (8, 32), (4, 8, 32), (2, 4, 8, 32), (2, 2, 4, 8, 32)]
    for shape in shapes:
        kernel = tilelang.compile(
            _make_tme_store(shape),
            out_idx=[1],
            target={"kind": "musa", "arch": "mp_31"},
            execution_backend="tvm_ffi",
        )
        values = torch.randn(shape, dtype=torch.float32)
        result = kernel(values.to("musa"))
        torch.musa.synchronize()
        torch.testing.assert_close(result.cpu(), values)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_store_nonzero_outer_slice():
    kernel = tilelang.compile(
        _tme_store_nonzero_outer_slice,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    values = torch.randn((8, 16), dtype=torch.float32)
    result = kernel(values.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result[1, 0].cpu(), values)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_store_singleton_aligned_regions():
    kernel = tilelang.compile(
        _tme_store_singleton_aligned_regions,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    values = torch.randn((8, 16), dtype=torch.float32)
    result = kernel(values.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result[1, :, 2, :].cpu(), values)
