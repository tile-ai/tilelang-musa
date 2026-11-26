import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("eviction,encoding", [("evict_normal", 2), ("evict_first", 1), ("evict_last", 3)])
def test_copy_legacy_eviction_policy_maps_to_tme_cache(eviction, encoding):
    @T.prim_func
    def kernel(A: T.Tensor((128, 32), T.float32), B: T.Tensor((128, 32), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128, 32), T.float32)
            T.copy(A, shared, prefer_instruction="tma", eviction_policy=eviction)
            T.copy(shared, B, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    source = compiled.get_kernel_source()
    if encoding == 2:
        assert "tl::tme_load(" in source
    else:
        policy = "CACHE_ONCE" if encoding == 1 else "CACHE_PERSIST"
        assert f"tl::tme_load<tl::CacheHint::{policy}, tl::CacheHint::{policy}>" in source
    values = torch.randn((128, 32), dtype=torch.float32, device="musa")
    torch.testing.assert_close(compiled(values), values, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("per_warp", [False, True])
def test_explicit_tme_leader_scope_contract(per_warp):
    rows = 32 if per_warp else 256
    output_rows = 32 if per_warp else 1

    @T.prim_func
    def kernel(A: T.Tensor((rows, 1024), T.float32), C: T.Tensor((output_rows,), T.float32)):
        with T.Kernel(4 if per_warp else 1, threads=256) as bx:
            tx = T.get_thread_binding()
            if per_warp:
                warp = tx // 32
                shared = T.alloc_shared((8, 1024), T.float32)
                barriers = T.alloc_barrier([32] * 8)
                T.tma_copy(A[bx * 8 + warp, 0:1024], shared[warp, 0:1024], barrier=barriers[warp], leader_scope_threads=32)
                T.barrier_arrive(barriers[warp])
                T.barrier_wait(barriers[warp], 0)
                if tx % 32 == 0:
                    C[bx * 8 + warp] = shared[warp, 0]
            else:
                shared = T.alloc_shared((1, 1024), T.float32)
                barrier = T.alloc_barrier([256])
                T.tma_copy(A[bx, 0:1024], shared[0, 0:1024], barrier=barrier)
                T.barrier_arrive(barrier)
                T.barrier_wait(barrier, 0)
                if tx == 0:
                    C[bx] = shared[0, 0]

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    source = compiled.get_kernel_source()
    if per_warp:
        assert "tl_shuffle_elect<32>()" in source
    else:
        assert "tl_shuffle_elect<256>()" not in source
        assert "if (((int)threadIdx.x) == 0)" in source
    a = torch.randn((rows, 1024), device="musa", dtype=torch.float32)
    torch.testing.assert_close(compiled(a).cpu(), a[:output_rows, 0].cpu(), rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_preferred_tme_load_has_compiler_managed_wait():
    @T.prim_func
    def kernel(A: T.Tensor((128, 32), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128, 32), T.float32)
            T.copy(A, shared, prefer_instruction="tma")

    source = tilelang.lower(kernel, target="musa", enable_device_compile=False).kernel_source
    assert "tl::tme_load" in source
    assert "16384" in source
    assert "tl::tme_barrier_add_trans" in source and "tl::tme_barrier_wait" in source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_auto_tme_store_tiled_contract():
    @T.prim_func
    def kernel(A: T.Tensor((256, 256), T.float16), C: T.Tensor((256, 256), T.float16)):
        with T.Kernel(2, 2, threads=128) as (bx, by):
            shared = T.alloc_shared((128, 128), T.float16)
            T.copy(A[by * 128, bx * 128], shared)
            T.copy(shared, C[by * 128, bx * 128])

    compiled = tilelang.compile(kernel, out_idx=[1], target="musa", pass_configs={"tl.disable_warp_specialized": True})
    source = compiled.get_kernel_source()
    assert "tl::tme_store" in source
    assert "tl::tme_store_commit()" in source and "tl::tme_store_read_wait()" in source
    a = torch.randn((256, 256), device="musa", dtype=torch.float16)
    torch.testing.assert_close(compiled(a).cpu(), a.cpu(), rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_auto_tme_store_full_shape_is_pointer_based():
    @T.prim_func
    def kernel(C: T.Tensor((128, 128), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128, 128), T.float32)
            # The original graph left shared memory uninitialized and was
            # compile-only. Initialize it and add exact numerical coverage.
            T.clear(shared)
            T.copy(shared, C)

    compiled = tilelang.compile(kernel, out_idx=[0], target="musa", pass_configs={"tl.disable_warp_specialized": True})
    source = compiled.get_kernel_source()
    assert "tl::tme_store" in source
    assert "MUtensorDescriptor" not in source and "CUtensorMap" not in source
    assert torch.count_nonzero(compiled().cpu()).item() == 0


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_tme_store_wait_rejects_read_false():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=128):
            T.tma_store_wait(read=False)

    with pytest.raises(Exception, match="TME store wait only supports read=True"):
        tilelang.lower(kernel, target="musa", enable_device_compile=False)


@T.prim_func
def _copy_select_tme_load(
    src: T.Tensor((128,), T.float32),
    dst: T.Tensor((128,), T.float32),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((128,), T.float32)
        T.copy(src, smem, prefer_instruction="tma")
        T.copy(smem, dst)


@T.prim_func
def _copy_select_tme_store(
    src: T.Tensor((128,), T.float32),
    dst: T.Tensor((128,), T.float32),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((128,), T.float32)
        T.copy(src, smem)
        T.copy(smem, dst, prefer_instruction="tma")


@T.prim_func
def _copy_auto_tme_store(
    src: T.Tensor((128,), T.float32),
    dst: T.Tensor((128,), T.float32),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((128,), T.float32)
        T.copy(src, smem)
        T.copy(smem, dst)


@T.prim_func
def _copy_auto_tme_store_singleton_aligned_regions(
    src: T.Tensor((8, 16), T.float32),
    dst: T.Tensor((2, 8, 3, 16), T.float32),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((8, 16), T.float32)
        T.copy(src, smem)
        T.copy(smem, dst[1, 0:8, 2:3, 0:16])


@T.prim_func
def _copy_disable_tme_store(
    src: T.Tensor((128,), T.float32),
    dst: T.Tensor((128,), T.float32),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((128,), T.float32)
        T.copy(src, smem)
        T.copy(smem, dst, disable_tma=True)


@T.prim_func
def _copy_prefer_sync_store(
    src: T.Tensor((128,), T.float32),
    dst: T.Tensor((128,), T.float32),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((128,), T.float32)
        T.copy(src, smem)
        T.copy(smem, dst, prefer_instruction="sync")


@T.prim_func
def _copy_invalid_preference(
    src: T.Tensor((128,), T.float32),
    dst: T.Tensor((128,), T.float32),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((128,), T.float32)
        T.copy(src, smem)
        T.copy(smem, dst, prefer_instruction="invalid")


def _lower(func):
    target = tvm.target.Target({"kind": "musa", "arch": "mp_31"})
    with target:
        return tilelang.lower(func, target=target, enable_device_compile=False)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("direction", ["load", "store"])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_mp31_tme_static_shared_alignment(direction, explicit, dtype):
    @T.prim_func
    def program(src: T.Tensor((1024,), dtype), dst: T.Tensor((1024,), dtype)):
        with T.Kernel(1, threads=32):
            first = T.alloc_shared((1024,), dtype, scope="shared")
            second = T.alloc_shared((1024,), dtype, scope="shared")
            if direction == "load":
                if explicit:
                    barrier = T.alloc_barrier(32)
                    T.tma_copy(src, first, barrier=barrier)
                    T.barrier_arrive(barrier)
                    T.barrier_wait(barrier, 0)
                else:
                    T.copy(src, first, prefer_instruction="tma")
                T.copy(first, second, prefer_instruction="sync")
                T.copy(second, dst, prefer_instruction="sync")
            else:
                T.copy(src, first, prefer_instruction="sync")
                T.copy(first, second, prefer_instruction="sync")
                if explicit:
                    T.tma_copy(second, dst)
                    T.tma_store_wait()
                else:
                    T.copy(second, dst)

    kernel = tilelang.compile(program, target="musa", out_idx=[1])
    source = kernel.get_kernel_source()
    assert f"tl::tme_{direction}(" in source
    assert "__shared__ __align__(16)" in source
    values = torch.arange(1024, dtype=torch.float32).to(getattr(torch, dtype))
    assert torch.equal(kernel(values.to("musa")).cpu(), values)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_copy_select_tme_load_codegen_and_runtime():
    artifact = _lower(_copy_select_tme_load)
    source = artifact.kernel_source
    assert "tl::tme_load(" in source
    assert "tl::tme_barrier_arrive(" in source
    assert "tl::tme_barrier_wait(" in source

    kernel = tilelang.compile(
        _copy_select_tme_load,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    src = torch.arange(128, dtype=torch.float32)
    dst = kernel(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(dst.cpu(), src, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_copy_select_tme_store_codegen_and_runtime():
    artifact = _lower(_copy_select_tme_store)
    source = artifact.kernel_source
    assert "tl::tme_store(" in source
    assert "tl::tme_store_commit()" in source
    assert "tl::tme_store_read_wait()" in source

    kernel = tilelang.compile(
        _copy_select_tme_store,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    src = torch.arange(128, dtype=torch.float32)
    dst = kernel(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(dst.cpu(), src, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_copy_auto_tme_store_codegen_and_runtime():
    artifact = _lower(_copy_auto_tme_store)
    assert "tl::tme_store(" in artifact.kernel_source

    kernel = tilelang.compile(
        _copy_auto_tme_store,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    src = torch.arange(128, dtype=torch.float32)
    dst = kernel(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(dst.cpu(), src, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_copy_auto_tme_store_singleton_aligned_regions():
    artifact = _lower(_copy_auto_tme_store_singleton_aligned_regions)
    assert "tl::tme_store(" in artifact.kernel_source

    kernel = tilelang.compile(
        _copy_auto_tme_store_singleton_aligned_regions,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    src = torch.arange(8 * 16, dtype=torch.float32).reshape(8, 16)
    dst = kernel(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(dst[1, :, 2, :].cpu(), src, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_copy_disable_tma_forces_simt():
    artifact = _lower(_copy_disable_tme_store)
    assert "tl::tme_store(" not in artifact.kernel_source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_copy_prefer_sync_forces_simt():
    artifact = _lower(_copy_prefer_sync_store)
    assert "tl::tme_store(" not in artifact.kernel_source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_copy_rejects_unknown_preference():
    with pytest.raises(tvm.TVMError, match="Unknown copy prefer_instruction"):
        _lower(_copy_invalid_preference)
