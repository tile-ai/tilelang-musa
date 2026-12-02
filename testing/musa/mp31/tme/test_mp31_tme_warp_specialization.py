import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.musa.transform
import tilelang.testing
from tilelang import tvm
from tvm import tirx


def _compile_ws_barrier_pipeline(num_stages, guarded, double_barrier, separate_consumers):
    batches, iterations, rows, cols = 8, 37, 32, 64
    pass_configs = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False}
    if double_barrier is not None:
        pass_configs[tilelang.PassConfigKey.TL_DISABLE_MUSA_DOUBLE_BARRIER] = not double_barrier

    @T.prim_func
    def kernel(
        A: T.Tensor((batches, iterations, rows, cols + 8), T.float16),
        B: T.Tensor((batches, iterations, rows, cols + 8), T.float16),
        C: T.Tensor((batches, rows, cols), T.float32),
    ):
        with T.Kernel(batches, threads=128) as batch:
            a_shared = T.alloc_shared((rows, cols), T.float16)
            b_shared = T.alloc_shared((rows, cols), T.float16)
            a_sum = T.alloc_fragment((rows, cols), T.float32)
            b_sum = T.alloc_fragment((rows, cols), T.float32)
            T.clear(a_sum)
            T.clear(b_sum)
            for k in T.Pipelined(iterations, num_stages=num_stages):
                if not guarded or k % 3 != 1:
                    T.copy(A[batch, k, :, :cols], a_shared)
                    T.copy(B[batch, k, :, :cols], b_shared)
                    if separate_consumers:
                        for i, j in T.Parallel(rows, cols):
                            a_sum[i, j] += T.cast(a_shared[i, j], T.float32) * (k + 1)
                        for i, j in T.Parallel(rows, cols):
                            b_sum[i, j] += T.cast(b_shared[i, j], T.float32) * (iterations - k)
                    else:
                        for i, j in T.Parallel(rows, cols):
                            a_sum[i, j] += T.cast(a_shared[i, j], T.float32) * (k + 1)
                            b_sum[i, j] += T.cast(b_shared[i, j], T.float32) * (iterations - k)
            for i, j in T.Parallel(rows, cols):
                C[batch, i, j] = a_sum[i, j] + b_sum[i, j]

    return tilelang.compile(kernel, target="musa", out_idx=[2], pass_configs=pass_configs)


def _ws_barrier_inits(source):
    return re.findall(r"tl::tme_barrier_init_arrival\(\s*(\d+)\s*,[^\n]*,\s*([01])\s*\);", source)


def _check_ws_barrier_pipeline(compiled, guarded):
    for launch in range(4):
        generator = torch.Generator().manual_seed(92984 + launch)
        shape = (8, 37, 32, 72)
        a = torch.randint(-3, 4, shape, generator=generator).to(torch.float16)
        b = torch.randint(-3, 4, shape, generator=generator).to(torch.float16)
        k = torch.arange(37)
        enabled = (k % 3 != 1) if guarded else torch.ones_like(k, dtype=torch.bool)
        weights_a = ((k + 1) * enabled).view(1, -1, 1, 1)
        weights_b = ((37 - k) * enabled).view(1, -1, 1, 1)
        expected = (a[..., :64].float() * weights_a + b[..., :64].float() * weights_b).sum(dim=1)
        actual = compiled(a.to("musa"), b.to("musa"))
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("num_stages", [1, 2, 3])
@pytest.mark.parametrize("guarded", [False, True], ids=["all-iterations", "skipped-iterations"])
@pytest.mark.parametrize("double_barrier", [None, True], ids=["default", "explicit"])
@pytest.mark.parametrize("separate_consumers", [False, True], ids=["merged-barriers", "separate-barriers"])
def test_auto_ws_double_barrier(num_stages, guarded, double_barrier, separate_consumers):
    compiled = _compile_ws_barrier_pipeline(num_stages, guarded, double_barrier, separate_consumers)
    source = compiled.get_kernel_source()
    assert "tl::tme_load" in source
    assert "tl::tme_barrier_wait(" in source
    inits = _ws_barrier_inits(source)
    groups = 2 if separate_consumers else 1
    assert len({index for index, phase in inits}) >= 4 * groups * num_stages
    assert sum(phase == "1" for index, phase in inits) == groups * num_stages
    _check_ws_barrier_pipeline(compiled, guarded)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("separate_consumers", [False, True], ids=["merged-barriers", "separate-barriers"])
def test_auto_ws_double_barrier_disable_codegen(separate_consumers):
    # The unsafe MP31 opt-out is compiled but never executed.
    source = _compile_ws_barrier_pipeline(2, False, False, separate_consumers).get_kernel_source()
    assert "tl::tme_load" in source
    assert "tl::tme_barrier_wait(" in source
    inits = _ws_barrier_inits(source)
    assert len({index for index, phase in inits}) == (8 if separate_consumers else 4)
    assert all(phase == "0" for index, phase in inits)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("num_stages", [2, 3])
@pytest.mark.parametrize("guarded", [False, True], ids=["all-iterations", "skipped-iterations"])
def test_auto_ws_double_barrier_outer_loop(num_stages, guarded):
    @T.prim_func
    def kernel(A: T.Tensor((3, 5, 32, 72), T.float16), C: T.Tensor((3, 32, 64), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((32, 64), T.float16)
            total = T.alloc_fragment((32, 64), T.float32)
            for outer in T.serial(3):
                T.clear(total)
                for k in T.Pipelined(5, num_stages=num_stages):
                    if not guarded or k % 3 != 1:
                        T.copy(A[outer, k, :, :64], shared)
                        for i, j in T.Parallel(32, 64):
                            total[i, j] += T.cast(shared[i, j], T.float32) * (k + 1)
                T.copy(total, C[outer, :, :])

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    assert "tl::tme_load" in compiled.get_kernel_source()
    for launch in range(4):
        generator = torch.Generator().manual_seed(92984 + launch)
        a = torch.randint(-3, 4, (3, 5, 32, 72), generator=generator).to(torch.float16)
        k = torch.arange(5)
        enabled = (k % 3 != 1) if guarded else torch.ones_like(k, dtype=torch.bool)
        expected = (a[..., :64].float() * ((k + 1) * enabled).view(1, 5, 1, 1)).sum(dim=1)
        torch.testing.assert_close(compiled(a.to("musa")).cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_auto_ws_double_barrier_resource_limit():
    with pytest.raises(tvm.error.InternalError, match="hardware barrier allocation exceeds"):
        _compile_ws_barrier_pipeline(16, False, None, False)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_ws_epilogue_reuses_staged_shared_memory(dtype):
    @T.prim_func
    def kernel(A: T.Tensor((128, 256), dtype), B: T.Tensor((256, 256), dtype), C: T.Tensor((128, 256), dtype)):
        with T.Kernel(1, threads=256):
            A_shared = T.alloc_shared((128, 64), dtype)
            B_shared = T.alloc_shared((256, 64), dtype)
            C_shared = T.alloc_shared((128, 256), dtype)
            C_local = T.alloc_fragment((128, 256), T.float32)
            T.clear(C_local)
            for k in T.Pipelined(4, num_stages=3):
                T.copy(A[:, k * 64 : (k + 1) * 64], A_shared)
                T.copy(B[:, k * 64 : (k + 1) * 64], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.copy(C_local, C_shared)
            T.copy(C_shared, C, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, target="musa", out_idx=[2])
    source = compiled.get_kernel_source()
    assert "__launch_bounds__(384" in source
    assert "tl::tme_load" in source
    a = torch.randn((128, 256), dtype=getattr(torch, dtype), device="musa") * 0.1
    b = torch.randn((256, 256), dtype=a.dtype, device="musa") * 0.1
    expected = (a.float() @ b.float().T).to(a.dtype)
    torch.testing.assert_close(compiled(a, b), expected, atol=2e-2, rtol=2e-2)


@T.prim_func
def _warp_specialized_copy(
    src: T.Tensor((4, 128), T.float32),
    dst: T.Tensor((4, 128), T.float32),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((128,), T.float32)
        for k in T.Pipelined(4, num_stages=2):
            T.copy(src[k, :], smem)
            T.copy(smem, dst[k, :])


@T.prim_func
def _small_pipeline_copy(
    src: T.Tensor((4, 32), T.float32),
    dst: T.Tensor((4, 32), T.float32),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((32,), T.float32)
        for k in T.Pipelined(4, num_stages=2):
            T.copy(src[k, :], smem)
            T.copy(smem, dst[k, :])


@T.prim_func
def _pipeline_copy_disable_tme(
    src: T.Tensor((4, 128), T.float32),
    dst: T.Tensor((4, 128), T.float32),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((128,), T.float32)
        for k in T.Pipelined(4, num_stages=2):
            T.copy(src[k, :], smem, disable_tma=True)
            T.copy(smem, dst[k, :], disable_tma=True)


@T.prim_func
def _pipeline_copy_prefer_sync(
    src: T.Tensor((4, 128), T.float32),
    dst: T.Tensor((4, 128), T.float32),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((128,), T.float32)
        for k in T.Pipelined(4, num_stages=2):
            T.copy(src[k, :], smem, prefer_instruction="sync")
            T.copy(smem, dst[k, :], disable_tma=True)


@T.prim_func
def _warp_specialized_gemm(
    A: T.Tensor((128, 128), T.float16),
    B: T.Tensor((128, 128), T.float16),
    C: T.Tensor((128, 128), T.float32),
):
    with T.Kernel(1, threads=512):
        A_shared = T.alloc_shared((128, 32), T.float16)
        B_shared = T.alloc_shared((128, 32), T.float16)
        C_local = T.alloc_fragment((128, 128), T.float32)
        C_shared = T.alloc_shared((128, 128), T.float32)
        T.clear(C_local)
        for k in T.Pipelined(4, num_stages=2):
            T.copy(A[:, k * 32 : (k + 1) * 32], A_shared)
            T.copy(B[:, k * 32 : (k + 1) * 32], B_shared)
            T.gemm(A_shared, B_shared, C_local, transpose_B=True)
        T.copy(C_local, C_shared)
        T.copy(C_shared, C, prefer_instruction="tma")


@T.prim_func
def _warp_specialized_mixed_copy(
    A: T.Tensor((4, 128), T.float32),
    B: T.Tensor((4, 128), T.float32),
    C: T.Tensor((4, 128), T.float32),
):
    with T.Kernel(1, threads=128):
        A_shared = T.alloc_shared((128,), T.float32)
        B_shared = T.alloc_shared((128,), T.float32)
        for k in T.Pipelined(4, num_stages=2):
            T.copy(A[k, :], A_shared)
            T.async_copy(B[k, :], B_shared)
            for i in T.Parallel(128):
                C[k, i] = A_shared[i] + B_shared[i]


def _unchecked_sqmma(A, B, C):
    """Construct a SQMMA tile op without the public T.gemm shape checks."""
    region_op = tirx.op.Op.get("tl.region")
    A_region = T.call_intrin("handle", region_op, A[0, 0, 0], 1, 2, 128, 32)
    B_region = T.call_intrin("handle", region_op, B[0, 0, 0], 1, 2, 128, 32)
    C_region = T.call_intrin("handle", region_op, C[0, 0], 3, 128, 128)
    return T.call_intrin(
        "handle",
        tirx.op.Op.get("tl.tileop.sqmma_gemm"),
        A_region,
        B_region,
        C_region,
        False,
        True,
        128,
        128,
        32,
        0,
        False,
        0,
        0,
        0,
    )


@T.prim_func
def _sqmma_with_unsliced_leading_dimension():
    with T.Kernel(1, threads=128):
        A_shared = T.alloc_shared((2, 128, 32), T.float16)
        B_shared = T.alloc_shared((2, 128, 32), T.float16)
        C_local = T.alloc_fragment((128, 128), T.float32)
        T.clear(A_shared)
        T.clear(B_shared)
        T.clear(C_local)
        T.evaluate(_unchecked_sqmma(A_shared, B_shared, C_local))


def _ws_prelude_bound_index(block=64, iters=2, dtype="float16", threads=128):
    """Pre-loop TMA load uses a scalar bind that is also consumed in the WS branch."""

    @T.prim_func
    def main(
        Q: T.Tensor((iters * block, block), dtype),
        K_in: T.Tensor((iters * block, block), dtype),
        idx: T.Tensor((1,), "int32"),
        O: T.Tensor((block, block), dtype),
    ):
        with T.Kernel(1, threads=threads) as _:
            K_shared = T.alloc_shared((block, block), dtype)
            q = T.alloc_shared((block, block), dtype)
            acc = T.alloc_fragment((block, block), "float32")
            out = T.alloc_fragment((block, block), "float32")

            start = idx[0]
            T.copy(K_in[start, 0], K_shared)
            T.clear(out)
            for ko in T.Pipelined(iters, num_stages=2):
                T.copy(Q[ko * block, 0], q)
                T.clear(acc)
                T.gemm(K_shared, q, acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(block, block):
                    out[i, j] += acc[i, j] + T.cast(start, "float32")

            T.copy(out, O[0, 0])

    return main


def _ws_guarded_prelude_postloop(block=64, iters=2, dtype="float16", threads=128):
    """Nested guarded pipeline whose post-loop consumer uses a prelude scalar."""

    @T.prim_func
    def main(
        Q: T.Tensor((iters * block * 2, block), dtype),
        K: T.Tensor((iters * block * 2, block), dtype),
        LSE: T.Tensor((block * 2, block), dtype),
        idx: T.Tensor((1,), "int32"),
        O: T.Tensor((block, block), dtype),
    ):
        with T.Kernel(1, threads=threads) as _:
            Q_shared = T.alloc_shared((block, block), dtype)
            K_shared = T.alloc_shared((block, block), dtype)
            LSE_shared = T.alloc_shared((block, block), dtype)
            acc = T.alloc_fragment((block, block), "float32")

            base = idx[0]
            T.clear(acc)
            if base < block:
                T.copy(LSE[base, 0], LSE_shared)
                for ko in T.Pipelined(iters, num_stages=2):
                    T.copy(Q[ko * block + base, 0], Q_shared)
                    T.copy(K[ko * block + base, 0], K_shared)
                    T.gemm(Q_shared, K_shared, acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(block, block):
                    O[i, j] = acc[i, j] + LSE_shared[i, j] + T.cast(base, "float32")

    return main


def _ws_grouped_gemm_padded(
    batch_sizes,
    K,
    N,
    block_M=64,
    block_N=64,
    block_K=32,
    num_stages=2,
    threads=256,
    dtype="float16",
):
    """Grouped GEMM with padded M tiles to exercise WS shared-prelude local vars."""

    batch_sizes = tuple(batch_sizes)
    batch_count = len(batch_sizes)
    batch_sum = sum(batch_sizes)
    total_m_blocks = sum((size + block_M - 1) // block_M for size in batch_sizes)

    @T.prim_func
    def main(
        A: T.Tensor((batch_sum, K), dtype),
        B: T.Tensor((batch_count, K, N), dtype),
        C: T.Tensor((batch_sum, N), dtype),
        batch_sizes_buf: T.Tensor((batch_count,), "int32"),
        batch_offsets: T.Tensor((batch_count,), "int32"),
        batch_padded_offsets: T.Tensor((batch_count,), "int32"),
    ):
        with T.Kernel(total_m_blocks, T.ceildiv(N, block_N), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), "float32")
            cur_batch_idx = T.alloc_var("int32", init=0)
            cur_batch_size = T.alloc_var("int32")

            m_start_padded = bx * block_M
            for i in range(batch_count):
                in_cur_batch_idx = m_start_padded >= batch_padded_offsets[i]
                cur_batch_idx = T.if_then_else(in_cur_batch_idx, i, cur_batch_idx)

            cur_batch_size = batch_sizes_buf[cur_batch_idx]
            m_start = m_start_padded - batch_padded_offsets[cur_batch_idx] + batch_offsets[cur_batch_idx]
            actual_rows = T.max(
                0,
                T.min(block_M, cur_batch_size + batch_padded_offsets[cur_batch_idx] - m_start_padded),
            )

            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[m_start, ko * block_K], A_shared)
                T.copy(B[cur_batch_idx, ko * block_K, by * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            for i, j in T.Parallel(block_M, block_N):
                if i < actual_rows:
                    C[m_start + i, by * block_N + j] = C_local[i, j]

    return main


def _ws_grouped_reference(A, B, batch_sizes):
    import torch

    outputs = []
    start = 0
    for idx, size in enumerate(batch_sizes):
        end = start + size
        outputs.append(torch.mm(A[start:end], B[idx]))
        start = end
    return torch.cat(outputs, dim=0)


def _ws_grouped_inputs(batch_sizes, K, N, block_M, dtype="float16", device="musa"):
    import math
    import torch

    batch_sizes = list(batch_sizes)
    batch_offsets = [0]
    batch_padded_offsets = [0]
    for i in range(len(batch_sizes) - 1):
        batch_offsets.append(batch_offsets[-1] + batch_sizes[i])
        batch_padded_offsets.append(batch_padded_offsets[-1] + math.ceil(batch_sizes[i] / block_M) * block_M)

    A = torch.randn(sum(batch_sizes), K, dtype=getattr(torch, dtype), device=device)
    B = torch.randn(len(batch_sizes), K, N, dtype=getattr(torch, dtype), device=device)
    batch_sizes_t = torch.tensor(batch_sizes, dtype=torch.int32, device=device)
    batch_offsets_t = torch.tensor(batch_offsets, dtype=torch.int32, device=device)
    batch_padded_offsets_t = torch.tensor(batch_padded_offsets, dtype=torch.int32, device=device)
    return A, B, batch_sizes_t, batch_offsets_t, batch_padded_offsets_t


def _lower(func):
    target = tvm.target.Target({"kind": "musa", "arch": "mp_31"})
    with target:
        return tilelang.lower(func, target=target, enable_device_compile=False)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_sqmma_rejects_unsliced_leading_dimension():
    with pytest.raises(tvm.TVMError, match="A leading region dimensions must have extent one"):
        _lower(_sqmma_with_unsliced_leading_dimension)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_warp_specialized_copy_codegen_and_runtime():
    source = _lower(_warp_specialized_copy).kernel_source
    assert "tl::tme_load(" in source
    assert "tl::tme_barrier_wait(" in source
    assert "tl::tme_barrier_arrive(" in source
    assert "cp_async_gs" not in source

    kernel = tilelang.compile(
        _warp_specialized_copy,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    src = torch.arange(512, dtype=torch.float32).reshape(4, 128)
    dst = kernel(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(dst.cpu(), src, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_small_pipeline_copy_selects_tme():
    source = _lower(_small_pipeline_copy).kernel_source
    assert "tl::tme_load(" in source

    kernel = tilelang.compile(
        _small_pipeline_copy,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    src = torch.arange(128, dtype=torch.float32).reshape(4, 32)
    dst = kernel(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(dst.cpu(), src, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_pipeline_copy_disable_tma_selects_async():
    source = _lower(_pipeline_copy_disable_tme).kernel_source
    assert "tl::tme_load(" not in source
    assert "cp_async_gs" in source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_pipeline_copy_prefer_sync_stays_simt():
    source = _lower(_pipeline_copy_prefer_sync).kernel_source
    assert "tl::tme_load(" not in source
    assert "cp_async_gs" not in source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_warp_specialized_gemm_codegen_and_runtime():
    source = _lower(_warp_specialized_gemm).kernel_source
    assert source.count("tl::tme_load(") == 2
    assert "tl::sqmma_ss<" in source
    assert "tl::tme_barrier_wait(" in source
    assert "tl::tme_barrier_arrive(" in source
    assert "cp_async_gs" not in source

    kernel = tilelang.compile(
        _warp_specialized_gemm,
        out_idx=[2],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    A = torch.randn(128, 128, dtype=torch.float16)
    B = torch.randn(128, 128, dtype=torch.float16)
    C = kernel(A.to("musa"), B.to("musa"))
    torch.musa.synchronize()
    ref = A.float() @ B.float().T
    torch.testing.assert_close(C.cpu(), ref, atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_warp_specialized_mixed_copy_codegen_and_runtime():
    source = _lower(_warp_specialized_mixed_copy).kernel_source
    assert "tl::tme_load(" in source
    assert "tl::cp_async_gs<4>" in source
    assert "tl::cp_async_wait<0>()" in source
    assert "tl::tme_barrier_arrive(" in source

    kernel = tilelang.compile(
        _warp_specialized_mixed_copy,
        out_idx=[2],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    A = torch.randn(4, 128, dtype=torch.float32)
    B = torch.randn(4, 128, dtype=torch.float32)
    C = kernel(A.to("musa"), B.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(C.cpu(), A + B, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("producers,consumers", [(32, 128), (32, 512), (128, 128), (128, 512)])
def test_annotated_fragment_consumer_thread_range(producers, consumers):
    @T.prim_func
    def program(dst: T.Tensor((producers + consumers,), T.float32)):
        with T.Kernel(1, threads=producers + consumers):
            thread = T.get_thread_binding()
            if thread < producers:
                dst[thread] = T.float32(0)
            else:
                fragment = T.alloc_fragment((consumers,), T.float32)
                T.annotate_layout({fragment: T.Fragment(fragment.shape, lambda i: (i, 0))})
                T.fill(fragment, T.float32(1))
                for i in T.Parallel(consumers):
                    fragment[i] += T.float32(1)
                for i in T.Parallel(consumers):
                    dst[producers + i] = fragment[i]

    source = _lower(program).kernel_source
    consumer = source[source.index("} else {") :]
    assert f"threadIdx.x) < {consumers}" not in consumer
    assert "dst)[((int)threadIdx.x)] = fragment[0]" in consumer
    kernel = tilelang.compile(program, target="musa", out_idx=[0])
    expected = torch.cat((torch.zeros(producers), torch.full((consumers,), 2)))
    assert torch.equal(kernel().cpu(), expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("kind", ["sqmma", "wmma", "fma"])
def test_manual_gemm_consumer_nonzero_thread_offset(kind):
    threads = 512 if kind == "sqmma" else 256
    end = 384 if kind == "sqmma" else 256

    @T.prim_func
    def program(A: T.Tensor((64, 64), T.float16), B: T.Tensor((64, 64), T.float16), C: T.Tensor((64, 64), T.float32)):
        with T.Kernel(1, threads=threads):
            a = T.alloc_shared((64, 64), T.float16)
            b = T.alloc_shared((64, 64), T.float16)
            # Load cooperatively before the split; the user owns the barrier.
            T.copy(A, a, prefer_instruction="sync")
            T.copy(B, b, prefer_instruction="sync")
            T.sync_threads()
            tx = T.get_thread_binding()
            if tx >= 128 and tx < end:
                c = T.alloc_fragment((64, 64), T.float32)
                if kind == "sqmma":
                    T.sqmma_gemm(a, b, c, clear_accum=True)
                    T.wait_sqmma()
                else:
                    T.gemm(a, b, c, clear_accum=True)
                T.copy(c, C, prefer_instruction="sync")

    config = {
        "tl.disable_warp_specialized": True,
        "tl.disable_thread_storage_sync": True,
        "tirx.use_async_copy": False,
        "tl.disable_sqmma": kind != "sqmma",
        "tl.disable_wmma": kind == "fma",
    }
    kernel = tilelang.compile(program, target={"kind": "musa", "arch": "mp_31"}, out_idx=[2], pass_configs=config)
    source = kernel.get_kernel_source()
    if kind == "sqmma":
        assert "tl::sqmma_ss<" in source and "tl::wait_sqmma<0>();" in source
    elif kind == "wmma":
        assert "tl::wmma_rr<" in source and "tl::sqmma_ss<" not in source
    else:
        assert "tl::sqmma_ss<" not in source and "tl::wmma_rr<" not in source
    identity = torch.eye(64, dtype=torch.float16, device="musa")
    torch.testing.assert_close(kernel(identity, identity).cpu(), torch.eye(64), rtol=0, atol=0)


def _manual_two_stage_gemm(dtype="float16", reduction=256, use_tme=False):
    @T.prim_func
    def program(A: T.Tensor((256, reduction), dtype), B: T.Tensor((reduction, 256), dtype), C: T.Tensor((256, 256), dtype)):
        with T.Kernel(2, 2, threads=256) as (bx, by):
            a = T.alloc_shared((2, 128, 64), dtype)
            b = T.alloc_shared((2, 64, 128), dtype)
            c = T.alloc_fragment((128, 128), T.float32)
            barriers = T.alloc_barrier([128, 128, 128, 128])
            tx = T.get_thread_binding()
            if tx < 128:
                T.clear(c)
            for k in T.serial(reduction // 64):
                if tx >= 128:
                    T.barrier_wait(barriers[k % 2 + 2], ((k // 2) % 2) ^ 1)
                    if use_tme:
                        T.tma_copy(A[by * 128 : (by + 1) * 128, k * 64 : (k + 1) * 64], a[k % 2, :, :], barrier=barriers[k % 2])
                        T.tma_copy(B[k * 64 : (k + 1) * 64, bx * 128 : (bx + 1) * 128], b[k % 2, :, :], barrier=barriers[k % 2])
                    else:
                        T.async_copy(A[by * 128 : (by + 1) * 128, k * 64 : (k + 1) * 64], a[k % 2, :, :])
                        T.async_copy(B[k * 64 : (k + 1) * 64, bx * 128 : (bx + 1) * 128], b[k % 2, :, :])
                        T.ptx_wait_group(0)
                    T.barrier_arrive(barriers[k % 2])
                else:
                    T.barrier_wait(barriers[k % 2], (k // 2) % 2)
                    T.gemm(a[k % 2, :, :], b[k % 2, :, :], c)
                    T.barrier_arrive(barriers[k % 2 + 2])
            if tx < 128:
                T.copy(c, C[by * 128, bx * 128], prefer_instruction="sync")

    config = {"tl.disable_warp_specialized": True, "tl.disable_thread_storage_sync": True}
    return tilelang.compile(program, target="musa", out_idx=[2], pass_configs=config)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("reduction", [256, 2368])
@pytest.mark.parametrize("use_tme", [False, True])
def test_manual_two_stage_producer_consumer_barriers(dtype, reduction, use_tme):
    # The 37-tile case wraps the two-stage storage ring and barrier parity,
    # ending on an odd phase. SQMMA completion releases each stage directly.
    kernel = _manual_two_stage_gemm(dtype=dtype, reduction=reduction, use_tme=use_tme)
    source = kernel.get_kernel_source()
    assert ("tl::tme_load(" if use_tme else "tl::cp_async_gs") in source
    assert "tl::tme_barrier_wait(" in source
    assert "tl::sqmma_ss<" in source and "__launch_bounds__(256, 1)" in source
    for seed in (92465, 92466, 92467):
        generator = torch.Generator().manual_seed(seed)
        a = torch.randint(-1, 2, (256, reduction), generator=generator).to(getattr(torch, dtype))
        b = torch.randint(-1, 2, (reduction, 256), generator=generator).to(getattr(torch, dtype))
        expected = (a.float() @ b.float()).to(a.dtype)
        torch.testing.assert_close(kernel(a.to("musa"), b.to("musa")).cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("use_tme", [False, True])
@pytest.mark.parametrize("reduction", [1024, 1088])
def test_manual_two_stage_fp32_fma_barriers(use_tme, reduction):
    # FMA remains a separate LSU consumer. Exercise both even and odd final
    # phases without imposing its synchronization on the SQMMA implementation.
    kernel = _manual_two_stage_gemm(dtype="float32", reduction=reduction, use_tme=use_tme)
    source = kernel.get_kernel_source()
    assert "tl::tme_barrier_wait(" in source and "tl::tme_barrier_arrive(" in source
    assert "tl::sqmma_ss<" not in source and "tl::wmma_rr<" not in source
    assert ("tl::tme_load(" if use_tme else "tl::cp_async_gs") in source
    for _ in range(10):
        a = torch.randn((256, reduction), dtype=torch.float32)
        b = torch.randn((reduction, 256), dtype=torch.float32)
        expected = (a.double() @ b.double()).float()
        result = kernel(a.to("musa"), b.to("musa")).cpu()
        torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-4)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("explicit_tme", [False, True])
def test_pipeline_planning_explicit_barrier_contract(explicit_tme):
    from testing.musa.common.basic.test_common_async_copy_schedule import _collect_pipeline_loop_annotations, _run_pipeline_planning

    @T.prim_func
    def program(A: T.Tensor((64,), T.float16), C: T.Tensor((64,), T.float16)):
        with T.Kernel(1, threads=1):
            shared = T.alloc_shared((16,), T.float16)
            barrier = T.alloc_barrier(1)
            for i in T.Pipelined(4, num_stages=2):
                if explicit_tme:
                    T.tma_copy(A[i * 16], shared, barrier=barrier)
                else:
                    T.copy(A[i * 16], shared)
                T.barrier_arrive(barrier)
                T.barrier_wait(barrier, i % 2)
                T.copy(shared, C[i * 16])

    mod = _run_pipeline_planning(program)
    annotations = _collect_pipeline_loop_annotations(mod["main"])
    assert len(annotations) == 1
    assert list(map(int, annotations[0]["software_pipeline_order"])) == [0, 1, 2, 3]
    assert list(map(int, annotations[0]["software_pipeline_stage"])) == [0, 1, 1, 1]
    # TME has its own transaction barrier, not a cp.async commit group.
    if explicit_tme:
        assert "software_pipeline_async_producers" not in annotations[0]
    else:
        assert list(map(int, annotations[0]["software_pipeline_async_producers"])) == [1, 0, 0, 0]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_pipeline_planning_sqmma_issue_wait_contract():
    from testing.musa.common.basic.test_common_async_copy_schedule import _collect_pipeline_loop_annotations, _run_pipeline_planning

    @T.prim_func
    def program(A: T.Tensor((64, 16), T.float16), B: T.Tensor((16, 64), T.float16), D: T.Tensor((64, 64), T.float32)):
        with T.Kernel(1, threads=128):
            a = T.alloc_shared((64, 16), T.float16)
            b = T.alloc_shared((16, 64), T.float16)
            c = T.alloc_fragment((64, 64), T.float32)
            for _i in T.Pipelined(4, num_stages=3):
                T.copy(A, a)
                T.copy(B, b)
                T.sqmma_gemm(a, b, c, clear_accum=True)
                T.wait_sqmma()
                T.copy(c, D)

    mod = _run_pipeline_planning(program)
    annotations = _collect_pipeline_loop_annotations(mod["main"])
    assert len(annotations) == 1
    assert list(map(int, annotations[0]["software_pipeline_order"])) == [1, 2, 0, 3, 4]
    assert list(map(int, annotations[0]["software_pipeline_stage"])) == [0, 0, 3, 3, 3]
    assert list(map(int, annotations[0]["software_pipeline_async_producers"])) == [1, 1, 0, 0, 0]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_ws_preloop_scalar_bind_remains_shared():
    kernel = tilelang.compile(
        _ws_prelude_bound_index(),
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
        out_idx=[3],
        pass_configs={"tl.disable_warp_specialized": False},
    )
    source = kernel.get_kernel_source()
    bind = source.index("int start =")
    first_load = source.index("tl::tme_load(")
    operand = source.index("K_in_desc", first_load)
    branch = source.index("if (128 <= ((int)threadIdx.x))")
    assert bind < operand < branch


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_ws_nested_postloop_liveness_keeps_outer_scalar_shared():
    func = _ws_guarded_prelude_postloop().with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)
    mod = tirx.transform.BindTarget(tvm.target.Target({"kind": "musa", "arch": "mp_31"}))(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    mod = tilelang.musa.transform.ProducerConsumerWarpSpecialized()(mod)
    script = mod["main"].script()
    assert "tl_tiled_ws_applied" in script
    bind = script.index("base: T.int32 = idx[0]")
    guard = script.index("if base < 64:")
    branch = script.index('T.attr([128, 128], "kWarpSpecializationScope", 0)')
    assert bind < guard < branch
    assert script.find("base = idx[0]", branch) < 0


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_ws_grouped_gemm_shared_prelude_local_variables():
    batch_sizes = (63, 77)
    kernel = tilelang.compile(
        _ws_grouped_gemm_padded(batch_sizes, 128, 128),
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
        out_idx=[2],
        pass_configs={"tl.disable_warp_specialized": False},
    )
    source = kernel.get_kernel_source()
    # Producer-first traversal preserves input-to-epilogue shared reuse.
    assert "__launch_bounds__(384, 1)" in source
    branch = source.index("if (256 <= ((int)threadIdx.x))")
    loop = source.index("for (int i = 0; i < 2; ++i)")
    start = source.index("int m_start =")
    rows = source.index("int actual_rows =")
    assert loop < start < rows < branch
    a, b, sizes, offsets, padded_offsets = _ws_grouped_inputs(batch_sizes, 128, 128, 64)
    result = kernel(a, b, sizes, offsets, padded_offsets)
    reference = _ws_grouped_reference(a.float(), b.float(), batch_sizes)
    torch.testing.assert_close(result.cpu().float(), reference.cpu(), rtol=1e-2, atol=1e-2)
