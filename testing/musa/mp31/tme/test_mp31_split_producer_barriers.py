"""MP31 split producer barriers for mixed cp.async + TME warp-specialized loops."""

import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


def _barrier_inits_with_counts(source: str):
    out = []
    for bid, cnt_expr, phase in re.findall(
        r"tl::tme_barrier_init_arrival\(\s*(\d+)\s*,\s*([^,\n]+?)\s*,\s*([01])\s*\);",
        source,
    ):
        m = re.search(r"(\d+)", cnt_expr)
        assert m is not None, f"Unexpected barrier count expr: {cnt_expr}"
        out.append((int(bid), int(m.group(1)), int(phase)))
    return out


def _compile_mixed_pipeline(num_stages: int, separate_consumers: bool, guarded: bool = False):
    batches, iterations, rows, cols = 8, 29, 32, 64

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
                    T.copy(A[batch, k, :, :cols], a_shared, prefer_instruction="cp_async")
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

    return tilelang.compile(
        kernel,
        target="musa",
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False},
    )


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("num_stages", [1, 2])
@pytest.mark.parametrize("guarded", [False, True], ids=["all-iters", "guarded-iters"])
def test_split_mixed_cp_async_and_tme_disjoint_lifetimes(num_stages, guarded):
    compiled = _compile_mixed_pipeline(num_stages=num_stages, separate_consumers=True, guarded=guarded)
    source = compiled.get_kernel_source()
    assert "tl::cp_async_gs" in source
    assert "tl::tme_load(" in source
    # No duplicate implicit commit/wait from copy.cc on the pipeline-managed cp.async copy.
    assert source.count("tl::cp_async_commit()") == 1
    assert source.count("tl::cp_async_wait<0>()") == 1

    inits = _barrier_inits_with_counts(source)
    # 2 independent double-barrier groups (cp.async group + pure-TME group):
    # each group has 2*num_stages fwd + 2*num_stages bp = 4*num_stages barriers.
    ring = 2 * num_stages
    assert len({bid for bid, _, _ in inits}) >= 4 * ring
    # Forward barriers for the pure-TME group must have arrive_count == 1 (leader-only).
    assert sum(1 for _, cnt, ph in inits if cnt == 1 and ph == 0) >= ring
    # Forward barriers for the cp.async group must have arrive_count == 128 (producer warpgroup).
    assert sum(1 for _, cnt, ph in inits if cnt == 128 and ph == 0) >= ring

    for launch in range(8):
        gen = torch.Generator().manual_seed(7700 + launch)
        a = torch.randint(-3, 4, (8, 29, 32, 72), generator=gen).to(torch.float16)
        b = torch.randint(-3, 4, (8, 29, 32, 72), generator=gen).to(torch.float16)
        k = torch.arange(29)
        enabled = (k % 3 != 1) if guarded else torch.ones_like(k, dtype=torch.bool)
        expected = (
            a[..., :64].float() * ((k + 1) * enabled).view(1, -1, 1, 1)
            + b[..., :64].float() * ((29 - k) * enabled).view(1, -1, 1, 1)
        ).sum(dim=1)
        actual = compiled(a.to("musa"), b.to("musa"))
        torch.musa.synchronize()
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_overlapping_mixed_cp_async_and_tme_stays_merged():
    compiled = _compile_mixed_pipeline(num_stages=2, separate_consumers=False, guarded=False)
    source = compiled.get_kernel_source()
    assert "tl::cp_async_gs" in source
    assert "tl::tme_load(" in source
    assert source.count("tl::cp_async_commit()") == 1
    assert source.count("tl::cp_async_wait<0>()") == 1

    inits = _barrier_inits_with_counts(source)
    # Single merged group: 4 * num_stages = 8 WS barriers (plus optional partial sync).
    assert sum(1 for _, cnt, ph in inits if cnt == 1 and ph == 0) == 0
    assert sum(1 for _, cnt, ph in inits if ph == 1) == 2

    gen = torch.Generator().manual_seed(9911)
    a = torch.randint(-3, 4, (8, 29, 32, 72), generator=gen).to(torch.float16)
    b = torch.randint(-3, 4, (8, 29, 32, 72), generator=gen).to(torch.float16)
    k = torch.arange(29)
    expected = (
        a[..., :64].float() * (k + 1).view(1, -1, 1, 1) + b[..., :64].float() * (29 - k).view(1, -1, 1, 1)
    ).sum(dim=1)
    actual = compiled(a.to("musa"), b.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_split_mixed_chained_gemm_single_stage():
    M, N, K_dim, iters = 128, 64, 64, 16

    @T.prim_func
    def chained_gemm(
        Q: T.Tensor((M, K_dim), T.float16),
        K_in: T.Tensor((iters * N, K_dim), T.float16),
        V_in: T.Tensor((iters * N, K_dim), T.float16),
        O: T.Tensor((M, K_dim), T.float32),
    ):
        with T.Kernel(1, threads=256):
            q_s = T.alloc_shared((M, K_dim), T.float16)
            k_s = T.alloc_shared((N, K_dim), T.float16)
            v_s = T.alloc_shared((N, K_dim), T.float16)
            p_s = T.alloc_shared((M, N), T.float16)
            acc_s = T.alloc_fragment((M, N), T.float32)
            acc_s_fp16 = T.alloc_fragment((M, N), T.float16)
            acc_o = T.alloc_fragment((M, K_dim), T.float32)

            T.copy(Q, q_s)
            T.clear(acc_o)
            for step in T.Pipelined(iters, num_stages=1):
                T.copy(K_in[step * N : (step + 1) * N, :], k_s, prefer_instruction="cp_async")
                T.clear(acc_s)
                T.gemm(q_s, k_s, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(M, N):
                    acc_s[i, j] = T.max(acc_s[i, j] * T.float32(0.0625), T.float32(0.0))
                T.copy(acc_s, acc_s_fp16)
                T.copy(acc_s_fp16, p_s)
                T.copy(V_in[step * N : (step + 1) * N, :], v_s)
                T.gemm(p_s, v_s, acc_o, policy=T.GemmWarpPolicy.FullRow)
            T.copy(acc_o, O)

    compiled = tilelang.compile(
        chained_gemm,
        target="musa",
        out_idx=[3],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False},
    )
    source = compiled.get_kernel_source()
    assert "tl::cp_async_gs" in source
    assert "tl::tme_load(" in source
    assert source.count("tl::cp_async_commit()") == 1
    assert source.count("tl::cp_async_wait<0>()") == 1
    inits = _barrier_inits_with_counts(source)
    # K group (cp.async, count=128) + V group (pure TME, count=1) + Q prelude (count=1).
    assert sum(1 for _, cnt, ph in inits if cnt == 1 and ph == 0) >= 3
    assert sum(1 for _, cnt, ph in inits if cnt == 128 and ph == 0) >= 2

    torch.manual_seed(42)
    q = torch.randn((M, K_dim), dtype=torch.float16, device="musa") * 0.25
    k_in = torch.randn((iters * N, K_dim), dtype=torch.float16, device="musa") * 0.25
    v_in = torch.randn((iters * N, K_dim), dtype=torch.float16, device="musa") * 0.25
    ref = torch.zeros((M, K_dim), dtype=torch.float32, device="musa")
    for s in range(iters):
        ks = k_in[s * N : (s + 1) * N]
        vs = v_in[s * N : (s + 1) * N]
        p = torch.relu((q.float() @ ks.float().T) * 0.0625).to(torch.float16).float()
        ref += p @ vs.float()
    for _ in range(10):
        out = compiled(q, k_in, v_in)
        torch.musa.synchronize()
        torch.testing.assert_close(out, ref, atol=5e-2, rtol=2e-2)
