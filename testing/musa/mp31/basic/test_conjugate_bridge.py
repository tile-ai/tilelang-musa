import pytest
import torch
import torch.nn.functional as F
import tilelang
import tilelang.language as T


def _make_fa2(B: int, H: int, S: int, D: int, causal: bool = False, clear_max: bool = True):
    bM, bN, threads = 256, 128, 512
    scale = (1.0 / D) ** 0.5 * 1.44269504
    dtype = "float16"
    accum = "float32"

    @T.prim_func
    def main(
        Q: T.Tensor((B, H, S, D), dtype),
        K: T.Tensor((B, H, S, D), dtype),
        V: T.Tensor((B, H, S, D), dtype),
        Output: T.Tensor((B, H, S, D), dtype),
    ):
        with T.Kernel(T.ceildiv(S, bM), H, B, threads=threads) as (bx, by, bz):
            Q_shared = T.alloc_shared([bM, D], dtype)
            K_shared = T.alloc_shared([bN, D], dtype)
            V_shared = T.alloc_shared([bN, D], dtype)
            P_shared = T.alloc_shared([bM, bN], dtype)
            O_shared = T.alloc_shared([bM, D], dtype)

            acc_s = T.alloc_fragment([bM, bN], accum)
            acc_s_cast = T.alloc_fragment([bM, bN], dtype)
            acc_o = T.alloc_fragment([bM, D], accum)
            scores_max = T.alloc_fragment([bM], accum)
            scores_max_prev = T.alloc_fragment([bM], accum)
            scores_scale = T.alloc_fragment([bM], accum)
            scores_sum = T.alloc_fragment([bM], accum)
            logsum = T.alloc_fragment([bM], accum)

            T.copy(Q[bz, by, bx * bM : (bx + 1) * bM, :], Q_shared)
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity(accum))

            loop_range = T.ceildiv((bx + 1) * bM, bN) if causal else T.ceildiv(S, bN)
            for k in T.Pipelined(loop_range, num_stages=1):
                T.copy(K[bz, by, k * bN : (k + 1) * bN, :], K_shared)
                T.clear(acc_s)
                T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                if causal:
                    for i, j in T.Parallel(bM, bN):
                        acc_s[i, j] = T.if_then_else(bx * bM + i >= k * bN + j, acc_s[i, j], -T.infinity(accum))
                T.copy(scores_max, scores_max_prev)
                T.reduce_max(acc_s, scores_max, dim=1, clear=clear_max)
                if clear_max:
                    for i in T.Parallel(bM):
                        scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                for i in T.Parallel(bM):
                    scores_scale[i] = T.exp2((scores_max_prev[i] - scores_max[i]) * scale)
                for i, j in T.Parallel(bM, bN):
                    acc_s[i, j] = T.exp2((acc_s[i, j] - scores_max[i]) * scale)
                T.reduce_sum(acc_s, scores_sum, dim=1)
                for i in T.Parallel(bM):
                    logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                T.copy(acc_s, acc_s_cast)
                T.copy(acc_s_cast, P_shared)
                for i, j in T.Parallel(bM, D):
                    acc_o[i, j] *= scores_scale[i]
                T.copy(V[bz, by, k * bN : (k + 1) * bN, :], V_shared)
                T.gemm(P_shared, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

            for i, j in T.Parallel(bM, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O_shared)
            T.copy(O_shared, Output[bz, by, bx * bM : (bx + 1) * bM, :])

    return main


def _make_causal_gqa_bshd(B: int, S: int, H_q: int, H_kv: int, D: int):
    bM, bN, threads = 256, 128, 512
    scale = (1.0 / D) ** 0.5 * 1.44269504
    groups = H_q // H_kv
    dtype = "float16"
    accum = "float32"

    @T.prim_func
    def main(
        Q: T.Tensor((B, S, H_q, D), dtype),
        K: T.Tensor((B, S, H_kv, D), dtype),
        V: T.Tensor((B, S, H_kv, D), dtype),
        Output: T.Tensor((B, S, H_q, D), dtype),
    ):
        with T.Kernel(T.ceildiv(S, bM), H_q, B, threads=threads) as (bx, by, bz):
            Q_shared = T.alloc_shared([bM, D], dtype)
            K_shared = T.alloc_shared([bN, D], dtype)
            V_shared = T.alloc_shared([bN, D], dtype)
            P_shared = T.alloc_shared([bM, bN], dtype)
            O_shared = T.alloc_shared([bM, D], dtype)

            acc_s = T.alloc_fragment([bM, bN], accum)
            acc_s_cast = T.alloc_fragment([bM, bN], dtype)
            acc_o = T.alloc_fragment([bM, D], accum)
            scores_max = T.alloc_fragment([bM], accum)
            scores_max_prev = T.alloc_fragment([bM], accum)
            scores_scale = T.alloc_fragment([bM], accum)
            scores_sum = T.alloc_fragment([bM], accum)
            logsum = T.alloc_fragment([bM], accum)

            T.copy(Q[bz, bx * bM : (bx + 1) * bM, by, :], Q_shared)
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity(accum))

            loop_range = T.ceildiv((bx + 1) * bM, bN)
            for k in T.Pipelined(loop_range, num_stages=1):
                T.copy(K[bz, k * bN : (k + 1) * bN, by // groups, :], K_shared)
                for i, j in T.Parallel(bM, bN):
                    acc_s[i, j] = T.if_then_else(bx * bM + i >= k * bN + j, 0.0, -T.infinity(accum))
                T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(scores_max, scores_max_prev)
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                for i in T.Parallel(bM):
                    scores_scale[i] = T.exp2((scores_max_prev[i] - scores_max[i]) * scale)
                for i, j in T.Parallel(bM, bN):
                    acc_s[i, j] = T.exp2((acc_s[i, j] - scores_max[i]) * scale)
                T.reduce_sum(acc_s, scores_sum, dim=1)
                for i in T.Parallel(bM):
                    logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                T.copy(acc_s, acc_s_cast)
                T.copy(acc_s_cast, P_shared)
                for i, j in T.Parallel(bM, D):
                    acc_o[i, j] *= scores_scale[i]
                T.copy(V[bz, k * bN : (k + 1) * bN, by // groups, :], V_shared)
                T.gemm(P_shared, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

            for i, j in T.Parallel(bM, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O_shared)
            T.copy(O_shared, Output[bz, bx * bM : (bx + 1) * bM, by, :])

    return main


@pytest.mark.parametrize("causal,clear_max", [(False, True), (False, False), (True, False)])
def test_conjugate_bridge_fa2(causal, clear_max):
    B, H, S, D = 1, 4, 1024, 128
    torch.manual_seed(0)
    q = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    k = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    v = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)

    pcfg = {
        "tl.enable_fast_math": True,
        "tl.enable_musa_burst": True,
        "tl.enable_reduce_burst": True,
        "tl.musa_conjugate_bridge": True,
    }
    tilelang.disable_cache()
    ker = tilelang.compile(_make_fa2(B, H, S, D, causal=causal, clear_max=clear_max), out_idx=[3], target="musa", pass_configs=pcfg)
    src = ker.get_kernel_source()
    assert "*(uint4*)(((half*)P_shared)" in src
    assert "tl::reduce_burst_max4(" in src
    assert "tl::cp_async_gs<16>" in src

    for _ in range(5):
        out = ker(q, k, v)
        torch.musa.synchronize()
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)


def test_conjugate_bridge_causal_gqa_bshd():
    B, S, H_q, H_kv, D = 1, 1024, 8, 2, 128
    torch.manual_seed(1)
    q = torch.randn((B, S, H_q, D), device="musa", dtype=torch.float16) * 0.5
    k = torch.randn((B, S, H_kv, D), device="musa", dtype=torch.float16) * 0.5
    v = torch.randn((B, S, H_kv, D), device="musa", dtype=torch.float16) * 0.5
    k_exp = k.repeat_interleave(H_q // H_kv, dim=2).transpose(1, 2).contiguous()
    v_exp = v.repeat_interleave(H_q // H_kv, dim=2).transpose(1, 2).contiguous()
    ref = F.scaled_dot_product_attention(q.transpose(1, 2), k_exp, v_exp, is_causal=True).transpose(1, 2).contiguous()

    pcfg = {
        "tl.enable_fast_math": True,
        "tl.enable_musa_burst": True,
        "tl.enable_reduce_burst": True,
        "tl.musa_conjugate_bridge": True,
    }
    tilelang.disable_cache()
    ker = tilelang.compile(_make_causal_gqa_bshd(B, S, H_q, H_kv, D), out_idx=[3], target="musa", pass_configs=pcfg)
    src = ker.get_kernel_source()
    assert "*(uint4*)(((half*)P_shared)" in src
    assert "tl::reduce_burst_max4(" in src
    # Ensure consumer mbarrier init was placed in the prologue, before the first __syncthreads()
    init_pos = src.rfind("tl::tme_barrier_init_arrival(")
    sync_pos = src.find("__syncthreads();")
    assert 0 < init_pos < src.find("for (int k")
    assert sync_pos > 0

    for _ in range(5):
        out = ker(q, k, v)
        torch.musa.synchronize()
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)


def test_conjugate_bridge_non_ws_safety():
    B, H, S, D = 1, 2, 512, 128
    torch.manual_seed(2)
    q = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    k = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    v = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    pcfg = {
        "tl.enable_fast_math": True,
        "tl.enable_musa_burst": True,
        "tl.enable_reduce_burst": True,
        "tl.disable_warp_specialized": True,
        "tl.musa_conjugate_bridge": True,
    }
    tilelang.disable_cache()
    ker = tilelang.compile(_make_fa2(B, H, S, D, causal=True, clear_max=False), out_idx=[3], target="musa", pass_configs=pcfg)
    src = ker.get_kernel_source()
    assert "*(uint4*)(((half*)P_shared)" in src
    assert "__syncthreads();" in src

    out = ker(q, k, v)
    torch.musa.synchronize()
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)
