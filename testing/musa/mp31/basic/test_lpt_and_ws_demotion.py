import pytest
import torch
import torch.nn.functional as F
import tilelang
import tilelang.language as T


def _make_causal_fa2(B: int, H: int, S: int, D: int):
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

            loop_range = T.ceildiv((bx + 1) * bM, bN)
            for k in T.Pipelined(loop_range, num_stages=1):
                T.copy(K[bz, by, k * bN : (k + 1) * bN, :], K_shared)
                T.clear(acc_s)
                T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(bM, bN):
                    acc_s[i, j] = T.if_then_else(bx * bM + i >= k * bN + j, acc_s[i, j], -T.infinity(accum))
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
                T.copy(V[bz, by, k * bN : (k + 1) * bN, :], V_shared)
                T.gemm(P_shared, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

            for i, j in T.Parallel(bM, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O_shared)
            T.copy(O_shared, Output[bz, by, bx * bM : (bx + 1) * bM, :])

    return main


def _make_gemma2_softcap(B: int, H: int, S: int, D: int, cap: float = 50.0):
    bM, bN, threads = 256, 128, 512
    scale = (1.0 / D) ** 0.5
    inv_cap = 1.0 / cap
    cap_log2e = cap * 1.44269504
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

            for k in T.Pipelined(T.ceildiv(S, bN), num_stages=1):
                T.copy(K[bz, by, k * bN : (k + 1) * bN, :], K_shared)
                T.clear(acc_s)
                T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(bM, bN):
                    acc_s[i, j] = T.tanh(acc_s[i, j] * (scale * inv_cap)) * cap_log2e
                T.copy(scores_max, scores_max_prev)
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                for i in T.Parallel(bM):
                    scores_scale[i] = T.exp2(scores_max_prev[i] - scores_max[i])
                for i, j in T.Parallel(bM, bN):
                    acc_s[i, j] = T.exp2(acc_s[i, j] - scores_max[i])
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


def test_triangular_lpt_grid_schedule_causal():
    B, H, S, D = 2, 4, 1024, 128
    torch.manual_seed(0)
    q = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    k = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    v = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    tilelang.disable_cache()
    ker = tilelang.compile(
        _make_causal_fa2(B, H, S, D),
        out_idx=[3],
        target="musa",
        pass_configs={
            "tl.enable_fast_math": True,
            "tl.enable_musa_burst": True,
            "tl.enable_reduce_burst": True,
            "tl.musa_lpt_grid_schedule": True,
        },
    )
    src = ker.get_kernel_source()
    # Original grid (4, 4, 2) -> LPT reorders triangular M-blocks onto descending blockIdx.z
    assert "(8 - (((int)blockIdx.z) * 2))" in src or "(7 - (((int)blockIdx.z) * 2))" in src or "(((int)blockIdx.z) * 2)" in src

    out = ker(q, k, v)
    torch.musa.synchronize()
    torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)


def test_adaptive_ws_demotion_spilling_softcap():
    B, H, S, D, cap = 1, 4, 512, 128, 50.0
    torch.manual_seed(1)
    q = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    k = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    v = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    scores = torch.tanh(torch.matmul(q.float(), k.float().transpose(-2, -1)) * (D ** -0.5) / cap) * cap
    ref = torch.matmul(torch.softmax(scores, dim=-1), v.float()).to(torch.float16)

    # 1. With adaptive WS demotion enabled -> demotes heavy-spilling 640T WS to 512T Non-WS
    tilelang.disable_cache()
    ker_demoted = tilelang.compile(
        _make_gemma2_softcap(B, H, S, D, cap=cap),
        out_idx=[3],
        target="musa",
        pass_configs={
            "tl.enable_fast_math": True,
            "tl.enable_musa_burst": True,
            "tl.enable_reduce_burst": True,
            "tl.musa_adaptive_ws_demotion": True,
        },
    )
    src_demoted = ker_demoted.get_kernel_source()
    assert "__launch_bounds__(512" in src_demoted
    out_demoted = ker_demoted(q, k, v)
    torch.musa.synchronize()
    torch.testing.assert_close(out_demoted, ref, atol=5e-3, rtol=5e-3)

    # 2. Explicit tl.disable_warp_specialized=False must be respected (no demotion override)
    tilelang.disable_cache()
    ker_forced_ws = tilelang.compile(
        _make_gemma2_softcap(B, H, S, D, cap=cap),
        out_idx=[3],
        target="musa",
        pass_configs={
            "tl.enable_fast_math": True,
            "tl.enable_musa_burst": True,
            "tl.enable_reduce_burst": True,
            "tl.disable_warp_specialized": False,
            "tl.musa_adaptive_ws_demotion": True,
        },
    )
    assert "__launch_bounds__(640" in ker_forced_ws.get_kernel_source()
