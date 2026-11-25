"""Frozen MP31 model dependency adapted to current MUSA interfaces."""

from tilelang.musa.layout import make_mp31_sqmma_shared_ab

import torch
import tilelang
from tilelang import language as T
from .storage import cosize
from .sparse_mla_prefill_common import (
    SPARSE_PREFILL_COMPILE_FLAGS,
    SPARSE_PREFILL_PASS_CONFIGS,
    optional_prefill_attn_sink,
    require_token_lengths,
)


def get_test_device() -> str:
    return "musa"


@tilelang.jit(
    out_idx=[-3, -2, -1],
    pass_configs=SPARSE_PREFILL_PASS_CONFIGS,
    compile_flags=SPARSE_PREFILL_COMPILE_FLAGS,
    target="musa",
    execution_backend="tvm_ffi",
)
def sparse_attention_fwd_kernel(
    num_heads, dim, tail_dim, topk, *, kv_group=1, sm_scale=None, is_causal=False, block_i=64, threads=640, has_attn_sink=False
):
    assert dim == tilelang.math.next_power_of_2(dim), f"haven't check padding correctness yet, dim={dim}"
    assert tail_dim == tilelang.math.next_power_of_2(tail_dim), f"haven't check padding correctness yet, dim={tail_dim}"
    assert not is_causal, "casual is not supported for sparse_attention"
    assert topk % block_i == 0, "otherwise will load some index=0 thus causing wrong kv to be loaded"
    if sm_scale is None:
        logits_scale = (1.0 / (dim + tail_dim)) ** 0.5
    else:
        logits_scale = sm_scale
    sm_scale = logits_scale * 1.44269504
    seq_len = T.dynamic("seq_len")
    seq_len_kv = T.dynamic("seq_len_kv")
    head_kv = num_heads // kv_group
    q_shape = [seq_len, num_heads, dim + tail_dim]
    kv_shape = [seq_len_kv, kv_group, dim + tail_dim]
    o_shape = [seq_len, num_heads, dim]
    lse_shape = [seq_len, num_heads]
    max_logits_shape = [seq_len, num_heads]
    indices_shape = [seq_len, kv_group, topk]
    indices_dtype = "int32"
    dtype = "bfloat16"
    accum_dtype = "float"
    dtype_bytes = 2
    q_cosize = cosize(q_shape)
    kv_cosize = cosize(kv_shape)
    padded_head_kv = max(tilelang.math.next_power_of_2(head_kv), 64)
    if padded_head_kv != head_kv:
        assert kv_group == 1
    dim_qk = dim
    tail_dim_qk = tail_dim
    lanes_per_vec = block_i // 8
    if head_kv > 64:
        assert head_kv % 64 == 0, "head_kv should be a multiple of 64"
        head_repeats = head_kv // 64
    else:
        head_repeats = 1
    heads_per_block = padded_head_kv if head_repeats == 1 else 64

    @T.prim_func
    def dsa_prefill(
        q: T.Tensor(q_shape, dtype),
        kv: T.Tensor(kv_shape, dtype),
        indices: T.Tensor(indices_shape, indices_dtype),
        topk_length: T.Tensor([seq_len], indices_dtype),
        attn_sink: T.Tensor([num_heads], accum_dtype),
        output: T.Tensor(o_shape, dtype),
        max_logits_out: T.Tensor(max_logits_shape, accum_dtype),
        lse: T.Tensor(lse_shape, accum_dtype),
    ):
        with T.Kernel(seq_len * head_repeats, kv_group, threads=threads) as (bx, by):
            q_shared_l = T.alloc_shared([heads_per_block, dim_qk // 2], dtype)
            q_shared_r = T.alloc_shared([heads_per_block, dim_qk // 2], dtype)
            kv_shared_l = T.alloc_shared([block_i, dim_qk // 2], dtype)
            kv_shared_r = T.alloc_shared([block_i, dim_qk // 2], dtype)
            q_tail_shared = T.alloc_shared([heads_per_block, tail_dim_qk], dtype)
            k_tail_shared = T.alloc_shared([block_i, tail_dim_qk], dtype)
            v_shared_0 = T.alloc_shared([block_i, dim_qk // 4], dtype)
            v_shared_1 = T.alloc_shared([block_i, dim_qk // 4], dtype)
            scores_shared = T.alloc_shared([heads_per_block, block_i], dtype)
            sum_exp_inv_shared = T.alloc_shared([heads_per_block], accum_dtype)
            alpha_shared = T.alloc_shared([heads_per_block], accum_dtype)
            lse_shared = T.alloc_shared([heads_per_block], accum_dtype)
            is_kv_valid = T.alloc_shared([block_i], "bool", scope="shared")
            T.alloc_shared([block_i], "bool", scope="shared")
            bar_q = T.alloc_barrier(arrive_count=512)
            bar_kv0_ready = T.alloc_barrier(arrive_count=128)
            bar_kv1_ready = T.alloc_barrier(arrive_count=128)
            bar_kv1_read_ready = T.alloc_barrier(arrive_count=256)
            bar_kv0_free = T.alloc_barrier(arrive_count=256)
            # Both compute groups read the right half before reuse.
            bar_kv1_free = T.alloc_barrier(arrive_count=512)
            bar_vl0_ready = T.alloc_barrier(arrive_count=256)
            bar_vl1_ready = T.alloc_barrier(arrive_count=256)
            bar_vr0_ready = T.alloc_barrier(arrive_count=256)
            bar_vr1_ready = T.alloc_barrier(arrive_count=256)
            bar_vl0_free = T.alloc_barrier(arrive_count=256)
            bar_vl1_free = T.alloc_barrier(arrive_count=256)
            bar_p_ready = T.alloc_barrier(arrive_count=256)
            bar_final = T.alloc_barrier(arrive_count=256)
            # Scores, alpha and V are single-buffered across iterations.
            bar_compute_done = T.alloc_barrier(arrive_count=512)
            q_robust_desc = T.make_robust_desc(T.address_of(q[0, 0, 0]), q_cosize * dtype_bytes)
            kv_robust_desc = T.make_robust_desc(T.address_of(kv[0, 0, 0]), kv_cosize * dtype_bytes)
            T.sync_threads()
            T.alloc_fragment([block_i], "bool")
            g_i = by
            s_i = bx if head_repeats == 1 else bx // head_repeats
            h0 = g_i * padded_head_kv + (0 if head_repeats == 1 else bx % head_repeats * 64)
            h1 = h0 + heads_per_block
            tid = T.get_thread_binding()
            if tid < 512:
                T.async_copy(q[s_i, h0:h1, 0 : dim_qk // 2], q_shared_l, src_robust_desc=q_robust_desc)
                T.async_copy(q[s_i, h0:h1, dim_qk // 2 : dim_qk], q_shared_r, src_robust_desc=q_robust_desc)
                T.async_copy(q[s_i, h0:h1, dim_qk:], q_tail_shared, src_robust_desc=q_robust_desc)
                T.ptx_commit_group()
                T.ptx_wait_group(0)
                T.barrier_arrive(bar_q)
                T.barrier_wait(bar_q, 0)
            if tid < 256:
                sumexp = T.alloc_fragment([heads_per_block], accum_dtype)
                sumexp_i = T.alloc_fragment([heads_per_block], accum_dtype)
                sumexp_inv = T.alloc_fragment([heads_per_block], accum_dtype)
                alpha_local = T.alloc_fragment([heads_per_block], accum_dtype)
                m_i = T.alloc_fragment([heads_per_block], accum_dtype)
                m_i_prev = T.alloc_fragment([heads_per_block], accum_dtype)
                max_logits = T.alloc_fragment([heads_per_block], accum_dtype)
                acc_s = T.alloc_fragment([heads_per_block, block_i], accum_dtype)
                acc_s_cast = T.alloc_fragment([heads_per_block, block_i], dtype)
                acc_o_l_0 = T.alloc_fragment([heads_per_block, dim_qk // 4], accum_dtype)
                acc_o_l_1 = T.alloc_fragment([heads_per_block, dim_qk // 4], accum_dtype)
                kv_reg_l = T.alloc_local([64], dtype)
                ldg_tx = tid % 8
                ldg_ty = tid // 8
                T.fill(sumexp, 0)
                T.fill(m_i, -(2**30))
                T.fill(acc_o_l_0, 0)
                T.fill(acc_o_l_1, 0)
                for i_i in range(T.ceildiv(topk, block_i)):
                    T.barrier_wait(bar_kv0_ready, i_i & 1)
                    for h_i, bi_i in T.Parallel(heads_per_block, block_i):
                        acc_s[h_i, bi_i] = T.if_then_else(is_kv_valid[bi_i % 8 * 8 + bi_i // 8], 0, -(2**30))
                    T.annotate_layout(
                        {kv_shared_l[:, :]: make_mp31_sqmma_shared_ab(kv_shared_l[:, :], k_major=True)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    T.sqmma_gemm(q_shared_l, kv_shared_l[:, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for r in T.unroll(2):
                        for u in T.unroll(4):
                            for v in T.vectorized(8):
                                kv_reg_l[r * 32 + u * 8 + v] = kv_shared_l[
                                    (ldg_ty + r * 32) % 8 * (block_i // 8) + (ldg_ty + r * 32) // 8, 64 * u + ldg_tx * 8 + v
                                ]
                    T.call_extern("void", "__musa_tce_commit_group")
                    T.call_extern("void", "__musa_tce_wait_group", 0)
                    T.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_kv0_free)
                    T.barrier_wait(bar_kv1_ready, i_i & 1)
                    T.annotate_layout(
                        {kv_shared_r[:, :]: make_mp31_sqmma_shared_ab(kv_shared_r[:, :], k_major=True)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    T.sqmma_gemm(q_shared_r, kv_shared_r[:, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    T.call_extern("void", "__musa_tce_commit_group")
                    T.barrier_arrive(bar_kv1_read_ready)
                    T.call_extern("void", "__musa_tce_wait_group", 0)
                    T.annotate_layout(
                        {k_tail_shared[:, :]: make_mp31_sqmma_shared_ab(k_tail_shared[:, :], k_major=True)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    T.sqmma_gemm(q_tail_shared, k_tail_shared[:, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    T.call_extern("void", "__musa_tce_commit_group")
                    T.call_extern("void", "__musa_tce_wait_group", 0)
                    T.barrier_arrive(bar_kv1_free)
                    T.copy(m_i, m_i_prev)
                    T.reduce_max(acc_s, m_i, dim=1, clear=False)
                    for h_i in T.Parallel(heads_per_block):
                        m_i[h_i] = T.max(m_i_prev[h_i], m_i[h_i])
                    for h_i in T.Parallel(heads_per_block):
                        alpha_local[h_i] = T.exp2((m_i_prev[h_i] - m_i[h_i]) * sm_scale)
                    for h_i, bi_i in T.Parallel(heads_per_block, block_i):
                        acc_s[h_i, bi_i] = T.exp2(acc_s[h_i, bi_i] * sm_scale - m_i[h_i] * sm_scale)
                    T.reduce_sum(acc_s, sumexp_i, dim=1)
                    for h_i in T.Parallel(heads_per_block):
                        sumexp[h_i] = sumexp[h_i] * alpha_local[h_i] + sumexp_i[h_i]
                    for h_i, d_i in T.Parallel(heads_per_block, dim_qk // 4):
                        acc_o_l_0[h_i, d_i] *= alpha_local[h_i]
                        acc_o_l_1[h_i, d_i] *= alpha_local[h_i]
                    T.copy(alpha_local, alpha_shared)
                    T.copy(acc_s, acc_s_cast)
                    for i, t in T.Parallel(heads_per_block, 8):
                        base = t * lanes_per_vec
                        for l in T.vectorized(lanes_per_vec):
                            scores_shared[i, base + l] = acc_s_cast[i, l * 8 + t]
                    T.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_p_ready)
                    T.annotate_layout(
                        {v_shared_0[:, :]: make_mp31_sqmma_shared_ab(v_shared_0[:, :], k_major=False)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(2):
                        for u in T.unroll(2):
                            for v in T.vectorized(8):
                                v_shared_0[r * 32 + ldg_ty, 64 * u + ldg_tx * 8 + v] = kv_reg_l[r * 32 + u * 8 + v]
                    T.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_vl0_ready)
                    T.barrier_wait(bar_vl0_ready, i_i & 1)
                    T.sqmma_gemm(scores_shared, v_shared_0, acc_o_l_0, policy=T.GemmWarpPolicy.FullRow)
                    T.call_extern("void", "__musa_tce_commit_group")
                    T.annotate_layout(
                        {v_shared_1[:, :]: make_mp31_sqmma_shared_ab(v_shared_1[:, :], k_major=False)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(2):
                        for u in T.unroll(2):
                            for v in T.vectorized(8):
                                v_shared_1[r * 32 + ldg_ty, 64 * u + ldg_tx * 8 + v] = kv_reg_l[r * 32 + (u + 2) * 8 + v]
                    T.call_extern("void", "__musa_tce_wait_group", 0)
                    T.barrier_arrive(bar_vl0_free)
                    T.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_vl1_ready)
                    T.barrier_wait(bar_vl1_ready, i_i & 1)
                    T.sqmma_gemm(scores_shared, v_shared_1, acc_o_l_1, transpose_B=False, policy=T.GemmWarpPolicy.FullRow)
                    T.call_extern("void", "__musa_tce_commit_group")
                    T.call_extern("void", "__musa_tce_wait_group", 0)
                    T.barrier_arrive(bar_vl1_free)
                    T.barrier_arrive(bar_compute_done)
                    T.barrier_wait(bar_compute_done, i_i & 1)
                for h_i in T.Parallel(heads_per_block):
                    if m_i[h_i] > -(2**29):
                        sumexp_inv[h_i] = 1 / sumexp[h_i]
                        max_logits[h_i] = m_i[h_i] * logits_scale
                        sumexp[h_i] = T.log2(sumexp[h_i]) + m_i[h_i] * sm_scale
                    else:
                        sumexp_inv[h_i] = 0
                        max_logits[h_i] = -T.infinity(accum_dtype)
                        sumexp[h_i] = T.infinity(accum_dtype)
                    sum_exp_inv_shared[h_i] = sumexp_inv[h_i]
                    lse_shared[h_i] = sumexp[h_i]
                T.barrier_arrive(bar_final)
                for h_i, d_i in T.Parallel(heads_per_block, dim_qk // 4):
                    acc_o_l_0[h_i, d_i] *= sumexp_inv[h_i]
                    acc_o_l_1[h_i, d_i] *= sumexp_inv[h_i]
                if has_attn_sink:
                    for h_i, d_i in T.Parallel(heads_per_block, dim_qk // 4):
                        if sumexp_inv[h_i] > 0:
                            sink_scale = 1 / (1 + T.exp2(attn_sink[h0 + h_i] * 1.4426950408889634 - sumexp[h_i]))
                            acc_o_l_0[h_i, d_i] *= sink_scale
                            acc_o_l_1[h_i, d_i] *= sink_scale
                for h_i in T.Parallel(heads_per_block):
                    lse[s_i, h0 + h_i] = sumexp[h_i] * 0.6931471805599453
                T.copy(max_logits, max_logits_out[s_i, h0:h1])
                T.copy(acc_o_l_0, output[s_i, h0:h1, 0 : dim_qk // 4])
                T.copy(acc_o_l_1, output[s_i, h0:h1, dim_qk // 4 : dim_qk // 2])
            elif tid >= 256 and tid < 512:
                acc_o_r_0 = T.alloc_fragment([heads_per_block, dim_qk // 4], accum_dtype)
                acc_o_r_1 = T.alloc_fragment([heads_per_block, dim_qk // 4], accum_dtype)
                kv_reg_r = T.alloc_local([64], dtype)
                T.fill(acc_o_r_0, 0)
                T.fill(acc_o_r_1, 0)
                ldg_tx = (tid - 256) % 8
                ldg_ty = (tid - 256) // 8
                for i_i in range(T.ceildiv(topk, block_i)):
                    T.barrier_wait(bar_kv1_read_ready, i_i & 1)
                    for r in T.unroll(2):
                        for u in T.unroll(4):
                            for v in T.vectorized(8):
                                kv_reg_r[r * 32 + u * 8 + v] = kv_shared_r[
                                    (ldg_ty + r * 32) % 8 * (block_i // 8) + (ldg_ty + r * 32) // 8, 64 * u + ldg_tx * 8 + v
                                ]
                    T.call_extern("void", "__musa_lma_wait")
                    T.barrier_wait(bar_vl0_free, i_i & 1)
                    T.barrier_arrive(bar_kv1_free)
                    T.annotate_layout(
                        {v_shared_0[:, :]: make_mp31_sqmma_shared_ab(v_shared_0[:, :], k_major=False)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(2):
                        for u in T.unroll(2):
                            for v in T.vectorized(8):
                                v_shared_0[r * 32 + ldg_ty, 64 * u + ldg_tx * 8 + v] = kv_reg_r[r * 32 + u * 8 + v]
                    T.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_vr0_ready)
                    T.barrier_wait(bar_vr0_ready, i_i & 1)
                    T.barrier_wait(bar_p_ready, i_i & 1)
                    for h_i, d_i in T.Parallel(heads_per_block, dim_qk // 4):
                        acc_o_r_0[h_i, d_i] *= alpha_shared[h_i]
                        acc_o_r_1[h_i, d_i] *= alpha_shared[h_i]
                    T.sqmma_gemm(scores_shared, v_shared_0, acc_o_r_0, policy=T.GemmWarpPolicy.FullRow)
                    T.wait_sqmma()
                    T.barrier_wait(bar_vl1_free, i_i & 1)
                    T.annotate_layout(
                        {v_shared_1[:, :]: make_mp31_sqmma_shared_ab(v_shared_1[:, :], k_major=False)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(2):
                        for u in T.unroll(2):
                            for v in T.vectorized(8):
                                v_shared_1[r * 32 + ldg_ty, 64 * u + ldg_tx * 8 + v] = kv_reg_r[r * 32 + (u + 2) * 8 + v]
                    T.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_vr1_ready)
                    T.barrier_wait(bar_vr1_ready, i_i & 1)
                    T.sqmma_gemm(scores_shared, v_shared_1, acc_o_r_1, policy=T.GemmWarpPolicy.FullRow)
                    T.wait_sqmma()
                    T.barrier_arrive(bar_compute_done)
                    T.barrier_wait(bar_compute_done, i_i & 1)
                T.barrier_wait(bar_final, 0)
                for h_i, d_i in T.Parallel(heads_per_block, dim_qk // 4):
                    acc_o_r_0[h_i, d_i] *= sum_exp_inv_shared[h_i]
                    acc_o_r_1[h_i, d_i] *= sum_exp_inv_shared[h_i]
                if has_attn_sink:
                    for h_i, d_i in T.Parallel(heads_per_block, dim_qk // 4):
                        if sum_exp_inv_shared[h_i] > 0:
                            sink_scale = 1 / (1 + T.exp2(attn_sink[h0 + h_i] * 1.4426950408889634 - lse_shared[h_i]))
                            acc_o_r_0[h_i, d_i] *= sink_scale
                            acc_o_r_1[h_i, d_i] *= sink_scale
                T.copy(acc_o_r_0, output[s_i, h0:h1, dim_qk // 2 : dim_qk // 2 + dim_qk // 4])
                T.copy(acc_o_r_1, output[s_i, h0:h1, dim_qk // 2 + dim_qk // 4 : dim_qk])
            elif tid >= 512:
                T.alloc_local([4], "bool")
                T.alloc_local([4], indices_dtype)
                kperm_mask_local = T.alloc_local([4], "bool")
                kperm_indices_local = T.alloc_local([4], "int32")
                topk_len_local = T.alloc_local([1], indices_dtype)
                ldg_tx = (tid - 512) % 8
                ldg_ty = (tid - 512) // 8
                topk_len_local[0] = topk_length[s_i]
                for i_i in range(T.ceildiv(topk, block_i)):
                    for r in T.unroll(4):
                        kperm_indices_local[r] = indices[
                            s_i, g_i, i_i * block_i + (r * 16 + ldg_ty) % 8 * (block_i // 8) + (r * 16 + ldg_ty) // 8
                        ]
                    for r in T.unroll(4):
                        token_pos = i_i * block_i + (r * 16 + ldg_ty) % 8 * (block_i // 8) + (r * 16 + ldg_ty) // 8
                        kperm_mask_local[r] = (
                            kperm_indices_local[r] >= 0 and kperm_indices_local[r] < seq_len_kv and (token_pos < topk_len_local[0])
                        )
                        kperm_indices_local[r] = T.if_then_else(
                            kperm_mask_local[r], kperm_indices_local[r], seq_len_kv * kv_group * (dim + tail_dim) * 2 + 1
                        )
                    T.barrier_wait(bar_kv0_free, i_i & 1 ^ 1)
                    T.annotate_layout(
                        {kv_shared_l[:, :]: make_mp31_sqmma_shared_ab(kv_shared_l[:, :], k_major=True)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(4):
                        for u in T.unroll(4):
                            for v in T.vectorized(8):
                                T.async_copy(
                                    kv[kperm_indices_local[r], g_i, 64 * u + ldg_tx * 8 + v],
                                    kv_shared_l[r * 16 + ldg_ty, 64 * u + ldg_tx * 8 + v],
                                    src_robust_desc=kv_robust_desc,
                                )
                    for r in T.unroll(4):
                        is_kv_valid[(r * 16 + ldg_ty) % 8 * (block_i // 8) + (r * 16 + ldg_ty) // 8] = kperm_mask_local[r]
                    T.ptx_commit_group()
                    T.ptx_wait_group(0)
                    T.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_kv0_ready)
                    T.barrier_wait(bar_kv1_free, i_i & 1 ^ 1)
                    T.annotate_layout(
                        {kv_shared_r[:, :]: make_mp31_sqmma_shared_ab(kv_shared_r[:, :], k_major=True)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(4):
                        for u in T.unroll(4):
                            for v in T.vectorized(8):
                                pass
                                T.async_copy(
                                    kv[kperm_indices_local[r], g_i, dim_qk // 2 + 64 * u + ldg_tx * 8 + v],
                                    kv_shared_r[r * 16 + ldg_ty, 64 * u + ldg_tx * 8 + v],
                                    src_robust_desc=kv_robust_desc,
                                )
                    T.annotate_layout(
                        {k_tail_shared[:, :]: make_mp31_sqmma_shared_ab(k_tail_shared[:, :], k_major=True)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(4):
                        for v in T.vectorized(8):
                            pass
                            T.async_copy(
                                kv[kperm_indices_local[r], g_i, dim_qk + ldg_tx * 8 + v],
                                k_tail_shared[r * 16 + ldg_ty, ldg_tx * 8 + v],
                                src_robust_desc=kv_robust_desc,
                            )
                    T.ptx_commit_group()
                    T.ptx_wait_group(0)
                    T.barrier_arrive(bar_kv1_ready)

    return dsa_prefill


def tilelang_sparse_mla_prefill_fwd_interface(
    q,
    kv,
    indices,
    sm_scale=None,
    topk_length=None,
    attn_sink=None,
    return_p_sum: bool = False,
    d_v=512,
    threads=640,
    verbose=False,
    return_max_logits: bool = False,
):
    is_casual = False
    assert not return_p_sum, "This kernel file is for fwd only"
    assert q.dtype == torch.bfloat16, "q must be bfloat16"
    assert kv.dtype == torch.bfloat16, "kv must be bfloat16"
    assert indices.dtype == torch.int32, "indices must be int32"
    assert q.is_contiguous() and kv.is_contiguous() and indices.is_contiguous()
    seq_len, heads, dim_plus_tail_dim = q.shape
    seq_len_kv, kv_group, _ = kv.shape
    dim = d_v
    assert kv.shape[-1] == dim_plus_tail_dim
    tail_dim = dim_plus_tail_dim - dim
    _, _, topk = indices.shape
    assert indices.shape == (seq_len, kv_group, topk)
    assert dim == 512, f"V3.2 kernel currently expects d_v=512, got {dim}"
    assert tail_dim == 64, f"V3.2 kernel currently expects tail_dim=64, got {tail_dim}"
    topk_length = require_token_lengths(topk_length, seq_len, topk, q.device, "topk_length")
    kernel = sparse_attention_fwd_kernel(
        heads,
        dim,
        tail_dim,
        topk,
        kv_group=kv_group,
        sm_scale=sm_scale,
        is_causal=is_casual,
        threads=threads,
        has_attn_sink=attn_sink is not None,
    )
    if verbose:
        kernel.show_source()
    attn_sink_arg, _ = optional_prefill_attn_sink(attn_sink, heads, q.device)
    out = kernel(q, kv, indices, topk_length, attn_sink_arg)
    out_tensor, max_logits, lse_tensor = out
    if return_max_logits:
        return (out_tensor, max_logits, lse_tensor)
    return (out_tensor, lse_tensor)
