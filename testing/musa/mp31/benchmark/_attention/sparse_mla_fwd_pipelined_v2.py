"""Private frozen develop MLA dependency, adapted to current MUSA APIs."""

import torch
import tilelang
import tilelang.testing
from tilelang import language as T
from tilelang.musa.layout import make_mp31_sqmma_shared_ab
from tvm import tirx as tir


@tilelang.jit(
    out_idx=[-2, -1],
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        "tl.enable_musa_burst": True,
        "tl.enable_reduce_burst": True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        "tl.disable_index_type_promotion": True,
    },
    compile_flags=[
        "-fmusa-flush-denormals-to-zero",
        "-fno-signed-zeros",
        "-fno-strict-aliasing",
        "-mllvm",
        "-misched=mtgpu-max-ilp",
        "-mllvm",
        "-mtgpu-if-convert=1",
        "-mllvm",
        "-mtgpu-tiny-offset-hint=1",
        "-mllvm",
        "-misched-recompute-slotindex=1",
        "-mllvm",
        "-mtgpu-combine-fop-instr=1",
    ],
    target="musa",
    execution_backend="tvm_ffi",
)
def sparse_attention_fwd_kernel_v2(num_heads, dim, tail_dim, topk, *, kv_group=1, sm_scale=None, is_causal=True, block_I=64, threads=640):
    assert dim == tilelang.math.next_power_of_2(dim), f"haven't check padding correctness yet, dim={dim}"
    assert tail_dim == tilelang.math.next_power_of_2(tail_dim), f"haven't check padding correctness yet, dim={tail_dim}"
    assert is_causal, "non-casual is not supported"
    assert topk % block_I == 0, "otherwise will load some index=0 thus causing wrong kv to be loaded"
    if sm_scale is None:
        sm_scale = (1.0 / (dim + tail_dim)) ** 0.5 * 1.44269504
    else:
        sm_scale = sm_scale * 1.44269504
    seq_len = T.dynamic("seq_len")
    seq_len_kv = T.dynamic("seq_len_kv")
    head_kv = num_heads // kv_group
    q_shape = [seq_len, num_heads, dim + tail_dim]
    kv_shape = [seq_len_kv, kv_group, dim + tail_dim]
    o_shape = [seq_len, num_heads, dim]
    lse_shape = [seq_len, num_heads]
    indices_shape = [seq_len, kv_group, topk]
    indices_dtype = "int32"
    dtype = "bfloat16"
    accum_dtype = "float"
    H = head_kv
    padded_H = max(tilelang.math.next_power_of_2(head_kv), 64)
    if padded_H != H:
        assert kv_group == 1
    BI = block_I
    tilelang.cdiv(topk, block_I)
    D = dim
    D_tail = tail_dim
    L = block_I // 8
    if head_kv > 64:
        assert head_kv % 64 == 0, "head_kv should be a multiple of 64"
        REPLICATE_H = head_kv // 64
    else:
        REPLICATE_H = 1
    H_per_block = padded_H if REPLICATE_H == 1 else 64

    @T.prim_func
    def main(
        Q: T.Tensor(q_shape, dtype),
        KV: T.Tensor(kv_shape, dtype),
        Indices: T.Tensor(indices_shape, indices_dtype),
        Output: T.Tensor(o_shape, dtype),
        Lse: T.Tensor(lse_shape, accum_dtype),
    ):
        with T.Kernel(seq_len * REPLICATE_H, kv_group, threads=threads) as (bx, by):
            Q_shared_l = T.alloc_shared([H_per_block, D // 2], dtype)
            Q_shared_r = T.alloc_shared([H_per_block, D // 2], dtype)
            KV_shared_l = T.alloc_shared([BI, D // 2], dtype)
            KV_shared_r = T.alloc_shared([BI, D // 2], dtype)
            Q_tail_shared = T.alloc_shared([H_per_block, D_tail], dtype)
            K_tail_shared = T.alloc_shared([BI, D_tail], dtype)
            V_shared_0 = T.alloc_shared([BI, D // 4], dtype)
            V_shared_1 = T.alloc_shared([BI, D // 4], dtype)
            S_shared = T.alloc_shared([H_per_block, BI], dtype)
            sum_exp_inv_shared = T.alloc_shared([H_per_block], accum_dtype)
            alpha_shared = T.alloc_shared([H_per_block], accum_dtype)
            is_kv_valid = T.alloc_shared([BI], "bool", scope="shared")
            T.alloc_shared([BI], "bool", scope="shared")
            bar_q = T.alloc_barrier(arrive_count=512)
            bar_kv0_ready = T.alloc_barrier(arrive_count=128)
            bar_kv1_ready = T.alloc_barrier(arrive_count=128)
            bar_kv1_read_ready = T.alloc_barrier(arrive_count=256)
            bar_kv0_free = T.alloc_barrier(arrive_count=256)
            bar_kv1_free = T.alloc_barrier(arrive_count=512)
            bar_vl0_ready = T.alloc_barrier(arrive_count=256)
            bar_vl1_ready = T.alloc_barrier(arrive_count=256)
            bar_vr0_ready = T.alloc_barrier(arrive_count=256)
            bar_vr1_ready = T.alloc_barrier(arrive_count=256)
            bar_vl0_free = T.alloc_barrier(arrive_count=256)
            bar_vl1_free = T.alloc_barrier(arrive_count=256)
            bar_p_ready = T.alloc_barrier(arrive_count=256)
            bar_final = T.alloc_barrier(arrive_count=256)
            bar_compute_done = T.alloc_barrier(arrive_count=512)
            q_robust_desc = T.make_robust_desc(T.address_of(Q[0, 0, 0]), seq_len * num_heads * (dim + tail_dim) * 2)
            kv_robust_desc = T.make_robust_desc(T.address_of(KV[0, 0, 0]), seq_len_kv * kv_group * (dim + tail_dim) * 2)
            T.sync_threads()
            T.alloc_fragment([BI], "bool")
            g_i = by
            s_i = bx if REPLICATE_H == 1 else bx // REPLICATE_H
            H0 = g_i * padded_H + (0 if REPLICATE_H == 1 else bx % REPLICATE_H * 64)
            H1 = H0 + H_per_block
            tid = T.get_thread_binding()
            if tid < 512:
                T.async_copy(Q[s_i, H0:H1, 0 : D // 2], Q_shared_l, src_robust_desc=q_robust_desc)
                T.async_copy(Q[s_i, H0:H1, D // 2 : D], Q_shared_r, src_robust_desc=q_robust_desc)
                T.async_copy(Q[s_i, H0:H1, D:], Q_tail_shared, src_robust_desc=q_robust_desc)
                tir.call_extern("void", "__musa_memcpy_g2s_commit_group")
                tir.call_extern("void", "__musa_memcpy_g2s_wait_group", 0)
                T.barrier_arrive(bar_q)
                T.barrier_wait(bar_q, 0)
            if tid < 256:
                sumexp = T.alloc_fragment([H_per_block], accum_dtype)
                sumexp_i = T.alloc_fragment([H_per_block], accum_dtype)
                sumexp_inv = T.alloc_fragment([H_per_block], accum_dtype)
                alpha_local = T.alloc_fragment([H_per_block], accum_dtype)
                m_i = T.alloc_fragment([H_per_block], accum_dtype)
                m_i_prev = T.alloc_fragment([H_per_block], accum_dtype)
                acc_s = T.alloc_fragment([H_per_block, BI], accum_dtype)
                acc_s_cast = T.alloc_fragment([H_per_block, BI], dtype)
                acc_o_l_0 = T.alloc_fragment([H_per_block, D // 4], accum_dtype)
                acc_o_l_1 = T.alloc_fragment([H_per_block, D // 4], accum_dtype)
                kv_reg_l = T.alloc_local([64], dtype)
                ldg_tx = tid % 8
                ldg_ty = tid // 8
                T.fill(sumexp, 0)
                T.fill(m_i, -(2**30))
                T.fill(acc_o_l_0, 0)
                T.fill(acc_o_l_1, 0)
                for i_i in range(T.ceildiv(topk, block_I)):
                    T.barrier_wait(bar_kv0_ready, i_i & 1)
                    for h_i, bi_i in T.Parallel(H_per_block, BI):
                        acc_s[h_i, bi_i] = T.if_then_else(is_kv_valid[bi_i % 8 * 8 + bi_i // 8], 0, -(2**30))
                    T.annotate_layout(
                        {KV_shared_l[:, :]: make_mp31_sqmma_shared_ab(KV_shared_l[:, :], k_major=True)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    T.sqmma_gemm(Q_shared_l, KV_shared_l[:, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for r in T.unroll(2):
                        for u in T.unroll(4):
                            for v in T.vectorized(8):
                                kv_reg_l[r * 32 + u * 8 + v] = KV_shared_l[
                                    (ldg_ty + r * 32) % 8 * (block_I // 8) + (ldg_ty + r * 32) // 8, 64 * u + ldg_tx * 8 + v
                                ]
                    tir.call_extern("void", "__musa_tce_commit_group")
                    tir.call_extern("void", "__musa_tce_wait_group", 0)
                    tir.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_kv0_free)
                    T.barrier_wait(bar_kv1_ready, i_i & 1)
                    T.annotate_layout(
                        {KV_shared_r[:, :]: make_mp31_sqmma_shared_ab(KV_shared_r[:, :], k_major=True)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    T.sqmma_gemm(Q_shared_r, KV_shared_r[:, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    tir.call_extern("void", "__musa_tce_commit_group")
                    T.barrier_arrive(bar_kv1_read_ready)
                    tir.call_extern("void", "__musa_tce_wait_group", 0)
                    T.annotate_layout(
                        {K_tail_shared[:, :]: make_mp31_sqmma_shared_ab(K_tail_shared[:, :], k_major=True)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    T.sqmma_gemm(Q_tail_shared, K_tail_shared[:, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    tir.call_extern("void", "__musa_tce_commit_group")
                    tir.call_extern("void", "__musa_tce_wait_group", 0)
                    T.barrier_arrive(bar_kv1_free)
                    T.copy(m_i, m_i_prev)
                    T.reduce_max(acc_s, m_i, dim=1, clear=False)
                    for h_i in T.Parallel(H_per_block):
                        m_i[h_i] = T.max(m_i_prev[h_i], m_i[h_i])
                    for h_i in T.Parallel(H_per_block):
                        alpha_local[h_i] = T.exp2((m_i_prev[h_i] - m_i[h_i]) * sm_scale)
                    for h_i, bi_i in T.Parallel(H_per_block, BI):
                        acc_s[h_i, bi_i] = T.exp2(acc_s[h_i, bi_i] * sm_scale - m_i[h_i] * sm_scale)
                    T.reduce_sum(acc_s, sumexp_i, dim=1)
                    for h_i in T.Parallel(H_per_block):
                        sumexp[h_i] = sumexp[h_i] * alpha_local[h_i] + sumexp_i[h_i]
                    for h_i, d_i in T.Parallel(H_per_block, D // 4):
                        acc_o_l_0[h_i, d_i] *= alpha_local[h_i]
                        acc_o_l_1[h_i, d_i] *= alpha_local[h_i]
                    T.copy(alpha_local, alpha_shared)
                    T.copy(acc_s, acc_s_cast)
                    for i, t in T.Parallel(H_per_block, 8):
                        base = t * L
                        for l in T.vectorized(L):
                            S_shared[i, base + l] = acc_s_cast[i, l * 8 + t]
                    tir.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_p_ready)
                    T.annotate_layout(
                        {V_shared_0[:, :]: make_mp31_sqmma_shared_ab(V_shared_0[:, :], k_major=False)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(2):
                        for u in T.unroll(2):
                            for v in T.vectorized(8):
                                V_shared_0[r * 32 + ldg_ty, 64 * u + ldg_tx * 8 + v] = kv_reg_l[r * 32 + u * 8 + v]
                    tir.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_vl0_ready)
                    T.barrier_wait(bar_vl0_ready, i_i & 1)
                    T.sqmma_gemm(S_shared, V_shared_0, acc_o_l_0, policy=T.GemmWarpPolicy.FullRow)
                    tir.call_extern("void", "__musa_tce_commit_group")
                    T.annotate_layout(
                        {V_shared_1[:, :]: make_mp31_sqmma_shared_ab(V_shared_1[:, :], k_major=False)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(2):
                        for u in T.unroll(2):
                            for v in T.vectorized(8):
                                V_shared_1[r * 32 + ldg_ty, 64 * u + ldg_tx * 8 + v] = kv_reg_l[r * 32 + (u + 2) * 8 + v]
                    tir.call_extern("void", "__musa_tce_wait_group", 0)
                    T.barrier_arrive(bar_vl0_free)
                    tir.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_vl1_ready)
                    T.barrier_wait(bar_vl1_ready, i_i & 1)
                    T.sqmma_gemm(S_shared, V_shared_1, acc_o_l_1, transpose_B=False, policy=T.GemmWarpPolicy.FullRow)
                    tir.call_extern("void", "__musa_tce_commit_group")
                    tir.call_extern("void", "__musa_tce_wait_group", 0)
                    T.barrier_arrive(bar_vl1_free)
                    T.barrier_arrive(bar_compute_done)
                    T.barrier_wait(bar_compute_done, i_i & 1)
                for h_i in T.Parallel(H_per_block):
                    sumexp_inv[h_i] = 1 / sumexp[h_i]
                for h_i in T.Parallel(H_per_block):
                    sum_exp_inv_shared[h_i] = sumexp_inv[h_i]
                T.barrier_arrive(bar_final)
                for h_i, d_i in T.Parallel(H_per_block, D // 4):
                    acc_o_l_0[h_i, d_i] *= sumexp_inv[h_i]
                    acc_o_l_1[h_i, d_i] *= sumexp_inv[h_i]
                for h_i in T.Parallel(H_per_block):
                    sumexp[h_i] = T.log2(sumexp[h_i]) + m_i[h_i] * sm_scale
                T.copy(acc_o_l_0, Output[s_i, H0:H1, 0 : D // 4])
                T.copy(acc_o_l_1, Output[s_i, H0:H1, D // 4 : D // 2])
            elif tid >= 256 and tid < 512:
                acc_o_r_0 = T.alloc_fragment([H_per_block, D // 4], accum_dtype)
                acc_o_r_1 = T.alloc_fragment([H_per_block, D // 4], accum_dtype)
                kv_reg_r = T.alloc_local([64], dtype)
                T.fill(acc_o_r_0, 0)
                T.fill(acc_o_r_1, 0)
                ldg_r_tx = (tid - 256) % 8
                ldg_r_ty = (tid - 256) // 8
                for i_i in range(T.ceildiv(topk, block_I)):
                    T.barrier_wait(bar_kv1_read_ready, i_i & 1)
                    for r in T.unroll(2):
                        for u in T.unroll(4):
                            for v in T.vectorized(8):
                                kv_reg_r[r * 32 + u * 8 + v] = KV_shared_r[
                                    (ldg_r_ty + r * 32) % 8 * (block_I // 8) + (ldg_r_ty + r * 32) // 8, 64 * u + ldg_r_tx * 8 + v
                                ]
                    tir.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_kv1_free)
                    T.barrier_wait(bar_vl0_free, i_i & 1)
                    T.annotate_layout(
                        {V_shared_0[:, :]: make_mp31_sqmma_shared_ab(V_shared_0[:, :], k_major=False)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(2):
                        for u in T.unroll(2):
                            for v in T.vectorized(8):
                                V_shared_0[r * 32 + ldg_r_ty, 64 * u + ldg_r_tx * 8 + v] = kv_reg_r[r * 32 + u * 8 + v]
                    tir.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_vr0_ready)
                    T.barrier_wait(bar_vr0_ready, i_i & 1)
                    T.barrier_wait(bar_p_ready, i_i & 1)
                    for h_i, d_i in T.Parallel(H_per_block, D // 4):
                        acc_o_r_0[h_i, d_i] *= alpha_shared[h_i]
                        acc_o_r_1[h_i, d_i] *= alpha_shared[h_i]
                    T.sqmma_gemm(S_shared, V_shared_0, acc_o_r_0, policy=T.GemmWarpPolicy.FullRow)
                    T.wait_sqmma()
                    T.barrier_wait(bar_vl1_free, i_i & 1)
                    T.annotate_layout(
                        {V_shared_1[:, :]: make_mp31_sqmma_shared_ab(V_shared_1[:, :], k_major=False)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(2):
                        for u in T.unroll(2):
                            for v in T.vectorized(8):
                                V_shared_1[r * 32 + ldg_r_ty, 64 * u + ldg_r_tx * 8 + v] = kv_reg_r[r * 32 + (u + 2) * 8 + v]
                    tir.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_vr1_ready)
                    T.barrier_wait(bar_vr1_ready, i_i & 1)
                    T.sqmma_gemm(S_shared, V_shared_1, acc_o_r_1, policy=T.GemmWarpPolicy.FullRow)
                    T.wait_sqmma()
                    T.barrier_arrive(bar_compute_done)
                    T.barrier_wait(bar_compute_done, i_i & 1)
                T.barrier_wait(bar_final, 0)
                for h_i, d_i in T.Parallel(H_per_block, D // 4):
                    acc_o_r_0[h_i, d_i] *= sum_exp_inv_shared[h_i]
                    acc_o_r_1[h_i, d_i] *= sum_exp_inv_shared[h_i]
                T.copy(acc_o_r_0, Output[s_i, H0:H1, D // 2 : D // 2 + D // 4])
                T.copy(acc_o_r_1, Output[s_i, H0:H1, D // 2 + D // 4 : D])
            elif tid >= 512:
                T.alloc_local([4], "bool")
                T.alloc_local([4], indices_dtype)
                kperm_mask_local = T.alloc_local([4], "bool")
                kperm_indices_local = T.alloc_local([4], "int32")
                ldg_prod_tx = (tid - 512) % 8
                ldg_prod_ty = (tid - 512) // 8
                for i_i in range(T.ceildiv(topk, block_I)):
                    for r in T.unroll(4):
                        kperm_indices_local[r] = Indices[
                            s_i, g_i, i_i * block_I + (r * 16 + ldg_prod_ty) % 8 * (block_I // 8) + (r * 16 + ldg_prod_ty) // 8
                        ]
                    for r in T.unroll(4):
                        kperm_mask_local[r] = kperm_indices_local[r] >= 0 and kperm_indices_local[r] < seq_len_kv
                        kperm_indices_local[r] = T.if_then_else(
                            kperm_mask_local[r], kperm_indices_local[r], seq_len_kv * kv_group * (dim + tail_dim) * 2 + 1
                        )
                    T.barrier_wait(bar_kv0_free, i_i & 1 ^ 1)
                    T.annotate_layout(
                        {KV_shared_l[:, :]: make_mp31_sqmma_shared_ab(KV_shared_l[:, :], k_major=True)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(4):
                        for u in T.unroll(4):
                            for v in T.vectorized(8):
                                T.async_copy(
                                    KV[kperm_indices_local[r], g_i, 64 * u + ldg_prod_tx * 8 + v],
                                    KV_shared_l[r * 16 + ldg_prod_ty, 64 * u + ldg_prod_tx * 8 + v],
                                    src_robust_desc=kv_robust_desc,
                                )
                    for r in T.unroll(4):
                        is_kv_valid[(r * 16 + ldg_prod_ty) % 8 * (block_I // 8) + (r * 16 + ldg_prod_ty) // 8] = kperm_mask_local[r]
                    tir.call_extern("void", "__musa_memcpy_g2s_commit_group")
                    tir.call_extern("void", "__musa_memcpy_g2s_wait_group", 0)
                    tir.call_extern("void", "__musa_lma_wait")
                    T.barrier_arrive(bar_kv0_ready)
                    T.barrier_wait(bar_kv1_free, i_i & 1 ^ 1)
                    T.annotate_layout(
                        {KV_shared_r[:, :]: make_mp31_sqmma_shared_ab(KV_shared_r[:, :], k_major=True)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(4):
                        for u in T.unroll(4):
                            for v in T.vectorized(8):
                                T.async_copy(
                                    KV[kperm_indices_local[r], g_i, D // 2 + 64 * u + ldg_prod_tx * 8 + v],
                                    KV_shared_r[r * 16 + ldg_prod_ty, 64 * u + ldg_prod_tx * 8 + v],
                                    src_robust_desc=kv_robust_desc,
                                )
                    T.annotate_layout(
                        {K_tail_shared[:, :]: make_mp31_sqmma_shared_ab(K_tail_shared[:, :], k_major=True)},
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                    for r in T.unroll(4):
                        for v in T.vectorized(8):
                            T.async_copy(
                                KV[kperm_indices_local[r], g_i, D + ldg_prod_tx * 8 + v],
                                K_tail_shared[r * 16 + ldg_prod_ty, ldg_prod_tx * 8 + v],
                                src_robust_desc=kv_robust_desc,
                            )
                    tir.call_extern("void", "__musa_memcpy_g2s_commit_group")
                    tir.call_extern("void", "__musa_memcpy_g2s_wait_group", 0)
                    T.barrier_arrive(bar_kv1_ready)

    return main


def sparse_mla_fwd_interface(q, kv, indices, sm_scale=None, return_p_sum: bool = False, d_v=512, threads=640, verbose=False):
    is_casual = True
    assert not return_p_sum, "This kernel file is for fwd only"
    assert q.is_contiguous() and kv.is_contiguous() and indices.is_contiguous()
    seq_len, heads, dim_plus_tail_dim = q.shape
    seq_len_kv, kv_group, _ = kv.shape
    dim = d_v
    assert kv.shape[-1] == dim_plus_tail_dim
    tail_dim = dim_plus_tail_dim - dim
    _, _, topk = indices.shape
    assert indices.shape == (seq_len, kv_group, topk)
    assert dim == 512, f"v2 kernel currently expects d_v=512, got {dim}"
    assert tail_dim == 64, f"v2 kernel currently expects tail_dim=64, got {tail_dim}"
    kernel = sparse_attention_fwd_kernel_v2(
        heads, dim, tail_dim, topk, kv_group=kv_group, sm_scale=sm_scale, is_causal=is_casual, threads=threads
    )
    if verbose:
        kernel.show_source()
    out = kernel(q, kv, indices)
    return out


def ref_sparse_mla_fwd_interface(q, kv, indices, sm_scale=None, is_casual=True, d_v=512):
    q = q.float()
    kv = kv.float()
    indices = indices.transpose(0, 1)
    sq, h, dim_q = q.shape
    sk, g, _ = kv.shape
    dim = d_v
    k = kv
    v = kv[..., :dim]
    _, _, dim_v = v.shape
    g_index = g
    h_index = h // g
    compressed_casual_mask = torch.arange(0, sq, dtype=torch.int32, device=q.device).view(-1, 1) >= torch.arange(
        1 - 1, sk * 1, 1, dtype=torch.int32, device=q.device
    ).view(1, -1)
    indices_clamped = torch.where(indices < 0, sk, indices)
    mask = q.new_zeros(g_index, sq, sk + 1, dtype=torch.bool).scatter(2, indices_clamped.long(), 1)
    mask = mask[..., :-1]
    mask = mask & compressed_casual_mask.view(1, sq, sk)
    mask[:, : 1 - 1, 0] = True
    mask = mask.view(g_index, 1, sq, sk)
    q = q.view(sq, g, -1, dim_q)
    score = torch.einsum("mghd,ngd->ghmn", q, k)
    sm_scale = dim_q ** (-0.5) if sm_scale is None else sm_scale
    score = score.masked_fill(~mask, float("-inf")).mul(sm_scale)
    p = score.softmax(dim=-1)
    p = p.view(g_index, h_index, sq, sk)
    p = p.view(g, -1, sq, sk)
    o = torch.einsum("ghmn,ngd->mghd", p.type(v.dtype), v)
    o = o.reshape(sq, h, dim_v)
    return o.to(torch.bfloat16)
