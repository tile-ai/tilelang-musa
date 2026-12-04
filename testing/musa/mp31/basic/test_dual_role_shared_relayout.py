import pytest
import torch
import tilelang
import tilelang.language as T
import tilelang.testing


def _ref_sparse_mla(q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, d_v: int) -> torch.Tensor:
    """Reference Sparse MLA forward in float32."""
    S, H, DQK = q.shape
    HKV = kv.shape[1]
    assert HKV == 1
    sm_scale = (1.0 / DQK) ** 0.5
    out = torch.empty((S, H, d_v), dtype=torch.float32, device=q.device)
    kv_f = kv[:, 0, :].float()
    for t in range(S):
        idx_t = indices[t, 0]
        valid = (idx_t >= 0) & (idx_t < kv.shape[0])
        safe_idx = torch.where(valid, idx_t, torch.zeros_like(idx_t))
        k_t = kv_f[safe_idx]  # [topk, DQK]
        v_t = k_t[:, :d_v]  # [topk, d_v]
        scores = (q[t].float() @ k_t.T) * sm_scale  # [H, topk]
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[t] = probs @ v_t
    return out.to(q.dtype)


def _make_clean_sparse_mla(
    num_heads: int,
    dim: int,
    tail_dim: int,
    topk: int,
    *,
    block_I: int = 64,
    threads: int = 512,
    num_stages: int = 1,
    hopper_fragment_a: bool = False,
):
    sm_scale = (1.0 / (dim + tail_dim)) ** 0.5 * 1.44269504
    seq_len = T.dynamic("seq_len")
    seq_len_kv = T.dynamic("seq_len_kv")
    H_per_block = 64
    REPLICATE_H = num_heads // H_per_block
    NI = topk // block_I
    BI = block_I
    D = dim
    D_tail = tail_dim
    dtype = "bfloat16"
    accum_dtype = "float"

    @T.prim_func
    def main(
        Q: T.Tensor([seq_len, num_heads, D + D_tail], dtype),
        KV: T.Tensor([seq_len_kv, 1, D + D_tail], dtype),
        Indices: T.Tensor([seq_len, 1, topk], "int32"),
        Output: T.Tensor([seq_len, num_heads, D], dtype),
        Lse: T.Tensor([seq_len, num_heads], accum_dtype),
    ):
        with T.Kernel(seq_len * REPLICATE_H, 1, threads=threads) as (bx, by):
            Q_shared = T.alloc_shared([H_per_block, D], dtype)
            Q_tail_shared = T.alloc_shared([H_per_block, D_tail], dtype)
            KV_shared = T.alloc_shared([BI, D], dtype)
            K_tail_shared = T.alloc_shared([BI, D_tail], dtype)
            if not hopper_fragment_a:
                S_shared = T.alloc_shared([H_per_block, BI], dtype)

            acc_o = T.alloc_fragment([H_per_block, D], accum_dtype)
            acc_s = T.alloc_fragment([H_per_block, BI], accum_dtype)
            acc_s_cast = T.alloc_fragment([H_per_block, BI], dtype)
            sumexp = T.alloc_fragment([H_per_block], accum_dtype)
            sumexp_i = T.alloc_fragment([H_per_block], accum_dtype)
            alpha = T.alloc_fragment([H_per_block], accum_dtype)
            m_i = T.alloc_fragment([H_per_block], accum_dtype)
            m_i_prev = T.alloc_fragment([H_per_block], accum_dtype)
            mask = T.alloc_fragment([BI], "bool")

            g_i = by
            s_i = bx // REPLICATE_H
            H0 = (bx % REPLICATE_H) * H_per_block
            H1 = H0 + H_per_block

            T.copy(Q[s_i, H0:H1, :D], Q_shared)
            T.copy(Q[s_i, H0:H1, D:], Q_tail_shared)
            T.fill(acc_o, 0)
            T.fill(sumexp, 0)
            T.fill(m_i, -(2**30))

            for i_i in T.Pipelined(NI, num_stages=num_stages):
                for bi_i in T.Parallel(BI):
                    idx = Indices[s_i, g_i, i_i * BI + bi_i]
                    mask[bi_i] = (idx >= 0) and (idx < seq_len_kv)
                for bi_i, d_i in T.Parallel(BI, D):
                    idx = Indices[s_i, g_i, i_i * BI + bi_i]
                    valid = (idx >= 0) and (idx < seq_len_kv)
                    safe_idx = T.if_then_else(valid, idx, 0)
                    val = KV[safe_idx, g_i, d_i]
                    KV_shared[bi_i, d_i] = T.if_then_else(valid, val, T.cast(0, dtype))
                for bi_i, d_i in T.Parallel(BI, D_tail):
                    idx = Indices[s_i, g_i, i_i * BI + bi_i]
                    valid = (idx >= 0) and (idx < seq_len_kv)
                    safe_idx = T.if_then_else(valid, idx, 0)
                    K_tail_shared[bi_i, d_i] = T.if_then_else(valid, KV[safe_idx, g_i, D + d_i], T.cast(0, dtype))

                for h_i, bi_i in T.Parallel(H_per_block, BI):
                    acc_s[h_i, bi_i] = T.if_then_else(mask[bi_i], 0, -(2**30))
                T.gemm(Q_shared, KV_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.gemm(Q_tail_shared, K_tail_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

                T.copy(m_i, m_i_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for h_i in T.Parallel(H_per_block):
                    alpha[h_i] = T.exp2((m_i_prev[h_i] - m_i[h_i]) * sm_scale)
                for h_i, bi_i in T.Parallel(H_per_block, BI):
                    acc_s[h_i, bi_i] = T.exp2(acc_s[h_i, bi_i] * sm_scale - m_i[h_i] * sm_scale)
                T.reduce_sum(acc_s, sumexp_i, dim=1)
                for h_i in T.Parallel(H_per_block):
                    sumexp[h_i] = sumexp[h_i] * alpha[h_i] + sumexp_i[h_i]
                for h_i, d_i in T.Parallel(H_per_block, D):
                    acc_o[h_i, d_i] = acc_o[h_i, d_i] * alpha[h_i]
                T.copy(acc_s, acc_s_cast)
                if hopper_fragment_a:
                    T.gemm(acc_s_cast, KV_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.copy(acc_s_cast, S_shared)
                    T.gemm(S_shared, KV_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

            for h_i, d_i in T.Parallel(H_per_block, D):
                acc_o[h_i, d_i] /= sumexp[h_i]
            for h_i in T.Parallel(H_per_block):
                sumexp[h_i] = T.log2(sumexp[h_i]) + m_i[h_i] * sm_scale
            T.copy(acc_o, Output[s_i, H0:H1, :])
            T.copy(sumexp, Lse[s_i, H0:H1])

    return main


def _make_sparse_inputs(S: int = 32, SKV: int = 512, H: int = 128, D: int = 512, D_tail: int = 64, topk: int = 256):
    torch.manual_seed(0)
    q = torch.randn((S, H, D + D_tail), dtype=torch.bfloat16, device="musa")
    kv = torch.randn((SKV, 1, D + D_tail), dtype=torch.bfloat16, device="musa")
    indices = torch.full((S, 1, topk), -1, dtype=torch.int32, device="musa")
    for t in range(S):
        ii = torch.randperm(max(1, min(SKV, (t + 1) * 8)), device="cpu")[:topk]
        indices[t, 0, : len(ii)] = ii.to("musa")
    ref = _ref_sparse_mla(q, kv, indices, d_v=D)
    return q, kv, indices, ref


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_dual_role_shared_relayout_and_hopper_fragment_a():
    S, SKV, H, D, D_tail, topk = 32, 512, 128, 256, 64, 256
    q, kv, indices, ref = _make_sparse_inputs(S, SKV, H, D, D_tail, topk)

    # Stock default (option off) rejects incompatible dual-role SQMMA swizzle on KV_shared
    pf_off = _make_clean_sparse_mla(H, D, D_tail, topk, block_I=64, threads=512, num_stages=1, hopper_fragment_a=False)
    with pytest.raises(Exception):
        tilelang.compile(pf_off, out_idx=[-2, -1], target="musa", execution_backend="tvm_ffi")

    pcfg = {
        "tl.enable_fast_math": True,
        "tl.enable_musa_burst": True,
        "tl.enable_reduce_burst": True,
        "tl.disable_safe_memory_legalize": True,
        "tl.disable_index_type_promotion": True,
        "tl.musa_dual_role_shared_relayout": True,
    }

    for hopper_frag_a in (False, True):
        pf = _make_clean_sparse_mla(H, D, D_tail, topk, block_I=64, threads=512, num_stages=1, hopper_fragment_a=hopper_frag_a)
        kernel = tilelang.compile(pf, out_idx=[-2, -1], target="musa", pass_configs=pcfg, execution_backend="tvm_ffi")
        src = kernel.get_kernel_source()
        assert "KV_shared_relayout_tmp" in src
        for _ in range(5):
            out, _ = kernel(q, kv, indices)
            torch.musa.synchronize()
            assert torch.isfinite(out).all()
            max_abs = float((out.float() - ref.float()).abs().max().item())
            assert max_abs <= 0.02, f"hopper_frag_a={hopper_frag_a} max_abs={max_abs}"


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_asymmetric_bi32_conjugate_inverse_permutation():
    """Verify BI=32 (L=4 != 8, where pi != pi^-1) produces exact results on MP31."""
    S, SKV, H, D, D_tail, topk = 16, 256, 128, 256, 64, 128
    q, kv, indices, ref = _make_sparse_inputs(S, SKV, H, D, D_tail, topk)

    pf = _make_clean_sparse_mla(H, D, D_tail, topk, block_I=32, threads=256, num_stages=0, hopper_fragment_a=False)
    pcfg = {
        "tl.enable_fast_math": True,
        "tl.enable_musa_burst": True,
        "tl.enable_reduce_burst": True,
        "tl.disable_safe_memory_legalize": True,
        "tl.disable_index_type_promotion": True,
        "tl.musa_dual_role_shared_relayout": True,
    }
    kernel = tilelang.compile(pf, out_idx=[-2, -1], target="musa", pass_configs=pcfg, execution_backend="tvm_ffi")
    for _ in range(5):
        out, _ = kernel(q, kv, indices)
        torch.musa.synchronize()
        assert torch.isfinite(out).all()
        max_abs = float((out.float() - ref.float()).abs().max().item())
        assert max_abs <= 0.02, f"BI=32 max_abs={max_abs}"


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_fragment_a_auto_staging_on_non_dual_role_gemm():
    """Verify standalone Fragment-A staging (`T.gemm(A_frag, B_shared, C_frag)`) works without dual-role."""
    M, N, K = 64, 64, 64

    @T.prim_func
    def frag_a_gemm(
        A: T.Tensor((M, K), "bfloat16"),
        B: T.Tensor((K, N), "bfloat16"),
        C: T.Tensor((M, N), "float32"),
    ):
        with T.Kernel(1, threads=128):
            A_frag = T.alloc_fragment((M, K), "bfloat16")
            B_shared = T.alloc_shared((K, N), "bfloat16")
            C_frag = T.alloc_fragment((M, N), "float32")
            T.copy(A, A_frag)
            T.copy(B, B_shared)
            T.clear(C_frag)
            T.gemm(A_frag, B_shared, C_frag, policy=T.GemmWarpPolicy.FullRow)
            T.copy(C_frag, C)

    kernel = tilelang.compile(
        frag_a_gemm,
        out_idx=[-1],
        target="musa",
        pass_configs={"tl.musa_dual_role_shared_relayout": True},
        execution_backend="tvm_ffi",
    )
    torch.manual_seed(0)
    a = torch.randn((M, K), dtype=torch.bfloat16, device="musa")
    b = torch.randn((K, N), dtype=torch.bfloat16, device="musa")
    out = kernel(a, b)
    torch.musa.synchronize()
    ref = a.float() @ b.float()
    assert float((out - ref).abs().max().item()) <= 0.05


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_regular_gemm_untouched_when_enabled():
    """Verify regular single-role GEMM compiles cleanly and matches exact reference when option is enabled."""
    M, N, K = 128, 128, 64

    @T.prim_func
    def std_gemm(
        A: T.Tensor((M, K), "float16"),
        B: T.Tensor((K, N), "float16"),
        C: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(1, threads=128):
            A_s = T.alloc_shared((M, K), "float16")
            B_s = T.alloc_shared((K, N), "float16")
            C_f = T.alloc_fragment((M, N), "float32")
            T.copy(A, A_s)
            T.copy(B, B_s)
            T.clear(C_f)
            T.gemm(A_s, B_s, C_f, policy=T.GemmWarpPolicy.FullRow)
            T.copy(C_f, C)

    kernel = tilelang.compile(
        std_gemm,
        out_idx=[-1],
        target="musa",
        pass_configs={"tl.musa_dual_role_shared_relayout": True},
        execution_backend="tvm_ffi",
    )
    torch.manual_seed(0)
    a = torch.randn((M, K), dtype=torch.float16, device="musa")
    b = torch.randn((K, N), dtype=torch.float16, device="musa")
    out = kernel(a, b)
    torch.musa.synchronize()
    ref = (a.float() @ b.float()).to(torch.float16)
    assert float((out.float() - ref.float()).abs().max().item()) <= 0.05
