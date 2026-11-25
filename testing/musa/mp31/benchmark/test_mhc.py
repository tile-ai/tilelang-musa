"""MP31 MHC model regressions migrated from frozen develop CI."""

import math

import pytest
import torch
import tilelang
import tilelang.testing
import tilelang.language as T

from testing.musa.mp31.benchmark._tilekernels.mhc.config import _resolve_big_fuse_config
from testing.musa.mp31.benchmark._tilekernels.mhc.pre_big_fuse_kernel import _mhc_pre_big_fuse


pass_configs = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
}
FP32 = "float32"


def is_arch_support_pdl():
    return False


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    "num_tokens,hidden_size,representative",
    [(16, 4096, False), (512, 1280, False), (2048, 4096, False), (8192, 4096, False), (2048, 4096, True), (8192, 4096, True)],
    ids=["16-4096", "512-1280", "2048-4096", "8192-4096", "representative-2048-4096", "representative-8192-4096"],
)
def test_benchmark_pre_big_fuse(num_tokens, hidden_size, representative):
    """Keep all six frozen runner shapes and both input distributions."""
    torch.manual_seed(0)
    hc, splits, repeats = 4, 1, 10
    eps = 1e-6
    g = torch.randn((splits, num_tokens, 24), device="musa")
    q = torch.rand((splits, num_tokens), device="musa")
    scale = torch.randn((3,), device="musa")
    base = torch.randn((24,), device="musa")
    if not representative:
        q *= hc * hidden_size
        scale *= 0.1
        base *= 0.1
    residual = torch.randn((num_tokens, hc, hidden_size), device="musa").bfloat16()
    post = torch.empty((num_tokens, hc), device="musa")
    comb = torch.empty((num_tokens, hc * hc), device="musa")
    out = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device="musa")
    threads, hidden_block, mode = _resolve_big_fuse_config(num_tokens, threads=None, hidden_block=None, pass_config="auto")
    kernel = _mhc_pre_big_fuse(
        hidden_size,
        eps,
        eps,
        eps,
        1.0,
        repeats,
        n_splits=splits,
        mhc_mult=hc,
        threads=threads,
        hidden_block=hidden_block,
        pass_config=mode,
    )
    kernel(g, q, scale, base, residual, post, comb, out)
    torch.musa.synchronize()
    # Original runner only timed execution; compare every output as well.
    # CPU checks avoid making large MUSA isclose reductions part of the oracle.
    g, q, scale, base = (t.cpu() for t in (g, q, scale, base))
    mixes = g.sum(0) * torch.rsqrt(q.sum(0) / (hc * hidden_size) + eps)[:, None]
    pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + eps
    expected_post = torch.sigmoid(mixes[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    expected_comb = (mixes[:, 2 * hc :] * scale[2] + base[2 * hc :]).reshape(num_tokens, hc, hc)
    expected_comb = sinkhorn_normalize_ref(expected_comb, repeats, eps)
    expected_out = (residual.cpu().float() * pre[:, :, None]).sum(1).bfloat16()
    torch.testing.assert_close(post.cpu(), expected_post, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(comb.cpu().reshape(num_tokens, hc, hc), expected_comb, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out.cpu(), expected_out, rtol=0.01, atol=0.02)


@tilelang.jit(target="musa", execution_backend="tvm_ffi", pass_configs=pass_configs)
def hc_split_sinkhorn_kernel(hc: int, sinkhorn_iters: int, eps: float):
    n = T.dynamic("n")
    mix_hc = (2 + hc) * hc
    threads = 64

    ENABLE_PDL = is_arch_support_pdl()

    @T.prim_func
    def hc_split_sinkhorn_kernel_(
        mixes: T.Tensor[(n, mix_hc), FP32],
        hc_scale: T.Tensor[(3,), T.float32],
        hc_base: T.Tensor[(mix_hc,), T.float32],
        pre: T.Tensor[(n, hc), FP32],
        post: T.Tensor[(n, hc), FP32],
        comb: T.Tensor[(n, hc, hc), FP32],
    ):
        with T.Kernel(n, threads=threads) as i:
            if ENABLE_PDL:
                T.pdl_sync()

            mixes_shared = T.alloc_shared(mix_hc, FP32)
            comb_frag = T.alloc_fragment((hc, hc), FP32)
            T.copy(mixes[i, :], mixes_shared)

            for j in T.Parallel(hc):
                pre[i, j] = T.sigmoid(mixes_shared[j] * hc_scale[0] + hc_base[j]) + eps
            for j in T.Parallel(hc):
                post[i, j] = 2 * T.sigmoid(mixes_shared[j + hc] * hc_scale[1] + hc_base[j + hc])
            for j, k in T.Parallel(hc, hc):
                comb_frag[j, k] = mixes_shared[j * hc + k + hc * 2] * hc_scale[2] + hc_base[j * hc + k + hc * 2]

            row_sum = T.alloc_fragment(hc, FP32)
            col_sum = T.alloc_fragment(hc, FP32)

            row_max = T.alloc_fragment(hc, FP32)
            T.reduce_max(comb_frag, row_max, dim=1)
            for j, k in T.Parallel(hc, hc):
                comb_frag[j, k] = T.exp(comb_frag[j, k] - row_max[j])
            T.reduce_sum(comb_frag, row_sum, dim=1)
            for j, k in T.Parallel(hc, hc):
                comb_frag[j, k] = comb_frag[j, k] / row_sum[j] + eps

            T.reduce_sum(comb_frag, col_sum, dim=0)
            for j, k in T.Parallel(hc, hc):
                comb_frag[j, k] = comb_frag[j, k] / (col_sum[k] + eps)

            for _ in T.serial(sinkhorn_iters - 1):
                T.reduce_sum(comb_frag, row_sum, dim=1)
                for j, k in T.Parallel(hc, hc):
                    comb_frag[j, k] = comb_frag[j, k] / (row_sum[j] + eps)
                T.reduce_sum(comb_frag, col_sum, dim=0)
                for j, k in T.Parallel(hc, hc):
                    comb_frag[j, k] = comb_frag[j, k] / (col_sum[k] + eps)

            T.copy(comb_frag, comb[i, :, :])
            if ENABLE_PDL:
                T.pdl_trigger()

    return hc_split_sinkhorn_kernel_


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_split_sinkhorn():
    assert torch.musa.is_available()
    torch.manual_seed(0)
    device = "musa"
    b, s, hc, iters, eps = 2, 3, 4, 20, 1e-6
    mix_hc = (2 + hc) * hc
    scale = torch.randn(3).to(device)
    base = torch.randn(mix_hc).to(device)
    mixes = torch.randn(b * s, mix_hc, device=device)
    pre = torch.empty(b * s, hc, device=device)
    pre = torch.empty(b * s, hc, device=device)
    post = torch.empty_like(pre)
    comb = torch.empty(b * s, hc, hc, device=device)
    kernel = hc_split_sinkhorn_kernel(hc, iters, eps)
    kernel(mixes, scale, base, pre, post, comb)
    torch.musa.synchronize()
    flat = mixes.float()
    rp = torch.sigmoid(flat[:, :hc] * scale[0] + base[:hc]) + eps
    rpost = 2 * torch.sigmoid(flat[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    rc = (flat[:, 2 * hc :] * scale[2] + base[2 * hc :]).reshape(-1, hc, hc)
    rc = torch.exp(rc - rc.amax(2, keepdim=True))
    rc = rc / rc.sum(2, keepdim=True) + eps
    rc = rc / (rc.sum(1, keepdim=True) + eps)
    for _ in range(iters - 1):
        rc = rc / (rc.sum(2, keepdim=True) + eps)
        rc = rc / (rc.sum(1, keepdim=True) + eps)
    for n, a, e in (("pre", pre, rp), ("post", post, rpost), ("comb", comb, rc)):
        torch.testing.assert_close(a.cpu(), e.cpu(), rtol=1e-4, atol=1e-5)
        er = (a - e).abs()
        rr = er / (e.abs() + 1e-5)
        print(f"{n}: max_abs={er.max().item():.10g}, max_rel={rr.max().item():.10g}")
    from tilelang.profiler import do_bench

    ms = do_bench(lambda: kernel(mixes, scale, base, pre, post, comb), rep=10, warmup=2)
    io_bytes = sum(t.numel() * t.element_size() for t in (mixes, scale, base, pre, post, comb))
    flops = b * s * hc * hc * iters * 4
    print(
        f"[PERF] case=hc_split_sinkhorn avg_time_ms={ms:.3f} bandwidth_TBps={io_bytes / (ms * 1e-3) / 1e12:.6f} tflops={flops / (ms * 1e-3) / 1e12:.6f}"
    )
    print("PASS: MUSA TileLang Sinkhorn vs PyTorch reference")


@tilelang.jit(
    target="musa",
    execution_backend="tvm_ffi",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
    },
)
def mhc_fused_post_pre_fma_tilelang(
    prev_comb_mix,
    prev_residual,
    prev_post_mix,
    hidden_in,
    pre_fn,
    mixes_partial_out,
    sqrsum_partial_out,
    cur_residual_out,
    hc: int,
    hidden_size: int,
    num_mix_outputs: int,
    n_thr: int = 256,
    tile_mix_outputs: int = 1,
    split_k: int = 1,
):
    num_tokens = T.dynamic("num_tokens")
    split_k = T.dynamic("split_k")

    hidden_per_split = (hidden_size + split_k - 1) // split_k
    num_mix_output_tiles = (num_mix_outputs + tile_mix_outputs - 1) // tile_mix_outputs

    prev_comb_mix: T.Tensor((num_tokens, hc, hc), T.float32)
    prev_residual: T.Tensor((num_tokens, hc, hidden_size), T.bfloat16)
    prev_post_mix: T.Tensor((num_tokens, hc), T.float32)
    hidden_in: T.Tensor((num_tokens, hidden_size), T.bfloat16)
    pre_fn: T.Tensor((num_mix_outputs, hc, hidden_size), T.float32)

    mixes_partial_out: T.Tensor((split_k, num_tokens, num_mix_outputs), T.float32)
    sqrsum_partial_out: T.Tensor((split_k, num_tokens), T.float32)
    cur_residual_out: T.Tensor((num_tokens, hc, hidden_size), T.bfloat16)

    hidden_iters_per_thread = (hidden_per_split + n_thr - 1) // n_thr
    num_warps = n_thr // 32

    ENABLE_PDL = is_arch_support_pdl()

    # CTA assignment:
    #   token_idx           : this CTA handles one token.
    #   mix_output_tile_idx : this CTA handles a small tile of mix output columns.
    #                          For HC=4, num_mix_outputs = 24:
    #                            [0:4]   -> pre logits
    #                            [4:8]   -> post logits
    #                            [8:24]  -> comb logits
    #   hidden_split_idx    : this CTA handles one split of the hidden dimension.
    #
    # Thread assignment inside one CTA:
    #   Each thread owns several hidden positions in this hidden split:
    #     hidden_idx = hidden_split_start + hidden_iter * n_thr + thread_idx
    #
    # For each owned hidden_idx, the thread computes:
    #   1. post result: cur_residual[token, :, hidden_idx]
    #   2. sqrsum partial for pre RMS
    #   3. GEMM partial for several mix output columns
    with T.Kernel(
        num_tokens,
        num_mix_output_tiles,
        split_k,
        threads=n_thr,
    ) as (token_idx, mix_output_tile_idx, hidden_split_idx):
        thread_idx = T.get_thread_binding()
        warp_idx = T.get_warp_idx()
        lane_idx = T.get_lane_idx()

        warp_partials = T.alloc_shared((num_warps, tile_mix_outputs + 1), T.float32)
        post_mix_smem = T.alloc_shared((hc,), T.float32)
        comb_mix_smem = T.alloc_shared((hc, hc), T.float32)

        post_mix_for_token = T.alloc_local((hc,), T.float32)
        comb_mix_for_token = T.alloc_local((hc, hc), T.float32)

        mix_acc = T.alloc_local((tile_mix_outputs,), T.float32)
        sqrsum_acc = T.alloc_local((1,), T.float32)
        cur_residual_values = T.alloc_local((hc,), T.float32)

        T.clear(mix_acc)
        T.clear(sqrsum_acc)

        hidden_split_start = hidden_split_idx * hidden_per_split

        if ENABLE_PDL:
            T.pdl_sync()

        # Load post/comb coefficients for this token.
        #
        # PyTorch equivalent:
        #   post = prev_post_mix[token_idx]      # [HC]
        #   comb = prev_comb_mix[token_idx]      # [HC, HC]
        T.copy(prev_post_mix[token_idx, 0], post_mix_smem)
        T.copy(prev_comb_mix[token_idx, 0, 0], comb_mix_smem)

        for route_idx in T.unroll(hc):
            post_mix_for_token[route_idx] = post_mix_smem[route_idx]

        for old_route_idx in T.unroll(hc):
            for new_route_idx in T.unroll(hc):
                comb_mix_for_token[old_route_idx, new_route_idx] = comb_mix_smem[old_route_idx, new_route_idx]

        for hidden_iter in T.serial(hidden_iters_per_thread):
            hidden_idx = hidden_split_start + hidden_iter * n_thr + thread_idx

            if hidden_idx < hidden_size:
                # Step A: fused post.
                #
                # PyTorch equivalent:
                #   cur_residual =
                #       post.unsqueeze(-1) * hidden_in.unsqueeze(1)
                #       + (
                #           comb.unsqueeze(-1)
                #           * prev_residual.unsqueeze(2)
                #         ).sum(dim=1)
                #
                # Scalar form for this token and this hidden position:
                #   cur_residual[j, h]
                #     = post[j] * hidden_in[h]
                #     + sum_k comb[k, j] * prev_residual[k, h]
                for new_route_idx in T.unroll(hc):
                    cur_residual_values[new_route_idx] = post_mix_for_token[new_route_idx] * hidden_in[token_idx, hidden_idx]

                    for old_route_idx in T.unroll(hc):
                        cur_residual_values[new_route_idx] += (
                            comb_mix_for_token[old_route_idx, new_route_idx] * prev_residual[token_idx, old_route_idx, hidden_idx]
                        )

                # Match the unfused path:
                #   mhc_post writes bf16 residual,
                #   then mhc_pre reads bf16 residual.
                for route_idx in T.unroll(hc):
                    cur_residual_values[route_idx] = T.bfloat16(cur_residual_values[route_idx])

                # Step B1: pre sqrsum partial.
                #
                # PyTorch equivalent:
                #   x_flat = cur_residual.reshape(T, HC * H).float()
                #   sqrsum = (x_flat * x_flat).sum(dim=-1)
                #
                # Only mix_output_tile_idx == 0 writes cur_residual and sqrsum,
                # otherwise different output-column CTAs would duplicate this work.
                if mix_output_tile_idx == 0:
                    for route_idx in T.unroll(hc):
                        cur_residual_out[token_idx, route_idx, hidden_idx] = cur_residual_values[route_idx]
                        sqrsum_acc[0] += cur_residual_values[route_idx] * cur_residual_values[route_idx]

                # Step B2: pre GEMM partial.
                #
                # PyTorch equivalent:
                #   mixes = F.linear(x_flat, fn)
                #
                # Scalar form:
                #   mixes[token, o] +=
                #       pre_fn[o, route, hidden] * cur_residual[route, hidden]
                #
                # This CTA computes only tile_mix_outputs columns of mixes.
                for tile_col_idx in T.unroll(tile_mix_outputs):
                    mix_output_idx = mix_output_tile_idx * tile_mix_outputs + tile_col_idx

                    if mix_output_idx < num_mix_outputs:
                        for route_idx in T.unroll(hc):
                            mix_acc[tile_col_idx] += pre_fn[mix_output_idx, route_idx, hidden_idx] * cur_residual_values[route_idx]

        # Reduce thread partials inside each warp.
        for tile_col_idx in T.unroll(tile_mix_outputs):
            mix_acc[tile_col_idx] = T.warp_reduce_sum(mix_acc[tile_col_idx])

        if mix_output_tile_idx == 0:
            sqrsum_acc[0] = T.warp_reduce_sum(sqrsum_acc[0])

        # One lane per warp writes warp-level partials to shared memory.
        if lane_idx == 0:
            for tile_col_idx in T.unroll(tile_mix_outputs):
                warp_partials[warp_idx, tile_col_idx] = mix_acc[tile_col_idx]

            if mix_output_tile_idx == 0:
                warp_partials[warp_idx, tile_mix_outputs] = sqrsum_acc[0]

        T.sync_threads()

        # Reduce across warps and write split partials.
        #
        # The full PyTorch result would be:
        #   mixes = F.linear(cur_residual.reshape(T, HC * H), fn)
        #   sqrsum = (cur_residual.float() ** 2).sum(dim=(1, 2))
        #
        # This kernel is split along hidden, so each CTA writes only:
        #   mixes_partial_out[hidden_split_idx, token, o]
        #   sqrsum_partial_out[hidden_split_idx, token]
        #
        # Later mhc_pre_big_fuse does:
        #   mixes = mixes_partial_out.sum(dim=0)
        #   sqrsum = sqrsum_partial_out.sum(dim=0)
        #   rms = rsqrt(sqrsum / (HC * H) + eps)
        #   mixes *= rms
        #   mixes -> pre/post/comb
        #   layer_input = sum_j pre[j] * cur_residual[j]
        if warp_idx == 0:
            for tile_col_idx in T.unroll(tile_mix_outputs):
                mix_output_idx = mix_output_tile_idx * tile_mix_outputs + tile_col_idx

                if mix_output_idx < num_mix_outputs and lane_idx == tile_col_idx:
                    mix_output_partial = T.alloc_var(T.float32, init=0.0)

                    for reduce_warp_idx in T.unroll(num_warps):
                        mix_output_partial += warp_partials[reduce_warp_idx, tile_col_idx]

                    mixes_partial_out[hidden_split_idx, token_idx, mix_output_idx] = mix_output_partial

            if mix_output_tile_idx == 0 and lane_idx == 0:
                sqrsum_partial = T.alloc_var(T.float32, init=0.0)

                for reduce_warp_idx in T.unroll(num_warps):
                    sqrsum_partial += warp_partials[reduce_warp_idx, tile_mix_outputs]

                sqrsum_partial_out[hidden_split_idx, token_idx] = sqrsum_partial

        if ENABLE_PDL:
            T.pdl_trigger()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_fused_post_pre_fma():
    """Run a small end-to-end MUSA-vs-PyTorch check for this operator."""

    assert torch.musa.is_available(), "MUSA device is required"
    torch.manual_seed(3)
    device = "musa"
    tokens, hidden, hc, outputs, split_k = 2, 256, 4, 24, 1
    prev_comb = torch.randn(tokens, hc, hc).to(device)
    prev_res = torch.randn(tokens, hc, hidden, dtype=torch.bfloat16).to(device)
    prev_post = torch.randn(tokens, hc).to(device)
    hidden_in = torch.randn(tokens, hidden, dtype=torch.bfloat16).to(device)
    pre_fn = torch.randn(outputs, hc, hidden).to(device)
    mixes = torch.empty(split_k, tokens, outputs, device=device)
    sqrsum = torch.empty(split_k, tokens, device=device)
    cur = torch.empty(tokens, hc, hidden, device=device, dtype=torch.bfloat16)

    mhc_fused_post_pre_fma_tilelang(
        prev_comb,
        prev_res,
        prev_post,
        hidden_in,
        pre_fn,
        mixes,
        sqrsum,
        cur,
        hc,
        hidden,
        outputs,
        n_thr=128,
        tile_mix_outputs=1,
        split_k=split_k,
    )
    torch.musa.synchronize()

    ref_cur = (prev_post[:, :, None] * hidden_in.float()[:, None, :] + torch.einsum("tij,tih->tjh", prev_comb, prev_res.float())).to(
        torch.bfloat16
    )
    ref_sqrsum = (ref_cur.float() ** 2).sum((1, 2))
    ref_mixes = torch.einsum("tch,och->to", ref_cur.float(), pre_fn)
    for name, actual, expected in (
        ("cur_residual", cur, ref_cur),
        ("sqrsum", sqrsum[0], ref_sqrsum),
        ("mixes", mixes[0], ref_mixes),
    ):
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0.01, atol=0.02)
        error = (actual.float() - expected.float()).abs()
        relative = error / (expected.float().abs() + 1e-5)
        print(f"{name}: max_abs={error.max().item():.10g}, max_rel={relative.max().item():.10g}")
    from tilelang.profiler import do_bench

    ms = do_bench(
        lambda: mhc_fused_post_pre_fma_tilelang(
            prev_comb,
            prev_res,
            prev_post,
            hidden_in,
            pre_fn,
            mixes,
            sqrsum,
            cur,
            hc,
            hidden,
            outputs,
            n_thr=128,
            tile_mix_outputs=1,
            split_k=split_k,
        ),
        rep=10,
        warmup=2,
    )
    io_bytes = sum(t.numel() * t.element_size() for t in (prev_comb, prev_res, prev_post, hidden_in, pre_fn, mixes, sqrsum, cur))
    flops = 2 * tokens * hc * hc * hidden + 2 * tokens * hc * hidden + 2 * tokens * outputs * hc * hidden
    print(
        f"[PERF] case=mhc_fused_post_pre_fma avg_time_ms={ms:.3f} bandwidth_TBps={io_bytes / (ms * 1e-3) / 1e12:.6f} tflops={flops / (ms * 1e-3) / 1e12:.6f}"
    )
    print("PASS: MUSA TileLang fused_post_pre_fma vs PyTorch reference")


@tilelang.jit(
    target="musa",
    execution_backend="tvm_ffi",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
    },
)
def mhc_post_tilelang(a, b, c, d, x, hc: int, hidden: int, n_thr: int = 128, h_blk: int = 1024):
    n = T.dynamic("num_tokens")
    h = hidden

    h_blk = math.gcd(hidden, h_blk)
    a: T.Tensor((n, hc, hc), T.float32)
    b: T.Tensor((n, hc, h), T.bfloat16)
    c: T.Tensor((n, hc), T.float32)
    d: T.Tensor((n, h), T.bfloat16)
    x: T.Tensor((n, hc, h), T.bfloat16)

    ENABLE_PDL = is_arch_support_pdl()
    with T.Kernel(n, threads=n_thr) as i_n:
        if ENABLE_PDL:
            T.pdl_sync()

        x_shared = T.alloc_shared((hc, h_blk), T.bfloat16)
        b_shared = T.alloc_shared((hc, h_blk), T.bfloat16)
        d_shared = T.alloc_shared(h_blk, T.bfloat16)

        x_local = T.alloc_fragment((hc, h_blk), T.float32)
        b_local = T.alloc_fragment((hc, h_blk), T.float32)
        d_local = T.alloc_fragment(h_blk, T.float32)

        a_local = T.alloc_fragment((hc, hc), T.float32)
        c_local = T.alloc_fragment(hc, T.float32)
        T.copy(a[i_n, 0, 0], a_local)
        T.copy(c[i_n, 0], c_local)

        for i0_h in T.Pipelined(T.ceildiv(h, h_blk), num_stages=2):
            T.copy(b[i_n, 0, i0_h * h_blk], b_shared)
            T.copy(d[i_n, i0_h * h_blk], d_shared)

            T.copy(b_shared, b_local)
            T.copy(d_shared, d_local)
            for i_hco, i1_h in T.Parallel(hc, h_blk):
                x_local[i_hco, i1_h] = c_local[i_hco] * d_local[i1_h]
                for i_hci in T.serial(hc):
                    x_local[i_hco, i1_h] += a_local[i_hci, i_hco] * b_local[i_hci, i1_h]
            T.copy(x_local, x_shared)

            T.copy(x_shared, x[i_n, 0, i0_h * h_blk])

        if ENABLE_PDL:
            T.pdl_trigger()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mhc_post():
    assert torch.musa.is_available()
    torch.manual_seed(0)
    device = "musa"
    n, hc, h = 2, 4, 128
    a = torch.randn(n, hc, hc).to(device)
    b = torch.randn(n, hc, h, dtype=torch.bfloat16).to(device)
    c = torch.randn(n, hc).to(device)
    d = torch.randn(n, h, dtype=torch.bfloat16).to(device)
    out = torch.empty(n, hc, h, device=device, dtype=torch.bfloat16)
    mhc_post_tilelang(a, b, c, d, out, hc, h)
    torch.musa.synchronize()
    ref = torch.einsum("nij,nih->njh", a.float(), b.float()) + c.float().unsqueeze(-1) * d.float().unsqueeze(1)
    torch.testing.assert_close(out.cpu(), ref.bfloat16().cpu(), rtol=0.01, atol=0.02)
    er = (out.float() - ref).abs()
    rr = er / (ref.abs() + 1e-5)
    print(f"max_abs={er.max().item():.10g}, max_rel={rr.max().item():.10g}")
    from tilelang.profiler import do_bench

    ms = do_bench(lambda: mhc_post_tilelang(a, b, c, d, out, hc, h), rep=10, warmup=2)
    io_bytes = sum(t.numel() * t.element_size() for t in (a, b, c, d, out))
    flops = 2 * n * hc * hc * h + 2 * n * hc * h
    print(
        f"[PERF] case=mhc_post avg_time_ms={ms:.3f} bandwidth_TBps={io_bytes / (ms * 1e-3) / 1e12:.6f} tflops={flops / (ms * 1e-3) / 1e12:.6f}"
    )
    print("PASS: MUSA TileLang mhc_post vs PyTorch reference")


@tilelang.jit(
    target="musa",
    execution_backend="tvm_ffi",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
    },
)
def mhc_pre_big_fuse_tilelang(
    gemm_out_mul,
    gemm_out_sqrsum,
    hc_scale,
    hc_base,
    residual,
    post_mix,
    comb_mix,
    layer_input,
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 16,
    hc_mult: int = 4,
    gemm_last_dim: int = -1,
):
    num_tokens = T.dynamic("num_tokens")
    hc_mult3 = hc_mult * (2 + hc_mult)
    if gemm_last_dim < 0:
        gemm_last_dim = hc_mult3
    hidden_block = math.gcd(512, hidden_size)

    gemm_out_mul: T.Tensor[[n_splits, num_tokens, gemm_last_dim], T.float32]
    gemm_out_sqrsum: T.Tensor[[n_splits, num_tokens], T.float32]
    hc_scale: T.Tensor[[3], T.float32]
    hc_base: T.Tensor[[hc_mult3], T.float32]
    residual: T.Tensor[[num_tokens, hc_mult, hidden_size], T.bfloat16]
    post_mix: T.Tensor[[num_tokens, hc_mult], T.float32]
    comb_mix: T.Tensor[[num_tokens, hc_mult * hc_mult], T.float32]
    layer_input: T.Tensor[[num_tokens, hidden_size], T.bfloat16]

    ENABLE_PDL = is_arch_support_pdl()
    with T.Kernel(num_tokens, threads=96) as i:
        rms = T.alloc_fragment(1, T.float32)
        mixes = T.alloc_fragment(hc_mult3, T.float32)
        T.clear(mixes)
        rms[0] = 0

        if ENABLE_PDL:
            T.pdl_sync()

        for i_split in T.serial(n_splits):
            rms[0] += gemm_out_sqrsum[i_split, i]
        rms[0] = T.rsqrt(rms[0] / (hc_mult * hidden_size) + rms_eps)
        for j in T.Parallel(hc_mult3):
            mixes[j] = 0
            for i_split in T.serial(n_splits):
                mixes[j] += gemm_out_mul[i_split, i, j]
            mixes[j] *= rms[0]
        mixes_shared = T.alloc_shared(hc_mult3, T.float32)
        T.copy(mixes, mixes_shared)

        if T.get_thread_binding() < 32:
            cm = T.alloc_fragment((hc_mult, hc_mult), T.float32)
            for j in T.Parallel(hc_mult):
                post_mix[i, j] = T.sigmoid(mixes_shared[j + hc_mult] * hc_scale[1] + hc_base[j + hc_mult]) * hc_post_mult_value
            for j, k in T.Parallel(hc_mult, hc_mult):
                cm[j, k] = mixes_shared[j * hc_mult + k + hc_mult * 2] * hc_scale[2] + hc_base[j * hc_mult + k + hc_mult * 2]

            row_sum = T.alloc_fragment(hc_mult, T.float32)
            col_sum = T.alloc_fragment(hc_mult, T.float32)

            row_max = T.alloc_fragment(hc_mult, T.float32)
            T.reduce_max(cm, row_max, dim=1)
            for j, k in T.Parallel(hc_mult, hc_mult):
                cm[j, k] = T.exp(cm[j, k] - row_max[j])
            T.reduce_sum(cm, row_sum, dim=1)
            for j, k in T.Parallel(hc_mult, hc_mult):
                cm[j, k] = cm[j, k] / row_sum[j] + hc_sinkhorn_eps

            T.reduce_sum(cm, col_sum, dim=0)
            for j, k in T.Parallel(hc_mult, hc_mult):
                cm[j, k] = cm[j, k] / (col_sum[k] + hc_sinkhorn_eps)

            for _ in T.serial(sinkhorn_repeat - 1):
                T.reduce_sum(cm, row_sum, dim=1)
                for j, k in T.Parallel(hc_mult, hc_mult):
                    cm[j, k] = cm[j, k] / (row_sum[j] + hc_sinkhorn_eps)

                T.reduce_sum(cm, col_sum, dim=0)
                for j, k in T.Parallel(hc_mult, hc_mult):
                    cm[j, k] = cm[j, k] / (col_sum[k] + hc_sinkhorn_eps)

            for j, k in T.Parallel(hc_mult, hc_mult):
                comb_mix[i, j * hc_mult + k] = cm[j, k]
        else:
            pre_mix_shared = T.alloc_shared(hc_mult, T.float32)
            for j in T.Parallel(hc_mult):
                pre_mix_shared[j] = (
                    T.sigmoid(
                        mixes_shared[j] * hc_scale[0] + hc_base[j],
                    )
                    + hc_pre_eps
                )
            for i0_h in T.Pipelined(hidden_size // hidden_block, num_stages=2):
                xs = T.alloc_shared((hc_mult, hidden_block), T.float32)
                xl = T.alloc_fragment((hc_mult, hidden_block), T.float32)
                T.copy(residual[i, 0, i0_h * hidden_block], xs)
                T.copy(xs, xl)

                ol = T.alloc_fragment(hidden_block, T.float32)
                T.clear(ol)

                for i_hc in T.serial(hc_mult):
                    pre = pre_mix_shared[i_hc]
                    for i1_h in T.Parallel(hidden_block):
                        ol[i1_h] += pre * xl[i_hc, i1_h]

                T.copy(ol, layer_input[i, i0_h * hidden_block])

        if ENABLE_PDL:
            T.pdl_trigger()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_pre_big_fuse():
    assert torch.musa.is_available()
    torch.manual_seed(0)
    device = "musa"
    t, h, hc, splits = 2, 256, 4, 1
    hc3 = hc * (2 + hc)
    rms_eps, pre_eps, sink_eps = 1e-5, 1e-6, 1e-6
    repeats, post_mult = 3, 2.0
    g = torch.randn(splits, t, hc3).to(device)
    q = torch.rand(splits, t).to(device)
    scale = torch.randn(3).to(device)
    base = torch.randn(hc3).to(device)
    residual = torch.randn(t, hc, h, dtype=torch.bfloat16).to(device)

    post = torch.empty(t, hc, device=device)
    comb = torch.empty(t, hc * hc, device=device)
    out = torch.empty(t, h, device=device, dtype=torch.bfloat16)

    mhc_pre_big_fuse_tilelang(
        g,
        q,
        scale,
        base,
        residual,
        post,
        comb,
        out,
        h,
        rms_eps,
        pre_eps,
        sink_eps,
        post_mult,
        repeats,
        splits,
        hc,
        hc3,
    )
    torch.musa.synchronize()

    rms = torch.rsqrt(q.sum(0) / (hc * h) + rms_eps)
    mixes = g.sum(0) * rms[:, None]
    ref_post = post_mult * torch.sigmoid(mixes[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    ref_pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + pre_eps
    ref_out = (ref_pre[:, :, None] * residual.float()).sum(1).to(torch.bfloat16)

    ref_comb = (mixes[:, 2 * hc :] * scale[2] + base[2 * hc :]).reshape(t, hc, hc)
    ref_comb = torch.exp(ref_comb - ref_comb.amax(dim=2, keepdim=True))
    ref_comb = ref_comb / ref_comb.sum(dim=2, keepdim=True) + sink_eps
    ref_comb = ref_comb / (ref_comb.sum(dim=1, keepdim=True) + sink_eps)
    for _ in range(repeats - 1):
        ref_comb = ref_comb / (ref_comb.sum(dim=2, keepdim=True) + sink_eps)
        ref_comb = ref_comb / (ref_comb.sum(dim=1, keepdim=True) + sink_eps)

    for name, actual, expected in (
        ("post_mix", post, ref_post),
        ("comb_mix", comb.reshape(t, hc, hc), ref_comb),
        ("layer_input", out, ref_out),
    ):
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0.01, atol=0.02)
        error = (actual.float() - expected.float()).abs()
        relative = error / (expected.float().abs() + 1e-5)
        print(f"{name}: max_abs={error.max().item():.10g}, max_rel={relative.max().item():.10g}")
    from tilelang.profiler import do_bench

    ms = do_bench(
        lambda: mhc_pre_big_fuse_tilelang(
            g, q, scale, base, residual, post, comb, out, h, rms_eps, pre_eps, sink_eps, post_mult, repeats, splits, hc, hc3
        ),
        rep=10,
        warmup=2,
    )
    io_bytes = sum(t.numel() * t.element_size() for t in (g, q, scale, base, residual, post, comb, out))
    flops = 2 * t * hc * h + 2 * t * hc * hc * h + 2 * t * hc3
    print(
        f"[PERF] case=mhc_pre_big_fuse avg_time_ms={ms:.3f} bandwidth_TBps={io_bytes / (ms * 1e-3) / 1e12:.6f} tflops={flops / (ms * 1e-3) / 1e12:.6f}"
    )
    print("PASS: MUSA TileLang pre_big_fuse vs PyTorch reference")


@tilelang.jit(target="musa", execution_backend="tvm_ffi")
def mhc_pre_gemm_sqrsum_tilelang(
    x,
    fn,
    out,
    sqrsum,
    hc_mult3: int,
    hc_hidden_size: int,
    token_block: int = 32,
    hidden_block: int = 256,
):
    assert hc_mult3 <= 32
    num_tokens = T.dynamic("num_tokens")
    assert hc_hidden_size % hidden_block == 0

    x: T.Tensor((num_tokens, hc_hidden_size), T.bfloat16)
    fn: T.Tensor((hc_mult3, hc_hidden_size), T.float32)
    out: T.Tensor((num_tokens, hc_mult3), T.float32)
    sqrsum: T.Tensor((num_tokens), T.float32)

    ENABLE_PDL = is_arch_support_pdl()
    with T.Kernel(T.ceildiv(num_tokens, token_block)) as px:
        out_frag = T.alloc_fragment((token_block, 32), T.float32)
        sqrsum_part = T.alloc_fragment((token_block, 4), T.float32)
        T.clear(out_frag)
        T.clear(sqrsum_part)
        if ENABLE_PDL:
            T.pdl_sync()
        for pz in T.Pipelined(hc_hidden_size // hidden_block, num_stages=2):
            x_smem = T.alloc_shared((token_block, hidden_block), T.float32)
            fn_smem = T.alloc_shared((32, hidden_block), T.float32)

            T.copy(x[px * token_block, pz * hidden_block], x_smem)
            T.copy(fn[0, pz * hidden_block], fn_smem)

            x_frag = x_smem

            for jj in T.serial(hidden_block // 4):
                for i, j in T.Parallel(token_block, 4):
                    sqrsum_part[i, j] += x_frag[i, jj * 4 + j] * x_frag[i, jj * 4 + j]

            T.gemm(
                x_frag,
                fn_smem,
                out_frag,
                transpose_A=False,
                transpose_B=True,
                clear_accum=False,
            )
        sqrsum_l = T.alloc_fragment(token_block, T.float32)
        T.reduce_sum(sqrsum_part, sqrsum_l)
        for i in T.Parallel(token_block):
            sqrsum[px * token_block + i] = sqrsum_l[i]
        for i, j in T.Parallel(token_block, 32):
            if j < hc_mult3:
                out[px * token_block + i, j] = out_frag[i, j]
        if ENABLE_PDL:
            T.pdl_trigger()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_pre_gemm_sqrsum():
    assert torch.musa.is_available()
    torch.manual_seed(1)
    device = "musa"
    t, d, o = 4, 256, 32
    x = torch.randn(t, d, dtype=torch.bfloat16).to(device)
    fn = torch.randn(o, d).to(device)
    out = torch.empty(t, o, device=device)
    sq = torch.empty(t, device=device)
    mhc_pre_gemm_sqrsum_tilelang(x, fn, out, sq, o, d, token_block=32, hidden_block=256)
    torch.musa.synchronize()
    ro = x.float() @ fn.t()
    rs = (x.float() ** 2).sum(-1)
    for n, a, e in (("out", out, ro), ("sqrsum", sq, rs)):
        torch.testing.assert_close(a.cpu(), e.cpu(), rtol=0.01, atol=0.02)
        er = (a - e).abs()
        rr = er / (e.abs() + 1e-5)
        print(f"{n}: max_abs={er.max().item():.10g}, max_rel={rr.max().item():.10g}")
    from tilelang.profiler import do_bench

    ms = do_bench(lambda: mhc_pre_gemm_sqrsum_tilelang(x, fn, out, sq, o, d, token_block=32, hidden_block=256), rep=10, warmup=2)
    io_bytes = sum(t.numel() * t.element_size() for t in (x, fn, out, sq))
    flops = 2 * t * o * d + t * d
    print(
        f"[PERF] case=mhc_pre_gemm_sqrsum avg_time_ms={ms:.3f} bandwidth_TBps={io_bytes / (ms * 1e-3) / 1e12:.6f} tflops={flops / (ms * 1e-3) / 1e12:.6f}"
    )
    print("PASS: MUSA TileLang pre_gemm_sqrsum vs PyTorch reference")


@tilelang.jit(
    target="musa",
    execution_backend="tvm_ffi",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
    },
)
def mhc_pre_big_fuse_factory(
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 16,
    hc_mult: int = 4,
):
    """Deeply fused kernels, everything other than gemm & sqrsum in mHC pre block."""
    num_tokens = T.dynamic("num_tokens")
    hc_mult3 = hc_mult * (2 + hc_mult)
    hidden_block = 128

    @T.prim_func
    def kernel_impl(
        gemm_out_mul: T.Tensor((n_splits, num_tokens, hc_mult3), T.float32),
        gemm_out_sqrsum: T.Tensor((n_splits, num_tokens), T.float32),
        hc_scale: T.Tensor((3,), T.float32),
        hc_base: T.Tensor((hc_mult3,), T.float32),
        residual: T.Tensor((num_tokens, hc_mult, hidden_size), T.bfloat16),
        post_mix: T.Tensor((num_tokens, hc_mult), T.float32),
        comb_mix: T.Tensor((num_tokens, hc_mult * hc_mult), T.float32),
        layer_input: T.Tensor((num_tokens, hidden_size), T.bfloat16),
    ):
        with T.Kernel(num_tokens, threads=96) as i:
            ##################################################################
            # _pre_norm_fn_fwd_norm
            rms = T.alloc_fragment(1, T.float32)
            mixes = T.alloc_fragment(hc_mult3, T.float32)
            T.clear(mixes)
            rms[0] = 0
            for i_split in T.serial(n_splits):
                rms[0] += gemm_out_sqrsum[i_split, i]
            rms[0] = T.rsqrt(rms[0] / (hc_mult * hidden_size) + rms_eps)
            for j in T.Parallel(hc_mult3):
                mixes[j] = 0
                for i_split in T.serial(n_splits):
                    mixes[j] += gemm_out_mul[i_split, i, j]
                mixes[j] *= rms[0]
            mixes_shared = T.alloc_shared(hc_mult3, T.float32)
            T.copy(mixes, mixes_shared)

            if T.get_thread_binding() < 32:
                ##################################################################
                # _pre_split_mixes_fwd (post & comb)
                cm = T.alloc_fragment((hc_mult, hc_mult), T.float32)
                for j in T.Parallel(hc_mult):
                    post_mix[i, j] = T.sigmoid(mixes_shared[j + hc_mult] * hc_scale[1] + hc_base[j + hc_mult]) * hc_post_mult_value
                for j, k in T.Parallel(hc_mult, hc_mult):
                    cm[j, k] = mixes_shared[j * hc_mult + k + hc_mult * 2] * hc_scale[2] + hc_base[j * hc_mult + k + hc_mult * 2]

                ##################################################################
                # _sinkhorn_fwd
                row_sum = T.alloc_fragment(hc_mult, T.float32)
                col_sum = T.alloc_fragment(hc_mult, T.float32)

                # comb = comb.softmax(-1) + eps
                row_max = T.alloc_fragment(hc_mult, T.float32)
                T.reduce_max(cm, row_max, dim=1)
                for j, k in T.Parallel(hc_mult, hc_mult):
                    cm[j, k] = T.exp(cm[j, k] - row_max[j])
                T.reduce_sum(cm, row_sum, dim=1)
                for j, k in T.Parallel(hc_mult, hc_mult):
                    cm[j, k] = cm[j, k] / row_sum[j] + hc_sinkhorn_eps

                # comb = comb / (comb.sum(-2) + eps)
                T.reduce_sum(cm, col_sum, dim=0)
                for j, k in T.Parallel(hc_mult, hc_mult):
                    cm[j, k] = cm[j, k] / (col_sum[k] + hc_sinkhorn_eps)

                for _ in T.serial(sinkhorn_repeat - 1):
                    # comb = comb / (comb.sum(-1) + eps)
                    T.reduce_sum(cm, row_sum, dim=1)
                    for j, k in T.Parallel(hc_mult, hc_mult):
                        cm[j, k] = cm[j, k] / (row_sum[j] + hc_sinkhorn_eps)

                    # comb = comb / (comb.sum(-2) + eps)
                    T.reduce_sum(cm, col_sum, dim=0)
                    for j, k in T.Parallel(hc_mult, hc_mult):
                        cm[j, k] = cm[j, k] / (col_sum[k] + hc_sinkhorn_eps)

                # save comb_mix to global memory
                for j, k in T.Parallel(hc_mult, hc_mult):
                    comb_mix[i, j * hc_mult + k] = cm[j, k]
            else:
                ##################################################################
                # _pre_split_mixes_fwd (pre)
                pre_mix_shared = T.alloc_shared(hc_mult, T.float32)
                for j in T.Parallel(hc_mult):
                    pre_mix_shared[j] = (
                        T.sigmoid(
                            mixes_shared[j] * hc_scale[0] + hc_base[j],
                        )
                        + hc_pre_eps
                    )
                ###################################################################
                # _pre_apply_mix_fwd
                for i0_h in T.Pipelined(hidden_size // hidden_block, num_stages=2):
                    xs = T.alloc_shared((hc_mult, hidden_block), T.float32)
                    xl = T.alloc_fragment((hc_mult, hidden_block), T.float32)
                    T.copy(residual[i, 0, i0_h * hidden_block], xs)
                    T.copy(xs, xl)

                    ol = T.alloc_fragment(hidden_block, T.float32)
                    T.clear(ol)

                    for i_hc in T.serial(hc_mult):
                        pre = pre_mix_shared[i_hc]
                        for i1_h in T.Parallel(hidden_block):
                            ol[i1_h] += pre * xl[i_hc, i1_h]

                    T.copy(ol, layer_input[i, i0_h * hidden_block])

    return kernel_impl


def sinkhorn_normalize_ref(x: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    x = x.softmax(-1) + eps
    x = x / (x.sum(-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        x = x / (x.sum(-1, keepdim=True) + eps)
        x = x / (x.sum(-2, keepdim=True) + eps)
    return x


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mhc_pre_big_fuse_matches_reference():
    torch.manual_seed(0)
    device = "musa"
    num_tokens = 2
    hidden_size = 512
    hc_mult = 4
    hc_mult3 = hc_mult * (2 + hc_mult)
    n_splits = 1
    rms_eps = 1e-6
    hc_pre_eps = 1e-6
    hc_sinkhorn_eps = 1e-6
    hc_post_mult_value = 1.0
    sinkhorn_repeat = 3

    gemm_out_mul = torch.randn((n_splits, num_tokens, hc_mult3), device=device, dtype=torch.float32)
    gemm_out_sqrsum = torch.rand((n_splits, num_tokens), device=device, dtype=torch.float32) * (hc_mult * hidden_size)
    hc_scale = torch.randn((3,), device=device, dtype=torch.float32) * 0.1
    hc_base = torch.randn((hc_mult3,), device=device, dtype=torch.float32) * 0.1
    residual = torch.randn((num_tokens, hc_mult, hidden_size), device=device, dtype=torch.bfloat16)
    post_mix = torch.empty((num_tokens, hc_mult), device=device, dtype=torch.float32)
    comb_mix = torch.empty((num_tokens, hc_mult * hc_mult), device=device, dtype=torch.float32)
    layer_input = torch.empty((num_tokens, hidden_size), device=device, dtype=torch.bfloat16)

    kernel = mhc_pre_big_fuse_factory(
        hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits,
        hc_mult,
    )
    source = kernel.get_kernel_source()
    assert "tl::cp_async_commit();" not in source
    assert "tl::cp_async_wait<" not in source
    kernel(
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale,
        hc_base,
        residual,
        post_mix,
        comb_mix,
        layer_input,
    )

    rms = torch.rsqrt(gemm_out_sqrsum.sum(dim=0) / (hc_mult * hidden_size) + rms_eps)
    mixes = gemm_out_mul.sum(dim=0) * rms[:, None]
    ref_pre_mix = torch.sigmoid(mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + hc_pre_eps
    ref_post_mix = torch.sigmoid(mixes[:, hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult]) * hc_post_mult_value
    ref_comb_mix = (mixes[:, 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]).reshape(num_tokens, hc_mult, hc_mult)
    ref_comb_mix = sinkhorn_normalize_ref(ref_comb_mix, repeat=sinkhorn_repeat, eps=hc_sinkhorn_eps)
    ref_layer_input = (residual.float() * ref_pre_mix[:, :, None]).sum(dim=1).bfloat16()

    torch.testing.assert_close(post_mix, ref_post_mix, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(
        comb_mix.reshape(num_tokens, hc_mult, hc_mult),
        ref_comb_mix,
        rtol=1e-4,
        atol=1e-5,
    )
    torch.testing.assert_close(layer_input, ref_layer_input, rtol=2e-2, atol=2e-2)
