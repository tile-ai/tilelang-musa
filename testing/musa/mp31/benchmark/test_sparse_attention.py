"""MP31 sparse MLA decode, scheduled decode and prefill regressions."""

import torch
import tilelang
import pytest
import tilelang.testing
from testing.musa.mp31.benchmark._attention import sparse_mla_decode_fwd_pipelined_v2 as decode_v2
from testing.musa.mp31.benchmark._attention import sparse_mla_decode_fwd_scheduled_v2 as decode_scheduled_v2
from testing.musa.mp31.benchmark._attention import sparse_mla_fwd_pipelined_v2 as prefill_v2
from testing.musa.mp31.benchmark._attention.compare import check_is_allclose
from testing.musa.mp31.benchmark._attention import quant
import random


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("batch", [1, 4, 8])
@pytest.mark.parametrize("sq", [1, 2, 4])
@pytest.mark.parametrize("skv", [1024, 4096, 65536])
@pytest.mark.parametrize("heads", [128, 64])
@pytest.mark.parametrize("hkv", [1])
@pytest.mark.parametrize("dqk", [576])
@pytest.mark.parametrize("dv", [512])
@pytest.mark.parametrize("topk", [2048])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_dsa_decode(batch, sq, skv, heads, hkv, dqk, dv, topk, dtype):
    device = get_test_device()
    total_q = sq * batch
    q = torch.randn((total_q, heads, dqk), dtype=dtype, device=device) / 10 + (random.random() - 0.5) / 10
    page_size = 64
    page_num = (skv + page_size - 1) // page_size
    kv = torch.randn((page_num, page_size, hkv, dqk), dtype=dtype, device=device) / 10 + (random.random() - 0.5) / 10
    q.clamp_(-10, 10)
    kv.clamp_(-10, 10)
    indices = torch.full((total_q, hkv, topk), -1, dtype=torch.int32, device=device)
    for t in range(total_q):
        if random.random() < 0.8:
            for h in range(hkv):
                i_i = torch.randperm(skv, device=device)[:topk]
                indices[t, h, : len(i_i)] = i_i
    kcache = quant.quantize_k_cache(kv, quant.FP8KVCacheLayout.V32_FP8Sparse).contiguous()
    kv_dequant = quant.dequantize_k_cache(kcache, quant.FP8KVCacheLayout.V32_FP8Sparse).contiguous()
    tl_out, _ = decode_v2.tilelang_sparse_mla_fwd_interface(q, kcache.view(page_num * page_size, hkv, -1), indices)
    torch.musa.synchronize()
    tl_out_2, _ = decode_v2.tilelang_sparse_mla_fwd_interface(q, kcache.view(page_num * page_size, hkv, -1), indices)
    assert torch.equal(tl_out, tl_out_2)
    ref_out, _ = decode_v2.ref_sparse_mla_fwd_interface(q, kv_dequant.view(page_num * page_size, hkv, -1), indices)
    is_out_correct = check_is_allclose("output", tl_out, ref_out, abs_tol=0.001, rel_tol=2.01 / 128, cos_diff_tol=5e-06)
    assert is_out_correct


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("batch", [1, 4, 8])
@pytest.mark.parametrize("sq", [1, 2, 4])
@pytest.mark.parametrize("skv", [1024, 4096, 65536])
@pytest.mark.parametrize("heads", [128, 64])
@pytest.mark.parametrize("hkv", [1])
@pytest.mark.parametrize("dqk", [576])
@pytest.mark.parametrize("dv", [512])
@pytest.mark.parametrize("topk", [2048])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_dsa_decode_scheduled(batch, sq, skv, heads, hkv, dqk, dv, topk, dtype):
    device = get_test_device()
    total_q = sq * batch
    q = torch.randn((batch, sq, heads, dqk), dtype=dtype, device=device) / 10 + (random.random() - 0.5) / 10
    page_size = 64
    page_num = (skv + page_size - 1) // page_size
    kv = torch.randn((page_num, page_size, hkv, dqk), dtype=dtype, device=device) / 10 + (random.random() - 0.5) / 10
    cache_seqlens = torch.tensor([skv for i in range(batch)], dtype=torch.int32, device=device)
    indices = torch.full((batch, sq, hkv, topk), -1, dtype=torch.int32, device=device)
    q.clamp_(-10, 10)
    kv.clamp_(-10, 10)
    for b in range(batch):
        for t in range(sq):
            if random.random() < 0.8:
                for h in range(hkv):
                    i_i = torch.randperm(skv, device=device)[:topk]
                    indices[b, t, h, : len(i_i)] = i_i
    kcache = quant.quantize_k_cache(kv, quant.FP8KVCacheLayout.V32_FP8Sparse).contiguous()
    kv_dequant = quant.dequantize_k_cache(kcache, quant.FP8KVCacheLayout.V32_FP8Sparse).contiguous()
    tile_scheduler_metadata, num_splits = decode_scheduled_v2.get_mla_metadata_pytorch(
        cache_seqlens, num_q_tokens_per_head_k=sq * heads // 1, num_heads_k=1, num_heads_q=heads, topk=topk, mp_count=56, TILE_M=64
    )
    tl_out = decode_scheduled_v2.tilelang_flashmla_interface(
        q, kcache.view(page_num * page_size, hkv, -1), indices, tile_scheduler_metadata, num_splits
    )
    torch.musa.synchronize()
    tl_out_2 = decode_scheduled_v2.tilelang_flashmla_interface(
        q, kcache.view(page_num * page_size, hkv, -1), indices, tile_scheduler_metadata, num_splits
    )
    assert torch.equal(tl_out, tl_out_2)
    ref_out, _ = decode_scheduled_v2.ref_sparse_mla_fwd_interface(
        q.view(total_q, heads, dqk), kv_dequant.view(page_num * page_size, hkv, -1), indices.view(total_q, hkv, topk)
    )
    is_out_correct = check_is_allclose(
        "output", tl_out.view(-1), ref_out.to(device).view(-1), abs_tol=0.001, rel_tol=2.01 / 128, cos_diff_tol=5e-06
    )
    assert is_out_correct


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("total_q", [32, 64, 128])
@pytest.mark.parametrize("skv", [1024, 4096])
@pytest.mark.parametrize("heads", [128, 64])
@pytest.mark.parametrize("hkv", [1])
@pytest.mark.parametrize("dqk", [576])
@pytest.mark.parametrize("dv", [512])
@pytest.mark.parametrize("topk", [2048])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_dsa_prefill(total_q, skv, heads, hkv, dqk, dv, topk, dtype):
    device = get_test_device()
    q = torch.randn((total_q, heads, dqk), dtype=dtype, device=device)
    kv = torch.randn((skv, hkv, dqk), dtype=dtype, device=device)
    indices = torch.full((total_q, hkv, topk), -1, dtype=torch.int32, device=device)
    for t in range(total_q):
        for h in range(hkv):
            i_i = torch.randperm(max(1, t), device=device)[:topk]
            indices[t, h, : len(i_i)] = i_i
    tl_out, _ = prefill_v2.sparse_mla_fwd_interface(q, kv, indices)
    tl_out_2, _ = prefill_v2.sparse_mla_fwd_interface(q, kv, indices)
    torch.testing.assert_close(tl_out_2, tl_out, rtol=1e-07, atol=1e-07)
    ref_out = prefill_v2.ref_sparse_mla_fwd_interface(q, kv, indices)
    torch.testing.assert_close(tl_out, ref_out.to(device), rtol=0.01, atol=0.01)


def get_test_device():
    return "musa"


@pytest.fixture(autouse=True)
def _model_seed():
    torch.manual_seed(42)
    random.seed(42)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_sgl_sparse_attention_reference():
    from testing.musa.mp31.benchmark._attention import sgl_sparse_attention

    sgl_sparse_attention.run_reference_check()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_sgl_sparse_mla_reference():
    from testing.musa.mp31.benchmark._attention import sgl_sparse_mla

    sgl_sparse_mla.run_reference_check()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_fused_attention_pooling_online_topk():
    from testing.musa.mp31.benchmark._attention import pooling

    pooling.run_case(True)
    pooling.run_case(False)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_sglang_sparse_mla_v1_reference():
    from testing.musa.mp31.benchmark._attention import sglang_v1

    # Preserve the pytest defaults: 4096 queries, 8192 KV, 128 heads.
    sglang_v1.run_reference_check()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("kind", ["prefill-v1", "prefill-v2", "decode-v1", "decode-v2", "mha"])
def test_modelops_attention_case(kind):
    from testing.musa.mp31.benchmark._attention import model_mha
    from testing.musa.mp31.benchmark._attention import model_sparse_mla_fwd_pipelined_v1 as prefill_v1
    from testing.musa.mp31.benchmark._attention import model_sparse_mla_fwd_pipelined_v2 as prefill_v2
    from testing.musa.mp31.benchmark._attention import model_sparse_mla_decode_fwd_pipelined_v1 as decode_v1
    from testing.musa.mp31.benchmark._attention import model_sparse_mla_decode_fwd_pipelined_v2 as decode_v2

    if kind == "mha":
        record = model_mha.run_reference_check(
            batch=2, heads=28, seq_q=8192, seq_kv=8192, dim=128, is_causal=False, tune=False, verbose=False
        )
    elif kind.startswith("prefill"):
        module = prefill_v1 if kind == "prefill-v1" else prefill_v2
        record = module.run_reference_check(
            S=896,
            SKV=4096,
            H=128,
            HKV=1,
            DQK=576,
            DV=512,
            topk=2048,
            dtype=torch.bfloat16,
            check_correctness=True,
            perf_test=True,
            threads=512 if kind == "prefill-v1" else 640,
        )
    else:
        module = decode_v1 if kind == "decode-v1" else decode_v2
        record = module.run_reference_check(
            B=256 if kind == "decode-v1" else 1,
            S=2 if kind == "decode-v1" else 896,
            SKV=8192 if kind == "decode-v1" else 16384,
            H=128,
            HKV=1,
            DQK=576,
            DV=512,
            topk=2048,
            dtype=torch.bfloat16,
            check_correctness=True,
            perf_test=True,
            threads=512 if kind == "decode-v1" else 640,
        )
    assert record is not None and record["time_us"] > 0


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("kind", ["prefill-v32", "prefill-model1-extra", "decode-v32"])
def test_mate_sparse_attention_case(kind):
    from testing.musa.mp31.benchmark._attention import mate_cases

    if kind == "prefill-v32":
        record = mate_cases.benchmark_sparse_mla_prefill_v32_case(seq_len_q=896, seq_len_kv=4096, num_heads=128, topk=2048, device="musa")
    elif kind == "prefill-model1-extra":
        record = mate_cases.benchmark_sparse_mla_prefill_model1_case(
            seq_len_q=128, seq_len_kv=512, num_heads=64, topk=64, extra_seq_len_kv=512, extra_topk=64, device="musa"
        )
    else:
        record = mate_cases.benchmark_sparse_mla_decode_v32_case(
            batch_size=1, seq_len_q=896, seq_len_kv=8192, num_heads=128, topk=2048, device="musa"
        )
    assert record["time_us"] > 0
