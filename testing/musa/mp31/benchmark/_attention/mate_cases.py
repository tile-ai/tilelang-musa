"""Frozen MP31 model dependency adapted to current MUSA interfaces."""

from __future__ import annotations
import math
from typing import Any
import torch
from tilelang.profiler import do_bench

SPARSE_MLA_DV = 512


def benchmark_timer(fn, warmup=5, rep=20):
    return do_bench(fn, warmup=warmup, rep=rep) * 1000


def count_bytes(*tensors):
    return sum((t.numel() * t.element_size() for t in tensors))


def _make_sparse_indices(rows: int, topk: int, seq_len_kv: int, device: str) -> torch.Tensor:
    indices = torch.full((rows, 1, topk), -1, dtype=torch.int32, device=device)
    valid = min(topk, seq_len_kv)
    base = torch.arange(valid, dtype=torch.int32, device=device)
    for row in range(rows):
        offset = row * 131 % max(seq_len_kv, 1)
        indices[row, 0, :valid] = (base + offset) % seq_len_kv
    return indices


def _make_sparse_temp_prefill_indices(seq_len_q: int, topk: int, seq_len_kv: int, device: str) -> torch.Tensor:
    indices = torch.full((seq_len_q, 1, topk), -1, dtype=torch.int32, device=device)
    for row in range(seq_len_q):
        valid = torch.randperm(max(1, min(row, seq_len_kv)), device=device)[:topk]
        indices[row, 0, : valid.numel()] = valid
    return indices


def _make_sparse_temp_decode_indices(
    batch_size: int, seq_len_q: int, topk: int, cache_seqlens: torch.Tensor, cu_seqlens: torch.Tensor, device: str
) -> torch.Tensor:
    indices = torch.full((batch_size, seq_len_q, 1, topk), -1, dtype=torch.int32, device=device)
    for batch in range(batch_size):
        cur_len = int(cache_seqlens[batch].item())
        base = int(cu_seqlens[batch].item())
        for row in range(seq_len_q):
            valid = torch.randperm(cur_len, device=device)[:topk] + base
            indices[batch, row, 0, : valid.numel()] = valid
    return indices


def _make_sparse_decode_metadata(
    *,
    seqlens_k: torch.Tensor,
    num_q_tokens_per_head_k: int,
    num_heads_k: int,
    topk: int,
    mp_count: int = 56,
    block_size_n: int = 64,
    fixed_overhead_num_blocks: int = 5,
    tile_m: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local equivalent of MATE's temp get_mla_metadata_pytorch helper."""
    device = seqlens_k.device
    batch_size = int(seqlens_k.shape[0])
    q_tiles = (num_q_tokens_per_head_k + tile_m - 1) // tile_m
    num_mp_parts = max(mp_count // num_heads_k // q_tiles, 1)
    effective_seqlens = torch.full((batch_size,), topk, dtype=torch.int32, device=device)
    num_blocks_list: list[int] = []
    first_block_idx_list: list[int] = []
    last_block_idx_list: list[int] = []
    for batch in range(batch_size):
        cur_s_k = int(effective_seqlens[batch].item())
        first_block_idx = 0
        last_block_idx = max(cur_s_k - 1, 0) // block_size_n
        num_blocks_list.append(last_block_idx - first_block_idx + 1)
        first_block_idx_list.append(first_block_idx)
        last_block_idx_list.append(last_block_idx)
    total_num_blocks = sum((n + fixed_overhead_num_blocks for n in num_blocks_list))
    payload = math.ceil(total_num_blocks / num_mp_parts) + fixed_overhead_num_blocks
    metadata = torch.zeros((num_mp_parts, 8), dtype=torch.int32, device=device)
    num_splits = torch.zeros((batch_size + 1,), dtype=torch.int32, device=device)
    now_idx = 0
    now_block = 0
    now_n_split_idx = 0
    cum_num_splits = 0
    for part in range(num_mp_parts):
        metadata[part, 0] = now_idx
        metadata[part, 1] = now_block + first_block_idx_list[now_idx] if now_idx < batch_size else 0
        metadata[part, 4] = now_n_split_idx
        remain_payload = payload
        while now_idx < batch_size:
            num_blocks = num_blocks_list[now_idx]
            now_remain_blocks = num_blocks - now_block
            if remain_payload >= now_remain_blocks + fixed_overhead_num_blocks:
                cum_num_splits += now_n_split_idx + 1
                num_splits[now_idx + 1] = cum_num_splits
                remain_payload -= now_remain_blocks + fixed_overhead_num_blocks
                now_idx += 1
                now_block = 0
                now_n_split_idx = 0
            else:
                if remain_payload - fixed_overhead_num_blocks > 0:
                    now_block += remain_payload - fixed_overhead_num_blocks
                    now_n_split_idx += 1
                break
        if now_block > 0:
            metadata[part, 2] = now_idx
            metadata[part, 3] = now_block + first_block_idx_list[now_idx]
        else:
            metadata[part, 2] = now_idx - 1
            metadata[part, 3] = last_block_idx_list[now_idx - 1] + 1 if now_idx > 0 else 0
    return (metadata, num_splits)


def _sparse_mla_prefill_stats(
    *,
    seq_len_q: int,
    seq_len_kv: int,
    d_qk: int,
    num_heads: int,
    topk: int,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    extra_seq_len_kv: int = 0,
    extra_topk: int = 0,
) -> tuple[float, float]:
    if topk_length is None:
        total_topk = seq_len_q * topk
    else:
        total_topk = int(topk_length.sum().item())
    valid_mask = (indices >= 0) & (indices < seq_len_kv)
    if topk_length is not None:
        pos = torch.arange(topk, device=indices.device).view(1, 1, topk)
        valid_mask &= pos < topk_length.view(seq_len_q, 1, 1)
    num_valid_indices = int(valid_mask.sum().item())
    if extra_topk > 0:
        total_topk += seq_len_q * extra_topk
        num_valid_indices += seq_len_q * min(extra_topk, extra_seq_len_kv)
    flops = 2 * total_topk * num_heads * (d_qk + SPARSE_MLA_DV)
    mem_bytes = num_valid_indices * d_qk * 2 + seq_len_q * num_heads * (d_qk + SPARSE_MLA_DV) * 2
    return (float(flops), float(mem_bytes))


def _sparse_mla_decode_stats(
    *, batch_size: int, seq_len_q: int, d_qk: int, num_heads: int, topk: int, indices: torch.Tensor, topk_length: torch.Tensor | None
) -> tuple[float, float]:
    if topk_length is None:
        num_attended = batch_size * seq_len_q * topk
        masked = indices
    else:
        num_attended = int(topk_length.sum().item()) * seq_len_q
        pos = torch.arange(topk, device=indices.device).view(1, 1, 1, topk)
        masked = torch.where(pos < topk_length.view(batch_size, 1, 1, 1), indices, indices.new_full((), -1))
    num_retrieved = int(masked.unique().numel())
    flops = 2 * num_heads * num_attended * (d_qk + SPARSE_MLA_DV)
    kv_token_size = 656 if d_qk == 576 else 576
    mem_bytes = (
        2 * batch_size * seq_len_q * num_heads * d_qk
        + num_retrieved * kv_token_size
        + 2 * batch_size * seq_len_q * num_heads * SPARSE_MLA_DV
    )
    return (float(flops), float(mem_bytes))


def benchmark_sparse_mla_decode_v32_case(
    *, batch_size: int, seq_len_q: int, seq_len_kv: int, num_heads: int, topk: int, device: str
) -> dict[str, Any]:
    from .sparse_mla_v32_decode_fwd_scheduled import tilelang_flashmla_interface

    d_qk = 576
    torch.manual_seed(20260524 + batch_size + seq_len_q + seq_len_kv)
    q = torch.randn((batch_size, seq_len_q, num_heads, d_qk), dtype=torch.bfloat16, device=device)
    cache_seqlens = torch.tensor([seq_len_kv - 4 * i for i in range(batch_size)], dtype=torch.int32, device=device)
    cu_seqlens = torch.tensor([0] + [seq_len_kv - 4 * i for i in range(batch_size)], dtype=torch.int32, device=device).cumsum(
        dim=0, dtype=torch.int32
    )
    total_seqlens = int(cache_seqlens.sum().item())
    kv = torch.randn((total_seqlens, 1, d_qk), dtype=torch.bfloat16, device=device)
    indices = _make_sparse_temp_decode_indices(batch_size, seq_len_q, topk, cache_seqlens, cu_seqlens, device)
    quant_scales = torch.tensor([0.6, 0.7, 0.8, 0.9], dtype=torch.float32, device=device).view(1, 1, 4)
    quant_scales = quant_scales.repeat_interleave(total_seqlens, dim=0)
    k_latent_fp8 = kv[..., :SPARSE_MLA_DV].to(torch.float8_e4m3fn).contiguous()
    k_pe = kv[..., SPARSE_MLA_DV:].to(torch.bfloat16).contiguous()
    k_cache = torch.cat([k_latent_fp8.view(torch.uint8), quant_scales.view(torch.uint8), k_pe.view(torch.uint8)], dim=-1).contiguous()
    sched_meta, num_splits = _make_sparse_decode_metadata(
        seqlens_k=cache_seqlens, num_q_tokens_per_head_k=seq_len_q * num_heads, num_heads_k=1, topk=topk, mp_count=56, tile_m=64
    )
    topk_length = torch.full((batch_size,), topk, dtype=torch.int32, device=device)

    def fn():
        return tilelang_flashmla_interface(
            q,
            k_cache,
            indices,
            sched_meta,
            num_splits,
            sm_scale=None,
            topk_length=topk_length,
            attn_sink=None,
            d_v=SPARSE_MLA_DV,
            threads=512,
        )

    out, lse = fn()
    dequantized = (
        (k_latent_fp8.float().reshape(total_seqlens, 1, 4, 128) * quant_scales[:, :, :, None]).reshape(total_seqlens, 1, 512).bfloat16()
    )
    dequantized = torch.cat((dequantized, k_pe), dim=-1)
    for batch in range(batch_size):
        assert_sparse_outputs(q[batch], [(dequantized, indices[batch])], out[batch], lse[batch].transpose(0, 1))
    time_us = benchmark_timer(fn, warmup=5, rep=20)
    flops, mem_bytes = _sparse_mla_decode_stats(
        batch_size=batch_size, seq_len_q=seq_len_q, d_qk=d_qk, num_heads=num_heads, topk=topk, indices=indices, topk_length=topk_length
    )
    bytes_rw = max(int(mem_bytes), count_bytes(q, k_cache, indices, sched_meta, num_splits, topk_length, out, lse))
    return {
        "kernel": "mate/sparse_mla_decode_v32",
        "operation": "direct_tilelang",
        "params": {
            "B": batch_size,
            "seq_len_q": seq_len_q,
            "seq_len_kv": seq_len_kv,
            "heads": num_heads,
            "d_qk": d_qk,
            "d_v": SPARSE_MLA_DV,
            "topk": topk,
            "mp_parts": int(sched_meta.shape[0]),
            "dtype": "bfloat16",
        },
        "time_us": time_us,
        "bandwidth_gbs": bytes_rw / time_us / 1000.0,
        "extras": {"bytes_rw": bytes_rw, "flops": flops, "tflops": flops / time_us / 1000000.0},
    }


def benchmark_sparse_mla_prefill_v32_case(*, seq_len_q: int, seq_len_kv: int, num_heads: int, topk: int, device: str) -> dict[str, Any]:
    from .sparse_mla_v32_fwd_pipelined import tilelang_sparse_mla_prefill_fwd_interface

    d_qk = 576
    torch.manual_seed(20260523 + seq_len_q + seq_len_kv + d_qk)
    q = torch.randn((seq_len_q, num_heads, d_qk), dtype=torch.bfloat16, device=device)
    kv = torch.randn((seq_len_kv, 1, d_qk), dtype=torch.bfloat16, device=device)
    indices = _make_sparse_temp_prefill_indices(seq_len_q, topk, seq_len_kv, device)

    def fn():
        return tilelang_sparse_mla_prefill_fwd_interface(
            q, kv, indices, sm_scale=None, topk_length=None, attn_sink=None, d_v=SPARSE_MLA_DV, return_max_logits=True
        )

    out, max_logits, lse = fn()
    assert_sparse_outputs(q, [(kv, indices)], out, lse, max_logits)
    time_us = benchmark_timer(fn, warmup=5, rep=20)
    flops, mem_bytes = _sparse_mla_prefill_stats(
        seq_len_q=seq_len_q, seq_len_kv=seq_len_kv, d_qk=d_qk, num_heads=num_heads, topk=topk, indices=indices, topk_length=None
    )
    bytes_rw = max(int(mem_bytes), count_bytes(q, kv, indices, out, max_logits, lse))
    return {
        "kernel": "mate/sparse_mla_prefill_v32",
        "operation": "direct_tilelang",
        "params": {
            "seq_len_q": seq_len_q,
            "seq_len_kv": seq_len_kv,
            "heads": num_heads,
            "d_qk": d_qk,
            "d_v": SPARSE_MLA_DV,
            "topk": topk,
            "dtype": "bfloat16",
        },
        "time_us": time_us,
        "bandwidth_gbs": bytes_rw / time_us / 1000.0,
        "extras": {"bytes_rw": bytes_rw, "flops": flops, "tflops": flops / time_us / 1000000.0},
    }


def benchmark_sparse_mla_prefill_model1_case(
    *, seq_len_q: int, seq_len_kv: int, num_heads: int, topk: int, extra_seq_len_kv: int, extra_topk: int, device: str
) -> dict[str, Any]:
    from .sparse_mla_model1_fwd_pipelined import sparse_mla_fwd_interface_model1

    d_qk = 512
    torch.manual_seed(20260523 + seq_len_q + seq_len_kv + d_qk)
    q = torch.randn((seq_len_q, num_heads, d_qk), dtype=torch.bfloat16, device=device)
    kv = torch.randn((seq_len_kv, 1, d_qk), dtype=torch.bfloat16, device=device)
    indices = _make_sparse_indices(seq_len_q, topk, seq_len_kv, device)
    extra_kv = torch.randn((extra_seq_len_kv, 1, d_qk), dtype=torch.bfloat16, device=device)
    extra_indices = _make_sparse_indices(seq_len_q, extra_topk, extra_seq_len_kv, device)

    def fn():
        return sparse_mla_fwd_interface_model1(
            q=q,
            kv=kv,
            indices=indices,
            extra_kv=extra_kv,
            extra_indices=extra_indices,
            topk_length=None,
            extra_topk_length=None,
            sm_scale=d_qk ** (-0.5),
            attn_sink=None,
            d_v=SPARSE_MLA_DV,
            return_max_logits=True,
        )

    out, max_logits, lse = fn()
    assert_sparse_outputs(q, [(kv, indices), (extra_kv, extra_indices)], out, lse, max_logits)
    time_us = benchmark_timer(fn, warmup=5, rep=20)
    flops, mem_bytes = _sparse_mla_prefill_stats(
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        d_qk=d_qk,
        num_heads=num_heads,
        topk=topk,
        indices=indices,
        topk_length=None,
        extra_seq_len_kv=extra_seq_len_kv,
        extra_topk=extra_topk,
    )
    bytes_rw = max(int(mem_bytes), count_bytes(q, kv, indices, extra_kv, extra_indices, out, max_logits, lse))
    return {
        "kernel": "mate/sparse_mla_prefill_model1",
        "operation": "direct_tilelang",
        "params": {
            "seq_len_q": seq_len_q,
            "seq_len_kv": seq_len_kv,
            "heads": num_heads,
            "d_qk": d_qk,
            "d_v": SPARSE_MLA_DV,
            "topk": topk,
            "extra_seq_len_kv": extra_seq_len_kv,
            "extra_topk": extra_topk,
            "dtype": "bfloat16",
        },
        "time_us": time_us,
        "bandwidth_gbs": bytes_rw / time_us / 1000.0,
        "extras": {"bytes_rw": bytes_rw, "flops": flops, "tflops": flops / time_us / 1000000.0},
    }


def assert_sparse_outputs(q, candidates, output, lse, max_logits=None):
    scale = q.shape[-1] ** (-0.5)
    for start in range(0, q.shape[0], 16):
        end = min(start + 16, q.shape[0])
        keys, masks = ([], [])
        for kv, indices in candidates:
            ids = indices[start:end, 0].long()
            valid = (ids >= 0) & (ids < kv.shape[0])
            selected = kv[ids.clamp(0, kv.shape[0] - 1), 0].float()
            keys.append(selected)
            masks.append(valid)
        keys = torch.cat(keys, dim=1)
        mask = torch.cat(masks, dim=1)
        logits = torch.einsum("mhd,mkd->mhk", q[start:end].float(), keys) * scale
        logits = logits.masked_fill(~mask[:, None, :], float("-inf"))
        probabilities = torch.nan_to_num(torch.softmax(logits, dim=-1), nan=0.0)
        expected = torch.einsum("mhk,mkd->mhd", probabilities, keys[:, :, :512]).to(output.dtype)
        expected_lse = torch.logsumexp(logits, dim=-1)
        torch.testing.assert_close(lse[start:end].cpu(), expected_lse.cpu(), rtol=0.001, atol=0.001)
        if max_logits is not None:
            torch.testing.assert_close(max_logits[start:end].cpu(), logits.amax(dim=-1).cpu(), rtol=0.001, atol=0.001)
        torch.testing.assert_close(output[start:end].cpu(), expected.cpu(), rtol=0.01, atol=0.01)
