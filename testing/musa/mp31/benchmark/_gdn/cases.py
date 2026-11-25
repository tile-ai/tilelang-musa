"""Frozen MP31 GDN dependency adapted to current MUSA interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tilelang.profiler import do_bench
from .reference import check_decode, check_prefill


def benchmark_timer(fn, warmup=25, rep=100):
    return do_bench(fn, warmup=warmup, rep=rep) * 1000


def count_bytes(*tensors):
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


GDN_DECODE_DEFAULT_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
GDN_DECODE_DEFAULT_HEAD_CONFIGS = ((8, 16), (16, 32), (16, 64))
GDN_DECODE_DEFAULT_HEAD_SIZE = 128
GDN_MTP_DEFAULT_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
GDN_MTP_DEFAULT_SEQ_LENS = (2, 3, 4, 8)
GDN_MTP_DEFAULT_HEAD_CONFIGS = ((8, 16), (16, 32), (16, 48), (16, 64))
GDN_MTP_DEFAULT_HEAD_SIZE = 128
GDN_PREFILL_HEAD_CONFIGS = (
    (2, 8, 128, "397b_122b_tp8"),
    (4, 16, 128, "397b_122b_tp4"),
    (8, 32, 128, "397b_122b_tp2"),
    (16, 64, 128, "397b_122b_tp1"),
    (16, 32, 128, "35b_9b_4b_tp1"),
    (16, 48, 128, "27b_tp1"),
    (16, 16, 128, "2b_0p8b_tp1"),
    (32, 32, 128, "sym_h32"),
)
GDN_PREFILL_SEQ_CONFIGS = (
    ((8192,), "1x8192"),
    ((4096,), "1x4096"),
    ((2048,), "1x2048"),
    ((1024 * 6, 8192), "6144_2048"),
    ((1024 * 4, 8192), "4096_4096"),
    ((1024 * 2, 8192), "2048_6144"),
    ((1024, 8192), "1024_7168"),
    ((2048, 2048 * 2, 2048 * 3, 8192), "2048x4"),
    (tuple((1024 * (i + 1) for i in range(8))), "1024x8"),
)


@dataclass(frozen=True)
class CaseSpec:
    name: str
    runner: str
    args: tuple[Any, ...]


def build_gdn_decode_cases() -> list[CaseSpec]:
    return [
        CaseSpec(
            f"gdn_decode_b{batch_size}_h{num_q_heads}_{num_v_heads}_d{GDN_DECODE_DEFAULT_HEAD_SIZE}_bf16",
            "gdn_decode",
            (batch_size, num_q_heads, num_v_heads, GDN_DECODE_DEFAULT_HEAD_SIZE),
        )
        for num_q_heads, num_v_heads in GDN_DECODE_DEFAULT_HEAD_CONFIGS
        for batch_size in GDN_DECODE_DEFAULT_BATCH_SIZES
    ]


def _gdn_mtp_case_name(batch_size: int, seq_len: int, num_q_heads: int, num_v_heads: int, head_size: int) -> str:
    return f"gdn_mtp_b{batch_size}_t{seq_len}_h{num_q_heads}_{num_v_heads}_d{head_size}_bf16"


def build_gdn_mtp_cases() -> list[CaseSpec]:
    return [
        CaseSpec(
            _gdn_mtp_case_name(batch_size, seq_len, num_q_heads, num_v_heads, GDN_MTP_DEFAULT_HEAD_SIZE),
            "gdn_mtp",
            (batch_size, seq_len, num_q_heads, num_v_heads, GDN_MTP_DEFAULT_HEAD_SIZE),
        )
        for num_q_heads, num_v_heads in GDN_MTP_DEFAULT_HEAD_CONFIGS
        for seq_len in GDN_MTP_DEFAULT_SEQ_LENS
        for batch_size in GDN_MTP_DEFAULT_BATCH_SIZES
    ]


def _gdn_prefill_case_name(head_label: str, seq_label: str, dtype_label: str) -> str:
    return f"gdn_prefill_{head_label}_{seq_label}_{dtype_label}"


def build_gdn_prefill_cases() -> list[CaseSpec]:
    return [
        CaseSpec(_gdn_prefill_case_name(head_label, seq_label, "bf16"), "gdn_prefill", (endpoints, num_q_heads, num_v_heads, head_size))
        for num_q_heads, num_v_heads, head_size, head_label in GDN_PREFILL_HEAD_CONFIGS
        for endpoints, seq_label in GDN_PREFILL_SEQ_CONFIGS
    ]


def _dtype_size(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def _gdn_mtp_flops(batch_size: int, seq_len: int, num_q_heads: int, num_v_heads: int, head_size: int) -> int:
    num_o_heads = max(num_q_heads, num_v_heads)
    return 6 * batch_size * seq_len * num_o_heads * head_size * head_size


def _gdn_mtp_bytes(
    batch_size: int,
    seq_len: int,
    num_q_heads: int,
    num_v_heads: int,
    head_size: int,
    input_dtype: torch.dtype,
    output_dtype: torch.dtype,
    *,
    disable_state_update: bool,
    cache_intermediate_states: bool,
) -> int:
    num_o_heads = max(num_q_heads, num_v_heads)
    elem_size = _dtype_size(input_dtype)
    state_bytes = batch_size * num_v_heads * head_size * head_size * 4
    intermediate_bytes = batch_size * seq_len * num_v_heads * head_size * head_size * 4 if cache_intermediate_states else 0
    return (
        batch_size * seq_len * num_q_heads * head_size * elem_size
        + batch_size * seq_len * num_q_heads * head_size * elem_size
        + batch_size * seq_len * num_v_heads * head_size * elem_size
        + batch_size * seq_len * num_o_heads * head_size * _dtype_size(output_dtype)
        + state_bytes
        + (0 if disable_state_update else state_bytes)
        + intermediate_bytes
        + num_v_heads * 4
        + num_v_heads * elem_size
        + batch_size * seq_len * num_v_heads * elem_size
        + batch_size * seq_len * num_v_heads * elem_size
    )


def _gdn_decode_flops(batch_size: int, num_q_heads: int, num_v_heads: int, head_size: int) -> int:
    num_o_heads = max(num_q_heads, num_v_heads)
    return 6 * batch_size * num_o_heads * head_size * head_size


def _gdn_decode_bytes(
    batch_size: int, num_q_heads: int, num_v_heads: int, head_size: int, input_dtype: torch.dtype, output_dtype: torch.dtype
) -> int:
    num_o_heads = max(num_q_heads, num_v_heads)
    elem_size = _dtype_size(input_dtype)
    return (
        batch_size * num_q_heads * head_size * elem_size
        + batch_size * num_q_heads * head_size * elem_size
        + batch_size * num_v_heads * head_size * elem_size
        + batch_size * num_o_heads * head_size * _dtype_size(output_dtype)
        + 2 * batch_size * num_v_heads * head_size * head_size * 4
        + num_v_heads * 4
        + num_v_heads * 4
        + batch_size * num_v_heads * elem_size
        + batch_size * num_v_heads * elem_size
    )


def benchmark_gdn_decode_case(
    *, batch_size: int, num_q_heads: int, num_v_heads: int, head_size: int, dtype: torch.dtype, device: str
) -> dict[str, Any]:
    from . import gdn_decode

    torch.manual_seed(20260522 + batch_size + num_q_heads + num_v_heads)
    q = torch.randn((batch_size, 1, num_q_heads, head_size), dtype=dtype, device=device)
    k = torch.randn((batch_size, 1, num_q_heads, head_size), dtype=dtype, device=device)
    v = torch.randn((batch_size, 1, num_v_heads, head_size), dtype=dtype, device=device)
    state = torch.randn((batch_size, num_v_heads, head_size, head_size), dtype=torch.float32, device=device)
    A_log = torch.randn((num_v_heads,), dtype=torch.float32, device=device) * 0.1
    dt_bias = torch.randn((num_v_heads,), dtype=torch.float32, device=device) * 0.1
    a = torch.randn((batch_size, 1, num_v_heads), dtype=dtype, device=device) * 0.1
    b = torch.randn((batch_size, 1, num_v_heads), dtype=dtype, device=device)
    output = torch.empty((batch_size, 1, num_v_heads, head_size), dtype=dtype, device=device)

    def fn() -> None:
        gdn_decode.run_gated_delta_rule_decode_vk_fp32(
            q=q, k=k, v=v, state=state, A_log=A_log, a=a, dt_bias=dt_bias, b=b, output=output, scale=head_size ** (-0.5), use_qk_l2norm=True
        )

    initial_state_ref = state.cpu().clone()
    fn()
    check_decode(q, k, v, A_log, a, dt_bias, b, initial_state_ref, output, state, update_state=True)
    del initial_state_ref
    time_us = benchmark_timer(fn)
    flops = _gdn_decode_flops(batch_size=batch_size, num_q_heads=num_q_heads, num_v_heads=num_v_heads, head_size=head_size)
    bytes_rw = _gdn_decode_bytes(
        batch_size=batch_size, num_q_heads=num_q_heads, num_v_heads=num_v_heads, head_size=head_size, input_dtype=dtype, output_dtype=dtype
    )
    kernel_config = gdn_decode._resolve_autotuned_kernel_config(batch_size)
    return {
        "kernel": "mate/gdn_decode",
        "operation": "gated_deltanet_decode_fp32_vk",
        "params": {
            "B": batch_size,
            "Hq": num_q_heads,
            "Hv": num_v_heads,
            "D": head_size,
            "dtype": str(dtype).split(".")[-1],
            **kernel_config,
        },
        "time_us": time_us,
        "bandwidth_gbs": bytes_rw / time_us / 1000.0,
        "extras": {"bytes_rw": bytes_rw, "flops": flops, "tflops": flops / time_us / 1000000.0},
    }


def _gdn_prefill_tflops(total_tokens: int, num_heads: int, head_size: int, time_us: float) -> float:
    flops = 2 * 2 * total_tokens * num_heads * head_size * head_size
    return flops / time_us / 1000000.0


def benchmark_gdn_prefill_case(
    *, endpoints: tuple[int, ...], num_q_heads: int, num_v_heads: int, head_size: int, dtype: torch.dtype, device: str
) -> dict[str, Any]:
    from .gdn_chunk_local_cumsum import chunk_local_cumsum
    from .gdn_kkt_solve import kkt_solve
    from .gdn_prefill import fused_chunk_gdn_prefill

    torch.manual_seed(20260521 + endpoints[-1] + num_q_heads + num_v_heads)
    num_seqs = len(endpoints)
    total_tokens = endpoints[-1]
    num_heads = max(num_q_heads, num_v_heads)
    cu_seqlens = torch.tensor([0, *endpoints], dtype=torch.int32, device=device)
    q = torch.randn((1, total_tokens, num_q_heads, head_size), dtype=dtype, device=device)
    k = torch.nn.functional.normalize(
        torch.randn((1, total_tokens, num_q_heads, head_size), dtype=torch.float32, device=device), p=2, dim=-1
    ).to(dtype)
    v = torch.randn((1, total_tokens, num_v_heads, head_size), dtype=dtype, device=device)
    g = torch.exp(-torch.rand(1, total_tokens, num_heads, dtype=torch.float32, device=device))
    beta = torch.sigmoid(torch.randn(1, total_tokens, num_heads, dtype=torch.float32, device=device))
    initial_state = torch.randn((num_seqs, num_heads, head_size, head_size), dtype=torch.float32, device=device)

    def fn():
        g_cumsum = chunk_local_cumsum(g, chunk_size=64, cu_seqlens=cu_seqlens)
        a = kkt_solve(k=k, b=beta, cu_seqlens=cu_seqlens)
        output, _, final_state = fused_chunk_gdn_prefill(
            q=q,
            k=k,
            v=v,
            a=a,
            g=g_cumsum,
            b=beta,
            scale=head_size ** (-0.5),
            initial_state=initial_state,
            output_final_state=True,
            output_h=False,
            output_o=True,
            cu_seqlens=cu_seqlens,
        )
        return (output, final_state)

    output, final_state = fn()
    check_prefill(q, k, v, g, beta, initial_state, output, final_state, endpoints)
    time_us = benchmark_timer(fn, warmup=10, rep=50)
    bytes_rw = count_bytes(q, k, v, g, beta, initial_state, output, final_state)
    return {
        "kernel": "mate/gdn_prefill",
        "operation": "chunk_gated_delta_rule_pipeline",
        "params": {
            "endpoints": "+".join((str(x) for x in endpoints)),
            "tokens": total_tokens,
            "seqs": num_seqs,
            "Hq": num_q_heads,
            "Hv": num_v_heads,
            "H": num_heads,
            "D": head_size,
            "dtype": str(dtype).split(".")[-1],
            "chunk_size": 64,
        },
        "time_us": time_us,
        "bandwidth_gbs": bytes_rw / time_us / 1000.0,
        "extras": {"bytes_rw": bytes_rw, "tflops": _gdn_prefill_tflops(total_tokens, num_heads, head_size, time_us)},
    }


def benchmark_gdn_mtp_case(
    *,
    batch_size: int,
    seq_len: int,
    num_q_heads: int,
    num_v_heads: int,
    head_size: int,
    dtype: torch.dtype,
    cache_intermediate_states: bool,
    disable_state_update: bool,
    device: str,
) -> dict[str, Any]:
    from . import gdn_mtp

    torch.manual_seed(20260520 + batch_size + seq_len + num_q_heads + num_v_heads)
    q = torch.randn((batch_size, seq_len, num_q_heads, head_size), dtype=dtype, device=device)
    k = torch.randn((batch_size, seq_len, num_q_heads, head_size), dtype=dtype, device=device)
    v = torch.randn((batch_size, seq_len, num_v_heads, head_size), dtype=dtype, device=device)
    state = torch.randn((batch_size, num_v_heads, head_size, head_size), dtype=torch.float32, device=device)
    state_indices = torch.arange(batch_size, dtype=torch.int32, device=device)
    A_log = torch.randn((num_v_heads,), dtype=torch.float32, device=device) * 0.1
    dt_bias = torch.randn((num_v_heads,), dtype=dtype, device=device) * 0.1
    a = torch.randn((batch_size, seq_len, num_v_heads), dtype=dtype, device=device) * 0.1
    b = torch.randn((batch_size, seq_len, num_v_heads), dtype=dtype, device=device) * 0.1
    output = torch.empty((batch_size, seq_len, num_v_heads, head_size), dtype=dtype, device=device)
    intermediate = (
        torch.empty((batch_size, seq_len, num_v_heads, head_size, head_size), dtype=torch.float32, device=device)
        if cache_intermediate_states
        else None
    )
    tile_v, _, ilp_rows = gdn_mtp._get_mtp_config(
        batch_size=batch_size,
        seq_len=seq_len,
        num_v_heads=num_v_heads,
        v_dim=head_size,
        cache_intermediate_states=cache_intermediate_states,
    )
    kernel = gdn_mtp._get_mtp_fp32_vk_smem_kernel(
        seq_len=seq_len,
        qk_head=num_q_heads,
        head=num_v_heads,
        dim_k=head_size,
        dim_v=head_size,
        input_dtype=str(dtype).split(".")[-1],
        output_dtype=str(dtype).split(".")[-1],
        dt_bias_dtype=str(dt_bias.dtype).split(".")[-1],
        use_qk_l2norm=True,
        cache_intermediate_states=cache_intermediate_states,
        disable_state_update=disable_state_update,
        use_identity_state_indices=False,
        tile_v=tile_v,
        ilp_rows=ilp_rows,
    )
    intermediate_arg = intermediate if intermediate is not None else torch.empty((1, 1, 1, 1, 1), dtype=torch.float32, device=device)
    scale = head_size ** (-0.5)

    def fn() -> None:
        kernel(q, k, v, A_log, a, dt_bias, b, float(scale), state, state_indices, intermediate_arg, output)

    initial_state_ref = state.cpu().clone()
    fn()
    check_decode(q, k, v, A_log, a, dt_bias, b, initial_state_ref, output, state, update_state=not disable_state_update)
    del initial_state_ref
    time_us = benchmark_timer(fn)
    flops = _gdn_mtp_flops(batch_size=batch_size, seq_len=seq_len, num_q_heads=num_q_heads, num_v_heads=num_v_heads, head_size=head_size)
    bytes_rw = _gdn_mtp_bytes(
        batch_size=batch_size,
        seq_len=seq_len,
        num_q_heads=num_q_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        input_dtype=dtype,
        output_dtype=dtype,
        disable_state_update=disable_state_update,
        cache_intermediate_states=cache_intermediate_states,
    )
    return {
        "kernel": "mate/gdn_mtp",
        "operation": "gated_deltanet_mtp_fp32_vk_smem",
        "params": {
            "B": batch_size,
            "T": seq_len,
            "Hq": num_q_heads,
            "Hv": num_v_heads,
            "D": head_size,
            "dtype": str(dtype).split(".")[-1],
            "tile_v": tile_v,
            "ilp_rows": ilp_rows,
            "cache_intermediate": cache_intermediate_states,
            "update_state": not disable_state_update,
        },
        "time_us": time_us,
        "bandwidth_gbs": bytes_rw / time_us / 1000.0,
        "extras": {"bytes_rw": bytes_rw, "flops": flops, "tflops": flops / time_us / 1000000.0},
    }
