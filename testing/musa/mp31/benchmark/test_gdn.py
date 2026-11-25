"""Frozen MP31 GDN dependency adapted to current MUSA interfaces."""

import pytest
import torch
import tilelang
import tilelang.language as T
import tilelang.testing

from testing.musa.mp31.benchmark._gdn import cases
from testing.musa.mp31.benchmark._gdn.gdn_chunk_local_cumsum import chunk_local_cumsum


@tilelang.jit(
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        "tl.enable_musa_burst": True,
        "tl.enable_reduce_burst": True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        "tl.disable_index_type_promotion": True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
    execution_backend="tvm_ffi",
)
def gdn_l2norm_kernel(dtype: str, rows_per_block: int = 16, lanes_per_row: int = 4):
    batch = T.dynamic("batch")
    num_tokens = T.dynamic("num_tokens")
    num_heads = T.dynamic("num_heads")
    head_dim = 128
    vec_size = head_dim // lanes_per_row
    num_shuffles = lanes_per_row.bit_length() - 1
    threads = rows_per_block * lanes_per_row
    x_stride_b = T.dynamic("x_stride_b")
    x_stride_t = T.dynamic("x_stride_t")
    x_stride_h = T.dynamic("x_stride_h")
    x_shape = (batch, num_tokens, num_heads, head_dim)
    x_strides = (x_stride_b, x_stride_t, x_stride_h, 1)

    @T.prim_func
    def kernel(x: T.StridedTensor(x_shape, x_strides, dtype), eps: T.float32):
        total_rows = batch * num_tokens * num_heads
        num_blocks = T.ceildiv(total_rows, rows_per_block)
        with T.Kernel(num_blocks, threads=threads) as block_idx:
            tid = T.get_thread_binding()
            lane = tid % lanes_per_row
            row = block_idx * rows_per_block + tid // lanes_per_row
            x_local = T.alloc_local((vec_size,), T.float32)
            norm2_local = T.alloc_local((1,), T.float32)
            if row < total_rows:
                batch_idx = row // (num_tokens * num_heads)
                token_idx = row // num_heads % num_tokens
                head_idx = row % num_heads
                norm2_local[0] = 0.0
                for i in T.vectorized(vec_size):
                    dim_idx = lane * vec_size + i
                    x_local[i] = T.cast(x[batch_idx, token_idx, head_idx, dim_idx], T.float32)
                    norm2_local[0] += x_local[i] * x_local[i]
                for offset in T.unroll(num_shuffles):
                    norm2_local[0] += T.shfl_xor(norm2_local[0], lanes_per_row // 2 >> offset)
                for i in T.vectorized(vec_size):
                    dim_idx = lane * vec_size + i
                    x[batch_idx, token_idx, head_idx, dim_idx] = T.cast(x_local[i] * T.rsqrt(norm2_local[0] + eps), dtype)

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_gdn_l2norm_matches_reference():
    torch.manual_seed(0)
    eps = 1e-06
    x = torch.randn((1, 7, 2, 128), device="musa", dtype=torch.bfloat16)
    ref = x.float() * torch.rsqrt(x.float().square().sum(dim=-1, keepdim=True) + eps)
    ref = ref.bfloat16()
    kernel = gdn_l2norm_kernel("bfloat16")
    kernel(x, eps)
    torch.testing.assert_close(x, ref, rtol=0.02, atol=0.02)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_gdn_chunk_local_cumsum_tail_matches_reference():
    torch.manual_seed(0)
    gates = torch.rand((1, 70, 8), device="musa", dtype=torch.float32)
    gates = (0.5 + gates * 0.5).bfloat16()
    out = chunk_local_cumsum(gates, chunk_size=64)
    ref = torch.empty_like(gates)
    ref[:, :64] = torch.log(gates[:, :64].float()).cumsum(dim=1).bfloat16()
    ref[:, 64:] = torch.log(gates[:, 64:].float()).cumsum(dim=1).bfloat16()
    torch.testing.assert_close(out, ref, rtol=0.02, atol=0.02)


GDN_CASES = [*cases.build_gdn_decode_cases(), *cases.build_gdn_mtp_cases(), *cases.build_gdn_prefill_cases()]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_gdn_block_reference_matches_token_recurrence():
    from testing.musa.mp31.benchmark._gdn.reference import prefill_chunk

    torch.manual_seed(17)
    q, k, v = (torch.randn(2, 70, 8) for _ in range(3))
    k = torch.nn.functional.normalize(k, dim=-1)
    alpha = torch.exp(-torch.rand(2, 70))
    beta = torch.sigmoid(torch.randn(2, 70))
    initial = torch.randn(2, 8, 8)
    state = initial.clone()
    actual = []
    for begin in (0, 64):
        end = min(begin + 64, 70)
        result, state = prefill_chunk(
            q[:, begin:end], k[:, begin:end], v[:, begin:end], alpha[:, begin:end], beta[:, begin:end], state, 8**-0.5
        )
        actual.append(result)
    actual = torch.cat(actual, dim=1)
    naive_state = initial.clone()
    expected = []
    for token in range(70):
        key = k[:, token]
        naive_state *= alpha[:, token, None, None]
        residual = beta[:, token, None] * (v[:, token] - (key.unsqueeze(1) @ naive_state).squeeze(1))
        naive_state += key.unsqueeze(-1) * residual.unsqueeze(-2)
        expected.append((q[:, token].unsqueeze(1) @ naive_state).squeeze(1) * (8**-0.5))
    torch.testing.assert_close(actual, torch.stack(expected, dim=1), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(state, naive_state, rtol=1e-4, atol=1e-5)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("case", GDN_CASES, ids=lambda case: case.name)
def test_gdn_benchmark_case(case):
    if case.runner == "gdn_decode":
        batch, hq, hv, dim = case.args
        record = cases.benchmark_gdn_decode_case(
            batch_size=batch, num_q_heads=hq, num_v_heads=hv, head_size=dim, dtype=torch.bfloat16, device="musa"
        )
    elif case.runner == "gdn_mtp":
        batch, tokens, hq, hv, dim = case.args
        record = cases.benchmark_gdn_mtp_case(
            batch_size=batch,
            seq_len=tokens,
            num_q_heads=hq,
            num_v_heads=hv,
            head_size=dim,
            dtype=torch.bfloat16,
            cache_intermediate_states=False,
            disable_state_update=True,
            device="musa",
        )
    else:
        assert case.runner == "gdn_prefill"
        endpoints, hq, hv, dim = case.args
        record = cases.benchmark_gdn_prefill_case(
            endpoints=endpoints, num_q_heads=hq, num_v_heads=hv, head_size=dim, dtype=torch.bfloat16, device="musa"
        )
    assert record["time_us"] > 0 and record["bandwidth_gbs"] > 0
