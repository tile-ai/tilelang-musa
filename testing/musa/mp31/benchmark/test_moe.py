"""MP31 MoE routing and token permutation model regressions."""

import pytest
import torch
import torch.nn.functional as F

import tilelang
import tilelang.language as T
import tilelang.testing


NUM_TOKENS = 17
NUM_EXPERTS = 32
VOCAB_SIZE = 64
TOPK = 4
NUM_SHARED_EXPERTS = 1
OUTPUT_TOPK = TOPK + NUM_SHARED_EXPERTS


@tilelang.jit(
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        "tl.enable_musa_burst": True,
        "tl.enable_reduce_burst": True,
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: True,
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
    },
)
def hash_topk_warp_kernel(
    router_logits: T.Tensor((NUM_TOKENS, NUM_EXPERTS), T.float32),
    input_ids: T.Tensor((NUM_TOKENS,), T.int32),
    tid2eid: T.Tensor((VOCAB_SIZE, TOPK), T.int32),
    routed_scores: T.Tensor((NUM_TOKENS, OUTPUT_TOPK), T.float32),
    routed_ids: T.Tensor((NUM_TOKENS, OUTPUT_TOPK), T.int64),
    shared_weight: T.float32,
):
    with T.Kernel(NUM_TOKENS, threads=32) as token_id:
        tx = T.get_thread_binding()
        expert_id = T.alloc_local((1,), T.int32)
        score = T.alloc_local((1,), T.float32)
        expert_id[0] = 0
        score[0] = 0.0

        if tx < TOPK:
            expert_id[0] = tid2eid[input_ids[token_id], tx]
            logit = router_logits[token_id, expert_id[0]]
            score[0] = T.sqrt(T.log(1.0 + T.exp(logit)))

        denominator = T.warp_reduce_sum(score[0])
        if tx < OUTPUT_TOPK:
            if tx < TOPK:
                routed_ids[token_id, tx] = T.cast(expert_id[0], T.int64)
                routed_scores[token_id, tx] = score[0] / T.max(denominator, 1e-20)
            else:
                routed_ids[token_id, tx] = NUM_EXPERTS + tx - TOPK
                routed_scores[token_id, tx] = shared_weight


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_hash_topk_warp_matches_reference():
    torch.manual_seed(0)
    device = "musa"
    shared_weight = 0.25
    router_logits = torch.randn((NUM_TOKENS, NUM_EXPERTS), device=device, dtype=torch.float32)
    input_ids = torch.randint(0, VOCAB_SIZE, (NUM_TOKENS,), device=device, dtype=torch.int32)
    tid2eid = torch.arange(VOCAB_SIZE * TOPK, device=device, dtype=torch.int32)
    tid2eid = (tid2eid.reshape(VOCAB_SIZE, TOPK) * 7) % NUM_EXPERTS
    routed_scores = torch.empty((NUM_TOKENS, OUTPUT_TOPK), device=device, dtype=torch.float32)
    routed_ids = torch.empty((NUM_TOKENS, OUTPUT_TOPK), device=device, dtype=torch.int64)

    hash_topk_warp_kernel(
        router_logits,
        input_ids,
        tid2eid,
        routed_scores,
        routed_ids,
        shared_weight,
    )

    selected_ids = tid2eid[input_ids.long()].long()
    selected_logits = torch.gather(router_logits, 1, selected_ids)
    selected_scores = torch.sqrt(F.softplus(selected_logits))
    selected_scores = selected_scores / selected_scores.sum(dim=1, keepdim=True)
    ref_scores = torch.cat(
        [
            selected_scores,
            torch.full(
                (NUM_TOKENS, NUM_SHARED_EXPERTS),
                shared_weight,
                device=device,
                dtype=torch.float32,
            ),
        ],
        dim=1,
    )
    ref_ids = torch.cat(
        [
            selected_ids,
            torch.full(
                (NUM_TOKENS, NUM_SHARED_EXPERTS),
                NUM_EXPERTS,
                device=device,
                dtype=torch.int64,
            ),
        ],
        dim=1,
    )

    torch.testing.assert_close(routed_scores.cpu(), ref_scores.cpu(), rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(routed_ids.cpu(), ref_ids.cpu(), rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_representative_topk_gate():
    from testing.musa.mp31.benchmark._tilekernels.moe.topk_gate_kernel import topk_gate

    scores = torch.randn((8001, 256), dtype=torch.float32, device="musa")
    actual = topk_gate(scores, 8).cpu()
    # Stable descending order gives the smaller expert index on ties.
    expected = torch.argsort(scores.cpu(), dim=1, descending=True, stable=True)[:, :8]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("groups,experts", [(12, 6), (8, 32), (16, 16)], ids=["72-12", "256-8", "256-16"])
def test_representative_topk_groups(groups, experts):
    from testing.musa.mp31.benchmark._tilekernels.moe.topk_sum_and_topk_group_idx_kernel import topk_sum_and_topk_group_idx

    scores = torch.randn((8001, groups, experts), dtype=torch.float32, device="musa")
    actual = topk_sum_and_topk_group_idx(scores, 2, 4).cpu()
    group_scores = torch.topk(scores.cpu(), 2, dim=2).values.sum(dim=2)
    expected = torch.argsort(group_scores, dim=1, descending=True, stable=True)[:, :4]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _sequential_topk_mapping():
    mapping = torch.arange(4001 * 6, dtype=torch.int32, device="musa").reshape(4001, 6)
    expert = (torch.arange(4001 * 6, dtype=torch.int32, device="musa") % 72).contiguous()
    return mapping, expert


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_representative_expand_to_fused():
    from testing.musa.mp31.benchmark._tilekernels.moe.expand_to_fused_kernel import expand_to_fused

    x = torch.randn((4001, 4096), dtype=torch.bfloat16, device="musa")
    mapping, experts = _sequential_topk_mapping()
    actual = expand_to_fused(x, mapping, experts).cpu()
    torch.testing.assert_close(actual, x.cpu().repeat_interleave(6, dim=0), atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_representative_reduce_fused():
    from testing.musa.mp31.benchmark._tilekernels.moe.reduce_fused_kernel import reduce_fused

    x = torch.randn((4001 * 6, 4096), dtype=torch.bfloat16, device="musa")
    weights = torch.rand((4001, 6), dtype=torch.float32, device="musa")
    mapping, _ = _sequential_topk_mapping()
    actual = reduce_fused(x, weights, mapping).cpu()
    values, cpu_weights = x.cpu().float().reshape(4001, 6, 4096), weights.cpu()
    expected = torch.zeros((4001, 4096), dtype=torch.float32)
    for k in range(6):
        expected += values[:, k, :] * cpu_weights[:, k, None]
    tilelang.testing.torch_assert_close(actual.float(), expected.bfloat16().float(), rtol=1e-2, atol=1e-2, max_mismatched_ratio=0.01)
