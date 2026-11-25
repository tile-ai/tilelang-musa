"""Frozen MP31 model dependency adapted to current MUSA interfaces."""

from .sparse_mla_fwd_pipelined_v2 import sparse_mla_fwd_interface, ref_sparse_mla_fwd_interface
import torch


def get_test_device() -> str:
    return "musa"


def run_reference_check(
    S=4096, SKV=8192, H=128, HKV=1, DQK=576, DV=512, topk=2048, dtype=torch.bfloat16, check_correctness=True, perf_test=False, threads=640
):
    torch.random.manual_seed(0)
    device = get_test_device()
    q = torch.randn((S, H, DQK), dtype=dtype, device=device).requires_grad_(True)
    kv = torch.randn((SKV, HKV, DQK), dtype=dtype, device=device).requires_grad_(True)
    indices = torch.full((S, HKV, topk), -1, dtype=torch.int32, device=device)
    for t in range(S):
        for h in range(HKV):
            i_i = torch.randperm(max(1, t), device=device)[:topk]
            indices[t, h, : len(i_i)] = i_i
    tl_out, _ = sparse_mla_fwd_interface(q, kv, indices, d_v=DV, threads=threads, verbose=False)
    if check_correctness:
        ref_out = ref_sparse_mla_fwd_interface(q, kv, indices, d_v=DV)
        torch.testing.assert_close(tl_out, ref_out.to(device), rtol=0.01, atol=0.01)
        print("assert_tensors_similar passed")

    def fn():
        return sparse_mla_fwd_interface(q, kv, indices, d_v=DV, threads=threads)

    if perf_test:
        from tilelang.profiler import do_bench

        ms = do_bench(fn, rep=10, warmup=2)
        print(f"Average time: {ms:.3f} ms")
        print("fwd io bandwidth = ", S * DQK * topk * 2 / (ms * 0.001) / 1000000000000.0)
        print("fwd tflops = ", S * (DQK + DV) * topk * 2 * H / (ms * 0.001) / 1000000000000.0)
        io_bytes = S * H * DQK * 2 + S * HKV * topk * DQK * 2 + S * HKV * topk * 4 + S * H * DV * 2
        total_flops = S * (DQK + DV) * topk * 2 * H
        bandwidth_tbps = io_bytes / (ms * 0.001) / 1000000000000.0
        tflops = total_flops / ms * 1e-09
        print(
            f"[PERF] case=sparse_mla_fwd_pipelined_v2 device={device} params= S={S},SKV={SKV},H={H},HKV={HKV},DQK={DQK},DV={DV},topk={topk}"
        )
        print(f"[PERF] avg_time_ms={ms:.3f} bandwidth_TBps={bandwidth_tbps:.6f} tflops={tflops:.6f}")
        time_us = ms * 1000.0
        return {
            "kernel": "modelops/sparse_mla_fwd_pipelined_v2",
            "operation": "sparse_mla_prefill",
            "params": {
                "S": S,
                "SKV": SKV,
                "H": H,
                "HKV": HKV,
                "DQK": DQK,
                "DV": DV,
                "topk": topk,
                "dtype": str(dtype).split(".")[-1],
                "threads": threads,
            },
            "time_us": time_us,
            "bandwidth_gbs": bandwidth_tbps * 1000.0,
            "extras": {"bytes_rw": io_bytes, "flops": total_flops, "tflops": tflops},
        }
    return None
