import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import tilelang
import tilelang.testing
import tilelang.musa.compiler as musa_compiler
from tvm.target import Target


def test_parse_mcc_res_usage():
    sample = """
    Compiling entry function 'main_kernel' for 'mp_31'
    Used 192 registers, Temp 192, Spill load: 0 Bytes, Spill store: 0 Bytes, Local memory: 0 Bytes, Stack frame: 0 Bytes
    """
    res = musa_compiler.parse_mcc_res_usage(sample)
    assert res["ok"] is True
    assert res["registers_max"] == 192
    assert res["spill_load_bytes"] == 0
    assert res["spill_store_bytes"] == 0
    assert res["local_memory_bytes"] == 0
    assert res["stack_frame_bytes"] == 0
    assert res["reg_spill_zero"] is True
    assert res["local_memory_zero"] is True
    assert res["spill_zero"] is True

    spilling = """
    Compiling entry function 'main_kernel' for 'mp_31'
    Used 192 registers, Temp 192, Spill load: 96 Bytes, Spill store: 96 Bytes, Local memory: 128 Bytes, Stack frame: 128 Bytes
    """
    res2 = musa_compiler.parse_mcc_res_usage(spilling)
    assert res2["ok"] is True
    assert res2["spill_load_bytes"] == 96
    assert res2["local_memory_bytes"] == 128
    assert res2["stack_frame_bytes"] == 128
    assert res2["reg_spill_zero"] is False
    assert res2["local_memory_zero"] is False
    assert res2["spill_zero"] is False

    # Negative control: unpromoted alloca puts 128B in Local memory / Stack frame
    # while register-allocator Spill load/store remain 0B -> MUST fail spill_zero!
    local_mem_only = """
    Compiling entry function 'main_kernel' for 'mp_31'
    Used 120 registers, Temp 120, Spill load: 0 Bytes, Spill store: 0 Bytes, Local memory: 128 Bytes, Stack frame: 128 Bytes
    """
    res3 = musa_compiler.parse_mcc_res_usage(local_mem_only)
    assert res3["ok"] is True
    assert res3["spill_load_bytes"] == 0
    assert res3["spill_store_bytes"] == 0
    assert res3["local_memory_bytes"] == 128
    assert res3["stack_frame_bytes"] == 128
    assert res3["reg_spill_zero"] is True
    assert res3["local_memory_zero"] is False
    assert res3["spill_zero"] is False

    # Negative control: non-zero Stack frame alone also fails local_memory_zero / spill_zero.
    stack_only = """
    Compiling entry function 'main_kernel' for 'mp_31'
    Used 120 registers, Temp 120, Spill load: 0 Bytes, Spill store: 0 Bytes, Local memory: 0 Bytes, Stack frame: 64 Bytes
    """
    res4 = musa_compiler.parse_mcc_res_usage(stack_only)
    assert res4["ok"] is True
    assert res4["stack_frame_bytes"] == 64
    assert res4["local_memory_zero"] is False
    assert res4["spill_zero"] is False

    # Multi-kernel output: any single entry with Local memory > 0 fails the module gate.
    multi = sample + "\n" + local_mem_only.replace("main_kernel", "aux_kernel")
    res5 = musa_compiler.parse_mcc_res_usage(multi)
    assert res5["ok"] is True
    assert res5["local_memory_bytes"] == 128
    assert res5["spill_zero"] is False


def test_spill_aware_contract_skips_pure_gemm_and_rolls_back_on_spill(monkeypatch):
    target = Target({"kind": "musa", "arch": "mp_31"})
    base_cmd = ["mcc", "--cuda-device-only", "--cuda-gpu-arch=mp_31", "-o", "out.mubin", "in.mu"]

    # 1. Pure GEMM is skipped immediately without probing mcc
    called = []
    monkeypatch.setattr(musa_compiler, "query_mcc_res_usage", lambda cmd, code: called.append(cmd) or {"ok": True, "spill_zero": True})
    out_pure = musa_compiler._select_spill_aware_command(base_cmd, "tl::sqmma_ss<256, 256, 64>(...);", target)
    assert out_pure == base_cmd
    assert called == []

    # 2. Fused kernel where baseline spills even with -Od3 -O2 -> fail-closed rollback to base_cmd
    fused_code = "tl::sqmma_ss<256, 128, 128>(...); exp2f(x); tl::reduce_burst_max4(a, b);"
    monkeypatch.setattr(
        musa_compiler,
        "query_mcc_res_usage",
        lambda cmd, code: {
            "ok": True,
            "returncode": 0,
            "registers_max": 192,
            "spill_load_bytes": 64,
            "spill_store_bytes": 64,
            "local_memory_bytes": 0,
            "stack_frame_bytes": 0,
            "spill_zero": False,
        },
    )
    out_spill = musa_compiler._select_spill_aware_command(base_cmd, fused_code, target)
    assert out_spill == base_cmd

    # 3. Fused kernel where Tier 1 spills but Tier 2 is 0B -> selects Tier 2 (no -misched=mtgpu-max-ilp)
    def _tier2_probe(cmd, code):
        if any("-misched=mtgpu-max-ilp" in a for a in cmd):
            return {
                "ok": True,
                "returncode": 0,
                "registers_max": 192,
                "spill_load_bytes": 32,
                "spill_store_bytes": 32,
                "local_memory_bytes": 0,
                "stack_frame_bytes": 0,
                "spill_zero": False,
            }
        return {
            "ok": True,
            "returncode": 0,
            "registers_max": 192,
            "spill_load_bytes": 0,
            "spill_store_bytes": 0,
            "local_memory_bytes": 0,
            "stack_frame_bytes": 0,
            "spill_zero": True,
        }

    monkeypatch.setattr(musa_compiler, "query_mcc_res_usage", _tier2_probe)
    out_t2 = musa_compiler._select_spill_aware_command(base_cmd, fused_code, target)
    assert "-mtgpu-load-cluster-mutation=1" in out_t2
    assert "-Od3" in out_t2 and "-O2" in out_t2
    assert not any("-misched=mtgpu-max-ilp" in a for a in out_t2)

    # 4. Negative control: baseline has Spill load/store == 0B but Local memory == 128B -> fail-closed rollback
    lmem_log = """
    Compiling entry function 'main_kernel' for 'mp_31'
    Used 120 registers, Temp 120, Spill load: 0 Bytes, Spill store: 0 Bytes, Local memory: 128 Bytes, Stack frame: 128 Bytes
    """
    monkeypatch.setattr(
        musa_compiler,
        "query_mcc_res_usage",
        lambda cmd, code: {**musa_compiler.parse_mcc_res_usage(lmem_log), "returncode": 0},
    )
    out_lmem = musa_compiler._select_spill_aware_command(base_cmd, fused_code, target)
    assert out_lmem == base_cmd

    # 5. Negative control: Tier 1 triggers Local memory == 128B (with 0B Spill load/store), Tier 2 is clean -> selects Tier 2
    clean_log = """
    Compiling entry function 'main_kernel' for 'mp_31'
    Used 120 registers, Temp 120, Spill load: 0 Bytes, Spill store: 0 Bytes, Local memory: 0 Bytes, Stack frame: 0 Bytes
    """

    def _tier1_lmem_probe(cmd, code):
        log = lmem_log if any("-misched=mtgpu-max-ilp" in a for a in cmd) else clean_log
        return {**musa_compiler.parse_mcc_res_usage(log), "returncode": 0}

    monkeypatch.setattr(musa_compiler, "query_mcc_res_usage", _tier1_lmem_probe)
    out_t2_lmem = musa_compiler._select_spill_aware_command(base_cmd, fused_code, target)
    assert "-mtgpu-load-cluster-mutation=1" in out_t2_lmem
    assert not any("-misched=mtgpu-max-ilp" in a for a in out_t2_lmem)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_query_mcc_res_usage_rejects_real_local_memory_alloca():
    """Live mcc negative control: unpromoted alloca reports 0B Spill load/store but >0B Local memory."""
    lmem_mu = r"""
#include <stdint.h>
__global__ void lmem_probe(const uint4* __restrict__ in, uint4* __restrict__ out, int k_iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint16_t buf[64];
    for (int i = 0; i < k_iters; ++i) {
        *reinterpret_cast<uint4*>(buf + (i & 7) * 8) = in[tid * 8 + (i & 7)];
    }
    uint32_t acc = 0u;
    for (int i = 0; i < 64; ++i) acc += buf[i];
    uint4 v = *reinterpret_cast<const uint4*>(buf + ((k_iters - 1) & 7) * 8);
    v.x ^= acc;
    out[tid] = v;
}
"""
    cmd = ["mcc", "--musa-device-only", "--offload-arch=mp_31", "-Od3", "-O2", "-c", "-o", "probe.o", "probe.mu"]
    res = musa_compiler.query_mcc_res_usage(cmd, lmem_mu)
    assert res["ok"] is True
    assert res["returncode"] == 0
    assert res["spill_load_bytes"] == 0
    assert res["spill_store_bytes"] == 0
    assert res["local_memory_bytes"] > 0
    assert res["reg_spill_zero"] is True
    assert res["local_memory_zero"] is False
    assert res["spill_zero"] is False


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_spill_aware_compiler_live_model_mha(monkeypatch):
    repo_root = Path(__file__).resolve().parents[4]
    mha_path = repo_root / "testing/musa/mp31/benchmark/_attention/model_mha.py"
    if not mha_path.exists():
        pytest.skip("model_mha.py benchmark not present")

    spec = importlib.util.spec_from_file_location("test_v0116_model_mha", str(mha_path))
    mha_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mha_mod)

    seen_cmds = []
    orig_run = musa_compiler.run_compiler

    def _spy(cmd, code, target, *, verbose=False):
        seen_cmds.append(list(cmd))
        return orig_run(cmd, code, target, verbose=verbose)

    monkeypatch.setattr(musa_compiler, "run_compiler", _spy)

    B, H, S, D = 1, 4, 1024, 128
    torch.manual_seed(0)
    q = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    k = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    v = torch.randn((B, H, S, D), device="musa", dtype=torch.float16) * 0.5
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=False)

    tilelang.disable_cache()
    ker = tilelang.compile(
        mha_mod.flashattn(B, H, S, S, D, is_causal=False),
        out_idx=[3],
        target="musa",
        pass_configs={
            "tl.enable_fast_math": True,
            "tl.enable_musa_burst": True,
            "tl.enable_reduce_burst": True,
            "tl.musa_spill_aware_compile": True,
        },
    )
    assert seen_cmds, "Expected run_compiler to be invoked"
    final_cmd = seen_cmds[-1]
    assert "-ffast-math" in final_cmd
    assert "-Od3" in final_cmd and "-O2" in final_cmd
    assert "-misched=mtgpu-max-ilp" in final_cmd

    out = ker(q, k, v)
    torch.musa.synchronize()
    torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)
