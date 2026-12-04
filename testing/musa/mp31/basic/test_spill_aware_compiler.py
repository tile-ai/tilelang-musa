import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import tilelang
import tilelang.musa.compiler as musa_compiler
from tvm.target import Target


def test_parse_mcc_res_usage():
    sample = """
    Compiling entry function 'main_kernel' for 'mp_31'
    Used 192 registers, Temp 192, Spill load: 0, Spill store: 0, Local memory: 0
    """
    res = musa_compiler.parse_mcc_res_usage(sample)
    assert res["ok"] is True
    assert res["registers_max"] == 192
    assert res["spill_load_bytes"] == 0
    assert res["spill_store_bytes"] == 0
    assert res["spill_zero"] is True

    spilling = """
    Compiling entry function 'main_kernel' for 'mp_31'
    Used 192 registers, Temp 192, Spill load: 96, Spill store: 96, Local memory: 128
    """
    res2 = musa_compiler.parse_mcc_res_usage(spilling)
    assert res2["ok"] is True
    assert res2["spill_load_bytes"] == 96
    assert res2["spill_zero"] is False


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
        lambda cmd, code: {"ok": True, "returncode": 0, "registers_max": 192, "spill_load_bytes": 64, "spill_store_bytes": 64, "spill_zero": False},
    )
    out_spill = musa_compiler._select_spill_aware_command(base_cmd, fused_code, target)
    assert out_spill == base_cmd

    # 3. Fused kernel where Tier 1 spills but Tier 2 is 0B -> selects Tier 2 (no -misched=mtgpu-max-ilp)
    def _tier2_probe(cmd, code):
        if any("-misched=mtgpu-max-ilp" in a for a in cmd):
            return {"ok": True, "returncode": 0, "registers_max": 192, "spill_load_bytes": 32, "spill_store_bytes": 32, "spill_zero": False}
        return {"ok": True, "returncode": 0, "registers_max": 192, "spill_load_bytes": 0, "spill_store_bytes": 0, "spill_zero": True}

    monkeypatch.setattr(musa_compiler, "query_mcc_res_usage", _tier2_probe)
    out_t2 = musa_compiler._select_spill_aware_command(base_cmd, fused_code, target)
    assert "-mtgpu-load-cluster-mutation=1" in out_t2
    assert "-Od3" in out_t2 and "-O2" in out_t2
    assert not any("-misched=mtgpu-max-ilp" in a for a in out_t2)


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
