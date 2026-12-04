"""Tests for packed vector local buffer emission in CodeGenMUSA (prevents MCC local-memory stack spills)."""

import re
import subprocess
import tempfile
from pathlib import Path

import torch
import tilelang
import tilelang.language as T
import tilelang.testing


def _make_reg_stage_kernel(N: int = 64, dtype: str = "bfloat16"):
    @T.prim_func
    def main(
        X: T.Tensor((N, 512), dtype),
        Y: T.Tensor((N, 512), dtype),
    ):
        with T.Kernel(1, threads=512) as (bx,):
            S = T.alloc_shared((N, 512), dtype)
            reg_buf = T.alloc_local((64,), dtype)
            tid = T.get_thread_binding()
            tx = tid % 8
            ty = tid // 8
            T.copy(X, S)
            T.sync_threads()
            for u in T.unroll(8):
                for v in T.vectorized(8):
                    reg_buf[u * 8 + v] = S[ty, u * 64 + tx * 8 + v]
            T.sync_threads()
            for u in T.unroll(8):
                for v in T.vectorized(8):
                    S[ty, u * 64 + tx * 8 + v] = reg_buf[u * 8 + v]
            T.sync_threads()
            T.copy(S, Y)

    return main


def _make_mixed_width_local_kernel():
    @T.prim_func
    def main(
        X: T.Tensor((8,), "bfloat16"),
        Y: T.Tensor((8,), "bfloat16"),
    ):
        with T.Kernel(1, threads=32) as (bx,):
            buf = T.alloc_local((8,), "bfloat16")
            tid = T.get_thread_binding()
            if tid == 0:
                for v in T.vectorized(8):
                    buf[v] = X[v]
                # Scalar read forces mixed width -> must NOT be promoted to packed vector array
                for i in T.serial(8):
                    Y[i] = buf[i]

    return main


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_packed_vector_local_array_codegen_and_zero_lmem():
    prog = _make_reg_stage_kernel(64, "bfloat16")
    kernel = tilelang.compile(prog, out_idx=[-1], target="musa", execution_backend="tvm_ffi")
    src = kernel.get_kernel_source()

    assert re.search(r"\buint4\s+reg_buf\[8\]\s*;", src), f"Expected `uint4 reg_buf[8];` in:\n{src}"
    assert "*(uint4*)(reg_buf" not in src, f"Unexpected pointer type-pun on `reg_buf` in:\n{src}"

    # Verify MCC compiles with 0 Bytes local memory & stack frame
    with tempfile.TemporaryDirectory() as td:
        mu = Path(td) / "packed_local.mu"
        mu.write_text(src, encoding="utf-8")
        res = subprocess.run(
            [
                "mcc",
                "--offload-arch=mp_31",
                "--cuda-device-only",
                "-O3",
                "-I",
                str(Path(tilelang.__file__).resolve().parent.parent / "src"),
                "-res-usage",
                "-c",
                str(mu),
                "-o",
                str(Path(td) / "packed_local.o"),
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stdout + res.stderr
        combined = res.stdout + res.stderr
        m_lm = re.search(r"Local memory:\s*(\d+)\s*Bytes", combined)
        assert m_lm is not None and int(m_lm.group(1)) == 0, f"Expected 0B local memory, got:\n{combined}"

    # Live GPU execution check
    torch.manual_seed(0)
    x = torch.randn((64, 512), dtype=torch.bfloat16, device="musa")
    y = kernel(x)
    torch.musa.synchronize()
    assert torch.equal(y, x)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mixed_width_local_buffer_preserves_scalar_array():
    prog = _make_mixed_width_local_kernel()
    kernel = tilelang.compile(prog, out_idx=[-1], target="musa", execution_backend="tvm_ffi")
    src = kernel.get_kernel_source()

    assert re.search(r"\bmt_bfloat16\s+buf\[8\]\s*;", src), f"Expected element array `mt_bfloat16 buf[8];` in:\n{src}"

    torch.manual_seed(0)
    x = torch.randn((8,), dtype=torch.bfloat16, device="musa")
    y = kernel(x)
    torch.musa.synchronize()
    assert torch.equal(y, x)


if __name__ == "__main__":
    tilelang.testing.main()
