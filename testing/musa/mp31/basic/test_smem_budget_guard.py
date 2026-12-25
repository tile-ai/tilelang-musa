import warnings

import pytest

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


def _make_smem_kernel(rows: int, cols: int, num_stages: int):
    @T.prim_func
    def kernel(
        A: T.Tensor((rows, cols), "float16"),
        B: T.Tensor((rows, cols), "float16"),
        C: T.Tensor((rows, cols), "float16"),
    ):
        with T.Kernel(1, threads=256):
            A_shared = T.alloc_shared((rows, cols), "float16")
            B_shared = T.alloc_shared((rows, cols), "float16")
            for _k in T.Pipelined(4, num_stages=num_stages):
                T.copy(A, A_shared)
                T.copy(B, B_shared)
                for i, j in T.Parallel(rows, cols):
                    C[i, j] = A_shared[i, j] + B_shared[i, j]

    return kernel


def _lower_mp31(func, pass_configs):
    target = tvm.target.Target({"kind": "musa", "arch": "mp_31"})
    with target, tvm.transform.PassContext(config=pass_configs):
        return tilelang.lower(func, target=target, enable_device_compile=False)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_smem_budget_guard_raises_in_strict_mode():
    # Two 256x128 FP16 buffers * 2 pipeline stages = 262,144 B > 196,608 B (192 KiB).
    func = _make_smem_kernel(256, 128, num_stages=2)
    with pytest.raises(ValueError, match="exceeding MP31 limit 196608 B"):
        _lower_mp31(
            func,
            {
                "tl.musa_smem_budget_guard": True,
                "tl.musa_smem_budget_strict": True,
            },
        )


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_smem_budget_guard_warns_by_default_and_passes_within_limit():
    over_limit = _make_smem_kernel(256, 128, num_stages=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _lower_mp31(over_limit, {"tl.musa_smem_budget_guard": True})
    assert any(issubclass(w.category, ResourceWarning) and "196608 B" in str(w.message) for w in caught)

    within_limit = _make_smem_kernel(128, 128, num_stages=1)
    _lower_mp31(
        within_limit,
        {
            "tl.musa_smem_budget_guard": True,
            "tl.musa_smem_budget_strict": True,
        },
    )


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_smem_budget_guard_disabled_opt_out():
    over_limit = _make_smem_kernel(256, 128, num_stages=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _lower_mp31(
            over_limit,
            {
                "tl.musa_smem_budget_guard": False,
                "tl.musa_smem_budget_strict": True,
            },
        )
    assert not any(issubclass(w.category, ResourceWarning) and "SMEM Guard" in str(w.message) for w in caught)


def test_mp31_smem_budget_guard_counts_subbyte_fp4_buffers():
    from tilelang.musa.transform.smem_guard import CheckMP31SmemBudget, _estimate_shared_bytes
    from tvm import IRModule, tirx

    buf = tirx.decl_buffer((256, 128), "float4_e2m1fn", scope="shared")
    func = tirx.PrimFunc(
        params=[],
        body=tirx.SeqStmt([tirx.AllocBuffer(buf), tirx.Evaluate(0)]),
    ).with_attr("tirx.is_global_func", True)
    dyn_b, static_b = _estimate_shared_bytes(func)
    assert dyn_b == 0
    assert static_b == 256 * 128 // 2  # 16,384 B (4 bits per element)

    mod = IRModule({"fp4_kernel": func})
    with pytest.raises(ValueError, match="requires 16384 B shared memory"):
        CheckMP31SmemBudget(strict=True, limit_bytes=8192)(mod)
