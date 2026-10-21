"""Develop-compatible fragment defaults and independent late burst planning."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.musa.transform.fragment_vectorize import disable_fragment_vectorize


@pytest.mark.parametrize("version,disabled", [("5.2.0", True), ("5.3.0", False), ("5.10.0", False)])
@tilelang.testing.requires_musa
def test_fragment_vectorize_version_default(version, disabled):
    with patch("tilelang.musa.transform.fragment_vectorize.subprocess.check_output", return_value="mcc version " + version):
        assert disable_fragment_vectorize(SimpleNamespace(config={})) == disabled


@pytest.mark.parametrize("disabled", [False, True])
@tilelang.testing.requires_musa
def test_fragment_vectorize_explicit_override(disabled):
    with patch("tilelang.musa.transform.fragment_vectorize.subprocess.check_output", side_effect=AssertionError("must not probe")):
        assert disable_fragment_vectorize(SimpleNamespace(config={"tl.disable_fragment_vectorize": disabled})) == disabled


@tilelang.testing.requires_musa
def test_fragment_vectorize_unknown_version_warns():
    with (
        patch("tilelang.musa.transform.fragment_vectorize.subprocess.check_output", side_effect=OSError("missing")),
        pytest.warns(UserWarning, match="disabling fragment-only"),
    ):
        assert disable_fragment_vectorize(SimpleNamespace(config={}))


def _fragment_kernel(kind):
    @T.prim_func
    def kernel(A: T.Tensor((128, 32), "float32"), S: T.Tensor((128, 2), "float32"), O: T.Tensor((128, 32), "float32")):
        with T.Kernel(1, threads=128):
            F = T.alloc_fragment((128, 32), "float32")
            T.annotate_layout({F: T.Fragment((128, 32), lambda i, j: (i, j))})
            T.copy(A, F)
            if kind == "fragment":
                SF = T.alloc_fragment((128, 2), "float32")
                T.annotate_layout({SF: T.Fragment((128, 2), lambda i, j: (i, j))})
                T.copy(S, SF)
                for i, j in T.Parallel(128, 32):
                    F[i, j] = F[i, j] * SF[i, j // 16]
            elif kind == "local":
                SL = T.alloc_local((1,), "float32")
                tx = T.get_thread_binding()
                SL[0] = S[tx, 0]
                for i, j in T.Parallel(128, 32):
                    F[i, j] = F[i, j] * SL[0]
            else:
                for i, j in T.Parallel(128, 32):
                    F[i, j] = F[i, j] * S[i, j // 16]
            T.copy(F, O)

    return kernel


@pytest.mark.parametrize("kind", ["fragment", "local", "global"])
@pytest.mark.parametrize("burst", [False, True])
@tilelang.testing.requires_musa
def test_fragment_vectorize_policy(kind, burst):
    a = torch.linspace(-4, 4, 4096, dtype=torch.float32).reshape(128, 32)
    scale = torch.tensor([-2.0, -1.0, 0.5, 2.0]).repeat(64).reshape(128, 2)
    expected = a * (scale[:, :1] if kind == "local" else scale.repeat_interleave(16, dim=1))
    sources = {}
    for disabled in (False, True):
        func = tilelang.compile(
            _fragment_kernel(kind),
            out_idx=[2],
            target="musa",
            pass_configs={"tl.disable_fragment_vectorize": disabled, "tl.enable_musa_burst": burst},
        )
        out = func(a.to("musa"), scale.to("musa")).cpu()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        sources[disabled] = func.get_kernel_source()
        assert "musa.scalar_fragment_loop" not in sources[disabled]
    if kind == "fragment":
        assert "tl::mul2" in sources[False] or "tl::mul4" in sources[False]
        assert "tl::mul2" not in sources[True] and "tl::mul4" not in sources[True]
    else:
        assert sources[False] == sources[True]


def _late_kernel(kind, dtype):
    @T.prim_func
    def kernel(A: T.Tensor((8,), "float32"), O: T.Tensor((8,), dtype)):
        with T.Kernel(1, threads=1):
            if kind == "cast":
                for i in T.serial(8):
                    O[i] = T.cast(A[i], dtype)
            elif kind == "broadcast":
                for i in T.serial(8):
                    O[i] = T.exp2(A[i] - A[0])
            elif kind == "fixed":
                for i in T.serial(8):
                    O[0] = T.exp2(A[i])
            elif kind == "explicit":
                for i in T.vectorized(4):
                    O[i] = T.exp2(A[i])
                    O[i + 4] = T.exp2(A[i + 4])
            else:
                for i in T.serial(8):
                    O[i] = T.exp2(A[i])

    return kernel


@pytest.mark.parametrize(
    "kind,dtype", [("exp2", "float32"), ("broadcast", "float32"), ("explicit", "float32"), ("cast", "float16"), ("cast", "bfloat16")]
)
@pytest.mark.parametrize("burst", [False, True])
@tilelang.testing.requires_musa
def test_late_vectorize_elementwise(kind, dtype, burst):
    a = torch.linspace(-2, 2, 8, dtype=torch.float32)
    func = tilelang.compile(_late_kernel(kind, dtype), target="musa", out_idx=[1], pass_configs={"tl.enable_musa_burst": burst})
    out = func(a.to("musa")).cpu()
    expected = a.to(getattr(torch, dtype)) if kind == "cast" else torch.exp2(a - a[0] if kind == "broadcast" else a)
    torch.testing.assert_close(out, expected, rtol=1e-5 if dtype == "float32" else 0, atol=1e-6 if dtype == "float32" else 0)
    source = func.get_kernel_source()
    if kind != "cast":
        assert ("tl::vec_exp2_f" in source) == (burst or kind == "explicit")


@pytest.mark.parametrize("burst", [False, True])
@tilelang.testing.requires_musa
def test_late_vectorize_preserves_inplace_dependency(burst):
    @T.prim_func
    def kernel(A: T.Tensor((9,), "float32")):
        with T.Kernel(1, threads=1):
            for i in T.serial(8):
                A[i + 1] = T.exp2(A[i] - 2)

    a = torch.full((9,), -1.0, dtype=torch.float32)
    expected = a.clone()
    for i in range(8):
        expected[i + 1] = torch.exp2(expected[i] - 2)
    func = tilelang.compile(kernel, target="musa", pass_configs={"tl.enable_musa_burst": burst})
    out = a.to("musa")
    func(out)
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-6, atol=1e-6)
    assert "tl::vec_exp2_f" not in func.get_kernel_source()


@tilelang.testing.requires_musa
def test_late_vectorize_fixed_store_is_not_elementwise():
    func = tilelang.compile(_late_kernel("fixed", "float32"), target="musa", out_idx=[1], pass_configs={"tl.enable_musa_burst": True})
    a = torch.linspace(-2, 2, 8, dtype=torch.float32, device="musa")
    out = func(a)
    torch.testing.assert_close(out[0].cpu(), torch.tensor(4.0))
    assert "tl::vec_exp2_f" not in func.get_kernel_source()
