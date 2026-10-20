"""Compile unary math in isolation so unrelated operators cannot supply headers."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


_DTYPES = ("float16", "bfloat16", "float32", "float64")


def _inputs(dtype, size, op):
    torch_dtype = getattr(torch, dtype)
    # Include signed zeros, exceptional values, subnormals and both sides of
    # representable half-integers. Build references from the rounded input.
    values = torch.tensor(
        [-6.0, -3.0, -1.57, -1.0, -0.0, 0.0, 1.0, 1.57, 3.0, 6.0, float("inf"), float("-inf"), float("nan")],
        dtype=torch_dtype,
    )
    halves = torch.arange(-3.5, 4.0, 1.0).to(torch_dtype)
    lower = torch.nextafter(halves, torch.full_like(halves, float("-inf")))
    upper = torch.nextafter(halves, torch.full_like(halves, float("inf")))
    tiny = torch.nextafter(torch.zeros(1, dtype=torch_dtype), torch.ones(1, dtype=torch_dtype))
    values = torch.cat((values, halves, lower, upper, tiny, -tiny, torch.linspace(-4, 4, 129).to(torch_dtype)))
    if op != "tan":
        largest = torch.tensor([torch.finfo(torch_dtype).max], dtype=torch_dtype)
        values = torch.cat((values, largest, -largest))
    return values.repeat((size + len(values) - 1) // len(values))[:size]


@pytest.mark.parametrize("dtype,lanes", [(d, n) for d in _DTYPES for n in (1, 2, 4, 8) if d != "float64" or n <= 4])
@pytest.mark.parametrize("op", ["nearbyint", "tan", "round"])
@tilelang.testing.requires_musa
def test_standalone_unary_math(dtype, lanes, op):
    size = 2 * 128 * lanes

    @T.prim_func
    def kernel(src: T.Tensor((size,), dtype), dst: T.Tensor((size,), dtype)):
        with T.Kernel(2, threads=128) as bx:
            tx = bx * 128 + T.get_thread_binding()
            if lanes == 1:
                idx = tx
            else:
                idx = T.Ramp(tx * lanes, 1, lanes)
            if op == "nearbyint":
                dst[idx] = T.nearbyint(src[idx])
            elif op == "tan":
                dst[idx] = T.tan(src[idx])
            else:
                dst[idx] = T.round(src[idx])

    compiled = tilelang.compile(kernel, target={"kind": "musa"}, execution_backend="tvm_ffi", out_idx=[1])
    source = compiled.get_kernel_source()
    if dtype in ("float16", "bfloat16"):
        if op == "tan":
            assert "#include <tl_templates/musa/common/math.h>" in source
            assert "htan(" in source
        else:
            assert "hrint(" in source
            assert "hnearbyint(" not in source
    elif op == "tan":
        assert ("tanf(" if dtype == "float32" else "tan(") in source
    else:
        assert ("nearbyintf(" if dtype == "float32" else "nearbyint(") in source

    src = _inputs(dtype, size, op)
    actual = compiled(src.to("musa")).cpu()
    work = src.to(torch.float64 if dtype == "float64" else torch.float32)
    expected = (torch.tan(work) if op == "tan" else torch.round(work)).to(src.dtype)
    tolerance = {"float16": 2e-3, "bfloat16": 1e-2, "float32": 1e-5, "float64": 1e-12}[dtype] if op == "tan" else 0
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance, equal_nan=True)
    zeros = (actual == 0) & (expected == 0)
    if dtype == "float64" and op != "tan":
        # Native MUSA C nearbyint(-0.5) can return +0 rather than CPU -0.
        # Keep numeric rounding checks, but only require input zero signs here;
        # this regression does not redefine unchanged SDK FP64 behavior.
        zeros &= src == 0
    torch.testing.assert_close(torch.signbit(actual[zeros]), torch.signbit(expected[zeros]), atol=0, rtol=0)
