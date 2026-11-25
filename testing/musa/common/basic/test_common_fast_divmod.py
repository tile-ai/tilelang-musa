import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


_N = 128


@tilelang.testing.requires_musa
@pytest.mark.parametrize("execution_backend", ["tvm_ffi", "cython"])
@pytest.mark.parametrize("mode", ["host", "constant", "device"])
def test_fast_divmod_full_integer_range(mode, execution_backend):
    @T.prim_func
    def kernel(
        values: T.Tensor((256,), T.int32),
        divisors: T.Tensor((256,), T.int32),
        host_divisor: T.int32,
        output: T.Tensor((6, 256), T.int32),
    ):
        with T.Kernel(1, threads=256):
            i = T.get_thread_binding()
            divisor = divisors[i] if mode == "device" else host_divisor if mode == "host" else T.int32(7)
            quotient, remainder = T.fast_divmod(values[i], divisor)
            output[0, i] = T.fast_div(values[i], divisor)
            output[1, i] = T.fast_mod(values[i], divisor)
            output[2, i] = quotient
            output[3, i] = remainder
            output[4, i] = values[i] // divisor
            output[5, i] = values[i] % divisor

    compiled = tilelang.compile(kernel, out_idx=[3], target="musa", execution_backend=execution_backend)
    assert "tl::fast_div(" in compiled.get_kernel_source()
    edges = torch.tensor(
        [
            0,
            1,
            2,
            3,
            7,
            15,
            16,
            17,
            31,
            32,
            33,
            127,
            255,
            256,
            257,
            65535,
            65536,
            1_000_003,
            1_073_741_823,
            1_073_741_824,
            2_147_483_646,
            2_147_483_647,
        ],
        dtype=torch.int32,
    )
    random = torch.randint(0, 2**31, (256 - edges.numel(),), dtype=torch.int64, generator=torch.Generator().manual_seed(0)).int()
    values = torch.cat((edges, random))
    divisor_choices = torch.tensor(
        [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 255, 256, 257, 65535, 65536, 1_000_003, 2_147_483_647],
        dtype=torch.int32,
    )
    divisors = divisor_choices.repeat((256 + divisor_choices.numel() - 1) // divisor_choices.numel())[:256]
    values_device, divisors_device = values.to("musa"), divisors.to("musa")
    for host_divisor in [1, 2, 3, 7, 16, 31, 65535, 1_000_003, 2_147_483_647] if mode == "host" else [7]:
        divisor = divisors if mode == "device" else host_divisor
        quotient = torch.div(values, divisor, rounding_mode="floor")
        remainder = values % divisor
        expected = torch.stack([quotient, remainder, quotient, remainder, quotient, remainder])
        torch.testing.assert_close(compiled(values_device, divisors_device, host_divisor).cpu(), expected, rtol=0, atol=0)


@T.prim_func
def _fast_divmod_kernel(
    x: T.Tensor((_N,), T.int32),
    q: T.Tensor((_N,), T.int32),
    r: T.Tensor((_N,), T.int32),
):
    with T.Kernel(1, threads=128):
        for i in T.Parallel(_N):
            q[i], r[i] = T.fast_divmod(x[i], 7)


@T.prim_func
def _fast_div_kernel(
    x: T.Tensor((_N,), T.int32),
    q: T.Tensor((_N,), T.int32),
):
    with T.Kernel(1, threads=128):
        for i in T.Parallel(_N):
            q[i] = T.fast_div(x[i], 7)


@T.prim_func
def _fast_mod_kernel(
    x: T.Tensor((_N,), T.int32),
    r: T.Tensor((_N,), T.int32),
):
    with T.Kernel(1, threads=128):
        for i in T.Parallel(_N):
            r[i] = T.fast_mod(x[i], 7)


@T.prim_func
def _fast_div_dynamic_kernel(
    x: T.Tensor((_N,), T.int32),
    q: T.Tensor((_N,), T.int32),
    divisor: T.int32,
):
    with T.Kernel(1, threads=128):
        for i in T.Parallel(_N):
            q[i] = T.fast_div(x[i], divisor)


@tilelang.testing.requires_musa
def test_musa_common_fast_divmod_codegen():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _fast_divmod_kernel,
            target=target,
            enable_device_compile=False,
        )

    src = artifact.kernel_source
    assert src is not None
    assert "#include <tl_templates/musa/common/fast_divmod.h>" in src
    assert "tl::fast_div(" in src
    assert "tl::fast_mod(" not in src
    # The code generator may spell the loop index as threadIdx.x and assign
    # the quotient/remainder through temporary variables.
    assert " - (" in src and " * 7" in src


@tilelang.testing.requires_musa
def test_musa_common_fast_divmod_single_codegen():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        div_artifact = tilelang.lower(
            _fast_div_kernel,
            target=target,
            enable_device_compile=False,
        )
        mod_artifact = tilelang.lower(
            _fast_mod_kernel,
            target=target,
            enable_device_compile=False,
        )

    div_src = div_artifact.kernel_source
    mod_src = mod_artifact.kernel_source
    assert div_src is not None and mod_src is not None
    assert "#include <tl_templates/musa/common/fast_divmod.h>" in div_src
    assert "#include <tl_templates/musa/common/fast_divmod.h>" in mod_src
    assert "tl::fast_div(" in div_src
    assert "tl::fast_mod(" in mod_src


@tilelang.testing.requires_musa
def test_musa_common_fast_divmod_dynamic_divisor_codegen():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _fast_div_dynamic_kernel,
            target=target,
            enable_device_compile=False,
        )

    src = artifact.kernel_source
    assert src is not None
    assert "tl::fast_div(" in src
    assert "musa_fast_div_multiplier" in src

    kernel = tilelang.compile(
        _fast_div_dynamic_kernel,
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )
    values = torch.arange(_N, dtype=torch.int32) * 11 + 3
    for divisor in (1, 3, 7, 31):
        out = kernel(values.to("musa"), divisor)
        torch.musa.synchronize()
        expected = torch.div(values, divisor, rounding_mode="floor")
        torch.testing.assert_close(out.cpu(), expected)


@tilelang.testing.requires_musa
def test_musa_common_fast_divmod_runtime():
    kernel = tilelang.compile(
        _fast_divmod_kernel,
        out_idx=[1, 2],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )
    values = torch.arange(_N, dtype=torch.int32) * 3 + 1
    q, r = kernel(values.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(q.cpu(), torch.div(values, 7, rounding_mode="floor"))
    torch.testing.assert_close(r.cpu(), torch.remainder(values, 7))


if __name__ == "__main__":
    tilelang.testing.main()
