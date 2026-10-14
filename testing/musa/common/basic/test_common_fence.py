import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tilelang.musa.language import builtin


_N = 128


def _fence_kernel(conditional):
    @T.prim_func
    def kernel(
        src: T.Tensor((_N,), T.int32),
        payload: T.Tensor((_N,), T.int32),
        flags: T.Tensor((_N,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(_N):
                payload[i] = src[i]
                flags[i] = 0
                if conditional:
                    if src[i] > 0:
                        T.fence_sys()
                        flags[i] = 1
                else:
                    T.fence_sys()
                    flags[i] = 1

    return kernel


@tilelang.testing.requires_musa
def test_musa_fence_sys_dialect_export():
    assert T.fence_sys is M.fence_sys is builtin.fence_sys
    assert "fence_sys" in M.__all__
    call = T.fence_sys()
    assert call.op.name == "tl.musa.fence_sys"
    assert call.dtype == "handle"
    assert len(call.args) == 0


@tilelang.testing.requires_musa
@pytest.mark.parametrize("conditional", [False, True])
def test_musa_fence_sys_codegen(conditional):
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _fence_kernel(conditional),
            target=target,
            enable_device_compile=False,
        )

    source = artifact.kernel_source
    assert "#include <tl_templates/musa/common/builtin.h>" in source
    assert source.count("tl::fence_sys();") == 1
    assert "__threadfence_system" not in source
    fence_pos = source.index("tl::fence_sys();")
    payload_store = re.search(r"\bpayload\b[^\n;]*=", source)
    flag_stores = list(re.finditer(r"\bflags\b[^\n;]*=", source))
    assert payload_store is not None and flag_stores
    assert payload_store.start() < fence_pos < flag_stores[-1].start()
    assert "__syncthreads" not in source
    if conditional:
        assert "if (" in source[:fence_pos]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("conditional", [False, True])
def test_musa_fence_sys_runtime(conditional):
    # A smoke test for the SDK call, including divergent execution. This is
    # not a peer/host memory-publication protocol or a test of its ordering.
    kernel = tilelang.compile(
        _fence_kernel(conditional),
        out_idx=[1, 2],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )
    src = torch.arange(_N, dtype=torch.int32) - _N // 2
    payload, flags = kernel(src.to("musa"))
    torch.musa.synchronize()

    expected_flags = (src > 0).to(torch.int32) if conditional else torch.ones_like(src)
    torch.testing.assert_close(payload.cpu(), src, atol=0, rtol=0)
    torch.testing.assert_close(flags.cpu(), expected_flags, atol=0, rtol=0)


if __name__ == "__main__":
    tilelang.testing.main()
