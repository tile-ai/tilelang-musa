import torch

import tilelang
import tilelang.language as T
import tilelang.testing


@tilelang.testing.requires_musa
def test_loop_break_exits_only_the_innermost_loop():
    @T.prim_func
    def kernel(Limit: T.Tensor((128,), T.int32), Out: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            acc = T.alloc_local((1,), T.int32)
            acc[0] = 0
            for outer in T.serial(3):
                for inner in T.serial(8):
                    if inner >= Limit[tx]:
                        T.loop_break()
                    acc[0] += outer + inner
            Out[tx] = acc[0]

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    assert "break;" in compiled.get_kernel_source()
    limits = torch.arange(128, dtype=torch.int32) % 9
    expected = sum(limits * outer + limits * (limits - 1) // 2 for outer in range(3))
    torch.testing.assert_close(compiled(limits.to("musa")).cpu(), expected, rtol=0, atol=0)
