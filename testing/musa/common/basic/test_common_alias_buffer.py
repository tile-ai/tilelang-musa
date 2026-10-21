"""MUSA execution of physical shared/global buffer aliases."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.layout import Layout


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int32"])
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_alias_global_overlapping_view(dtype, backend):
    @T.prim_func
    def program(A: T.Tensor((64,), dtype), B: T.Tensor((4, 8), dtype)):
        with T.Kernel(1, threads=32):
            view = T.alias_buffer(A, (4, 8), (4, 1), elem_offset=3)
            for i, j in T.Parallel(4, 8):
                B[i, j] = view[i, j]

    kernel = tilelang.compile(program, target="musa", execution_backend=backend, out_idx=[1])
    values = torch.arange(64, dtype=torch.float32).to(getattr(torch, dtype))
    expected = values[3 + torch.arange(4)[:, None] * 4 + torch.arange(8)[None, :]]
    assert torch.equal(kernel(values.to("musa")).cpu(), expected)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("swizzle", [False, True])
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_alias_shared_strided_write(swizzle, backend):
    @T.prim_func
    def program(A: T.Tensor((2, 2, 4), T.float32), B: T.Tensor((4, 8), T.float32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((4, 8), T.float32)
            panels = T.alias_buffer(shared, (2, 2, 4), (4, 8, 1), elem_offset=8)
            if swizzle:
                T.annotate_layout({shared: Layout((4, 8), lambda i, j: (i, j ^ ((i % 2) * 4)))})
            else:
                T.annotate_layout({shared: Layout((4, 8), lambda i, j: (i, j))})
            T.clear(shared)
            T.copy(A, panels, prefer_instruction="sync")
            T.copy(shared, B, prefer_instruction="sync")

    kernel = tilelang.compile(program, target="musa", execution_backend=backend, out_idx=[1])
    values = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
    expected = torch.zeros((4, 8), dtype=torch.float32)
    expected[1:3] = values.permute(1, 0, 2).reshape(2, 8)
    assert torch.equal(kernel(values.to("musa")).cpu(), expected)


@tilelang.testing.requires_musa
def test_alias_layout_rejects_outside_backing_storage():
    @T.prim_func
    def program(A: T.Tensor((4, 8), T.float32), B: T.Tensor((2, 2, 4), T.float32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((4, 8), T.float32)
            panels = T.alias_buffer(shared, (2, 2, 4), (4, 8, 1), elem_offset=24)
            T.annotate_layout({shared: Layout((4, 8), lambda i, j: (i, j))})
            T.copy(A, shared, prefer_instruction="sync")
            T.copy(panels, B, prefer_instruction="sync")

    with pytest.raises(Exception, match="Cannot prove that every address of alias"):
        tilelang.compile(program, target="musa", out_idx=[1])


@tilelang.testing.requires_musa
@pytest.mark.parametrize("swizzle", [False, True])
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
@pytest.mark.parametrize("offset", [0, 8])
def test_alias_shared_strided_panels(swizzle, backend, offset):
    @T.prim_func
    def program(A: T.Tensor((4, 8), T.float32), B: T.Tensor((2, 2, 4), T.float32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((4, 8), T.float32)
            panels = T.alias_buffer(shared, (2, 2, 4), (4, 8, 1), elem_offset=offset)
            if swizzle:
                T.annotate_layout({shared: Layout((4, 8), lambda i, j: (i, j ^ ((i % 2) * 4)))})
            else:
                T.annotate_layout({shared: Layout((4, 8), lambda i, j: (i, j))})
            T.copy(A, shared, prefer_instruction="sync")
            T.copy(panels, B, prefer_instruction="sync")

    kernel = tilelang.compile(program, target="musa", execution_backend=backend, out_idx=[1])
    values = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    expected = values[offset // 8 : offset // 8 + 2].reshape(2, 2, 4).permute(1, 0, 2).contiguous()
    assert torch.equal(kernel(values.to("musa")).cpu(), expected)
