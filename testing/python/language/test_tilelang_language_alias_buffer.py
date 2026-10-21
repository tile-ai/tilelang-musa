"""Explicit physical aliases are distinct from compact reshape views."""

import pytest

from tilelang import tvm
import tilelang.language.common as T


def test_alias_preserves_storage_scope_dtype_and_metadata():
    source = tvm.tirx.decl_buffer((64, 128), "bfloat16", scope="shared.dyn")
    alias = T.alias_buffer(source, (8, 8, 128), (1024, 128, 1))
    assert alias.data.same_as(source.data)
    assert alias.scope() == source.scope()
    assert alias.dtype == source.dtype
    assert not source.is_explicit_alias
    assert alias.is_explicit_alias
    assert tuple(map(int, alias.strides)) == (1024, 128, 1)


def test_alias_default_strides_and_relative_offsets():
    source = tvm.tirx.decl_buffer((128,), "float32", elem_offset=7)
    first = T.alias_buffer(source, (4, 8), elem_offset=5)
    second = T.alias_buffer(first, (2, 4), (3, 1), elem_offset=3)
    assert tuple(map(int, first.strides)) == (8, 1)
    assert tuple(map(int, second.strides)) == (3, 1)
    assert int(first.elem_offset) == 12
    assert int(second.elem_offset) == 15
    assert second.data.same_as(source.data)


def test_alias_allows_overlapping_storage_views():
    source = tvm.tirx.decl_buffer((64,), "float32")
    alias = T.alias_buffer(source, (4, 8), (4, 1), elem_offset=3)
    assert tuple(map(int, alias.strides)) == (4, 1)
    assert tuple(map(int, alias.shape)) == (4, 8)
    assert int(alias.elem_offset) == 3


def test_alias_rejects_non_buffer_and_stride_rank_mismatch():
    with pytest.raises(TypeError, match="expects a Buffer"):
        T.alias_buffer(1, (4,))
    source = tvm.tirx.decl_buffer((64,), "float32")
    with pytest.raises(ValueError, match="same rank"):
        T.alias_buffer(source, (4, 8), (1,))


@pytest.mark.parametrize("dtype", ["float32", "int32"])
def test_alias_cpu_execution(dtype):
    import torch
    import tilelang
    import tilelang.cpu.language as C

    @C.prim_func
    def program(A: C.Tensor((64,), dtype), B: C.Tensor((4, 8), dtype)):
        view = C.alias_buffer(A, (4, 8), (4, 1), elem_offset=3)
        for i, j in C.Parallel(4, 8):
            B[i, j] = view[i, j]

    kernel = tilelang.compile(program, target="c", out_idx=[1])
    values = torch.arange(64, dtype=getattr(torch, dtype))
    expected = values[3 + torch.arange(4)[:, None] * 4 + torch.arange(8)[None, :]]
    assert torch.equal(kernel(values), expected)
