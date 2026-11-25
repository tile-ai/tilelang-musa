"""Legacy late SQMMA annotations must agree with earlier TME producers."""

import tilelang


import pytest
import torch
from tvm import tirx

import tilelang.musa.language as T
import tilelang.testing
from tilelang.layout import Layout, make_sqmma_swizzled_layout
from tilelang.musa.layout import make_mp31_sqmma_shared_ab


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("initial_layout", [None, "block", "ordered"])
def test_late_sqmma_layout_preserves_initial_declaration(initial_layout):
    @T.prim_func
    def program(A: T.Tensor((64, 128), T.float16), B: T.Tensor((64, 128), T.float16)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((64, 128), T.float16)
            barrier = T.alloc_barrier(128)
            if initial_layout is not None:
                T.annotate_layout(
                    {shared: Layout((64, 128), lambda i, j: (i, j))},
                    allow_reannotation=initial_layout == "ordered",
                )
            T.tma_copy(A, shared, barrier=barrier)
            T.barrier_arrive(barrier)
            T.barrier_wait(barrier, 0)
            T.sync_threads()
            T.annotate_layout({shared: make_sqmma_swizzled_layout(shared)}, allow_reannotation=True)
            T.copy(shared, B, prefer_instruction="sync")

    kernel = tilelang.compile(program, target="musa", out_idx=[1], execution_backend="tvm_ffi")
    values = (torch.arange(8192).reshape(64, 128) % 127).to(torch.float16)
    actual = kernel(values.to("musa")).cpu()
    if initial_layout is not None:
        # A block-wide identity layout remains authoritative. The later
        # declaration reinterprets those bytes, without moving them.
        rows = torch.arange(64)[:, None]
        cols = torch.arange(128)[None, :]
        physical_cols = ((cols // 8) ^ (rows % 16)) * 8 + cols % 8
        expected = values.gather(1, physical_cols)
    else:
        expected = values
    assert torch.equal(actual, expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "float32", "int8"])
@pytest.mark.parametrize("k_major", [True, False])
def test_legacy_default_sqmma_layout_matches_mp31(dtype, k_major):
    buf = tirx.decl_buffer((64, 128), dtype, scope="shared")
    assert make_sqmma_swizzled_layout(buf, k_major=k_major).is_equal(make_mp31_sqmma_shared_ab(buf, k_major=k_major))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_legacy_sqmma_continuity_preserves_panel_mapping():
    buf = tirx.decl_buffer((64, 128), "float16", scope="shared")
    layout = make_sqmma_swizzled_layout(buf, continuity=64, k_major=False)
    # Two 64-column panels occupy separate contiguous 8192-byte regions.
    # At row 2, line 1 XORs granule zero to granule one (32 bytes).
    assert list(map(int, layout.map_forward_index([2, 0]))) == [1, 16]
    assert list(map(int, layout.map_forward_index([2, 64]))) == [33, 16]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_legacy_sqmma_layout_rejects_partial_panel():
    buf = tirx.decl_buffer((64, 128), "float16", scope="shared")
    with pytest.raises(ValueError, match="divisible"):
        make_sqmma_swizzled_layout(buf, continuity=48)
