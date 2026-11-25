"""Explicit continuity panels must describe both producers and SQMMA reads."""

import tilelang


import pytest
import torch
from tvm import tirx

import tilelang.musa.language as T
import tilelang.testing
from tilelang import _ffi_api
from tilelang.layout import Layout, make_sqmma_swizzled_layout


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("cols,panel,k_major", [(64, 32, True), (128, 64, False), (128, 128, True)])
def test_continuity_descriptor_layout(cols, panel, k_major):
    buffer = tirx.decl_buffer((64, cols), "float16", scope="shared")
    layout = make_sqmma_swizzled_layout(buffer, continuity=panel, k_major=k_major)
    assert _ffi_api.musa_sqmma_layout_panel(buffer, layout, k_major) == panel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_continuity_descriptor_rejects_illegal_layout():
    buffer = tirx.decl_buffer((64, 128), "float16", scope="shared")
    # An arbitrary permutation is not a hardware descriptor swizzle.
    illegal = Layout((64, 128), lambda i, j: (i, (j + 1) % 128))
    assert _ffi_api.musa_sqmma_layout_panel(buffer, illegal, True) == 0


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("use_tme", [False, True])
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_continuity_sqmma(dtype, use_tme):
    @T.prim_func
    def main(A: T.Tensor((64, 64), dtype), B: T.Tensor((64, 128), dtype), C: T.Tensor((64, 128), "float32")):
        with T.Kernel(1, threads=256):
            a = T.alloc_shared((64, 64), dtype)
            b = T.alloc_shared((64, 128), dtype)
            c = T.alloc_fragment((64, 128), "float32")
            barrier = T.alloc_barrier(256)
            T.annotate_layout(
                {a: make_sqmma_swizzled_layout(a, continuity=64), b: make_sqmma_swizzled_layout(b, continuity=64, k_major=False)}
            )
            if use_tme:
                T.tma_copy(A, a, barrier=barrier)
                T.tma_copy(B, b, barrier=barrier)
                T.barrier_arrive(barrier)
                T.barrier_wait(barrier, 0)
            else:
                T.copy(A, a, prefer_instruction="sync")
                T.copy(B, b, prefer_instruction="sync")
            T.gemm(a, b, c, clear_accum=True, policy=T.GemmWarpPolicy.FullCol)
            T.copy(c, C)

    kernel = tilelang.compile(main, out_idx=[2], target="musa", execution_backend="tvm_ffi")
    torch_dtype = getattr(torch, dtype)
    a = torch.randn((64, 64), dtype=torch_dtype)
    b = torch.randn((64, 128), dtype=torch_dtype)
    actual = kernel(a.to("musa"), b.to("musa")).cpu()
    torch.testing.assert_close(actual, a.float() @ b.float(), rtol=1e-3, atol=1e-3)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_continuity_tme_32_columns():
    @T.prim_func
    def main(A: T.Tensor((64, 64), "float16"), C: T.Tensor((64, 64), "float16")):
        with T.Kernel(1, threads=128):
            a = T.alloc_shared((64, 64), "float16")
            barrier = T.alloc_barrier(128)
            T.annotate_layout({a: make_sqmma_swizzled_layout(a, continuity=32, k_major=False)})
            T.tma_copy(A, a, barrier=barrier)
            T.barrier_arrive(barrier)
            T.barrier_wait(barrier, 0)
            T.copy(a, C, prefer_instruction="sync")

    kernel = tilelang.compile(main, out_idx=[1], target="musa", execution_backend="tvm_ffi")
    values = torch.arange(4096).reshape(64, 64).remainder(997).half()
    actual = kernel(values.to("musa")).cpu()
    torch.testing.assert_close(actual, values, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("stage_count", [1, 2])
@pytest.mark.parametrize("k_major", [True, False])
@pytest.mark.parametrize("cols,panel", [(64, 32), (128, 64), (256, 64)])
def test_continuity_hardware_byte_addresses(stage_count, k_major, cols, panel):
    from tvm import arith

    rows = 64
    buffer = tirx.decl_buffer((stage_count, rows, cols), "float16", scope="shared")
    layout = make_sqmma_swizzled_layout(buffer, continuity=panel, k_major=k_major)
    assert _ffi_api.musa_sqmma_layout_panel(buffer, layout, k_major) == panel
    analyzer = arith.Analyzer()
    granule = 16 if k_major else 32
    # Include both sides of every panel boundary, row XOR boundaries, and
    # pipeline stages. Compute the descriptor's absolute byte XOR independently.
    columns = sorted({0, 7, panel - 1, panel, cols - 1})
    for stage in range(stage_count):
        for row in (0, 1, 7, 15, 16, 31, 32, 63):
            for col in columns:
                panel_id, inner = divmod(col, panel)
                logical_bytes = (stage * rows * cols + panel_id * rows * panel + row * panel + inner) * 2
                line, offset = divmod(logical_bytes, 256)
                expected = line * 256 + ((offset // granule) ^ (line % (256 // granule))) * granule + offset % granule
                indices = layout.map_forward_index([stage, row, col])
                actual = analyzer.simplify((indices[0] * rows * cols + indices[1] * cols + indices[2]) * 2)
                assert int(actual) == expected, (stage, row, col)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_continuity_rejects_instruction_crossing_panel():
    from tvm.ir import Range

    from tilelang.musa.op.gemm.mp31_sqmma import _operand_storage

    buffer = tirx.decl_buffer((64, 128), "float16", scope="shared")
    layout = make_sqmma_swizzled_layout(buffer, continuity=64, k_major=False)
    region = tirx.BufferRegion(buffer, [Range(0, 64), Range(0, 128)])
    with pytest.raises(ValueError, match="instruction must fit"):
        _operand_storage(region, {buffer: layout}, False, 128)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_continuity_descriptor_rejects_missing_panel_phase():
    # The legacy byte formula omits the base phase for panels longer than a
    # cycle. A 6144-byte panel is not cycle-aligned for the 4096-byte K-major
    # swizzle, so the second panel must not be accepted by a descriptor.
    buffer = tirx.decl_buffer((48, 128), "float16", scope="shared")
    layout = make_sqmma_swizzled_layout(buffer, continuity=64, k_major=True)
    assert _ffi_api.musa_sqmma_layout_panel(buffer, layout, True) == 0
