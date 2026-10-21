"""SQMMA addresses follow backing strides, offsets, panels and regions."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.layout import Layout
from tilelang.musa.layout import make_mp31_sqmma_shared_ab
from tilelang.musa.op.gemm.mp31_sqmma import _operand_storage
from tvm import tirx


def _panel_kernel(dtype, operand, panel, ordered=True, rows=64, cols=128, row_offset=0, col_offset=0, explicit=False):
    is_a, transpose = operand.startswith("A"), operand.endswith("T")
    k_major = (is_a and not transpose) or (not is_a and transpose)
    gemm = T.sqmma_gemm if explicit else T.gemm

    @T.prim_func
    def program(Q: T.Tensor((rows, cols), dtype), identity: T.Tensor((64, 64), dtype), output: T.Tensor((64, 64), "float32")):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((rows, cols), dtype)
            aliases = T.alias_buffer(shared, (2, 64, 64), (64, cols, 1), elem_offset=row_offset * cols + col_offset)
            identity_shared = T.alloc_shared((64, 64), dtype)
            accumulator = T.alloc_fragment((64, 64), "float32")
            T.annotate_layout({shared: make_mp31_sqmma_shared_ab(shared, k_major=k_major)}, allow_reannotation=ordered)
            T.copy(Q, shared, prefer_instruction="sync")
            T.copy(identity, identity_shared, prefer_instruction="sync")
            if is_a:
                gemm(aliases[panel, :, :], identity_shared, accumulator, transpose_A=transpose, clear_accum=True)
            else:
                gemm(identity_shared, aliases[panel, :, :], accumulator, transpose_A=True, transpose_B=transpose, clear_accum=True)
            if explicit:
                T.wait_sqmma()
            T.copy(accumulator, output)

    return program


def _check_panel(dtype, operand, panel, ordered, backend, rows=64, cols=128, row_offset=0, col_offset=0, explicit=False):
    values = (torch.arange(rows)[:, None] * 2 + torch.arange(cols)[None, :] // 64).to(getattr(torch, dtype))
    identity = torch.eye(64, dtype=getattr(torch, dtype))
    kernel = tilelang.compile(
        _panel_kernel(dtype, operand, panel, ordered, rows, cols, row_offset, col_offset, explicit),
        target="musa",
        execution_backend=backend,
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    result = kernel(values.to("musa"), identity.to("musa"))
    torch.musa.synchronize()
    begin = col_offset + panel * 64
    expected = values[row_offset : row_offset + 64, begin : begin + 64].float()
    if operand.endswith("T"):
        expected = expected.T
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("operand", ["A", "AT", "B", "BT"])
@pytest.mark.parametrize("panel", [0, 1])
@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_strided_operand_panel(dtype, operand, panel, ordered, backend):
    _check_panel(dtype, operand, panel, ordered, backend)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype,operand", [("float16", "AT"), ("bfloat16", "BT")])
@pytest.mark.parametrize("panel", [0, 1])
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_explicit_strided_sqmma_and_wait(dtype, operand, panel, backend):
    _check_panel(dtype, operand, panel, True, backend, explicit=True)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("operand", ["A", "AT", "B", "BT"])
@pytest.mark.parametrize("panel", [0, 1])
def test_alias_offset_in_larger_panelized_backing(operand, panel):
    _check_panel("bfloat16", operand, panel, True, "tvm_ffi", 128, 256, 16, 64)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_two_gemms_use_their_own_reannotation_interval(backend, dtype):
    @T.prim_func
    def program(Q: T.Tensor((64, 64), dtype), I: T.Tensor((64, 64), dtype), O: T.Tensor((2, 64, 64), "float32")):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((64, 64), dtype)
            identity = T.alloc_shared((64, 64), dtype)
            accumulator = T.alloc_fragment((64, 64), "float32")
            T.copy(I, identity, prefer_instruction="sync")
            T.annotate_layout({shared: make_mp31_sqmma_shared_ab(shared, k_major=True)}, allow_reannotation=True)
            T.copy(Q, shared, prefer_instruction="sync")
            T.gemm(shared, identity, accumulator, clear_accum=True)
            T.copy(accumulator, O[0, :, :])
            T.annotate_layout({shared: make_mp31_sqmma_shared_ab(shared, k_major=False)}, allow_reannotation=True)
            T.copy(Q, shared, prefer_instruction="sync")
            T.gemm(shared, identity, accumulator, transpose_A=True, clear_accum=True)
            T.copy(accumulator, O[1, :, :])

    values = (torch.arange(4096).reshape(64, 64) % 127).to(getattr(torch, dtype))
    identity = torch.eye(64, dtype=getattr(torch, dtype))
    compiled = tilelang.compile(program, target="musa", execution_backend=backend, out_idx=[2])
    result = compiled(values.to("musa"), identity.to("musa"))
    torch.musa.synchronize()
    assert torch.equal(result.cpu(), torch.stack((values.float(), values.T.float())))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("operand", ["A", "AT", "B", "BT"])
def test_pitched_alias_skips_backing_rows(dtype, operand):
    is_a, transpose = operand.startswith("A"), operand.endswith("T")
    k_major = (is_a and not transpose) or (not is_a and transpose)

    @T.prim_func
    def program(Q: T.Tensor((128, 64), dtype), I: T.Tensor((64, 64), dtype), O: T.Tensor((64, 64), "float32")):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128, 64), dtype)
            pitched = T.alias_buffer(shared, (64, 64), (128, 1), elem_offset=64)
            identity = T.alloc_shared((64, 64), dtype)
            accumulator = T.alloc_fragment((64, 64), "float32")
            T.annotate_layout({shared: make_mp31_sqmma_shared_ab(shared, k_major=k_major)}, allow_reannotation=True)
            T.copy(Q, shared, prefer_instruction="sync")
            T.copy(I, identity, prefer_instruction="sync")
            if is_a:
                T.gemm(pitched, identity, accumulator, transpose_A=transpose, clear_accum=True)
            else:
                T.gemm(identity, pitched, accumulator, transpose_A=True, transpose_B=transpose, clear_accum=True)
            T.copy(accumulator, O)

    values = (torch.arange(8192).reshape(128, 64) % 127).to(getattr(torch, dtype))
    identity = torch.eye(64, dtype=getattr(torch, dtype))
    compiled = tilelang.compile(program, target="musa", out_idx=[2])
    result = compiled(values.to("musa"), identity.to("musa"))
    torch.musa.synchronize()
    expected = values[1::2].float()
    if transpose:
        expected = expected.T
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_storage_metadata_uses_real_leading_stride_and_origin():
    base = tirx.decl_buffer((64, 128), "bfloat16", scope="shared.dyn")
    alias = T.alias_buffer(base, (2, 64, 64), (64, 128, 1))
    region = tirx.BufferRegion(alias, [tvm.ir.Range(1, 1), tvm.ir.Range(0, 64), tvm.ir.Range(0, 64)])
    storage, leading, origin, rows, cols = _operand_storage(region, {base: make_mp31_sqmma_shared_ab(base)}, True, 64)
    assert storage.data.same_as(base.data)
    assert tuple(map(int, storage.shape)) == (8192,)
    assert int(storage.elem_offset) == 0
    assert (leading, int(origin), rows, cols) == (128, 64, 64, 128)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("kind", ["inner_stride", "leading_stride", "alignment", "layout", "panel_crossing", "partial_row", "fp32_custom"])
def test_unsupported_descriptor_geometry_is_rejected(kind):
    cols = 256 if kind in ("panel_crossing", "partial_row") else 128
    dtype = "float32" if kind == "fp32_custom" else "bfloat16"
    if kind == "fp32_custom":
        cols = 64
    base = tirx.decl_buffer((128, cols), dtype, scope="shared.dyn")
    width = 32 if kind == "fp32_custom" else 64
    leading = 256 if kind == "leading_stride" else cols
    if kind == "partial_row":
        leading = 128
    inner = 2 if kind == "inner_stride" else 1
    offset = 1 if kind == "alignment" else 96 if kind == "panel_crossing" else 0
    alias = T.alias_buffer(base, (64, width), (leading, inner), elem_offset=offset)
    region = tirx.BufferRegion(alias, [tvm.ir.Range(0, 64), tvm.ir.Range(0, width)])
    layout = Layout(base.shape, lambda i, j: (i, j)) if kind == "layout" else make_mp31_sqmma_shared_ab(base)
    with pytest.raises(ValueError):
        _operand_storage(region, {base: layout}, True, 64)
