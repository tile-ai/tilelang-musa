"""SQMMA addresses follow backing strides, offsets, panels and regions."""

import tilelang


import pytest
import torch
from tvm import tirx

import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.layout import Layout, make_sqmma_swizzled_layout
from tilelang.musa.layout import make_mp31_sqmma_shared_ab
from tilelang.musa.op.gemm.mp31_sqmma import _operand_storage


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["bfloat16", "float32", "float8_e4m3fn"])
@pytest.mark.parametrize("cols", [64, 128, 256, 512])
@pytest.mark.parametrize("k_major", [False, True])
def test_sqmma_shared_swizzle_preserves_byte_address_mapping(dtype, cols, k_major):
    rows, element_bytes = 64, tvm.DataType(dtype).bits // 8
    granule_bytes = 16 if k_major else tvm.DataType(dtype).bits * 2
    panel_cols = min(cols, 256 // element_bytes)
    buffer = tirx.decl_buffer((2, rows, cols), dtype, scope="shared.dyn")
    layout = make_mp31_sqmma_shared_ab(buffer, k_major=k_major)
    analyzer = tvm.arith.Analyzer()
    columns = sorted({0, 7, 8, 15, 16, cols // 2 - 1, cols // 2, cols - 8, cols - 1})
    for stage in range(2):
        for row in (0, 1, 7, 15, 16, 31, 32, 63):
            for col in columns:
                # Original hardware byte-address formula, independently of
                # the new element-unit expression used by the layout builder.
                panel, inner_col = divmod(col, panel_cols)
                address = (row * panel_cols + inner_col) * element_bytes
                line, line_offset = divmod(address, 256)
                base_line = (stage * rows * cols + panel * rows * panel_cols) * element_bytes // 256
                cycle_line = (line + base_line) % (256 // granule_bytes)
                granule, inner_byte = divmod(line_offset, granule_bytes)
                expected = stage * rows * cols + panel * rows * panel_cols
                expected += (line * 256 + (granule ^ cycle_line) * granule_bytes + inner_byte) // element_bytes
                indices = layout.map_forward_index([stage, row, col])
                actual = analyzer.simplify(indices[0] * rows * cols + indices[1] * cols + indices[2])
                assert int(actual) == expected, (stage, row, col)


@pytest.mark.parametrize("continuity", [None, 64])
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_explicit_async_scalar_copy_into_panelized_sqmma_layout(continuity):
    @T.prim_func
    def program(src: T.Tensor((64, 256), T.bfloat16), dst: T.Tensor((64, 256), T.bfloat16)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((64, 256), T.bfloat16)
            T.annotate_layout(
                {
                    shared: make_mp31_sqmma_shared_ab(shared)
                    if continuity is None
                    else make_sqmma_swizzled_layout(shared, continuity=continuity)
                }
            )
            tx = T.get_thread_binding()
            desc = T.make_robust_desc(T.address_of(src[0, 8]), (64 * 256 - 16) * 2)
            for r in T.serial(4):
                for u in T.serial(4):
                    for v in T.vectorized(8):
                        T.async_copy(
                            src[r * 16 + tx // 8, u * 64 + tx % 8 * 8 + v],
                            shared[r * 16 + tx // 8, u * 64 + tx % 8 * 8 + v],
                            src_robust_desc=desc,
                        )
            T.ptx_wait_group(0)
            T.sync_threads()
            T.copy(shared, dst, prefer_instruction="sync")

    kernel = tilelang.compile(
        program, target="musa", out_idx=[1], execution_backend="tvm_ffi", pass_configs={"tl.disable_thread_storage_sync": True}
    )
    source = kernel.get_kernel_source()
    assert "tl::cp_async_gs_robust<16>" in source
    assert source.count("tl::cp_async_wait<0>()") == 1
    assert "tl::robust_load<" not in source
    values = ((torch.arange(64 * 256) % 257) - 128).to(torch.bfloat16).reshape(64, 256)
    expected = values.clone()
    expected.reshape(-1)[:8] = 0
    expected.reshape(-1)[-8:] = 0
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("phase", [0, 1024])
@pytest.mark.parametrize("contiguous", [True, False])
def test_explicit_async_copy_swizzle_phase_quotient(phase, contiguous):
    # Physical permutation from FMHA's ordered K_shared reannotation. Its XOR
    # phase contains (thread * 8 + lane + phase) % 2048 // 256: every aligned
    # eight-element packet has a constant phase, including at cycle boundaries.
    lane_stride = 1 if contiguous else 2

    @T.prim_func
    def program(src: T.Tensor((8192,), T.float16), dst: T.Tensor((8192,), T.float16)):
        with T.Kernel(1, threads=256):
            shared = T.alloc_shared((8192,), T.float16)
            tx = T.get_thread_binding()
            desc = T.make_robust_desc(T.address_of(src[0]), 8192 * 2)
            for i in T.serial(4):
                for v in T.vectorized(8):
                    offset = (tx % 16 // 8 * 32 + i * 8 + tx // 32) * 128
                    offset += ((tx % 32 // 16 * 4 + tx % 8 // 2) ^ ((tx * 8 + v + phase) % 2048 // 256)) * 16
                    offset += tx % 2 * 8 + v * lane_stride
                    T.async_copy(src[tx * 32 + i * 8 + v], shared[offset], src_robust_desc=desc)
            T.ptx_wait_group(0)
            T.sync_threads()
            T.copy(shared, dst, prefer_instruction="sync")

    if not contiguous:
        with pytest.raises(tvm.error.InternalError, match="eligible global-to-shared vectorized copy"):
            tilelang.compile(program, target="musa", out_idx=[1])
        return
    kernel = tilelang.compile(program, target="musa", out_idx=[1])
    assert "tl::cp_async_gs_robust<16>" in kernel.get_kernel_source()
    values = (torch.arange(8192) % 257).to(torch.float16)
    expected = torch.empty_like(values)
    seen = set()
    for tx in range(256):
        for i in range(4):
            for v in range(8):
                offset = (tx % 16 // 8 * 32 + i * 8 + tx // 32) * 128
                offset += ((tx % 32 // 16 * 4 + tx % 8 // 2) ^ ((tx * 8 + v + phase) % 2048 // 256)) * 16
                offset += tx % 2 * 8 + v
                expected[offset] = values[tx * 32 + i * 8 + v]
                seen.add(offset)
    assert len(seen) == 8192
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, rtol=0, atol=0)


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
    assert "tl::sqmma_ss<" in kernel.get_kernel_source()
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
    storage, leading, origin, rows, cols, panel = _operand_storage(region, {base: make_mp31_sqmma_shared_ab(base)}, True, 64)
    assert storage.data.same_as(base.data)
    assert tuple(map(int, storage.shape)) == (8192,)
    assert int(storage.elem_offset) == 0
    assert (leading, int(origin), rows, cols, panel) == (128, 64, 64, 128, 128)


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


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("regions,width", [(False, 64), (True, 64), (True, 256)])
def test_chained_gemms_reannotate_backing_or_regions(regions, width):
    @T.prim_func
    def program(
        Q: T.Tensor((64, width), T.bfloat16),
        K: T.Tensor((64, width), T.bfloat16),
        V: T.Tensor((64, width), T.bfloat16),
        O: T.Tensor((64, width), T.bfloat16),
    ):
        with T.Kernel(1, threads=128):
            query = T.alloc_shared((64, width), T.bfloat16)
            backing = T.alloc_shared((2, 64, width) if regions else (64, width), T.bfloat16)
            scores = T.alloc_shared((64, 64), T.bfloat16)
            first = T.alloc_fragment((64, 64), T.float32)
            second = T.alloc_fragment((64, width), T.float32)
            T.clear(first)
            T.clear(second)
            T.annotate_layout(
                {
                    backing[0, :, :] if regions else backing: make_mp31_sqmma_shared_ab(
                        backing[0, :, :] if regions else backing, k_major=True
                    )
                },
                allow_reannotation=True,
                allow_buffer_region=regions,
            )
            T.copy(Q, query)
            T.copy(K, backing[0, :, :] if regions else backing)
            T.gemm(query, backing[0, :, :] if regions else backing, first, transpose_B=True)
            T.copy(first, scores)
            T.annotate_layout(
                {
                    backing[1, :, :] if regions else backing: make_mp31_sqmma_shared_ab(
                        backing[1, :, :] if regions else backing, k_major=False
                    )
                },
                allow_reannotation=True,
                allow_buffer_region=regions,
            )
            T.copy(V, backing[1, :, :] if regions else backing)
            T.gemm(scores, backing[1, :, :] if regions else backing, second)
            T.copy(second, O)

    kernel = tilelang.compile(
        program,
        target="musa",
        out_idx=[3],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True, tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    # Isolate alias/reannotation from intermediate BF16 rounding ties. With
    # values in {-1/4, 0, 1/4}, all first-stage sums (width <= 256) are exactly
    # representable in BF16; both FP32 accumulations are exact dyadic sums.
    generator = torch.Generator().manual_seed(20261022)
    values = [(torch.randint(-1, 2, (64, width), generator=generator).float() * 0.25).bfloat16() for _ in range(3)]
    expected = ((values[0].float() @ values[1].float().T).bfloat16().float() @ values[2].float()).bfloat16()
    torch.testing.assert_close(kernel(*(value.to("musa") for value in values)).cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_gemm_with_buffer_slices_and_let_bound_offset():
    @T.prim_func
    def program(A: T.Tensor((1024, 1024), T.float16), B: T.Tensor((1024, 1024), T.float16), C: T.Tensor((1024, 1024), T.float16)):
        with T.Kernel(8, 8, threads=128) as (bx, by):
            sa = T.alloc_shared((128, 32), T.float16)
            sb = T.alloc_shared((128, 32), T.float16)
            acc = T.alloc_fragment((128, 128), T.float32)
            T.clear(acc)
            a_view = sa[:128, :32]
            acc_view = acc[:128, :32]
            T.clear(acc_view)
            for k in T.Pipelined(32, num_stages=0):
                offset = T.int32()
                T.let(offset, k * 32)
                T.copy(A[by * 128, offset], a_view)
                T.copy(B[bx * 128, k * 32], sb[:128, :32])
                T.gemm(a_view, sb, acc, transpose_B=True)
            T.copy(acc, C[by * 128, bx * 128])

    kernel = tilelang.compile(program, target="musa", out_idx=[2])
    # The original only ran once; use bounded exact input and check every tile.
    values = [torch.randint(-2, 3, (1024, 1024)).half() for _ in range(2)]
    expected = (values[0].float() @ values[1].float().T).half()
    assert torch.equal(kernel(*(value.to("musa") for value in values)).cpu(), expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_fp8_transposed_operand_uses_logical_mn_coordinates():
    @T.prim_func
    def program(A: T.Tensor((32, 256), T.float8_e4m3fn), B: T.Tensor((32, 64), T.float8_e4m3fn), C: T.Tensor((256, 64), T.float32)):
        with T.Kernel(1, threads=128):
            sa = T.alloc_shared((32, 256), T.float8_e4m3fn)
            sb = T.alloc_shared((32, 64), T.float8_e4m3fn)
            acc = T.alloc_fragment((256, 64), T.float32)
            T.copy(A, sa)
            T.copy(B, sb)
            T.gemm(sa, sb, acc, transpose_A=True, clear_accum=True)
            T.copy(acc, C)

    # Current SQMMA retains the physical backing layout and encodes transpose
    # in its descriptor call, instead of the removed transposed-layout helper.
    kernel = tilelang.compile(
        program,
        target="musa",
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True, tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    values = [torch.randint(-2, 3, shape).to(torch.float8_e4m3fn) for shape in ((32, 256), (32, 64))]
    expected = values[0].float().T @ values[1].float()
    assert torch.equal(kernel(*(value.to("musa") for value in values)).cpu(), expected)
_COMPACT_ALIAS_PASS_CONFIGS = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}


_COMPACT_ALIAS_RAW_HELPERS = r"""
__device__ void compact_alias_fill(void *base) {
  short *raw = static_cast<short *>(base);
  for (int i = threadIdx.x; i < 24576; i += blockDim.x) raw[i] = 0x4f12;
}
__device__ void compact_alias_snapshot(const void *base, short *output) {
  const short *raw = static_cast<const short *>(base);
  for (int i = threadIdx.x; i < 24576; i += blockDim.x) output[i] = raw[i];
}
"""


@tilelang.jit(target="musa", pass_configs=_COMPACT_ALIAS_PASS_CONFIGS)
def compact_q_panels(Q, K, output, raw, guards, dtype="bfloat16", granularity=16):
    Q: T.Tensor((128, 192), dtype)
    K: T.Tensor((64, 192), dtype)
    output: T.Tensor((2, 2, 64, 64), T.float32)
    raw: T.Tensor((2, 24576), T.int16)
    guards: T.Tensor((2, 2, 2048), T.int16)
    with T.Kernel(2, threads=128) as stage:
        T.import_source(_COMPACT_ALIAS_RAW_HELPERS)
        guard_lo = T.alloc_shared((2048,), T.int16)
        main = T.alloc_shared((2, 96, 128), dtype)
        tail = T.alias_buffer(main, (2, 3, 64, 64))
        guard_hi = T.alloc_shared((2048,), T.int16)
        km = T.alloc_shared((64, 128), dtype)
        kt = T.alloc_shared((64, 64), dtype)
        a = T.alloc_fragment((64, 64), T.float32)
        b = T.alloc_fragment((64, 64), T.float32)
        barrier = T.alloc_barrier(128)
        T.annotate_layout(
            {
                main[0, 0:64, :]: tilelang.layout.make_sqmma_swizzled_layout(
                    main[0, 0:64, :], k_major=True, continuity=128, swizzle_granularity=granularity
                )
            },
            allow_reannotation=True,
            allow_buffer_region=True,
        )
        T.annotate_layout(
            {
                tail[0, 2, :, :]: tilelang.layout.make_sqmma_swizzled_layout(
                    tail[0, 2, :, :], k_major=True, continuity=64, swizzle_granularity=granularity
                )
            },
            allow_reannotation=True,
            allow_buffer_region=True,
        )
        T.annotate_layout(
            {
                km: tilelang.layout.make_sqmma_swizzled_layout(km, k_major=True, swizzle_granularity=granularity),
                kt: tilelang.layout.make_sqmma_swizzled_layout(kt, k_major=True, swizzle_granularity=granularity),
            }
        )
        T.fill(guard_lo, -79)
        T.fill(guard_hi, -113)
        T.call_extern("void", "compact_alias_fill", T.access_ptr(main[0, 0, 0], "w", 24576))
        T.sync_threads()
        T.tma_copy(Q[stage * 64 : stage * 64 + 64, 0:128], main[stage, 0:64, :], barrier=barrier)
        T.tma_copy(Q[stage * 64 : stage * 64 + 64, 128:192], tail[stage, 2, :, :], barrier=barrier)
        T.tma_copy(K[:, 0:128], km, barrier=barrier)
        T.tma_copy(K[:, 128:192], kt, barrier=barrier)
        T.barrier_arrive(barrier)
        T.barrier_wait(barrier, 0)
        T.gemm(main[stage, 0:64, :], km, a, transpose_B=True, clear_accum=True)
        T.gemm(tail[stage, 2, :, :], kt, b, transpose_B=True, clear_accum=True)
        T.copy(a, output[stage, 0, :, :])
        T.copy(b, output[stage, 1, :, :])
        T.sync_threads()
        T.call_extern("void", "compact_alias_snapshot", T.access_ptr(main[0, 0, 0], "r", 24576), T.access_ptr(raw[stage, 0], "w", 24576))
        T.copy(guard_lo, guards[stage, 0, :])
        T.copy(guard_hi, guards[stage, 1, :])


def _lower_compact_alias(func):
    target = tvm.target.Target("musa")
    with target, tvm.transform.PassContext(opt_level=3, config=_COMPACT_ALIAS_PASS_CONFIGS):
        return tilelang.lower(func, target=target, enable_device_compile=False)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("granularity", [0, 16], ids=["default-sg", "explicit-sg16"])
def test_compact_alias_tma_sqmma_descriptors(dtype, granularity):
    source = str(_lower_compact_alias(compact_q_panels.get_tir(dtype=dtype, granularity=granularity)).kernel_source)
    loads = [line for line in source.splitlines() if "tl::tme_load(" in line]
    assert len(loads) == 4
    assert all("tl::SwizzleLayout{16, 256, 256}" in line for line in loads)
    assert source.count("tl::sqmma_ss<") == 2

@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("operand", ["A", "AT", "B", "BT"])
@pytest.mark.parametrize("row_offset", [0, 32])
def test_ordinary_sqmma_uses_shared_row_interval(dtype, operand, row_offset):
    is_a, transpose = operand.startswith("A"), operand.endswith("T")
    k_major = (is_a and not transpose) or (not is_a and transpose)

    @T.prim_func
    def program(src: T.Tensor((64, 64), dtype), eye: T.Tensor((64, 64), dtype), output: T.Tensor((64, 64), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((96, 64), dtype)
            identity = T.alloc_shared((64, 64), dtype)
            accumulator = T.alloc_fragment((64, 64), T.float32)
            T.annotate_layout({shared: make_mp31_sqmma_shared_ab(shared, k_major=k_major)})
            T.copy(src, shared[row_offset:row_offset + 64, :], prefer_instruction="sync")
            T.copy(eye, identity, prefer_instruction="sync")
            if is_a:
                T.gemm(shared[row_offset:row_offset + 64, :], identity, accumulator, transpose_A=transpose, clear_accum=True)
            else:
                T.gemm(identity, shared[row_offset:row_offset + 64, :], accumulator, transpose_B=transpose, clear_accum=True)
            T.copy(accumulator, output)

    kernel = tilelang.compile(program, target="musa", out_idx=[2])
    assert "tl::sqmma_ss<" in kernel.get_kernel_source()
    values = (torch.arange(64 * 64).reshape(64, 64) % 31).to(getattr(torch, dtype))
    identity = torch.eye(64, dtype=getattr(torch, dtype))
    expected = values.float()
    if transpose:
        expected = expected.T
    torch.testing.assert_close(kernel(values.to("musa"), identity.to("musa")).cpu(), expected, rtol=0, atol=0)
