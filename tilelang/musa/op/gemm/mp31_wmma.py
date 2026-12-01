"""MP31 WMMA shared/shared and register/register GEMM lowering."""

from __future__ import annotations

from tilelang import _ffi_api
from tilelang import language as T
from tilelang import tvm as tvm
from tilelang.musa.wmma_layout import infer_wmma_permutation_layouts, validate_wmma_permutation_layouts
from tilelang.musa.layout import make_mp31_wmma_fragment_a, make_mp31_wmma_fragment_b, make_mp31_wmma_fragment_c
from tilelang.layout import make_linear_layout
from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.transform.simplify import _Simplify
from tilelang.utils.language import is_fragment
from tvm import tirx
from tvm.ir import Range
from tvm.target import Target


GEMM_INST_WMMA = "musa.wmma"


def _as_int(value, name: str) -> int:
    if isinstance(value, int):
        return value
    if hasattr(value, "value"):
        return int(value.value)
    raise ValueError(f"{name} must be a constant integer, got {value}")


_DTYPE_TO_WMMA_TAG = {
    "float16": "f16",
    "bfloat16": "bf16",
    "custom[tfloat32]": "tf32",
    "tfloat32": "tf32",
    "int8": "s8",
    "uint8": "u8",
    "int4": "s4",
    "float8_e4m3": "e4m3",
    "float8_e4m3fn": "e4m3",
    "float8_e5m2": "e5m2",
    "float32": "f32",
    "int32": "s32",
    "uint32": "u32",
}


def _wmma_tag(dtype) -> str:
    name = str(dtype)
    if name in _DTYPE_TO_WMMA_TAG:
        return _DTYPE_TO_WMMA_TAG[name]
    raise ValueError(f"Unsupported MP31 WMMA dtype: {name}")


class GemmMP31WMMA(GemmBase):
    def __post_init__(self) -> None:
        if not (self.is_gemm_rr() or self.is_gemm_ss()):
            raise ValueError(f"Unsupported WMMA combination, A: {self.A.scope()}, B: {self.B.scope()}")
        # Partial accumulator/alias layouts need a separate ownership
        # contract; do not reinterpret a full fragment as a smaller tile.
        if self.is_gemm_ss() and (
            len(self.C.shape) != 2
            or any(
                _as_int(r.min, "C region offset") != 0 or _as_int(r.extent, "C region extent") != int(size)
                for r, size in zip(self.CRegion.region, self.C.shape)
            )
        ):
            raise ValueError("MP31 WMMA shared/shared requires a full 2D C fragment")
        if self.is_gemm_ss():
            for region in (self.ARegion, self.BRegion):
                buffer = region.buffer
                if buffer.strides:
                    if len(buffer.strides) != len(buffer.shape):
                        raise ValueError("MP31 WMMA shared/shared requires dense operand buffers")
                    analyzer = tvm.arith.Analyzer()
                    expected_stride = 1
                    for extent, stride in reversed(list(zip(buffer.shape, buffer.strides))):
                        if not analyzer.can_prove_equal(stride, expected_stride):
                            raise ValueError("MP31 WMMA shared/shared requires dense operand buffers")
                        expected_stride = expected_stride * extent
                if any(_as_int(r.extent, "leading region extent") != 1 for r in region.region[:-2]):
                    raise ValueError("MP31 WMMA shared/shared requires singleton leading regions")

    def _warp_partition(self, target: Target, block_size: int) -> tuple[int, int]:
        m_warp, n_warp = self.policy.compute_warp_partition(self.M, self.N, block_size, target, GEMM_INST_WMMA)
        return int(m_warp), int(n_warp)

    def _get_inst_shape(self, target: Target, block_size: int, m_warp: int, n_warp: int) -> tuple[int, int, int]:
        inst_m, inst_n, inst_k = _ffi_api.get_mp31_wmma_inst_shape(self.gemm_node, int(block_size), int(m_warp), int(n_warp), target)
        return int(inst_m), int(inst_n), int(inst_k)

    def infer_layout(self, target: Target, thread_nums: int):
        if not (self.is_gemm_rr() or self.is_gemm_ss()) or not is_fragment(self.C):
            raise ValueError(f"Unsupported WMMA combination, A: {self.A.scope()}, B: {self.B.scope()}")
        thread_nums = _as_int(thread_nums, "thread_nums")
        m_warp, n_warp = self._warp_partition(target, thread_nums)
        inst_shape = self._get_inst_shape(target, thread_nums, m_warp, n_warp)
        a_bits = int(tvm.DataType(self.a_dtype).bits)
        b_bits = int(tvm.DataType(self.b_dtype).bits)
        if self.is_gemm_ss():
            return {
                self.A: make_linear_layout(self.A),
                self.B: make_linear_layout(self.B),
                self.C: make_mp31_wmma_fragment_c(self.C, m_warp, n_warp, inst_shape),
            }
        layouts = {
            self.A: make_mp31_wmma_fragment_a(self.A, m_warp, n_warp, a_bits, bool(self.trans_A), inst_shape),
            self.B: make_mp31_wmma_fragment_b(self.B, m_warp, n_warp, b_bits, bool(self.trans_B), inst_shape),
            self.C: make_mp31_wmma_fragment_c(self.C, m_warp, n_warp, inst_shape),
        }
        infer_wmma_permutation_layouts(self, layouts)
        return layouts

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_index: tirx.PrimExpr,
        mbar_phase_expr: tirx.PrimExpr | None = None,
    ):
        del mbar_phase_expr
        validate_wmma_permutation_layouts(self, layout_map, target, thread_bounds)
        if not (self.is_gemm_rr() or self.is_gemm_ss()) or not is_fragment(self.C):
            raise ValueError(f"Unsupported WMMA combination, A: {self.A.scope()}, B: {self.B.scope()}")
        block_size = _as_int(thread_bounds.extent, "thread_bounds.extent")
        m_warp, n_warp = self._warp_partition(target, block_size)
        inst_m, inst_n, inst_k = self._get_inst_shape(target, block_size, m_warp, n_warp)
        a_tag = _wmma_tag(self.a_dtype)
        b_tag = _wmma_tag(self.b_dtype)
        c_tag = _wmma_tag(self.accum_dtype)
        func = (
            f"tl::wmma_rr<{self.M}, {self.N}, {self.K}, "
            f"{m_warp}, {n_warp}, {inst_m}, {inst_n}, {inst_k}, "
            f"tl::wmma::{a_tag}, tl::wmma::{b_tag}, tl::wmma::{c_tag}, "
            f"{int(bool(self.trans_A))}, {int(bool(self.trans_B))}>"
        )
        A_region = self.ARegion
        B_region = self.BRegion
        C_region = self.CRegion

        if self.is_gemm_ss():
            return self._lower_ss(func, (m_warp, n_warp), (inst_m, inst_n, inst_k), thread_bounds, thread_index)

        @T.prim_func
        def _gemm_rr() -> None:
            T.call_extern(
                "handle",
                func,
                T.access_ptr(A_region, "r", ignore_last_ndim=2),
                T.access_ptr(B_region, "r", ignore_last_ndim=2),
                T.access_ptr(C_region, "rw", ignore_last_ndim=2),
                self.clear_accum,
            )

        return _Simplify(_gemm_rr, inline_let=True)

    def _lower_ss(self, func, warps, inst_shape, thread_bounds, thread_index):
        # Reuse the RR register ownership as the source of truth. The shared
        # load is bit-preserving, including floating-point operand formats.
        a_shape = (self.K, self.M) if self.trans_A else (self.M, self.K)
        b_shape = (self.N, self.K) if self.trans_B else (self.K, self.N)
        a_view = tirx.decl_buffer(a_shape, self.a_dtype)
        b_view = tirx.decl_buffer(b_shape, self.b_dtype)
        a_bits = int(tvm.DataType(self.a_dtype).bits)
        b_bits = int(tvm.DataType(self.b_dtype).bits)
        a_layout = make_mp31_wmma_fragment_a(a_view, *warps, a_bits, bool(self.trans_A), inst_shape)
        b_layout = make_mp31_wmma_fragment_b(b_view, *warps, b_bits, bool(self.trans_B), inst_shape)
        a_inverse, b_inverse = a_layout.inverse(), b_layout.inverse()
        a_count = _as_int(a_layout.get_output_shape()[0], "A register count") * a_bits // 32
        b_count = _as_int(b_layout.get_output_shape()[0], "B register count") * b_bits // 32
        a_region, b_region, c_region = self.ARegion, self.BRegion, self.CRegion
        a_row, a_col = (r.min for r in a_region.region[-2:])
        b_row, b_col = (r.min for r in b_region.region[-2:])
        a_stride, b_stride = self.A.shape[-1], self.B.shape[-1]
        # The pointer is at the start of the plane, not the active region.
        # Mark the full plane as read so ThreadSync sees sliced/padded loads.
        a_extent = self.A.shape[-2] * a_stride
        b_extent = self.B.shape[-2] * b_stride

        @T.prim_func
        def gemm_ss():
            a_words = T.alloc_local((a_count,), "uint32")
            b_words = T.alloc_local((b_count,), "uint32")
            local_thread = thread_index - thread_bounds.min
            for word in T.unroll(a_count):
                a_words[word] = T.uint32(0)
                for piece in T.unroll(32 // a_bits):
                    row, col = a_inverse.map_forward_index([word * (32 // a_bits) + piece, local_thread])[:2]
                    bits = T.call_extern(
                        "uint32",
                        f"tl::wmma_load_bits<{a_bits}>",
                        T.access_ptr(a_region, "r", extent=a_extent, ignore_last_ndim=2),
                        (row + a_row) * a_stride + col + a_col,
                    )
                    a_words[word] = a_words[word] | (bits << (piece * a_bits))
            for word in T.unroll(b_count):
                b_words[word] = T.uint32(0)
                for piece in T.unroll(32 // b_bits):
                    row, col = b_inverse.map_forward_index([word * (32 // b_bits) + piece, local_thread])[:2]
                    bits = T.call_extern(
                        "uint32",
                        f"tl::wmma_load_bits<{b_bits}>",
                        T.access_ptr(b_region, "r", extent=b_extent, ignore_last_ndim=2),
                        (row + b_row) * b_stride + col + b_col,
                    )
                    b_words[word] = b_words[word] | (bits << (piece * b_bits))
            T.call_extern(
                "handle",
                func,
                T.access_ptr(a_words, "r"),
                T.access_ptr(b_words, "r"),
                T.access_ptr(c_region, "rw", ignore_last_ndim=2),
                self.clear_accum,
            )

        return _Simplify(gemm_ss, inline_let=True)
