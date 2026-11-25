"""MP31 SQMMA GEMM lowering."""

from __future__ import annotations

from math import prod

from tvm import DataType, arith, tirx
from tvm.ir import Range
from tvm.target import Target

from tilelang import _ffi_api
from tilelang import language as T
from tilelang.musa.layout import make_mp31_sqmma_fragment_c, make_mp31_sqmma_shared_ab
from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.transform.simplify import _Simplify
from tilelang.utils.language import retrieve_stride

GEMM_INST_SQMMA = "musa.sqmma"

_DTYPE_TO_SQMMA_TAG = {
    "float16": "f16",
    "bfloat16": "bf16",
    "float32": "f32",
    "custom[tfloat32]": "tf32",
    "tfloat32": "tf32",
    "int8": "s8",
    "int32": "s32",
    "uint8": "u8",
    "float8_e4m3": "e4m3",
    "float8_e4m3fn": "e4m3",
    "float8_e5m2": "e5m2",
}


def _as_int(value, name: str) -> int:
    if isinstance(value, int):
        return value
    if hasattr(value, "value"):
        return int(value.value)
    return int(value)


def _sqmma_tag(dtype) -> str:
    name = str(dtype)
    if name in _DTYPE_TO_SQMMA_TAG:
        return _DTYPE_TO_SQMMA_TAG[name]
    raise ValueError(f"Unsupported MP31 SQMMA dtype: {name}")


def _operand_storage(region, layout_map, k_major, instruction_contiguous):
    """Describe the real backing storage, not a compact logical alias tile.

    The descriptor consumes an unswizzled address. A fresh physical Buffer view
    avoids applying the alias layout to that address a second time in
    LowerTileOp; it shares the allocation's data Var and allocates no memory.
    """
    buffer = region.buffer
    candidates = [
        candidate
        for candidate in layout_map
        if candidate.data.same_as(buffer.data)
        and not candidate.is_explicit_alias
        and len(candidate.shape) >= 2
        and str(candidate.dtype) == str(buffer.dtype)
    ]
    if not candidates:
        raise ValueError("SQMMA operand has no compact backing buffer layout")
    backing = max(candidates, key=lambda candidate: prod(int(dim) for dim in candidate.shape))
    compact = list(retrieve_stride(backing))
    expected_strides = [prod(int(dim) for dim in backing.shape[axis + 1 :]) for axis in range(len(backing.shape))]
    if any(int(stride) != expected for stride, expected in zip(compact, expected_strides)):
        raise ValueError("SQMMA backing storage must be compact; express pitched operands with alias_buffer")
    # One validated physical-panel description is shared with TME lowering.
    panel = int(_ffi_api.musa_sqmma_layout_panel(backing, layout_map[backing], bool(k_major)))
    if panel == 0:
        raise ValueError("SQMMA operand layout is incompatible with its MP31 descriptor swizzle")
    strides = [int(stride) for stride in retrieve_stride(buffer)]
    if strides[-1] != 1 or strides[-2] <= 0:
        raise ValueError("SQMMA requires a positive leading stride and unit innermost stride")
    rows, cols = map(int, backing.shape[-2:])
    element_bits = DataType(buffer.dtype).bits
    element_bytes = element_bits // 8
    leading = strides[-2]
    if panel != cols:
        if leading % cols:
            raise ValueError("panelized SQMMA aliases require whole backing-row strides")
        physical_leading = leading // cols * panel
    else:
        physical_leading = leading
    if physical_leading * element_bytes not in (8, 16, 32, 64, 128, 256):
        raise ValueError("SQMMA leading stride must encode 8, 16, 32, 64, 128, or 256 bytes")
    if leading != int(buffer.shape[-1]) and element_bits != 16 and buffer.is_explicit_alias:
        raise ValueError("custom SQMMA alias leading strides currently support FP16/BF16")
    origin = buffer.elem_offset + sum(r.min * stride for r, stride in zip(region.region, strides))
    analyzer = arith.Analyzer()
    if not analyzer.can_prove(origin * element_bytes % 16 == 0):
        raise ValueError("SQMMA operand origin must be aligned to 16 bytes")
    if panel != cols:
        contiguous = int(region.region[-1].extent)
        if contiguous % instruction_contiguous or instruction_contiguous > panel:
            raise ValueError("SQMMA instruction must fit a physical leading-stride panel")
        for start in range(0, contiguous, instruction_contiguous):
            if not analyzer.can_prove((origin + start) % cols % panel + instruction_contiguous <= panel):
                raise ValueError("SQMMA instruction crosses a physical leading-stride panel")
    storage = tirx.decl_buffer(
        (prod(int(dim) for dim in backing.shape),), buffer.dtype, name=buffer.name + "_storage", data=buffer.data, scope=buffer.scope()
    )
    return storage, leading, origin, rows, cols, panel


class GemmMP31SQMMA(GemmBase):
    def __post_init__(self) -> None:
        # MP31 supports asymmetric FP16/BF16 with S8 combinations that the
        # generic GEMM dtype validator rejects. The C++ capability table is the
        # single source of truth for exact A/B/C combinations.
        pass

    def _warp_partition(self, target: Target, block_size: int) -> tuple[int, int]:
        m_warp, n_warp = self.policy.compute_warp_partition(self.M, self.N, block_size, target, GEMM_INST_SQMMA)
        return int(m_warp), int(n_warp)

    def _get_inst_shape(self, target: Target, block_size: int, m_warp: int, n_warp: int) -> tuple[int, int, int]:
        inst_m, inst_n, inst_k = _ffi_api.get_mp31_sqmma_inst_shape(
            self.gemm_node,
            int(block_size),
            int(m_warp),
            int(n_warp),
            target,
        )
        return int(inst_m), int(inst_n), int(inst_k)

    def infer_layout(self, target: Target, thread_nums: int):
        if not self.is_gemm_ss():
            raise ValueError(f"Unsupported SQMMA combination, A: {self.A.scope()}, B: {self.B.scope()}")
        thread_nums = _as_int(thread_nums, "thread_nums")
        m_warp, n_warp = self._warp_partition(target, thread_nums)
        inst_m, inst_n, inst_k = self._get_inst_shape(target, thread_nums, m_warp, n_warp)
        a_shape = self.A.shape
        b_shape = self.B.shape
        if len(a_shape) < 2 or len(b_shape) < 2:
            raise ValueError("GemmMP31SQMMA expects A/B buffers with at least two dimensions")

        a_layout = make_mp31_sqmma_shared_ab(
            self.A,
            k_major=not bool(self.trans_A),
        )

        b_layout = make_mp31_sqmma_shared_ab(
            self.B,
            k_major=bool(self.trans_B),
        )

        return {
            self.A: a_layout,
            self.B: b_layout,
            self.C: make_mp31_sqmma_fragment_c(self.C, m_warp, n_warp, (inst_m, inst_n, inst_k)),
        }

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_index: tirx.PrimExpr,
        mbar_phase_expr: tirx.PrimExpr | None = None,
    ):
        del thread_index, mbar_phase_expr
        if not self.is_gemm_ss():
            raise ValueError(f"Unsupported SQMMA combination, A: {self.A.scope()}, B: {self.B.scope()}")

        block_size = _as_int(thread_bounds.extent, "thread_bounds.extent")
        m_warp, n_warp = self._warp_partition(target, block_size)
        inst_m, inst_n, inst_k = self._get_inst_shape(target, block_size, m_warp, n_warp)
        a_tag = _sqmma_tag(self.a_dtype)
        b_tag = _sqmma_tag(self.b_dtype)
        c_tag = _sqmma_tag(self.accum_dtype)
        wg_wait = int(self.wg_wait)
        if wg_wait not in (-1, 0):
            raise ValueError("MP31 SQMMA supports only wg_wait=-1 (deferred) or 0 (wait for all)")
        func = (
            f"tl::sqmma_ss<{self.M}, {self.N}, {self.K}, {m_warp}, {n_warp}, "
            f"{inst_m}, {inst_n}, {inst_k}, tl::sqmma::{a_tag}, tl::sqmma::{b_tag}, tl::sqmma::{c_tag}, {wg_wait}>"
        )
        a_col_major = int(bool(self.trans_A))
        b_col_major = int(bool(self.trans_B))
        A_region = self.ARegion
        B_region = self.BRegion
        C_region = self.CRegion
        A_buffer, a_stride, a_plane_offset, a_rows, a_cols, a_panel = _operand_storage(
            A_region, layout_map, not bool(self.trans_A), inst_m if self.trans_A else inst_k
        )
        B_buffer, b_stride, b_plane_offset, b_rows, b_cols, b_panel = _operand_storage(
            B_region, layout_map, bool(self.trans_B), inst_k if self.trans_B else inst_n
        )

        @T.prim_func
        def _gemm_ss() -> None:
            T.call_extern(
                "handle",
                func,
                T.access_ptr(A_buffer, "r"),
                T.access_ptr(B_buffer, "r"),
                T.access_ptr(C_region, "rw", ignore_last_ndim=2),
                a_stride,
                b_stride,
                a_col_major,
                b_col_major,
                self.clear_accum,
                a_plane_offset,
                b_plane_offset,
                a_rows,
                a_cols,
                b_rows,
                b_cols,
                thread_bounds.min,
                a_panel,
                b_panel,
            )

        return _Simplify(_gemm_ss, inline_let=True)
