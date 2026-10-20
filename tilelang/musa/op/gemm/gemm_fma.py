"""Shared/shared scalar GEMM lowering with full accumulator precision."""

from __future__ import annotations

from math import gcd, prod

from tvm import tirx
from tvm.ir import Range
from tvm.target import Target

import tilelang.musa.language as T
from tilelang.layout import Fragment, make_linear_layout
from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.transform.simplify import _Simplify
from tilelang.utils.language import is_fragment


GEMM_INST_FMA = "musa.fma"


class GemmFMA(GemmBase):
    def __post_init__(self):
        super().__post_init__()
        if not self.is_gemm_ss() or not is_fragment(self.C):
            raise ValueError("MUSA GEMM FMA requires shared A/B and fragment C")
        if any(len(buffer.shape) < 2 for buffer in (self.A, self.B, self.C)):
            raise ValueError("MUSA GEMM FMA requires rank >= 2 operands")

    def infer_layout(self, target: Target, thread_nums: int):
        threads = int(thread_nums)
        self.policy.compute_warp_partition(self.M, self.N, threads, target, GEMM_INST_FMA)
        shape = [int(dimension) for dimension in self.C.shape]
        owners = gcd(prod(shape), threads)

        def linear(*indices):
            return sum(index * prod(shape[axis + 1 :]) for axis, index in enumerate(indices))

        # Use the full C buffer, not only the active tile. Regions and leading
        # stage dimensions must retain the same per-thread physical ownership.
        return {
            self.A: make_linear_layout(self.A),
            self.B: make_linear_layout(self.B),
            self.C: Fragment(
                shape,
                forward_thread_fn=lambda *indices: linear(*indices) % owners,
                forward_index_fn=lambda *indices: linear(*indices) // owners,
            ),
        }

    def lower(self, layout_map: dict, target: Target, thread_bounds: Range, thread_index: tirx.PrimExpr, mbar_phase_expr=None):
        del layout_map, target, mbar_phase_expr
        a, b, c = self.A, self.B, self.C
        m, n, k = int(self.M), int(self.N), int(self.K)
        threads = thread_bounds.extent
        accum_dtype = self.accum_dtype
        clear = self.clear_accum
        transpose_a, transpose_b = self.trans_A, self.trans_B

        def offsets(buffer, region_offsets):
            return [0] * (len(buffer.shape) - len(region_offsets)) + list(region_offsets)

        a_offsets = offsets(a, self.A_base_offsets)
        b_offsets = offsets(b, self.B_base_offsets)
        c_offsets = offsets(c, self.C_base_offsets)

        def index(base, row, column):
            return tuple(base[:-2]) + (base[-2] + row, base[-1] + column)

        c_shape = [int(dimension) for dimension in c.shape]
        rows, columns = c_shape[-2:]
        leading_offset = sum(c_offsets[axis] * prod(c_shape[axis + 1 :]) for axis in range(len(c_shape) - 2))
        total = prod(c_shape)
        # The common fragment inverse requires a bijection. For irregular C
        # sizes use a divisor-sized active subset rather than inventing padded
        # logical elements or weakening the shared layout safety checks.
        owners = gcd(total, int(threads))

        @T.prim_func
        def gemm_fma():
            accumulator = T.alloc_local((1,), accum_dtype)
            local_thread = thread_index - thread_bounds.min
            if local_thread < owners:
                for iteration in T.serial(total // owners):
                    absolute = iteration * owners + local_thread
                    plane = absolute - leading_offset
                    if plane >= 0 and plane < rows * columns:
                        i = plane // columns - c_offsets[-2]
                        j = plane % columns - c_offsets[-1]
                        if i >= 0 and i < m and j >= 0 and j < n:
                            if clear:
                                accumulator[0] = T.cast(0, accum_dtype)
                            else:
                                accumulator[0] = c[index(c_offsets, i, j)]
                            for reduction in T.serial(k):
                                if transpose_a:
                                    lhs = T.cast(a[index(a_offsets, reduction, i)], accum_dtype)
                                else:
                                    lhs = T.cast(a[index(a_offsets, i, reduction)], accum_dtype)
                                if transpose_b:
                                    rhs = T.cast(b[index(b_offsets, j, reduction)], accum_dtype)
                                else:
                                    rhs = T.cast(b[index(b_offsets, reduction, j)], accum_dtype)
                                accumulator[0] = accumulator[0] + lhs * rhs
                            c[index(c_offsets, i, j)] = accumulator[0]

        return _Simplify(gemm_fma, inline_let=True)
