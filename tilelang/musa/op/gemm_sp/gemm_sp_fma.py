"""MP31 software sparse GEMM: packed metadata decode followed by scalar FMA."""

from __future__ import annotations

from math import gcd, prod

from tvm import DataType, tirx
from tvm.ir import Range
from tvm.target import Target

import tilelang.musa.language as T
from tilelang.layout import Fragment, make_linear_layout
from tilelang.tileop.gemm_sp.gemm_sp_base import GemmSPBase
from tilelang.transform.simplify import _Simplify


GEMM_SP_INST_FMA = "musa.fma.sp"


class GemmSPFMA(GemmSPBase):
    def infer_layout(self, target: Target, thread_nums: int):
        threads = int(thread_nums)
        self.policy.compute_warp_partition(self.M, self.N, threads, target, GEMM_SP_INST_FMA)
        shape = [int(dimension) for dimension in self.C.shape]
        owners = gcd(prod(shape), threads)

        def linear(*indices):
            return sum(index * prod(shape[axis + 1 :]) for axis, index in enumerate(indices))

        return {
            self.A: make_linear_layout(self.A),
            self.E: make_linear_layout(self.E),
            self.B: make_linear_layout(self.B),
            self.C: Fragment(
                shape,
                forward_thread_fn=lambda *indices: linear(*indices) % owners,
                forward_index_fn=lambda *indices: linear(*indices) // owners,
            ),
        }

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_index: tirx.PrimExpr,
    ):
        del layout_map, target
        a, e, b, c = self.A, self.E, self.B, self.C
        m, n, k = int(self.M), int(self.N), int(self.K)
        accum_dtype = self.accum_dtype
        clear = self.clear_accum
        transpose_a, transpose_e, transpose_b = self.trans_A, self.trans_E, self.trans_B
        group = 2 if DataType(a.dtype).bits == 32 else 4
        compressed_per_group = group // 2
        meta_bits = DataType(e.dtype).bits
        groups_per_meta = meta_bits // 4
        meta_unsigned = "uint64" if meta_bits == 64 else "uint32"

        def offsets(region):
            return [r.min for r in region.region]

        a_offsets, e_offsets = offsets(self.ARegion), offsets(self.ERegion)
        b_offsets, c_offsets = offsets(self.BRegion), offsets(self.CRegion)

        def index(base, row, column):
            return tuple(base[:-2]) + (base[-2] + row, base[-1] + column)

        c_shape = [int(dimension) for dimension in c.shape]
        rows, columns = c_shape[-2:]
        leading_offset = sum(c_offsets[axis] * prod(c_shape[axis + 1 :]) for axis in range(len(c_shape) - 2))
        total = prod(c_shape)
        owners = gcd(total, int(thread_bounds.extent))

        @T.prim_func
        def gemm_sp_fma():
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
                                meta_column = reduction // (group * groups_per_meta)
                                if transpose_e:
                                    word = T.cast(
                                        e[index(e_offsets, meta_column, i)],
                                        meta_unsigned,
                                    )
                                else:
                                    word = T.cast(
                                        e[index(e_offsets, i, meta_column)],
                                        meta_unsigned,
                                    )
                                shift = T.cast(
                                    (reduction // group % groups_per_meta) * 4,
                                    meta_unsigned,
                                )
                                selector = T.cast((word >> shift) & T.cast(15, meta_unsigned), "int32")
                                first = (selector & 3) // (2 if group == 2 else 1)
                                second = selector >> 2
                                take_first = reduction % group == first
                                take_second = compressed_per_group > 1 and reduction % group == second
                                compressed_column = reduction // group * compressed_per_group + T.if_then_else(take_second, 1, 0)
                                if transpose_a:
                                    value = a[index(a_offsets, compressed_column, i)]
                                else:
                                    value = a[index(a_offsets, i, compressed_column)]
                                # Do not skip multiplication at implicit zeros:
                                # develop's dense FMA path still computes 0*B,
                                # including its NaN/Inf behavior.
                                lhs = T.cast(
                                    T.if_then_else(
                                        take_first or take_second,
                                        value,
                                        T.cast(0, a.dtype),
                                    ),
                                    accum_dtype,
                                )
                                if transpose_b:
                                    rhs = T.cast(b[index(b_offsets, j, reduction)], accum_dtype)
                                else:
                                    rhs = T.cast(b[index(b_offsets, reduction, j)], accum_dtype)
                                accumulator[0] = accumulator[0] + lhs * rhs
                            c[index(c_offsets, i, j)] = accumulator[0]

        return _Simplify(gemm_sp_fma, inline_let=True)
