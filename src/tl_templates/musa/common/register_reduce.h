#pragma once

#include "builtin.h"
#include "math.h"

namespace tl {
namespace detail {

using RegisterFloat2 = float __attribute__((ext_vector_type(2)));
using RegisterFloat4 = float __attribute__((ext_vector_type(4)));

template <bool IsMax> struct RegisterReducer {
  TL_DEVICE RegisterFloat4 operator()(RegisterFloat4 a, RegisterFloat4 b) const {
    const float4 lhs{a[0], a[1], a[2], a[3]};
    const float4 rhs{b[0], b[1], b[2], b[3]};
    const float4 out = IsMax ? tl::max4(lhs, rhs) : tl::add4(lhs, rhs);
    return RegisterFloat4{out.x, out.y, out.z, out.w};
  }
  TL_DEVICE RegisterFloat2 operator()(RegisterFloat2 a, RegisterFloat2 b) const {
    const float2 lhs{a[0], a[1]}, rhs{b[0], b[1]};
    const float2 out = IsMax ? tl::max2(lhs, rhs) : tl::add2(lhs, rhs);
    return RegisterFloat2{out.x, out.y};
  }
  TL_DEVICE float operator()(float a, float b) const {
    // The SDK scalar max overload also delegates to fmaxf.
    return IsMax ? fmaxf(a, b) : a + b;
  }
};

template <typename V> TL_DEVICE V shuffle_register_xor(V value, int offset) {
  V result;
#pragma unroll
  for (int lane = 0; lane < sizeof(V) / sizeof(float); ++lane)
    result[lane] = tl::shfl_xor_sync(0xffffffffu, value[lane], offset, 32);
  return result;
}

} // namespace detail

template <int Count, int Batch, int Group, bool IsMax, int P0, int P1, int P2,
          int P3>
TL_DEVICE void reduce_registers(const float *src, float *dst) {
  static_assert(Count >= 4 && (Count & (Count - 1)) == 0,
                "Register count must be a power of two >= 4.");
  static_assert(Batch == 1 || Batch == 2 || Batch == 4,
                "Register reduction batch must be 1, 2 or 4.");
  static_assert(Group >= 1 && Group <= 32 && (Group & (Group - 1)) == 0,
                "Lane group must be a power of two <= 32.");
  static_assert(P0 >= 0 && P0 < 4 && P1 >= 0 && P1 < 4 && P2 >= 0 && P2 < 4 &&
                    P3 >= 0 && P3 < 4 &&
                    ((1 << P0) | (1 << P1) | (1 << P2) | (1 << P3)) == 15,
                "Leaf lanes must be a permutation of 0,1,2,3.");
  const detail::RegisterReducer<IsMax> op{};
  auto leaf = [&](detail::RegisterFloat4 lhs, detail::RegisterFloat4 rhs) {
    return op(lhs, detail::RegisterFloat4{rhs[P0], rhs[P1], rhs[P2], rhs[P3]});
  };
  const detail::RegisterFloat4 *values = reinterpret_cast<const detail::RegisterFloat4 *>(src);
  if constexpr (Batch == 2 && (Count == 16 || Count == 32)) {
    detail::RegisterFloat4 row0_l0 =
        leaf(values[0 * (Count / 4) + 0], values[0 * (Count / 4) + 1]);
    detail::RegisterFloat4 row1_l0 =
        leaf(values[1 * (Count / 4) + 0], values[1 * (Count / 4) + 1]);
    detail::RegisterFloat4 row0_l1 =
        leaf(values[0 * (Count / 4) + 2], values[0 * (Count / 4) + 3]);
    detail::RegisterFloat4 row1_l1 =
        leaf(values[1 * (Count / 4) + 2], values[1 * (Count / 4) + 3]);
    detail::RegisterFloat4 row0_root, row1_root;
    if constexpr (Count == 32) {
      detail::RegisterFloat4 row0_l2 = leaf(values[0 * 8 + 4], values[0 * 8 + 5]);
      detail::RegisterFloat4 row1_l2 = leaf(values[1 * 8 + 4], values[1 * 8 + 5]);
      detail::RegisterFloat4 row0_l3 = leaf(values[0 * 8 + 6], values[0 * 8 + 7]);
      detail::RegisterFloat4 row1_l3 = leaf(values[1 * 8 + 6], values[1 * 8 + 7]);
      detail::RegisterFloat4 row0_m0 = op(row0_l0, row0_l1);
      detail::RegisterFloat4 row1_m0 = op(row1_l0, row1_l1);
      detail::RegisterFloat4 row0_m1 = op(row0_l2, row0_l3);
      detail::RegisterFloat4 row1_m1 = op(row1_l2, row1_l3);
      row0_root = op(row0_m0, row0_m1);
      row1_root = op(row1_m0, row1_m1);
    } else {
      row0_root = op(row0_l0, row0_l1);
      row1_root = op(row1_l0, row1_l1);
    }
    detail::RegisterFloat2 row0_pair = op(detail::RegisterFloat2{row0_root[0], row0_root[1]},
                         detail::RegisterFloat2{row0_root[2], row0_root[3]});
    detail::RegisterFloat2 row1_pair = op(detail::RegisterFloat2{row1_root[0], row1_root[1]},
                         detail::RegisterFloat2{row1_root[2], row1_root[3]});
    detail::RegisterFloat2 rows = {op(row0_pair[0], row0_pair[1]),
                  op(row1_pair[0], row1_pair[1])};
#pragma unroll
    for (int offset = Group / 2; offset > 0; offset /= 2)
      rows = op(rows, detail::shuffle_register_xor(rows, offset));
    local_store(dst, 0, rows);
  } else {
    // Same balanced x4 tree for other compile-time batch/element counts.
    detail::RegisterFloat4 work[Count / 4][Batch];
#pragma unroll
    for (int i = 0; i < Count / 4; ++i)
#pragma unroll
      for (int row = 0; row < Batch; ++row)
        work[i][row] = values[row * (Count / 4) + i];
#pragma unroll
    for (int step = 1; step < Count / 4; step *= 2)
#pragma unroll
      for (int i = 0; i < Count / 4; i += 2 * step)
#pragma unroll
        for (int row = 0; row < Batch; ++row)
          work[i][row] = step == 1 ? leaf(work[i][row], work[i + step][row])
                                   : op(work[i][row], work[i + step][row]);
#pragma unroll
    for (int row = 0; row < Batch; ++row) {
      detail::RegisterFloat4 root = work[0][row];
      detail::RegisterFloat2 pair = op(detail::RegisterFloat2{root[0], root[1]}, detail::RegisterFloat2{root[2], root[3]});
      float value = op(pair[0], pair[1]);
#pragma unroll
      for (int offset = Group / 2; offset > 0; offset /= 2)
        value = op(value, tl::shfl_xor_sync(0xffffffffu, value, offset, 32));
      dst[row] = value;
    }
  }
}

} // namespace tl
