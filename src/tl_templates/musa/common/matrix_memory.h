#pragma once

#include "intrin.h"

namespace tl {
namespace musa {

// Software matrix-memory interfaces for 8x8 matrices of raw 16-bit elements.
// All 32 lanes of a warp must call the same interface. For xN, lanes
// [8*m, 8*m+7] supply the eight row addresses of matrix m (0 <= m < N).
// Rows need not be contiguous, but each row address must be 16-byte aligned.
// Each lane's local buffer contains N 32-bit registers, one per matrix; each
// register packs two 16-bit elements, with the first element in the low half.
// Non-transpose: row = lane / 4, columns = 2*(lane % 4) + {0,1}.
// Transpose: rows = 2*(lane % 4) + {0,1}, column = lane / 4.
// Store performs the inverse mapping. No numeric conversion is performed.
// Callers must synchronize shared-memory producers and consumers as needed.
// These interfaces use shuffle and ordinary memory accesses; they do not
// require native matrix-memory instructions.
namespace detail {

TL_DEVICE unsigned short *matrix_row_ptr(unsigned address, unsigned row_lane) {
  unsigned row = __shfl_sync(0xffffffffu, address, row_lane, 32);
  return static_cast<unsigned short *>(__cvta_shared_to_generic(row));
}

TL_DEVICE unsigned matrix_lane_id() {
  return (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) &
         31;
}

template <unsigned Num, bool Transpose>
TL_DEVICE void matrix_load(const void *shared, void *local) {
  unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  uint32_t *values = static_cast<uint32_t *>(local);
  unsigned lane = matrix_lane_id();
#pragma unroll
  for (unsigned matrix = 0; matrix < Num; ++matrix) {
    if (Transpose) {
      unsigned row = 2 * (lane & 3), col = lane >> 2;
      const unsigned short *lo = matrix_row_ptr(address, matrix * 8 + row);
      const unsigned short *hi = matrix_row_ptr(address, matrix * 8 + row + 1);
      values[matrix] = uint32_t(lo[col]) | (uint32_t(hi[col]) << 16);
    } else {
      const unsigned short *row =
          matrix_row_ptr(address, matrix * 8 + (lane >> 2));
      values[matrix] = reinterpret_cast<const uint32_t *>(row)[lane & 3];
    }
  }
}

template <unsigned Num, bool Transpose>
TL_DEVICE void matrix_store(void *shared, const uint32_t (&values)[Num]) {
  unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  unsigned lane = matrix_lane_id();
#pragma unroll
  for (unsigned matrix = 0; matrix < Num; ++matrix) {
    if (Transpose) {
      unsigned row = 2 * (lane & 3), col = lane >> 2;
      unsigned short *lo = matrix_row_ptr(address, matrix * 8 + row);
      unsigned short *hi = matrix_row_ptr(address, matrix * 8 + row + 1);
      lo[col] = static_cast<unsigned short>(values[matrix]);
      hi[col] = static_cast<unsigned short>(values[matrix] >> 16);
    } else {
      unsigned short *row = matrix_row_ptr(address, matrix * 8 + (lane >> 2));
      reinterpret_cast<uint32_t *>(row)[lane & 3] = values[matrix];
    }
  }
}

} // namespace detail

TL_DEVICE void ldmatrix_x1(const void *shared, void *local) {
  detail::matrix_load<1, false>(shared, local);
}

TL_DEVICE void ldmatrix_x2(const void *shared, void *local) {
  detail::matrix_load<2, false>(shared, local);
}

TL_DEVICE void ldmatrix_x4(const void *shared, void *local) {
  detail::matrix_load<4, false>(shared, local);
}

TL_DEVICE void ldmatrix_x1_trans(const void *shared, void *local) {
  detail::matrix_load<1, true>(shared, local);
}

TL_DEVICE void ldmatrix_x2_trans(const void *shared, void *local) {
  detail::matrix_load<2, true>(shared, local);
}

TL_DEVICE void ldmatrix_x4_trans(const void *shared, void *local) {
  detail::matrix_load<4, true>(shared, local);
}

TL_DEVICE void stmatrix_x1(void *shared, int32_t v0) {
  const uint32_t values[] = {static_cast<uint32_t>(v0)};
  detail::matrix_store<1, false>(shared, values);
}

TL_DEVICE void stmatrix_x2(void *shared, int32_t v0, int32_t v1) {
  const uint32_t values[] = {static_cast<uint32_t>(v0),
                             static_cast<uint32_t>(v1)};
  detail::matrix_store<2, false>(shared, values);
}

TL_DEVICE void stmatrix_x4(void *shared, int32_t v0, int32_t v1, int32_t v2,
                           int32_t v3) {
  const uint32_t values[] = {
      static_cast<uint32_t>(v0), static_cast<uint32_t>(v1),
      static_cast<uint32_t>(v2), static_cast<uint32_t>(v3)};
  detail::matrix_store<4, false>(shared, values);
}

TL_DEVICE void stmatrix_x1_trans(void *shared, int32_t v0) {
  const uint32_t values[] = {static_cast<uint32_t>(v0)};
  detail::matrix_store<1, true>(shared, values);
}

TL_DEVICE void stmatrix_x2_trans(void *shared, int32_t v0, int32_t v1) {
  const uint32_t values[] = {static_cast<uint32_t>(v0),
                             static_cast<uint32_t>(v1)};
  detail::matrix_store<2, true>(shared, values);
}

TL_DEVICE void stmatrix_x4_trans(void *shared, int32_t v0, int32_t v1,
                                 int32_t v2, int32_t v3) {
  const uint32_t values[] = {
      static_cast<uint32_t>(v0), static_cast<uint32_t>(v1),
      static_cast<uint32_t>(v2), static_cast<uint32_t>(v3)};
  detail::matrix_store<4, true>(shared, values);
}

} // namespace musa
} // namespace tl
