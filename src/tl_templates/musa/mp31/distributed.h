/*!
 * \file tl_templates/musa/mp31/distributed.h
 * \brief Explicit MP31 peer memory operations and packed reductions.
 */
#pragma once

#include "../common/intrin.h"
#include <mp_ext_32_intrinsics.h>
#include <musa_bf16.h>
#include <musa_fp16.h>

#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 310
#error "MP31 peer communication operations require MP31 or newer"
#endif

namespace tl {

TL_DEVICE uint4 load_global_128_peer(const void *ptr) {
  return __lsu_ld_cache_hint(reinterpret_cast<const uint4 *>(ptr), 4, 2, 0, 0);
}

TL_DEVICE void store_global_128_peer(void *ptr, uint4 value) {
  __lsu_st_cache_hint(reinterpret_cast<uint4 *>(ptr), value, 4, 2, 1, 1);
}

template <typename T, int N>
TL_DEVICE uint4 peer_warp_reduce128(uint4 packed, float *scratch) {
  static_assert(sizeof(T) * N == 16, "peer reductions operate on 128 bits");
  T values[N];
  __builtin_memcpy(values, &packed, sizeof(packed));
  float sum[N];
  const int lane = int(threadIdx.x) & 31;
  const int warp = int(threadIdx.x) >> 5;
  const int base = (warp * 8 + lane) * N;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float value = static_cast<float>(values[i]);
    value += (::__shfl_xor_sync)(0xffffffffu, value, 16, 32);
    value += (::__shfl_xor_sync)(0xffffffffu, value, 8, 32);
    sum[i] = value;
    if (lane < 8)
      scratch[base + i] = value;
  }
  __syncthreads();
  if ((warp & 1) == 0 && lane < 8) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      sum[i] = scratch[base + i] + scratch[base + 8 * N + i];
    }
  }
#pragma unroll
  for (int i = 0; i < N; ++i)
    values[i] = static_cast<T>(sum[i]);
  uint4 result;
  __builtin_memcpy(&result, values, sizeof(result));
  return result;
}

TL_DEVICE void peer_release_fence() {
  // MTCC 5.3 has no public MUSA C wrapper for LSU.BAR.SLC.NEW.
  // Use its native builtin until the SDK exposes one. The final IDF is the
  // public system fence; verified to emit LSU.IDF.SLC.BYPASS on MP31.
  __musa_barrier_slc();
  __syncthreads();
  if (int(threadIdx.x) == 0)
    __threadfence_system();
  __syncthreads();
}

} // namespace tl
