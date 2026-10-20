/*!
 * \brief Thin wrappers for the public murand device API (MUSA common).
 */
#pragma once

#include "intrin.h"

#include <cstdint>
#include <murand_kernel.h>
#include <type_traits>

namespace tl {

TL_DEVICE uint64_t rng_sequence() {
  // Use materialized launch dimensions, not tracing-time defaults. Widen
  // before multiplying, including dynamic/multi-dimensional grids.
  const uint64_t thread =
      threadIdx.x +
      uint64_t(blockDim.x) * (threadIdx.y + uint64_t(blockDim.y) * threadIdx.z);
  const uint64_t block =
      blockIdx.x +
      uint64_t(gridDim.x) * (blockIdx.y + uint64_t(gridDim.y) * blockIdx.z);
  return thread + uint64_t(blockDim.x) * blockDim.y * blockDim.z * block;
}

template <typename State>
TL_DEVICE void rng_init(uint64_t seed, uint64_t sequence, uint64_t offset,
                        State *state) {
  ::murand_init(seed, sequence, offset, state);
}

template <typename State> TL_DEVICE uint32_t rng_rand(State *state) {
  return ::murand(state);
}

template <int Bits, bool Normal, typename State>
TL_DEVICE std::conditional_t<Bits == 64, double, float>
rng_rand_float(State *state) {
  static_assert(Bits == 32 || Bits == 64);
  if constexpr (Normal && Bits == 64)
    return ::murand_normal_double(state);
  else if constexpr (Normal)
    return ::murand_normal(state);
  else if constexpr (Bits == 64)
    return ::murand_uniform_double(state);
  else
    return ::murand_uniform(state);
}

} // namespace tl
