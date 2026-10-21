/* MUSA distributed metadata and explicit signal polling. */
#pragma once

#include "intrin.h"
#include <cstdint>

extern "C" {
__constant__ uint64_t meta_data[1024];
}

namespace tl {

TL_DEVICE uint64_t get_rank() { return meta_data[0]; }
TL_DEVICE uint64_t get_num_ranks() { return meta_data[1]; }
TL_DEVICE uint64_t get_remote_base_ptr(uint64_t rank) {
  return meta_data[2 + rank];
}

template <typename P, typename T> TL_DEVICE void wait_eq(P ptr, T expected) {
  const volatile T *signal = reinterpret_cast<const volatile T *>(ptr);
#pragma unroll 1
  while (*signal != expected) {
  }
}

} // namespace tl
