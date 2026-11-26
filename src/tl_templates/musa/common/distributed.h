/* MUSA distributed metadata and explicit signaling primitives. */
#pragma once

#include "intrin.h"
#include <cstdint>
#include <type_traits>

extern "C" {
__constant__ uint64_t meta_data[1024];
}

namespace tl {

TL_DEVICE void fence_sys_noflush() { __threadfence_system_noflush(); }

template <typename T> TL_DEVICE void wait_ge(const T *ptr, uint32_t expected) {
  auto *value_ptr = reinterpret_cast<unsigned int *>(const_cast<T *>(ptr));
  while (atomicAdd_system(value_ptr, 0u) < expected) {
  }
}

TL_DEVICE uint64_t get_rank() { return meta_data[0]; }
TL_DEVICE uint64_t get_num_ranks() { return meta_data[1]; }
TL_DEVICE uint64_t get_remote_base_ptr(uint64_t rank) {
  return meta_data[2 + rank];
}

template <typename T> TL_DEVICE T *remote_ptr(T *local_ptr, uint64_t dst_rank) {
  const uint64_t local_base = get_remote_base_ptr(get_rank());
  const uint64_t remote_base = get_remote_base_ptr(dst_rank);
  const uint64_t offset = reinterpret_cast<uint64_t>(local_ptr) - local_base;
  return reinterpret_cast<T *>(remote_base + offset);
}

// Store one 32- or 64-bit scalar into a peer's symmetric allocation.
template <typename T, typename U>
TL_DEVICE void remote_store(T *local_ptr, U value, uint64_t dst_rank) {
  static_assert(std::is_integral_v<T> && (sizeof(T) == 4 || sizeof(T) == 8),
                "remote_store requires a 32- or 64-bit integer destination");
  // The SDK has no public generic-to-global pointer wrapper.
  auto *global_ptr = reinterpret_cast<T *>(
      __musa_ptr_gen_to_global(remote_ptr(local_ptr, dst_rank)));
  if constexpr (sizeof(T) == 8) {
    atomicExch(reinterpret_cast<unsigned long long *>(global_ptr),
               static_cast<unsigned long long>(value));
  } else if constexpr (std::is_signed_v<T>) {
    atomicExch(reinterpret_cast<int *>(global_ptr), static_cast<int>(value));
  } else {
    atomicExch(reinterpret_cast<unsigned int *>(global_ptr),
               static_cast<unsigned int>(value));
  }
}

// Add one 32- or 64-bit scalar to a peer's symmetric allocation.
template <typename T, typename U>
TL_DEVICE void remote_add(T *local_ptr, U value, uint64_t dst_rank) {
  static_assert(std::is_integral_v<T> && (sizeof(T) == 4 || sizeof(T) == 8),
                "remote_add requires a 32- or 64-bit integer destination");
  // The SDK has no public generic-to-global pointer wrapper.
  auto *peer_ptr = reinterpret_cast<T *>(
      __musa_ptr_gen_to_global(remote_ptr(local_ptr, dst_rank)));
  if constexpr (sizeof(T) == 8) {
    atomicAdd(reinterpret_cast<unsigned long long *>(peer_ptr),
              static_cast<unsigned long long>(value));
  } else if constexpr (std::is_signed_v<T>) {
    atomicAdd(reinterpret_cast<int *>(peer_ptr), static_cast<int>(value));
  } else {
    atomicAdd(reinterpret_cast<unsigned int *>(peer_ptr),
              static_cast<unsigned int>(value));
  }
}

template <typename P, typename T> TL_DEVICE void wait_eq(P ptr, T expected) {
  T *signal = reinterpret_cast<T *>(ptr);
  if constexpr (std::is_integral_v<T> && sizeof(T) == sizeof(uint32_t)) {
    // Peer ranks publish 32-bit signals with system-scope atomics. Poll in
    // the same scope; a volatile LSU load substantially delays observation.
    auto *atomic_signal = reinterpret_cast<uint32_t *>(signal);
#pragma unroll 1
    while (atomicAdd_system(atomic_signal, 0u) !=
           static_cast<uint32_t>(expected)) {
    }
  } else {
#pragma unroll 1
    while (*reinterpret_cast<volatile T *>(signal) != expected) {
    }
  }
}

template <int N, typename dst_t, typename src_t>
TL_DEVICE void
putmem_warp(const src_t *src_addr, dst_t *dst_addr, uint64_t dst_rank) {
  uint64_t local_base = tl::get_remote_base_ptr(tl::get_rank());
  uint64_t remote_base = tl::get_remote_base_ptr(dst_rank);
  uint64_t offset = reinterpret_cast<uint64_t>(dst_addr) - local_base;
  auto *remote_dst = reinterpret_cast<dst_t *>(remote_base + offset);
  int lane = (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) % warpSize;
  if constexpr (std::is_same<dst_t, src_t>::value && sizeof(dst_t) == 2 &&
                (N * (int)sizeof(dst_t)) % 16 == 0) {
    auto *dst_vec = reinterpret_cast<uint4 *>(remote_dst);
    auto *src_vec = reinterpret_cast<const uint4 *>(src_addr);
    for (int i = lane; i < N * (int)sizeof(dst_t) / 16; i += warpSize) {
      dst_vec[i] = src_vec[i];
    }
  } else if constexpr (sizeof(dst_t) == 1 && sizeof(src_t) == 1) {
    auto *dst_bytes = reinterpret_cast<unsigned char *>(remote_dst);
    auto *src_bytes = reinterpret_cast<const unsigned char *>(src_addr);
    for (int i = lane; i < N * (int)sizeof(dst_t); i += warpSize) {
      dst_bytes[i] = src_bytes[i];
    }
  } else {
    for (int i = lane; i < N; i += warpSize) {
      remote_dst[i] = static_cast<dst_t>(src_addr[i]);
    }
  }
}

} // namespace tl
