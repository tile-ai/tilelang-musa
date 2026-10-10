#pragma once

#include <musa_robust.h>
#include <tl_templates/musa/common/async_copy.h>

namespace tl {

using robust_desc_t = __musa::robust_data_t;

TL_HOST_DEVICE robust_desc_t make_robust_desc(const void *base,
                                              uint64_t bytes) {
  __musa::robust_ptr<int8_t> ptr(
      reinterpret_cast<int8_t *>(const_cast<void *>(base)), bytes);
  return ptr.get_robust_ptr();
}

template <typename To, typename From>
TL_DEVICE To robust_bit_cast(const From &value) {
  // The SDK's three-lane builtin result may have a padded fourth lane.
  static_assert(sizeof(To) <= sizeof(From));
  To result;
  __builtin_memcpy(&result, &value, sizeof(To));
  return result;
}

template <typename T>
TL_DEVICE T robust_load(const void *address, robust_desc_t desc) {
  // The SDK robust_load API only accepts a base-relative 32-bit element
  // index. Copy lowering supplies an independent 64-bit source address;
  // retain that address without truncating its offset by using the builtin.
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
#define TL_MUSA_ROBUST_LOAD(TYPE) __musa_ld_v4_robust_##TYPE(address, desc, 0)
#else
  __musa::robust_ptr<int8_t> ptr(desc);
#define TL_MUSA_ROBUST_LOAD(TYPE)                                              \
  __musa_ld_robust_##TYPE(address, ptr.get_robust_addr())
#endif
  if constexpr (sizeof(T) == 1) {
    return robust_bit_cast<T>(TL_MUSA_ROBUST_LOAD(i8));
  } else if constexpr (sizeof(T) == 2) {
    return robust_bit_cast<T>(TL_MUSA_ROBUST_LOAD(i16));
  } else if constexpr (sizeof(T) == 4) {
    return robust_bit_cast<T>(TL_MUSA_ROBUST_LOAD(i32));
  } else if constexpr (sizeof(T) == 8) {
    return robust_bit_cast<T>(TL_MUSA_ROBUST_LOAD(i64));
  } else if constexpr (sizeof(T) == 12) {
    return robust_bit_cast<T>(TL_MUSA_ROBUST_LOAD(v3i32));
  } else if constexpr (sizeof(T) == 16) {
    return robust_bit_cast<T>(TL_MUSA_ROBUST_LOAD(v4i32));
  } else if constexpr (sizeof(T) == 32) {
    return robust_bit_cast<T>(TL_MUSA_ROBUST_LOAD(v8i32));
  } else if constexpr (sizeof(T) == 64) {
    return robust_bit_cast<T>(TL_MUSA_ROBUST_LOAD(v16i32));
  } else if constexpr (sizeof(T) == 128) {
    return robust_bit_cast<T>(TL_MUSA_ROBUST_LOAD(v32i32));
  } else {
    static_assert(sizeof(T) == 0, "Unsupported MUSA robust load width");
  }
#undef TL_MUSA_ROBUST_LOAD
}

template <int N>
TL_DEVICE void cp_async_gs_robust(const void *shared, const void *global,
                                  robust_desc_t desc) {
  static_assert(N == 4 || N == 8 || N == 16);
  // MTCC provides no public SDK wrapper for robust global-to-shared async
  // copies; isolate the builtin here until that interface is available.
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  __musa_memcpy_g2s_robust_v4((void _AS3 *)shared, (void _AS1 *)global, N, desc,
                              0 /* prefetch_size */);
#else
  __musa::robust_ptr<int8_t> ptr(desc);
  __musa_memcpy_g2s_robust((void _AS3 *)shared, (void _AS1 *)global, N,
                           ptr.get_robust_addr(), 0 /* prefetch_size */);
#endif
}

template <int N>
TL_DEVICE void cp_async_gs_robust_conditional(const void *shared,
                                              const void *global,
                                              robust_desc_t desc, bool cond) {
  if (cond) {
    cp_async_gs_robust<N>(shared, global, desc);
  } else {
    // Preserve ordinary cp_async predication, including exact-width zeros.
    cp_async_gs_conditional<N>(shared, global, false);
  }
}

} // namespace tl
