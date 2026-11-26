/*!
 * \file tl_templates/musa/mp31/builtin.h
 * \brief Thin wrappers for MP31 MUSA C functions and templates.
 */

#pragma once

#include "../common/intrin.h"

#include <type_traits>

namespace tl {

template <int InnerPersistence = 4, int OuterPersistence = 2, int Chrnt = 0,
          int L2CachePolicy = 0, bool IsVolatile = false, typename T>
TL_DEVICE T lsu_ld_cache_hint(const T *ptr) {
  static_assert(InnerPersistence >= 0 && InnerPersistence <= 5,
                "invalid LSU inner persistence hint");
  static_assert(OuterPersistence >= 0 && OuterPersistence <= 3,
                "invalid LSU outer persistence hint");
  static_assert(Chrnt >= 0 && Chrnt <= 1, "invalid LSU chrnt hint");
  static_assert(L2CachePolicy >= 0 && L2CachePolicy <= 1,
                "invalid LSU L2 policy");
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 310
  static_assert(sizeof(T) == 0, "LSU cache hints require MP31 or newer");
#else
  // SDK templates accept native _Float16/__bf16, not the half/bfloat16
  // wrapper classes emitted by TileLang. Preserve their bits with a 16-bit
  // SDK load and public MUSA C bit casts; do not perform numeric conversion.
#ifdef TL_MUSA_ENABLE_FP16
  if constexpr (std::is_same<T, half>::value) {
    return __ushort_as_half(__lsu_ld_cache_hint(
        reinterpret_cast<const unsigned short *>(ptr), InnerPersistence,
        OuterPersistence, Chrnt, L2CachePolicy, IsVolatile));
  } else
#endif
#ifdef TL_MUSA_ENABLE_BF16
      if constexpr (std::is_same<T, mt_bfloat16>::value) {
    return __ushort_as_bfloat16(__lsu_ld_cache_hint(
        reinterpret_cast<const unsigned short *>(ptr), InnerPersistence,
        OuterPersistence, Chrnt, L2CachePolicy, IsVolatile));
  } else
#endif
  {
    return __lsu_ld_cache_hint(ptr, InnerPersistence, OuterPersistence, Chrnt,
                               L2CachePolicy, IsVolatile);
  }
#endif
}

TL_DEVICE void barrier_arrive_noret(uint32_t barrier_id) {
  // Keep the ordering of the existing MP31 barrier-arrival wrapper.
  __threadfence_block();
  // MUSA C's async_barrier constructor records its ID again. A dynamic ID
  // reserves all 63 resources and overrides TileLang's allocation metadata.
  // The SDK has no public arrival entry without that constructor, so use
  // the builtin and discard the phase destination required by MP31.
  (void)__musa_async_arrive(barrier_id);
}

template <int LogicalID> TL_DEVICE void tce_commit_group() {
  static_assert(LogicalID >= 0, "TCE group id must be non-negative");
  __tce_crossbb_commit_group<LogicalID>();
}

template <int LogicalID> TL_DEVICE void tce_wait_group() {
  static_assert(LogicalID >= 0, "TCE group id must be non-negative");
  __tce_crossbb_wait_group<LogicalID>();
}

} // namespace tl
