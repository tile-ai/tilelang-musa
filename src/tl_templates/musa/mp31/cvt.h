#pragma once

#include "../common/bit_cast.h"

namespace tl {

// MTCC has no public MUSA C wrapper for packed FP8-to-FP16 conversion yet.
// Keep native conversion semantics and unpack the least significant byte first.
template <int Format, typename Result>
TL_DEVICE Result fp8_to_fp16(unsigned int packed) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  static_assert(Format == 1 || Format == 2, "FP8 requires E4M3 or E5M2");
  using Bytes = unsigned char __attribute__((ext_vector_type(4)));
  auto bytes = tl::bit_cast<Bytes>(packed);
  if constexpr (Format == 1) {
    return tl::bit_cast<Result>(__musa_e4m32f16_rn_bst4(bytes));
  } else {
    return tl::bit_cast<Result>(__musa_e5m22f16_rn_bst4(bytes));
  }
#else
  __builtin_unreachable();
#endif
}

} // namespace tl
