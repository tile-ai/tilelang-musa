#pragma once

#include "intrin.h"

namespace tl {

// By-value storage conversion keeps expression evaluation at its call site.
// The SDK's vector types and codegen's packed structs may have different names.
template <typename To, typename From> TL_DEVICE To bit_cast(From value) {
  static_assert(sizeof(To) == sizeof(From), "bit_cast requires equal storage sizes");
  To result;
  __builtin_memcpy(&result, &value, sizeof(result));
  return result;
}

} // namespace tl
