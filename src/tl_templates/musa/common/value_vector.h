#pragma once

#include "bit_cast.h"

namespace tl {

// Native values support local storage and register operations. Codegen bridges
// SDK aggregate expression ABIs by value at their boundaries.
template <typename Element, int Lanes>
using native_vector = Element __attribute__((ext_vector_type(Lanes)));

template <typename Element, int Lanes>
using local_vector = native_vector<Element, Lanes>;

#if defined(__MUSA_ARCH__)
using local_half_t = _Float16;
using local_bfloat16_t = __bf16;
#else
using local_half_t = unsigned short;
using local_bfloat16_t = unsigned short;
#endif

} // namespace tl
