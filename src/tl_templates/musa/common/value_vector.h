#pragma once

#include "bit_cast.h"

namespace tl {

// Only local storage uses these native vectors. Expressions keep their SDK ABI.
template <typename Element, int Lanes>
using local_vector = Element __attribute__((ext_vector_type(Lanes)));

#if defined(__MUSA_ARCH__)
using local_half_t = _Float16;
using local_bfloat16_t = __bf16;
#else
using local_half_t = unsigned short;
using local_bfloat16_t = unsigned short;
#endif

} // namespace tl
