#pragma once

#include "../common/intrin.h"

namespace tl {

TL_DEVICE __musa::async_barrier make_async_barrier_ref(int barrier_id) {
  // Kernel entry records the maximum allocated ID. The SDK constructor also
  // records its argument, which older compilers require to be a constant.
  // Referencing an allocated barrier must not record its runtime ID again.
  __musa::async_barrier barrier(0);
  barrier.bar_id = barrier_id;
  return barrier;
}

} // namespace tl
