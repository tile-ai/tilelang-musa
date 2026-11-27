#pragma once

#ifndef __MUSACC_RTC__
#include <musa.h>
#endif

#include "../common/intrin.h"
#include "barrier.h"

namespace tl {

// Two independently phased barriers protect workspace reuse and publication.
// The compiler initializes both for the complete participating thread range,
// including all concurrent butterfly groups, not just one group's width.
struct ReduceBarrier {
  template <int stage> static TL_DEVICE void sync(int base) {
    static_assert(stage == 1 || stage == 2, "invalid reduce barrier stage");
    __threadfence_block();
    auto barrier = make_async_barrier_ref(base + stage - 1);
    const unsigned phase = barrier.arrive();
    barrier.wait(phase);
  }
};

} // namespace tl
