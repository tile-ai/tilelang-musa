/*!
 * \file tl_templates/musa/mp31/builtin.h
 * \brief Thin wrappers for MP31 MUSA C functions and templates.
 */

#pragma once

#include "../common/intrin.h"
#include "lsu.h"

#include <type_traits>

namespace tl {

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
