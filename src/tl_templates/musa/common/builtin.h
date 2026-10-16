/*!
 * \file tl_templates/musa/common/builtin.h
 * \brief Thin wrappers for common MUSA C functions and templates.
 */

#pragma once

#include "intrin.h"

namespace tl {

TL_DEVICE void fence_sys() { __threadfence_system(); }

// One-based position of the lowest set bit, or zero for a zero input.
TL_DEVICE int ffs(int value) { return __ffs(value); }

TL_DEVICE int ffsll(long long value) { return __ffsll(value); }

// MTCC 5.2/5.3 ignores mask and uses the native warp primitive on MP22/MP31.
// Keep the SDK signature; do not emulate masked or 32-lane synchronization.
TL_DEVICE void sync_warp(unsigned int mask = 0xffffffffu) { __syncwarp(mask); }

// Forward mask/width and data movement to the public SDK, including its
// native MP22/MP31 semantics and 64-bit/half overloads. Parenthesized names
// bypass the legacy shuffle macros emitted for existing TIR shuffle paths.
// Do not emulate warps or add synchronization around these calls.
template <typename T>
TL_DEVICE T shfl_sync(unsigned int mask, T value, int lane, int width) {
  return (::__shfl_sync)(mask, value, lane, width);
}

template <typename T>
TL_DEVICE T shfl_up_sync(unsigned int mask, T value, unsigned int delta,
                         int width) {
  return (::__shfl_up_sync)(mask, value, delta, width);
}

template <typename T>
TL_DEVICE T shfl_down_sync(unsigned int mask, T value, unsigned int delta,
                           int width) {
  return (::__shfl_down_sync)(mask, value, delta, width);
}

template <typename T>
TL_DEVICE T shfl_xor_sync(unsigned int mask, T value, int lane_mask,
                          int width) {
  return (::__shfl_xor_sync)(mask, value, lane_mask, width);
}

// Forward the SDK mask semantics unchanged. MTCC 5.2/5.3 selects participants
// with mask bit (native_lane_id % 32) on MP22/MP31. Do not emulate 32-lane
// warps on MP22 or claim a full 128-lane ballot from this 32-bit SDK API.
TL_DEVICE int any_sync(unsigned int mask, int predicate) {
  return __any_sync(mask, predicate);
}

TL_DEVICE int all_sync(unsigned int mask, int predicate) {
  return __all_sync(mask, predicate);
}

TL_DEVICE unsigned long long ballot_sync(unsigned int mask, int predicate) {
  // The public IR returns uint64; extend the SDK's unsigned result, not an
  // intermediate signed int, so bit 31 never sign-extends into the high bits.
  return static_cast<unsigned long long>(__ballot_sync(mask, predicate));
}

// Snapshot the SDK's unsigned 32-bit active mask, not a barrier or a wait.
// Preserve native MP22/MP31 semantics; this is not a 128-lane MP22 bitmap.
TL_DEVICE unsigned long long activemask() {
  return static_cast<unsigned long long>(__activemask());
}

// Keep SDK mask and bitwise value-comparison semantics, including its native
// MP22/MP31 implementation. The 32-bit result is not a 128-lane MP22 bitmap.
template <typename T>
TL_DEVICE unsigned int match_any_sync(unsigned int mask, T value) {
  return __match_any_sync(mask, value);
}

template <typename T>
TL_DEVICE unsigned int match_all_sync(unsigned int mask, T value) {
  // Like develop, the public TileLang interface returns only the SDK bitmap.
  // Do not recompute the result from the discarded predicate output.
  int predicate = 0;
  return __match_all_sync(mask, value, &predicate);
}

// Collective block barriers: every thread must reach the same call. Nonzero
// predicates contribute to the SDK count/all/any result, returned to each
// thread.
TL_DEVICE int syncthreads_count(int predicate) {
  return __syncthreads_count(predicate);
}

TL_DEVICE int syncthreads_and(int predicate) {
  return __syncthreads_and(predicate);
}

TL_DEVICE int syncthreads_or(int predicate) {
  return __syncthreads_or(predicate);
}

} // namespace tl
