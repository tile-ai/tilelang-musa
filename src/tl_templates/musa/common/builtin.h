/*!
 * \file tl_templates/musa/common/builtin.h
 * \brief Thin wrappers for common MUSA C functions and templates.
 */

#pragma once

#include "intrin.h"

namespace tl {

TL_DEVICE void fence_sys() { __threadfence_system(); }

// MTCC 5.2/5.3 ignores mask and uses the native warp primitive on MP22/MP31.
// Keep the SDK signature; do not emulate masked or 32-lane synchronization.
TL_DEVICE void sync_warp(unsigned int mask = 0xffffffffu) { __syncwarp(mask); }

} // namespace tl
