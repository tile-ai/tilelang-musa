/*!
 * \file tl_templates/musa/common/builtin.h
 * \brief Thin wrappers for common MUSA C functions and templates.
 */

#pragma once

#include "intrin.h"

namespace tl {

TL_DEVICE void fence_sys() { __threadfence_system(); }

} // namespace tl
