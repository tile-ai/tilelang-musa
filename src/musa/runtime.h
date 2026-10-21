#pragma once

namespace tvm {
namespace tl {

constexpr const char *tvm_musa_tensordesc_create_tiled =
    "__tvm_musa_tensordesc_create_tiled";

constexpr const char *tvm_musa_robust_descriptor_create =
    "__tvm_musa_robust_descriptor_create";

constexpr const char *tvm_musa_l2_get_limit = "__tvm_musa_l2_get_limit";
constexpr const char *tvm_musa_l2_set_window = "__tvm_musa_l2_set_window";
constexpr const char *tvm_musa_l2_reset_window = "__tvm_musa_l2_reset_window";
constexpr const char *tvm_musa_l2_scope_begin = "__tvm_musa_l2_scope_begin";
constexpr const char *tvm_musa_l2_scope_end = "__tvm_musa_l2_scope_end";

} // namespace tl
} // namespace tvm
