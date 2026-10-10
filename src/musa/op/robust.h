#pragma once

#include <tvm/ir/op.h>

namespace tvm {
namespace tl {
namespace musa {

inline DataType RobustDescriptorType() { return DataType::UInt(8, 16); }

constexpr const char *kSourceRobustDesc = "tl.musa.source_robust_desc";

TVM_DLL const Op &make_robust_desc();
TVM_DLL const Op &robust_load();
TVM_DLL const Op &cp_async_robust();

} // namespace musa
} // namespace tl
} // namespace tvm
