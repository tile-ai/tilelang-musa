/*!
 * \file musa/transform/lower_async_copy.cc
 * \brief Convert remaining eligible global-to-shared loops to MUSA async copy.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/transform.h>

#include "musa/target_utils.h"
#include "musa/transform/async_copy_injector.h"
#include "op/builtin.h"

TVM_REGISTER_PASS_CONFIG_OPTION("tl.disable_predicated_async_copy", tvm::Bool);

namespace tvm {
namespace tl {
namespace musa {

tvm::transform::Pass LowerExplicitAsyncCopy() {
  auto rewrite = [](tirx::PrimFunc func, const IRModule &,
                    const tvm::transform::PassContext &) {
    auto target = func->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined() || !TargetIsMUSA(target.value())) {
      return func;
    }
    MUSAAsyncCopyOptions options;
    options.explicit_markers_only = true;
    options.async_without_async_commit_wait = true;
    func.CopyOnWrite()->body = InjectMUSAAsyncCopy(func->body, options).stmt;
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(
      rewrite, 0, "tl.musa.LowerExplicitAsyncCopy", {});
}

tvm::transform::Pass LowerAsyncCopy() {
  auto rewrite = [](tirx::PrimFunc func, const IRModule &,
                    const tvm::transform::PassContext &ctx) {
    auto target = func->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined() || !TargetIsMUSA(target.value()) ||
        !TargetMUSAHasAsyncCopy(target.value())) {
      return func;
    }
    MUSAAsyncCopyOptions options;
    options.automatic_conversion = true;
    options.enable_auto_async_copy =
        ctx->GetConfig<Bool>(kEnableAsyncCopy, Bool(true)).value();
    options.disable_predicated_async_copy =
        ctx->GetConfig<Bool>("tl.disable_predicated_async_copy", Bool(true))
            .value();
    func.CopyOnWrite()->body = InjectMUSAAsyncCopy(func->body, options).stmt;
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(rewrite, 0,
                                             "tl.musa.LowerAsyncCopy", {});
}

tvm::transform::Pass LowerLegacyAsyncCopy() {
  auto rewrite = [](tirx::PrimFunc func, const IRModule &,
                    const tvm::transform::PassContext &ctx) {
    auto target = func->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined() || !TargetIsMUSA(target.value()) ||
        !TargetMUSAHasAsyncCopy(target.value())) {
      return func;
    }
    MUSAAsyncCopyOptions options;
    options.enable_auto_async_copy = false;
    options.lower_force_async_copy = true;
    options.disable_force_async_wait =
        ctx->GetConfig<Bool>(kDisableThreadStorageSync, Bool(false)).value();
    func.CopyOnWrite()->body = InjectMUSAAsyncCopy(func->body, options).stmt;
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(
      rewrite, 0, "tl.musa.LowerLegacyAsyncCopy", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  ffi::reflection::GlobalDef()
      .def("tl.musa.transform.LowerExplicitAsyncCopy", LowerExplicitAsyncCopy)
      .def("tl.musa.transform.LowerLegacyAsyncCopy", LowerLegacyAsyncCopy)
      .def("tl.musa.transform.LowerAsyncCopy", LowerAsyncCopy);
}

} // namespace musa
} // namespace tl
} // namespace tvm
