/* Preserve explicit RN reciprocal calls through MUSA vectorization. */
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "musa/op/builtin.h"

namespace tvm {
namespace tl {
namespace musa {
using namespace tirx;
using namespace ffi;

namespace {
class IEEEReciprocalLowerer : public StmtExprMutator {
  PrimExpr VisitExpr_(const CallNode *op) final {
    PrimExpr expr = StmtExprMutator::VisitExpr_(op);
    const auto *call = expr.as<CallNode>();
    if (!call || !call->op.same_as(ieee_frcp()) ||
        call->dtype != DataType::Float(32) || call->args.size() != 2U)
      return expr;
    const auto *mode = call->args[1].as<StringImmNode>();
    if (!mode || mode->value != "rn")
      return expr;
    // A one-operand MUSA op can be widened by the common vectorizer. Codegen
    // retains the exact SDK RN helper; it never substitutes approximate RCP.
    return Call(call->dtype, Op::Get("tl.musa.ieee_frcp_rn"), {call->args[0]},
                call->annotations);
  }
};
} // namespace

tvm::transform::Pass LowerIEEEReciprocal() {
  auto transform = [](PrimFunc func, const IRModule &,
                      const tvm::transform::PassContext &) {
    func.CopyOnWrite()->body = IEEEReciprocalLowerer()(func->body);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(
      transform, 0, "tl.musa.LowerIEEEReciprocal", {});
}
TVM_FFI_STATIC_INIT_BLOCK() {
  ffi::reflection::GlobalDef().def("tl.musa.transform.LowerIEEEReciprocal",
                                  LowerIEEEReciprocal);
}
} // namespace musa
} // namespace tl
} // namespace tvm
