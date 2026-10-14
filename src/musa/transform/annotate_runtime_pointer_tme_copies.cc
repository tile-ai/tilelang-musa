/* Mark device-bound pointer views before layout and pipeline rewriting. */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_set>

#include "musa/op/copy.h"
#include "musa/target_utils.h"
#include "op/utils.h"

namespace tvm {
namespace tl {
namespace musa {
using namespace tirx;
using namespace ffi;

namespace {
class RuntimePointerTMECopyAnnotator : public StmtExprMutator {
public:
  static PrimFunc Rewrite(PrimFunc f) {
    RuntimePointerTMECopyAnnotator annotator;
    for (const auto &entry : f->buffer_map) {
      // This includes T.make_tensor(raw_param, ...): a parameter match_buffer
      // is host-visible and may keep using a tensor descriptor. Device-bound
      // views created from pointer-table entries/address expressions are not
      // parameter buffers and require block TME instead.
      annotator.tensor_params_.insert(entry.second->data.get());
    }
    f.CopyOnWrite()->body = annotator.VisitStmt(f->body);
    return f;
  }

private:
  PrimExpr VisitExpr_(const CallNode *op) final {
    Call call = Downcast<Call>(StmtExprMutator::VisitExpr_(op));
    static const Op &copy_op = Op::Get("tl.tileop.copy");
    static const Op &tme_copy_op = Op::Get("tl.tileop.tma_copy");
    if (!call->op.same_as(copy_op) && !call->op.same_as(tme_copy_op)) {
      return call;
    }
    TileOperator tile_op = ParseOperator(call);
    const auto *copy = tile_op.as<CopyNode>();
    ICHECK(copy != nullptr);
    bool runtime_pointer = (IsGlobalBuffer(copy->src) &&
                            !tensor_params_.count(copy->src->data.get())) ||
                           (IsGlobalBuffer(copy->dst) &&
                            !tensor_params_.count(copy->dst->data.get()));
    if (!runtime_pointer) {
      return call;
    }
    Map<String, ObjectRef> annotations = call->annotations;
    annotations.Set(kRuntimePointerTMECopy, Integer(1));
    return Call(call->dtype, call->op, call->args, annotations, call->span);
  }

  std::unordered_set<const VarNode *> tensor_params_;
};
} // namespace

namespace transform {
tvm::transform::Pass AnnotateRuntimePointerTMECopies() {
  auto pass_func = [](PrimFunc f, const IRModule &,
                      tvm::transform::PassContext) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    return target.defined() && TargetIsMP31(target.value())
               ? RuntimePointerTMECopyAnnotator::Rewrite(std::move(f))
               : f;
  };
  return tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.musa.AnnotateRuntimePointerTMECopies", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  reflection::GlobalDef().def(
      "tl.musa.transform.AnnotateRuntimePointerTMECopies",
      AnnotateRuntimePointerTMECopies);
}
} // namespace transform
} // namespace musa
} // namespace tl
} // namespace tvm
