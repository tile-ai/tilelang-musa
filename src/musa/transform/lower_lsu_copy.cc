/* Preserve copy cache hints across cast/layout legalization, then bind loads.
 */

#include "musa/op/builtin.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_map>

namespace tvm {
namespace tl {
namespace musa {

using namespace tirx;
using ffi::Array;

class LsuCopyHintRewriter : public StmtExprMutator {
  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key != kLsuCopyHints) {
      return StmtExprMutator::VisitStmt_(op);
    }
    auto fields = Downcast<Array<PrimExpr>>(op->node);
    ICHECK_EQ(fields.size(), 6U);
    auto source = Downcast<Var>(fields[0]);
    auto previous = hints_.find(source.get());
    const bool had_previous = previous != hints_.end();
    Array<PrimExpr> saved;
    if (had_previous) {
      saved = previous->second;
    }
    hints_[source.get()] = fields;
    Stmt body = VisitStmt(op->body);
    if (had_previous) {
      hints_[source.get()] = saved;
    } else {
      hints_.erase(source.get());
    }
    return body;
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto load = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    auto hint = hints_.find(load->buffer->data.get());
    if (hint == hints_.end()) {
      return load;
    }
    ICHECK_EQ(load->buffer.scope(), "global");
    const auto &fields = hint->second;
    Array<PrimExpr> args{load, fields[1], fields[2], fields[3], fields[4]};
    const Op &intrinsic = is_const_int(fields[5], 1)
                              ? lsu_ld_volatile_cache_hint()
                              : lsu_ld_cache_hint();
    return Call(load.dtype(), intrinsic, args);
  }

  std::unordered_map<const VarNode *, Array<PrimExpr>> hints_;
};

tvm::transform::Pass LowerLSUCopyHints() {
  auto pass = [](PrimFunc f, const IRModule &,
                 const tvm::transform::PassContext &) {
    auto *n = f.CopyOnWrite();
    n->body = LsuCopyHintRewriter()(n->body);
    return f;
  };
  return tirx::transform::CreatePrimFuncPass(pass, 0,
                                             "tl.musa.LowerLSUCopyHints", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.musa.transform.LowerLSUCopyHints",
                        LowerLSUCopyHints);
}

} // namespace musa
} // namespace tl
} // namespace tvm
