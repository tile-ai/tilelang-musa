/* Lower L2 annotations to MUSA host-side per-invocation setup/reset. */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <cmath>
#include <unordered_map>

#include "musa/runtime.h"
#include "support/check.h"

namespace tvm {
namespace tl {
namespace musa {
using namespace tirx;
using namespace ffi;

class L2PersistentLowerer : public StmtExprMutator {
public:
  static PrimFunc Rewrite(PrimFunc func) {
    L2PersistentLowerer lowerer;
    for (const auto &[_, buffer] : func->buffer_map) {
      lowerer.parameters_.emplace(buffer->data.get(), buffer);
    }
    Stmt body = lowerer.VisitStmt(func->body);
    if (lowerer.windows_.empty()) {
      return func;
    }
    Var previous("musa_previous_l2_limit", DataType::Handle());
    Array<Stmt> statements{
        Bind(previous, Call(DataType::Handle(), builtin::tvm_stack_alloca(),
                            {StringImm("tvm_ffi_any"), 1})),
        Evaluate(Call(DataType::Int(32), builtin::tvm_call_packed(),
                      {StringImm(tvm_musa_l2_scope_begin), previous}))};
    Map<String, Array<PrimExpr>> metadata;
    for (const auto &[buffer, ratio] : lowerer.windows_) {
      PrimExpr bytes = IntImm(DataType::Int(64), buffer->dtype.bytes());
      for (const auto &extent : buffer->shape) {
        bytes = bytes * Cast(DataType::Int(64), extent);
      }
      PrimExpr base = buffer->data;
      if (!is_zero(buffer->elem_offset)) {
        base = Call(DataType::Handle(), builtin::handle_add_byte_offset(),
                    {base, Cast(DataType::Int(64), buffer->elem_offset) *
                               buffer->dtype.bytes()});
      }
      statements.push_back(Evaluate(
          Call(DataType::Int(32), builtin::tvm_call_packed(),
               {StringImm(tvm_musa_l2_set_window), base, bytes, ratio})));
      metadata.Set(buffer->name, {ratio, bytes});
    }
    statements.push_back(body);
    statements.push_back(
        Evaluate(Call(DataType::Int(32), builtin::tvm_call_packed(),
                      {StringImm(tvm_musa_l2_scope_end), previous})));
    func.CopyOnWrite()->body = SeqStmt(statements);
    return WithAttr(std::move(func), "l2_persistent_map", metadata);
  }

private:
  Stmt VisitStmt_(const SBlockNode *op) final {
    if (auto annotation = op->annotations.Get("l2_hit_ratio_map")) {
      for (const auto &[data, ratio] :
           Downcast<Map<Var, FloatImm>>(annotation.value())) {
        auto buffer = parameters_.find(data.get());
        ICHECK(buffer != parameters_.end())
            << "MUSA L2 persistence requires a host-visible parameter buffer";
        ICHECK(std::isfinite(ratio->value) && ratio->value >= 0 &&
               ratio->value <= 1)
            << "MUSA L2 hit_ratio must be finite and in [0, 1]";
        windows_.Set(buffer->second, ratio);
      }
    }
    auto block = Downcast<SBlock>(StmtExprMutator::VisitStmt_(op));
    block.CopyOnWrite()->annotations.erase("l2_hit_ratio_map");
    return block;
  }

  std::unordered_map<const VarNode *, Buffer> parameters_;
  Map<Buffer, FloatImm> windows_;
};

namespace transform {
tvm::transform::Pass LowerL2Persistent() {
  auto rewrite = [](PrimFunc func, const IRModule &,
                    tvm::transform::PassContext) {
    return L2PersistentLowerer::Rewrite(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(rewrite, 0,
                                             "tl.musa.LowerL2Persistent", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  reflection::GlobalDef().def("tl.musa.transform.LowerL2Persistent",
                              LowerL2Persistent);
}
} // namespace transform
} // namespace musa
} // namespace tl
} // namespace tvm
