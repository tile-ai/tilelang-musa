/* Merge invariant private-memory guards around MP31 tagged copy groups. */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_set>

#include "musa/op/builtin.h"
#include "musa/target_utils.h"
#include "op/builtin.h"

namespace tvm {
namespace tl {
namespace musa {

using namespace tirx;
using namespace ffi;

namespace {

// A private buffer is safe across opaque calls only while its address has not
// escaped. Buffer data referenced by a load/store is not itself an escape.
class EscapedPointers : public StmtExprVisitor {
public:
  std::unordered_set<const VarNode *> data;

private:
  void VisitExpr_(const VarNode *op) final {
    if (op->dtype.is_handle()) {
      data.insert(op);
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    for (const PrimExpr &index : op->indices) {
      VisitExpr(index);
    }
    if (op->predicate.defined()) {
      VisitExpr(op->predicate.value());
    }
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    VisitExpr(op->value);
    for (const PrimExpr &index : op->indices) {
      VisitExpr(index);
    }
    if (op->predicate.defined()) {
      VisitExpr(op->predicate.value());
    }
  }

  void VisitExpr_(const CallNode *op) final {
    if ((op->op.same_as(builtin::address_of()) ||
         op->op.same_as(tl::access_ptr())) &&
        !op->args.empty()) {
      if (const auto *load = op->args[0].as<BufferLoadNode>()) {
        data.insert(load->buffer->data.get());
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == "volatile_scope") {
      if (const auto *var = op->node.as<VarNode>()) {
        data.insert(var);
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }
};

class PrivateCondition : public ExprVisitor {
public:
  explicit PrivateCondition(const std::unordered_set<const VarNode *> &escaped)
      : escaped_(escaped) {}

  bool valid{true};
  std::unordered_set<const VarNode *> reads;

private:
  void VisitExpr_(const BufferLoadNode *op) final {
    const auto scope = op->buffer.scope();
    if ((scope != "local" && scope.find("local.") != 0) ||
        escaped_.count(op->buffer->data.get())) {
      valid = false;
    }
    reads.insert(op->buffer->data.get());
    ExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    // Read-state intrinsics (for example a clock) need not be invariant even
    // when the branch has no stores. Admit only ordinary pure expressions.
    if (SideEffect(GetRef<PrimExpr>(op)) > CallEffectKind::kPure) {
      valid = false;
    }
    ExprVisitor::VisitExpr_(op);
  }

  const std::unordered_set<const VarNode *> &escaped_;
};

bool HasTaggedGroup(const Stmt &stmt) {
  bool found = false;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (const auto *call = node.as<CallNode>()) {
      found |= call->op.same_as(async_copy_commit_group()) ||
               call->op.same_as(async_copy_wait_group());
    }
  });
  return found;
}

bool WritesCondition(const Stmt &stmt,
                     const std::unordered_set<const VarNode *> &reads) {
  bool writes = false;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (const auto *store = node.as<BufferStoreNode>()) {
      writes |= reads.count(store->buffer->data.get()) != 0;
    }
  });
  return writes;
}

class AsyncCopyGuardMerger : public StmtMutator {
public:
  explicit AsyncCopyGuardMerger(const PrimFunc &func) {
    EscapedPointers escaped;
    escaped(func->body);
    escaped_ = std::move(escaped.data);
    for (const Var &param : func->params) {
      escaped_.insert(param.get());
    }
  }

private:
  Stmt VisitStmt_(const SeqStmtNode *op) final {
    Stmt visited = StmtMutator::VisitStmt_(op);
    const auto *seq = visited.as<SeqStmtNode>();
    if (!seq) {
      return visited;
    }
    Array<Stmt> out;
    for (size_t i = 0; i < seq->seq.size();) {
      const auto *first = seq->seq[i].as<IfThenElseNode>();
      if (!first || first->else_case.defined()) {
        out.push_back(seq->seq[i++]);
        continue;
      }
      PrivateCondition condition(escaped_);
      condition(first->condition);
      if (!condition.valid || condition.reads.empty() ||
          SideEffect(first->condition) > CallEffectKind::kReadState ||
          WritesCondition(first->then_case, condition.reads)) {
        out.push_back(seq->seq[i++]);
        continue;
      }
      size_t end = i + 1;
      Array<Stmt> bodies{first->then_case};
      bool tagged = HasTaggedGroup(first->then_case);
      while (end < seq->seq.size()) {
        const auto *next = seq->seq[end].as<IfThenElseNode>();
        if (!next || next->else_case.defined() ||
            !ExprDeepEqual()(first->condition, next->condition) ||
            WritesCondition(next->then_case, condition.reads)) {
          break;
        }
        bodies.push_back(next->then_case);
        tagged |= HasTaggedGroup(next->then_case);
        ++end;
      }
      if (end > i + 1 && tagged) {
        out.push_back(IfThenElse(first->condition, SeqStmt::Flatten(bodies),
                                 Stmt(), first->span));
      } else {
        for (size_t j = i; j < end; ++j) {
          out.push_back(seq->seq[j]);
        }
      }
      i = end;
    }
    return out.size() == 1 ? out[0] : Stmt(SeqStmt(out, op->span));
  }

  std::unordered_set<const VarNode *> escaped_;
};

} // namespace

tvm::transform::Pass MergeAsyncCopyGuards() {
  auto rewrite = [](PrimFunc func, const IRModule &,
                    const tvm::transform::PassContext &) {
    auto target = func->GetAttr<Target>(tvm::attr::kTarget);
    if (target.defined() && TargetIsMP31(target.value())) {
      AsyncCopyGuardMerger merger(func);
      func.CopyOnWrite()->body = merger(func->body);
    }
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(
      rewrite, 0, "tl.musa.MergeAsyncCopyGuards", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  reflection::GlobalDef().def("tl.musa.transform.MergeAsyncCopyGuards",
                              MergeAsyncCopyGuards);
}

} // namespace musa
} // namespace tl
} // namespace tvm
