/*!
 * \file musa/transform/merge_async_copy.cc
 * \brief Merge contiguous MUSA async-copy loops without changing predicates.
 */

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <optional>
#include <vector>

#include "musa/op/robust.h"
#include "op/builtin.h"

namespace tvm {
namespace tl {
namespace musa {

using namespace tirx;
using ffi::Array;
using ffi::GetRef;

namespace {

class AsyncCopyMerger : public StmtMutator {
  static const CallNode *EvaluateCall(const Stmt &stmt) {
    const auto *eval = stmt.as<EvaluateNode>();
    return eval ? eval->value.as<CallNode>() : nullptr;
  }

  static bool IsSyncSuffix(const SeqStmtNode *seq) {
    if (seq->seq.size() != 3 && seq->seq.size() != 4) {
      return false;
    }
    const auto *commit = EvaluateCall(seq->seq[1]);
    const auto *wait = EvaluateCall(seq->seq[2]);
    if (!commit || !commit->op.same_as(builtin::ptx_commit_group()) ||
        !commit->args.empty() || !wait ||
        !wait->op.same_as(builtin::ptx_wait_group()) ||
        wait->args.size() != 1 || !is_zero(wait->args[0])) {
      return false;
    }
    if (seq->seq.size() == 4) {
      const auto *sync = EvaluateCall(seq->seq[3]);
      if (!sync || !sync->op.same_as(builtin::tvm_storage_sync()) ||
          sync->args.size() != 1) {
        return false;
      }
      const auto *scope = sync->args[0].as<StringImmNode>();
      if (!scope ||
          (scope->value != "shared" && scope->value != "shared.dyn")) {
        return false;
      }
    }
    return true;
  }

  struct Pointer {
    Call call;
    PrimExpr offset;
    PrimExpr extent;
    DataType element_type;
    int offset_arg;
    int extent_arg;
  };

  static std::optional<Pointer> MatchPointer(const PrimExpr &expr) {
    const auto *call = expr.as<CallNode>();
    if (!call) {
      return std::nullopt;
    }
    if (call->op.same_as(tl::access_ptr()) && call->args.size() == 3) {
      const auto *load = call->args[0].as<BufferLoadNode>();
      if (load && load->indices.size() == 1 &&
          load->indices[0].dtype().is_scalar()) {
        return Pointer{GetRef<Call>(call),
                       load->indices[0],
                       call->args[1],
                       load->buffer->dtype,
                       0,
                       1};
      }
    }
    if (call->op.same_as(builtin::tvm_access_ptr()) && call->args.size() == 5) {
      return Pointer{GetRef<Call>(call),
                     call->args[2],
                     call->args[3],
                     call->args[0].dtype(),
                     2,
                     3};
    }
    return std::nullopt;
  }

  bool Invariant(const PrimExpr &expr, const Var &var) {
    return !UsesVar(expr,
                    [&](const VarNode *node) { return node == var.get(); });
  }

  PrimExpr At(const PrimExpr &expr, const Var &var, int64_t value) {
    return analyzer_.Simplify(
        Substitute(expr, {{var, IntImm(var.dtype(), value)}}));
  }

  bool IsContiguous(const Pointer &ptr, const Var &var, int64_t start,
                    int64_t iterations, int64_t step) {
    if (step <= 0 || !Invariant(ptr.extent, var)) {
      return false;
    }
    PrimExpr previous = At(ptr.offset, var, start);
    int64_t elements = step * iterations;
    if (!analyzer_.CanProveEqual(floormod(previous, elements), 0)) {
      return false;
    }
    for (int64_t i = 1; i < iterations; ++i) {
      PrimExpr current = At(ptr.offset, var, start + i);
      if (!analyzer_.CanProveEqual(current - previous,
                                   IntImm(current.dtype(), step))) {
        return false;
      }
      previous = current;
    }
    for (int i = 0; i < static_cast<int>(ptr.call->args.size()); ++i) {
      if (i != ptr.offset_arg && !Invariant(ptr.call->args[i], var)) {
        return false;
      }
    }
    return true;
  }

  PrimExpr MergePointer(const Pointer &ptr, const Var &var, int64_t start,
                        int64_t iterations) {
    auto args = ptr.call->args;
    PrimExpr offset = At(ptr.offset, var, start);
    if (ptr.offset_arg == 0) {
      const auto *load = args[0].as<BufferLoadNode>();
      args.Set(0, BufferLoad(load->buffer, {offset}));
    } else {
      args.Set(ptr.offset_arg, offset);
    }
    args.Set(ptr.extent_arg,
             analyzer_.Simplify(ptr.extent *
                                IntImm(ptr.extent.dtype(), iterations)));
    return Call(ptr.call->dtype, ptr.call->op, args);
  }

public:
  Stmt VisitStmt_(const ForNode *op) final {
    Stmt stmt = StmtMutator::VisitStmt_(op);
    const auto *loop = stmt.as<ForNode>();
    const auto *start = loop->min.as<IntImmNode>();
    const auto *iterations = loop->extent.as<IntImmNode>();
    // A legal merged instruction is at most 16 bytes. Bound analysis work as
    // well as the transfer size, and never discard thread/loop annotations.
    if (!start || !iterations || iterations->value <= 1 ||
        iterations->value > 16 || !loop->annotations.empty() ||
        (loop->kind != ForKind::kSerial && loop->kind != ForKind::kUnrolled &&
         loop->kind != ForKind::kVectorized)) {
      return stmt;
    }
    Stmt body = loop->body;
    std::vector<const AttrStmtNode *> attrs;
    while (const auto *attr = body.as<AttrStmtNode>()) {
      if (!Invariant(attr->value, loop->loop_var)) {
        return stmt;
      }
      if (auto node = attr->node.as<PrimExpr>();
          node && !Invariant(node.value(), loop->loop_var)) {
        return stmt;
      }
      attrs.push_back(attr);
      body = attr->body;
    }
    Array<Stmt> suffix;
    if (const auto *seq = body.as<SeqStmtNode>()) {
      // Ordinary T.copy may complete each scalar iteration before the late
      // vectorizer. A pure contiguous copy run can share one completion, but
      // an explicit commit without wait must keep its original group count.
      if (!IsSyncSuffix(seq)) {
        return stmt;
      }
      for (size_t i = 1; i < seq->seq.size(); ++i) {
        suffix.push_back(seq->seq[i]);
      }
      body = seq->seq[0];
    }
    const auto *call = EvaluateCall(body);
    if (!call || (!call->op.same_as(tl::ptx_cp_async()) &&
                  !call->op.same_as(cp_async_robust()) &&
                  !call->op.same_as(builtin::ptx_cp_async()))) {
      return stmt;
    }
    bool robust = call->op.same_as(cp_async_robust());
    int mandatory = robust ? 4 : 3;
    if (call->args.size() < mandatory || call->args.size() > mandatory + 1) {
      return stmt;
    }
    const auto *count = call->args[2].as<IntImmNode>();
    auto dst = MatchPointer(call->args[0]);
    auto src = MatchPointer(call->args[1]);
    if (!count || count->value <= 0 || !dst || !src ||
        dst->element_type != src->element_type) {
      return stmt;
    }
    int64_t element_bits = dst->element_type.bits() * dst->element_type.lanes();
    // Both TileLang MUSA opcodes carry logical element counts. Only the
    // low-level TVM builtin uses bytes (unlike develop's old robust opcode).
    bool byte_count = call->op.same_as(builtin::ptx_cp_async());
    if (element_bits <= 0 || element_bits > 128 || count->value > 16) {
      return stmt;
    }
    int64_t copy_bits = count->value * (byte_count ? 8 : element_bits);
    int64_t total_bits = copy_bits * iterations->value;
    if ((total_bits != 32 && total_bits != 64 && total_bits != 128) ||
        copy_bits % element_bits != 0) {
      return stmt;
    }
    for (int i = 3; i < static_cast<int>(call->args.size()); ++i) {
      if (!Invariant(call->args[i], loop->loop_var)) {
        return stmt;
      }
    }
    int64_t step = copy_bits / element_bits;
    if (!IsContiguous(*dst, loop->loop_var, start->value, iterations->value,
                      step) ||
        !IsContiguous(*src, loop->loop_var, start->value, iterations->value,
                      step)) {
      return stmt;
    }
    auto args = call->args;
    args.Set(
        0, MergePointer(*dst, loop->loop_var, start->value, iterations->value));
    args.Set(
        1, MergePointer(*src, loop->loop_var, start->value, iterations->value));
    args.Set(2, IntImm(count->dtype, count->value * iterations->value));
    Array<Stmt> sequence{Evaluate(Call(call->dtype, call->op, args))};
    for (const auto &completion : suffix) {
      sequence.push_back(completion);
    }
    Stmt merged = SeqStmt::Flatten(sequence);
    for (auto it = attrs.rbegin(); it != attrs.rend(); ++it) {
      merged = AttrStmt((*it)->node, (*it)->attr_key, (*it)->value, merged);
    }
    return merged;
  }

private:
  arith::Analyzer analyzer_;
};

} // namespace

tvm::transform::Pass MergeAsyncCopy() {
  auto rewrite = [](PrimFunc func, const IRModule &,
                    const tvm::transform::PassContext &) {
    func.CopyOnWrite()->body = AsyncCopyMerger()(func->body);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(rewrite, 0,
                                             "tl.musa.MergeAsyncCopy", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  ffi::reflection::GlobalDef().def("tl.musa.transform.MergeAsyncCopy",
                                   MergeAsyncCopy);
}

} // namespace musa
} // namespace tl
} // namespace tvm
