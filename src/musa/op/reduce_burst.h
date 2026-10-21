/* MUSA-only SIMD planning over the neutral scalar reduction lowering. */
#pragma once

#include "backend/common/op/reduce.h"

#include <tvm/arith/pattern.h>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ir/transform.h>

#include <sstream>

namespace tvm {
namespace tl {
namespace musa {

namespace reduce_burst {
using namespace tirx;
using namespace ffi;

inline PrimExpr Combine(const ReduceOpNode &op, PrimExpr a, PrimExpr b) {
  return op.type->IsSum() ? PrimExpr(Add(a, b)) : PrimExpr(Max(a, b));
}

inline PrimExpr CombineVector(const ReduceOpNode &op, int lanes, PrimExpr a,
                              PrimExpr b) {
  std::string callee =
      op.type->IsSum() ? "tl::reduce_burst_sum" : "tl::reduce_burst_max";
  return Call(DataType::Float(32, lanes), builtin::call_pure_extern(),
              {StringImm(callee + std::to_string(lanes)), a, b});
}

// Fold eight consecutive owned inputs as 4+4 -> 2+2 -> 1+1. Only match
// statements emitted for this reduce tile-op, never arbitrary user loops.
class LocalPlanner : public StmtExprMutator {
public:
  LocalPlanner(const ReduceOpNode &op, Buffer src, arith::Analyzer *analyzer)
      : op_(op), src_(std::move(src)), analyzer_(analyzer) {}

private:
  Stmt VisitStmt_(const SeqStmtNode *seq) final {
    Array<Stmt> result;
    for (size_t i = 0; i < seq->seq.size(); ++i) {
      const auto *init = seq->seq[i].as<BufferStoreNode>();
      if (init && i + 1 < seq->seq.size()) {
        const auto *loop = seq->seq[i + 1].as<ForNode>();
        if (loop) {
          if (auto folded = Fold(init, loop)) {
            result.push_back(folded.value());
            ++i;
            continue;
          }
        }
      }
      result.push_back(VisitStmt(seq->seq[i]));
    }
    return SeqStmt::Flatten(result);
  }

  Optional<Stmt> Fold(const BufferStoreNode *init, const ForNode *loop) {
    const auto *store = loop->body.as<BufferStoreNode>();
    const int64_t *extent = as_const_int(loop->extent);
    if (!store || !extent || *extent < 8 || *extent % 8 ||
        !is_zero(loop->min) || !store->buffer.same_as(init->buffer) ||
        !StructuralEqual()(store->indices, init->indices) ||
        !StructuralEqual()(init->value, backend::reduce::MakeInitValue(op_))) {
      return std::nullopt;
    }
    PrimExpr lhs, rhs;
    if (op_.type->IsSum()) {
      const auto *add = store->value.as<AddNode>();
      if (!add)
        return std::nullopt;
      lhs = add->a;
      rhs = add->b;
    } else {
      const auto *maximum = store->value.as<MaxNode>();
      if (!maximum)
        return std::nullopt;
      lhs = maximum->a;
      rhs = maximum->b;
    }
    const auto *acc = lhs.as<BufferLoadNode>();
    const auto *load = rhs.as<BufferLoadNode>();
    if (!acc || !load || !acc->buffer.same_as(store->buffer) ||
        !StructuralEqual()(acc->indices, store->indices) ||
        !load->buffer.same_as(src_) || load->indices.size() != 1) {
      return std::nullopt;
    }
    auto coefficients =
        arith::DetectLinearEquation(load->indices[0], {loop->loop_var});
    if (coefficients.size() != 2 || !is_one(coefficients[0])) {
      return std::nullopt;
    }
    PrimExpr base = coefficients[1];
    // A nonzero alias offset must not turn a wide load into an unaligned
    // access. Keep the existing scalar path if alignment is not provable.
    if (!analyzer_->CanProveEqual(FloorMod(base + src_->elem_offset, 4), 0)) {
      return std::nullopt;
    }
    Var group("musa_reduce_group", loop->loop_var.dtype());
    PrimExpr offset = analyzer_->Simplify(base + group * 8);
    PrimExpr load0 = BufferLoad(src_, {Ramp(offset, 1, 4)});
    PrimExpr load1 = BufferLoad(src_, {Ramp(offset + 4, 1, 4)});
    Var four("musa_reduce_four", DataType::Float(32, 4));
    Var two("musa_reduce_two", DataType::Float(32, 2));
    Var scalar("musa_reduce_scalar", DataType::Float(32));
    const int64_t groups = *extent / 8;
    Stmt update = BufferStore(
        store->buffer,
        groups == 1
            ? PrimExpr(scalar)
            : Combine(op_, BufferLoad(store->buffer, store->indices), scalar),
        store->indices);
    Stmt body = SeqStmt({
        Bind(four, CombineVector(op_, 4, load0, load1)),
        Bind(two, CombineVector(op_, 2, Shuffle({four}, {0, 1}),
                                Shuffle({four}, {2, 3}))),
        Bind(scalar, Combine(op_, Shuffle::ExtractElement(two, 0),
                             Shuffle::ExtractElement(two, 1))),
        update,
    });
    body =
        For(group, 0, Integer(groups), ForKind::kUnrolled, body, std::nullopt,
            {{tirx::attr::pragma_unroll_explicit, Bool(false)}});
    if (groups > 1) {
      body = SeqStmt({GetRef<BufferStore>(init), body});
    }
    return body;
  }

  const ReduceOpNode &op_;
  Buffer src_;
  arith::Analyzer *analyzer_;
};

class WarpCallCollector : public StmtVisitor {
public:
  explicit WarpCallCollector(Buffer dst) : dst_(std::move(dst)) {}
  const BufferStoreNode *store{nullptr};
  std::string callee;
  int count{0};

private:
  void VisitStmt_(const ForNode *op) final {
    loops_.push_back(op);
    StmtVisitor::VisitStmt_(op);
    loops_.pop_back();
  }

  bool CoversPhysicalSlots(const BufferStoreNode *store) const {
    if (dst_->shape.size() != 1 || store->indices.size() != 1) {
      return false;
    }
    const auto *extent = as_const_int(dst_->shape[0]);
    if (!extent || *extent < 2) {
      return false;
    }
    const ForNode *outputs = nullptr;
    arith::Analyzer proof;
    for (const auto *loop : loops_) {
      proof.Bind(loop->loop_var, Range(loop->min, loop->extent), true);
      if (is_const_int(loop->extent, *extent) && is_zero(loop->min) &&
          !outputs) {
        outputs = loop;
      } else if (!is_one(loop->extent)) {
        return false;
      }
    }
    if (!outputs) {
      return false;
    }
    // PartitionLoop already translates logical output coordinates into
    // each thread's physical slots. Prove a dense forward/reverse traversal,
    // rather than assuming the global logical shape equals local storage.
    auto coefficients = arith::DetectLinearEquation(
        proof.Simplify(store->indices[0]), {outputs->loop_var});
    return coefficients.size() == 2 &&
           ((is_one(coefficients[0]) && is_zero(coefficients[1])) ||
            (is_const_int(coefficients[0], -1) &&
             is_const_int(coefficients[1], *extent - 1)));
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    ++guard_depth_;
    StmtVisitor::VisitStmt_(op);
    --guard_depth_;
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (call && call->op.same_as(builtin::call_extern()) &&
        !call->args.empty()) {
      const auto *name = call->args[0].as<StringImmNode>();
      if (name && name->value.find("tl::AllReduce<") == 0) {
        ++count;
        if (guard_depth_ == 0 && op->buffer.same_as(dst_) &&
            call->args.size() == 2 && CoversPhysicalSlots(op)) {
          store = op;
          callee = name->value;
        }
      }
    }
    StmtVisitor::VisitStmt_(op);
  }

  Buffer dst_;
  int guard_depth_{0};
  std::vector<const ForNode *> loops_;
};

class RemoveWarpCall : public StmtExprMutator {
public:
  explicit RemoveWarpCall(const BufferStoreNode *store) : store_(store) {}

private:
  Stmt VisitStmt_(const BufferStoreNode *op) final {
    return op == store_ ? Stmt(Evaluate(0)) : StmtExprMutator::VisitStmt_(op);
  }
  const BufferStoreNode *store_;
};

inline Stmt PlanWarp(Stmt body, const ReduceOpNode &op, const Buffer &dst) {
  if (!op.clear || op.batch > 1 || dst->shape.size() != 1 ||
      !is_zero(dst->elem_offset)) {
    return body;
  }
  const int64_t *extent = as_const_int(dst->shape[0]);
  if (!extent || *extent < 2 || *extent % 2) {
    return body;
  }
  WarpCallCollector calls(dst);
  calls(body);
  if (calls.count != 1 || !calls.store) {
    return body;
  }
  const std::string prefix = std::string("tl::AllReduce<tl::") +
                             (op.type->IsSum() ? "SumOp, " : "MaxOp, ");
  if (calls.callee.find(prefix) != 0) {
    return body;
  }
  std::istringstream arguments(calls.callee.substr(prefix.size()));
  int threads = 0, scale = 0;
  char comma = 0;
  if (!(arguments >> threads >> comma >> scale) || comma != ',' ||
      threads <= scale || threads > 32) {
    return body;
  }
  // Preserve the original thread/scale/offset template arguments exactly.
  std::string callee = std::string("tl::AllReduce<tl::ReduceBurst") +
                       (op.type->IsSum() ? "SumOp, " : "MaxOp, ") +
                       calls.callee.substr(prefix.size());
  const int lanes = *extent % 4 == 0 ? 4 : 2;
  Var group("musa_reduce_output_group");
  PrimExpr index = Ramp(group * lanes, 1, lanes);
  PrimExpr result = Call(DataType::Float(32, lanes), builtin::call_extern(),
                         {StringImm(callee), BufferLoad(dst, {index})});
  Stmt collective = For(group, 0, Integer(*extent / lanes), ForKind::kUnrolled,
                        BufferStore(dst, result, {index}), std::nullopt,
                        {{tirx::attr::pragma_unroll_explicit, Bool(false)}});
  return SeqStmt({RemoveWarpCall(calls.store)(body), collective});
}
} // namespace reduce_burst

inline Stmt WithReduceBurst(Stmt body, const ReduceOpNode &op,
                            const LowerArgs &args, arith::Analyzer *analyzer) {
  if (!tvm::transform::PassContext::Current()
           ->GetConfig<Bool>("tl.enable_reduce_burst", Bool(false))
           .value() ||
      !IsFragmentBuffer(op.src) || !IsFragmentBuffer(op.dst) ||
      op.src->dtype != DataType::Float(32) ||
      op.dst->dtype != DataType::Float(32) ||
      !(op.type->IsSum() || op.type->IsMax()) || op.nan_propagate) {
    return body;
  }
  if (!args.buffer_remap.count(op.src) || !args.buffer_remap.count(op.dst)) {
    return body;
  }
  Buffer src = args.buffer_remap.at(op.src);
  Buffer dst = args.buffer_remap.at(op.dst);
  if (src->data.same_as(dst->data)) {
    return body;
  }
  auto layout = args.layout_map.at(op.src).as<Fragment>().value();
  Array<IterVar> vars;
  Array<PrimExpr> indices;
  for (size_t i = 0; i < layout->InputShape().size(); ++i) {
    Var v("musa_reduce_burst_axis_" + std::to_string(i));
    vars.push_back(
        IterVar(Range(0, layout->InputShape()[i]), v, IterVarType::kDataPar));
    indices.push_back(v);
  }
  auto plan = backend::reduce::MakeReduceOwnershipPlan(
      layout->Forward(indices), layout->ForwardThread(indices, {}), vars,
      vars[op.dim]->var, analyzer);
  if (src->shape.size() == 1 && plan.local_reduce_vars.size() == 1) {
    body = reduce_burst::LocalPlanner(op, src, analyzer)(body);
  }
  return reduce_burst::PlanWarp(body, op, dst);
}

} // namespace musa
} // namespace tl
} // namespace tvm
