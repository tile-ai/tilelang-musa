/* MUSA-only synchronization around the common scalar/batched reduction tree. */
#pragma once

#include "backend/common/op/reduce.h"
#include "musa/target_utils.h"

namespace tvm {
namespace tl {
namespace musa {

// Common lowering already constructs the arithmetic tree and workspace. Add
// its two completion barriers here, without changing a shared lowerer or
// introducing packed math. Every concurrent reduction group at this call site
// participates in the pair, so initialize with the full participating range,
// not only one group's XOR-butterfly width.
class ReduceSyncRewriter : public tirx::StmtExprMutator {
public:
  explicit ReduceSyncRewriter(const LowerArgs &args) : args_(args) {}

private:
  PrimExpr VisitExpr_(const tirx::CallNode *op) final {
    PrimExpr result = StmtExprMutator::VisitExpr_(op);
    const auto *call = result.as<tirx::CallNode>();
    if (!call->op.same_as(tirx::builtin::call_extern()) || call->args.empty()) {
      return result;
    }
    const auto *symbol = call->args[0].as<tirx::StringImmNode>();
    if (!symbol ||
        symbol->value.find("tl::ReduceBarrier") == std::string::npos) {
      return result;
    }
    const auto *count = args_.thread_bounds->extent.as<tirx::IntImmNode>();
    ICHECK(count && count->value > 0 && count->value % 32 == 0);
    ICHECK(args_.alloc_mbarrier && args_.mbarrier_buffer);
    if (!barrier_.defined()) {
      int first = args_.alloc_mbarrier(count->value, std::nullopt);
      int second = args_.alloc_mbarrier(count->value, std::nullopt);
      ICHECK_EQ(second, first + 1);
      barrier_ =
          tirx::BufferLoad(args_.mbarrier_buffer->value(), {Integer(first)});
    }
    auto arguments = call->args;
    arguments.push_back(barrier_);
    return tirx::Call(call->dtype, call->op, arguments, call->annotations,
                      call->span);
  }

  const LowerArgs &args_;
  PrimExpr barrier_;
};

inline Stmt WithReduceSync(Stmt body, const LowerArgs &args) {
  return ReduceSyncRewriter(args)(body);
}

inline LowerArgs ScopedReduceArgs(const ReduceOpNode &op, const LowerArgs &args,
                                  arith::Analyzer *analyzer) {
  auto scoped = args;
  if (!TargetIsMP31(args.target) || !IsFragmentBuffer(op.src)) {
    return scoped;
  }
  auto layout = args.layout_map.at(op.src).as<Fragment>().value();
  ffi::Array<tirx::IterVar> variables;
  ffi::Array<PrimExpr> indices;
  for (size_t i = 0; i < layout->InputShape().size(); ++i) {
    tirx::Var variable("musa_reduce_scope_" + std::to_string(i));
    variables.push_back(tirx::IterVar(Range(0, layout->InputShape()[i]),
                                      variable, tirx::IterVarType::kDataPar));
    indices.push_back(variable);
  }
  auto plan = backend::reduce::MakeReduceOwnershipPlan(
      layout->Forward(indices), layout->ForwardThread(indices, {}), variables,
      variables[op.dim]->var, analyzer);
  for (const auto &step : plan.thread_steps) {
    if (step.ReducingThreads() > 32) {
      scoped.thread_bounds = backend::reduce::ResolveAllReduceThreadRange(
          backend::reduce::ComputeReducerLayout(layout, op.dim),
          args.thread_bounds, args.target);
      break;
    }
  }
  return scoped;
}

} // namespace musa
} // namespace tl
} // namespace tvm
