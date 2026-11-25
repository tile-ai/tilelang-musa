/*!
 * \file tl/musa/transform/lower_partial_thread_sync.cc
 * \brief Lower partial shared-memory thread synchronization to MP31 barriers.
 */

#include "musa/op/builtin.h"
#include "musa/target_utils.h"

#include "op/utils.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <map>
#include <unordered_map>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;

using PartialSyncIds = std::unordered_map<const CallNode *, std::vector<int>>;

class PartialSyncCollector : public StmtExprVisitor {
public:
  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      const auto *thread = op->node.as<IterVarNode>();
      if (thread && !analyzer_.const_int_bound.IsBound(thread->var)) {
        analyzer_.Bind(thread->var, Range::FromMinExtent(0, op->value));
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::create_barriers())) {
      ICHECK_EQ(op->args.size(), 1U);
      ICHECK_LT(base_count_, 0)
          << "MUSA partial sync requires a single existing barrier pool";
      base_count_ = Downcast<IntImm>(op->args[0])->value;
      ICHECK_GE(base_count_, 0);
    } else if (op->op.same_as(musa::barrier_alloc())) {
      ICHECK_EQ(op->args.size(), 2U);
      const auto *token = op->args[0].as<IntImmNode>();
      const auto *size = op->args[1].as<IntImmNode>();
      ICHECK(token && token->value >= 0 && token->value <= INT32_MAX);
      ICHECK(size && size->value > 0 && size->value <= INT32_MAX);
      auto [entry, inserted] = allocations_.emplace(
          static_cast<int>(token->value), static_cast<int>(size->value));
      ICHECK(inserted || entry->second == size->value);
    } else if (op->op.same_as(builtin::tvm_storage_sync()) &&
               op->args.size() == 3U && IsSharedSync(op)) {
      PrimExpr logical_id = analyzer_.Simplify(op->args[1]);
      auto bound = analyzer_.const_int_bound(logical_id);
      ICHECK(bound->min_value >= 0 && bound->max_value <= INT32_MAX)
          << "MUSA partial storage sync requires a non-negative int32 barrier "
             "id with statically known bounds";
      // Bound compilation work for dynamic expressions without changing the
      // sparse constant-id mapping. This is an analysis limit, not an SDK
      // claim about how many hardware barriers an arbitrary kernel can use.
      ICHECK_LE(bound->max_value - bound->min_value, 31)
          << "MUSA partial storage sync supports at most 32 bounded dynamic "
             "ids";
      PrimExpr count = arith::Analyzer().Simplify(op->args[2]);
      const auto *n = count.as<IntImmNode>();
      ICHECK(n && n->value > 0 && n->value <= INT32_MAX && n->value % 32 == 0)
          << "MP31 partial sync requires a positive compile-time thread count "
             "that is a multiple of 32 (whole native warps)";
      auto &ids = ids_by_call_[op];
      for (int64_t id = bound->min_value; id <= bound->max_value; ++id) {
        ids.push_back(static_cast<int>(id));
        auto [it, inserted] =
            partial_counts_.emplace(static_cast<int>(id), count);
        ICHECK(inserted || is_const_int(it->second, n->value))
            << "MUSA partial sync reuses a barrier id with different thread "
               "counts";
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  int base_count() const { return std::max(base_count_, 0); }
  const std::map<int, PrimExpr> &partial_counts() const {
    return partial_counts_;
  }
  const std::map<int, int> &allocations() const { return allocations_; }
  const PartialSyncIds &ids_by_call() const { return ids_by_call_; }

  static bool IsSharedSync(const CallNode *op) {
    const auto *scope = op->args[0].as<StringImmNode>();
    return scope && (scope->value == "shared" || scope->value == "shared.dyn");
  }

private:
  int base_count_{-1};
  std::map<int, PrimExpr> partial_counts_;
  std::map<int, int> allocations_;
  PartialSyncIds ids_by_call_;
  arith::Analyzer analyzer_;
};

class PartialSyncLowerer : public StmtExprMutator {
public:
  PartialSyncLowerer(int base_count, std::map<int, PrimExpr> partial_counts,
                     const std::map<int, int> &allocations,
                     const PartialSyncIds &ids_by_call)
      : base_count_(base_count), partial_counts_(std::move(partial_counts)),
        ids_by_call_(ids_by_call) {
    for (const auto &[token, size] : allocations) {
      ICHECK_LE(size, INT32_MAX - base_count_);
      allocation_bases_.emplace(token, base_count_ + 1);
      base_count_ += size;
    }
    ICHECK_LE(partial_counts_.size(), INT32_MAX - base_count_);
  }

  Stmt Rewrite(Stmt body) {
    body = VisitStmt(std::move(body));
    // One CTA-wide pool, whether or not a TME/WS pool existed. Compact sparse
    // user-visible ids into distinct slots after every existing hardware id;
    // logical id 0 must not collide with the last TME barrier or reserved id 0.
    ffi::Array<Stmt> prefix;
    prefix.push_back(Evaluate(Call(
        DataType::Handle(), builtin::create_barriers(),
        {Integer(base_count_ + static_cast<int>(partial_counts_.size()))})));
    for (const auto &[partial_id, thread_count] : partial_counts_) {
      prefix.push_back(Evaluate(
          Call(DataType::Handle(), builtin::ptx_init_barrier_thread_count(),
               {Integer(HardwareId(partial_id)), thread_count})));
    }
    // All threads must see leader initialization before any subgroup arrives.
    // This prologue barrier is outside users' divergent participant branches.
    if (!partial_counts_.empty()) {
      prefix.push_back(
          Evaluate(Call(DataType::Handle(), builtin::tvm_storage_sync(),
                        {StringImm("shared")})));
    }
    prefix.push_back(body);
    body = SeqStmt(prefix);
    ffi::Map<ffi::String, ffi::Any> annotations = {
        {attr::kLocalVarInit, Integer(0)},
    };
    for (auto it = phase_vars_.rbegin(); it != phase_vars_.rend(); ++it) {
      // This pass runs after local-var initializer lowering, so the annotation
      // alone does not initialize the device-side phase state.
      body = SeqStmt(
          ffi::Array<Stmt>{AllocBuffer(*it, annotations),
                           BufferStore(*it, Integer(0), {Integer(0)}), body});
    }
    return body;
  }

private:
  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(musa::barrier_alloc())) {
      int token = static_cast<int>(Downcast<IntImm>(op->args[0])->value);
      return Integer(allocation_bases_.at(token));
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  int HardwareId(int partial_id) const {
    auto entry = partial_counts_.find(partial_id);
    ICHECK(entry != partial_counts_.end());
    return base_count_ +
           static_cast<int>(std::distance(partial_counts_.begin(), entry)) + 1;
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (call == nullptr) {
      return StmtExprMutator::VisitStmt_(op);
    }

    if (call->op.same_as(builtin::create_barriers())) {
      return Evaluate(Integer(0)); // A unified pool is emitted in the prologue.
    }

    if (!call->op.same_as(builtin::tvm_storage_sync()) ||
        call->args.size() != 3U || !PartialSyncCollector::IsSharedSync(call)) {
      return StmtExprMutator::VisitStmt_(op);
    }

    const auto &ids = ids_by_call_.at(call);
    PrimExpr logical_id = call->args[1];
    ffi::Array<Stmt> statements;
    if (!logical_id.as<IntImmNode>()) {
      // Evaluate the selector only once, including when it contains a load.
      Var selected("__musa_partial_barrier_id", logical_id.dtype());
      statements.push_back(Bind(selected, logical_id));
      logical_id = selected;
    }
    ffi::Array<PrimExpr> index{Integer(0)};
    PrimExpr barrier = Integer(HardwareId(ids[0]));
    PrimExpr parity = BufferLoad(GetOrCreatePhaseVar(ids[0]), index);
    for (size_t i = 1; i < ids.size(); ++i) {
      PrimExpr chosen = EQ(logical_id, IntImm(logical_id.dtype(), ids[i]));
      barrier = Select(chosen, Integer(HardwareId(ids[i])), barrier);
      parity = Select(chosen, BufferLoad(GetOrCreatePhaseVar(ids[i]), index),
                      parity);
    }
    Stmt fence = Evaluate(Call(DataType::Int(32), builtin::call_extern(),
                               {StringImm("__threadfence_block")}));
    Stmt arrive = Evaluate(
        Call(DataType::Handle(), builtin::ptx_arrive_barrier(), {barrier}));
    Stmt wait = Evaluate(
        Call(DataType::Handle(), mbarrier_wait_parity(), {barrier, parity}));
    statements.push_back(fence);
    statements.push_back(arrive);
    statements.push_back(wait);
    for (int id : ids) {
      Stmt toggle = BufferStore(GetOrCreatePhaseVar(id),
                                bitwise_xor(parity, Integer(1)), index);
      if (ids.size() > 1) {
        toggle =
            IfThenElse(EQ(logical_id, IntImm(logical_id.dtype(), id)), toggle);
      }
      statements.push_back(toggle);
    }
    return SeqStmt::Flatten(statements);
  }

  Buffer GetOrCreatePhaseVar(int partial_id) {
    auto it = phase_vars_by_id_.find(partial_id);
    if (it != phase_vars_by_id_.end()) {
      return it->second;
    }
    Buffer buffer = decl_buffer({Integer(1)}, DataType::Int(32),
                                "__musa_partial_barrier_phase_" +
                                    std::to_string(phase_vars_.size()),
                                "local.var");
    phase_vars_.push_back(buffer);
    phase_vars_by_id_.emplace(partial_id, buffer);
    return buffer;
  }

  int base_count_;
  std::map<int, int> allocation_bases_;
  std::map<int, PrimExpr> partial_counts_;
  const PartialSyncIds &ids_by_call_;
  std::map<int, Buffer> phase_vars_by_id_;
  std::vector<Buffer> phase_vars_;
};

PrimFunc LowerPartialThreadSync(PrimFunc func) {
  PartialSyncCollector collector;
  collector(func->body);
  if (collector.partial_counts().empty() && collector.allocations().empty()) {
    return func;
  }
  auto *node = func.CopyOnWrite();
  node->body =
      PartialSyncLowerer(collector.base_count(), collector.partial_counts(),
                         collector.allocations(), collector.ids_by_call())
          .Rewrite(std::move(node->body));
  return func;
}

namespace transform {

tvm::transform::Pass LowerPartialThreadSync() {
  auto pass_func = [](PrimFunc func, IRModule mod,
                      const tvm::transform::PassContext &ctx) {
    if (!func->HasNonzeroAttr(tirx::attr::kIsGlobalFunc)) {
      return func;
    }
    auto target = func->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined() || !TargetIsMP31(target.value())) {
      return func;
    }
    return tl::LowerPartialThreadSync(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.musa.LowerPartialThreadSync", {});
}

} // namespace transform

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.musa.transform.LowerPartialThreadSync",
                        transform::LowerPartialThreadSync);
}

} // namespace tl
} // namespace tvm
