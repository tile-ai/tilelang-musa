/* Lower MP31 TME descriptors and barrier buffers to device/host ABI values. */

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_hash.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_map>
#include <unordered_set>

#include "musa/op/builtin.h"
#include "musa/runtime.h"
#include "musa/target_utils.h"
#include "op/builtin.h"
#include "support/check.h"

namespace tvm {
namespace tl {
namespace musa {

using namespace tirx;
using namespace ffi;

class LowerTMEIntrinPass : public StmtExprMutator {
  struct DescriptorInit {
    const VarNode *base;
    Stmt statement;
    bool emitted{false};
  };

  class DescriptorInitPlacer : public StmtMutator {
  public:
    explicit DescriptorInitPlacer(std::vector<DescriptorInit> *inits)
        : inits_(inits) {}

    Stmt VisitStmt_(const AllocBufferNode *op) final {
      return After(StmtMutator::VisitStmt_(op), op->buffer->data.get());
    }

    Stmt VisitStmt_(const BindNode *op) final {
      return After(StmtMutator::VisitStmt_(op), op->var.get());
    }

    Stmt VisitStmt_(const SBlockNode *op) final {
      auto block = Downcast<SBlock>(StmtMutator::VisitStmt_(op));
      Array<Stmt> prologue;
      for (const auto &buffer : block->alloc_buffers) {
        for (auto &init : *inits_) {
          if (!init.emitted && init.base == buffer->data.get()) {
            prologue.push_back(init.statement);
            init.emitted = true;
          }
        }
      }
      if (!prologue.empty()) {
        prologue.push_back(block->body);
        block.CopyOnWrite()->body = SeqStmt(prologue);
      }
      return block;
    }

  private:
    Stmt After(const Stmt &declaration, const VarNode *base) {
      Array<Stmt> statements{declaration};
      for (auto &init : *inits_) {
        if (!init.emitted && init.base == base) {
          statements.push_back(init.statement);
          init.emitted = true;
        }
      }
      return statements.size() == 1 ? declaration : SeqStmt(statements);
    }

    std::vector<DescriptorInit> *inits_;
  };

public:
  explicit LowerTMEIntrinPass(bool enable_prefetch)
      : enable_prefetch_(enable_prefetch) {}

  static PrimFunc Substitute(PrimFunc f, bool enable_prefetch) {
    LowerTMEIntrinPass pass(enable_prefetch);
    for (const auto &param : f->params)
      pass.host_vars_.insert(param.get());
    for (const auto &[param, buffer] : f->buffer_map) {
      pass.host_vars_.insert(buffer->data.get());
      auto collect = [&pass](const PrimExpr &value) {
        UsesVar(value, [&pass](const VarNode *var) {
          pass.host_vars_.insert(var);
          return false;
        });
      };
      for (const auto &extent : buffer->shape)
        collect(extent);
      for (const auto &stride : buffer->strides)
        collect(stride);
      collect(buffer->elem_offset);
    }
    PrimFuncNode *fptr = f.CopyOnWrite();
    fptr->body = pass.VisitStmt(f->body);

    if (!pass.desc_init_args_.empty()) {
      f = WithAttr(std::move(f), "tma_descriptor_args", pass.desc_init_args_);
      fptr = f.CopyOnWrite();
      fptr->body = DescriptorInitPlacer(&pass.desc_inits_)(fptr->body);
      Array<Stmt> prologue;
      for (const auto &entry : pass.desc_inits_) {
        if (!entry.emitted)
          prologue.push_back(entry.statement);
      }
      if (!prologue.empty()) {
        prologue.push_back(fptr->body);
        fptr->body = SeqStmt(prologue);
      }
    }
    if (!pass.parameter_init_args_.empty()) {
      f = WithAttr(std::move(f), "musa_im2col_parameter_args",
                   pass.parameter_init_args_);
      fptr = f.CopyOnWrite();
      pass.parameter_inits_.push_back(fptr->body);
      fptr->body = SeqStmt(pass.parameter_inits_);
    }
    return f;
  }

private:
  Stmt VisitStmt_(const AttrStmtNode *op) final {
    bool is_thread_extent = op->attr_key == tirx::attr::thread_extent;
    const auto *iter_var = op->node.as<IterVarNode>();
    bool is_thread_idx_x =
        iter_var != nullptr && iter_var->thread_tag == "threadIdx.x";
    if (!is_thread_extent || !is_thread_idx_x) {
      return StmtExprMutator::VisitStmt_(op);
    }

    AttrStmt result = Downcast<AttrStmt>(StmtExprMutator::VisitStmt_(op));
    if (!enable_prefetch_ || prefetch_calls_.empty()) {
      return result;
    }

    Array<Stmt> body;
    Stmt prefetch = prefetch_calls_.size() == 1
                        ? prefetch_calls_[0]
                        : Stmt(SeqStmt(prefetch_calls_));
    body.push_back(
        IfThenElse(Call(DataType::Bool(), Op::Get("tl.tl_shuffle_elect"), {32}),
                   prefetch));
    body.push_back(result->body);
    result.CopyOnWrite()->body = SeqStmt(body);
    prefetch_calls_.clear();
    return result;
  }

  PrimExpr LowerIm2ColParams(const CallNode *op) {
    ICHECK(op->args.size() == 2U || op->args.size() == 3U);
    Call call = GetRef<Call>(op);
    if (auto found = parameter_map_.find(call); found != parameter_map_.end())
      return found->second;
    for (const auto &value : call->args) {
      ICHECK(SideEffect(value) == CallEffectKind::kPure &&
             !UsesVar(
                 value,
                 [this](const VarNode *var) { return !host_vars_.count(var); }))
          << "MP31 im2col output dimensions and convolution parameters must "
             "depend only on kernel arguments";
    }
    Var parameter("musa_im2col_params_" + std::to_string(parameter_map_.size()),
                  PointerType(PrimType(DataType::Int(32, op->args.size())),
                              "grid_constant"));
    parameter_map_.emplace(call, parameter);
    Array<PrimExpr> init{StringImm("__tvm_musa_im2col_parameter_create"),
                         parameter};
    init.insert(init.end(), op->args.begin(), op->args.end());
    parameter_init_args_.Set(parameter, init);
    parameter_inits_.push_back(
        Bind(parameter, Call(DataType::Handle(), builtin::tvm_stack_alloca(),
                             {StringImm("tvm_ffi_any"), 1})));
    parameter_inits_.push_back(
        Evaluate(Call(DataType::Handle(), builtin::tvm_call_packed(), init)));
    return parameter;
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(Op::Get("tl.musa.make_im2col_params")))
      return LowerIm2ColParams(op);
    if (!op->op.same_as(create_tma_descriptor())) {
      return StmtExprMutator::VisitExpr_(op);
    }

    Call call = GetRef<Call>(op);
    auto it = descriptor_map_.find(call);
    if (it != descriptor_map_.end()) {
      return it->second;
    }

    ICHECK_GE(op->args.size(), 3U);
    const auto *base = op->args[2].as<VarNode>();
    ICHECK(base) << "MP31 TME descriptor global address must be a buffer var";
    Var descriptor(base->name_hint + "_desc",
                   PointerType(TensorMapType(), "grid_constant"));
    descriptor_map_.emplace(call, descriptor);

    Array<PrimExpr> init_args;
    init_args.push_back(StringImm(tvm_musa_tensordesc_create_tiled));
    init_args.push_back(descriptor);
    init_args.insert(init_args.end(), op->args.begin(), op->args.end());
    desc_init_args_.Set(descriptor, init_args);
    Call storage = Call(DataType::Handle(), builtin::tvm_stack_alloca(),
                        {StringImm("tvm_ffi_any"), 16});
    Stmt init =
        SeqStmt({tirx::Bind(descriptor, storage),
                 Evaluate(Call(DataType::Handle(), builtin::tvm_call_packed(),
                               init_args))});
    desc_inits_.push_back({base, init});
    prefetch_calls_.push_back(Evaluate(
        Call(DataType::Handle(), prefetch_tma_descriptor(), {descriptor})));
    return descriptor;
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    Array<Buffer> barrier_buffers;
    for (auto buffer : op->alloc_buffers) {
      if (buffer.scope() == "shared.barrier" ||
          buffer.scope() == "shared.cluster_barrier") {
        barrier_buffers.push_back(buffer);
      }
    }
    if (barrier_buffers.empty()) {
      return StmtExprMutator::VisitStmt_(op);
    }

    Array<Stmt> bindings;
    for (auto buffer : barrier_buffers) {
      ICHECK(buffer->shape.size() == 1);
      auto extent = buffer->shape[0].as<IntImmNode>();
      ICHECK(extent && extent->value > 0 && extent->value <= INT32_MAX)
          << "MP31 barriers require a positive static allocation size";
      Var base(buffer->name + "_barrier_base", DataType::Int(32));
      ICHECK(barrier_base_.emplace(buffer->data.get(), base).second);
      barrier_extent_.emplace(buffer->data.get(), extent->value);
      bindings.push_back(Bind(base, Call(DataType::Int(32), barrier_alloc(),
                                         {Integer(next_barrier_token_++),
                                          Integer(extent->value)})));
    }

    SBlock block = Downcast<SBlock>(StmtExprMutator::VisitStmt_(op));
    auto block_ptr = block.CopyOnWrite();
    Array<Buffer> kept;
    for (auto buffer : block->alloc_buffers) {
      if (barrier_base_.count(buffer->data.get()) == 0) {
        kept.push_back(buffer);
      }
    }
    block_ptr->alloc_buffers = kept;

    // Assign contiguous, non-overlapping hardware ranges after host/device
    // splitting, rather than restarting from 1 in every lexical SBlock.
    Array<Stmt> init = bindings;
    for (auto buffer : barrier_buffers) {
      auto it = barrier_base_.find(buffer->data.get());
      auto ann = block->annotations.Get("barrier_init");
      ICHECK(ann) << "MP31 barrier allocation requires barrier_init metadata";
      auto init_map = ann->as<Map<Var, Array<PrimExpr>>>();
      ICHECK(init_map && init_map.value().count(buffer->data))
          << "MP31 barrier allocation is missing arrival counts";
      auto counts = init_map.value().at(buffer->data);
      ICHECK_EQ(counts.size(), barrier_extent_.at(buffer->data.get()))
          << "MP31 barrier allocation/count size mismatch";
      Optional<Array<PrimExpr>> phases;
      if (auto phase_ann =
              block->annotations.Get(attr::kMusaBarrierInitPhase)) {
        auto phase_map = Downcast<Map<Var, Array<PrimExpr>>>(phase_ann.value());
        if (phase_map.count(buffer->data)) {
          phases = phase_map.at(buffer->data);
          ICHECK_EQ(phases.value().size(), counts.size())
              << "MP31 barrier phase/count size mismatch";
        }
      }
      for (size_t i = 0; i < counts.size(); ++i) {
        const auto *count = counts[i].as<IntImmNode>();
        ICHECK(count && count->value > 0 && count->value <= INT32_MAX)
            << "MP31 barrier arrival counts must be positive int32 constants";
        Array<PrimExpr> args = {it->second + Integer(static_cast<int>(i)),
                                counts[i]};
        if (phases.defined()) {
          const auto *phase = phases.value()[i].as<IntImmNode>();
          ICHECK(phase && (phase->value == 0 || phase->value == 1))
              << "MP31 initial barrier phase must be 0 or 1";
          args.push_back(phases.value()[i]);
        }
        init.push_back(
            Evaluate(Call(DataType::Handle(),
                          builtin::ptx_init_barrier_thread_count(), args)));
      }
    }
    // Match CUDA LowerSharedBarrier: no TME transaction may observe the
    // barrier before its leader-thread initialization is visible CTA-wide.
    init.push_back(
        Evaluate(Call(DataType::Handle(), builtin::tvm_storage_sync(),
                      {StringImm("shared")})));
    block_ptr->body = SeqStmt({SeqStmt(init), block->body});
    return block;
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto it = barrier_base_.find(op->buffer->data.get());
    if (it == barrier_base_.end()) {
      return StmtExprMutator::VisitExpr_(op);
    }
    ICHECK_EQ(op->indices.size(), 1U);
    PrimExpr index = op->indices[0];
    if (const auto *constant = index.as<IntImmNode>()) {
      ICHECK(constant->value >= 0 &&
             constant->value < barrier_extent_.at(op->buffer->data.get()))
          << "MP31 barrier index out of range";
    }
    return it->second + index;
  }

  std::unordered_map<Call, Var, StructuralHash, tirx::ExprDeepEqual>
      descriptor_map_;
  Map<Var, Array<PrimExpr>> desc_init_args_;
  std::vector<DescriptorInit> desc_inits_;
  std::unordered_map<const VarNode *, PrimExpr> barrier_base_;
  std::unordered_map<const VarNode *, int64_t> barrier_extent_;
  int next_barrier_token_{0};
  Array<Stmt> prefetch_calls_;
  bool enable_prefetch_{false};
  std::unordered_set<const VarNode *> host_vars_;
  std::unordered_map<Call, Var, StructuralHash, tirx::ExprDeepEqual>
      parameter_map_;
  Map<Var, Array<PrimExpr>> parameter_init_args_;
  Array<Stmt> parameter_inits_;
};

namespace transform {
using namespace tirx::transform;

tvm::transform::Pass LowerTMEIntrin() {
  auto pass_func = [=](PrimFunc f, const IRModule &, PassContext ctx) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined() || !TargetIsMP31(target.value())) {
      return f;
    }
    bool enable_prefetch =
        ctx->GetConfig<Bool>(kEnableMusaTmaPrefetch, Bool(false)).value();
    return LowerTMEIntrinPass::Substitute(std::move(f), enable_prefetch);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.musa.LowerTMEIntrin", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.musa.transform.LowerTMEIntrin", LowerTMEIntrin);
}

} // namespace transform
} // namespace musa
} // namespace tl
} // namespace tvm
