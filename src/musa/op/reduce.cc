/*!
 * \file tl/musa/op/reduce.cc
 * \brief MUSA implementation for tl.reduce AllReduce lowering.
 */

#include "backend/common/op/reduce.h"

#include "backend/common/target_utils.h"
#include "musa/op/reduce_burst.h"
#include "musa/op/reduce_sync.h"

#include <tvm/tirx/stmt_functor.h>

#include <sstream>

TVM_REGISTER_PASS_CONFIG_OPTION("tl.enable_reduce_burst", tvm::Bool);

namespace tvm {
namespace tl {

using namespace tirx;

namespace musa {

// Reuse common reduce layout/workspace/synchronization without constructing
// its NaN intrinsics, which are currently owned by CUDA. Only rewrite the
// statements of the NaN-enabled MUSA tile op, not arbitrary user IR.
class NanReduceRewriter : public StmtExprMutator {
  PrimExpr VisitExpr_(const MaxNode *op) final {
    PrimExpr a = VisitExpr(op->a), b = VisitExpr(op->b);
    if (op->dtype.is_float16() || op->dtype.is_bfloat16()) {
      return Call(op->dtype, builtin::call_pure_extern(),
                  {StringImm("tl::max_nan"), a, b});
    }
    return Max(a, b);
  }

  PrimExpr VisitExpr_(const MinNode *op) final {
    PrimExpr a = VisitExpr(op->a), b = VisitExpr(op->b);
    if (op->dtype.is_float16() || op->dtype.is_bfloat16()) {
      return Call(op->dtype, builtin::call_pure_extern(),
                  {StringImm("tl::min_nan"), a, b});
    }
    return Min(a, b);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    PrimExpr result = StmtExprMutator::VisitExpr_(op);
    const auto *call = result.as<CallNode>();
    if (call->op.same_as(tl::max2()) || call->op.same_as(tl::min2())) {
      return Call(call->dtype, builtin::call_pure_extern(),
                  {StringImm(call->op.same_as(tl::max2())
                                 ? "tl::max2_nan"
                                 : "tl::min2_nan"),
                   call->args[0], call->args[1]});
    }
    if (!call->op.same_as(builtin::call_extern()) || call->args.empty()) {
      return result;
    }
    const auto *symbol = call->args[0].as<StringImmNode>();
    if (!symbol) {
      return result;
    }
    // AllReduce's template callee is a string in the shared lowerer. Change
    // only its reducer type, retaining all thread/barrier/batch arguments.
    std::string name = symbol->value;
    for (const char *reducer : {"MaxOp", "MinOp"}) {
      for (const char *suffix : {"", "_fp16x2", "_bf16x2"}) {
        std::string prefix = std::string("tl::AllReduce<tl::") + reducer;
        if (name.rfind(prefix + suffix + ",", 0) == 0) {
          name.insert(prefix.size(), "Nan");
          auto args = call->args;
          args.Set(0, StringImm(name));
          return Call(call->dtype, call->op, args, call->annotations, call->span);
        }
      }
    }
    return result;
  }
};

void CheckAllReduceScope(int reducing_threads, PrimExpr all_threads,
                         Target target) {
  if (reducing_threads <= 32) {
    return;
  }
  const int64_t *all_threads_value = as_const_int(all_threads);
  ICHECK(all_threads_value != nullptr)
      << "MUSA tl.reduce requires a compile-time "
         "constant thread extent.";
  if (!TargetIsMP31(target)) {
    ICHECK_EQ(reducing_threads, *all_threads_value)
        << "MUSA SyncThreadsBarrier requires a full-block reduction";
    return;
  }
  ICHECK_LE(reducing_threads, *all_threads_value);
  ICHECK_EQ(*all_threads_value % reducing_threads, 0)
      << "MUSA AllReduce requires complete concurrent reduction groups";
}

struct Reduce : backend::ReduceLowerer<Reduce> {
  static Stmt LowerLocalScalar(const ReduceOpNode &op,
                               const LowerArgs &lower_args) {
    // The common scalar local lowerer constructs SeqStmt({loop}) when
    // clear=false, which TIR rejects. Retain the scalar fallback for this
    // case; clear=true uses the common packed local lowerer.
    ICHECK_EQ(op.batch, 1)
        << "ReduceOp: local reduction does not support batch";
    ICHECK_EQ(op.src->dtype, op.dst->dtype)
        << "ReduceOp: local reduction requires matching src and dst dtypes";
    const int src_dim = op.src->shape.size(), dst_dim = op.dst->shape.size();
    ICHECK(op.dim >= 0 && op.dim < src_dim);
    ICHECK(dst_dim == src_dim - 1 || dst_dim == src_dim);
    auto remap = [&](const Buffer &buffer) {
      auto it = lower_args.buffer_remap.find(buffer);
      return it == lower_args.buffer_remap.end() ? buffer : (*it).second;
    };
    Buffer src = remap(op.src), dst = remap(op.dst);
    Array<Var> dst_vars;
    Array<PrimExpr> dst_indices, src_indices;
    for (int i = 0; i < dst_dim; ++i) {
      Var var("i" + std::to_string(i));
      dst_vars.push_back(var);
      dst_indices.push_back(var);
    }
    Var rv("rv");
    for (int i = 0; i < src_dim; ++i) {
      if (i == op.dim) {
        src_indices.push_back(rv);
      } else {
        src_indices.push_back(
            dst_vars[dst_dim == src_dim || i < op.dim ? i : i - 1]);
      }
    }
    Array<Stmt> statements;
    if (op.clear) {
      statements.push_back(
          BufferStore(dst, backend::reduce::MakeInitValue(op), dst_indices));
    }
    Stmt update = BufferStore(
        dst,
        backend::reduce::MakeReduce(op, 1, BufferLoad(dst, dst_indices),
                                    BufferLoad(src, src_indices)),
        dst_indices);
    statements.push_back(For(rv, 0, op.src->shape[op.dim], ForKind::kUnrolled,
                             update, std::nullopt));
    Stmt body = SeqStmt::Flatten(statements);
    for (int i = dst_dim - 1; i >= 0; --i) {
      body = For(dst_vars[i], 0, op.dst->shape[i], ForKind::kUnrolled, body,
                 std::nullopt);
    }
    return body;
  }

  static Stmt Lower(const ReduceOpNode &op, const LowerArgs &lower_args,
                    arith::Analyzer *analyzer) {
    auto scoped = ScopedReduceArgs(op, lower_args, analyzer);
    if (!op.nan_propagate ||
        !(op.type->IsMax() || op.type->IsMin() || op.type->IsAbsMax())) {
      if (!op.clear && IsLocalBuffer(op.src) &&
          IsLocalBuffer(op.dst, /*allow_var=*/true)) {
        return LowerLocalScalar(op, lower_args);
      }
      return WithReduceSync(
          WithReduceBurst(
              backend::ReduceLowerer<Reduce>::Lower(op, scoped, analyzer), op,
              scoped, analyzer),
          scoped);
    }
    auto ordinary = make_object<ReduceOpNode>(op);
    ordinary->nan_propagate = false;
    if (!op.clear && IsLocalBuffer(op.src) &&
        IsLocalBuffer(op.dst, /*allow_var=*/true)) {
      return NanReduceRewriter()(LowerLocalScalar(*ordinary, lower_args));
    }
    return WithReduceSync(
        NanReduceRewriter()(
            backend::ReduceLowerer<Reduce>::Lower(*ordinary, scoped, analyzer)),
        scoped);
  }

  static bool AllReduceNeedsWorkspace(int reducing_threads, int, Target) {
    return reducing_threads > 32;
  }

  static bool SupportsFp16Bf16NanReduce(Target) { return true; }

  static int GetPreferredVectorizedSize(const ReduceOpNode &op, Target) {
    return backend::reduce::GetPreferredVectorizedSize(op.dst->dtype);
  }

  static std::string MakeBatchAllReduce(std::string reducer,
                                        int reducing_threads, int scale,
                                        PrimExpr thread_offset,
                                        PrimExpr all_threads, int batch,
                                        int workspace_stride, Target target) {
    CheckAllReduceScope(reducing_threads, all_threads, target);
    std::stringstream ss;
    ss << "tl::AllReduce<" << reducer << ", " << reducing_threads << ", "
       << scale << ", " << thread_offset << ", "
       << (TargetIsMP31(target) && reducing_threads > 32
               ? "tl::ReduceBarrier"
               : "tl::SyncThreadsBarrier")
       << ", " << batch << ", " << workspace_stride << ">::run_batch";
    return ss.str();
  }

  static std::string MakeScalarAllReduce(std::string reducer,
                                         int reducing_threads, int scale,
                                         PrimExpr thread_offset,
                                         PrimExpr all_threads, Target target) {
    CheckAllReduceScope(reducing_threads, all_threads, target);
    std::stringstream ss;
    ss << "tl::AllReduce<" << reducer << ", " << reducing_threads << ", "
       << scale << ", " << thread_offset;
    if (TargetIsMP31(target) && reducing_threads > 32) {
      ss << ", tl::ReduceBarrier";
    }
    ss << ">::run";
    return ss.str();
  }
};

} // namespace musa

namespace {

bool MatchMUSAReduceTarget(Target target) { return TargetIsMUSA(target); }

bool RegisterMUSAReduce() {
  RegisterReduceImpl(ReduceImpl{
      "musa.Reduce",
      MatchMUSAReduceTarget,
      musa::Reduce::Lower,
  });
  return true;
}

const bool musa_reduce_registered = RegisterMUSAReduce();

} // namespace

} // namespace tl
} // namespace tvm
