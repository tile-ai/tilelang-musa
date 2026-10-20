/*!
 * \file tl/musa/op/finalize_reducer.cc
 * \brief MUSA implementation for tl.finalize_reducer AllReduce lowering.
 */

#include "backend/common/op/finalize_reducer.h"

#include "musa/op/reduce_sync.h"
#include "musa/target_utils.h"

#include <sstream>

namespace tvm {
namespace tl {

using namespace tirx;

namespace musa {

// Cover every physical accumulator chunk, not only its first `batch` values.
// Sequential chunks reuse workspace and the operation's two barrier phases.
class FinalizeBatchRewriter : public StmtExprMutator {
public:
  FinalizeBatchRewriter(Buffer buffer, int batch, int chunks)
      : buffer_(std::move(buffer)), batch_(batch), chunks_(chunks) {}

private:
  Stmt VisitStmt_(const EvaluateNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (!call || !call->op.same_as(builtin::call_extern()) ||
        call->args.empty()) {
      return StmtExprMutator::VisitStmt_(op);
    }
    const auto *symbol = call->args[0].as<StringImmNode>();
    if (!symbol || symbol->value.find("tl::AllReduce<") != 0 ||
        symbol->value.find("::run_batch") == std::string::npos) {
      return StmtExprMutator::VisitStmt_(op);
    }
    Var chunk("musa_finalize_chunk");
    auto arguments = call->args;
    arguments.Set(1, buffer_.access_ptr(3, DataType::Handle(), 1,
                                        chunk * batch_, Integer(batch_)));
    return For(chunk, 0, chunks_, ForKind::kUnrolled,
               Evaluate(Call(call->dtype, call->op, arguments)));
  }

  Buffer buffer_;
  int batch_, chunks_;
};

struct FinalizeReducer : backend::FinalizeReducerLowerer<FinalizeReducer> {
  static Stmt Lower(const FinalizeReducerOpNode &op, const LowerArgs &args,
                    arith::Analyzer *analyzer) {
    Stmt body = backend::FinalizeReducerLowerer<FinalizeReducer>::Lower(
        op, args, analyzer);
    if (op.batch > 1) {
      auto layout = args.layout_map.at(op.reducer).as<Fragment>().value();
      int64_t elements = 1;
      for (const PrimExpr &extent : layout->OutputShape()) {
        const auto *n = extent.as<IntImmNode>();
        ICHECK(n);
        elements *= n->value;
      }
      if (elements > op.batch) {
        body = FinalizeBatchRewriter(args.buffer_remap.at(op.reducer), op.batch,
                                     elements / op.batch)(body);
      }
    }
    return WithReduceSync(body, args);
  }

  static int WarpSize(Target target) { return TargetMUSAGetWarpSize(target); }

  static std::string MakeBatchAllReduce(std::string reducer,
                                        int reducing_threads, int scale,
                                        PrimExpr thread_offset, PrimExpr,
                                        int batch, int workspace_stride,
                                        Target target) {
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
                                         PrimExpr thread_offset, PrimExpr,
                                         Target target) {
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

bool MatchMUSAFinalizeReducerTarget(Target target) {
  return TargetIsMUSA(target);
}

bool RegisterMUSAFinalizeReducer() {
  RegisterFinalizeReducerImpl(FinalizeReducerImpl{
      "musa.FinalizeReducer",
      MatchMUSAFinalizeReducerTarget,
      musa::FinalizeReducer::Lower,
  });
  return true;
}

const bool musa_finalize_reducer_registered = RegisterMUSAFinalizeReducer();

} // namespace

} // namespace tl
} // namespace tvm
