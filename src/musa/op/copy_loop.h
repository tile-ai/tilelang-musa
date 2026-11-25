/* MUSA SIMT copy loops and optional generated-boundary predication. */
#pragma once

#include "musa/target_utils.h"
#include "op/copy.h"
#include "op/utils.h"
#include "transform/common/loop_fusion_utils.h"
#include "transform/loop_partition.h"
#include "transform/loop_vectorize.h"

#include <tvm/ir/transform.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/stmt_functor.h>

#include <unordered_set>

namespace tvm {
namespace tl {
namespace musa {
using namespace tirx;

inline bool DisableSafeCopyPredication() {
  return tvm::transform::PassContext::Current()
      ->GetConfig<Bool>("tl.disable_safe_copy_predication", Bool(false))
      .value();
}

// Apply only to a freshly generated CopyNode::MakeSIMTLoop, before thread
// partitioning. Do not remove user conditionals in indices, outer control
// flow, or the padding/replication guards added by LowerParallelLoop.
class CopyPredicationOmitter : public StmtMutator {
private:
  Stmt VisitStmt_(const IfThenElseNode *op) final {
    return VisitStmt(op->then_case);
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    BufferStore store = GetRef<BufferStore>(op);
    if (const auto *select = op->value.as<CallNode>()) {
      if (select->op.same_as(builtin::if_then_else())) {
        store.CopyOnWrite()->value = select->args[1];
      }
    }
    return store;
  }
};

inline For MakeSIMTCopyLoop(const CopyNode &op, arith::Analyzer *analyzer) {
  For loop = op.MakeSIMTLoop(analyzer);
  return DisableSafeCopyPredication()
             ? Downcast<For>(CopyPredicationOmitter()(loop))
             : loop;
}

inline Stmt LowerSIMTCopyLoop(const CopyNode &op, const LowerArgs &args,
                              arith::Analyzer *analyzer, For loop) {
  auto fused = Downcast<For>(ParallelLoopFuser::Fuse(loop));
  if (IsLocalBuffer(op.src) || IsLocalBuffer(op.dst)) {
    if (IsLocalBuffer(op.src) && !IsLocalBuffer(op.dst)) {
      std::unordered_set<const VarNode *> thread_vars;
      UsesVar(args.thread_index, [&](const VarNode *v) {
        thread_vars.insert(v);
        return false;
      });
      bool distinct = false;
      for (const auto &range : op.dst_range) {
        if (UsesVar(range->min, [&](const VarNode *v) {
              return thread_vars.count(v) != 0;
            })) {
          distinct = true;
          break;
        }
      }
      if (!distinct) {
        DLOG(WARNING) << "Copy from local buffer `" << op.src->name << "` to "
                      << op.dst.scope() << " buffer `" << op.dst->name
                      << "` may cause conflicted write.";
      }
    }
    return VectorizeLoop(fused, args.layout_map);
  }
  auto parallel = ParallelOp(fused);
  for (auto level :
       {InferLevel::kCommon, InferLevel::kStrict, InferLevel::kFree}) {
    parallel->InferLayout({args.target,
                           args.thread_bounds,
                           args.layout_map,
                           analyzer,
                           args.buffer_remap,
                           {}},
                          level);
  }
  return LowerParallelLoop(
      parallel->GetRoot(), parallel->GetLoopLayout(), args.thread_index,
      analyzer, args.layout_map, parallel->GetPredicate(args.thread_index),
      /*parallel_loop=*/true, parallel->LoopLayoutRequiresPaddingGuard());
}

// Apply only inside the freshly lowered copy, never to user-authored loops.
// Fully expanding hundreds of fragment stores can exhaust MCC's SH registers
// or miscompile spilled accumulators. Keep that copy as a counted loop while
// retaining the existing indexing, predicates and vectorization.
class GeneratedCopyUnrollLimiter : public StmtMutator {
private:
  Stmt VisitStmt_(const ForNode *op) final {
    For loop = Downcast<For>(StmtMutator::VisitStmt_(op));
    const auto *extent = loop->extent.as<IntImmNode>();
    if (loop->kind == ForKind::kUnrolled && extent && extent->value >= 256) {
      auto *node = loop.CopyOnWrite();
      node->annotations.Set("pragma_unroll_factor", Integer(1));
      node->annotations.Set(tirx::attr::pragma_unroll_explicit, Bool(false));
    }
    return loop;
  }
};

inline Stmt LowerSyncCopy(const CopyNode &op, const LowerArgs &args,
                          arith::Analyzer *analyzer) {
  Stmt lowered = DisableSafeCopyPredication()
                     ? LowerSIMTCopyLoop(op, args, analyzer,
                                         MakeSIMTCopyLoop(op, analyzer))
                     : LowerNormalCopy(op, args, analyzer);
  if (TargetIsMP31(args.target) && IsFragmentBuffer(op.src) &&
      IsGlobalBuffer(op.dst)) {
    return GeneratedCopyUnrollLimiter()(lowered);
  }
  return lowered;
}

} // namespace musa
} // namespace tl
} // namespace tvm
