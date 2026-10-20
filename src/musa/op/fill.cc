/*!
 * \file tl/musa/op/fill.cc
 * \brief MUSA implementation registration for tl.fill lowering.
 */

#include "backend/common/op/fill.h"

#include "backend/common/target_utils.h"

namespace tvm {
namespace tl {

namespace {

bool MatchMUSAFillTarget(Target target) { return TargetIsMUSA(target); }

Stmt LowerMUSAFill(const FillNode &op, const LowerArgs &args,
                   arith::Analyzer *analyzer) {
  bool full_fragment =
      IsFragmentBuffer(op.dst) && op.region.size() == op.dst->shape.size();
  for (size_t i = 0; full_fragment && i < op.region.size(); ++i) {
    full_fragment =
        analyzer->CanProveEqual(op.region[i]->min, 0) &&
        analyzer->CanProveEqual(op.region[i]->extent, op.dst->shape[i]);
  }
  if (!full_fragment) {
    return backend::Fill::Lower(op, args, analyzer);
  }
  // A full fragment fill initializes this thread's entire physical register
  // allocation. A cooperative logical-loop predicate may exclude active
  // threads when the participant range has a nonzero base; it must not leave
  // their local accumulators uninitialized. Partial regions retain the normal
  // layout-aware path and must not overwrite unrelated logical elements.
  Buffer physical = args.buffer_remap.at(op.dst);
  ffi::Array<PrimExpr> indices;
  ffi::Array<Var> variables;
  for (size_t i = 0; i < physical->shape.size(); ++i) {
    Var index("musa_fill_" + std::to_string(i));
    variables.push_back(index);
    indices.push_back(index);
  }
  Stmt body = BufferStore(physical, op.value, indices);
  for (int i = static_cast<int>(variables.size()) - 1; i >= 0; --i) {
    body = For(variables[i], 0, physical->shape[i], ForKind::kParallel, body);
  }
  if (variables.empty()) {
    return body;
  }
  return PragmaUnrollLoop(
      VectorizeLoop(Downcast<For>(body), analyzer, args.layout_map));
}

bool RegisterMUSAFill() {
  RegisterFillImpl(FillImpl{
      "musa.Fill",
      MatchMUSAFillTarget,
      LowerMUSAFill,
  });
  return true;
}

const bool musa_fill_registered = RegisterMUSAFill();

} // namespace

} // namespace tl
} // namespace tvm
