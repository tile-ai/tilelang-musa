/*!
 * \file musa/transform/lower_lsu_cache_hint.cc
 * \brief Preserve LSU policies while reusing normal memory legalization.
 */
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/op_attr_types.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "musa/op/builtin.h"

namespace tvm {
namespace tl {
namespace musa {
using namespace tirx;
using namespace ffi;
namespace {
constexpr const char *kHintAttr = "musa.lsu_cache_hint";
constexpr const char *kStoreAttr = "musa.lsu_store_cache_hint";
constexpr int kPolicyCount = 96;

int EncodeHints(const CallNode *call, size_t start) {
  ICHECK(call->args.size() == start + 4 ||
         (start == 2 && call->args.size() == start + 5));
  int encoded = 0;
  const int sizes[] = {6, 4, 2, 2};
  for (int i = 0; i < 4; ++i) {
    const auto *imm = call->args[start + i].as<IntImmNode>();
    ICHECK(imm && imm->value >= 0 && imm->value < sizes[i])
        << "LSU cache hints must be valid integer immediates";
    encoded = encoded * sizes[i] + imm->value;
  }
  return encoded;
}

Array<PrimExpr> DecodeHints(int encoded) {
  return {Integer(encoded / 16 % 6), Integer(encoded / 4 % 4),
          Integer(encoded / 2 % 2), Integer(encoded % 2)};
}

const Array<Op> &LoadMarkers() {
  // A marker's single argument remains a real BufferLoad. The normal planner,
  // safe-memory pass, layout analysis and vectorizer can inspect it, while the
  // four immediate policies cannot be broadcast or lost with Call annotations.
  static const Array<Op> markers = [] {
    Array<Op> result;
    for (int i = 0; i < 2 * kPolicyCount; ++i) {
      std::string name = "tl.musa.lsu_load_marker_" + std::to_string(i);
      auto &reg = OpRegEntry::RegisterOrGet(name).set_name();
      reg.set_num_inputs(1)
          .set_attr<TScriptPrinterName>(
              "TScriptPrinterName", "musa_lsu_load_marker_" + std::to_string(i))
          .set_attr<Integer>(kHintAttr, Integer(i))
          .set_attr<TVectorizable>("TVectorizable", i < kPolicyCount)
          .set_attr<TCallEffectKind>("TCallEffectKind",
                                     Integer(i < kPolicyCount
                                                 ? CallEffectKind::kReadState
                                                 : CallEffectKind::kOpaque));
      result.push_back(Op::Get(name));
    }
    return result;
  }();
  return markers;
}

class PrepareLSU : public StmtExprMutator {
  PrimExpr VisitExpr_(const CallNode *op) final {
    PrimExpr expr = StmtExprMutator::VisitExpr_(op);
    auto *call = expr.as<CallNode>();
    if (call->op.same_as(lsu_ld_cache_hint()) ||
        call->op.same_as(lsu_ld_volatile_cache_hint())) {
      int hints = EncodeHints(call, 1);
      if (call->args[0].as<BufferLoadNode>()) {
        if (call->op.same_as(lsu_ld_volatile_cache_hint()))
          hints += kPolicyCount;
        return Call(call->dtype, LoadMarkers()[hints], {call->args[0]});
      }
      ICHECK(call->args[0].dtype().is_handle());
    }
    return expr;
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    auto *call = op->value.as<CallNode>();
    if (!call || !call->op.same_as(lsu_st_cache_hint())) {
      return StmtExprMutator::VisitStmt_(op);
    }
    int hints = EncodeHints(call, 2);
    const auto *dst = call->args[0].as<BufferLoadNode>();
    if (!dst) {
      ICHECK(call->args[0].dtype().is_handle());
      return StmtExprMutator::VisitStmt_(op);
    }
    PrimExpr value = VisitExpr(call->args[1]);
    Var bound_value("lsu_store_value", value.dtype());
    bool predicated = call->args.size() == 7;
    auto store = BufferStore(dst->buffer, predicated ? bound_value : value,
                             dst->indices, dst->predicate);
    // Preserve a real write until memory analysis and vectorization finish.
    Stmt body = AttrStmt(dst->buffer->data, kStoreAttr, Integer(hints), store);
    if (predicated) {
      body = IfThenElse(VisitExpr(call->args[6]), body);
      // Arguments (including volatile loads) are evaluated even when the
      // store predicate is false, just like the fixed-width SDK wrappers.
      body = SeqStmt({Bind(bound_value, value), body});
    }
    return body;
  }
};

PrimExpr LaneIndex(PrimExpr index, int lane) {
  if (const auto *ramp = index.as<RampNode>()) {
    return ramp->base + ramp->stride * Integer(lane);
  }
  if (index.dtype().lanes() > 1)
    return Shuffle::ExtractElement(index, lane);
  return index;
}

PrimExpr AccessPtr(const Buffer &buffer, PrimExpr index, int lanes, int mask) {
  // Use scalar element units even for vector-element views. Otherwise the
  // target access_ptr lowering creates a Ramp inside address_of and would
  // pass a vector index to pointer arithmetic.
  PrimExpr offset =
      (index + buffer->elem_offset) * Integer(buffer->dtype.lanes());
  return Call(DataType::Handle(), builtin::tvm_access_ptr(),
              {TypeAnnotation(buffer->dtype.element_of()), buffer->data, offset,
               Integer(lanes), Integer(mask)});
}

// Late scalarization is also needed for explicit gather/scatter vectors. The
// normal planner already rejects unaligned/noncontiguous automatic widening.
bool IsContiguous(PrimExpr index) {
  if (index.dtype().lanes() == 1)
    return true;
  const auto *ramp = index.as<RampNode>();
  return ramp && is_one(ramp->stride);
}

class LoadPayloadLowerer : public ExprMutator {
public:
  explicit LoadPayloadLowerer(int hints) : hints_(hints) {}

private:
  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    ICHECK_EQ(op->indices.size(), 1U) << "LSU access must be flattened";
    PrimExpr index = op->indices[0];
    if (!IsContiguous(index) || op->predicate.defined()) {
      Array<PrimExpr> values;
      int index_lanes = index.dtype().lanes();
      for (int lane = 0; lane < index_lanes; ++lane) {
        PrimExpr value =
            Emit(op->buffer, LaneIndex(index, lane), op->buffer->dtype);
        if (op->predicate.defined()) {
          PrimExpr pred = LaneIndex(op->predicate.value(), lane);
          ICHECK_EQ(pred.dtype().lanes(), 1)
              << "LSU element predicates must be scalar";
          value = if_then_else(pred, value, make_zero(value.dtype()));
        }
        values.push_back(value);
      }
      return values.size() == 1 ? values[0] : Shuffle::Concat(values);
    }
    if (const auto *ramp = index.as<RampNode>())
      index = ramp->base;
    return Emit(op->buffer, index, op->dtype);
  }

  PrimExpr Emit(const Buffer &buffer, PrimExpr index, DataType dtype) {
    Array<PrimExpr> args{AccessPtr(buffer, index, dtype.lanes(), /*read=*/1)};
    for (const auto &hint : DecodeHints(hints_))
      args.push_back(hint);
    return Call(dtype,
                hints_ < kPolicyCount ? lsu_ld_cache_hint()
                                      : lsu_ld_volatile_cache_hint(),
                args);
  }
  int hints_;
};

class LowerLSU : public StmtExprMutator {
  PrimExpr VisitExpr_(const CallNode *op) final {
    PrimExpr expr = StmtExprMutator::VisitExpr_(op);
    const auto *call = expr.as<CallNode>();
    auto optional_op = call->op.as<Op>();
    if (optional_op) {
      static auto hint_map = Op::GetAttrMap<Integer>(kHintAttr);
      int hint = hint_map.get(optional_op.value(), Integer(-1))->value;
      if (hint >= 0)
        return LoadPayloadLowerer(hint)(call->args[0]);
    }
    return expr;
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key != kStoreAttr)
      return StmtExprMutator::VisitStmt_(op);
    auto previous_data = store_data_;
    int previous_hints = store_hints_;
    store_data_ = Downcast<Var>(op->node);
    store_hints_ = Downcast<IntImm>(op->value)->value;
    Stmt body = VisitStmt(op->body);
    store_data_ = previous_data;
    store_hints_ = previous_hints;
    return body;
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    Stmt stmt = StmtExprMutator::VisitStmt_(op);
    auto *store = stmt.as<BufferStoreNode>();
    if (!store_data_.defined() || !store->buffer->data.same_as(store_data_))
      return stmt;
    ICHECK_EQ(store->indices.size(), 1U) << "LSU access must be flattened";
    PrimExpr index = store->indices[0];
    if (!IsContiguous(index) || store->predicate.defined()) {
      Var value_var("lsu_scatter_value", store->value.dtype());
      Array<Stmt> stores{Bind(value_var, store->value)};
      int element_lanes = store->buffer->dtype.lanes();
      for (int lane = 0; lane < index.dtype().lanes(); ++lane) {
        Array<PrimExpr> indices;
        for (int j = 0; j < element_lanes; ++j)
          indices.push_back(Integer(lane * element_lanes + j));
        PrimExpr value = store->value.dtype().lanes() == element_lanes
                             ? PrimExpr(value_var)
                             : Shuffle({value_var}, indices);
        Stmt scalar = Emit(store->buffer, LaneIndex(index, lane), value);
        if (store->predicate.defined()) {
          PrimExpr pred = LaneIndex(store->predicate.value(), lane);
          ICHECK_EQ(pred.dtype().lanes(), 1);
          scalar = IfThenElse(pred, scalar);
        }
        stores.push_back(scalar);
      }
      return SeqStmt::Flatten(stores);
    }
    if (const auto *ramp = index.as<RampNode>())
      index = ramp->base;
    return Emit(store->buffer, index, store->value);
  }

  Stmt Emit(const Buffer &buffer, PrimExpr index, PrimExpr value) {
    Array<PrimExpr> args{
        AccessPtr(buffer, index, value.dtype().lanes(), /*write=*/2), value};
    for (const auto &hint : DecodeHints(store_hints_))
      args.push_back(hint);
    return Evaluate(Call(DataType::Handle(), lsu_st_cache_hint(), args));
  }
  Var store_data_;
  int store_hints_ = 0;
};
} // namespace

tvm::transform::Pass PrepareLSUCacheHint() {
  auto transform = [](PrimFunc func, const IRModule &,
                      const tvm::transform::PassContext &) {
    func.CopyOnWrite()->body = PrepareLSU()(func->body);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(transform, 0,
                                             "tl.musa.PrepareLSUCacheHint", {});
}

tvm::transform::Pass LowerLSUCacheHint() {
  auto transform = [](PrimFunc func, const IRModule &,
                      const tvm::transform::PassContext &) {
    func.CopyOnWrite()->body = LowerLSU()(func->body);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(transform, 0,
                                             "tl.musa.LowerLSUCacheHint", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  LoadMarkers();
  tvm::ffi::reflection::GlobalDef()
      .def("tl.musa.transform.PrepareLSUCacheHint", PrepareLSUCacheHint)
      .def("tl.musa.transform.LowerLSUCacheHint", LowerLSUCacheHint);
}
} // namespace musa
} // namespace tl
} // namespace tvm
