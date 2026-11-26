/* Lower explicit MUSA im2col tiles with a synchronous zero-fill fallback. */

#include "musa/op/builtin.h"
#include "musa/op/im2col.h"
#include "musa/target_utils.h"
#include "op/builtin.h"
#include "op/utils.h"

#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <unordered_set>

namespace tvm {
namespace tl {
namespace musa {

using namespace tirx;
using namespace ffi;

namespace {

PrimExpr PackSpatialBytes(const Array<PrimExpr> &values, int missing) {
  PrimExpr result = Integer(0);
  for (size_t axis = 0; axis < 3; ++axis)
    result += (axis < values.size() ? values[axis] : PrimExpr(missing)) *
              Integer(1 << (8 * axis));
  return result;
}

Stmt MakeFallback(const ExplicitIm2ColNode &op) {
  size_t rank = op.dst_region->region.size();
  Var i("im2col_row", DataType::Int(32));
  Var j("im2col_channel", DataType::Int(32));
  Array<Stmt> setup, element;
  auto bind = [](Array<Stmt> *statements, const char *name, PrimExpr value) {
    Var variable(name, value.dtype());
    statements->push_back(Bind(variable, value));
    return PrimExpr(variable);
  };
  Array<PrimExpr> extents;
  for (int axis = 0; axis < op.spatial_rank; ++axis)
    extents.push_back(
        bind(&setup, "im2col_extent", max(op.output_dims[axis], Integer(1))));
  PrimExpr volume = Integer(1), base = op.coord_n;
  PrimExpr valid_dims = const_true();
  for (int axis = op.spatial_rank - 1; axis >= 0; --axis) {
    volume *= extents[axis];
    base = base * extents[axis] + op.coords[axis + 1];
    valid_dims = valid_dims && op.output_dims[axis] > 0;
  }
  volume = bind(&setup, "im2col_volume", volume);
  base = bind(&setup, "im2col_base", base);
  PrimExpr row = bind(&element, "im2col_flat_row", base + i);
  PrimExpr channel = bind(&element, "im2col_flat_channel", op.coords[0] + j);
  PrimExpr remaining =
      bind(&element, "im2col_remaining", floormod(row, volume));
  Array<PrimExpr> indices(op.spatial_rank + 2, Integer(0));
  indices.Set(0, bind(&element, "im2col_batch", floordiv(row, volume)));
  indices.Set(op.spatial_rank + 1, channel);
  PrimExpr valid = valid_dims && i < op.dim_nx && j < op.dim_c && row >= 0 &&
                   row < op.src->shape[0] * volume && channel >= 0 &&
                   channel < op.src->shape.back();
  for (int axis = 0; axis < op.spatial_rank; ++axis) {
    PrimExpr coordinate =
        bind(&element, "im2col_coordinate", floormod(remaining, extents[axis]));
    remaining =
        bind(&element, "im2col_remaining", floordiv(remaining, extents[axis]));
    PrimExpr input = bind(&element, "im2col_input",
                          coordinate * op.strides[axis] +
                              op.kernel_positions[axis] * op.dilations[axis] -
                              op.paddings[axis]);
    int physical_axis = op.spatial_rank - axis;
    indices.Set(physical_axis, input);
    valid = valid && input >= 0 && input < op.src->shape[physical_axis];
  }
  Array<PrimExpr> destination;
  for (size_t axis = 0; axis < rank; ++axis) {
    PrimExpr index = op.dst_region->region[axis]->min;
    if (axis == rank - 2)
      index += i;
    if (axis == rank - 1)
      index += j;
    destination.push_back(index);
  }
  element.push_back(IfThenElse(
      valid, BufferStore(op.dst, BufferLoad(op.src, indices), destination),
      BufferStore(op.dst, make_zero(op.dst->dtype), destination)));
  Stmt body = For(j, 0, op.dst_region->region[rank - 1]->extent,
                  ForKind::kSerial, SeqStmt::Flatten(element));
  body = For(i, 0, op.dst_region->region[rank - 2]->extent, ForKind::kSerial,
             body);
  // SDK has no public wrapper for waiting on outstanding shared LSU stores.
  // Finish stores before the leader publishes the caller's ready barrier.
  setup.push_back(body);
  setup.push_back(Evaluate(Call(DataType::Void(), builtin::call_extern(),
                                {StringImm("__musa_lma_wait")})));
  return SeqStmt::Flatten(setup);
}

int CachePolicy(const ExplicitIm2ColNode &op, const char *name) {
  auto value = op.annotations.Get(name);
  if (!value)
    return 2;
  const auto *policy = value->as<IntImmNode>();
  ICHECK(policy && policy->value >= 0 && policy->value <= 3)
      << "MP31 im2col cache policy must be an integer encoding 0--3";
  return static_cast<int>(policy->value);
}

} // namespace

Stmt LowerExplicitIm2Col(const ExplicitIm2ColNode &op, const LowerArgs &args,
                         arith::Analyzer *analyzer) {
  ICHECK(TargetIsMP31(args.target)) << "Explicit MUSA im2col requires MP31";
  ICHECK_EQ(op.src.scope(), "global");
  ICHECK(op.dst.scope() == "shared" || op.dst.scope() == "shared.dyn");
  ICHECK_EQ(op.src->dtype, op.dst->dtype);
  ICHECK_EQ(op.src->shape.size(), op.spatial_rank + 2U);
  ICHECK_GE(op.dst_region->region.size(), 2U);
  for (size_t axis = 0; axis + 2 < op.dst_region->region.size(); ++axis)
    ICHECK(analyzer->CanProveEqual(op.dst_region->region[axis]->extent, 1))
        << "Explicit im2col destination must select a single 2D tile";
  for (size_t axis = 0; axis < op.src->shape.size(); ++axis)
    ICHECK(analyzer->CanProveEqual(op.src_region->region[axis]->min, 0) &&
           analyzer->CanProveEqual(op.src_region->region[axis]->extent,
                                   op.src->shape[axis]))
        << "Explicit im2col expects a complete input tensor, not a sliced ROI";

  // Reject lane-dependent metadata before constructing fallback arithmetic.
  // LowerTME also validates all other host variables before hoisting vectors.
  std::unordered_set<const VarNode *> thread_vars;
  UsesVar(args.thread_index, [&](const VarNode *var) {
    thread_vars.insert(var);
    return false;
  });
  for (const auto *values :
       {&op.output_dims, &op.strides, &op.dilations, &op.paddings})
    for (const auto &value : *values)
      ICHECK(!UsesVar(
          value, [&](const VarNode *var) { return thread_vars.count(var); }))
          << "MP31 im2col output dimensions and convolution parameters must "
             "depend only on kernel arguments";

  auto user_barrier = op.annotations.Get("barrier");
  PrimExpr barrier;
  if (user_barrier) {
    barrier = Downcast<PrimExpr>(user_barrier.value());
  } else {
    ICHECK(args.alloc_mbarrier && args.mbarrier_buffer);
    int slot = args.alloc_mbarrier(1, "musa_im2col");
    ICHECK(args.mbarrier_buffer->defined());
    barrier = BufferLoad(args.mbarrier_buffer->value(), {Integer(slot)});
  }
  auto transfers = PlanExplicitIm2ColTransfers(op, args, analyzer);
  auto emit_loads = [&](PrimExpr handle) {
    Array<Stmt> loads;
    for (const auto &part : transfers) {
      Array<PrimExpr> values{part.descriptor, handle, part.shared_ptr};
      for (size_t axis = 0; axis < op.coords.size(); ++axis)
        values.push_back(op.coords[axis] +
                         (axis == 0 ? part.channel_offset : PrimExpr(0)));
      values.push_back(op.coord_n);
      values.push_back(part.channel_extent);
      values.push_back(op.dim_nx);
      for (auto value : op.kernel_positions)
        values.push_back(value);
      // MTCC requires output/conv vectors to be kernel arguments or
      // constants. LowerTMEIntrin materializes these uniform values on host.
      if (op.spatial_rank == 1)
        values.push_back(op.output_dims[0]);
      else
        values.push_back(Call(DataType::Handle(),
                              Op::Get("tl.musa.make_im2col_params"),
                              op.output_dims));
      values.push_back(Call(
          DataType::Handle(), Op::Get("tl.musa.make_im2col_params"),
          {PackSpatialBytes(op.paddings, 0), PackSpatialBytes(op.strides, 1),
           PackSpatialBytes(op.dilations, 1)}));
      values.push_back(
          Integer(static_cast<int>(part.swizzle.swizzle_granularity)));
      values.push_back(Integer(static_cast<int>(part.swizzle.swizzle_stride)));
      values.push_back(Integer(static_cast<int>(part.swizzle.swizzle_line)));
      values.push_back(Integer(CachePolicy(op, "inner_cache_policy")));
      values.push_back(Integer(CachePolicy(op, "outer_cache_policy")));
      // Reuse the common TME load op so layout remapping preserves its
      // already-physical shared pointer, as for the existing im2col path.
      loads.push_back(
          Evaluate(Call(DataType::Handle(), tma_load_im2col(), values,
                        {{"musa_spatial_rank", Integer(op.spatial_rank)}})));
    }
    return loads.size() == 1 ? loads[0] : Stmt(SeqStmt(loads));
  };
  Stmt fallback = MakeFallback(op), transfer = fallback;
  if (!transfers.empty()) {
    Stmt loads = emit_loads(barrier);
    // MP31 im2col requires an immediate barrier. Match develop's dispatch
    // over the actual allocated stages, before late barrier-ID lowering.
    if (const auto *load = barrier.as<BufferLoadNode>()) {
      if (load->indices.size() == 1 && !load->indices[0].as<IntImmNode>()) {
        const int64_t *stages = as_const_int(load->buffer->shape[0]);
        if (!stages || *stages <= 0 || *stages > 64) {
          transfers.clear();
        } else {
          loads = Evaluate(Integer(0));
          for (int64_t stage = *stages - 1; stage >= 0; --stage)
            loads = IfThenElse(
                load->indices[0] == Integer(stage),
                emit_loads(BufferLoad(load->buffer, {Integer(stage)})), loads);
        }
      }
    }
    if (!transfers.empty()) {
      PrimExpr legal = const_true();
      for (int axis = 0; axis < op.spatial_rank; ++axis)
        legal = legal && op.paddings[axis] >= 0 && op.paddings[axis] < 256 &&
                op.strides[axis] > 0 && op.strides[axis] < 256 &&
                op.dilations[axis] > 0 && op.dilations[axis] < 256 &&
                (op.strides[axis] == 1 || op.dilations[axis] == 1) &&
                // MP31 interprets each kernel-position byte as unsigned.
                // Negative offsets need the logical zero-fill fallback.
                op.kernel_positions[axis] >= 0 &&
                op.kernel_positions[axis] < 256 && op.output_dims[axis] > 0;
      PrimExpr bytes =
          analyzer->Simplify(op.dim_c * op.dim_nx * op.dst->dtype.bytes());
      Stmt issue =
          SeqStmt({Evaluate(Call(DataType::Handle(), mbarrier_expect_tx(),
                                 {barrier, bytes})),
                   loads});
      transfer = IfThenElse(analyzer->Simplify(legal), issue, fallback);
    }
  }
  Array<Stmt> producer{transfer};
  bool emit_arrive = !user_barrier;
  if (auto value = op.annotations.Get("emit_arrive"))
    emit_arrive |= !is_zero(Downcast<PrimExpr>(value.value()));
  if (emit_arrive)
    producer.push_back(Evaluate(
        Call(DataType::Handle(), builtin::ptx_arrive_barrier(), {barrier})));
  Stmt body = IfThenElse(args.thread_index == args.thread_bounds->min,
                         SeqStmt::Flatten(producer));
  if (user_barrier)
    return body;
  PrimExpr phase = args.mbar_phase_expr;
  if (auto annotated = GetAnnotatedMbarPhaseExpr(op.annotations))
    phase = annotated.value();
  return SeqStmt(
      {body, Evaluate(Call(DataType::Handle(), mbarrier_wait_parity(),
                           {barrier, phase}))});
}

} // namespace musa
} // namespace tl
} // namespace tvm
