/*!
 * \file tl/musa/op/atomic_integer.cc
 * \brief Integer atomic regions using the existing SIMT layout/lowering hooks.
 */

#include "musa/op/atomic.h"
#include "op/utils.h"
#include <tvm/tirx/op_attr_types.h>

namespace tvm {
namespace tl {
namespace musa {

class AtomicInteger;

class AtomicIntegerNode : public AtomicOpBaseNode {
public:
  Op elem_op;
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.musa.AtomicInteger", AtomicIntegerNode,
                                    TileOperatorNode);
  const Op &GetElemOp() const final { return elem_op; }
  TileOperator Clone() const;

  static void RegisterReflection() {
    reflection::ObjectDef<AtomicIntegerNode>()
        .def_ro("src", &AtomicIntegerNode::src)
        .def_ro("src_value", &AtomicIntegerNode::src_value)
        .def_ro("dst", &AtomicIntegerNode::dst)
        .def_ro("src_range", &AtomicIntegerNode::src_range)
        .def_ro("dst_range", &AtomicIntegerNode::dst_range)
        .def_ro("annotations", &AtomicIntegerNode::annotations)
        .def_ro("elem_op", &AtomicIntegerNode::elem_op);
  }
};

class AtomicInteger : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(AtomicInteger, TileOperator,
                                             AtomicIntegerNode);
  AtomicInteger(Array<PrimExpr> args, Map<String, ObjectRef> annotations,
                Op elem_op) {
    ICHECK_EQ(args.size(), 2U);
    auto node = make_object<AtomicIntegerNode>();
    std::vector<AccessRegion> regions;
    if (IsBufferLikeExpr(args[0])) {
      auto access = NormalizeToAccessRegion(args[0], kAccessRead);
      node->src = access.region->buffer;
      node->src_range = access.region->region;
      regions.push_back(std::move(access));
    } else {
      node->src_value = args[0];
    }
    auto access = NormalizeToAccessRegion(args[1], kAccessReadWrite);
    node->dst = access.region->buffer;
    node->dst_range = access.region->region;
    regions.push_back(std::move(access));
    node->SetAccessRegions(std::move(regions));
    node->annotations = annotations;
    node->elem_op = elem_op;
    data_ = std::move(node);
  }
};

TileOperator AtomicIntegerNode::Clone() const {
  auto node = make_object<AtomicIntegerNode>(*this);
  if (par_op_.defined()) {
    node->par_op_ = Downcast<ParallelOp>(par_op_->Clone());
  }
  return AtomicInteger(node);
}

#define TL_REGISTER_MUSA_INTEGER_ATOMIC(Name)                                  \
  TVM_REGISTER_OP("tl.musa.atomic_" #Name "_elem_op")                          \
      .set_num_inputs(3)                                                       \
      .set_attr<TCallEffectKind>("TCallEffectKind",                            \
                                 Integer(CallEffectKind::kOpaque));            \
  TVM_REGISTER_OP("tl.musa.tileop.atomic" #Name)                               \
      .set_num_inputs(2)                                                       \
      .set_attr<TCallEffectKind>("TCallEffectKind",                            \
                                 Integer(CallEffectKind::kOpaque))             \
      .set_attr<OpBuilderFunc>(                                                \
          "TLOpBuilder",                                                       \
          [](Array<PrimExpr> args, Map<String, ObjectRef> annotations) {       \
            return AtomicInteger(args, annotations,                            \
                                 Op::Get("tl.musa.atomic_" #Name "_elem_op")); \
          });

TL_REGISTER_MUSA_INTEGER_ATOMIC(and)
TL_REGISTER_MUSA_INTEGER_ATOMIC(or)
TL_REGISTER_MUSA_INTEGER_ATOMIC(xor)
TL_REGISTER_MUSA_INTEGER_ATOMIC(inc)
TL_REGISTER_MUSA_INTEGER_ATOMIC(dec)

#undef TL_REGISTER_MUSA_INTEGER_ATOMIC

TVM_FFI_STATIC_INIT_BLOCK() { AtomicIntegerNode::RegisterReflection(); }

} // namespace musa
} // namespace tl
} // namespace tvm
