/*!
 * \file tl/musa/op/im2col.h
 * \brief Explicit MP31 im2col coordinates without extending the common op.
 */

#ifndef TVM_TL_MUSA_OP_IM2COL_H_
#define TVM_TL_MUSA_OP_IM2COL_H_

#include "musa/layout/swizzle_layout.h"
#include "op/operator.h"

#include <tvm/ffi/reflection/registry.h>
#include <vector>

namespace tvm {
namespace tl {
namespace musa {

class ExplicitIm2ColNode : public TileOperatorNode {
public:
  tirx::Buffer src, dst;
  tirx::BufferRegion src_region, dst_region;
  // Spatial vectors use hardware order: W, H, D. Coordinates include C first.
  int spatial_rank{2};
  ffi::Array<PrimExpr> coords, kernel_positions, output_dims;
  ffi::Array<PrimExpr> strides, dilations, paddings;
  PrimExpr coord_n, dim_c, dim_nx;
  ffi::Map<ffi::String, ffi::ObjectRef> annotations;

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.musa.ExplicitIm2Col",
                                    ExplicitIm2ColNode, TileOperatorNode);

  static void RegisterReflection() {
    ffi::reflection::ObjectDef<ExplicitIm2ColNode>()
        .def_ro("src", &ExplicitIm2ColNode::src)
        .def_ro("dst", &ExplicitIm2ColNode::dst)
        .def_ro("src_region", &ExplicitIm2ColNode::src_region)
        .def_ro("dst_region", &ExplicitIm2ColNode::dst_region)
        .def_ro("spatial_rank", &ExplicitIm2ColNode::spatial_rank)
        .def_ro("coords", &ExplicitIm2ColNode::coords)
        .def_ro("coord_n", &ExplicitIm2ColNode::coord_n)
        .def_ro("dim_c", &ExplicitIm2ColNode::dim_c)
        .def_ro("dim_nx", &ExplicitIm2ColNode::dim_nx)
        .def_ro("kernel_positions", &ExplicitIm2ColNode::kernel_positions)
        .def_ro("output_dims", &ExplicitIm2ColNode::output_dims)
        .def_ro("strides", &ExplicitIm2ColNode::strides)
        .def_ro("dilations", &ExplicitIm2ColNode::dilations)
        .def_ro("paddings", &ExplicitIm2ColNode::paddings)
        .def_ro("annotations", &ExplicitIm2ColNode::annotations);
  }

  tirx::Stmt Lower(const LowerArgs &lower_args,
                   arith::Analyzer *analyzer) const final;
  LayoutMap InferLayout(const LayoutInferArgs &layout_args,
                        InferLevel level) const final;
  TileOperator Clone() const final;
};

class ExplicitIm2Col : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(ExplicitIm2Col, TileOperator,
                                             ExplicitIm2ColNode);
  ExplicitIm2Col(ffi::Array<PrimExpr> args,
                 ffi::Map<ffi::String, ffi::ObjectRef> annotations);
};

// Shares the existing MP31 descriptor/swizzle planning implementation.
struct ExplicitIm2ColTransfer {
  PrimExpr descriptor, shared_ptr, channel_offset, channel_extent;
  SwizzleLayout swizzle;
};

std::vector<ExplicitIm2ColTransfer>
PlanExplicitIm2ColTransfers(const ExplicitIm2ColNode &op,
                            const LowerArgs &lower_args,
                            arith::Analyzer *analyzer);

tirx::Stmt LowerExplicitIm2Col(const ExplicitIm2ColNode &op,
                               const LowerArgs &lower_args,
                               arith::Analyzer *analyzer);

} // namespace musa
} // namespace tl
} // namespace tvm

#endif // TVM_TL_MUSA_OP_IM2COL_H_
