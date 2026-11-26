/*!
 * \file tl/musa/op/im2col.cc
 * \brief Typed MUSA operators for explicit 1D/2D/3D im2col tiles.
 */

#include "musa/op/im2col.h"

#include "op/utils.h"

#include <tvm/tirx/op_attr_types.h>

namespace tvm {
namespace tl {
namespace musa {

using namespace tirx;
using namespace ffi;

ExplicitIm2Col::ExplicitIm2Col(Array<PrimExpr> args,
                               Map<String, ObjectRef> annotations) {
  ICHECK(args.size() == 13U || args.size() == 18U || args.size() == 24U)
      << "MUSA explicit im2col requires 1D, 2D or 3D coordinates";
  auto node = make_object<ExplicitIm2ColNode>();
  auto src = NormalizeToAccessRegion(args[0], kAccessRead);
  auto dst = NormalizeToAccessRegion(args[1], kAccessWrite);
  node->src_region = src.region;
  node->dst_region = dst.region;
  node->src = src.region->buffer;
  node->dst = dst.region->buffer;
  node->SetAccessRegions({src, dst});
  node->annotations = std::move(annotations);
  node->spatial_rank = args.size() == 13U ? 1 : static_cast<int>((args.size() - 6) / 6);
  const int rank = node->spatial_rank;
  size_t index = 2;
  for (int axis = 0; axis <= rank; ++axis)
    node->coords.push_back(args[index++]);
  node->coord_n = args[index++];
  node->dim_c = args[index++];
  node->dim_nx = args[index++];
  // The frontend follows develop's offset_h/offset_w or offset_d/h/w order.
  for (int axis = rank - 1; axis >= 0; --axis)
    node->kernel_positions.push_back(args[index + axis]);
  index += rank;
  if (rank == 1) {
    node->output_dims.push_back(args[index++]);
    // Keep develop's kernel argument in the API. Explicit output_w and
    // offset_s already determine addressing, so lowering needs no kernel size.
    ICHECK(args[index++].as<IntImmNode>()) << "1D im2col kernel must be constant";
    node->strides.push_back(args[index++]);
    node->dilations.push_back(args[index++]);
    node->paddings.push_back(args[index++]);
  } else {
    for (auto *values : {&node->output_dims, &node->strides, &node->dilations,
                         &node->paddings}) {
      for (int axis = 0; axis < rank; ++axis)
        values->push_back(args[index++]);
    }
  }
  ICHECK_EQ(index, args.size());
  data_ = std::move(node);
}

Stmt ExplicitIm2ColNode::Lower(const LowerArgs &lower_args,
                               arith::Analyzer *analyzer) const {
  return LowerExplicitIm2Col(*this, lower_args, analyzer);
}

LayoutMap ExplicitIm2ColNode::InferLayout(const LayoutInferArgs &,
                                          InferLevel) const {
  return {};
}

TileOperator ExplicitIm2ColNode::Clone() const {
  return ExplicitIm2Col(make_object<ExplicitIm2ColNode>(*this));
}

TVM_FFI_STATIC_INIT_BLOCK() { ExplicitIm2ColNode::RegisterReflection(); }

} // namespace musa
} // namespace tl
} // namespace tvm

using namespace tvm;
using namespace tvm::tl;
using namespace tvm::tirx;

TVM_REGISTER_OP("tl.musa.make_im2col_params")
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kPure));

TVM_REGISTER_OP("tl.tileop.musa_im2col_1d")
    .set_attr<TScriptPrinterName>("TScriptPrinterName", "c2d_im2col_1d")
    .set_attr<OpBuilderFunc>(
        "TLOpBuilder",
        [](ffi::Array<PrimExpr> args,
           ffi::Map<ffi::String, ffi::ObjectRef> annotations) {
          return musa::ExplicitIm2Col(std::move(args), std::move(annotations));
        })
    .set_num_inputs(13)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.tileop.musa_im2col_2d")
    .set_attr<TScriptPrinterName>("TScriptPrinterName", "c2d_im2col_2d")
    .set_attr<OpBuilderFunc>(
        "TLOpBuilder",
        [](ffi::Array<PrimExpr> args,
           ffi::Map<ffi::String, ffi::ObjectRef> annotations) {
          return musa::ExplicitIm2Col(std::move(args), std::move(annotations));
        })
    .set_num_inputs(18)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.tileop.musa_im2col_3d")
    .set_attr<TScriptPrinterName>("TScriptPrinterName", "c2d_im2col_3d")
    .set_attr<OpBuilderFunc>(
        "TLOpBuilder",
        [](ffi::Array<PrimExpr> args,
           ffi::Map<ffi::String, ffi::ObjectRef> annotations) {
          return musa::ExplicitIm2Col(std::move(args), std::move(annotations));
        })
    .set_num_inputs(24)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));
