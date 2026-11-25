/*!
 * \file tl/musa/op/gemm.cc
 * \brief MUSA implementation for tl.gemm instruction dispatch.
 */

#include "op/gemm.h"

#include "musa/op/builtin.h"
#include "musa/op/gemm/mp31_sqmma.h"
#include "musa/op/gemm/mp31_wmma.h"
#include "musa/op/gemm/utils.h"
#include "musa/target_utils.h"
#include "op/utils.h"

#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/op_attr_types.h>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace musa {

constexpr const char *kFMA = "musa.fma";

TVM_REGISTER_PASS_CONFIG_OPTION(kDisableSQMMA, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION(kDisableWMMA, Bool);

bool CanImplementFMA(const GemmNode &op, int block_size, Target target) {
  const auto half_type = [](DataType dtype) {
    return dtype == DataType::Float(16) || dtype == DataType::BFloat(16);
  };
  const auto a = op.a_->dtype;
  const auto b = op.b_->dtype;
  const bool supported_pair = a == b || (a.is_float8() && b.is_float8()) ||
                              (half_type(a) && b == DataType::Int(8)) ||
                              (a == DataType::Int(8) && half_type(b));
  const auto scalar_type = [](DataType dtype, bool accumulator) {
    return dtype.lanes() == 1 &&
           ((dtype.is_float() && (dtype.bits() == 16 || dtype.bits() == 32 ||
                                  dtype.bits() == 64)) ||
            dtype.is_bfloat16() ||
            ((dtype.is_int() || dtype.is_uint()) && dtype.bits() >= 8 &&
             dtype.bits() <= 64) ||
            (!accumulator && (dtype.is_float8() || dtype.is_tfloat32())));
  };
  return supported_pair && TargetIsMP31(target) && block_size > 0 &&
         block_size % 32 == 0 && op.m_ > 0 && op.n_ > 0 && op.k_ > 0 &&
         IsSharedBuffer(op.a_) && IsSharedBuffer(op.b_) &&
         IsFragmentBuffer(op.c_) && scalar_type(op.a_->dtype, false) &&
         scalar_type(op.b_->dtype, false) && scalar_type(op.c_->dtype, true) &&
         detail::MatchMatrixRegion(op.aRegion_, op.transA_ ? op.k_ : op.m_,
                                   op.transA_ ? op.m_ : op.k_, false, false) &&
         detail::MatchMatrixRegion(op.bRegion_, op.transB_ ? op.n_ : op.k_,
                                   op.transB_ ? op.k_ : op.n_, false, false) &&
         detail::MatchMatrixRegion(op.cRegion_, op.m_, op.n_, false, false);
}

struct Gemm {
private:
  static String SelectSqmmaGemm(const GemmNode &op, int block_size,
                                Target target) {
    ICHECK(TargetIsMP31(target))
        << "T.sqmma_gemm is only supported on MP31, target=" << target;
    return mp31::SQMMA::SelectInst(op, block_size, target);
  }

  static String SelectWmmaGemm(const GemmNode &op, int block_size,
                               Target target) {
    ICHECK(TargetIsMP31(target))
        << "T.wmma_gemm is only supported on MP31, target=" << target;
    return mp31::WMMA::SelectInst(op, block_size, target);
  }

  static String SelectGemm(const GemmNode &op, int block_size, Target target) {
    ICHECK_EQ(op.wgWait_, 0)
        << "MUSA T.gemm keeps synchronous semantics; use T.sqmma_gemm() "
           "and T.wait_sqmma() for explicit asynchronous SQMMA.";
    const auto ctx = tvm::transform::PassContext::Current();
    if (!ctx->GetConfig<Bool>(kDisableSQMMA, Bool(false)).value() &&
        mp31::SQMMA::CanImplement(op, block_size, target))
      return SelectSqmmaGemm(op, block_size, target);
    if (!ctx->GetConfig<Bool>(kDisableWMMA, Bool(false)).value() &&
        mp31::WMMA::CanImplement(op, block_size, target))
      return SelectWmmaGemm(op, block_size, target);
    if (CanImplementFMA(op, block_size, target))
      return kFMA;
    LOG(FATAL) << "MUSA T.gemm has no applicable SQMMA, WMMA or shared/shared "
                  "FMA implementation: A(scope="
               << op.a_.scope() << "), B(scope=" << op.b_.scope()
               << "), C(scope=" << op.c_.scope()
               << "), A(dtype=" << op.a_->dtype << "), B(dtype=" << op.b_->dtype
               << "), C(dtype=" << op.c_->dtype << "), M=" << op.m_
               << ", N=" << op.n_ << ", K=" << op.k_
               << ", threads=" << block_size << ", target=" << target;
    return {};
  }

public:
  static String SelectInst(const GemmNode &op, int block_size, Target target) {
    // Explicit APIs are handled first so their operation-specific contract is
    // preserved even when the operand scopes do not match.  Plain T.gemm then
    // tries compatible MP31 tensor instructions before the scalar fallback.
    if (op.annotations_.Get("is_sqmma")) {
      return SelectSqmmaGemm(op, block_size, target);
    }
    if (op.annotations_.Get("is_wmma")) {
      return SelectWmmaGemm(op, block_size, target);
    }
    return SelectGemm(op, block_size, target);
  }

  static std::pair<int, int>
  ComputeWarpPartition(const GemmWarpPolicyNode &policy, int M, int N,
                       int block_size, Target target, String gemm_inst) {
    if (gemm_inst == kFMA) {
      const int warp_size = TargetMUSAGetWarpSize(target);
      ICHECK_GT(block_size, 0);
      ICHECK_EQ(block_size % warp_size, 0);
      // Output elements are distributed linearly, not as an MMA warp tile.
      policy.m_warp = 1;
      policy.n_warp = block_size / warp_size;
      return {policy.m_warp, policy.n_warp};
    }
    if (mp31::WMMA::IsInstruction(gemm_inst)) {
      return mp31::WMMA::ComputeWarpPartition(policy, M, N, block_size, target,
                                              gemm_inst);
    }
    if (mp31::SQMMA::IsInstruction(gemm_inst)) {
      return mp31::SQMMA::ComputeWarpPartition(policy, M, N, block_size, target,
                                               gemm_inst);
    }
    LOG(FATAL) << "MUSA GEMM has no warp partition implementation for target="
               << target << ", instruction=" << gemm_inst;
    return {0, 0};
  }

  static bool ReuseExistingSharedLayout(String gemm_inst, const tl::Gemm &,
                                        const Buffer &, const Layout &,
                                        const Target &) {
    if (gemm_inst == kFMA) {
      return false;
    }
    if (mp31::WMMA::IsInstruction(gemm_inst)) {
      return mp31::WMMA::ReuseExistingSharedLayout(gemm_inst);
    }
    if (mp31::SQMMA::IsInstruction(gemm_inst)) {
      return mp31::SQMMA::ReuseExistingSharedLayout(gemm_inst);
    }
    LOG(FATAL) << "MUSA GEMM has no shared-layout policy for instruction "
               << gemm_inst;
    return false;
  }
};

} // namespace musa

namespace {

TVM_REGISTER_OP("tl.tileop.sqmma_gemm")
    .set_attr<TScriptPrinterName>("TScriptPrinterName", "sqmma_gemm")
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque))
    .set_attr<OpBuilderFunc>("TLOpBuilder",
                             [](Array<PrimExpr> args,
                                Map<String, ObjectRef> annotations) {
                               Map<String, ObjectRef> ann = annotations;
                               ann.Set("is_sqmma",
                                       IntImm(DataType::Int(32), 1));
                               ann.Set("wg_wait",
                                       IntImm(DataType::Int(32), -1));
                               return Gemm(args, ann);
                             });

TVM_REGISTER_OP("tl.tileop.wmma_gemm")
    .set_attr<TScriptPrinterName>("TScriptPrinterName", "wmma_gemm")
    .set_attr<OpBuilderFunc>("TLOpBuilder",
                             [](Array<PrimExpr> args,
                                Map<String, ObjectRef> annotations) {
                               Map<String, ObjectRef> ann = annotations;
                               ann.Set("is_wmma", IntImm(DataType::Int(32), 1));
                               return Gemm(args, ann);
                             })
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.wait_sqmma")
    .set_num_inputs(0)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque))
    .set_attr<TGlobalSymbol>("TGlobalSymbol", "tl::wait_sqmma<0>")
    .set_attr<TScriptPrinterName>("TScriptPrinterName", "wait_sqmma");

bool MatchMUSAGemmTarget(Target target) { return TargetIsMUSA(target); }

bool RegisterMUSAGemm() {
  RegisterGemmImpl(GemmImpl{
      "musa.Gemm",
      MatchMUSAGemmTarget,
      musa::Gemm::SelectInst,
      musa::Gemm::ComputeWarpPartition,
      musa::Gemm::ReuseExistingSharedLayout,
  });
  return true;
}

const bool musa_gemm_registered = RegisterMUSAGemm();

} // namespace

} // namespace tl
} // namespace tvm
