/*!
 * \brief MP31 software sparse GEMM implementation selection.
 */
#include "op/gemm_sp.h"
#include "musa/op/gemm/utils.h"
#include "musa/target_utils.h"
#include "op/utils.h"

namespace tvm::tl::musa {
namespace {

constexpr const char *kSparseFMA = "musa.fma.sp";

bool ScalarArithmeticType(DataType dtype) {
  return dtype.lanes() == 1 &&
         ((dtype.is_float() &&
           (dtype.bits() == 16 || dtype.bits() == 32 || dtype.bits() == 64)) ||
          dtype.is_bfloat16() ||
          ((dtype.is_int() || dtype.is_uint()) && dtype.bits() >= 8 &&
           dtype.bits() <= 64));
}

String SelectSparseInst(const GemmSPNode &op, int block_size, Target target) {
  ICHECK(TargetIsMP31(target)) << "MUSA sparse FMA requires MP31";
  ICHECK(!op.isWgmma_ && !op.isTcgen05_ && op.wg_wait == 0)
      << "MP31 T.gemm_sp supports only synchronous software FMA";
  ICHECK(block_size > 0 && block_size % 32 == 0 && op.M > 0 && op.N > 0 &&
         op.K > 0)
      << "MP31 sparse FMA requires positive dimensions and 32*k threads";
  ICHECK(IsSharedBuffer(op.A) && IsSharedBuffer(op.E) && IsSharedBuffer(op.B) &&
         IsFragmentBuffer(op.C))
      << "MP31 sparse FMA requires shared A/E/B and local.fragment C";
  const auto a_type = op.A->dtype;
  const auto e_type = op.E->dtype;
  ICHECK(a_type == op.B->dtype && a_type.lanes() == 1 &&
         (a_type.bits() == 8 || a_type.bits() == 16 || a_type.bits() == 32) &&
         (ScalarArithmeticType(a_type) || a_type.is_float8() ||
          a_type.is_tfloat32()) &&
         ScalarArithmeticType(op.C->dtype))
      << "MP31 sparse FMA requires matching 8/16/32-bit arithmetic A/B and a "
         "scalar arithmetic accumulator";
  ICHECK(e_type.lanes() == 1 && (e_type.is_int() || e_type.is_uint()) &&
         (e_type.bits() == 8 || e_type.bits() == 16 || e_type.bits() == 32 ||
          e_type.bits() == 64))
      << "MP31 sparse metadata must be an 8/16/32/64-bit integer";
  const int group = a_type.bits() == 32 ? 2 : 4;
  const int expanded_per_meta = e_type.bits() / 4 * group;
  ICHECK_EQ(op.K % expanded_per_meta, 0)
      << "Sparse K must be divisible by the expanded elements per metadata "
         "word ("
      << expanded_per_meta << ")";
  const int meta_cols = op.K / expanded_per_meta;
  ICHECK(
      detail::MatchMatrixRegion(op.aRegion_, op.trans_A ? op.K / 2 : op.M,
                                op.trans_A ? op.M : op.K / 2, false, false) &&
      detail::MatchMatrixRegion(op.eRegion_, op.trans_E ? meta_cols : op.M,
                                op.trans_E ? op.M : meta_cols, false, false) &&
      detail::MatchMatrixRegion(op.bRegion_, op.trans_B ? op.N : op.K,
                                op.trans_B ? op.K : op.N, false, false) &&
      detail::MatchMatrixRegion(op.cRegion_, op.M, op.N, false, false))
      << "Sparse A/E/B/C shapes must match M/N/K and packed metadata; only "
         "dense matrix regions are supported";
  return kSparseFMA;
}

std::pair<int, int> SparseWarpPartition(const GemmSPWarpPolicyNode &policy,
                                        int M, int N, int block_size,
                                        Target target, String inst) {
  ICHECK(TargetIsMP31(target) && inst == kSparseFMA && M > 0 && N > 0 &&
         block_size > 0 && block_size % 32 == 0);
  // Software FMA distributes C linearly rather than assigning native MMA tiles.
  policy.m_warp = 1;
  policy.n_warp = block_size / 32;
  return {policy.m_warp, policy.n_warp};
}

bool ReuseSparseSharedLayout(String inst) {
  ICHECK(inst == kSparseFMA);
  return false;
}

bool MatchSparseTarget(Target target) { return TargetIsMUSA(target); }

const bool registered = [] {
  RegisterGemmSPImpl(GemmSPImpl{"musa.GemmSP", MatchSparseTarget,
                                SelectSparseInst, SparseWarpPartition,
                                ReuseSparseSharedLayout});
  return true;
}();

} // namespace
} // namespace tvm::tl::musa
