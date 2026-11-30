/*!
 * \file tl/musa/op/gemm/mp31_sqmma.cc
 * \brief MP31 SQMMA implementation hooks for tl.gemm.
 */

#include "musa/op/gemm/mp31_sqmma.h"
#include "musa/op/gemm/utils.h"

#include "musa/target_utils.h"
#include "op/utils.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace musa {
namespace mp31 {
namespace {

constexpr const char *kSQMMA = "musa.sqmma";

enum class SQMMATypeClass : uint8_t {
  kFP16,
  kBF16,
  kTF32,
  kFP8,
  kInt8,
  kUInt8,
  kFloatInt8,
  kInt8Float,
};

struct SQMMAShapeMN {
  int m;
  int n;
};

struct SQMMASquadTile {
  int64_t m;
  int64_t n;
};

void ValidateMatrixRegion(const BufferRegion &region, const char *name,
                          int64_t rows, int64_t cols) {
  ICHECK(region.defined()) << "MP31 SQMMA requires a defined " << name
                           << " region";
  const auto &ranges = region->region;
  ICHECK_EQ(ranges.size(), region->buffer->shape.size())
      << "MP31 SQMMA " << name << " region rank must match its buffer rank";
  ICHECK_GE(ranges.size(), 2U)
      << "MP31 SQMMA " << name << " region must be at least 2D";

  arith::Analyzer analyzer;
  for (size_t i = 0; i + 2 < ranges.size(); ++i) {
    ICHECK(analyzer.CanProveEqual(ranges[i]->extent, 1))
        << "MP31 SQMMA " << name
        << " leading region dimensions must have extent one, but axis " << i
        << " has extent " << ranges[i]->extent;
  }
  const size_t matrix_axis = ranges.size() - 2;
  const PrimExpr expected_rows =
      IntImm(ranges[matrix_axis]->extent.dtype(), rows);
  const PrimExpr expected_cols =
      IntImm(ranges[matrix_axis + 1]->extent.dtype(), cols);
  ICHECK(analyzer.CanProveEqual(ranges[matrix_axis]->extent, expected_rows))
      << "MP31 SQMMA " << name << " row extent must be " << rows << ", but got "
      << ranges[matrix_axis]->extent;
  ICHECK(analyzer.CanProveEqual(ranges[matrix_axis + 1]->extent, expected_cols))
      << "MP31 SQMMA " << name << " column extent must be " << cols
      << ", but got " << ranges[matrix_axis + 1]->extent;
}

void ValidateSQMMARegions(const GemmNode &op) {
  ValidateMatrixRegion(op.aRegion_, "A", op.transA_ ? op.k_ : op.m_,
                       op.transA_ ? op.m_ : op.k_);
  ValidateMatrixRegion(op.bRegion_, "B", op.transB_ ? op.n_ : op.k_,
                       op.transB_ ? op.k_ : op.n_);
  ValidateMatrixRegion(op.cRegion_, "C", op.m_, op.n_);
}

bool MatchSQMMAOperandRegion(const BufferRegion &region, int64_t rows,
                             int64_t cols) {
  if (!region.defined())
    return false;
  const Buffer &buffer = region->buffer;
  if (!buffer->is_explicit_alias) {
    if (!detail::MatchMatrixRegion(region, rows, cols, false))
      return false;
    // SQMMA descriptors retain the backing pitch, so an in-bounds row
    // interval need not cover the whole allocation. Keep the full-column
    // requirement; explicit aliases handle other physical pitches.
    arith::Analyzer analyzer;
    const auto &last = region->region.back();
    return analyzer.CanProveEqual(last->min, 0) &&
           analyzer.CanProveEqual(last->extent, buffer->shape.back());
  }
  const auto &shape = buffer->shape;
  const auto &ranges = region->region;
  if (shape.size() < 2 || ranges.size() != shape.size() ||
      buffer->strides.size() != shape.size())
    return false;
  arith::Analyzer analyzer;
  auto equal = [&](const PrimExpr &value, int64_t expected) {
    return analyzer.CanProveEqual(value, IntImm(value.dtype(), expected));
  };
  for (size_t axis = 0; axis + 2 < ranges.size(); ++axis)
    if (!equal(ranges[axis]->extent, 1))
      return false;
  const size_t last = ranges.size() - 1;
  if (!equal(ranges[last - 1]->extent, rows) ||
      !equal(ranges[last]->extent, cols) || !equal(buffer->strides[last], 1))
    return false;
  const auto *leading = buffer->strides[last - 1].as<IntImmNode>();
  if (!leading || leading->value < cols)
    return false;
  for (size_t axis = last - 1; axis <= last; ++axis)
    if (!analyzer.CanProve(ranges[axis]->min >= 0) ||
        !analyzer.CanProve(ranges[axis]->min + ranges[axis]->extent <=
                           shape[axis]))
      return false;
  // Backing panel geometry and descriptor alignment are validated during
  // lowering, when the active manual/propagated layout is available.
  return true;
}

bool IsMP31FP8(DataType dtype) {
  return dtype.is_float8_e4m3() || dtype.is_float8_e4m3fn() ||
         dtype.is_float8_e5m2();
}

bool IsMP31TF32(DataType dtype) { return dtype.is_tfloat32(); }

bool IsMP31Float16(DataType dtype) {
  return dtype == DataType::Float(16) || dtype == DataType::BFloat(16);
}

std::optional<SQMMATypeClass> GetSQMMATypeClass(const GemmNode &op) {
  const DataType a_dtype = op.a_->dtype;
  const DataType b_dtype = op.b_->dtype;
  const DataType c_dtype = op.c_->dtype;
  if (a_dtype == DataType::Float(16) && b_dtype == DataType::Float(16) &&
      c_dtype == DataType::Float(32)) {
    return SQMMATypeClass::kFP16;
  }
  if (a_dtype == DataType::BFloat(16) && b_dtype == DataType::BFloat(16) &&
      c_dtype == DataType::Float(32)) {
    return SQMMATypeClass::kBF16;
  }
  if (IsMP31TF32(a_dtype) && IsMP31TF32(b_dtype) &&
      c_dtype == DataType::Float(32)) {
    return SQMMATypeClass::kTF32;
  }
  if (IsMP31FP8(a_dtype) && IsMP31FP8(b_dtype) &&
      c_dtype == DataType::Float(32)) {
    return SQMMATypeClass::kFP8;
  }
  if (a_dtype == DataType::Int(8) && b_dtype == DataType::Int(8) &&
      c_dtype == DataType::Int(32)) {
    return SQMMATypeClass::kInt8;
  }
  if (a_dtype == DataType::UInt(8) && b_dtype == DataType::UInt(8) &&
      c_dtype == DataType::Int(32)) {
    return SQMMATypeClass::kUInt8;
  }
  if (IsMP31Float16(a_dtype) && b_dtype == DataType::Int(8) &&
      c_dtype == DataType::Float(32)) {
    return SQMMATypeClass::kFloatInt8;
  }
  if (a_dtype == DataType::Int(8) && IsMP31Float16(b_dtype) &&
      c_dtype == DataType::Float(32)) {
    return SQMMATypeClass::kInt8Float;
  }
  return std::nullopt;
}

const std::vector<SQMMAShapeMN> &GetMNCandidates(SQMMATypeClass type_class) {
  static const std::vector<SQMMAShapeMN> kStandard = {
      {128, 128}, {128, 64}, {128, 32}, {64, 128}, {64, 64}, {64, 32},
      {64, 16},   {32, 128}, {32, 64},  {32, 32},  {16, 64},
  };
  static const std::vector<SQMMAShapeMN> kTF32 = {
      {128, 128}, {128, 64}, {64, 64}, {64, 32},
      {64, 16},   {32, 64},  {32, 32}, {16, 64},
  };
  static const std::vector<SQMMAShapeMN> kFloatInt = {
      {128, 128}, {128, 64}, {128, 32}, {64, 128}, {64, 64},
      {64, 32},   {32, 128}, {32, 64},  {32, 32},  {16, 64},
  };
  static const std::vector<SQMMAShapeMN> kIntFloat = {
      {128, 128}, {128, 64}, {128, 32}, {64, 128}, {64, 64},
      {64, 32},   {64, 16},  {32, 128}, {32, 64},  {32, 32},
  };

  switch (type_class) {
  case SQMMATypeClass::kTF32:
    return kTF32;
  case SQMMATypeClass::kFloatInt8:
    return kFloatInt;
  case SQMMATypeClass::kInt8Float:
    return kIntFloat;
  default:
    return kStandard;
  }
}

const std::vector<int> &GetKCandidates(SQMMATypeClass type_class) {
  static const std::vector<int> kFP16 = {64, 32, 16};
  static const std::vector<int> kTF32 = {32, 16, 8};
  static const std::vector<int> kEightBit = {128, 64, 32};
  static const std::vector<int> kMixed = {64, 32};

  if (type_class == SQMMATypeClass::kFP16 ||
      type_class == SQMMATypeClass::kBF16) {
    return kFP16;
  }
  if (type_class == SQMMATypeClass::kTF32) {
    return kTF32;
  }
  if (type_class == SQMMATypeClass::kFloatInt8 ||
      type_class == SQMMATypeClass::kInt8Float) {
    return kMixed;
  }
  return kEightBit;
}

SQMMASquadTile GetSquadTile(const GemmNode &op, int block_size, int m_warp,
                            int n_warp, const Target &target) {
  ICHECK(TargetIsMP31(target)) << "SQMMA is only supported on MP31";
  ICHECK(IsSharedBuffer(op.a_))
      << "MP31 SQMMA requires A in shared scope, got " << op.a_.scope();
  ICHECK(IsSharedBuffer(op.b_))
      << "MP31 SQMMA requires B in shared scope, got " << op.b_.scope();
  ICHECK(IsFragmentBuffer(op.c_))
      << "MP31 SQMMA requires C in local.fragment scope, got " << op.c_.scope();
  ValidateSQMMARegions(op);
  ICHECK(detail::FullAccumulator(op) &&
         MatchSQMMAOperandRegion(op.aRegion_, op.transA_ ? op.k_ : op.m_,
                                 op.transA_ ? op.m_ : op.k_) &&
         MatchSQMMAOperandRegion(op.bRegion_, op.transB_ ? op.n_ : op.k_,
                                 op.transB_ ? op.k_ : op.n_))
      << "MP31 SQMMA requires full contiguous matrix planes (or supported "
         "explicit aliases) and a full 2D "
         "accumulator; use ordinary T.gemm for region-aware fallback";

  const int warp_size = TargetMUSAGetWarpSize(target);
  ICHECK_EQ(block_size % warp_size, 0);
  const int num_warps = block_size / warp_size;
  ICHECK_EQ(m_warp * n_warp, num_warps)
      << "m_warp * n_warp must equal the block warp count";
  ICHECK_EQ(m_warp % 4, 0)
      << "MP31 SQMMA requires m_warp to be a multiple of 4";
  ICHECK_EQ(op.m_ % (m_warp * 4), 0)
      << "MP31 SQMMA M tile is incompatible with m_warp";
  ICHECK_EQ(op.n_ % (n_warp * 8), 0)
      << "MP31 SQMMA N tile is incompatible with n_warp";
  return {op.m_ / (m_warp / 4), op.n_ / n_warp};
}

std::optional<std::array<int, 3>> SelectNativeShape(SQMMATypeClass type_class,
                                                    const SQMMASquadTile &tile,
                                                    int64_t k, bool a_k_major,
                                                    bool b_k_major) {
  for (const SQMMAShapeMN &shape : GetMNCandidates(type_class)) {
    if (tile.m % shape.m != 0 || tile.n % shape.n != 0)
      continue;
    // A multi-atom squad tile already keeps several accumulator blocks live.
    // The largest SDK atom adds a 128-register temporary and can exhaust MCC's
    // register class. Retain 128x128 for single-atom tiles; compose larger
    // tiles from the next supported atom instead.
    if (shape.m == 128 && shape.n == 128 &&
        (tile.m > shape.m || tile.n > shape.n))
      continue;
    if (type_class == SQMMATypeClass::kTF32 && shape.m == 128 &&
        (!a_k_major || !b_k_major)) {
      continue;
    }
    for (int inst_k : GetKCandidates(type_class)) {
      if (k % inst_k == 0) {
        return std::array<int, 3>{shape.m, shape.n, inst_k};
      }
    }
  }
  return std::nullopt;
}

} // namespace

bool SQMMA::IsInstruction(const String &gemm_inst) {
  return gemm_inst == kSQMMA;
}

bool SQMMA::CanImplement(const GemmNode &op, int block_size, Target target) {
  if (!TargetIsMP31(target) || op.k_ <= 0 || !IsSharedBuffer(op.a_) ||
      !IsSharedBuffer(op.b_) || !IsFragmentBuffer(op.c_) ||
      !detail::FullAccumulator(op) ||
      !MatchSQMMAOperandRegion(op.aRegion_, op.transA_ ? op.k_ : op.m_,
                               op.transA_ ? op.m_ : op.k_) ||
      !MatchSQMMAOperandRegion(op.bRegion_, op.transB_ ? op.n_ : op.k_,
                               op.transB_ ? op.k_ : op.n_))
    return false;
  auto type = GetSQMMATypeClass(op);
  // Keep develop's MP31 TF32 block limits. Ordinary GEMM can select WMMA
  // beyond these limits instead of constructing unsupported SQMMA tiling.
  if (type == SQMMATypeClass::kTF32 &&
      (op.m_ > 128 || op.n_ > 128 || op.k_ > 32))
    return false;
  auto warps = detail::TryWarpPartition(*op.policy_.get(), op.m_, op.n_,
                                        block_size, target, true);
  if (!type || !warps)
    return false;
  const auto [m, n] = *warps;
  return SelectNativeShape(*type, {op.m_ / (m / 4), op.n_ / n}, op.k_,
                           !op.transA_, op.transB_)
      .has_value();
}

String SQMMA::SelectInst(const GemmNode &op, int block_size, Target target) {
  ICHECK(TargetIsMP31(target)) << "SQMMA is only supported on MP31";
  auto [m_warp, n_warp] = ComputeWarpPartition(*op.policy_.get(), op.m_, op.n_,
                                               block_size, target, kSQMMA);
  (void)GetInstShape(op, block_size, m_warp, n_warp, target);
  return kSQMMA;
}

std::pair<int, int>
SQMMA::ComputeWarpPartition(const GemmWarpPolicyNode &policy, int M, int N,
                            int block_size, Target target, String gemm_inst) {
  ICHECK(IsInstruction(gemm_inst))
      << "Unsupported MP31 SQMMA instruction: " << gemm_inst;
  auto partition =
      detail::TryWarpPartition(policy, M, N, block_size, target, true);
  ICHECK(partition.has_value())
      << "No valid MP31 SQMMA warp partition for M=" << M << ", N=" << N
      << ", threads=" << block_size << ", target=" << target;
  policy.m_warp = partition->first;
  policy.n_warp = partition->second;
  return *partition;
}

Array<Integer> SQMMA::GetInstShape(const GemmNode &op, int block_size,
                                   int m_warp, int n_warp,
                                   const Target &target) {
  const SQMMASquadTile tile =
      GetSquadTile(op, block_size, m_warp, n_warp, target);
  const auto type_class = GetSQMMATypeClass(op);
  ICHECK(type_class.has_value())
      << "Unsupported MP31 SQMMA dtype combination: A=" << op.a_->dtype
      << ", B=" << op.b_->dtype << ", C=" << op.c_->dtype;
  ICHECK(*type_class != SQMMATypeClass::kTF32 ||
         (op.m_ <= 128 && op.n_ <= 128 && op.k_ <= 32))
      << "MP31 SQMMA TF32 requires block M/N <= 128 and K <= 32; "
         "use ordinary T.gemm for WMMA fallback";

  const auto shape =
      SelectNativeShape(*type_class, tile, op.k_, !op.transA_, op.transB_);
  ICHECK(shape.has_value())
      << "No native MP31 SQMMA instruction can cover M=" << op.m_
      << ", N=" << op.n_ << ", K=" << op.k_ << " with m_warp=" << m_warp
      << ", n_warp=" << n_warp;
  return {Integer((*shape)[0]), Integer((*shape)[1]), Integer((*shape)[2])};
}

bool SQMMA::ReuseExistingSharedLayout(String gemm_inst) {
  ICHECK(IsInstruction(gemm_inst))
      << "Unsupported MP31 SQMMA instruction: " << gemm_inst;
  // Lowering validates the actual backing layout/strides before constructing
  // hardware descriptors. Preserve manual layouts and propagated aliases.
  return true;
}

} // namespace mp31
} // namespace musa

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def(
      "tl.get_mp31_sqmma_inst_shape",
      [](Gemm gemm, int block_size, int m_warp, int n_warp, Target target) {
        return musa::mp31::SQMMA::GetInstShape(*gemm.operator->(), block_size,
                                               m_warp, n_warp, target);
      });
}

} // namespace tl
} // namespace tvm
