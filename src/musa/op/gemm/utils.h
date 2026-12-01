/*!
 * \brief Non-fatal applicability checks shared by MUSA GEMM dispatch.
 */
#ifndef TVM_TL_MUSA_OP_GEMM_UTILS_H_
#define TVM_TL_MUSA_OP_GEMM_UTILS_H_

#include "musa/target_utils.h"
#include "op/gemm.h"

#include <tvm/arith/analyzer.h>

#include <cmath>
#include <limits>
#include <optional>
#include <utility>

namespace tvm::tl::musa::detail {

inline std::optional<std::pair<int, int>>
TryWarpPartition(const GemmWarpPolicyNode &policy, int M, int N, int block_size,
                 const Target &target, bool squad) {
  if (!TargetIsMP31(target) || block_size <= 0 || M <= 0 || N <= 0)
    return std::nullopt;
  const int warp_size = TargetMUSAGetWarpSize(target);
  if (block_size % warp_size != 0 || M % 4 != 0 || N % 8 != 0)
    return std::nullopt;
  const int warps = block_size / warp_size;
  if (squad && warps % 4 != 0)
    return std::nullopt;
  auto valid = [&](int m, int n) {
    if (m <= 0 || n <= 0 || m * n != warps)
      return false;
    return squad ? m % 4 == 0 && M % (m * 4) == 0 && N % (n * 8) == 0
                 : M % m == 0 && N % n == 0;
  };
  if (policy.IsFullRow()) {
    if (!squad)
      return valid(warps, 1) ? std::make_optional(std::make_pair(warps, 1))
                             : std::nullopt;
    for (int m = warps; m >= 4; m -= 4)
      if (warps % m == 0 && valid(m, warps / m))
        return std::make_pair(m, warps / m);
  } else if (policy.IsFullCol()) {
    if (!squad)
      return valid(1, warps) ? std::make_optional(std::make_pair(1, warps))
                             : std::nullopt;
    for (int n = warps / 4; n >= 1; --n)
      if (warps % n == 0 && valid(warps / n, n))
        return std::make_pair(warps / n, n);
  } else if (policy.IsSquare()) {
    const float ideal = static_cast<float>(M) / N;
    float best = std::numeric_limits<float>::max();
    std::optional<std::pair<int, int>> result;
    for (int m = squad ? 4 : 1; m <= warps; m += squad ? 4 : 1) {
      if (warps % m != 0 || !valid(m, warps / m))
        continue;
      const int n = warps / m;
      const float tile_m = static_cast<float>(M) / (m * (squad ? 4 : 1));
      const float tile_n = static_cast<float>(N) / (n * (squad ? 8 : 1));
      const float score = std::abs(tile_m / tile_n - ideal);
      if (score < best) {
        best = score;
        result = std::make_pair(m, n);
      }
    }
    return result;
  }
  return std::nullopt;
}

inline bool MatchMatrixRegion(const tirx::BufferRegion &region, int64_t rows,
                              int64_t columns, bool full,
                              bool require_inbounds = true) {
  if (!region.defined())
    return false;
  const auto &shape = region->buffer->shape;
  const auto &ranges = region->region;
  if (shape.size() < 2 || ranges.size() != shape.size())
    return false;
  arith::Analyzer analyzer;
  const auto &strides = region->buffer->strides;
  if (!strides.empty()) {
    if ((region->buffer.scope() != "shared" &&
         region->buffer.scope() != "shared.dyn") ||
        strides.size() != shape.size())
      return false;
    // Shared reshape views record compact strides explicitly. They have the
    // same addressing as an implicit compact buffer; pitched views still
    // require an implementation that understands their physical strides.
    PrimExpr expected_stride = IntImm(shape.back().dtype(), 1);
    for (size_t axis = shape.size(); axis-- > 0;) {
      if (!analyzer.CanProveEqual(strides[axis], expected_stride))
        return false;
      expected_stride = expected_stride * shape[axis];
    }
  }
  auto equal = [&](const PrimExpr &value, int64_t expected) {
    return analyzer.CanProveEqual(value, IntImm(value.dtype(), expected));
  };
  for (size_t i = 0; i + 2 < ranges.size(); ++i)
    if (!equal(ranges[i]->extent, 1))
      return false;
  for (size_t i = ranges.size() - 2; i < ranges.size(); ++i) {
    if (!equal(ranges[i]->extent, i + 2 == ranges.size() ? rows : columns))
      return false;
    if (full && (!equal(ranges[i]->min, 0) ||
                 !analyzer.CanProveEqual(ranges[i]->extent, shape[i])))
      return false;
    if (require_inbounds &&
        (!analyzer.CanProve(ranges[i]->min >= 0) ||
         !analyzer.CanProve(ranges[i]->min + ranges[i]->extent <= shape[i])))
      return false;
  }
  return true;
}

inline bool FullAccumulator(const GemmNode &op) {
  return op.c_->shape.size() == 2 &&
         MatchMatrixRegion(op.cRegion_, op.m_, op.n_, true);
}

} // namespace tvm::tl::musa::detail

#endif // TVM_TL_MUSA_OP_GEMM_UTILS_H_
