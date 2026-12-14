/*!
 * \file tl/musa/op/copy.cc
 * \brief MUSA implementation for tl.copy lowering.
 */

#include "musa/op/copy.h"
#include "musa/op/im2col.h"

#include "backend/common/target_utils.h"
#include "musa/layout/swizzle_layout.h"
#include "musa/op/builtin.h"
#include "musa/op/copy_loop.h"
#include "musa/op/robust.h"
#include "musa/target_utils.h"
#include "musa/transform/async_copy_injector.h"
#include "op/builtin.h"
#include "op/utils.h"
#include "transform/loop_partition.h"

#include "support/check.h"

#include <algorithm>
#include <optional>
#include <vector>

TVM_REGISTER_PASS_CONFIG_OPTION("tl.disable_safe_copy_predication", tvm::Bool);

namespace tvm {
namespace tl {

using namespace tirx;

namespace musa {

namespace {

PrimExpr GetSourceRobustDesc(const CopyNode &op) {
  auto desc = op.annotations.Get("src_robust_desc");
  return desc ? Downcast<PrimExpr>(desc.value()) : PrimExpr();
}

bool IsScalarRobustCopy(const CopyNode &op) {
  auto flag = op.annotations.Get("musa.scalar_robust_copy");
  return flag && is_const_int(Downcast<PrimExpr>(flag.value()), 1);
}

Stmt WithSourceRobustDesc(const CopyNode &op, Stmt body) {
  PrimExpr desc = GetSourceRobustDesc(op);
  return desc.defined()
             ? Stmt(AttrStmt(op.src->data, kSourceRobustDesc, desc, body))
             : body;
}

bool IsExplicitAsyncCopy(const CopyNode &op) {
  if (auto value = op.annotations.Get("is_async_copy")) {
    if (const auto *flag = value.value().as<IntImmNode>()) {
      return flag->value != 0;
    }
  }
  return false;
}

bool HasPipelineManagedAsyncAnnotation(const CopyNode &op) {
  if (auto value = op.annotations.Get(attr::kAsyncCopyNoImplicitCommitWait)) {
    if (const auto *flag = value.value().as<IntImmNode>()) {
      return flag->value != 0;
    }
  }
  return false;
}

std::string GetCopyPreference(const CopyNode &op) {
  auto value = op.annotations.Get("prefer_instruction");
  if (!value) {
    return "";
  }
  const auto *prefer = value->as<StringImmNode>();
  ICHECK(prefer) << "T.copy prefer_instruction annotation must be a string";
  return prefer->value;
}

bool PreferAsyncCopy(const CopyNode &op) {
  return GetCopyPreference(op) == "cp_async";
}

bool PreferTmaCopy(const CopyNode &op) {
  return GetCopyPreference(op) == "tma";
}

bool PreferSyncCopy(const CopyNode &op) {
  return GetCopyPreference(op) == "sync";
}

bool DisableTmaCopy(const CopyNode &op) {
  if (auto value = op.annotations.Get("disable_tma")) {
    const auto *flag = value->as<IntImmNode>();
    ICHECK(flag) << "T.copy disable_tma annotation must be a boolean";
    return flag->value != 0;
  }
  return false;
}

bool HasLsuCacheHint(const CopyNode &op) {
  if (auto value = op.annotations.Get("lsu_cache_hint")) {
    const auto *flag = value->as<IntImmNode>();
    ICHECK(flag && (flag->value == 0 || flag->value == 1))
        << "lsu_cache_hint must be a boolean immediate";
    return flag->value != 0;
  }
  return false;
}

bool IsScalarLsuCopy(const CopyNode &op) {
  auto value = op.annotations.Get("musa.scalar_lsu_copy");
  return value && is_const_int(Downcast<PrimExpr>(value.value()), 1);
}

bool HasTmeCachePolicy(const CopyNode &op) {
  return !HasLsuCacheHint(op) && (op.annotations.count("inner_cache_policy") ||
                                  op.annotations.count("outer_cache_policy"));
}

int GetTmeCachePolicy(const CopyNode &op, const char *key) {
  if (auto value = op.annotations.Get(key)) {
    const auto *policy = value->as<IntImmNode>();
    ICHECK(policy && policy->value >= 0 && policy->value <= 3)
        << key << " must be an integer cache policy in [0, 3]";
    return static_cast<int>(policy->value);
  }
  if (auto value = op.annotations.Get("eviction_policy")) {
    const auto *policy = value->as<IntImmNode>();
    ICHECK(policy && policy->value >= 0 && policy->value <= 2)
        << "eviction_policy must be an integer in [0, 2]";
    constexpr int policies[] = {2, 1, 3};
    return policies[policy->value];
  }
  return 2; // __musa::CACHE_NORMAL
}

int GetLsuPolicy(const CopyNode &op, const char *key, int maximum,
                 int default_value) {
  if (auto value = op.annotations.Get(key)) {
    const auto *hint = value->as<IntImmNode>();
    ICHECK(hint && hint->value >= 0 && hint->value <= maximum)
        << key << " must be an integer immediate in [0, " << maximum << "]";
    return static_cast<int>(hint->value);
  }
  return default_value;
}

Stmt WithCopyLoadHints(const CopyNode &op, Stmt body) {
  if (auto value = op.annotations.Get("force_async_copy")) {
    if (is_const_int(Downcast<PrimExpr>(value.value()), 1)) {
      body = AttrStmt(Integer(0), kForceMUSAAsyncCopy, Integer(1), body);
    }
  }
  if (PreferSyncCopy(op) && IsGlobalBuffer(op.src) && IsSharedBuffer(op.dst)) {
    body = AttrStmt(Integer(0), kDisableMUSAAutoAsyncCopy, Integer(1), body);
  }
  if (HasLsuCacheHint(op)) {
    Array<PrimExpr> fields{
        op.src->data,
        Integer(GetLsuPolicy(op, "inner_cache_policy", 5, 4)),
        Integer(GetLsuPolicy(op, "outer_cache_policy", 3, 2)),
        Integer(GetLsuPolicy(op, "lsu_chrnt", 1, 0)),
        Integer(GetLsuPolicy(op, "lsu_l2", 1, 0)),
        Integer(GetLsuPolicy(op, "lsu_volatile", 1, 0))};
    return AttrStmt(fields, kLsuCopyHints, Integer(1), body);
  }
  return WithSourceRobustDesc(op, body);
}

bool CanLowerTmeTensorCopy(const Buffer &global_buffer,
                           const Array<Range> &global_range,
                           const Array<Range> &shared_range,
                           arith::Analyzer *analyzer);

// A TME tile supplies only a shared base address, not a shared row stride.
// A narrower multi-row region cannot be packed into a wider root buffer.
bool IsDenseTmeSharedRegion(const Buffer &buffer, const Array<Range> &region,
                            arith::Analyzer *analyzer) {
  if (region.size() != buffer->shape.size() ||
      (!buffer->strides.empty() && buffer->strides.size() != region.size()))
    return false;
  PrimExpr root_stride = Integer(1);
  PrimExpr tile_stride = Integer(1);
  for (int i = static_cast<int>(region.size()) - 1; i >= 0; --i) {
    PrimExpr stride =
        buffer->strides.empty() ? root_stride : buffer->strides[i];
    if (!analyzer->CanProveEqual(region[i]->extent, Integer(1)) &&
        !analyzer->CanProveEqual(stride, tile_stride))
      return false;
    root_stride *= buffer->shape[i];
    tile_stride *= region[i]->extent;
  }
  return true;
}

bool IsRuntimePointerTMECopy(const CopyNode &op) {
  auto value = op.annotations.Get(kRuntimePointerTMECopy);
  return value && is_const_int(Downcast<PrimExpr>(value.value()), 1);
}

bool CanLowerTmeBlockCopy(const CopyNode &op, const LayoutMap *layout_map,
                          arith::Analyzer *analyzer, bool check_bounds = true);
bool IsLinearTmeSharedLayout(const Buffer &buffer,
                             const LayoutMap *layout_map);
bool IsSupportedTmeSharedLayout(const Buffer &buffer,
                                const LayoutMap *layout_map);

bool CanWarpSpecializeTmeLoad(const CopyNode &op, Target target) {
  if (!TargetIsMP31(target) || !IsGlobalBuffer(op.src) ||
      !IsSharedBuffer(op.dst) || op.src->dtype != op.dst->dtype ||
      DisableTmaCopy(op) || PreferSyncCopy(op)) {
    return false;
  }
  if (GetSourceRobustDesc(op).defined()) {
    return false;
  }
  if (IsRuntimePointerTMECopy(op)) {
    arith::Analyzer analyzer;
    // Pre-WS classification has no enclosing loop bounds. Check the physical
    // copy pattern here; final lowering checks bounds with the scoped analyzer.
    return CanLowerTmeBlockCopy(op, nullptr, &analyzer, false);
  }
  Array<Range> versioned_shared_range;
  versioned_shared_range.push_back(Range::FromMinExtent(0, 1));
  for (const Range &range : op.dst_range) {
    versioned_shared_range.push_back(range);
  }
  arith::Analyzer analyzer;
  if (!IsDenseTmeSharedRegion(op.dst, op.dst_range, &analyzer))
    return false;
  return CanLowerTmeTensorCopy(op.src, op.src_range, versioned_shared_range,
                               &analyzer);
}

bool IsExplicitTmaCopy(const CopyNode &op) {
  if (auto value = op.annotations.Get("is_tma_copy")) {
    if (const auto *flag = value->as<IntImmNode>()) {
      return flag->value != 0;
    }
  }
  return false;
}

// Values are part of the stable MUSA descriptor ABI. Including musa.h in
// this host compiler translation unit conflicts with TileLang's CUDA stubs;
// the MP31 device template includes the authoritative toolkit header instead.
constexpr int kDescInt8 = 0;
constexpr int kDescUInt8 = 1;
constexpr int kDescInt16 = 2;
constexpr int kDescUInt16 = 3;
constexpr int kDescFloat16 = 4;
constexpr int kDescBFloat16 = 5;

SwizzleLayout GetSwizzleParams(const Buffer &shared_buffer,
                               const LowerArgs &args) {
  const SwizzleLayout no_swizzle{SwizzleGranularity::kNone,
                                 SwizzleStride::k256B, SwizzleLine::k256B};
  if (shared_buffer->shape.size() < 2) {
    return no_swizzle;
  }
  auto layout_it = args.layout_map.find(shared_buffer);
  if (layout_it == args.layout_map.end() ||
      IsLinearTmeSharedLayout(shared_buffer, &args.layout_map)) {
    return no_swizzle;
  }

  return AnalyzeSwizzleLayout(shared_buffer, (*layout_it).second);
}

int SwizzleBaseAlignment(const SwizzleLayout &swizzle) {
  // The software layout XORs relative addresses. A complete hardware swizzle
  // cycle at the allocation base makes that mapping match absolute addresses.
  const int cycle = static_cast<int>(swizzle.swizzle_line) *
                    static_cast<int>(swizzle.swizzle_stride) /
                    static_cast<int>(swizzle.swizzle_granularity);
  return std::max(256, cycle);
}

std::optional<int> GetPanelizedCols(const Buffer &shared_buffer,
                                    const LowerArgs &args) {
  if (!IsSharedBuffer(shared_buffer) || shared_buffer->shape.size() < 2) {
    return std::nullopt;
  }
  const SwizzleLayout swizzle = GetSwizzleParams(shared_buffer, args);
  if (swizzle.swizzle_granularity == SwizzleGranularity::kNone) {
    return std::nullopt;
  }
  const int64_t *cols = as_const_int(shared_buffer->shape.back());
  ICHECK(cols != nullptr)
      << "MP31 SQMMA panelized layout requires a constant continuous extent";
  const int panel_cols = swizzle.panel_cols;
  ICHECK_GT(panel_cols, 0);
  ICHECK_EQ(*cols % panel_cols, 0);
  if (panel_cols == *cols)
    return std::nullopt;
  return panel_cols;
}

std::vector<ObjectPtr<CopyNode>> SplitPanelizedCopy(const CopyNode &op,
                                                    const LowerArgs &args,
                                                    arith::Analyzer *analyzer) {
  const bool shared_is_dst = IsSharedBuffer(op.dst);
  const bool shared_is_src = IsSharedBuffer(op.src);
  if (shared_is_dst == shared_is_src) {
    return {};
  }
  const Buffer &shared_buffer = shared_is_dst ? op.dst : op.src;
  const auto panel_cols = GetPanelizedCols(shared_buffer, args);
  if (!panel_cols.has_value()) {
    return {};
  }

  const Array<Range> &shared_range =
      shared_is_dst ? op.dst_range : op.src_range;
  const Array<Range> &other_range = shared_is_dst ? op.src_range : op.dst_range;
  ICHECK(!shared_range.empty() && !other_range.empty());
  const int64_t *start = as_const_int(shared_range.back()->min);
  const int64_t *extent = as_const_int(shared_range.back()->extent);
  ICHECK(start != nullptr && extent != nullptr)
      << "MP31 SQMMA panel split requires a constant shared-memory "
         "continuous range";
  ICHECK(analyzer->CanProveEqual(shared_range.back()->extent,
                                 other_range.back()->extent))
      << "MP31 SQMMA panel split requires matching source and destination "
         "continuous extents";

  std::vector<ObjectPtr<CopyNode>> splits;
  int64_t consumed = 0;
  while (consumed < *extent) {
    const int64_t col = *start + consumed;
    const int64_t chunk =
        std::min<int64_t>(*panel_cols - col % *panel_cols, *extent - consumed);
    ObjectPtr<CopyNode> split = make_object<CopyNode>(op);
    Array<Range> src_range = split->src_range;
    Array<Range> dst_range = split->dst_range;
    const PrimExpr delta = Integer(consumed);
    src_range.Set(
        src_range.size() - 1,
        Range::FromMinExtent(src_range.back()->min + delta, Integer(chunk)));
    dst_range.Set(
        dst_range.size() - 1,
        Range::FromMinExtent(dst_range.back()->min + delta, Integer(chunk)));
    split->src_range = src_range;
    split->dst_range = dst_range;
    splits.push_back(std::move(split));
    consumed += chunk;
  }
  return splits;
}

// Express a compact full-matrix alias as a region of its physical backing.
// Alias layouts may have the backing rank and a nonzero leading coordinate;
// matching that projected layout as an independent matrix loses its origin.
ObjectPtr<CopyNode> ResolveTmeSharedAlias(const CopyNode &op,
                                          const LowerArgs &args,
                                          arith::Analyzer *analyzer) {
  const bool load = IsSharedBuffer(op.dst);
  const Buffer &alias = load ? op.dst : op.src;
  if (!alias->is_explicit_alias || alias->shape.size() != 2)
    return nullptr;
  PrimExpr plane = alias->shape[0] * alias->shape[1];
  if (!alias->strides.empty() &&
      (alias->strides.size() != 2 ||
       !analyzer->CanProveEqual(alias->strides[0], alias->shape[1]) ||
       !analyzer->CanProveEqual(alias->strides[1], 1)))
    return nullptr;
  for (const auto &[backing, layout] : args.layout_map) {
    if (!backing->data.same_as(alias->data) || backing->is_explicit_alias ||
        backing->dtype != alias->dtype || backing->shape.size() < 2 ||
        !backing->strides.empty())
      continue;
    const size_t rank = backing->shape.size();
    if (!analyzer->CanProveEqual(backing->shape[rank - 2], alias->shape[0]) ||
        !analyzer->CanProveEqual(backing->shape[rank - 1], alias->shape[1]))
      continue;
    PrimExpr offset = alias->elem_offset - backing->elem_offset;
    PrimExpr total = plane;
    for (size_t i = 0; i + 2 < rank; ++i)
      total *= backing->shape[i];
    if (!analyzer->CanProveEqual(FloorMod(offset, plane), 0) ||
        !analyzer->CanProve(offset >= 0) ||
        !analyzer->CanProve(offset + plane <= total))
      continue;
    const Array<Range> &tile = load ? op.dst_range : op.src_range;
    Array<Range> region;
    PrimExpr stride = total;
    for (size_t i = 0; i + 2 < rank; ++i) {
      stride = analyzer->Simplify(FloorDiv(stride, backing->shape[i]));
      region.push_back(Range::FromMinExtent(
          analyzer->Simplify(
              FloorMod(FloorDiv(offset, stride), backing->shape[i])),
          1));
    }
    region.push_back(tile[0]);
    region.push_back(tile[1]);
    // Preserve any independently annotated alias mapping. Only canonicalize
    // a view that is exactly the projection of this backing layout.
    auto alias_layout = args.layout_map.find(alias);
    if (alias_layout == args.layout_map.end())
      continue;
    auto vars = MakeLayoutVars(2);
    Array<PrimExpr> indices;
    for (size_t i = 0; i + 2 < rank; ++i)
      indices.push_back(region[i]->min);
    indices.push_back(vars[0]);
    indices.push_back(vars[1]);
    Layout expected(alias->shape, vars, layout->Forward(indices));
    if (!(*alias_layout).second->IsEqual(expected.get()))
      continue;
    auto resolved = make_object<CopyNode>(op);
    if (load) {
      resolved->dst = backing;
      resolved->dst_range = region;
    } else {
      resolved->src = backing;
      resolved->src_range = region;
    }
    return resolved;
  }
  return nullptr;
}

constexpr int kDescInt32 = 6;
constexpr int kDescUInt32 = 7;
constexpr int kDescFloat32 = 8;
constexpr int kDescInt64 = 10;
constexpr int kDescUInt64 = 11;
constexpr int kDescFloat64 = 12;

PrimExpr GetTmaBarrier(const CopyNode &op) {
  auto value = op.annotations.Get("barrier");
  ICHECK(value) << "T.tma_copy() load requires a barrier argument on MP31";
  auto barrier = value->as<PrimExprNode>();
  ICHECK(barrier) << "T.tma_copy() barrier annotation must be a PrimExpr";
  return GetRef<PrimExpr>(barrier);
}

int GetTmaDescriptorDataType(DataType dtype) {
  // MUSA TME descriptors have no native FP8 data type. FP8 values are
  // byte-preserving for TME, so describe them as UINT8 in the descriptor.
  if (dtype.is_float8()) {
    return kDescUInt8;
  }
  if (dtype.is_bfloat16()) {
    return kDescBFloat16;
  }
  if (dtype.is_float()) {
    switch (dtype.bits()) {
    case 16:
      return kDescFloat16;
    case 32:
      return kDescFloat32;
    case 64:
      return kDescFloat64;
    default:
      break;
    }
  }
  if (dtype.is_int()) {
    switch (dtype.bits()) {
    case 8:
      return kDescInt8;
    case 16:
      return kDescInt16;
    case 32:
      return kDescInt32;
    case 64:
      return kDescInt64;
    default:
      break;
    }
  }
  if (dtype.is_uint()) {
    switch (dtype.bits()) {
    case 8:
      return kDescUInt8;
    case 16:
      return kDescUInt16;
    case 32:
      return kDescUInt32;
    case 64:
      return kDescUInt64;
    default:
      break;
    }
  }
  LOG(FATAL) << "MP31 TME does not support descriptor dtype " << dtype;
  return 0;
}

Array<PrimExpr> Reverse(const Array<PrimExpr> &values) {
  Array<PrimExpr> result;
  result.reserve(values.size());
  for (auto it = values.rbegin(); it != values.rend(); ++it) {
    result.push_back(*it);
  }
  return result;
}

Array<PrimExpr> ReverseRanges(const Array<Range> &ranges, bool extent) {
  Array<PrimExpr> values;
  values.reserve(ranges.size());
  for (auto it = ranges.rbegin(); it != ranges.rend(); ++it) {
    values.push_back(extent ? (*it)->extent : (*it)->min);
  }
  return values;
}

bool AlignTmeSharedRangeToGlobal(const Array<Range> &global_range,
                                 const Array<Range> &shared_range,
                                 arith::Analyzer *analyzer,
                                 Array<Range> *aligned_shared_range) {
  aligned_shared_range->clear();
  aligned_shared_range->reserve(global_range.size());

  size_t global_dim = 0;
  size_t shared_dim = 0;
  while (global_dim < global_range.size() && shared_dim < shared_range.size()) {
    const Range &global = global_range[global_dim];
    const Range &shared = shared_range[shared_dim];
    if (analyzer->CanProveEqual(shared->extent, Integer(1))) {
      ++shared_dim;
      continue;
    }
    if (analyzer->CanProveEqual(global->extent, Integer(1))) {
      aligned_shared_range->push_back(Range::FromMinExtent(0, 1));
      ++global_dim;
      continue;
    }
    if (!analyzer->CanProveEqual(global->extent, shared->extent)) {
      return false;
    }
    aligned_shared_range->push_back(shared);
    ++global_dim;
    ++shared_dim;
  }

  while (shared_dim < shared_range.size()) {
    if (!analyzer->CanProveEqual(shared_range[shared_dim]->extent,
                                 Integer(1))) {
      return false;
    }
    ++shared_dim;
  }
  while (global_dim < global_range.size()) {
    if (!analyzer->CanProveEqual(global_range[global_dim]->extent,
                                 Integer(1))) {
      return false;
    }
    aligned_shared_range->push_back(Range::FromMinExtent(0, 1));
    ++global_dim;
  }
  return aligned_shared_range->size() == global_range.size();
}

struct LoweredTMEDesc {
  PrimExpr descriptor;
  Array<PrimExpr> global_coords;
  Array<PrimExpr> box_dims;
};

bool TmaDescriptorSupportsDataType(DataType dtype) {
  if (dtype.is_bfloat16() || dtype.is_float8()) {
    return true;
  }
  if (dtype.is_float()) {
    return dtype.bits() == 16 || dtype.bits() == 32 || dtype.bits() == 64;
  }
  if (dtype.is_int() || dtype.is_uint()) {
    return dtype.bits() == 8 || dtype.bits() == 16 || dtype.bits() == 32 ||
           dtype.bits() == 64;
  }
  return false;
}

std::optional<Array<PrimExpr>>
GetTmaGlobalStrideBytes(const Buffer &global_buffer,
                        arith::Analyzer *analyzer) {
  const size_t rank = global_buffer->shape.size();
  Array<PrimExpr> global_shape = Reverse(global_buffer->shape);
  Array<PrimExpr> global_stride;
  if (!global_buffer->strides.empty()) {
    global_stride = Reverse(global_buffer->strides);
  } else {
    PrimExpr stride = Integer(1);
    for (const PrimExpr &shape : global_shape) {
      global_stride.push_back(stride);
      stride = analyzer->Simplify(stride * shape);
    }
  }
  if (global_stride.size() != rank ||
      !analyzer->CanProveEqual(global_stride[0], Integer(1))) {
    return std::nullopt;
  }

  Array<PrimExpr> result;
  result.reserve(rank);
  for (size_t i = 0; i < rank; ++i) {
    PrimExpr stride =
        analyzer->Simplify(global_stride[i] * global_buffer->dtype.bytes());
    if (i != 0) {
      if (const auto *imm = stride.as<IntImmNode>()) {
        if (imm->value % 16 != 0) {
          return std::nullopt;
        }
      }
    }
    result.push_back(cast(DataType::UInt(64), stride));
  }
  return result;
}

bool CanLowerTmeTensorCopy(const Buffer &global_buffer,
                           const Array<Range> &global_range,
                           const Array<Range> &shared_range,
                           arith::Analyzer *analyzer) {
  const size_t rank = global_range.size();
  if (rank < 1 || rank > 5 || global_buffer->shape.size() != rank ||
      !TmaDescriptorSupportsDataType(global_buffer->dtype) ||
      !GetTmaGlobalStrideBytes(global_buffer, analyzer).has_value()) {
    return false;
  }

  Array<Range> aligned_shared_range;
  if (!AlignTmeSharedRangeToGlobal(global_range, shared_range, analyzer,
                                   &aligned_shared_range)) {
    return false;
  }
  // Match develop's automatic bulk-copy eligibility: a tensor tile's
  // contiguous dimension must contain whole 16-byte units. A 4x4 FP16
  // tile, for example, must not enter the TME/WS path just because its
  // global row stride is aligned. Normal copies retain their SIMT/async
  // fallback instead of issuing an unsupported tensor transfer.
  PrimExpr inner_bytes =
      aligned_shared_range.back()->extent * global_buffer->dtype.bytes();
  return analyzer->CanProveEqual(FloorMod(inner_bytes, 16), 0);
}

bool CanAutoSelectTmeStore(const CopyNode &op, const CopyAnalysisContext &ctx) {
  if (IsRuntimePointerTMECopy(op)) {
    return TargetIsMP31(ctx.target) && IsSharedBuffer(op.src) &&
           IsGlobalBuffer(op.dst) &&
           CanLowerTmeBlockCopy(op, ctx.layout_map, ctx.analyzer);
  }
  return TargetIsMP31(ctx.target) && IsSharedBuffer(op.src) &&
         IsGlobalBuffer(op.dst) && op.src->dtype == op.dst->dtype &&
         IsSupportedTmeSharedLayout(op.src, ctx.layout_map) &&
         IsDenseTmeSharedRegion(op.src, op.src_range, ctx.analyzer) &&
         CanLowerTmeTensorCopy(op.dst, op.dst_range, op.src_range,
                               ctx.analyzer);
}

struct TMEBlockRegion {
  PrimExpr offset;
  PrimExpr elements;
};

// A multidimensional region is a single block only when its physical strides
// match the flattened tile. This also handles explicit (e.g. padded) strides:
// a single row can be contiguous even when the complete tensor is not.
std::optional<TMEBlockRegion> GetTmeBlockRegion(const Buffer &buffer,
                                                const Array<Range> &region,
                                                arith::Analyzer *analyzer,
                                                bool check_bounds = true) {
  if (region.size() != buffer->shape.size() || region.empty()) {
    return std::nullopt;
  }
  Array<PrimExpr> strides = buffer->strides;
  if (strides.empty()) {
    PrimExpr stride = IntImm(DataType::Int(64), 1);
    strides.resize(region.size());
    for (int i = static_cast<int>(region.size()) - 1; i >= 0; --i) {
      strides.Set(i, stride);
      stride *= buffer->shape[i];
    }
  }
  if (strides.size() != region.size()) {
    return std::nullopt;
  }
  PrimExpr offset = IntImm(DataType::Int(64), 0);
  PrimExpr elements = IntImm(DataType::Int(64), 1);
  for (int i = static_cast<int>(region.size()) - 1; i >= 0; --i) {
    const Range &range = region[i];
    if (!analyzer->CanProve(range->extent > 0) ||
        (check_bounds && (!analyzer->CanProve(range->min >= 0) ||
                          !analyzer->CanProve(range->min + range->extent <=
                                              buffer->shape[i]))) ||
        (!analyzer->CanProveEqual(range->extent, 1) &&
         !analyzer->CanProveEqual(strides[i], elements))) {
      return std::nullopt;
    }
    offset += range->min * strides[i];
    elements *= range->extent;
  }
  return TMEBlockRegion{analyzer->Simplify(offset),
                        analyzer->Simplify(elements)};
}

bool IsLinearTmeSharedLayout(const Buffer &buffer,
                             const LayoutMap *layout_map) {
  if (!layout_map || !layout_map->count(buffer)) {
    return true;
  }
  const Layout &layout = (*layout_map)[buffer];
  if (layout->InputDim() != buffer->shape.size()) {
    return false;
  }
  arith::Analyzer analyzer;
  // A projected alias is linear in its physical storage, even when its
  // leading stride and origin differ from its compact logical shape.
  PrimExpr physical_index = buffer->elem_offset;
  PrimExpr compact_stride = 1;
  for (size_t i = buffer->shape.size(); i-- > 0;) {
    Var index = layout->InputVar(i);
    analyzer.Bind(index, Range::FromMinExtent(0, buffer->shape[i]));
    PrimExpr stride = buffer->strides.empty() ? compact_stride
                                              : buffer->strides[i];
    physical_index += index * stride;
    compact_stride *= buffer->shape[i];
  }
  auto matches = [&](const Array<PrimExpr> &physical_shape) {
    const auto &forward = layout->GetForwardIndex();
    if (forward.size() != physical_shape.size())
      return false;
    PrimExpr address = 0;
    for (size_t i = 0; i < forward.size(); ++i)
      address = address * physical_shape[i] + forward[i];
    return analyzer.CanProveEqual(address, physical_index);
  };
  if (matches(layout->OutputShape()))
    return true;
  if (buffer->is_explicit_alias) {
    // A subset view can have a smaller inferred coordinate range than the
    // allocation. Its output coordinates still use the backing plane pitch.
    for (const auto &[backing, backing_layout] : *layout_map) {
      if (backing->data.same_as(buffer->data) &&
          !backing->is_explicit_alias && backing->dtype == buffer->dtype &&
          matches(backing_layout->OutputShape()))
        return true;
    }
  }
  return false;
}

bool IsSupportedTmeSharedLayout(const Buffer &buffer,
                                const LayoutMap *layout_map) {
  if (IsLinearTmeSharedLayout(buffer, layout_map))
    return true;
  return AnalyzeSwizzleLayout(buffer, (*layout_map)[buffer])
             .swizzle_granularity != SwizzleGranularity::kNone;
}

bool CanLowerTmeBlockCopy(const CopyNode &op, const LayoutMap *layout_map,
                          arith::Analyzer *analyzer, bool check_bounds) {
  if (op.src->dtype != op.dst->dtype || op.src->dtype.bits() < 8 ||
      op.src->dtype.lanes() != 1 || op.src->dtype.is_bool()) {
    return false;
  }
  auto src = GetTmeBlockRegion(op.src, op.src_range, analyzer, check_bounds);
  auto dst = GetTmeBlockRegion(op.dst, op.dst_range, analyzer, check_bounds);
  if (!src || !dst || !analyzer->CanProveEqual(src->elements, dst->elements)) {
    return false;
  }
  const Buffer &shared = IsSharedBuffer(op.src) ? op.src : op.dst;
  if (!IsLinearTmeSharedLayout(shared, layout_map)) {
    return false;
  }
  const int element_bytes = op.src->dtype.bytes();
  PrimExpr bytes = src->elements * element_bytes;
  PrimExpr src_offset_bytes =
      (src->offset + op.src->elem_offset) * element_bytes;
  PrimExpr dst_offset_bytes =
      (dst->offset + op.dst->elem_offset) * element_bytes;
  // Block TME has no descriptor bounds/zero-fill. Require in-bounds regions
  // and 16-byte aligned offsets/sizes instead of changing T.copy semantics.
  return analyzer->CanProve(bytes <= IntImm(DataType::Int(64), 0xffffffffLL)) &&
         analyzer->CanProveEqual(FloorMod(bytes, make_const(bytes.dtype(), 16)),
                                 0) &&
         analyzer->CanProveEqual(
             FloorMod(src_offset_bytes,
                      make_const(src_offset_bytes.dtype(), 16)),
             0) &&
         analyzer->CanProveEqual(
             FloorMod(dst_offset_bytes,
                      make_const(dst_offset_bytes.dtype(), 16)),
             0);
}

PrimExpr MakeIm2ColTmaDescriptor(const Buffer &global_buffer,
                                 const Array<PrimExpr> &box_dims,
                                 const Array<PrimExpr> &global_stride_bytes) {
  size_t rank = global_buffer->shape.size();
  ICHECK(rank >= 3 && rank <= 5)
      << "MP31 TME im2col requires NWC, NHWC or NDHWC input";
  Array<PrimExpr> global_shape = Reverse(global_buffer->shape);
  TMEDesc desc{/*rank=*/rank,
               /*data_type=*/GetTmaDescriptorDataType(global_buffer->dtype),
               /*global_shape=*/global_shape,
               /*global_stride=*/global_stride_bytes,
               /*smem_box=*/box_dims,
               /*smem_stride=*/Array<PrimExpr>(rank, Integer(1)),
               /*global_addr=*/global_buffer->data,
               /*interleave=*/0,
               /*swizzle=*/0,
               /*l2_promotion=*/0,
               /*oob_fill=*/0};
  return Call(DataType::Handle(), create_tma_descriptor(),
              desc.EncodeCallArgs());
}

LoweredTMEDesc MakeTmaDescriptor(const Buffer &global_buffer,
                                 const Array<Range> &global_range,
                                 const Array<Range> &shared_range,
                                 arith::Analyzer *analyzer) {
  const size_t rank = global_range.size();
  ICHECK_GE(rank, 1U);
  ICHECK_LE(rank, 5U);
  Array<Range> logical_shared_range;
  ICHECK(AlignTmeSharedRangeToGlobal(global_range, shared_range, analyzer,
                                     &logical_shared_range))
      << "MP31 TME requires matching non-unit global/shared tile extents; "
         "unmatched dimensions must have extent one";

  // TME descriptors are expressed in bytes and use the innermost dimension
  // first. Restrict the first vertical slice to a row-major contiguous tile.
  // MP31 shared-memory swizzle is selected by the device TME instruction and
  // therefore does not change this global tensor descriptor.
  Array<PrimExpr> global_shape = Reverse(global_buffer->shape);
  Array<PrimExpr> global_coords = ReverseRanges(global_range, false);
  // Keep the descriptor's true global shape while the TME box follows the
  // normalized shared tile. Coordinates plus box dimensions may cross the
  // descriptor boundary; MP31 then fills those load elements with zero.
  Array<PrimExpr> box_dims = ReverseRanges(logical_shared_range, true);
  Array<PrimExpr> global_stride;
  if (!global_buffer->strides.empty()) {
    global_stride = Reverse(global_buffer->strides);
  } else {
    PrimExpr stride = 1;
    Array<PrimExpr> row_major;
    for (auto shape : global_shape) {
      row_major.push_back(stride);
      stride *= shape;
    }
    global_stride = row_major;
  }
  ICHECK_EQ(global_stride.size(), rank);
  ICHECK(is_one(global_stride[0]))
      << "MP31 TME load requires a contiguous innermost global dimension";

  Array<PrimExpr> global_stride_bytes;
  for (size_t i = 0; i < rank; ++i) {
    PrimExpr stride =
        analyzer->Simplify(global_stride[i] * global_buffer->dtype.bytes());
    if (i != 0) {
      if (auto imm = stride.as<IntImmNode>()) {
        ICHECK_EQ(imm->value % 16, 0)
            << "MP31 TME global stride must be 16-byte aligned, got " << stride;
      }
    }
    global_stride_bytes.push_back(cast(DataType::UInt(64), stride));
  }

  Array<PrimExpr> smem_stride;
  for (size_t i = 0; i < rank; ++i) {
    smem_stride.push_back(1);
  }
  TMEDesc desc{
      rank,
      GetTmaDescriptorDataType(global_buffer->dtype),
      global_shape,
      global_stride_bytes,
      box_dims,
      smem_stride,
      global_buffer->data,
      /*interleave=*/0,
      /*swizzle=*/0,
      /*l2_promotion=*/0,
      /*oob_fill=*/0,
  };
  PrimExpr descriptor =
      Call(DataType::Handle(), create_tma_descriptor(), desc.EncodeCallArgs());
  return {descriptor, global_coords, box_dims};
}

PrimExpr MakeTmaSharedPtr(const Buffer &shared_buffer,
                          const Array<Range> &shared_range,
                          const LowerArgs &args, arith::Analyzer *analyzer,
                          int rw_mask) {
  if (const auto panel_cols = GetPanelizedCols(shared_buffer, args)) {
    ICHECK(shared_buffer->strides.empty())
        << "MP31 SQMMA panelized TME copy does not support explicit shared "
           "strides";
    const size_t rank = shared_buffer->shape.size();
    ICHECK_EQ(rank, shared_range.size());
    ICHECK_GE(rank, 2U);
    const int64_t *rows = as_const_int(shared_buffer->shape[rank - 2]);
    const int64_t *cols = as_const_int(shared_buffer->shape[rank - 1]);
    ICHECK(rows != nullptr && cols != nullptr);
    const PrimExpr rows_expr = Integer(*rows);
    const PrimExpr cols_expr = Integer(*cols);
    const PrimExpr panel_cols_expr = Integer(*panel_cols);
    ICHECK(analyzer->CanProveEqual(shared_range[rank - 2]->min, 0))
        << "MP31 SQMMA panelized TME copy must start at matrix row zero";
    ICHECK(analyzer->CanProveEqual(shared_range[rank - 2]->extent, rows_expr))
        << "MP31 SQMMA panelized TME copy must cover the complete matrix row "
           "dimension";
    ICHECK(analyzer->CanProveEqual(
        FloorMod(shared_range[rank - 1]->min, panel_cols_expr), 0))
        << "MP31 SQMMA panelized TME copy must start at a physical panel "
           "boundary";
    ICHECK(analyzer->CanProveEqual(
        FloorMod(shared_range[rank - 1]->extent, panel_cols_expr), 0))
        << "MP31 SQMMA panelized TME copy must cover complete physical panels";

    PrimExpr leading_index = 0;
    for (size_t i = 0; i + 2 < rank; ++i) {
      leading_index =
          leading_index * shared_buffer->shape[i] + shared_range[i]->min;
    }
    const PrimExpr row = shared_range[rank - 2]->min;
    const PrimExpr col = shared_range[rank - 1]->min;
    const PrimExpr panel = FloorDiv(col, panel_cols_expr);
    const PrimExpr in_panel = FloorMod(col, panel_cols_expr);
    PrimExpr shared_offset = leading_index * rows_expr * cols_expr +
                             panel * rows_expr * panel_cols_expr +
                             row * panel_cols_expr + in_panel;
    PrimExpr shared_elements = 1;
    for (const Range &range : shared_range) {
      shared_elements *= range->extent;
    }
    return shared_buffer.access_ptr(rw_mask, DataType::Handle(), 1,
                                    analyzer->Simplify(shared_offset),
                                    shared_elements);
  }

  std::vector<PrimExpr> shared_strides;
  if (!shared_buffer->strides.empty()) {
    shared_strides.assign(shared_buffer->strides.begin(),
                          shared_buffer->strides.end());
  } else {
    PrimExpr stride = 1;
    for (auto it = shared_buffer->shape.rbegin();
         it != shared_buffer->shape.rend(); ++it) {
      shared_strides.insert(shared_strides.begin(), stride);
      stride *= *it;
    }
  }
  ICHECK_EQ(shared_strides.size(), shared_range.size());
  PrimExpr shared_offset = 0;
  PrimExpr shared_elements = 1;
  for (size_t i = 0; i < shared_range.size(); ++i) {
    shared_offset += shared_range[i]->min * shared_strides[i];
    shared_elements *= shared_range[i]->extent;
  }
  return shared_buffer.access_ptr(rw_mask, DataType::Handle(), 1, shared_offset,
                                  shared_elements);
}

PrimExpr MakeTmeLeaderCondition(const CopyNode &op, const LowerArgs &args) {
  if (auto scope = op.annotations.Get("leader_scope_threads")) {
    const auto *threads = scope->as<IntImmNode>();
    ICHECK(threads && threads->value > 0 && threads->value % 32 == 0)
        << "T.tma_copy leader_scope_threads must be a positive integer "
           "multiple of warp size (32)";
    return Call(DataType::Bool(), tl_shuffle_elect(),
                {Integer(threads->value)});
  }
  return EQ(args.thread_index, args.thread_bounds->min);
}

Stmt LowerTmaLoad(const CopyNode &op, const LowerArgs &args,
                  arith::Analyzer *analyzer) {
  ICHECK(TargetIsMP31(args.target))
      << "MP31 TME load requires an MP31 MUSA target, got " << args.target;
  ICHECK(IsGlobalBuffer(op.src) && IsSharedBuffer(op.dst))
      << "MP31 TME load only supports global-to-shared copies, got src="
      << op.src.scope() << ", dst=" << op.dst.scope();
  ICHECK_EQ(op.src->dtype, op.dst->dtype)
      << "MP31 TME load requires matching source and destination dtypes";
  ICHECK(IsDenseTmeSharedRegion(op.dst, op.dst_range, analyzer))
      << "MP31 TME load requires a dense shared-memory region";
  ICHECK(IsRuntimePointerTMECopy(op) ||
         IsSupportedTmeSharedLayout(op.dst, &args.layout_map))
      << "MP31 TME load requires a linear or supported hardware-swizzled "
         "shared layout";

  SwizzleLayout swizzle = GetSwizzleParams(op.dst, args);
  if (args.require_smem_alignment) {
    args.require_smem_alignment(
        op.dst->data, swizzle.swizzle_granularity == SwizzleGranularity::kNone
                          ? 16
                          : SwizzleBaseAlignment(swizzle));
  }

  PrimExpr barrier;
  if (IsExplicitTmaCopy(op)) {
    barrier = GetTmaBarrier(op);
  } else {
    ICHECK(args.alloc_mbarrier)
        << "T.copy TME load requires an mbarrier allocator";
    int barrier_index = args.alloc_mbarrier(1, "tme_copy_mbarrier");
    barrier =
        BufferLoad((*args.mbarrier_buffer).value(), {Integer(barrier_index)});
  }

  auto emit_load = [&](const CopyNode &part) -> Stmt {
    // Contiguous parameter-backed regions need no tensor descriptor either.
    // Swizzled, strided or out-of-bounds regions retain the tiled path.
    if (IsRuntimePointerTMECopy(part) ||
        CanLowerTmeBlockCopy(part, &args.layout_map, analyzer)) {
      ICHECK(CanLowerTmeBlockCopy(part, &args.layout_map, analyzer))
          << "Runtime-pointer TME requires contiguous, in-bounds global/shared "
             "regions with matching element counts, a linear shared layout, "
             "and 16-byte aligned offsets and byte count (at most 2^32-1)";
      auto region = GetTmeBlockRegion(part.src, part.src_range, analyzer);
      if (args.require_smem_alignment) {
        args.require_smem_alignment(part.dst->data, 16);
      }
      PrimExpr global_ptr = part.src.access_ptr(
          1, DataType::Handle(), 1, region->offset, region->elements);
      PrimExpr shared_ptr = MakeTmaSharedPtr(part.dst, part.dst_range, args,
                                             analyzer, /*rw_mask=*/2);
      return Evaluate(
          Call(DataType::Handle(), tma_load(),
               {shared_ptr, global_ptr, barrier,
                analyzer->Simplify(region->elements * part.src->dtype.bytes()),
                Integer(GetTmeCachePolicy(part, "inner_cache_policy")),
                Integer(GetTmeCachePolicy(part, "outer_cache_policy"))}));
    }
    LoweredTMEDesc lowered =
        MakeTmaDescriptor(part.src, part.src_range, part.dst_range, analyzer);
    PrimExpr shared_ptr =
        MakeTmaSharedPtr(part.dst, part.dst_range, args, analyzer,
                         /*rw_mask=*/2);
    Array<PrimExpr> tma_args;
    tma_args.push_back(lowered.descriptor);
    tma_args.push_back(barrier);
    tma_args.push_back(shared_ptr);
    tma_args.insert(tma_args.end(), lowered.global_coords.begin(),
                    lowered.global_coords.end());
    tma_args.insert(tma_args.end(), lowered.box_dims.begin(),
                    lowered.box_dims.end());
    tma_args.push_back(Integer(static_cast<int>(swizzle.swizzle_granularity)));
    tma_args.push_back(Integer(static_cast<int>(swizzle.swizzle_stride)));
    tma_args.push_back(Integer(static_cast<int>(swizzle.swizzle_line)));
    tma_args.push_back(Integer(GetTmeCachePolicy(part, "inner_cache_policy")));
    tma_args.push_back(Integer(GetTmeCachePolicy(part, "outer_cache_policy")));
    return Evaluate(Call(DataType::Handle(), tma_load(), tma_args));
  };

  const std::vector<ObjectPtr<CopyNode>> splits =
      SplitPanelizedCopy(op, args, analyzer);
  Array<Stmt> load_parts;
  if (splits.empty()) {
    load_parts.push_back(emit_load(op));
  } else {
    for (const ObjectPtr<CopyNode> &part : splits) {
      load_parts.push_back(emit_load(*part));
    }
  }
  Stmt load = load_parts.size() == 1 ? load_parts[0] : SeqStmt(load_parts);

  PrimExpr bytes = 1;
  for (const Range &range : op.dst_range) {
    bytes *= range->extent;
  }
  bytes = analyzer->Simplify(bytes * op.dst->dtype.bytes());
  Stmt expect = Evaluate(
      Call(DataType::Handle(), mbarrier_expect_tx(), {barrier, bytes}));
  load = SeqStmt({expect, load});
  PrimExpr leader = MakeTmeLeaderCondition(op, args);
  Stmt arrive = Evaluate(
      Call(DataType::Handle(), builtin::ptx_arrive_barrier(), {barrier}));
  if (IsExplicitTmaCopy(op)) {
    // Internal WS/prelude annotation: publish the stage from the same leader
    // that issued its expect_tx and TME loads. Public tma_copy does not arrive.
    if (auto emit_arrive = op.annotations.Get("emit_arrive")) {
      if (is_one(Downcast<PrimExpr>(emit_arrive.value()))) {
        load = SeqStmt({load, arrive});
      }
    }
    return IfThenElse(leader, load);
  }
  Stmt issue = IfThenElse(leader, SeqStmt({load, arrive}));
  Stmt wait = Evaluate(Call(DataType::Handle(), mbarrier_wait_parity(),
                            {barrier, args.mbar_phase_expr}));
  return SeqStmt({issue, wait});
}

Stmt LowerTmaStore(const CopyNode &op, const LowerArgs &args,
                   arith::Analyzer *analyzer) {
  ICHECK(IsDenseTmeSharedRegion(op.src, op.src_range, analyzer))
      << "MP31 TME store requires a dense shared-memory region";
  ICHECK(TargetIsMP31(args.target))
      << "MP31 TME store requires an MP31 MUSA target, got " << args.target;
  ICHECK(IsSharedBuffer(op.src) && IsGlobalBuffer(op.dst))
      << "MP31 TME store only supports shared-to-global copies, got src="
      << op.src.scope() << ", dst=" << op.dst.scope();
  ICHECK_EQ(op.src->dtype, op.dst->dtype)
      << "MP31 TME store requires matching source and destination dtypes";
  ICHECK(IsRuntimePointerTMECopy(op) ||
         IsSupportedTmeSharedLayout(op.src, &args.layout_map))
      << "MP31 TME store requires a linear or supported hardware-swizzled "
         "shared layout";

  SwizzleLayout swizzle = GetSwizzleParams(op.src, args);
  if (args.require_smem_alignment) {
    args.require_smem_alignment(
        op.src->data, swizzle.swizzle_granularity == SwizzleGranularity::kNone
                          ? 16
                          : SwizzleBaseAlignment(swizzle));
  }

  auto emit_store = [&](const CopyNode &part) -> Stmt {
    if (IsRuntimePointerTMECopy(part) ||
        CanLowerTmeBlockCopy(part, &args.layout_map, analyzer)) {
      ICHECK(CanLowerTmeBlockCopy(part, &args.layout_map, analyzer))
          << "Runtime-pointer TME requires contiguous, in-bounds global/shared "
             "regions with matching element counts, a linear shared layout, "
             "and 16-byte aligned offsets and byte count (at most 2^32-1)";
      auto region = GetTmeBlockRegion(part.dst, part.dst_range, analyzer);
      if (args.require_smem_alignment) {
        args.require_smem_alignment(part.src->data, 16);
      }
      PrimExpr global_ptr = part.dst.access_ptr(
          2, DataType::Handle(), 1, region->offset, region->elements);
      PrimExpr shared_ptr = MakeTmaSharedPtr(part.src, part.src_range, args,
                                             analyzer, /*rw_mask=*/1);
      return Evaluate(
          Call(DataType::Handle(), tma_store(),
               {global_ptr, shared_ptr,
                analyzer->Simplify(region->elements * part.dst->dtype.bytes()),
                Integer(GetTmeCachePolicy(part, "inner_cache_policy")),
                Integer(GetTmeCachePolicy(part, "outer_cache_policy"))}));
    }
    LoweredTMEDesc lowered =
        MakeTmaDescriptor(part.dst, part.dst_range, part.src_range, analyzer);
    PrimExpr shared_ptr =
        MakeTmaSharedPtr(part.src, part.src_range, args, analyzer,
                         /*rw_mask=*/1);
    Array<PrimExpr> tma_args;
    tma_args.push_back(lowered.descriptor);
    tma_args.push_back(shared_ptr);
    tma_args.insert(tma_args.end(), lowered.global_coords.begin(),
                    lowered.global_coords.end());
    tma_args.insert(tma_args.end(), lowered.box_dims.begin(),
                    lowered.box_dims.end());
    tma_args.push_back(Integer(static_cast<int>(swizzle.swizzle_granularity)));
    tma_args.push_back(Integer(static_cast<int>(swizzle.swizzle_stride)));
    tma_args.push_back(Integer(static_cast<int>(swizzle.swizzle_line)));
    tma_args.push_back(Integer(GetTmeCachePolicy(part, "inner_cache_policy")));
    tma_args.push_back(Integer(GetTmeCachePolicy(part, "outer_cache_policy")));
    return Evaluate(Call(DataType::Handle(), tma_store(), tma_args));
  };

  const std::vector<ObjectPtr<CopyNode>> splits =
      SplitPanelizedCopy(op, args, analyzer);
  Array<Stmt> store_parts;
  if (splits.empty()) {
    store_parts.push_back(emit_store(op));
  } else {
    for (const ObjectPtr<CopyNode> &part : splits) {
      store_parts.push_back(emit_store(*part));
    }
  }
  Stmt store = store_parts.size() == 1 ? store_parts[0] : SeqStmt(store_parts);
  Stmt commit = Evaluate(Call(DataType::Handle(), tma_store_arrive(), {}));
  Stmt issue =
      IfThenElse(MakeTmeLeaderCondition(op, args), SeqStmt({store, commit}));
  if (IsExplicitTmaCopy(op)) {
    return issue;
  }
  Stmt wait = Evaluate(
      Call(DataType::Handle(), tl::tma_store_wait(), {Integer(0), Integer(1)}));
  return SeqStmt({issue, wait});
}

Stmt LowerAsyncCopy(const CopyNode &op, const LowerArgs &lower_args,
                    arith::Analyzer *analyzer) {
  ICHECK(TargetMUSAHasAsyncCopy(lower_args.target))
      << "T.async_copy requires a MUSA target with async-copy support "
         "(mp_21 or newer). Got target="
      << lower_args.target;
  ICHECK(IsGlobalBuffer(op.src) && IsSharedBuffer(op.dst))
      << "T.async_copy only supports global-to-shared copies. Got src scope="
      << op.src.scope() << ", dst scope=" << op.dst.scope();
  ICHECK_EQ(op.src->dtype, op.dst->dtype)
      << "T.async_copy requires matching source and destination dtypes.";

  auto simt_loop = MakeSIMTCopyLoop(op, analyzer);
  Stmt lowered_loop;
  if (IsScalarRobustCopy(op)) {
    lowered_loop = simt_loop;
  } else {
    lowered_loop = LowerSIMTCopyLoop(op, lower_args, analyzer, simt_loop);
  }
  lowered_loop = WithSourceRobustDesc(op, lowered_loop);

  const bool explicit_async = IsExplicitAsyncCopy(op);
  const bool pipeline_managed = HasPipelineManagedAsyncAnnotation(op);
  if (explicit_async && IsScalarRobustCopy(op)) {
    // Resolve per-thread requests with the complete enclosing vector nest.
    // A commit inside that nest would prevent widening a scalar packet.
    return AttrStmt(op.dst->data, kExplicitMUSAScalarAsyncCopy, Integer(1),
                    lowered_loop);
  }
  auto injected =
      InjectMUSAAsyncCopy(lowered_loop, /*async_without_async_commit_wait=*/
                          explicit_async || pipeline_managed);
  if (!injected.injected_ptx_async_copy) {
    ICHECK(!explicit_async)
        << "T.async_copy requires an eligible global-to-shared vectorized "
           "copy; no SIMT fallback is allowed.";
    ICHECK(!PreferAsyncCopy(op))
        << "T.copy(prefer_instruction=\"cp_async\") requires an eligible "
           "global-to-shared vectorized copy; no SIMT fallback is allowed.";
    return lowered_loop;
  }

  if (explicit_async) {
    Stmt commit_group =
        Evaluate(Call(DataType::Handle(), builtin::ptx_commit_group(), {}));
    return SeqStmt({injected.stmt, commit_group});
  }

  // A pipeline-managed copy leaves commit/wait ownership to the enclosing
  // software pipeline.  A regular T.copy preference keeps synchronous copy
  // semantics; InjectMUSAAsyncCopy(false) has already appended commit+wait.
  return injected.stmt;
}

} // namespace

const char *CopyInstToString(CopyInst inst) {
  switch (inst) {
  case CopyInst::kNormal:
    return "normal";
  case CopyInst::kAsync:
    return "async";
  case CopyInst::kTMELoad:
    return "tme_load";
  case CopyInst::kTMEStore:
    return "tme_store";
  case CopyInst::kInvalid:
    return "invalid";
  }
  return "unknown";
}

bool CopyInstIsTME(CopyInst inst) {
  return inst == CopyInst::kTMELoad || inst == CopyInst::kTMEStore;
}

bool CopyInstIsTMEStore(CopyInst inst) { return inst == CopyInst::kTMEStore; }

bool CopyInstIsAsync(CopyInst inst) { return inst == CopyInst::kAsync; }

CopyInstSelection SelectCopyInstForLowering(const CopyNode &op,
                                            const CopyAnalysisContext &ctx) {
  const std::string preference = GetCopyPreference(op);
  if (HasLsuCacheHint(op)) {
    if (!TargetIsMP31(ctx.target)) {
      return {CopyInst::kInvalid, false, "LSU copy cache hints require MP31"};
    }
    if (!IsGlobalBuffer(op.src)) {
      return {CopyInst::kInvalid, false,
              "LSU cache hints require a global-memory source"};
    }
    const DataType dtype = op.src->dtype;
    const bool integer = (dtype.is_int() || dtype.is_uint()) &&
                         (dtype.bits() == 8 || dtype.bits() == 16 ||
                          dtype.bits() == 32 || dtype.bits() == 64);
    const bool floating =
        dtype.is_float16() || dtype.is_bfloat16() ||
        (dtype.is_float() && (dtype.bits() == 32 || dtype.bits() == 64));
    if (!dtype.is_scalar() || !(integer || floating)) {
      return {CopyInst::kInvalid, false,
              "LSU copy cache hints require a supported scalar source dtype"};
    }
    if (IsExplicitTmaCopy(op) || IsExplicitAsyncCopy(op) ||
        (!preference.empty() && preference != "sync") ||
        GetSourceRobustDesc(op).defined()) {
      return {CopyInst::kInvalid, false,
              "LSU cache hints require synchronous copy without TME, "
              "cp_async or src_robust_desc"};
    }
    return {CopyInst::kNormal, true, {}};
  }
  if (HasTmeCachePolicy(op) &&
      (DisableTmaCopy(op) || PreferSyncCopy(op) || PreferAsyncCopy(op) ||
       IsExplicitAsyncCopy(op) || GetSourceRobustDesc(op).defined())) {
    return {CopyInst::kInvalid, false,
            "TME cache policies require a TME copy and cannot be combined "
            "with sync, cp_async, disable_tma or src_robust_desc"};
  }
  if (!preference.empty() && preference != "tma" && preference != "cp_async" &&
      preference != "sync") {
    return {CopyInst::kInvalid, false,
            "Unknown copy prefer_instruction=\"" + preference + "\""};
  }
  if (GetSourceRobustDesc(op).defined()) {
    if (!IsGlobalBuffer(op.src)) {
      return {CopyInst::kInvalid, false,
              "src_robust_desc requires a global-memory source"};
    }
    if (op.src->dtype.bits() < 8 || op.src->dtype.is_bool()) {
      return {CopyInst::kInvalid, false,
              "Robust copy does not support packed sub-byte or boolean dtypes"};
    }
    if (IsExplicitTmaCopy(op) || PreferTmaCopy(op)) {
      return {CopyInst::kInvalid, false,
              "src_robust_desc is not supported by MP31 TME copy"};
    }
  }
  if (IsExplicitTmaCopy(op)) {
    if (!TargetIsMP31(ctx.target)) {
      return {CopyInst::kInvalid, false,
              "T.tma_copy() is currently supported only on MP31 MUSA "
              "targets"};
    }
    if (IsGlobalBuffer(op.src) && IsSharedBuffer(op.dst)) {
      return {CopyInst::kTMELoad, true, {}};
    }
    if (IsSharedBuffer(op.src) && IsGlobalBuffer(op.dst)) {
      return {CopyInst::kTMEStore, true, {}};
    }
    return {CopyInst::kInvalid, false,
            "T.tma_copy() only supports global-to-shared loads or "
            "shared-to-global stores on MP31"};
  }
  if (PreferTmaCopy(op) || HasTmeCachePolicy(op)) {
    if (DisableTmaCopy(op)) {
      return {CopyInst::kInvalid, false,
              "T.copy prefer_instruction=\"tma\" conflicts with "
              "disable_tma=True"};
    }
    if (!TargetIsMP31(ctx.target)) {
      return {CopyInst::kInvalid, false,
              "T.copy prefer_instruction=\"tma\" is supported only on MP31 "
              "MUSA targets"};
    }
    if (IsGlobalBuffer(op.src) && IsSharedBuffer(op.dst)) {
      return {CopyInst::kTMELoad, true, {}};
    }
    if (IsSharedBuffer(op.src) && IsGlobalBuffer(op.dst)) {
      return {CopyInst::kTMEStore, true, {}};
    }
    return {CopyInst::kInvalid, false,
            "T.copy prefer_instruction=\"tma\" only supports "
            "global-to-shared loads or shared-to-global stores on MP31"};
  }
  if (IsExplicitAsyncCopy(op) || PreferAsyncCopy(op)) {
    return {CopyInst::kAsync, true, {}};
  }
  if (PreferSyncCopy(op)) {
    return {CopyInst::kNormal, true, {}};
  }
  if (HasPipelineManagedAsyncAnnotation(op)) {
    return {CopyInst::kAsync, true, {}};
  }
  if (!DisableTmaCopy(op) && CanAutoSelectTmeStore(op, ctx)) {
    return {CopyInst::kTMEStore, true, {}};
  }
  return {CopyInst::kNormal, true, {}};
}

CopyInstSelection ClassifyWarpSpecializedProducerCopy(const CopyNode &op,
                                                      Target target) {
  if (HasLsuCacheHint(op)) {
    CopyAnalysisContext ctx{target, nullptr, nullptr, false};
    return SelectCopyInstForLowering(op, ctx);
  }
  if (HasTmeCachePolicy(op) &&
      (DisableTmaCopy(op) || PreferSyncCopy(op) || PreferAsyncCopy(op) ||
       IsExplicitAsyncCopy(op) || GetSourceRobustDesc(op).defined())) {
    return {CopyInst::kInvalid, false,
            "TME cache policies require a TME copy and cannot be combined "
            "with sync, cp_async, disable_tma or src_robust_desc"};
  }
  if (GetSourceRobustDesc(op).defined() &&
      (IsExplicitTmaCopy(op) || PreferTmaCopy(op))) {
    return {CopyInst::kInvalid, false,
            "src_robust_desc is not supported by MP31 TME copy"};
  }
  const std::string preference = GetCopyPreference(op);
  if (!preference.empty() && preference != "tma" && preference != "cp_async" &&
      preference != "sync") {
    return {CopyInst::kInvalid, false,
            "Unknown copy prefer_instruction=\"" + preference + "\""};
  }
  if (IsExplicitTmaCopy(op) || PreferTmaCopy(op) || HasTmeCachePolicy(op)) {
    if (!IsExplicitTmaCopy(op) && DisableTmaCopy(op)) {
      return {CopyInst::kInvalid, false,
              "T.copy prefer_instruction=\"tma\" conflicts with "
              "disable_tma=True"};
    }
    if (TargetIsMP31(target) && IsGlobalBuffer(op.src) &&
        IsSharedBuffer(op.dst)) {
      return {CopyInst::kTMELoad, true, {}};
    }
    return {CopyInst::kInvalid, false,
            "MP31 warp-specialized TME producer must copy global-to-shared"};
  }
  if (IsExplicitAsyncCopy(op) || PreferAsyncCopy(op)) {
    if (TargetMUSAHasAsyncCopy(target) && IsGlobalBuffer(op.src) &&
        IsSharedBuffer(op.dst) && op.src->dtype == op.dst->dtype) {
      return {CopyInst::kAsync, true, {}};
    }
    return {CopyInst::kInvalid, false,
            "MP31 warp-specialized async producer must be an eligible "
            "global-to-shared copy"};
  }
  if (PreferSyncCopy(op)) {
    return {CopyInst::kNormal, true, {}};
  }
  if (CanWarpSpecializeTmeLoad(op, target)) {
    return {CopyInst::kTMELoad, true, {}};
  }
  if (HasPipelineManagedAsyncAnnotation(op)) {
    return {CopyInst::kAsync, true, {}};
  }
  return {CopyInst::kNormal, true, {}};
}

bool IsPipelineManagedAsyncCopy(const CopyNode &op, Target target) {
  const std::string preference = GetCopyPreference(op);
  return !HasLsuCacheHint(op) && !IsExplicitTmaCopy(op) &&
         !IsExplicitAsyncCopy(op) && preference.empty() &&
         IsGlobalBuffer(op.src) && IsSharedBuffer(op.dst) &&
         op.src->dtype == op.dst->dtype && TargetMUSAHasAsyncCopy(target);
}

struct Copy {
  static LayoutMap InferLayout(const CopyNode &op,
                               const LayoutInferArgs &layout_args,
                               InferLevel level) {
    CopyAnalysisContext ctx{layout_args.target, &layout_args.layout_map,
                            layout_args.analyzer, true};
    CopyInstSelection selection = SelectCopyInstForLowering(op, ctx);
    ICHECK(selection.supported) << selection.reason;
    if (IsScalarRobustCopy(op) || IsScalarLsuCopy(op)) {
      return {};
    }
    return op.InferSIMTLayout(layout_args, level);
  }

  static Stmt Lower(const CopyNode &op, const LowerArgs &lower_args,
                    arith::Analyzer *analyzer) {
    CopyAnalysisContext ctx{lower_args.target, &lower_args.layout_map, analyzer,
                            true};
    CopyInstSelection selection = SelectCopyInstForLowering(op, ctx);
    ICHECK(selection.supported) << selection.reason;
    if (IsScalarRobustCopy(op) || IsScalarLsuCopy(op)) {
      return CopyInstIsAsync(selection.inst)
                 ? LowerAsyncCopy(op, lower_args, analyzer)
                 : WithCopyLoadHints(op, MakeSIMTCopyLoop(op, analyzer));
    }
    if (CopyInstIsTME(selection.inst)) {
      const auto resolved = ResolveTmeSharedAlias(op, lower_args, analyzer);
      const CopyNode &transfer = resolved ? *resolved : op;
      return CopyInstIsTMEStore(selection.inst)
                 ? LowerTmaStore(transfer, lower_args, analyzer)
                 : LowerTmaLoad(transfer, lower_args, analyzer);
    }
    const std::vector<ObjectPtr<CopyNode>> splits =
        SplitPanelizedCopy(op, lower_args, analyzer);
    if (splits.empty()) {
      if (CopyInstIsAsync(selection.inst)) {
        return LowerAsyncCopy(op, lower_args, analyzer);
      }
      return WithCopyLoadHints(op, LowerSyncCopy(op, lower_args, analyzer));
    }
    Array<Stmt> lowered;
    for (const ObjectPtr<CopyNode> &part : splits) {
      lowered.push_back(
          CopyInstIsAsync(selection.inst)
              ? LowerAsyncCopy(*part, lower_args, analyzer)
              : WithCopyLoadHints(*part,
                                  LowerSyncCopy(*part, lower_args, analyzer)));
    }
    return lowered.size() == 1 ? lowered[0] : SeqStmt(lowered);
  }
};

struct Im2Col {
  static Stmt Lower(const Im2ColOpNode &op, const LowerArgs &lower_args,
                    arith::Analyzer *analyzer) {
    ICHECK(TargetIsMP31(lower_args.target))
        << "T.im2col is supported only on MP31 MUSA targets";
    const Buffer &src = op.src_;
    const Buffer &dst_unmapped = op.dst_;
    const BufferRegion &dst_region = op.dstRegion_;
    ICHECK(src.scope() == "global")
        << "MP31 TME im2col requires a global input buffer";
    ICHECK(dst_unmapped.scope() == "shared" ||
           dst_unmapped.scope() == "shared.dyn")
        << "MP31 TME im2col requires a shared-memory destination";
    ICHECK_EQ(src->shape.size(), 4)
        << "MP31 TME im2col requires a 4D NHWC input";
    ICHECK_GE(dst_region->region.size(), 2)
        << "MP31 TME im2col destination must have at least two dimensions";
    ICHECK_EQ(dst_region->region.size(), dst_unmapped->shape.size())
        << "MP31 TME im2col requires a complete destination region rank";
    ICHECK(src->dtype == dst_unmapped->dtype)
        << "MP31 TME im2col requires matching source/destination dtypes";
    ICHECK(TmaDescriptorSupportsDataType(src->dtype))
        << "MP31 TME im2col does not support dtype " << src->dtype;

    int64_t kernel = op.kernel_;
    int64_t stride = op.stride_;
    int64_t dilation = op.dilation_;
    int64_t padding = op.padding_;
    ICHECK_GT(kernel, 0) << "MP31 TME im2col requires kernel > 0";
    ICHECK_GT(stride, 0) << "MP31 TME im2col requires stride > 0";
    ICHECK_GT(dilation, 0) << "MP31 TME im2col requires dilation > 0";
    ICHECK_GE(padding, 0) << "MP31 TME im2col requires padding >= 0";

    const size_t dst_rank = dst_region->region.size();
    PrimExpr block_m = dst_region->region[dst_rank - 2]->extent;
    PrimExpr block_k = dst_region->region[dst_rank - 1]->extent;
    PrimExpr transaction_bytes =
        analyzer->Simplify(block_m * block_k * dst_unmapped->dtype.bytes());
    PrimExpr channel_bytes =
        analyzer->Simplify(block_k * dst_unmapped->dtype.bytes());
    ICHECK(analyzer->CanProveEqual(floormod(channel_bytes, Integer(16)),
                                   Integer(0)))
        << "MP31 TME im2col requires block_K * dtype_bytes to be 16-byte "
           "aligned, got "
        << channel_bytes << " bytes";

    PrimExpr h = src->shape[1];
    PrimExpr w = src->shape[2];
    PrimExpr c = src->shape[3];
    // One MP31 im2col transaction cannot cross a kernel-position channel
    // slice. TileLang's c_step is a tile index, so C divisible by block_k
    // guarantees every legal tile starts and ends within one such slice.
    ICHECK(analyzer->CanProveEqual(floormod(c, block_k), Integer(0)))
        << "MP31 TME im2col requires input channels to be divisible by "
           "block_K";
    auto global_stride_bytes = GetTmaGlobalStrideBytes(src, analyzer);
    ICHECK(global_stride_bytes.has_value())
        << "MP31 TME im2col requires a contiguous innermost dimension and "
           "16-byte aligned outer strides";

    PrimExpr pad_term = Integer(2 * padding - dilation * (kernel - 1) - 1);
    PrimExpr p = analyzer->Simplify(floordiv(h + pad_term, stride) + 1);
    PrimExpr q = analyzer->Simplify(floordiv(w + pad_term, stride) + 1);
    PrimExpr m_start = analyzer->Simplify(op.nhw_step_ * block_m);
    PrimExpr k_start = analyzer->Simplify(op.c_step_ * block_k);
    PrimExpr rs = analyzer->Simplify(floordiv(k_start, c));
    PrimExpr kernel_r = analyzer->Simplify(floordiv(rs, kernel));
    PrimExpr kernel_s = analyzer->Simplify(floormod(rs, kernel));
    // MP31 packs the W/S kernel position in the low byte and H/R in the next
    // byte, matching the old architecture instruction contract.
    PrimExpr weight_pos =
        analyzer->Simplify(kernel_s + kernel_r * Integer(256));

    Array<PrimExpr> box_dims = {block_k, block_m, Integer(1), Integer(1)};
    PrimExpr descriptor =
        MakeIm2ColTmaDescriptor(src, box_dims, global_stride_bytes.value());
    Buffer shared = dst_unmapped;
    if (lower_args.buffer_remap.count(shared)) {
      shared = lower_args.buffer_remap.at(shared);
    }
    ICHECK(IsSupportedTmeSharedLayout(dst_unmapped, &lower_args.layout_map))
        << "MP31 TME im2col requires a linear or hardware-swizzled shared "
           "layout";
    ICHECK(IsDenseTmeSharedRegion(dst_unmapped, dst_region->region, analyzer))
        << "MP31 TME im2col requires a dense shared-memory region";
    ICHECK(!GetPanelizedCols(dst_unmapped, lower_args).has_value())
        << "MP31 TME im2col does not support panelized shared destinations";
    SwizzleLayout swizzle = GetSwizzleParams(dst_unmapped, lower_args);
    if (lower_args.require_smem_alignment) {
      lower_args.require_smem_alignment(
          shared->data, swizzle.swizzle_granularity == SwizzleGranularity::kNone
                            ? 128
                            : SwizzleBaseAlignment(swizzle));
    }

    PrimExpr shared_offset = Integer(0);
    PrimExpr shared_stride = Integer(1);
    for (size_t i = 0; i < dst_unmapped->shape.size(); ++i) {
      size_t axis = dst_unmapped->shape.size() - i - 1;
      shared_offset += dst_region->region[axis]->min * shared_stride;
      shared_stride *= dst_unmapped->shape[axis];
    }
    shared_offset = analyzer->Simplify(shared_offset);
    PrimExpr shared_ptr = shared.access_ptr(2, DataType::Handle(), 1,
                                            shared_offset, block_m * block_k);

    PrimExpr output_volume = analyzer->Simplify(p * q);
    Array<PrimExpr> block_pos = {
        analyzer->Simplify(floormod(k_start, c)),
        analyzer->Simplify(floormod(floormod(m_start, output_volume), q)),
        analyzer->Simplify(floordiv(floormod(m_start, output_volume), q)),
        analyzer->Simplify(floordiv(m_start, output_volume))};

    PrimExpr barrier;
    bool user_managed_barrier = false;
    if (auto user_barrier = op.annotations_.Get("barrier")) {
      barrier = Downcast<PrimExpr>(user_barrier.value());
      user_managed_barrier = true;
    } else {
      ICHECK(lower_args.alloc_mbarrier && lower_args.mbarrier_buffer != nullptr)
          << "MP31 TME im2col requires mbarrier allocation support";
      int barrier_slot =
          lower_args.alloc_mbarrier(1, std::string("im2col_mbarrier"));
      ICHECK(lower_args.mbarrier_buffer->defined());
      barrier = BufferLoad(lower_args.mbarrier_buffer->value(),
                           {IntImm(DataType::Int(32), barrier_slot)});
    }

    Array<PrimExpr> args = {
        descriptor,
        barrier,
        shared_ptr,
        block_k,
        block_m,
        block_pos[0],
        block_pos[1],
        block_pos[2],
        block_pos[3],
        weight_pos,
        p,
        q,
        Integer(padding * 257),
        Integer(65536 + stride * 257),
        Integer(65536 + dilation * 257),
        Integer(static_cast<int>(swizzle.swizzle_granularity)),
        Integer(static_cast<int>(swizzle.swizzle_stride)),
        Integer(static_cast<int>(swizzle.swizzle_line))};
    Stmt load =
        Evaluate(Call(DataType::Handle(), tma_load_im2col(), std::move(args)));
    Stmt expect = Evaluate(Call(DataType::Handle(), mbarrier_expect_tx(),
                                {barrier, transaction_bytes}));

    Array<Stmt> producer_seq{expect, load};
    if (user_managed_barrier) {
      if (auto emit_arrive = op.annotations_.Get("emit_arrive")) {
        if (Downcast<IntImm>(emit_arrive.value())->value != 0) {
          producer_seq.push_back(Evaluate(Call(
              DataType::Handle(), builtin::ptx_arrive_barrier(), {barrier})));
        }
      }
    } else {
      producer_seq.push_back(Evaluate(
          Call(DataType::Handle(), builtin::ptx_arrive_barrier(), {barrier})));
    }

    Stmt producer = IfThenElse(Call(DataType::Bool(), tl_shuffle_elect(),
                                    {lower_args.thread_bounds->extent}),
                               SeqStmt(producer_seq));
    if (user_managed_barrier) {
      return producer;
    }
    PrimExpr phase = lower_args.mbar_phase_expr;
    if (auto explicit_phase = GetAnnotatedMbarPhaseExpr(op.annotations_)) {
      phase = explicit_phase.value();
    }
    Stmt wait = Evaluate(
        Call(DataType::Handle(), mbarrier_wait_parity(), {barrier, phase}));
    return SeqStmt({producer, wait});
  }
};

// Share ordinary TME's physical panel and swizzle planning.
std::vector<ExplicitIm2ColTransfer>
PlanExplicitIm2ColTransfers(const ExplicitIm2ColNode &op, const LowerArgs &args,
                            arith::Analyzer *analyzer) {
  if (op.src->dtype.bits() < 8 || op.src->dtype.lanes() != 1 ||
      !TmaDescriptorSupportsDataType(op.src->dtype) ||
      !is_zero(op.src->elem_offset) ||
      args.bind_var_to_expr.count(op.src->data) ||
      !IsSupportedTmeSharedLayout(op.dst, &args.layout_map) ||
      !IsDenseTmeSharedRegion(op.dst, op.dst_region->region, analyzer))
    return {};
  auto global_stride = GetTmaGlobalStrideBytes(op.src, analyzer);
  if (!global_stride.has_value())
    return {};
  const size_t rank = op.dst_region->region.size();
  if (!analyzer->CanProveEqual(op.dim_c,
                               op.dst_region->region[rank - 1]->extent) ||
      !analyzer->CanProveEqual(op.dim_nx,
                               op.dst_region->region[rank - 2]->extent))
    return {};
  const int64_t *columns = as_const_int(op.dim_c);
  const int64_t *rows = as_const_int(op.dim_nx);
  if (!columns || !rows || *columns <= 0 || *rows <= 0 || *rows > 256 ||
      (*columns * op.src->dtype.bytes()) % 16 != 0)
    return {};
  auto panel_cols = GetPanelizedCols(op.dst, args);
  int64_t width = *columns;
  if (panel_cols) {
    width = *panel_cols;
    if (*columns % width != 0 ||
        !analyzer->CanProveEqual(op.dst_region->region[rank - 2]->min, 0) ||
        !analyzer->CanProveEqual(op.dim_nx, op.dst->shape[rank - 2]) ||
        !analyzer->CanProveEqual(
            floormod(op.dst_region->region[rank - 1]->min, Integer(width)), 0))
      return {};
  } else if (*columns * op.src->dtype.bytes() > 256) {
    // A partial narrow transfer cannot represent gaps between linear rows.
    // Only the physical SQMMA panel layout makes these splits contiguous.
    return {};
  }
  SwizzleLayout swizzle = GetSwizzleParams(op.dst, args);
  if (args.require_smem_alignment)
    args.require_smem_alignment(
        op.dst->data, swizzle.swizzle_granularity == SwizzleGranularity::kNone
                          ? 128
                          : SwizzleBaseAlignment(swizzle));
  std::vector<ExplicitIm2ColTransfer> result;
  for (int64_t consumed = 0; consumed < *columns; consumed += width) {
    Array<Range> range = op.dst_region->region;
    range.Set(rank - 1,
              Range::FromMinExtent(range[rank - 1]->min + Integer(consumed),
                                   Integer(width)));
    Array<PrimExpr> box(op.src->shape.size(), Integer(1));
    box.Set(0, Integer(width));
    box.Set(1, op.dim_nx);
    result.push_back(
        {MakeIm2ColTmaDescriptor(op.src, box, global_stride.value()),
         MakeTmaSharedPtr(op.dst, range, args, analyzer, 2), Integer(consumed),
         Integer(width), swizzle});
  }
  return result;
}

} // namespace musa

namespace {

bool MatchMUSACopyTarget(Target target) { return TargetIsMUSA(target); }

bool CanPipelineMUSACopyAsAsync(const CopyNode &op, Target target) {
  musa::CopyAnalysisContext ctx{target, nullptr, nullptr, false};
  const auto selection = musa::SelectCopyInstForLowering(op, ctx);
  return (selection.supported && musa::CopyInstIsAsync(selection.inst)) ||
         musa::IsPipelineManagedAsyncCopy(op, target);
}

bool RegisterMUSACopy() {
  RegisterCopyImpl(CopyImpl{
      "musa.Copy",
      MatchMUSACopyTarget,
      100,
      musa::Copy::InferLayout,
      musa::Copy::Lower,
      CanPipelineMUSACopyAsAsync,
  });
  return true;
}

const bool musa_copy_registered = RegisterMUSACopy();

bool RegisterMUSAIm2Col() {
  RegisterIm2ColImpl(Im2ColImpl{
      "musa.Im2Col",
      MatchMUSACopyTarget,
      100,
      musa::Im2Col::Lower,
  });
  return true;
}

const bool musa_im2col_registered = RegisterMUSAIm2Col();

} // namespace

} // namespace tl
} // namespace tvm
