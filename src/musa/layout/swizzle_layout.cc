#include "swizzle_layout.h"

#include <algorithm>

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/op.h>

namespace tvm {
namespace tl {
namespace musa {
using namespace ffi;
using namespace tirx;

namespace {

constexpr int kSQMMAMaxLeadingStrideBytes = 256;

// Alias propagation may express identical storage using a different output
// rank. Hardware descriptors consume byte addresses, not those coordinates.
bool HasSamePhysicalMapping(const Layout &layout, const Layout &candidate) {
  if (layout->IsEqual(candidate.get()))
    return true;
  if (!StructuralEqual()(layout->InputShape(), candidate->InputShape()))
    return false;
  arith::Analyzer analyzer;
  Array<PrimExpr> indices;
  for (size_t i = 0; i < layout->InputDim(); ++i) {
    Var index = layout->InputVar(i);
    analyzer.Bind(index, Range::FromMinExtent(0, layout->InputShape()[i]));
    indices.push_back(index);
  }
  return analyzer.CanProveEqual(layout->ForwardLinearized(indices),
                                candidate->ForwardLinearized(indices));
}

PrimExpr MakeSwizzledLinearIndex(PrimExpr row, PrimExpr col, int rows, int cols,
                                 int element_size, const SwizzleLayout &swizzle,
                                 PrimExpr plane_byte_offset) {
  const int element_bytes = element_size / 8;
  const int sg = static_cast<int>(swizzle.swizzle_granularity);
  const int ss = static_cast<int>(swizzle.swizzle_stride);
  const int sl = static_cast<int>(swizzle.swizzle_line);
  const int panel_cols =
      swizzle.panel_cols > 0
          ? swizzle.panel_cols
          : std::min(cols, kSQMMAMaxLeadingStrideBytes / element_bytes);
  ICHECK_LE(panel_cols * element_bytes, kSQMMAMaxLeadingStrideBytes);
  ICHECK_GT(panel_cols, 0);
  ICHECK_EQ(cols % panel_cols, 0)
      << "MP31 SQMMA swizzled continuous extent must be divisible by its "
         "256-byte panel width, got cols="
      << cols << ", panel_cols=" << panel_cols
      << ", element_size=" << element_size;

  PrimExpr panel = 0;
  PrimExpr col_in_panel = col;
  if (panel_cols != cols) {
    panel = FloorDiv(col, panel_cols);
    col_in_panel = FloorMod(col, panel_cols);
  }
  ICHECK_EQ(sl % element_bytes, 0);
  ICHECK_EQ(sg % element_bytes, 0);
  const int line_elements = sl / element_bytes;
  const int granule_elements = sg / element_bytes;
  // Keep element offsets in element units. Multiplying by element_bytes and
  // dividing again obscures consecutive lanes from the vector address proof,
  // especially when a 128-byte row shares a 256-byte swizzle line.
  PrimExpr addr = row * panel_cols + col_in_panel;
  PrimExpr line_id = FloorDiv(addr, line_elements);
  PrimExpr line_offset = FloorMod(addr, line_elements);
  // Hardware swizzles the absolute shared address. The allocation is aligned
  // to a full cycle; leading stages and panels may still start mid-cycle.
  PrimExpr base_line = FloorDiv(
      plane_byte_offset + panel * rows * panel_cols * element_bytes, sl);
  PrimExpr cycle_line_id = FloorMod(line_id + base_line, ss / sg);
  PrimExpr granule_id = FloorDiv(line_offset, granule_elements);
  PrimExpr granule_offset = FloorMod(line_offset, granule_elements);
  PrimExpr target_granule_id = granule_id ^ cycle_line_id;
  PrimExpr target_linear = line_id * line_elements +
                           target_granule_id * granule_elements +
                           granule_offset;
  if (panel_cols != cols) {
    target_linear = target_linear + panel * rows * panel_cols;
  }
  return target_linear;
}

} // namespace

Layout MakeSwizzleLayout(const tirx::Buffer &buffer,
                         const SwizzleLayout &swizzle) {
  ICHECK(buffer.defined()) << "Swizzle layout expects a defined buffer";
  ICHECK_GE(buffer->shape.size(), 2)
      << "Swizzle layout expects at least a 2D buffer, got rank="
      << buffer->shape.size();

  const size_t rank = buffer->shape.size();
  const int64_t *rows_ptr = as_const_int(buffer->shape[rank - 2]);
  const int64_t *cols_ptr = as_const_int(buffer->shape[rank - 1]);
  ICHECK(rows_ptr && cols_ptr)
      << "Swizzle layout requires constant buffer shape";
  const int rows = static_cast<int>(*rows_ptr);
  const int cols = static_cast<int>(*cols_ptr);
  const int element_size = buffer->dtype.bits();
  const int sg = static_cast<int>(swizzle.swizzle_granularity);
  const int ss = static_cast<int>(swizzle.swizzle_stride);
  const int sl = static_cast<int>(swizzle.swizzle_line);
  ICHECK_GT(rows, 0);
  ICHECK_GT(cols, 0);
  ICHECK_GT(element_size, 0);
  ICHECK_EQ(element_size % 8, 0)
      << "Swizzle layout element size must be byte-addressable";
  ICHECK_GT(sg, 0);
  ICHECK_GT(ss, 0);
  ICHECK_GT(sl, 0);
  ICHECK_EQ(ss % sg, 0) << "Swizzle stride must be divisible by granularity";

  auto input_vars = MakeLayoutVars(rank);
  Array<PrimExpr> output;
  output.reserve(rank);
  for (size_t i = 0; i + 2 < rank; ++i) {
    output.push_back(input_vars[i]);
  }
  Var row = input_vars[rank - 2], col = input_vars[rank - 1];
  PrimExpr leading_index = 0;
  for (size_t i = 0; i + 2 < rank; ++i)
    leading_index = leading_index * buffer->shape[i] + input_vars[i];
  PrimExpr target_linear =
      MakeSwizzledLinearIndex(row, col, rows, cols, element_size, swizzle,
                              leading_index * rows * cols * (element_size / 8));
  output.push_back(FloorDiv(target_linear, cols));
  output.push_back(FloorMod(target_linear, cols));
  return Layout(buffer->shape, input_vars, output);
}

SwizzleLayout AnalyzeSwizzleLayout(const tirx::Buffer &buffer,
                                   const Layout &layout) {
  if (!buffer.defined() || !layout.defined() || buffer->shape.size() < 2) {
    return {SwizzleGranularity::kNone, SwizzleStride::k256B,
            SwizzleLine::k256B};
  }
  const size_t rank = buffer->shape.size();
  const int64_t *rows_ptr = as_const_int(buffer->shape[rank - 2]);
  const int64_t *cols_ptr = as_const_int(buffer->shape[rank - 1]);
  if (rows_ptr == nullptr || cols_ptr == nullptr) {
    return {SwizzleGranularity::kNone, SwizzleStride::k256B,
            SwizzleLine::k256B};
  }
  const int rows = static_cast<int>(*rows_ptr);
  const int cols = static_cast<int>(*cols_ptr);
  const int element_size = buffer->dtype.bits();
  if (rows <= 0 || cols <= 0 || element_size <= 0 || element_size % 8 != 0) {
    return {SwizzleGranularity::kNone, SwizzleStride::k256B,
            SwizzleLine::k256B};
  }
  const int element_bytes = element_size / 8;
  const int max_panel = std::min(cols, 256 / element_bytes);
  for (SwizzleGranularity sg :
       {SwizzleGranularity::k16B, SwizzleGranularity::k32B,
        SwizzleGranularity::k64B, SwizzleGranularity::k128B}) {
    for (SwizzleStride ss : {SwizzleStride::k256B, SwizzleStride::k128B,
                             SwizzleStride::k64B, SwizzleStride::k32B}) {
      for (SwizzleLine sl : {SwizzleLine::k256B, SwizzleLine::k128B}) {
        // Equal stride/granularity is the identity permutation; linear
        // storage must retain the no-swizzle encoding.
        if (static_cast<int>(ss) <= static_cast<int>(sg))
          continue;
        SwizzleLayout swizzle{sg, ss, sl, max_panel};
        if (HasSamePhysicalMapping(layout, MakeSwizzleLayout(buffer, swizzle)))
          return swizzle;
      }
    }
  }
  // Element-unit expression for an explicitly panelized physical allocation.
  // Preserve the canonical full-row search above, including its nondefault
  // stride/line combinations.
  for (int panel_bytes = 256; panel_bytes >= 8; panel_bytes /= 2) {
    if (panel_bytes % element_bytes)
      continue;
    const int panel = panel_bytes / element_bytes;
    if (panel >= max_panel || cols % panel)
      continue;
    for (SwizzleGranularity sg :
         {SwizzleGranularity::k16B, SwizzleGranularity::k32B,
          SwizzleGranularity::k64B, SwizzleGranularity::k128B}) {
      SwizzleLayout swizzle{sg, SwizzleStride::k256B, SwizzleLine::k256B,
                            panel};
      if (HasSamePhysicalMapping(layout, MakeSwizzleLayout(buffer, swizzle)))
        return swizzle;
    }
  }
  // The legacy factory expresses the same hardware XOR in bytes and uses an
  // explicit continuity panel. Reconstruct that expression exactly; arbitrary
  // permutations must still fail. Staged legacy layouts omit the plane phase,
  // so only accept them when each plane starts at a complete swizzle cycle.
  for (int panel_bytes = 256; panel_bytes >= 8; panel_bytes /= 2) {
    if (panel_bytes % element_bytes)
      continue;
    const int panel = panel_bytes / element_bytes;
    if (panel > cols || cols % panel)
      continue;
    for (SwizzleGranularity sg :
         {SwizzleGranularity::k16B, SwizzleGranularity::k32B,
          SwizzleGranularity::k64B, SwizzleGranularity::k128B}) {
      const int granule = static_cast<int>(sg);
      const int cycle_bytes = 256 * (256 / granule);
      const int panel_size_bytes = rows * panel_bytes;
      if (panel_size_bytes < cycle_bytes && cycle_bytes % panel_size_bytes)
        continue;
      if (panel_size_bytes >= cycle_bytes && panel_size_bytes % cycle_bytes)
        continue;
      if (rank > 2 && rows * cols * element_bytes % cycle_bytes)
        continue;
      auto input_vars = MakeLayoutVars(rank);
      Var row = input_vars[rank - 2], col = input_vars[rank - 1];
      PrimExpr panel_id = FloorDiv(col, panel);
      PrimExpr address_bits =
          (row * panel + FloorMod(col, panel)) * element_size;
      PrimExpr address = FloorDiv(address_bits, 8);
      PrimExpr base_line =
          panel_size_bytes < cycle_bytes
              ? FloorDiv(FloorMod(panel_id, cycle_bytes / panel_size_bytes) *
                             panel_size_bytes,
                         256)
              : PrimExpr(0);
      PrimExpr line = FloorDiv(address, 256), offset = FloorMod(address, 256);
      PrimExpr swizzled = line * 256 +
                          (FloorDiv(offset, granule) ^
                           FloorMod(line + base_line, 256 / granule)) *
                              granule +
                          FloorMod(offset, granule);
      PrimExpr element =
          FloorDiv(swizzled * 8 + FloorMod(address_bits, 8), element_size);
      PrimExpr linear = panel_id * rows * panel + element;
      Array<PrimExpr> output;
      for (size_t i = 0; i + 2 < rank; ++i)
        output.push_back(input_vars[i]);
      output.push_back(FloorDiv(linear, cols));
      output.push_back(FloorMod(linear, cols));
      Layout candidate(buffer->shape, input_vars, output);
      if (HasSamePhysicalMapping(layout, candidate))
        return {sg, SwizzleStride::k256B, SwizzleLine::k256B, panel};
    }
  }
  // A compact reshape can put singleton axes between the matrix dimensions.
  // Analyze the equivalent matrix shape instead of treating every short row
  // as a separate swizzle plane. Keep the physical-address equivalence check.
  Array<PrimExpr> compact_shape;
  for (const PrimExpr &extent : buffer->shape) {
    if (!is_one(extent))
      compact_shape.push_back(extent);
  }
  if (buffer->strides.empty() && compact_shape.size() >= 2 &&
      compact_shape.size() < buffer->shape.size()) {
    auto product = [](const Array<PrimExpr> &shape) {
      PrimExpr size = Integer(1);
      for (const PrimExpr &extent : shape)
        size = size * extent;
      return size;
    };
    arith::Analyzer analyzer;
    if (analyzer.CanProveEqual(product(layout->InputShape()),
                               product(compact_shape))) {
      auto node = make_object<BufferNode>(*buffer.get());
      node->shape = compact_shape;
      return AnalyzeSwizzleLayout(Buffer(node), layout->Reshape(compact_shape));
    }
  }
  return {SwizzleGranularity::kNone, SwizzleStride::k256B, SwizzleLine::k256B};
}

TVM_FFI_STATIC_INIT_BLOCK() {
  tvm::ffi::reflection::GlobalDef().def(
      "tl.make_musa_swizzled_panel_layout",
      [](Buffer buffer, int panel, int granule) {
        ICHECK(granule == 16 || granule == 32 || granule == 64 ||
               granule == 128);
        ICHECK_GT(panel, 0);
        return MakeSwizzleLayout(
            buffer, {static_cast<SwizzleGranularity>(granule),
                     SwizzleStride::k256B, SwizzleLine::k256B, panel});
      });
  tvm::ffi::reflection::GlobalDef().def(
      "tl.musa_sqmma_layout_panel",
      [](Buffer buffer, Layout layout, bool k_major) {
        auto swizzle = AnalyzeSwizzleLayout(buffer, layout);
        const int sg = k_major ? 16 : buffer->dtype.bits() * 2;
        if (static_cast<int>(swizzle.swizzle_granularity) != sg ||
            swizzle.swizzle_stride != SwizzleStride::k256B ||
            swizzle.swizzle_line != SwizzleLine::k256B)
          return 0;
        return swizzle.panel_cols;
      });
}

} // namespace musa
} // namespace tl
} // namespace tvm
