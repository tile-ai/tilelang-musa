#pragma once

#include "tl_templates/musa/mp31/tme.h"

namespace tl {

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_load_im2col_1d(const MUtensorDescriptor &descriptor,
                                 uint32_t barrier_id, void *smem_ptr, int c,
                                 int w, int n, int dim_c, int dim_nw,
                                 int offset_w, int output_w, __musa::i3 conv,
                                 SwizzleLayout swizzle) {
  __musa::i2 dims = {dim_c, dim_nw};
  __musa::i3 coords = {c, w, n};
  // SDK memcpy_async does not expose cache hints. Use the MTCC builtin.
  __musa_tme_ld_im2col_3d(
      barrier_id, (void _AS3 *)smem_ptr,
      reinterpret_cast<unsigned long long>(&descriptor), dims, coords,
      static_cast<int>(static_cast<uint8_t>(offset_w)), output_w, conv,
      EncodeSwizzleGranularity(swizzle.swizzle_granularity),
      EncodeSwizzleStride(swizzle.swizzle_stride),
      EncodeSwizzleLine(swizzle.swizzle_line), __musa::SZ_NONE,
      static_cast<int>(inner_hint), static_cast<int>(outer_hint), 0);
}

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_load_im2col_2d(const MUtensorDescriptor &descriptor,
                                  uint32_t barrier_id, void *smem_ptr, int c,
                                  int w, int h, int n, int dim_c, int dim_nhw,
                                  int offset_w, int offset_h, __musa::i2 output,
                                  __musa::i3 conv, SwizzleLayout swizzle) {
  __musa::i2 dims = {dim_c, dim_nhw};
  __musa::i4 coords = {c, w, h, n};
  // Kernel positions occupy one unsigned byte per spatial axis.
  uint32_t position =
      static_cast<uint8_t>(offset_w) |
      (static_cast<uint32_t>(static_cast<uint8_t>(offset_h)) << 8);
  // SDK memcpy_async does not expose cache hints. Use the MTCC builtin.
  __musa_tme_ld_im2col_4d(
      barrier_id, (void _AS3 *)smem_ptr,
      reinterpret_cast<unsigned long long>(&descriptor), dims, coords,
      static_cast<int>(position), output, conv,
      EncodeSwizzleGranularity(swizzle.swizzle_granularity),
      EncodeSwizzleStride(swizzle.swizzle_stride),
      EncodeSwizzleLine(swizzle.swizzle_line), __musa::SZ_NONE,
      static_cast<int>(inner_hint), static_cast<int>(outer_hint), 0);
}

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void
tme_load_im2col_3d(const MUtensorDescriptor &descriptor, uint32_t barrier_id,
                   void *smem_ptr, int c, int w, int h, int d, int n, int dim_c,
                   int dim_nhwd, int offset_w, int offset_h, int offset_d,
                   __musa::i3 output, __musa::i3 conv, SwizzleLayout swizzle) {
  __musa::i2 dims = {dim_c, dim_nhwd};
  __musa::i5 coords = {c, w, h, d, n};
  uint32_t position =
      static_cast<uint8_t>(offset_w) |
      (static_cast<uint32_t>(static_cast<uint8_t>(offset_h)) << 8) |
      (static_cast<uint32_t>(static_cast<uint8_t>(offset_d)) << 16);
  // SDK memcpy_async does not expose cache hints. Use the MTCC builtin.
  __musa_tme_ld_im2col_5d(
      barrier_id, (void _AS3 *)smem_ptr,
      reinterpret_cast<unsigned long long>(&descriptor), dims, coords,
      static_cast<int>(position), output, conv,
      EncodeSwizzleGranularity(swizzle.swizzle_granularity),
      EncodeSwizzleStride(swizzle.swizzle_stride),
      EncodeSwizzleLine(swizzle.swizzle_line), __musa::SZ_NONE,
      static_cast<int>(inner_hint), static_cast<int>(outer_hint), 0);
}

} // namespace tl
