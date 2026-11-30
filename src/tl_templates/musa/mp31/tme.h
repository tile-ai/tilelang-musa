#pragma once

// MP31 TME device shim.
//
// Keep all MP31-specific instruction selection here; common MUSA templates
// must not include this header. Use SDK wrappers where available; tile copies
// use builtins because the SDK wrappers do not expose cache-policy arguments.

#ifndef __MUSACC_RTC__
#include <musa.h>
#endif

#include "tl_templates/musa/common/intrin.h"
#include "barrier.h"

namespace tl {

#ifndef TL_DEVICE
#define TL_DEVICE __forceinline__ __device__
#endif

enum class CacheHint : int {
  CACHE_NONE = 0,
  CACHE_ONCE = 1,
  CACHE_NORMAL = 2,
  CACHE_PERSIST = 3,
};

struct SwizzleLayout {
  // Values are byte sizes; the Encode* helpers below convert them to MTCC
  // enum encodings at the device API boundary.
  int swizzle_granularity;
  int swizzle_stride;
  int swizzle_line;
};

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_load(void *smem_ptr, const void *gmem_ptr,
                        uint32_t barrier_id, uint32_t bytes) {
  // SDK memcpy_async_blk adds transactions itself and does not expose MP31
  // cache hints. Lowering already emits expect_tx; issue only the builtin.
  // Keep cache controls in their legacy positions; omit the default offset.
  __musa_tme_ld_blk((void _AS3 *)smem_ptr, (const void _AS1 *)gmem_ptr, bytes,
                    barrier_id, __musa::SG_NONE, __musa::SS_256B,
                    __musa::SL_256B, __musa::SZ_NONE,
                    static_cast<int>(inner_hint), static_cast<int>(outer_hint),
                    0 /* l2_cache_policy */);
}

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_store(void *gmem_ptr, const void *smem_ptr, uint32_t bytes) {
  // SDK memcpy_blk does not expose MP31 cache hints; use the MTCC builtin.
  // The optional byte offset follows cache controls in newer SDKs.
  __musa_tme_st_blk((void _AS3 *)smem_ptr, (const void _AS1 *)gmem_ptr, bytes,
                    __musa::SG_NONE, __musa::SS_256B, __musa::SL_256B,
                    static_cast<int>(inner_hint), static_cast<int>(outer_hint),
                    0 /* l2_cache_policy */);
}

TL_DEVICE int EncodeSwizzleGranularity(int value) {
  switch (value) {
  case 16:
    return __musa::SG_16B;
  case 32:
    return __musa::SG_32B;
  case 64:
    return __musa::SG_64B;
  default:
    return __musa::SG_NONE;
  }
}

TL_DEVICE int EncodeSwizzleStride(int value) {
  switch (value) {
  case 32:
    return __musa::SS_32B;
  case 64:
    return __musa::SS_64B;
  case 128:
    return __musa::SS_128B;
  default:
    return __musa::SS_256B;
  }
}

TL_DEVICE int EncodeSwizzleLine(int value) {
  return value == 128 ? __musa::SL_128B : __musa::SL_256B;
}

TL_DEVICE void tme_barrier_record(int barrier_id) {
  __musa::async_barrier barrier(barrier_id);
}

TL_DEVICE void tme_barrier_init_arrival(int barrier_id, int arrive_count,
                                        int phase_id = 0) {
  auto barrier = make_async_barrier_ref(barrier_id);
  barrier.init_arrival(arrive_count, phase_id);
}

TL_DEVICE void tme_barrier_add_trans(int barrier_id, int trans_count) {
  auto barrier = make_async_barrier_ref(barrier_id);
  barrier.add_trans(trans_count);
}

TL_DEVICE void tme_barrier_arrive(int barrier_id) {
  // Complete shared-memory accesses before publishing the arrival.
  __threadfence_block();
  auto barrier = make_async_barrier_ref(barrier_id);
  barrier.arrive();
}

TL_DEVICE void tme_barrier_wait(int barrier_id, int phase_id) {
  auto barrier = make_async_barrier_ref(barrier_id);
  barrier.wait(phase_id);
  // Order shared-memory accesses after the completed producer/consumer phase.
  // This also protects buffer reuse when the consumer uses scalar FMA loads.
  __threadfence_block();
}

TL_DEVICE void prefetch_tma_descriptor(const MUtensorDescriptor &descriptor) {
  // The installed MTCC exposes descriptor prefetch through the public
  // prefetch wrapper; the newer tme_desc_prefetch wrapper is not available
  // in this toolkit yet.
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  ::prefetch(&descriptor);
#endif
}

TL_DEVICE void tme_load_im2col(const MUtensorDescriptor &descriptor,
                               int32_t barrier_id, void *smem_ptr,
                               int32_t range_c, int32_t range_npq, int32_t c,
                               int32_t q, int32_t p, int32_t n,
                               int32_t weight_pos, int32_t output_p,
                               int32_t output_q, int32_t conv_padding,
                               int32_t conv_stride, int32_t conv_dilation,
                               SwizzleLayout swizzle = {0, 256, 256}) {
  auto barrier = make_async_barrier_ref(barrier_id);
  __musa::memcpy_async(
      barrier, smem_ptr, &descriptor, __musa::i2{range_c, range_npq},
      __musa::i4{c, q, p, n}, 0, weight_pos, __musa::i2{output_q, output_p},
      __musa::i3{conv_padding, conv_stride, conv_dilation}, false,
      EncodeSwizzleGranularity(swizzle.swizzle_granularity),
      EncodeSwizzleStride(swizzle.swizzle_stride),
      EncodeSwizzleLine(swizzle.swizzle_line));
}

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_load(const MUtensorDescriptor &descriptor,
                        uint32_t barrier_id, void *smem_ptr, int coord0,
                        int dim0, SwizzleLayout swizzle) {
  // SDK memcpy_async has no cache-hint parameters; use the MTCC builtin.
  __musa_tme_ld_tile_1d(barrier_id, (void _AS3 *)smem_ptr,
                        reinterpret_cast<unsigned long long>(&descriptor), dim0,
                        coord0,
                        EncodeSwizzleGranularity(swizzle.swizzle_granularity),
                        EncodeSwizzleStride(swizzle.swizzle_stride),
                        EncodeSwizzleLine(swizzle.swizzle_line),
                        __musa::SZ_NONE, static_cast<int>(inner_hint),
                        static_cast<int>(outer_hint), 0 /* l2_cache_policy */);
}

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_load(const MUtensorDescriptor &descriptor,
                        uint32_t barrier_id, void *smem_ptr, int coord0,
                        int coord1, int dim0, int dim1, SwizzleLayout swizzle) {
  __musa::i2 coord = {coord0, coord1};
  __musa::i2 dims = {dim0, dim1};
  // SDK memcpy_async has no cache-hint parameters; use the MTCC builtin.
  __musa_tme_ld_tile_2d(barrier_id, (void _AS3 *)smem_ptr,
                        reinterpret_cast<unsigned long long>(&descriptor), dims,
                        coord,
                        EncodeSwizzleGranularity(swizzle.swizzle_granularity),
                        EncodeSwizzleStride(swizzle.swizzle_stride),
                        EncodeSwizzleLine(swizzle.swizzle_line),
                        __musa::SZ_NONE, static_cast<int>(inner_hint),
                        static_cast<int>(outer_hint), 0 /* l2_cache_policy */);
}

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_load(const MUtensorDescriptor &descriptor,
                        uint32_t barrier_id, void *smem_ptr, int coord0,
                        int coord1, int coord2, int dim0, int dim1, int dim2,
                        SwizzleLayout swizzle) {
  __musa::i3 coord = {coord0, coord1, coord2};
  __musa::i3 dims = {dim0, dim1, dim2};
  // SDK memcpy_async has no cache-hint parameters; use the MTCC builtin.
  __musa_tme_ld_tile_3d(barrier_id, (void _AS3 *)smem_ptr,
                        reinterpret_cast<unsigned long long>(&descriptor), dims,
                        coord,
                        EncodeSwizzleGranularity(swizzle.swizzle_granularity),
                        EncodeSwizzleStride(swizzle.swizzle_stride),
                        EncodeSwizzleLine(swizzle.swizzle_line),
                        __musa::SZ_NONE, static_cast<int>(inner_hint),
                        static_cast<int>(outer_hint), 0 /* l2_cache_policy */);
}

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_load(const MUtensorDescriptor &descriptor,
                        uint32_t barrier_id, void *smem_ptr, int coord0,
                        int coord1, int coord2, int coord3, int dim0, int dim1,
                        int dim2, int dim3, SwizzleLayout swizzle) {
  __musa::i4 coord = {coord0, coord1, coord2, coord3};
  __musa::i4 dims = {dim0, dim1, dim2, dim3};
  // SDK memcpy_async has no cache-hint parameters; use the MTCC builtin.
  __musa_tme_ld_tile_4d(barrier_id, (void _AS3 *)smem_ptr,
                        reinterpret_cast<unsigned long long>(&descriptor), dims,
                        coord,
                        EncodeSwizzleGranularity(swizzle.swizzle_granularity),
                        EncodeSwizzleStride(swizzle.swizzle_stride),
                        EncodeSwizzleLine(swizzle.swizzle_line),
                        __musa::SZ_NONE, static_cast<int>(inner_hint),
                        static_cast<int>(outer_hint), 0 /* l2_cache_policy */);
}

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_load(const MUtensorDescriptor &descriptor,
                        uint32_t barrier_id, void *smem_ptr, int coord0,
                        int coord1, int coord2, int coord3, int coord4,
                        int dim0, int dim1, int dim2, int dim3, int dim4,
                        SwizzleLayout swizzle) {
  __musa::i5 coord = {coord0, coord1, coord2, coord3, coord4};
  __musa::i5 dims = {dim0, dim1, dim2, dim3, dim4};
  // SDK memcpy_async has no cache-hint parameters; use the MTCC builtin.
  __musa_tme_ld_tile_5d(barrier_id, (void _AS3 *)smem_ptr,
                        reinterpret_cast<unsigned long long>(&descriptor), dims,
                        coord,
                        EncodeSwizzleGranularity(swizzle.swizzle_granularity),
                        EncodeSwizzleStride(swizzle.swizzle_stride),
                        EncodeSwizzleLine(swizzle.swizzle_line),
                        __musa::SZ_NONE, static_cast<int>(inner_hint),
                        static_cast<int>(outer_hint), 0 /* l2_cache_policy */);
}

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_store(const MUtensorDescriptor &descriptor,
                         const void *smem_ptr, int coord0, int dim0,
                         SwizzleLayout swizzle) {
  // SDK memcpy has no cache-hint parameters; use the MTCC builtin.
  __musa_tme_st_1d(
      (void _AS3 *)smem_ptr, reinterpret_cast<unsigned long long>(&descriptor),
      dim0, coord0, EncodeSwizzleGranularity(swizzle.swizzle_granularity),
      EncodeSwizzleStride(swizzle.swizzle_stride),
      EncodeSwizzleLine(swizzle.swizzle_line), static_cast<int>(inner_hint),
      static_cast<int>(outer_hint), 1 /* l2_cache_policy */);
}

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_store(const MUtensorDescriptor &descriptor,
                         const void *smem_ptr, int coord0, int coord1, int dim0,
                         int dim1, SwizzleLayout swizzle) {
  __musa::i2 coord = {coord0, coord1};
  __musa::i2 dims = {dim0, dim1};
  // SDK memcpy has no cache-hint parameters; use the MTCC builtin.
  __musa_tme_st_2d(
      (void _AS3 *)smem_ptr, reinterpret_cast<unsigned long long>(&descriptor),
      dims, coord, EncodeSwizzleGranularity(swizzle.swizzle_granularity),
      EncodeSwizzleStride(swizzle.swizzle_stride),
      EncodeSwizzleLine(swizzle.swizzle_line), static_cast<int>(inner_hint),
      static_cast<int>(outer_hint), 1 /* l2_cache_policy */);
}

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_store(const MUtensorDescriptor &descriptor,
                         const void *smem_ptr, int coord0, int coord1,
                         int coord2, int dim0, int dim1, int dim2,
                         SwizzleLayout swizzle) {
  __musa::i3 coord = {coord0, coord1, coord2};
  __musa::i3 dims = {dim0, dim1, dim2};
  // SDK memcpy has no cache-hint parameters; use the MTCC builtin.
  __musa_tme_st_3d(
      (void _AS3 *)smem_ptr, reinterpret_cast<unsigned long long>(&descriptor),
      dims, coord, EncodeSwizzleGranularity(swizzle.swizzle_granularity),
      EncodeSwizzleStride(swizzle.swizzle_stride),
      EncodeSwizzleLine(swizzle.swizzle_line), static_cast<int>(inner_hint),
      static_cast<int>(outer_hint), 1 /* l2_cache_policy */);
}

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_store(const MUtensorDescriptor &descriptor,
                         const void *smem_ptr, int coord0, int coord1,
                         int coord2, int coord3, int dim0, int dim1, int dim2,
                         int dim3, SwizzleLayout swizzle) {
  __musa::i4 coord = {coord0, coord1, coord2, coord3};
  __musa::i4 dims = {dim0, dim1, dim2, dim3};
  // SDK memcpy has no cache-hint parameters; use the MTCC builtin.
  __musa_tme_st_4d(
      (void _AS3 *)smem_ptr, reinterpret_cast<unsigned long long>(&descriptor),
      dims, coord, EncodeSwizzleGranularity(swizzle.swizzle_granularity),
      EncodeSwizzleStride(swizzle.swizzle_stride),
      EncodeSwizzleLine(swizzle.swizzle_line), static_cast<int>(inner_hint),
      static_cast<int>(outer_hint), 1 /* l2_cache_policy */);
}

template <CacheHint inner_hint = CacheHint::CACHE_NORMAL,
          CacheHint outer_hint = CacheHint::CACHE_NORMAL>
TL_DEVICE void tme_store(const MUtensorDescriptor &descriptor,
                         const void *smem_ptr, int coord0, int coord1,
                         int coord2, int coord3, int coord4, int dim0, int dim1,
                         int dim2, int dim3, int dim4, SwizzleLayout swizzle) {
  __musa::i5 coord = {coord0, coord1, coord2, coord3, coord4};
  __musa::i5 dims = {dim0, dim1, dim2, dim3, dim4};
  // SDK memcpy has no cache-hint parameters; use the MTCC builtin.
  __musa_tme_st_5d(
      (void _AS3 *)smem_ptr, reinterpret_cast<unsigned long long>(&descriptor),
      dims, coord, EncodeSwizzleGranularity(swizzle.swizzle_granularity),
      EncodeSwizzleStride(swizzle.swizzle_stride),
      EncodeSwizzleLine(swizzle.swizzle_line), static_cast<int>(inner_hint),
      static_cast<int>(outer_hint), 1 /* l2_cache_policy */);
}

TL_DEVICE void tme_store_commit() {
  // MTCC currently exposes no public __musa wrapper for the MP31 TME store
  // commit instruction, so keep this builtin at the architecture boundary.
  __musa_tme_store_commit();
}

TL_DEVICE void tme_store_read_wait() {
  // MTCC currently exposes no public __musa wrapper for the MP31 TME store
  // read-wait instruction, so keep this builtin at the architecture boundary.
  __musa_tme_store_read_wait();
}

} // namespace tl
