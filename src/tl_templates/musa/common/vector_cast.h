#pragma once

#include "cvt.h"
#include "value_vector.h"

#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
#define TL_MUSA_NATIVE_CVT_ARCH 1
#else
#define TL_MUSA_NATIVE_CVT_ARCH 0
#endif

#define TL_MUSA_NATIVE_CVT_HAS(name)                                           \
  (TL_MUSA_NATIVE_CVT_ARCH && __has_builtin(name))

namespace tl {

using native_float2 = native_vector<float, 2>;
using native_float4 = native_vector<float, 4>;
using native_half2 = native_vector<local_half_t, 2>;
using native_half4 = native_vector<local_half_t, 4>;
using native_bfloat162 = native_vector<local_bfloat16_t, 2>;
using native_bfloat164 = native_vector<local_bfloat16_t, 4>;

// These vectors carry FP8 encodings, not integer numeric values.
using fp8_bits2 = unsigned char __attribute__((ext_vector_type(2)));
using fp8_bits4 = unsigned char __attribute__((ext_vector_type(4)));

// MUSA C conversion wrappers use SDK aggregates. Native overloads use
// compiler builtins until MUSA C exposes matching native-vector APIs.

TL_DEVICE native_float2 cvt_half_to_float_x2(native_half2 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_f162f32_rn_bst2)
  return __musa_f162f32_rn_bst2(in);
#else
  return bit_cast<native_float2>(cvt_half_to_float_x2(bit_cast<half2>(in)));
#endif
}

TL_DEVICE native_half2 cvt_float_to_half_x2(native_float2 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__builtin_convertvector)
  return __builtin_convertvector(in, native_half2);
#else
  return bit_cast<native_half2>(
      cvt_float_to_half_x2(bit_cast<float2>(in)));
#endif
}

TL_DEVICE native_float2 cvt_bfloat16_to_float_x2(native_bfloat162 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__builtin_convertvector)
  return __builtin_convertvector(in, native_float2);
#else
  return bit_cast<native_float2>(
      cvt_bfloat16_to_float_x2(bit_cast<__mt_bfloat162>(in)));
#endif
}

TL_DEVICE native_bfloat162 cvt_float_to_bfloat16_x2(native_float2 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__builtin_convertvector)
  return __builtin_convertvector(in, native_bfloat162);
#else
  return bit_cast<native_bfloat162>(
      cvt_float_to_bfloat16_x2(bit_cast<float2>(in)));
#endif
}

TL_DEVICE native_float4 cvt_half_to_float_x4(native_half4 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_f162f32_rn_bst4)
  return __musa_f162f32_rn_bst4(in);
#else
  const auto lo = cvt_half_to_float_x2(native_half2{in[0], in[1]});
  const auto hi = cvt_half_to_float_x2(native_half2{in[2], in[3]});
  return native_float4{lo[0], lo[1], hi[0], hi[1]};
#endif
}

TL_DEVICE native_half4 cvt_float_to_half_x4(native_float4 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__builtin_convertvector)
  return __builtin_convertvector(in, native_half4);
#else
  const auto lo = cvt_float_to_half_x2(native_float2{in[0], in[1]});
  const auto hi = cvt_float_to_half_x2(native_float2{in[2], in[3]});
  return native_half4{lo[0], lo[1], hi[0], hi[1]};
#endif
}

TL_DEVICE native_float4 cvt_bfloat16_to_float_x4(native_bfloat164 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__builtin_convertvector)
  return __builtin_convertvector(in, native_float4);
#else
  const auto lo = cvt_bfloat16_to_float_x2(native_bfloat162{in[0], in[1]});
  const auto hi = cvt_bfloat16_to_float_x2(native_bfloat162{in[2], in[3]});
  return native_float4{lo[0], lo[1], hi[0], hi[1]};
#endif
}

TL_DEVICE native_bfloat164 cvt_float_to_bfloat16_x4(native_float4 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__builtin_convertvector)
  return __builtin_convertvector(in, native_bfloat164);
#else
  const auto lo = cvt_float_to_bfloat16_x2(native_float2{in[0], in[1]});
  const auto hi = cvt_float_to_bfloat16_x2(native_float2{in[2], in[3]});
  return native_bfloat164{lo[0], lo[1], hi[0], hi[1]};
#endif
}

TL_DEVICE native_half2 cvt_fp8e4m3_to_half_x2(fp8_bits2 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_e4m32f16_rn_bst2)
  return __musa_e4m32f16_rn_bst2(in);
#else
  return bit_cast<native_half2>(
      cvt_fp8e4m3_to_half_x2(bit_cast<__mt_fp8x2_e4m3>(in)));
#endif
}

TL_DEVICE native_float2 cvt_fp8e4m3_to_float_x2(fp8_bits2 in) {
  return cvt_half_to_float_x2(cvt_fp8e4m3_to_half_x2(in));
}

TL_DEVICE fp8_bits2 cvt_half_to_fp8e4m3_x2(native_half2 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_f162e4m3_rn_bst2)
  return __musa_f162e4m3_rn_bst2(in);
#else
  return bit_cast<fp8_bits2>(
      cvt_half_to_fp8e4m3_x2(bit_cast<half2>(in)));
#endif
}

TL_DEVICE fp8_bits2 cvt_float_to_fp8e4m3_x2(native_float2 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_f2e4m3_rn_bst2)
  return __musa_f2e4m3_rn_bst2(in);
#else
  return bit_cast<fp8_bits2>(
      cvt_float_to_fp8e4m3_x2(bit_cast<float2>(in)));
#endif
}

TL_DEVICE native_half2 cvt_fp8e5m2_to_half_x2(fp8_bits2 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_e5m22f16_rn_bst2)
  return __musa_e5m22f16_rn_bst2(in);
#else
  return bit_cast<native_half2>(
      cvt_fp8e5m2_to_half_x2(bit_cast<__mt_fp8x2_e5m2>(in)));
#endif
}

TL_DEVICE native_float2 cvt_fp8e5m2_to_float_x2(fp8_bits2 in) {
  return cvt_half_to_float_x2(cvt_fp8e5m2_to_half_x2(in));
}

TL_DEVICE fp8_bits2 cvt_half_to_fp8e5m2_x2(native_half2 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_f162e5m2_rn_bst2)
  return __musa_f162e5m2_rn_bst2(in);
#else
  return bit_cast<fp8_bits2>(
      cvt_half_to_fp8e5m2_x2(bit_cast<half2>(in)));
#endif
}

TL_DEVICE fp8_bits2 cvt_float_to_fp8e5m2_x2(native_float2 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_f2e5m2_rn_bst2)
  return __musa_f2e5m2_rn_bst2(in);
#else
  return bit_cast<fp8_bits2>(
      cvt_float_to_fp8e5m2_x2(bit_cast<float2>(in)));
#endif
}

TL_DEVICE native_half4 cvt_fp8e4m3_to_half_x4(fp8_bits4 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_e4m32f16_rn_bst4)
  return __musa_e4m32f16_rn_bst4(in);
#else
  const auto lo = cvt_fp8e4m3_to_half_x2(fp8_bits2{in[0], in[1]});
  const auto hi = cvt_fp8e4m3_to_half_x2(fp8_bits2{in[2], in[3]});
  return native_half4{lo[0], lo[1], hi[0], hi[1]};
#endif
}

TL_DEVICE native_float4 cvt_fp8e4m3_to_float_x4(fp8_bits4 in) {
  return cvt_half_to_float_x4(cvt_fp8e4m3_to_half_x4(in));
}

TL_DEVICE fp8_bits4 cvt_half_to_fp8e4m3_x4(native_half4 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_f162e4m3_rn_bst4)
  return __musa_f162e4m3_rn_bst4(in);
#else
  const auto lo = cvt_half_to_fp8e4m3_x2(native_half2{in[0], in[1]});
  const auto hi = cvt_half_to_fp8e4m3_x2(native_half2{in[2], in[3]});
  return fp8_bits4{lo[0], lo[1], hi[0], hi[1]};
#endif
}

TL_DEVICE fp8_bits4 cvt_float_to_fp8e4m3_x4(native_float4 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_f2e4m3_rn_bst4)
  return __musa_f2e4m3_rn_bst4(in);
#else
  const auto lo = cvt_float_to_fp8e4m3_x2(native_float2{in[0], in[1]});
  const auto hi = cvt_float_to_fp8e4m3_x2(native_float2{in[2], in[3]});
  return fp8_bits4{lo[0], lo[1], hi[0], hi[1]};
#endif
}

TL_DEVICE native_half4 cvt_fp8e5m2_to_half_x4(fp8_bits4 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_e5m22f16_rn_bst4)
  return __musa_e5m22f16_rn_bst4(in);
#else
  const auto lo = cvt_fp8e5m2_to_half_x2(fp8_bits2{in[0], in[1]});
  const auto hi = cvt_fp8e5m2_to_half_x2(fp8_bits2{in[2], in[3]});
  return native_half4{lo[0], lo[1], hi[0], hi[1]};
#endif
}

TL_DEVICE native_float4 cvt_fp8e5m2_to_float_x4(fp8_bits4 in) {
  return cvt_half_to_float_x4(cvt_fp8e5m2_to_half_x4(in));
}

TL_DEVICE fp8_bits4 cvt_half_to_fp8e5m2_x4(native_half4 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_f162e5m2_rn_bst4)
  return __musa_f162e5m2_rn_bst4(in);
#else
  const auto lo = cvt_half_to_fp8e5m2_x2(native_half2{in[0], in[1]});
  const auto hi = cvt_half_to_fp8e5m2_x2(native_half2{in[2], in[3]});
  return fp8_bits4{lo[0], lo[1], hi[0], hi[1]};
#endif
}

TL_DEVICE fp8_bits4 cvt_float_to_fp8e5m2_x4(native_float4 in) {
#if TL_MUSA_NATIVE_CVT_HAS(__musa_f2e5m2_rn_bst4)
  return __musa_f2e5m2_rn_bst4(in);
#else
  const auto lo = cvt_float_to_fp8e5m2_x2(native_float2{in[0], in[1]});
  const auto hi = cvt_float_to_fp8e5m2_x2(native_float2{in[2], in[3]});
  return fp8_bits4{lo[0], lo[1], hi[0], hi[1]};
#endif
}

#if defined(TL_MUSA_ENABLE_FP8_E8M0)
TL_DEVICE fp8_bits2 cvt_bfloat16_to_fp8e8m0_x2(native_bfloat162 in) {
  return bit_cast<fp8_bits2>(
      cvt_bfloat16_to_fp8e8m0_x2(bit_cast<__mt_bfloat162>(in)));

}

TL_DEVICE native_bfloat162 cvt_fp8e8m0_to_bfloat16_x2(fp8_bits2 in) {
  return bit_cast<native_bfloat162>(
      cvt_fp8e8m0_to_bfloat16_x2(bit_cast<__mt_fp8x2_e8m0>(in)));

}

TL_DEVICE fp8_bits2 cvt_float_to_fp8e8m0_x2(native_float2 in) {
  return bit_cast<fp8_bits2>(
      cvt_float_to_fp8e8m0_x2(bit_cast<float2>(in)));
}

TL_DEVICE fp8_bits4 cvt_bfloat16_to_fp8e8m0_x4(native_bfloat164 in) {
  const auto lo = cvt_bfloat16_to_fp8e8m0_x2(native_bfloat162{in[0], in[1]});
  const auto hi = cvt_bfloat16_to_fp8e8m0_x2(native_bfloat162{in[2], in[3]});
  return fp8_bits4{lo[0], lo[1], hi[0], hi[1]};

}

TL_DEVICE native_bfloat164 cvt_fp8e8m0_to_bfloat16_x4(fp8_bits4 in) {
  // SDK x2 and x4 conversions can produce different NaN payloads. Preserve
  // the original x4 conversion contract instead of splitting into x2 calls.
  return bit_cast<native_bfloat164>(
      cvt_fp8e8m0_to_bfloat16_x4(bit_cast<__mt_fp8x4_e8m0>(in)));
}

TL_DEVICE fp8_bits4 cvt_float_to_fp8e8m0_x4(native_float4 in) {
  return bit_cast<fp8_bits4>(
      cvt_float_to_fp8e8m0_x4(bit_cast<float4>(in)));
}
#endif

} // namespace tl

#undef TL_MUSA_NATIVE_CVT_HAS
#undef TL_MUSA_NATIVE_CVT_ARCH
