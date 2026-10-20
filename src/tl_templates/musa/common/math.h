#pragma once

#include "intrin.h"

#include <math.h>
#include <musa_runtime.h>

#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
#include <musa_burst.h>
#endif

#if defined(TL_MUSA_ENABLE_FP16)
#include <musa_fp16.h>
#endif

#if defined(TL_MUSA_ENABLE_BF16)
#include <musa_bf16.h>
#endif

#if defined(TL_MUSA_ENABLE_FP16)
TL_DEVICE half htan(half x) { return __float2half_rn(tanf(__half2float(x))); }
#endif

#if defined(TL_MUSA_ENABLE_BF16)
TL_DEVICE mt_bfloat16 htan(mt_bfloat16 x) {
  return __float2bfloat16(tanf(__bfloat162float(x)));
}
#endif

namespace tl {

// Preserve develop's native packed RTZ behavior on MP31 and scalar fused
// fmaf behavior on MP22; these are not identical rounding modes.
TL_DEVICE float4 fma4(float4 a, float4 b, float4 c) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::fma(a, b, c);
#else
  return float4{fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y),
                fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w)};
#endif
}

TL_DEVICE float4 fma4(float a, float4 b, float c) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::fma(a, b, c);
#else
  return float4{fmaf(a, b.x, c), fmaf(a, b.y, c), fmaf(a, b.z, c),
                fmaf(a, b.w, c)};
#endif
}

TL_DEVICE float2 vec_exp2_f2(float2 a) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return __exp2f(a);
#else
  return float2{exp2f(a.x), exp2f(a.y)};
#endif
}

TL_DEVICE float4 vec_exp2_f4(float4 a) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return __exp2f(a);
#else
  return float4{exp2f(a.x), exp2f(a.y), exp2f(a.z), exp2f(a.w)};
#endif
}

namespace detail {
#if defined(TL_MUSA_ENABLE_FP16)
TL_DEVICE __half4 fma4_native(__half4 a, __half4 b, __half4 c) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  // The SDK's native FP16 x4 FMA preserves develop's RTZ rounding.
  return ::fma(a, b, c);
#else
  // Match develop's MP22 fallback: retain fusion and the FP16 accumulator.
  __half av[4], bv[4], cv[4];
  __builtin_memcpy(av, &a, sizeof(a));
  __builtin_memcpy(bv, &b, sizeof(b));
  __builtin_memcpy(cv, &c, sizeof(c));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    av[i] = __hfma(av[i], bv[i], cv[i]);
  }
  __half4 result;
  __builtin_memcpy(&result, av, sizeof(result));
  return result;
#endif
}
#endif

#if defined(TL_MUSA_ENABLE_BF16)
TL_DEVICE __mt_bfloat164 fma4_native(__mt_bfloat164 a, __mt_bfloat164 b,
                                    __mt_bfloat164 c) {
  // Like develop, BF16 x4 consists of two public SDK x2 FMAs.
  __mt_bfloat162 av[2], bv[2], cv[2];
  __builtin_memcpy(av, &a, sizeof(a));
  __builtin_memcpy(bv, &b, sizeof(b));
  __builtin_memcpy(cv, &c, sizeof(c));
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    av[i] = __hfma2(av[i], bv[i], cv[i]);
  }
  __mt_bfloat164 result;
  __builtin_memcpy(&result, av, sizeof(result));
  return result;
}
#endif

using PackedFloat2 = float __attribute__((ext_vector_type(2)));
static_assert(sizeof(PackedFloat2) == sizeof(float2));

// Codegen uses SDK float2 structs; MTCC packed builtins take compiler vectors.
// Bit copies preserve lane bits without numeric conversion or pointer aliasing.
TL_DEVICE PackedFloat2 to_packed_float2(float2 value) {
  PackedFloat2 result;
  __builtin_memcpy(&result, &value, sizeof(result));
  return result;
}

TL_DEVICE float2 from_packed_float2(PackedFloat2 value) {
  float2 result;
  __builtin_memcpy(&result, &value, sizeof(result));
  return result;
}
} // namespace detail

#if defined(TL_MUSA_ENABLE_FP16) || defined(TL_MUSA_ENABLE_BF16)
// Codegen's half4/bfloat164 storage structs differ from the SDK structs.
// Bind the selected native type explicitly and preserve lane bits, without
// depending on codegen declarations or pointer aliasing.
template <typename Native4, typename Vec4>
TL_DEVICE Vec4 fma4(Vec4 a, Vec4 b, Vec4 c) {
  static_assert(sizeof(Native4) == 8 && sizeof(Vec4) == sizeof(Native4));
  Native4 av, bv, cv;
  __builtin_memcpy(&av, &a, sizeof(av));
  __builtin_memcpy(&bv, &b, sizeof(bv));
  __builtin_memcpy(&cv, &c, sizeof(cv));
  const Native4 native = detail::fma4_native(av, bv, cv);
  Vec4 result;
  __builtin_memcpy(&result, &native, sizeof(result));
  return result;
}
#endif

// MTCC 5.3 has no public FP32 x2 SDK wrappers usable on MP22/MP31. Public
// __fadd2_rn/__fmul2_rn/__ffma2_rn require __MUSA_ARCH__ >= 1000, so
// temporarily use compiler builtins on MP31 and newer, and scalar operations on
// MP22.
TL_DEVICE float2 add2(float2 a, float2 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return detail::from_packed_float2(__musa_add_f_bst2_vv(
      detail::to_packed_float2(a), detail::to_packed_float2(b)));
#else
  return float2{a.x + b.x, a.y + b.y};
#endif
}

TL_DEVICE float2 sub2(float2 a, float2 b) {
  return detail::from_packed_float2(detail::to_packed_float2(a) -
                                    detail::to_packed_float2(b));
}

TL_DEVICE float2 mul2(float2 a, float2 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return detail::from_packed_float2(__musa_mul_f_bst2_vv(
      detail::to_packed_float2(a), detail::to_packed_float2(b)));
#else
  return float2{a.x * b.x, a.y * b.y};
#endif
}

TL_DEVICE float2 fma2(float2 a, float2 b, float2 c) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  // Preserve native fused RTZ rounding, as in develop's packed path.
  return detail::from_packed_float2(__musa_fma_f_bst2_vvv(
      detail::to_packed_float2(a), detail::to_packed_float2(b),
      detail::to_packed_float2(c)));
#else
  // Keep each lane fused; plain a * b + c would permit two rounding steps.
  return float2{fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y)};
#endif
}

TL_DEVICE float2 max2(float2 a, float2 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return detail::from_packed_float2(__musa_max_f_bst2_vv(
      detail::to_packed_float2(a), detail::to_packed_float2(b)));
#else
  return float2{fmaxf(a.x, b.x), fmaxf(a.y, b.y)};
#endif
}

TL_DEVICE float2 min2(float2 a, float2 b) {
  return detail::from_packed_float2(__builtin_elementwise_min(
      detail::to_packed_float2(a), detail::to_packed_float2(b)));
}

TL_DEVICE float2 abs2(float2 a) {
  return detail::from_packed_float2(
      __builtin_elementwise_abs(detail::to_packed_float2(a)));
}

#if defined(TL_MUSA_ENABLE_FP16) || defined(TL_MUSA_ENABLE_BF16)
// Scalar NaN-propagating comparisons used by MUSA reductions. The lowerer
// restricts these calls to half/bfloat16; preserve the public SDK semantics.
template <typename T> TL_DEVICE T max_nan(T a, T b) { return __hmax_nan(a, b); }

template <typename T> TL_DEVICE T min_nan(T a, T b) { return __hmin_nan(a, b); }

// Codegen restricts T to the SDK's half2/mt_bfloat162 types. Preserve SDK
// rounding, fused FMA, NaN and signed-zero behavior; do not scalarize here.
template <typename T> TL_DEVICE T add2(T a, T b) { return __hadd2(a, b); }

template <typename T> TL_DEVICE T sub2(T a, T b) { return __hsub2(a, b); }

template <typename T> TL_DEVICE T mul2(T a, T b) { return __hmul2(a, b); }

template <typename T> TL_DEVICE T fma2(T a, T b, T c) {
  return __hfma2(a, b, c);
}

template <typename T> TL_DEVICE T max2(T a, T b) { return __hmax2(a, b); }

template <typename T> TL_DEVICE T min2(T a, T b) { return __hmin2(a, b); }

template <typename T> TL_DEVICE T abs2(T a) { return __habs2(a); }
#endif

TL_DEVICE float fast_rcp(float x) { return __frcp_rn(x); }

// Public SDK IEEE operations. Keep the supported dtype/mode matrix explicit:
// SDK 5.3 provides no FP32 fsub_{rz,ru,rd}, or FP64 div/rcp/sqrt/rsqrt
// wrappers. Codegen rejects those combinations rather than converting types
// or synthesizing different arithmetic. Ordinary math expressions are untouched.
#define TL_MUSA_IEEE_BINARY_MODE(name, sdk, type, mode)                       \
  TL_DEVICE type name##_##mode(type x, type y) { return ::sdk##_##mode(x, y); }
#define TL_MUSA_IEEE_BINARY(name, sdk, type)                                  \
  TL_MUSA_IEEE_BINARY_MODE(name, sdk, type, rn)                               \
  TL_MUSA_IEEE_BINARY_MODE(name, sdk, type, rz)                               \
  TL_MUSA_IEEE_BINARY_MODE(name, sdk, type, ru)                               \
  TL_MUSA_IEEE_BINARY_MODE(name, sdk, type, rd)
#define TL_MUSA_IEEE_UNARY_MODE(name, sdk, type, mode)                        \
  TL_DEVICE type name##_##mode(type x) { return ::sdk##_##mode(x); }
#define TL_MUSA_IEEE_UNARY(name, sdk, type)                                   \
  TL_MUSA_IEEE_UNARY_MODE(name, sdk, type, rn)                                \
  TL_MUSA_IEEE_UNARY_MODE(name, sdk, type, rz)                                \
  TL_MUSA_IEEE_UNARY_MODE(name, sdk, type, ru)                                \
  TL_MUSA_IEEE_UNARY_MODE(name, sdk, type, rd)
#define TL_MUSA_IEEE_FMA_MODE(sdk, type, mode)                                \
  TL_DEVICE type ieee_fmaf_##mode(type x, type y, type z) {                   \
    return ::sdk##_##mode(x, y, z);                                          \
  }
#define TL_MUSA_IEEE_FMA(sdk, type)                                          \
  TL_MUSA_IEEE_FMA_MODE(sdk, type, rn)                                       \
  TL_MUSA_IEEE_FMA_MODE(sdk, type, rz)                                       \
  TL_MUSA_IEEE_FMA_MODE(sdk, type, ru)                                       \
  TL_MUSA_IEEE_FMA_MODE(sdk, type, rd)

TL_MUSA_IEEE_BINARY(ieee_add, __fadd, float)
TL_MUSA_IEEE_BINARY_MODE(ieee_sub, __fsub, float, rn)
TL_MUSA_IEEE_BINARY(ieee_mul, __fmul, float)
TL_MUSA_IEEE_BINARY(ieee_fdiv, __fdiv, float)
TL_MUSA_IEEE_UNARY(ieee_frcp, __frcp, float)
TL_MUSA_IEEE_UNARY(ieee_fsqrt, __fsqrt, float)
TL_MUSA_IEEE_UNARY_MODE(ieee_frsqrt, __frsqrt, float, rn)
TL_MUSA_IEEE_FMA(__fmaf, float)
TL_MUSA_IEEE_BINARY(ieee_add, __dadd, double)
TL_MUSA_IEEE_BINARY(ieee_sub, __dsub, double)
TL_MUSA_IEEE_BINARY(ieee_mul, __dmul, double)
TL_MUSA_IEEE_FMA(__fma, double)

#undef TL_MUSA_IEEE_BINARY_MODE
#undef TL_MUSA_IEEE_BINARY
#undef TL_MUSA_IEEE_UNARY_MODE
#undef TL_MUSA_IEEE_UNARY
#undef TL_MUSA_IEEE_FMA_MODE
#undef TL_MUSA_IEEE_FMA

TL_DEVICE float RoundTiesAwayFromZero(float x) { return roundf(x); }

TL_DEVICE double RoundTiesAwayFromZero(double x) { return round(x); }

#if defined(TL_MUSA_ENABLE_FP16)
TL_DEVICE half RoundTiesAwayFromZero(half x) {
  return __float2half_rn(roundf(__half2float(x)));
}
#endif

#if defined(TL_MUSA_ENABLE_BF16)
TL_DEVICE mt_bfloat16 RoundTiesAwayFromZero(mt_bfloat16 x) {
  return __float2bfloat16(roundf(__bfloat162float(x)));
}
#endif

} // namespace tl
