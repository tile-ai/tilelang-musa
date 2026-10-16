#pragma once

#include "intrin.h"

#include <math.h>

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

#if defined(TL_MUSA_ENABLE_FP16) || defined(TL_MUSA_ENABLE_BF16)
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
