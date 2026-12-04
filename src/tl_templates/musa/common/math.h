#pragma once

#include "intrin.h"
#include "vector.h"

#include <math.h>
#include <musa_runtime.h>
#include <type_traits>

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

// Bind arguments by value so NaN checks never repeat a caller's expression.
TL_DEVICE float clamp(float x, float lo, float hi) {
  if (isnan(x))
    return x;
  if (isnan(lo))
    return lo;
  if (isnan(hi))
    return hi;
  return fminf(fmaxf(x, lo), hi);
}

TL_DEVICE double clamp(double x, double lo, double hi) {
  if (isnan(x))
    return x;
  if (isnan(lo))
    return lo;
  if (isnan(hi))
    return hi;
  return fmin(fmax(x, lo), hi);
}

// Scalar FP16/BF16/FP8 values are exactly representable in float. Vector
// operands use the code generator's existing per-lane extern emission.
template <typename T> TL_DEVICE T clamp(T x, T lo, T hi) {
  return T(clamp(float(x), float(lo), float(hi)));
}

TL_DEVICE float4 add4(float4 a, float4 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::add(a, b);
#else
  return float4{a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
#endif
}

TL_DEVICE float4 sub4(float4 a, float4 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::add(a, make_float4(-b.x, -b.y, -b.z, -b.w));
#else
  return float4{a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w};
#endif
}

TL_DEVICE float4 max4(float4 a, float4 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310 && \
    __has_builtin(__musa_max_f_bst4_vv)
  // MTCC 5.3 has no public MP31 FP32 x4 max wrapper. Temporarily use the
  // native builtin, as for the existing FP32 x2 max helper.
  using Packed = float __attribute__((ext_vector_type(4)));
  const auto value = __musa_max_f_bst4_vv(vector_get<Packed>(a, 0),
                                         vector_get<Packed>(b, 0));
  return vector_get<float4>(value, 0);
#else
  return float4{fmaxf(a.x, b.x), fmaxf(a.y, b.y),
                fmaxf(a.z, b.z), fmaxf(a.w, b.w)};
#endif
}

TL_DEVICE float4 mul4(float4 a, float4 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::mul(a, b);
#else
  return float4{a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w};
#endif
}

TL_DEVICE float4 mul4(float a, float4 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::mul(a, b);
#else
  return float4{a * b.x, a * b.y, a * b.z, a * b.w};
#endif
}

TL_DEVICE float4 mul4(float4 a, float b) { return mul4(b, a); }

// Public MUSA C fma currently selects RTZ. Preserve explicit RN semantics
// with the RN builtin when available, otherwise use fused scalar fmaf.
TL_DEVICE float4 fma4(float4 a, float4 b, float4 c) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310 && \
    __has_builtin(__musa_fma_rn_f_bst4_vvv)
  using Packed = float __attribute__((ext_vector_type(4)));
  const auto value = __musa_fma_rn_f_bst4_vvv(
      vector_get<Packed>(a, 0), vector_get<Packed>(b, 0), vector_get<Packed>(c, 0));
  return vector_get<float4>(value, 0);
#else
  return float4{fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y),
                fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w)};
#endif
}

TL_DEVICE float4 fma4(float a, float4 b, float c) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310 && \
    __has_builtin(__musa_fma_rn_f_bst4_svs)
  using Packed = float __attribute__((ext_vector_type(4)));
  const auto value = __musa_fma_rn_f_bst4_svs(a, vector_get<Packed>(b, 0), c);
  return vector_get<float4>(value, 0);
#else
  return float4{fmaf(a, b.x, c), fmaf(a, b.y, c), fmaf(a, b.z, c),
                fmaf(a, b.w, c)};
#endif
}

TL_DEVICE float4 fma4_rz(float4 a, float4 b, float4 c) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::fma(a, b, c);
#else
  return float4{__fmaf_rz(a.x, b.x, c.x), __fmaf_rz(a.y, b.y, c.y),
                __fmaf_rz(a.z, b.z, c.z), __fmaf_rz(a.w, b.w, c.w)};
#endif
}

TL_DEVICE float4 fma4_rz(float a, float4 b, float c) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::fma(a, b, c);
#else
  return float4{__fmaf_rz(a, b.x, c), __fmaf_rz(a, b.y, c),
                __fmaf_rz(a, b.z, c), __fmaf_rz(a, b.w, c)};
#endif
}

TL_DEVICE float4 fma4(float4 a, float b, float4 c) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310 && \
    __has_builtin(__musa_fma_rn_f_bst4_vsv)
  // The public burst wrapper has no RN selector for this operand form.
  using Packed = float __attribute__((ext_vector_type(4)));
  const auto value = __musa_fma_rn_f_bst4_vsv(
      vector_get<Packed>(a, 0), b, vector_get<Packed>(c, 0));
  return vector_get<float4>(value, 0);
#else
  return float4{fmaf(a.x, b, c.x), fmaf(a.y, b, c.y),
                fmaf(a.z, b, c.z), fmaf(a.w, b, c.w)};
#endif
}

TL_DEVICE float4 fma4_rz(float4 a, float b, float4 c) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::fma(a, b, c);
#else
  return float4{__fmaf_rz(a.x, b, c.x), __fmaf_rz(a.y, b, c.y),
                __fmaf_rz(a.z, b, c.z), __fmaf_rz(a.w, b, c.w)};
#endif
}

TL_DEVICE float exp2_f1(float a) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return __exp2f(make_float2(a, 0.0f)).x;
#else
  return exp2f(a);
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
#if defined(TL_MUSA_ENABLE_FP16) || defined(TL_MUSA_ENABLE_BF16)
template <typename Native4> struct pair_type;
#if defined(TL_MUSA_ENABLE_FP16)
template <> struct pair_type<__half4> { using type = __half2; };
#endif
#if defined(TL_MUSA_ENABLE_BF16)
template <> struct pair_type<__mt_bfloat164> { using type = __mt_bfloat162; };
#endif

// SDK pair arithmetic is also the MP22 fallback. Fixed-size bit copies
// bridge codegen storage and native SDK vectors without aliasing.
#define TL_MUSA_DEFINE_PAIR_BINARY4(name, instruction)                         \
  template <typename Native4> TL_DEVICE Native4 name(Native4 a, Native4 b) {   \
    using Pair = typename pair_type<Native4>::type;                            \
    Native4 result;                                                            \
    _Pragma("unroll") for (int i = 0; i < 2; ++i) {                            \
      vector_set<Pair>(                                                        \
          result, i,                                                           \
          instruction(vector_get<Pair>(a, i), vector_get<Pair>(b, i)));        \
    }                                                                          \
    return result;                                                             \
  }
TL_MUSA_DEFINE_PAIR_BINARY4(pair_add4, __hadd2)
TL_MUSA_DEFINE_PAIR_BINARY4(pair_mul4, __hmul2)
#undef TL_MUSA_DEFINE_PAIR_BINARY4

template <typename Native4>
TL_DEVICE Native4 sub4_native(Native4 a, Native4 b) {
  return Native4{__hsub(a.x, b.x), __hsub(a.y, b.y),
                 __hsub(a.z, b.z), __hsub(a.w, b.w)};
}

template <typename Native4>
TL_DEVICE Native4 add4_native(Native4 a, Native4 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::add(a, b);
#else
  return pair_add4(a, b);
#endif
}

template <typename Native4>
TL_DEVICE Native4 mul4_native(Native4 a, Native4 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
#if defined(TL_MUSA_ENABLE_FP16)
  if constexpr (std::is_same<Native4, __half4>::value) {
    return ::mul(a, b);
  } else
#endif
  {
#if __has_builtin(__musa_mul_b_bst4_vv)
    // MTCC 5.3 has no public BF16 x4 multiply wrapper in musa_burst.h.
    // Temporarily use the native builtin; retain pair fallback if absent.
    using PackedBF4 = __bf16 __attribute__((ext_vector_type(4)));
    const auto value = __musa_mul_b_bst4_vv(vector_get<PackedBF4>(a, 0),
                                            vector_get<PackedBF4>(b, 0));
    return vector_get<Native4>(value, 0);
#else
    return pair_mul4(a, b);
#endif
  }
#else
  return pair_mul4(a, b);
#endif
}
#endif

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
template <typename Native4, typename Vec4> TL_DEVICE Vec4 add4(Vec4 a, Vec4 b) {
  static_assert(sizeof(Native4) == sizeof(Vec4));
  return vector_get<Vec4>(
      detail::add4_native(vector_get<Native4>(a, 0), vector_get<Native4>(b, 0)),
      0);
}

template <typename Native4, typename Vec4> TL_DEVICE Vec4 sub4(Vec4 a, Vec4 b) {
  static_assert(sizeof(Native4) == sizeof(Vec4));
  return vector_get<Vec4>(
      detail::sub4_native(vector_get<Native4>(a, 0), vector_get<Native4>(b, 0)),
      0);
}

template <typename Native4, typename Vec4> TL_DEVICE Vec4 mul4(Vec4 a, Vec4 b) {
  static_assert(sizeof(Native4) == sizeof(Vec4));
  return vector_get<Vec4>(
      detail::mul4_native(vector_get<Native4>(a, 0), vector_get<Native4>(b, 0)),
      0);
}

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

// Public burst wrappers cover MP31 add/multiply; the remaining packed
// operations below use builtins where the SDK has no MP22/MP31 wrapper.
TL_DEVICE float2 add2(float2 a, float2 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::add(a, b);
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
  return ::mul(a, b);
#else
  return float2{a.x * b.x, a.y * b.y};
#endif
}

TL_DEVICE float2 mul2(float a, float2 b) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::mul(a, b);
#else
  return float2{a * b.x, a * b.y};
#endif
}

TL_DEVICE float2 mul2(float2 a, float b) { return mul2(b, a); }

TL_DEVICE float2 fma2(float2 a, float2 b, float2 c) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310 && \
    __has_builtin(__musa_fma_rn_f_bst2_vvv)
  // MUSA C has no packed FP32 rounding selector. Use the RN builtin when
  // present; the plain SDK burst FMA rounds toward zero instead.
  return detail::from_packed_float2(__musa_fma_rn_f_bst2_vvv(
      detail::to_packed_float2(a), detail::to_packed_float2(b),
      detail::to_packed_float2(c)));
#else
  return float2{fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y)};
#endif
}

TL_DEVICE float2 fma2_rz(float2 a, float2 b, float2 c) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310 && \
    __has_builtin(__musa_fma_f_bst2_vvv)
  return detail::from_packed_float2(__musa_fma_f_bst2_vvv(
      detail::to_packed_float2(a), detail::to_packed_float2(b),
      detail::to_packed_float2(c)));
#else
  return float2{__fmaf_rz(a.x, b.x, c.x), __fmaf_rz(a.y, b.y, c.y)};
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

namespace detail {
// Keep the SDK instruction when available without requiring newer SDK names
// merely to include this header. The dependent lookup falls back on older SDKs.
template <typename T>
TL_DEVICE auto max_nan(T a, T b, int) -> decltype(fmax_nan(a, b)) {
  return fmax_nan(a, b);
}

TL_DEVICE float max_nan(float a, float b, long) {
  return ::isnan(a) || ::isnan(b) ? ::nanf("") : ::fmaxf(a, b);
}

template <typename T>
TL_DEVICE auto min_nan(T a, T b, int) -> decltype(fmin_nan(a, b)) {
  return fmin_nan(a, b);
}

TL_DEVICE float min_nan(float a, float b, long) {
  return ::isnan(a) || ::isnan(b) ? ::nanf("") : ::fminf(a, b);
}
} // namespace detail

TL_DEVICE float max_nan(float a, float b) { return detail::max_nan(a, b, 0); }

TL_DEVICE float min_nan(float a, float b) { return detail::min_nan(a, b, 0); }

TL_DEVICE double max_nan(double a, double b) {
  return ::isnan(a) || ::isnan(b) ? ::nan("") : ::fmax(a, b);
}

TL_DEVICE double min_nan(double a, double b) {
  return ::isnan(a) || ::isnan(b) ? ::nan("") : ::fmin(a, b);
}

#if defined(TL_MUSA_ENABLE_FP16) || defined(TL_MUSA_ENABLE_BF16)
namespace detail {
#if defined(TL_MUSA_ENABLE_FP16)
TL_DEVICE half comparison_nan(half) { return __ushort_as_half(0x7fff); }
#endif

#if defined(TL_MUSA_ENABLE_BF16)
TL_DEVICE mt_bfloat16 comparison_nan(mt_bfloat16) {
  return __ushort_as_bfloat16(0x7fff);
}
#endif
} // namespace detail

// Scalar NaN-propagating comparisons used by MUSA reductions. The lowerer
// restricts these calls to half/bfloat16. Older SDKs omit the FP16 NaN
// overloads and use unsupported assembly for BF16, so compose ordinary
// MUSA C operations while preserving the SDK's canonical NaN and zero rules.
template <typename T> TL_DEVICE T max_nan(T a, T b) {
  return (__hisnan(a) || __hisnan(b)) ? detail::comparison_nan(a)
                                      : __hmax(a, b);
}

template <typename T> TL_DEVICE T min_nan(T a, T b) {
  return (__hisnan(a) || __hisnan(b)) ? detail::comparison_nan(a)
                                      : __hmin(a, b);
}

// Match the SDK's two-lane implementation and retain compiler vectorization.
template <typename T> TL_DEVICE T max2_nan(T a, T b) {
  return T{max_nan(a.x, b.x), max_nan(a.y, b.y)};
}

template <typename T> TL_DEVICE T min2_nan(T a, T b) {
  return T{min_nan(a.x, b.x), min_nan(a.y, b.y)};
}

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
// Resolve unary SDK names only when called. For example, older SDKs omit
// __frcp_rz/__frcp_rd; unused helpers must not break unrelated kernels.
#define TL_MUSA_IEEE_UNARY_MODE(name, sdk, type, mode)                         \
  template <typename T>                                                        \
  TL_DEVICE auto name##_##mode(T x)                                            \
      ->std::enable_if_t<std::is_same<T, type>::value, T> {                    \
    return sdk##_##mode(x);                                                    \
  }
#define TL_MUSA_IEEE_UNARY(name, sdk, type)                                    \
  TL_MUSA_IEEE_UNARY_MODE(name, sdk, type, rn)                                 \
  TL_MUSA_IEEE_UNARY_MODE(name, sdk, type, rz)                                 \
  TL_MUSA_IEEE_UNARY_MODE(name, sdk, type, ru)                                 \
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
