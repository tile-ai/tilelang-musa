#pragma once

#include "../common/bit_cast.h"

namespace tl {
namespace musa {
namespace detail {

#if defined(__MUSA_ARCH__)
// MTCC currently has no public MUSA C wrappers for these mixed formats.
// Bind the native builtins temporarily, retaining their rounding semantics.
// Kinds: 0 = FP16, 1 = BF16, 2 = FP32.
template <int Kind> struct MixedElement;
template <> struct MixedElement<0> { using type = _Float16; };
template <> struct MixedElement<1> { using type = __bf16; };
template <> struct MixedElement<2> { using type = float; };

template <int Kind, int N> struct MixedNative {
  using element = typename MixedElement<Kind>::type;
  typedef element type __attribute__((ext_vector_type(N)));
};
template <int Kind> struct MixedNative<Kind, 1> {
  using type = typename MixedElement<Kind>::type;
};

template <int D, int A, int B, int N, bool Scalar0> struct NativeMixedMul {
  static TL_DEVICE typename MixedNative<D, N>::type
  run(typename MixedNative<A, Scalar0 ? 1 : N>::type,
      typename MixedNative<B, N>::type) {
    static_assert(
        N == 0, "MUSA mixed_mul requires a supported target and MTCC builtin; "
                "unsupported MP31 operand types or vector width");
    return {};
  }
};

#define TL_MUSA_BIND_MIXED_MUL(D, A, B, N, S, FN)                              \
  template <> struct NativeMixedMul<D, A, B, N, S> {                           \
    static TL_DEVICE typename MixedNative<D, N>::type                          \
    run(typename MixedNative<A, S ? 1 : N>::type a,                            \
        typename MixedNative<B, N>::type b) {                                  \
      return FN(a, b);                                                         \
    }                                                                          \
  };

#if __MUSA_ARCH__ >= 310 && __has_builtin(__musa_mul_bhf_bst4_vv)
TL_MUSA_BIND_MIXED_MUL(1, 0, 2, 4, false, __musa_mul_bhf_bst4_vv)
#endif
#if __MUSA_ARCH__ >= 310 && __has_builtin(__musa_mul_bff_bst2_sv)
TL_MUSA_BIND_MIXED_MUL(1, 2, 2, 2, true, __musa_mul_bff_bst2_sv)
#endif
#if __MUSA_ARCH__ >= 310 && __has_builtin(__musa_mul_bff_bst4_sv)
TL_MUSA_BIND_MIXED_MUL(1, 2, 2, 4, true, __musa_mul_bff_bst4_sv)
#endif

#undef TL_MUSA_BIND_MIXED_MUL

template <int D, int N> struct NativeMixedExp2 {
  static TL_DEVICE typename MixedNative<D, N>::type
  run(typename MixedNative<2, N>::type) {
    static_assert(
        N == 0, "MUSA mixed exp2 requires a supported target and MTCC builtin; "
                "use a supported packed width on MP31");
    return {};
  }
};

#define TL_MUSA_BIND_MIXED_EXP2(D, N, FN)                                      \
  template <> struct NativeMixedExp2<D, N> {                                   \
    static TL_DEVICE typename MixedNative<D, N>::type                          \
    run(typename MixedNative<2, N>::type x) {                                  \
      return FN(x);                                                            \
    }                                                                          \
  };

#if __MUSA_ARCH__ >= 310 && __has_builtin(__musa_exp2_hf_bst2)
TL_MUSA_BIND_MIXED_EXP2(0, 2, __musa_exp2_hf_bst2)
#endif
#if __MUSA_ARCH__ >= 310 && __has_builtin(__musa_exp2_hf_bst4)
TL_MUSA_BIND_MIXED_EXP2(0, 4, __musa_exp2_hf_bst4)
#endif
#if __MUSA_ARCH__ >= 310 && __has_builtin(__musa_exp2_bf_bst2)
TL_MUSA_BIND_MIXED_EXP2(1, 2, __musa_exp2_bf_bst2)
#endif
#if __MUSA_ARCH__ >= 310 && __has_builtin(__musa_exp2_bf_bst4)
TL_MUSA_BIND_MIXED_EXP2(1, 4, __musa_exp2_bf_bst4)
#endif

#undef TL_MUSA_BIND_MIXED_EXP2

#endif // defined(__MUSA_ARCH__)

} // namespace detail

template <int D, int A, int B, int N, bool Scalar0, typename Result, typename X,
          typename Y>
TL_DEVICE Result mixed_mul(X x, Y y) {
#if defined(__MUSA_ARCH__)
  using NativeX = typename detail::MixedNative<A, Scalar0 ? 1 : N>::type;
  using NativeY = typename detail::MixedNative<B, N>::type;
  NativeX a = tl::bit_cast<NativeX>(x);
  NativeY b = tl::bit_cast<NativeY>(y);
  if constexpr (N <= 4) {
    return tl::bit_cast<Result>(
        detail::NativeMixedMul<D, A, B, N, Scalar0>::run(a, b));
  } else {
    // Loop vectorization can widen a scalar frontend call. Retain native
    // arithmetic by splitting that vector into independent BST4 operations.
    static_assert(N % 4 == 0,
                  "MUSA mixed_mul wide vectors require BST4 chunks");
    typename detail::MixedNative<D, N>::type result;
#pragma unroll
    for (int i = 0; i < N; i += 4) {
      typename detail::MixedNative<A, Scalar0 ? 1 : 4>::type ax;
      typename detail::MixedNative<B, 4>::type bx;
      if constexpr (Scalar0)
        ax = a;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if constexpr (!Scalar0)
          ax[j] = a[i + j];
        bx[j] = b[i + j];
      }
      auto cx = detail::NativeMixedMul<D, A, B, 4, Scalar0>::run(ax, bx);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        result[i + j] = cx[j];
    }
    return tl::bit_cast<Result>(result);
  }
#else
  __builtin_unreachable();
#endif
}

template <int D, int N, typename Result, typename X>
TL_DEVICE Result mixed_exp2(X x) {
#if defined(__MUSA_ARCH__)
  using NativeX = typename detail::MixedNative<2, N>::type;
  NativeX a = tl::bit_cast<NativeX>(x);
  if constexpr (N <= 4) {
    return tl::bit_cast<Result>(detail::NativeMixedExp2<D, N>::run(a));
  } else {
    static_assert(N % 4 == 0,
                  "MUSA mixed exp2 wide vectors require BST4 chunks");
    typename detail::MixedNative<D, N>::type result;
#pragma unroll
    for (int i = 0; i < N; i += 4) {
      typename detail::MixedNative<2, 4>::type ax;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        ax[j] = a[i + j];
      auto cx = detail::NativeMixedExp2<D, 4>::run(ax);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        result[i + j] = cx[j];
    }
    return tl::bit_cast<Result>(result);
  }
#else
  __builtin_unreachable();
#endif
}

} // namespace musa
} // namespace tl
