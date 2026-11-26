/*!
 * \file tl_templates/musa/common/builtin.h
 * \brief Thin wrappers for common MUSA C functions and templates.
 */

#pragma once

#include "intrin.h"
#include "bit_cast.h"

#include <cstdint>
#include <type_traits>

namespace tl {

// Half4/BFloat164 are codegen's packed storage structs. Keep the wrapper
// independent of their declarations and preserve bits when binding MTCC
// vectors.
template <typename BFloat164, typename Half4>
TL_DEVICE BFloat164 mul_half_float_to_bfloat16_x4(Half4 lhs, float4 rhs) {
  static_assert(sizeof(Half4) == 8 && sizeof(BFloat164) == 8);
#if !defined(__MUSA_ARCH__)
  // This device-only function is never executed by MTCC's host pass.
  __builtin_unreachable();
#elif __MUSA_ARCH__ >= 310 && __has_builtin(__musa_mul_bhf_bst4_vv)
  // MTCC 5.3 provides no public MUSA C wrapper for half4 * float4 -> bf16x4.
  // Temporarily bind its native builtin; do not replace it with multiply/cast.
  using PackedHalf4 = _Float16 __attribute__((ext_vector_type(4)));
  using PackedFloat4 = float __attribute__((ext_vector_type(4)));
  PackedHalf4 a;
  PackedFloat4 b;
  __builtin_memcpy(&a, &lhs, sizeof(a));
  __builtin_memcpy(&b, &rhs, sizeof(b));
  const auto packed = __musa_mul_bhf_bst4_vv(a, b);
  BFloat164 result;
  __builtin_memcpy(&result, &packed, sizeof(result));
  return result;
#else
  // Dependent assertion: other builtin wrappers remain usable on MP22.
  static_assert(sizeof(Half4) == 0,
                "mul_half_float_to_bfloat16_x4 requires MP31 or newer and "
                "MTCC mixed-precision builtin support; no software fallback");
#endif
}

TL_DEVICE void fence_sys() { __threadfence_system(); }

TL_DEVICE void sched_boundary() {
#if defined(__MUSACC_VER_MAJOR__) &&                                    \
    (__MUSACC_VER_MAJOR__ > 5 ||                                       \
     (__MUSACC_VER_MAJOR__ == 5 && __MUSACC_VER_MINOR__ >= 3))
  asm volatile("" ::: "memory");
#endif
  // Legacy MTCC's fence pass cannot safely handle the memory-clobber marker.
  // Neither this marker nor its legacy no-op is a hardware synchronization.
}

// One-based position of the lowest set bit, or zero for a zero input.
TL_DEVICE int ffs(int value) { return __ffs(value); }

TL_DEVICE int ffsll(long long value) { return __ffsll(value); }

// MTCC 5.2/5.3 ignores mask and uses the native warp primitive on MP22/MP31.
// Keep the SDK signature; do not emulate masked or 32-lane synchronization.
TL_DEVICE void sync_warp(unsigned int mask = 0xffffffffu) { __syncwarp(mask); }

// Forward mask/width and data movement to the public SDK, including its
// native MP22/MP31 semantics and 64-bit/half overloads. Parenthesized names
// bypass the legacy shuffle macros emitted for existing TIR shuffle paths.
// Do not emulate warps or add synchronization around these calls.
template <typename T>
TL_DEVICE T shfl_sync(unsigned int mask, T value, int lane, int width) {
  return (::__shfl_sync)(mask, value, lane, width);
}

template <typename T>
TL_DEVICE T shfl_up_sync(unsigned int mask, T value, unsigned int delta,
                         int width) {
  return (::__shfl_up_sync)(mask, value, delta, width);
}

template <typename T>
TL_DEVICE T shfl_down_sync(unsigned int mask, T value, unsigned int delta,
                           int width) {
  return (::__shfl_down_sync)(mask, value, delta, width);
}

template <typename T>
TL_DEVICE T shfl_xor_sync(unsigned int mask, T value, int lane_mask,
                          int width) {
  return (::__shfl_xor_sync)(mask, value, lane_mask, width);
}

// Forward the SDK mask semantics unchanged. MTCC 5.2/5.3 selects participants
// with mask bit (native_lane_id % 32) on MP22/MP31. Do not emulate 32-lane
// warps on MP22 or claim a full 128-lane ballot from this 32-bit SDK API.
TL_DEVICE int any_sync(unsigned int mask, int predicate) {
  return __any_sync(mask, predicate);
}

TL_DEVICE int all_sync(unsigned int mask, int predicate) {
  return __all_sync(mask, predicate);
}

TL_DEVICE unsigned long long ballot_sync(unsigned int mask, int predicate) {
  // The public IR returns uint64; extend the SDK's unsigned result, not an
  // intermediate signed int, so bit 31 never sign-extends into the high bits.
  return static_cast<unsigned long long>(__ballot_sync(mask, predicate));
}

// Snapshot the SDK's unsigned 32-bit active mask, not a barrier or a wait.
// Preserve native MP22/MP31 semantics; this is not a 128-lane MP22 bitmap.
TL_DEVICE unsigned long long activemask() {
  return static_cast<unsigned long long>(__activemask());
}

// Keep SDK mask and bitwise value-comparison semantics, including its native
// MP22/MP31 implementation. The 32-bit result is not a 128-lane MP22 bitmap.
template <typename T>
TL_DEVICE unsigned int match_any_sync(unsigned int mask, T value) {
  return __match_any_sync(mask, value);
}

template <typename T>
TL_DEVICE unsigned int match_all_sync(unsigned int mask, T value) {
  // Like develop, the public TileLang interface returns only the SDK bitmap.
  // Do not recompute the result from the discarded predicate output.
  int predicate = 0;
  return __match_all_sync(mask, value, &predicate);
}

// Collective block barriers: every thread must reach the same call. Nonzero
// predicates contribute to the SDK count/all/any result, returned to each
// thread.
TL_DEVICE int syncthreads_count(int predicate) {
  return __syncthreads_count(predicate);
}

TL_DEVICE int syncthreads_and(int predicate) {
  return __syncthreads_and(predicate);
}

TL_DEVICE int syncthreads_or(int predicate) {
  return __syncthreads_or(predicate);
}

TL_DEVICE uint32_t mulhi(uint32_t lhs, uint32_t rhs) {
  return __umulhi(lhs, rhs);
}

TL_DEVICE void memcpy(void *dst, const void *src, size_t nbytes) {
  __builtin_memcpy(dst, src, nbytes);
}

template <bool Shared, typename T>
TL_DEVICE T load_volatile(const T *pointer) {
  using Bits = typename std::conditional<
      sizeof(T) == 1, uint8_t,
      typename std::conditional<
          sizeof(T) == 2, uint16_t,
          typename std::conditional<sizeof(T) == 4, uint32_t,
                                    uint64_t>::type>::type>::type;
  static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 ||
                    sizeof(T) == 8,
                "Volatile loads require an 8/16/32/64-bit scalar.");
  typedef Bits AliasBits __attribute__((may_alias));
  Bits value;
  if constexpr (Shared) {
    using SharedBits = AliasBits __attribute__((address_space(3)));
    auto address = static_cast<uint64_t>(__cvta_generic_to_shared(pointer));
    value = *reinterpret_cast<const volatile SharedBits *>(address);
  } else {
    value = *reinterpret_cast<const volatile AliasBits *>(pointer);
  }
  return bit_cast<T>(value);
}

namespace detail {

using RegisterWord2 = uint32_t __attribute__((ext_vector_type(2)));
using RegisterWord4 = uint32_t __attribute__((ext_vector_type(4)));
template <typename T>
using RegisterBits = typename std::conditional<
    sizeof(T) == 4, uint32_t,
    typename std::conditional<sizeof(T) == 8, RegisterWord2,
                              RegisterWord4>::type>::type;

template <typename T>
TL_DEVICE RegisterBits<T> register_bits(T value) {
  static_assert(sizeof(T) == 4 || sizeof(T) == 8 || sizeof(T) == 16,
                "Register operand must occupy 1, 2 or 4 words.");
  return bit_cast<RegisterBits<T>>(value);
}

} // namespace detail

template <typename V0> TL_DEVICE void sched_boundary(V0 v0) {
  asm volatile("" : : "R"(detail::register_bits(v0)) : "memory");
}

template <typename V0, typename V1>
TL_DEVICE void sched_boundary(V0 v0, V1 v1) {
  asm volatile(""
               :
               : "R"(detail::register_bits(v0)), "R"(detail::register_bits(v1))
               : "memory");
}

template <typename V0, typename V1, typename V2>
TL_DEVICE void sched_boundary(V0 v0, V1 v1, V2 v2) {
  asm volatile(""
               :
               : "R"(detail::register_bits(v0)), "R"(detail::register_bits(v1)),
                 "R"(detail::register_bits(v2))
               : "memory");
}

template <typename V0, typename V1, typename V2, typename V3>
TL_DEVICE void sched_boundary(V0 v0, V1 v1, V2 v2, V3 v3) {
  asm volatile(""
               :
               : "R"(detail::register_bits(v0)), "R"(detail::register_bits(v1)),
                 "R"(detail::register_bits(v2)), "R"(detail::register_bits(v3))
               : "memory");
}

template <typename V0, typename V1, typename V2, typename V3, typename V4>
TL_DEVICE void sched_boundary(V0 v0, V1 v1, V2 v2, V3 v3, V4 v4) {
  asm volatile(""
               :
               : "R"(detail::register_bits(v0)), "R"(detail::register_bits(v1)),
                 "R"(detail::register_bits(v2)), "R"(detail::register_bits(v3)),
                 "R"(detail::register_bits(v4))
               : "memory");
}

template <typename V0, typename V1, typename V2, typename V3, typename V4,
          typename V5>
TL_DEVICE void sched_boundary(V0 v0, V1 v1, V2 v2, V3 v3, V4 v4, V5 v5) {
  asm volatile(""
               :
               : "R"(detail::register_bits(v0)), "R"(detail::register_bits(v1)),
                 "R"(detail::register_bits(v2)), "R"(detail::register_bits(v3)),
                 "R"(detail::register_bits(v4)), "R"(detail::register_bits(v5))
               : "memory");
}

template <typename V0, typename V1, typename V2, typename V3, typename V4,
          typename V5, typename V6>
TL_DEVICE void sched_boundary(V0 v0, V1 v1, V2 v2, V3 v3, V4 v4, V5 v5,
                                   V6 v6) {
  asm volatile(""
               :
               : "R"(detail::register_bits(v0)), "R"(detail::register_bits(v1)),
                 "R"(detail::register_bits(v2)), "R"(detail::register_bits(v3)),
                 "R"(detail::register_bits(v4)), "R"(detail::register_bits(v5)),
                 "R"(detail::register_bits(v6))
               : "memory");
}

template <typename V0, typename V1, typename V2, typename V3, typename V4,
          typename V5, typename V6, typename V7>
TL_DEVICE void sched_boundary(V0 v0, V1 v1, V2 v2, V3 v3, V4 v4, V5 v5,
                                   V6 v6, V7 v7) {
  asm volatile(""
               :
               : "R"(detail::register_bits(v0)), "R"(detail::register_bits(v1)),
                 "R"(detail::register_bits(v2)), "R"(detail::register_bits(v3)),
                 "R"(detail::register_bits(v4)), "R"(detail::register_bits(v5)),
                 "R"(detail::register_bits(v6)), "R"(detail::register_bits(v7))
               : "memory");
}

template <bool Distinct, typename Value>
TL_DEVICE Value depend(Value value) {
  auto bits = detail::register_bits(value);
  if constexpr (Distinct) {
    asm volatile("" : "+&R"(bits) : : "memory");
  } else {
    asm volatile("" : "+R"(bits) : : "memory");
  }
  return bit_cast<Value>(bits);
}

template <bool Distinct, typename Value, typename D0>
TL_DEVICE Value depend(Value value, D0 d0) {
  auto bits = detail::register_bits(value);
  if constexpr (Distinct) {
    asm volatile("" : "+&R"(bits) : "R"(detail::register_bits(d0)) : "memory");
  } else {
    asm volatile("" : "+R"(bits) : "R"(detail::register_bits(d0)) : "memory");
  }
  return bit_cast<Value>(bits);
}

template <bool Distinct, typename Value, typename D0, typename D1>
TL_DEVICE Value depend(Value value, D0 d0, D1 d1) {
  auto bits = detail::register_bits(value);
  if constexpr (Distinct) {
    asm volatile(""
                 : "+&R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1))
                 : "memory");
  } else {
    asm volatile(""
                 : "+R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1))
                 : "memory");
  }
  return bit_cast<Value>(bits);
}

template <bool Distinct, typename Value, typename D0, typename D1, typename D2>
TL_DEVICE Value depend(Value value, D0 d0, D1 d1, D2 d2) {
  auto bits = detail::register_bits(value);
  if constexpr (Distinct) {
    asm volatile(""
                 : "+&R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1)),
                   "R"(detail::register_bits(d2))
                 : "memory");
  } else {
    asm volatile(""
                 : "+R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1)),
                   "R"(detail::register_bits(d2))
                 : "memory");
  }
  return bit_cast<Value>(bits);
}

template <bool Distinct, typename Value, typename D0, typename D1, typename D2,
          typename D3>
TL_DEVICE Value depend(Value value, D0 d0, D1 d1, D2 d2, D3 d3) {
  auto bits = detail::register_bits(value);
  if constexpr (Distinct) {
    asm volatile(""
                 : "+&R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1)),
                   "R"(detail::register_bits(d2)), "R"(detail::register_bits(d3))
                 : "memory");
  } else {
    asm volatile(""
                 : "+R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1)),
                   "R"(detail::register_bits(d2)), "R"(detail::register_bits(d3))
                 : "memory");
  }
  return bit_cast<Value>(bits);
}

template <bool Distinct, typename Value, typename D0, typename D1, typename D2,
          typename D3, typename D4>
TL_DEVICE Value depend(Value value, D0 d0, D1 d1, D2 d2, D3 d3, D4 d4) {
  auto bits = detail::register_bits(value);
  if constexpr (Distinct) {
    asm volatile(""
                 : "+&R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1)),
                   "R"(detail::register_bits(d2)), "R"(detail::register_bits(d3)),
                   "R"(detail::register_bits(d4))
                 : "memory");
  } else {
    asm volatile(""
                 : "+R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1)),
                   "R"(detail::register_bits(d2)), "R"(detail::register_bits(d3)),
                   "R"(detail::register_bits(d4))
                 : "memory");
  }
  return bit_cast<Value>(bits);
}

template <bool Distinct, typename Value, typename D0, typename D1, typename D2,
          typename D3, typename D4, typename D5>
TL_DEVICE Value depend(Value value, D0 d0, D1 d1, D2 d2, D3 d3, D4 d4,
                            D5 d5) {
  auto bits = detail::register_bits(value);
  if constexpr (Distinct) {
    asm volatile(""
                 : "+&R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1)),
                   "R"(detail::register_bits(d2)), "R"(detail::register_bits(d3)),
                   "R"(detail::register_bits(d4)), "R"(detail::register_bits(d5))
                 : "memory");
  } else {
    asm volatile(""
                 : "+R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1)),
                   "R"(detail::register_bits(d2)), "R"(detail::register_bits(d3)),
                   "R"(detail::register_bits(d4)), "R"(detail::register_bits(d5))
                 : "memory");
  }
  return bit_cast<Value>(bits);
}

template <bool Distinct, typename Value, typename D0, typename D1, typename D2,
          typename D3, typename D4, typename D5, typename D6>
TL_DEVICE Value depend(Value value, D0 d0, D1 d1, D2 d2, D3 d3, D4 d4,
                            D5 d5, D6 d6) {
  auto bits = detail::register_bits(value);
  if constexpr (Distinct) {
    asm volatile(""
                 : "+&R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1)),
                   "R"(detail::register_bits(d2)), "R"(detail::register_bits(d3)),
                   "R"(detail::register_bits(d4)), "R"(detail::register_bits(d5)),
                   "R"(detail::register_bits(d6))
                 : "memory");
  } else {
    asm volatile(""
                 : "+R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1)),
                   "R"(detail::register_bits(d2)), "R"(detail::register_bits(d3)),
                   "R"(detail::register_bits(d4)), "R"(detail::register_bits(d5)),
                   "R"(detail::register_bits(d6))
                 : "memory");
  }
  return bit_cast<Value>(bits);
}

template <bool Distinct, typename Value, typename D0, typename D1, typename D2,
          typename D3, typename D4, typename D5, typename D6, typename D7>
TL_DEVICE Value depend(Value value, D0 d0, D1 d1, D2 d2, D3 d3, D4 d4,
                            D5 d5, D6 d6, D7 d7) {
  auto bits = detail::register_bits(value);
  if constexpr (Distinct) {
    asm volatile(""
                 : "+&R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1)),
                   "R"(detail::register_bits(d2)), "R"(detail::register_bits(d3)),
                   "R"(detail::register_bits(d4)), "R"(detail::register_bits(d5)),
                   "R"(detail::register_bits(d6)), "R"(detail::register_bits(d7))
                 : "memory");
  } else {
    asm volatile(""
                 : "+R"(bits)
                 : "R"(detail::register_bits(d0)), "R"(detail::register_bits(d1)),
                   "R"(detail::register_bits(d2)), "R"(detail::register_bits(d3)),
                   "R"(detail::register_bits(d4)), "R"(detail::register_bits(d5)),
                   "R"(detail::register_bits(d6)), "R"(detail::register_bits(d7))
                 : "memory");
  }
  return bit_cast<Value>(bits);
}

// Offsets describe this thread's physical scalar elements, not logical tile
// indices. Bounds, vector alignment and Fragment ownership are caller-owned.
template <typename V, typename T, typename Index>
TL_DEVICE V local_load(const T *src, Index offset) {
  V value;
  __builtin_memcpy(&value, src + offset, sizeof(V));
  return value;
}

template <typename T, typename Index, typename V>
TL_DEVICE void local_store(T *dst, Index offset, V value) {
  // MP31 MTCC 5.3 can discard partial native-vector writes to a larger
  // scalar local array. Keep destination accesses scalar until promotion.
  T lanes[sizeof(V) / sizeof(T)];
  __builtin_memcpy(lanes, &value, sizeof(V));
#pragma unroll
  for (int i = 0; i < sizeof(V) / sizeof(T); ++i)
    dst[offset + i] = lanes[i];
}

} // namespace tl
