#pragma once

#include "../common/bit_cast.h"

namespace tl {
namespace detail {

template <int Bytes> struct lsu_packet;
template <> struct lsu_packet<1> { using type = uint8_t; };
template <> struct lsu_packet<2> { using type = uint16_t; };
template <> struct lsu_packet<4> { using type = uint32_t; };
template <> struct lsu_packet<8> { using type = uint2; };
template <> struct lsu_packet<16> { using type = uint4; };
struct lsu_packet_pair {
  uint4 lo, hi;
};

template <int Inner, int Outer, int Chrnt, int L2>
TL_DEVICE void check_lsu_hints() {
  static_assert(Inner >= 0 && Inner <= 5, "invalid LSU inner persistence hint");
  static_assert(Outer >= 0 && Outer <= 3, "invalid LSU outer persistence hint");
  static_assert(Chrnt >= 0 && Chrnt <= 1, "invalid LSU chrnt hint");
  static_assert(L2 >= 0 && L2 <= 1, "invalid LSU L2 cache policy");
}

} // namespace detail

// Cross the SDK's POD ABI by value. TileLang's native vectors and packed
// FP16/BF16 representations are not SDK template arguments. No numeric
// conversion is performed, including for NaNs and signed zero.
template <int Inner = 4, int Outer = 2, int Chrnt = 0, int L2 = 0,
          bool IsVolatile = false, typename T>
TL_DEVICE T lsu_ld_cache_hint(const T *ptr) {
  detail::check_lsu_hints<Inner, Outer, Chrnt, L2>();
  static_assert(sizeof(T) <= 32 && (sizeof(T) & (sizeof(T) - 1)) == 0,
                "unsupported LSU payload width");
  if constexpr (sizeof(T) == 32) {
    const auto *packets = reinterpret_cast<const uint4 *>(ptr);
    detail::lsu_packet_pair value{
        lsu_ld_cache_hint<Inner, Outer, Chrnt, L2, IsVolatile>(packets),
        lsu_ld_cache_hint<Inner, Outer, Chrnt, L2, IsVolatile>(packets + 1)};
    return bit_cast<T>(value);
  } else {
    using Packet = typename detail::lsu_packet<sizeof(T)>::type;
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 310
    static_assert(sizeof(T) == 0, "LSU cache hints require MP31 or newer");
#else
    auto value = __lsu_ld_cache_hint(reinterpret_cast<const Packet *>(ptr),
                                     Inner, Outer, Chrnt, L2, IsVolatile);
    return bit_cast<T>(value);
#endif
  }
}

template <int Inner = 4, int Outer = 2, int Chrnt = 1, int L2 = 1, typename T>
TL_DEVICE void lsu_st_cache_hint(T *ptr, T value) {
  detail::check_lsu_hints<Inner, Outer, Chrnt, L2>();
  static_assert(sizeof(T) <= 32 && (sizeof(T) & (sizeof(T) - 1)) == 0,
                "unsupported LSU payload width");
  if constexpr (sizeof(T) == 32) {
    auto packets = bit_cast<detail::lsu_packet_pair>(value);
    auto *dst = reinterpret_cast<uint4 *>(ptr);
    lsu_st_cache_hint<Inner, Outer, Chrnt, L2>(dst, packets.lo);
    lsu_st_cache_hint<Inner, Outer, Chrnt, L2>(dst + 1, packets.hi);
  } else {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
    using Packet = typename detail::lsu_packet<sizeof(T)>::type;
    __lsu_st_cache_hint(reinterpret_cast<Packet *>(ptr),
                        bit_cast<Packet>(value), Inner, Outer, Chrnt, L2);
#else
    *ptr = value;
#endif
  }
}

template <int Inner = 4, int Outer = 2, int Chrnt = 1, int L2 = 1, typename T>
TL_DEVICE void lsu_st_cache_hint_conditional(T *ptr, T value, bool pred) {
  if (pred)
    lsu_st_cache_hint<Inner, Outer, Chrnt, L2>(ptr, value);
}

} // namespace tl
