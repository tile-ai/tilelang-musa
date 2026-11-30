#pragma once

#include <cstdint>
#include <musa_fp4.h>
#include <type_traits>

namespace tl {

// The SDK scalar occupies one byte, while global FP4 buffers pack two logical
// elements per byte. Keep scalar registers unpacked and translate at the edge.
template <typename T, typename Index>
__device__ inline __mt_fp4_e2m1 fp4_packed_load(const T *data, Index index) {
  using Byte =
      typename std::conditional<std::is_volatile<T>::value,
                                volatile unsigned char, unsigned char>::type;
  const Byte *bytes = reinterpret_cast<const Byte *>(data);
  __mt_fp4_e2m1 value;
  value.__x = (bytes[index / 2] >> ((index & 1) * 4)) & 0xf;
  return value;
}

// As in an ordinary sub-byte store, both nibbles of a byte must have one
// writer. This preserves the other nibble, but does not synchronize competing
// threads.
template <typename T, typename Index>
__device__ inline void fp4_packed_store(T *data, Index index,
                                        __mt_fp4_e2m1 value) {
  using Byte =
      typename std::conditional<std::is_volatile<T>::value,
                                volatile unsigned char, unsigned char>::type;
  Byte *bytes = reinterpret_cast<Byte *>(data);
  const int shift = (index & 1) * 4;
  const unsigned char previous = bytes[index / 2];
  bytes[index / 2] =
      (previous & ~(0xf << shift)) | ((value.__x & 0xf) << shift);
}

__device__ inline __mt_fp4_e2m1 fp4x8_get(uint32_t bits, int lane) {
  __mt_fp4_e2m1 value;
  value.__x = (bits >> (lane * 4)) & 0xf;
  return value;
}

__device__ inline void fp4x8_set(uint32_t &bits, int lane,
                                 __mt_fp4_e2m1 value) {
  const unsigned shift = lane * 4;
  bits = (bits & ~(uint32_t{0xf} << shift)) |
         (static_cast<uint32_t>(value.__x & 0xf) << shift);
}

template <typename... Args>
__device__ inline uint32_t make_fp4x8(Args... values) {
  static_assert(sizeof...(Args) == 8);
  const __mt_fp4_e2m1 lanes[] = {values...};
  uint32_t bits = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    fp4x8_set(bits, i, lanes[i]);
  return bits;
}

} // namespace tl
