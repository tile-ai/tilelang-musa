#pragma once

#include "intrin.h"
#include <cmath>
#include <cstdint>
#include <mma.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_fp8.h>
#include <type_traits>

namespace tl {

// Private tags for the register MMA ABI; independent of frontend dtype enums.
enum class MmaDataType {
  kFloat16,
  kBFloat16,
  kFloat8_e4m3,
  kFloat8_e5m2,
  kFloat32,
  kTensorFloat32,
  kInt8,
  kInt32
};

namespace detail {

template <class Element>
TL_DEVICE Element mma_read(const void *source, int index) {
  Element value;
  const auto *bytes = static_cast<const unsigned char *>(source);
  __builtin_memcpy(&value, bytes + index * sizeof(Element), sizeof(Element));
  return value;
}

template <class Element>
TL_DEVICE void mma_write(void *destination, int index, Element value) {
  auto *bytes = static_cast<unsigned char *>(destination);
  __builtin_memcpy(bytes + index * sizeof(Element), &value, sizeof(Element));
}

template <class Element, int Bits> struct MmaFloatOperand {
  using Native = Element;
  using Value = float;
  static constexpr int kBits = Bits;
  static TL_DEVICE Value load(const void *source, int index) {
    return static_cast<float>(mma_read<Element>(source, index));
  }
};

template <MmaDataType Type> struct MmaOperand;
template <>
struct MmaOperand<MmaDataType::kFloat16> : MmaFloatOperand<__half, 16> {};
template <>
struct MmaOperand<MmaDataType::kBFloat16> : MmaFloatOperand<__mt_bfloat16, 16> {
};
template <>
struct MmaOperand<MmaDataType::kFloat8_e4m3>
    : MmaFloatOperand<__mt_fp8_e4m3, 8> {};
template <>
struct MmaOperand<MmaDataType::kFloat8_e5m2>
    : MmaFloatOperand<__mt_fp8_e5m2, 8> {};
template <>
struct MmaOperand<MmaDataType::kFloat32> : MmaFloatOperand<float, 32> {};

template <>
struct MmaOperand<MmaDataType::kTensorFloat32> : MmaFloatOperand<float, 32> {
  using Native = mtmusa::wmma::precision::tf32;
  static TL_DEVICE float load(const void *source, int index) {
    float value = mma_read<float>(source, index);
    unsigned bits = __float_as_uint(value);
    // Round finite inputs to TF32's ten fraction bits, with ties away from
    // zero.
    if ((bits & 0x7f800000u) != 0x7f800000u) {
      bits = (bits + 0x1000u) & ~0x1fffu;
    }
    return __uint_as_float(bits);
  }
};

template <> struct MmaOperand<MmaDataType::kInt8> {
  using Native = int8_t;
  using Value = int;
  static constexpr int kBits = 8;
  static TL_DEVICE Value load(const void *source, int index) {
    return mma_read<int8_t>(source, index);
  }
};

template <MmaDataType Type> struct MmaAccumulator;
template <> struct MmaAccumulator<MmaDataType::kFloat32> {
  using Register = float;
  using Value = float;
  static TL_DEVICE Value load(const void *source, int index) {
    return mma_read<float>(source, index);
  }
  static TL_DEVICE void store(void *destination, int index, Value value) {
    mma_write(destination, index, value);
  }
};

template <> struct MmaAccumulator<MmaDataType::kFloat16> {
  using Register = uint32_t;
  using Value = float;
  static TL_DEVICE Value load(const void *source, int index) {
    return __half2float(mma_read<__half>(source, index));
  }
  static TL_DEVICE void store(void *destination, int index, Value value) {
    mma_write(destination, index, __float2half(value));
  }
};

template <> struct MmaAccumulator<MmaDataType::kInt32> {
  using Register = uint32_t;
  using Value = uint32_t;
  static TL_DEVICE Value load(const void *source, int index) {
    return mma_read<uint32_t>(source, index);
  }
  static TL_DEVICE void store(void *destination, int index, Value value) {
    mma_write(destination, index, value);
  }
};

// Distribute packed row tiles over a 32-thread group. The same mapping applies
// to transposed operands after exchanging their logical row/column coordinates.
template <int Rows, int Columns, int Pack> struct MmaOperandLayout {
  static constexpr int kColumnThreads =
      Rows < 8
          ? 32 / Rows
          : (Columns / Pack < 1 ? 1
                                : (Columns / Pack < 4 ? Columns / Pack : 4));
  static constexpr int kRowThreads = 32 / kColumnThreads;
  static_assert(Rows % kRowThreads == 0 &&
                    Columns % (kColumnThreads * Pack) == 0,
                "tl::mma_sync: shape does not fit packed operand fragments");

  static TL_DEVICE int lane(int row, int column) {
    return row % kRowThreads * kColumnThreads + column / Pack % kColumnThreads;
  }
  static TL_DEVICE int element(int row, int column) {
    return (column / (kColumnThreads * Pack) * (Rows / kRowThreads) +
            row / kRowThreads) *
               Pack +
           column % Pack;
  }
};

template <class Value, int Size>
TL_DEVICE Value mma_gather(const Value (&fragment)[Size], int source_lane,
                           int source_element) {
  Value result{};
  // Every lane shuffles the same element index before selecting its own value.
  // Shuffling fragment[source_element] directly would read the source lane's
  // independently chosen element instead of the requested one.
#pragma unroll 1
  for (int i = 0; i < Size; ++i) {
    Value value = __shfl_sync(0xffffffffu, fragment[i], source_lane, 32);
    if (i == source_element) {
      result = value;
    }
  }
  return result;
}

template <MmaDataType AType, MmaDataType BType, MmaDataType CType, int M, int N,
          int K, bool TransA, bool TransB, bool Saturate = false>
TL_DEVICE void mma_fma(void *c, const void *a, const void *b) {
  static_assert(M > 0 && N > 0 && K > 0 && M % 8 == 0 && N % 8 == 0,
                "tl::mma_sync: M and N must be positive multiples of eight");
  static_assert(!Saturate, "tl::mma_sync: saturation is not supported");
  using AOperand = MmaOperand<AType>;
  using BOperand = MmaOperand<BType>;
  using Accumulator = MmaAccumulator<CType>;
  using ALayout =
      std::conditional_t<TransA, MmaOperandLayout<K, M, 32 / AOperand::kBits>,
                         MmaOperandLayout<M, K, 32 / AOperand::kBits>>;
  using BLayout =
      std::conditional_t<TransB, MmaOperandLayout<N, K, 32 / BOperand::kBits>,
                         MmaOperandLayout<K, N, 32 / BOperand::kBits>>;
  static_assert(M * K % 32 == 0 && N * K % 32 == 0,
                "tl::mma_sync: operand sizes must divide across 32 threads");
  static_assert(CType != MmaDataType::kInt32 || (AType == MmaDataType::kInt8 &&
                                                 BType == MmaDataType::kInt8),
                "tl::mma_sync: INT32 accumulation requires INT8 operands");
  constexpr int kAElements = M * K / 32;
  constexpr int kBElements = N * K / 32;
  constexpr int kCElements = M * N / 32;
  typename AOperand::Value a_values[kAElements];
  typename BOperand::Value b_values[kBElements];
#pragma unroll 1
  for (int i = 0; i < kAElements; ++i) {
    a_values[i] = AOperand::load(a, i);
  }
#pragma unroll 1
  for (int i = 0; i < kBElements; ++i) {
    b_values[i] = BOperand::load(b, i);
  }
  const int lane =
      (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) %
      32;
#pragma unroll 1
  for (int i = 0; i < kCElements; ++i) {
    const int row = lane / 4 + (i / 2 % (M / 8)) * 8;
    const int column = lane % 4 * 2 + i % 2 + i / (2 * (M / 8)) * 8;
    auto value = Accumulator::load(c, i);
#pragma unroll 1
    for (int k = 0; k < K; ++k) {
      const int a_row = TransA ? k : row;
      const int a_column = TransA ? row : k;
      const int b_row = TransB ? column : k;
      const int b_column = TransB ? k : column;
      auto av = mma_gather(a_values, ALayout::lane(a_row, a_column),
                           ALayout::element(a_row, a_column));
      auto bv = mma_gather(b_values, BLayout::lane(b_row, b_column),
                           BLayout::element(b_row, b_column));
      if constexpr (CType == MmaDataType::kInt32) {
        value += static_cast<uint32_t>(av * bv);
      } else {
        value = fmaf(static_cast<float>(av), static_cast<float>(bv), value);
      }
    }
    Accumulator::store(c, i, value);
  }
}

template <MmaDataType AType, MmaDataType BType, MmaDataType CType, int M, int N,
          int K>
struct MmaUseWmma {
  static constexpr bool value = [] {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ == 310
    constexpr bool half_inputs =
        AType == BType &&
        (AType == MmaDataType::kFloat16 || AType == MmaDataType::kBFloat16);
    constexpr bool half_output =
        CType == MmaDataType::kFloat32 ||
        (CType == MmaDataType::kFloat16 && AType == MmaDataType::kFloat16);
    constexpr bool half_shape = (M == 16 && N == 8 && K == 16) ||
                                (M == 8 && N == 16 && K == 16) ||
                                (M == 16 && N == 16 && (K == 16 || K == 32));
    bool supported = half_inputs && half_output && half_shape;
    constexpr bool fp8_inputs = (AType == MmaDataType::kFloat8_e4m3 ||
                                 AType == MmaDataType::kFloat8_e5m2) &&
                                (BType == MmaDataType::kFloat8_e4m3 ||
                                 BType == MmaDataType::kFloat8_e5m2);
    constexpr bool byte_shape = M == 16 && N == 8 && K == 16;
    supported |= fp8_inputs && CType == MmaDataType::kFloat32 && byte_shape;
    supported |= AType == MmaDataType::kInt8 && BType == MmaDataType::kInt8 &&
                 CType == MmaDataType::kInt32 && byte_shape;
    supported |= half_inputs && half_output && M == 16 && N == 8 && K == 8;
    supported |= AType == MmaDataType::kTensorFloat32 &&
                 BType == MmaDataType::kTensorFloat32 &&
                 CType == MmaDataType::kFloat32 && M == 16 && N == 8 &&
                 (K == 4 || K == 8);
    return supported;
#else
    return false;
#endif
  }();
};

template <int Spatial, int Reduction, int Pack, bool KMajor>
struct MmaWmmaOperandLayout {
  static TL_DEVICE int spatial(int lane, int element) {
    if constexpr (KMajor) {
      return lane / 4 + element / Pack / (Reduction / (4 * Pack)) * 8;
    } else {
      return lane % (8 / Pack) * Pack + element % Pack +
             element / Pack % (Spatial / 8) * 8;
    }
  }
  static TL_DEVICE int reduction(int lane, int element) {
    if constexpr (KMajor) {
      return lane % 4 * Pack + element % Pack +
             element / Pack % (Reduction / (4 * Pack)) * (4 * Pack);
    } else {
      return lane / (8 / Pack) + element / Pack / (Spatial / 8) * (4 * Pack);
    }
  }
};

template <MmaDataType Type, class Element, int Size>
TL_DEVICE void mma_load_bits(uint32_t (&values)[Size], const void *source) {
  static_assert(sizeof(Element) <= sizeof(uint32_t));
  for (int i = 0; i < Size; ++i) {
    uint32_t bits = 0;
    if constexpr (Type == MmaDataType::kTensorFloat32) {
      float value = MmaOperand<Type>::load(source, i);
      __builtin_memcpy(&bits, &value, sizeof(value));
    } else {
      Element value = mma_read<Element>(source, i);
      __builtin_memcpy(&bits, &value, sizeof(value));
    }
    values[i] = bits;
  }
}

template <MmaDataType AType, MmaDataType BType, MmaDataType CType, int M, int N,
          int K, bool TransA, bool TransB>
TL_DEVICE void mma_wmma(void *c, const void *a, const void *b) {
  namespace w = mtmusa::wmma;
  using AOperand = MmaOperand<AType>;
  using BOperand = MmaOperand<BType>;
  using Accumulator = MmaAccumulator<CType>;
  using AInput =
      std::conditional_t<TransA, MmaOperandLayout<K, M, 32 / AOperand::kBits>,
                         MmaOperandLayout<M, K, 32 / AOperand::kBits>>;
  using BInput =
      std::conditional_t<TransB, MmaOperandLayout<N, K, 32 / BOperand::kBits>,
                         MmaOperandLayout<K, N, 32 / BOperand::kBits>>;
  using ANativeLayout = std::conditional_t<TransA, w::col_major, w::row_major>;
  using BNativeLayout = std::conditional_t<TransB, w::col_major, w::row_major>;
  // The SDK's FP16 m16n16k16 fragment uses a legacy, redundant operand
  // representation. Zero-pad to the regular k32 fragment instead.
  constexpr int kNativeK =
      AType == MmaDataType::kFloat16 && M == 16 && N == 16 && K == 16 ? 32 : K;
  using AFragment = w::fragment<w::matrix_a, M, N, kNativeK,
                                typename AOperand::Native, ANativeLayout>;
  using BFragment = w::fragment<w::matrix_b, M, N, kNativeK,
                                typename BOperand::Native, BNativeLayout>;
  using CNative = std::conditional_t<CType == MmaDataType::kInt32, int, float>;
  using CFragment = w::fragment<w::accumulator, M, N, kNativeK, CNative>;
  using ANative = typename AFragment::storage_element_type;
  using BNative = typename BFragment::storage_element_type;
  using CNativeElement = typename CFragment::storage_element_type;
  using Value = typename Accumulator::Value;
  using AMap = MmaWmmaOperandLayout<M, kNativeK, 32 / AOperand::kBits, !TransA>;
  using BMap = MmaWmmaOperandLayout<N, kNativeK, 32 / BOperand::kBits, TransB>;
  constexpr int kAElements = M * K / 32;
  constexpr int kBElements = N * K / 32;
  constexpr int kCElements = M * N / 32;
  static_assert(AFragment::num_storage_elements == M * kNativeK / 32 &&
                BFragment::num_storage_elements == N * kNativeK / 32 &&
                CFragment::num_storage_elements == kCElements);
  constexpr int kNativeRows = 4;
  constexpr int kNativeColumns = 32 / kNativeRows;
  const int lane =
      (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) %
      32;
  uint32_t a_bits[kAElements], b_bits[kBElements];
  Value c_values[kCElements], d_values[kCElements];
  mma_load_bits<AType, ANative>(a_bits, a);
  mma_load_bits<BType, BNative>(b_bits, b);
  for (int i = 0; i < kCElements; ++i) {
    c_values[i] = Accumulator::load(c, i);
  }
  AFragment a_fragment;
  BFragment b_fragment;
  CFragment c_fragment, d_fragment;
  // Adapt the existing operand slots to the native MUSA C fragments.
  for (int i = 0; i < AFragment::num_storage_elements; ++i) {
    const int spatial = AMap::spatial(lane, i);
    const int reduction = AMap::reduction(lane, i);
    const int row = TransA ? reduction % K : spatial;
    const int column = TransA ? spatial : reduction % K;
    auto bits = mma_gather(a_bits, AInput::lane(row, column),
                           AInput::element(row, column));
    if (reduction >= K)
      bits = 0;
    a_fragment.x[i] = mma_read<ANative>(&bits, 0);
  }
  for (int i = 0; i < BFragment::num_storage_elements; ++i) {
    const int spatial = BMap::spatial(lane, i);
    const int reduction = BMap::reduction(lane, i);
    const int row = TransB ? spatial : reduction % K;
    const int column = TransB ? reduction % K : spatial;
    auto bits = mma_gather(b_bits, BInput::lane(row, column),
                           BInput::element(row, column));
    if (reduction >= K)
      bits = 0;
    b_fragment.x[i] = mma_read<BNative>(&bits, 0);
  }
  for (int i = 0; i < kCElements; ++i) {
    const int row =
        lane / kNativeColumns + i / (N / kNativeColumns) * kNativeRows;
    const int column =
        lane % kNativeColumns + i % (N / kNativeColumns) * kNativeColumns;
    const int source_lane = row % 8 * 4 + column % 8 / 2;
    const int source_element =
        (column / 8 * (M / 8) + row / 8) * 2 + column % 2;
    auto value = mma_gather(c_values, source_lane, source_element);
    c_fragment.x[i] = mma_read<CNativeElement>(&value, 0);
  }
  w::mma_sync(d_fragment, a_fragment, b_fragment, c_fragment);
  for (int i = 0; i < kCElements; ++i) {
    d_values[i] = mma_read<Value>(&d_fragment.x[i], 0);
  }
  for (int i = 0; i < kCElements; ++i) {
    const int row = lane / 4 + i / 2 % (M / 8) * 8;
    const int column = lane % 4 * 2 + i % 2 + i / (2 * (M / 8)) * 8;
    const int source_lane =
        row % kNativeRows * kNativeColumns + column % kNativeColumns;
    const int source_element =
        row / kNativeRows * (N / kNativeColumns) + column / kNativeColumns;
    Accumulator::store(c, i, mma_gather(d_values, source_lane, source_element));
  }
}

} // namespace detail

template <MmaDataType AType, MmaDataType BType, MmaDataType CType, int M, int N,
          int K, bool TransA, bool TransB, bool Saturate = false>
TL_DEVICE void mma_sync(typename detail::MmaAccumulator<CType>::Register *c,
                        const uint32_t *a, const uint32_t *b) {
  static_assert(!Saturate, "tl::mma_sync: saturation is not supported");
  if constexpr (detail::MmaUseWmma<AType, BType, CType, M, N, K>::value) {
    detail::mma_wmma<AType, BType, CType, M, N, K, TransA, TransB>(c, a, b);
  } else {
    detail::mma_fma<AType, BType, CType, M, N, K, TransA, TransB, Saturate>(
        c, a, b);
  }
}

} // namespace tl
