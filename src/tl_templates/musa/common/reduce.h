#pragma once

#include "intrin.h"
#include "math.h"

#include <cstdint>
#include <type_traits>

namespace tl {

template <typename T, typename ReduceOp>
TL_DEVICE T warp_reduce(T value, ReduceOp op);

template <typename T> struct AccType { using type = T; };

#ifdef TL_MUSA_ENABLE_FP16
template <> struct AccType<half> { using type = float; };
#endif

#ifdef TL_MUSA_ENABLE_BF16
template <> struct AccType<mt_bfloat16> { using type = float; };
#endif

struct SumOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x + y;
  }
};

TL_DEVICE float2 reduce_burst_sum2(float2 a, float2 b) {
  return tl::add2(a, b);
}

TL_DEVICE float4 reduce_burst_sum4(float4 a, float4 b) {
  return tl::add4(a, b);
}

TL_DEVICE float2 reduce_burst_max2(float2 a, float2 b) {
  return tl::max2(a, b);
}

TL_DEVICE float4 reduce_burst_max4(float4 a, float4 b) {
  return tl::max4(a, b);
}

struct ReduceBurstSumOp {
  TL_DEVICE float2 operator()(float2 a, float2 b) {
    return reduce_burst_sum2(a, b);
  }
  TL_DEVICE float4 operator()(float4 a, float4 b) {
    return reduce_burst_sum4(a, b);
  }
};

struct ReduceBurstMaxOp {
  TL_DEVICE float2 operator()(float2 a, float2 b) {
    return reduce_burst_max2(a, b);
  }
  TL_DEVICE float4 operator()(float4 a, float4 b) {
    return reduce_burst_max4(a, b);
  }
};

struct MaxOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x > y ? x : y;
  }

  TL_DEVICE float operator()(float const &x, float const &y) {
    return fmaxf(x, y);
  }

  TL_DEVICE double operator()(double const &x, double const &y) {
    return fmax(x, y);
  }

#ifdef TL_MUSA_ENABLE_FP16
  TL_DEVICE half operator()(half const &x, half const &y) {
    return __hmax(x, y);
  }
#endif

#ifdef TL_MUSA_ENABLE_BF16
  TL_DEVICE mt_bfloat16 operator()(mt_bfloat16 const &x, mt_bfloat16 const &y) {
    return __hmax(x, y);
  }
#endif
};

struct MinOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x < y ? x : y;
  }

  TL_DEVICE float operator()(float const &x, float const &y) {
    return fminf(x, y);
  }

  TL_DEVICE double operator()(double const &x, double const &y) {
    return fmin(x, y);
  }

#ifdef TL_MUSA_ENABLE_FP16
  TL_DEVICE half operator()(half const &x, half const &y) {
    return __hmin(x, y);
  }
#endif

#ifdef TL_MUSA_ENABLE_BF16
  TL_DEVICE mt_bfloat16 operator()(mt_bfloat16 const &x, mt_bfloat16 const &y) {
    return __hmin(x, y);
  }
#endif
};

#if defined(TL_MUSA_ENABLE_FP16) || defined(TL_MUSA_ENABLE_BF16)
struct MaxOpNan {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::max_nan(x, y);
  }
};

struct MinOpNan {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::min_nan(x, y);
  }
};
#endif

#if defined(TL_MUSA_ENABLE_FP16) || defined(TL_MUSA_ENABLE_BF16)
struct PackedSumOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::add2(x, y);
  }
};

struct PackedMaxOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::max2(x, y);
  }
};

struct PackedMinOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::min2(x, y);
  }
};

struct PackedMaxOpNan {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::max2_nan(x, y);
  }
};

struct PackedMinOpNan {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::min2_nan(x, y);
  }
};
#endif

#ifdef TL_MUSA_ENABLE_FP16
using SumOp_fp16x2 = PackedSumOp;
using MaxOp_fp16x2 = PackedMaxOp;
using MinOp_fp16x2 = PackedMinOp;
using MaxOpNan_fp16x2 = PackedMaxOpNan;
using MinOpNan_fp16x2 = PackedMinOpNan;
#endif

#ifdef TL_MUSA_ENABLE_BF16
using SumOp_bf16x2 = PackedSumOp;
using MaxOp_bf16x2 = PackedMaxOp;
using MinOp_bf16x2 = PackedMinOp;
using MaxOpNan_bf16x2 = PackedMaxOpNan;
using MinOpNan_bf16x2 = PackedMinOpNan;
#endif

struct BitAndOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x & y;
  }
};

struct BitOrOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x | y;
  }
};

struct BitXorOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x ^ y;
  }
};

struct SyncThreadsBarrier {
  template <int phase = 0> static TL_DEVICE void sync(int = 0) {
    __syncthreads();
  }
};

template <typename T>
TL_DEVICE T shfl_xor_sync(unsigned mask, T val, int lane_mask) {
  return __shfl_xor_sync(mask, val, lane_mask);
}

TL_DEVICE float2 shfl_xor_sync(unsigned mask, float2 val, int lane_mask) {
  float2 out;
  out.x = __shfl_xor_sync(mask, val.x, lane_mask);
  out.y = __shfl_xor_sync(mask, val.y, lane_mask);
  return out;
}

TL_DEVICE float4 shfl_xor_sync(unsigned mask, float4 value, int lane_mask) {
  return float4{__shfl_xor_sync(mask, value.x, lane_mask),
                __shfl_xor_sync(mask, value.y, lane_mask),
                __shfl_xor_sync(mask, value.z, lane_mask),
                __shfl_xor_sync(mask, value.w, lane_mask)};
}

#ifdef TL_MUSA_ENABLE_FP16
TL_DEVICE half shfl_xor_sync(unsigned mask, half val, int lane_mask) {
  float raw = static_cast<float>(val);
  return half(__shfl_xor_sync(mask, raw, lane_mask));
}

TL_DEVICE half2 shfl_xor_sync(unsigned mask, half2 value, int lane_mask) {
  const unsigned bits = tl::vector_get<unsigned>(value, 0);
  const unsigned shuffled = __shfl_xor_sync(mask, bits, lane_mask);
  return tl::vector_get<half2>(shuffled, 0);
}
#endif

#ifdef TL_MUSA_ENABLE_BF16
TL_DEVICE mt_bfloat16 shfl_xor_sync(unsigned mask, mt_bfloat16 val,
                                    int lane_mask) {
  float raw = static_cast<float>(val);
  return mt_bfloat16(__shfl_xor_sync(mask, raw, lane_mask));
}

TL_DEVICE mt_bfloat162 shfl_xor_sync(unsigned mask, mt_bfloat162 value,
                                     int lane_mask) {
  const unsigned bits = tl::vector_get<unsigned>(value, 0);
  const unsigned shuffled = __shfl_xor_sync(mask, bits, lane_mask);
  return tl::vector_get<mt_bfloat162>(shuffled, 0);
}
#endif

template <class Reducer, int threads, int scale, int thread_offset = 0,
          class Barrier = SyncThreadsBarrier, int batch_size = 1,
          int workspace_stride = 0>
struct AllReduce {
  static_assert(threads > 0, "tl::AllReduce threads must be positive");
  static_assert(scale > 0, "tl::AllReduce scale must be positive");
  static_assert(threads % scale == 0,
                "tl::AllReduce threads must be divisible by scale");
  static_assert(((threads / scale) & (threads / scale - 1)) == 0,
                "tl::AllReduce reduce width must be a power of two");

  template <typename T>
  static TL_DEVICE T run(T x, T *red_buf = nullptr, int barrier_base = 0) {
    if constexpr (threads == scale) {
      return x;
    } else {
      return butterfly_reduce_scalar(x, red_buf, barrier_base);
    }
  }

  template <typename T>
  static TL_DEVICE void run_batch(T *x, T *red_buf = nullptr,
                                  int barrier_base = 0) {
    if constexpr (threads == scale) {
      return;
    } else {
      butterfly_reduce_batch(x, red_buf, barrier_base);
    }
  }

private:
  using Next = AllReduce<Reducer, threads / 2, scale, thread_offset, Barrier,
                         batch_size, workspace_stride>;

  template <typename T>
  static TL_DEVICE T butterfly_reduce_scalar(T x, T *red_buf,
                                             int barrier_base) {
    constexpr int offset = threads / 2;
    if constexpr (offset >= 32) {
      Barrier::template sync<1>(barrier_base);
      red_buf[threadIdx.x - thread_offset] = x;
      Barrier::template sync<2>(barrier_base);
      x = Reducer()(x, red_buf[(threadIdx.x - thread_offset) ^ offset]);
    } else {
      x = Reducer()(x, tl::shfl_xor_sync(uint32_t(-1), x, offset));
    }
    if constexpr (offset == scale) {
      return x;
    } else {
      return Next::run(x, red_buf, barrier_base);
    }
  }

  template <typename T>
  static TL_DEVICE void butterfly_reduce_batch(T *x, T *red_buf,
                                               int barrier_base) {
    constexpr int offset = threads / 2;
    if constexpr (offset >= 32) {
      Barrier::template sync<1>(barrier_base);
#pragma unroll
      for (int i = 0; i < batch_size; i++) {
        red_buf[(threadIdx.x - thread_offset) + i * workspace_stride] = x[i];
      }
      Barrier::template sync<2>(barrier_base);
#pragma unroll
      for (int i = 0; i < batch_size; i++) {
        x[i] =
            Reducer()(x[i], red_buf[((threadIdx.x - thread_offset) ^ offset) +
                                    i * workspace_stride]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < batch_size; i++) {
        x[i] = Reducer()(x[i], tl::shfl_xor_sync(uint32_t(-1), x[i], offset));
      }
    }
    if constexpr (offset == scale) {
      return;
    } else {
      Next::run_batch(x, red_buf, barrier_base);
    }
  }
};

template <typename T, typename ReduceOp>
TL_DEVICE T warp_reduce(T value, ReduceOp op) {
  constexpr uint32_t mask = 0xffffffff;
  int warp_size = detail::default_warp_size();
  for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
    value = op(value, tl::shfl_xor_sync(mask, value, offset));
  }
  return value;
}

template <typename T> TL_DEVICE T warp_reduce_sum(T value) {
  return warp_reduce<T>(value, SumOp());
}

template <typename T> TL_DEVICE T warp_reduce_max(T value) {
  return warp_reduce<T>(value, MaxOp());
}

template <typename T> TL_DEVICE T warp_reduce_min(T value) {
  return warp_reduce<T>(value, MinOp());
}

template <typename T> TL_DEVICE T warp_reduce_bitand(T value) {
  return warp_reduce<T>(value, BitAndOp());
}

template <typename T> TL_DEVICE T warp_reduce_bitor(T value) {
  return warp_reduce<T>(value, BitOrOp());
}

} // namespace tl
