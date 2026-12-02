#pragma once

#include <sqmma.h>

#include <tl_templates/musa/common/intrin.h>

namespace tl {
namespace sqmma {

struct f16 {};
struct bf16 {};
struct f32 {};
struct tf32 {};
struct s8 {};
struct s32 {};
struct u8 {};
struct e4m3 {};
struct e5m2 {};

// MP31 encodes clear as 0 and accumulate as 1. SDK releases have swapped
// the init_none/init_zero names; keep the instruction meaning independent
// of those names.
enum class ScaleOut { Zero = 0, One = 1 };

template <typename Tag> struct type_traits;

template <> struct type_traits<f16> {
  using element_type = __half;
  using storage_type = __half;
  static constexpr int element_bits = 16;
};

template <> struct type_traits<bf16> {
  using element_type = __mt_bfloat16;
  using storage_type = __mt_bfloat16;
  static constexpr int element_bits = 16;
};

template <> struct type_traits<f32> {
  using element_type = float;
  using storage_type = float;
  static constexpr int element_bits = 32;
};

template <> struct type_traits<tf32> {
  using element_type = mtmusa::sqmma::precision::tf32;
  using storage_type = float;
  static constexpr int element_bits = 32;
};

template <> struct type_traits<s8> {
  using element_type = signed char;
  using storage_type = signed char;
  static constexpr int element_bits = 8;
};

template <> struct type_traits<s32> {
  using element_type = int;
  using storage_type = int;
  static constexpr int element_bits = 32;
};

template <> struct type_traits<u8> {
  using element_type = unsigned char;
  using storage_type = unsigned char;
  static constexpr int element_bits = 8;
};

template <> struct type_traits<e4m3> {
  using element_type = __mt_fp8_e4m3;
  using storage_type = __mt_fp8_e4m3;
  static constexpr int element_bits = 8;
};

template <> struct type_traits<e5m2> {
  using element_type = __mt_fp8_e5m2;
  using storage_type = __mt_fp8_e5m2;
  static constexpr int element_bits = 8;
};

template <typename Tag> struct descriptor_pointer_traits {
  using type = typename type_traits<Tag>::element_type;
};

template <> struct descriptor_pointer_traits<tf32> {
  using type = float;
};

template <typename Tag>
TL_DEVICE const typename descriptor_pointer_traits<Tag>::type *
offset_pointer(const void *base, int element_offset) {
  using DescriptorPointer = typename descriptor_pointer_traits<Tag>::type;
  using Storage = typename type_traits<Tag>::storage_type;
  const auto *storage = reinterpret_cast<const Storage *>(base);
  return reinterpret_cast<const DescriptorPointer *>(storage + element_offset);
}

constexpr int kMaxLeadingStrideBytes = 256;

constexpr int panel_extent(int contiguous_extent, int element_bytes) {
  return contiguous_extent * element_bytes <= kMaxLeadingStrideBytes
             ? contiguous_extent
             : kMaxLeadingStrideBytes / element_bytes;
}

TL_DEVICE unsigned panelized_offset(unsigned outer, unsigned contiguous,
                                    unsigned outer_extent,
                                    unsigned contiguous_extent,
                                    unsigned panel_size) {
  const unsigned panel = contiguous / panel_size;
  const unsigned in_panel = contiguous % panel_size;
  return panel * outer_extent * panel_size + outer * panel_size + in_panel;
}

// Linear logical storage addresses can include alias offsets, leading
// dimensions, subregions and pipeline stages. Panel pitch belongs to the
// backing allocation, not the smaller GEMM region.
// Valid descriptor offsets are nonnegative and relative to the shared backing
// allocation. Preserve that range in the arithmetic so power-of-two pitches
// become shifts/masks instead of signed division correction sequences.
TL_DEVICE unsigned storage_offset(unsigned logical, unsigned rows, unsigned cols,
                                  unsigned panel) {
  if (cols == panel) return logical;
  const unsigned plane_size = rows * cols;
  const unsigned plane = logical / plane_size;
  const unsigned within = logical % plane_size;
  return plane * plane_size +
         panelized_offset(within / cols, within % cols, rows, cols, panel);
}

template <typename Tag>
TL_DEVICE mtmusa::sqmma::swizzle_granularity
get_swizzle_granularity(bool k_major) {
  if (k_major) {
    return mtmusa::sqmma::sg_16_byte;
  }
  constexpr int element_bits = type_traits<Tag>::element_bits;
  return element_bits == 32   ? mtmusa::sqmma::sg_64_byte
         : element_bits == 16 ? mtmusa::sqmma::sg_32_byte
                              : mtmusa::sqmma::sg_16_byte;
}

template <typename Desc, typename Tag>
TL_DEVICE void make_descriptor(
    mtmusa::sqmma::sqmmadesc<Desc, typename type_traits<Tag>::element_type>
        &desc,
    const void *base, int element_offset, unsigned leading_stride_bytes,
    mtmusa::sqmma::swizzle_granularity granularity) {
  // MP31 uses byte addresses in bits [0,18), log2(stride)-2 in [18,21),
  // and the swizzle granularity in [21,23). Keep descriptor construction in
  // integer arithmetic: MCC 5.3's make_sqmma_desc lowering can corrupt
  // descriptors in persistent grouped GEMMs with dynamic shared addresses.
  // The public SDK descriptor type and mma_sync interface remain unchanged.
  const unsigned address =
      __cvta_generic_to_shared(offset_pointer<Tag>(base, element_offset));
  desc.desc_ = (address & 0x3ffffu) |
               ((__builtin_ctz(leading_stride_bytes) - 2) << 18) |
               (static_cast<unsigned>(granularity) << 21);
}

} // namespace sqmma

template <int WGWait = 0> TL_DEVICE void wait_sqmma() {
  static_assert(WGWait == 0,
                "MP31 SQMMA only supports waiting for all operations");
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ == 310
  // MTCC exposes SQMMA issue through mtmusa::sqmma::mma_sync, but the current
  // public header does not provide the matching wait wrapper. Keep the builtin
  // isolated here until MTCC publishes that API.
  __musa_sqmma_wait();
#elif defined(__MUSA_ARCH__)
  static_assert(WGWait != WGWait, "MP31 SQMMA requires __MUSA_ARCH__ == 310");
#endif
}

template <int M, int N, int K, int NumWarpM, int NumWarpN, int InstM, int InstN,
          int InstK, typename ATag, typename BTag, typename CTag,
          int WGWait = 0>
TL_DEVICE void
sqmma_ss(const void *a, const void *b, void *c, unsigned stride_a,
         unsigned stride_b, int a_col_major, int b_col_major, bool clear_accum,
         int a_plane_offset = 0, int b_plane_offset = 0, int a_root_rows = 0,
         int a_root_cols = 0, int b_root_rows = 0, int b_root_cols = 0,
         int thread_offset = 0, int a_panel = 0, int b_panel = 0) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ == 310
  namespace mt = mtmusa::sqmma;
  using AElement = typename sqmma::type_traits<ATag>::element_type;
  using BElement = typename sqmma::type_traits<BTag>::element_type;
  using CElement = typename sqmma::type_traits<CTag>::element_type;
  using AStorage = typename sqmma::type_traits<ATag>::storage_type;
  using BStorage = typename sqmma::type_traits<BTag>::storage_type;
  using Accumulator =
      mt::fragment<mt::accumulator, InstM, InstN, InstK, CElement>;

  static_assert(WGWait == -1 || WGWait == 0,
                "MP31 SQMMA supports only deferred wait (-1) or wait-all (0)");
  static_assert(NumWarpM > 0 && NumWarpM % 4 == 0,
                "MP31 SQMMA requires NumWarpM to be a positive multiple of 4");
  static_assert(NumWarpN > 0, "MP31 SQMMA requires NumWarpN > 0");
  static_assert(M % (NumWarpM / 4) == 0,
                "M must be divisible by the M-direction squad count");
  static_assert(N % NumWarpN == 0,
                "N must be divisible by the N-direction squad count");

  constexpr int kSquadThreads = 128;
  constexpr int kSquadM = NumWarpM / 4;
  constexpr int kSquadN = NumWarpN;
  constexpr int kSquadTileM = M / kSquadM;
  constexpr int kSquadTileN = N / kSquadN;
  constexpr int kInstCountM = kSquadTileM / InstM;
  constexpr int kInstCountN = kSquadTileN / InstN;
  constexpr int kInstCountK = K / InstK;
  constexpr int kCElementsPerThread = InstM * InstN / kSquadThreads;
  static_assert(kSquadTileM % InstM == 0 && kSquadTileN % InstN == 0 &&
                    K % InstK == 0,
                "SQMMA native instruction must tile the squad GEMM exactly");
  static_assert(InstM * InstN % kSquadThreads == 0,
                "SQMMA accumulator must distribute evenly over a squad");

  const int a_cols = a_root_cols ? a_root_cols : stride_a;
  const int b_cols = b_root_cols ? b_root_cols : stride_b;
  const int a_rows = a_root_rows ? a_root_rows : (a_col_major ? K : M);
  const int b_rows = b_root_rows ? b_root_rows : (b_col_major ? N : K);
  // Explicit continuity belongs to the backing allocation. Keep the default
  // for callers that do not supply the validated physical panel widths.
  const int a_panel_cols =
      a_panel ? a_panel : sqmma::panel_extent(a_cols, sizeof(AStorage));
  const int b_panel_cols =
      b_panel ? b_panel : sqmma::panel_extent(b_cols, sizeof(BStorage));

  // Manual producer/consumer regions may start after other block threads.
  // Fragment ownership is relative to that region, not the physical block.
  const int squad_id =
      (static_cast<int>(threadIdx.x) - thread_offset) / kSquadThreads;
  const int squad_m = squad_id % kSquadM;
  const int squad_n = squad_id / kSquadM;
  const int squad_row = squad_m * kSquadTileM;
  const int squad_col = squad_n * kSquadTileN;

  const auto a_layout = a_col_major ? mt::mem_col_major : mt::mem_row_major;
  const auto b_layout = b_col_major ? mt::mem_col_major : mt::mem_row_major;
  const auto a_swizzle = sqmma::get_swizzle_granularity<ATag>(!a_col_major);
  const auto b_swizzle = sqmma::get_swizzle_granularity<BTag>(b_col_major);
  const bool a_panelized = a_cols > a_panel_cols;
  const bool b_panelized = b_cols > b_panel_cols;
  const unsigned stride_a_bytes =
      (a_panelized ? stride_a / a_cols * a_panel_cols : stride_a) * sizeof(AStorage);
  const unsigned stride_b_bytes =
      (b_panelized ? stride_b / b_cols * b_panel_cols : stride_b) *
      sizeof(BStorage);
  const auto *a_base = reinterpret_cast<const AStorage *>(a);
  const auto *b_base = reinterpret_cast<const BStorage *>(b);
  auto *c_base = reinterpret_cast<CElement *>(c);

#pragma unroll
  for (int inst_n = 0; inst_n < kInstCountN; ++inst_n) {
#pragma unroll
    for (int inst_m = 0; inst_m < kInstCountM; ++inst_m) {
      const int atom_index = inst_n * kInstCountM + inst_m;
      CElement *atom_c = c_base + atom_index * kCElementsPerThread;
      Accumulator accum;
      // Preserve the SDK accumulator as one vector across SQMMA calls.
      // Element-wise copies scalarize the loop-carried value and introduce
      // register moves that prevent MCC from optimizing the pipeline loop.
      __builtin_memcpy(accum.x, atom_c, kCElementsPerThread * sizeof(CElement));

#pragma unroll
      for (int inst_k = 0; inst_k < kInstCountK; ++inst_k) {
        const int row = squad_row + inst_m * InstM;
        const int col = squad_col + inst_n * InstN;
        const int k = inst_k * InstK;
        const int a_offset = sqmma::storage_offset(
            a_plane_offset + (a_col_major ? k * stride_a + row : row * stride_a + k),
            a_rows, a_cols, a_panel_cols);
        const int b_offset = sqmma::storage_offset(
            b_plane_offset + (b_col_major ? col * stride_b + k : k * stride_b + col),
            b_rows, b_cols, b_panel_cols);

        mt::sqmmadesc<mt::desc_a, AElement> a_desc;
        mt::sqmmadesc<mt::desc_b, BElement> b_desc;
        sqmma::make_descriptor<mt::desc_a, ATag>(a_desc, a_base, a_offset,
                                                 stride_a_bytes, a_swizzle);
        sqmma::make_descriptor<mt::desc_b, BTag>(b_desc, b_base, b_offset,
                                                 stride_b_bytes, b_swizzle);
        const auto scale_out = static_cast<mt::scale_out>(
            clear_accum && inst_k == 0 ? sqmma::ScaleOut::Zero
                                       : sqmma::ScaleOut::One);
        mt::mma_sync(accum, a_desc, b_desc, accum, a_layout, b_layout,
                     mt::positive, mt::positive, scale_out);
      }

      __builtin_memcpy(atom_c, accum.x, kCElementsPerThread * sizeof(CElement));
    }
  }
  if constexpr (WGWait == 0) {
    wait_sqmma<0>();
  }
#elif defined(__MUSA_ARCH__)
  static_assert(sizeof(ATag) == 0, "MP31 SQMMA requires __MUSA_ARCH__ == 310");
#endif
}

} // namespace tl
