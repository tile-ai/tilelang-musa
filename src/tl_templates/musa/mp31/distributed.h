/*!
 * \file tl_templates/musa/mp31/distributed.h
 * \brief Explicit MP31 peer memory operations and packed reductions.
 */
#pragma once

#include "../common/intrin.h"
#include "../common/distributed.h"
#include <mp_ext_32_intrinsics.h>
#include <musa_bf16.h>
#include <musa_fp16.h>

#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 310
#error "MP31 peer communication operations require MP31 or newer"
#endif

namespace tl {

TL_DEVICE uint4 load_global_128_peer(const void *ptr) {
  return __lsu_ld_cache_hint(reinterpret_cast<const uint4 *>(ptr), 4, 2, 0, 0);
}

TL_DEVICE void store_global_128_peer(void *ptr, uint4 value) {
  __lsu_st_cache_hint(reinterpret_cast<uint4 *>(ptr), value, 4, 2, 1, 1);
}

template <typename T, int N>
TL_DEVICE uint4 peer_warp_reduce128(uint4 packed, float *scratch) {
  static_assert(sizeof(T) * N == 16, "peer reductions operate on 128 bits");
  T values[N];
  __builtin_memcpy(values, &packed, sizeof(packed));
  float sum[N];
  const int lane = int(threadIdx.x) & 31;
  const int warp = int(threadIdx.x) >> 5;
  const int base = (warp * 8 + lane) * N;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float value = static_cast<float>(values[i]);
    value += (::__shfl_xor_sync)(0xffffffffu, value, 16, 32);
    value += (::__shfl_xor_sync)(0xffffffffu, value, 8, 32);
    sum[i] = value;
    if (lane < 8)
      scratch[base + i] = value;
  }
  __syncthreads();
  if ((warp & 1) == 0 && lane < 8) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      sum[i] = scratch[base + i] + scratch[base + 8 * N + i];
    }
  }
#pragma unroll
  for (int i = 0; i < N; ++i)
    values[i] = static_cast<T>(sum[i]);
  uint4 result;
  __builtin_memcpy(&result, values, sizeof(result));
  return result;
}

TL_DEVICE void peer_release_fence() {
  // MTCC 5.3 has no public MUSA C wrapper for LSU.BAR.SLC.NEW.
  // Use its native builtin until the SDK exposes one. The final IDF is the
  // public system fence; verified to emit LSU.IDF.SLC.BYPASS on MP31.
  __musa_barrier_slc();
  __syncthreads();
  if (int(threadIdx.x) == 0)
    __threadfence_system();
  __syncthreads();
}

// Every participating warp nominates one thread before arriving. The local
// barrier makes the last nomination visible to all participants, without
// requiring physical thread zero to belong to the participating subset.
TL_DEVICE uint32_t distributed_sync_leader(uint32_t barrier) {
  __shared__ uint32_t leaders[64];
  const uint32_t thread =
      threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const uint32_t lane = thread % warpSize;
  const uint32_t mask = __activemask();
  if (lane == static_cast<uint32_t>(__ffs(mask) - 1)) {
    atomicExch(&leaders[barrier], thread);
  }
  const uint32_t phase = __musa::async_barrier(barrier).arrive();
  __musa::async_barrier(barrier).wait(static_cast<int>(phase & 1u));
  return leaders[barrier];
}

// Cross-rank (MTLink) rendezvous of an EP group.  The caller selects the
// ping-pong signal slot and the CTA barrier generation before entering here.
template <typename T>
TL_DEVICE void multirank_sync(T *global_ptr, uint32_t num_ranks,
                              uint32_t barrier, uint32_t phase) {
  __threadfence_system_noflush();
  const uint32_t thread =
      threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const uint32_t lane = thread % warpSize;
  const uint32_t mask = __activemask();
  const uint32_t leader = distributed_sync_leader(barrier);
  // Snapshot the elected leader before signaling. These two entry phases
  // preserve the caller's phase parity for the final arrive/wait below.
  const uint32_t entry_phase = __musa::async_barrier(barrier).arrive();
  __musa::async_barrier(barrier).wait(static_cast<int>(entry_phase & 1u));
  auto *local_signal = reinterpret_cast<uint32_t *>(global_ptr);
  if (thread / warpSize == leader / warpSize) {
    const uint32_t first_rank = __popc(mask & ((1u << lane) - 1u));
    const uint32_t rank_stride = __popc(mask);
    for (uint32_t rank = first_rank; rank < num_ranks; rank += rank_stride) {
      auto *remote_signal = remote_ptr(local_signal, rank);
      // SDK has no public generic-to-global pointer conversion.
      auto *global_signal =
          reinterpret_cast<uint32_t *>(__musa_ptr_gen_to_global(remote_signal));
      atomicAdd_system(global_signal, 1u);
    }
  }
  if (thread == leader) {
    wait_eq(local_signal, num_ranks);
    atomicExch_system(local_signal, 0u);
  }
  __musa::async_barrier(barrier).arrive();
  __musa::async_barrier(barrier).wait(static_cast<int>(phase & 1u));
}

// Grid-wide rendezvous of ``expected_blocks`` CTAs, reached by a thread subset:
// the arrive/wait pair replaces the two ``__syncthreads()`` of
// ``cooperative_groups::sync_grids()``.  ``count_ptr`` is a zero-initialised
// peer-visible uint32 that carries the generation in its high bit.
template <typename T>
TL_DEVICE void grid_sync_mbarrier(T *count_ptr, uint32_t expected_blocks,
                                  uint32_t enter_barrier,
                                  uint32_t exit_barrier) {
  constexpr uint32_t kFinishSumTag = 0x80000000u;
  // Every arriving thread publishes its own stores before the rendezvous.
  __threadfence_system_noflush();
  const uint32_t leader = distributed_sync_leader(enter_barrier);
  __threadfence_block();
  const uint32_t thread =
      threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  if (thread == leader) {
    auto *counter = reinterpret_cast<uint32_t *>(count_ptr);
    const uint32_t old_value = atomicAdd_system(counter, 1u);
    const uint32_t old_phase = old_value & kFinishSumTag;
    const uint32_t old_count = old_value & ~kFinishSumTag;
    if (old_count == expected_blocks - 1) {
      // The last CTA resets the count and flips the generation.
      atomicExch_system(counter, old_phase ^ kFinishSumTag);
    } else {
      uint32_t new_value;
      do {
        new_value = atomicAdd_system(counter, 0u);
      } while ((new_value & kFinishSumTag) == old_phase);
    }
  }
  const uint32_t exit_phase = __musa::async_barrier(exit_barrier).arrive();
  __musa::async_barrier(exit_barrier).wait(static_cast<int>(exit_phase & 1u));
  __threadfence_block();
}

} // namespace tl
