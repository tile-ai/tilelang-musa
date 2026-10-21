/* Host launch support for the MUSA Cython execution adapter. */
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <musa.h>
#include <musa_runtime.h>
#include <tuple>
#include <type_traits>

namespace tl {
namespace cython {

inline thread_local char error[1024] = {};

inline int runtime_check(musaError_t status, const char *operation) {
  if (status == musaSuccess)
    return 0;
  std::snprintf(error, sizeof(error), "%s: %s (%d)", operation,
                musaGetErrorString(status), static_cast<int>(status));
  return -1;
}

inline int driver_check(MUresult status, const char *operation) {
  if (status == MUSA_SUCCESS)
    return 0;
  const char *name = nullptr;
  muGetErrorName(status, &name);
  std::snprintf(error, sizeof(error), "%s: %s (%d)", operation,
                name ? name : "unknown MUSA error", static_cast<int>(status));
  return -1;
}

template <class A, class B> inline auto floor_div(A a, B b) {
  auto q = a / b;
  auto r = a % b;
  return q - (r != 0 && ((r < 0) != (b < 0)));
}

template <class A, class B> inline auto floor_mod(A a, B b) {
  return a - floor_div(a, b) * b;
}

inline int descriptor(MUtensorDescriptor &out, int dtype, int rank, void *base,
                      const uint64_t *dims, const uint64_t *strides,
                      uint64_t fill) {
  return driver_check(muTensorDescriptorEncode(
                          &out, static_cast<MUtensorDescriptorDataType>(dtype),
                          rank, base, dims, strides + 1,
                          MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE, fill),
                      "muTensorDescriptorEncode");
}

template <typename... Args, typename... Values>
inline int launch(void (*kernel)(Args...), dim3 grid, dim3 block,
                  size_t shared_bytes, musaStream_t stream, bool cooperative,
                  Values... values) {
  static_assert(sizeof...(Args) == sizeof...(Values));
  // Use the compiled kernel's actual ABI types, including by-value robust and
  // TME descriptors. Do not recover parameter types from generated text.
  std::tuple<std::remove_const_t<Args>...> arguments{
      static_cast<std::remove_const_t<Args>>(values)...};
  std::array<void *, sizeof...(Args)> pointers;
  std::apply(
      [&](auto &...value) { pointers = {static_cast<void *>(&value)...}; },
      arguments);
  if (shared_bytes &&
      runtime_check(
          musaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
                               musaFuncAttributeMaxDynamicSharedMemorySize,
                               shared_bytes),
          "musaFuncSetAttribute"))
    return -1;
  auto result =
      cooperative
          ? musaLaunchCooperativeKernel(reinterpret_cast<const void *>(kernel),
                                        grid, block, pointers.data(),
                                        shared_bytes, stream)
          : musaLaunchKernel(reinterpret_cast<const void *>(kernel), grid,
                             block, pointers.data(), shared_bytes, stream);
  return runtime_check(result, "MUSA kernel launch");
}

inline int l2_begin(uint64_t *state) {
  size_t previous = 0;
  int status =
      driver_check(muCtxGetLimit(&previous, MU_LIMIT_PERSISTING_L2_CACHE_SIZE),
                   "get L2 limit");
  *state = previous;
  return status;
}

inline int l2_window(void *base, int64_t bytes, double ratio,
                     musaStream_t stream) {
  MUdevice device;
  int capacity = 0, window = 0;
  if (driver_check(muCtxGetDevice(&device), "L2 current device") ||
      driver_check(
          muDeviceGetAttribute(&capacity,
                               MU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
                               device),
          "L2 capacity") ||
      driver_check(muDeviceGetAttribute(
                       &window,
                       MU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
                       device),
                   "L2 window"))
    return -1;
  if (bytes < 0 || capacity <= 0 || window <= 0) {
    std::snprintf(error, sizeof(error), "Unsupported MUSA L2 access window");
    return -1;
  }
  if (driver_check(muCtxSetLimit(MU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                                 std::min<uint64_t>(bytes, capacity)),
                   "set L2 capacity"))
    return -1;
  MUstreamAttrValue attribute{};
  attribute.accessPolicyWindow.base_ptr = base;
  attribute.accessPolicyWindow.num_bytes = std::min<uint64_t>(bytes, window);
  attribute.accessPolicyWindow.hitRatio = static_cast<float>(ratio);
  attribute.accessPolicyWindow.hitProp = MU_ACCESS_PROPERTY_PERSISTING;
  attribute.accessPolicyWindow.missProp = MU_ACCESS_PROPERTY_STREAMING;
  return driver_check(muStreamSetAttribute(
                          reinterpret_cast<MUstream>(stream),
                          MU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &attribute),
                      "set L2 window");
}

inline int l2_end(uint64_t *state, musaStream_t stream) {
  MUstreamAttrValue attribute{};
  auto window = muStreamSetAttribute(reinterpret_cast<MUstream>(stream),
                                     MU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                                     &attribute);
  auto cache = muCtxResetPersistingL2Cache();
  auto limit = muCtxSetLimit(MU_LIMIT_PERSISTING_L2_CACHE_SIZE, *state);
  return driver_check(window, "reset L2 window") ||
                 driver_check(cache, "reset L2 cache") ||
                 driver_check(limit, "restore L2 limit")
             ? -1
             : 0;
}

} // namespace cython
} // namespace tl
