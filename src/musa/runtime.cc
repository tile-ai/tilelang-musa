/* Host-side MUSA descriptor creation. */

#include "musa/runtime.h"

#include <musa.h>

#include <algorithm>
#include <cmath>
#include <tvm/ffi/extra/c_env_api.h>

#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>

#include "support/check.h"

namespace tvm {
namespace tl {

using namespace ffi;

namespace {
void CheckL2Result(MUresult result, const char *operation) {
  ICHECK_EQ(result, MUSA_SUCCESS)
      << "MUSA L2 " << operation << " failed, error=" << result;
}

MUstream CurrentL2Stream() {
  MUdevice device;
  CheckL2Result(muCtxGetDevice(&device), "current device");
  return static_cast<MUstream>(TVMFFIEnvGetStream(kDLExtDev, device));
}

int ResetL2Window(int64_t previous) {
  ICHECK_GE(previous, 0);
  MUstreamAttrValue attribute{};
  MUresult window_result = muStreamSetAttribute(
      CurrentL2Stream(), MU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &attribute);
  MUresult cache_result = muCtxResetPersistingL2Cache();
  MUresult limit_result = muCtxSetLimit(MU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                                        static_cast<size_t>(previous));
  // Restore capacity even when the preceding reset reports an SDK error.
  CheckL2Result(window_result, "reset window");
  CheckL2Result(cache_result, "reset cache");
  CheckL2Result(limit_result, "restore limit");
  return 0;
}
} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  reflection::GlobalDef()
      .def(tvm_musa_l2_scope_begin,
           [](void *state) {
             ICHECK(state != nullptr);
             size_t previous = 0;
             CheckL2Result(
                 muCtxGetLimit(&previous, MU_LIMIT_PERSISTING_L2_CACHE_SIZE),
                 "get limit");
             *static_cast<uint64_t *>(state) = previous;
             return 0;
           })
      .def(tvm_musa_l2_scope_end,
           [](void *state) {
             ICHECK(state != nullptr);
             return ResetL2Window(*static_cast<uint64_t *>(state));
           })
      .def(tvm_musa_l2_get_limit,
           []() -> int64_t {
             size_t previous = 0;
             CheckL2Result(
                 muCtxGetLimit(&previous, MU_LIMIT_PERSISTING_L2_CACHE_SIZE),
                 "get limit");
             return static_cast<int64_t>(previous);
           })
      .def(
          tvm_musa_l2_set_window,
          [](void *base, int64_t bytes, double hit_ratio) {
            ICHECK_GE(bytes, 0);
            ICHECK(std::isfinite(hit_ratio) && hit_ratio >= 0 && hit_ratio <= 1)
                << "MUSA L2 hit_ratio must be finite and in [0, 1]";
            MUdevice device;
            CheckL2Result(muCtxGetDevice(&device), "current device");
            int max_persisting = 0, max_window = 0;
            CheckL2Result(muDeviceGetAttribute(
                              &max_persisting,
                              MU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
                              device),
                          "capacity query");
            CheckL2Result(muDeviceGetAttribute(
                              &max_window,
                              MU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
                              device),
                          "window query");
            ICHECK_GT(max_persisting, 0)
                << "MUSA L2 persistence is unsupported";
            ICHECK_GT(max_window, 0)
                << "MUSA L2 access windows are unsupported";
            size_t capacity = std::min<uint64_t>(bytes, max_persisting);
            CheckL2Result(
                muCtxSetLimit(MU_LIMIT_PERSISTING_L2_CACHE_SIZE, capacity),
                "set limit");
            MUstreamAttrValue attribute{};
            attribute.accessPolicyWindow.base_ptr = base;
            attribute.accessPolicyWindow.num_bytes =
                std::min<uint64_t>(bytes, max_window);
            attribute.accessPolicyWindow.hitRatio =
                static_cast<float>(hit_ratio);
            attribute.accessPolicyWindow.hitProp =
                MU_ACCESS_PROPERTY_PERSISTING;
            attribute.accessPolicyWindow.missProp =
                MU_ACCESS_PROPERTY_STREAMING;
            CheckL2Result(
                muStreamSetAttribute(CurrentL2Stream(),
                                     MU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                                     &attribute),
                "set window");
            return 0;
          })
      .def(tvm_musa_l2_reset_window, ResetL2Window);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def_packed(
      tvm_musa_robust_descriptor_create, [](PackedArgs args, Any *ret) {
        ICHECK_EQ(args.size(), 3U);
        auto *words = static_cast<uint32_t *>(args[0].cast<void *>());
        ICHECK(words != nullptr);
        uintptr_t base = reinterpret_cast<uintptr_t>(args[1].cast<void *>());
        int64_t size = args[2].cast<int64_t>();
        ICHECK_GE(size, 0)
            << "Robust descriptor size_bytes must be non-negative";
        ICHECK_LE(size, UINT32_MAX)
            << "Robust descriptor size_bytes must fit in 32 bits";
        // Match the SDK robust_data_t ABI: pointer low/high, size low/high.
        // The host compiler cannot include MTCC's device-only vector type.
        words[0] = static_cast<uint32_t>(base);
        words[1] = static_cast<uint32_t>(base >> 32);
        words[2] = static_cast<uint32_t>(size);
        words[3] = 0; // The SDK reserves size_hi for future extensions.
        *ret = 0;
      });
  refl::GlobalDef().def_packed(
      "__tvm_musa_im2col_parameter_create", [](PackedArgs args, Any *ret) {
        ICHECK(args.size() == 3U || args.size() == 4U);
        auto *words = static_cast<int32_t *>(args[0].cast<void *>());
        ICHECK(words);
        // MTCC's int3 has a fourth padding lane. Initialize the full 16-byte
        // host stack slot; the driver copies 8 bytes for int2, 16 for int3.
        for (int axis = 0; axis < 4; ++axis)
          words[axis] = 0;
        for (size_t axis = 1; axis < args.size(); ++axis) {
          int64_t value = args[axis].cast<int64_t>();
          ICHECK(value >= INT32_MIN && value <= INT32_MAX)
              << "MP31 im2col parameters must fit in int32";
          words[axis - 1] = static_cast<int32_t>(value);
        }
        *ret = 0;
      });
  refl::GlobalDef().def_packed(
      tvm_musa_tensordesc_create_tiled, [](PackedArgs args, Any *ret) {
        ICHECK_GE(args.size(), 8);
        auto *desc = static_cast<MUtensorDescriptor *>(args[0].cast<void *>());
        int dtype = static_cast<int>(args[1].cast<int64_t>());
        int rank = static_cast<int>(args[2].cast<int64_t>());
        ICHECK_GE(rank, 1);
        ICHECK_LE(rank, 5);
        ICHECK_EQ(args.size(), static_cast<size_t>(rank * 4 + 8));
        void *global_addr = args[3].cast<void *>();

        muuint64_t global_dim[5] = {};
        muuint64_t global_stride[5] = {};
        int index = 4;
        for (int i = 0; i < rank; ++i) {
          global_dim[i] = args[index++].cast<muuint64_t>();
        }
        for (int i = 0; i < rank; ++i) {
          global_stride[i] = args[index++].cast<muuint64_t>();
        }
        auto oob_constant_fill =
            static_cast<muuint64_t>(args[args.size() - 1].cast<int64_t>());
        // Skip shared-memory box/stride and the descriptor policy fields. The
        // first MP31 slice uses no interleave and no swizzle. Forward the final
        // descriptor argument as the hardware OOB fill constant.
        MUresult result = muTensorDescriptorEncode(
            desc, static_cast<MUtensorDescriptorDataType>(dtype), rank,
            global_addr, global_dim, global_stride + 1,
            MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE, oob_constant_fill);
        ICHECK_EQ(result, MUSA_SUCCESS)
            << "Failed to initialize MP31 TME descriptor, error=" << result;
        *ret = static_cast<int>(result);
      });
}

} // namespace tl
} // namespace tvm
