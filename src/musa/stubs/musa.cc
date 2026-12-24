/**
 * \file musa.cc
 * \brief Implementation of MUSA driver API stub library.
 *
 * This file implements lazy loading of libmusa.so and provides global wrapper
 * functions that serve as drop-in replacements for the MUSA driver API.
 *
 * Motivation
 * ----------
 * The primary purpose is to allow TileLang to be imported on systems without
 * a GPU (e.g., CI/compilation nodes). The library is loaded on first API call
 * using dlopen(). If loading fails, an exception is thrown at call time rather
 * than at import time.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "musa.h"

#if defined(_WIN32) && !defined(__CYGWIN__)
#error "musa_stub is currently POSIX-only (requires <dlfcn.h> / dlopen). "         \
    "On Windows, build TileLang from source with -DTILELANG_USE_MUSA_STUBS=OFF " \
    "to link against the real MUSA libraries."
#endif

#include <dlfcn.h>

#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>

namespace tvm::tl::musa {

namespace {

// Library names to try loading (in order of preference)
constexpr const char *kLibMusaPaths[] = {
    "libmusa.so.1", // Versioned library (most common)
    "libmusa.so",   // Unversioned library
};

const int kStubModuleAnchor = 0;

void *get_stub_module_base() {
  Dl_info info{};
  if (dladdr(&kStubModuleAnchor, &info) != 0) {
    return info.dli_fbase;
  }
  return nullptr;
}

bool is_self_symbol(void *sym, void *stub_base) {
  if (sym == nullptr) {
    return false;
  }
  if (stub_base == nullptr) {
    // Fail closed if the stub's own image base cannot be resolved so
    // RTLD_DEFAULT/RTLD_NEXT probes can never bind back to this stub.
    return true;
  }
  Dl_info info{};
  if (dladdr(sym, &info) == 0) {
    return true;
  }
  return info.dli_fbase == stub_base;
}

void *pin_handle_for_symbol(void *sym) {
  if (sym != nullptr) {
    Dl_info info{};
    if (dladdr(sym, &info) != 0 && info.dli_fname != nullptr &&
        info.dli_fname[0] != '\0') {
      void *handle =
          dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
      if (handle != nullptr) {
        return handle;
      }
    }
  }
  // Fallback when the symbol lives in the main executable image: POSIX
  // guarantees dlopen(nullptr, ...) returns a non-null handle valid for dlsym.
  return dlopen(nullptr, RTLD_LAZY | RTLD_LOCAL);
}

/**
 * \brief Get symbol from library handle, returning nullptr on failure.
 */
template <typename T>
T get_symbol(void *handle, const char *name, void *stub_base,
             std::string *error_out = nullptr) {
  // Clear any existing error
  (void)dlerror();
  void *sym = dlsym(handle, name);
  // Check for error (symbol could legitimately be nullptr in some cases)
  const char *error = dlerror();
  if (error != nullptr) {
    if (error_out != nullptr) {
      *error_out = error;
    }
    return nullptr;
  }
  if (sym == nullptr || is_self_symbol(sym, stub_base)) {
    if (error_out != nullptr) {
      *error_out = "symbol not found in target MUSA driver library";
    }
    return nullptr;
  }
  return reinterpret_cast<T>(sym);
}

bool populate_driver_api(void *handle, void *stub_base, MUSADriverAPI *out_api,
                         std::string *error_out) {
  MUSADriverAPI api{};

// Lookup required symbols - fail candidate if any is missing
#define LOOKUP_REQUIRED(name)                                                  \
  {                                                                            \
    std::string sym_error;                                                     \
    api.name##_ =                                                              \
        get_symbol<decltype(&name)>(handle, #name, stub_base, &sym_error);     \
    if (api.name##_ == nullptr) {                                              \
      if (error_out != nullptr) {                                              \
        *error_out =                                                           \
            std::string("Failed to load required MUSA driver symbol: ") +      \
            #name + ". Error: " + (sym_error.empty() ? "unknown" : sym_error); \
      }                                                                        \
      return false;                                                            \
    }                                                                          \
  }
  TILELANG_LIBMUSA_API_REQUIRED(LOOKUP_REQUIRED)
#undef LOOKUP_REQUIRED

// Lookup optional symbols - set to nullptr if missing (no throw)
#define LOOKUP_OPTIONAL(name)                                                  \
  api.name##_ = get_symbol<decltype(&name)>(handle, #name, stub_base);
  TILELANG_LIBMUSA_API_OPTIONAL(LOOKUP_OPTIONAL)
#undef LOOKUP_OPTIONAL

  *out_api = api;
  return true;
}

bool try_load_driver_api(MUSADriverAPI *out_api, void **out_handle,
                         std::string *error_out) {
  void *stub_base = get_stub_module_base();
  std::string candidate_error;

  // Prefer symbols already visible in the process (e.g. preloaded or loaded
  // globally by a framework).
  for (void *pseudo_handle : {RTLD_DEFAULT, RTLD_NEXT}) {
    void *probe =
        get_symbol<void *>(pseudo_handle, "muGetErrorString", stub_base);
    if (probe != nullptr) {
      if (populate_driver_api(pseudo_handle, stub_base, out_api,
                              &candidate_error)) {
        *out_handle = pin_handle_for_symbol(probe);
        return true;
      }
    }
  }

  // Reuse an already-mapped libmusa (e.g. RTLD_LOCAL framework copy) before
  // opening a new handle from the search path.
  for (const char *path : kLibMusaPaths) {
    void *handle = dlopen(path, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
    if (handle != nullptr) {
      if (populate_driver_api(handle, stub_base, out_api, &candidate_error)) {
        *out_handle = handle;
        return true;
      }
      dlclose(handle);
    }
  }

  for (const char *path : kLibMusaPaths) {
    void *handle = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (handle != nullptr) {
      if (populate_driver_api(handle, stub_base, out_api, &candidate_error)) {
        *out_handle = handle;
        return true;
      }
      dlclose(handle);
    }
  }

  if (error_out != nullptr && !candidate_error.empty()) {
    *error_out = std::move(candidate_error);
  }
  return false;
}

struct MUSADriverState {
  std::mutex mu;
  std::atomic<MUSADriverAPI *> loaded_api{nullptr};
  void *handle{nullptr};
  MUSADriverAPI api{};
};

MUSADriverState &get_driver_state() {
  // Intentionally leaky process-lifetime singleton so teardown-order driver
  // calls never lock a destroyed mutex.
  static auto *state = new MUSADriverState();
  return *state;
}

MUSADriverAPI *ensure_driver_loaded(std::string *error_out = nullptr) {
  MUSADriverState &state = get_driver_state();
  if (MUSADriverAPI *api = state.loaded_api.load(std::memory_order_acquire)) {
    return api;
  }
  std::lock_guard<std::mutex> lock(state.mu);
  if (MUSADriverAPI *api = state.loaded_api.load(std::memory_order_relaxed)) {
    return api;
  }
  MUSADriverAPI candidate{};
  void *handle = nullptr;
  if (try_load_driver_api(&candidate, &handle, error_out)) {
    state.api = candidate;
    state.handle = handle;
    state.loaded_api.store(&state.api, std::memory_order_release);
    return &state.api;
  }
  return nullptr;
}

} // namespace

void *MUSADriverAPI::get_handle() {
  MUSADriverState &state = get_driver_state();
  if (ensure_driver_loaded() == nullptr) {
    return nullptr;
  }
  return state.handle;
}

bool MUSADriverAPI::is_available() { return ensure_driver_loaded() != nullptr; }

MUSADriverAPI *MUSADriverAPI::get() {
  std::string error;
  if (MUSADriverAPI *api = ensure_driver_loaded(&error)) {
    return api;
  }
  if (!error.empty()) {
    throw std::runtime_error(error);
  }
  throw std::runtime_error(
      "MUSA driver library (libmusa.so) not found. "
      "Please ensure MUSA drivers are installed, or use CPU-only mode.");
}

} // namespace tvm::tl::musa

// ============================================================================
// Global wrapper function implementations
// ============================================================================
// These are the implementations for the extern "C" functions declared in the
// header. They provide ABI-compatible replacements for libmusa.so functions.

using tvm::tl::musa::MUSADriverAPI;

extern "C" {

MUresult muGetErrorName(MUresult error, const char **pStr) {
  return MUSADriverAPI::get()->muGetErrorName_(error, pStr);
}

MUresult muGetErrorString(MUresult error, const char **pStr) {
  return MUSADriverAPI::get()->muGetErrorString_(error, pStr);
}

MUresult muCtxGetDevice(MUdevice *device) {
  return MUSADriverAPI::get()->muCtxGetDevice_(device);
}

MUresult muCtxGetLimit(size_t *pvalue, MUlimit limit) {
  return MUSADriverAPI::get()->muCtxGetLimit_(pvalue, limit);
}

MUresult muCtxSetLimit(MUlimit limit, size_t value) {
  return MUSADriverAPI::get()->muCtxSetLimit_(limit, value);
}

MUresult muCtxResetPersistingL2Cache(void) {
  return MUSADriverAPI::get()->muCtxResetPersistingL2Cache_();
}

MUresult muDeviceGetName(char *name, int len, MUdevice dev) {
  return MUSADriverAPI::get()->muDeviceGetName_(name, len, dev);
}

MUresult muDeviceGetAttribute(int *pi, MUdevice_attribute attrib,
                              MUdevice dev) {
  return MUSADriverAPI::get()->muDeviceGetAttribute_(pi, attrib, dev);
}

MUresult muModuleLoadData(MUmodule *module, const void *image) {
  return MUSADriverAPI::get()->muModuleLoadData_(module, image);
}

MUresult muModuleLoadDataEx(MUmodule *module, const void *image,
                            unsigned int numOptions, MUjit_option *options,
                            void **optionValues) {
  return MUSADriverAPI::get()->muModuleLoadDataEx_(module, image, numOptions,
                                                   options, optionValues);
}

MUresult muModuleUnload(MUmodule hmod) {
  return MUSADriverAPI::get()->muModuleUnload_(hmod);
}

MUresult muModuleGetFunction(MUfunction *hfunc, MUmodule hmod,
                             const char *name) {
  return MUSADriverAPI::get()->muModuleGetFunction_(hfunc, hmod, name);
}

MUresult muModuleGetGlobal_v2(MUdeviceptr *dptr, size_t *bytes, MUmodule hmod,
                              const char *name) {
  return MUSADriverAPI::get()->muModuleGetGlobal_(dptr, bytes, hmod, name);
}

MUresult muFuncGetAttribute(int *pi, MUfunction_attribute attrib,
                            MUfunction hfunc) {
  return MUSADriverAPI::get()->muFuncGetAttribute_(pi, attrib, hfunc);
}

MUresult muFuncSetAttribute(MUfunction hfunc, MUfunction_attribute attrib,
                            int value) {
  return MUSADriverAPI::get()->muFuncSetAttribute_(hfunc, attrib, value);
}

MUresult muTensorDescriptorEncode(MUtensorDescriptor *tensorDesc,
                                  MUtensorDescriptorDataType tensorDataType,
                                  muuint32_t tensorRank, void *globalAddress,
                                  const muuint64_t *globalDim,
                                  const muuint64_t *globalStrides,
                                  MUtensorDescriptorInterleave interleave,
                                  muuint64_t oobConstantFill) {
  return MUSADriverAPI::get()->muTensorDescriptorEncode_(
      tensorDesc, tensorDataType, tensorRank, globalAddress, globalDim,
      globalStrides, interleave, oobConstantFill);
}

MUresult muLaunchKernel(MUfunction f, unsigned int gridDimX,
                        unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY,
                        unsigned int blockDimZ, unsigned int sharedMemBytes,
                        MUstream hStream, void **kernelParams, void **extra) {
  return MUSADriverAPI::get()->muLaunchKernel_(
      f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
      sharedMemBytes, hStream, kernelParams, extra);
}

MUresult muLaunchKernelEx(const MUlaunchConfig *config, MUfunction f,
                          void **kernelParams, void **extra) {
  return MUSADriverAPI::get()->muLaunchKernelEx_(config, f, kernelParams,
                                                 extra);
}

MUresult muMemsetD32_v2(MUdeviceptr dstDevice, unsigned int ui, size_t N) {
  return MUSADriverAPI::get()->muMemsetD32_(dstDevice, ui, N);
}

MUresult muStreamSetAttribute(MUstream hStream, MUstreamAttrID attr,
                              const MUstreamAttrValue *value) {
  return MUSADriverAPI::get()->muStreamSetAttribute_(hStream, attr, value);
}

// Distributed transport APIs are optional: preserve import and ordinary launch
// on older drivers, and report unsupported only when a transport is requested.
#define TL_MUSA_OPTIONAL_DRIVER(name, signature, arguments)                    \
  MUresult name signature {                                                    \
    auto function = MUSADriverAPI::get()->name##_;                             \
    return function ? function arguments : MUSA_ERROR_NOT_SUPPORTED;           \
  }

TL_MUSA_OPTIONAL_DRIVER(muMemGetAddressRange_v2,
                        (MUdeviceptr * base, size_t *size, MUdeviceptr ptr),
                        (base, size, ptr))
TL_MUSA_OPTIONAL_DRIVER(muMemGetAllocationGranularity,
                        (size_t *granularity, const MUmemAllocationProp *prop,
                         MUmemAllocationGranularity_flags option),
                        (granularity, prop, option))
TL_MUSA_OPTIONAL_DRIVER(muMemCreate,
                        (MUmemGenericAllocationHandle * handle, size_t size,
                         const MUmemAllocationProp *prop,
                         unsigned long long flags),
                        (handle, size, prop, flags))
TL_MUSA_OPTIONAL_DRIVER(muMemAddressReserve,
                        (MUdeviceptr * ptr, size_t size, size_t alignment,
                         MUdeviceptr address, unsigned long long flags),
                        (ptr, size, alignment, address, flags))
TL_MUSA_OPTIONAL_DRIVER(muMemMap,
                        (MUdeviceptr ptr, size_t size, size_t offset,
                         MUmemGenericAllocationHandle handle,
                         unsigned long long flags),
                        (ptr, size, offset, handle, flags))
TL_MUSA_OPTIONAL_DRIVER(muMemSetAccess,
                        (MUdeviceptr ptr, size_t size,
                         const MUmemAccessDesc *desc, size_t count),
                        (ptr, size, desc, count))
TL_MUSA_OPTIONAL_DRIVER(muMemUnmap, (MUdeviceptr ptr, size_t size), (ptr, size))
TL_MUSA_OPTIONAL_DRIVER(muMemAddressFree, (MUdeviceptr ptr, size_t size),
                        (ptr, size))
TL_MUSA_OPTIONAL_DRIVER(muMemRelease, (MUmemGenericAllocationHandle handle),
                        (handle))
TL_MUSA_OPTIONAL_DRIVER(muMemExportToShareableHandle,
                        (void *output, MUmemGenericAllocationHandle handle,
                         MUmemAllocationHandleType type,
                         unsigned long long flags),
                        (output, handle, type, flags))
TL_MUSA_OPTIONAL_DRIVER(muMemImportFromShareableHandle,
                        (MUmemGenericAllocationHandle * handle, void *input,
                         MUmemAllocationHandleType type),
                        (handle, input, type))

#undef TL_MUSA_OPTIONAL_DRIVER

} // extern "C"
