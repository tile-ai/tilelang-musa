"""Unit tests for the POSIX MUSA runtime and driver stub libraries.

These tests compile ``src/musa/stubs/musart.cc`` and ``src/musa/stubs/musa.cc``
against minimal mock MUSA headers and exercise real dynamic loading behavior
in isolated child processes:

- Missing or incomplete ``libmusart`` returns error codes (``musaErrorNoDevice``
  from ``musaGetDeviceCount``, ``musaErrorUnknown`` elsewhere) instead of
  calling ``abort()``, without self-recursing through ``RTLD_DEFAULT``.
- Rejected ``dlopen`` / ``RTLD_NOLOAD`` candidates are closed cleanly (zero
  handle leaks) and loading retries once a valid library appears later.
- Already-loaded ``RTLD_GLOBAL`` libraries are resolved via ``RTLD_DEFAULT``
  without false self-matching under ELF ``-fPIC`` GOT interposition.
- Already-mapped ``RTLD_LOCAL`` libraries are reused via ``RTLD_NOLOAD``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
STUBS_DIR = REPO_ROOT / "src" / "musa" / "stubs"

_MOCK_MUSA_RUNTIME_API_H = textwrap.dedent(
    """\
    #pragma once
    #include <stddef.h>

    typedef enum musaError {
      musaSuccess = 0,
      musaErrorNoDevice = 100,
      musaErrorUnknown = 999,
    } musaError_t;

    typedef int musaDeviceAttr;
    typedef int musaMemcpyKind;
    typedef int musaStreamCaptureMode;
    typedef int musaFuncAttribute;
    typedef void *musaStream_t;
    typedef void *musaEvent_t;
    typedef void *musaGraph_t;
    typedef void *musaGraphExec_t;
    typedef void *musaGraphNode_t;

    struct dim3 {
      unsigned int x, y, z;
    };

    typedef struct musaDeviceProp {
      char name[64];
      int major;
      int minor;
    } musaDeviceProp;

    typedef struct musaIpcMemHandle_st {
      char reserved[64];
    } musaIpcMemHandle_t;

    #ifdef __cplusplus
    extern "C" {
    #endif
    const char *musaGetErrorName(musaError_t error);
    const char *musaGetErrorString(musaError_t error);
    musaError_t musaGetLastError(void);
    musaError_t musaPeekAtLastError(void);
    musaError_t musaSetDevice(int device);
    musaError_t musaGetDevice(int *device);
    musaError_t musaGetDeviceCount(int *count);
    musaError_t musaDeviceGetAttribute(int *value, musaDeviceAttr attr, int device);
    musaError_t musaGetDeviceProperties(musaDeviceProp *prop, int device);
    musaError_t musaMemGetInfo(size_t *free, size_t *total);
    musaError_t musaMalloc(void **devPtr, size_t size);
    musaError_t musaFree(void *devPtr);
    musaError_t musaMallocHost(void **ptr, size_t size);
    musaError_t musaFreeHost(void *ptr);
    musaError_t musaMemset(void *devPtr, int value, size_t count);
    musaError_t musaMemsetAsync(void *devPtr, int value, size_t count, musaStream_t stream);
    musaError_t musaMemcpy(void *dst, const void *src, size_t count, musaMemcpyKind kind);
    musaError_t musaMemcpyAsync(void *dst, const void *src, size_t count, musaMemcpyKind kind, musaStream_t stream);
    musaError_t musaMemcpyPeerAsync(void *dst, int dstDevice, const void *src, int srcDevice, size_t count, musaStream_t stream);
    musaError_t musaStreamCreate(musaStream_t *pStream);
    musaError_t musaStreamCreateWithFlags(musaStream_t *pStream, unsigned int flags);
    musaError_t musaStreamDestroy(musaStream_t stream);
    musaError_t musaStreamSynchronize(musaStream_t stream);
    musaError_t musaStreamWaitEvent(musaStream_t stream, musaEvent_t event, unsigned int flags);
    musaError_t musaEventCreate(musaEvent_t *event);
    musaError_t musaEventDestroy(musaEvent_t event);
    musaError_t musaEventRecord(musaEvent_t event, musaStream_t stream);
    musaError_t musaEventSynchronize(musaEvent_t event);
    musaError_t musaEventElapsedTime(float *ms, musaEvent_t start, musaEvent_t end);
    musaError_t musaDeviceSynchronize(void);
    musaError_t musaLaunchCooperativeKernel(const void *func, dim3 gridDim, dim3 blockDim, void **args, size_t sharedMem, musaStream_t stream);
    musaError_t musaStreamBeginCapture(musaStream_t stream, musaStreamCaptureMode mode);
    musaError_t musaStreamEndCapture(musaStream_t stream, musaGraph_t *graph);
    musaError_t musaGraphInstantiate(musaGraphExec_t *pGraphExec, musaGraph_t graph, unsigned long long flags);
    musaError_t musaGraphLaunch(musaGraphExec_t graphExec, musaStream_t stream);
    musaError_t musaGraphDestroy(musaGraph_t graph);
    musaError_t musaGraphExecDestroy(musaGraphExec_t graphExec);
    musaError_t musaIpcGetMemHandle(musaIpcMemHandle_t *handle, void *devPtr);
    musaError_t musaIpcOpenMemHandle(void **devPtr, musaIpcMemHandle_t handle, unsigned int flags);
    musaError_t musaIpcCloseMemHandle(void *devPtr);
    musaError_t musaFuncSetAttribute(const void *func, musaFuncAttribute attr, int value);
    #ifdef __cplusplus
    }
    #endif
    """
)

_MOCK_MUSA_H = textwrap.dedent(
    """\
    #pragma once
    #include <stddef.h>
    #include <stdint.h>

    typedef enum musaError_enum {
      MUSA_SUCCESS = 0,
      MUSA_ERROR_NOT_SUPPORTED = 801,
    } MUresult;

    typedef int MUdevice;
    typedef int MUlimit;
    typedef int MUdevice_attribute;
    typedef int MUjit_option;
    typedef int MUfunction_attribute;
    typedef int MUtensorDescriptorDataType;
    typedef int MUtensorDescriptorInterleave;
    typedef int MUstreamAttrID;
    typedef int MUmemAllocationGranularity_flags;
    typedef int MUmemAllocationHandleType;
    typedef uint32_t muuint32_t;
    typedef uint64_t muuint64_t;
    typedef uintptr_t MUdeviceptr;
    typedef void *MUmodule;
    typedef void *MUfunction;
    typedef void *MUstream;
    typedef uint64_t MUmemGenericAllocationHandle;

    typedef struct { char reserved[64]; } MUtensorDescriptor;
    typedef struct { int unused; } MUlaunchConfig;
    typedef struct { int unused; } MUstreamAttrValue;
    typedef struct { int unused; } MUmemAllocationProp;
    typedef struct { int unused; } MUmemAccessDesc;

    #define muModuleGetGlobal muModuleGetGlobal_v2
    #define muMemsetD32 muMemsetD32_v2

    #ifdef __cplusplus
    extern "C" {
    #endif
    MUresult muGetErrorName(MUresult error, const char **pStr);
    MUresult muGetErrorString(MUresult error, const char **pStr);
    MUresult muCtxGetDevice(MUdevice *device);
    MUresult muCtxGetLimit(size_t *pvalue, MUlimit limit);
    MUresult muCtxSetLimit(MUlimit limit, size_t value);
    MUresult muCtxResetPersistingL2Cache(void);
    MUresult muDeviceGetName(char *name, int len, MUdevice dev);
    MUresult muDeviceGetAttribute(int *pi, MUdevice_attribute attrib, MUdevice dev);
    MUresult muModuleLoadData(MUmodule *module, const void *image);
    MUresult muModuleLoadDataEx(MUmodule *module, const void *image, unsigned int numOptions, MUjit_option *options, void **optionValues);
    MUresult muModuleUnload(MUmodule hmod);
    MUresult muModuleGetFunction(MUfunction *hfunc, MUmodule hmod, const char *name);
    MUresult muModuleGetGlobal_v2(MUdeviceptr *dptr, size_t *bytes, MUmodule hmod, const char *name);
    MUresult muFuncGetAttribute(int *pi, MUfunction_attribute attrib, MUfunction hfunc);
    MUresult muFuncSetAttribute(MUfunction hfunc, MUfunction_attribute attrib, int value);
    MUresult muTensorDescriptorEncode(MUtensorDescriptor *tensorDesc, MUtensorDescriptorDataType tensorDataType, muuint32_t tensorRank, void *globalAddress, const muuint64_t *globalDim, const muuint64_t *globalStrides, MUtensorDescriptorInterleave interleave, muuint64_t oobConstantFill);
    MUresult muLaunchKernel(MUfunction f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ, unsigned int sharedMemBytes, MUstream hStream, void **kernelParams, void **extra);
    MUresult muLaunchKernelEx(const MUlaunchConfig *config, MUfunction f, void **kernelParams, void **extra);
    MUresult muMemsetD32_v2(MUdeviceptr dstDevice, unsigned int ui, size_t N);
    MUresult muStreamSetAttribute(MUstream hStream, MUstreamAttrID attr, const MUstreamAttrValue *value);
    MUresult muMemGetAddressRange_v2(MUdeviceptr *base, size_t *size, MUdeviceptr ptr);
    MUresult muMemGetAllocationGranularity(size_t *granularity, const MUmemAllocationProp *prop, MUmemAllocationGranularity_flags option);
    MUresult muMemCreate(MUmemGenericAllocationHandle *handle, size_t size, const MUmemAllocationProp *prop, unsigned long long flags);
    MUresult muMemAddressReserve(MUdeviceptr *ptr, size_t size, size_t alignment, MUdeviceptr address, unsigned long long flags);
    MUresult muMemMap(MUdeviceptr ptr, size_t size, size_t offset, MUmemGenericAllocationHandle handle, unsigned long long flags);
    MUresult muMemSetAccess(MUdeviceptr ptr, size_t size, const MUmemAccessDesc *desc, size_t count);
    MUresult muMemUnmap(MUdeviceptr ptr, size_t size);
    MUresult muMemAddressFree(MUdeviceptr ptr, size_t size);
    MUresult muMemRelease(MUmemGenericAllocationHandle handle);
    MUresult muMemExportToShareableHandle(void *output, MUmemGenericAllocationHandle handle, MUmemAllocationHandleType type, unsigned long long flags);
    MUresult muMemImportFromShareableHandle(MUmemGenericAllocationHandle *handle, void *input, MUmemAllocationHandleType type);
    #ifdef __cplusplus
    }
    #endif
    """
)

_FAKE_MUSART_CC = textwrap.dedent(
    """\
    #include <musa_runtime_api.h>
    #include <stdio.h>
    #include <stdlib.h>

    #ifndef FAKE_DEVICE_COUNT
    #define FAKE_DEVICE_COUNT 4
    #endif

    #ifdef LOG_LIFECYCLE_ENV
    static void log_event(const char *ev) {
      const char *path = getenv(LOG_LIFECYCLE_ENV);
      if (!path) return;
      FILE *f = fopen(path, "a");
      if (f) {
        fprintf(f, "%s\\n", ev);
        fclose(f);
      }
    }
    __attribute__((constructor)) static void on_load() { log_event("load"); }
    __attribute__((destructor)) static void on_unload() { log_event("unload"); }
    #endif

    #define EXPORT __attribute__((visibility("default")))

    extern "C" {
    EXPORT const char *musaGetErrorName(musaError_t) { return "fakeMusaErrorName"; }
    EXPORT const char *musaGetErrorString(musaError_t) { return "fakeMusaErrorString"; }
    EXPORT musaError_t musaGetLastError(void) { return musaSuccess; }
    EXPORT musaError_t musaPeekAtLastError(void) { return musaSuccess; }
    EXPORT musaError_t musaSetDevice(int) { return musaSuccess; }
    EXPORT musaError_t musaGetDevice(int *d) { if (d) *d = 0; return musaSuccess; }
    EXPORT musaError_t musaGetDeviceCount(int *c) { if (c) *c = FAKE_DEVICE_COUNT; return musaSuccess; }
    EXPORT musaError_t musaDeviceGetAttribute(int *v, musaDeviceAttr, int) { if (v) *v = 1; return musaSuccess; }
    EXPORT musaError_t musaGetDeviceProperties(musaDeviceProp *, int) { return musaSuccess; }
    EXPORT musaError_t musaMemGetInfo(size_t *f, size_t *t) { if (f) *f = 1; if (t) *t = 2; return musaSuccess; }
    #ifndef OMIT_MUSA_MALLOC
    EXPORT musaError_t musaMalloc(void **p, size_t) { if (p) *p = reinterpret_cast<void *>(0x1234); return musaSuccess; }
    #endif
    EXPORT musaError_t musaFree(void *) { return musaSuccess; }
    EXPORT musaError_t musaMallocHost(void **p, size_t) { if (p) *p = nullptr; return musaSuccess; }
    EXPORT musaError_t musaFreeHost(void *) { return musaSuccess; }
    EXPORT musaError_t musaMemset(void *, int, size_t) { return musaSuccess; }
    EXPORT musaError_t musaMemsetAsync(void *, int, size_t, musaStream_t) { return musaSuccess; }
    EXPORT musaError_t musaMemcpy(void *, const void *, size_t, musaMemcpyKind) { return musaSuccess; }
    EXPORT musaError_t musaMemcpyAsync(void *, const void *, size_t, musaMemcpyKind, musaStream_t) { return musaSuccess; }
    EXPORT musaError_t musaMemcpyPeerAsync(void *, int, const void *, int, size_t, musaStream_t) { return musaSuccess; }
    EXPORT musaError_t musaStreamCreate(musaStream_t *) { return musaSuccess; }
    EXPORT musaError_t musaStreamCreateWithFlags(musaStream_t *, unsigned int) { return musaSuccess; }
    EXPORT musaError_t musaStreamDestroy(musaStream_t) { return musaSuccess; }
    EXPORT musaError_t musaStreamSynchronize(musaStream_t) { return musaSuccess; }
    EXPORT musaError_t musaStreamWaitEvent(musaStream_t, musaEvent_t, unsigned int) { return musaSuccess; }
    EXPORT musaError_t musaEventCreate(musaEvent_t *) { return musaSuccess; }
    EXPORT musaError_t musaEventDestroy(musaEvent_t) { return musaSuccess; }
    EXPORT musaError_t musaEventRecord(musaEvent_t, musaStream_t) { return musaSuccess; }
    EXPORT musaError_t musaEventSynchronize(musaEvent_t) { return musaSuccess; }
    EXPORT musaError_t musaEventElapsedTime(float *ms, musaEvent_t, musaEvent_t) { if (ms) *ms = 1.0f; return musaSuccess; }
    EXPORT musaError_t musaDeviceSynchronize(void) { return musaSuccess; }
    EXPORT musaError_t musaLaunchCooperativeKernel(const void *, dim3, dim3, void **, size_t, musaStream_t) { return musaSuccess; }
    EXPORT musaError_t musaStreamBeginCapture(musaStream_t, musaStreamCaptureMode) { return musaSuccess; }
    EXPORT musaError_t musaStreamEndCapture(musaStream_t, musaGraph_t *) { return musaSuccess; }
    #ifndef OMIT_GRAPH_INSTANTIATE
    EXPORT musaError_t musaGraphInstantiate(musaGraphExec_t *, musaGraph_t, unsigned long long) { return musaSuccess; }
    #endif
    #ifdef INCLUDE_GRAPH_INSTANTIATE_WITH_FLAGS
    EXPORT musaError_t musaGraphInstantiateWithFlags(musaGraphExec_t *exec, musaGraph_t, unsigned long long) {
      if (exec) *exec = reinterpret_cast<musaGraphExec_t>(0x4321);
      return musaSuccess;
    }
    #endif
    EXPORT musaError_t musaGraphLaunch(musaGraphExec_t, musaStream_t) { return musaSuccess; }
    EXPORT musaError_t musaGraphDestroy(musaGraph_t) { return musaSuccess; }
    EXPORT musaError_t musaGraphExecDestroy(musaGraphExec_t) { return musaSuccess; }
    EXPORT musaError_t musaIpcGetMemHandle(musaIpcMemHandle_t *, void *) { return musaSuccess; }
    EXPORT musaError_t musaIpcOpenMemHandle(void **, musaIpcMemHandle_t, unsigned int) { return musaSuccess; }
    EXPORT musaError_t musaIpcCloseMemHandle(void *) { return musaSuccess; }
    }
    """
)

_FAKE_MUSA_CC = textwrap.dedent(
    """\
    #include <musa.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>

    #ifndef FAKE_DEVICE_NAME
    #define FAKE_DEVICE_NAME "MTT S5000 Fake"
    #endif

    #ifdef LOG_LIFECYCLE_ENV
    static void log_event(const char *ev) {
      const char *path = getenv(LOG_LIFECYCLE_ENV);
      if (!path) return;
      FILE *f = fopen(path, "a");
      if (f) {
        fprintf(f, "%s\\n", ev);
        fclose(f);
      }
    }
    __attribute__((constructor)) static void on_load() { log_event("load"); }
    __attribute__((destructor)) static void on_unload() { log_event("unload"); }
    #endif

    #define EXPORT __attribute__((visibility("default")))

    #undef muModuleGetGlobal
    #undef muMemsetD32
    extern "C" {
    EXPORT MUresult muGetErrorName(MUresult, const char **p) { if (p) *p = "MUSA_SUCCESS"; return MUSA_SUCCESS; }
    EXPORT MUresult muGetErrorString(MUresult, const char **p) { if (p) *p = "fake ok"; return MUSA_SUCCESS; }
    EXPORT MUresult muCtxGetDevice(MUdevice *d) { if (d) *d = 0; return MUSA_SUCCESS; }
    EXPORT MUresult muCtxGetLimit(size_t *v, MUlimit) { if (v) *v = 0; return MUSA_SUCCESS; }
    EXPORT MUresult muCtxSetLimit(MUlimit, size_t) { return MUSA_SUCCESS; }
    EXPORT MUresult muCtxResetPersistingL2Cache(void) { return MUSA_SUCCESS; }
    EXPORT MUresult muDeviceGetName(char *n, int len, MUdevice) { if (n && len > 0) snprintf(n, len, "%s", FAKE_DEVICE_NAME); return MUSA_SUCCESS; }
    EXPORT MUresult muDeviceGetAttribute(int *pi, MUdevice_attribute, MUdevice) { if (pi) *pi = 1; return MUSA_SUCCESS; }
    #ifndef OMIT_MU_MODULE_LOAD
    EXPORT MUresult muModuleLoadData(MUmodule *m, const void *) { if (m) *m = reinterpret_cast<void *>(0x5678); return MUSA_SUCCESS; }
    #endif
    EXPORT MUresult muModuleLoadDataEx(MUmodule *m, const void *, unsigned int, MUjit_option *, void **) { if (m) *m = reinterpret_cast<void *>(0x5678); return MUSA_SUCCESS; }
    EXPORT MUresult muModuleUnload(MUmodule) { return MUSA_SUCCESS; }
    EXPORT MUresult muModuleGetFunction(MUfunction *, MUmodule, const char *) { return MUSA_SUCCESS; }
    EXPORT MUresult muModuleGetGlobal(MUdeviceptr *, size_t *, MUmodule, const char *) { return MUSA_SUCCESS; }
    EXPORT MUresult muModuleGetGlobal_v2(MUdeviceptr *, size_t *, MUmodule, const char *) { return MUSA_SUCCESS; }
    EXPORT MUresult muFuncGetAttribute(int *, MUfunction_attribute, MUfunction) { return MUSA_SUCCESS; }
    EXPORT MUresult muFuncSetAttribute(MUfunction, MUfunction_attribute, int) { return MUSA_SUCCESS; }
    EXPORT MUresult muTensorDescriptorEncode(MUtensorDescriptor *, MUtensorDescriptorDataType, muuint32_t, void *, const muuint64_t *, const muuint64_t *, MUtensorDescriptorInterleave, muuint64_t) { return MUSA_SUCCESS; }
    EXPORT MUresult muLaunchKernel(MUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, MUstream, void **, void **) { return MUSA_SUCCESS; }
    EXPORT MUresult muLaunchKernelEx(const MUlaunchConfig *, MUfunction, void **, void **) { return MUSA_SUCCESS; }
    EXPORT MUresult muMemsetD32(MUdeviceptr, unsigned int, size_t) { return MUSA_SUCCESS; }
    EXPORT MUresult muMemsetD32_v2(MUdeviceptr, unsigned int, size_t) { return MUSA_SUCCESS; }
    EXPORT MUresult muStreamSetAttribute(MUstream, MUstreamAttrID, const MUstreamAttrValue *) { return MUSA_SUCCESS; }
    }
    """
)

_HARNESS_CC = textwrap.dedent(
    """\
    #include <dlfcn.h>
    #include <musa_runtime_api.h>
    #include <musa.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>

    #include <atomic>
    #include <stdexcept>
    #include <string>
    #include <thread>
    #include <vector>

    #define CHECK(cond, msg)                                                 \\
      do {                                                                   \\
        if (!(cond)) {                                                       \\
          fprintf(stderr, "FAIL: %s (line %d)\\n", msg, __LINE__);           \\
          return 1;                                                          \\
        }                                                                    \\
      } while (0)

    int main(int argc, char **argv) {
      CHECK(argc >= 3, "usage: harness <mode> <stub_path> [extra_lib...]");
      std::string mode = argv[1];
      const char *stub_path = argv[2];

      if (mode == "musart_missing_then_delayed") {
        CHECK(argc == 4, "need delayed lib path");
        void *stub = dlopen(stub_path, RTLD_NOW | RTLD_LOCAL);
        CHECK(stub != nullptr, dlerror());

        auto get_count = reinterpret_cast<decltype(&musaGetDeviceCount)>(dlsym(stub, "musaGetDeviceCount"));
        auto get_err_name = reinterpret_cast<decltype(&musaGetErrorName)>(dlsym(stub, "musaGetErrorName"));
        auto get_err_str = reinterpret_cast<decltype(&musaGetErrorString)>(dlsym(stub, "musaGetErrorString"));
        auto malloc_fn = reinterpret_cast<decltype(&musaMalloc)>(dlsym(stub, "musaMalloc"));
        auto func_set_attr = reinterpret_cast<decltype(&musaFuncSetAttribute)>(dlsym(stub, "musaFuncSetAttribute"));
        CHECK(get_count && get_err_name && get_err_str && malloc_fn && func_set_attr, "resolve stub fns");

        // Repeated calls while absent must return error codes, never abort, and never recurse.
        for (int i = 0; i < 4; ++i) {
          int count = 99;
          CHECK(get_count(&count) == musaErrorNoDevice, "missing musaGetDeviceCount returns musaErrorNoDevice");
          CHECK(count == 0, "missing musaGetDeviceCount zeroes count");
          void *ptr = reinterpret_cast<void *>(0xdeadbeef);
          CHECK(malloc_fn(&ptr, 64) == musaErrorUnknown, "missing musaMalloc returns musaErrorUnknown");
          CHECK(ptr == nullptr, "missing musaMalloc zeroes ptr");
          CHECK(strcmp(get_err_name(musaErrorNoDevice), "musaErrorNoDevice") == 0, "fallback error name");
          CHECK(strstr(get_err_str(musaErrorNoDevice), "musaErrorNoDevice") != nullptr, "fallback error str");
        }

        // Load a complete real library later; stub must retry and resolve it.
        void *real = dlopen(argv[3], RTLD_NOW | RTLD_GLOBAL);
        CHECK(real != nullptr, dlerror());
        int count = -1;
        CHECK(get_count(&count) == musaSuccess, "delayed musaGetDeviceCount succeeds");
        CHECK(count == 7, "delayed count matches fake lib");
        void *ptr = nullptr;
        CHECK(malloc_fn(&ptr, 64) == musaSuccess && ptr == reinterpret_cast<void *>(0x1234), "delayed malloc succeeds");
        // Optional symbol absent from fake lib must not self-recurse into the stub.
        CHECK(func_set_attr(nullptr, 0, 0) == musaErrorUnknown, "absent optional musaFuncSetAttribute does not recurse");
        return 0;
      }

      if (mode == "musart_global_no_self_recursion") {
        // Loading the stub itself with RTLD_GLOBAL must never self-match or recurse.
        void *stub = dlopen(stub_path, RTLD_NOW | RTLD_GLOBAL);
        CHECK(stub != nullptr, dlerror());
        auto get_count = reinterpret_cast<decltype(&musaGetDeviceCount)>(dlsym(stub, "musaGetDeviceCount"));
        auto func_set_attr = reinterpret_cast<decltype(&musaFuncSetAttribute)>(dlsym(stub, "musaFuncSetAttribute"));
        CHECK(get_count && func_set_attr, "resolve global stub fns");
        int count = 99;
        CHECK(get_count(&count) == musaErrorNoDevice && count == 0, "global stub does not self-recurse");
        CHECK(func_set_attr(nullptr, 0, 0) == musaErrorUnknown, "global stub optional fn does not self-recurse");
        return 0;
      }

      if (mode == "musart_preloaded_global") {
        CHECK(argc == 4, "need preloaded global lib path");
        // Load real library globally BEFORE the stub to test GOT interposition safety.
        // Also load the stub RTLD_GLOBAL to verify absent optional symbols do not self-recurse.
        void *real = dlopen(argv[3], RTLD_NOW | RTLD_GLOBAL);
        CHECK(real != nullptr, dlerror());
        void *stub = dlopen(stub_path, RTLD_NOW | RTLD_GLOBAL);
        CHECK(stub != nullptr, dlerror());
        auto get_count = reinterpret_cast<decltype(&musaGetDeviceCount)>(dlsym(stub, "musaGetDeviceCount"));
        auto func_set_attr = reinterpret_cast<decltype(&musaFuncSetAttribute)>(dlsym(stub, "musaFuncSetAttribute"));
        CHECK(get_count != nullptr && func_set_attr != nullptr, "resolve stub symbols");
        int count = -1;
        CHECK(get_count(&count) == musaSuccess && count == 7, "preloaded global lib resolved without GOT self-match");
        CHECK(func_set_attr(nullptr, 0, 0) == musaErrorUnknown, "absent optional musaFuncSetAttribute does not recurse when both are RTLD_GLOBAL");
        return 0;
      }

      if (mode == "musart_rtld_next") {
        CHECK(argc == 4, "need RTLD_NEXT lib path");
        void *stub = dlopen(stub_path, RTLD_NOW | RTLD_GLOBAL);
        CHECK(stub != nullptr, dlerror());
        void *real = dlopen(argv[3], RTLD_NOW | RTLD_GLOBAL);
        CHECK(real != nullptr, dlerror());
        auto get_count = reinterpret_cast<decltype(&musaGetDeviceCount)>(dlsym(stub, "musaGetDeviceCount"));
        auto func_set_attr = reinterpret_cast<decltype(&musaFuncSetAttribute)>(dlsym(stub, "musaFuncSetAttribute"));
        CHECK(get_count != nullptr && func_set_attr != nullptr, "resolve RTLD_NEXT stub symbols");
        int count = -1;
        CHECK(get_count(&count) == musaSuccess && count == 7, "RTLD_NEXT resolved later RTLD_GLOBAL lib");
        CHECK(func_set_attr(nullptr, 0, 0) == musaErrorUnknown, "absent optional symbol under RTLD_NEXT does not recurse");
        return 0;
      }

      if (mode == "musart_graph_with_flags_only") {
        CHECK(argc == 4, "need graph-with-flags-only lib path");
        void *real = dlopen(argv[3], RTLD_NOW | RTLD_GLOBAL);
        CHECK(real != nullptr, dlerror());
        void *stub = dlopen(stub_path, RTLD_NOW | RTLD_LOCAL);
        CHECK(stub != nullptr, dlerror());
        auto graph_inst = reinterpret_cast<decltype(&musaGraphInstantiate)>(dlsym(stub, "musaGraphInstantiate"));
        CHECK(graph_inst != nullptr, "resolve musaGraphInstantiate");
        musaGraphExec_t exec = nullptr;
        CHECK(graph_inst(&exec, nullptr, 0) == musaSuccess && exec == reinterpret_cast<musaGraphExec_t>(0x4321),
              "musaGraphInstantiateWithFlags-only runtime accepted and dispatched");
        return 0;
      }

      if (mode == "musart_concurrent_init") {
        CHECK(argc == 4, "need complete lib path");
        void *real = dlopen(argv[3], RTLD_NOW | RTLD_GLOBAL);
        CHECK(real != nullptr, dlerror());
        void *stub = dlopen(stub_path, RTLD_NOW | RTLD_LOCAL);
        CHECK(stub != nullptr, dlerror());
        auto get_count = reinterpret_cast<decltype(&musaGetDeviceCount)>(dlsym(stub, "musaGetDeviceCount"));
        CHECK(get_count != nullptr, "resolve musaGetDeviceCount");
        std::atomic<bool> start{false};
        std::atomic<int> failures{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
          threads.emplace_back([&]() {
            while (!start.load(std::memory_order_acquire)) {}
            for (int i = 0; i < 64; ++i) {
              int c = -1;
              if (get_count(&c) != musaSuccess || c != 7) {
                failures.fetch_add(1, std::memory_order_relaxed);
              }
            }
          });
        }
        start.store(true, std::memory_order_release);
        for (auto &th : threads) th.join();
        CHECK(failures.load() == 0, "concurrent first-call musaGetDeviceCount succeeded across all threads");
        return 0;
      }

      if (mode == "musart_noload_local") {
        CHECK(argc == 4, "need RTLD_LOCAL lib path");
        // Pre-map library with RTLD_LOCAL (invisible to RTLD_DEFAULT) under canonical SONAME.
        void *local_lib = dlopen(argv[3], RTLD_NOW | RTLD_LOCAL);
        CHECK(local_lib != nullptr, dlerror());
        void *stub = dlopen(stub_path, RTLD_NOW | RTLD_LOCAL);
        CHECK(stub != nullptr, dlerror());
        auto get_count = reinterpret_cast<decltype(&musaGetDeviceCount)>(dlsym(stub, "musaGetDeviceCount"));
        CHECK(get_count != nullptr, "resolve stub musaGetDeviceCount");
        int count = -1;
        CHECK(get_count(&count) == musaSuccess && count == 9, "RTLD_NOLOAD reused already-mapped RTLD_LOCAL lib");
        return 0;
      }

      if (mode == "musa_driver_missing_then_delayed") {
        CHECK(argc == 4, "need delayed libmusa path");
        void *stub = dlopen(stub_path, RTLD_NOW | RTLD_LOCAL);
        CHECK(stub != nullptr, dlerror());

        auto is_avail = reinterpret_cast<bool (*)()>(dlsym(stub, "_ZN3tvm2tl4musa13MUSADriverAPI12is_availableEv"));
        auto get_handle = reinterpret_cast<void *(*)()>(dlsym(stub, "_ZN3tvm2tl4musa13MUSADriverAPI10get_handleEv"));
        auto get_dev_name = reinterpret_cast<decltype(&muDeviceGetName)>(dlsym(stub, "muDeviceGetName"));
        auto mem_create = reinterpret_cast<decltype(&muMemCreate)>(dlsym(stub, "muMemCreate"));
        CHECK(is_avail && get_handle && get_dev_name && mem_create, "resolve driver stub symbols");

        for (int i = 0; i < 4; ++i) {
          CHECK(!is_avail(), "is_available() is false when libmusa missing/partial");
          CHECK(get_handle() == nullptr, "get_handle() is nullptr when libmusa unavailable");
          bool threw = false;
          try {
            char name[32] = {};
            (void)get_dev_name(name, sizeof(name), 0);
          } catch (const std::runtime_error &) {
            threw = true;
          }
          CHECK(threw, "driver wrapper throws std::runtime_error when libmusa unavailable");
        }

        void *real = dlopen(argv[3], RTLD_NOW | RTLD_GLOBAL);
        CHECK(real != nullptr, dlerror());
        CHECK(is_avail(), "is_available() retries and becomes true once libmusa loads");
        void *h = get_handle();
        CHECK(h != nullptr && dlsym(h, "muDeviceGetName") != nullptr, "get_handle() returns non-null handle valid for dlsym after RTLD_DEFAULT load");
        char name[64] = {};
        CHECK(get_dev_name(name, sizeof(name), 0) == MUSA_SUCCESS, "muDeviceGetName succeeds");
        CHECK(strcmp(name, "MTT S5000 Delayed") == 0, "muDeviceGetName returns fake name");
        // Optional symbol absent from fake lib must return MUSA_ERROR_NOT_SUPPORTED without recursing.
        MUmemGenericAllocationHandle mh = 0;
        CHECK(mem_create(&mh, 0, nullptr, 0) == MUSA_ERROR_NOT_SUPPORTED, "absent optional muMemCreate returns NOT_SUPPORTED");
        return 0;
      }

      if (mode == "musa_driver_preloaded_global") {
        CHECK(argc == 4, "need preloaded global libmusa path");
        void *real = dlopen(argv[3], RTLD_NOW | RTLD_GLOBAL);
        CHECK(real != nullptr, dlerror());
        void *stub = dlopen(stub_path, RTLD_NOW | RTLD_GLOBAL);
        CHECK(stub != nullptr, dlerror());
        auto is_avail = reinterpret_cast<bool (*)()>(dlsym(stub, "_ZN3tvm2tl4musa13MUSADriverAPI12is_availableEv"));
        auto get_handle = reinterpret_cast<void *(*)()>(dlsym(stub, "_ZN3tvm2tl4musa13MUSADriverAPI10get_handleEv"));
        auto mem_create = reinterpret_cast<decltype(&muMemCreate)>(dlsym(stub, "muMemCreate"));
        CHECK(is_avail && get_handle && mem_create, "resolve preloaded global driver symbols");
        CHECK(is_avail(), "preloaded global libmusa resolved");
        void *h = get_handle();
        CHECK(h != nullptr && dlsym(h, "muDeviceGetName") != nullptr, "get_handle() non-null and valid for dlsym");
        MUmemGenericAllocationHandle mh = 0;
        CHECK(mem_create(&mh, 0, nullptr, 0) == MUSA_ERROR_NOT_SUPPORTED, "absent optional muMemCreate does not recurse when both are RTLD_GLOBAL");
        return 0;
      }

      if (mode == "musa_driver_global_no_self_recursion") {
        void *stub = dlopen(stub_path, RTLD_NOW | RTLD_GLOBAL);
        CHECK(stub != nullptr, dlerror());
        auto is_avail = reinterpret_cast<bool (*)()>(dlsym(stub, "_ZN3tvm2tl4musa13MUSADriverAPI12is_availableEv"));
        CHECK(is_avail != nullptr, "resolve global driver is_available");
        CHECK(!is_avail(), "global driver stub does not self-match");
        return 0;
      }

      if (mode == "musa_driver_noload_local") {
        CHECK(argc == 4, "need RTLD_LOCAL libmusa path");
        void *local_lib = dlopen(argv[3], RTLD_NOW | RTLD_LOCAL);
        CHECK(local_lib != nullptr, dlerror());
        void *stub = dlopen(stub_path, RTLD_NOW | RTLD_LOCAL);
        CHECK(stub != nullptr, dlerror());
        auto is_avail = reinterpret_cast<bool (*)()>(dlsym(stub, "_ZN3tvm2tl4musa13MUSADriverAPI12is_availableEv"));
        auto get_handle = reinterpret_cast<void *(*)()>(dlsym(stub, "_ZN3tvm2tl4musa13MUSADriverAPI10get_handleEv"));
        auto get_dev_name = reinterpret_cast<decltype(&muDeviceGetName)>(dlsym(stub, "muDeviceGetName"));
        CHECK(is_avail && get_handle && get_dev_name, "resolve driver stub symbols");
        CHECK(is_avail(), "RTLD_NOLOAD reused already-mapped RTLD_LOCAL libmusa");
        void *h = get_handle();
        CHECK(h != nullptr && dlsym(h, "muDeviceGetName") != nullptr, "get_handle() valid after RTLD_NOLOAD");
        char name[64] = {};
        CHECK(get_dev_name(name, sizeof(name), 0) == MUSA_SUCCESS, "muDeviceGetName succeeds");
        CHECK(strcmp(name, "MTT S5000 Local") == 0, "muDeviceGetName matches RTLD_LOCAL lib");
        return 0;
      }

      fprintf(stderr, "Unknown mode: %s\\n", mode.c_str());
      return 2;
    }
    """
)


def _find_cxx() -> str:
    for candidate in ("c++", "clang++", "g++"):
        path = shutil.which(candidate)
        if path:
            return path
    pytest.skip("No C++ compiler found")


def _compile(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Command failed: {' '.join(cmd)}\n{res.stdout}\n{res.stderr}"


@pytest.mark.skipif(sys.platform == "win32", reason="MUSA stubs are POSIX-only")
def test_musa_stubs_no_abort_retry_got_and_noload(tmp_path: Path):
    cxx = _find_cxx()
    inc_dir = tmp_path / "include"
    inc_dir.mkdir()
    (inc_dir / "musa_runtime_api.h").write_text(_MOCK_MUSA_RUNTIME_API_H)
    (inc_dir / "musa.h").write_text(_MOCK_MUSA_H)

    fake_musart_cc = tmp_path / "fake_musart.cc"
    fake_musart_cc.write_text(_FAKE_MUSART_CC)
    fake_musa_cc = tmp_path / "fake_musa.cc"
    fake_musa_cc.write_text(_FAKE_MUSA_CC)
    harness_cc = tmp_path / "harness.cc"
    harness_cc.write_text(_HARNESS_CC)

    shared_flags = ["-std=c++17", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror"]
    platform_flags = ["-ldl", "-pthread"] if sys.platform.startswith("linux") else []
    ext = ".dylib" if sys.platform == "darwin" else ".so"

    stub_musart = tmp_path / f"libstub_musart{ext}"
    stub_musa = tmp_path / f"libstub_musa{ext}"
    _compile([cxx, *shared_flags, f"-I{inc_dir}", str(STUBS_DIR / "musart.cc"), "-o", str(stub_musart), *platform_flags])
    # Match src/musa/CMakeLists.txt: compile musa.cc directly with only -I{inc_dir}
    # (never -I{STUBS_DIR}, which breaks GCC #include_next lookup). Gate Clang's
    # -Wno-include-next-absolute-path so GCC receives no Clang-only options.
    cxx_ver = subprocess.run([cxx, "--version"], capture_output=True, text=True).stdout.lower()
    musa_extra_flags = ["-Wno-include-next-absolute-path"] if "clang" in cxx_ver else []
    _compile(
        [
            cxx,
            *shared_flags,
            *musa_extra_flags,
            "-DTILELANG_MUSA_STUB_EXPORTS",
            f"-I{inc_dir}",
            str(STUBS_DIR / "musa.cc"),
            "-o",
            str(stub_musa),
            *platform_flags,
        ]
    )

    # Partial libraries shadowing canonical SONAMEs in an isolated search dir so
    # this test exercises rejection, zero handle leaks, and missing-library paths
    # even on machines where real system libmusart/libmusa are installed.
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    partial_musart = partial_dir / "libmusart.so"
    _compile(
        [
            cxx,
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{inc_dir}",
            "-DOMIT_MUSA_MALLOC",
            '-DLOG_LIFECYCLE_ENV="MUSART_LIFECYCLE_LOG"',
            str(fake_musart_cc),
            "-o",
            str(partial_musart),
        ]
    )
    for alias in ("libmusart.so.5", "libmusart.so.4"):
        shutil.copy2(partial_musart, partial_dir / alias)

    partial_musa = partial_dir / "libmusa.so.1"
    _compile(
        [
            cxx,
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{inc_dir}",
            "-DOMIT_MU_MODULE_LOAD",
            '-DLOG_LIFECYCLE_ENV="MUSA_LIFECYCLE_LOG"',
            str(fake_musa_cc),
            "-o",
            str(partial_musa),
        ]
    )
    shutil.copy2(partial_musa, partial_dir / "libmusa.so")

    complete_musart = tmp_path / f"libcomplete_musart{ext}"
    _compile(
        [
            cxx,
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{inc_dir}",
            "-DFAKE_DEVICE_COUNT=7",
            str(fake_musart_cc),
            "-o",
            str(complete_musart),
        ]
    )

    graph_flags_only_musart = tmp_path / f"libgraph_flags_musart{ext}"
    _compile(
        [
            cxx,
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{inc_dir}",
            "-DOMIT_GRAPH_INSTANTIATE",
            "-DINCLUDE_GRAPH_INSTANTIATE_WITH_FLAGS",
            str(fake_musart_cc),
            "-o",
            str(graph_flags_only_musart),
        ]
    )

    noload_dir = tmp_path / "noload"
    noload_dir.mkdir()
    # Place an unloaded higher-priority SONAME in noload_dir alongside the
    # pre-mapped lower-priority SONAME to prove RTLD_NOLOAD reuses the
    # already-mapped RTLD_LOCAL library instead of falling through to dlopen().
    _compile(
        [
            cxx,
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{inc_dir}",
            "-DFAKE_DEVICE_COUNT=111",
            str(fake_musart_cc),
            "-o",
            str(noload_dir / "libmusart.so"),
        ]
    )
    noload_musart = noload_dir / "libmusart.so.5"
    soname_flag = ["-Wl,-install_name,libmusart.so.5"] if sys.platform == "darwin" else ["-Wl,-soname,libmusart.so.5"]
    _compile(
        [
            cxx,
            "-std=c++17",
            "-shared",
            "-fPIC",
            *soname_flag,
            f"-I{inc_dir}",
            "-DFAKE_DEVICE_COUNT=9",
            str(fake_musart_cc),
            "-o",
            str(noload_musart),
        ]
    )

    _compile(
        [
            cxx,
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{inc_dir}",
            '-DFAKE_DEVICE_NAME="MTT S5000 Unloaded"',
            str(fake_musa_cc),
            "-o",
            str(noload_dir / "libmusa.so.1"),
        ]
    )
    noload_musa = noload_dir / "libmusa.so"
    musa_soname_flag = ["-Wl,-install_name,libmusa.so"] if sys.platform == "darwin" else ["-Wl,-soname,libmusa.so"]
    _compile(
        [
            cxx,
            "-std=c++17",
            "-shared",
            "-fPIC",
            *musa_soname_flag,
            f"-I{inc_dir}",
            '-DFAKE_DEVICE_NAME="MTT S5000 Local"',
            str(fake_musa_cc),
            "-o",
            str(noload_musa),
        ]
    )

    complete_musa = tmp_path / f"libcomplete_musa{ext}"
    _compile(
        [
            cxx,
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{inc_dir}",
            '-DFAKE_DEVICE_NAME="MTT S5000 Delayed"',
            str(fake_musa_cc),
            "-o",
            str(complete_musa),
        ]
    )

    harness = tmp_path / "harness"
    _compile([cxx, "-std=c++17", f"-I{inc_dir}", str(harness_cc), "-o", str(harness), *platform_flags])

    lib_path_var = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"

    def run_mode(mode: str, *args: str, lib_dir: Path | None = None, extra_env: dict[str, str] | None = None) -> None:
        env = os.environ.copy()
        env.pop("LD_PRELOAD", None)
        env.pop("DYLD_INSERT_LIBRARIES", None)
        if lib_dir is not None:
            env[lib_path_var] = str(lib_dir)
        else:
            env.pop(lib_path_var, None)
        if extra_env:
            env.update(extra_env)
        res = subprocess.run([str(harness), mode, *args], capture_output=True, text=True, env=env)
        assert res.returncode == 0, f"mode={mode} rc={res.returncode}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"

    # 1. Partial/missing libmusart: no abort, zero handle leaks, delayed retry succeeds.
    musart_log = tmp_path / "musart_lifecycle.log"
    run_mode(
        "musart_missing_then_delayed",
        str(stub_musart),
        str(complete_musart),
        lib_dir=partial_dir,
        extra_env={"MUSART_LIFECYCLE_LOG": str(musart_log)},
    )
    events = musart_log.read_text().splitlines()
    assert events.count("load") > 0 and events.count("load") == events.count("unload"), events

    # 2. RTLD_GLOBAL stub itself never self-matches or recurses when library is absent.
    run_mode("musart_global_no_self_recursion", str(stub_musart), lib_dir=partial_dir)

    # 3. Preloaded RTLD_GLOBAL libmusart + RTLD_GLOBAL stub: GOT-safe resolution & no optional self-recursion.
    run_mode("musart_preloaded_global", str(stub_musart), str(complete_musart), lib_dir=partial_dir)

    # 3b. Linux ELF RTLD_NEXT fallback (stub RTLD_GLOBAL before real RTLD_GLOBAL).
    if sys.platform.startswith("linux"):
        run_mode("musart_rtld_next", str(stub_musart), str(complete_musart), lib_dir=partial_dir)

    # 3c. musaGraphInstantiateWithFlags-only runtime and concurrent first-call initialization.
    run_mode("musart_graph_with_flags_only", str(stub_musart), str(graph_flags_only_musart), lib_dir=partial_dir)
    run_mode("musart_concurrent_init", str(stub_musart), str(complete_musart), lib_dir=partial_dir)

    # 4. Already-mapped RTLD_LOCAL libmusart.so.5: reused via RTLD_NOLOAD instead of opening libmusart.so.
    run_mode("musart_noload_local", str(stub_musart), str(noload_musart), lib_dir=noload_dir)

    # 5. Partial/missing libmusa driver: is_available() false, get_handle() null, get() throws, zero leaks, delayed retry succeeds.
    musa_log = tmp_path / "musa_lifecycle.log"
    run_mode(
        "musa_driver_missing_then_delayed",
        str(stub_musa),
        str(complete_musa),
        lib_dir=partial_dir,
        extra_env={"MUSA_LIFECYCLE_LOG": str(musa_log)},
    )
    driver_events = musa_log.read_text().splitlines()
    assert driver_events.count("load") > 0 and driver_events.count("load") == driver_events.count("unload"), driver_events

    # 6. RTLD_GLOBAL driver stub never self-matches, preloaded global resolves get_handle(), and RTLD_NOLOAD reuses RTLD_LOCAL libmusa.so.
    run_mode("musa_driver_global_no_self_recursion", str(stub_musa), lib_dir=partial_dir)
    run_mode("musa_driver_preloaded_global", str(stub_musa), str(complete_musa), lib_dir=partial_dir)
    run_mode("musa_driver_noload_local", str(stub_musa), str(noload_musa), lib_dir=noload_dir)
