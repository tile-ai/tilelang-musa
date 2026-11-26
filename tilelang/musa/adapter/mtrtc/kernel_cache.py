"""Disk cache handling for MTRTC-compiled kernels.

The MTRTC backend stores two artifacts: the fatbin produced by the runtime
compiler and the generated Python launcher that launches its kernels.
"""

from __future__ import annotations

import os

from tilelang.cache.kernel_cache import KernelCache
from tilelang.jit import JITKernel


class MTRTCKernelCache(KernelCache):
    kernel_lib_path = "kernel.fatbin"
    kernel_py_path = "kernel.py"

    def _get_required_files(self, cache_path: str) -> list[str]:
        return super()._get_required_files(cache_path) + [os.path.join(cache_path, self.kernel_py_path)]

    def _save_wrapper_kernel_code_to_disk(self, kernel: JITKernel, cache_path: str, verbose: bool = False):
        host_path = os.path.join(cache_path, self.host_kernel_path)
        KernelCache._safe_write_file(host_path, "w", lambda file: file.write(kernel.adapter.get_host_source()))

    def _save_so_cubin_to_disk(self, kernel: JITKernel, cache_path: str, verbose: bool = False):
        src_lib_path = kernel.adapter.libpath
        kernel_py_path = os.path.join(cache_path, self.kernel_py_path)
        launcher_path = os.path.splitext(src_lib_path)[0] + ".py"
        if verbose:
            self.logger.debug(f"Saving kernel mtrtc python code to file: {kernel_py_path}")
        KernelCache._safe_write_file(kernel_py_path, "wb", lambda file: file.write(KernelCache._load_binary(launcher_path)))
        super()._save_so_cubin_to_disk(kernel, cache_path, verbose)
