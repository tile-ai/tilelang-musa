"""Kernel adapter for the MTRTC execution backend.

The adapter mirrors :class:`tilelang.jit.adapter.nvrtc.adapter.NVRTCKernelAdapter`:
device code is compiled at runtime and the host launch logic is generated as
Python.  Only the compiler (MTRTC instead of NVRTC) and the driver API (MUSA
instead of CUDA) differ.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch
from tvm import tirx
from tvm.target import Target

from tilelang import tvm as tvm
from tilelang.backend.target import determine_target
from tilelang.engine.param import KernelParam
from tilelang.jit.adapter.base import BaseKernelAdapter, CachedTextSource
from tilelang.musa.adapter.mtrtc import check_mtrtc_available
from .wrapper import MTRTCWrapper
from tilelang.utils.language import retrieve_func_from_module

from .libgen import MTRTCLibraryGenerator

logger = logging.getLogger(__name__)


class MTRTCKernelAdapter(BaseKernelAdapter):
    """Compile MUSA kernels with MTRTC and launch them through MUSA driver calls."""

    pymodule = None

    def __init__(
        self,
        params: list[KernelParam],
        result_idx: list[int],
        target: str | Target,
        func_or_mod: tirx.PrimFunc | tvm.IRModule,
        host_mod: tvm.IRModule | None = None,
        device_mod: tvm.IRModule | None = None,
        device_kernel_source: str | None = None,
        verbose: bool = False,
        pass_configs: dict[str, Any] | None = None,
        compile_flags: list[str] | None = None,
    ):
        check_mtrtc_available()
        self.kernels = {}

        self.params = params
        self.result_idx = self._legalize_result_idx(result_idx)
        self.device_kernel_source = device_kernel_source

        if isinstance(func_or_mod, tirx.PrimFunc):
            self.ir_module = tvm.IRModule({func_or_mod.attrs["global_symbol"]: func_or_mod})
        else:
            self.ir_module = func_or_mod

        self.param_dtypes = [param.torch_dtype() for param in params]
        self.param_shapes = []
        for param in params:
            native_shape = []
            for dim in param.shape:
                if isinstance(dim, tirx.IntImm):
                    native_shape.append(int(dim))
                else:
                    native_shape.append(dim)
            self.param_shapes.append(native_shape)

        self.dynamic_symbolic_map = self._process_dynamic_symbolic()

        self.target = Target(determine_target(target))
        self.verbose = verbose
        self.wrapper = MTRTCWrapper(self.target, self.dynamic_symbolic_map)
        self.wrapper.assign_optimized_module(self.ir_module)
        self.wrapper.assign_pass_configs(pass_configs)
        self.wrapper.assign_host_module(host_mod)
        self.wrapper.assign_device_module(device_mod)
        wrapper_result = self.wrapper.wrap(device_kernel_source)
        self.host_func = wrapper_result["host_func"]
        self.function_names = wrapper_result["function_names"]

        self.lib_generator = MTRTCLibraryGenerator(self.target, self.verbose)
        self.lib_generator.assign_pass_configs(pass_configs)
        self.lib_generator.update_lib_code(self.device_kernel_source)
        self.lib_generator.update_host_func(self.host_func)
        self.lib_generator.function_names = list(self.function_names or [])
        self.lib_generator.assign_compile_flags(compile_flags)
        self.lib_generator.compile_lib()
        self.lib_generator.load_lib()
        self.libpath = self.lib_generator.libpath
        self.pymodule = self.lib_generator.pymodule
        for name in self.function_names:
            self.kernels[name] = self.lib_generator.get_function(name)

        self._post_init()

    @classmethod
    def from_database(
        cls,
        params: list[KernelParam],
        result_idx: list[int],
        target: str,
        func_or_mod: tirx.PrimFunc | tvm.IRModule,
        host_kernel_source: CachedTextSource,
        device_kernel_source: CachedTextSource,
        kernel_lib_path: str,
        verbose: bool = False,
        pass_configs: dict[str, Any] | None = None,
        compile_flags: list[str] | None = None,
    ):
        adapter = cls.__new__(cls)
        adapter.params = params
        adapter.result_idx = adapter._legalize_result_idx(result_idx)
        adapter._set_cached_text_source("device_kernel_source", "_device_kernel_source_path", device_kernel_source)

        if isinstance(func_or_mod, tirx.PrimFunc):
            adapter.ir_module = tvm.IRModule({func_or_mod.attrs["global_symbol"]: func_or_mod})
        else:
            adapter.ir_module = func_or_mod

        adapter.param_dtypes = [param.torch_dtype() for param in params]
        adapter.param_shapes = []
        for param in params:
            native_shape = []
            for dim in param.shape:
                if isinstance(dim, tirx.IntImm):
                    native_shape.append(int(dim))
                else:
                    native_shape.append(dim)
            adapter.param_shapes.append(native_shape)

        adapter.dynamic_symbolic_map = adapter._process_dynamic_symbolic()

        adapter.target = Target(determine_target(target))
        adapter.verbose = verbose
        adapter.libpath = kernel_lib_path
        adapter.lib_generator = MTRTCLibraryGenerator(adapter.target, adapter.verbose)
        adapter.lib_generator.assign_compile_flags(compile_flags)
        adapter.lib_generator.load_lib(lib_path=kernel_lib_path)
        # The Python launcher is authoritative for both JIT and autotune caches.
        # Older entries may have device code in the generic host-source slot.
        host_kernel_source = CachedTextSource(path=adapter.lib_generator.pypath)
        adapter._set_cached_text_source("host_func", "_host_kernel_source_path", host_kernel_source)
        adapter.host_kernel_source = host_kernel_source.text
        adapter.pymodule = adapter.lib_generator.pymodule
        adapter.function_names = list(adapter.pymodule._function_names)
        adapter.kernels = {}
        for name in adapter.function_names:
            adapter.kernels[name] = adapter.lib_generator.get_function(name)

        adapter._post_init()
        return adapter

    def _process_dynamic_symbolic(self) -> dict[tirx.Var, tuple[str, int, int, int]]:
        """Resolve symbols from actual inputs, in the Python launcher's order.

        References use input positions after removing allocated outputs. Prefer
        explicit scalars, then input shapes/strides, so an output can precede
        the tensor that supplies its shape.
        """
        func = self.prim_func
        input_indices = {param: i for i, param in enumerate(p for j, p in enumerate(func.params) if j not in self.result_idx)}
        bindings = {param.name: ("scalar", i, -1, 1) for param, i in input_indices.items() if param not in func.buffer_map}
        self._scalar_param_names = set(bindings)
        for kind in ("shape", "stride"):
            for param, input_idx in input_indices.items():
                if param not in func.buffer_map:
                    continue
                buffer = func.buffer_map[param]
                dims = buffer.shape if kind == "shape" else buffer.strides
                element_bits = buffer.dtype.bits * buffer.dtype.lanes
                scale = 8 // element_bits if kind == "stride" and element_bits < 8 else 1
                for axis, dim in enumerate(dims):
                    if isinstance(dim, tirx.Var):
                        bindings.setdefault(dim.name, (kind, input_idx, axis, scale))

        dynamic_symbolic_map = {}
        self._dynamic_symbolic_name_map = {}
        # Match get_dynamic_symbolic_set(): all shapes, followed by all strides,
        # including output buffers. Scalar parameters are already in the ABI.
        for attr in ("shape", "strides"):
            for buffer in (func.buffer_map[p] for p in func.params if p in func.buffer_map):
                for dim in getattr(buffer, attr):
                    if not isinstance(dim, tirx.Var) or dim.name in self._dynamic_symbolic_name_map:
                        continue
                    if dim.name not in bindings:
                        raise ValueError(f"Cannot infer dynamic symbol '{dim.name}' from input tensors or scalar parameters")
                    binding = bindings[dim.name]
                    dynamic_symbolic_map[dim] = binding
                    self._dynamic_symbolic_name_map[dim.name] = binding
        return dynamic_symbolic_map

    def _lookup_dynamic_symbolic(self, v: tirx.Var) -> tuple[str, int, int, int]:
        if v in self.dynamic_symbolic_map:
            return self.dynamic_symbolic_map[v]
        if v.name in self._dynamic_symbolic_name_map:
            return self._dynamic_symbolic_name_map[v.name]
        raise KeyError(f"Dynamic symbolic variable '{v.name}' not found in symbolic map")

    def _resolve_dynamic_symbolic(self, v: tirx.Var, inputs: tuple[Any, ...]) -> int:
        kind, input_idx, axis, scale = self._lookup_dynamic_symbolic(v)
        value = inputs[input_idx]
        if kind == "scalar":
            return int(value)
        if kind == "shape":
            return int(value.shape[axis])
        return int(value.stride()[axis]) * scale

    def get_kernel_source(self, kernel_only: bool = True) -> str | None:
        if kernel_only:
            return self._load_cached_text_source("device_kernel_source", "_device_kernel_source_path")
        return self._load_cached_text_source("host_func", "_host_kernel_source_path")

    def get_host_source(self) -> str | None:
        return self._load_cached_text_source("host_func", "_host_kernel_source_path")

    def _forward_from_prebuild_lib(self, *args, stream: int | None = None):
        return self.pymodule.call(self.kernels, *args, stream=stream)

    def _wrap_forward_from_prebuild_lib(self, *ins: Any, stream: int | None = None):
        if len(ins) + len(self.result_idx) != len(self.params):
            raise ValueError(
                f"Expected {len(self.params)} inputs, got {len(ins) + len(self.result_idx)} with {len(ins)} inputs and {len(self.result_idx)} outputs"
            )
        ins_idx = 0
        args = []
        device = next((value.device for value in ins if isinstance(value, torch.Tensor)), None)

        for i in range(len(self.params)):
            if i in self.result_idx:
                dtype = self.param_dtypes[i]
                shape = []
                for s in self.param_shapes[i]:
                    if isinstance(s, tirx.Var):
                        shape.append(self._resolve_dynamic_symbolic(s, ins))
                    else:
                        shape.append(s)
                if device is None:
                    device = torch.device("musa", torch.musa.current_device())
                tensor = torch.empty(tuple(shape), dtype=dtype, device=device)
            else:
                tensor = ins[ins_idx]
                ins_idx += 1
            args.append(tensor)

        for symbol in self.dynamic_symbolic_map:
            if symbol.name not in self._scalar_param_names:
                args.append(self._resolve_dynamic_symbolic(symbol, ins))

        if stream is None:
            if torch.musa.is_available():
                stream = torch.musa.current_stream().musa_stream
            else:
                stream = 0

        self._forward_from_prebuild_lib(*args, stream=stream)

        if len(self.result_idx) == 1:
            return args[self.result_idx[0]]
        return [args[i] for i in self.result_idx]

    def _convert_torch_func(self) -> Callable[..., torch.Tensor | list[torch.Tensor]]:
        return self._wrap_forward_from_prebuild_lib

    @property
    def prim_func(self) -> tirx.PrimFunc:
        return retrieve_func_from_module(self.ir_module)
