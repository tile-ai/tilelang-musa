"""Runtime compilation and loading of MUSA kernels through MTRTC.

Mirrors :mod:`tilelang.jit.adapter.nvrtc.libgen` for the MUSA backend: the
device source is compiled in-process at runtime, the resulting fatbin is loaded
with ``muModuleLoadData`` and the generated Python launcher is imported from a
temporary ``.py`` file.
"""

from __future__ import annotations

import importlib
import logging
import os.path as osp
import shlex
import tempfile
from types import ModuleType

from tvm.target import Target

from tilelang.musa.mtrtc import compile_musa
from tilelang.env import TILELANG_TEMPLATE_PATH
from tilelang.musa.compiler import get_musa_home
from tilelang.musa.target import normalize_musa_target
from tilelang.jit.adapter.libgen import LibraryGenerator
from tilelang.transform import PassConfigKey

from .driver import get_driver, unload_module

logger = logging.getLogger(__name__)


class MTRTCLibraryGenerator(LibraryGenerator):
    """Compile MUSA source with MTRTC, load the fatbin and the Python launcher.

    Lifecycle:
        1. ``compile_lib()``: source -> fatbin + Python launcher
        2. ``load_lib()``: fatbin -> MUmodule, launcher -> Python module
        3. ``pymodule.call(kernels, ...)`` launches the kernels
        4. ``__del__``: unload the module
    """

    host_func: str | None = None
    pymodule: ModuleType | None = None
    pypath: str | None = None
    module: int | None = None
    function_names: list[str] | None = None
    lowered_names: dict[str, str] | None = None

    def __init__(self, target: Target, verbose: bool = False):
        super().__init__(target, verbose)
        self._module_keepalive = None

    @staticmethod
    def import_from_file(module_name: str, file_path: str) -> ModuleType:
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to import module from file: {file_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def update_host_func(self, host_func: str):
        self.host_func = host_func

    def _compile_options(self) -> list[str]:
        target_arch = str(normalize_musa_target(self.target).attrs["arch"])
        options = [
            "-std=c++17",
            "-Wno-error=address-of-temporary",
            "-Wno-error=c++11-narrowing",
            f"-I{TILELANG_TEMPLATE_PATH}",
            f"-D__MUSA_ARCH_LIST__={target_arch.removeprefix('mp_')}0",
            # Keep the same shared-memory base as the offline mcc pipeline so
            # kernels do not depend on the compiler default.
            "-mllvm",
            "-mtgpu-alloc-shared-memory-from-zero=1",
        ]
        musa_home = get_musa_home()
        if musa_home:
            options.append(f"-I{musa_home}/include")

        pass_configs = self.pass_configs or {}
        if pass_configs.get(PassConfigKey.TL_ENABLE_FAST_MATH, False):
            options.append("-ffast-math")

        extra_flags = pass_configs.get(PassConfigKey.TL_DEVICE_COMPILE_FLAGS, None)
        configured = []
        if extra_flags:
            for flag in [extra_flags] if isinstance(extra_flags, str) else extra_flags:
                configured.extend(shlex.split(flag) if isinstance(flag, str) else [str(flag)])
        options.extend(configured)

        forwarded = [item for flag in self.compile_flags or [] for item in shlex.split(flag)]
        # JIT mirrors compile_flags into the pass config. Compare whole token
        # sequences: deduplicating individual tokens would break -mllvm pairs.
        mirrored = forwarded and any(
            configured[i:i + len(forwarded)] == forwarded
            for i in range(len(configured) - len(forwarded) + 1)
        )
        if forwarded and not mirrored:
            options.extend(forwarded)

        # LLVM rejects repeated occurrences of this option, even with equal
        # values. Let an explicit user setting replace our backend default.
        provided = configured + ([] if mirrored else forwarded)
        if any(item.partition("=")[0] == "-mtgpu-alloc-shared-memory-from-zero" for item in provided):
            position = options.index("-mtgpu-alloc-shared-memory-from-zero=1")
            del options[position - 1:position + 1]

        return options

    def compile_lib(self, timeout: float | None = None):
        """Compile ``self.lib_code`` into a fatbin and write the launcher."""
        if self.host_func is None:
            raise RuntimeError("Host function is not set, please call update_host_func() first.")

        target_arch = str(normalize_musa_target(self.target).attrs["arch"])
        result = compile_musa(
            self.lib_code,
            arch=target_arch,
            options=self._compile_options(),
            verbose=self.verbose,
            name_expressions=self.function_names,
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".mu", delete=False) as src:
            src_path = src.name
            src.write(self.lib_code)
        base_path = osp.splitext(src_path)[0]
        libpath = base_path + ".fatbin"
        pypath = base_path + ".py"

        with open(libpath, "wb") as fatbin_file:
            fatbin_file.write(result.fatbin)
        with open(pypath, "w") as launcher_file:
            launcher_file.write(self.host_func)

        self.srcpath = src_path
        self.libpath = libpath
        self.pypath = pypath
        self.lowered_names = result.lowered_names

    def load_lib(self, lib_path: str | None = None):
        """Load the fatbin and import the generated launcher module."""
        if lib_path is None:
            lib_path = self.libpath
        else:
            self.libpath = lib_path

        self.pypath = osp.splitext(lib_path)[0] + ".py"
        self.pymodule = self.import_from_file("kernel", self.pypath)

        with open(lib_path, "rb") as fatbin_file:
            image = fatbin_file.read()
        self.module, self._module_keepalive = get_driver().load_module(image)

        if self.function_names is None:
            self.function_names = list(getattr(self.pymodule, "_function_names", []))

    def get_function(self, name: str) -> int:
        if self.module is None:
            raise RuntimeError("MTRTC library is not loaded; call load_lib() first")
        lowered = name
        if self.lowered_names:
            lowered = self.lowered_names.get(name, name)
        return get_driver().get_function(self.module, lowered)

    def __del__(self):
        try:
            if self.module:
                unload_module(self.module)
                self.module = None
        except Exception:  # pragma: no cover - destructors must not raise
            logger.warning("Failed to unload MTRTC module: %s", self.libpath)
