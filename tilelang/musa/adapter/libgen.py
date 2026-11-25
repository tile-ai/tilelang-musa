"""Compile MUSA Cython launchers with the configured SDK compiler."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

from tilelang.env import TILELANG_TEMPLATE_PATH, env
from tilelang.jit.adapter.libgen import LibraryGenerator
from tilelang.musa.target import target_get_arch


class MUSALibraryGenerator(LibraryGenerator):
    def compile_lib(self, timeout=None):
        compiler = os.environ.get("TVM_MUSA_COMPILER", "mcc")
        executable = shutil.which(compiler)
        if executable is None:
            raise RuntimeError(f"MUSA compiler not found: {compiler}")
        sdk = Path(os.environ.get("MUSA_HOME", Path(executable).parent.parent))
        temporary_root = Path(env.TILELANG_TMP_DIR)
        temporary_root.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="tilelang-musa-cython-", dir=temporary_root))
        source = directory / "kernel.mu"
        library = directory / "kernel.so"
        source.write_text(self.lib_code)
        command = [
            executable,
            "-std=c++17",
            "-fPIC",
            "--shared",
            "--cuda-gpu-arch=" + target_get_arch(self.target),
            "-I" + TILELANG_TEMPLATE_PATH,
            "-L" + str(sdk / "lib"),
            "-L" + str(sdk / "lib64"),
            "-lmusart",
            "-lmusa",
            "-mllvm",
            "-mtgpu-alloc-shared-memory-from-zero=1",
        ]
        if os.environ.get("TILELANG_OPT_LEVEL"):
            command.append("-Od3")
        if (self.pass_configs or {}).get("tl.enable_fast_math", False):
            command.append("-ffast-math")
        command.extend(shlex.split(os.environ.get("TVM_MUSA_FLAGS", "")))
        configured_flags = (self.pass_configs or {}).get("tl.device_compile_flags", [])
        if isinstance(configured_flags, str):
            configured_flags = [configured_flags]
        for flag in configured_flags:
            command.extend(shlex.split(str(flag)))
        for flag in self.compile_flags or []:
            command.extend(shlex.split(str(flag)))
        # Device fast-math must not link crtfastmath.o into the launcher:
        # its constructor changes the importing Python thread's FP mode.
        command.extend(["-Xarch_host", "-fno-unsafe-math-optimizations"])
        command.extend([str(source), "-o", str(library)])
        if self.verbose:
            print("MUSA Cython compile:", shlex.join(command))
        result = subprocess.run(command, timeout=timeout, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.srcpath = str(source)
        self.libpath = str(library)
        if result.returncode:
            raise RuntimeError(f"MUSA Cython compilation failed: {shlex.join(command)}\n{result.stdout}\nSource: {source}")
        if self.verbose and result.stdout:
            print(result.stdout)
