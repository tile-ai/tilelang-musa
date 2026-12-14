"""MCC process control; command construction remains owned by MUSA codegen."""

import shlex
import subprocess
import os
from pathlib import Path

from tilelang import tvm
from tilelang.env import env


def _asm_command(command):
    output = command.index("-o") + 1
    result = list(command)
    result[output] = str(Path(result[output]).with_suffix(".s"))
    if "-S" not in result:
        result.insert(output - 1, "-S")
    return result


def _dump_kernel_source(source, code, command):
    value = os.environ.get("TILELANG_DUMP_KERNEL_SOURCE", "").strip()
    if value.lower() in {"", "0", "false", "off", "no"}:
        return
    path = Path("tilelang_musa_kernel.mu") if value.lower() in {"1", "true", "on", "yes"} else Path(value).expanduser()
    if path.is_dir() or value.endswith(os.sep):
        path /= "tilelang_musa_kernel.mu"
    path = path.absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    output = command.index("-o") + 1
    extension = Path(command[output]).suffix or ".mubin"
    for index in range(10000):
        candidate = path.with_name(f"{path.stem}_{index:04d}{path.suffix}")
        if any(
            item.exists()
            for item in (candidate, Path(str(candidate) + ".cmd"), candidate.with_suffix(extension), candidate.with_suffix(".s"))
        ):
            continue
        try:
            with candidate.open("x", encoding="utf-8") as stream:
                stream.write(code)
        except FileExistsError:
            continue
        replay = [str(candidate) if argument == source else argument for argument in command]
        replay[output] = str(candidate.with_suffix(extension))
        Path(str(candidate) + ".cmd").write_text(
            f"# compile\n{shlex.join(replay)}\n\n# asm\n{shlex.join(_asm_command(replay))}\n", encoding="utf-8"
        )
        print(f"MUSA kernel source: {candidate}")
        return
    raise RuntimeError(f"No available numbered MUSA source dump for {path}")


def _dump_mcc_asm(command):
    if os.environ.get("TILELANG_PRINT_ASM", "").strip().lower() in {"", "0", "false", "off", "no"}:
        return
    asm = _asm_command(command)
    print("MUSA compile:", shlex.join(asm))
    result = subprocess.run(asm, timeout=env.get_compile_timeout_seconds(), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"MCC assembly compilation failed\nCommand: {shlex.join(asm)}\n{result.stdout}")
    path = asm[asm.index("-o") + 1]
    print(f"===== TileLang MUSA ASM: {path} =====")
    print(Path(path).read_text(encoding="utf-8"))


def run_compiler(command, code, target, *, verbose=False):
    command = [str(argument) for argument in command]
    context = f"Command: {shlex.join(command)}\nTarget: {target}\nSource:\n{code}"
    if verbose:
        print("MUSA compile:", shlex.join(command))
    timeout = env.get_compile_timeout_seconds()
    _dump_kernel_source(command[-1], code, command)
    try:
        result = subprocess.run(command, timeout=timeout, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"MCC compilation timed out after {timeout} seconds\n{context}\n{error.output or ''}") from error
    if result.returncode:
        raise RuntimeError(f"MCC compilation failed (code {result.returncode})\n{context}\n{result.stdout}")
    if verbose and result.stdout:
        print(result.stdout)
    if "-S" not in command:
        _dump_mcc_asm(command)


@tvm.ffi.register_global_func("tl.musa.run_compiler", override=True)
def _run_compiler(command, code, target):
    # JIT merges compile_flags into this backend-neutral pass config. Match
    # the MUSA Cython compiler path rather than dropping the device flags.
    pass_cfg = tvm.transform.PassContext.current().config
    configured = pass_cfg.get("tl.device_compile_flags", [])
    if isinstance(configured, str):
        configured = [configured]
    flags = [argument for flag in configured for argument in shlex.split(str(flag))]
    if pass_cfg.get("tl.enable_fast_math", False) and "-ffast-math" not in flags:
        flags.append("-ffast-math")
    command = [str(argument) for argument in command]
    output_index = command.index("-o") if "-o" in command else len(command)
    command[output_index:output_index] = flags
    run_compiler(command, code, target, verbose=env.get_default_verbose())


def get_musa_home():
    """Locate SDK headers/libraries for runtime compilation."""
    import shutil

    for key in ("MUSA_HOME", "MUSA_PATH"):
        if value := os.environ.get(key):
            return value
    if compiler := shutil.which("mcc"):
        return str(Path(compiler).resolve().parent.parent)
    return "/usr/local/musa" if Path("/usr/local/musa").is_dir() else None
