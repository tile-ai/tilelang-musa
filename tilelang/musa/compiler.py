"""MCC process control; command construction remains owned by MUSA codegen."""

import contextlib
import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path

from tilelang import tvm
from tilelang.env import env
from .target import target_get_arch

_MP31_TIER1_MAX_ILP_FLAGS = (
    "-fmusa-flush-denormals-to-zero",
    "-fno-signed-zeros",
    "-fno-strict-aliasing",
    "-mllvm",
    "-mtgpu-combine-instr-with-burst=1",
    "-mllvm",
    "-mtgpu-combine-fop-instr=1",
    "-mllvm",
    "-mtgpu-load-cluster-mutation=1",
    "-mllvm",
    "--num-dwords-of-load-in-mutation=64",
    "-mllvm",
    "-mtgpu-if-convert=1",
    "-mllvm",
    "-mtgpu-tiny-offset-hint=1",
    "-mllvm",
    "-misched=mtgpu-max-ilp",
    "-mllvm",
    "-mtgpu-enable-postra-sched=0",
    "-mllvm",
    "-misched-recompute-slotindex=1",
)

_MP31_TIER2_BALANCED_FLAGS = (
    "-fmusa-flush-denormals-to-zero",
    "-fno-signed-zeros",
    "-fno-strict-aliasing",
    "-mllvm",
    "-mtgpu-combine-instr-with-burst=1",
    "-mllvm",
    "-mtgpu-combine-fop-instr=1",
    "-mllvm",
    "-mtgpu-load-cluster-mutation=1",
    "-mllvm",
    "--num-dwords-of-load-in-mutation=64",
    "-mllvm",
    "-mtgpu-if-convert=1",
    "-mllvm",
    "-mtgpu-tiny-offset-hint=1",
    "-mllvm",
    "-mtgpu-enable-postra-sched=0",
)

_MP31_OPT_O2_FLAGS = ("-Od3", "-O2")


def parse_mcc_res_usage(log_text: str) -> dict:
    """Parse register spill and local-stack memory counters from `mcc -res-usage` output."""
    kernels = []
    for blk in re.split(r"(?=Compiling entry function)", log_text or ""):
        name_m = re.search(r"Compiling entry function '([^']+)'", blk)
        temp_m = re.search(r"Temp\s+(\d+)", blk)
        if not name_m or not temp_m:
            continue

        def _int(pat: str, text: str = blk) -> int:
            m = re.search(pat, text)
            return int(m.group(1)) if m else 0

        kernels.append(
            {
                "name": name_m.group(1),
                "registers_dword": int(temp_m.group(1)),
                "spill_load_bytes": _int(r"Spill\s+load:\s*(\d+)"),
                "spill_store_bytes": _int(r"Spill\s+store:\s*(\d+)"),
                "local_memory_bytes": _int(r"Local\s+memory:\s*(\d+)"),
                "stack_frame_bytes": _int(r"Stack\s+frame:\s*(\d+)"),
            }
        )
    if not kernels:
        return {
            "ok": False,
            "registers_max": None,
            "spill_load_bytes": None,
            "spill_store_bytes": None,
            "local_memory_bytes": None,
            "stack_frame_bytes": None,
            "reg_spill_zero": False,
            "local_memory_zero": False,
            "spill_zero": False,
        }
    sl = max(k["spill_load_bytes"] for k in kernels)
    ss = max(k["spill_store_bytes"] for k in kernels)
    lm = max(k["local_memory_bytes"] for k in kernels)
    sf = max(k["stack_frame_bytes"] for k in kernels)
    reg_spill_zero = sl == 0 and ss == 0
    local_memory_zero = lm == 0 and sf == 0
    return {
        "ok": True,
        "registers_max": max(k["registers_dword"] for k in kernels),
        "spill_load_bytes": sl,
        "spill_store_bytes": ss,
        "local_memory_bytes": lm,
        "stack_frame_bytes": sf,
        "reg_spill_zero": reg_spill_zero,
        "local_memory_zero": local_memory_zero,
        "spill_zero": (reg_spill_zero and local_memory_zero),
    }


def query_mcc_res_usage(command, code: str) -> dict:
    """Probe `mcc -res-usage` on `code` using `command` without touching the final output path."""
    with tempfile.NamedTemporaryFile(suffix=".mu", mode="w", encoding="utf-8", delete=False) as tf_mu:
        tf_mu.write(code)
        mu_path = tf_mu.name
    out_path = mu_path + ".mubin"
    try:
        cmd = [str(a) for a in command]
        if "-o" in cmd:
            oi = cmd.index("-o")
            if oi + 1 < len(cmd):
                cmd[oi + 1] = out_path
        else:
            cmd.extend(["-o", out_path])
        if cmd and cmd[-1].endswith((".mu", ".cu")):
            cmd[-1] = mu_path
        else:
            cmd.append(mu_path)
        if "-res-usage" not in cmd:
            cmd.insert(cmd.index("-o"), "-res-usage")
        proc = subprocess.run(
            cmd,
            timeout=env.get_compile_timeout_seconds(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        res = parse_mcc_res_usage(proc.stdout or "")
        res["returncode"] = proc.returncode
        return res
    finally:
        for p in (mu_path, out_path):
            if os.path.exists(p):
                with contextlib.suppress(OSError):
                    os.remove(p)


def _is_eligible_for_spill_aware_profile(code: str) -> bool:
    """Apply aggressive ILP scheduling only to fused SQMMA + ALU/softmax/reduce kernels."""
    if "tl::sqmma_ss<" not in code:
        return False
    return any(
        tok in code
        for tok in (
            "tl::vec_exp2_",
            "tl::exp2_f1",
            "exp2f(",
            "__exp2f(",
            "tl::reduce_burst_",
            "tl::shfl_xor_sync",
            "tl::AllReduce<",
            "tl::cvt_float_to_half",
            "tl::cvt_float_to_bfloat16",
        )
    )


def _inject_flags_before_o(command, extra_flags) -> list:
    cmd = [str(a) for a in command]
    oi = cmd.index("-o") if "-o" in cmd else len(cmd)
    to_add = []
    extra = list(extra_flags)
    i = 0
    while i < len(extra):
        if extra[i] == "-mllvm" and i + 1 < len(extra):
            if extra[i + 1] not in cmd:
                to_add.extend(["-mllvm", extra[i + 1]])
            i += 2
        else:
            if extra[i] not in cmd:
                to_add.append(extra[i])
            i += 1
    cmd[oi:oi] = to_add
    return cmd


def _select_spill_aware_command(command, code: str, target) -> list:
    """Select the highest-tier MP31 MCC flag profile with strictly 0B spill and local stack.

    Fail-closed contract:
      1. Pure GEMM or caller-specified `-misched=mtgpu-max-ilp` kernels keep `command` unchanged.
      2. If baseline spills or allocates local/stack memory and lacks `-Od3 -O2`, probes
         `command + ["-Od3", "-O2"]` first.
      3. Only promotes to Tier 1 (Max-ILP) -> Tier 2 (Balanced) -> Tier 2b -> Tier 3 (`-Od3 -O2`)
         when `mcc -res-usage` verifies `returncode == 0` and
         `spill_load == spill_store == local_memory == stack_frame == 0`.
      4. Any register spill, non-zero local/stack memory, or compiler error falls back cleanly
         to the untouched baseline `command`.
    """
    base_cmd = [str(a) for a in command]
    if target_get_arch(target) != "mp_31":
        return base_cmd
    if not _is_eligible_for_spill_aware_profile(code):
        return base_cmd
    if any("-misched=mtgpu-max-ilp" in a for a in base_cmd):
        return base_cmd

    base_res = query_mcc_res_usage(base_cmd, code)
    if not base_res.get("ok") or base_res.get("returncode", 0) != 0:
        return base_cmd

    o2_rescued = False
    if not base_res.get("spill_zero") and ("-Od3" not in base_cmd or "-O2" not in base_cmd):
        o2_cmd = _inject_flags_before_o(base_cmd, _MP31_OPT_O2_FLAGS)
        o2_res = query_mcc_res_usage(o2_cmd, code)
        if o2_res.get("ok") and o2_res.get("returncode", 1) == 0 and o2_res.get("spill_zero"):
            base_cmd = o2_cmd
            base_res = o2_res
            o2_rescued = True

    if not base_res.get("spill_zero"):
        return base_cmd

    tiers = [
        list(_MP31_TIER1_MAX_ILP_FLAGS) + list(_MP31_OPT_O2_FLAGS),
        list(_MP31_TIER2_BALANCED_FLAGS) + list(_MP31_OPT_O2_FLAGS),
        list(_MP31_TIER2_BALANCED_FLAGS),
    ]
    if o2_rescued:
        tiers.append(list(_MP31_OPT_O2_FLAGS))

    for tier_flags in tiers:
        cand_cmd = _inject_flags_before_o(base_cmd, tier_flags)
        cand_res = query_mcc_res_usage(cand_cmd, code)
        if cand_res.get("ok") and cand_res.get("returncode", 1) == 0 and cand_res.get("spill_zero"):
            return cand_cmd
    return base_cmd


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
    command = [str(argument) for argument in command]
    output_index = command.index("-o") if "-o" in command else len(command)
    command[output_index:output_index] = flags
    if pass_cfg.get("tl.musa_spill_aware_compile", False):
        if pass_cfg.get("tl.enable_fast_math", False) and "-ffast-math" not in command:
            command = _inject_flags_before_o(command, ["-ffast-math"])
        command = _select_spill_aware_command(command, code, target)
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
