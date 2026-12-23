"""MP31 fail-closed adaptive warp-specialization demotion.

On MP31, automatic warp specialization adds 128 producer threads (512T -> 640T) and reduces
the per-thread uniform register ceiling from 256 down to 192 (MP31 has no `setmaxnreg`).
For high-register-pressure fused kernels (e.g. Gemma2 Softcap, Sliding-Window + ALiBi),
automatic WS can spill heavily while the 512T Non-WS schedule fits with far lower or 0B spill.

`lower_with_adaptive_ws_demotion` runs inside the MUSA lowering pipeline so it applies
uniformly across `tvm_ffi`, `cython`, and `mtrtc` without modifying backend-neutral code:
  1. Lowers with automatic WS enabled as usual.
  2. If the lowered device kernel is an auto-WS SQMMA kernel whose `mcc -res-usage` reports
     `spill_load_bytes >= min_spill_bytes`, retries lowering with `tl.disable_warp_specialized=True`.
  3. Fail-closed: selects Non-WS strictly iff `nonws_spill < ws_spill`, otherwise returns WS.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

from tvm import IRModule, tirx
from tvm.target import Target
import tvm

from tilelang.env import env
from ..target import target_get_arch


def _is_device_call(func: tirx.PrimFunc) -> bool:
    if not func.attrs:
        return False
    calling_conv = func.attrs.get("calling_conv", 0)
    cc_val = int(calling_conv.value) if hasattr(calling_conv, "value") else int(calling_conv)
    return cc_val == 2


def _parse_spill_load_bytes(log_text: str) -> Optional[int]:
    spills = []
    for blk in re.split(r"(?=Compiling entry function)", log_text or ""):
        if not re.search(r"Compiling entry function '([^']+)'", blk):
            continue
        if not re.search(r"Temp\s+(\d+)", blk):
            continue
        m = re.search(r"Spill load:\s*(\d+)", blk)
        spills.append(int(m.group(1)) if m else 0)
    return max(spills) if spills else None


def _default_template_include_dir() -> str:
    env_path = os.environ.get("TL_TEMPLATE_PATH")
    if env_path:
        return env_path
    return str(Path(__file__).resolve().parents[3] / "src")


def _probe_device_module_spill(lowered_mod: IRModule, target: Target, pass_cfg) -> tuple[bool, Optional[int]]:
    import tilelang

    device_mod = tirx.transform.Filter(_is_device_call)(lowered_mod)
    if len(device_mod.functions) == 0:
        return False, None

    device_mod = tilelang.transform.LowerIntrin()(device_mod)
    device_mod = tirx.transform.Simplify()(device_mod)
    device_mod = tilelang.transform.HoistBroadcastValues()(device_mod)

    build_src = tvm.ffi.get_global_func("target.build.musa_without_compile")
    code = build_src(device_mod, target).inspect_source()
    is_ws = (
        ("tl::tme_barrier_init_arrival(" in code or "__musa_async_init_arrival(" in code)
        and "tl::sqmma_ss<" in code
    )

    arch = target_get_arch(target) or "mp_31"
    compiler = os.environ.get("TVM_MUSA_COMPILER", "mcc")
    cmd = [
        compiler,
        f"-I{_default_template_include_dir()}",
        "--cuda-device-only",
        f"--cuda-gpu-arch={arch}",
        "-std=c++17",
        "-mllvm",
        "-mtgpu-alloc-shared-memory-from-zero=1",
        "-res-usage",
    ]
    if pass_cfg.get("tl.enable_fast_math", False):
        cmd.append("-ffast-math")
    configured = pass_cfg.get("tl.device_compile_flags", [])
    if isinstance(configured, str):
        configured = [configured]
    for flag in configured:
        cmd.extend(shlex.split(str(flag)))
    extra_env = os.environ.get("TVM_MUSA_FLAGS", "").strip()
    if extra_env:
        cmd.extend(shlex.split(extra_env))

    with tempfile.NamedTemporaryFile(suffix=".mu", mode="w", encoding="utf-8", delete=False) as tf_mu:
        tf_mu.write(code)
        mu_path = tf_mu.name
    out_path = mu_path + ".mubin"
    try:
        proc = subprocess.run(
            cmd + ["-o", out_path, mu_path],
            timeout=env.get_compile_timeout_seconds(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return is_ws, None
        return is_ws, _parse_spill_load_bytes(proc.stdout or "")
    finally:
        for p in (mu_path, out_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def lower_with_adaptive_ws_demotion(
    lower_fn: Callable[[IRModule, Target], IRModule],
    mod: IRModule,
    target: Target,
) -> IRModule:
    """Run `lower_fn(mod, target)` and fail-closed demote spilling auto-WS kernels to Non-WS."""
    ws_mod = lower_fn(mod, target)
    if target_get_arch(target) != "mp_31":
        return ws_mod

    pass_ctx = tvm.transform.PassContext.current()
    cur_cfg = {str(k): v for k, v in pass_ctx.config.items()}
    if not bool(cur_cfg.get("tl.musa_adaptive_ws_demotion", False)):
        return ws_mod
    # Respect explicit caller choice (either True or False) on tl.disable_warp_specialized.
    if "tl.disable_warp_specialized" in cur_cfg:
        return ws_mod

    min_spill_raw = cur_cfg.get("tl.musa_ws_demotion_min_spill_bytes", 32)
    min_spill = int(min_spill_raw.value) if hasattr(min_spill_raw, "value") else int(min_spill_raw)

    try:
        is_ws, ws_spill = _probe_device_module_spill(ws_mod, target, cur_cfg)
    except Exception:
        return ws_mod
    if not is_ws or ws_spill is None or ws_spill < min_spill:
        return ws_mod

    retry_cfg = dict(cur_cfg)
    retry_cfg["tl.disable_warp_specialized"] = True
    try:
        with tvm.transform.PassContext(opt_level=pass_ctx.opt_level, config=retry_cfg):
            nonws_mod = lower_fn(mod, target)
        _, nonws_spill = _probe_device_module_spill(nonws_mod, target, retry_cfg)
        if nonws_spill is not None and nonws_spill < ws_spill:
            return nonws_mod
    except Exception:
        return ws_mod
    return ws_mod
