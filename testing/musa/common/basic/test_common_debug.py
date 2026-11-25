import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
import logging
import subprocess
import os

import pytest


@tilelang.testing.requires_musa
def test_musa_compiler_callback_honors_verbose(monkeypatch):
    from tilelang.env import env
    from tilelang.musa import compiler

    captured = {}

    def fake_run(command, code, target, *, verbose=False):
        captured.update(command=list(command), code=code, target=target, verbose=verbose)

    monkeypatch.setattr(env, "TILELANG_DEFAULT_VERBOSE", "1")
    monkeypatch.setattr(compiler, "run_compiler", fake_run)
    tvm.ffi.get_global_func("tl.musa.run_compiler")(["mcc", "kernel.mu"], "__global__ void kernel() {}", "musa -arch=mp_31")
    assert captured["verbose"] is True
    assert captured["command"] == ["mcc", "kernel.mu"]


@tilelang.testing.requires_musa
def test_jit_reports_mcc_timeout_with_phase_context(monkeypatch, caplog):
    from tilelang.env import env
    from tilelang.musa import compiler

    @T.prim_func
    def timeout_probe(a: T.Tensor((128,), T.float32), b: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            i = T.get_thread_binding()
            b[i] = a[i] + 1.0

    original_run = subprocess.run

    def hang(command, **kwargs):
        if "--version" in command:
            return original_run(command, **kwargs)
        assert kwargs["timeout"] == 0.25
        raise subprocess.TimeoutExpired(command, kwargs["timeout"], output="simulated MCC hang")

    monkeypatch.setenv("TILELANG_JIT_DIAGNOSTICS", "1")
    monkeypatch.setenv("TILELANG_COMPILE_TIMEOUT_SECONDS", "0.25")
    monkeypatch.setattr(compiler.subprocess, "run", hang)
    logger = logging.getLogger("tilelang")
    monkeypatch.setattr(logger, "propagate", True)
    caplog.set_level(logging.INFO, logger="tilelang.jit.diagnostics")
    monkeypatch.setattr(env, "TILELANG_DISABLE_CACHE", "0")
    with pytest.raises(RuntimeError) as error:
        tilelang.compile(timeout_probe, out_idx=-1, target={"kind": "musa", "arch": "mp_31"})
    text = str(error.value)
    for expected in ("MCC compilation timed out after 0.25 seconds", "Command:", "Source:", "Target:", "simulated MCC hang"):
        assert expected in text
    messages = [record.getMessage() for record in caplog.records]
    for phase in ("cache.compile", "lower"):
        assert any(f"TileLang JIT phase start: {phase}" in message for message in messages)
        assert any(f"TileLang JIT phase failed: {phase}" in message for message in messages)


def _debug_print_kernel():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=1):
            tx = T.get_thread_binding()
            T.print(tx, msg="tx")
            T.print(msg="hello")

    return kernel


def _device_assert_kernel():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=1):
            tx = T.get_thread_binding()
            T.device_assert(tx == tx, no_stack_info=True)
            T.device_assert(tx == tx, "musa debug assert")

    return kernel


def _debug_typed_print_kernel():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=1):
            tx = T.get_thread_binding()
            T.print(T.cast(tx == 0, T.bool), msg="bool")
            T.print(T.cast(tx, T.int64), msg="int64")
            T.print(T.cast(tx, T.uint16), msg="uint16")
            T.print(T.cast(tx, T.float64), msg="float64")

    return kernel


@tilelang.testing.requires_musa
def test_musa_common_debug_print_codegen():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _debug_print_kernel(),
            target=target,
            enable_device_compile=False,
        )

    assert artifact.kernel_source is not None
    assert "#include <tl_templates/musa/common/debug.h>" in artifact.kernel_source
    assert "debug_print_var" in artifact.kernel_source
    assert "debug_print_msg" in artifact.kernel_source


def debug_print_buffer(M=16, N=16, dtype=T.float16):
    @T.prim_func
    def program(Q: T.Tensor((M, N), dtype)):
        with T.Kernel(4, 4, 2, threads=128 * 2) as (bx, by, bz):
            shared_buf = T.alloc_shared([M, N], dtype)
            T.print(shared_buf)

    jit_kernel = tilelang.compile(program, target="musa")
    profiler = jit_kernel.get_profiler()
    profiler.run_once()


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "dtype", [T.int8, T.int16, T.int32, T.int64, T.uint8, T.uint16, T.uint32, T.uint64, T.float16, T.float32, T.float64, T.bfloat16]
)
def test_debug_print_buffer(dtype):
    debug_print_buffer(dtype=dtype)


def debug_print_buffer_conditional(M=16, N=16):
    dtype = T.float16

    @T.prim_func
    def program(Q: T.Tensor((M, N), dtype)):
        with T.Kernel(4, 4, 2, threads=128 * 2) as (bx, by, bz):
            shared_buf = T.alloc_shared([M, N], dtype)

            if bx == 0 and by == 0 and bz == 0:
                T.print(shared_buf)

    jit_kernel = tilelang.compile(program, target="musa")
    profiler = jit_kernel.get_profiler()
    profiler.run_once()


@tilelang.testing.requires_musa
def test_debug_print_buffer_conditional():
    debug_print_buffer_conditional(16, 16)


def debug_print_value_conditional(M=16, N=16):
    dtype = T.float16

    @T.prim_func
    def program(Q: T.Tensor((M, N), dtype)):
        with T.Kernel(4, 4, 2, threads=128 * 2) as (bx, by, bz):
            tid = T.get_thread_binding()
            if tid == 0:
                T.print(bx + by + bz)

    jit_kernel = tilelang.compile(program, target="musa")
    profiler = jit_kernel.get_profiler()
    profiler.run_once()


@tilelang.testing.requires_musa
def test_debug_print_value_conditional():
    debug_print_value_conditional(16, 16)


def debug_print_register_files(M=16, N=16):
    dtype = T.float16

    @T.prim_func
    def program(Q: T.Tensor((M, N), dtype)):
        with T.Kernel(4, 4, 2, threads=128 * 2) as (bx, by, bz):
            register_buf = T.alloc_fragment([M, N], dtype)
            for i, j in T.Parallel(M, N):
                T.print(register_buf[i, j])

    jit_kernel = tilelang.compile(program, target="musa")
    profiler = jit_kernel.get_profiler()
    profiler.run_once()


@tilelang.testing.requires_musa
def test_debug_print_register_files():
    debug_print_register_files(16, 16)


def debug_print_msg(M=16, N=16, msg_only=False):
    dtype = T.float16

    @T.prim_func
    def program(Q: T.Tensor((M, N), dtype)):
        with T.Kernel(4, 4, 2, threads=128 * 2) as (bx, by, bz):
            tid = T.get_thread_binding()
            if tid == 0:
                if msg_only:
                    T.print(msg="hello world")
                else:
                    T.print(bx + by + bz, msg="hello world")

    jit_kernel = tilelang.compile(program, target="musa")
    profiler = jit_kernel.get_profiler()
    profiler.run_once()


@tilelang.testing.requires_musa
def test_debug_print_msg():
    debug_print_msg(16, 16, msg_only=True)
    debug_print_msg(16, 16, msg_only=False)


@tilelang.testing.requires_musa
def test_musa_arch_probe_uses_current_device(monkeypatch):
    import sys
    from types import SimpleNamespace
    from tilelang.musa.target import _detect_torch_musa_arch

    requested = []
    musa = SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 2,
        get_device_properties=lambda device: requested.append(device) or SimpleNamespace(major=3, minor=1),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(musa=musa))
    assert _detect_torch_musa_arch() == "mp_31"
    assert requested == [2]


@tilelang.testing.requires_musa
def test_mcc_source_dump_preserves_numbered_replay_commands(tmp_path, monkeypatch):
    import shlex
    from tilelang.musa import compiler

    monkeypatch.setenv("TILELANG_DUMP_KERNEL_SOURCE", str(tmp_path / "kernel.mu"))
    command = ["mcc", "--cuda-device-only", "--cuda-gpu-arch=mp_31", "-o", str(tmp_path / "original.mubin"), str(tmp_path / "original.mu")]
    for index in range(2):
        compiler._dump_kernel_source(command[-1], f"__global__ void k{index}(){{}}\n", command)
        path = tmp_path / f"kernel_{index:04d}.mu"
        assert path.read_text() == f"__global__ void k{index}(){{}}\n"
        replay = command[:-3] + ["-o", str(path.with_suffix(".mubin")), str(path)]
        asm = command[:-3] + ["-S", "-o", str(path.with_suffix(".s")), str(path)]
        assert (tmp_path / (path.name + ".cmd")).read_text() == f"# compile\n{shlex.join(replay)}\n\n# asm\n{shlex.join(asm)}\n"


@tilelang.testing.requires_musa
def test_mcc_asm_dump_runs_compiler_and_prints_file(tmp_path, monkeypatch, capsys):
    from tilelang.musa import compiler

    monkeypatch.setenv("TILELANG_PRINT_ASM", "1")

    def run(command, **kwargs):
        assert kwargs["stdout"] == subprocess.PIPE
        assert kwargs["stderr"] == subprocess.STDOUT
        assert "-S" in command
        from pathlib import Path

        assert command[-1] == str(tmp_path / "kernel.mu")
        output = Path(command[command.index("-o") + 1])
        assert output == tmp_path / "kernel.s"
        output.write_text("// generated asm\n")
        return subprocess.CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(compiler.subprocess, "run", run)
    compiler._dump_mcc_asm(
        ["mcc", "--cuda-device-only", "--cuda-gpu-arch=mp_31", "-o", str(tmp_path / "kernel.mubin"), str(tmp_path / "kernel.mu")]
    )
    output = capsys.readouterr().out
    assert "MUSA compile:" in output
    assert "===== TileLang MUSA ASM:" in output
    assert "// generated asm" in output


def _env_var_descriptor(name):
    return type(tilelang.env).__dict__[name]


def _restore_forced_value(name, value):
    _env_var_descriptor(name)._forced_value = value


@tilelang.testing.requires_musa
def test_env_var(monkeypatch):
    desc = _env_var_descriptor("TILELANG_PRINT_ON_COMPILATION")
    original_forced_value = desc._forced_value
    desc._forced_value = None

    # test default value
    try:
        monkeypatch.delenv("TILELANG_PRINT_ON_COMPILATION", raising=False)
        assert tilelang.env.TILELANG_PRINT_ON_COMPILATION == "1"

        # test environment value
        monkeypatch.setenv("TILELANG_PRINT_ON_COMPILATION", "0")
        assert tilelang.env.TILELANG_PRINT_ON_COMPILATION == "0"

        # test forced value with class method
        tilelang.env.TILELANG_PRINT_ON_COMPILATION = "1"
        assert tilelang.env.TILELANG_PRINT_ON_COMPILATION == "1"
    finally:
        _restore_forced_value("TILELANG_PRINT_ON_COMPILATION", original_forced_value)


@tilelang.testing.requires_musa
def test_tilelang_tmp_dir_default_tracks_cache_dir(monkeypatch, tmp_path):
    original_cache_forced_value = _env_var_descriptor("TILELANG_CACHE_DIR")._forced_value
    original_tmp_forced_value = _env_var_descriptor("TILELANG_TMP_DIR")._forced_value
    _restore_forced_value("TILELANG_CACHE_DIR", None)
    _restore_forced_value("TILELANG_TMP_DIR", None)

    try:
        monkeypatch.delenv("TILELANG_CACHE_DIR", raising=False)
        monkeypatch.delenv("TILELANG_TMP_DIR", raising=False)

        monkeypatch.setenv("TILELANG_CACHE_DIR", str(tmp_path / "env_cache_a"))
        assert os.path.join(str(tmp_path / "env_cache_a"), "tmp") == tilelang.env.TILELANG_TMP_DIR

        monkeypatch.setenv("TILELANG_CACHE_DIR", str(tmp_path / "env_cache_b"))
        assert os.path.join(str(tmp_path / "env_cache_b"), "tmp") == tilelang.env.TILELANG_TMP_DIR

        tilelang.env.TILELANG_CACHE_DIR = str(tmp_path / "cache_a")
        assert os.path.join(str(tmp_path / "cache_a"), "tmp") == tilelang.env.TILELANG_TMP_DIR

        tilelang.env.TILELANG_CACHE_DIR = str(tmp_path / "cache_b")
        assert os.path.join(str(tmp_path / "cache_b"), "tmp") == tilelang.env.TILELANG_TMP_DIR

        monkeypatch.setenv("TILELANG_TMP_DIR", str(tmp_path / "explicit_tmp"))
        assert str(tmp_path / "explicit_tmp") == tilelang.env.TILELANG_TMP_DIR
    finally:
        _restore_forced_value("TILELANG_CACHE_DIR", original_cache_forced_value)
        _restore_forced_value("TILELANG_TMP_DIR", original_tmp_forced_value)


@tilelang.testing.requires_musa
def test_musa_common_device_assert_codegen():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _device_assert_kernel(),
            target=target,
            enable_device_compile=False,
        )

    assert artifact.kernel_source is not None
    assert "#include <tl_templates/musa/common/debug.h>" in artifact.kernel_source
    assert "device_assert(" in artifact.kernel_source
    assert "device_assert_with_msg(" in artifact.kernel_source


@tilelang.testing.requires_musa
def test_musa_common_device_assert_runtime_no_trigger():
    kernel = tilelang.compile(
        _device_assert_kernel(),
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    kernel()


@tilelang.testing.requires_musa
def test_device_assert_no_trigger_with_profiler():
    @T.prim_func
    def program():
        with T.Kernel(threads=128):
            tid = T.get_thread_binding()
            T.device_assert(tid == tid)

    tilelang.compile(program, target="musa").get_profiler().run_once()


@tilelang.testing.requires_musa
def test_musa_common_debug_typed_print_codegen():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _debug_typed_print_kernel(),
            target=target,
            enable_device_compile=False,
        )

    assert artifact.kernel_source is not None
    assert "#include <tl_templates/musa/common/debug.h>" in artifact.kernel_source
    assert "debug_print_var" in artifact.kernel_source


@tilelang.testing.requires_musa
def test_fragment_read_assert_parallel_loop_is_partitioned():
    @T.prim_func
    def main(score: T.Tensor((16,), T.float32)):
        with T.Kernel(1, threads=32):
            score_fragment = T.alloc_fragment(32, T.float32)
            for i in T.Parallel(32):
                if i < 16:
                    score_fragment[i] = score[i]
                else:
                    score_fragment[i] = T.infinity(T.float32)
            for i in T.Parallel(32):
                if i < 16:
                    T.device_assert(T.isfinite(score_fragment[i]))

    kernel = tilelang.compile(main, target="musa")
    source = kernel.get_kernel_source()
    assert "for (int i = 0; i < 32; ++i)" not in source
    lines = source.splitlines()
    index = next(i for i, line in enumerate(lines) if "device_assert_with_msg" in line)
    context = "\n".join(lines[max(0, index - 4) : index + 1])
    assert "threadIdx.x) < 16" in context
    assert "isfinite(score_fragment[0])" in context


@tilelang.testing.requires_musa
def test_mcc_source_dump_is_wired_to_real_jit(tmp_path, monkeypatch):
    import torch

    monkeypatch.setenv("TILELANG_DUMP_KERNEL_SOURCE", str(tmp_path / "source" / "kernel.mu"))
    monkeypatch.delenv("TILELANG_PRINT_ASM", raising=False)
    monkeypatch.setenv("TILELANG_TMP_DIR", str(tmp_path / "compiler"))
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")

    @T.prim_func
    def main(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            i = T.get_thread_binding()
            B[i] = A[i] + 1

    kernel = tilelang.compile(main, target="musa", out_idx=[1])
    value = torch.arange(128, device="musa", dtype=torch.float32)
    torch.testing.assert_close(kernel(value), value + 1, rtol=0, atol=0)
    dumped = sorted((tmp_path / "source").glob("kernel_*.mu"))
    assert dumped and dumped[0].read_text() == kernel.get_kernel_source()
    assert all(path.with_suffix(".mu.cmd").is_file() for path in dumped)
    assert list((tmp_path / "compiler").glob("*.mu"))


@tilelang.testing.requires_musa
def test_mcc_asm_export_preserves_sdk_capability_result(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TILELANG_PRINT_ASM", "1")
    monkeypatch.setenv("TILELANG_TMP_DIR", str(tmp_path))
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    try:
        tilelang.compile(_debug_print_kernel(), target="musa")
    except RuntimeError as error:
        # Some SDK distributions intentionally ship an object-only backend.
        # Verify the real call-time error, not a fake assembly dump or skip.
        if "does not support 'asm output for musa'" not in str(error):
            raise
        assert "MCC assembly compilation failed" in str(error)
        assert "Command:" in str(error)
        assert list(tmp_path.glob("*.mubin"))
        assert not list(tmp_path.glob("*.s"))
    else:
        assembly = list(tmp_path.glob("*.s"))
        assert assembly and all(path.stat().st_size > 0 for path in assembly)
        assert "===== TileLang MUSA ASM:" in capsys.readouterr().out
