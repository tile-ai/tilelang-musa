import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.env import env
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
    # Other test modules may disable the process-wide cache during collection.
    monkeypatch.setattr(env, "is_cache_enabled", lambda: True)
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
    "dtype", [T.int8, T.int16, T.int32, T.int64, T.uint8, T.uint16, T.uint32, T.uint64, T.float16, T.float32, T.float64, T.bfloat16, T.float8_e4m3fn, T.float8_e5m2]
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


@pytest.fixture
def _isolate_pass_diff_state(monkeypatch):
    try:
        from tilelang.utils import pass_diff_hook
    except ImportError:
        yield
        return

    monkeypatch.setenv("TILELANG_PASS_DIFF", "0")
    monkeypatch.delenv("TILELANG_PASS_DIFF_OUTPUT", raising=False)
    pass_diff_hook.uninstall_pass_diff_hook()
    yield
    pass_diff_hook.uninstall_pass_diff_hook()


def _simple_program():
    """A minimal PrimFunc that passes can transform."""

    @T.prim_func
    def program(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(threads=128):
            tid = T.get_thread_binding()
            B[tid] = A[tid] + 1.0

    return program


def _noop_pass():
    """A TVM pass that is unlikely to modify a simple IR."""
    return tvm.tirx.transform.Simplify()


def _transforming_pass():
    """A TVM pass that modifies the IR."""
    return tvm.tirx.transform.UnrollLoop()


@pytest.mark.usefixtures("_isolate_pass_diff_state")
class TestGetPassDiffMode:
    @tilelang.testing.requires_musa
    @pytest.mark.parametrize("value", ["0", "false", "no", "off", ""])
    def test_off_values(self, monkeypatch, value):
        monkeypatch.setenv("TILELANG_PASS_DIFF", value)
        assert env.get_pass_diff_mode() is None

    @tilelang.testing.requires_musa
    @pytest.mark.parametrize("value", ["1", "true", "yes", "on", "terminal"])
    def test_terminal_values(self, monkeypatch, value):
        monkeypatch.setenv("TILELANG_PASS_DIFF", value)
        assert env.get_pass_diff_mode() == "terminal"

    @tilelang.testing.requires_musa
    def test_html(self, monkeypatch):
        monkeypatch.setenv("TILELANG_PASS_DIFF", "html")
        assert env.get_pass_diff_mode() == "html"

    @tilelang.testing.requires_musa
    def test_both(self, monkeypatch):
        monkeypatch.setenv("TILELANG_PASS_DIFF", "both")
        assert env.get_pass_diff_mode() == "both"

    @tilelang.testing.requires_musa
    def test_unknown_truthy_falls_back_to_terminal(self, monkeypatch):
        monkeypatch.setenv("TILELANG_PASS_DIFF", "something_random")
        assert env.get_pass_diff_mode() == "terminal"


@pytest.mark.usefixtures("_isolate_pass_diff_state")
class TestComputeDiff:
    @tilelang.testing.requires_musa
    def test_no_changes(self):
        from tilelang.utils.pass_diff import _compute_diff

        lines = ["line 1", "line 2", "line 3"]
        diff = _compute_diff(lines, lines, context=3)
        assert diff == []

    @tilelang.testing.requires_musa
    def test_with_changes(self):
        from tilelang.utils.pass_diff import _compute_diff

        before = ["line 1", "line 2", "line 3"]
        after = ["line 1", "line 2 modified", "line 3"]
        diff = _compute_diff(before, after, context=3)
        assert len(diff) > 0
        # Should contain at least one deletion and one insertion
        assert any(line.startswith("-") and not line.startswith("---") for line in diff)
        assert any(line.startswith("+") and not line.startswith("+++") for line in diff)

    @tilelang.testing.requires_musa
    def test_addition_only(self):
        from tilelang.utils.pass_diff import _compute_diff

        before = ["line 1"]
        after = ["line 1", "line 2 new"]
        diff = _compute_diff(before, after, context=3)
        assert any(line.startswith("+") and not line.startswith("+++") for line in diff)

    @tilelang.testing.requires_musa
    def test_deletion_only(self):
        from tilelang.utils.pass_diff import _compute_diff

        before = ["line 1", "line 2"]
        after = ["line 1"]
        diff = _compute_diff(before, after, context=3)
        assert any(line.startswith("-") and not line.startswith("---") for line in diff)


@pytest.mark.usefixtures("_isolate_pass_diff_state")
class TestSplitRowsByHunk:
    @tilelang.testing.requires_musa
    def test_empty(self):
        from tilelang.utils.pass_diff import _split_rows_by_hunk

        assert _split_rows_by_hunk([]) == []

    @tilelang.testing.requires_musa
    def test_single_hunk(self):
        from tilelang.utils.pass_diff import _split_rows_by_hunk

        rows = [
            {"type": "hunk", "left": "@@ -1,3 +1,3 @@", "right": "", "left_num": None, "right_num": None},
            {"type": "del", "left": "old", "right": "", "left_num": 1, "right_num": None},
            {"type": "add", "left": "", "right": "new", "left_num": None, "right_num": 1},
        ]
        hunks = _split_rows_by_hunk(rows)
        assert len(hunks) == 1
        assert len(hunks[0]) == 3

    @tilelang.testing.requires_musa
    def test_multiple_hunks(self):
        from tilelang.utils.pass_diff import _split_rows_by_hunk

        rows = [
            {"type": "hunk", "left": "@@ -1 +1 @@", "right": "", "left_num": None, "right_num": None},
            {"type": "del", "left": "a", "right": "", "left_num": 1, "right_num": None},
            {"type": "hunk", "left": "@@ -10 +10 @@", "right": "", "left_num": None, "right_num": None},
            {"type": "add", "left": "", "right": "b", "left_num": None, "right_num": 10},
            {"type": "hunk", "left": "@@ -20 +20 @@", "right": "", "left_num": None, "right_num": None},
            {"type": "context", "left": "c", "right": "c", "left_num": 20, "right_num": 20},
        ]
        hunks = _split_rows_by_hunk(rows)
        assert len(hunks) == 3
        # Each hunk should start with its @@ header
        assert hunks[0][0]["left"] == "@@ -1 +1 @@"
        assert hunks[1][0]["left"] == "@@ -10 +10 @@"
        assert hunks[2][0]["left"] == "@@ -20 +20 @@"


@pytest.mark.usefixtures("_isolate_pass_diff_state")
class TestRenderExpandDetails:
    @tilelang.testing.requires_musa
    def test_empty(self):
        from tilelang.utils.pass_diff import _render_expand_details

        assert _render_expand_details([]) == {}

    @tilelang.testing.requires_musa
    def test_groups_by_hunk_idx(self):
        from tilelang.utils.pass_diff import _render_expand_details

        expand_sections = [
            {
                "hunk_idx": 0,
                "position": "before",
                "direction": "up",
                "count": 5,
                "lines": [{"left": "l1", "right": "l1", "left_num": 1, "right_num": 1}],
            },
            {
                "hunk_idx": 0,
                "position": "after",
                "direction": "down",
                "count": 3,
                "lines": [{"left": "l2", "right": "l2", "left_num": 10, "right_num": 10}],
            },
            {
                "hunk_idx": 1,
                "position": "before",
                "direction": "up",
                "count": 2,
                "lines": [{"left": "l3", "right": "l3", "left_num": 15, "right_num": 15}],
            },
            {
                "hunk_idx": 2,
                "position": "after",
                "direction": "down",
                "count": 4,
                "lines": [{"left": "l4", "right": "l4", "left_num": 25, "right_num": 25}],
            },
        ]
        result = _render_expand_details(expand_sections)
        assert set(result.keys()) == {0, 1, 2}

        # Hunk 0 has both before and after
        before_0, after_0 = result[0]
        assert "Show 5 lines above" in before_0
        assert "Show 3 lines below" in after_0

        # Hunk 1 has only before
        before_1, after_1 = result[1]
        assert "Show 2 lines above" in before_1
        assert after_1 == ""

        # Hunk 2 has only after
        before_2, after_2 = result[2]
        assert before_2 == ""
        assert "Show 4 lines below" in after_2


@pytest.mark.usefixtures("_isolate_pass_diff_state")
class TestCountChanges:
    @tilelang.testing.requires_musa
    def test_empty_diff(self):
        from tilelang.utils.pass_diff import _count_changes

        ins, dels = _count_changes([])
        assert ins == 0
        assert dels == 0

    @tilelang.testing.requires_musa
    def test_mixed_changes(self):
        from tilelang.utils.pass_diff import _count_changes

        diff = [
            "--- before",
            "+++ after",
            "@@ -1,3 +1,3 @@",
            " context",
            "-old line",
            "-another old",
            "+new line",
        ]
        ins, dels = _count_changes(diff)
        assert ins == 1
        assert dels == 2

    @tilelang.testing.requires_musa
    def test_header_lines_not_counted(self):
        from tilelang.utils.pass_diff import _count_changes

        diff = ["--- before", "+++ after", " context"]
        ins, dels = _count_changes(diff)
        assert ins == 0
        assert dels == 0


@pytest.mark.usefixtures("_isolate_pass_diff_state")
class TestPassDiffAPI:
    @tilelang.testing.requires_musa
    def test_single_pass_returns_results(self):
        from tilelang.utils.pass_diff import pass_diff

        program = _simple_program()
        results = pass_diff(program, _noop_pass(), mode="terminal")

        assert isinstance(results, list)
        assert len(results) == 1

        step = results[0]
        assert "name" in step
        assert "before_script" in step
        assert "after_script" in step
        assert "diff_lines" in step
        assert "insertions" in step
        assert "deletions" in step
        assert "changed" in step

    @tilelang.testing.requires_musa
    def test_pass_chain(self):
        from tilelang.utils.pass_diff import pass_diff

        program = _simple_program()
        passes = [
            ("Simplify", _noop_pass()),
            ("LoopPartition", _transforming_pass()),
        ]
        results = pass_diff(program, passes, mode="terminal")

        assert len(results) == 2
        assert results[0]["name"] == "Simplify"
        assert results[1]["name"] == "LoopPartition"

    @tilelang.testing.requires_musa
    def test_unnamed_passes(self):
        from tilelang.utils.pass_diff import pass_diff

        program = _simple_program()
        results = pass_diff(program, [_noop_pass(), _transforming_pass()], mode="terminal")

        assert len(results) == 2
        # Names should be derived from class names
        assert results[0]["name"]  # non-empty
        assert results[1]["name"]  # non-empty

    @tilelang.testing.requires_musa
    def test_html_output(self, tmp_path):
        from tilelang.utils.pass_diff import pass_diff

        program = _simple_program()
        html_file = str(tmp_path / "test_report.html")

        pass_diff(program, _noop_pass(), mode="html", html_path=html_file)

        assert os.path.isfile(html_file)

        with open(html_file) as f:
            content = f.read()
        # Should contain basic HTML structure
        assert "<!DOCTYPE html>" in content
        assert "Pass Diff Report" in content
        # Should contain at least one pass section
        assert "pass-section" in content

    @tilelang.testing.requires_musa
    def test_both_mode(self, tmp_path, capsys):
        from tilelang.utils.pass_diff import pass_diff

        program = _simple_program()
        html_file = str(tmp_path / "test_both.html")

        pass_diff(program, _noop_pass(), mode="both", html_path=html_file)

        # Terminal output should have been printed
        captured = capsys.readouterr()
        assert "Pass 1" in captured.out

        # HTML file should exist
        assert os.path.isfile(html_file)

    @tilelang.testing.requires_musa
    def test_unchanged_pass_reports_no_changes(self):
        from tilelang.utils.pass_diff import pass_diff

        program = _simple_program()
        # Simplify on a simple program should produce no diff
        results = pass_diff(program, _noop_pass(), mode="terminal")

        step = results[0]
        assert step["changed"] is False
        assert step["insertions"] == 0
        assert step["deletions"] == 0

    @tilelang.testing.requires_musa
    def test_changed_pass_detected(self):
        from tilelang.utils.pass_diff import pass_diff

        program = _shared_rw_program()
        results = pass_diff(program, tilelang.transform.ThreadSync("shared"), mode="terminal")

        step = results[0]
        assert step["changed"] is True
        assert step["insertions"] > 0
        assert "tvm_storage_sync" in step["after_script"]

    @tilelang.testing.requires_musa
    def test_context_parameter(self):
        from tilelang.utils.pass_diff import pass_diff

        program = _simple_program()
        # With context=0, only changed lines should appear
        results_c0 = pass_diff(program, _transforming_pass(), mode="terminal", context=0)
        # With context=10, more surrounding lines
        results_c10 = pass_diff(program, _transforming_pass(), mode="terminal", context=10)

        # More context → more or equal diff lines
        assert len(results_c10[0]["diff_lines"]) >= len(results_c0[0]["diff_lines"])


@pytest.mark.usefixtures("_isolate_pass_diff_state")
class TestHTMLReport:
    @tilelang.testing.requires_musa
    def test_html_contains_toolbar(self, tmp_path):
        from tilelang.utils.pass_diff import pass_diff

        program = _simple_program()
        html_file = str(tmp_path / "toolbar_test.html")
        pass_diff(program, _noop_pass(), mode="html", html_path=html_file)

        with open(html_file) as f:
            content = f.read()
        assert "toolbar" in content
        assert "Expand All" in content
        assert "Collapse All" in content

    @tilelang.testing.requires_musa
    def test_html_contains_theme_toggle(self, tmp_path):
        from tilelang.utils.pass_diff import pass_diff

        program = _simple_program()
        html_file = str(tmp_path / "theme_test.html")
        pass_diff(program, _noop_pass(), mode="html", html_path=html_file)

        with open(html_file) as f:
            content = f.read()
        assert "theme-btn" in content
        assert "Light" in content

    @tilelang.testing.requires_musa
    def test_html_multiple_passes(self, tmp_path):
        from tilelang.utils.pass_diff import pass_diff

        program = _simple_program()
        html_file = str(tmp_path / "multi_pass.html")
        passes = [
            ("Pass_A", _noop_pass()),
            ("Pass_B", _transforming_pass()),
        ]
        pass_diff(program, passes, mode="html", html_path=html_file)

        with open(html_file) as f:
            content = f.read()
        assert "Pass_A" in content
        assert "Pass_B" in content
        assert "2 passes" in content or "passes" in content

    @tilelang.testing.requires_musa
    def test_html_statistics(self, tmp_path):
        from tilelang.utils.pass_diff import pass_diff

        program = _simple_program()
        html_file = str(tmp_path / "stats_test.html")
        passes = [
            ("Simplify", _noop_pass()),
            ("LoopPartition", _transforming_pass()),
        ]
        pass_diff(program, passes, mode="html", html_path=html_file)

        with open(html_file) as f:
            content = f.read()
        # Toolbar should show pass count
        assert "passes" in content

    @tilelang.testing.requires_musa
    def test_html_multi_hunk_expand_ordering(self, tmp_path):
        """Verify expand blocks are interleaved per-hunk, not clustered."""
        from tilelang.utils.pass_diff import _generate_html
        import difflib

        # Construct a 50-line script with 3 well-separated changes to produce 3 hunks
        before_lines = [f"line_{i:03d}" for i in range(1, 51)]
        after_lines = list(before_lines)
        after_lines[4] = "CHANGED_005"
        after_lines[24] = "CHANGED_025"
        after_lines[44] = "CHANGED_045"

        diff_lines = list(difflib.unified_diff(before_lines, after_lines, lineterm="", n=3))

        step = {
            "name": "MultiHunk",
            "before_script": "\n".join(before_lines),
            "after_script": "\n".join(after_lines),
            "diff_lines": diff_lines,
            "insertions": 3,
            "deletions": 3,
            "changed": True,
        }

        html_file = str(tmp_path / "hunk_order.html")
        _generate_html([step], html_file)

        with open(html_file) as f:
            content = f.read()

        import re

        expand_positions = [m.start() for m in re.finditer(r'<details class="expand-details">', content)]
        table_positions = [m.start() for m in re.finditer(r'<table class="diff-table">', content)]

        assert len(expand_positions) >= 2, f"Expected >=2 expand blocks, got {len(expand_positions)}"
        assert len(table_positions) >= 4, f"Expected >=4 table blocks, got {len(table_positions)}"

        # Key assertion: some expand blocks should be BETWEEN tables (not all clustered)
        first_table = min(table_positions)
        last_table = max(table_positions)
        between_expands = [p for p in expand_positions if first_table < p < last_table]
        assert len(between_expands) > 0, f"Expand blocks clustered, not interleaved. Expand: {expand_positions}, Table: {table_positions}"


def _shared_rw_program():
    """A low-level TIR program with a shared-memory write→read dependency.

    Thread X writes to shared buffer B, then reads from B with a different
    index pattern.  ThreadSync("shared") should insert tvm_storage_sync
    between the write and the read.
    """
    from tvm.script import tirx as TS

    @TS.prim_func(private=True)
    def func(A: TS.Buffer((16,), "float32"), E: TS.Buffer((16,), "float32")):
        _block = TS.launch_thread("blockIdx.x", 1)
        B = TS.alloc_buffer((16,), "float32", scope="shared")
        C = TS.alloc_buffer((1,), "float32", scope="local")
        threadIdx_x = TS.launch_thread("threadIdx.x", 16)
        _ty = TS.launch_thread("threadIdx.y", 1)
        _tz = TS.launch_thread("threadIdx.z", 1)
        B_1 = TS.decl_buffer((16,), data=B.data, scope="shared")
        A_1 = TS.decl_buffer((16,), data=A.data)
        # Write: each thread writes to a distinct location
        B_1[threadIdx_x] = A_1[threadIdx_x]
        C_1 = TS.decl_buffer((1,), data=C.data, scope="local")
        # Read: each thread reads from a DIFFERENT location (shifted)
        # This creates a cross-thread dependency → sync needed
        C_1[0] = B_1[(threadIdx_x + 1) % 16]
        E_1 = TS.decl_buffer((16,), data=E.data)
        E_1[threadIdx_x] = C_1[0]

    return func


def _atomic_no_sync_program():
    """A TIR program with only atomic writes — no sync should be inserted."""
    from tvm.script import tirx as TS

    @TS.prim_func(private=True)
    def func():
        A_shared = TS.alloc_buffer((128,), dtype="float32", scope="shared")
        tx = TS.launch_thread("threadIdx.x", 128)
        _ty = TS.launch_thread("threadIdx.y", 1)
        _tz = TS.launch_thread("threadIdx.z", 1)
        TS.evaluate(
            TS.call_intrin(
                "float32",
                tvm.tirx.op.Op.get("tl.atomic_add_elem_op"),
                TS.tvm_access_ptr(
                    TS.type_annotation("float32"),
                    A_shared.data,
                    tx,
                    1,
                    3,
                ),
                TS.float32(1),
                TS.int32(0),
            )
        )

    return func


@pytest.mark.usefixtures("_isolate_pass_diff_state")
class TestThreadSyncPassDiff:
    """Verify pass_diff works with tilelang.transform.ThreadSync.

    ThreadSync is a pure IR transformation pass — it does not require a GPU.
    """

    @tilelang.testing.requires_musa
    def test_thread_sync_detects_changes(self):
        """ThreadSync should modify the IR when shared-memory dependencies exist."""
        from tilelang.utils.pass_diff import pass_diff

        func = _shared_rw_program()
        results = pass_diff(func, tilelang.transform.ThreadSync("shared"), mode="terminal")

        assert len(results) == 1
        step = results[0]
        assert step["changed"] is True
        assert step["insertions"] > 0
        # The inserted line should contain tvm_storage_sync
        inserted_lines = [line for line in step["diff_lines"] if line.startswith("+") and not line.startswith("+++")]
        assert any("tvm_storage_sync" in line for line in inserted_lines), f"Expected tvm_storage_sync in insertions, got: {inserted_lines}"

    @tilelang.testing.requires_musa
    def test_thread_sync_after_script_contains_sync(self):
        """The after_script should contain the inserted tvm_storage_sync call."""
        from tilelang.utils.pass_diff import pass_diff

        func = _shared_rw_program()
        results = pass_diff(func, tilelang.transform.ThreadSync("shared"), mode="terminal")

        step = results[0]
        assert "tvm_storage_sync" in step["after_script"]
        # The before_script should NOT have it
        assert "tvm_storage_sync" not in step["before_script"]

    @tilelang.testing.requires_musa
    def test_thread_sync_no_sync_for_atomics(self):
        """Atomic WAW/RMW should not trigger sync insertion — pass_diff reports no change."""
        from tilelang.utils.pass_diff import pass_diff

        func = _atomic_no_sync_program()
        results = pass_diff(func, tilelang.transform.ThreadSync("shared"), mode="terminal")

        step = results[0]
        assert step["changed"] is False
        assert step["insertions"] == 0
        assert step["deletions"] == 0
        assert "tvm_storage_sync" not in step["after_script"]

    @tilelang.testing.requires_musa
    def test_thread_sync_named_pass(self):
        """ThreadSync in a named (label, pass) tuple should appear with the given name."""
        from tilelang.utils.pass_diff import pass_diff

        func = _shared_rw_program()
        results = pass_diff(
            func,
            [("InsertSharedSync", tilelang.transform.ThreadSync("shared"))],
            mode="terminal",
        )

        assert results[0]["name"] == "InsertSharedSync"
        assert results[0]["changed"] is True

    @tilelang.testing.requires_musa
    def test_thread_sync_pass_chain(self):
        """Run a realistic pass chain: AnnotateDeviceRegions → SplitHostDevice → ThreadSync."""
        from tilelang.utils.pass_diff import pass_diff
        from tvm.script import tirx as TS

        @TS.prim_func(private=True)
        def func(A: TS.Buffer((16,), "float32"), E: TS.Buffer((16,), "float32")):
            _block = TS.launch_thread("blockIdx.x", 1)
            B = TS.alloc_buffer((16,), "float32", scope="shared")
            C = TS.alloc_buffer((1,), "float32", scope="local")
            threadIdx_x = TS.launch_thread("threadIdx.x", 16)
            _ty = TS.launch_thread("threadIdx.y", 1)
            _tz = TS.launch_thread("threadIdx.z", 1)
            B_1 = TS.decl_buffer((16,), data=B.data, scope="shared")
            A_1 = TS.decl_buffer((16,), data=A.data)
            B_1[threadIdx_x] = A_1[threadIdx_x]
            C_1 = TS.decl_buffer((1,), data=C.data, scope="local")
            C_1[0] = B_1[(threadIdx_x + 1) % 16]
            E_1 = TS.decl_buffer((16,), data=E.data)
            E_1[threadIdx_x] = C_1[0]

        musa_target = tvm.target.Target("musa", host="llvm")
        mod = tvm.IRModule({"main": func})
        mod = tvm.tirx.transform.Apply(lambda f: f.with_attr({"global_symbol": "test", "target": musa_target}))(mod)

        passes = [
            ("AnnotateDeviceRegions", tvm.tirx.transform.AnnotateDeviceRegions()),
            ("SplitHostDevice", tvm.tirx.transform.SplitHostDevice()),
            ("ThreadSync", tilelang.transform.ThreadSync("shared")),
        ]
        results = pass_diff(mod, passes, mode="terminal")

        assert len(results) == 3
        assert results[0]["name"] == "AnnotateDeviceRegions"
        assert results[1]["name"] == "SplitHostDevice"
        assert results[2]["name"] == "ThreadSync"
        # ThreadSync is the one that should produce changes
        assert results[2]["changed"] is True
        assert "tvm_storage_sync" in results[2]["after_script"]

    @tilelang.testing.requires_musa
    def test_thread_sync_html_report(self, tmp_path):
        """HTML report from ThreadSync should contain sync-related diff content."""
        from tilelang.utils.pass_diff import pass_diff

        func = _shared_rw_program()
        html_file = str(tmp_path / "thread_sync_report.html")

        results = pass_diff(
            func,
            tilelang.transform.ThreadSync("shared"),
            mode="html",
            html_path=html_file,
        )

        assert os.path.isfile(html_file)

        with open(html_file) as f:
            content = f.read()

        # The HTML should reference the sync insertion
        assert "tvm_storage_sync" in content
        # Should have at least one insertion (the sync call)
        assert results[0]["insertions"] > 0

    @tilelang.testing.requires_musa
    def test_thread_sync_shared_dyn(self):
        """ThreadSync('shared.dyn') should also work via pass_diff."""
        from tilelang.utils.pass_diff import pass_diff
        from tvm.script import tirx as TS

        @TS.prim_func(private=True)
        def func():
            buf_dyn = TS.alloc_buffer((256,), "float32", scope="shared.dyn")
            local_buf = TS.alloc_buffer((4,), "float32", scope="local")
            tx = TS.launch_thread("threadIdx.x", 128)
            _ty = TS.launch_thread("threadIdx.y", 1)
            _tz = TS.launch_thread("threadIdx.z", 1)
            buf_dyn_1 = TS.decl_buffer((256,), data=buf_dyn.data, scope="shared.dyn")
            local_1 = TS.decl_buffer((4,), data=local_buf.data, scope="local")
            # Write to shared.dyn
            buf_dyn_1[tx] = TS.float32(1.0)
            # Read from a different offset → needs sync
            local_1[0] = buf_dyn_1[(tx + 1) % 256]

        results = pass_diff(func, tilelang.transform.ThreadSync("shared.dyn"), mode="terminal")

        step = results[0]
        assert step["changed"] is True
        assert 'tvm_storage_sync("shared.dyn")' in step["after_script"]


@pytest.mark.usefixtures("_isolate_pass_diff_state")
class TestHookLifecycle:
    @tilelang.testing.requires_musa
    def test_hook_disabled_by_default(self, monkeypatch):
        from tilelang.utils import pass_diff_hook

        # Ensure clean state
        pass_diff_hook.uninstall_pass_diff_hook()
        monkeypatch.setenv("TILELANG_PASS_DIFF", "0")

        pass_diff_hook.install_pass_diff_hook()
        assert pass_diff_hook._original_call is None

        # Cleanup
        pass_diff_hook.uninstall_pass_diff_hook()

    @tilelang.testing.requires_musa
    def test_hook_install_and_uninstall(self, monkeypatch):
        from tilelang.utils import pass_diff_hook

        # Ensure clean state
        pass_diff_hook.uninstall_pass_diff_hook()
        monkeypatch.setenv("TILELANG_PASS_DIFF", "terminal")

        pass_diff_hook.install_pass_diff_hook()
        assert pass_diff_hook._original_call is not None

        # Install again should be idempotent
        original_call_ref = pass_diff_hook._original_call
        pass_diff_hook.install_pass_diff_hook()
        assert pass_diff_hook._original_call is original_call_ref

        # Uninstall
        pass_diff_hook.uninstall_pass_diff_hook()
        assert pass_diff_hook._original_call is None

    @tilelang.testing.requires_musa
    def test_hook_html_creates_output_dir(self, monkeypatch, tmp_path):
        from tilelang.utils import pass_diff_hook

        # Ensure clean state
        pass_diff_hook.uninstall_pass_diff_hook()

        output_dir = str(tmp_path / "custom_output")
        monkeypatch.setenv("TILELANG_PASS_DIFF", "html")
        monkeypatch.setenv("TILELANG_PASS_DIFF_OUTPUT", output_dir)

        pass_diff_hook.install_pass_diff_hook()

        # Output directory should be created
        assert os.path.isdir(output_dir)

        # HTML path should be set
        assert pass_diff_hook._html_path is not None
        assert pass_diff_hook._html_path.startswith(output_dir)
        assert "pass_diff_" in pass_diff_hook._html_path

        # Cleanup
        pass_diff_hook.uninstall_pass_diff_hook()

    @tilelang.testing.requires_musa
    def test_hook_uninstall_when_not_installed(self):
        from tilelang.utils import pass_diff_hook

        # Should not raise
        pass_diff_hook.uninstall_pass_diff_hook()
        assert pass_diff_hook._original_call is None


@pytest.mark.usefixtures("_isolate_pass_diff_state")
class TestPassDiffOutput:
    @tilelang.testing.requires_musa
    def test_default_output_dir(self, monkeypatch):
        monkeypatch.delenv("TILELANG_PASS_DIFF_OUTPUT", raising=False)
        assert str(env.TILELANG_PASS_DIFF_OUTPUT) == "tmp/pass_diff_output"

    @tilelang.testing.requires_musa
    def test_custom_output_dir(self, monkeypatch):
        monkeypatch.setenv("TILELANG_PASS_DIFF_OUTPUT", "my/custom/dir")
        assert str(env.TILELANG_PASS_DIFF_OUTPUT) == "my/custom/dir"


@pytest.fixture
def _capture_jit_phase_logs():
    import tilelang  # noqa: F401

    tilelang_logger = logging.getLogger("tilelang")
    old_propagate = tilelang_logger.propagate
    tilelang_logger.propagate = True
    try:
        yield
    finally:
        tilelang_logger.propagate = old_propagate


class _ScriptableFunc:
    attrs = {"global_symbol": "cache_diag_kernel"}

    def script(self, show_meta=True):
        return "cache_diag_kernel"


@tilelang.testing.requires_musa
def test_jit_phase_logs_start_done_and_context(caplog, _capture_jit_phase_logs):
    from tilelang.jit.diagnostics import jit_phase

    caplog.set_level(logging.INFO, logger="tilelang.jit.diagnostics")

    with jit_phase("unit.phase", enabled=True, kernel="kernel_a", target="musa"):
        pass

    messages = [record.getMessage() for record in caplog.records]
    assert any("TileLang JIT phase start: unit.phase" in message for message in messages)
    assert any("TileLang JIT phase done: unit.phase" in message for message in messages)
    assert any("kernel_a" in message and "musa" in message for message in messages)


@tilelang.testing.requires_musa
def test_jit_phase_logs_failure_and_preserves_exception(caplog, _capture_jit_phase_logs):
    from tilelang.jit.diagnostics import jit_phase

    caplog.set_level(logging.INFO, logger="tilelang.jit.diagnostics")

    with pytest.raises(ValueError, match="boom"), jit_phase("unit.failure", enabled=True, backend="tvm_ffi"):
        raise ValueError("boom")

    messages = [record.getMessage() for record in caplog.records]
    assert any("TileLang JIT phase failed: unit.failure" in message for message in messages)
    assert any("backend='tvm_ffi'" in message or '"backend": "tvm_ffi"' in message for message in messages)


@tilelang.testing.requires_musa
def test_jit_phase_is_silent_when_disabled(caplog, _capture_jit_phase_logs):
    from tilelang.jit.diagnostics import jit_phase

    caplog.set_level(logging.INFO, logger="tilelang.jit.diagnostics")

    with jit_phase("unit.silent", enabled=False):
        pass

    assert not caplog.records


@tilelang.testing.requires_musa
def test_compile_timeout_env_parser_accepts_empty_zero_and_positive(monkeypatch):
    from tilelang.env import env

    _get_compile_timeout_seconds = env.get_compile_timeout_seconds

    monkeypatch.delenv("TILELANG_COMPILE_TIMEOUT_SECONDS", raising=False)
    assert _get_compile_timeout_seconds() is None

    monkeypatch.setenv("TILELANG_COMPILE_TIMEOUT_SECONDS", "0")
    assert _get_compile_timeout_seconds() is None

    monkeypatch.setenv("TILELANG_COMPILE_TIMEOUT_SECONDS", "1.5")
    assert _get_compile_timeout_seconds() == 1.5

    monkeypatch.setenv("TILELANG_COMPILE_TIMEOUT_SECONDS", "bad")
    with pytest.raises(ValueError, match="TILELANG_COMPILE_TIMEOUT_SECONDS"):
        _get_compile_timeout_seconds()

    monkeypatch.setenv("TILELANG_COMPILE_TIMEOUT_SECONDS", "nan")
    with pytest.raises(ValueError, match="TILELANG_COMPILE_TIMEOUT_SECONDS"):
        _get_compile_timeout_seconds()

    monkeypatch.setenv("TILELANG_COMPILE_TIMEOUT_SECONDS", "inf")
    with pytest.raises(ValueError, match="TILELANG_COMPILE_TIMEOUT_SECONDS"):
        _get_compile_timeout_seconds()


@tilelang.testing.requires_musa
def test_kernel_cache_miss_compile_logs_context(monkeypatch, tmp_path, caplog, _capture_jit_phase_logs):
    import tilelang.cache.kernel_cache as kernel_cache_mod
    from tilelang.cache.kernel_cache import KernelCache
    from tilelang.env import env

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("TILELANG_JIT_DIAGNOSTICS", "1")
    monkeypatch.setattr(env, "is_cache_enabled", lambda: True)

    class _FakeKernel:
        params = []
        kernel_source = "// device"

        def __init__(self, *args, **kwargs):
            raise RuntimeError("compile failed")

    monkeypatch.setattr(kernel_cache_mod, "JITKernel", _FakeKernel)

    caplog.set_level(logging.INFO, logger="tilelang.jit.diagnostics")
    cache = KernelCache()

    with pytest.raises(RuntimeError, match="compile failed"):
        cache.cached(
            _ScriptableFunc(),
            out_idx=[],
            target={"kind": "musa"},
            target_host=None,
            execution_backend="tvm_ffi",
            verbose=False,
            pass_configs=None,
            compile_flags=None,
        )

    messages = [record.getMessage() for record in caplog.records]
    assert any("TileLang JIT phase start: cache.compile" in message for message in messages)
    assert any("TileLang JIT phase failed: cache.compile" in message for message in messages)
    assert any("cache_diag_kernel" in message and "musa" in message for message in messages)


@pytest.fixture(scope="module")
def _musa_visualizer_kernel(tmp_path_factory):
    from tilelang.tools.pass_visualizer import build_module, kernel_to_tir, load_user_module
    from tilelang.tools.pass_visualizer.viewer import build_pass_data

    source = '''import tilelang
import tilelang.language as T

@tilelang.jit(out_idx=[-1])
def gemm_relu(M, N, K, block_M, block_N, block_K):
    @T.prim_func
    def main(A: T.Tensor((M, K), T.float16),
             B: T.Tensor((K, N), T.float16),
             bias: T.Tensor((N,), T.float16),
             C: T.Tensor((M, N), T.float16)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            a = T.alloc_shared((block_M, block_K), T.float16)
            b = T.alloc_shared((block_K, block_N), T.float16)
            acc = T.alloc_fragment((block_M, block_N), T.float32)
            T.clear(acc)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                T.copy(A[by * block_M, k * block_K], a)
                T.copy(B[k * block_K, bx * block_N], b)
                T.gemm(a, b, acc)
            for i, j in T.Parallel(block_M, block_N):
                acc[i, j] = T.max(acc[i, j] + bias[bx * block_N + j], 0)
            T.copy(acc, C[by * block_M, bx * block_N])
    return main
'''
    path = tmp_path_factory.mktemp("musa-visualizer") / "gemm_relu.py"
    path.write_text(source)
    kwargs = dict(M=128, N=128, K=128, block_M=64, block_N=64, block_K=32)
    module = load_user_module(str(path))
    func = kernel_to_tir(module.gemm_relu, **kwargs)
    mod, target = build_module(func, target="musa")
    name, stages = build_pass_data(str(path), None, "musa", kwargs, source)
    return mod, target, name, stages


@tilelang.testing.requires_musa
def test_visualizer_observes_actual_musa_passes(_musa_visualizer_kernel):
    _, target, _, stages = _musa_visualizer_kernel
    assert target.kind.name == "musa"
    # Current visualizer observes real passes instead of a duplicated pass list.
    names = [stage["name"].split("] ", 1)[-1] for stage in stages[2:]]
    assert "BindTarget" in names
    assert "LowerFastDivmod" in names
    assert "LayoutInference" in names
    assert "LowerTileOp" in names
    assert "LowerL2Persistent" in names
    assert names.index("LayoutInference") < names.index("LowerTileOp")
    assert names.index("LowerTileOp") < names.index("LowerL2Persistent")
    assert "LowerBlackwell2SM" not in names


@tilelang.testing.requires_musa
def test_visualizer_renders_sblock_and_tileop_fields(_musa_visualizer_kernel, capsys):
    from tilelang.tools.pass_visualizer import inspect_structure

    mod, _, _, _ = _musa_visualizer_kernel
    inspect_structure(mod)
    output = capsys.readouterr().out
    assert "PrimFunc" in output
    assert "SBlock" in output
    assert "T.gemm" in output
    assert "a_region" in output


@tilelang.testing.requires_musa
def test_visualizer_capture_structure_returns_lines(_musa_visualizer_kernel):
    from tilelang.tools.pass_visualizer import capture_structure

    mod, _, _, _ = _musa_visualizer_kernel
    lines = capture_structure(mod)
    assert isinstance(lines, list) and lines
    assert any("PrimFunc" in line for line in lines)


@tilelang.testing.requires_musa
def test_visualizer_emits_musa_html_and_text(_musa_visualizer_kernel):
    from tilelang.tools.pass_visualizer.viewer import emit_html, emit_txt

    _, _, name, stages = _musa_visualizer_kernel
    assert name == "gemm_relu"
    assert len(stages) >= 3
    assert all({"name", "flag", "rows"} <= stage.keys() for stage in stages)
    assert {"source", "input"} <= {stage["flag"] for stage in stages}
    html = emit_html(name, stages)
    assert "Pass browser" in html and "gemm_relu" in html
    assert "LowerFastDivmod" in html
    assert "LowerBlackwell2SM" not in html
    text = emit_txt(name, stages)
    assert "kernel: gemm_relu" in text
    assert "T.gemm" in text
    # Lowered operator names differ across dialects; inspect the real pass event.
    tile_stage = next(stage for stage in stages if stage["name"].endswith("] LowerTileOp"))
    assert tile_stage["flag"] == "changed"
    assert any(row["t"] != "equal" for row in tile_stage["rows"])
