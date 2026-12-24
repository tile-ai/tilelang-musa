"""Regression tests for MTRTC driver smem caching, temp paths, and host expr emission."""

from __future__ import annotations

import ctypes
import gc
import importlib.util
import math
import os.path as osp
import sys
import tempfile
import types
import warnings
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
MTRTC_DIR = REPO_ROOT / "tilelang" / "musa" / "adapter" / "mtrtc"


def _load_driver_module():
    try:
        from tilelang.musa.adapter.mtrtc import driver

        return driver
    except (ImportError, AssertionError, RuntimeError, OSError):
        cached = sys.modules.get("_test_mtrtc_driver")
        if cached is not None:
            return cached
        spec = importlib.util.spec_from_file_location("_test_mtrtc_driver", MTRTC_DIR / "driver.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module


class _FakeMusaLib:
    """Minimal libmusa.so test double enforcing per-function dynamic smem limits."""

    DEFAULT_LIMIT = 49152
    MUSA_ERROR_INVALID_VALUE = 1

    def __init__(self, func_addrs: dict[bytes, int] | None = None):
        self._func_addrs = func_addrs or {b"kernel": 0x1000}
        self._module_funcs: dict[int, set[int]] = {}
        self.active_limits: dict[int, int] = {}
        self.set_attr_calls: list[tuple[int, int]] = []
        self.fail_next_set_attr = False
        self.unloaded: list[int] = []
        self.launches: list[tuple[int, int]] = []

    def muGetErrorName(self, code, out_ptr):
        out_ptr._obj.value = b"MUSA_ERROR_INVALID_VALUE"
        return 0

    def muGetErrorString(self, code, out_ptr):
        out_ptr._obj.value = b"invalid argument"
        return 0

    def muCtxGetCurrent(self, out_ptr):
        out_ptr._obj.value = 0xCAFE
        return 0

    def muModuleGetFunction(self, out_ptr, module, name):
        addr = self._func_addrs[name]
        out_ptr._obj.value = addr
        self._module_funcs.setdefault(int(module.value), set()).add(addr)
        self.active_limits.setdefault(addr, self.DEFAULT_LIMIT)
        return 0

    def muModuleUnload(self, module):
        mod = int(module.value)
        self.unloaded.append(mod)
        # Simulate driver freeing the module and resetting all its function slots.
        for addr in self._module_funcs.pop(mod, ()):
            self.active_limits.pop(addr, None)
        return 0

    def muFuncSetAttribute(self, func, attr, value):
        fn = int(func.value)
        self.set_attr_calls.append((fn, int(value)))
        if self.fail_next_set_attr:
            self.fail_next_set_attr = False
            return self.MUSA_ERROR_INVALID_VALUE
        self.active_limits[fn] = int(value)
        return 0

    def muLaunchKernel(self, func, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
        fn = int(func.value)
        limit = self.active_limits.get(fn, self.DEFAULT_LIMIT)
        if int(smem) > limit:
            return self.MUSA_ERROR_INVALID_VALUE
        self.launches.append((fn, int(smem)))
        return 0


def test_smem_attribute_tracks_max_without_downgrading():
    driver_mod = _load_driver_module()
    driver = driver_mod._MusaDriver()
    fake = _FakeMusaLib()
    driver._lib = fake

    fn = driver.get_function(0x10, "kernel")
    driver.launch(fn, (1, 1, 1), (128, 1, 1), 65536, [], [], 0)
    driver.launch(fn, (1, 1, 1), (128, 1, 1), 32768, [], [], 0)
    driver.launch(fn, (1, 1, 1), (128, 1, 1), 65536, [], [], 0)
    driver.launch(fn, (1, 1, 1), (128, 1, 1), 98304, [], [], 0)
    driver.launch(fn, (1, 1, 1), (128, 1, 1), 49152, [], [], 0)

    # Only monotonically increasing limits trigger muFuncSetAttribute.
    assert fake.set_attr_calls == [(fn, 65536), (fn, 98304)]
    assert fake.active_limits[fn] == 98304
    assert fake.launches == [(fn, 65536), (fn, 32768), (fn, 65536), (fn, 98304), (fn, 49152)]

    # A failed muFuncSetAttribute must not poison the cached high-water mark.
    fake.fail_next_set_attr = True
    with pytest.raises(driver_mod.MusaDriverError):
        driver.ensure_max_dynamic_shared_memory(fn, 131072)
    assert driver._smem_limits[fn] == 98304
    driver.ensure_max_dynamic_shared_memory(fn, 131072)
    assert driver._smem_limits[fn] == 131072


def test_unload_module_evicts_cached_smem_limits_for_reused_handles():
    driver_mod = _load_driver_module()
    driver = driver_mod._MusaDriver()
    fake = _FakeMusaLib(func_addrs={b"kernel_a": 0x2000, b"kernel_b": 0x2008})
    driver._lib = fake

    fn_a = driver.get_function(0x101, "kernel_a")
    assert driver.get_function(0x101, "kernel_a") == fn_a
    fn_b = driver.get_function(0x101, "kernel_b")
    driver.launch(fn_a, (1, 1, 1), (128, 1, 1), 65536, [], [], 0)
    driver.launch(fn_b, (1, 1, 1), (128, 1, 1), 81920, [], [], 0)
    assert {fn_a, fn_b} <= set(driver._smem_limits)

    driver.unload_module(0x101)
    assert fake.unloaded == [0x101]
    assert fn_a not in driver._smem_limits and fn_b not in driver._smem_limits
    assert 0x101 not in driver._module_functions

    # New module reuses the exact same MUfunction addresses with default 48 KiB limits.
    fn_a2 = driver.get_function(0x102, "kernel_a")
    fn_b2 = driver.get_function(0x102, "kernel_b")
    assert (fn_a2, fn_b2) == (fn_a, fn_b)
    driver.launch(fn_a2, (1, 1, 1), (128, 1, 1), 65536, [], [], 0)
    driver.launch(fn_b2, (1, 1, 1), (128, 1, 1), 81920, [], [], 0)
    assert fake.set_attr_calls == [(0x2000, 65536), (0x2008, 81920), (0x2000, 65536), (0x2008, 81920)]


def _import_or_shim_mtrtc_submodules(monkeypatch):
    """Return ``(tirx, MTRTCLibraryGenerator, _PythonHostLauncher, libgen_mod)``.

    Uses the real TVM/TileLang imports when installed, and falls back to
    in-memory module shims when running on CPU-only hosts without a built TVM
    extension so the pure-Python logic in ``libgen.py`` and ``wrapper.py`` is
    still exercised directly.
    """
    try:
        from tvm import tirx

        from tilelang.musa.adapter.mtrtc import libgen as libgen_mod
        from tilelang.musa.adapter.mtrtc.wrapper import _PythonHostLauncher

        return tirx, libgen_mod.MTRTCLibraryGenerator, _PythonHostLauncher, libgen_mod
    except (ImportError, AssertionError, RuntimeError, OSError):
        pass

    driver_mod = _load_driver_module()

    class _Var:
        def __init__(self, name, dtype="int32"):
            self.name = name
            self.dtype = dtype

    class _IntImm:
        def __init__(self, dtype, value):
            self.dtype = dtype
            self.value = value

    class _FloatImm:
        def __init__(self, dtype, value):
            self.dtype = dtype
            self.value = value

    class _StringImm:
        def __init__(self, value):
            self.value = value

    class _Cast:
        def __init__(self, dtype, value):
            self.dtype = dtype
            self.value = value

    tirx = types.SimpleNamespace(
        Var=_Var,
        IntImm=_IntImm,
        FloatImm=_FloatImm,
        StringImm=_StringImm,
        Cast=_Cast,
        Select=type("Select", (), {}),
        Not=type("Not", (), {}),
        Div=type("Div", (), {}),
        Mod=type("Mod", (), {}),
        Add=type("Add", (), {}),
        Sub=type("Sub", (), {}),
        Mul=type("Mul", (), {}),
        FloorDiv=type("FloorDiv", (), {}),
        FloorMod=type("FloorMod", (), {}),
        EQ=type("EQ", (), {}),
        NE=type("NE", (), {}),
        LT=type("LT", (), {}),
        LE=type("LE", (), {}),
        GT=type("GT", (), {}),
        GE=type("GE", (), {}),
        And=type("And", (), {}),
        Or=type("Or", (), {}),
        Min=type("Min", (), {}),
        Max=type("Max", (), {}),
        Call=type("Call", (), {}),
    )
    tvm_mod = types.ModuleType("tvm")
    tvm_mod.tirx = tirx
    tvm_target_mod = types.ModuleType("tvm.target")
    tvm_target_mod.Target = object

    class _BaseLibGen:
        def __init__(self, target, verbose=False):
            self.target = target
            self.verbose = verbose
            self.lib_code = None
            self.pass_configs = None
            self.compile_flags = None

    class _PassConfigKey:
        TL_ENABLE_FAST_MATH = "tl.enable_fast_math"
        TL_DEVICE_COMPILE_FLAGS = "tl.device_compile_flags"

    class _DummyHostLauncher:
        def __init__(self, wrapper):
            pass

    pkg_stub = types.ModuleType("tilelang.musa.adapter.mtrtc")
    pkg_stub.__path__ = [str(MTRTC_DIR)]

    stubs = {
        "tvm": tvm_mod,
        "tvm.target": tvm_target_mod,
        "tilelang": types.ModuleType("tilelang"),
        "tilelang.env": types.SimpleNamespace(TILELANG_TEMPLATE_PATH="/tmp/tl_templates"),
        "tilelang.transform": types.SimpleNamespace(PassConfigKey=_PassConfigKey),
        "tilelang.jit": types.ModuleType("tilelang.jit"),
        "tilelang.jit.adapter": types.ModuleType("tilelang.jit.adapter"),
        "tilelang.jit.adapter.libgen": types.SimpleNamespace(LibraryGenerator=_BaseLibGen),
        "tilelang.musa": types.ModuleType("tilelang.musa"),
        "tilelang.musa.mtrtc": types.SimpleNamespace(compile_musa=None),
        "tilelang.musa.compiler": types.SimpleNamespace(get_musa_home=lambda: None),
        "tilelang.musa.target": types.SimpleNamespace(normalize_musa_target=lambda t: types.SimpleNamespace(attrs={"arch": "mp_31"})),
        "tilelang.musa.adapter": types.ModuleType("tilelang.musa.adapter"),
        "tilelang.musa.adapter.wrapper": types.SimpleNamespace(
            MUSAWrapper=object,
            _HostLauncher=_DummyHostLauncher,
        ),
        "tilelang.musa.adapter.mtrtc": pkg_stub,
        "tilelang.musa.adapter.mtrtc.driver": driver_mod,
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    def _exec(mod_name: str, path: Path):
        spec = importlib.util.spec_from_file_location(mod_name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, mod_name, module)
        spec.loader.exec_module(module)
        return module

    libgen_mod = _exec("tilelang.musa.adapter.mtrtc.libgen", MTRTC_DIR / "libgen.py")
    wrapper_mod = _exec("tilelang.musa.adapter.mtrtc.wrapper", MTRTC_DIR / "wrapper.py")
    return tirx, libgen_mod.MTRTCLibraryGenerator, wrapper_mod._PythonHostLauncher, libgen_mod


def test_mtrtc_libgen_preserves_dot_mu_in_tmpdir_and_closes_src_file(tmp_path: Path, monkeypatch):
    _, libgen_cls, _, libgen_mod = _import_or_shim_mtrtc_submodules(monkeypatch)

    dot_mu_tmpdir = tmp_path / "tilelang.musa"
    dot_mu_tmpdir.mkdir()
    monkeypatch.setenv("TMPDIR", str(dot_mu_tmpdir))
    monkeypatch.setattr(tempfile, "tempdir", str(dot_mu_tmpdir))
    monkeypatch.setattr(
        libgen_mod,
        "normalize_musa_target",
        lambda _target: types.SimpleNamespace(attrs={"arch": "mp_31"}),
    )

    # A failing compile must not leave orphaned temp files in TMPDIR.
    def _fail_compile(*_args, **_kwargs):
        raise RuntimeError("compile failed")

    monkeypatch.setattr(libgen_mod, "compile_musa", _fail_compile)
    failing = libgen_cls(target="musa")
    failing.lib_code = 'extern "C" __global__ void bad() {}\n'
    failing.update_host_func("def call(kernels, stream=0):\n    pass\n")
    with pytest.raises(RuntimeError, match="compile failed"):
        failing.compile_lib()
    assert list(dot_mu_tmpdir.iterdir()) == []

    monkeypatch.setattr(
        libgen_mod,
        "compile_musa",
        lambda *_args, **_kwargs: types.SimpleNamespace(fatbin=b"FATBIN", lowered_names={"k": "k"}),
    )

    gen = libgen_cls(target="musa")
    gen.lib_code = 'extern "C" __global__ void k() {}\n'
    gen.update_host_func("def call(kernels, stream=0):\n    pass\n")

    # Flush unrelated cyclic garbage before recording ResourceWarnings.
    gc.collect()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        gen.compile_lib()
        gc.collect()

    assert Path(gen.srcpath).parent == dot_mu_tmpdir
    assert Path(gen.libpath).parent == dot_mu_tmpdir
    assert Path(gen.pypath).parent == dot_mu_tmpdir
    assert gen.pypath == osp.splitext(gen.libpath)[0] + ".py"
    assert Path(gen.srcpath).read_text() == gen.lib_code
    assert Path(gen.libpath).read_bytes() == b"FATBIN"
    assert Path(gen.pypath).read_text() == gen.host_func
    leaked = [
        w for w in caught if issubclass(w.category, ResourceWarning) and (gen.srcpath in str(w.message) or "libgen.py" in str(w.filename))
    ]
    assert leaked == []


def test_mtrtc_wrapper_expr_casts_and_float_imms(monkeypatch):
    tirx, _, launcher_cls, _ = _import_or_shim_mtrtc_submodules(monkeypatch)

    launcher = object.__new__(launcher_cls)
    launcher.pointer_names = set()
    launcher.descriptor_names = set()
    var = tirx.Var("scale", "float32")
    addr_var = tirx.Var("addr", "uint64")
    launcher.name = lambda node: "arg_0"

    int32_code = launcher.expr(tirx.Cast("int32", var))
    uint16_code = launcher.expr(tirx.Cast("uint16", var))
    uint64_code = launcher.expr(tirx.Cast("uint64", addr_var))
    bool_code = launcher.expr(tirx.Cast("bool", var))
    handle_code = launcher.expr(tirx.Cast("handle", addr_var))

    assert eval(int32_code, {"ctypes": ctypes, "arg_0": -3.7}) == -3
    assert eval(uint16_code, {"ctypes": ctypes, "arg_0": 65537.9}) == 1
    assert eval(uint64_code, {"ctypes": ctypes, "arg_0": (1 << 63) + 123}) == (1 << 63) + 123
    assert eval(bool_code, {"ctypes": ctypes, "arg_0": 0.0}) is False
    assert eval(bool_code, {"ctypes": ctypes, "arg_0": 2.5}) is True
    assert eval(handle_code, {"ctypes": ctypes, "arg_0": 0}) == 0
    assert eval(handle_code, {"ctypes": ctypes, "arg_0": 0x1234}) == 0x1234

    assert eval(launcher.expr(tirx.IntImm("bool", 1)), {}) in (1, True)
    assert eval(launcher.expr(tirx.FloatImm("float32", 1.5)), {}) == 1.5
    neg_zero = eval(launcher.expr(tirx.FloatImm("float32", -0.0)), {})
    assert neg_zero == 0.0 and math.copysign(1.0, neg_zero) < 0
    pos_inf = eval(launcher.expr(tirx.FloatImm("float32", float("inf"))), {})
    neg_inf = eval(launcher.expr(tirx.FloatImm("float32", float("-inf"))), {})
    nan_val = eval(launcher.expr(tirx.FloatImm("float32", float("nan"))), {})
    assert math.isinf(pos_inf) and pos_inf > 0
    assert math.isinf(neg_inf) and neg_inf < 0
    assert math.isnan(nan_val)
