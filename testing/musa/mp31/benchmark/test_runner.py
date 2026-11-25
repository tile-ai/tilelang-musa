"""CPU checks for benchmark ownership, source identities and per-case reporting."""

import ast
from collections import Counter
from pathlib import Path
import subprocess
import sys

import pytest

from testing.musa.mp31.benchmark import runner


ROOT = Path(__file__).resolve().parents[4]
BENCHMARK = Path(__file__).resolve().parent


def test_migrated_operator_cases_are_not_collected_from_legacy_roots():
    for name in ("dsa", "flash_attention", "linear_attention", "mhc", "moe", "nsa", "gemv", "mate", "convolution"):
        assert not (BENCHMARK.parent / name).exists()


def test_benchmark_categories_have_real_operator_tests():
    for name in ("quantization", "moe", "mhc", "sparse_attention", "gdn"):
        tree = ast.parse((BENCHMARK / f"test_{name}.py").read_text())
        assert any(isinstance(node, ast.FunctionDef) and node.name.startswith("test_") for node in tree.body)


def test_legacy_category_roots_have_no_duplicate_operator_sources():
    for name in ("business", "performance", "mate", "sglang"):
        path = ROOT / "benchmark" / name
        assert not path.exists() or not list(path.rglob("*.py"))


def test_sglang_adapters_have_a_dedicated_home():
    home = BENCHMARK / "_attention"
    assert (home / "sglang_v1.py").is_file()
    # Frozen v2 is MP42-register-dependent and was CI-broken. Do not add an
    # unsupported placeholder merely to preserve an obsolete path assertion.
    assert (home / "sgl_sparse_mla.py").is_file()
    assert (home / "sgl_sparse_attention.py").is_file()


def test_quantization_common_import_is_backend_owned():
    import tilelang.language as T
    from testing.musa.mp31.benchmark._tilekernels.quant import common

    assert common.get_best_vectorize_size(T.float16) == 8
    assert common.get_best_vectorize_size(T.float32) == 4
    path = BENCHMARK / "_tilekernels" / "quant" / "common.py"
    tree = ast.parse(path.read_text())
    imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any(node.module and node.module.startswith(("tilelang.cuda", "tilelang.rocm", "tilelang.layout")) for node in imports)
    # Current helpers have fixed MUSA packet widths; importing a removed
    # determine_target/warp helper is not needed to reproduce the old policy.
    assert any(isinstance(node, ast.FunctionDef) and node.name == "get_best_vectorize_size" for node in tree.body)


def test_catalog_preserves_all_frozen_runner_identities():
    cases = runner.load_cases()
    assert Counter(case["source"] for case in cases) == {"mate": 265, "modelops": 5, "tilekernels": 15}
    assert len({(case["source"], case["name"]) for case in cases}) == 285
    assert len({case["source_uid"] for case in cases}) == 285
    functions = {}
    for case in cases:
        path, node = case["nodeid"].split("::")
        path = ROOT / path
        assert path.is_file() and path.parent == BENCHMARK
        if path not in functions:
            functions[path] = {node.name for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)}
        assert node.split("[", 1)[0] in functions[path]


def test_runner_listing_is_import_safe():
    # Listing must work even when neither Torch nor TileLang can be imported.
    script = """
import runpy, sys
class NoDevicePackages:
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'tilelang', 'torch'}:
            raise RuntimeError('listing imported a device package: ' + name)
sys.meta_path.insert(0, NoDevicePackages())
sys.argv = ['runner.py', '--source', 'modelops', '--list']
runpy.run_path(RUNNER, run_name='__main__')
""".replace("RUNNER", repr(str(BENCHMARK / "runner.py")))
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert len(result.stdout.splitlines()) == 5
    assert all(line.startswith("modelops::") for line in result.stdout.splitlines())


def test_runner_case_selection_and_unknown_errors():
    case = runner.load_cases()[0]
    qualified = f"{case['source']}::{case['name']}"
    assert runner.select_cases(names=[qualified]) == [case]
    assert runner.select_cases(case["source"], [case["name"], qualified]) == [case]
    with pytest.raises(ValueError, match="unknown benchmark case"):
        runner.select_cases("modelops", ["not-a-case"])
    with pytest.raises(ValueError, match="unknown benchmark source"):
        runner.select_cases("mp22")


def test_collection_only_summary_does_not_reject_collected_tests(pytestconfig, monkeypatch):
    from types import SimpleNamespace

    plugin = next(
        plugin
        for plugin in pytestconfig.pluginmanager.get_plugins()
        if Path(getattr(plugin, "__file__", "")).resolve() == ROOT / "testing" / "conftest.py"
    )
    messages = []

    def unexpected_exit(*args, **kwargs):
        raise AssertionError("collection-only summary must not exit because no tests ran")

    monkeypatch.setattr(pytest, "exit", unexpected_exit)
    reporter = SimpleNamespace(stats={}, write_sep=lambda *args: messages.append(args))
    config = SimpleNamespace(option=SimpleNamespace(collectonly=True))
    plugin.pytest_terminal_summary(reporter, 0, config)
    assert messages == []


@pytest.mark.parametrize("code", [0, 1, 2, 5])
def test_runner_forwards_nodeids_report_options_and_exit_status(monkeypatch, code):
    case = runner.load_cases()[0]
    seen = []

    def invoke(arguments):
        seen.append(arguments)
        return code

    monkeypatch.setattr(pytest, "main", invoke)
    assert runner.main(["--cases", f"{case['source']}::{case['name']}", "--", "--junitxml=result.xml"]) == code
    assert seen == [[case["nodeid"], "--junitxml=result.xml"]]
