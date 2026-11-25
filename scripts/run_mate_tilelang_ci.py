#!/usr/bin/env python3
"""Run the TileLang-backed portion of a pinned MATE checkout.

MATE remains the owner of these tests. TileLang CI only checks that the
current TileLang build continues to satisfy MATE's TileLang backend contract.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

_TORCH_MUSA_COMPAT = """\
\"\"\"Small compatibility aliases for the Torch MUSA API used by MATE.\"\"\"

from types import SimpleNamespace

import torch


if not hasattr(torch.backends, \"musa\"):
    import torch_musa  # noqa: F401  # registers torch.backends.mudnn

    mudnn = getattr(torch.backends, \"mudnn\", None)
    if mudnn is not None and hasattr(mudnn, \"allow_tf32\"):
        class _Matmul:
            @property
            def allow_tf32(self):
                return mudnn.allow_tf32

            @allow_tf32.setter
            def allow_tf32(self, value):
                mudnn.allow_tf32 = value

        torch.backends.musa = SimpleNamespace(matmul=_Matmul())
"""


_PARAMETER_SELECTOR = r'''\
"""Fail-closed parameter selection for compiler-focused MATE coverage."""

from __future__ import annotations

import json
import os

import pytest


def _freeze(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_freeze(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _freeze(item) for key, item in value.items()}
    return repr(value)


def _key(value):
    return json.dumps(_freeze(value), sort_keys=True, separators=(",", ":"))


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    raw = os.environ.get("MATE_TILELANG_SELECTOR_CONFIG")
    if not raw:
        return
    selector = json.loads(raw)
    ignored = set(selector.get("ignore_params", []))
    required = set(selector.get("required_params", []))
    excluded = {
        name: {_key(value) for value in values}
        for name, values in selector.get("exclude", {}).items()
    }
    allowed = required | ignored
    selected = []
    deselected = []
    signatures = set()
    parameter_names = set()

    for item in items:
        callspec = getattr(item, "callspec", None)
        if callspec is None:
            selected.append(item)
            continue
        params = callspec.params
        parameter_names.update(params)
        missing = required - set(params)
        if missing:
            raise pytest.UsageError("MATE selector is missing parameters: " + ", ".join(sorted(missing)))
        unknown = set(params) - allowed
        if unknown:
            raise pytest.UsageError(
                "MATE selector has unreviewed parameters: "
                + ", ".join(sorted(unknown))
            )
        if any(
            name in params and _key(params[name]) in values
            for name, values in excluded.items()
        ):
            deselected.append(item)
            continue
        signature = _key(
            [item.originalname, {name: params[name] for name in params if name not in ignored}]
        )
        if signature in signatures:
            deselected.append(item)
            continue
        signatures.add(signature)
        selected.append(item)

    expected = selector.get("expected_selected")
    if expected is not None and len(selected) != expected:
        raise pytest.UsageError(
            f"MATE selector expected {expected} cases, selected {len(selected)} "
            f"(parameters: {sorted(parameter_names)})"
        )
    config.hook.pytest_deselected(items=deselected)
    items[:] = selected
    print(
        f"[MATE-TILELANG] selected {len(selected)} cases, "
        f"deselected {len(deselected)} cases",
        flush=True,
    )
'''


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mate-root", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(".ci/mate_tilelang_tests.json"),
    )
    parser.add_argument("--report-dir", type=Path, default=Path("ci-reports/mate-tilelang"))
    return parser.parse_args()


def _run(command: list[str], *, cwd: Path, env: dict[str, str]) -> int:
    print("[MATE-TILELANG]", " ".join(command), flush=True)
    return subprocess.run(command, cwd=cwd, env=env, check=False).returncode


def main() -> int:
    args = _parse_args()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mate_root = args.mate_root.resolve()
    if not (mate_root / "tests").is_dir():
        raise SystemExit(f"MATE checkout has no tests directory: {mate_root}")

    expected_ref = manifest["ref"]
    actual_ref = subprocess.check_output(["git", "-C", str(mate_root), "rev-parse", "HEAD"], text=True).strip()
    if actual_ref != expected_ref:
        raise SystemExit(f"MATE checkout mismatch: expected {expected_ref}, got {actual_ref}")

    checkout_status = subprocess.check_output(
        ["git", "-C", str(mate_root), "status", "--porcelain", "--untracked-files=normal"],
        text=True,
    )
    if checkout_status.strip():
        raise SystemExit("MATE checkout must be clean; no tests were run:\n" + checkout_status)

    tilelang_probe = "import tilelang; print('tilelang', tilelang.__version__, tilelang.__file__)"
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    compat_dir = report_dir / "_sitecustomize"
    compat_dir.mkdir(parents=True, exist_ok=True)
    (compat_dir / "sitecustomize.py").write_text(_TORCH_MUSA_COMPAT, encoding="utf-8")
    selector_dir = report_dir / "_selector"
    selector_dir.mkdir(parents=True, exist_ok=True)
    (selector_dir / "_mate_parameter_selector.py").write_text(_PARAMETER_SELECTOR, encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(compat_dir), str(selector_dir), str(mate_root), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    probe_status = _run([sys.executable, "-c", tilelang_probe], cwd=mate_root, env=env)
    if probe_status:
        return probe_status

    failures: list[str] = []
    for index, test in enumerate(manifest["tests"], start=1):
        test_path = test["path"]
        command = [
            sys.executable,
            "-m",
            "pytest",
            test_path,
            "-vv",
            "-s",
            "--tb=short",
            "--durations=20",
            f"--timeout={test.get('timeout_seconds', 180)}",
            "--timeout-method=thread",
            f"--junitxml={report_dir / f'{index:02d}-{Path(test_path).stem}.xml'}",
        ]
        if test.get("k"):
            command.extend(["-k", test["k"]])
        selector = test.get("selector")
        if selector:
            env["MATE_TILELANG_SELECTOR_CONFIG"] = json.dumps(selector)
            command.extend(["-p", "_mate_parameter_selector"])
        else:
            env.pop("MATE_TILELANG_SELECTOR_CONFIG", None)
        status = _run(command, cwd=mate_root, env=env)
        if status:
            failures.append(test_path)

    if failures:
        print("[MATE-TILELANG] failed tests:", ", ".join(failures))
        return 1
    print(f"[MATE-TILELANG] passed {len(manifest['tests'])} test files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
