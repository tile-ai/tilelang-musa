"""Run common/MP31 pytest batches with isolated devices and native JUnit reports."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from functools import partial
import json
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

STOP = threading.Event()
ACTIVE = set()
PATHS = ("testing/musa/common", "testing/musa/mp31")
COMPILE_FILE = "testing/musa/mp31/sqmma/test_mp31_sqmma.py"


# Loaded only for collection; execution/reporting uses ordinary pytest.
def pytest_sessionstart(session):
    if os.environ.get("MUSA_CI_VERIFY_PACKAGE") == "1":
        import tilelang
        import torch
        import torch_musa  # noqa: F401
        import tvm_ffi

        paths = [Path(tilelang.__file__).resolve(), Path(tilelang._LIB._name).resolve(), Path(tvm_ffi.__file__).resolve()]
        assert all(Path(sys.prefix).resolve() in path.parents for path in paths), paths
        assert torch.musa.device_count() == int(os.environ["MUSA_CI_DEVICE_COUNT"])
        print(f"CI Python: {sys.executable}; installed libraries: {paths}", flush=True)


def pytest_collection_modifyitems(config, items):
    if destination := os.environ.get("MUSA_CI_MANIFEST"):
        manifest, files = [], {}
        for item in items:
            file = item.nodeid.split("::")[0]
            if file not in files:
                files[file] = bool(
                    re.search(r"device_count\s*\(|set_device\s*\(\s*[1-9]|world_size|num_local_ranks|musa:[1-9]", item.path.read_text())
                )
            parts = Path(file).parts
            phase = "multi" if "distributed" in parts or files[file] or item.get_closest_marker("musa_ci_multigpu") else "single"
            if "benchmark" in parts or item.get_closest_marker("perf"):
                phase = "perf"
            if phase == "single" and file == COMPILE_FILE:
                phase = "compile"
            manifest.append(dict(nodeid=item.nodeid, file=file, phase=phase))
        Path(destination).write_text(json.dumps(manifest, indent=2))


def cancel(signum=None, frame=None):
    STOP.set()
    for process in list(ACTIVE):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)


def command(arguments, env, args, label, deadline):
    log = args.report_dir / f"{label}.log"
    remaining = deadline - time.monotonic()
    if STOP.is_set() or remaining <= 0:
        log.write_text("CI cancelled or execution budget exceeded\n")
        return 1
    with log.open("w") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "pytest", *arguments],
            cwd=args.test_root,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        ACTIVE.add(process)
        try:
            if STOP.is_set():
                cancel()
            return process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            print(f"{label}: CI execution budget exceeded", flush=True)
            cancel()
            return 1
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=5)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
            ACTIVE.discard(process)


def environment(args, label, devices, compile_phase=False):
    work = args.report_dir.parent / ".ci-work" / label
    (work / "tmp").mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        PYTHONPATH=str(Path(__file__).resolve().parent),
        PYTHONUNBUFFERED="1",
        MUSA_VISIBLE_DEVICES=",".join(devices),
        MUSA_CI_DEVICE_COUNT=str(len(devices)),
        TILELANG_CACHE_DIR=str(work / "tilelang-cache"),
        TORCH_EXTENSIONS_DIR=str(work / "torch-extensions"),
        XDG_CACHE_HOME=str(work / "cache"),
        TMPDIR=str(work / "tmp"),
    )
    env.pop("MUSA_CI_MANIFEST", None)
    if compile_phase:
        env.update({key: "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TVM_NUM_THREADS")})
    return env


def run_batch(pair, slots, phase, args, deadline):
    number, items = pair
    devices = slots.get()
    label = f"{phase}-{number:04d}"
    report = args.report_dir / f"{label}.xml"
    try:
        env = environment(args, label, devices, phase == "compile")
        code = command(
            [
                *(item["nodeid"] for item in items),
                "--run-perf",
                "-vv",
                "--tb=short",
                f"--junitxml={report}",
                f"--timeout={args.case_timeout}",
                "--timeout-method=thread",
                "-o",
                f"cache_dir={env['XDG_CACHE_HOME']}/pytest",
            ],
            env,
            args,
            label,
            deadline,
        )
        try:
            cases = ET.parse(report).findall(".//testcase")
        except (OSError, ET.ParseError):
            cases = []
        failures = any(case.find(kind) is not None for case in cases for kind in ("failure", "error"))
        skipped = bool(cases) and all(case.find("skipped") is not None for case in cases)
        valid_exit = code == 0 or code == 1 and failures or code == 5 and skipped
        if len(cases) != len(items) or not valid_exit:
            print(f"{label}: incomplete/invalid pytest run (exit={code}, reported={len(cases)}/{len(items)}); see {label}.log", flush=True)
            cancel()
            return 1
        print(f"{label}: devices={devices}, cases={len(cases)}, exit={code}", flush=True)
        return int(failures)
    except Exception:
        cancel()
        raise
    finally:
        slots.put(devices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--case-timeout", type=float, default=600)
    parser.add_argument("--budget", type=float, default=27000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--compile-workers-per-gpu", type=int, default=4)
    args = parser.parse_args()
    devices = [device.strip() for device in args.devices.split(",")]
    if len(devices) < 2 or len(set(devices)) != len(devices) or not all(devices):
        parser.error("at least two distinct allocated GPUs are required")
    if args.batch_size < 1 or not 1 <= args.compile_workers_per_gpu <= 4:
        parser.error("positive batch size and --compile-workers-per-gpu between 1 and 4 are required")
    args.test_root, args.report_dir = args.test_root.resolve(), args.report_dir.resolve()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, cancel)
    deadline = time.monotonic() + args.budget
    env = environment(args, "collect", devices)
    manifest_path = args.report_dir / "collection.json"
    env["MUSA_CI_MANIFEST"] = str(manifest_path)
    if command([*PATHS, "--collect-only", "--run-perf", "-q", "-p", "run_tests"], env, args, "collect", deadline):
        raise RuntimeError("Collection failed; see collect.log")
    manifest = json.loads(manifest_path.read_text())
    if not manifest or len({item["nodeid"] for item in manifest}) != len(manifest):
        raise RuntimeError("Collection is empty or contains duplicate cases")
    failed = False
    print(f"Collected {len(manifest)} common/MP31 cases", flush=True)
    for phase in ("compile", "single", "multi", "perf"):
        if STOP.is_set():
            break
        groups = {}
        for item in manifest:
            if item["phase"] == phase:
                groups.setdefault(item["file"], []).append(item)
        batches = []
        for items in sorted(groups.values(), key=len, reverse=True):
            size = min(args.batch_size, 32) if phase == "compile" else args.batch_size if phase == "single" else len(items)
            batches.extend(items[start : start + size] for start in range(0, len(items), size))
        slots = queue.Queue()
        for slot in (
            [[device] for device in devices] * (args.compile_workers_per_gpu if phase == "compile" else 1)
            if phase in ("compile", "single")
            else [devices]
        ):
            slots.put(slot)
        print(f"Starting {phase}: {len(batches)} batches, {slots.qsize()} workers", flush=True)
        with ThreadPoolExecutor(max_workers=slots.qsize()) as pool:
            results = list(pool.map(partial(run_batch, slots=slots, phase=phase, args=args, deadline=deadline), enumerate(batches)))
        failed |= any(results)
    passed = any(
        case.find("skipped") is None and case.find("failure") is None and case.find("error") is None
        for path in args.report_dir.glob("*.xml")
        for case in ET.parse(path).findall(".//testcase")
    )
    return int(failed or STOP.is_set() or not passed)


if __name__ == "__main__":
    sys.exit(main())
