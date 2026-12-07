#!/usr/bin/env bash
# Build and test the MR checkout without importing its source Python package.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
cd "$repo"
reports="$repo/ci-reports"
mkdir -p "$reports"
exec > >(tee -a "$reports/build-and-test.log") 2>&1
printf 'CI_SETUP_START %s\n' "$(date -Iseconds)"
export TMPDIR="$repo/.ci-work/tmp"
mkdir -p "$TMPDIR"
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 UV_OFFLINE=1 UV_NO_INDEX=1
unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL PYTHONPATH TVM_LIBRARY_PATH TVM_IMPORT_PYTHON_PATH

# Each job starts in a fresh container from the pinned dependency image.
# The image venv contains fixed dependencies, never a TileLang installation.
set +u
source /home/user/miniforge/etc/profile.d/conda.sh
conda activate py310
set -u
source /opt/tilelang-ci/venv/bin/activate
export MUSA_CI_PYTHON="$VIRTUAL_ENV/bin/python"
export MUSA_HOME=/usr/local/musa MUSA_PATH=/usr/local/musa USE_MUSA=1
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:$MUSA_HOME/lib:/home/user/miniforge/envs/py310/lib:$MUSA_HOME/lib/stubs:${LD_LIBRARY_PATH:-}"
cp /opt/tilelang-ci/provenance/* "$reports/"
python - <<'PY'
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys

identity = {
    "python": sys.executable,
    "prefix": sys.prefix,
    "mcc": subprocess.check_output(["mcc", "--version"], text=True),
    "packages": {name: metadata.version(name) for name in ("apache-tvm-ffi", "torch", "torch-musa", "numpy")},
}
Path("ci-reports/image-identity.json").write_text(json.dumps(identity, indent=2))
PY
test -f /usr/lib/x86_64-linux-gnu/libmusa.so.1
test -d "$MUSA_HOME/mtgpu/bitcode"
printf 'CI_SETUP_READY %s\n' "$(date -Iseconds)"
python - <<'PY'
import os
import torch
import torch_musa

expected = int(os.environ["GPU_NUM"])
actual = torch.musa.device_count()
assert actual == expected and actual >= 2, f"Expected {expected} allocated MP31 GPUs, found {actual}"
print(f"Allocated MUSA GPUs: {actual} (requested {expected})")
PY

# Set every submodule source before its first fetch, preserving all gitlink SHAs.
git config submodule.3rdparty/tvm.url git@sh-code.mthreads.com:sw/tvm_musa.git
git submodule update --init 3rdparty/tvm
git -C 3rdparty/tvm config submodule.3rdparty/tvm-ffi.url git@sh-code.mthreads.com:sw/tvm-ffi.git
git -C 3rdparty/tvm submodule update --init
ffi=3rdparty/tvm/3rdparty/tvm-ffi
git -C "$ffi" config submodule.3rdparty/dlpack.url git@sh-code.mthreads.com:mirror/github.com/dmlc/dlpack.git
git -C "$ffi" config submodule.3rdparty/libbacktrace.url git@sh-code.mthreads.com:mirror/github.com/ianlancetaylor/libbacktrace.git
git -C "$ffi" submodule update --init --recursive
{
    git rev-parse HEAD
    git submodule status --recursive
    git config --get submodule.3rdparty/tvm.url
    git -C 3rdparty/tvm config --get submodule.3rdparty/tvm-ffi.url
    git -C "$ffi" config --get-regexp '^submodule\..*\.url$'
    python --version
    mcc --version
    python -c 'import os; print({k: os.environ.get(k) for k in ("PIP_NO_INDEX", "PIP_FIND_LINKS", "UV_OFFLINE")})'
} > "$reports/build-identity.txt" 2>&1

# TVM-FFI is preinstalled from the documented MUSA wheel. Source submodules
# are still checked out at gitlink SHAs for the native TileLang/TVM build.
mkdir -p dist
printf 'CI_BUILD_START %s\n' "$(date -Iseconds)"
python -m build --no-isolation --wheel \
    -C cmake.build-type=Release -C cmake.define.USE_ALTERNATIVE_LINKER=OFF \
    -C cmake.define.USE_MUSA=ON -C cmake.define.USE_CUDA=OFF \
    -C cmake.define.USE_ROCM=OFF -C cmake.define.USE_ASCEND=OFF
python -m pip install --no-index --no-deps --force-reinstall dist/tilelang_musa-*.whl
python -m pip check
mkdir -p "$reports/wheels"
cp dist/*.whl "$reports/wheels/"
sha256sum dist/*.whl > "$reports/wheel-SHA256SUMS"
python -m pip freeze > "$reports/python-packages.txt"

# Retain source fixtures and absence checks without shadowing the installed wheel.
stage="$repo/.ci-work/installed-tests"
test ! -e "$stage"
mkdir -p "$stage"
git archive HEAD | tar -x -C "$stage" --anchored --exclude=tilelang
export CPATH="$repo/src${CPATH:+:$CPATH}"
export MUSA_CI_VERIFY_PACKAGE=1
devices=${MUSA_VISIBLE_DEVICES:-}
if [[ -z "$devices" ]]; then
    for ((device=0; device<GPU_NUM; ++device)); do
        devices+="${devices:+,}$device"
    done
fi
printf 'CI_TEST_START %s\n' "$(date -Iseconds)"
python .ci/mp31/run_tests.py --test-root "$stage" --report-dir "$reports" \
    --devices "$devices" --compile-workers-per-gpu "${MUSA_CI_COMPILE_WORKERS_PER_GPU:-1}" \
    --case-timeout 600 --budget 27000
