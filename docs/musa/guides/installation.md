# 安装

TileLang MUSA 采用源码构建安装。安装前请准备好可运行 `torch_musa` 的环境。

## 环境要求

- Linux 环境，推荐使用 x86_64 和 Python 3.10。
- 已安装与 GPU 配套的 MUSA 驱动和 SDK，能够运行 `mcc`。
- 已安装配套的 PyTorch 与 `torch_musa`，`torch.musa.is_available()` 为 True。

MUSA SDK 从[摩尔线程开发者平台](https://developer.mthreads.com/resources/musa-sdk)获取；PyTorch 和 `torch_musa` 的安装参见 [Torch MUSA 安装说明](https://github.com/MooreThreads/torch_musa#installation)。

使用自定义 SDK 路径时设置 `MUSA_HOME`、`MUSA_PATH`，并将 SDK 的工具目录加入 `PATH`。

## 准备源码

从 [TileLang MUSA 公开源码仓库](https://github.com/tile-ai/tilelang-musa)获取需要安装的源码版本，在源码根目录初始化第三方依赖：

```Shell
git submodule sync --recursive
git submodule update --init --recursive
```

TVM 使用 [MooreThreads/tvm_musa](https://github.com/MooreThreads/tvm_musa)，随 TileLang 一起构建。子模块的固定版本由源码记录。

## 安装 MUSA TVM-FFI

以下两种方式任选一种，在后续构建 TileLang 所用的同一个 Python 环境中安装。

### 通过公开软件源安装

从[摩尔线程公开 Python 软件源](https://dl.mthreads.com/repo/api/pypi/pypi/simple)安装 MUSA 版本的 TVM-FFI：

```Shell
python -m pip install 'apache-tvm-ffi==0.1.11.post1' \
  --index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple
```

### 从源码构建安装

使用已初始化的 `3rdparty/tvm/3rdparty/tvm-ffi` 子模块，其公开仓库为 [MooreThreads/tvm-ffi](https://github.com/MooreThreads/tvm-ffi)。在 TileLang 源码根目录执行：

```Shell
python -m pip install --force-reinstall ./3rdparty/tvm/3rdparty/tvm-ffi \
  --index-url https://pypi.org/simple
```

## 安装 TileLang 构建依赖

在后续构建 TileLang 所用的同一个 Python 环境中，安装[运行依赖](../../../requirements.txt)和[构建依赖](../../../requirements-dev.txt)：

```Shell
python -m pip install -r requirements.txt -r requirements-dev.txt \
  --index-url https://pypi.org/simple
```

## 源码构建

以下命令在源码根目录、同一个 Python 环境中执行，启用 MUSA 并关闭其他设备后端。安装前须完成上述依赖安装；Release、Debug 安装命令使用 `--no-deps` 复用已安装的依赖。

### Release 安装

```Shell
python -m pip install -e . -v --no-build-isolation --no-deps \
  -C cmake.build-type=Release \
  -C cmake.define.USE_MUSA=ON \
  -C cmake.define.USE_CUDA=OFF \
  -C cmake.define.USE_ROCM=OFF \
  -C cmake.define.USE_ASCEND=OFF
```

### Debug 安装

```Shell
python -m pip install -e . -v --no-build-isolation --no-deps \
  -C cmake.build-type=Debug \
  -C cmake.define.USE_MUSA=ON \
  -C cmake.define.USE_CUDA=OFF \
  -C cmake.define.USE_ROCM=OFF \
  -C cmake.define.USE_ASCEND=OFF
```

Debug 版本用于开发和排查，性能测试使用 Release 版本。

### 构建 wheel

```Shell
python -m build --wheel --no-isolation \
  -C cmake.build-type=Release \
  -C cmake.define.USE_MUSA=ON \
  -C cmake.define.USE_CUDA=OFF \
  -C cmake.define.USE_ROCM=OFF \
  -C cmake.define.USE_ASCEND=OFF
```

构建结果写入 `dist/`。上述命令使用当前 Python 环境中已安装的构建依赖。

安装生成的 wheel：

```Shell
python -m pip install ./dist/tilelang_musa-*.whl
```

## 安装后检查

```Shell
python - <<'PY'
import torch
import torch_musa
import tilelang
import tvm_ffi

print("torch:", torch.__version__)
print("tilelang:", tilelang.__version__)
print("tvm_ffi:", getattr(tvm_ffi, "__version__", "installed"))
print("musa available:", torch.musa.is_available())
print("device count:", torch.musa.device_count())
assert torch.musa.is_available()
PY
```

检查通过后运行[快速开始](quick_start.md)中的示例。问题排查见[调试诊断](debugging.md)。
