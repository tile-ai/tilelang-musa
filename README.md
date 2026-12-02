# TileLang MUSA

[Documentation](./docs/musa/index.md) ·
[Installation](./docs/musa/guides/installation.md) ·
[Quick Start](./docs/musa/guides/quick_start.md) ·
[API Reference](./docs/musa/interface/index.md) ·
[Development Guide](./docs/musa/guides/development.md) ·
[Issues](https://github.com/tile-ai/tilelang-musa/issues)

TileLang MUSA adapts [TileLang](https://github.com/tile-ai/tilelang) for Moore Threads GPUs and the MUSA software stack. It lets you write GPU kernels in Python using tiles, parallel loops, explicit memory movement, and pipelining, then compile and run them on MUSA devices.

This source version is based on TileLang **0.1.16**. The Python package is named `tilelang_musa` and is imported as `tilelang`. Use `target="musa"` when compiling kernels, import `torch_musa` to register the PyTorch backend, and create tensors with `device="musa"`.

MUSA-specific interfaces cover memory access, synchronization, layouts, and math operations. MP31-specific interfaces include TME transfers and SQMMA matrix operations; see the [API reference](./docs/musa/interface/index.md) for their supported types, layouts, and synchronization requirements.

## Installation

Prepare a Linux environment with Python 3.10 or newer, a compatible MUSA driver and SDK, and matching PyTorch and `torch_musa` packages. Check that `mcc` is available and `torch.musa.is_available()` returns `True`. See the [installation guide](./docs/musa/guides/installation.md) for SDK and PyTorch setup, custom SDK paths, Debug builds, and wheel packaging.

From the root of this source checkout, initialize its public dependencies:

```bash
git submodule sync --recursive
git submodule update --init --recursive
```

Install the prebuilt MUSA TVM-FFI package and the TileLang dependencies in the same Python environment:

```bash
python -m pip install 'apache-tvm-ffi==0.1.11.post1' \
  --index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple
python -m pip install -r requirements.txt -r requirements-dev.txt \
  --index-url https://pypi.org/simple
```

Build and install TileLang with the MUSA backend enabled:

```bash
python -m pip install -e . -v --no-build-isolation --no-deps \
  -C cmake.build-type=Release \
  -C cmake.define.USE_MUSA=ON \
  -C cmake.define.USE_CUDA=OFF \
  -C cmake.define.USE_ROCM=OFF \
  -C cmake.define.USE_ASCEND=OFF
```

TVM is built from the pinned [MooreThreads/tvm_musa](https://github.com/MooreThreads/tvm_musa) submodule. A source installation option for MUSA TVM-FFI is also documented in the [installation guide](./docs/musa/guides/installation.md#安装-musa-tvm-ffi).

## Quick Start

The following example compiles a vector-add kernel, runs it on MUSA tensors, checks the result against PyTorch, and prints the generated MUSA source. The final tile is incomplete, so the kernel guards its memory accesses.

```python
import torch
import torch_musa  # Register the MUSA backend.
import tilelang
import tilelang.language as T


@tilelang.jit(target="musa", execution_backend="tvm_ffi")
def vector_add(A, B, block=256):
    N = T.const("N")
    A: T.Tensor((N,), "float32")
    B: T.Tensor((N,), "float32")
    C = T.empty((N,), "float32")
    with T.Kernel(T.ceildiv(N, block), threads=128) as bx:
        for i in T.Parallel(block):
            index = bx * block + i
            if index < N:
                C[index] = A[index] + B[index]
    return C


def main():
    torch.manual_seed(0)
    n = 4097
    a = torch.randn(n, dtype=torch.float32, device="musa")
    b = torch.randn_like(a)

    kernel = vector_add.compile(N=n, block=256)
    c = kernel(a, b)
    torch.musa.synchronize()
    torch.testing.assert_close(c, a + b, rtol=1e-5, atol=1e-5)
    print("correctness: pass")
    print(kernel.get_kernel_source())


if __name__ == "__main__":
    main()
```

Save the example as `vector_add.py` and run `python vector_add.py` after installation. Continue with the [quick-start guide](./docs/musa/guides/quick_start.md) for compilation and invocation details, or the [programming model](./docs/musa/guides/programming_model.md) for GEMM, shared memory, and pipelines.

## Documentation and Examples

| Topic | Reference |
| --- | --- |
| Capabilities and operator entry points | [Overview](./docs/musa/guides/overview.md) |
| Compilation, tensors, memory, and pipelines | [Programming model](./docs/musa/guides/programming_model.md) |
| MUSA and MP31 interfaces | [API reference](./docs/musa/interface/index.md) |
| Compiler diagnostics, generated source, and caches | [Debugging](./docs/musa/guides/debugging.md) |
| Timing, profiling, and autotuning | [Performance guide](./docs/musa/guides/performance.md) |
| Common MUSA kernel and regression examples | [Common MUSA tests](./testing/musa/common/) |
| MP31 kernel and regression examples | [MP31 tests](./testing/musa/mp31/) |
| GEMM and attention measurements | [MP31 benchmarks](./testing/musa/mp31/benchmark/README.md) |
| Agent workflows and operator knowledge | [MUSA skills](./docs/musa/skills/index.md) |

For operator implementations and integration examples, see [MooreThreads/TileOPs](https://github.com/MooreThreads/TileOPs). Check the selected TileOPs release's environment requirements when pairing it with a compiler version.

The [upstream TileLang documentation](https://tilelang.com/) provides additional language and compiler background. Use this repository's MUSA documentation for installation, target-specific interfaces, and supported behavior.

## Development

See the [MUSA development guide](./docs/musa/guides/development.md) for commit conventions, test organization, backend isolation, and documentation requirements. Report MUSA issues in [this repository](https://github.com/tile-ai/tilelang-musa/issues), including the kernel, input shapes and types, hardware, software versions, and error output needed to reproduce the problem.

## Acknowledgments

We would like to thank the [TileLang](https://github.com/tile-ai/tilelang) and [TVM](https://github.com/apache/tvm) communities for their contributions.

The initial version of TileLang was mainly developed by [LeiWang1999](https://github.com/LeiWang1999), [chengyupku](https://github.com/chengyupku) and [nox-410](https://github.com/nox-410) with supervision from Prof. [Zhi Yang](https://yangzhihome.github.io) at Peking University. Part of this work was carried out during an internship at Microsoft Research, where Dr. Lingxiao Ma, Dr. Yuqing Xia, Dr. Jilong Xue, and Dr. Fan Yang offered valuable advice and support. We deeply appreciate their mentorship and contributions.
