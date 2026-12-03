# TileLang MUSA

[Documentation](./docs/musa/index.md) ·
[Installation](./docs/musa/guides/installation.md) ·
[Quick Start](./docs/musa/guides/quick_start.md) ·
[API Reference](./docs/musa/interface/index.md) ·
[Community Comparison](./docs/musa/comparison/index.md) ·
[Development Guide](./docs/musa/guides/development.md) ·
[Issues](https://github.com/tile-ai/tilelang-musa/issues)

TileLang MUSA adapts [TileLang](https://github.com/tile-ai/tilelang) for Moore Threads GPUs and the MUSA software stack. It lets you write GPU kernels in Python using tiles, parallel loops, explicit memory movement, and pipelining, then compile and run them on MUSA devices.

This source version is based on TileLang **0.1.16**. The Python package is named `tilelang_musa` and is imported as `tilelang`. Use `target="musa"` when compiling kernels, import `torch_musa` to register the PyTorch backend, and create tensors with `device="musa"`.

By default, builds from a Git checkout use versions such as `0.1.16+musa.1.git<hash>`: `musa.1` identifies the MUSA package revision and `git<hash>` records the first eight characters of the source commit. The base version is maintained in `VERSION` and the MUSA revision in `VERSION_PATCH`. See [wheel packaging](./docs/musa/guides/installation.md#构建-wheel) for version-label options.

MUSA-specific interfaces cover memory access, synchronization, layouts, and math operations. MP31-specific interfaces include TME transfers and SQMMA matrix operations; see the [API reference](./docs/musa/interface/index.md) for their supported types, layouts, and synchronization requirements.

## Installation

Prepare a Linux environment with Python 3.10 or newer, a compatible MUSA driver and SDK, and matching PyTorch and `torch_musa` packages. Check that `mcc` is available and `torch.musa.is_available()` returns `True`. See the [installation guide](./docs/musa/guides/installation.md) for SDK and PyTorch setup, custom SDK paths, Debug builds, and wheel packaging.

Clone the `v0.1.16` source branch and its pinned public dependencies:

```bash
git clone --recursive --branch v0.1.16 https://github.com/tile-ai/tilelang-musa.git
cd tilelang-musa
```

For an existing checkout of this branch, run `git submodule sync --recursive` and `git submodule update --init --recursive` from the repository root.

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

The following FP16 GEMM example uses the MP31 (MTT S5000) configuration from the [dense GEMM benchmark](./testing/musa/mp31/benchmark/test_dense_fp16_gemm.py): 256 x 256 x 64 tiles, three pipeline stages, 512 threads, and FP32 accumulation. It computes `C = A @ B`, checks the result against `torch.mm`, and compares their execution times.

The default matrices use approximately 592 MiB for A, B, and C; allow additional memory for the reference output, runtime, and profiler. The tile settings are an MP31 preset. See the [API reference](./docs/musa/interface/index.md) for architecture-specific requirements.

```python
import torch
import torch_musa  # Register the MUSA backend.
import tilelang
import tilelang.language as T
from tilelang.profiler import do_bench


@tilelang.jit(
    target="musa",
    execution_backend="cython",
    pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False},
)
def matmul(A, B, block_M, block_N, block_K, num_stages, threads):
    M, N, K = T.const("M N K")
    A: T.Tensor((M, K), "float16")
    B: T.Tensor((K, N), "float16")
    C = T.empty((M, N), "float16")

    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
        T.use_swizzle(panel_size=4, order="column")
        A_shared = T.alloc_shared((block_M, block_K), "float16")
        B_shared = T.alloc_shared((block_K, block_N), "float16")
        C_local = T.alloc_fragment((block_M, block_N), "float32")
        T.clear(C_local)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
            T.copy(A[by * block_M, k * block_K], A_shared)
            T.copy(B[k * block_K, bx * block_N], B_shared)
            T.gemm(A_shared, B_shared, C_local, policy=T.GemmWarpPolicy.Square)
        T.copy(C_local, C[by * block_M, bx * block_N])

    return C


def main():
    torch.manual_seed(0)
    M, N, K = 8192, 7168, 16384
    a = torch.randn((M, K), dtype=torch.float16, device="musa")
    b = torch.randn((K, N), dtype=torch.float16, device="musa")
    kernel = matmul.compile(
        M=M,
        N=N,
        K=K,
        block_M=256,
        block_N=256,
        block_K=64,
        num_stages=3,
        threads=512,
    )
    c = kernel(a, b)
    torch.musa.synchronize()
    torch.testing.assert_close(c, torch.mm(a, b), rtol=1e-2, atol=1e-2)
    print("correctness: pass")

    torch_ms = do_bench(lambda: torch.mm(a, b), warmup=25, rep=150, return_mode="median", device="musa:0")
    tilelang_ms = do_bench(lambda: kernel(a, b), warmup=25, rep=150, return_mode="median", device="musa:0")
    print(f"torch.mm: {torch_ms:.3f} ms, {2 * M * N * K / (torch_ms * 1e9):.1f} TFLOPS")
    print(f"TileLang: {tilelang_ms:.3f} ms, {2 * M * N * K / (tilelang_ms * 1e9):.1f} TFLOPS")
    print(f"speedup (torch / TileLang): {torch_ms / tilelang_ms:.3f}x")


if __name__ == "__main__":
    main()
```

Save the example as `matmul.py` and run `python matmul.py` after installation. Compilation happens before timing; both timed callables allocate an FP16 output. The event-based profiler flushes L2 before each sample. A speedup above 1 means TileLang is faster for the measured shape; results depend on hardware, software versions, and matrix dimensions. Run on an otherwise idle GPU.

Use `kernel.get_kernel_source()` to inspect the generated MUSA code. Continue with the [quick-start guide](./docs/musa/guides/quick_start.md) for compilation and invocation details, or the [programming model](./docs/musa/guides/programming_model.md) for shared memory and pipelines.

## Documentation and Examples

| Topic | Reference |
| --- | --- |
| Capabilities and operator entry points | [Overview](./docs/musa/guides/overview.md) |
| Community feature differences, MT extensions, and migration | [Feature comparison](./docs/musa/comparison/feature_differences.md) |
| Common-layer and CUDA implementation mechanisms | [Implementation comparison](./docs/musa/comparison/implementation_differences.md) |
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
