# 性能分析

先验证结果，再固定输入和配置测量。编译时间、首次初始化、输入分配与内核稳态执行时间分别记录。

## 建立测量条件

固定设备、输入 shape/dtype/stride、随机种子、编译选项、tile、线程数和流水级数。测量期间保持 GPU 空闲；对比实现使用相同的输入、输出分配方式和计时方法。

检查实际加载的包和 SDK，保存内核源码。代码生成路径发生变化时，应同时解释数值和性能变化。

## 使用 Profiler

先将[快速开始](quick_start.md)的完整示例保存为 `vector_add.py`，再将下面内容保存为 `bench_add.py`，在同一目录运行：

```Python
import torch
import torch_musa
from vector_add import vector_add


torch.manual_seed(0)
n = 1 << 20
a = torch.randn(n, dtype=torch.float32, device="musa")
b = torch.randn_like(a)
kernel = vector_add.compile(N=n, block=256)
c = kernel(a, b)
torch.musa.synchronize()
torch.testing.assert_close(c, a + b, rtol=1e-5, atol=1e-5)

profiler = kernel.get_profiler()
latency_ms = profiler.do_bench(
    input_tensors=[a, b],
    n_warmup=5,
    n_repeat=20,
    backend="event",
    return_mode="mean",
    device=a.device,
)
print(f"event mean: {latency_ms:.6f} ms")

p50, p95, p99 = profiler.do_bench(
    input_tensors=[a, b],
    n_warmup=5,
    n_repeat=20,
    backend="event",
    quantiles=[0.5, 0.95, 0.99],
    device=a.device,
)
print(f"p50/p95/p99: {p50:.6f}/{p95:.6f}/{p99:.6f} ms")
```

该例输入在计时前分配，调用时由内核接口分配输出。若采用调用者提供输出的形式，应预先分配输出，并将完整参数列表传给 `input_tensors`，保持比较双方的策略一致。

| 参数 | 含义 |
| --- | --- |
| `warmup`、`rep` | 自动预热和测量的时间预算，单位为毫秒 |
| `n_warmup`、`n_repeat` | 固定迭代次数，正值覆盖对应的自动预算 |
| `input_tensors` | 使用已经准备好的运行实参 |
| `backend` | MUSA 支持 `event`、`cupti`、`wall` |
| `return_mode` | 无 quantiles 时选择 `min`、`max`、`mean` 或 `median` |
| `quantiles` | 返回指定分位数，多项时按输入顺序返回 |
| `device` | 指定要测量的 MUSA 设备 |

`event` 使用 MUSA event 记录设备时间。`wall` 测量 host 经过时间并进行设备同步，包含调用与同步开销，不能直接与 event 时间混用。兼容名称 `cupti` 在 MUSA 上使用 Torch 的 MUSA profiler activities，需运行环境支持相应功能；它不表示使用 CUDA 计时。当前 MUSA profiler 不接受 `cudagraph`。

不应把 event 多次测量的分位数直接当作完整服务请求的尾延迟；要按实际调用链和负载单独测量。

## 选择指标

逐元素加法每个元素读取两个 FP32 并写一个 FP32，有效搬运字节数近似为 `n * 3 * 4`。以 GB/s 表示有效带宽时：

```Python
bytes_moved = n * 3 * 4
bandwidth_gbs = bytes_moved / (latency_ms * 1e6)
print(f"effective bandwidth: {bandwidth_gbs:.3f} GB/s")
```

GEMM 的近似操作数为 `2 * M * N * K`，TFLOP/s 可按 `2 * M * N * K / (latency_ms * 1e9)` 计算。说明输出类型、累加类型、是否包含分配，以及是否为融合算子；融合 Attention 的时间不能直接当作独立 GEMM 的时间。

## 使用 Autotune

先在有限配置中搜索，再对最佳配置单独复验。下面的完整例子搜索逐元素加法的 block 大小，保存为 `tune_add.py` 后运行：

```Python
import torch
import torch_musa
import tilelang
import tilelang.language as T


@tilelang.autotune(
    configs=[{"block": 128}, {"block": 256}],
    warmup=5,
    rep=10,
    ref_prog=lambda a, b: a + b,
)
@tilelang.jit(target="musa", execution_backend="tvm_ffi")
def tuned_add(A, B, block=128):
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


kernel = tuned_add.compile(N=4097)
a = torch.arange(4097, dtype=torch.float32, device="musa")
b = torch.ones_like(a)
c = kernel(a, b)
torch.musa.synchronize()
torch.testing.assert_close(c, a + b, rtol=0, atol=0)
print("autotune correctness: pass")
```

候选 key 对应内核的编译配置参数。对于 GEMM，还应先排除不满足 shared memory、线程数、布局和指令约束的候选。搜索开销与最终内核延迟分别记录，不能用一次搜索结果替代不同问题规模的验证。更多通用参数见[自动调优指南](../../programming_guides/autotuning.md)。

## 对照仓库性能用例

MP31 性能用例入口见[benchmark 说明](../../../testing/musa/mp31/benchmark/README.md)。例如从仓库根目录运行密集 FP16 GEMM：

```Shell
python -m pytest -s --run-perf testing/musa/mp31/benchmark/test_dense_fp16_gemm.py
```

这些用例先检查结果，再报告时间与吞吐。测量结果随硬件和软件配置变化，不在指南中预设性能结论。

调整配置时依次比较 tile、线程数、布局和流水级数，并记录正确性、生成路径、资源用量及时间。需要解释代码生成变化时，使用[调试诊断](debugging.md)中的方法。

完整签名、参数默认值与使用限制见[调优、测量与校验接口](../interface/common/tuning.md)。
