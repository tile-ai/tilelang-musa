# 快速开始

本页用逐元素加法演示内核定义、编译、运行、校验和源码查看。运行前先完成[安装后检查](installation.md)。

## 编写第一个内核

将下面内容保存为 `vector_add.py`：

```Python
import torch
import torch_musa  # 注册 MUSA 后端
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

运行：

```Shell
python vector_add.py
```

预期输出包含 `correctness: pass` 和生成的 MUSA 源码。

## 理解这个例子

`N = T.const("N")` 声明编译期参数，`.compile(N=n, block=256)` 将问题规模和 tile 大小绑定到编译结果。输入张量的形状与类型由 `T.Tensor` 声明；`T.empty` 声明返回张量，调用时分配输出。

每个 block 处理连续 256 个元素，`threads=128` 表示每个 block 使用 128 个线程。`T.Parallel(256)` 描述逻辑并行迭代空间，由编译器将这些元素分配给线程，不要求逻辑元素数等于线程数。

`n=4097` 会产生不完整的最后一个 tile，`if index < N` 保护有效访问。修改 block 大小后仍需检查边界条件。

## 编译与调用

`.compile(...)` 构造可调用的内核对象；`kernel(a, b)` 向设备提交执行。相同编译参数可以复用缓存，首次编译时间不应算作稳态执行时间。

例子显式指定 `target="musa"` 和 `execution_backend="tvm_ffi"`。也可以通过 `get_tir` 获取内核，再用 `tilelang.compile` 选择调用后端。下面的片段在 `vector_add.py` 所在目录运行：

```Python
import tilelang
from vector_add import vector_add

program = vector_add.get_tir(N=4097, block=256)
print(program.script())
kernel = tilelang.compile(program, target="musa", execution_backend="tvm_ffi")
print(kernel.get_kernel_source())
```

内核构造参数和设备实参不同：`N`、`block` 决定编译结果，`a`、`b` 是执行时传入的设备存储。改变形状或类型时，须保证实参与已编译的声明匹配。

## 继续阅读

- [编程模型](programming_model.md)：显式输出、动态形状、存储和 GEMM 流水线。
- [接口参考](../interface/index.md)：接口参数、同步责任和限制。
- [调试诊断](debugging.md)：查看 IR、生成代码和缓存行为。
- [性能分析](performance.md)：计时、Profiler 和自动调优。
