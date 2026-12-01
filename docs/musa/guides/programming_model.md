# 编程模型

## host 与 device

host 侧使用普通 Python 准备输入、确定配置、编译内核和校验结果。`T.Kernel` 中的代码描述 GPU 执行：逻辑迭代空间、存储、数据搬运、计算与同步。

`T.Tensor` 声明参数的形状和类型，不分配设备内存；`T.alloc_shared`、`T.alloc_fragment` 等声明内核内部存储；`T.empty` 可以声明由调用接口分配并返回的张量。各类声明见[内核与张量](../interface/common/frontend.md)和[缓冲区与视图](../interface/common/buffers.md)。

## tile 与线程

tile 是内核一次协作处理的逻辑区域，线程数决定参与处理的线程数量。例如，一个 block 的 128 个线程可以通过 `T.Parallel(256)` 共同处理 256 个元素。每个元素由哪个线程处理、线程内保存在哪里，由布局决定。

`T.Parallel` 表达可分配给线程的迭代；`T.serial` 表达顺序循环；`T.Pipelined` 描述可进行软件流水调度的循环。循环范围和 buffer 的逻辑形状不能混同于物理线程编号。具体语义见[循环接口](../interface/common/loop.md)和[布局接口](../interface/common/layout.md)。

## 显式提供输出与动态形状

下面的完整示例由调用者分配输出；同一个已编译内核可以处理不同的一维长度。保存为 `dynamic_add.py` 后运行 `python dynamic_add.py`：

```Python
import torch
import torch_musa
import tilelang
import tilelang.language as T


N = T.dynamic("n")


@T.prim_func
def add_into(A: T.Tensor((N,), "float32"),
             B: T.Tensor((N,), "float32"),
             C: T.Tensor((N,), "float32")):
    with T.Kernel(T.ceildiv(N, 256), threads=128) as bx:
        for i in T.Parallel(256):
            index = bx * 256 + i
            if index < N:
                C[index] = A[index] + B[index]


kernel = tilelang.compile(add_into, target="musa", execution_backend="tvm_ffi")
for size in (17, 4097):
    a = torch.arange(size, dtype=torch.float32, device="musa")
    b = torch.ones_like(a)
    c = torch.empty_like(a)
    kernel(a, b, c)
    torch.musa.synchronize()
    torch.testing.assert_close(c, a + b, rtol=0, atol=0)
print("dynamic outputs: pass")
```

这里没有 `out_idx`，所以所有 buffer 都由调用者传入，结果写入 `c`。如果要由调用接口分配第三个参数，可在编译时设置 `out_idx=[2]`，随后使用 `c = kernel(a, b)`。对于返回 `T.empty` 的内核，输出信息已由函数定义给出，不应再重复指定 `out_idx`。

动态形状改变运行时长度，不会让任意 stride、dtype 或布局自动兼容。非连续参数须按[张量声明](../interface/common/frontend.md)描述真实步长。

## 存储与搬运

| 存储 | 使用方式 |
| --- | --- |
| global | 内核参数和最终输出，通常由 Torch tensor 提供 |
| shared | block 内线程协作复用的 tile，使用 `T.alloc_shared` |
| fragment | 带有线程分配布局的计算数据，使用 `T.alloc_fragment` |
| local | 每个线程独立持有的局部存储，使用 `T.alloc_local` |

`T.copy` 描述逻辑区域之间的搬运，编译器会结合布局分配线程，并在所选路径下安排所需同步。显式异步接口则遵守各自的提交和等待协议，不能仅凭源代码顺序认定数据已就绪。见[普通搬运](../interface/common/copy.md)、[异步搬运](../interface/common/async_copy.md)、[TME](../interface/mp31/tme.md)和[SQMMA](../interface/mp31/gemm.md)。

布局注解描述索引到物理位置或线程的映射，不会把已有数据重新排列。通过别名视图或重新注解访问共享数据时，应保证写入者与读取者对物理存储的解释一致。见[布局注解](../interface/common/annotations.md)及[MP31 布局](../interface/mp31/layout.md)。

## MP31 GEMM：从搬运到流水线

下面的完整例子使用 shared 存放输入 tile、fragment 累加输出，并由普通 `T.copy` 和 `T.gemm` 管理同步。保存为 `matmul.py` 后运行 `python matmul.py`：

```Python
import torch
import torch_musa
import tilelang
import tilelang.language as T


@tilelang.jit(target="musa", execution_backend="tvm_ffi")
def matmul(A, B):
    M, N, K = T.const("M N K")
    A: T.Tensor((M, K), "float16")
    B: T.Tensor((K, N), "float16")
    C = T.empty((M, N), "float16")
    with T.Kernel(T.ceildiv(N, 64), T.ceildiv(M, 64), threads=128) as (bx, by):
        a_shared = T.alloc_shared((64, 32), "float16")
        b_shared = T.alloc_shared((32, 64), "float16")
        accum = T.alloc_fragment((64, 64), "float32")
        T.clear(accum)
        for k in T.Pipelined(T.ceildiv(K, 32), num_stages=2):
            T.copy(A[by * 64, k * 32], a_shared)
            T.copy(B[k * 32, bx * 64], b_shared)
            T.gemm(a_shared, b_shared, accum)
        T.copy(accum, C[by * 64, bx * 64])
    return C


torch.manual_seed(0)
a = torch.randn((128, 128), dtype=torch.float16, device="musa")
b = torch.randn_like(a)
kernel = matmul.compile(M=128, N=128, K=128)
c = kernel(a, b)
torch.musa.synchronize()
torch.testing.assert_close(c, a @ b, rtol=1e-2, atol=1e-2)
print("matmul: pass")
```

每轮将 A 的 `64×32` 区域与 B 的 `32×64` 区域搬到 shared，累加到 `64×64` 的 FP32 fragment。输出转换为 FP16。此例问题规模可以被 tile 整除；推广到其他规模时，需要重新验证边界及硬件路径的形状约束。

`num_stages` 表达流水级数，不保证任意内核都能得到相同的搬运和计算重叠。增加级数还会增加存储及同步资源用量。先检查结果和生成代码，再比较性能。

完整算子可继续参考仓库中的 [MP31 测试](../../../testing/musa/mp31/)及[性能用例](../../../testing/musa/mp31/benchmark/)。具体调用约束放在对应接口页面中。

完整签名、参数默认值与使用限制见[编译与 JIT](../interface/common/compilation.md)及[执行与 stream](../interface/common/runtime.md)。
