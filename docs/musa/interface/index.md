# 接口参考

[返回文档首页](../index.md)

本目录介绍面向用户的 TileLang MUSA 能力，包括设备 DSL、host 侧编译与执行、编译选项、环境变量、缓存及调优接口，按适用范围分为 `common/`（MUSA 公共接口）与 `mp31/`（MP31 特定接口），每个目录内再按接口类别组织。

公共接口包含 MP31 专用参数时，仍在 `common/` 中保留完整签名，并在相关参数及使用注意中说明相应能力的适用范围。

```Python
import tilelang
import tilelang.language as T
```

在 MUSA 环境中使用 MUSA language dialect；也可显式使用 `import tilelang.musa.language as T`。类型名用于说明接口：`PrimExpr` 为设备表达式，`BufferLikeType` 为 Buffer、BufferRegion 或 BufferLoad，`ShapeType` 为元素维度序列。签名描述构造内核时的 Python 接口，操作表达式的效果在设备执行时发生。

完整示例给出内核参数、存储分配与调用顺序；其余片段在所在内核的有效作用域中使用，片段依赖的参数及协议见接口说明。每个接口单独说明使用注意事项。x2/x4 表示一个表达式包含 2/4 个元素。

| 接口类别 | MUSA 公共接口 | MP31 特定接口 |
| --- | --- | --- |
| 内核定义与张量声明 | [frontend.md](common/frontend.md) | — |
| 外部函数与内核编译选项 | [external.md](common/external.md) | — |
| 条件与向量表达式 | [expressions.md](common/expressions.md) | — |
| 内核与线程索引 | [kernel.md](common/kernel.md) | — |
| 缓冲区与视图 | [buffers.md](common/buffers.md) | — |
| 循环接口 | [loop.md](common/loop.md) | — |
| 普通搬运与初始化 | [copy.md](common/copy.md) | — |
| 异步搬运 | [async_copy.md](common/async_copy.md) | [async_copy.md](mp31/async_copy.md) |
| TME 搬运 | — | [tme.md](mp31/tme.md) |
| Robust 源边界保护 | [robust.md](common/robust.md) | — |
| 矩阵乘与点积 | [gemm.md](common/gemm.md) | [gemm.md](mp31/gemm.md) |
| 归约接口 | [reduce.md](common/reduce.md) | [reduce.md](mp31/reduce.md) |
| 前缀扫描 | [scan.md](common/scan.md) | — |
| 原子访问 | [atomic.md](common/atomic.md) | — |
| 标量数学与 IEEE 运算 | [math.md](common/math.md) | — |
| Packed 数学接口 | [packed_math.md](common/packed_math.md) | [packed_math.md](mp31/packed_math.md) |
| 类型转换 | [conversion.md](common/conversion.md) | [conversion.md](mp31/conversion.md) |
| 直接访存与缓存提示 | [memory.md](common/memory.md) | [memory.md](mp31/memory.md) |
| 线程同步与内存顺序 | [synchronization.md](common/synchronization.md) | [synchronization.md](mp31/synchronization.md) |
| Warp 内通信与位操作 | [warp.md](common/warp.md) | [warp.md](mp31/warp.md) |
| 布局与调度注解 | [annotations.md](common/annotations.md) | — |
| 内核编译与 JIT | [compilation.md](common/compilation.md) | — |
| 执行与编译结果 | [runtime.md](common/runtime.md) | — |
| 编译选项 | [compiler_options.md](common/compiler_options.md) | [compiler_options.md](mp31/compiler_options.md) |
| 环境变量与缓存控制 | [environment.md](common/environment.md) | — |
| 调优、测量与校验 | [tuning.md](common/tuning.md) | — |
| MUSA 运行时编译 | [mtrtc.md](common/mtrtc.md) | — |
| 元编程与 tile 调度 | [scheduling.md](common/scheduling.md) | — |
| 随机数 | [random.md](common/random.md) | — |
| 调试输出 | [debug.md](common/debug.md) | — |
| 卷积展开搬运 | — | [im2col.md](mp31/im2col.md) |
| 逻辑布局与 MP31 矩阵布局 | [layout.md](common/layout.md) | [layout.md](mp31/layout.md) |
| 底层矩阵接口 | — | [matrix_intrinsics.md](mp31/matrix_intrinsics.md) |
| 设备间通信接口 | [distributed.md](common/distributed.md) | [distributed.md](mp31/distributed.md) |

编译选项按实际生效路径说明默认值与限制。
