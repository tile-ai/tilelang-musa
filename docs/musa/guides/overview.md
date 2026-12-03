# 概述

TileLang 是嵌入 Python 的 GPU 编程语言。开发者以 tile 为单位表达搬运、计算和数据复用，并用线程、布局及流水线控制执行方式。TileLang MUSA 将这些内核编译为可在 MUSA 设备上执行的代码，既提供通用的张量运算表达，也提供 MP31 的 TME、SQMMA、WMMA 等接口。

它适合编写需要定制数据流的 GPU 算子，例如把矩阵乘、归约和逐元素计算放在同一内核中，或为特定形状调整 shared 复用、线程分工及搬运与计算的重叠。输入和输出可以使用 PyTorch 的 MUSA tensor，内核定义、编译、调用与结果校验均可在 Python 中组织。

社区功能在 MUSA 上的支持情况、使用限制和 MT 扩展见[功能对比](../comparison/feature_differences.md)；MUSA 相比社区的编译与执行机制变化见[实现对比](../comparison/implementation_differences.md)。

## 能力与使用场景

| 要解决的问题 | 编程方式 | 阅读入口 |
| --- | --- | --- |
| 表达逐元素运算、索引变换和条件计算 | 使用并行循环、表达式与类型转换组织一个 tile 的计算 | [循环](../interface/common/loop.md)、[表达式](../interface/common/expressions.md)、[类型转换](../interface/common/conversion.md) |
| 融合归约、扫描及后处理 | 在 fragment 中保留中间结果，结合归约、扫描与逐元素计算 | [归约](../interface/common/reduce.md)、[扫描](../interface/common/scan.md) |
| 编写矩阵乘及其融合算子 | 使用 `T.gemm` 表达矩阵乘累加，在搬运前后加入其他计算 | [矩阵乘](../interface/common/gemm.md)、[MP31 矩阵接口](../interface/mp31/gemm.md) |
| 控制内存访问和数据复用 | 选择存储位置、逻辑区域、布局及异步搬运方式 | [缓冲区](../interface/common/buffers.md)、[普通搬运](../interface/common/copy.md)、[布局](../interface/common/layout.md) |
| 调整 MP31 搬运和计算调度 | 配合 TME、显式 SQMMA 等接口安排发起、等待和 shared 复用 | [TME](../interface/mp31/tme.md)、[MP31 异步接口](../interface/mp31/async_copy.md) |
| 检查正确性并寻找合适的内核配置 | 对照参考结果，检查生成代码，比较 tile、线程数及流水线配置 | [调试诊断](debugging.md)、[性能分析](performance.md) |

公共接口位于 `interface/common/`，包括架构无关接口和 MUSA 公共接口；MP31 特定接口位于 `interface/mp31/`。接口中涉及类型、形状、地址对齐和同步的要求，见对应页面的使用注意事项。

## 分层编程模型

可以根据控制需求逐步增加细节，不必在第一个内核中同时指定所有布局与调度参数。

| 层次 | 需要表达的内容 | 典型接口 |
| --- | --- | --- |
| 基础计算 | 哪个 block 处理哪个 tile、搬运哪些区域、进行什么计算 | `T.Kernel`、`T.Parallel`、`T.copy`、`T.gemm`、`T.reduce_sum` |
| 存储与调度 | 数据在哪里复用、元素如何分配给线程、循环如何展开或流水执行 | `T.alloc_shared`、`T.alloc_fragment`、`T.annotate_layout`、`T.Pipelined`、`T.unroll` |
| 显式执行控制 | 发起哪类异步操作、何时等待、何时允许复用缓冲区 | `T.async_copy`、`T.tma_copy`、`T.sqmma_gemm`、对应等待与同步接口 |

例如，一个 block 使用 128 个线程处理 256 个元素时，可以用 `T.Parallel(256)` 描述这 256 个逻辑元素，再由编译器推断线程分工。逻辑 tile 的元素数不必等于线程数。需要进一步控制时，再为 fragment 或 shared 指定布局。

布局描述逻辑索引到线程或存储位置的映射，注解布局本身不会搬运或重排已有数据。对同一缓冲区的写入、读取以及参与矩阵运算的访问，都必须遵循相容的映射。

显式异步接口把等待位置交给用户。例如，调用 `T.sqmma_gemm` 后，在读取累加结果或复用输入 shared 前需要完成相应等待；调用 `T.async_copy` 后，还要区分搬运完成与跨线程协作读取所需的同步。完整顺序见[异步搬运](../interface/common/async_copy.md)和[MP31 矩阵乘](../interface/mp31/gemm.md)。

## 编译与运行流程

常用导入方式如下：

```Python
import torch
import torch_musa  # 注册 MUSA 后端
import tilelang
import tilelang.language as T
```

通过 `@tilelang.jit` 或 `tilelang.compile` 编译内核，目标选择 `musa`。编译阶段根据内核定义、类型、形状、配置及目标设备生成代码；运行阶段传入 tensor，并在相应设备和 stream 上执行。

```mermaid
flowchart TD
    subgraph Compile[编译阶段]
        DSL["Python 中的 TileLang 内核定义"] --> Compiler["TileLang 编译器：布局推断、调度与指令选择"]
        Config["类型、形状、tile 配置与目标设备"] --> Compiler
        Compiler --> Source["MUSA 设备代码与调用入口"]
        Source --> SDK["MUSA SDK 编译"]
        SDK --> Kernel["可执行设备内核"]
    end
    subgraph Runtime[运行阶段]
        Inputs["MUSA tensor、设备与 stream"] --> Call["Python 调用已编译内核"]
        Kernel --> Call
        Call --> Execute["GPU 执行"]
        Execute --> Outputs["输出 tensor"]
        Outputs --> Check["参考结果校验与性能测量"]
    end
```

Python 中的输入分配、配置选择与结果检查运行在 host 上；`T.Kernel` 内的循环和计算描述设备上的工作。构造内核、编译内核和调用内核是不同阶段，首次编译时间应与后续执行时间分开记录。

设备内的等待与 host 侧等待也不同。普通 `T.gemm` 的自动等待用于保证后续设备操作能够使用计算结果，不表示 Python 调用已经等待整个 GPU 内核结束。跨 stream 使用数据或在 host 上读取结果时，仍需遵循运行环境的同步规则。

## 接口与 MP31 执行方式

高层接口描述计算或搬运意图，编译器在满足条件的路径中选择实现；显式接口则要求用户满足所选路径的约束。

| 接口或机制 | 执行方式与使用边界 |
| --- | --- |
| [`T.copy`](../interface/common/copy.md) | 表达逻辑区域搬运。编译器根据存储位置、类型、布局等条件选择适用的普通访存、异步搬运或 TME，并安排所需同步。显式指定 `prefer_instruction` 时须满足该指令路径的要求，不应把不支持的请求当作必然回退。 |
| [`T.async_copy`](../interface/common/async_copy.md) | 显式发起并提交 global→shared 异步搬运，不自动等待。消费前需要相应等待，跨线程读取还需要正确的线程同步。 |
| [`T.tma_copy`](../interface/mp31/tme.md) | 前端保留该接口名，MP31 使用 TME。符合条件的连续区域可走一维 bulk 搬运，其余可编码区域可走 tensor 搬运；load 与 store 的等待协议不同。 |
| [`T.make_robust_desc`](../interface/common/robust.md) | 为源地址指定有效范围，用于支持的普通读取或异步搬运，范围外读取补零；不保护目标写入，也不用于 TME 搬运。 |
| [`T.gemm`](../interface/common/gemm.md) | 在适用的 SQMMA、WMMA 或 shared/shared→fragment FMA 路径中选择实现。类型、形状、存储及布局须满足相应条件，不能假定任意输入都能回退到 FMA。默认安排设备内等待。 |
| [`T.sqmma_gemm`、`T.wmma_gemm`](../interface/mp31/gemm.md) | 显式选择矩阵计算路径。`T.sqmma_gemm` 由用户通过 `T.wait_sqmma` 安排等待；`T.wmma_gemm` 不使用 SQMMA 的等待协议。 |
| [`T.gemm_sp`](../interface/mp31/gemm.md) | 接受符合要求的结构化稀疏输入与元数据；MP31 使用软件计算路径，不能据接口名推断为稀疏 SQMMA 硬件指令。 |
| [`T.im2col`、`T.c2d_im2col_*`](../interface/mp31/im2col.md) | 表达卷积输入展开与搬运，具体维度、布局、卷积参数以及自动或显式同步形式见接口说明。 |
| [`T.Pipelined`](../interface/common/loop.md) | 表达循环的流水调度意图。实际的缓冲区分配、重叠及自动 warp specialization 取决于目标与内核条件；增加 stage 数也会增加存储和同步开销。 |

以常见的分块矩阵乘为例，输入先进入 shared，矩阵乘结果保存在 fragment，完成后处理后再写回 global：

```mermaid
flowchart LR
    A["global：A、B 的输入 tile"] -->|T.copy| S["shared：复用输入"]
    S -->|T.gemm| C["fragment：累加结果"]
    C --> E["逐元素后处理"]
    E -->|T.copy| O["global：输出 tile"]
```

沿 K 维迭代时，流水线尝试把后续 tile 的搬运与当前 tile 的计算重叠。是否能重叠以及选择哪种矩阵指令，需要结合生成代码和实际测量确认。[编程模型](programming_model.md)给出完整 GEMM 示例及 shared/fragment 的分工。

## 典型算子与代码入口

下面链接到仓库中的实际用例，便于从接口说明继续查看完整输入、调度和结果校验。测试中的参数与配置用于验证对应场景，不代表所有设备和形状的最优配置。

| 场景 | 代码入口 | 可以重点查看的内容 |
| --- | --- | --- |
| 普通搬运与边界 | [Copy 用例](../../../testing/musa/common/basic/test_common_copy.py)、[Robust 用例](../../../testing/musa/common/basic/test_common_robust_copy.py) | 源目标区域、搬运方式与有效范围 |
| 归约与扫描 | [Reduce 用例](../../../testing/musa/common/basic/test_common_reduce.py)、[Scan 用例](../../../testing/musa/common/basic/test_common_scan.py) | 归约维度、中间存储与参考结果 |
| 矩阵乘与实现选择 | [MP31 GEMM 选择](../../../testing/musa/mp31/basic/test_gemm_select.py)、[FP16 GEMM](../../../testing/musa/mp31/benchmark/test_dense_fp16_gemm.py) | 输入形状、矩阵路径与 tile 配置 |
| 卷积展开搬运 | [TME im2col 用例](../../../testing/musa/mp31/tme/test_mp31_tme_im2col.py) | 图像布局、卷积参数与搬运同步 |
| Attention | [Sparse Attention 用例](../../../testing/musa/mp31/benchmark/test_sparse_attention.py) | 矩阵计算、归约和中间数据复用的组合 |
| 量化与 MoE | [量化用例](../../../testing/musa/mp31/benchmark/test_quantization.py)、[MoE 用例](../../../testing/musa/mp31/benchmark/test_moe.py) | 类型转换、索引与融合计算 |

更多算子用例与运行说明见 [MP31 benchmark 目录](../../../testing/musa/mp31/benchmark/README.md)。

## 推荐开发流程

1. **明确计算与精度要求。** 先写出参考结果，确定输入形状、类型、边界和允许误差，并区分累加精度与输出精度。
2. **跑通基础数据流。** 用普通搬运与计算接口组织一个 tile，检查输出初始化、尾块处理和逻辑索引。第一个完整示例见[快速开始](quick_start.md)。
3. **安排数据复用。** 选择 shared 与 fragment 的大小，调整 tile 和线程数；需要显式布局时，检查搬运和计算是否使用相容映射。
4. **逐步增加调度控制。** 在正确实现上尝试流水线或显式异步接口，核对等待、跨线程可见性及缓冲区复用顺序，再检查生成代码是否采用预期路径。
5. **在相同条件下测量。** 固定输入、精度、设备和计时方式，排除编译与预热开销，再比较配置。使用 Profiler 或 Autotune 时，按[性能分析](performance.md)中的方法记录结果。

更改布局、线程数或流水级数后，应重新检查正确性与资源使用。出现错误时，先区分内核构造、编译、设备执行和结果比较阶段，再按[调试诊断](debugging.md)定位。

## 文档阅读方式

| 目标 | 阅读入口 |
| --- | --- |
| 安装并确认设备可用 | [安装](installation.md) |
| 跑通第一个内核 | [快速开始](quick_start.md) |
| 理解索引、tile 和存储 | [编程模型](programming_model.md) |
| 查参数、返回值和使用限制 | [接口分类索引](../interface/index.md) |
| 定位编译或结果错误 | [调试诊断](debugging.md) |
| 测量和调优 | [性能分析](performance.md) |
| 修改编译器或补充接口 | [开发指南](development.md) |

通用语言概念还可以参考 [TileLang 官方文档](https://tilelang.com/)。MUSA 接口的具体行为以本目录对应接口说明为准。
