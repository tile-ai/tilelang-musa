# MUSA 与社区 TileLang 的功能对比

本页从功能使用的角度对比 MUSA 与社区 TileLang，说明社区能力在 MUSA 上的支持情况、使用差异、迁移要求，以及 MT 新增能力。参数签名与完整用法见链接的接口参考；编译和执行机制见[MUSA 与社区 TileLang 的实现对比](implementation_differences.md)。

## 比较范围

比较基线为社区 [TileLang v0.1.16](https://github.com/tile-ai/tilelang/tree/v0.1.16)，MUSA 一侧为本仓库的 0.1.16 版本。社区不同后端支持的能力并不相同；本次主要比较公共层与 CUDA 后端，不展开其他后端专有特性；下表区分公共语言能力与 CUDA 专用能力，不将 CUDA 的硬件特性视为社区所有设备共有的能力。

本版 MUSA 后端注册的编译目标为 **MP31（MTT S5000）**。以下支持结论限于该目标；`interface/common/` 表示公共接口分类，不表示其他 MP 架构已经完成适配或验证。运行环境见[安装指南](../guides/installation.md#环境要求)。

| 标记 | 含义 |
| --- | --- |
| 沿用 | 保留社区公共编程方式，具体类型、布局和资源仍受 MUSA 目标约束 |
| 有差异 | 提供相应功能，但实现选择、参数、同步或运行环境需要调整 |
| MT 扩展 | 相对比较基线新增的 MUSA 用户入口、参数或执行能力 |
| 不支持 | 本版 MUSA 没有对应可用路径，迁移时需要重新设计或替代实现 |

这些标记描述功能与使用边界，不表示任意参数组合都已通过数值或性能验证。下文的测试链接给出具体覆盖场景；其他形状、类型及布局需要单独验证。

## 与社区的特性对照

### 语言、数据类型与存储

| 特性 | 社区 v0.1.16 | MUSA 情况 | 迁移要点与使用入口 |
| --- | --- | --- | --- |
| Python DSL、JIT 与张量声明 | 公共的 `@T.prim_func`、`@tilelang.jit`、`T.Tensor`、`T.empty` | 沿用 | 保留内核计算定义，改用 MUSA target 和 tensor；见[编译入口](../interface/common/compilation.md)和[张量声明](../interface/common/frontend.md) |
| 默认语言入口 | `tilelang.language` 默认导出 CUDA dialect | 有差异：本仓库默认导出 MUSA dialect | 可以显式使用 `import tilelang.musa.language as T`，避免依赖默认 dialect；同名接口仍需检查下表中的差异 |
| `T.Kernel` 启动参数 | CUDA dialect 支持 `threads`、`prelude`、`cluster_dims`、`name` | 有差异：MUSA 接受 grid、`threads` 和 `prelude`，不接受 CUDA 的 `cluster_dims`、`name` 关键字 | 检查已有调用的关键字，不只修改 target；见[内核与线程](../interface/common/kernel.md) |
| 动态形状与显式输出 | 公共的符号维度、运行时维度及 `out_idx` | 沿用 | 动态长度不意味着任意 stride、dtype 都兼容；见[动态形状示例](../guides/programming_model.md#显式提供输出与动态形状) |
| 并行、串行、展开和持久化循环 | 公共的 `T.Parallel`、`T.serial`、`T.unroll`、`T.Persistent` | 沿用；`T.unroll` 另有 MT 的部分展开参数 | 逻辑 tile 不必等于线程数；CUDA 的 tile 和线程配置需要重新调优；见[循环接口](../interface/common/loop.md) |
| global、shared、fragment、local 与视图 | 公共存储声明、`T.view`、`T.reshape` | 沿用上述公共表达；MT 另新增 `T.alias_buffer` 物理别名入口，并适配 allocation、布局和流水版本 | 显式 stride、offset 和布局必须与实际存储一致；视图不会重排已有数据；见[缓冲区与视图](../interface/common/buffers.md)和[实现差异](implementation_differences.md) |
| 布局推断与显式布局 | 公共 `Layout`、`Fragment`、`T.annotate_layout`，另有各后端矩阵布局 | 有差异：公共布局表达可沿用，矩阵与 shared swizzle 使用 MP31 布局 | 不直接复用 CUDA MMA/WGMMA 的 lane 分配、descriptor 或 swizzle；见[公共布局](../interface/common/layout.md)和[MP31 布局](../interface/mp31/layout.md) |
| 常用整数、FP16、BF16、FP32 与 FP64 | 支持组合由运算和后端决定 | 有差异：访存、标量运算、归约和矩阵指令各有类型约束 | 某类型可以存储或转换，不代表 `T.gemm` 也支持它；分别检查[数学接口](../interface/common/math.md)、[归约](../interface/common/reduce.md)和[矩阵乘](../interface/common/gemm.md) |
| FP8、FP6 与 FP4 | 部分后端提供转换、packed 运算或低精度矩阵路径 | 有差异：MUSA 有低精度代码生成及适用的转换、运算路径，依赖 SDK；不是完整的低精度算子组合承诺 | 分别核对存储、转换、搬运和计算；MP31 tensor TME 不支持 `float4_e2m1fn`，block-scaled GEMM 也不受支持；见[类型转换](../interface/common/conversion.md)、[Packed 运算](../interface/common/packed_math.md)和[TME](../interface/mp31/tme.md) |
| TF32 转换 | CUDA 可使用显式舍入选项，例如 `round="rn"` | 有差异：MUSA 使用 SDK 默认 TF32 转换，不接受额外 TF32 舍入注解 | 保留默认 `round`、`sat`、`rbits`；不能把显式舍入要求直接删除后认定数值等价；见[类型转换](../interface/common/conversion.md) |

社区语言的比较入口为[公共语言定义](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/language/common.py)与[默认语言入口](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/language/__init__.py)。公共功能属于继承能力，不作为 MT 新增特性。

### 搬运、计算与同步

| 特性 | 社区 v0.1.16 | MUSA 情况 | 迁移要点与使用入口 |
| --- | --- | --- | --- |
| 普通 `T.copy`、`T.fill`、`T.clear`、`T.transpose` | 描述逻辑区域操作，由目标后端选择实现 | 沿用，并扩展 MUSA 搬运选择和缓存控制 | 不能据高层接口推断必然使用某条硬件指令；见[普通搬运](../interface/common/copy.md) |
| 显式 global→shared 异步搬运 | `T.async_copy` 发起并提交，不自动等待 | 沿用显式提交、等待模型，并增加 MUSA 组控制入口和 Robust 参数 | 消费前使用 `T.async_copy_wait_group`；跨线程读取还需要相应同步，不能照搬另一后端的组计数；见[异步搬运](../interface/common/async_copy.md) |
| TMA / TME | CUDA 在支持的设备上提供 TMA | 有差异：MP31 用 TME，前端沿用 `T.tma_copy` 名称 | 支持符合条件的 bulk 或 tensor 搬运；显式 load 需要 barrier，store 的等待协议不同；见[TME](../interface/mp31/tme.md) |
| 卷积 im2col | 社区提供 `T.im2col`、`T.c2d_im2col`，实现依赖后端 | 有差异，并提供 MT 的显式 1D/2D/3D TME im2col 入口 | 按 MP31 的图像布局、维度、卷积参数与 barrier 要求迁移；见[卷积展开搬运](../interface/mp31/im2col.md) |
| Dense `T.gemm` | 依据目标选择适用的矩阵指令或计算实现 | 有差异：MP31 自动选择适用的 SQMMA、WMMA 或 shared/shared→fragment FMA | 默认安排设备内等待；没有满足条件的实现时会报错，不能假定任意输入都能回退到 FMA；见[矩阵乘](../interface/common/gemm.md) |
| 显式矩阵计算 | CUDA 提供 MMA、WGMMA 等架构专用控制 | MT 扩展：`T.sqmma_gemm`、`T.wait_sqmma`、`T.wmma_gemm` | SQMMA 为异步发起，消费累加器或复用输入前必须等待；WMMA 为同步操作；见[MP31 矩阵接口](../interface/mp31/gemm.md) |
| 结构化稀疏 `T.gemm_sp` | CUDA 在适用硬件上使用 sparse MMA/WGMMA 等路径 | 有差异：MP31 使用同步软件 FMA 路径 | 仍需符合要求的压缩输入和元数据；不提供 sparse SQMMA 硬件加速，不接受 WGMMA/TCGEN05 异步模式；见[稀疏矩阵乘](../interface/mp31/gemm.md#tgemm_sp) |
| `T.ptx_ldmatrix`、`T.ptx_mma` 兼容入口 | CUDA 的矩阵装载和 warp MMA 接口 | 有差异：MUSA 对部分 dense 形式提供兼容实现 | 名称中的 `ptx` 不表示生成 PTX；需满足 32-lane、形状和寄存器排列要求，不支持所有 PTX 模式；见[底层矩阵接口](../interface/mp31/matrix_intrinsics.md) |
| 归约、scan 和 warp 通信 | 公共计算接口与后端专用实现 | 沿用公共计算表达，采用 MUSA 的类型、线程与同步实现 | 核对参与线程、mask、NaN 和累加精度；见[归约](../interface/common/reduce.md)、[扫描](../interface/common/scan.md)和[Warp 通信](../interface/common/warp.md) |
| 原子访问与内存序 | CUDA 的适用原子更新路径按 `memory_order` 选择内存序 | 有差异：MUSA 的 `atomic_add/max/min` 及 `atomic_and/or/xor/inc/dec` 包装忽略传入的 `memory_order` | 不能仅靠这些更新接口的 `memory_order` 建立 release/acquire 发布协议；`atomic_load/store` 有单独的 fence 处理，须分别核对；见[原子访问](../interface/common/atomic.md) |
| 软件流水线与自动 warp specialization | `T.Pipelined`、CUDA producer/consumer 及自动/显式 WS schedule 调度 | 有差异：提供 MP31 自有自动 WS 和相应同步保护，不运行 CUDA AutoWarpSpecialization/WSSchedule materialization | `num_stages` 不保证重叠；自动 WS 的适用条件、线程数和 barrier 资源需要重新检查；见[MP31 编译选项](../interface/mp31/compiler_options.md) |
| 手动 warp specialization | 后端定义线程分工与同步机制 | 有差异：MUSA 提供 `T.WarpSpecialize` / `T.ws` | 手动分工的等待和缓冲区复用由用户负责；不能直接移植 CUDA warpgroup 同步协议；见[线程分工](../interface/mp31/synchronization.md) |
| block / warp / grid 同步与内存顺序 | 公共同步接口，具体范围由设备和启动方式决定 | 有差异：提供 MUSA 同步、fence 和 cooperative launch 路径 | `T.sync_grid` 的协作启动、驻留和资源限制仍需满足；设备内等待不等于 host 已等待完成；见[同步接口](../interface/common/synchronization.md) |

社区后端差异可对照 [CUDA 搬运接口](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/cuda/language/copy_op.py)、[CUDA 矩阵接口](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/cuda/language/gemm_op.py)和[公共搬运接口](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/language/copy_op.py)。

### 编译、运行与工具

| 特性 | 社区 v0.1.16 | MUSA 情况 | 迁移要点与使用入口 |
| --- | --- | --- | --- |
| 安装包与依赖 | 社区 `tilelang` 包及对应后端工具链 | 有差异：包名 `tilelang_musa`，导入名仍为 `tilelang`；使用 MUSA TVM 和 MUSA TVM-FFI | 使用独立 Python 环境，按[安装指南](../guides/installation.md)准备依赖，不能以普通 PyPI TVM-FFI 替代 MUSA 构建 |
| 编译目标与设备编译器 | CUDA、ROCm、CPU、PTO 等目标分别使用各自工具链 | 有差异：`target="musa"`，使用 MUSA SDK 编译 | CUDA 编译参数、架构字符串和 CUDA 头文件不能直接沿用；检查自定义 C/C++ 源码；见[外部函数](../interface/common/external.md) |
| `tvm_ffi` / `cython` 执行 | 公共执行后端名称，设备包装依目标不同 | 有差异：使用 MUSA 的运行入口、设备和 stream | 固定行为时显式选择；stream 传整数句柄，不直接传 Torch Stream 对象；见[执行后端](../interface/common/runtime.md) |
| 运行时编译 | CUDA 的 `nvrtc` 及其他设备的专用后端 | MT 扩展：`execution_backend="mtrtc"` | 依赖可加载的 MUSA 运行时编译库及 driver；不是把 `nvrtc` 字符串直接改名就能兼容全部选项；见[MTRTC](../interface/common/mtrtc.md) |
| 缓存、IR / 源码查看、Profiler 与 Autotune | 提供公共工具和后端专用测量 | 沿用公共工作流，适配 MUSA 编译产物与测量 | 按[调试](../guides/debugging.md)、[环境与缓存](../interface/common/environment.md)和[性能指南](../guides/performance.md)操作；编译时间与执行时间分别记录 |
| 并行编译与共享缓存 | 公共 `par_compile`、thread/process executor 与多根缓存查找 | 沿用公共接口，不属于 MT 新增特性 | 每个进程需具备完整的 MUSA 编译环境；见[编译接口](../interface/common/compilation.md)和[缓存控制](../interface/common/environment.md) |
| 调优加速模式与 Carver | 公共 autotune，以及 CUDA grouped compilation、多 GPU benchmark、Carver 架构模型 | 有差异：MUSA 适配公共调优的设备和缓存；上述 CUDA 专用调优模式未扩展为 MUSA 模式，Carver 无 MUSA 架构模型 | 显式提供候选配置并在适用设备测量；不能从公共接口存在推断所有调优模式可用；见[实现对照 P10/P15](implementation_differences.md) |
| `do_bench` 计时 | CUDA 等后端有各自的 event、profiler 或 graph 路径 | 有差异：MUSA 支持 `event`、`cupti`、`wall`，不接受 `cudagraph` | `cupti` 是兼容名称，在 MUSA 上记录 Torch MUSA profiler activities；不同计时方法的结果不能直接混用 |
| 设备间通信 | 社区包含 CUDA/NVSHMEM 等通信能力 | 有差异，并提供 MT 的 IPC/VMM、对称分配及 peer 操作 | 使用 `tilelang.musa.distributed` 和 MUSA 设备接口；不能直接复用 NVSHMEM 对象或通知协议；见[公共通信](../interface/common/distributed.md)和[MP31 通信](../interface/mp31/distributed.md) |

### 本版 MUSA 不支持的其他后端专用能力

下列项目不能通过设置 `target="musa"` 直接迁移。它们在社区的支持也依赖相应后端与硬件。

| 社区能力及适用后端 | MUSA 状态 | 可行的迁移方向 |
| --- | --- | --- |
| CUDA block cluster、分布式 shared memory、cluster TMA multicast、cluster launch control | 不支持；MP31 `T.tma_copy` 的 `cluster_mask` 参数不可用 | 改为独立 block 搬运与计算，必要时拆分 kernel；跨设备通信不能替代 block cluster 语义 |
| CUDA / CuTeDSL 的 `tma_gather4`、`tma_scatter4` 专用搬运接口 | 不支持对应的 MUSA TME 专用入口 | 用普通索引、`T.Parallel` 和适用的 `T.copy` 重新组织数据访问，不能假定同名 TMA/TME 引擎具有相同能力 |
| CUDA Blackwell TMEM、TCGEN05 及其显式分配、搬运和同步接口 | 不支持 | 将算法改写为 shared + fragment 数据流，再评估 MP31 SQMMA/WMMA；不是指令级替换 |
| `T.gemm_blockscaled` 的专用 block-scaled 矩阵路径 | 不支持，虽然公共语言中存在该名称 | 显式处理缩放和类型转换后使用适用的 dense GEMM；重新验证精度、资源和性能，不保证与专用硬件路径等价 |
| CUDA programmatic dependent launch（PDL） | 不支持 | 使用同一 stream 上按顺序提交的多个 kernel，或在其他条件满足时进行算子融合；不要保留 PDL 调用后仅更换 target |
| CUDA host-mapped buffer 注解所对应的零拷贝执行路径 | 不支持对应的 MUSA host 包装 | 将输入准备为 MUSA device tensor，再调用内核；公共注解存在不表示后端支持 |
| CUDA `nvrtc`、CuTeDSL 执行后端，以及 CUDA 专用编译配置 | 不支持作为 MUSA 执行路径 | 选用 MUSA `tvm_ffi`、`cython` 或 `mtrtc`，并按相应编译器重新配置 |
| CUDA WSSchedule/AutoSchedule 的 materialization 与 warpgroup 寄存器重分配 | 本版 MUSA pipeline 不运行这些 CUDA 专属步骤 | 使用适用的 MP31 自动 producer/consumer WS 或手动线程分工，不能假定社区 schedule 对象会被 MUSA 执行 |

社区专用能力入口见 [CUDA dialect](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/cuda/language/__init__.py)与 [v0.1.16 发布说明](https://github.com/tile-ai/tilelang/releases/tag/v0.1.16)。

## MT 扩展特性

本节区分新增用户接口、已有接口的扩展参数与 MUSA 执行适配。后端中采用不同的硬件实现，不意味着公共 TileLang 编程概念本身由 MT 新增。

### 新增接口

| MT 扩展 | 相对社区增加的能力与用途 | 适用范围和主要限制 | 使用入口 |
| --- | --- | --- | --- |
| `T.sqmma_gemm`、`T.wait_sqmma`、`T.wmma_gemm` 与 MP31 布局构造 | 显式选择 MP31 矩阵路径，控制 SQMMA 发起与等待、操作数和累加器布局 | MP31；SQMMA 输入为 shared、输出为 fragment；显式 SQMMA 等待不替代搬运等待和跨 squad 通知 | [矩阵接口](../interface/mp31/gemm.md)、[矩阵布局](../interface/mp31/layout.md) |
| `T.alias_buffer` 与有序布局重注解 | 新增物理存储别名和按语句阶段解释布局的能力，同时适配公共 allocation、布局推断及流水版本 | 不分配或重排已有数据；显式地址、物理容量和同步仍须合法 | [缓冲区](../interface/common/buffers.md)、[布局注解](../interface/common/annotations.md)、[实现对照 P01/P02/P06](implementation_differences.md) |
| `T.make_robust_desc` | 声明源 global 地址的有效字节范围，对范围外读取补零 | 用于支持的普通读取和异步搬运；不保护目标写入，不用于 TME；范围大小不超过 `2**32-1` 字节 | [Robust 保护](../interface/common/robust.md) |
| `T.fast_div`、`T.fast_mod`、`T.fast_divmod` | 显式表达可复用预处理的快速整数商余数计算 | 仅标量 `int32`、被除数非负、除数为正；不替代任意带符号除法 | [数学接口](../interface/common/math.md#tfast_div) |
| `T.builtin_assume` | 向 MUSA 设备编译器提供假设信息，辅助设备代码优化 | 条件须为真实成立的标量布尔表达式；不是运行时断言，也不同于只影响 IR 推导的假设 | [编译器假设](../interface/common/annotations.md#tbuiltin_assume) |
| `T.c2d_im2col_1d/2d/3d` | 显式使用 MP31 TME 完成不同空间维度的卷积展开搬运 | MP31；源图像布局、目标区域与卷积参数须符合接口要求，显式形式由用户管理 barrier | [im2col](../interface/mp31/im2col.md) |
| `T.lsu_ld_cache_hint`、`T.lsu_st_cache_hint` | 显式选择 LSU 读写的缓存、coherency 及分配策略 | MP31；指针、类型、向量宽度和对齐须合法；缓存策略不提供同步或地址保护 | [LSU 缓存控制](../interface/mp31/memory.md) |
| `T.fma4`、`T.mixed_mul`、`T.mixed_exp2`、`T.fp8_to_fp16` | 提供额外的 packed 运算和混合精度转换入口 | 各接口仅支持规定的类型与向量宽度；混合精度直接输出的舍入可能与 FP32 计算后 cast 不同 | [Packed 数学](../interface/common/packed_math.md)、[MP31 混合精度](../interface/mp31/packed_math.md)、[转换](../interface/mp31/conversion.md) |
| `T.reduce_registers` | 直接对每线程物理 FP32 寄存器序列执行 sum/max | MP31；不是逻辑 fragment 归约，要求符合 count、batch 和线程分组约束 | [寄存器归约](../interface/mp31/reduce.md) |
| `T.atomic_and/xor/inc/dec` | 补充整数原子操作入口 | 以各接口的类型、作用域和内存顺序限制为准；不是所有整数宽度都可任意组合 | [原子接口](../interface/common/atomic.md) |
| `T.ldg128_peer`、`T.stg128_peer`、`T.peer_release_fence` 等 | 提供 peer 缓存访问、数据发布及融合通算所需的底层控制 | MP31；依赖可访问的 peer 地址、对齐与通信环境；数据传输、fence 和通知是不同步骤 | [Peer 与多 rank 操作](../interface/mp31/distributed.md) |
| `T.async_copy_commit_group`、`T.async_copy_wait_group`、`T.thread_async_copy` | 提供 MUSA 命名的异步提交、等待和低层发起入口 | `T.async_copy` 已提交；低层发起接口须按各自协议提交与等待，不能混淆所有权 | [异步搬运](../interface/common/async_copy.md)、[MP31 异步控制](../interface/mp31/async_copy.md) |

### 已有接口的扩展参数和语义

| 接口 | MUSA 扩展或适配 | 使用限制与详细说明 |
| --- | --- | --- |
| `T.copy` | 增加 `prefer_instruction`、`src_robust_desc`、内外缓存策略及 LSU 控制参数；支持同步、异步及 TME 路径选择 | 显式要求某条路径时必须满足其条件；LSU、TME、Robust 等控制不能任意混合；见[普通搬运](../interface/common/copy.md) |
| `T.async_copy` | 支持 Robust 源范围及 MUSA 发起、提交语义 | 发起并提交不代表已经完成，消费前仍须等待；见[异步搬运](../interface/common/async_copy.md) |
| `T.tma_copy` | 沿用接口名，适配为 MP31 TME，并增加内外缓存策略 | load 与 store 协议不同；tensor 秩、stride、对齐及 dtype 受限；不支持 cluster multicast；见[TME](../interface/mp31/tme.md) |
| `T.gemm(..., wg_wait=-1)`、`T.wait_wgmma(0)` | 兼容已有 MUSA 内核的延迟 SQMMA 写法 | 新代码优先用 `T.sqmma_gemm` / `T.wait_sqmma`；不表示支持 CUDA WGMMA，也不支持任意 pending-group 数；见[矩阵乘](../interface/common/gemm.md) |
| `T.unroll(..., unroll_factor=...)` | 支持指定部分展开因子 | 正编译期整数；不改变逻辑迭代次数，仍需评估代码大小和寄存器压力；见[循环](../interface/common/loop.md#tunroll) |
| `T.atomic_or` 等原子更新的 `memory_order` | 社区 CUDA 按请求的内存序选择 PTX 或 `cuda::atomic_ref` 实现；MUSA 更新包装接受但忽略该参数，增加区域更新支持也不改变这一点 | 原子更新不提供所请求的 release/acquire 顺序保证；迁移发布/消费协议时须重新安排适用的 fence 和通知。`atomic_load/store` 的独立 fence 路径须按各自规则使用；见[原子接口](../interface/common/atomic.md) |
| `T.fma2(..., rounding_mode=...)` | 社区 `T.fma2(x, y, z)` 没有该参数；MUSA 为 FP32 x2 增加默认 `rn` 及显式 `rn` / `rz` 舍入选择 | FP16/BF16 须保留 `rounding_mode=None`；改变 FP32 舍入方式后重新校验数值，不能将该参数直接用于社区版本；见[Packed FMA](../interface/common/packed_math.md#tfma2) |
| 浮点 `T.clamp` 的 NaN 处理 | 社区直接组合目标的 min/max，NaN 行为取决于目标实现；MUSA 显式保证输入或任一边界为 NaN 时传播 NaN | 包含 NaN 的输入或边界可能与原社区内核结果不同，迁移时须覆盖这些情况；见[clamp](../interface/common/math.md#tclamp) |

### 编译和运行时能力

除新增接口外，MT 还适配了公共布局推断、流水规划、向量化、host 调用和调优设备管理，并增加 MUSA 后端优化；机制和条件见[MUSA 与社区 TileLang 的实现对比](implementation_differences.md)。

| 能力 | 相对社区的 MUSA 适配或扩展 | 使用入口 |
| --- | --- | --- |
| MUSA target、设备代码、模块与 stream 执行 | 接入 MUSA SDK、driver、Torch MUSA tensor 和运行入口 | [安装](../guides/installation.md)、[执行后端](../interface/common/runtime.md) |
| MP31 自动 producer/consumer WS 与双 barrier 保护 | 在满足条件的流水中安排 MP31 搬运与计算分工，默认保留双 barrier 同步保护 | [MP31 编译选项](../interface/mp31/compiler_options.md)；不要通过关闭同步保护规避资源超限 |
| MUSA 指令与编译控制 | 提供 `tl.disable_sqmma`、`tl.disable_wmma`、`tl.enable_musa_tma_prefetch` 及 MUSA 向量化等选项 | [公共编译选项](../interface/common/compiler_options.md)、[MP31 选项](../interface/mp31/compiler_options.md)；禁用矩阵指令不保证一定存在 FMA 回退 |
| MTRTC 执行与编译接口 | 使用 MUSA 运行时编译库及 driver 加载执行，并提供 `tilelang.musa.mtrtc` 工具接口 | [MTRTC](../interface/common/mtrtc.md)；所需 SDK 库须可加载 |
| MUSA 分布式运行时 | IPC/VMM 资源、对称分配、DLPack 交换及 peer table 等基础能力 | [设备间通信](../interface/common/distributed.md)；资源生命周期、设备拓扑与通知协议仍需由应用管理 |

## 迁移示例

### 保留公共计算，修改设备入口

对于不依赖 CUDA 专用接口的逐元素计算，可以保留 `T.Parallel`、索引和表达式。下面展示入口改动；`func` 表示已有公共 DSL 内核。

```diff
 import torch
+import torch_musa
 import tilelang
-import tilelang.language as T
+import tilelang.musa.language as T

-a = torch.randn(4097, device="cuda")
-kernel = tilelang.compile(func, target="cuda", execution_backend="tvm_ffi")
+a = torch.randn(4097, device="musa")
+kernel = tilelang.compile(func, target="musa", execution_backend="tvm_ffi")
```

完整输入、尾块保护、编译调用与参考结果检查见[向量加法](../guides/quick_start.md)。如果原内核显式导入 `tilelang.cuda.language` 或 CUDA 专用辅助函数，仍需逐项替换，不能仅修改 target。

### 从普通 GEMM 迁移到显式 SQMMA 调度

建议先保留普通 `T.copy` + `T.gemm`，按[MP31 GEMM 示例](../guides/programming_model.md#mp31-gemm从搬运到流水线)验证 shared/fragment 数据流，再决定是否手动安排等待。以下片段位于 MP31 内核中，`A_shared`、`B_shared` 为已准备好的 `64×64` FP16 shared，`C_local` 为 `64×64` FP32 fragment。

```diff
-T.gemm(A_shared, B_shared, C_local, clear_accum=True)
+T.sqmma_gemm(A_shared, B_shared, C_local, clear_accum=True)
+T.wait_sqmma()
 T.copy(C_local, C)
```

两种写法均计算矩阵乘；显式写法必须在消费 `C_local` 或复用输入 shared 前完成等待。这里立即等待只是展示责任的变化，性能收益需要把独立工作安排到发起与等待之间再测量。完整内核见[SQMMA 接口示例](../interface/mp31/gemm.md#tsqmma_gemm)。

已有 CUDA WGMMA 内核还需要重新选择 MP31 布局、tile 和线程分工；`T.wait_sqmma()` 不是任意 WGMMA wait-group 协议的等价替换。

### 迁移 TMA 与缓存策略

普通搬运优先使用 `T.copy`，由编译器选择适用实现；显式 `T.tma_copy` 则按[TME 完整示例](../interface/mp31/tme.md#ttma_copy)重建 load barrier 和 store 等待顺序。迁移时分别检查：

1. global/shared 方向、区域连续性、地址对齐、tensor stride 和类型是否满足 TME 路径。
2. load 的 barrier 初始化、arrive、phase 与 wait 是否匹配；store 复用源 shared 前是否完成 `T.tma_store_wait(0)`。
3. 原内核是否依赖 cluster multicast；该路径在 MP31 不可用，需要重新组织 block 间数据复用。
4. 原 CUDA eviction/cache 提示是否有适用的 MUSA 策略；不能把缓存提示当作同步或传输完成通知。

### 处理没有等价路径的功能

若原算子依赖 block-scaled GEMM、TMEM 或 PDL，先按前面的“不支持”表改写算法数据流，再进行数值与性能验证。不能因 `T.gemm_blockscaled` 等名称可以导入，就把该算子列为 MUSA 已支持。

例如，block-scaled 输入可以先显式应用缩放，再尝试适用的 dense GEMM，但中间存储、舍入、融合程度与开销都会变化，需要采用原算子的精度要求重新验证。

### 修改测量后端

对已经编译、可调用的 `run_kernel`，把 CUDA graph 测量改为 MUSA event 测量：

```diff
-ms = do_bench(run_kernel, backend="cudagraph", device="cuda:0")
+ms = do_bench(run_kernel, backend="event", device="musa:0")
```

`do_bench` 从 `tilelang.profiler` 导入。该修改选择了不同测量方法，不能直接把前后的数值作为同一口径的加速比。完整测量方法和预热、缓存、输出分配要求见[性能指南](../guides/performance.md)。

## 覆盖场景与验证方法

以下链接对应仓库现有用例，用于查看具体的参数范围、生成代码检查和参考结果；它们是覆盖入口，不代表本页列出的所有功能组合或整套应用都已验证通过。

| 对照或扩展项 | 用例入口 |
| --- | --- |
| 公共前端、动态形状与视图 | [Frontend](../../../testing/musa/common/basic/test_common_frontend.py)、[Alias buffer](../../../testing/musa/common/basic/test_common_alias_buffer.py) |
| 普通、异步与 Robust 搬运 | [Copy](../../../testing/musa/common/basic/test_common_copy.py)、[Async copy](../../../testing/musa/common/basic/test_common_async_copy.py)、[Robust copy](../../../testing/musa/common/basic/test_common_robust_copy.py) |
| TME 选择、边界和 im2col | [选择](../../../testing/musa/mp31/tme/test_mp31_tme_copy_select.py)、[越界补零](../../../testing/musa/mp31/tme/test_mp31_tme_oob_zero_fill.py)、[im2col](../../../testing/musa/mp31/tme/test_mp31_tme_im2col.py) |
| GEMM 选择、显式等待与稀疏软件计算 | [GEMM 选择](../../../testing/musa/mp31/basic/test_gemm_select.py)、[SQMMA wait](../../../testing/musa/mp31/sqmma/test_mp31_sqmma_wait.py)、[Sparse FMA](../../../testing/musa/mp31/basic/test_sparse_gemm_fma.py) |
| TF32、快速除法与 MT 编译器假设 | [TF32](../../../testing/musa/common/basic/test_common_tf32_cast.py)、[Fast divmod](../../../testing/musa/common/basic/test_common_fast_divmod.py)、[Builtin assume](../../../testing/musa/common/basic/test_common_intrin.py) |
| Packed 与混合精度运算 | [FMA4](../../../testing/musa/common/basic/test_common_fma4.py)、[Mixed packed mul](../../../testing/musa/mp31/basic/test_mixed_packed_mul.py) |
| 执行后端与 stream | [MTRTC](../../../testing/musa/common/basic/test_common_mtrtc.py)、[TVM-FFI stream](../../../testing/musa/common/basic/test_common_tvm_ffi_stream.py) |
| 设备间通信 | [公共通信测试](../../../testing/musa/common/distributed/)、[Peer memory](../../../testing/musa/mp31/distributed/test_peer_memory.py) |

迁移一个算子时，先在配套环境中编译，再对目标形状、dtype、尾块及布局进行数值校验，最后在同一设备、输入、精度和测量方法下比较性能。编译通过、数值通过和性能达标应分别记录；单个测试通过不能代替完整应用验收。
