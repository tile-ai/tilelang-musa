# MUSA 与社区 TileLang 的实现对比

本页比较 MUSA 与社区 TileLang 对同类能力的实现方式。对于社区共用的语言和编译机制，说明 MUSA 发行版的复用与改动；对于 CUDA 专用机制，说明 MUSA 的对应实现和限制。功能支持、MT 扩展及迁移方法见[功能对比](feature_differences.md)。

## 对比范围

比较对象是社区 [v0.1.16](https://github.com/tile-ai/tilelang/tree/v0.1.16) 与本仓库 MUSA 0.1.16 的对应实现。MUSA 目标范围为本版已注册的 MP31；CUDA 一侧按具体 SM 及功能条件理解，不假定所有 CUDA 设备具有相同能力。

对比范围包含：

- 公共 Python 语言、IR、布局、算子、分析、编译、JIT、缓存、调优、测量、工具及 Carver 入口。
- 公共 C++ 算子、布局、分析辅助、变换、host 代码生成与运行时辅助。
- CUDA Python/C++ 后端、CUDA/CuTeDSL 的编译与执行包装、设备模板、intrinsic 和 driver stubs；包括位于公共目录中的 CUDA 专用包装。
- 根构建与打包配置、CMake 模块、运行/构建依赖声明、TVM 与 CUTLASS 子模块引用。

其他后端专属能力、测试/示例/benchmark、文档和 CI 流程不在本页的实现对比范围内。TVM、TVM-FFI、SDK 和 CUTLASS 等外部项目仅比较 TileLang 使用的依赖与调用边界，不宣称完成这些项目全仓库的实现审计。

下文按公共能力与 CUDA 后端机制分组，每项给出社区实现、MUSA 对应实现或缺失、适用条件及使用影响。源码链接用于核查机制，具体 shape、dtype、布局和参数组合的支持情况需结合接口限制与运行验证判断。

## MUSA 对社区公共能力的复用与改动

社区链接指向比较版本的源码；“MUSA / 本发行版”链接指向本仓库。专题覆盖的是实现机制，接口限制仍以对应 API 页面为准。

| 编号与社区能力 | 社区实现 | MUSA / 本发行版实现差异 | 对使用和验证的影响 |
| --- | --- | --- | --- |
| P01：语言、类型、tile op 与张量元数据 | 通过 Python DSL 构造公共 IR 与 tile op，`view/reshape` 描述已有 buffer 的形状和步长；eager 参数绑定从传入 tensor 提取元数据。参见[语言公共层](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/language)、[tile op](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/tileop)。 | 继承公共语法和大部分定义；默认 facade 改为 MUSA。新增 `T.alias_buffer`，扩展有序布局注解；eager builder 对 sub-byte tensor 使用逻辑 shape/stride，而非直接按底层打包 tensor 的物理形状解释 | `view/reshape` 属于继承能力，`alias_buffer` 属于 MT 新增入口；打包类型与普通 tensor 的元数据不能混同。见[语言实现](../../../tilelang/language/customize.py)、[eager builder](../../../tilelang/language/eager/builder.py) |
| P02：布局推断、别名与物理布局逆映射 | 用 block 级 `layout_map` 声明布局，再沿算子依赖传播推断 fragment 布局；布局求逆使用现有 IterMap 分析，注解不带按语句顺序切换的覆盖机制。参见[布局推断](https://github.com/tile-ai/tilelang/tree/v0.1.16/src/transform/layout_inference)、[Layout](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/layout/layout.cc)。 | 新增显式 alias 布局传播和按语句顺序生效的 manual overlay，手动 fragment 映射保留当前参与线程范围；对 padded 正 stride 布局尝试经验证的逆映射，并在非双射映射中增加物理位置回映射 guard；可选组件快照与不可变布局寄存器计数缓存减少候选试探开销 | 布局声明时机和物理映射规则发生变化，会影响别名、重注解、padding 及编译开销。见[显式 alias](../../../src/transform/layout_inference/explicit_alias_layout.cc)、[推断](../../../src/transform/layout_inference/layout_inference.cc)、[逆映射](../../../src/layout/layout.cc)、[循环划分](../../../src/transform/loop_partition.cc) |
| P03：软件流水规划与注入 | 根据循环内读写依赖安排 stage/order，再注入多版本 buffer 与流水 prologue、稳态和 epilogue；copy 是否异步影响调度。参见[规划](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/transform/pipeline_planning.cc)、[注入](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/transform/inject_pipeline.cc)。 | 增加显式 async-copy group 的独立规划，追踪发起、commit、wait 与消费者；通过后端能力查询排除不能执行原始异步传输的 copy。注入时将 alias view 和相关布局元数据随 backing buffer 一起版本化 | 搬运中包含 dtype 转换不能直接当成原始 async copy；stage 数、commit group 数和视图地址是不同概念。见[规划实现](../../../src/transform/pipeline_planning.cc)、[版本注入](../../../src/transform/inject_pipeline.cc)、[copy 能力查询](../../../src/op/copy.cc) |
| P04：向量化与地址连续性证明 | 通过符号化索引分析选择向量宽度，再将适用的循环与访存改写为向量 IR；不满足连续性和类型约束时保留较窄或标量路径。参见[loop vectorize](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/transform/loop_vectorize.cc)、[IR vectorize](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/transform/vectorize_loop.cc)。 | 在符号证明之外增加有界 lane 连续性证明；在外层循环、线程及分支范围内证明后才构造 Ramp，处理显式 alias 的物理 offset，避免重复应用 stride。原子向量访问检查每组地址的对齐和适用作用域，另修复 broadcast 提升时的 store predicate 保留 | 只在已证明连续、对齐且类型支持时向量化；不能把 Select/gather 任意强制转为连续访存。见[连续性证明](../../../src/transform/loop_vectorize.cc)、[IR 改写](../../../src/transform/vectorize_loop.cc)、[predicate](../../../tilelang/transform/hoist_broadcast_values.py) |
| P05：归约、reducer 生命周期与物理方案 | 检查 reducer 的初始化、更新和 finalize 生命周期，根据布局推导线程参与及物理存储方案，再调用公共归约 lowering 完成结果写回。参见[公共归约模板](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/backend/common/op/reduce.h)、[reducer 物化](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/transform/reducer_plan_materialize.cc)。 | 保留公共生命周期检查与方案推导；归约结果写回时同时检查物理寄存器索引，不能只比较线程所有权。窄存储无法满足显式 batch 时回退到全参与线程方案 | 同样的逻辑归约可能需要额外布局复制或更宽存储，不能从逻辑 shape 推断物理开销。见[写回判断](../../../src/backend/common/op/reduce.h)、[batch 回退](../../../src/transform/reducer_plan_materialize.cc) |
| P06：存储规划、tile lowering 与 shared 复用 | 按 buffer 使用范围规划分配位置，tile lowering 根据布局改写 buffer 和索引，后续 storage rewrite 与 shared allocation 合并处理存储复用。参见[分配位置](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/transform/plan_update_buffer_allocation_location.cc)、[tile lowering](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/transform/lower_tile_op.cc)。 | 分配移动只由原始 allocation 持有者拥有，alias 不再次分配；按显式布局所需物理容量预留 backing storage，跨 stage 布局变换保留实际 stride 与 padding；access pointer 使用 Buffer 的真实 offset 计算 | 保留视图关系、stage 间隙和容量约束，不等于支持任意 alias/swizzle 组合。见[allocation 所有权](../../../src/transform/plan_update_buffer_allocation_location.cc)、[容量与 stride](../../../src/transform/lower_tile_op.cc)、[pointer offset](../../../src/op/utils.cc) |
| P07：host/device 拆分和 launch ABI | 把设备区域拆成 device 函数和 host 调用，根据 target 属性及设备类型判断返回状态 ABI；launch lowering 使用原设备函数参数生成调用。参见[拆分](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/transform/split_host_device.cc)、[launch lowering](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/transform/lower_device_kernel_launch.cc)。 | 错误返回能力按 target 查询，MUSA GPU 不因使用 ExtDev 编号而误用 CPU status-return ABI；重复 DeclBuffer 保留 data pointer 但更新声明身份。MUSA launch wrapper 启用未使用设备标量参数裁剪，保留 host launch/descriptor 所需信息；只读分析追踪 handle alias 和外部函数写入 | host 参数、设备 ABI 参数和 descriptor 依赖不能仅按 Python 签名一一等同。见[拆分实现](../../../src/transform/split_host_device.cc)、[公共 launch](../../../src/transform/lower_device_kernel_launch.cc)、[MUSA wrapper](../../../src/musa/transform/lower_device_kernel_launch.cc)、[只读分析](../../../src/transform/annotate_read_only_params.cc) |
| P08：后端注册、target 和语义检查 | 由 BackendModule 集中注册 target、pass pipeline、device/host codegen 和执行后端；公共 lower 入口在执行流水线前做语义检查。参见[后端框架](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/backend)、[lower 入口](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/engine/lower.py)。 | 扩展 RuntimeDevice、adapter/cache factory、懒加载 pipeline、target 探测优先级和 inspection hook；局部索引检查允许后端提供线程内投影判断，默认检查仍保留。导入 TileLang 时在 TVM/FFI 记录 Torch 支持前尝试注册 `torch_musa`；MUSA 以自己的 manifest 选择目标和执行实现 | 发现 MUSA 设备不等于任意 MP 架构都可编译；不能绕过语义检查把分布式 fragment 当 local 使用。见[导入顺序](../../../tilelang/__init__.py)、[注册](../../../tilelang/musa/backend.py)、[RuntimeDevice](../../../tilelang/backend/runtime_device.py)、[局部索引检查](../../../tilelang/analysis/parallel_local_index_checker.py) |
| P09：JIT、eager 调用与执行包装 | eager 调用先绑定参数并生成特化 key，再选择缓存 kernel 和执行 adapter；TVM-FFI adapter 缓存一个 executable，Cython 使用既定的源码与设备 provider。参见[JIT](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/jit/__init__.py)、[TVM-FFI adapter](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/jit/adapter/tvm_ffi.py)。 | 对纯位置参数 eager 调用缓存编译参数和运行时元数据绑定，不持有输入 tensor；shape/stride/dtype/device 改变时重新走绑定。TVM-FFI 可按运行设备保存 executable；公共 Cython 包装增加可替换的 source/compiler/device provider，由 MUSA 子类接入 | 优化发生在 host 调用开销，不代表 GPU 内核本身加速。显式 stream 与 DLPack 转换由 MUSA adapter 协调。见[eager 缓存](../../../tilelang/jit/__init__.py)、[公共 adapter](../../../tilelang/jit/adapter/tvm_ffi.py)、[MUSA adapter](../../../tilelang/musa/adapter/tvm_ffi.py) |
| P10：kernel 缓存、并行编译与 autotune | 公共缓存负责查找和重载编译产物，autotune 枚举候选并编译、校验和测量；CUDA 另提供 grouped compilation 和多 GPU benchmark 模式。参见[缓存](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/cache)、[调优](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/autotuner)。 | 公共候选搜索、并行编译和多根缓存框架继续使用；`tvm_ffi`、`cython` 继续使用公共缓存，`mtrtc` 通过后端注册的 cache factory 处理专用产物的存储和重载；调优 worker 用 RuntimeDevice 绑定 MUSA 设备。CUDA grouped compilation 和跨 CUDA GPU benchmark 的条件没有扩展为 MUSA 多卡模式 | “支持 autotune”不等于支持社区所有调优加速模式。见[cache dispatch](../../../tilelang/cache/__init__.py)、[结果存储](../../../tilelang/autotuner/param.py)、[worker 与模式限制](../../../tilelang/autotuner/tuner.py) |
| P11：Profiler、tensor 供应与设备事件 | 公共 Profiler 生成校验 tensor 并调用测量后端；CUDA 路径使用 Torch CUDA 设备、事件、同步及其 profiler/graph 计时实现。参见[Profiler](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/profiler)、[device 工具](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/utils/device.py)。 | 公共校验与测量工作流通过 RuntimeDevice 注入 tensor device、event、同步和 seed；MUSA event / Torch MUSA profiler 的计时单独实现，不调用 CUDA event/CUPTI/graph 路径 | `cupti` 兼容名称在 MUSA 中不是 CUDA profiler；切换计时后端需重新统一口径。见[设备注册](../../../tilelang/musa/runtime.py)、[MUSA 测量](../../../tilelang/musa/profiler.py) |
| P12：诊断、instrumentation 和工具 | 通过公共 IR、源码、instrumentation 和 autodd 工具定位问题；Pass Visualizer 固定调用 CUDA prologue，布局显示读取推断得到的 fragment 布局。参见[分析与工具](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/tools)、[instrumentation](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/instrumentation)。 | 公共 IR、源码、autodd 和事件框架保留；Pass Visualizer 经后端 hook 运行 MUSA 实际流水线，不导入 CUDA 专属 pipeline；布局显示允许按阶段收集 fragment，并跳过不适合二维绘图的形状；测试 helper 新增 MUSA 条件 | 工具入口存在不证明待分析内核支持 MUSA；可视化与性能数据要对应实际后端。见[viewer](../../../tilelang/tools/pass_visualizer/viewer.py)、[layout visual](../../../tilelang/analysis/layout_visual.py) |
| P13：其他公共 IR、分析和变换辅助 | 公共 pass 实现简化、访存合法化、storage rewrite 和 host 代码生成等基础步骤，由各后端选择顺序，并在适用位置查询 target 和配置。参见[公共变换](https://github.com/tile-ai/tilelang/tree/v0.1.16/src/transform)、[公共 C 代码生成](https://github.com/tile-ai/tilelang/tree/v0.1.16/src/backend/common/codegen)。 | 多数公共简化、访存安全检查、storage rewrite、host 代码生成与辅助定义直接保留；数学 intrinsic 新增 `musa.FLowerIntrinsic` 注册。是否运行某 pass 由 MUSA pipeline 决定，不能把全部公共源码当成无条件启用 | 同一公共 pass 还可能按 target、PassContext 或输入结构分支；实际执行顺序见下节 |
| P14：构建、包和外部依赖边界 | 使用后端 CMake 开关选择编译源和工具链，包名为 `tilelang`，源码与包映射包含 CUTLASS 依赖；CUDA 也有动态加载 stub 机制。参见[CMake](https://github.com/tile-ai/tilelang/blob/v0.1.16/CMakeLists.txt)、[打包](https://github.com/tile-ai/tilelang/blob/v0.1.16/pyproject.toml)。 | 增加 `USE_MUSA` 和 MUSA stubs 构建；发行包改为 `tilelang_musa` 并带 MUSA 修订号，TVM 指向 MUSA 仓库；移除 CUTLASS 子模块及其打包映射，不在导入时探测 CUTLASS/CK。MUSA stub 首次 API 调用再加载真实库 | 保留 CUDA 源文件不等于此发行包可直接复现社区 CUDA wheel；实际执行仍需配套 SDK/driver/FFI。见[构建](../../../src/musa/CMakeLists.txt)、[依赖声明](../../../.gitmodules)、[环境](../../../tilelang/env.py)、[安装](../guides/installation.md) |
| P15：Carver / Roller 自动配置 | Carver 按目标架构设备模型分析计算图和资源，再由 Roller 策略产生候选配置。参见[Carver](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/carver)。 | 源码保留，但 `get_arch` 没有 MUSA 分支，当前架构自动推断也没有 MUSA 模型 | 不能把源码保留或公共 autotune 支持写成 Carver 已适配 MUSA；可显式提供候选配置再做公共 autotune。见[架构选择](../../../tilelang/carver/arch/__init__.py) |

## MUSA 与社区 CUDA 后端的实现对照

CUDA 的 SM70/75/80、Hopper、Blackwell、CuTeDSL 路径分别有适用条件。MUSA 在相似功能上重实现，并不意味着对应 CUDA pass、指令、descriptor 和执行 ABI 可以互换。

| 编号与社区 CUDA 能力 | 社区实现 | MUSA 的对应实现或缺失 | 主要影响与限制 |
| --- | --- | --- | --- |
| C01：target、后端与 pass pipeline | 根据 CUDA target 与 SM 能力选择注册的 pipeline，组合公共编译步骤和 CUDA 专属调度、指令及同步变换。参见[CUDA pipeline](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/cuda/pipeline.py)、[backend](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/cuda/backend.py)。 | [MUSA pipeline](../../../tilelang/musa/pipeline.py)、[target](../../../tilelang/musa/target.py) 独立注册，复用公共 pass，插入 MUSA 的类型、访存和同步变换 | 不执行 CUDA pipeline；自动探测使用当前 MUSA device 的架构信息，已注册支持范围为 MP31 |
| C02：SIMT copy、TMA、descriptor、缓存及 L2 | CopyAnalysis 根据源目标区域、类型、布局和硬件能力选择 SIMT、cp.async 或 TMA；TMA 使用 CUDA tensor map descriptor 编码形状和 stride。参见[CUDA copy](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/op/copy.cc)、[copy analysis](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/op/copy_analysis.cc)、[TMA layout](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/op/tma_layout.cc)。 | [MUSA copy](../../../src/musa/op/copy.cc) 根据存储、连续性、类型、布局等选择 SIMT/async/TME；[TME lowering](../../../src/musa/transform/lower_tme.cc) 及 MP31 template 使用 MUSA descriptor、barrier 和缓存策略；另有 MUSA 的 L2/LDG-STG lowering | 沿用 `tma_copy` 名称，实际不是 CUDA tensor map；bulk/tensor 分支和裸指针支持有条件，gather4/scatter4、cluster multicast 没有对应入口 |
| C03：cp.async 分组与等待 | PTX async injector 把适用 global→shared 搬运改写为 cp.async，并以 commit group 和 wait group 组织提交与完成等待。参见[PTX async injector](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/transform/ptx_async_copy_injector.cc)。 | [MUSA injector](../../../src/musa/transform/async_copy_injector.cc)、[lower](../../../src/musa/transform/lower_async_copy.cc)、[merge](../../../src/musa/transform/merge_async_copy.cc) 和 guard 合并构成自己的异步实现 | wait 按实际物理提交组处理，不能把逻辑 stage 数直接当 pending group 数；MUSA 不具有 CUDA cp.async→mbarrier 绑定指令，WS 需完成搬运后再发出相应到达通知 |
| C04：dense MMA/WGMMA、矩阵布局和寄存器 ABI | 根据 SM、数据类型和操作数存储选择各代 MMA 或 WGMMA 实现，再按对应指令形状构造 shared 与寄存器 fragment 布局。参见[CUDA GEMM 选择](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/op/gemm.cc)、[Python 实现](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/cuda/op/gemm) 与 [intrinsic 布局](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/cuda/intrinsics)。 | [MP31 SQMMA](../../../src/musa/op/gemm/mp31_sqmma.cc)、[WMMA](../../../src/musa/op/gemm/mp31_wmma.cc)、[选择器](../../../src/musa/op/gemm.cc) 和 [MUSA 布局](../../../tilelang/musa/layout.py) 对应矩阵计算；另提供有条件的 FMA | SQMMA 要求 shared/shared→fragment；WMMA 支持适用的 shared/shared 或 fragment/fragment。CUDA 各代 MMA/WGMMA 的 shape、lane 和等待组不能直接对应 |
| C05：sparse 与 block-scaled 矩阵计算 | 在适用的 SM 上，压缩输入和元数据送入 sparse MMA/WGMMA；block-scaled GEMM 另外传入 scale 并调用相应硬件矩阵路径。参见[CUDA sparse](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/op/gemm_sp.cc)、[block-scaled](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/op/gemm_blockscaled.cc)。 | [MUSA sparse](../../../src/musa/op/gemm_sp.cc) 为受限的同步软件 FMA；MUSA 未注册 block-scaled GEMM 实现 | 稀疏接口可用不代表 sparse SQMMA 硬件加速；block-scaled 公共名称可导入但编译路径缺失 |
| C06：自动/显式 WS schedule、producer/consumer 与寄存器分配 | 在适用条件下自动生成或接收显式 WSSchedule，物化线程分工，再改写 producer/consumer 与多版本 buffer；末端处理 CUDA warpgroup 寄存器分配。参见[AutoSchedule](https://github.com/tile-ai/tilelang/tree/v0.1.16/src/cuda/transform/auto_schedule)、[schedule materialization](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/transform/materialize_ws_schedule.cc)、[producer/consumer](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/transform/producer_consumer_ws.cc)。 | [MUSA producer/consumer](../../../src/musa/transform/producer_consumer_ws.cc) 与[多版本 buffer](../../../src/musa/transform/multi_version_buffer_rewriter.cc) 独立实现；不运行 CUDA AutoWarpSpecialization、MaterializeWSSchedule、AnnotateWarpGroupRegAlloc | 支持 MP31 自动 WS 不等于支持社区 WSSchedule/role-based scheduler 或 CUDA warpgroup 寄存器重分配；公共 schedule 对象存在也不证明会被 MUSA 消费 |
| C07：mbarrier、proxy fence、线程子集同步 | 在支持的设备上把 shared barrier 降为硬件 mbarrier，并通过 async proxy fence 等步骤衔接普通 shared 访问和异步操作的可见性。参见[CUDA barrier lowering](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/transform/lower_shared_barrier.cc)、[proxy fence](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/transform/inject_fence_proxy.cc)。 | [MUSA TME lowering](../../../src/musa/transform/lower_tme.cc)、[部分线程同步](../../../src/musa/transform/lower_partial_thread_sync.cc)、[MP31 barrier](../../../src/tl_templates/musa/mp31/barrier.h) 及默认双 barrier WS 协议 | 使用 MUSA 的计数、phase、等待及可见性规则，不能复制 CUDA fence/barrier 序列后仅改接口名；双 barrier 会消耗更多物理 barrier 资源 |
| C08：Blackwell TMEM、TCGEN05、2SM、scale 搬运及 fence | 在 Blackwell 路径中分配和初始化 TMEM，将相关矩阵计算、数据/scale 搬运及 2SM 操作降为 TCGEN05 系列指令并插入相应 fence。参见[TMEM lowering](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/transform/lower_shared_tmem.cc)、[2SM](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/transform/lower_blackwell_2sm.cc)、[TCGEN05 templates](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/tl_templates/cuda/tcgen_05.h)。 | 无对应 MUSA 路径 | 需要按 shared/fragment 与 MP31 矩阵指令重新组织算法，不能解释为自动降级到 SQMMA |
| C09：cluster、PDL 和 CUDA persistent-block 变换 | 在适用设备上提供多 CTA cluster 的 shared 访问与同步、PDL 提前触发及依赖等待；另有将 block 执行改写为持久化形式的 CUDA pass。参见[cluster](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/cuda/language/cluster.py)、[PDL](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/transform/lower_pdl.cc)、[persist pass](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/transform/persist_threadblock.cc)。 | 不运行这些 CUDA 变换，没有 cluster/PDL 的 MUSA 等价执行路径 | 公共 `T.Persistent` 循环仍可用于适用场景，但与 CUDA 专属 PersistThreadblock pass 不同；跨 block 或跨 kernel 协议需重新设计 |
| C10：归约、scan、fill、transpose 和原子访问 | 公共归约、scan 等算法调用 CUDA 的 warp/shared 操作；适用的原子更新通过 PTX 或 `cuda::atomic_ref` 按 `memory_order` 选择顺序。参见[CUDA op](https://github.com/tile-ai/tilelang/tree/v0.1.16/src/cuda/op)。 | [MUSA op](../../../src/musa/op/) 复用适用公共算法，用 MUSA 的 warp、shared、atomic 和 packed reduction 实现设备步骤；更新类原子包装忽略 `memory_order`，load/store 通过单独的 fence 路径处理内存序。 | 原子性与发布顺序须分别核对，不能依赖被忽略的 `memory_order` 保留 CUDA 的 release/acquire 协议；还需检查 NaN、累加精度和向量宽度。 |
| C11：数学、类型、RNG、warp/矩阵 intrinsic 与 debug | 标量与 packed 数学、类型转换和 warp 操作降为 CUDA C/PTX；随机数使用 cuRAND，矩阵访存使用相应硬件 intrinsic。公共 `fma2` 没有舍入参数，`clamp` 直接组合 min/max。参见[CUDA language](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/cuda/language)、[CUDA templates](https://github.com/tile-ai/tilelang/tree/v0.1.16/src/tl_templates/cuda)。 | [MUSA language](../../../tilelang/musa/language/) 与 [MUSA templates](../../../src/tl_templates/musa/) 实现适用操作；随机数在向量化前保留逻辑采样范围，之后形成 MUSA draw。兼容 ldmatrix/stmatrix 通过普通访存和 shuffle 实现位布局交换；packed FP32 FMA 通过注解传递舍入选择，浮点 clamp 使用 MUSA intrinsic 保证 NaN 传播。 | 不是 PTX 指令逐条翻译；TF32 舍入、低精度 packed 运算及 RNG 结果不能默认逐位等价；CUDA prefetch 与 `clamp_symmetric` 等专用入口无直接 MUSA 实现 |
| C12：CUDA C/PTX codegen、module/runtime 和懒加载 driver | 生成 CUDA C 和 PTX intrinsic，编译产物通过 CUDA runtime/driver 模块加载和启动；stub 按需动态解析真实 CUDA 库。参见[CUDA codegen](https://github.com/tile-ai/tilelang/tree/v0.1.16/src/cuda/codegen)、[runtime](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/runtime.cc)、[stubs](https://github.com/tile-ai/tilelang/tree/v0.1.16/src/cuda/stubs)。 | [MUSA C codegen](../../../src/musa/codegen/codegen_musa.cc)、[intrinsic rules](../../../src/musa/codegen/intrin_rule_musa.cc)、[runtime](../../../src/musa/runtime.cc) 和 [stubs](../../../src/musa/stubs/) 使用 MUSA 类型、模板及 API | stub 的动态加载模式属于社区已有思路的 MUSA 适配；不能用 CUDA cubin/PTX/module 对象代替 MUSA 编译产物 |
| C13：NVCC、NVRTC、Cython / TVM-FFI 与 launch 包装 | 离线设备编译调用 NVCC，运行时编译调用 NVRTC；Cython 和 TVM-FFI 提供 host 参数交换、输出分配与 launch 包装。参见[NVCC](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/contrib/nvcc.py)、[NVRTC adapter](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/jit/adapter/nvrtc) 及公共执行包装。 | [MUSA compiler](../../../tilelang/musa/compiler.py)、[Cython](../../../tilelang/musa/adapter/cython.py)、[TVM-FFI](../../../tilelang/musa/adapter/tvm_ffi.py)、[MTRTC](../../../tilelang/musa/adapter/mtrtc/) 提供对应调用链 | 同名 Cython/TVM-FFI 是公共调用框架，编译器、stream、输出分配与设备句柄按后端实现；MTRTC 是运行时编译适配，不是 NVRTC 全部配置的等价替代 |
| C14：CuTeDSL 代码生成、运行包装和 intrinsic 库 | 使用独立的 CuTeDSL codegen 生成其执行代码，再经专用 adapter 与 intrinsic 库运行相应 CUDA 功能。参见[CuTeDSL backend](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/cuda/cutedsl_backend.py)、[库](https://github.com/tile-ai/tilelang/tree/v0.1.16/tilelang/contrib/cutedsl)。 | 无 MUSA CuTeDSL 执行路径 | 本仓库保留相关社区代码，不能据此将 CuTeDSL 专用能力列为 MUSA 支持 |

社区 host-mapped buffer 路径位于公共目录，但有 target/backend gate；本版[校验器](../../../tilelang/engine/host_mapped.py)仍只接受 CUDA/Ascend 的指定后端，不接受 MUSA。这也是“公共源码保留但目标能力缺失”的例子。

## 编译流水线为什么不同

两侧都使用公共布局推断、tile lowering、storage rewrite、host/device 拆分等基础步骤，区别在这些步骤前后插入哪些后端处理，以及何时将操作转为设备指令。

| 阶段 | 社区 CUDA | MUSA |
| --- | --- | --- |
| 输入与调度准备 | launch materialization、device-bound TMA 识别；在支持 TMA 且未禁用 WS 时运行 CUDA 自动/显式 schedule 与 producer/consumer 变换 | TF32 常量处理、随机数 scope 保留、运行时指针 TME 标记、LSU 提示准备；适用时运行 MP31 producer/consumer 变换 |
| 软件流水与布局 | CUDA 在规划前先展开显式请求展开的循环；随后规划/注入流水、布局推断和 reducer 物化 | 不照搬 CUDA 的这一步提前展开顺序；增加旧 SQMMA 布局解释、IEEE reciprocal 与 WMMA 布局准备，再执行公共推断和物化 |
| tile op lowering 后 | L2 persistence、公共 cast 解耦和合法化；随后处理 TMEM、shared barrier 和适用的 TMA barrier 合并 | 显式异步 copy、TME intrinsic、MUSA L2、shared 更新向量化、cast 解耦、FP4 访存合法化和可选的 late vectorize planner |
| 地址、类型与低层访存 | 公共 flatten/index bitwidth/vectorize，之后 LDG-STG 与 Hopper intrinsic | 可选跳过 index promotion；增加 single-sided vectorize、legacy async、Robust、LSU 与 LDG-STG lowering；快速商余数在 host/device 拆分前处理 |
| 最终同步与调用 | proxy fence、shared sync、TCGEN05 fence、warpgroup reg allocation、公共 launch lowering，以及 CUDA PersistThreadblock | shared sync、MP31 partial sync、async 合并与 guard 合并；MUSA launch lowering 启用设备无用标量裁剪 |

例如，Robust 保护放在 LDG lowering 前，避免后续访存变换丢失源范围；快速商余数标记保持到较后阶段，允许商余数共享计算并保留 host 侧预处理。这类差异改变编译结果，不能由 Python API 是否同名判断。

## 三类需要明确区分的实现结果

### 公共机制保留，但增加正确性或编译优化

别名 allocation 所有权、跨 stage 的 view 地址、带 padding 的布局逆映射、归约写回寄存器索引、显式 async 分组和有界向量化证明，都是公共实现相对比较版本的变化。它们应作为本发行版的实现差异说明，而不是只统计 MUSA dialect 的新增函数。布局推断剪枝等可选优化还需要注明开关，不能在没有测量时给出性能收益结论。

### 功能相近，但使用独立硬件机制

TMA→TME、MMA/WGMMA→适用的 SQMMA/WMMA、CUDA barrier→MP31 barrier、NVRTC→MTRTC 均需要比较数据布局、发起/完成条件和资源限制。例如 MUSA 的 ldmatrix 兼容实现使用 shared 访存和 shuffle 交换原始位模式，源码接口保留 PTX 风格名称，也不能据此推导存在原生同名矩阵访存指令。见[矩阵访存实现](../../../src/tl_templates/musa/common/matrix_memory.h)。

### 社区公共入口存在，但 MUSA 的实现链未接通

典型项目包括 `gemm_blockscaled`、host-mapped buffers、Carver 的 MUSA 架构模型、CUDA WSSchedule materialization、CUDA grouped compilation 和多 GPU benchmark 模式。对这些项目，需要定位缺少的注册、target gate 或 pipeline 步骤，不能只用 `hasattr`、可导入名称或文件是否存在判定支持。

## MT 扩展实现

除上述社区公共层和 CUDA 能力的对应实现外，MT 还增加了存储表达、访存控制和编译优化等能力。它们既包括已有功能的 MUSA 适配，也包括新增机制：

| 类型 | 实现与作用 | 边界 |
| --- | --- | --- |
| 新增存储表达 | `alias_buffer`、有序重注解和[显式 alias 布局传播](../../../src/transform/layout_inference/explicit_alias_layout.cc) | 不搬运数据，必须维持同一物理存储解释与有效地址；不是任意 alias 操作保证 |
| 新增访存控制 | [Robust lowering](../../../src/musa/transform/lower_robust_copy.cc)、[LSU cache lowering](../../../src/musa/transform/lower_lsu_cache_hint.cc) | 源范围保护与缓存提示是不同机制；不替代目标边界或同步 |
| 新增编译优化 | [single-sided vectorize](../../../src/musa/transform/vectorize_single_side.cc)、[late vectorize](../../../src/musa/transform/late_vectorize_planner.cc)、[shared update grouping](../../../tilelang/musa/transform/shared_update_vectorize.py) | 依赖连续性、类型和合法向量宽度；`tl.enable_musa_burst` 为可选设置，性能应实测 |
| 新增商余数入口与 lowering | [fast divmod](../../../src/musa/transform/lower_fast_divmod.cc) 根据条件准备 host/device 辅助计算 | 公开入口仅支持非负被除数、正除数的标量 int32，不能替代任意整数除法 |
| 新增矩阵和显式调度入口 | MP31 SQMMA/WMMA、布局、TCE/LMA 控制及 mixed packed math | 适用架构、SDK、shape、dtype、布局和等待协议分别受限 |
| 通算资源适配 | [IPC/VMM、对称分配与 DLPack](../../../tilelang/musa/distributed/)、[设备运行时](../../../src/musa/distributed_runtime.cc) | 传输、fence、通知、跨 rank 会合及资源生命周期须分别安排；不等价于直接兼容 CUDA/NVSHMEM 对象 |

这些实现的用户用法继续查阅[MT 扩展特性](feature_differences.md#mt-扩展特性)，不在此重复接口签名。

## 证据与验证

各专题中的社区与 MUSA 源码链接用于核对注册、调用链、算法及硬件机制。相同源码可能包含 target 条件，保留的 CUDA 文件也不表示 MUSA 会执行该路径；支持结论需结合后端注册和实际流水线判断。

数值与性能验证入口见[覆盖场景](feature_differences.md#覆盖场景与验证方法)。编译通过、数值通过和性能达标分别记录，具体算子仍需在目标设备上验证形状、类型、布局与同步条件。
