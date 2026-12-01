# 算子知识索引

按当前任务和失败现象选择少量相关资料，先明确输入约定，再决定计算与存储组织。知识页提供候选方向；接口支持范围和实际收益通过当前版本的接口说明、测试与测量确认。

## 按算子类型查找

| 算子类型 | 首先明确 | 可研究的方向 | 接口入口 |
| --- | --- | --- | --- |
| 搬运、逐元素与简单融合 | shape、stride、广播、输出覆盖和边界 | 连续访存、减少中间存储与启动次数 | [搬运](../interface/common/copy.md)、[表达式](../interface/common/expressions.md) |
| GEMM 与后处理 | M/N/K、转置、输入及累加类型、后处理顺序 | tile、线程分配、数据复用、流水与融合 | [矩阵乘](../interface/common/gemm.md)、[MP31 矩阵接口](../interface/mp31/gemm.md) |
| 归约与 Softmax | 归约轴、累加类型、保留维度、数值稳定性 | 行分块、跨阶段归并、中间值复用 | [归约](../interface/common/reduce.md)、[MP31 归约](../interface/mp31/reduce.md) |
| 归一化与残差融合 | 归一化轴、epsilon、缩放参数、各输出含义 | 参数复用、残差及后处理融合 | [归约](../interface/common/reduce.md)、[数学运算](../interface/common/math.md) |
| Attention | Q/K/V 布局、head、mask、scale、变长及缓存语义 | 分块、在线归约、中间数据复用，分别测量 prefill/decode | [编程模型](../guides/programming_model.md)、[MP31 矩阵接口](../interface/mp31/gemm.md) |
| Top-k 与索引选择 | k、排序要求、最大/最小、并列规则和索引类型 | 全排序、分段选择与合并，包含完整阶段开销 | [循环](../interface/common/loop.md)、[表达式](../interface/common/expressions.md) |

归一化中 RMSNorm 与 LayerNorm 的统计量不同，应按任务语义选择参考实现。Attention 的不同 mask、变长和缓存形式分别验证。Top-k 同时检查索引、输出顺序及并列值规则。

## 按问题查找

| 问题 | 阅读入口 | 需要保留的证据 |
| --- | --- | --- |
| 环境或编译失败 | [环境](references/environment.md)、[故障定位](references/debugging.md) | 实际安装路径、版本、最小输入与完整错误 |
| 数值不一致 | [正确性](references/correctness.md) | 失败输入、误差位置、累加及输出类型 |
| 性能退化 | [测量](references/benchmarking.md)、[调优](references/optimization.md) | 相同条件下的逐用例配对数据与源码差异 |
| 布局或数据转换问题 | [编程模型](../guides/programming_model.md)、[布局接口](../interface/common/layout.md) | 逻辑索引、真实 stride、存储范围和消费顺序 |
| 需要讨论性能参照 | [Roofline](references/roofline.md) | 工作量、数据量、参数来源和计时范围 |

## 设计 microbenchmark

先确定要回答持续吞吐、依赖延迟还是缓存复用问题，再选择工作量和并发度。保留输出等可观察结果，避免待测计算被消除。记录预热、重复次数和输入规模，检查启动开销是否主导结果。

缓存实验应说明工作集和复用方式。根据设计的操作或字节数解释测量；把模型参数用于实际算子前，再用代表性输入验证其解释力。具体方法见[性能测量](references/benchmarking.md)和[Roofline 条件](references/roofline.md)。
