---
name: tilelang-musa
description: 面向 MUSA 的 TileLang 开发入口；用于选择编写、调试、正确性检查、测时或调优流程。
---

# TileLang-MUSA 开发入口

先根据任务选择所需资料，按需读取：

| 任务 | 阅读 |
| --- | --- |
| 环境与版本 | [环境](../references/environment.md) |
| 新写或迁移算子 | [编写](../references/authoring.md)与[正确性](../references/correctness.md) |
| 编译、运行或结果错误 | [故障定位](../references/debugging.md) |
| 测量延迟或加速比 | [测时](../references/benchmarking.md) |
| 优化已正确的实现 | [调优](../references/optimization.md) |
| 前向与反向 | [梯度](../references/gradients.md) |
| 解释性能上限 | [Roofline 条件](../references/roofline.md) |

确认目标安装包含 MUSA 后端，沿用任务指定的语义、UT 与 benchmark。交付时分别说明语法检查、设备正确性与性能验证的结果。

接口与参数以当前源码树的[接口参考](../../interface/index.md)为准；跨任务编排与独立评测见[Agent 工作流程](../agent-workflow.md)。
