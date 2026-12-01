---
name: writing-tilelang-musa-kernels
description: 编写或迁移 TileLang-MUSA 算子，明确输入语义、索引、边界和调用接口。
---

# 编写 TileLang-MUSA 算子

先读[环境](../references/environment.md)和[编写方法](../references/authoring.md)。从用户给出的参考实现与测试定义功能，再选计算模式相近的公开例程。

先完成简单版本，用[正确性方法](../references/correctness.md)检查典型输入和尾块。确认输出后，再增加分块、布局或融合。交付可调用源码、输入约定和实际执行的测试命令。

接口与参数以当前源码树的[接口参考](../../interface/index.md)为准；跨任务编排与独立评测见[Agent 工作流程](../agent-workflow.md)。
