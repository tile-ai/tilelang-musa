---
name: testing-tilelang-musa-fwd-bwd-kernels
description: 验证 TileLang-MUSA 的前向输出、反向梯度和包装接口，覆盖 dtype、布局与数值边界。
---

# TileLang-MUSA 前向与反向测试

按[梯度检查](../references/gradients.md)拆分前向、反向和包装层。用[正确性检查](../references/correctness.md)逐一验证输出与梯度，提前确定容差与支持范围。

功能通过后，按[测时方法](../references/benchmarking.md)分别测前向、反向和组合调用。报告执行过的输入范围，不将跳过用例计为通过。

接口与参数以当前源码树的[接口参考](../../interface/index.md)为准；跨任务编排与独立评测见[Agent 工作流程](../agent-workflow.md)。
