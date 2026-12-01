---
name: profiling-tilelang-musa-programs
description: 测量 TileLang-MUSA 的延迟、吞吐和配对加速比，区分设备与调用端到端耗时。
---

# TileLang-MUSA 性能测量

确认[正确性](../references/correctness.md)后，按[测时方法](../references/benchmarking.md)执行。将编译与输入准备移出稳态计时，基线与候选采用同一范围和同步方法。

报告逐用例耗时、配对加速比与波动。讨论利用率前阅读[Roofline 条件](../references/roofline.md)，写明参数来源和计算假设。

接口与参数以当前源码树的[接口参考](../../interface/index.md)为准；跨任务编排与独立评测见[Agent 工作流程](../agent-workflow.md)。
