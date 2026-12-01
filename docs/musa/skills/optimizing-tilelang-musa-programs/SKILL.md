---
name: optimizing-tilelang-musa-programs
description: 优化正确的 TileLang-MUSA 算子，选择分块、布局、融合和有限参数搜索，按测量结果保留候选。
---

# TileLang-MUSA 调优

采用[调优顺序](../references/optimization.md)，每个候选对应一个可检验的假设。参数、算法或融合边界变化后，先跑[正确性](../references/correctness.md)，再做[配对测量](../references/benchmarking.md)。

保留最好版本与失败结论。性能解释需要区分代码实测和[模型参照](../references/roofline.md)，预算耗尽或近期无收益不等于已经达到硬件上限。

接口与参数以当前源码树的[接口参考](../../interface/index.md)为准；跨任务编排与独立评测见[Agent 工作流程](../agent-workflow.md)。
