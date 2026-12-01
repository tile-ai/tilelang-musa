---
name: debugging-tilelang-musa-programs
description: 定位 TileLang-MUSA 的导入、编译、运行或数值错误，构造最小复现并验证修复。
---

# 调试 TileLang-MUSA

按[故障定位](../references/debugging.md)分类。环境问题先核对[安装版本](../references/environment.md)，数值问题使用[正确性检查](../references/correctness.md)。

保持失败输入、缩小改动，修复后重跑原复现与相邻边界。报告已验证范围和仍无法运行的检查。

接口与参数以当前源码树的[接口参考](../../interface/index.md)为准；跨任务编排与独立评测见[Agent 工作流程](../agent-workflow.md)。
