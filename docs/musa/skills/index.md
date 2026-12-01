# TileLang MUSA Skills

本目录提供面向编码 Agent 的 TileLang MUSA 算子开发方法。任务先定义计算语义、支持范围和验收条件，Agent 再按所需 Skill 编写、调试、测试和优化实现。具体 API、参数及适用条件以本仓库的[接口参考](../interface/index.md)为准。

## 按任务选择 Skill

| 任务 | 入口 | 主要内容 |
| --- | --- | --- |
| 选择开发流程 | [tilelang-musa](tilelang-musa/SKILL.md) | 根据任务选择环境、编写、调试、校验与测量资料 |
| 新写或迁移算子 | [writing-tilelang-musa-kernels](writing-tilelang-musa-kernels/SKILL.md) | 输入输出、索引、尾块、存储和调用方式 |
| 定位错误 | [debugging-tilelang-musa-programs](debugging-tilelang-musa-programs/SKILL.md) | 区分环境、编译、运行与数值问题，保留最小复现 |
| 测量性能 | [profiling-tilelang-musa-programs](profiling-tilelang-musa-programs/SKILL.md) | 区分设备与端到端耗时，配对测量基线和候选 |
| 优化正确实现 | [optimizing-tilelang-musa-programs](optimizing-tilelang-musa-programs/SKILL.md) | 分块、线程映射、布局、流水和融合的逐项实验 |
| 验证前向与反向 | [testing-tilelang-musa-fwd-bwd-kernels](testing-tilelang-musa-fwd-bwd-kernels/SKILL.md) | 输出、输入梯度、包装层及分别测量的结果 |

## 如何交给 Agent 使用

直接引用源码树中对应的 `SKILL.md`，同时给出任务语义、参考实现、测试命令、性能输入和目标。Agent 先读该入口，再按问题读取链接的参考页。

例如，在任务描述中写明：

```text
请先阅读 docs/musa/skills/writing-tilelang-musa-kernels/SKILL.md。
实现一个按行归约的 MUSA 算子：输入为二维 float32 tensor，输出为每行的和。
输入支持范围、非连续布局要求和容差以我提供的测试为准。
先验证小输入和尾块，再运行完整正确性测试，最后比较指定输入上的性能。
交付候选源码、调用示例、测试命令和逐项结果。
```

本目录的引用按源码树相对路径组织。直接引用时保留目录结构；需要安装成独立 Skill 包时，应一并携带所引用的资料并调整相对链接。运行设备例程前先按[安装指南](../guides/installation.md)准备环境。

## 共用参考资料

| 资料 | 用途 |
| --- | --- |
| [环境与版本](references/environment.md) | 确认包、后端和设备，隔离缓存与输出 |
| [编写 Kernel](references/authoring.md) | 明确计算约定，先完成简单正确实现 |
| [正确性与数值](references/correctness.md) | 典型输入、边界、误差、输出与输入保持条件 |
| [故障定位](references/debugging.md) | 保存复现，区分失败阶段并缩小差异 |
| [性能测量](references/benchmarking.md) | 相同计时范围、同步方法与配对统计 |
| [调优顺序](references/optimization.md) | 可检验假设、有限搜索、候选记录和回退 |
| [前向与反向](references/gradients.md) | 参考梯度、包装层和数值差分的使用条件 |
| [Roofline 条件](references/roofline.md) | 计算量、数据量、参数来源和模型适用性 |

## 知识检索与任务编排

[算子知识索引](kernelwiki.md)按 GEMM、Attention、归约、归一化、选择和逐元素计算组织阅读入口，可按当前问题挑选资料。

[Agent 工作流程](agent-workflow.md)说明工程师、编码 Agent、Reviewer 与独立 evaluator 的分工，以及候选生成、验证、测量和接受过程。自动化任务需要配套的控制器和实际评测命令；评测结果保留在任务工作区。

## 来源

本目录整理自 TileLang-MUSA Skills、MUSA-KernelWiki 和 KDA-MUSA 的任务拆分、知识检索与独立评测方法，并将接口引用接到本仓库文档。公开参考与沿用的声明见[来源说明](sources.md)。
