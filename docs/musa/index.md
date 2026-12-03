# TileLang MUSA 文档

TileLang MUSA 使用 Python 表达 GPU 内核中的 tile、并行循环、数据搬运和计算，并将内核编译为可在 MUSA 设备上执行的代码。

## 使用指南

| 文档 | 内容 |
| --- | --- |
| [概述](guides/overview.md) | 能力总览、分层编程、编译执行流程与算子入口 |
| [安装](guides/installation.md) | 环境准备、安装、源码构建和安装后检查 |
| [快速开始](guides/quick_start.md) | 编写、编译、运行和校验第一个内核 |
| [编程模型](guides/programming_model.md) | host/device 分工、tile、线程、存储和流水线 |
| [调试诊断](guides/debugging.md) | 定位编译、数值、同步和缓存问题 |
| [性能分析](guides/performance.md) | 计时、Profiler、Autotune 和性能对比 |

首次使用可以按“安装 → 快速开始 → 编程模型”的顺序阅读；遇到具体问题时查阅调试或性能指南。

从社区 TileLang 迁移时，先阅读[特性差异与扩展说明](comparison/feature_differences.md)，确认所需能力及修改范围。

## 社区对比

[MUSA 与社区 TileLang 对比](comparison/index.md)分为功能和实现两个角度，社区侧覆盖共用的语言、编译基础能力及 CUDA 后端。

- [MUSA 与社区 TileLang 的功能对比](comparison/feature_differences.md)：社区功能在 MUSA 上的支持情况、使用限制、迁移方法和 MT 新增能力。
- [MUSA 与社区 TileLang 的实现对比](comparison/implementation_differences.md)：对应能力在 MUSA 中如何编译和执行，以及相比社区的复用、改动与替代机制。

## 接口参考

[接口分类索引](interface/index.md)按类别链接所有接口文档。

- [公共接口](interface/index.md)：包括架构无关接口和 MUSA 公共接口，文件位于 `interface/common/`。
- [MP31 特定接口](interface/index.md)：包括 TME、SQMMA 及其他 MP31 能力，文件位于 `interface/mp31/`。

接口参考同时覆盖编译入口、执行后端、编译选项、环境变量、缓存和调优能力。每个接口介绍签名、功能、参数、返回值、使用注意事项和示例；选项说明默认值、生效范围及限制。公共接口含 MP31 专用参数时，在该参数及使用注意中说明适用范围。

## Agent Skills

[Skill 索引](skills/index.md)按编写、调试、测量、调优和前向反向测试组织 Agent 工作方法，并提供算子知识索引与独立评测流程。具体接口与参数继续查阅接口参考。

## 开发指南

[开发指南](guides/development.md)介绍 commit 规范、测试组织、后端隔离和文档维护约定。
