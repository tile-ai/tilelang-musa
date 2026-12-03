# MUSA 与社区 TileLang 对比

本目录对比 MUSA 0.1.16 与社区 TileLang v0.1.16。社区侧覆盖两部分：各后端共用的语言和编译基础能力，以及 CUDA 后端的设备实现。

| 文档 | 内容 |
| --- | --- |
| [MUSA 与社区 TileLang 的功能对比](feature_differences.md) | 社区功能在 MUSA 上的支持情况、使用限制、迁移方法，以及 MT 新增能力 |
| [MUSA 与社区 TileLang 的实现对比](implementation_differences.md) | 对应能力在 MUSA 中如何编译和执行，相比社区复用了什么、修改了什么、哪些机制需要替代 |

迁移算子时先查功能对比；了解编译器与后端的实现差异时查实现对比。接口签名和参数说明见[接口参考](../interface/index.md)，安装与入门见[使用指南](../index.md#使用指南)。
