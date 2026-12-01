# 来源说明

本目录按任务整理了 TileLang-MUSA Skills 的 Skill 入口及共享参考方法，归纳了 MUSA-KernelWiki 的知识分类，以及 KDA-MUSA 的候选管理与独立评测流程。具体接口说明链接到本仓库的[接口参考](../interface/index.md)。

## 公开参考

| 来源 | 用途 |
| --- | --- |
| [TileLang MUSA](https://github.com/tile-ai/tilelang-musa) | MUSA 后端、语言入口和公开例程 |
| [TileLang 文档](https://www.tilelang.com/) | 通用语言、分块和调优方法 |
| [torch_musa](https://github.com/MooreThreads/torch_musa) | 设备 tensor、同步及 PyTorch 扩展 |
| [PyTorch testing](https://docs.pytorch.org/docs/stable/testing.html) | 数值比较、容差和参考梯度的检查 |
| [KernelWiki](https://github.com/mit-han-lab/KernelWiki) | 按问题和算子分类的知识组织 |
| [Kernel Design Agents](https://github.com/NVlabs/kda) | 任务约定、计划、候选迭代与评测方法 |
| [Roofline](https://doi.org/10.1145/1498765.1498785) | 基于计算量、数据量与设备参数的性能模型 |

## 沿用的声明

源自 TileLang-MUSA Skills 和 MUSA-KernelWiki 的 Skill 与参考资料保留其 [MIT 声明](LICENSE.md)。外部链接对应的文档与项目按各自声明提供。

本目录使用的环境、接口和例程应按实际安装版本核对。参考资料中的通用方法、示例及模型结论，与任务中的实测结果分别记录。
