# 编写 Kernel

先写任务约定：输入与输出形状、dtype、stride、广播、输出顺序、可否原地更新，以及空输入或非法索引的处理。工程师提供 UT 和性能输入；PyTorch 参考实现用于判断计算结果，性能比较选用同平台的明确实现。

从公开后端中选择计算模式相近的例程，核对它使用的语言版本。当前接口参考说明 `tilelang.language` 与显式 `tilelang.musa.language` 的使用方式，见[语言入口](../../interface/index.md)。不要将其他后端的专用扩展当作通用 API。

常用构造包括 `T.prim_func`、`T.Tensor`、`T.Kernel`、`T.Parallel`、`T.copy`、`T.alloc_shared` 和 `T.alloc_fragment`。先用简单的逻辑索引完成计算，明确尾块的读写条件；归约前初始化累加器，输出前检查写回覆盖范围。

GEMM 的逻辑关系为 `(M,K) × (K,N) → (M,N)`。选择 `T.gemm` 前检查该安装版本支持的数据类型、转置组合与分块。软件流水、布局和融合从已通过正确性检查的版本逐项加入。

交付时附源码、调用示例、UT 命令和输入范围。API 来源：[TileLang-MUSA](https://github.com/tile-ai/tilelang-musa)、[TileLang 文档](https://www.tilelang.com/)。

完整的数据流、存储与 GEMM 示例见[编程模型](../../guides/programming_model.md)，接口参数与使用条件见[接口索引](../../interface/index.md)。
