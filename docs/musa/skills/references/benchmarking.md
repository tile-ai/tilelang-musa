# 性能测量

比较前确认两个实现完成相同的计算，输出已通过相同 UT。记录版本、输入 shape、dtype、stride、预热次数、重复次数，以及测量范围。

区分设备 Kernel 时间、调用端到端时间和模型端到端时间。计时前完成 JIT 编译与输入准备；若任务目标包括分配、转换或调度，就把这些操作纳入相同的调用范围。不要将不同测量范围的耗时画在同一条加速比曲线上。

同一进程交替测基线和候选，例如每组按 baseline、candidate、candidate、baseline 执行。异步设备调用必须采用受支持的事件计时，或在主机计时边界做同步。同步主机计时包含调度和同步开销，不能标为纯设备时间。

配对测量可按 baseline、candidate、candidate、baseline 的顺序组织。每次采用相同同步与计时方式，记录原始样本，再计算每组的加速比、中位数和波动。正式性能测量保持设备独占，避免同时运行 profiler 或其他负载。

单个实现的测量与完整可运行示例见[性能分析](../../guides/performance.md)；Profiler 的参数及单位见[调优、测量与校验接口](../../interface/common/tuning.md)。

配对加速比取每组两个基线耗时均值与两个候选耗时均值之比，再对各组求中位数；它不一定等于两组延迟中位数相除。绘图与摘要应使用同一个口径。

加速比为 `baseline_ms / candidate_ms`。汇总多用例时列出每个用例，再按约定计算几何平均；同时保留变慢的用例。用已有 MUSA 实现比较工程收益，将 PyTorch 参考实现作为性能基线时明确说明它的组成。

相近结果应重复测量并报告波动。一次极小的改善、单个计数指标或某轮历史最佳都不足以确认收益。

来源：[TileLang 文档](https://www.tilelang.com/)、[torch_musa](https://github.com/MooreThreads/torch_musa)。
