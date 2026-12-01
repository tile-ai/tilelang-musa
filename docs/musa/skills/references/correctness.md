# 正确性与数值检查

UT 检查功能，benchmark 测量性能。二者使用可追溯的输入，但用途分开。先跑一个小输入，再覆盖非整块维度、最小与典型规模、声明支持的 dtype 和 stride。只有接口允许时才测试空输入与原地更新。

PyTorch 参考实现可以用更高精度计算，比较前再按输出约定处理。工程师预先给出容差及原因；归约长度、累加类型和舍入方式都会影响误差。不要为通过候选而临时放宽阈值。

```python
import torch

torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
```

按任务语义加入零值、重复值、极端幅度和非有限值。索引输出需要检查范围、顺序和并列值规则，不能只比较数值集合。检查每个输出和应该保留的输入；多次调用可帮助发现未初始化缓冲区。

报告失败输入、最大绝对误差及相对误差的位置。执行崩溃、超时、数值不匹配分别记录，不能将缺失输出解释成测试通过。

来源：[PyTorch testing](https://docs.pytorch.org/docs/stable/testing.html)。

具体接口的类型、形状和同步要求见[接口参考](../../interface/index.md)。
