# 环境与版本

开始前确认安装的是 MUSA 版本的 TileLang，并记录 Python、TileLang、PyTorch、torch_musa、SDK、驱动和设备信息。安装及源码构建方式见[安装指南](../../guides/installation.md)。

```Python
import torch
import torch_musa
import tilelang

print("tilelang:", tilelang.__version__, tilelang.__file__)
print("torch:", torch.__version__)
print("torch_musa:", getattr(torch_musa, "__version__", "unknown"))
print("musa available:", torch.musa.is_available())
assert torch.musa.is_available()
```

先执行[快速开始](../../guides/quick_start.md)的小输入例程，分别确认内核构造、编译、设备执行与输出校验。固定 target="musa"，输入使用 MUSA tensor；语言入口和执行后端按当前安装版本核对，见[接口参考](../../interface/index.md)。

每个任务使用独立的输出、临时和缓存目录。共享缓存只读取已完成且与软件版本匹配的条目；避免多个任务同时写入同一组产物。记录实际测试命令和包加载路径，保证结果对应本次候选。
