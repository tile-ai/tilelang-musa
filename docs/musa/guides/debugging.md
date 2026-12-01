# 调试诊断

先区分内核构造、设备代码编译、运行时加载、设备执行和结果校验几个阶段。保留最小输入、完整错误信息和实际安装包路径，再逐步缩小问题。

## 确认运行环境

记录 Python、TileLang、TVM-FFI、Torch、torch_musa、SDK、驱动和 GPU 信息，检查方法见[安装指南](installation.md)。在源码目录外运行时，也要确认 `tilelang.__file__` 确实指向希望验证的安装包。

固定输入 shape、dtype、stride、随机种子和设备；使用独立 `TILELANG_CACHE_DIR` 区分不同实验的编译产物。

## 判断失败阶段

| 现象 | 优先检查 |
| --- | --- |
| 定义内核时 Python 报错 | 类型标注、变量作用域、接口参数和语言语法 |
| 编译过程中布局或推断报错 | 搬运区域、存储作用域、GEMM 形状及布局约束 |
| `mcc` 编译失败 | 完整编译错误、SDK 头文件、目标及传入编译选项 |
| 动态库加载或调用失败 | 实际包路径、TVM-FFI、依赖库和缓存 |
| 启动后异常或超时 | 资源用量、线程参与范围、同步协议和访问范围 |
| 结果不一致 | 边界、stride、布局、初始化、精度及异步依赖 |

## 查看输入 IR 和生成源码

先将[快速开始](quick_start.md)的完整示例保存为 `vector_add.py`，再在同一目录执行：

```Python
from pathlib import Path
import tilelang
from vector_add import vector_add

program = vector_add.get_tir(N=4097, block=256)
print(program.script())
Path("vector_add.tir").write_text(program.script())
kernel = tilelang.compile(
    program,
    target="musa",
    execution_backend="tvm_ffi",
    verbose=True,
)
source = kernel.get_kernel_source()
print(source)
Path("vector_add.mu").write_text(source)
```

输入 IR 用于确认算法和声明，生成源码用于确认最终索引、搬运及同步路径。逐项检查 block 坐标、tile 偏移、tail guard、shared 初始化，以及等待是否发生在第一次消费之前。

普通 `T.gemm`、`T.copy` 的具体实现可能随类型、形状和布局改变。源码中的指令路径是定位线索，结果正确与否仍须由实际执行和 reference 校验确认。

## 保留生成源码与编译日志

在脚本启动前设置日志开关，并使用独立缓存检查本次编译：

```Shell
TILELANG_DISABLE_CACHE=1 TILELANG_VERBOSE=1 python vector_add.py
```

已取得编译后的 `kernel` 时，可以分别保存生成的 MUSA C 源码与 host 包装：

```Python
kernel.export_sources(kernel_path="./artifacts/kernel.mu", host_path="./artifacts/host.cc")
```

编译日志在实际执行相应编译步骤时产生，命中已有缓存时可能看不到新的输出。`verbose=True` 或 `TILELANG_VERBOSE=1` 可显示编译命令；额外设备编译选项通过 `tilelang.compile(..., compile_flags=[...])` 设置，合法选项由所用 SDK 决定。

## 比较 pass 前后的变化

需要定位哪个编译步骤改变了程序时，可启用 Pass Diff：

```Shell
TILELANG_DISABLE_CACHE=1 TILELANG_PASS_DIFF=terminal python vector_add.py
TILELANG_DISABLE_CACHE=1 TILELANG_PASS_DIFF=html TILELANG_PASS_DIFF_OUTPUT=./pass_diff python vector_add.py
```

`terminal` 在终端输出变化，`html` 把报告写到指定目录，`both` 同时输出。应对照相同内核、输入配置和编译选项，避免把配置差异误认为编译器错误。

## 检查数值与同步

先验证简单输入和较小规模，再扩展到非整 tile、转置和非连续输入。参考结果应与内核使用相同的数据类型和计算语义；FP16/BF16 累加精度、浮点舍入和 NaN 处理都可能影响比较。

设备端检查使用 [T.print 和 T.device_assert](../interface/common/debug.md)，调试后再移除打印并重新测量性能。显式异步搬运和矩阵指令的等待方式见对应的[接口文档](../interface/index.md)。

遇到随机错误时，逐项核对所有参与线程是否走相同的 barrier 协议、等待计数及 phase 是否一致、shared 数据何时可被复用。关闭某项优化后错误消失只能作为定位线索，仍需确认真实依赖。

## 检查缓存

| 设置 | 用途 |
| --- | --- |
| `TILELANG_CACHE_DIR` | 将某次实验的缓存放到独立目录 |
| `TILELANG_DISABLE_CACHE=1` | 启动进程时禁用缓存 |
| `tilelang.env.disable_cache()` | 在代码中关闭后续内核缓存使用 |
| `TILELANG_VERBOSE=1` | 输出详细编译信息 |

修改内核或软件环境后，使用新的缓存目录复验，并核对安装包路径。确认问题来自当前产物后，再比较生成代码。更完整的通用调试工具见[调试工具文档](../../tutorials/debug_tools_for_tilelang.md)。

完整签名、参数默认值与使用限制见[编译选项](../interface/common/compiler_options.md)、[环境变量与缓存控制](../interface/common/environment.md)和[编译结果对象](../interface/common/runtime.md)。
