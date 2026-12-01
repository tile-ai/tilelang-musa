# 执行与编译结果

本页的 `kernel` 是 `tilelang.compile` 或 JIT 工厂返回的 `JITKernel`。完整 `func` 定义见[编译入口](compilation.md)。需要自动供应输出的示例使用 `out_idx=[1]`。

| execution_backend | 依赖与调用方式 |
| --- | --- |
| `auto` | 由 MUSA 后端选择可用实现，通常优先 `tvm_ffi`；需要固定行为时显式指定。 |
| `tvm_ffi` | 使用 MUSA 版本 TVM-FFI 交换 tensor 并调用编译后的运行入口。 |
| `cython` | 使用 Cython 调用包装及离线 MUSA 编译器；需要可用的 Cython/host C++ 构建环境和 SDK。 |
| `mtrtc` | 使用 SDK 的运行时编译库及 MUSA driver，运行时编译库必须可加载；不是公共 `nvrtc` 的别名。 |

选择后端影响构建、调用及缓存，不改变 tensor 的逻辑计算定义。设备调用通常异步入队；读取 host 结果、释放或跨 stream 复用存储时仍须安排同步。


## `JITKernel.__call__`

```Python
kernel(*args, stream: int | None = None)  # tvm_ffi / mtrtc
kernel(*args, stream: int = -1, skip_tensor_validation=False)  # cython
```

* 功能：在对应设备与 stream 上启动内核
* 参数：args 按编译接口的参数顺序传入；自动输出由 out_idx 决定。tvm_ffi/mtrtc 的 stream=None 使用当前 stream，0 表示默认 stream，其他值为非负原始整数句柄。Cython 省略 stream 时使用其默认 -1 表示当前 stream，0 表示默认 stream。
* 返回值：自动分配的单个输出、输出集合，或没有自动输出时的调用返回值。
* 使用注意：不要直接传 torch.musa.Stream 对象；使用 stream.musa_stream。Cython 支持 skip_tensor_validation=False，关闭检查需自行保证类型、设备、步长等合法；其他后端不保证接受这个关键字。所有输入须位于正确设备，跨 stream 依赖不会由原始句柄自动建立。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa", execution_backend="tvm_ffi")
	a = torch.arange(128, device="musa", dtype=torch.float32)
	b = torch.empty_like(a)
	s = torch.musa.Stream()
	s.wait_stream(torch.musa.current_stream())
	kernel(a, b, stream=int(s.musa_stream))
	s.synchronize()
	torch.testing.assert_close(b, a + 1)
	```

## `JITKernel.initialize`

```Python
kernel.initialize(allocator, stream: int | None = None)
```

* 功能：为需要分布式资源的执行包装初始化 allocator/peer table
* 参数：allocator 为与该内核匹配的 MUSA 分布式 allocator；stream 为可选原始句柄。
* 返回值：无独立计算输出。
* 使用注意：用于确实引用相应通信资源的内核，不是普通单卡 kernel 的必需步骤。后端必须提供初始化入口，资源生命周期见分布式接口。
* 使用示例：
	```Python
	kernel.initialize(allocator, stream=0)
	```

## `JITKernel.get_kernel_source`

```Python
kernel.get_kernel_source(kernel_only: bool = True) -> str
```

* 功能：取得生成的设备源码
* 参数：kernel_only=True 获取内核部分；False 请求包含调用包装的源码，具体内容由执行后端决定。
* 返回值：源码字符串。
* 使用注意：不会重新验证结果，源码可能来自编译缓存；MUSA 源码不应按 CUDA PTX 解读。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa", out_idx=[1])
	print(kernel.get_kernel_source())
	```

## `JITKernel.get_host_source`

```Python
kernel.get_host_source() -> str
```

* 功能：取得 host 侧调用源码或表示
* 参数：无。
* 返回值：字符串。
* 使用注意：不同执行后端可能返回不同形式的 host 包装；不保证一定是可单独编译的完整翻译单元。
* 使用示例：
	```Python
	print(kernel.get_host_source())
	```

## `JITKernel.show_source`

```Python
kernel.show_source(which="kernel") -> None
```

* 功能：打印生成源码
* 参数：which 为 kernel、host 或 both。
* 返回值：None。
* 使用注意：适合交互查看；需要保存时使用 export_sources。
* 使用示例：
	```Python
	kernel.show_source("both")
	```

## `JITKernel.export_sources`

```Python
kernel.export_sources(kernel_path=None, host_path=None) -> None
```

* 功能：保存设备与 host 源码
* 参数：kernel_path/host_path 为目标路径；None 跳过对应文件。
* 返回值：None。
* 使用注意：会创建父目录并覆盖目标文件；仅导出源码，不包括完整构建依赖。
* 使用示例：
	```Python
	kernel.export_sources(kernel_path="./artifacts/kernel.mu",
	                      host_path="./artifacts/host.cc")
	```

## `JITKernel.print_source_code`

```Python
kernel.print_source_code(which="kernel", file=None) -> None
```

* 功能：兼容的源码打印接口
* 参数：which 同 show_source；file 非 None 时仅写设备源码。
* 返回值：None。
* 使用注意：已弃用，新代码用 show_source/export_sources。传 file 时历史行为不因 which 改为导出 host。
* 使用示例：
	```Python
	kernel.print_source_code(file="./artifacts/kernel.mu")
	```

## `JITKernel.export_library`

```Python
kernel.export_library(kernel_file: str) -> None
```

* 功能：导出编译后的可执行库
* 参数：kernel_file 为输出库路径。
* 返回值：None。
* 使用注意：需要可导出的 runtime 模块；从缓存加载的 tvm_ffi kernel 也可复制其库。没有运行模块的后端会报错。库与当前平台、依赖和设备目标相关。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa", execution_backend="tvm_ffi", out_idx=[1])
	kernel.export_library("./artifacts/kernel.so")
	```

## `JITKernel.get_profiler`

```Python
kernel.get_profiler(tensor_supply_type=tilelang.TensorSupplyType.Auto) -> Profiler
```

* 功能：取得绑定该 kernel、参数与运行设备的 Profiler
* 参数：tensor_supply_type 为默认输入生成策略。
* 返回值：Profiler。
* 使用注意：动态形状或特殊分布输入应提供实际 tensor；方法详情见调优与测量接口。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa", out_idx=[1])
	profiler = kernel.get_profiler()
	a = torch.zeros(128, device="musa")
	profiler.assert_allclose(lambda x: x + 1, input_tensors=[a])
	```

## `JITKernel.run_once`

```Python
kernel.run_once(func=None)
```

* 功能：使用 Profiler 的输入供应方式执行一次
* 参数：func 为可选替代 callable；None 使用原内核。
* 返回值：该次调用的结果。
* 使用注意：不等同于一次严格性能测量；动态形状应优先直接用真实输入调用。
* 使用示例：
	```Python
	result = kernel.run_once()
	```

## `JITKernel.get_tuner_result`

```Python
kernel.get_tuner_result() -> dict
```

* 功能：读取已有调优结果
* 参数：无。
* 返回值：包含 latency、config、ref_latency 的字典。
* 使用注意：内核尚无调优记录时抛 ValueError。延迟为对应测量条件下的结果，不是跨设备保证。
* 使用示例：
	```Python
	result = tuned_kernel.get_tuner_result()
	print(result["latency"], result["config"])
	```

## `JITKernel.update_tuner_result`

```Python
kernel.update_tuner_result(latency, config, ref_latency) -> JITKernel
```

* 功能：为 kernel 记录已有测量结果
* 参数：latency/ref_latency 为毫秒值；config 为配置字典。
* 返回值：当前 kernel。
* 使用注意：只保存给定数据，不执行测量或验证。
* 使用示例：
	```Python
	kernel.update_tuner_result(latency=0.01, config={"tile": 128}, ref_latency=0.02)
	assert kernel.get_tuner_result()["config"]["tile"] == 128
	```

## `JITKernel.out_idx`

```Python
kernel.out_idx  # list[int]
```

* 功能：读取自动输出参数索引
* 参数：只读属性。
* 返回值：list[int]。
* 使用注意：索引是 PrimFunc 参数位置，不是输入 tensor 列表的重新编号。
* 使用示例：
	```Python
	print(kernel.out_idx)
	```

## `JITKernel.params`

```Python
kernel.params  # list[KernelParam]
```

* 功能：读取内核参数类型与形状
* 参数：只读属性。
* 返回值：list[KernelParam]。
* 使用注意：KernelParam 表示元数据，不是存储；形状可能含符号表达式。
* 使用示例：
	```Python
	for param in kernel.params:
	    print(param.dtype, param.shape)
	```

## `JITKernel.kernel_source`

```Python
kernel.kernel_source  # str
```

* 功能：读取设备源码属性
* 参数：只读属性。
* 返回值：str。
* 使用注意：需要后端包装源码时使用 get_kernel_source(kernel_only=False)。
* 使用示例：
	```Python
	print(kernel.kernel_source)
	```

## `JITKernel.host_source`

```Python
kernel.host_source  # str
```

* 功能：读取 host 侧表示属性
* 参数：只读属性。
* 返回值：str。
* 使用注意：内容依执行后端而异。
* 使用示例：
	```Python
	print(kernel.host_source)
	```

## `tilelang.utils.device.get_current_device`

```Python
get_current_device()
```

* 功能：查询可用运行后端的当前设备
* 参数：无。
* 返回值：设备表示，未发现可用设备时可为 None。
* 使用注意：在 MUSA 环境中返回当前 MUSA 设备；需要同时处理多个运行后端时不要假定返回值总是整数编号。
* 使用示例：
	```Python
	from tilelang.utils.device import get_current_device
	print(get_current_device())
	```

## `tilelang.utils.device.device_synchronize`

```Python
device_synchronize(device=None)
```

* 功能：等待所选设备已提交工作完成
* 参数：device 为可选设备对象或编号；None 使用当前运行设备。
* 返回值：None。
* 使用注意：是 host 等待，不是内核里的 T.sync_threads；跨设备同步应分别选择对应设备。
* 使用示例：
	```Python
	from tilelang.utils.device import device_synchronize
	output = kernel(a)
	device_synchronize(torch.device("musa"))
	```
