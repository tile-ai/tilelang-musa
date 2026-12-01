# 内核编译与 JIT

编译入口在 host 上使用。`PrimFunc` 表示已构造的内核，`JITKernel` 表示可调用的编译结果。下面给出完整内核，后续示例中的 `func` 均可使用它：

```Python
import torch
import torch_musa
import tilelang
import tilelang.language as T

@T.prim_func
def func(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
    with T.Kernel(1, threads=128):
        for i in T.Parallel(128):
            B[i] = A[i] + 1.0
```

MUSA 可选执行后端为 `auto`、`tvm_ffi`、`cython`、`mtrtc`。各后端及 stream 规则见[执行与编译结果](runtime.md)。


## `tilelang.compile`

```Python
tilelang.compile(
    func=None, out_idx=None, execution_backend=None, target=None,
    target_host=None, verbose=None, pass_configs=None, compile_flags=None,
) -> JITKernel
```

* 功能：编译一个 PrimFunc，并返回可调用的 kernel
* 参数：func 为 PrimFunc；out_idx 为自动分配并返回的参数索引 int/list[int]，None 表示调用者提供全部参数；execution_backend 为执行后端；target 为目标字符串/字典/Target；target_host 为 host 目标；verbose 控制编译日志；pass_configs 为编译配置字典；compile_flags 为设备编译参数字符串或列表。
* 返回值：JITKernel。
* 使用注意：None 的 target/backend/verbose 从环境读取默认值。动态输出无法据输入推断时应显式传输出 buffer。out_idx 与函数内 T.empty 返回输出不能重复指定。函数内 pass 配置被调用级同名值覆盖，编译 flags 按顺序合并。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa", out_idx=[1],
	                          execution_backend="tvm_ffi", compile_flags=["-O2"])
	a = torch.arange(128, device="musa", dtype=torch.float32)
	b = kernel(a)
	torch.testing.assert_close(b, a + 1)
	```

## `tilelang.jit`

```Python
tilelang.jit(
    func=None, *, out_idx=None, target=None, target_host=None,
    execution_backend=None, verbose=None, pass_configs=None,
    debug_root_path=None, compile_flags=None,
)
```

* 功能：装饰内核工厂或 eager 内核，按调用参数生成并缓存编译结果
* 参数：func 为被装饰函数或 PrimFunc；out_idx/target/target_host/execution_backend/verbose/pass_configs/compile_flags 与 compile 含义一致；debug_root_path 为编译诊断产物目录。
* 返回值：JIT 包装对象；调用内核工厂获得 JITKernel，eager 模式调用返回内核输出。
* 使用注意：编译期配置、tensor 形状与 dtype 变化可能触发重新特化。内核工厂返回 PrimFunc；直接在 @tilelang.jit 函数中编写 DSL 则属于 eager 模式。debug_root_path 目录须可写。
* 使用示例：
	```Python
	@tilelang.jit(target="musa", out_idx=[1])
	def make_add():
	    return func
	
	kernel = make_add()
	a = torch.zeros(128, device="musa")
	b = kernel(a)
	torch.testing.assert_close(b, torch.ones_like(a))
	```

## `JIT.compile`

```Python
jit_function.compile(*args, **kwargs) -> JITKernel
```

* 功能：按函数参数取得编译后的 kernel，而不立即执行 GPU 工作
* 参数：args/kwargs 为被装饰函数的配置参数；eager 形式还包含用于推断编译元数据的 tensor 参数。
* 返回值：JITKernel。
* 使用注意：与直接调用 eager 函数不同，该方法只获取编译结果。参数绑定、特化规则仍与原函数一致。
* 使用示例：
	```Python
	kernel = make_add.compile()
	print(kernel.get_kernel_source())
	```

## `JIT.get_tir`

```Python
jit_function.get_tir(*args, **kwargs)
```

* 功能：获取当前配置展开的 TIR 内核定义
* 参数：args/kwargs 为原函数参数，按其签名提供。
* 返回值：PrimFunc。
* 使用注意：适用于返回 PrimFunc 的工厂；不能把 eager 函数的输出 tensor 当作 PrimFunc。返回的是构造出的中间表示，不是编译后二进制，也不会运行设备计算。
* 使用示例：
	```Python
	prim_func = make_add.get_tir()
	print(prim_func.script())
	```

## `JIT.get_kernel_source`

```Python
jit_function.get_kernel_source(*args, **kwargs)
```

* 功能：取得指定配置的生成设备源码
* 参数：args/kwargs 为原函数配置参数。
* 返回值：设备源码字符串。
* 使用注意：必要时触发编译；查看源码不等于验证运行结果。已取得 kernel 时也可直接使用 kernel.get_kernel_source()。
* 使用示例：
	```Python
	source = make_add.get_kernel_source()
	print(source)
	```

## `tilelang.par_compile`

```Python
tilelang.par_compile(
    funcs, out_idx=None, execution_backend=None, target=None, target_host=None,
    verbose=None, pass_configs=None, compile_flags=None, num_workers=None,
    ignore_error=False, executor="thread",
) -> list
```

* 功能：并行编译一组 PrimFunc
* 参数：funcs 为 PrimFunc 可迭代对象；编译参数同 compile；num_workers 为工作数，None 自动选择；ignore_error 控制是否保留失败位置并继续；executor 为 thread 或 process。
* 返回值：与输入对应的 kernel 列表；ignore_error=True 时失败项为 None。
* 使用注意：只并行编译，不负责在多张 GPU 上运行用例。process 模式需要可用的子进程环境及可恢复的编译缓存。
* 使用示例：
	```Python
	kernels = tilelang.par_compile([func, func], target="musa",
	    out_idx=[1], num_workers=2, executor="thread", ignore_error=False)
	a = torch.ones(128, device="musa")
	for kernel in kernels:
	    torch.testing.assert_close(kernel(a), a + 1)
	```

## `JIT.par_compile`

```Python
jit_function.par_compile(configs, num_workers=None, ignore_error=False, executor="thread")
```

* 功能：并行编译内核工厂的多组配置
* 参数：configs 的每项为配置字典或位置参数元组；num_workers 控制并发数，None 自动选择；ignore_error 决定是否保留失败项为 None；executor 为 thread/process。
* 返回值：各配置的 JITKernel 列表。
* 使用注意：适合已定义配置参数的工厂；配置结构见下方的实际签名。不要将运行时 tensor 当作要遍历的配置空间。
* 使用示例：
	```Python
	print(make_add.par_compile([()]))
	```

## `tilelang.lower`

```Python
tilelang.lower(
    func_or_mod, target="auto", target_host=None, runtime_only=False,
    enable_host_codegen=False, enable_device_compile=False,
) -> CompiledArtifact
```

* 功能：把 PrimFunc 或 IRModule 降低为 host/device 产物
* 参数：func_or_mod 为内核或模块；target/target_host 为设备与 host 目标；runtime_only=True 跳过参数元数据提取；enable_host_codegen 控制 host 模块构建；enable_device_compile 控制此阶段是否编译设备代码。
* 返回值：CompiledArtifact，包含 host_mod、device_mod、params、kernel_source、rt_mod、target、target_host。
* 使用注意：默认两个 enable 开关均 False，通常用于观察 lowering 与源码，不能把默认结果当作可直接调用的 kernel。配置通过 PassContext 提供。
* 使用示例：
	```Python
	from tilelang.transform import PassContext
	with PassContext(config={"tl.enable_dump_ir": True, "tl.dump_ir_path": "./ir"}):
	    artifact = tilelang.lower(func, target="musa")
	print(artifact.kernel_source)
	print(artifact.device_mod.script())
	```

## `JIT.is_lazy_mode`

```Python
jit_function.is_lazy_mode() -> bool
```

* 功能：查询包装对象是否已选择内核工厂模式
* 参数：无。
* 返回值：bool。
* 使用注意：自动推断模式在初始化前不一定已确定；它用于诊断调用方式，不决定 GPU kernel 的同步行为。
* 使用示例：
	```Python
	make_add.compile()
	print(make_add.is_lazy_mode())
	```

## `JITKernel.from_tilelang_function`

```Python
JITKernel.from_tilelang_function(tilelang_func, **kwargs)
```

* 功能：从 PrimFunc 直接构造编译结果对象
* 参数：tilelang_func 为 PrimFunc；kwargs 对应 JITKernel 构造配置，包括 out_idx、execution_backend、target、target_host、verbose、pass_configs、compile_flags。
* 返回值：JITKernel。
* 使用注意：普通代码优先使用 tilelang.compile，以统一处理函数注解、默认值与缓存。from_database 是缓存恢复用的低层入口，不应手工拼接不匹配的二进制和源码。
* 使用示例：
	```Python
	kernel = tilelang.JITKernel.from_tilelang_function(
	    func, target="musa", execution_backend="tvm_ffi", out_idx=[1])
	```
