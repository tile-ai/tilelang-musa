# 调优、测量与校验

`kernel` 是编译后的 `JITKernel`。优先通过 `kernel.get_profiler()` 取得带 MUSA 运行设备的 Profiler。完整内核定义见[编译入口](compilation.md)，串联运行流程见[性能分析](../../guides/performance.md)。

测量中的 `warmup`、`rep` 是毫秒预算，`n_warmup`、`n_repeat` 才是固定次数。MUSA 支持 `event`、`wall`、`cupti` 三种测量选择；兼容名称 `cupti` 在 MUSA 上记录 MUSA activity，不使用 CUDA CUPTI。

## `tilelang.autotune`

```Python
tilelang.autotune(func: Callable[_P, _T] | PrimFunc | None=None, *, configs: dict | Callable, warmup: int=25, rep: int=100, timeout: int=100, supply_type: tilelang.TensorSupplyType=tilelang.TensorSupplyType.Auto, ref_prog: Callable=None, supply_prog: Callable=None, rtol: float=0.01, atol: float=0.01, max_mismatched_ratio: float=0.01, skip_check: bool=False, manual_check_prog: Callable=None, cache_input_tensors: bool=False, do_not_specialize: tuple[str, ...] | list[str] | None=None, early_stop: bool=False, early_stop_factor: float=2.0)
```

* 功能：搜索候选编译配置，并选择通过验证的较快配置
* 参数：func 为被装饰函数；configs 为候选字典集合或产生候选的 callable；warmup/rep 为毫秒预算；timeout 为每次候选测量的秒数超时；supply_type 为输入生成策略；ref_prog 为参考程序；supply_prog(params) 自定义输入；rtol/atol/max_mismatched_ratio 为比较条件；skip_check 跳过检查；manual_check_prog 自定义比较；cache_input_tensors 控制复用输入；do_not_specialize 列出不参与特化的参数名；early_stop/early_stop_factor 控制提前结束慢候选。
* 返回值：调优包装对象；内核工厂调用取得已调优 kernel，eager 调用按原接口返回计算输出。
* 使用注意：configs 的键必须匹配内核工厂参数。保持 skip_check=False 并提供参考结果；超时不是停止已启动 GPU kernel 的保证。不同设备或测量条件下结果应重新验证。
* 使用示例：
	```Python
	@tilelang.autotune(configs=[{}], ref_prog=lambda x: x + 1,
	                   warmup=5, rep=10, max_mismatched_ratio=0.0)
	@tilelang.jit(target="musa", out_idx=[1])
	def tuned_add():
	    return func
	
	best = tuned_add()
	a = torch.ones(128, device="musa")
	torch.testing.assert_close(best(a), a + 1)
	print(best.get_tuner_result())
	```

## `Autotune.compile`

```Python
tuned_function.compile(*args, **kwargs) -> JITKernel
```

* 功能：取得指定参数的调优结果而不执行用户内核调用
* 参数：args/kwargs 为被装饰函数的参数。
* 返回值：最优候选对应的 JITKernel。
* 使用注意：必要时执行调优；不是绕过数值校验的纯编译快捷方式。
* 使用示例：
	```Python
	best = tuned_add.compile()
	```

## `Autotune.get_tunner`

```Python
tuned_function.get_tunner() -> AutoTuner
```

* 功能：取得该调优包装使用的调优器
* 参数：无。
* 返回值：AutoTuner。
* 使用注意：方法名按公开拼写 get_tunner 保留；需要先有足够调用参数建立调优状态。
* 使用示例：
	```Python
	tuner = tuned_add.get_tunner()
	```

## `tilelang.TensorSupplyType`

```Python
tilelang.TensorSupplyType.Auto
```

* 功能：选择 Profiler/Autotune 的默认输入生成策略
* 参数：Integer、Uniform、Normal、Randn、Zero、One、Auto。
* 返回值：枚举值，传给输入供应接口。
* 使用注意：策略不保证满足自定义索引、正数定义域或稀疏元数据要求；此类算子用 supply_prog 或真实输入。
* 使用示例：
	```Python
	profiler = kernel.get_profiler(tilelang.TensorSupplyType.One)
	```

## `Profiler.assert_allclose`

```Python
profiler.assert_allclose(reference_program: Callable, input_tensors: list[torch.Tensor] | None=None, atol: float=0.01, rtol: float=0.01, max_mismatched_ratio=0.01)
```

* 功能：调用参考程序和内核，比较输出
* 参数：reference_program 为参考 callable；input_tensors 为输入列表，None 自动生成；atol/rtol 为绝对/相对误差；max_mismatched_ratio 为允许超过误差的元素比例。
* 返回值：通过时无独立结果；不满足比较条件则抛异常。
* 使用注意：默认允许一定比例不匹配，需要逐元素严格通过时显式设为 0。输入顺序与 kernel 调用一致；参考程序应返回相同数量和含义的输出，避免依赖会被内核修改的输入。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa", out_idx=[1])
	profiler = kernel.get_profiler()
	a = torch.arange(128, device="musa", dtype=torch.float32)
	profiler.assert_allclose(lambda x: x + 1, input_tensors=[a],
	                         atol=0, rtol=0, max_mismatched_ratio=0.0)
	```

## `Profiler.manual_assert_close`

```Python
profiler.manual_assert_close(reference_program: Callable, input_tensors: list[torch.Tensor] | None=None, manual_check_prog: Callable=None)
```

* 功能：由自定义函数比较内核与参考输出
* 参数：reference_program 为参考 callable；input_tensors 为输入列表；manual_check_prog 接收内核输出集合与参考输出集合。
* 返回值：通过时无独立结果；比较函数可抛断言异常。
* 使用注意：必须提供可调用的 manual_check_prog；不同输出结构需要由比较函数处理。
* 使用示例：
	```Python
	def compare(actual, expected):
	    torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
	
	profiler.manual_assert_close(lambda x: x + 1, input_tensors=[a],
	                             manual_check_prog=compare)
	```

## `Profiler.assert_consistent`

```Python
profiler.assert_consistent(repeat=10)
```

* 功能：用相同输入重复运行并检查结果一致
* 参数：repeat 为重复比较次数，默认 10。
* 返回值：不一致时抛断言异常。
* 使用注意：一致不代表结果正确，仍需对照参考程序；不适用于有意随机或改变输入状态的算子。
* 使用示例：
	```Python
	profiler.assert_consistent(repeat=3)
	```

## `Profiler.do_bench`

```Python
profiler.do_bench(func: Callable | None=None, warmup: int=25, rep: int=100, n_warmup: int=0, n_repeat: int=0, input_tensors: list[torch.Tensor]=None, backend: str='event', quantiles: list[float] | None=None, return_mode: Literal['min', 'max', 'mean', 'median']='mean', dynamic_symbolic_constraints: dict[str, int] | None=None, device: int | torch.device | None=None, early_stop_baseline: float | None=None)
```

* 功能：测量内核或给定 callable 的执行时间
* 参数：func 为替代 callable，None 使用 kernel；warmup/rep 为毫秒预算；n_warmup/n_repeat 为固定次数覆盖；input_tensors 为真实输入；backend 为 MUSA 支持的 event/wall/cupti；quantiles 为 0～1 分位点；return_mode 为 min/max/mean/median；dynamic_symbolic_constraints 为动态变量名到值的字典；device 选择可见设备；early_stop_baseline 为毫秒阈值。
* 返回值：毫秒值，或指定 quantiles 时的分位数结果。
* 使用注意：设备上其他工作会影响结果。动态形状可提供 input_tensors 或完整符号约束。early_stop_baseline 触发时可能返回估计值，不等同于完整正式计时。
* 使用示例：
	```Python
	ms = profiler.do_bench(input_tensors=[a], backend="event",
	                       warmup=5, rep=20, n_repeat=10)
	print("milliseconds:", ms)
	```

## `Profiler.run_once`

```Python
profiler.run_once(func=None)
```

* 功能：用供应的输入执行一次内核或 callable
* 参数：func 为可选替代函数；None 使用原内核。
* 返回值：一次执行的结果。
* 使用注意：不传真实输入时依赖输入供应策略；不作为正式性能统计。
* 使用示例：
	```Python
	output = profiler.run_once()
	```

## `Profiler.__call__`

```Python
profiler(*args, **kwargs)
```

* 功能：转发一次内核调用
* 参数：args/kwargs 按已绑定 adapter 的调用规则传入。
* 返回值：内核调用结果。
* 使用注意：该形式不自动生成输入，不自动比较结果。
* 使用示例：
	```Python
	output = profiler(a)
	```

## `Profiler.func`

```Python
profiler.func
```

* 功能：取得已绑定的内核 callable
* 参数：只读属性。
* 返回值：可调用对象。
* 使用注意：手动构造未绑定 adapter 的 Profiler 不具备默认可调用内核；优先使用 kernel.get_profiler()。
* 使用示例：
	```Python
	callable_kernel = profiler.func
	output = callable_kernel(a)
	```

## `Profiler`

```Python
Profiler(params, result_idx, supply_type, adapter=None)
```

* 功能：手动构造测量对象
* 参数：params 为 KernelParam 列表；result_idx 为输出索引；supply_type 为输入生成策略；adapter 为调用包装。
* 返回值：Profiler。
* 使用注意：MUSA 用户优先使用 kernel.get_profiler()，以同时绑定运行设备和 adapter。with_runtime_device(runtime_device) 与 with_default_adapter(adapter) 返回自身，供需要手动组装的调用方使用。
* 使用示例：
	```Python
	profiler = kernel.get_profiler()
	```

## `tilelang.musa.profiler.do_bench`

```Python
tilelang.musa.profiler.do_bench(fn, warmup=25, rep=100, _n_warmup=0, _n_repeat=0, quantiles=None, fast_flush=True, backend='event', return_mode='mean', device=None, cache_size=256, early_stop_baseline=None)
```

* 功能：直接测量一个无参数 MUSA callable
* 参数：fn 为闭包；warmup/rep 为毫秒预算；_n_warmup/_n_repeat 为固定次数；quantiles/return_mode/backend/device/early_stop_baseline 同上；fast_flush 控制缓存刷新方式；cache_size 为刷新缓存大小，单位 MiB。
* 返回值：毫秒值或分位数结果。
* 使用注意：本接口以下划线命名的次数覆盖参数与 Profiler.do_bench 的拼写不同；event/cupti 默认刷新缓存，额外需要显存。
* 使用示例：
	```Python
	from tilelang.musa.profiler import do_bench
	ms = do_bench(lambda: kernel(a), warmup=5, rep=10,
	              _n_repeat=10, backend="event", cache_size=16)
	print(ms)
	```

## `AutoTuner`

```Python
AutoTuner(fn, configs)
AutoTuner.from_kernel(kernel, configs)
```

* 功能：显式创建调优器
* 参数：fn/kernel 为内核工厂，configs 为候选参数配置集合。
* 返回值：AutoTuner。
* 使用注意：需要进一步设置编译参数和正确性检查；完整装饰器形式通常更简洁。
* 使用示例：
	```Python
	from tilelang.autotuner import AutoTuner
	tuner = AutoTuner.from_kernel(lambda: func, configs=[{}])
	```

## `AutoTuner.set_compile_args`

```Python
tuner.set_compile_args(out_idx: list[int] | int | None=None, target: TargetLike | None=None, execution_backend: str | None=None, target_host: TargetLike | None=None, verbose: bool | None=None, pass_configs: dict[str, Any] | None=None, compile_flags: list[str] | str | None=None)
```

* 功能：配置调优候选的编译参数
* 参数：out_idx/target/execution_backend/target_host/verbose/pass_configs/compile_flags 同 tilelang.compile。
* 返回值：当前 AutoTuner。
* 使用注意：MUSA 执行后端的实际可用集合见运行接口，不按公共类型标注中的 CUDA 名称选择。
* 使用示例：
	```Python
	tuner.set_compile_args(target="musa", out_idx=[1],
	                       execution_backend="tvm_ffi")
	```

## `AutoTuner.set_profile_args`

```Python
tuner.set_profile_args(warmup: int=25, rep: int=100, timeout: int=30, supply_type: tilelang.TensorSupplyType=tilelang.TensorSupplyType.Auto, ref_prog: Callable=None, supply_prog: Callable=None, rtol: float=0.01, atol: float=0.01, max_mismatched_ratio: float=0.01, skip_check: bool=False, manual_check_prog: Callable=None, cache_input_tensors: bool=False, backend: str='event')
```

* 功能：配置调优输入、验证与测量
* 参数：warmup/rep 为毫秒预算；timeout 为秒；supply_type/ref_prog/supply_prog/rtol/atol/max_mismatched_ratio/skip_check/manual_check_prog/cache_input_tensors 与 autotune 含义一致；backend 为测量后端。
* 返回值：当前 AutoTuner。
* 使用注意：MUSA 使用 event 或兼容名称 cupti。提供自定义输入时，它们必须满足算子值域和索引约束。
* 使用示例：
	```Python
	tuner.set_profile_args(ref_prog=lambda x: x + 1,
	                       max_mismatched_ratio=0.0, backend="event")
	```

## `AutoTuner.run`

```Python
tuner.run(warmup: int=25, rep: int=100, timeout: int=180, use_pipeline: bool=False, early_stop: bool=False, early_stop_factor: float=2.0, on_trial: Callable[[dict], None] | None=None)
```

* 功能：执行候选编译、校验和测量
* 参数：warmup/rep 为测量预算；timeout 为候选测量秒数；use_pipeline 请求编译与测量重叠；early_stop/early_stop_factor 控制慢候选提前停止；on_trial 为候选结果回调。
* 返回值：AutotuneResult，含 latency、config、ref_latency、libcode、func、kernel。
* 使用注意：MUSA 使用单设备逐配置编译和测量。early_stop_factor 至少 1；on_trial 不能与 early_stop 同时启用。超时不保证终止 GPU 工作。
* 使用示例：
	```Python
	result = tuner.run(warmup=5, rep=10)
	best = result.kernel
	print(result.config, result.latency)
	```

## `set_autotune_inputs`

```Python
set_autotune_inputs(*args)
```

* 功能：在上下文中使用指定的真实输入进行调优
* 参数：可以传多个输入，或单个 tensor 列表/元组。
* 返回值：上下文管理器。
* 使用注意：从 tilelang.autotuner 导入；输入在上下文中捕获，会优先于 supply_prog。输入需与被调算子匹配，原地运算要考虑重复执行。
* 使用示例：
	```Python
	from tilelang.autotuner import set_autotune_inputs
	with set_autotune_inputs(a):
	    best = tuned_add()
	```

## `get_autotune_inputs`

```Python
get_autotune_inputs()
```

* 功能：读取当前调优输入捕获上下文
* 参数：无。
* 返回值：捕获的输入列表，或无捕获时 None。
* 使用注意：捕获状态按线程隔离；离开上下文后不会继续提供这些输入。
* 使用示例：
	```Python
	from tilelang.autotuner import get_autotune_inputs
	print(get_autotune_inputs())
	```

## `Profiler.with_runtime_device`

```Python
profiler.with_runtime_device(runtime_device)
```

* 功能：为手动构造的 Profiler 绑定运行设备抽象
* 参数：runtime_device 为与目标对应的运行设备对象，或 None。
* 返回值：当前 Profiler。
* 使用注意：普通 MUSA 代码用 kernel.get_profiler() 自动绑定；不应把 CUDA 运行设备抽象用于 MUSA kernel。
* 使用示例：
	```Python
	profiler = kernel.get_profiler()
	```

## `Profiler.with_default_adapter`

```Python
profiler.with_default_adapter(adapter)
```

* 功能：为手动构造的 Profiler 设置默认调用包装
* 参数：adapter 为对应 kernel 的执行 adapter。
* 返回值：当前 Profiler。
* 使用注意：adapter 参数与元数据必须对应；通常由 kernel.get_profiler() 一起设置。
* 使用示例：
	```Python
	profiler.with_default_adapter(kernel.adapter)
	```

## `AutoTuner.write_cache_dir`

```Python
tuner.write_cache_dir() -> Path
```

* 功能：查询调优缓存写入目录
* 参数：无。
* 返回值：Path。
* 使用注意：遵循第一个可写缓存根目录配置，不代表已成功写入结果。
* 使用示例：
	```Python
	print(tuner.write_cache_dir())
	```

## `AutoTuner.set_kernel_parameters`

```Python
tuner.set_kernel_parameters(k_parameters, f_parameters)
```

* 功能：记录被调函数的调用参数绑定
* 参数：k_parameters 为 (args, kwargs_items) 形式，f_parameters 为函数参数字典。
* 返回值：当前调优器。
* 使用注意：高级参数绑定入口；通常由 autotune 包装处理，不应与实际调用配置脱节。
* 使用示例：
	```Python
	tuner.set_kernel_parameters(((), ()), {})
	```

## `AutoTuner.generate_cache_key`

```Python
tuner.generate_cache_key(parameters, extra_parameters)
```

* 功能：为调优参数生成缓存标识
* 参数：parameters 与 extra_parameters 为参与标识的参数字典。
* 返回值：缓存键字符串，无法可靠生成时可能为 None。
* 使用注意：生成键不执行编译、校验或加载；实际调优缓存还依赖编译环境。
* 使用示例：
	```Python
	key = tuner.generate_cache_key({}, {})
	```

## `AutotuneResult`

```Python
AutotuneResult(latency=None, config=None, ref_latency=None,
               libcode=None, func=None, kernel=None)
```

* 功能：保存一次调优选择结果
* 参数：latency/ref_latency 为毫秒值；config 为配置字典；libcode 为源码；func 为函数；kernel 为可调用的编译结果。
* 返回值：结果对象。
* 使用注意：主要通过 tuner.run() 取得，不应手工填写延迟后当作实测证据。
* 使用示例：
	```Python
	result = tuner.run(warmup=5, rep=10)
	print(result.config, result.latency)
	```

## `AutotuneResult.save_to_disk`

```Python
result.save_to_disk(path, verbose=False)
```

* 功能：保存调优结果及依赖的编译产物
* 参数：path 为 Path；verbose 控制日志。
* 返回值：无独立结果。
* 使用注意：路径须可写；产物依赖设备目标、后端及运行环境，不保证跨机器可执行。
* 使用示例：
	```Python
	from pathlib import Path
	result.save_to_disk(Path("./artifacts/tuning"))
	```

## `AutotuneResult.load_from_disk`

```Python
AutotuneResult.load_from_disk(path, compile_args)
```

* 功能：恢复已保存的调优产物
* 参数：path 为 Path；compile_args 为与原产物匹配的 CompileArgs。
* 返回值：AutotuneResult。
* 使用注意：属于高级缓存恢复方式；一般用同样的 autotune 调用复用缓存。不能混合不匹配的库、元数据和工具链。
* 使用示例：
	```Python
	from tilelang.autotuner.param import AutotuneResult
	restored = AutotuneResult.load_from_disk(path, compile_args)
	```

## `tilelang.GPUEvent`

```Python
tilelang.GPUEvent(enable_timing=False, **kwargs)
```

* 功能：取得所选 GPU 运行环境的事件对象，用于记录或同步 stream 上的执行位置
* 参数：enable_timing 控制是否记录时间；kwargs 遵循当前运行环境的事件构造参数。
* 返回值：事件对象；MUSA 环境使用 torch.musa.Event。
* 使用注意：事件计时不包括编译和 host 数据准备。明确操作 MUSA 时也可直接使用 torch.musa.Event；跨 stream 需明确事件记录与依赖顺序。
* 使用示例：
	```Python
	start = torch.musa.Event(enable_timing=True)
	end = torch.musa.Event(enable_timing=True)
	start.record()
	output = kernel(a)
	end.record()
	end.synchronize()
	print(start.elapsed_time(end))
	```

## `tilelang.utils.get_tensor_supply`

```Python
get_tensor_supply(supply_type=tilelang.TensorSupplyType.Integer,
                  *, device_provider=None)
```

* 功能：为参数元数据构造输入生成函数
* 参数：supply_type 为输入策略；device_provider 是可选的设备查询函数。
* 返回值：接收 KernelParam 并返回对应 tensor 或标量的 callable。
* 使用注意：特殊索引、稀疏元数据与特定定义域不能只依赖通用随机输入；动态形状需要先确定实际尺寸。
* 使用示例：
	```Python
	from tilelang.utils.tensor import get_tensor_supply
	supply = get_tensor_supply(tilelang.TensorSupplyType.One,
	                           device_provider=lambda: torch.device("musa"))
	a = supply(kernel.params[0])
	```

## `tilelang.utils.torch_assert_close`

```Python
torch_assert_close(
    tensor_a, tensor_b, rtol=0.01, atol=0.001, max_mismatched_ratio=0.001,
    verbose=False, equal_nan=True, check_device=True, check_dtype=True,
    check_layout=True, check_stride=False, base_name="LHS", ref_name="RHS",
)
```

* 功能：按误差与不匹配比例检查两个 tensor
* 参数：tensor_a/tensor_b 为待比较 tensor；rtol/atol 为误差；max_mismatched_ratio 为允许不匹配比例；verbose 控制详情；equal_nan 控制 NaN 比较；check_device/check_dtype/check_layout/check_stride 控制元数据检查；base_name/ref_name 用于诊断标签。
* 返回值：通过时无独立值，失败时抛断言异常。
* 使用注意：默认允许少量元素不匹配；需要所有元素满足条件时设比例为 0。equal_nan=True 不代表 NaN 是算子的预期输出，需由参考语义确定。
* 使用示例：
	```Python
	from tilelang.utils.tensor import torch_assert_close
	torch_assert_close(kernel(a), a + 1, rtol=0, atol=0,
	                   max_mismatched_ratio=0.0)
	```
