# 编译选项

通过 `tilelang.compile(..., pass_configs={...})`、`@tilelang.jit(pass_configs={...})` 或 `T.annotate_pass_configs(...)` 设置。本文标题和示例统一使用实际字符串配置键，也可以使用值相同的 `tilelang.PassConfigKey` 枚举成员；调用级同名配置覆盖函数内注解。MP31 特定选项见[MP31 编译选项](../mp31/compiler_options.md)，环境默认值见[环境变量](environment.md)。

以下示例中的 `func` 是待编译的 `@T.prim_func`，完整定义及调用示例见[编译入口](compilation.md)。改变配置后需要重新编译；已有 kernel 对象不会随配置字典自动变化。

## `tilelang.transform.PassContext`

```Python
PassContext(opt_level=2, required_pass=None, disabled_pass=None,
            instruments=None, config=None)
```

* 功能：为直接 lowering 或显式 pass 调用设置编译上下文
* 参数：opt_level 为优化级别；required_pass/disabled_pass 为 pass 名称列表；instruments 为编译观察器；config 为配置字典。
* 返回值：上下文管理器。
* 使用注意：直接使用 tilelang.lower 时在上下文中设置选项；高级 JIT 编译通常直接传 pass_configs，避免混淆不同层次的配置。
* 使用示例：
	```Python
	from tilelang.transform import PassContext
	with PassContext(config={"tl.disable_thread_storage_sync": False}):
	    artifact = tilelang.lower(func, target="musa")
	```

## `tl.Simplify`

```Python
pass_configs = {"tl.Simplify": {"enable_simplify_let_inline": True}}
```

* 功能：配置 TileLang 表达式简化
* 参数：字典字段及默认值见下表。
* 返回值：不单独返回值，影响编译结果。
* 使用注意：这些字段嵌套在 tl.Simplify 字典中，不作为 pass_configs 顶层键。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa", pass_configs={
	    "tl.Simplify": {"enable_simplify_let_inline": False},
	})
	```

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `transitively_prove_inequalities` | `False` | 传递证明不等式 |
| `convert_boolean_to_and_of_ors` | `False` | 将布尔表达式转换为合取的析取形式 |
| `apply_constraints_to_boolean_branches` | `False` | 在布尔分支中应用约束 |
| `propagate_knowns_to_prove_conditional` | `False` | 用已知值证明条件 |
| `propagate_knowns_to_simplify_expressions` | `False` | 用已知值简化表达式 |
| `enable_simplify_let_inline` | `True` | 内联可简化的 let 绑定 |

## `arith.z3_rlimit`

```Python
pass_configs = {"arith.z3_rlimit": 10_000}
```

* 功能：限制符号证明中每次 Z3 检查的资源预算
* 参数：int，范围 0～2**32-1；默认值 `100_000`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：0 表示不限制；预算不是毫秒超时，也不是整个编译过程共享的次数。显式 analyzer 配置优先。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"arith.z3_rlimit": 10_000})
	```

## `tl.disable_buffer_init_check`

```Python
pass_configs = {"tl.disable_buffer_init_check": False}
```

* 功能：关闭缓冲区读取前初始化检查
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：默认检查未初始化读取并给出诊断；关闭检查不会初始化存储或使未定义值合法。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_buffer_init_check": False})
	```

## `tl.disable_data_race_check`

```Python
pass_configs = {"tl.disable_data_race_check": False}
```

* 功能：关闭并行访问竞争检查
* 参数：bool；默认值 `True`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：设为 False 启用检查；TILELANG_ENABLE_DATA_RACE_CHECK 可改变未显式设置时的默认行为。检查可能报告保守的误报。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_data_race_check": False})
	```


## `tl.enable_fma_contraction`

```Python
pass_configs = {"tl.enable_fma_contraction": False}
# 等价枚举：tilelang.PassConfigKey.TL_ENABLE_FMA_CONTRACTION
```

* 功能：允许将向量表达式中的乘法与加减法合成为融合乘加。
* 参数：bool；默认值 `False`。设为 True 时，支持 FP16/BF16 x2、x4、x8、x12、x16 以及 FP32 x2、x4、x6、x8 向量的 `a * b + c` 和 `c + a * b`，以及 FP32 x4 的 `a * b - c`。已有宽向量可按 x2/x4 分组执行，不会因此改变循环的向量化宽度。
* 返回值：不单独返回值，影响生成的 kernel。
* 使用注意：融合运算只在最终结果处舍入，与先计算并舍入乘积、再执行加减法的结果可能不同。融合沿用对应 `T.fma2`、`T.fma4` 的舍入规则；不是启用 fast math，也不保证所有标量或跨语句的乘加都会融合。显式 `T.fma2`、`T.fma4` 和 GEMM 的 FMA 实现不受该开关影响。未设置或设置 False 时，TileLang 不主动将这些表达式改为 FMA；设备编译器自身的融合行为不由该开关控制。
* 使用示例：下面的 FP32 输入中，分开的乘加结果为 0，融合结果为 `-2**-46`。输入与输出均由各线程独立访问，无需额外线程同步。
	```Python
	import torch
	import torch_musa
	import tilelang
	import tilelang.language as T

	@T.prim_func
	def multiply_add(A: T.Tensor((512,), "float32"),
	                 B: T.Tensor((512,), "float32"),
	                 C: T.Tensor((512,), "float32"),
	                 D: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        idx = T.Ramp(tx * 4, 1, 4)
	        D[idx] = A[idx] * B[idx] + C[idx]

	a = torch.full((512,), 1 + 2**-23, device="musa", dtype=torch.float32)
	b = torch.full_like(a, 1 - 2**-23)
	c = torch.full_like(a, -1)
	separate = tilelang.compile(multiply_add, out_idx=[3], target="musa",
	    pass_configs={"tl.enable_fma_contraction": False})
	fused = tilelang.compile(multiply_add, out_idx=[3], target="musa",
	    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FMA_CONTRACTION: True})
	torch.testing.assert_close(separate(a, b, c), torch.zeros_like(a), rtol=0, atol=0)
	torch.testing.assert_close(fused(a, b, c), torch.full_like(a, -2**-46),
	                           rtol=0, atol=0)
	```

## `tl.device_compile_flags`

```Python
pass_configs = {"tl.device_compile_flags": ["-O2"]}
```

* 功能：附加设备编译参数
* 参数：list[str]；默认值 `None`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：参数由实际 MUSA 编译器解释，参与编译缓存标识；列表元素按 shell 风格拆分。直接设置此配置时传列表；需要字符串形式时使用编译入口的 compile_flags 参数。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.device_compile_flags": ["-O2"]})
	```

## `tl.config_index_bitwidth`

```Python
pass_configs = {"tl.config_index_bitwidth": 64}
```

* 功能：设置索引位宽配置
* 参数：int；默认值 `32`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：通常保持 32；需要更宽索引时可设为 64，并检查最终访问表达式及地址范围。关闭 MUSA 索引类型提升时不使用该配置步骤。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.config_index_bitwidth": 64})
	```

## `tl.enable_reducer_plan_verbose`

```Python
pass_configs = {"tl.enable_reducer_plan_verbose": True}
```

* 功能：输出归约物理方案选择与拒绝原因
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：用于分析归约布局和线程参与范围；不会自动改变用户的归约定义。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.enable_reducer_plan_verbose": True})
	```

## `tl.layout_cost_model`

```Python
pass_configs = {"tl.layout_cost_model": "io-aware"}
```

* 功能：选择自由布局推断候选的排序方式
* 参数：str："register-count" 或 "io-aware"；默认值 `"register-count"`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：未显式设置时可由 TILELANG_LAYOUT_COST_MODEL 提供默认值。io-aware 考虑全局访存，不能保证所有算子更快。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.layout_cost_model": "io-aware"})
	```

## `tl.reducer_force_baseline`

```Python
pass_configs = {"tl.reducer_force_baseline": True}
```

* 功能：强制归约使用全参与线程的基准方案
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：适合对照自动选择的窄线程方案；数值语义相同，寄存器、同步与性能可能不同。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.reducer_force_baseline": True})
	```

## `tl.disable_safe_memory_legalize`

```Python
pass_configs = {"tl.disable_safe_memory_legalize": False}
```

* 功能：关闭自动访存边界合法化
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：对应字符串键 tl.disable_safe_memory_legalize。只有用户已证明访问有效时才能关闭；它不修正实际越界。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_safe_memory_legalize": False})
	```

## `tl.disable_enhanced_vectorize_proof`

```Python
pass_configs = {"tl.disable_enhanced_vectorize_proof": True}
```

* 功能：关闭额外的有界连续性证明
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：普通符号向量化保留；复杂地址可能选择较小宽度，但证明开销可能减少。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_enhanced_vectorize_proof": True})
	```

## `tl.enable_layout_inference_pruning`

```Python
pass_configs = {"tl.enable_layout_inference_pruning": True}
```

* 功能：启用布局推断候选裁剪与寄存器估计复用
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：影响编译过程与候选搜索；更改后仍需校验生成布局、数值和性能。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.enable_layout_inference_pruning": True})
	```

## `tl.enable_async_copy`

```Python
pass_configs = {"tl.enable_async_copy": False}
```

* 功能：允许把符合条件的普通搬运自动转为异步搬运
* 参数：bool；默认值 `True`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：是否转换还取决于地址、宽度和周围流水循环等条件；False 不是取消显式 T.async_copy 的等待义务。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.enable_async_copy": False})
	```

## `tl.enable_lower_ldgstg`

```Python
pass_configs = {"tl.enable_lower_ldgstg": True}
```

* 功能：允许符合条件的全局向量访存采用 LDG/STG 路径
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：不表示任意访存都能向量化；对齐、类型和连续性必须满足要求。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.enable_lower_ldgstg": True})
	```

## `tl.enable_lower_ldgstg_predicated`

```Python
pass_configs = {"tl.enable_lower_ldgstg_predicated": True}
```

* 功能：允许带谓词的全局访存采用 LDG/STG 路径
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：针对支持的补零 load 和条件 store；启用不会放宽地址有效性要求。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.enable_lower_ldgstg_predicated": True})
	```

## `tl.enable_vectorize_planner_verbose`

```Python
pass_configs = {"tl.enable_vectorize_planner_verbose": True}
```

* 功能：输出向量化规划的宽度选择诊断
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：只有执行相应规划时才有输出；该选项本身不启用向量化。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.enable_vectorize_planner_verbose": True})
	```

## `tl.debug_merge_shared_memory_allocations`

```Python
pass_configs = {"tl.debug_merge_shared_memory_allocations": True}
```

* 功能：输出 shared 分配合并诊断
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：诊断不替代硬件资源检查，关注合并后的总量及生命周期。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.debug_merge_shared_memory_allocations": True})
	```

## `tl.enable_aggressive_shared_memory_merge`

```Python
pass_configs = {"tl.enable_aggressive_shared_memory_merge": True}
```

* 功能：启用更积极的 shared 分配合并
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：与关闭共享内存复用的选项不同；更改后检查实际 shared 占用与同步。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.enable_aggressive_shared_memory_merge": True})
	```

## `tl.disable_shared_memory_reuse`

```Python
pass_configs = {"tl.disable_shared_memory_reuse": True}
```

* 功能：关闭根据生命周期复用 shared 存储
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：分配仍可合并为同一块内存，但各缓冲区占独立区域，可能导致 shared 超限。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_shared_memory_reuse": True})
	```

## `tl.disable_loop_unswitching`

```Python
pass_configs = {"tl.disable_loop_unswitching": True}
```

* 功能：关闭循环条件外提优化
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：用于观察代码大小、分支及编译差异，不改变用户循环的定义。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_loop_unswitching": True})
	```

## `tl.loop_unswitching_allow_non_trivial_else`

```Python
pass_configs = {"tl.loop_unswitching_allow_non_trivial_else": True}
```

* 功能：允许对具有非平凡 else 分支的循环进行条件外提
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：可能增加代码大小；仅在循环条件外提未关闭时有意义。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.loop_unswitching_allow_non_trivial_else": True})
	```

## `tl.if_stmt_binding_inline_replayable_binds`

```Python
pass_configs = {"tl.if_stmt_binding_inline_replayable_binds": False}
```

* 功能：允许分发条件时内联可以重放的标量绑定
* 参数：bool；默认值 `True`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：用于使搬运和计算更容易被流水规划识别；不代表任意有副作用的表达式都能复制。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.if_stmt_binding_inline_replayable_binds": False})
	```

## `tl.disable_thread_storage_sync`

```Python
pass_configs = {"tl.disable_thread_storage_sync": False}
```

* 功能：关闭自动 shared 线程同步插入
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：关闭后由用户保证线程可见性、异步等待及存储复用顺序；显式同步接口仍保留。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_thread_storage_sync": False})
	```

## `tl.force_let_inline`

```Python
pass_configs = {"tl.force_let_inline": True}
```

* 功能：在前期处理中强制内联 let 绑定
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：用于检查绑定表达式与调度之间的影响；可能改变代码大小和编译开销。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.force_let_inline": True})
	```

## `tl.ast_print_enable`

```Python
pass_configs = {"tl.ast_print_enable": True}
```

* 功能：启用编译中的 AST 诊断打印
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：只有相应诊断位置被执行时才输出，不是生成设备源码的接口。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.ast_print_enable": True})
	```

## `tl.layout_visualization_enable`

```Python
pass_configs = {"tl.layout_visualization_enable": True}
```

* 功能：启用推断布局的文本或图形输出
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：图形格式需要相应绘图依赖；不支持绘制的形状可能只输出文本。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.layout_visualization_enable": True})
	```

## `tl.layout_visualization_formats`

```Python
pass_configs = {"tl.layout_visualization_formats": "txt,svg"}
```

* 功能：指定布局可视化格式
* 参数：str：txt/png/pdf/svg/all，或逗号分隔组合；默认值 `""`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：空字符串默认 txt；需要同时启用 tl.layout_visualization_enable。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.layout_visualization_formats": "txt,svg"})
	```

## `tl.storage_rewrite_detect_inplace`

```Python
pass_configs = {"tl.storage_rewrite_detect_inplace": True}
```

* 功能：允许存储重写识别可安全原地更新的临时存储
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：可能减少临时存储，也会改变物理别名关系；不意味着任意参数都允许别名。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.storage_rewrite_detect_inplace": True})
	```



## `tirx.disable_vectorize`

```Python
pass_configs = {"tirx.disable_vectorize": True}
```

* 功能：关闭受该选项控制的循环向量化
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：不禁止用户显式 packed 指令，也不把向量参数改成标量类型。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tirx.disable_vectorize": True})
	```

## `tl.disable_out_of_bound_warning`

```Python
pass_configs = {"tl.disable_out_of_bound_warning": False}
```

* 功能：关闭安全访存分析的越界警告
* 参数：bool；默认值 `True`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：只控制诊断，不关闭边界合法化；需要诊断时设置 False。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_out_of_bound_warning": False})
	```

## `tl.enable_dump_ir`

```Python
pass_configs = {"tl.enable_dump_ir": True}
```

* 功能：在编译过程中导出各阶段 IR
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：与 tl.dump_ir_path 配合，缓存命中可能不重新执行编译。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.enable_dump_ir": True})
	```

## `tl.dump_ir_path`

```Python
pass_configs = {"tl.dump_ir_path": "./artifacts/ir"}
```

* 功能：设置编译 IR 导出目录
* 参数：str，目录路径；默认值 `"./dump_ir/"`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：需要启用 tl.enable_dump_ir；目录必须可写，多进程任务应使用各自目录。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.dump_ir_path": "./artifacts/ir"})
	```

## `tl.pass_profile`

```Python
pass_configs = {"tl.pass_profile": True}
```

* 功能：启用编译 pass 耗时统计
* 参数：bool；默认值 `False`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：测量的是编译耗时，不是 GPU 内核执行时间；显式配置优先于环境默认值。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.pass_profile": True})
	```

## `tl.pass_profile_threshold_ms`

```Python
pass_configs = {"tl.pass_profile_threshold_ms": 1.0}
```

* 功能：只显示耗时达到阈值的编译 pass
* 参数：非负有限数值，单位毫秒；默认值 `0`。
* 返回值：不单独返回值，影响编译配置或诊断。
* 使用注意：0 显示全部；须启用编译 pass 计时，显式阈值优先于对应环境变量。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.pass_profile_threshold_ms": 1.0})
	```


## `tl.enable_fast_math`

```Python
pass_configs = {"tl.enable_fast_math": True}
```

* 功能：请求设备编译器启用快速数学优化
* 参数：bool；默认 False。
* 返回值：不单独返回值。
* 使用注意：适用于 MUSA 的 TVM FFI、Cython 和 MTRTC 路径。三条路径均可通过 `compile_flags` 或 `tl.device_compile_flags` 显式指定 `-fno-fast-math` 来覆盖该开关。TVM FFI 和 Cython 也支持通过 [`TVM_MUSA_FLAGS`](environment.md#tvm_musa_flags) 传入该参数，MTRTC 不读取此环境变量。命中缓存时，单独修改环境变量不会触发重新编译，建议使用 `compile_flags` 显式覆盖。快速数学可能改变舍入方式以及对 NaN 和无穷值的处理，请检查计算精度。
* 使用示例：输入为 32 个 1，输出应为 32 个 2。
	```Python
	import tilelang
	import tilelang.language as T
	import torch

	@T.prim_func
	def func(x: T.Tensor((32,), "float32"), y: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        for i in T.Parallel(32):
	            y[i] = T.exp2(x[i])

	kernel = tilelang.compile(func, target="musa", out_idx=[1],
	                          pass_configs={"tl.enable_fast_math": True})
	x = torch.ones(32, device="musa", dtype=torch.float32)
	torch.testing.assert_close(kernel(x), torch.full_like(x, 2.0))
	```

## `tirx.Simplify`

```Python
pass_configs = {"tirx.Simplify": {}}
```

* 功能：配置 TVM TIR 表达式简化
* 参数：字典配置，以下字段均为 bool，默认 False；空字典使用默认配置。
* 返回值：不单独返回值。
* 使用注意：与 tl.Simplify 是不同配置对象；通常无需覆盖 TVM 默认配置。不要把 False 当作该对象的配置字典。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tirx.Simplify": {}})
	```


| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `transitively_prove_inequalities` | `False` | 使用作用域内约束的传递组合证明条件 |
| `propagate_knowns_to_prove_conditional` | `False` | 传播已知缓冲区值，尝试证明条件 |
| `propagate_knowns_to_simplify_expressions` | `False` | 传播已知缓冲区值，替换可确定的读取表达式 |
| `convert_boolean_to_and_of_ors` | `False` | 将条件转换为合取的析取形式后简化 |
| `apply_constraints_to_boolean_branches` | `False` | 使用其他布尔分支提供的约束简化当前分支 |

字段必须嵌套在 `"tirx.Simplify"` 字典中。例如：

```Python
kernel = tilelang.compile(func, target="musa", pass_configs={
    "tirx.Simplify": {"transitively_prove_inequalities": True},
})
```

## `tl.disable_fragment_vectorize`

```Python
pass_configs = {"tl.disable_fragment_vectorize": True}
```

* 功能：关闭自动 fragment-only 循环向量化
* 参数：bool；默认 False（可识别的 SDK 版本不低于 5.3 时），否则 True。
* 返回值：不单独返回值。
* 使用注意：显式值覆盖版本默认策略；不会关闭所有其他向量化，也不改写显式 packed 接口。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_fragment_vectorize": True})
	```

## `tl.enable_musa_burst`

```Python
pass_configs = {"tl.enable_musa_burst": True}
```

* 功能：启用 MUSA 后期 SIMD 向量化规划
* 参数：bool；默认 False。
* 返回值：不单独返回值。
* 使用注意：只影响可证明满足条件的访问和计算；与归约 burst 是独立选项。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.enable_musa_burst": True})
	```

## `tl.enable_reduce_burst`

```Python
pass_configs = {"tl.enable_reduce_burst": True}
```

* 功能：启用 MUSA 归约 burst 优化
* 参数：bool；默认 False。
* 返回值：不单独返回值。
* 使用注意：仅作用于满足类型、归约布局等条件的情况；不改变 nan_propagate 的用户语义。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.enable_reduce_burst": True})
	```

## `tl.disable_index_type_promotion`

```Python
pass_configs = {"tl.disable_index_type_promotion": False}
```

* 功能：禁止 MUSA 展平缓冲区时提升索引类型
* 参数：bool；默认 False。
* 返回值：不单独返回值。
* 使用注意：大索引可能溢出；启用前须证明索引范围可由现有类型表达。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_index_type_promotion": False})
	```

## `tl.disable_vectorize_single_side`

```Python
pass_configs = {"tl.disable_vectorize_single_side": True}
```

* 功能：关闭单侧访存向量化
* 参数：bool；默认 False。
* 返回值：不单独返回值。
* 使用注意：与 LDG/STG 开关及整体循环向量化设置共同决定实际路径。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_vectorize_single_side": True})
	```

## `tl.disable_predicated_async_copy`

```Python
pass_configs = {"tl.disable_predicated_async_copy": True}
```

* 功能：禁止自动把带谓词的普通搬运转为异步路径
* 参数：bool；默认 True。
* 返回值：不单独返回值。
* 使用注意：False 允许符合条件的转换；不是取消源边界保护，也不是强制所有带条件搬运使用异步指令。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_predicated_async_copy": True})
	```

## `tl.disable_safe_copy_predication`

```Python
pass_configs = {"tl.disable_safe_copy_predication": False}
```

* 功能：省略普通 Copy 路径的额外安全谓词
* 参数：bool；默认 False。
* 返回值：不单独返回值。
* 使用注意：只有已证明访问有效且尾块不需要该谓词时才能启用；错误使用可能改变结果或越界。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_safe_copy_predication": False})
	```

## `tl.disable_safe_robust_copy_predication`

```Python
pass_configs = {"tl.disable_safe_robust_copy_predication": False}
```

* 功能：省略 robust 异步搬运中独立于 descriptor 的额外谓词
* 参数：bool；默认 False。
* 返回值：不单独返回值。
* 使用注意：descriptor 的地址范围保护仍存在，但不能代替任意用户条件。False 时条件不成立的补零语义仍需保留。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_safe_robust_copy_predication": False})
	```


## `tl.UnrollLoop`

```Python
pass_configs = {"tl.UnrollLoop": {"auto_max_step": 32, "explicit_unroll": False}}
```

* 功能：设置 TileLang 循环展开策略。
* 参数：配置字典包含 `auto_max_step=0`（自动展开工作量阈值）、`auto_max_depth=8`（最大嵌套深度）、`auto_max_extent=0`（自动展开长度阈值）、`explicit_unroll=False`（是否直接展开 IR）、`unroll_local_access=False`（是否展开局部存储访问）。
* 返回值：不单独返回值，影响生成循环。
* 使用注意：这些字段放在 `tl.UnrollLoop` 字典内。较大阈值或直接展开可能显著增加代码大小；MUSA 的 `T.unroll(..., unroll_factor=N)` 是局部编译器提示，与本配置不是同一个入口。公共 `tirx.UnrollLoop` 对象控制 TVM 对应 pass，不代替这里使用的 TileLang 策略。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa", pass_configs={
	    "tl.UnrollLoop": {"auto_max_step": 32, "explicit_unroll": False},
	})
	```
