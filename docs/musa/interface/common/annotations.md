# 布局与调度注解

注解描述内核的预期性质或调度选择；由用户提供的信息必须符合真实访问关系。

## `T.annotate_layout`

```Python
T.annotate_layout(
    layout_map: dict,
    allow_reannotation: bool = False,
    allow_buffer_region: bool = False,
)
```

* 功能：为缓冲区或明确允许的区域指定布局。布局是逻辑索引到线程/物理位置的映射，不执行数据重排。
* 参数：
	* `layout_map`：Buffer→Layout/Fragment 的字典。
	* `allow_reannotation`：是否允许覆盖既有布局注解；覆盖后所有访问仍须保持一致。
	* `allow_buffer_region`：是否允许以 BufferRegion 作为注解键。
* 返回值：注解语句。
* 使用注意：布局注解不会搬运或转换数据。重注解前后的访问必须指向正确物理数据；视图/别名的布局与后续 GEMM/TME 要求必须相容。
* 使用示例：
	```Python
	T.annotate_layout({A_shared: shared_layout, C_local: accum_layout})
	```

## `T.annotate_safe_value`

```Python
T.annotate_safe_value(safe_value_map: dict)
```

* 功能：为缓冲区指定可用于边界处理的安全值。
* 参数：
	* `safe_value_map`：Buffer→安全填充值的字典。
* 返回值：注解语句。
* 使用注意：安全值参与边界处理，不表示缓冲区已经被填充；不能替代初始化，也不能放宽实际分配范围。
* 使用示例：
	```Python
	T.annotate_safe_value({A_shared: 0})
	```

## `T.annotate_restrict_buffers`

```Python
T.annotate_restrict_buffers(*buffers)
```

* 功能：标明可能存在别名的参数缓冲区，对所列参数取消 restrict 假设。虽然名字含 restrict，含义不是承诺这些缓冲区互不别名。
* 参数：
	* `buffers`：可能共享底层存储的一个或多个参数 Buffer。
* 返回值：注解语句。
* 使用注意：此接口对所列可能别名的参数取消 restrict 假设，不是声称它们互不别名；用户仍须保证重叠写入及依赖顺序正确。
* 使用示例：
	```Python
	T.annotate_restrict_buffers(A, B)
	```

## `T.annotate_l2_hit_ratio`

```Python
T.annotate_l2_hit_ratio(l2_hit_ratio_map: dict)
```

* 功能：为缓冲区声明 L2 持久化命中比例提示；影响缓存资源配置，不改变数值语义。
* 参数：
	* `l2_hit_ratio_map`：Buffer→0～1 命中比例的字典；作用于相应访问窗口。
* 返回值：注解语句。
* 使用注意：只用于 global 缓冲区，比例在 [0,1]；它是持久化缓存提示，不保证实际命中率，也不替代数据正确性同步。
* 使用示例：
	```Python
	T.annotate_l2_hit_ratio({A: 1.0})
	```

## `T.annotate_min_blocks_per_sm`

```Python
T.annotate_min_blocks_per_sm(n: int)
```

* 功能：声明每个 SM 的最少驻留 block 数提示，用于启动资源约束。
* 参数：
	* `n`：正编译期整数；须与线程数及资源限制相容。
* 返回值：注解语句。
* 使用注意：正编译期提示须与线程数和寄存器/共享内存用量相容；不保证任意大小内核都能达到指定驻留数。
* 使用示例：
	```Python
	T.annotate_min_blocks_per_sm(2)
	```

## `T.use_swizzle`

```Python
T.use_swizzle(
    panel_size: int,
    order: str = 'row',
    enable: bool = True,
)
```

* 功能：调整二维网格的 block 执行次序；不改变张量元素布局。
* 参数：
	* `panel_size`：block 分组面板大小，须为正编译期整数。
	* `order`："row"、"column" 或 "mlx"。
	* `enable`：False 时不启用此调度提示。
* 返回值：网格调度注解。
* 使用注意：修改的是 block 调度次序，不是张量的物理布局；order 使用 row/column/mlx，不能据调度顺序建立 block 间数据依赖。
* 使用示例：
	```Python
	@T.prim_func
	def copy_grid(A: T.Tensor((128, 128), "float32"),
	              B: T.Tensor((128, 128), "float32")):
	    with T.Kernel(8, 8, threads=128) as (bx, by):
	        T.use_swizzle(panel_size=4, order="row")
	        for i, j in T.Parallel(16, 16):
	            B[bx * 16 + i, by * 16 + j] = A[bx * 16 + i, by * 16 + j]
	# 改变 block 的访问次序；B 与 A 的逻辑行列关系不变。
	```

## `T.assume`

```Python
T.assume(cond = None)
```

* 功能：向 TileLang 分析器声明必须成立的条件；不是运行时断言。
* 参数：
	* `cond`：应始终成立的逻辑条件。
* 返回值：条件约束语句。
* 使用注意：条件必须在所有相关执行中成立，且不是运行时检查。builtin_assume 不替代 TileLang 分析器约束；错误假设可能导致错误结果。
* 使用示例：
	```Python
	T.assume(N % 16 == 0)
	```

## `T.builtin_assume`

```Python
T.builtin_assume(condition: PrimExpr) -> PrimExpr
```

* 功能：为设备编译提供条件保证；不增加 TileLang 分析器约束。条件必须真实且无副作用；错误保证可能导致错误结果。
* 参数：
	* `condition`：标量 bool 表达式。
* 返回值：条件保证操作表达式。
* 使用注意：条件必须在所有相关执行中成立，且不是运行时检查。builtin_assume 不替代 TileLang 分析器约束；错误假设可能导致错误结果。
* 使用示例：
	```Python
	T.builtin_assume(N > 0)
	```

## `T.depend`

```Python
T.depend(
    value: PrimExpr,
    *dependencies: PrimExpr,
    distinct: bool = False,
) -> PrimExpr
```

* 功能：为返回值添加显式寄存器数据依赖，不改变数值；不建立线程同步或内存顺序。
* 参数：
	* `value`：32-bit float/int/uint 标量、x2 或 x4 值。
	* `dependencies`：最多 8 个受支持的依赖表达式。
	* `distinct`：是否要求独立的输出寄存器约束。
* 返回值：与 value 值和类型相同的表达式。
* 使用注意：只产生寄存器数据依赖并返回原值，不是 memory fence、线程同步或异步等待。依赖表达式数量及 32-bit/x2/x4 类型须满足接口限制。
* 使用示例：
	```Python
	y = T.depend(x, dependency)
	```

## `T.sched_boundary`

```Python
T.sched_boundary(*values) -> Call
```

* 功能：标记编译调度边界；可携带需要保留依赖的寄存器值。不是硬件 fence 或异步等待。
* 参数：
	* `values`：0～8 个寄存器表达式。
* 返回值：调度边界操作表达式。
* 使用注意：只表达编译调度边界，不是硬件屏障。携带值须符合寄存器表达式要求，不能用它发布 shared 数据或等待 TME。
* 使用示例：
	```Python
	T.sched_boundary(value)
	```
