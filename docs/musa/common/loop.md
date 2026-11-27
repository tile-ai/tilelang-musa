# 循环接口

## `T.Parallel`

```Python
T.Parallel(
    *extents: int | PrimExpr,
    coalesced_width: int | None = None,
    loop_layout: Any | None = None,
    annotations: dict[str, Any] | None = None,
) -> ForFrame
```

* 功能：声明由线程协作执行的多维并行元素循环。
* 参数：
	* `extents`：每个逻辑维度的迭代元素数。
	* `coalesced_width`：连续合并访存的元素数；不是字节数。省略时自动选择。
	* `loop_layout`：并行循环的线程与元素分配布局；省略时由编译器推断。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：并行循环作用域。
* 使用注意：循环迭代由线程协作分配，不能按顺序循环的执行次序推理。不同迭代写相同位置时须使用合法的归约或原子操作。
* 使用示例：
	```Python
	for i, j in T.Parallel(16, 16):
	    B[i, j] = A[i, j]
	```

## `T.serial`

```Python
T.serial(
    start: PrimExpr,
    stop: PrimExpr | None = None,
    step: PrimExpr | None = None,
    *,
    annotations: dict[str, Any] | None = None,
) -> ForFrame
```

* 功能：声明顺序循环。
* 参数：
	* `start`：起点；只传一个位置参数时，该参数作为终点，起点为 0。
	* `stop`：不包含在迭代范围内的终点。
	* `step`：步长；省略时为 1。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：循环作用域。
* 使用注意：顺序指当前执行线程内的迭代顺序，不是所有线程串行执行；循环内部的 block 同步必须被全部参与线程一致到达。
* 使用示例：
	```Python
	for i in T.serial(8):
	    B[i] = A[i]
	```

## `T.unroll`

```Python
T.unroll(
    start: PrimExpr,
    stop: PrimExpr | None = None,
    step: PrimExpr | None = None,
    *,
    explicit: bool = False,
    unroll_factor: int | None = None,
    annotations: dict[str, Any] | None = None,
) -> ForFrame
```

* 功能：声明循环展开或部分展开；不改变逻辑迭代次数。
* 参数：
	* `start`：起点；只传一个位置参数时，该参数作为终点，起点为 0。
	* `stop`：不包含在迭代范围内的终点。
	* `step`：步长；省略时为 1。
	* `explicit`：是否要求显式展开循环体。
	* `unroll_factor`：部分展开因子，须为正编译期整数；None 使用默认展开策略。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：循环作用域。
* 使用注意：unroll_factor 是正编译期整数；展开不改变迭代总数，也不消除数据依赖或访存边界。展开过多会增加代码及寄存器占用。
* 使用示例：
	```Python
	@T.prim_func
	def partial_unroll(A: T.Tensor((512,), "float32"),
	                   B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=32):
	        tx = T.get_thread_binding()
	        for i in T.unroll(16, unroll_factor=4):
	            B[tx * 16 + i] = A[tx * 16 + i] * 2.0
	# 每个线程仍执行 16 次逻辑迭代，因子 4 只改变展开组织。
	```

## `T.vectorized`

```Python
T.vectorized(
    start: PrimExpr,
    stop: PrimExpr | None = None,
    *,
    annotations: dict[str, Any] | None = None,
) -> ForFrame
```

* 功能：声明向量化循环，要求访问和运算能满足对应向量宽度。
* 参数：
	* `start`：起点；只传一个位置参数时，该参数作为终点，起点为 0。
	* `stop`：不包含在迭代范围内的终点。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：循环作用域。
* 使用注意：每次向量访存的连续性、对齐及类型须满足要求；不能用向量化掩盖越界或线程间数据竞争。
* 使用示例：
	```Python
	for i in T.vectorized(8):
	    B[i] = A[i]
	```

## `T.Serial`

```Python
T.Serial(
    start: PrimExpr,
    stop: PrimExpr | None = None,
    step: PrimExpr | None = None,
    *,
    annotations: dict[str, Any] | None = None,
) -> ForFrame
```

* 功能：T.serial 的同义接口，参数与执行语义相同。
* 参数：
	* `start`：起点；只传一个位置参数时，该参数作为终点，起点为 0。
	* `stop`：不包含在迭代范围内的终点。
	* `step`：步长；省略时为 1。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：循环作用域。
* 使用注意：顺序指当前执行线程内的迭代顺序，不是所有线程串行执行；循环内部的 block 同步必须被全部参与线程一致到达。
* 使用示例：
	```Python
	for i in T.Serial(8):
	    B[i] = A[i]
	```

## `T.Unroll`

```Python
T.Unroll(
    start: PrimExpr,
    stop: PrimExpr | None = None,
    step: PrimExpr | None = None,
    *,
    explicit: bool = False,
    unroll_factor: int | None = None,
    annotations: dict[str, Any] | None = None,
) -> ForFrame
```

* 功能：T.unroll 的同义接口，参数与执行语义相同。
* 参数：
	* `start`：起点；只传一个位置参数时，该参数作为终点，起点为 0。
	* `stop`：不包含在迭代范围内的终点。
	* `step`：步长；省略时为 1。
	* `explicit`：是否要求显式展开循环体。
	* `unroll_factor`：部分展开因子，须为正编译期整数；None 使用默认展开策略。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：循环作用域。
* 使用注意：unroll_factor 是正编译期整数；展开不改变迭代总数，也不消除数据依赖或访存边界。展开过多会增加代码及寄存器占用。
* 使用示例：
	```Python
	@T.prim_func
	def partial_unroll(A: T.Tensor((512,), "float32"),
	                   B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=32):
	        tx = T.get_thread_binding()
	        for i in T.Unroll(16, unroll_factor=4):
	            B[tx * 16 + i] = A[tx * 16 + i] * 2.0
	# 每个线程仍执行 16 次逻辑迭代，因子 4 只改变展开组织。
	```

## `T.Vectorized`

```Python
T.Vectorized(
    start: PrimExpr,
    stop: PrimExpr | None = None,
    *,
    annotations: dict[str, Any] | None = None,
) -> ForFrame
```

* 功能：T.vectorized 的同义接口，参数与执行语义相同。
* 参数：
	* `start`：起点；只传一个位置参数时，该参数作为终点，起点为 0。
	* `stop`：不包含在迭代范围内的终点。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：循环作用域。
* 使用注意：每次向量访存的连续性、对齐及类型须满足要求；不能用向量化掩盖越界或线程间数据竞争。
* 使用示例：
	```Python
	for i in T.Vectorized(8):
	    B[i] = A[i]
	```

## `T.Pipelined`

```Python
T.Pipelined(
    start: PrimExpr,
    stop: PrimExpr | None = None,
    num_stages: int = 0,
    order: list[int] | None = None,
    stage: list[int] | None = None,
    annotations: dict[str, Any] | None = None,
) -> ForFrame
```

* 功能：声明可由编译器安排流水的循环；同步及布局仍须满足各操作的要求。
* 参数：
	* `start`：起点；只传一个位置参数时，该参数作为终点，起点为 0。
	* `stop`：不包含在迭代范围内的终点。
	* `num_stages`：流水级数；0 不启用多级软件流水。
	* `order`：可选的循环体操作调度顺序。
	* `stage`：与循环体操作对应的流水 stage 编号。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：流水循环作用域。
* 使用注意：num_stages 不等于异步结果已可用。普通 copy/gemm 的同步由编译器安排；显式 async_copy、tma_copy、sqmma_gemm 仍须按接口规则等待。
* 使用示例：
	```Python
	for k in T.Pipelined(K // 32, num_stages=2):
	    T.copy(A[:, k * 32:(k + 1) * 32], A_shared)
	```

## `T.Persistent`

```Python
T.Persistent(
    domain: list[PrimExpr],
    wave_size: PrimExpr,
    index: PrimExpr,
    group_size: PrimExpr | int | None = 8,
    num_stages: int = 0,
    *,
    annotations: dict[str, Any] | None = None,
) -> ForFrame
```

* 功能：将逻辑任务域按固定工作波数分配给持久化 block。
* 参数：
	* `domain`：各逻辑任务轴的大小。
	* `wave_size`：一轮可同时分配的逻辑工作数。
	* `index`：当前持久化工作索引，通常为 block 索引。
	* `group_size`：任务分组大小；默认 8。
	* `num_stages`：循环流水级数，0 使用普通循环。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：持久化循环作用域。
* 使用注意：domain 是逻辑任务域，wave_size/index 对应实际调度的工作波与索引；持久化循环不会自动保护任务边界外的张量访问。
* 使用示例：
	```Python
	for i, j in T.Persistent([M_tiles, N_tiles], num_blocks, bx):
	    T.copy(A[i, j], B[i, j])
	```

## `T.loop_break`

```Python
T.loop_break() -> PrimExpr
```

* 功能：退出当前循环；用于循环体内部。
* 参数：无。
* 返回值：退出循环语句。
* 使用注意：只退出当前循环，不终止其他线程或整个 block；不能因提前退出而让剩余线程单独进入全 block 屏障。
* 使用示例：
	```Python
	for i in T.serial(128):
	    if i >= N:
	        T.loop_break()
	```
