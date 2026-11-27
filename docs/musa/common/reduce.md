# 归约接口

逻辑区域归约写入目标缓冲区。batch 表示归约调度批量，不是额外的逻辑归约轴。

## `T.reduce`

```Python
T.reduce(
    buffer: Buffer,
    out: Buffer,
    reduce_type: ReduceKind,
    dim: int,
    clear: bool,
    batch: int = 1,
    annotations: dict | None = None,
) -> None
```

* 功能：按 reduce_type 对一个逻辑轴执行归约；不是所有数据类型都支持所有归约种类。
* 参数：
	* `buffer`：待归约输入 Buffer。
	* `out`：目标 Buffer，形状与去掉归约轴后的结果匹配；目标类型决定累加类型。
	* `reduce_type`：归约种类，例如 "sum"、"max"、"min"、"abssum"、"absmax"、"bitand"、"bitor" 或 "bitxor"。
	* `dim`：归约轴；-1 表示最后一维。
	* `clear`：True 使用归约单位元初始化结果；False 将归约结果合入现有 out。
	* `batch`：每批处理的元素数提示；须满足目标归约及布局要求。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：None；结果写入 out。
* 使用注意：目标的逻辑形状须匹配去掉 dim 后的结果；输出 dtype 决定累加类型，batch 不增加逻辑维度。clear=False 会合并既有 out，必须先初始化 out。
* 使用示例：
	```Python
	T.reduce(A_local, result, "sum", dim=1, clear=True)
	```

## `T.reduce_sum`

```Python
T.reduce_sum(
    buffer: Buffer,
    out: Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    annotations: dict | None = None,
) -> None
```

* 功能：沿指定轴执行求和归约。
* 参数：
	* `buffer`：待归约输入 Buffer。
	* `out`：目标 Buffer，形状与去掉归约轴后的结果匹配；目标类型决定累加类型。
	* `dim`：归约轴；-1 表示最后一维。
	* `clear`：True 使用归约单位元初始化结果；False 将归约结果合入现有 out。
	* `batch`：每批处理的元素数提示；须满足目标归约及布局要求。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：None；结果写入 out。
* 使用注意：目标的逻辑形状须匹配去掉 dim 后的结果；输出 dtype 决定累加类型，batch 不增加逻辑维度。clear=False 会合并既有 out，必须先初始化 out。
* 使用示例：
	```Python
	@T.prim_func
	def row_sum(A: T.Tensor((8, 64), "float32"),
	            B: T.Tensor((8,), "float32")):
	    with T.Kernel(1, threads=128):
	        values = T.alloc_fragment((8, 64), "float32")
	        sums = T.alloc_fragment((8,), "float32")
	        T.copy(A, values)
	        T.reduce_sum(values, sums, dim=1, clear=True)
	        T.copy(sums, B)
	# B[i] 是 A 第 i 行 64 个元素的和，输出没有长度为 64 的归约轴。
	```

## `T.reduce_abssum`

```Python
T.reduce_abssum(
    buffer: Buffer,
    out: Buffer,
    dim: int = -1,
    batch: int = 1,
    annotations: dict | None = None,
) -> None
```

* 功能：沿指定轴执行绝对值求和归约。
* 参数：
	* `buffer`：待归约输入 Buffer。
	* `out`：目标 Buffer，形状与去掉归约轴后的结果匹配；目标类型决定累加类型。
	* `dim`：归约轴；-1 表示最后一维。
	* `batch`：每批处理的元素数提示；须满足目标归约及布局要求。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：None；结果写入 out。
* 使用注意：目标的逻辑形状须匹配去掉 dim 后的结果；输出 dtype 决定累加类型，batch 不增加逻辑维度。
* 使用示例：
	```Python
	@T.prim_func
	def row_sum(A: T.Tensor((8, 64), "float32"),
	            B: T.Tensor((8,), "float32")):
	    with T.Kernel(1, threads=128):
	        values = T.alloc_fragment((8, 64), "float32")
	        sums = T.alloc_fragment((8,), "float32")
	        T.copy(A, values)
	        T.reduce_abssum(values, sums, dim=1)
	        T.copy(sums, B)
	# 对每行单独执行 reduce_abssum，每行得到一个输出元素。
	```

## `T.reduce_max`

```Python
T.reduce_max(
    buffer: Buffer,
    out: Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    nan_propagate: bool = False,
    annotations: dict | None = None,
) -> None
```

* 功能：沿指定轴执行最大值归约。
* 参数：
	* `buffer`：待归约输入 Buffer。
	* `out`：目标 Buffer，形状与去掉归约轴后的结果匹配；目标类型决定累加类型。
	* `dim`：归约轴；-1 表示最后一维。
	* `clear`：True 使用归约单位元初始化结果；False 将归约结果合入现有 out。
	* `batch`：每批处理的元素数提示；须满足目标归约及布局要求。
	* `nan_propagate`：浮点最大/最小值归约是否显式传播 NaN；False 使用默认极值语义。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：None；结果写入 out。
* 使用注意：目标的逻辑形状须匹配去掉 dim 后的结果；输出 dtype 决定累加类型，batch 不增加逻辑维度。clear=False 会合并既有 out，必须先初始化 out。需要 NaN 显式传播时设置 nan_propagate=True。
* 使用示例：
	```Python
	@T.prim_func
	def row_sum(A: T.Tensor((8, 64), "float32"),
	            B: T.Tensor((8,), "float32")):
	    with T.Kernel(1, threads=128):
	        values = T.alloc_fragment((8, 64), "float32")
	        sums = T.alloc_fragment((8,), "float32")
	        T.copy(A, values)
	        T.reduce_max(values, sums, dim=1, clear=True)
	        T.copy(sums, B)
	# 对每行单独执行 reduce_max，每行得到一个输出元素。
	```

## `T.reduce_min`

```Python
T.reduce_min(
    buffer: Buffer,
    out: Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    nan_propagate: bool = False,
    annotations: dict | None = None,
) -> None
```

* 功能：沿指定轴执行最小值归约。
* 参数：
	* `buffer`：待归约输入 Buffer。
	* `out`：目标 Buffer，形状与去掉归约轴后的结果匹配；目标类型决定累加类型。
	* `dim`：归约轴；-1 表示最后一维。
	* `clear`：True 使用归约单位元初始化结果；False 将归约结果合入现有 out。
	* `batch`：每批处理的元素数提示；须满足目标归约及布局要求。
	* `nan_propagate`：浮点最大/最小值归约是否显式传播 NaN；False 使用默认极值语义。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：None；结果写入 out。
* 使用注意：目标的逻辑形状须匹配去掉 dim 后的结果；输出 dtype 决定累加类型，batch 不增加逻辑维度。clear=False 会合并既有 out，必须先初始化 out。需要 NaN 显式传播时设置 nan_propagate=True。
* 使用示例：
	```Python
	@T.prim_func
	def row_sum(A: T.Tensor((8, 64), "float32"),
	            B: T.Tensor((8,), "float32")):
	    with T.Kernel(1, threads=128):
	        values = T.alloc_fragment((8, 64), "float32")
	        sums = T.alloc_fragment((8,), "float32")
	        T.copy(A, values)
	        T.reduce_min(values, sums, dim=1, clear=True)
	        T.copy(sums, B)
	# 对每行单独执行 reduce_min，每行得到一个输出元素。
	```

## `T.reduce_absmax`

```Python
T.reduce_absmax(
    buffer: Buffer,
    out: Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    nan_propagate: bool = False,
    annotations: dict | None = None,
) -> None
```

* 功能：沿指定轴执行绝对值最大值归约。
* 参数：
	* `buffer`：待归约输入 Buffer。
	* `out`：目标 Buffer，形状与去掉归约轴后的结果匹配；目标类型决定累加类型。
	* `dim`：归约轴；-1 表示最后一维。
	* `clear`：True 使用归约单位元初始化结果；False 将归约结果合入现有 out。
	* `batch`：每批处理的元素数提示；须满足目标归约及布局要求。
	* `nan_propagate`：浮点最大/最小值归约是否显式传播 NaN；False 使用默认极值语义。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：None；结果写入 out。
* 使用注意：目标的逻辑形状须匹配去掉 dim 后的结果；输出 dtype 决定累加类型，batch 不增加逻辑维度。clear=False 会合并既有 out，必须先初始化 out。需要 NaN 显式传播时设置 nan_propagate=True。
* 使用示例：
	```Python
	@T.prim_func
	def row_sum(A: T.Tensor((8, 64), "float32"),
	            B: T.Tensor((8,), "float32")):
	    with T.Kernel(1, threads=128):
	        values = T.alloc_fragment((8, 64), "float32")
	        sums = T.alloc_fragment((8,), "float32")
	        T.copy(A, values)
	        T.reduce_absmax(values, sums, dim=1, clear=True)
	        T.copy(sums, B)
	# 对每行单独执行 reduce_absmax，每行得到一个输出元素。
	```

## `T.reduce_bitand`

```Python
T.reduce_bitand(
    buffer: Buffer,
    out: Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    annotations: dict | None = None,
) -> None
```

* 功能：沿指定轴执行按位与归约。输入应为整数或布尔值。
* 参数：
	* `buffer`：待归约输入 Buffer。
	* `out`：目标 Buffer，形状与去掉归约轴后的结果匹配；目标类型决定累加类型。
	* `dim`：归约轴；-1 表示最后一维。
	* `clear`：True 使用归约单位元初始化结果；False 将归约结果合入现有 out。
	* `batch`：每批处理的元素数提示；须满足目标归约及布局要求。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：None；结果写入 out。
* 使用注意：目标的逻辑形状须匹配去掉 dim 后的结果；输出 dtype 决定累加类型，batch 不增加逻辑维度。clear=False 会合并既有 out，必须先初始化 out。按位归约只适用于整数/布尔输入。
* 使用示例：
	```Python
	T.reduce_bitand(A_local, result, dim=1)
	```

## `T.reduce_bitor`

```Python
T.reduce_bitor(
    buffer: Buffer,
    out: Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    annotations: dict | None = None,
) -> None
```

* 功能：沿指定轴执行按位或归约。输入应为整数或布尔值。
* 参数：
	* `buffer`：待归约输入 Buffer。
	* `out`：目标 Buffer，形状与去掉归约轴后的结果匹配；目标类型决定累加类型。
	* `dim`：归约轴；-1 表示最后一维。
	* `clear`：True 使用归约单位元初始化结果；False 将归约结果合入现有 out。
	* `batch`：每批处理的元素数提示；须满足目标归约及布局要求。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：None；结果写入 out。
* 使用注意：目标的逻辑形状须匹配去掉 dim 后的结果；输出 dtype 决定累加类型，batch 不增加逻辑维度。clear=False 会合并既有 out，必须先初始化 out。按位归约只适用于整数/布尔输入。
* 使用示例：
	```Python
	T.reduce_bitor(A_local, result, dim=1)
	```

## `T.reduce_bitxor`

```Python
T.reduce_bitxor(
    buffer: Buffer,
    out: Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    annotations: dict | None = None,
) -> None
```

* 功能：沿指定轴执行按位异或归约。输入应为整数或布尔值。
* 参数：
	* `buffer`：待归约输入 Buffer。
	* `out`：目标 Buffer，形状与去掉归约轴后的结果匹配；目标类型决定累加类型。
	* `dim`：归约轴；-1 表示最后一维。
	* `clear`：True 使用归约单位元初始化结果；False 将归约结果合入现有 out。
	* `batch`：每批处理的元素数提示；须满足目标归约及布局要求。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：None；结果写入 out。
* 使用注意：目标的逻辑形状须匹配去掉 dim 后的结果；输出 dtype 决定累加类型，batch 不增加逻辑维度。clear=False 会合并既有 out，必须先初始化 out。按位归约只适用于整数/布尔输入。
* 使用示例：
	```Python
	T.reduce_bitxor(A_local, result, dim=1)
	```

## `T.warp_reduce_sum`

```Python
T.warp_reduce_sum(value: PrimExpr) -> PrimExpr
```

* 功能：对 warp 内各线程的寄存器值求和；参与线程须一致执行，并保证逻辑 warp 完整。
* 参数：
	* `value`：当前线程的待归约寄存器表达式。
* 返回值：warp 归约结果表达式。
* 使用注意：按完整逻辑 warp 执行，各 lane 提供自己的寄存器值。不能在只有部分 lane 参与的分支中假定得到全 warp 的结果。
* 使用示例：
	```Python
	@T.prim_func
	def warp_reduction(B: T.Tensor((32,), "int32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        B[lane] = T.warp_reduce_sum(T.int32(lane))
	# 每个 lane 输入自己的编号；例如 sum 得到 496，max 得到 31。
	```

## `T.warp_reduce_max`

```Python
T.warp_reduce_max(value: PrimExpr) -> PrimExpr
```

* 功能：对 warp 内各线程的寄存器值求最大值；参与线程须一致执行，并保证逻辑 warp 完整。
* 参数：
	* `value`：当前线程的待归约寄存器表达式。
* 返回值：warp 归约结果表达式。
* 使用注意：按完整逻辑 warp 执行，各 lane 提供自己的寄存器值。不能在只有部分 lane 参与的分支中假定得到全 warp 的结果。
* 使用示例：
	```Python
	@T.prim_func
	def warp_reduction(B: T.Tensor((32,), "int32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        B[lane] = T.warp_reduce_max(T.int32(lane))
	# 每个 lane 输入自己的编号；例如 sum 得到 496，max 得到 31。
	```

## `T.warp_reduce_min`

```Python
T.warp_reduce_min(value: PrimExpr) -> PrimExpr
```

* 功能：对 warp 内各线程的寄存器值求最小值；参与线程须一致执行，并保证逻辑 warp 完整。
* 参数：
	* `value`：当前线程的待归约寄存器表达式。
* 返回值：warp 归约结果表达式。
* 使用注意：按完整逻辑 warp 执行，各 lane 提供自己的寄存器值。不能在只有部分 lane 参与的分支中假定得到全 warp 的结果。
* 使用示例：
	```Python
	@T.prim_func
	def warp_reduction(B: T.Tensor((32,), "int32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        B[lane] = T.warp_reduce_min(T.int32(lane))
	# 每个 lane 输入自己的编号；例如 sum 得到 496，max 得到 31。
	```

## `T.warp_reduce_bitand`

```Python
T.warp_reduce_bitand(value: PrimExpr) -> PrimExpr
```

* 功能：对 warp 内各线程的寄存器值求按位与；参与线程须一致执行，并保证逻辑 warp 完整。
* 参数：
	* `value`：当前线程的待归约寄存器表达式。
* 返回值：warp 归约结果表达式。
* 使用注意：按完整逻辑 warp 执行，各 lane 提供自己的寄存器值。不能在只有部分 lane 参与的分支中假定得到全 warp 的结果。
* 使用示例：
	```Python
	@T.prim_func
	def warp_reduction(B: T.Tensor((32,), "int32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        B[lane] = T.warp_reduce_bitand(T.int32(lane))
	# 每个 lane 输入自己的编号；例如 sum 得到 496，max 得到 31。
	```

## `T.warp_reduce_bitor`

```Python
T.warp_reduce_bitor(value: PrimExpr) -> PrimExpr
```

* 功能：对 warp 内各线程的寄存器值求按位或；参与线程须一致执行，并保证逻辑 warp 完整。
* 参数：
	* `value`：当前线程的待归约寄存器表达式。
* 返回值：warp 归约结果表达式。
* 使用注意：按完整逻辑 warp 执行，各 lane 提供自己的寄存器值。不能在只有部分 lane 参与的分支中假定得到全 warp 的结果。
* 使用示例：
	```Python
	@T.prim_func
	def warp_reduction(B: T.Tensor((32,), "int32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        B[lane] = T.warp_reduce_bitor(T.int32(lane))
	# 每个 lane 输入自己的编号；例如 sum 得到 496，max 得到 31。
	```

## `T.alloc_reducer`

```Python
T.alloc_reducer(
    shape: ShapeType,
    dtype: DType,
    op: ReducerOp = 'sum',
    replication = None,
) -> Buffer
```

* 功能：分配虚拟归约状态；只能通过 reducer_init、reducer_update 和 finalize_reducer 使用，不能当作普通 Buffer 填充、别名或直接读取。
* 参数：
	* `shape`：逻辑形状，按各维元素数给出。
	* `dtype`：元素数据类型，例如 "float32"、"float16" 或 "int32"。
	* `op`：归约操作，如 "sum"、"max" 或 "min"。
	* `replication`：兼容参数，默认 None 使用虚拟 reducer；显式 "all"/"none" 选择已弃用的旧式 fragment reducer。
* 返回值：虚拟 reducer Buffer。
* 使用注意：虚拟 reducer 不能普通读写、fill/clear 或 alias；通过 init/update/finalize 完成一个周期，结果写入独立 fragment。replication 的显式兼容形式已弃用。
* 使用示例：
	```Python
	@T.prim_func
	def sum_columns(A: T.Tensor((8, 64), "float32"),
	                B: T.Tensor((8,), "float32")):
	    with T.Kernel(1, threads=128):
	        acc = T.alloc_reducer((8,), "float32", op="sum")
	        result = T.alloc_fragment((8,), "float32")
	        T.reducer_init(acc)
	        for i, j in T.Parallel(8, 64):
	            T.reducer_update(acc[i], A[i, j])
	        T.finalize_reducer(acc, result)
	        T.copy(result, B)
	# B[i]=sum_j A[i,j]；不能写成 T.copy(acc,B) 直接读取虚拟状态。
	```

## `T.reducer_init`

```Python
T.reducer_init(reducer: Buffer, init = None) -> PrimExpr
```

* 功能：开始一个 reducer 归约周期。
* 参数：
	* `reducer`：alloc_reducer 返回的状态。
	* `init`：初值；None 使用该操作的单位元。
* 返回值：初始化操作表达式。
* 使用注意：每轮归约先初始化，再执行 update；自定义初值应按逻辑结果计入一次，不能在每个线程的部分值里重复叠加。
* 使用示例：
	```Python
	@T.prim_func
	def sum_columns(A: T.Tensor((8, 64), "float32"),
	                B: T.Tensor((8,), "float32")):
	    with T.Kernel(1, threads=128):
	        acc = T.alloc_reducer((8,), "float32", op="sum")
	        result = T.alloc_fragment((8,), "float32")
	        T.reducer_init(acc)
	        for i, j in T.Parallel(8, 64):
	            T.reducer_update(acc[i], A[i, j])
	        T.finalize_reducer(acc, result)
	        T.copy(result, B)
	# B[i]=sum_j A[i,j]；不能写成 T.copy(acc,B) 直接读取虚拟状态。
	```

## `T.reducer_update`

```Python
T.reducer_update(target: BufferLoad, value) -> PrimExpr
```

* 功能：将一个值合入 reducer 的指定逻辑元素。
* 参数：
	* `target`：reducer 的元素索引表达式。
	* `value`：要合入该元素的值。
* 返回值：更新操作表达式。
* 使用注意：target 必须是 reducer 元素；更新由外层并行循环的线程分配决定，不应额外手动复制同一逻辑贡献。
* 使用示例：
	```Python
	@T.prim_func
	def sum_columns(A: T.Tensor((8, 64), "float32"),
	                B: T.Tensor((8,), "float32")):
	    with T.Kernel(1, threads=128):
	        acc = T.alloc_reducer((8,), "float32", op="sum")
	        result = T.alloc_fragment((8,), "float32")
	        T.reducer_init(acc)
	        for i, j in T.Parallel(8, 64):
	            T.reducer_update(acc[i], A[i, j])
	        T.finalize_reducer(acc, result)
	        T.copy(result, B)
	# B[i]=sum_j A[i,j]；不能写成 T.copy(acc,B) 直接读取虚拟状态。
	```

## `T.finalize_reducer`

```Python
T.finalize_reducer(
    reducer: Buffer,
    dst: Buffer | None = None,
    batch: int = 1,
    annotations: dict | None = None,
) -> PrimExpr
```

* 功能：结束当前归约周期并将结果写入独立 fragment；此后读取 dst，不要直接读取虚拟 reducer。
* 参数：
	* `reducer`：要结束当前周期的 reducer。
	* `dst`：独立结果 fragment，与 reducer 的逻辑形状和类型相同；虚拟 reducer 必须指定。None 仅保留给已弃用的旧式 reducer。
	* `batch`：归约调度批量提示。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：归约结束操作表达式；指定 dst 时结果写入 dst。
* 使用注意：虚拟 reducer 必须提供独立 dst，形状与 dtype 匹配。finalize 后读取 dst；同一 reducer 的下一轮使用须按周期重新初始化。
* 使用示例：
	```Python
	@T.prim_func
	def sum_columns(A: T.Tensor((8, 64), "float32"),
	                B: T.Tensor((8,), "float32")):
	    with T.Kernel(1, threads=128):
	        acc = T.alloc_reducer((8,), "float32", op="sum")
	        result = T.alloc_fragment((8,), "float32")
	        T.reducer_init(acc)
	        for i, j in T.Parallel(8, 64):
	            T.reducer_update(acc[i], A[i, j])
	        T.finalize_reducer(acc, result)
	        T.copy(result, B)
	# B[i]=sum_j A[i,j]；不能写成 T.copy(acc,B) 直接读取虚拟状态。
	```
