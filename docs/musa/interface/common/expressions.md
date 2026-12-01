# 条件与向量表达式

## `T.Select`

```Python
T.Select(
    condition: PrimExpr | bool,
    true_value: PrimExpr | int | float | bool,
    false_value: PrimExpr | int | float | bool,
    span = None,
) -> PrimExpr
```

* 功能：根据条件选择表达式值；两个分支表达式都可能求值。
* 参数：
	* `condition`：布尔选择条件。
	* `true_value`：条件为真时的返回值。
	* `false_value`：条件为假时的返回值，与另一分支类型兼容。
	* `span`：可选源码位置信息，通常省略。
* 返回值：选择结果表达式。
* 使用注意：不能用它保护越界 load、除零或有副作用的分支；需要按条件保护求值时使用 if_then_else 或语句 if。
* 使用示例：
	```Python
	x = T.float32(-2.0)
	y = T.Select(x >= 0, x, -x)  # 2.0
	```

## `T.if_then_else`

```Python
T.if_then_else(
    cond,
    t,
    f,
    span = None,
)
```

* 功能：构造按条件选择并保护分支求值的表达式。
* 参数：
	* `cond`：布尔条件。
	* `t`：条件为真时的表达式。
	* `f`：条件为假时的表达式，与 t 类型兼容。
	* `span`：可选源码位置信息，通常省略。
* 返回值：条件结果表达式。
* 使用注意：两个分支返回类型须兼容；分支内部不能依赖所有线程同时进入的 block 屏障。该接口本身不执行线程同步。
* 使用示例：
	```Python
	i = T.get_thread_binding()
	x = T.if_then_else(i < N, A[i], T.float32(0))
	```

## `T.reinterpret`

```Python
T.reinterpret(
    value,
    dtype,
    span: Span | None = None,
) -> Any
```

* 功能：保持原始位模式，将值解释为另一种数据类型。
* 参数：
	* `value`：待重新解释的标量或向量。
	* `dtype`：总位宽匹配的目标类型。
	* `span`：可选源码位置信息，通常省略。
* 返回值：位模式不变的表达式。
* 使用注意：与数值 cast 不同；例如整数 0x3F800000 的数值转换不会得到 1.0。源、目标总位宽须相同。
* 使用示例：
	```Python
	bits = T.uint32(0x3F800000)
	x = T.reinterpret(bits, "float32")  # 1.0
	```

## `T.extract_lane`

```Python
T.extract_lane(
    vector: PrimExpr,
    lane: int | IntImm,
    span: Span | None = None,
) -> PrimExpr
```

* 功能：从固定宽度向量取出一个标量 lane。
* 参数：
	* `vector`：固定宽度向量表达式。
	* `lane`：从 0 开始的编译期 lane 编号。
	* `span`：可选源码位置信息，通常省略。
* 返回值：该 lane 的标量表达式。
* 使用注意：lane 必须在 [0, lanes) 内；此处 lane 是向量元素编号，不是 warp 的线程 lane，也不进行线程间通信。
* 使用示例：
	```Python
	@T.prim_func
	def second_lane(A: T.Tensor((128,), "float32"),
	                B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        tx = T.get_thread_binding()
	        values = A[T.Ramp(tx*4, 1, 4)]
	        B[tx] = T.extract_lane(values, 1)
	# B[tx]=A[tx*4+1]；取的是向量元素 1，不是从线程 lane 1 读取。
	```

## `T.Ramp`

```Python
T.Ramp(
    base: PrimExpr,
    stride: PrimExpr,
    lanes: PrimExpr,
    span: Span | None = None,
) -> PrimExpr
```

* 功能：构造等差向量索引。
* 参数：
	* `base`：第一个元素。
	* `stride`：相邻元素间隔。
	* `lanes`：正编译期向量元素数。
	* `span`：可选源码位置信息，通常省略。
* 返回值：对应的向量表达式。
* 使用注意：向量宽度受数据类型及运算支持范围限制；用于访存时调用者仍须保证边界、对齐和不同线程间的写入不冲突。
* 使用示例：
	```Python
	tx = T.get_thread_binding()
	indices = T.Ramp(tx * 4, 1, 4)
	B[indices] = A[indices]  # 每线程 4 个连续元素
	```

## `T.Broadcast`

```Python
T.Broadcast(
    value: PrimExpr,
    lanes: PrimExpr,
    span: Span | None = None,
) -> PrimExpr
```

* 功能：构造重复同一值的向量。
* 参数：
	* `value`：要广播的标量。
	* `lanes`：正编译期向量元素数。
	* `span`：可选源码位置信息，通常省略。
* 返回值：对应的向量表达式。
* 使用注意：向量宽度受数据类型及运算支持范围限制；用于访存时调用者仍须保证边界、对齐和不同线程间的写入不冲突。
* 使用示例：
	```Python
	v = T.Broadcast(T.float32(2), 4)
	# 四个 lane 均为 2.0
	```

## `T.Shuffle`

```Python
T.Shuffle(
    vectors: list[PrimExpr],
    indices: list[PrimExpr],
    span: Span | None = None,
) -> PrimExpr
```

* 功能：构造按索引重排一个或多个向量。
* 参数：
	* `vectors`：输入向量列表。
	* `indices`：对拼接后输入向量的元素索引列表。
	* `span`：可选源码位置信息，通常省略。
* 返回值：对应的向量表达式。
* 使用注意：向量宽度受数据类型及运算支持范围限制；用于访存时调用者仍须保证边界、对齐和不同线程间的写入不冲突。
* 使用示例：
	```Python
	v = T.Broadcast(T.float32(2), 4)
	first_pair = T.Shuffle([v], [0, 1])
	```

## `T.index_to_coordinates`

```Python
T.index_to_coordinates(index, shape) -> list[PrimExpr]
```

* 功能：把连续行主序线性索引转换为多维逻辑坐标。
* 参数：
	* `index`：展平索引。
	* `shape`：各维逻辑大小。
* 返回值：逐维坐标表达式列表。
* 使用注意：shape 的各维须有效，index 必须处于实际逻辑域。返回逻辑坐标不会校验原始分配大小，也不会按非连续 strides 反解物理地址。
* 使用示例：
	```Python
	row, col = T.index_to_coordinates(T.int32(19), (4, 8))
	# row=2，col=3，因为 19=2*8+3。
	```

## `T.any_of`

```Python
T.any_of(buffer: BufferLikeType) -> PrimExpr
```

* 功能：判断区域内是否至少有一个元素为真
* 参数：buffer 为 Buffer 或连续的 BufferRegion，区域形式只允许最后一维具有多元素范围。
* 返回值：bool 表达式。
* 使用注意：不是跨线程的 collective。调用线程必须能访问全部元素；shared 数据先完成写入同步，local 数据只属于本线程。
* 使用示例：
	```Python
	@T.prim_func
	def predicate(A: T.Tensor((8,), "bool"), B: T.Tensor((1,), "int32")):
	    with T.Kernel(1, threads=32):
	        if T.get_thread_binding() == 0:
	            B[0] = T.cast(T.any_of(A), "int32")
	# 全 True 输入时 B[0]=1。
	```

## `T.all_of`

```Python
T.all_of(buffer: BufferLikeType) -> PrimExpr
```

* 功能：判断区域内是否所有元素都为真
* 参数：buffer 为 Buffer 或连续的 BufferRegion，区域形式只允许最后一维具有多元素范围。
* 返回值：bool 表达式。
* 使用注意：不是跨线程的 collective。调用线程必须能访问全部元素；shared 数据先完成写入同步，local 数据只属于本线程。
* 使用示例：
	```Python
	@T.prim_func
	def predicate(A: T.Tensor((8,), "bool"), B: T.Tensor((1,), "int32")):
	    with T.Kernel(1, threads=32):
	        if T.get_thread_binding() == 0:
	            B[0] = T.cast(T.all_of(A), "int32")
	# 全 True 输入时 B[0]=1。
	```
