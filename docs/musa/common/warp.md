# Warp 内通信与位操作

MP31 的原生 warp 为 32 个线程。涉及 mask 的操作要求所有被指定且未退出的线程执行一致的调用。

## `T.get_lane_idx`

```Python
T.get_lane_idx(warp_size: int | PrimExpr | None = None) -> PrimExpr
```

* 功能：读取当前线程在 warp 内的 lane 编号。
* 参数：
	* `warp_size`：逻辑 warp 大小；省略时采用目标架构大小，MP31 为 32。
* 返回值：整数索引表达式。
* 使用注意：索引按逻辑 warp 大小计算；MP31 原生 warp 为 32 线程。读取索引不等于发布内存或完成异步操作，warp group 也不等于 block。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.get_lane_idx()
	        B[lane] = T.cast(result, "float32")
	# 结果为 0～31。
	```

## `T.get_warp_idx`

```Python
T.get_warp_idx(warp_size: int | PrimExpr | None = None) -> PrimExpr
```

* 功能：读取当前线程在 block 内的 warp 编号。
* 参数：
	* `warp_size`：逻辑 warp 大小；省略时采用目标架构大小，MP31 为 32。
* 返回值：整数索引表达式。
* 使用注意：索引按逻辑 warp 大小计算；MP31 原生 warp 为 32 线程。读取索引不等于发布内存或完成异步操作，warp group 也不等于 block。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.get_warp_idx()
	        B[lane] = T.cast(result, "float32")
	# 本例只有一个 warp，结果为 0。
	```

## `T.get_warp_idx_sync`

```Python
T.get_warp_idx_sync(warp_size: int | PrimExpr | None = None) -> PrimExpr
```

* 功能：读取 warp 内一致的当前 warp 编号；不替代 sync_warp 或内存屏障。
* 参数：
	* `warp_size`：逻辑 warp 大小；省略时采用目标架构大小，MP31 为 32。
* 返回值：整数索引表达式。
* 使用注意：索引按逻辑 warp 大小计算；MP31 原生 warp 为 32 线程。读取索引不等于发布内存或完成异步操作，warp group 也不等于 block。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.get_warp_idx_sync()
	        B[lane] = T.cast(result, "float32")
	# 本例的全部 lane 读到 warp 编号 0。
	```

## `T.get_warp_group_idx`

```Python
T.get_warp_group_idx(warp_size: int | PrimExpr | None = None, warps_per_group: int | PrimExpr | None = None) -> PrimExpr
```

* 功能：读取当前线程的 warp group 编号。
* 参数：
	* `warp_size`：逻辑 warp 大小；省略时采用目标架构大小，MP31 为 32。
	* `warps_per_group`：每个逻辑组的 warp 数；省略时采用目标默认值。
* 返回值：整数索引表达式。
* 使用注意：索引按逻辑 warp 大小计算；MP31 原生 warp 为 32 线程。读取索引不等于发布内存或完成异步操作，warp group 也不等于 block。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.get_warp_group_idx(warp_size=32, warps_per_group=4)
	        B[lane] = T.cast(result, "float32")
	# 本例的线程都属于第 0 个四-warp 逻辑组。
	```

## `T.shuffle_elect`

```Python
T.shuffle_elect(thread_extent: int) -> PrimExpr
```

* 功能：在给定逻辑线程组中选出一个线程。
* 参数：
	* `thread_extent`：参与选举的逻辑线程组大小，须为编译期整数。
* 返回值：当前线程是否被选中的 bool 表达式。
* 使用注意：只在指定逻辑线程组中选一个 lane，不是整个 grid 只选一个线程；不能让选中线程单独执行需要所有线程参与的屏障。
* 使用示例：
	```Python
	@T.prim_func
	def elected(B: T.Tensor((4,), "int32")):
	    with T.Kernel(1, threads=128):
	        if T.shuffle_elect(32):
	            B[T.get_warp_idx()] = 1
	# 四个 warp 各选一个线程，各写自己的输出位置；不是全 block 只选一个。
	```

## `T.any_sync`

```Python
T.any_sync(predicate: int | PrimExpr, mask: int | PrimExpr = 4294967295) -> PrimExpr
```

* 功能：判断参与线程是否至少一个条件为真。
* 参数：
	* `predicate`：当前线程的条件。
	* `mask`：参与线程的 uint32 位掩码；位 i 对应 lane i。掩码中的线程须一致执行该操作。
* 返回值：bool 结果表达式。
* 使用注意：掩码中的参与线程须执行一致的投票调用；活跃掩码不自动等于算法期望的完整 warp。返回投票结果不代表其他 warp 已完成。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.any_sync(lane < 8)
	        B[lane] = T.cast(result, "float32")
	# 每个参与 lane 得到 True。
	```

## `T.all_sync`

```Python
T.all_sync(predicate: int | PrimExpr, mask: int | PrimExpr = 4294967295) -> PrimExpr
```

* 功能：判断参与线程是否全部条件为真。
* 参数：
	* `predicate`：当前线程的条件。
	* `mask`：参与线程的 uint32 位掩码；位 i 对应 lane i。掩码中的线程须一致执行该操作。
* 返回值：bool 结果表达式。
* 使用注意：掩码中的参与线程须执行一致的投票调用；活跃掩码不自动等于算法期望的完整 warp。返回投票结果不代表其他 warp 已完成。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.all_sync(lane < 8)
	        B[lane] = T.cast(result, "float32")
	# 每个参与 lane 得到 False。
	```

## `T.ballot_sync`

```Python
T.ballot_sync(predicate: int | PrimExpr, mask: int | PrimExpr = 4294967295) -> PrimExpr
```

* 功能：将参与线程的条件收集为位掩码。
* 参数：
	* `predicate`：当前线程的条件。
	* `mask`：参与线程的 uint32 位掩码；位 i 对应 lane i。掩码中的线程须一致执行该操作。
* 返回值：uint32 掩码表达式。
* 使用注意：掩码中的参与线程须执行一致的投票调用；活跃掩码不自动等于算法期望的完整 warp。返回投票结果不代表其他 warp 已完成。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.ballot_sync(lane < 8)
	        B[lane] = T.cast(result, "float32")
	# 每个参与 lane 得到 0x000000FF。
	```

## `T.activemask`

```Python
T.activemask() -> PrimExpr
```

* 功能：获取当前活跃线程掩码。
* 参数：无。
* 返回值：uint32 掩码表达式。
* 使用注意：掩码中的参与线程须执行一致的投票调用；活跃掩码不自动等于算法期望的完整 warp。返回投票结果不代表其他 warp 已完成。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.activemask()
	        B[lane] = T.cast(result, "float32")
	# 完整 32-lane warp 无退出时，得到 0xFFFFFFFF。
	```

## `T.ballot`

```Python
T.ballot(predicate: int | PrimExpr) -> PrimExpr
```

* 功能：将当前活跃线程的条件收集为掩码。
* 参数：
	* `predicate`：当前线程条件。
* 返回值：uint32 掩码表达式。
* 使用注意：掩码中的参与线程须执行一致的投票调用；活跃掩码不自动等于算法期望的完整 warp。返回投票结果不代表其他 warp 已完成。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.ballot(lane < 8)
	        B[lane] = T.cast(result, "float32")
	# 完整 warp 中收集 lane 0～7，得到 0xFF。
	```

## `T.shfl_sync`

```Python
T.shfl_sync(
    value: int | PrimExpr,
    srcLane: int | PrimExpr,
    width: int | PrimExpr = 32,
    mask: int | PrimExpr = 4294967295,
)
```

* 功能：在 warp 的逻辑子组中交换寄存器值；从指定 srcLane 读取值。推荐使用 value 在前的参数形式。
* 参数：
	* `value`：当前线程提供的值。
	* `srcLane`：源 lane 编号，在 width 确定的子组内解释。
	* `width`：逻辑子 warp 宽度；须为不超过 32 的二次幂。
	* `mask`：参与线程的 uint32 位掩码；位 i 对应 lane i。掩码中的线程须一致执行该操作。
* 返回值：源 lane 提供的同类型值。
* 使用注意：width 是不超过 32 的二次幂，源 lane 必须按子组规则有效。不要读取未参与或未提供有效值的 lane；shuffle 交换寄存器，不发布 shared/global 写入。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.shfl_sync(T.float32(lane), 0)
	        B[lane] = T.cast(result, "float32")
	# 每个 lane 读取 lane 0，结果为 0.0。
	```

## `T.shfl_up`

```Python
T.shfl_up(
    value: int | PrimExpr | Call,
    delta: int | PrimExpr | Call,
    width: int | PrimExpr = 32,
    mask: int | PrimExpr = 4294967295,
)
```

* 功能：在 warp 的逻辑子组中交换寄存器值；从 lane-delta 读取值。
* 参数：
	* `value`：当前线程提供的值。
	* `delta`：lane 位移或 XOR 掩码。
	* `width`：逻辑子 warp 宽度；须为不超过 32 的二次幂。
	* `mask`：参与线程的 uint32 位掩码；位 i 对应 lane i。掩码中的线程须一致执行该操作。
* 返回值：源 lane 提供的同类型值。
* 使用注意：width 是不超过 32 的二次幂，源 lane 必须按子组规则有效。不要读取未参与或未提供有效值的 lane；shuffle 交换寄存器，不发布 shared/global 写入。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.shfl_up(T.float32(lane), 1)
	        B[lane] = T.cast(result, "float32")
	# lane 1～31 分别读取前一个 lane；边界 lane 须按算法单独处理。
	```

## `T.shfl_down`

```Python
T.shfl_down(
    value: int | PrimExpr | Call,
    delta: int | PrimExpr | Call,
    width: int | PrimExpr = 32,
    mask: int | PrimExpr = 4294967295,
)
```

* 功能：在 warp 的逻辑子组中交换寄存器值；从 lane+delta 读取值。
* 参数：
	* `value`：当前线程提供的值。
	* `delta`：lane 位移或 XOR 掩码。
	* `width`：逻辑子 warp 宽度；须为不超过 32 的二次幂。
	* `mask`：参与线程的 uint32 位掩码；位 i 对应 lane i。掩码中的线程须一致执行该操作。
* 返回值：源 lane 提供的同类型值。
* 使用注意：width 是不超过 32 的二次幂，源 lane 必须按子组规则有效。不要读取未参与或未提供有效值的 lane；shuffle 交换寄存器，不发布 shared/global 写入。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.shfl_down(T.float32(lane), 1)
	        B[lane] = T.cast(result, "float32")
	# lane 0～30 分别读取后一个 lane；最后一个 lane 不参与本例结果。
	```

## `T.shfl_xor`

```Python
T.shfl_xor(
    value: int | PrimExpr | Call,
    delta: int | PrimExpr | Call,
    width: int | PrimExpr = 32,
    mask: int | PrimExpr = 4294967295,
)
```

* 功能：在 warp 的逻辑子组中交换寄存器值；从 lane XOR delta 读取值。
* 参数：
	* `value`：当前线程提供的值。
	* `delta`：lane 位移或 XOR 掩码。
	* `width`：逻辑子 warp 宽度；须为不超过 32 的二次幂。
	* `mask`：参与线程的 uint32 位掩码；位 i 对应 lane i。掩码中的线程须一致执行该操作。
* 返回值：源 lane 提供的同类型值。
* 使用注意：width 是不超过 32 的二次幂，源 lane 必须按子组规则有效。不要读取未参与或未提供有效值的 lane；shuffle 交换寄存器，不发布 shared/global 写入。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.shfl_xor(T.float32(lane), 1)
	        B[lane] = T.cast(result, "float32")
	# lane 0/1、2/3 等成对交换。
	```

## `T.__ffs`

```Python
T.__ffs(value: int | PrimExpr) -> PrimExpr
```

* 功能：查找最低有效置位位，按 1 开始编号；输入为 0 时返回 0。
* 参数：
	* `value`：int32、uint32、int64 或 uint64 标量。
* 返回值：int32 位置表达式。
* 使用注意：位置从 1 开始，0 输入返回 0；支持 32/64-bit 整数，不能把结果直接当作从 0 开始的数组下标。
* 使用示例：
	```Python
	result = T.__ffs(T.uint32(0b1001000))
	# 结果为 4；注意元素类型与返回值的单位。
	```
