# 原子访问

原子性通常按单个元素保证；原子操作本身不等于 block 同步。

## `T.atomic_add`

```Python
T.atomic_add(
    dst: Buffer,
    value: PrimExpr,
    memory_order: str | None = None,
    return_prev: bool = False,
    annotations: dict | None = None,
) -> PrimExpr
```

* 功能：对目标执行原子加法。
* 参数：
	* `dst`：目标元素或目标区域；实际可用类型取决于原子操作。
	* `value`：与目标类型、逻辑范围匹配的输入值。
	* `memory_order`：可选内存序。对 atomic_and/or/xor/inc/dec，当前仅保留兼容参数而不改变实际内存序；不要依赖它建立额外同步。
	* `return_prev`：是否返回更新前的值；仅标量形式可返回旧值。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：支持 return_prev 且设置为 True 时返回旧标量；其余为原子更新操作。
* 使用注意：return_prev=True 仅适用于标量旧值返回；区域形式按元素更新，不保证整个区域作为一个事务。原子更新不能替代 block 会合或自动完成其他数据的发布。
* 使用示例：
	```Python
	@T.prim_func
	def update_counter(counter: T.Tensor((1,), "int32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        if tx == 0:
	            counter[0] = T.int32(0)
	        T.sync_threads()
	        T.atomic_add(counter[0], 1)
	# 所有线程原子更新同一个元素；例如 atomic_add 的最终计数为 128。
	# 初值通过一个线程写入，再由全 block 同步保护。
	```

## `T.atomic_max`

```Python
T.atomic_max(
    dst: Buffer,
    value: PrimExpr,
    memory_order: str | None = None,
    return_prev: bool = False,
    annotations: dict | None = None,
) -> PrimExpr
```

* 功能：对目标执行原子最大值。
* 参数：
	* `dst`：目标元素或目标区域；实际可用类型取决于原子操作。
	* `value`：与目标类型、逻辑范围匹配的输入值。
	* `memory_order`：可选内存序。对 atomic_and/or/xor/inc/dec，当前仅保留兼容参数而不改变实际内存序；不要依赖它建立额外同步。
	* `return_prev`：是否返回更新前的值；仅标量形式可返回旧值。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：支持 return_prev 且设置为 True 时返回旧标量；其余为原子更新操作。
* 使用注意：return_prev=True 仅适用于标量旧值返回；区域形式按元素更新，不保证整个区域作为一个事务。原子更新不能替代 block 会合或自动完成其他数据的发布。
* 使用示例：
	```Python
	@T.prim_func
	def update_counter(counter: T.Tensor((1,), "int32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        if tx == 0:
	            counter[0] = T.int32(-2147483648)
	        T.sync_threads()
	        T.atomic_max(counter[0], tx)
	# 所有线程原子更新同一个元素；例如 atomic_add 的最终计数为 128。
	# 初值通过一个线程写入，再由全 block 同步保护。
	```

## `T.atomic_min`

```Python
T.atomic_min(
    dst: Buffer,
    value: PrimExpr,
    memory_order: str | None = None,
    return_prev: bool = False,
    annotations: dict | None = None,
) -> PrimExpr
```

* 功能：对目标执行原子最小值。
* 参数：
	* `dst`：目标元素或目标区域；实际可用类型取决于原子操作。
	* `value`：与目标类型、逻辑范围匹配的输入值。
	* `memory_order`：可选内存序。对 atomic_and/or/xor/inc/dec，当前仅保留兼容参数而不改变实际内存序；不要依赖它建立额外同步。
	* `return_prev`：是否返回更新前的值；仅标量形式可返回旧值。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：支持 return_prev 且设置为 True 时返回旧标量；其余为原子更新操作。
* 使用注意：return_prev=True 仅适用于标量旧值返回；区域形式按元素更新，不保证整个区域作为一个事务。原子更新不能替代 block 会合或自动完成其他数据的发布。
* 使用示例：
	```Python
	@T.prim_func
	def update_counter(counter: T.Tensor((1,), "int32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        if tx == 0:
	            counter[0] = T.int32(2147483647)
	        T.sync_threads()
	        T.atomic_min(counter[0], tx)
	# 所有线程原子更新同一个元素；例如 atomic_add 的最终计数为 128。
	# 初值通过一个线程写入，再由全 block 同步保护。
	```

## `T.atomic_and`

```Python
T.atomic_and(
    dst,
    value,
    memory_order: str | None = None,
    use_tma: bool = False,
)
```

* 功能：对目标执行原子按位与。
* 参数：
	* `dst`：目标元素或目标区域；实际可用类型取决于原子操作。
	* `value`：与目标类型、逻辑范围匹配的输入值。
	* `memory_order`：可选内存序。对 atomic_and/or/xor/inc/dec，当前仅保留兼容参数而不改变实际内存序；不要依赖它建立额外同步。
	* `use_tma`：兼容注解参数；不表示 MP31 整数原子操作会使用 TME。
* 返回值：原子更新操作；不返回旧值。
* 使用注意：memory_order 保留以兼容调用，但当前不改变实际内存序；不能用它建立 release/acquire 协议。不返回旧值。inc/dec 按 uint32 位模式与上界比较，不是普通无界加减一。
* 使用示例：
	```Python
	@T.prim_func
	def update_counter(counter: T.Tensor((1,), "int32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        if tx == 0:
	            counter[0] = T.int32(15)
	        T.sync_threads()
	        T.atomic_and(counter[0], 1)
	# 所有线程原子更新同一个元素；例如 atomic_add 的最终计数为 128。
	# 初值通过一个线程写入，再由全 block 同步保护。
	```

## `T.atomic_or`

```Python
T.atomic_or(
    dst,
    value,
    memory_order: str | None = None,
    use_tma: bool = False,
)
```

* 功能：对目标执行原子按位或。
* 参数：
	* `dst`：目标元素或目标区域；实际可用类型取决于原子操作。
	* `value`：与目标类型、逻辑范围匹配的输入值。
	* `memory_order`：可选内存序。对 atomic_and/or/xor/inc/dec，当前仅保留兼容参数而不改变实际内存序；不要依赖它建立额外同步。
	* `use_tma`：兼容注解参数；不表示 MP31 整数原子操作会使用 TME。
* 返回值：原子更新操作；不返回旧值。
* 使用注意：memory_order 保留以兼容调用，但当前不改变实际内存序；不能用它建立 release/acquire 协议。不返回旧值。inc/dec 按 uint32 位模式与上界比较，不是普通无界加减一。
* 使用示例：
	```Python
	@T.prim_func
	def update_counter(counter: T.Tensor((1,), "int32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        if tx == 0:
	            counter[0] = T.int32(0)
	        T.sync_threads()
	        T.atomic_or(counter[0], 1)
	# 所有线程原子更新同一个元素；例如 atomic_add 的最终计数为 128。
	# 初值通过一个线程写入，再由全 block 同步保护。
	```

## `T.atomic_xor`

```Python
T.atomic_xor(
    dst,
    value,
    memory_order: str | None = None,
    use_tma: bool = False,
)
```

* 功能：对目标执行原子按位异或。
* 参数：
	* `dst`：目标元素或目标区域；实际可用类型取决于原子操作。
	* `value`：与目标类型、逻辑范围匹配的输入值。
	* `memory_order`：可选内存序。对 atomic_and/or/xor/inc/dec，当前仅保留兼容参数而不改变实际内存序；不要依赖它建立额外同步。
	* `use_tma`：兼容注解参数；不表示 MP31 整数原子操作会使用 TME。
* 返回值：原子更新操作；不返回旧值。
* 使用注意：memory_order 保留以兼容调用，但当前不改变实际内存序；不能用它建立 release/acquire 协议。不返回旧值。inc/dec 按 uint32 位模式与上界比较，不是普通无界加减一。
* 使用示例：
	```Python
	@T.prim_func
	def update_counter(counter: T.Tensor((1,), "int32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        if tx == 0:
	            counter[0] = T.int32(0)
	        T.sync_threads()
	        T.atomic_xor(counter[0], 1)
	# 所有线程原子更新同一个元素；例如 atomic_add 的最终计数为 128。
	# 初值通过一个线程写入，再由全 block 同步保护。
	```

## `T.atomic_inc`

```Python
T.atomic_inc(
    dst,
    value,
    memory_order: str | None = None,
    use_tma: bool = False,
)
```

* 功能：对目标执行原子带上界循环递增。将目标按 uint32 解释；旧值不小于 value 时置零，否则加一。
* 参数：
	* `dst`：目标元素或目标区域；实际可用类型取决于原子操作。
	* `value`：与目标类型、逻辑范围匹配的输入值。
	* `memory_order`：可选内存序。对 atomic_and/or/xor/inc/dec，当前仅保留兼容参数而不改变实际内存序；不要依赖它建立额外同步。
	* `use_tma`：兼容注解参数；不表示 MP31 整数原子操作会使用 TME。
* 返回值：原子更新操作；不返回旧值。
* 使用注意：memory_order 保留以兼容调用，但当前不改变实际内存序；不能用它建立 release/acquire 协议。不返回旧值。inc/dec 按 uint32 位模式与上界比较，不是普通无界加减一。
* 使用示例：
	```Python
	@T.prim_func
	def update_counter(counter: T.Tensor((1,), "int32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        if tx == 0:
	            counter[0] = T.int32(0)
	        T.sync_threads()
	        T.atomic_inc(counter[0], 15)
	# 所有线程原子更新同一个元素；例如 atomic_add 的最终计数为 128。
	# 初值通过一个线程写入，再由全 block 同步保护。
	```

## `T.atomic_dec`

```Python
T.atomic_dec(
    dst,
    value,
    memory_order: str | None = None,
    use_tma: bool = False,
)
```

* 功能：对目标执行原子带上界循环递减。将目标按 uint32 解释；旧值为零或大于 value 时置为 value，否则减一。
* 参数：
	* `dst`：目标元素或目标区域；实际可用类型取决于原子操作。
	* `value`：与目标类型、逻辑范围匹配的输入值。
	* `memory_order`：可选内存序。对 atomic_and/or/xor/inc/dec，当前仅保留兼容参数而不改变实际内存序；不要依赖它建立额外同步。
	* `use_tma`：兼容注解参数；不表示 MP31 整数原子操作会使用 TME。
* 返回值：原子更新操作；不返回旧值。
* 使用注意：memory_order 保留以兼容调用，但当前不改变实际内存序；不能用它建立 release/acquire 协议。不返回旧值。inc/dec 按 uint32 位模式与上界比较，不是普通无界加减一。
* 使用示例：
	```Python
	@T.prim_func
	def update_counter(counter: T.Tensor((1,), "int32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        if tx == 0:
	            counter[0] = T.int32(15)
	        T.sync_threads()
	        T.atomic_dec(counter[0], 15)
	# 所有线程原子更新同一个元素；例如 atomic_add 的最终计数为 128。
	# 初值通过一个线程写入，再由全 block 同步保护。
	```

## `T.atomic_addx2`

```Python
T.atomic_addx2(
    dst: BufferLikeType,
    value: BufferLikeType,
    return_prev: bool = False,
) -> PrimExpr
```

* 功能：对相邻的 2 个值分别执行原子加；不保证整组作为一个事务更新。
* 参数：
	* `dst`：目标元素或目标区域；实际可用类型取决于原子操作。
	* `value`：与目标类型、逻辑范围匹配的输入值。
	* `return_prev`：是否返回更新前的值；仅标量形式可返回旧值。
* 返回值：return_prev=True 时返回打包的旧值，否则为更新操作。
* 使用注意：每个元素分别原子更新，不是整组事务；目标地址、数据类型及向量宽度须与支持形式匹配，不能依赖部分 lane 完成顺序。
* 使用示例：
	```Python
	T.atomic_addx2(dst[0], value)
	```

## `T.atomic_addx4`

```Python
T.atomic_addx4(
    dst: BufferLikeType,
    value: BufferLikeType,
    return_prev: bool = False,
) -> PrimExpr
```

* 功能：对相邻的 4 个值分别执行原子加；不保证整组作为一个事务更新。
* 参数：
	* `dst`：目标元素或目标区域；实际可用类型取决于原子操作。
	* `value`：与目标类型、逻辑范围匹配的输入值。
	* `return_prev`：是否返回更新前的值；仅标量形式可返回旧值。
* 返回值：return_prev=True 时返回打包的旧值，否则为更新操作。
* 使用注意：每个元素分别原子更新，不是整组事务；目标地址、数据类型及向量宽度须与支持形式匹配，不能依赖部分 lane 完成顺序。
* 使用示例：
	```Python
	T.atomic_addx4(dst[0], value)
	```

## `T.atomic_load`

```Python
T.atomic_load(src: Buffer, memory_order: str = 'seq_cst') -> PrimExpr
```

* 功能：原子读取目标标量。
* 参数：
	* `src`：可原子访问的源元素。
	* `memory_order`："relaxed"、"consume"、"acquire" 或 "seq_cst"；默认 "seq_cst"。
* 返回值：读取的标量表达式。
* 使用注意：只接受合法的 load 内存序；acquire 只有与匹配的发布协议配对才有意义，不能据一次读取推定所有 peer 或 block 已完成。
* 使用示例：
	```Python
	# 在通信协议已经保证信号/数据可访问且生产者能继续执行的前提下：
	# 生产者先完成数据写入与必要的 fence，再发布信号。
	T.atomic_store(signal[0], 1, memory_order="release")
	ready = T.atomic_load(signal[0], memory_order="acquire")
	# 一次 load 只读当前值，并不轮询；ready==0 时不能直接消费数据。
	# 需要等待相等值时使用符合协议的 wait_eq。
	```

## `T.atomic_store`

```Python
T.atomic_store(
    dst: Buffer,
    src: PrimExpr,
    memory_order: str = 'seq_cst',
) -> PrimExpr
```

* 功能：原子写入目标标量。
* 参数：
	* `dst`：可原子访问的目标元素。
	* `src`：要存储的标量值。
	* `memory_order`："relaxed"、"release" 或 "seq_cst"；默认 "seq_cst"。
* 返回值：原子存储操作。
* 使用注意：只接受合法的 store 内存序；release 发布前先完成相关数据写入及异步等待。该接口不等待其他线程到达。
* 使用示例：
	```Python
	# 在通信协议已经保证信号/数据可访问且生产者能继续执行的前提下：
	# 生产者先完成数据写入与必要的 fence，再发布信号。
	T.atomic_store(signal[0], 1, memory_order="release")
	ready = T.atomic_load(signal[0], memory_order="acquire")
	# 一次 load 只读当前值，并不轮询；ready==0 时不能直接消费数据。
	# 需要等待相等值时使用符合协议的 wait_eq。
	```
