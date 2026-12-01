# 线程同步与内存顺序

不同等待接口对应不同对象：线程会合、异步 copy、TME、SQMMA 不能互相替代。

## `T.alloc_barrier`

```Python
T.alloc_barrier(arrive_count: int | list[int]) -> Buffer
```

* 功能：分配 shared barrier 并指定预期到达计数。到达线程数、TME 事务和等待 phase 须与调用协议匹配。
* 参数：
	* `arrive_count`：预期参与到达的线程数；MP31 按 warp 粒度管理，常规使用 block 线程数。列表则逐个指定各 barrier 的计数。
* 返回值：barrier Buffer；用 bar[i] 引用单个元素。
* 使用注意：arrive_count 必须匹配实际参与到达的线程，不能照搬其他线程数的示例。复用时维护正确 phase，且上一轮相关事务/消费者已完成后才可重用。
* 使用示例：
	```Python
	@T.prim_func
	def two_tiles(A: T.Tensor((2, 16, 128), "float32"),
	              B: T.Tensor((2, 16, 128), "float32")):
	    with T.Kernel(1, threads=128):
	        shared = T.alloc_shared((16, 128), "float32")
	        bar = T.alloc_barrier(128)
	        for k in T.serial(2):
	            T.tma_copy(A[k, :, :], shared, barrier=bar[0])
	            T.barrier_arrive(bar[0])
	            T.barrier_wait(bar[0], k % 2)
	            T.copy(shared, B[k, :, :], prefer_instruction="sync")
	            T.sync_threads()  # 全部消费者读完，再覆盖下一块
	# 同一 barrier 用两轮，phase 依次为 0、1；两次都等待 0 会破坏复用协议。
	```

## `T.barrier_arrive`

```Python
T.barrier_arrive(mbarrier: BarrierType)
```

* 功能：向 shared barrier 报告一次到达；不等待其他参与者。调用者安排到达线程及预期计数。
* 参数：
	* `mbarrier`：barrier 元素或可接受的 barrier 引用。
* 返回值：到达操作表达式；noret 形式不提供 phase 返回值。
* 使用注意：arrive 不等待完成；参与次数须与初始化计数一致。当前 MP31 不支持通过 cta_id 实现 cluster 远端 barrier，不能把线程级通知当作任意 block 间同步。
* 使用示例：
	```Python
	@T.prim_func
	def two_tiles(A: T.Tensor((2, 16, 128), "float32"),
	              B: T.Tensor((2, 16, 128), "float32")):
	    with T.Kernel(1, threads=128):
	        shared = T.alloc_shared((16, 128), "float32")
	        bar = T.alloc_barrier(128)
	        for k in T.serial(2):
	            T.tma_copy(A[k, :, :], shared, barrier=bar[0])
	            T.barrier_arrive(bar[0])
	            T.barrier_wait(bar[0], k % 2)
	            T.copy(shared, B[k, :, :], prefer_instruction="sync")
	            T.sync_threads()  # 全部消费者读完，再覆盖下一块
	# 同一 barrier 用两轮，phase 依次为 0、1；两次都等待 0 会破坏复用协议。
	```

## `T.mbarrier_arrive`

```Python
T.mbarrier_arrive(mbarrier: BarrierType, cta_id: int | Var | None = None)
```

* 功能：向 shared barrier 报告一次到达；不等待其他参与者。调用者安排到达线程及预期计数。
* 参数：
	* `mbarrier`：barrier 元素或可接受的 barrier 引用。
	* `cta_id`：跨 CTA 目标的兼容参数；MP31 不支持 cluster 远端 barrier。
* 返回值：到达操作表达式；noret 形式不提供 phase 返回值。
* 使用注意：arrive 不等待完成；参与次数须与初始化计数一致。当前 MP31 不支持通过 cta_id 实现 cluster 远端 barrier，不能把线程级通知当作任意 block 间同步。
* 使用示例：
	```Python
	@T.prim_func
	def two_tiles(A: T.Tensor((2, 16, 128), "float32"),
	              B: T.Tensor((2, 16, 128), "float32")):
	    with T.Kernel(1, threads=128):
	        shared = T.alloc_shared((16, 128), "float32")
	        bar = T.alloc_barrier(128)
	        for k in T.serial(2):
	            T.tma_copy(A[k, :, :], shared, barrier=bar[0])
	            T.mbarrier_arrive(bar[0])
	            T.barrier_wait(bar[0], k % 2)
	            T.copy(shared, B[k, :, :], prefer_instruction="sync")
	            T.sync_threads()  # 全部消费者读完，再覆盖下一块
	# 同一 barrier 用两轮，phase 依次为 0、1；两次都等待 0 会破坏复用协议。
	```

## `T.barrier_arrive_noret`

```Python
T.barrier_arrive_noret(barrier) -> PrimExpr
```

* 功能：向 shared barrier 报告一次到达；不等待其他参与者。调用者安排到达线程及预期计数。
* 参数：
	* `barrier`：barrier 元素。
* 返回值：到达操作表达式；noret 形式不提供 phase 返回值。
* 使用注意：arrive 不等待完成；参与次数须与初始化计数一致。当前 MP31 不支持通过 cta_id 实现 cluster 远端 barrier，不能把线程级通知当作任意 block 间同步。
* 使用示例：
	```Python
	@T.prim_func
	def two_tiles(A: T.Tensor((2, 16, 128), "float32"),
	              B: T.Tensor((2, 16, 128), "float32")):
	    with T.Kernel(1, threads=128):
	        shared = T.alloc_shared((16, 128), "float32")
	        bar = T.alloc_barrier(128)
	        for k in T.serial(2):
	            T.tma_copy(A[k, :, :], shared, barrier=bar[0])
	            T.barrier_arrive_noret(bar[0])
	            T.barrier_wait(bar[0], k % 2)
	            T.copy(shared, B[k, :, :], prefer_instruction="sync")
	            T.sync_threads()  # 全部消费者读完，再覆盖下一块
	# 同一 barrier 用两轮，phase 依次为 0、1；两次都等待 0 会破坏复用协议。
	```

## `T.barrier_wait`

```Python
T.barrier_wait(mbarrier: BarrierType, parity: int | Var)
```

* 功能：等待 barrier 指定 parity 阶段完成。循环复用同一 barrier 时按协议交替 phase，不要每轮固定等待同一 parity。
* 参数：
	* `mbarrier`：要等待的 barrier 元素。
	* `parity`：当前等待的阶段位，通常为 0/1 并在复用时交替。
* 返回值：等待操作表达式。
* 使用注意：等待的是指定 barrier/phase；循环复用时交替 phase。不能遗漏生产者的到达或事务完成，否则会永久等待。
* 使用示例：
	```Python
	@T.prim_func
	def two_tiles(A: T.Tensor((2, 16, 128), "float32"),
	              B: T.Tensor((2, 16, 128), "float32")):
	    with T.Kernel(1, threads=128):
	        shared = T.alloc_shared((16, 128), "float32")
	        bar = T.alloc_barrier(128)
	        for k in T.serial(2):
	            T.tma_copy(A[k, :, :], shared, barrier=bar[0])
	            T.barrier_arrive(bar[0])
	            T.barrier_wait(bar[0], k % 2)
	            T.copy(shared, B[k, :, :], prefer_instruction="sync")
	            T.sync_threads()  # 全部消费者读完，再覆盖下一块
	# 同一 barrier 用两轮，phase 依次为 0、1；两次都等待 0 会破坏复用协议。
	```

## `T.mbarrier_wait_parity`

```Python
T.mbarrier_wait_parity(mbarrier: BarrierType, parity: int | Var)
```

* 功能：等待 barrier 指定 parity 阶段完成。循环复用同一 barrier 时按协议交替 phase，不要每轮固定等待同一 parity。
* 参数：
	* `mbarrier`：要等待的 barrier 元素。
	* `parity`：当前等待的阶段位，通常为 0/1 并在复用时交替。
* 返回值：等待操作表达式。
* 使用注意：等待的是指定 barrier/phase；循环复用时交替 phase。不能遗漏生产者的到达或事务完成，否则会永久等待。
* 使用示例：
	```Python
	@T.prim_func
	def two_tiles(A: T.Tensor((2, 16, 128), "float32"),
	              B: T.Tensor((2, 16, 128), "float32")):
	    with T.Kernel(1, threads=128):
	        shared = T.alloc_shared((16, 128), "float32")
	        bar = T.alloc_barrier(128)
	        for k in T.serial(2):
	            T.tma_copy(A[k, :, :], shared, barrier=bar[0])
	            T.barrier_arrive(bar[0])
	            T.mbarrier_wait_parity(bar[0], k % 2)
	            T.copy(shared, B[k, :, :], prefer_instruction="sync")
	            T.sync_threads()  # 全部消费者读完，再覆盖下一块
	# 同一 barrier 用两轮，phase 依次为 0、1；两次都等待 0 会破坏复用协议。
	```
