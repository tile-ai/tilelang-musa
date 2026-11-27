# 线程同步与内存顺序

不同等待接口对应不同对象：线程会合、异步 copy、TME、SQMMA 不能互相替代。

## `T.sync_threads`

```Python
T.sync_threads(barrier_id: int = None, arrive_count: int = None)
```

* 功能：同步整个 block，建立参与线程之间的 shared 数据可见性；所有 block 线程须一致到达。
* 参数：
	* `barrier_id`：可选具名 barrier 编号；省略时使用默认 block 屏障。
	* `arrive_count`：可选参与线程计数；只在支持的具名屏障形式中使用。
* 返回值：同步操作表达式。
* 使用注意：这是全 block 会合，不能放在只有部分线程执行的条件分支或有不同退出次数的循环里。异步引擎仍需先完成对应等待。
* 使用示例：
	```Python
	@T.prim_func
	def rotate(A: T.Tensor((128,), "float32"),
	           B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        shared = T.alloc_shared((128,), "float32")
	        shared[tx] = A[tx]
	        T.sync_threads()  # 后续读取的位置可能由另一个 warp 写入
	        B[tx] = shared[(tx + 1) % 128]
	# B[i]=A[(i+1)%128]；只同步当前 warp 无法保护跨 warp 的位置。
	```

## `T.sync_warp`

```Python
T.sync_warp(mask: int | PrimExpr | None = None) -> Call
```

* 功能：同步 mask 中的同 warp 线程。不能用它代替跨 warp 的 block 屏障或异步引擎等待。
* 参数：
	* `mask`：参与线程的 uint32 位掩码；位 i 对应 lane i。掩码中的线程须一致执行该操作。
* 返回值：warp 同步操作表达式。
* 使用注意：只覆盖同一 warp 中 mask 指定的线程；不能用它同步两个 warp，或替代异步 copy/TME/SQMMA 的等待。掩码参与线程须一致调用。
* 使用示例：
	```Python
	@T.prim_func
	def warp_rotate(A: T.Tensor((32,), "float32"),
	                B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        shared = T.alloc_shared((32,), "float32")
	        shared[lane] = A[lane]
	        T.sync_warp()  # 全部 32 个 lane 都执行；不放在 lane<16 分支中
	        B[lane] = shared[(lane + 1) % 32]
	# 这里只有一个 warp；跨 warp 消费 shared 时须用 block 同步。
	```

## `T.syncthreads_count`

```Python
T.syncthreads_count(predicate: int | PrimExpr) -> PrimExpr
```

* 功能：同步整个 block，同时计数 predicate 非零的线程；所有 block 线程须参与。
* 参数：
	* `predicate`：当前线程的布尔或整数条件。
* 返回值：int32 计数表达式。
* 使用注意：这是全 block 会合，不能放在只有部分线程执行的条件分支或有不同退出次数的循环里。异步引擎仍需先完成对应等待。
* 使用示例：
	```Python
	@T.prim_func
	def predicate_sync(B: T.Tensor((128,), "int32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        result = T.syncthreads_count(tx < 8)
	        B[tx] = result
	# 所有 128 线程均调用；本例 count=8、and=0、or=1。
	```

## `T.syncthreads_and`

```Python
T.syncthreads_and(predicate: int | PrimExpr) -> PrimExpr
```

* 功能：同步整个 block，同时判断所有线程的 predicate 是否非零；所有 block 线程须参与。
* 参数：
	* `predicate`：当前线程的布尔或整数条件。
* 返回值：非零表示全部成立的 int32 表达式。
* 使用注意：这是全 block 会合，不能放在只有部分线程执行的条件分支或有不同退出次数的循环里。异步引擎仍需先完成对应等待。
* 使用示例：
	```Python
	@T.prim_func
	def predicate_sync(B: T.Tensor((128,), "int32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        result = T.syncthreads_and(tx < 8)
	        B[tx] = result
	# 所有 128 线程均调用；本例 count=8、and=0、or=1。
	```

## `T.syncthreads_or`

```Python
T.syncthreads_or(predicate: int | PrimExpr) -> PrimExpr
```

* 功能：同步整个 block，同时判断是否有线程的 predicate 非零；所有 block 线程须参与。
* 参数：
	* `predicate`：当前线程的布尔或整数条件。
* 返回值：非零表示至少一个成立的 int32 表达式。
* 使用注意：这是全 block 会合，不能放在只有部分线程执行的条件分支或有不同退出次数的循环里。异步引擎仍需先完成对应等待。
* 使用示例：
	```Python
	@T.prim_func
	def predicate_sync(B: T.Tensor((128,), "int32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        result = T.syncthreads_or(tx < 8)
	        B[tx] = result
	# 所有 128 线程均调用；本例 count=8、and=0、or=1。
	```

## `T.fence_sys`

```Python
T.fence_sys() -> Call
```

* 功能：建立当前线程在 fence 前后内存访问的 system scope 顺序，用于先发布数据、再发布通知的协议。它不等待其他线程，不自动生成通知，也不能替代异步 copy/TME/SQMMA 的等待。
* 参数：无。
* 返回值：内存 fence 操作表达式。
* 使用注意：排序的是调用线程的内存访问，不会让其他线程等待或自动发布 ready 标志。先完成异步数据生产，再按通信协议发布数据与通知。
* 使用示例：
	```Python
	@T.prim_func
	def publish(data: T.Tensor((1,), "int32"),
	            flag: T.Tensor((1,), "int32")):
	    with T.Kernel(1, threads=32):
	        if T.get_thread_binding() == 0:
	            data[0] = 42
	            T.fence_sys()  # 先发布数据，再发布通知
	            T.atomic_store(flag[0], 1, memory_order="release")
	# 对端仍须按匹配协议等待 flag，并保证存储是正确的 peer/host 可访问内存。
	# fence 不负责对端等待，也不为其他线程完成尚未结束的异步搬运。
	```
