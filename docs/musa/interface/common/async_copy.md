# 异步搬运

这里的等待只覆盖对应异步搬运；当其他线程消费 shared 数据时，还需要正确的线程同步。

## `T.async_copy`

```Python
T.async_copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    src_robust_desc: PrimExpr | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> PrimExpr | Stmt
```

* 功能：发起 global→shared 的逻辑区域搬运并提交，但不等待完成。源、目标元素类型相同；每线程最终传输宽度须能形成 4、8 或 16 字节。
* 参数：
	* `src`：源缓冲区、区域或起始元素。
	* `dst`：目标缓冲区、区域或起始元素；逻辑元素数须匹配。
	* `coalesced_width`：连续合并访存的元素数；不是字节数。省略时自动选择。
	* `src_robust_desc`：可选源地址边界描述符，见 robust.md；仅用于支持的普通 load 或异步 load。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
	* `loop_layout`：并行循环的线程与元素分配布局；省略时由编译器推断。
* 返回值：异步 Copy 操作表达式或语句。
* 使用注意：仅支持 global→shared，源目标 dtype 相同，最终每线程传输须为 4/8/16 字节。接口已提交但未等待；消费前调用 ptx_wait_group(0)，跨线程消费再进行正确的线程同步。
* 使用示例：
	```Python
	@T.prim_func
	def copy_kernel(A: T.Tensor((256,), "float32"),
	                B: T.Tensor((256,), "float32")):
	    with T.Kernel(2, threads=128) as bx:
	        shared = T.alloc_shared((128,), "float32")
	        T.async_copy(A[bx * 128:(bx + 1) * 128], shared)
	        T.ptx_wait_group(0)  # 完成当前线程发起的异步搬运
	        T.sync_threads()    # 所有线程完成，shared 可协作读取
	        T.copy(shared, B[bx * 128:(bx + 1) * 128])
	# 每个 block 搬运 128 个元素，最终 B 与 A 相同。
	```

## `T.thread_async_copy`

```Python
T.thread_async_copy(
    src: BufferLoad,
    dst: BufferLoad,
    *,
    bytes: int,
    src_robust_desc = None,
) -> PrimExpr
```

* 功能：每个执行线程发起一次原始字节搬运；不划分线程，不提交、不等待。调用者保证目标互不冲突、地址对齐及有效范围。
* 参数：
	* `src`：global 起始元素 BufferLoad。
	* `dst`：shared 起始元素 BufferLoad。
	* `bytes`：编译期常量 4、8 或 16，单位为每个线程搬运的字节数。
	* `src_robust_desc`：可选源边界描述符；不保护目标。
* 返回值：异步搬运操作表达式。
* 使用注意：bytes 是每个执行线程的字节数。接口不自动分配线程、提交或等待；源目标必须是标量起点，不同线程须写不冲突的 shared 范围。
* 使用示例：
	```Python
	@T.prim_func
	def thread_copy(A: T.Tensor((512,), "float32"),
	                B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        shared = T.alloc_shared((512,), "float32")
	        T.thread_async_copy(A[tx * 4], shared[tx * 4], bytes=16)
	        T.ptx_commit_group()
	        T.ptx_wait_group(0)
	        T.sync_threads()
	        T.copy(shared, B, prefer_instruction="sync")
	# 每线程负责 4 个 FP32，128 个线程覆盖 512 个元素且不重叠。
	```

## `T.ptx_cp_async`

```Python
T.ptx_cp_async(
    dst_access_ptr,
    src_access_ptr,
    num_elems,
    predicate = None,
)
```

* 功能：通过每线程指针发起 global→shared 异步搬运；不自动提交或等待。MUSA 保留此接口名。
* 参数：
	* `dst_access_ptr`：可写 shared 指针。
	* `src_access_ptr`：可读 global 指针，元素类型与目标匹配。
	* `num_elems`：编译期元素数；换算的总字节数须为 4、8 或 16。
	* `predicate`：可选执行条件；为真时读取源并搬运，为假时向目标传输范围写零。
* 返回值：异步搬运操作表达式。
* 使用注意：num_elems 是元素数，换算后须为 4/8/16 字节并满足对齐。predicate 为假会对目标传输宽度补零；调用者仍须提交、等待，并保护跨线程消费。
* 使用示例：
	```Python
	@T.prim_func
	def thread_copy(A: T.Tensor((512,), "float32"),
	                B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        shared = T.alloc_shared((512,), "float32")
	        T.ptx_cp_async(T.access_ptr(shared[tx * 4], "w", extent=4),
	                       T.access_ptr(A[tx * 4], "r", extent=4), 4)
	        T.ptx_commit_group()
	        T.ptx_wait_group(0)
	        T.sync_threads()
	        T.copy(shared, B, prefer_instruction="sync")
	# 每线程负责 4 个 FP32，128 个线程覆盖 512 个元素且不重叠。
	```

## `T.ptx_commit_group`

```Python
T.ptx_commit_group()
```

* 功能：提交当前线程此前尚未提交的异步搬运。
* 参数：无。
* 返回值：提交操作表达式。
* 使用注意：不会等待 copy 完成，也不是 block 屏障。它应与实际发起的每线程异步搬运及后续等待配合使用。
* 使用示例：
	```Python
	@T.prim_func
	def thread_copy(A: T.Tensor((512,), "float32"),
	                B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        shared = T.alloc_shared((512,), "float32")
	        T.thread_async_copy(A[tx * 4], shared[tx * 4], bytes=16)
	        T.ptx_commit_group()
	        T.ptx_wait_group(0)
	        T.sync_threads()
	        T.copy(shared, B, prefer_instruction="sync")
	# 每线程负责 4 个 FP32，128 个线程覆盖 512 个元素且不重叠。
	```

## `T.ptx_wait_group`

```Python
T.ptx_wait_group(num)
```

* 功能：等待当前线程的异步搬运；MUSA 当前实现等待此前全部搬运完成。
* 参数：
	* `num`：编译期整数；推荐传 0。当前 MUSA 不提供保留若干未完成组的局部等待语义。
* 返回值：等待操作表达式。
* 使用注意：MUSA 当前等待当前线程此前全部普通异步搬运，不提供按 num 保留部分 pending 组的承诺。其他线程写入的数据还需要线程同步才能协作消费。
* 使用示例：
	```Python
	@T.prim_func
	def thread_copy(A: T.Tensor((512,), "float32"),
	                B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        shared = T.alloc_shared((512,), "float32")
	        T.thread_async_copy(A[tx * 4], shared[tx * 4], bytes=16)
	        T.ptx_commit_group()
	        T.ptx_wait_group(0)
	        T.sync_threads()
	        T.copy(shared, B, prefer_instruction="sync")
	# 每线程负责 4 个 FP32，128 个线程覆盖 512 个元素且不重叠。
	```
