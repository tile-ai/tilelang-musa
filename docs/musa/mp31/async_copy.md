# 异步搬运

这里的等待只覆盖对应异步搬运；当其他线程消费 shared 数据时，还需要正确的线程同步。

## `T.async_copy_commit_group`

```Python
T.async_copy_commit_group(group_id: int | IntImm) -> Call
```

* 功能：提交指定 tag 的异步搬运组；tag 的提交、等待顺序须在所有执行分支一致。等待不替代 block 同步。
* 参数：
	* `group_id`：非负编译期 int32 组号；同一组的提交与等待须匹配。
* 返回值：提交操作表达式。
* 使用注意：tag 是编译期逻辑组号，分支间提交/等待顺序须一致。等待不替代其他线程的会合，也不等待 TME 或 SQMMA；复用同 tag 前须先完成上一组。
* 使用示例：
	```Python
	@T.prim_func
	def tagged_copy(A: T.Tensor((512,), "float32"),
	                B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        shared = T.alloc_shared((512,), "float32")
	        T.thread_async_copy(A[tx*4], shared[tx*4], bytes=16)
	        T.async_copy_commit_group(0)
	        T.async_copy_wait_group(0)
	        T.sync_threads()
	        T.copy(shared, B, prefer_instruction="sync")
	# tag 的提交与等待匹配；跨线程消费仍需 block 同步。
	```

## `T.async_copy_wait_group`

```Python
T.async_copy_wait_group(group_id: int | IntImm) -> Call
```

* 功能：等待指定 tag 的异步搬运组；tag 的提交、等待顺序须在所有执行分支一致。等待不替代 block 同步。
* 参数：
	* `group_id`：非负编译期 int32 组号；同一组的提交与等待须匹配。
* 返回值：等待操作表达式。
* 使用注意：tag 是编译期逻辑组号，分支间提交/等待顺序须一致。等待不替代其他线程的会合，也不等待 TME 或 SQMMA；复用同 tag 前须先完成上一组。
* 使用示例：
	```Python
	@T.prim_func
	def tagged_copy(A: T.Tensor((512,), "float32"),
	                B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        shared = T.alloc_shared((512,), "float32")
	        T.thread_async_copy(A[tx*4], shared[tx*4], bytes=16)
	        T.async_copy_commit_group(0)
	        T.async_copy_wait_group(0)
	        T.sync_threads()
	        T.copy(shared, B, prefer_instruction="sync")
	# tag 的提交与等待匹配；跨线程消费仍需 block 同步。
	```

## `T.ldlms_crossbb_commit_0`

```Python
T.ldlms_crossbb_commit_0() -> Call
```

* 功能：T.async_copy_commit_group(0) 的固定组号兼容形式。
* 参数：无。
* 返回值：提交或等待操作表达式。
* 使用注意：tag 是编译期逻辑组号，分支间提交/等待顺序须一致。等待不替代其他线程的会合，也不等待 TME 或 SQMMA；复用同 tag 前须先完成上一组。
* 使用示例：
	```Python
	@T.prim_func
	def tagged_copy(A: T.Tensor((512,), "float32"),
	                B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        shared = T.alloc_shared((512,), "float32")
	        T.thread_async_copy(A[tx*4], shared[tx*4], bytes=16)
	        T.ldlms_crossbb_commit_0()
	        T.ldlms_crossbb_wait_0()
	        T.sync_threads()
	        T.copy(shared, B, prefer_instruction="sync")
	# tag 的提交与等待匹配；跨线程消费仍需 block 同步。
	```

## `T.ldlms_crossbb_wait_0`

```Python
T.ldlms_crossbb_wait_0() -> Call
```

* 功能：T.async_copy_wait_group(0) 的固定组号兼容形式。
* 参数：无。
* 返回值：提交或等待操作表达式。
* 使用注意：tag 是编译期逻辑组号，分支间提交/等待顺序须一致。等待不替代其他线程的会合，也不等待 TME 或 SQMMA；复用同 tag 前须先完成上一组。
* 使用示例：
	```Python
	@T.prim_func
	def tagged_copy(A: T.Tensor((512,), "float32"),
	                B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        shared = T.alloc_shared((512,), "float32")
	        T.thread_async_copy(A[tx*4], shared[tx*4], bytes=16)
	        T.ldlms_crossbb_commit_0()
	        T.ldlms_crossbb_wait_0()
	        T.sync_threads()
	        T.copy(shared, B, prefer_instruction="sync")
	# tag 的提交与等待匹配；跨线程消费仍需 block 同步。
	```

## `T.ldlms_crossbb_commit_1`

```Python
T.ldlms_crossbb_commit_1() -> Call
```

* 功能：T.async_copy_commit_group(1) 的固定组号兼容形式。
* 参数：无。
* 返回值：提交或等待操作表达式。
* 使用注意：tag 是编译期逻辑组号，分支间提交/等待顺序须一致。等待不替代其他线程的会合，也不等待 TME 或 SQMMA；复用同 tag 前须先完成上一组。
* 使用示例：
	```Python
	@T.prim_func
	def tagged_copy(A: T.Tensor((512,), "float32"),
	                B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        shared = T.alloc_shared((512,), "float32")
	        T.thread_async_copy(A[tx*4], shared[tx*4], bytes=16)
	        T.ldlms_crossbb_commit_1()
	        T.ldlms_crossbb_wait_1()
	        T.sync_threads()
	        T.copy(shared, B, prefer_instruction="sync")
	# tag 的提交与等待匹配；跨线程消费仍需 block 同步。
	```

## `T.ldlms_crossbb_wait_1`

```Python
T.ldlms_crossbb_wait_1() -> Call
```

* 功能：T.async_copy_wait_group(1) 的固定组号兼容形式。
* 参数：无。
* 返回值：提交或等待操作表达式。
* 使用注意：tag 是编译期逻辑组号，分支间提交/等待顺序须一致。等待不替代其他线程的会合，也不等待 TME 或 SQMMA；复用同 tag 前须先完成上一组。
* 使用示例：
	```Python
	@T.prim_func
	def tagged_copy(A: T.Tensor((512,), "float32"),
	                B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        shared = T.alloc_shared((512,), "float32")
	        T.thread_async_copy(A[tx*4], shared[tx*4], bytes=16)
	        T.ldlms_crossbb_commit_1()
	        T.ldlms_crossbb_wait_1()
	        T.sync_threads()
	        T.copy(shared, B, prefer_instruction="sync")
	# tag 的提交与等待匹配；跨线程消费仍需 block 同步。
	```
