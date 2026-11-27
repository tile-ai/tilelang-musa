# Warp 内通信与位操作

MP31 的原生 warp 为 32 个线程。涉及 mask 的操作要求所有被指定且未退出的线程执行一致的调用。

## `T.match_any_sync`

```Python
T.match_any_sync(value: int | PrimExpr, mask: int | PrimExpr = 4294967295) -> PrimExpr
```

* 功能：返回参与线程中值与当前线程相等的 lane 掩码。
* 参数：
	* `value`：用于比较的当前线程值。
	* `mask`：参与线程的 uint32 位掩码；位 i 对应 lane i。掩码中的线程须一致执行该操作。
* 返回值：uint32 掩码表达式。
* 使用注意：value 在前、mask 在后；只比较 mask 中参与的线程。match_all_sync 返回掩码或零，不返回额外的布尔元组。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.match_any_sync(lane % 4)
	        B[lane] = T.cast(result, "float32")
	# lane 0 得到 0x11111111，表示 lane 0/4/8/.../28。
	```

## `T.match_all_sync`

```Python
T.match_all_sync(value: int | PrimExpr, mask: int | PrimExpr = 4294967295) -> PrimExpr
```

* 功能：所有参与线程的值相等时返回输入 mask，否则返回 0；不返回额外 predicate 元组。
* 参数：
	* `value`：用于比较的当前线程值。
	* `mask`：参与线程的 uint32 位掩码；位 i 对应 lane i。掩码中的线程须一致执行该操作。
* 返回值：uint32 掩码表达式。
* 使用注意：value 在前、mask 在后；只比较 mask 中参与的线程。match_all_sync 返回掩码或零，不返回额外的布尔元组。
* 使用示例：
	```Python
	@T.prim_func
	def warp_example(B: T.Tensor((32,), "float32")):
	    with T.Kernel(1, threads=32):
	        lane = T.get_thread_binding()
	        result = T.match_all_sync(lane % 4)
	        B[lane] = T.cast(result, "float32")
	# 参与 lane 的值不同，得到 0；全部相等时返回完整 mask。
	```
