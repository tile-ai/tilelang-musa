# Robust 源边界保护

## `T.make_robust_desc`

```Python
T.make_robust_desc(base: PrimExpr, size_bytes: int | PrimExpr) -> PrimExpr
```

* 功能：描述一段可读取的全局地址范围；普通 load 和支持的异步 copy 通过 src_robust_desc 引用它，越界读取得到零。只保护源读取，不保护目标写入，不用于 TME。
* 参数：
	* `base`：有效范围起始设备地址，通常由 T.address_of 得到。
	* `size_bytes`：范围字节数，0～2**32-1；base 和 size 在 block 内须一致，范围不得超过实际分配。
* 返回值：可传给 copy/async_copy 的描述符表达式。
* 使用注意：只保护源 global 读取，目标范围仍必须合法。base/size 在 block 内一致，大小以字节计且不超过 2**32-1；bool/sub-byte 及 TME 不属于这里的 robust copy 路径。空范围的受保护读取返回零。
* 使用示例：
	```Python
	@T.prim_func
	def protected_copy(A: T.Tensor((16,), "float32"),
	                   B: T.Tensor((16,), "float32")):
	    with T.Kernel(1, threads=128):
	        shared = T.alloc_shared((16,), "float32")
	        desc = T.make_robust_desc(T.address_of(A[4]), 8 * 4)
	        T.copy(A, shared, prefer_instruction="sync", src_robust_desc=desc)
	        T.copy(shared, B, prefer_instruction="sync")
	# 若 A=[0,1,...,15]，则 B=[0,0,0,0,4,5,6,7,8,9,10,11,0,0,0,0]。
	# Copy 区域仍为 16 个元素；descriptor 只允许 A[4:12] 返回原值。
	```
