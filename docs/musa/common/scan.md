# 前缀扫描

## `T.cumsum`

```Python
T.cumsum(
    src: BufferLikeType,
    dst: BufferLikeType | None = None,
    dim: int = 0,
    reverse: bool = False,
    annotations: dict | None = None,
) -> PrimExpr | None
```

* 功能：执行 inclusive 前缀求和，当前位置包含自身。
* 参数：
	* `src`：输入 Buffer。
	* `dst`：目标 Buffer；None 表示原地覆盖 src。
	* `dim`：扫描轴；支持合法的负轴。
	* `reverse`：True 从轴末端向起点扫描。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：扫描操作；结果写入 dst 或 src。
* 使用注意：inclusive 扫描包含当前位置。dst=None 是原地覆盖；reverse 改变扫描方向而不是事后翻转结果。浮点 cummax 的初值为 -inf，不是最小有限值。
* 使用示例：
	```Python
	@T.prim_func
	def prefix(A: T.Tensor((128,), "float32"),
	           B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        src = T.alloc_shared((128,), "float32")
	        dst = T.alloc_shared((128,), "float32")
	        T.copy(A, src)
	        T.cumsum(src, dst, dim=0, reverse=False)
	        T.copy(dst, B)
	# A=[1,2,3,...] 时，B=[1,3,6,...]，包含当前位置。
	```

## `T.cummax`

```Python
T.cummax(
    src: BufferLikeType,
    dst: BufferLikeType | None = None,
    dim: int = 0,
    reverse: bool = False,
    annotations: dict | None = None,
) -> PrimExpr | None
```

* 功能：执行 inclusive 前缀最大值，当前位置包含自身。浮点初值为负无穷，可正确处理全负数与 -inf。
* 参数：
	* `src`：输入 Buffer。
	* `dst`：目标 Buffer；None 表示原地覆盖 src。
	* `dim`：扫描轴；支持合法的负轴。
	* `reverse`：True 从轴末端向起点扫描。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：扫描操作；结果写入 dst 或 src。
* 使用注意：inclusive 扫描包含当前位置。dst=None 是原地覆盖；reverse 改变扫描方向而不是事后翻转结果。浮点 cummax 的初值为 -inf，不是最小有限值。
* 使用示例：
	```Python
	@T.prim_func
	def prefix(A: T.Tensor((128,), "float32"),
	           B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        src = T.alloc_shared((128,), "float32")
	        dst = T.alloc_shared((128,), "float32")
	        T.copy(A, src)
	        T.cummax(src, dst, dim=0, reverse=False)
	        T.copy(dst, B)
	# 若 A 全为负数，结果仍取各前缀中的最大负值，不会错误地从 0 开始。
	```
