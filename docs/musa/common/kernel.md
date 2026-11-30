# 内核与线程索引

以下接口在设备内核定义中使用。网格坐标表示 block，线程坐标表示 block 内线程。

## `T.Kernel`

```Python
T.Kernel(*blocks: int | PrimExpr, threads: int | list[int] | tuple[int, ...] | None = None, prelude: str | None = None) -> KernelLaunchFrame
```

* 功能：声明一次内核的网格和线程块；作为 with 上下文使用。
* 参数：
	* `blocks`：1～3 个网格维度，单位为 block；with 返回对应的 block 索引。
	* `threads`：每个 block 的线程数，或最多三维的线程形状；省略时由编译器选择。
	* `prelude`：可选的 MUSA C 源码字符串，在头文件之后、生成的内核之前插入，可定义宏、类型和设备辅助函数。
* 返回值：内核作用域对象；进入作用域得到 block 索引。
* 使用注意：网格维度与 block 内线程维度是两套坐标；threads 的乘积须满足设备资源限制。block 间没有隐式会合，不能依赖 block 的启动或执行次序。`prelude` 中的设备函数可通过 `T.call_extern` 调用；源码须能由 MUSA 编译器编译，声明在同一生成模块内可见，应避免重名定义。
* 使用示例：
	```Python
	import torch
	import tilelang
	import tilelang.language as T

	prelude = """
	__device__ float custom_scale(float x) {
	    return x * 3.0f;
	}
	"""

	@T.prim_func
	def scale(A: T.Tensor((513,), "float32"), B: T.Tensor((513,), "float32")):
	    with T.Kernel(T.ceildiv(513, 128), threads=128, prelude=prelude) as bx:
	        for i in T.Parallel(128):
	            index = bx * 128 + i
	            if index < 513:
	                B[index] = T.call_extern("float32", "custom_scale", A[index])

	kernel = tilelang.compile(scale, target="musa", out_idx=-1)
	values = torch.arange(513, dtype=torch.float32, device="musa")
	result = kernel(values)
	torch.testing.assert_close(result, values * 3, rtol=0, atol=0)
	```

## `T.get_thread_binding`

```Python
T.get_thread_binding(dim: int = 0) -> Var
```

* 功能：读取当前内核的线程当前索引。
* 参数：
	* `dim`：坐标轴：0、1、2 分别为 x、y、z。
* 返回值：线程当前索引的整数表达式。
* 使用注意：在有效的 Kernel 作用域中查询；未显式使用的轴仍按三维坐标规则处理。查询值不会自动检查张量索引边界。
* 使用示例：
	```Python
	@T.prim_func
	def query(B: T.Tensor((2, 128), "int32")):
	    with T.Kernel(2, threads=128) as bx:
	        tx = T.get_thread_binding()
	        value = T.get_thread_binding()
	        B[bx, tx] = value
	# 当前网格 x 大小为 2，block.x 大小为 128；binding 返回当前坐标。
	```

## `T.get_thread_bindings`

```Python
T.get_thread_bindings() -> list[Var]
```

* 功能：读取当前内核全部三个轴的线程当前索引。
* 参数：无。
* 返回值：按 x、y、z 排列的三元组。
* 使用注意：在有效的 Kernel 作用域中查询；未显式使用的轴仍按三维坐标规则处理。查询值不会自动检查张量索引边界。
* 使用示例：
	```Python
	@T.prim_func
	def query(B: T.Tensor((2, 128), "int32")):
	    with T.Kernel(2, threads=128) as bx:
	        tx = T.get_thread_binding()
	        value = T.get_thread_bindings()[0]
	        B[bx, tx] = value
	# 当前网格 x 大小为 2，block.x 大小为 128；binding 返回当前坐标。
	```

## `T.get_thread_extent`

```Python
T.get_thread_extent(dim: int = 0) -> int
```

* 功能：读取当前内核的线程维度大小。
* 参数：
	* `dim`：坐标轴：0、1、2 分别为 x、y、z。
* 返回值：线程维度大小的整数表达式。
* 使用注意：在有效的 Kernel 作用域中查询；未显式使用的轴仍按三维坐标规则处理。查询值不会自动检查张量索引边界。
* 使用示例：
	```Python
	@T.prim_func
	def query(B: T.Tensor((2, 128), "int32")):
	    with T.Kernel(2, threads=128) as bx:
	        tx = T.get_thread_binding()
	        value = T.get_thread_extent()
	        B[bx, tx] = value
	# 当前网格 x 大小为 2，block.x 大小为 128；binding 返回当前坐标。
	```

## `T.get_thread_extents`

```Python
T.get_thread_extents() -> list[int]
```

* 功能：读取当前内核全部三个轴的线程维度大小。
* 参数：无。
* 返回值：按 x、y、z 排列的三元组。
* 使用注意：在有效的 Kernel 作用域中查询；未显式使用的轴仍按三维坐标规则处理。查询值不会自动检查张量索引边界。
* 使用示例：
	```Python
	@T.prim_func
	def query(B: T.Tensor((2, 128), "int32")):
	    with T.Kernel(2, threads=128) as bx:
	        tx = T.get_thread_binding()
	        value = T.get_thread_extents()[0]
	        B[bx, tx] = value
	# 当前网格 x 大小为 2，block.x 大小为 128；binding 返回当前坐标。
	```

## `T.get_block_binding`

```Python
T.get_block_binding(dim: int = 0) -> Var
```

* 功能：读取当前内核的block当前索引。
* 参数：
	* `dim`：坐标轴：0、1、2 分别为 x、y、z。
* 返回值：block当前索引的整数表达式。
* 使用注意：在有效的 Kernel 作用域中查询；未显式使用的轴仍按三维坐标规则处理。查询值不会自动检查张量索引边界。
* 使用示例：
	```Python
	@T.prim_func
	def query(B: T.Tensor((2, 128), "int32")):
	    with T.Kernel(2, threads=128) as bx:
	        tx = T.get_thread_binding()
	        value = T.get_block_binding()
	        B[bx, tx] = value
	# 当前网格 x 大小为 2，block.x 大小为 128；binding 返回当前坐标。
	```

## `T.get_block_bindings`

```Python
T.get_block_bindings() -> list[Var]
```

* 功能：读取当前内核全部三个轴的block当前索引。
* 参数：无。
* 返回值：按 x、y、z 排列的三元组。
* 使用注意：在有效的 Kernel 作用域中查询；未显式使用的轴仍按三维坐标规则处理。查询值不会自动检查张量索引边界。
* 使用示例：
	```Python
	@T.prim_func
	def query(B: T.Tensor((2, 128), "int32")):
	    with T.Kernel(2, threads=128) as bx:
	        tx = T.get_thread_binding()
	        value = T.get_block_bindings()[0]
	        B[bx, tx] = value
	# 当前网格 x 大小为 2，block.x 大小为 128；binding 返回当前坐标。
	```

## `T.get_block_extent`

```Python
T.get_block_extent(dim: int = 0) -> int
```

* 功能：读取当前内核的block维度大小。
* 参数：
	* `dim`：坐标轴：0、1、2 分别为 x、y、z。
* 返回值：block维度大小的整数表达式。
* 使用注意：在有效的 Kernel 作用域中查询；未显式使用的轴仍按三维坐标规则处理。查询值不会自动检查张量索引边界。
* 使用示例：
	```Python
	@T.prim_func
	def query(B: T.Tensor((2, 128), "int32")):
	    with T.Kernel(2, threads=128) as bx:
	        tx = T.get_thread_binding()
	        value = T.get_block_extent()
	        B[bx, tx] = value
	# 当前网格 x 大小为 2，block.x 大小为 128；binding 返回当前坐标。
	```

## `T.get_block_extents`

```Python
T.get_block_extents() -> list[int]
```

* 功能：读取当前内核全部三个轴的block维度大小。
* 参数：无。
* 返回值：按 x、y、z 排列的三元组。
* 使用注意：在有效的 Kernel 作用域中查询；未显式使用的轴仍按三维坐标规则处理。查询值不会自动检查张量索引边界。
* 使用示例：
	```Python
	@T.prim_func
	def query(B: T.Tensor((2, 128), "int32")):
	    with T.Kernel(2, threads=128) as bx:
	        tx = T.get_thread_binding()
	        value = T.get_block_extents()[0]
	        B[bx, tx] = value
	# 当前网格 x 大小为 2，block.x 大小为 128；binding 返回当前坐标。
	```

## `T.dynamic`

```Python
T.dynamic(name: str, dtype: DType = 'int32') -> tuple[Var, ...] | Var
```

* 功能：声明运行时符号维度。
* 参数：
	* `name`：一个变量名，或用空格分开的多个变量名。
	* `dtype`：元素数据类型，例如 "float32"、"float16" 或 "int32"。
* 返回值：单个符号变量；多个名字时返回变量元组。
* 使用注意：这是符号变量，不是运行时张量值，也不分配存储。参与形状、循环和地址计算时须与实际实参匹配；新代码使用 dynamic。
* 使用示例：
	```Python
	N = T.dynamic("N")
	```

## `T.symbolic`

```Python
T.symbolic(name: str, dtype: DType = 'int32') -> tuple[Var, ...] | Var
```

* 功能：声明运行时符号维度。symbolic 是 dynamic 的兼容别名，新代码使用 dynamic。
* 参数：
	* `name`：一个变量名，或用空格分开的多个变量名。
	* `dtype`：元素数据类型，例如 "float32"、"float16" 或 "int32"。
* 返回值：单个符号变量；多个名字时返回变量元组。
* 使用注意：这是符号变量，不是运行时张量值，也不分配存储。参与形状、循环和地址计算时须与实际实参匹配；新代码使用 dynamic。
* 使用示例：
	```Python
	N = T.symbolic("N")
	```

## `T.const`

```Python
T.const(name: str, dtype: str = 'int32') -> Var | tuple[Var, ...]
```

* 功能：在 eager JIT 中声明由实际张量形状推导的编译期常量维度；只能在相应 JIT 定义中使用。
* 参数：
	* `name`：一个变量名，或用空格分开的多个变量名。
	* `dtype`：元素数据类型，例如 "float32"、"float16" 或 "int32"。
* 返回值：单个符号变量；多个名字时返回变量元组。
* 使用注意：仅用于 eager JIT 的形状推导；不是把任意设备端数值转换为编译期常量。不要在普通 Python 顶层直接求取。
* 使用示例：
	```Python
	N = T.const("N")
	```
