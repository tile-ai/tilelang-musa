# Packed 数学接口

x2/x4 表示一个表达式包含 2/4 个元素，逐元素运算。显式 packed 运算不应被假定与普通表达式在舍入或 NaN 行为上完全等价。

## `T.add2`

```Python
T.add2(x: PrimExpr, y: PrimExpr) -> PrimExpr
```

* 功能：对同类型 FP16/BF16/FP32 的 x2 输入逐元素加。极值接口使用对应 packed 运算的 NaN 语义。
* 参数：
	* `x`：输入表达式。
	* `y`：第二个输入，与 x 类型匹配。
* 返回值：同类型 x2 表达式。
* 使用注意：输入是同类型的 x2 表达式，不是任意标量或两个独立 Tensor。需要在逻辑循环中形成支持的向量宽度；NaN/舍入行为不能与普通标量序列直接等同。
* 使用示例：
	```Python
	@T.prim_func
	def packed_op(A: T.Tensor((64,), "float32"),
	              B: T.Tensor((64,), "float32")):
	    with T.Kernel(1, threads=32):
	        tx = T.get_thread_binding()
	        indices = T.Ramp(tx * 2, 1, 2)
	        x = A[indices]
	        y = T.Broadcast(T.float32(2), 2)
	        z = T.Broadcast(T.float32(1), 2)
	        B[indices] = T.add2(x, y)
	# 每线程处理 2 个独立元素；B[i]=A[i]+2。
	```

## `T.sub2`

```Python
T.sub2(x: PrimExpr, y: PrimExpr) -> PrimExpr
```

* 功能：对同类型 FP16/BF16/FP32 的 x2 输入逐元素减。极值接口使用对应 packed 运算的 NaN 语义。
* 参数：
	* `x`：输入表达式。
	* `y`：第二个输入，与 x 类型匹配。
* 返回值：同类型 x2 表达式。
* 使用注意：输入是同类型的 x2 表达式，不是任意标量或两个独立 Tensor。需要在逻辑循环中形成支持的向量宽度；NaN/舍入行为不能与普通标量序列直接等同。
* 使用示例：
	```Python
	@T.prim_func
	def packed_op(A: T.Tensor((64,), "float32"),
	              B: T.Tensor((64,), "float32")):
	    with T.Kernel(1, threads=32):
	        tx = T.get_thread_binding()
	        indices = T.Ramp(tx * 2, 1, 2)
	        x = A[indices]
	        y = T.Broadcast(T.float32(2), 2)
	        z = T.Broadcast(T.float32(1), 2)
	        B[indices] = T.sub2(x, y)
	# 每线程处理 2 个独立元素；B[i]=A[i]-2。
	```

## `T.mul2`

```Python
T.mul2(x: PrimExpr, y: PrimExpr) -> PrimExpr
```

* 功能：对同类型 FP16/BF16/FP32 的 x2 输入逐元素乘。极值接口使用对应 packed 运算的 NaN 语义。
* 参数：
	* `x`：输入表达式。
	* `y`：第二个输入，与 x 类型匹配。
* 返回值：同类型 x2 表达式。
* 使用注意：输入是同类型的 x2 表达式，不是任意标量或两个独立 Tensor。需要在逻辑循环中形成支持的向量宽度；NaN/舍入行为不能与普通标量序列直接等同。
* 使用示例：
	```Python
	@T.prim_func
	def packed_op(A: T.Tensor((64,), "float32"),
	              B: T.Tensor((64,), "float32")):
	    with T.Kernel(1, threads=32):
	        tx = T.get_thread_binding()
	        indices = T.Ramp(tx * 2, 1, 2)
	        x = A[indices]
	        y = T.Broadcast(T.float32(2), 2)
	        z = T.Broadcast(T.float32(1), 2)
	        B[indices] = T.mul2(x, y)
	# 每线程处理 2 个独立元素；B[i]=A[i]*2。
	```

## `T.min2`

```Python
T.min2(x: PrimExpr, y: PrimExpr) -> PrimExpr
```

* 功能：对同类型 FP16/BF16/FP32 的 x2 输入逐元素取最小值。极值接口使用对应 packed 运算的 NaN 语义。
* 参数：
	* `x`：输入表达式。
	* `y`：第二个输入，与 x 类型匹配。
* 返回值：同类型 x2 表达式。
* 使用注意：输入是同类型的 x2 表达式，不是任意标量或两个独立 Tensor。需要在逻辑循环中形成支持的向量宽度；NaN/舍入行为不能与普通标量序列直接等同。
* 使用示例：
	```Python
	@T.prim_func
	def packed_op(A: T.Tensor((64,), "float32"),
	              B: T.Tensor((64,), "float32")):
	    with T.Kernel(1, threads=32):
	        tx = T.get_thread_binding()
	        indices = T.Ramp(tx * 2, 1, 2)
	        x = A[indices]
	        y = T.Broadcast(T.float32(2), 2)
	        z = T.Broadcast(T.float32(1), 2)
	        B[indices] = T.min2(x, y)
	# 每线程处理 2 个独立元素；B[i]=min(A[i],2)。
	```

## `T.max2`

```Python
T.max2(x: PrimExpr, y: PrimExpr) -> PrimExpr
```

* 功能：对同类型 FP16/BF16/FP32 的 x2 输入逐元素取最大值。极值接口使用对应 packed 运算的 NaN 语义。
* 参数：
	* `x`：输入表达式。
	* `y`：第二个输入，与 x 类型匹配。
* 返回值：同类型 x2 表达式。
* 使用注意：输入是同类型的 x2 表达式，不是任意标量或两个独立 Tensor。需要在逻辑循环中形成支持的向量宽度；NaN/舍入行为不能与普通标量序列直接等同。
* 使用示例：
	```Python
	@T.prim_func
	def packed_op(A: T.Tensor((64,), "float32"),
	              B: T.Tensor((64,), "float32")):
	    with T.Kernel(1, threads=32):
	        tx = T.get_thread_binding()
	        indices = T.Ramp(tx * 2, 1, 2)
	        x = A[indices]
	        y = T.Broadcast(T.float32(2), 2)
	        z = T.Broadcast(T.float32(1), 2)
	        B[indices] = T.max2(x, y)
	# 每线程处理 2 个独立元素；B[i]=max(A[i],2)。
	```

## `T.abs2`

```Python
T.abs2(x: PrimExpr) -> PrimExpr
```

* 功能：对同类型 FP16/BF16/FP32 的 x2 输入逐元素取绝对值。极值接口使用对应 packed 运算的 NaN 语义。
* 参数：
	* `x`：输入表达式。
* 返回值：同类型 x2 表达式。
* 使用注意：输入是同类型的 x2 表达式，不是任意标量或两个独立 Tensor。需要在逻辑循环中形成支持的向量宽度；NaN/舍入行为不能与普通标量序列直接等同。
* 使用示例：
	```Python
	@T.prim_func
	def packed_op(A: T.Tensor((64,), "float32"),
	              B: T.Tensor((64,), "float32")):
	    with T.Kernel(1, threads=32):
	        tx = T.get_thread_binding()
	        indices = T.Ramp(tx * 2, 1, 2)
	        x = A[indices]
	        y = T.Broadcast(T.float32(2), 2)
	        z = T.Broadcast(T.float32(1), 2)
	        B[indices] = T.abs2(x)
	# 每线程处理 2 个独立元素；B[i]=abs(A[i])。
	```

## `T.fma2`

```Python
T.fma2(
    x: PrimExpr,
    y: PrimExpr,
    z: PrimExpr,
    rounding_mode = None,
) -> PrimExpr
```

* 功能：执行逐元素融合乘加 x*y+z。支持同类型 FP16/BF16/FP32 x2；低精度输入的 rounding_mode 须为 None，FP32 支持默认 rn 或 rz。
* 参数：
	* `x`：输入表达式。
	* `y`：第二个输入，与 x 类型匹配。
	* `z`：第三个输入，与 x、y 类型匹配。
	* `rounding_mode`：编译期舍入方式："rn" 最近偶数、"rz" 向零、"ru" 向正无穷、"rd" 向负无穷；具体可用组合见功能说明。
* 返回值：同类型 x2 结果。
* 使用注意：融合乘加只做一次最终舍入，不能假定等于单独乘再加。低精度不接受 rounding_mode；FP32 只支持 rn/rz。fma4 的 FP32 广播只支持列出的 SVS/VSV/SVV 组合。
* 使用示例：
	```Python
	@T.prim_func
	def packed_op(A: T.Tensor((64,), "float32"),
	              B: T.Tensor((64,), "float32")):
	    with T.Kernel(1, threads=32):
	        tx = T.get_thread_binding()
	        indices = T.Ramp(tx * 2, 1, 2)
	        x = A[indices]
	        y = T.Broadcast(T.float32(2), 2)
	        z = T.Broadcast(T.float32(1), 2)
	        B[indices] = T.fma2(x, y, z)
	# 每线程处理 2 个独立元素；B[i]=A[i]*2+1。
	```

## `T.fma4`

```Python
T.fma4(
    x: PrimExpr,
    y: PrimExpr,
    z: PrimExpr,
    rounding_mode = None,
) -> PrimExpr
```

* 功能：执行逐元素 x4 融合乘加。支持同类型 FP16/BF16/FP32 x4；FP32 还支持 SVS、VSV、SVV 的标量广播形式。低精度 rounding_mode 须为 None，FP32 支持默认 rn 或 rz。
* 参数：
	* `x`：输入表达式。
	* `y`：第二个输入，与 x 类型匹配。
	* `z`：第三个输入，与 x、y 类型匹配。
	* `rounding_mode`：编译期舍入方式："rn" 最近偶数、"rz" 向零、"ru" 向正无穷、"rd" 向负无穷；具体可用组合见功能说明。
* 返回值：对应类型 x4 结果。
* 使用注意：融合乘加只做一次最终舍入，不能假定等于单独乘再加。低精度不接受 rounding_mode；FP32 只支持 rn/rz。fma4 的 FP32 广播只支持列出的 SVS/VSV/SVV 组合。
* 使用示例：
	```Python
	@T.prim_func
	def packed_op(A: T.Tensor((128,), "float32"),
	              B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=32):
	        tx = T.get_thread_binding()
	        indices = T.Ramp(tx * 4, 1, 4)
	        x = A[indices]
	        y = T.Broadcast(T.float32(2), 4)
	        z = T.Broadcast(T.float32(1), 4)
	        B[indices] = T.fma4(x, y, z)
	# 每线程处理 4 个独立元素；B[i]=A[i]*2+1。
	```
