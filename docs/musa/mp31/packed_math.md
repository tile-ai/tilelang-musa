# Packed 数学接口

x2/x4 表示一个表达式包含 2/4 个元素，逐元素运算。显式 packed 运算不应被假定与普通表达式在舍入或 NaN 行为上完全等价。

## `T.mixed_mul`

```Python
T.mixed_mul(
    x,
    y,
    out_dtype,
)
```

* 功能：显式执行混合精度乘法：FP16x4×FP32x4→BF16x4，或 FP32 标量×FP32x2/x4→BF16x2/x4。标量源码形式须能形成支持的向量宽度；不表示普通 FP32 乘法再转换的等价替换。
* 参数：
	* `x`：第一操作数，类型及向量宽度与支持组合匹配。
	* `y`：第二操作数。
	* `out_dtype`：输出类型，如 "bfloat16x4"；标量向量化形式可使用对应标量类型。
* 返回值：BF16 结果表达式。
* 使用注意：仅支持功能说明列出的源/目标类型及向量宽度；标量写法必须能形成支持的 packed 形式。直接低精度输出的舍入可能不同于先 FP32 计算再 cast。
* 使用示例：
	```Python
	@T.prim_func
	def mixed_product(A: T.Tensor((128,), "float16"),
	                  B: T.Tensor((128,), "float32"),
	                  C: T.Tensor((128,), "bfloat16")):
	    with T.Kernel(1, threads=32):
	        indices = T.Ramp(T.get_thread_binding() * 4, 1, 4)
	        C[indices] = T.mixed_mul(A[indices], B[indices], "bfloat16x4")
	# 每线程处理 4 对输入，直接得到 BF16x4；不先物化 FP32 乘积。
	# 原生舍入可能与 FP32 乘法后再转 BF16 不同。
	```

## `T.mixed_exp2`

```Python
T.mixed_exp2(x, out_dtype)
```

* 功能：显式将 FP32 x2/x4 的 exp2 结果输出为 FP16/BF16；舍入语义遵循此混合精度接口。
* 参数：
	* `x`：FP32 x2/x4 输入，或可形成对应宽度的标量表达式。
	* `out_dtype`：对应宽度的 "float16" 或 "bfloat16" 输出类型。
* 返回值：低精度指数结果表达式。
* 使用注意：仅支持功能说明列出的源/目标类型及向量宽度；标量写法必须能形成支持的 packed 形式。直接低精度输出的舍入可能不同于先 FP32 计算再 cast。
* 使用示例：
	```Python
	@T.prim_func
	def mixed_exponent(A: T.Tensor((128,), "float32"),
	                   B: T.Tensor((128,), "float16")):
	    with T.Kernel(1, threads=32):
	        indices = T.Ramp(T.get_thread_binding() * 4, 1, 4)
	        B[indices] = T.mixed_exp2(A[indices], "float16x4")
	# A 的元素为 0/1/2 时，对应输出为 1/2/4；每线程形成显式 x4 运算。
	```

## `T.mul_half_float_to_bfloat16_x4`

```Python
T.mul_half_float_to_bfloat16_x4(x: PrimExpr | BufferRegion, y: PrimExpr | BufferRegion) -> PrimExpr
```

* 功能：FP16x4×FP32x4→BF16x4 的固定形式。
* 参数：
	* `x`：FP16x4 表达式或包含 4 元素的输入区域。
	* `y`：FP32x4 表达式或包含 4 元素的输入区域。
* 返回值：BF16x4 结果表达式。
* 使用注意：仅支持功能说明列出的源/目标类型及向量宽度；标量写法必须能形成支持的 packed 形式。直接低精度输出的舍入可能不同于先 FP32 计算再 cast。
* 使用示例：
	```Python
	@T.prim_func
	def mixed_product(A: T.Tensor((128,), "float16"),
	                  B: T.Tensor((128,), "float32"),
	                  C: T.Tensor((128,), "bfloat16")):
	    with T.Kernel(1, threads=32):
	        indices = T.Ramp(T.get_thread_binding() * 4, 1, 4)
	        C[indices] = T.mul_half_float_to_bfloat16_x4(A[indices], B[indices])
	# 每线程处理 4 对输入，直接得到 BF16x4；不先物化 FP32 乘积。
	# 原生舍入可能与 FP32 乘法后再转 BF16 不同。
	```
