# 类型转换

## `T.cast`

```Python
T.cast(
    value,
    dtype,
    round: str = '',
    sat: bool = True,
    rbits = None,
    span = None,
)
```

* 功能：进行元素类型转换，支持组合取决于源、目标类型及向量宽度。MUSA TF32 转换使用默认规则，不能指定额外舍入选项。
* 参数：
	* `value`：待转换表达式。
	* `dtype`：元素数据类型，例如 "float32"、"float16" 或 "int32"。
	* `round`：公共参数接受空字符串及 rn/rz/rp/rm/rs；MUSA 文档中的普通转换使用空字符串，不承诺所有显式模式都受支持。TF32 须保持空字符串。
	* `sat`：保留的转换选项，默认 True；MUSA 不承诺所有类型均支持可选饱和模式。TF32 必须保持 True。
	* `rbits`：公共参数中随机舍入的随机位；MUSA 使用默认 None，不承诺随机舍入转换。TF32 不允许指定。
	* `span`：可选源码位置信息，通常省略。
* 返回值：目标类型表达式。
* 使用注意：数值转换可能舍入、溢出或损失精度。不要把公共参数存在理解为 MUSA 支持全部舍入选项；TF32 转换须保留默认 round/sat/rbits。
* 使用示例：
	```Python
	@T.prim_func
	def convert(A: T.Tensor((128,), "float32"),
	            B: T.Tensor((128,), "float16")):
	    with T.Kernel(1, threads=128):
	        for i in T.Parallel(128):
	            B[i] = T.cast(A[i], "float16")
	# 输出类型变成 FP16，可能发生舍入或溢出；这与 reinterpret 位模式不同。
	```
