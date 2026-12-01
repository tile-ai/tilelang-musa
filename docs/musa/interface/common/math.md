# 标量数学与 IEEE 运算

表达式可以参与逻辑向量化，但显式 packed 操作另外见 packed_math.md。

## `T.exp`

```Python
T.exp(x)
```

* 功能：逐元素计算自然指数。
* 参数：
	* `x`：输入标量或可向量化表达式。
* 返回值：运算结果表达式。
* 使用注意：浮点输出可能上溢为无穷或下溢为零；快速接口与普通接口的精度及特殊值行为不应假定逐位一致。
* 使用示例：
	```Python
	y = T.exp(x)
	```

## `T.exp2`

```Python
T.exp2(x)
```

* 功能：逐元素计算以 2 为底指数。
* 参数：
	* `x`：输入标量或可向量化表达式。
* 返回值：运算结果表达式。
* 使用注意：浮点输出可能上溢为无穷或下溢为零；快速接口与普通接口的精度及特殊值行为不应假定逐位一致。
* 使用示例：
	```Python
	y = T.exp2(x)
	```

## `T.exp10`

```Python
T.exp10(x)
```

* 功能：逐元素计算以 10 为底指数。
* 参数：
	* `x`：输入标量或可向量化表达式。
* 返回值：运算结果表达式。
* 使用注意：浮点输出可能上溢为无穷或下溢为零；快速接口与普通接口的精度及特殊值行为不应假定逐位一致。
* 使用示例：
	```Python
	y = T.exp10(x)
	```

## `T.log`

```Python
T.log(x)
```

* 功能：逐元素计算自然对数。
* 参数：
	* `x`：输入标量或可向量化表达式。
* 返回值：运算结果表达式。
* 使用注意：实数有限结果要求正输入；零、负数、NaN 和无穷值有浮点特殊值语义。输出 dtype 不会自动提升为更高精度。
* 使用示例：
	```Python
	y = T.log(x)
	```

## `T.log2`

```Python
T.log2(x)
```

* 功能：逐元素计算以 2 为底对数。
* 参数：
	* `x`：输入标量或可向量化表达式。
* 返回值：运算结果表达式。
* 使用注意：实数有限结果要求正输入；零、负数、NaN 和无穷值有浮点特殊值语义。输出 dtype 不会自动提升为更高精度。
* 使用示例：
	```Python
	y = T.log2(x)
	```

## `T.log10`

```Python
T.log10(x)
```

* 功能：逐元素计算以 10 为底对数。
* 参数：
	* `x`：输入标量或可向量化表达式。
* 返回值：运算结果表达式。
* 使用注意：实数有限结果要求正输入；零、负数、NaN 和无穷值有浮点特殊值语义。输出 dtype 不会自动提升为更高精度。
* 使用示例：
	```Python
	y = T.log10(x)
	```

## `T.sin`

```Python
T.sin(x)
```

* 功能：逐元素计算正弦。
* 参数：
	* `x`：输入标量或可向量化表达式。
* 返回值：运算结果表达式。
* 使用注意：输入单位为弧度；大幅值输入的误差和快速接口的精度不能按普通接口的结果逐位推定。tan 在极点附近可能产生很大数值。
* 使用示例：
	```Python
	y = T.sin(x)
	```

## `T.cos`

```Python
T.cos(x)
```

* 功能：逐元素计算余弦。
* 参数：
	* `x`：输入标量或可向量化表达式。
* 返回值：运算结果表达式。
* 使用注意：输入单位为弧度；大幅值输入的误差和快速接口的精度不能按普通接口的结果逐位推定。tan 在极点附近可能产生很大数值。
* 使用示例：
	```Python
	y = T.cos(x)
	```

## `T.tan`

```Python
T.tan(x)
```

* 功能：逐元素计算正切。
* 参数：
	* `x`：输入标量或可向量化表达式。
* 返回值：运算结果表达式。
* 使用注意：输入单位为弧度；大幅值输入的误差和快速接口的精度不能按普通接口的结果逐位推定。tan 在极点附近可能产生很大数值。
* 使用示例：
	```Python
	y = T.tan(x)
	```

## `T.sqrt`

```Python
T.sqrt(x)
```

* 功能：逐元素计算平方根。
* 参数：
	* `x`：输入标量或可向量化表达式。
* 返回值：运算结果表达式。
* 使用注意：实数有限结果需要相应的非负/正输入；rsqrt 的零输入与 sqrt 的零输入行为不同。显式 IEEE 舍入应使用对应 ieee_ 接口。
* 使用示例：
	```Python
	y = T.sqrt(x)
	```

## `T.rsqrt`

```Python
T.rsqrt(x)
```

* 功能：逐元素计算平方根倒数。
* 参数：
	* `x`：输入标量或可向量化表达式。
* 返回值：运算结果表达式。
* 使用注意：实数有限结果需要相应的非负/正输入；rsqrt 的零输入与 sqrt 的零输入行为不同。显式 IEEE 舍入应使用对应 ieee_ 接口。
* 使用示例：
	```Python
	y = T.rsqrt(x)
	```

## `T.abs`

```Python
T.abs(x, span = None)
```

* 功能：逐元素计算绝对值。
* 参数：
	* `x`：输入标量或可向量化表达式。
	* `span`：可选源码位置信息，通常省略。
* 返回值：运算结果表达式。
* 使用注意：有符号整数的最小值可能无法在原类型中表示其绝对值；浮点特殊值按对应运算处理。
* 使用示例：
	```Python
	y = T.abs(x)
	```

## `T.isnan`

```Python
T.isnan(x, span = None)
```

* 功能：逐元素计算NaN 判断。
* 参数：
	* `x`：输入标量或可向量化表达式。
	* `span`：可选源码位置信息，通常省略。
* 返回值：结果表达式；判断接口返回 bool。
* 使用注意：判断结果是 bool，不是替换或清理输入。isfinite 对 NaN 和正负无穷均为假；不能用与 NaN 的普通相等比较代替 isnan。
* 使用示例：
	```Python
	y = T.isnan(x)
	```

## `T.isinf`

```Python
T.isinf(x, span = None)
```

* 功能：逐元素计算无穷值判断。
* 参数：
	* `x`：输入标量或可向量化表达式。
	* `span`：可选源码位置信息，通常省略。
* 返回值：结果表达式；判断接口返回 bool。
* 使用注意：判断结果是 bool，不是替换或清理输入。isfinite 对 NaN 和正负无穷均为假；不能用与 NaN 的普通相等比较代替 isnan。
* 使用示例：
	```Python
	y = T.isinf(x)
	```

## `T.isfinite`

```Python
T.isfinite(x, span = None)
```

* 功能：逐元素计算有限值判断。
* 参数：
	* `x`：输入标量或可向量化表达式。
	* `span`：可选源码位置信息，通常省略。
* 返回值：结果表达式；判断接口返回 bool。
* 使用注意：判断结果是 bool，不是替换或清理输入。isfinite 对 NaN 和正负无穷均为假；不能用与 NaN 的普通相等比较代替 isnan。
* 使用示例：
	```Python
	y = T.isfinite(x)
	```

## `T.__exp`

```Python
T.__exp(x: PrimExpr) -> PrimExpr
```

* 功能：计算快速近似自然指数；精度及特殊值行为不同于严格 IEEE 运算。
* 参数：
	* `x`：输入表达式。
* 返回值：结果表达式。
* 使用注意：浮点输出可能上溢为无穷或下溢为零；快速接口与普通接口的精度及特殊值行为不应假定逐位一致。
* 使用示例：
	```Python
	y = T.__exp(x)
	```

## `T.__exp10`

```Python
T.__exp10(x: PrimExpr) -> PrimExpr
```

* 功能：计算快速近似以 10 为底指数；精度及特殊值行为不同于严格 IEEE 运算。
* 参数：
	* `x`：输入表达式。
* 返回值：结果表达式。
* 使用注意：浮点输出可能上溢为无穷或下溢为零；快速接口与普通接口的精度及特殊值行为不应假定逐位一致。
* 使用示例：
	```Python
	y = T.__exp10(x)
	```

## `T.__log`

```Python
T.__log(x: PrimExpr) -> PrimExpr
```

* 功能：计算快速近似自然对数；精度及特殊值行为不同于严格 IEEE 运算。
* 参数：
	* `x`：输入表达式。
* 返回值：结果表达式。
* 使用注意：实数有限结果要求正输入；零、负数、NaN 和无穷值有浮点特殊值语义。输出 dtype 不会自动提升为更高精度。
* 使用示例：
	```Python
	y = T.__log(x)
	```

## `T.__log2`

```Python
T.__log2(x: PrimExpr) -> PrimExpr
```

* 功能：计算快速近似以 2 为底对数；精度及特殊值行为不同于严格 IEEE 运算。
* 参数：
	* `x`：输入表达式。
* 返回值：结果表达式。
* 使用注意：实数有限结果要求正输入；零、负数、NaN 和无穷值有浮点特殊值语义。输出 dtype 不会自动提升为更高精度。
* 使用示例：
	```Python
	y = T.__log2(x)
	```

## `T.__log10`

```Python
T.__log10(x: PrimExpr) -> PrimExpr
```

* 功能：计算快速近似以 10 为底对数；精度及特殊值行为不同于严格 IEEE 运算。
* 参数：
	* `x`：输入表达式。
* 返回值：结果表达式。
* 使用注意：实数有限结果要求正输入；零、负数、NaN 和无穷值有浮点特殊值语义。输出 dtype 不会自动提升为更高精度。
* 使用示例：
	```Python
	y = T.__log10(x)
	```

## `T.__sin`

```Python
T.__sin(x: PrimExpr) -> PrimExpr
```

* 功能：计算快速近似正弦；精度及特殊值行为不同于严格 IEEE 运算。
* 参数：
	* `x`：输入表达式。
* 返回值：结果表达式。
* 使用注意：输入单位为弧度；大幅值输入的误差和快速接口的精度不能按普通接口的结果逐位推定。tan 在极点附近可能产生很大数值。
* 使用示例：
	```Python
	y = T.__sin(x)
	```

## `T.__cos`

```Python
T.__cos(x: PrimExpr) -> PrimExpr
```

* 功能：计算快速近似余弦；精度及特殊值行为不同于严格 IEEE 运算。
* 参数：
	* `x`：输入表达式。
* 返回值：结果表达式。
* 使用注意：输入单位为弧度；大幅值输入的误差和快速接口的精度不能按普通接口的结果逐位推定。tan 在极点附近可能产生很大数值。
* 使用示例：
	```Python
	y = T.__cos(x)
	```

## `T.__tan`

```Python
T.__tan(x: PrimExpr) -> PrimExpr
```

* 功能：计算快速近似正切；精度及特殊值行为不同于严格 IEEE 运算。
* 参数：
	* `x`：输入表达式。
* 返回值：结果表达式。
* 使用注意：输入单位为弧度；大幅值输入的误差和快速接口的精度不能按普通接口的结果逐位推定。tan 在极点附近可能产生很大数值。
* 使用示例：
	```Python
	y = T.__tan(x)
	```

## `T.fast_rcp`

```Python
T.fast_rcp(x: PrimExpr) -> PrimExpr
```

* 功能：计算 FP32 倒数；需要显式选择 IEEE 舍入方式时使用 ieee_frcp。
* 参数：
	* `x`：输入表达式。
* 返回值：与输入对应的倒数表达式。
* 使用注意：当前接口使用 FP32 倒数；不要把它当作支持任意 dtype/舍入模式的通用入口，需要显式模式时使用 ieee_frcp。
* 使用示例：
	```Python
	y = T.fast_rcp(x)
	```

## `T.ieee_add`

```Python
T.ieee_add(
    x: PrimExpr,
    y: PrimExpr,
    rounding_mode = 'rn',
) -> PrimExpr
```

* 功能：按指定 IEEE 语义执行加法。支持 FP32/FP64 的 rn/rz/ru/rd；输入类型须相同。
* 参数：
	* `x`：输入表达式。
	* `y`：第二个输入，与 x 类型匹配。
	* `rounding_mode`：编译期舍入方式："rn" 最近偶数、"rz" 向零、"ru" 向正无穷、"rd" 向负无穷；具体可用组合见功能说明。
* 返回值：同类型结果表达式。
* 使用注意：只使用功能说明列出的 dtype/舍入组合；FP32 sub 不支持 rz/ru/rd，FP64 div/rcp/sqrt/rsqrt 不受支持。IEEE 接口不表示忽略 NaN、无穷、除零或溢出等特殊值。
* 使用示例：
	```Python
	r = T.ieee_add(x, y)
	```

## `T.ieee_sub`

```Python
T.ieee_sub(
    x: PrimExpr,
    y: PrimExpr,
    rounding_mode = 'rn',
) -> PrimExpr
```

* 功能：按指定 IEEE 语义执行减法。FP32 当前只支持 rn；FP64 支持 rn/rz/ru/rd。
* 参数：
	* `x`：输入表达式。
	* `y`：第二个输入，与 x 类型匹配。
	* `rounding_mode`：编译期舍入方式："rn" 最近偶数、"rz" 向零、"ru" 向正无穷、"rd" 向负无穷；具体可用组合见功能说明。
* 返回值：同类型结果表达式。
* 使用注意：只使用功能说明列出的 dtype/舍入组合；FP32 sub 不支持 rz/ru/rd，FP64 div/rcp/sqrt/rsqrt 不受支持。IEEE 接口不表示忽略 NaN、无穷、除零或溢出等特殊值。
* 使用示例：
	```Python
	r = T.ieee_sub(x, y)
	```

## `T.ieee_mul`

```Python
T.ieee_mul(
    x: PrimExpr,
    y: PrimExpr,
    rounding_mode = 'rn',
) -> PrimExpr
```

* 功能：按指定 IEEE 语义执行乘法。支持 FP32/FP64 的 rn/rz/ru/rd；输入类型须相同。
* 参数：
	* `x`：输入表达式。
	* `y`：第二个输入，与 x 类型匹配。
	* `rounding_mode`：编译期舍入方式："rn" 最近偶数、"rz" 向零、"ru" 向正无穷、"rd" 向负无穷；具体可用组合见功能说明。
* 返回值：同类型结果表达式。
* 使用注意：只使用功能说明列出的 dtype/舍入组合；FP32 sub 不支持 rz/ru/rd，FP64 div/rcp/sqrt/rsqrt 不受支持。IEEE 接口不表示忽略 NaN、无穷、除零或溢出等特殊值。
* 使用示例：
	```Python
	r = T.ieee_mul(x, y)
	```

## `T.ieee_fdiv`

```Python
T.ieee_fdiv(
    x: PrimExpr,
    y: PrimExpr,
    rounding_mode = 'rn',
) -> PrimExpr
```

* 功能：按指定 IEEE 语义执行除法。当前支持 FP32 的 rn/rz/ru/rd，不支持 FP64。
* 参数：
	* `x`：输入表达式。
	* `y`：第二个输入，与 x 类型匹配。
	* `rounding_mode`：编译期舍入方式："rn" 最近偶数、"rz" 向零、"ru" 向正无穷、"rd" 向负无穷；具体可用组合见功能说明。
* 返回值：同类型结果表达式。
* 使用注意：只使用功能说明列出的 dtype/舍入组合；FP32 sub 不支持 rz/ru/rd，FP64 div/rcp/sqrt/rsqrt 不受支持。IEEE 接口不表示忽略 NaN、无穷、除零或溢出等特殊值。
* 使用示例：
	```Python
	r = T.ieee_fdiv(x, y)
	```

## `T.ieee_fmaf`

```Python
T.ieee_fmaf(
    x: PrimExpr,
    y: PrimExpr,
    z: PrimExpr,
    rounding_mode = 'rn',
) -> PrimExpr
```

* 功能：按指定 IEEE 语义执行融合乘加。支持 FP32/FP64 的 rn/rz/ru/rd；输入类型须相同。
* 参数：
	* `x`：输入表达式。
	* `y`：第二个输入，与 x 类型匹配。
	* `z`：第三个输入，与 x、y 类型匹配。
	* `rounding_mode`：编译期舍入方式："rn" 最近偶数、"rz" 向零、"ru" 向正无穷、"rd" 向负无穷；具体可用组合见功能说明。
* 返回值：同类型结果表达式。
* 使用注意：只使用功能说明列出的 dtype/舍入组合；FP32 sub 不支持 rz/ru/rd，FP64 div/rcp/sqrt/rsqrt 不受支持。IEEE 接口不表示忽略 NaN、无穷、除零或溢出等特殊值。
* 使用示例：
	```Python
	r = T.ieee_fmaf(x, y, z)
	```

## `T.ieee_frcp`

```Python
T.ieee_frcp(x: PrimExpr, rounding_mode = 'rn') -> PrimExpr
```

* 功能：按指定 IEEE 语义执行倒数。当前支持 FP32 的 rn/rz/ru/rd，不支持 FP64。
* 参数：
	* `x`：输入表达式。
	* `rounding_mode`：编译期舍入方式："rn" 最近偶数、"rz" 向零、"ru" 向正无穷、"rd" 向负无穷；具体可用组合见功能说明。
* 返回值：同类型结果表达式。
* 使用注意：只使用功能说明列出的 dtype/舍入组合；FP32 sub 不支持 rz/ru/rd，FP64 div/rcp/sqrt/rsqrt 不受支持。IEEE 接口不表示忽略 NaN、无穷、除零或溢出等特殊值。
* 使用示例：
	```Python
	r = T.ieee_frcp(x)
	```

## `T.ieee_fsqrt`

```Python
T.ieee_fsqrt(x: PrimExpr, rounding_mode = 'rn') -> PrimExpr
```

* 功能：按指定 IEEE 语义执行平方根。当前支持 FP32 的 rn/rz/ru/rd，不支持 FP64。
* 参数：
	* `x`：输入表达式。
	* `rounding_mode`：编译期舍入方式："rn" 最近偶数、"rz" 向零、"ru" 向正无穷、"rd" 向负无穷；具体可用组合见功能说明。
* 返回值：同类型结果表达式。
* 使用注意：只使用功能说明列出的 dtype/舍入组合；FP32 sub 不支持 rz/ru/rd，FP64 div/rcp/sqrt/rsqrt 不受支持。IEEE 接口不表示忽略 NaN、无穷、除零或溢出等特殊值。
* 使用示例：
	```Python
	r = T.ieee_fsqrt(x)
	```

## `T.ieee_frsqrt`

```Python
T.ieee_frsqrt(x: PrimExpr) -> PrimExpr
```

* 功能：按指定 IEEE 语义执行平方根倒数。当前只支持 FP32，接口不接受 rounding_mode。
* 参数：
	* `x`：输入表达式。
* 返回值：同类型结果表达式。
* 使用注意：只使用功能说明列出的 dtype/舍入组合；FP32 sub 不支持 rz/ru/rd，FP64 div/rcp/sqrt/rsqrt 不受支持。IEEE 接口不表示忽略 NaN、无穷、除零或溢出等特殊值。
* 使用示例：
	```Python
	r = T.ieee_frsqrt(x)
	```

## `T.fast_div`

```Python
T.fast_div(dividend: PrimExpr, divisor: PrimExpr) -> PrimExpr
```

* 功能：计算整数 floor 除法的商；当前只支持 int32 标量，被除数须非负，除数须为正。
* 参数：
	* `dividend`：非负 int32 标量被除数。
	* `divisor`：正 int32 标量除数。
* 返回值：商的整数表达式。
* 使用注意：当前仅支持 int32 标量，且被除数非负、除数为正；不能用它处理任意带符号除法。需要负数 floor/trunc 语义时使用对应公共整数接口。
* 使用示例：
	```Python
	result = T.fast_div(T.int32(17), T.int32(5))
	# 结果为 3；注意元素类型与返回值的单位。
	```

## `T.fast_mod`

```Python
T.fast_mod(dividend: PrimExpr, divisor: PrimExpr) -> PrimExpr
```

* 功能：计算整数 floor 除法的余数；当前只支持 int32 标量，被除数须非负，除数须为正。
* 参数：
	* `dividend`：非负 int32 标量被除数。
	* `divisor`：正 int32 标量除数。
* 返回值：余数的整数表达式。
* 使用注意：当前仅支持 int32 标量，且被除数非负、除数为正；不能用它处理任意带符号除法。需要负数 floor/trunc 语义时使用对应公共整数接口。
* 使用示例：
	```Python
	result = T.fast_mod(T.int32(17), T.int32(5))
	# 结果为 2；注意元素类型与返回值的单位。
	```

## `T.fast_divmod`

```Python
T.fast_divmod(dividend: PrimExpr, divisor: PrimExpr) -> tuple[PrimExpr, PrimExpr]
```

* 功能：计算整数 floor 除法的商和余数；当前只支持 int32 标量，被除数须非负，除数须为正。
* 参数：
	* `dividend`：非负 int32 标量被除数。
	* `divisor`：正 int32 标量除数。
* 返回值：二元组 (商, 余数)。
* 使用注意：当前仅支持 int32 标量，且被除数非负、除数为正；不能用它处理任意带符号除法。需要负数 floor/trunc 语义时使用对应公共整数接口。
* 使用示例：
	```Python
	result = T.fast_divmod(T.int32(17), T.int32(5))
	# 结果为 (3,2)；注意元素类型与返回值的单位。
	```

## `T.mulhi`

```Python
T.mulhi(a: PrimExpr, b: PrimExpr) -> PrimExpr
```

* 功能：计算 uint32×uint32 乘积的高 32 位。
* 参数：
	* `a`：第一个 uint32 标量。
	* `b`：第二个 uint32 标量。
* 返回值：uint32 表达式。
* 使用注意：两个输入须为 uint32 标量；返回乘积高半部，不是饱和乘法，也不包含低 32 位。
* 使用示例：
	```Python
	result = T.mulhi(T.uint32(0xFFFFFFFF), T.uint32(2))
	# 结果为 1；注意元素类型与返回值的单位。
	```

## `T.clamp`

```Python
T.clamp(
    dst: PrimExpr,
    min_val: PrimExpr,
    max_val: PrimExpr,
) -> PrimExpr
```

* 功能：把输入限制在闭区间内；输入或边界为 NaN 时传播 NaN。边界逆序时返回 max_val，NaN 规则优先。
* 参数：
	* `dst`：待限制的浮点输入。
	* `min_val`：区间下界。
	* `max_val`：区间上界。
* 返回值：限制后的同类型表达式。
* 使用注意：输入及任一边界的 NaN 都传播；min_val>max_val 时返回 max_val（NaN 规则优先），不能把逆序边界当作自动交换。
* 使用示例：
	```Python
	y = T.clamp(x, T.float32(0), T.float32(1))
	```

## `T.min`

```Python
T.min(a: PrimExpr, b: PrimExpr) -> PrimExpr
```

* 功能：逐元素取两个输入的最小值；与 packed min2/max2 的 NaN 行为不可直接视为等价。
* 参数：
	* `a`：第一输入。
	* `b`：第二输入，与 a 类型兼容。
* 返回值：极值表达式。
* 使用注意：普通浮点极值与 packed min2/max2 的 NaN 语义可能不同，不应自动作等价替换；明确需要 NaN 传播的归约使用相应 nan_propagate 选项。
* 使用示例：
	```Python
	r = T.min(x, y)
	```

## `T.max`

```Python
T.max(a: PrimExpr, b: PrimExpr) -> PrimExpr
```

* 功能：逐元素取两个输入的最大值；与 packed min2/max2 的 NaN 行为不可直接视为等价。
* 参数：
	* `a`：第一输入。
	* `b`：第二输入，与 a 类型兼容。
* 返回值：极值表达式。
* 使用注意：普通浮点极值与 packed min2/max2 的 NaN 语义可能不同，不应自动作等价替换；明确需要 NaN 传播的归约使用相应 nan_propagate 选项。
* 使用示例：
	```Python
	r = T.max(x, y)
	```

## `T.ceildiv`

```Python
T.ceildiv(
    lhs,
    rhs,
    span = None,
)
```

* 功能：计算整数向上取整除法，常用于网格大小。
* 参数：
	* `lhs`：被除数。
	* `rhs`：非零除数；网格计算通常使用正值。
	* `span`：可选源码位置信息，通常省略。
* 返回值：整数结果表达式。
* 使用注意：计算时 rhs 非零，做网格或分块大小时通常使用非负 lhs 与正 rhs；它不保护最后一个 tile 的越界访问。
* 使用示例：
	```Python
	blocks = T.ceildiv(N, 128)
	```

## `T.floor`

```Python
T.floor(x: PrimExprWithOp, span = None)
```

* 功能：逐元素计算向负无穷取整。
* 参数：
	* `x`：浮点输入表达式。
	* `span`：可选源码位置信息，通常省略。
* 返回值：相应的浮点结果表达式。
* 使用注意：返回浮点整值，转换为整数类型需要另外 cast；不能把它与向零截断混用。
* 使用示例：
	```Python
	x = T.float32(-1.5)
	y = T.floor(x)  # -2.0
	```

## `T.ceil`

```Python
T.ceil(x, span = None)
```

* 功能：逐元素计算向正无穷取整。
* 参数：
	* `x`：浮点输入表达式。
	* `span`：可选源码位置信息，通常省略。
* 返回值：相应的浮点结果表达式。
* 使用注意：返回浮点整值；整数网格划分通常直接使用 ceildiv。
* 使用示例：
	```Python
	x = T.float32(-1.5)
	y = T.ceil(x)  # -1.0
	```

## `T.trunc`

```Python
T.trunc(x, span = None)
```

* 功能：逐元素计算向零截断。
* 参数：
	* `x`：浮点输入表达式。
	* `span`：可选源码位置信息，通常省略。
* 返回值：相应的浮点结果表达式。
* 使用注意：负输入的结果与 floor 不同，例如 -1.8 得 -1.0。
* 使用示例：
	```Python
	x = T.float32(-1.5)
	y = T.trunc(x)  # -1.0
	```

## `T.round`

```Python
T.round(
    x,
    rounding_mode = 'ties-to-even',
    span = None,
)
```

* 功能：逐元素计算按指定规则舍入为整值。
* 参数：
	* `x`：浮点输入表达式。
	* `rounding_mode`："ties-to-even" 或 "ties-away-from-zero"，默认前者。
	* `span`：可选源码位置信息，通常省略。
* 返回值：相应的浮点结果表达式。
* 使用注意：支持 ties-to-even 与 ties-away-from-zero；默认是最近偶数，正负半整数都受该规则影响。
* 使用示例：
	```Python
	x = T.float32(-1.5)
	y = T.round(x)  # -2.0
	```

## `T.tanh`

```Python
T.tanh(x)
```

* 功能：逐元素计算双曲正切。
* 参数：
	* `x`：浮点输入表达式。
* 返回值：相应的浮点结果表达式。
* 使用注意：输出在 [-1, 1] 内；大幅值输入可能饱和到边界，不能按反函数恢复输入。
* 使用示例：
	```Python
	x = T.float32(-1.5)
	y = T.tanh(x)
	```

## `T.sigmoid`

```Python
T.sigmoid(x)
```

* 功能：逐元素计算sigmoid，即 1/(1+exp(-x))。
* 参数：
	* `x`：浮点输入表达式。
* 返回值：相应的浮点结果表达式。
* 使用注意：浮点输入与输出精度由表达式类型决定，大幅值输入可能舍入为 0 或 1。
* 使用示例：
	```Python
	x = T.float32(-1.5)
	y = T.sigmoid(x)
	```

## `T.erf`

```Python
T.erf(x)
```

* 功能：逐元素计算误差函数。
* 参数：
	* `x`：浮点输入表达式。
* 返回值：相应的浮点结果表达式。
* 使用注意：使用浮点输入，不能假定低精度与 FP32 结果逐位相同。
* 使用示例：
	```Python
	x = T.float32(-1.5)
	y = T.erf(x)
	```

## `T.pow`

```Python
T.pow(
    x,
    y,
    span = None,
)
```

* 功能：逐元素计算 x 的 y 次幂。
* 参数：
	* `x`：底数表达式。
	* `y`：指数表达式。
	* `span`：可选源码位置信息，通常省略。
* 返回值：幂结果表达式。
* 使用注意：负底数的非整数次幂、零的负次幂等有特殊值语义；不要把一般 pow 与固定次数的整数乘法当作逐位相同的操作。
* 使用示例：
	```Python
	x = T.float32(2.0)
	y = T.pow(x, T.float32(3.0))  # 8.0
	```

## `T.infinity`

```Python
T.infinity(dtype: str, span: Span | None = None) -> Any
```

* 功能：构造正无穷常量。
* 参数：
	* `dtype`：目标类型；infinity 使用浮点类型。
	* `span`：可选源码位置信息，通常省略。
* 返回值：指定类型的常量表达式。
* 使用注意：不表示 NaN，也不等于最大有限数；最大值归约的初值可用 -T.infinity(dtype)。
* 使用示例：
	```Python
	limit = T.infinity("float32")
	```

## `T.min_value`

```Python
T.min_value(dtype, span = None)
```

* 功能：构造类型的最小表示值常量。
* 参数：
	* `dtype`：目标类型；infinity 使用浮点类型。
	* `span`：可选源码位置信息，通常省略。
* 返回值：指定类型的常量表达式。
* 使用注意：极值归约的浮点初值应按目的选择正/负无穷；min_value 的最小有限值并不等于负无穷。
* 使用示例：
	```Python
	limit = T.min_value("float32")
	```

## `T.max_value`

```Python
T.max_value(dtype: str, span: Span | None = None) -> Any
```

* 功能：构造类型的最大表示值常量。
* 参数：
	* `dtype`：目标类型；infinity 使用浮点类型。
	* `span`：可选源码位置信息，通常省略。
* 返回值：指定类型的常量表达式。
* 使用注意：极值归约的浮点初值应按目的选择正/负无穷；min_value 的最小有限值并不等于负无穷。
* 使用示例：
	```Python
	limit = T.max_value("float32")
	```

## `T.floordiv`

```Python
T.floordiv(
    a,
    b,
    span = None,
)
```

* 功能：计算向负无穷取整的整数商。
* 参数：
	* `a`：整数被除数。
	* `b`：非零整数除数。
	* `span`：可选源码位置信息，通常省略。
* 返回值：整数结果表达式。
* 使用注意：除数不能为零；有符号最小值除以 -1 可能溢出。floor 与 trunc 两套商余规则不得交叉配对。
* 使用示例：
	```Python
	a, b = T.int32(-7), T.int32(3)
	r = T.floordiv(a, b)  # -3
	```

## `T.floormod`

```Python
T.floormod(
    a,
    b,
    span = None,
)
```

* 功能：计算与 floor 商配对的整数余数。
* 参数：
	* `a`：整数被除数。
	* `b`：非零整数除数。
	* `span`：可选源码位置信息，通常省略。
* 返回值：整数结果表达式。
* 使用注意：除数不能为零；有符号最小值除以 -1 可能溢出。floor 与 trunc 两套商余规则不得交叉配对。
* 使用示例：
	```Python
	a, b = T.int32(-7), T.int32(3)
	r = T.floormod(a, b)  # 2
	```

## `T.truncdiv`

```Python
T.truncdiv(
    a,
    b,
    span = None,
)
```

* 功能：计算向零截断的整数商。
* 参数：
	* `a`：整数被除数。
	* `b`：非零整数除数。
	* `span`：可选源码位置信息，通常省略。
* 返回值：整数结果表达式。
* 使用注意：除数不能为零；有符号最小值除以 -1 可能溢出。floor 与 trunc 两套商余规则不得交叉配对。
* 使用示例：
	```Python
	a, b = T.int32(-7), T.int32(3)
	r = T.truncdiv(a, b)  # -2
	```

## `T.truncmod`

```Python
T.truncmod(
    a,
    b,
    span = None,
)
```

* 功能：计算与截断商配对的整数余数。
* 参数：
	* `a`：整数被除数。
	* `b`：非零整数除数。
	* `span`：可选源码位置信息，通常省略。
* 返回值：整数结果表达式。
* 使用注意：除数不能为零；有符号最小值除以 -1 可能溢出。floor 与 trunc 两套商余规则不得交叉配对。
* 使用示例：
	```Python
	a, b = T.int32(-7), T.int32(3)
	r = T.truncmod(a, b)  # -1
	```

## `T.fmod`

```Python
T.fmod(x, y)
```

* 功能：计算浮点截断余数 x-trunc(x/y)*y。
* 参数：
	* `x`：浮点被除数。
	* `y`：浮点除数。
* 返回值：浮点余数表达式。
* 使用注意：与 floormod 的符号约定不同；零除数、无穷值与 NaN 使用浮点特殊值规则。
* 使用示例：
	```Python
	r = T.fmod(T.float32(-7), T.float32(3))  # -1.0
	```

## `T.fabs`

```Python
T.fabs(x, span = None)
```

* 功能：逐元素浮点绝对值。
* 参数：
	* `x`：输入表达式；位操作使用匹配位宽的整数。
	* `span`：可选源码位置信息，通常省略。
* 返回值：对应的结果表达式。
* 使用注意：该接口用于浮点绝对值；有符号整数的最小值问题应按整数 abs 的范围处理。
* 使用示例：
	```Python
	r = T.fabs(T.float32(-2.5))
	# 本例结果为 2.5。
	```

## `T.sinh`

```Python
T.sinh(x)
```

* 功能：逐元素双曲正弦。
* 参数：
	* `x`：输入表达式；位操作使用匹配位宽的整数。
* 返回值：对应的结果表达式。
* 使用注意：大幅值输入可能上溢，不能假定所有有限输入都有有限输出。
* 使用示例：
	```Python
	r = T.sinh(T.float32(0))
	# 本例结果为 0.0。
	```

## `T.cosh`

```Python
T.cosh(x)
```

* 功能：逐元素双曲余弦。
* 参数：
	* `x`：输入表达式；位操作使用匹配位宽的整数。
* 返回值：对应的结果表达式。
* 使用注意：大幅值输入可能上溢；结果通常不小于 1，NaN 等特殊值除外。
* 使用示例：
	```Python
	r = T.cosh(T.float32(0))
	# 本例结果为 1.0。
	```

## `T.atan`

```Python
T.atan(x)
```

* 功能：逐元素反正切。
* 参数：
	* `x`：输入表达式；位操作使用匹配位宽的整数。
* 返回值：对应的结果表达式。
* 使用注意：返回角度单位为弧度，不是度。
* 使用示例：
	```Python
	r = T.atan(T.float32(0))
	# 本例结果为 0.0。
	```

## `T.nearbyint`

```Python
T.nearbyint(x, span = None)
```

* 功能：逐元素取最近浮点整值。
* 参数：
	* `x`：输入表达式；位操作使用匹配位宽的整数。
	* `span`：可选源码位置信息，通常省略。
* 返回值：对应的结果表达式。
* 使用注意：结果仍为浮点；不要把 nearbyint 与 round 的半整数规则混为一个接口。
* 使用示例：
	```Python
	r = T.nearbyint(T.float32(1.5))
	# 本例结果为 2.0。
	```

## `T.clz`

```Python
T.clz(x)
```

* 功能：逐元素计算前导零位数。
* 参数：
	* `x`：输入表达式；位操作使用匹配位宽的整数。
* 返回值：对应的结果表达式。
* 使用注意：零输入的定义和位宽依赖接口约定，不能据 32-bit 示例推断其他输入位宽；位数不等于 1-based 的 ffs 位置。
* 使用示例：
	```Python
	r = T.clz(T.uint32(8))
	# 本例结果为 28。
	```

## `T.popcount`

```Python
T.popcount(x)
```

* 功能：逐元素计算置位数。
* 参数：
	* `x`：输入表达式；位操作使用匹配位宽的整数。
* 返回值：对应的结果表达式。
* 使用注意：输入应为整数位模式；计数的是置位的数量，不是最高或最低置位的位置。
* 使用示例：
	```Python
	r = T.popcount(T.uint32(0b101100))
	# 本例结果为 3。
	```

## `T.bitwise_and`

```Python
T.bitwise_and(
    x,
    y,
    span = None,
)
```

* 功能：执行按位运算 a & b，不改变输入的整数位宽。
* 参数：
	* `x`：整数输入。
	* `y`：第二个整数输入；对 shift 接口是移位位数。
	* `span`：可选源码位置信息，通常省略。
* 返回值：整数结果表达式。
* 使用注意：整数类型与位宽须一致；按位布尔组合不等于短路逻辑判断。需要原子更新内存时使用对应 atomic 接口。
* 使用示例：
	```Python
	r = T.bitwise_and(T.uint32(6), T.uint32(1))
	# 对位模式运算，不是浮点数值运算。
	```

## `T.bitwise_or`

```Python
T.bitwise_or(
    x,
    y,
    span = None,
)
```

* 功能：执行按位运算 a | b，不改变输入的整数位宽。
* 参数：
	* `x`：整数输入。
	* `y`：第二个整数输入；对 shift 接口是移位位数。
	* `span`：可选源码位置信息，通常省略。
* 返回值：整数结果表达式。
* 使用注意：整数类型与位宽须一致；按位布尔组合不等于短路逻辑判断。需要原子更新内存时使用对应 atomic 接口。
* 使用示例：
	```Python
	r = T.bitwise_or(T.uint32(6), T.uint32(1))
	# 对位模式运算，不是浮点数值运算。
	```

## `T.bitwise_xor`

```Python
T.bitwise_xor(
    x,
    y,
    span = None,
)
```

* 功能：执行按位运算 a ^ b，不改变输入的整数位宽。
* 参数：
	* `x`：整数输入。
	* `y`：第二个整数输入；对 shift 接口是移位位数。
	* `span`：可选源码位置信息，通常省略。
* 返回值：整数结果表达式。
* 使用注意：整数类型与位宽须一致；按位布尔组合不等于短路逻辑判断。需要原子更新内存时使用对应 atomic 接口。
* 使用示例：
	```Python
	r = T.bitwise_xor(T.uint32(6), T.uint32(1))
	# 对位模式运算，不是浮点数值运算。
	```

## `T.bitwise_not`

```Python
T.bitwise_not(x, span = None)
```

* 功能：执行按位运算 ~a，不改变输入的整数位宽。
* 参数：
	* `x`：整数输入。
	* `span`：可选源码位置信息，通常省略。
* 返回值：整数结果表达式。
* 使用注意：整数类型与位宽须一致；按位布尔组合不等于短路逻辑判断。需要原子更新内存时使用对应 atomic 接口。
* 使用示例：
	```Python
	r = T.bitwise_not(T.uint32(6))
	# 对位模式运算，不是浮点数值运算。
	```

## `T.shift_left`

```Python
T.shift_left(
    x,
    y,
    span = None,
)
```

* 功能：执行按位运算 a << b，不改变输入的整数位宽。
* 参数：
	* `x`：整数输入。
	* `y`：第二个整数输入；对 shift 接口是移位位数。
	* `span`：可选源码位置信息，通常省略。
* 返回值：整数结果表达式。
* 使用注意：移位位数须非负且小于整数位宽；有符号右移与无符号右移含义不同。不要通过浮点到整数数值转换冒充原始位模式，位模式转换使用 reinterpret。
* 使用示例：
	```Python
	r = T.shift_left(T.uint32(6), T.uint32(1))
	# 对位模式运算，不是浮点数值运算。
	```

## `T.shift_right`

```Python
T.shift_right(
    x,
    y,
    span = None,
)
```

* 功能：执行按位运算 a >> b，不改变输入的整数位宽。
* 参数：
	* `x`：整数输入。
	* `y`：第二个整数输入；对 shift 接口是移位位数。
	* `span`：可选源码位置信息，通常省略。
* 返回值：整数结果表达式。
* 使用注意：移位位数须非负且小于整数位宽；有符号右移与无符号右移含义不同。不要通过浮点到整数数值转换冒充原始位模式，位模式转换使用 reinterpret。
* 使用示例：
	```Python
	r = T.shift_right(T.uint32(6), T.uint32(1))
	# 对位模式运算，不是浮点数值运算。
	```

## `tilelang.next_power_of_2`

```Python
tilelang.next_power_of_2(x: int) -> int
```

* 功能：计算不小于正整数的最小 2 的幂
* 参数：host Python 整数；x 应为正，除法 b 应为正。
* 返回值：Python int。
* 使用注意：与设备表达式 T.ceildiv 不同，用于 host 侧计算 tile 数和配置。
* 使用示例：
	```Python
	assert tilelang.next_power_of_2(129) == 256
	```

## `tilelang.cdiv`

```Python
tilelang.cdiv(a: int, b: int) -> int
```

* 功能：计算 host 整数的向上整除
* 参数：host Python 整数；x 应为正，除法 b 应为正。
* 返回值：Python int。
* 使用注意：与设备表达式 T.ceildiv 不同，用于 host 侧计算 tile 数和配置。
* 使用示例：
	```Python
	assert tilelang.cdiv(129, 128) == 2
	```
