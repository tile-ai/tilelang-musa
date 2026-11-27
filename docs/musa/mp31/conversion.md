# 类型转换

## `T.fp8_to_fp16`

```Python
T.fp8_to_fp16(packed, src_format = 'e4m3')
```

* 功能：将 uint32 中的 4 个 FP8 字节按低位到高位顺序转换为 FP16x4。
* 参数：
	* `packed`：含 4 个 FP8 原始字节的 uint32 标量。
	* `src_format`："e4m3" 或 "e5m2"，默认 "e4m3"。
* 返回值：float16x4 表达式。
* 使用注意：输入是装有 4 个 FP8 原始字节的 uint32，不是 FP32 数值；最低字节对应结果 lane 0，src_format 必须与原始编码一致。
* 使用示例：
	```Python
	@T.prim_func
	def unpack(A: T.Tensor((32,), "uint32"),
	           B: T.Tensor((128,), "float16")):
	    with T.Kernel(1, threads=32):
	        tx = T.get_thread_binding()
	        values = T.fp8_to_fp16(A[tx], src_format="e4m3")
	        B[T.Ramp(tx * 4, 1, 4)] = values
	# A[tx] 的最低字节对应 B[tx*4]，最高字节对应 B[tx*4+3]。
	# 若四个字节都为 E4M3 的 1.0 编码，则这四个输出均为 1.0。
	```
