# 外部函数与内核编译选项

## `T.import_source`

```Python
T.import_source(source: str | None = None)
```

* 功能：为内核提供自定义设备函数的源码声明或定义。
* 参数：
	* `source`：要引入的源字符串；None 不添加内容。
* 返回值：源码导入注解或 None。
* 使用注意：在有效的 Kernel/块作用域中使用。只声明源码依赖，不会执行其中函数；符号、类型和设备可调用性必须与后续调用匹配，不应在此定义影响已有头文件的配置宏。
* 使用示例：
	```Python
	@T.prim_func
	def custom_scale(A: T.Tensor((128,), "float32"),
	                 B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        T.import_source("__device__ float twice(float x) { return 2.0f * x; }")
	        for i in T.Parallel(128):
	            B[i] = T.call_pure_extern("float32", "twice", A[i])
	# B[i]=2*A[i]；twice 没有读写额外存储，才可声明为 pure。
	```

## `T.call_extern`

```Python
T.call_extern(
    dtype,
    func_name,
    *args,
    span = None,
)
```

* 功能：构造设备外部函数调用。可用于有副作用的设备函数。
* 参数：
	* `dtype`：返回类型；无返回值使用 "void"。
	* `func_name`：可在设备代码中调用的函数名。
	* `args`：按外部函数签名排列的实参。
	* `span`：可选源码位置信息，通常省略。
* 返回值：指定返回类型的调用表达式。
* 使用注意：不是通用 host 函数调用，也不自动等待或划分线程；传指针时须提供正确读写范围，并由调用者安排并发访问。
* 使用示例：
	```Python
	@T.prim_func
	def custom_store(A: T.Tensor((128,), "float32"),
	                 B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        T.import_source("__device__ void store_value(float* p, float x) { *p = x; }")
	        tx = T.get_thread_binding()
	        T.call_extern("void", "store_value",
	                      T.access_ptr(B[tx], "w", extent=1), A[tx])
	# 每个线程写入独立元素，B=A。store_value 有写副作用，不能声明为 pure。
	```

## `T.call_pure_extern`

```Python
T.call_pure_extern(
    dtype,
    func_name,
    *args,
    span = None,
)
```

* 功能：构造设备外部函数调用。该调用承诺无可观察副作用。
* 参数：
	* `dtype`：返回类型；无返回值使用 "void"。
	* `func_name`：可在设备代码中调用的函数名。
	* `args`：按外部函数签名排列的实参。
	* `span`：可选源码位置信息，通常省略。
* 返回值：指定返回类型的调用表达式。
* 使用注意：有写内存、原子、同步或其他副作用的函数不能使用 pure 形式，否则调用可能被消除或重排。
* 使用示例：
	```Python
	@T.prim_func
	def custom_scale(A: T.Tensor((128,), "float32"),
	                 B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        T.import_source("__device__ float twice(float x) { return 2.0f * x; }")
	        for i in T.Parallel(128):
	            B[i] = T.call_pure_extern("float32", "twice", A[i])
	# B[i]=2*A[i]；twice 没有读写额外存储，才可声明为 pure。
	```

## `T.call_intrin`

```Python
T.call_intrin(
    dtype,
    func_name,
    *args,
    annotations = None,
    span = None,
)
```

* 功能：构造指定已注册内在操作的调用。
* 参数：
	* `dtype`：返回表达式类型。
	* `func_name`：已注册且具有当前后端实现的 Op；公共 tirx 名称可用字符串，tl/MUSA 操作使用 tilelang.tvm.ir.Op.get(name)。
	* `args`：该操作定义要求的参数。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
	* `span`：可选源码位置信息，通常省略。
* 返回值：内在操作调用表达式。
* 使用注意：导出了 call_intrin 不代表任意操作名都支持 MUSA。优先使用对应的公开 T. 接口；返回类型和参数必须严格符合所选操作的约定。
* 使用示例：
	```Python
	@T.prim_func
	def intrinsic_add(A: T.Tensor((64,), "float32"),
	                  B: T.Tensor((64,), "float32"),
	                  C: T.Tensor((64,), "float32")):
	    with T.Kernel(1, threads=32):
	        indices = T.Ramp(T.get_thread_binding()*2, 1, 2)
	        C[indices] = T.call_intrin("float32x2", tilelang.tvm.ir.Op.get("tl.add2"), A[indices], B[indices])
	# 本例 C=A+B；通常直接写 T.add2 更清楚。
	# 只有已注册且当前后端支持的 intrinsic 才能这样调用。
	```

## `T.annotate_compile_flags`

```Python
T.annotate_compile_flags(flags: list[str] | str) -> None
```

* 功能：在内核定义内附加设备编译选项。
* 参数：
	* `flags`：单个选项字符串或选项列表。
* 返回值：None；为当前函数保存编译选项。
* 使用注意：只能在内核构造上下文中使用。选项须被实际设备编译器支持；它不是运行时开关，也不应在此改变目标架构或依赖其他后端的专用选项。
* 使用示例：
	```Python
	@T.prim_func
	def kernel(A: T.Tensor((128,), "float32")):
	    T.annotate_compile_flags(["-O2"])
	    with T.Kernel(1, threads=128):
	        T.fill(A, 1.0)
	```

## `T.annotate_pass_configs`

```Python
T.annotate_pass_configs(configs: dict[str, Any]) -> None
```

* 功能：在内核定义内指定编译 pass 配置。
* 参数：
	* `configs`：配置名称到配置值的字典。
* 返回值：None；为当前函数保存 pass 配置。
* 使用注意：外部编译调用传入的同名配置优先。关闭自动存储同步后，所有依赖线程同步或异步等待的代码必须由用户正确安排。
* 使用示例：
	```Python
	@T.prim_func
	def kernel(A: T.Tensor((128,), "float32")):
	    T.annotate_pass_configs({"tl.disable_thread_storage_sync": True})
	    with T.Kernel(1, threads=128):
	        T.fill(A, 1.0)
	```
