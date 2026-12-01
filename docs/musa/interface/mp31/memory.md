# 直接访存与缓存提示

这些接口按当前执行线程访问物理内存，不自动把逻辑区域分配给线程。地址、范围、对齐和线程所有权由调用者保证。

## `T.lsu_ld_cache_hint`

```Python
T.lsu_ld_cache_hint(
    src: BufferLoad,
    inner_persistence: str | int = 4,
    outer_persistence: str | int = 2,
    chrnt: str | int = 0,
    l2: str | int = 0,
    is_volatile: bool = False,
    *,
    pred: PrimExpr = None,
) -> PrimExpr
```

* 功能：按显式 LSU 策略从 global 读取；支持字节可寻址的整数及浮点类型。指针与向量宽度须满足对齐条件，条件为假时返回零。
* 参数：
	* `src`：global 标量或向量 BufferLoad。
	* `inner_persistence`：内部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3、"no_override"=4、"last_use"=5。
	* `outer_persistence`：外部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3。
	* `chrnt`：一致性范围："mcu"/"l1"=0，"slc"/"l2_l3"=1。
	* `l2`：L2 分配策略："new_alloc"/"new"=0，"bypass"=1。
	* `is_volatile`：是否使用 volatile 访问；不等于线程同步或内存屏障。
	* `pred`：可选执行条件；load 条件为假时返回零，store 条件为假时不写入。
* 返回值：与 src 同类型的读取结果。
* 使用注意：仅用于 global 的合法标量/向量访存，缓存策略不会修正错误地址或建立线程同步。pred 为假时 load 返回零、store 不写入；读写接口的 chrnt/l2 默认值不同。
* 使用示例：
	```Python
	@T.prim_func
	def cache_copy(A: T.Tensor((128,), "float32"),
	               B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        value = T.lsu_ld_cache_hint(A[tx], inner_persistence="last_use",
	                                   outer_persistence="cache_normal")
	        T.lsu_st_cache_hint(B[tx], value, chrnt="slc", l2="bypass")
	# 每个线程搬运一个 FP32。缓存提示不改变 B=A 的数值语义。
	```

## `T.lsu_st_cache_hint`

```Python
T.lsu_st_cache_hint(
    dst: BufferLoad,
    value: PrimExpr,
    inner_persistence: str | int = 4,
    outer_persistence: str | int = 2,
    chrnt: str | int = 1,
    l2: str | int = 1,
    *,
    pred: PrimExpr = None,
) -> None
```

* 功能：按显式 LSU 策略写入 global；条件为假时不写入。
* 参数：
	* `dst`：global 标量或向量写入位置。
	* `value`：与目标同类型的表达式。
	* `inner_persistence`：内部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3、"no_override"=4、"last_use"=5。
	* `outer_persistence`：外部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3。
	* `chrnt`：一致性范围："mcu"/"l1"=0，"slc"/"l2_l3"=1。
	* `l2`：L2 分配策略："new_alloc"/"new"=0，"bypass"=1。
	* `pred`：可选执行条件；load 条件为假时返回零，store 条件为假时不写入。
* 返回值：None；执行写入。
* 使用注意：仅用于 global 的合法标量/向量访存，缓存策略不会修正错误地址或建立线程同步。pred 为假时 load 返回零、store 不写入；读写接口的 chrnt/l2 默认值不同。
* 使用示例：
	```Python
	@T.prim_func
	def cache_copy(A: T.Tensor((128,), "float32"),
	               B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        value = T.lsu_ld_cache_hint(A[tx], inner_persistence="last_use",
	                                   outer_persistence="cache_normal")
	        T.lsu_st_cache_hint(B[tx], value, chrnt="slc", l2="bypass")
	# 每个线程搬运一个 FP32。缓存提示不改变 B=A 的数值语义。
	```
