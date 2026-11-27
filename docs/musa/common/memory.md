# 直接访存与缓存提示

这些接口按当前执行线程访问物理内存，不自动把逻辑区域分配给线程。地址、范围、对齐和线程所有权由调用者保证。

## `T.memcpy`

```Python
T.memcpy(
    dst_ptr: PrimExpr,
    src_ptr: PrimExpr,
    nbytes: int | PrimExpr,
) -> PrimExpr
```

* 功能：逐线程按原始字节复制不重叠的连续范围；不进行数值转换，不提供异步等待或线程同步。
* 参数：
	* `dst_ptr`：目标可写指针，建议用 access_ptr 标明元素访问范围。
	* `src_ptr`：源可读指针。
	* `nbytes`：非负复制字节数；access_ptr 的 extent 仍以元素为单位。
* 返回值：内存复制操作表达式。
* 使用注意：nbytes 按字节计，access_ptr 范围按元素计；源目标不可重叠。每个线程执行自己的复制，不会自动划分区域或为后续跨线程读取同步。
* 使用示例：
	```Python
	src = T.alloc_local((4,), "float32")
	dst = T.alloc_local((4,), "float32")
	for i in T.unroll(4):
	    src[i] = T.float32(i + 1)
	T.memcpy(T.access_ptr(dst, "w", extent=4),
	         T.access_ptr(src, "r", extent=4), 16)
	# extent=4 个 FP32，而 nbytes=16 字节；每个线程复制自己的私有数组。
	```

## `T.load_volatile`

```Python
T.load_volatile(src: BufferLoad) -> PrimExpr
```

* 功能：对 global/shared 执行一次 volatile 标量读取；避免将该读取当作普通可缓存表达式，但不建立线程会合、发布或等待关系。
* 参数：
	* `src`：8/16/32/64-bit 的 global/shared 标量 BufferLoad。
* 返回值：与源元素同类型的表达式。
* 使用注意：volatile 只约束这次访问，不是 acquire、fence 或线程会合。轮询必须另有正确的发布与前向进展协议。
* 使用示例：
	```Python
	flag = T.load_volatile(signal[0])
	```

## `T.ldg32`

```Python
T.ldg32(
    src: Buffer | BufferLoad | BufferRegion,
    pred: PrimExpr = None,
    *,
    inner_persistence: str | int | None = None,
    outer_persistence: str | int | None = None,
    chrnt: str | int | None = None,
    l2: str | int | None = None,
    is_volatile: bool = False,
) -> PrimExpr
```

* 功能：每线程固定宽度 global 读取，宽度单位为 bit。未传缓存提示时使用普通访问；显式缓存提示为 MP31 能力。
* 参数：
	* `src`：global 起始元素或区域；访问宽度为 32 bit，地址按 4 字节对齐。
	* `pred`：可选执行条件；load 条件为假时返回零，store 条件为假时不写入。
	* `inner_persistence`：内部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3、"no_override"=4、"last_use"=5。
	* `outer_persistence`：外部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3。
	* `chrnt`：一致性范围："mcu"/"l1"=0，"slc"/"l2_l3"=1。
	* `l2`：L2 分配策略："new_alloc"/"new"=0，"bypass"=1。
	* `is_volatile`：是否使用 volatile 访问；不等于线程同步或内存屏障。
* 返回值：读取的标量或向量表达式。
* 使用注意：32 是 bit 数而非元素数，地址按 4 字节对齐，并保证全部传输范围有效。load 的 pred 为假返回零，store 为假不写入；缓存提示仅在 MP31 支持，不提供同步语义。
* 使用示例：
	```Python
	@T.prim_func
	def raw_copy(A: T.Tensor((128,), "float32"),
	             B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        value = T.ldg32(A[tx * 1])
	        T.stg32(B[tx * 1], value)
	# 每线程搬运 4 字节，即 1 个 FP32；输入输出起点满足对齐要求。
	```

## `T.stg32`

```Python
T.stg32(
    dst: Buffer | BufferLoad | BufferRegion,
    value: PrimExpr,
    pred: PrimExpr = None,
    *,
    inner_persistence: str | int | None = None,
    outer_persistence: str | int | None = None,
    chrnt: str | int | None = None,
    l2: str | int | None = None,
) -> None
```

* 功能：每线程固定宽度 global 写入，宽度单位为 bit。未传缓存提示时使用普通访问；显式缓存提示为 MP31 能力。
* 参数：
	* `dst`：global 写入起点；地址按 4 字节对齐。
	* `value`：总位宽为 32 bit 的写入表达式，元素类型与目标对应。
	* `pred`：可选执行条件；load 条件为假时返回零，store 条件为假时不写入。
	* `inner_persistence`：内部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3、"no_override"=4、"last_use"=5。
	* `outer_persistence`：外部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3。
	* `chrnt`：一致性范围："mcu"/"l1"=0，"slc"/"l2_l3"=1。
	* `l2`：L2 分配策略："new_alloc"/"new"=0，"bypass"=1。
* 返回值：None；执行写入。
* 使用注意：32 是 bit 数而非元素数，地址按 4 字节对齐，并保证全部传输范围有效。load 的 pred 为假返回零，store 为假不写入；缓存提示仅在 MP31 支持，不提供同步语义。
* 使用示例：
	```Python
	@T.prim_func
	def raw_copy(A: T.Tensor((128,), "float32"),
	             B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        value = T.ldg32(A[tx * 1])
	        T.stg32(B[tx * 1], value)
	# 每线程搬运 4 字节，即 1 个 FP32；输入输出起点满足对齐要求。
	```

## `T.ldg64`

```Python
T.ldg64(
    src: Buffer | BufferLoad | BufferRegion,
    pred: PrimExpr = None,
    *,
    inner_persistence: str | int | None = None,
    outer_persistence: str | int | None = None,
    chrnt: str | int | None = None,
    l2: str | int | None = None,
    is_volatile: bool = False,
) -> PrimExpr
```

* 功能：每线程固定宽度 global 读取，宽度单位为 bit。未传缓存提示时使用普通访问；显式缓存提示为 MP31 能力。
* 参数：
	* `src`：global 起始元素或区域；访问宽度为 64 bit，地址按 8 字节对齐。
	* `pred`：可选执行条件；load 条件为假时返回零，store 条件为假时不写入。
	* `inner_persistence`：内部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3、"no_override"=4、"last_use"=5。
	* `outer_persistence`：外部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3。
	* `chrnt`：一致性范围："mcu"/"l1"=0，"slc"/"l2_l3"=1。
	* `l2`：L2 分配策略："new_alloc"/"new"=0，"bypass"=1。
	* `is_volatile`：是否使用 volatile 访问；不等于线程同步或内存屏障。
* 返回值：读取的标量或向量表达式。
* 使用注意：64 是 bit 数而非元素数，地址按 8 字节对齐，并保证全部传输范围有效。load 的 pred 为假返回零，store 为假不写入；缓存提示仅在 MP31 支持，不提供同步语义。
* 使用示例：
	```Python
	@T.prim_func
	def raw_copy(A: T.Tensor((256,), "float32"),
	             B: T.Tensor((256,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        value = T.ldg64(A[tx * 2])
	        T.stg64(B[tx * 2], value)
	# 每线程搬运 8 字节，即 2 个 FP32；输入输出起点满足对齐要求。
	```

## `T.stg64`

```Python
T.stg64(
    dst: Buffer | BufferLoad | BufferRegion,
    value: PrimExpr,
    pred: PrimExpr = None,
    *,
    inner_persistence: str | int | None = None,
    outer_persistence: str | int | None = None,
    chrnt: str | int | None = None,
    l2: str | int | None = None,
) -> None
```

* 功能：每线程固定宽度 global 写入，宽度单位为 bit。未传缓存提示时使用普通访问；显式缓存提示为 MP31 能力。
* 参数：
	* `dst`：global 写入起点；地址按 8 字节对齐。
	* `value`：总位宽为 64 bit 的写入表达式，元素类型与目标对应。
	* `pred`：可选执行条件；load 条件为假时返回零，store 条件为假时不写入。
	* `inner_persistence`：内部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3、"no_override"=4、"last_use"=5。
	* `outer_persistence`：外部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3。
	* `chrnt`：一致性范围："mcu"/"l1"=0，"slc"/"l2_l3"=1。
	* `l2`：L2 分配策略："new_alloc"/"new"=0，"bypass"=1。
* 返回值：None；执行写入。
* 使用注意：64 是 bit 数而非元素数，地址按 8 字节对齐，并保证全部传输范围有效。load 的 pred 为假返回零，store 为假不写入；缓存提示仅在 MP31 支持，不提供同步语义。
* 使用示例：
	```Python
	@T.prim_func
	def raw_copy(A: T.Tensor((256,), "float32"),
	             B: T.Tensor((256,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        value = T.ldg64(A[tx * 2])
	        T.stg64(B[tx * 2], value)
	# 每线程搬运 8 字节，即 2 个 FP32；输入输出起点满足对齐要求。
	```

## `T.ldg128`

```Python
T.ldg128(
    src: Buffer | BufferLoad | BufferRegion,
    pred: PrimExpr = None,
    *,
    inner_persistence: str | int | None = None,
    outer_persistence: str | int | None = None,
    chrnt: str | int | None = None,
    l2: str | int | None = None,
    is_volatile: bool = False,
) -> PrimExpr
```

* 功能：每线程固定宽度 global 读取，宽度单位为 bit。未传缓存提示时使用普通访问；显式缓存提示为 MP31 能力。
* 参数：
	* `src`：global 起始元素或区域；访问宽度为 128 bit，地址按 16 字节对齐。
	* `pred`：可选执行条件；load 条件为假时返回零，store 条件为假时不写入。
	* `inner_persistence`：内部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3、"no_override"=4、"last_use"=5。
	* `outer_persistence`：外部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3。
	* `chrnt`：一致性范围："mcu"/"l1"=0，"slc"/"l2_l3"=1。
	* `l2`：L2 分配策略："new_alloc"/"new"=0，"bypass"=1。
	* `is_volatile`：是否使用 volatile 访问；不等于线程同步或内存屏障。
* 返回值：读取的标量或向量表达式。
* 使用注意：128 是 bit 数而非元素数，地址按 16 字节对齐，并保证全部传输范围有效。load 的 pred 为假返回零，store 为假不写入；缓存提示仅在 MP31 支持，不提供同步语义。
* 使用示例：
	```Python
	@T.prim_func
	def raw_copy(A: T.Tensor((512,), "float32"),
	             B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        value = T.ldg128(A[tx * 4])
	        T.stg128(B[tx * 4], value)
	# 每线程搬运 16 字节，即 4 个 FP32；输入输出起点满足对齐要求。
	```

## `T.stg128`

```Python
T.stg128(
    dst: Buffer | BufferLoad | BufferRegion,
    value: PrimExpr,
    pred: PrimExpr = None,
    *,
    inner_persistence: str | int | None = None,
    outer_persistence: str | int | None = None,
    chrnt: str | int | None = None,
    l2: str | int | None = None,
) -> None
```

* 功能：每线程固定宽度 global 写入，宽度单位为 bit。未传缓存提示时使用普通访问；显式缓存提示为 MP31 能力。
* 参数：
	* `dst`：global 写入起点；地址按 16 字节对齐。
	* `value`：总位宽为 128 bit 的写入表达式，元素类型与目标对应。
	* `pred`：可选执行条件；load 条件为假时返回零，store 条件为假时不写入。
	* `inner_persistence`：内部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3、"no_override"=4、"last_use"=5。
	* `outer_persistence`：外部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3。
	* `chrnt`：一致性范围："mcu"/"l1"=0，"slc"/"l2_l3"=1。
	* `l2`：L2 分配策略："new_alloc"/"new"=0，"bypass"=1。
* 返回值：None；执行写入。
* 使用注意：128 是 bit 数而非元素数，地址按 16 字节对齐，并保证全部传输范围有效。load 的 pred 为假返回零，store 为假不写入；缓存提示仅在 MP31 支持，不提供同步语义。
* 使用示例：
	```Python
	@T.prim_func
	def raw_copy(A: T.Tensor((512,), "float32"),
	             B: T.Tensor((512,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        value = T.ldg128(A[tx * 4])
	        T.stg128(B[tx * 4], value)
	# 每线程搬运 16 字节，即 4 个 FP32；输入输出起点满足对齐要求。
	```

## `T.ldg256`

```Python
T.ldg256(
    src: Buffer | BufferLoad | BufferRegion,
    pred: PrimExpr = None,
    *,
    inner_persistence: str | int | None = None,
    outer_persistence: str | int | None = None,
    chrnt: str | int | None = None,
    l2: str | int | None = None,
    is_volatile: bool = False,
) -> PrimExpr
```

* 功能：每线程固定宽度 global 读取，宽度单位为 bit。未传缓存提示时使用普通访问；显式缓存提示为 MP31 能力。
* 参数：
	* `src`：global 起始元素或区域；访问宽度为 256 bit，地址按 32 字节对齐。
	* `pred`：可选执行条件；load 条件为假时返回零，store 条件为假时不写入。
	* `inner_persistence`：内部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3、"no_override"=4、"last_use"=5。
	* `outer_persistence`：外部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3。
	* `chrnt`：一致性范围："mcu"/"l1"=0，"slc"/"l2_l3"=1。
	* `l2`：L2 分配策略："new_alloc"/"new"=0，"bypass"=1。
	* `is_volatile`：是否使用 volatile 访问；不等于线程同步或内存屏障。
* 返回值：读取的标量或向量表达式。
* 使用注意：256 是 bit 数而非元素数，地址按 32 字节对齐，并保证全部传输范围有效。load 的 pred 为假返回零，store 为假不写入；缓存提示仅在 MP31 支持，不提供同步语义。
* 使用示例：
	```Python
	@T.prim_func
	def raw_copy(A: T.Tensor((1024,), "float32"),
	             B: T.Tensor((1024,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        value = T.ldg256(A[tx * 8])
	        T.stg256(B[tx * 8], value)
	# 每线程搬运 32 字节，即 8 个 FP32；输入输出起点满足对齐要求。
	```

## `T.stg256`

```Python
T.stg256(
    dst: Buffer | BufferLoad | BufferRegion,
    value: PrimExpr,
    pred: PrimExpr = None,
    *,
    inner_persistence: str | int | None = None,
    outer_persistence: str | int | None = None,
    chrnt: str | int | None = None,
    l2: str | int | None = None,
) -> None
```

* 功能：每线程固定宽度 global 写入，宽度单位为 bit。未传缓存提示时使用普通访问；显式缓存提示为 MP31 能力。
* 参数：
	* `dst`：global 写入起点；地址按 32 字节对齐。
	* `value`：总位宽为 256 bit 的写入表达式，元素类型与目标对应。
	* `pred`：可选执行条件；load 条件为假时返回零，store 条件为假时不写入。
	* `inner_persistence`：内部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3、"no_override"=4、"last_use"=5。
	* `outer_persistence`：外部缓存策略："cache_none"=0、"cache_once"=1、"cache_normal"=2、"cache_persist"=3。
	* `chrnt`：一致性范围："mcu"/"l1"=0，"slc"/"l2_l3"=1。
	* `l2`：L2 分配策略："new_alloc"/"new"=0，"bypass"=1。
* 返回值：None；执行写入。
* 使用注意：256 是 bit 数而非元素数，地址按 32 字节对齐，并保证全部传输范围有效。load 的 pred 为假返回零，store 为假不写入；缓存提示仅在 MP31 支持，不提供同步语义。
* 使用示例：
	```Python
	@T.prim_func
	def raw_copy(A: T.Tensor((1024,), "float32"),
	             B: T.Tensor((1024,), "float32")):
	    with T.Kernel(1, threads=128):
	        tx = T.get_thread_binding()
	        value = T.ldg256(A[tx * 8])
	        T.stg256(B[tx * 8], value)
	# 每线程搬运 32 字节，即 8 个 FP32；输入输出起点满足对齐要求。
	```

## `T.local_load`

```Python
T.local_load(
    buffer,
    offset = 0,
    *,
    lanes = 1,
)
```

* 功能：直接访问 local/local.fragment 的物理扁平位置；该偏移在布局映射后解释，不是逻辑张量索引。支持 float32/int32/uint32，调用者保证线程所有权、范围和对齐。
* 参数：
	* `buffer`：当前线程的 local 或 local.fragment Buffer。
	* `offset`：物理扁平元素偏移。
	* `lanes`：返回向量元素数，只支持 1、2、4。
* 返回值：读取的标量或向量。
* 使用注意：offset 是布局后的每线程物理元素偏移；只支持 float32/int32/uint32 的标量、x2、x4。对齐、访问范围和 fragment 所有权均由调用者保证。
* 使用示例：
	```Python
	values = T.alloc_local((4,), "float32")
	output = T.alloc_local((4,), "float32")
	for i in T.unroll(4):
	    values[i] = T.float32(i + 1)
	v = T.local_load(values, offset=0, lanes=4)
	T.local_store(output, offset=0, value=v)
	# 每个线程的 output 为 [1,2,3,4]；这里的偏移按物理 local 元素解释。
	```

## `T.local_store`

```Python
T.local_store(
    buffer,
    offset,
    value,
)
```

* 功能：直接访问 local/local.fragment 的物理扁平位置；该偏移在布局映射后解释，不是逻辑张量索引。支持 float32/int32/uint32，调用者保证线程所有权、范围和对齐。
* 参数：
	* `buffer`：当前线程的 local 或 local.fragment Buffer。
	* `offset`：物理扁平元素偏移。
	* `value`：要写入的同类型标量或 x2/x4 表达式。
* 返回值：写入操作表达式。
* 使用注意：offset 是布局后的每线程物理元素偏移；只支持 float32/int32/uint32 的标量、x2、x4。对齐、访问范围和 fragment 所有权均由调用者保证。
* 使用示例：
	```Python
	values = T.alloc_local((4,), "float32")
	output = T.alloc_local((4,), "float32")
	for i in T.unroll(4):
	    values[i] = T.float32(i + 1)
	v = T.local_load(values, offset=0, lanes=4)
	T.local_store(output, offset=0, value=v)
	# 每个线程的 output 为 [1,2,3,4]；这里的偏移按物理 local 元素解释。
	```
