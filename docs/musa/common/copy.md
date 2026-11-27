# 普通搬运与初始化

## `T.copy`

```Python
T.copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    disable_tma: bool = False,
    force_async_copy: bool = False,
    prefer_instruction: str | None = None,
    src_robust_desc: PrimExpr | None = None,
    eviction_policy: Literal['evict_normal', 'evict_first', 'evict_last'] | int | None = None,
    inner_cache_policy: LsuInnerCachePolicy | int | None = None,
    outer_cache_policy: CachePolicy | int | None = None,
    chrnt: str | int | None = None,
    l2: str | int | None = None,
    is_volatile: bool | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> PrimExpr | Stmt
```

* 功能：搬运一个逻辑区域，默认由编译器选择同步、异步或 TME 路径，并安排所需等待。显式 LSU 提示不与 robust、cp_async 或 TME 混用。annotations 中同名选项优先于关键字参数。
* 参数：
	* `src`：源缓冲区、区域或起始元素。
	* `dst`：目标缓冲区、区域或起始元素；逻辑元素数须匹配。
	* `coalesced_width`：连续合并访存的元素数；不是字节数。省略时自动选择。
	* `disable_tma`：禁止普通 copy 自动选择 TME。
	* `force_async_copy`：兼容旧调用的异步选择提示；通常仍由编译器安排同步。关闭自动线程存储同步时，调用者须安排提交和等待；不等同于 async_copy。
	* `prefer_instruction`：可选 "sync"、"cp_async"、"tma"。显式要求的路径无法实现时会报错；None 由编译器选择。
	* `src_robust_desc`：可选源地址边界描述符，见 robust.md；仅用于支持的普通 load 或异步 load。
	* `eviction_policy`：兼容的 TME 缓存提示："evict_normal"、"evict_first"、"evict_last" 或 0～2；不强制选择 TME，不与显式缓存/LSU 提示混用。
	* `inner_cache_policy`：TME 使用 0～3 缓存策略；"no_override"=4、"last_use"=5 则选择 LSU 同步 load。详见 memory.md。
	* `outer_cache_policy`：外部缓存策略："cache_none"、"cache_once"、"cache_normal"、"cache_persist"，或对应的 0、1、2、3；None 使用默认策略。
	* `chrnt`：MP31 LSU 一致性范围："mcu"/"l1"=0，"slc"/"l2_l3"=1；显式传入则选择 LSU 同步 load。
	* `l2`：MP31 LSU L2 分配策略："new_alloc"/"new"=0，"bypass"=1；显式传入则选择 LSU 同步 load。
	* `is_volatile`：MP31 LSU volatile load 开关；即使传 False 也会选择 LSU 路径。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
	* `loop_layout`：并行循环的线程与元素分配布局；省略时由编译器推断。
* 返回值：Copy 操作表达式或语句；结果写入 dst。
* 使用注意：显式 prefer_instruction 无法满足时会报错。force_async_copy 是兼容提示，不等同于显式 async_copy；关闭自动存储同步后，提交、等待和线程同步由用户保证。robust/TME/LSU 提示不能任意混用。
* 使用示例：
	```Python
	@T.prim_func
	def copy_kernel(A: T.Tensor((256,), "float32"),
	                B: T.Tensor((256,), "float32")):
	    with T.Kernel(2, threads=128) as bx:
	        shared = T.alloc_shared((128,), "float32")
	        T.copy(A[bx * 128:(bx + 1) * 128], shared)
	        T.copy(shared, B[bx * 128:(bx + 1) * 128])
	# 每个 block 搬运 128 个元素，最终 B 与 A 相同。
	```

## `T.fill`

```Python
T.fill(
    buffer: BufferLikeType,
    value: PrimExpr,
    annotations: dict | None = None,
) -> PrimExpr
```

* 功能：将目标逻辑区域填充为给定值。
* 参数：
	* `buffer`：待填充的缓冲区或区域。
	* `value`：填充值，转换为目标元素类型。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：填充操作表达式。
* 使用注意：填充值按目标 dtype 表示，可能发生转换。它们操作逻辑区域，不会初始化未包含的别名范围；不能用于虚拟 reducer。
* 使用示例：
	```Python
	@T.prim_func
	def initialize(B: T.Tensor((16, 16), "float32")):
	    with T.Kernel(1, threads=128):
	        values = T.alloc_fragment((16, 16), "float32")
	        T.fill(values, 3.0)
	        T.copy(values, B)
	# 输出全部为 3.0，无需读取初始化前的 fragment 内容。
	```

## `T.clear`

```Python
T.clear(buffer: BufferLikeType, annotations: dict | None = None) -> PrimExpr
```

* 功能：将目标逻辑区域填零。
* 参数：
	* `buffer`：待清零的缓冲区或区域。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：清零操作表达式。
* 使用注意：填充值按目标 dtype 表示，可能发生转换。它们操作逻辑区域，不会初始化未包含的别名范围；不能用于虚拟 reducer。
* 使用示例：
	```Python
	@T.prim_func
	def initialize(B: T.Tensor((16, 16), "float32")):
	    with T.Kernel(1, threads=128):
	        values = T.alloc_fragment((16, 16), "float32")
	        T.clear(values)
	        T.copy(values, B)
	# 输出全部为 0.0，无需读取初始化前的 fragment 内容。
	```

## `T.transpose`

```Python
T.transpose(
    src: BufferLikeType,
    dst: BufferLikeType,
    annotations: dict | None = None,
) -> PrimExpr
```

* 功能：将二维逻辑区域转置到目标区域；目标形状须为源形状的反序。
* 参数：
	* `src`：二维源区域。
	* `dst`：二维目标区域，形状为 (src.shape[1], src.shape[0])。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：转置操作表达式。
* 使用注意：该接口执行转置搬运，不是无拷贝 view；源和目标维度反序，类型及区域大小匹配，不应依赖重叠源目标的原地转置行为。
* 使用示例：
	```Python
	@T.prim_func
	def transpose_tile(A: T.Tensor((16, 32), "float32"),
	                   B: T.Tensor((32, 16), "float32")):
	    with T.Kernel(1, threads=128):
	        src = T.alloc_shared((16, 32), "float32")
	        dst = T.alloc_shared((32, 16), "float32")
	        T.copy(A, src)
	        T.transpose(src, dst)
	        T.copy(dst, B)
	# B[j,i]=A[i,j]，目标形状不能仍写成 (16,32)。
	```
