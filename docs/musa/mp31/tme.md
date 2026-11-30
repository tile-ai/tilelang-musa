# TME 搬运

MP31 使用 TME 引擎；前端接口名保持 T.tma_copy。显式接口由调用者安排等待。

## `T.tma_copy`

```Python
T.tma_copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    barrier = None,
    cluster_mask: int | None = None,
    leader_scope_threads: int | None = None,
    inner_cache_policy: CachePolicy | int | None = None,
    outer_cache_policy: CachePolicy | int | None = None,
    annotations: dict | None = None,
) -> PrimExpr | Stmt
```

* 功能：发起 global→shared 或 shared→global 的显式 TME 搬运。连续线性且起点及长度满足 16 字节对齐、范围有效时可使用一维 bulk 搬运；其余可编码的张量区域使用 tensor 搬运。tensor 区域秩为 1～5，global 最内维步长为 1，外层字节步长须满足 16 字节对齐。运行时裸指针视图仅支持满足条件的 bulk 区域，不能编码时明确报错。
* 参数：
	* `src`：源区域；global 或 shared。
	* `dst`：目标区域；shared 或 global，与源方向相反。
	* `barrier`：global→shared 搬运必须提供的 shared barrier；shared→global 不使用此参数。初始化计数及到达、等待由调用者协调。
	* `cluster_mask`：保留的多播参数；MP31 不支持 cluster 多播，不应使用。
	* `leader_scope_threads`：发起搬运的线程作用域大小；须为正编译期整数且是 32 的倍数。None 使用默认作用域。
	* `inner_cache_policy`：内部缓存策略："cache_none"、"cache_once"、"cache_normal"、"cache_persist"，或对应的 0、1、2、3；None 使用默认策略。
	* `outer_cache_policy`：外部缓存策略："cache_none"、"cache_once"、"cache_normal"、"cache_persist"，或对应的 0、1、2、3；None 使用默认策略。
	* `annotations`：可选搬运注解；内外缓存策略的同名注解优先于关键字。
* 返回值：TME 搬运操作表达式或语句。
* 使用注意：global→shared 必须关联有效 barrier，并按正确计数 arrive/wait。shared→global 前先保证源 shared 数据就绪，接口会提交 store；复用源前调用 tma_store_wait(0)。使用 T.alias_buffer 时，搬运遵循 alias 的显式 stride 和 elem_offset；每个搬运区域必须在阶段内连续，阶段之间可以留有 padding。bulk 要求连续、对齐且有效的地址范围；不支持的显式布局会报错。MP31 的 tensor 搬运不支持 `float4_e2m1fn`，会在编译时明确报错。
* 使用示例：
	```Python
	@T.prim_func
	def tme_roundtrip(A: T.Tensor((16, 128), "float32"),
	                  B: T.Tensor((16, 128), "float32")):
	    with T.Kernel(1, threads=128):
	        shared = T.alloc_shared((16, 128), "float32")
	        bar = T.alloc_barrier(128)
	        T.tma_copy(A, shared, barrier=bar[0],
	                   inner_cache_policy="cache_normal",
	                   outer_cache_policy="cache_persist")
	        T.barrier_arrive(bar[0])
	        T.barrier_wait(bar[0], 0)  # 现在 shared 中的数据才可消费
	        T.tma_copy(shared, B)
	        T.tma_store_wait(0)       # TME 不再读取 shared 后，才可复用它
	# B 与 A 相同。load 和 store 的等待方式不同。
	```

## `T.tma_store_arrive`

```Python
T.tma_store_arrive()
```

* 功能：提交此前发起的 shared→global TME store。
* 参数：无。
* 返回值：提交或等待操作表达式。
* 使用注意：显式 tma_copy 的 store 已提交，不需要为了同一操作重复提交。该接口用于确有尚未提交 store 的底层流程，不产生等待。
* 使用示例：
	```Python
	T.tma_store_arrive()
	```

## `T.tma_store_wait`

```Python
T.tma_store_wait(count: int = 0, read: bool = True)
```

* 功能：等待此前 TME store 完成对源 shared 的读取，再允许复用源 shared。
* 参数：
	* `count`：当前 MP31 只支持 0。
	* `read`：当前 MP31 只支持 True；该等待不应被当作任意全局可见性的完整通信协议。
* 返回值：提交或等待操作表达式。
* 使用注意：当前 MP31 仅支持 count=0、read=True；等待后可复用源 shared，不应据此推导任意 peer 或 host 已观察到 global 数据。
* 使用示例：
	```Python
	T.tma_store_wait()
	```
