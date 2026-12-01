# 缓冲区与视图

BufferLikeType 表示 Buffer、BufferRegion 或 BufferLoad。视图接口共享底层存储，不执行数据搬运。

## `T.alloc_shared`

```Python
T.alloc_shared(
    shape: ShapeType,
    dtype: DType,
    scope = 'shared.dyn',
) -> Buffer
```

* 功能：分配 block 内线程共享的缓冲区。
* 参数：
	* `shape`：逻辑形状，按各维元素数给出。
	* `dtype`：元素数据类型，例如 "float32"、"float16" 或 "int32"。
	* `scope`：分配的存储作用域；通常保留接口默认值。
* 返回值：新分配的 Buffer。
* 使用注意：分配结果未自动初始化。多个线程写入、其他线程读取时须建立同步；异步引擎尚未完成读取/写入时不能复用该区域。
* 使用示例：
	```Python
	buf = T.alloc_shared((128,), "float32")
	```

## `T.alloc_local`

```Python
T.alloc_local(
    shape: ShapeType,
    dtype: DType,
    scope = 'local',
) -> Buffer
```

* 功能：分配每个线程私有的缓冲区。
* 参数：
	* `shape`：逻辑形状，按各维元素数给出。
	* `dtype`：元素数据类型，例如 "float32"、"float16" 或 "int32"。
	* `scope`：分配的存储作用域；通常保留接口默认值。
* 返回值：新分配的 Buffer。
* 使用注意：每个线程都有独立存储，未指定初值时内容不可读取。不能用其他线程的逻辑编号直接访问它的私有副本。
* 使用示例：
	```Python
	buf = T.alloc_local((128,), "float32")
	```

## `T.alloc_fragment`

```Python
T.alloc_fragment(
    shape: ShapeType,
    dtype: DType,
    scope = 'local.fragment',
) -> Buffer
```

* 功能：分配由线程布局分布保存的逻辑 fragment。
* 参数：
	* `shape`：逻辑形状，按各维元素数给出。
	* `dtype`：元素数据类型，例如 "float32"、"float16" 或 "int32"。
	* `scope`：分配的存储作用域；通常保留接口默认值。
* 返回值：新分配的 Buffer。
* 使用注意：逻辑元素如何分布在线程中由 Fragment 布局决定，不等同于每个线程拥有完整数组；先填充或写入，再读取。
* 使用示例：
	```Python
	buf = T.alloc_fragment((128,), "float32")
	```

## `T.alloc_global`

```Python
T.alloc_global(
    shape: ShapeType,
    dtype: DType,
    scope = 'global',
) -> Buffer
```

* 功能：声明由运行时管理的全局工作区；不是设备端通用 malloc。
* 参数：
	* `shape`：逻辑形状，按各维元素数给出。
	* `dtype`：元素数据类型，例如 "float32"、"float16" 或 "int32"。
	* `scope`：分配的存储作用域；通常保留接口默认值。
* 返回值：新分配的 Buffer。
* 使用注意：该工作区不等同于 host 分配接口，不能用它动态申请任意设备内存；写入前内容未定义，也不提供跨 block 同步。
* 使用示例：
	```Python
	buf = T.alloc_global((128,), "float32")
	```

## `T.alloc_var`

```Python
T.alloc_var(
    dtype: DType,
    *args,
    scope: str = 'local.var',
    init: PrimExpr | int | float | None = None,
) -> Buffer
```

* 功能：分配线程私有标量变量。
* 参数：
	* `dtype`：元素数据类型，例如 "float32"、"float16" 或 "int32"。
	* `args`：可按位置传初值、存储作用域，或 (初值, 作用域)；不要与 init 重复指定初值。
	* `scope`：分配的存储作用域；通常保留接口默认值。
	* `init`：可选初值；使用默认 `local.var` 作用域并省略时，初值为零。
* 返回值：标量 Buffer。
* 使用注意：默认零初始化仅适用于 `local.var` 标量，不表示 `T.alloc_local` 等数组也会初始化。scope 和初值不能通过多个位置/关键字重复指定。变量属于当前线程，不是 block 共享标量。
* 使用示例：
	```Python
	@tilelang.jit(target="musa")
	def sum_indices():
	    output = T.empty((32,), T.int32)
	    with T.Kernel(1, threads=32):
	        index = T.alloc_var(T.int32, init=0)
	        total = T.alloc_var(T.int32)  # 默认初值为 0
	        while index < 10:
	            total += index
	            index += 1
	        output[T.get_thread_binding()] = total
	    return output

	result = sum_indices()  # 每个元素都是 0 + ... + 9，即 45
	```

## `T.empty`

```Python
T.empty(*shape, dtype: DType = 'float32') -> Tensor
```

* 功能：声明内核返回张量的形状与类型。
* 参数：
	* `shape`：输出形状，可逐维传入或传入形状元组。
	* `dtype`：元素数据类型，例如 "float32"、"float16" 或 "int32"。
* 返回值：输出张量对象。
* 使用注意：声明输出不等于初始化输出；返回前必须写入所有需读取的元素。形状、类型须能由当前 JIT 接口确定。
* 使用示例：
	```Python
	out = T.empty((M, N), dtype="float32")
	```

## `T.reshape`

```Python
T.reshape(src: Buffer, shape: ShapeType) -> Buffer
```

* 功能：在保持元素总数和有效存储范围的前提下改变逻辑形状。调用者保证别名不超出原分配，且底层存储在使用期间有效。
* 参数：
	* `src`：被引用的原始 Buffer。
	* `shape`：目标逻辑形状；view 中 None 沿用原形状。
* 返回值：引用相同底层存储的新 Buffer。
* 使用注意：只建立视图，不重新排布数据；元素总数必须保持一致，不能把有间隔的物理存储误当作任意连续 reshape。
* 使用示例：
	```Python
	@T.prim_func
	def matrix_view(A: T.Tensor((128,), "float32"),
	                B: T.Tensor((8, 16), "float32")):
	    with T.Kernel(1, threads=128):
	        matrix = T.reshape(A, (8, 16))
	        T.copy(matrix, B)
	# B[i,j]=A[i*16+j]，修改逻辑形状本身没有发生搬运。
	```

## `T.view`

```Python
T.view(
    src: Buffer,
    shape: ShapeType | None = None,
    dtype: DType | None = None,
    strides: ShapeType | None = None,
) -> Buffer
```

* 功能：建立可指定形状、数据类型和步长的共享存储视图。调用者保证别名不超出原分配，且底层存储在使用期间有效。
* 参数：
	* `src`：被引用的原始 Buffer。
	* `shape`：目标逻辑形状；view 中 None 沿用原形状。
	* `dtype`：目标元素类型；None 沿用原类型。改变类型时须满足字节容量及对齐要求。
	* `strides`：各维物理步长，单位为当前视图元素；None 使用默认布局。
* 返回值：引用相同底层存储的新 Buffer。
* 使用注意：改变 dtype 时按字节核对容量与对齐，改变 strides 时按元素核对地址范围；视图不创建新存储，也不延长原存储寿命。
* 使用示例：
	```Python
	@T.prim_func
	def matrix_view(A: T.Tensor((128,), "float32"),
	                B: T.Tensor((8, 16), "float32")):
	    with T.Kernel(1, threads=128):
	        matrix = T.view(A, shape=(8, 16))
	        T.copy(matrix, B)
	# B[i,j]=A[i*16+j]，修改逻辑形状本身没有发生搬运。
	```

## `T.alias_buffer`

```Python
T.alias_buffer(
    src: Buffer,
    shape: ShapeType,
    strides: ShapeType | None = None,
    elem_offset: PrimExpr | int = 0,
) -> Buffer
```

* 功能：建立显式带偏移和步长的别名；布局可通过 annotate_layout 单独指定。调用者保证别名不超出原分配，且底层存储在使用期间有效。
* 参数：
	* `src`：被引用的原始 Buffer。
	* `shape`：目标逻辑形状；view 中 None 沿用原形状。
	* `strides`：各维物理步长，单位为当前视图元素；None 使用默认布局。
	* `elem_offset`：相对原缓冲区起点的元素偏移。
* 返回值：引用相同底层存储的新 Buffer。
* 使用注意：elem_offset 和 strides 都以元素计，不是字节。别名可能共享物理存储，重叠访问须由用户协调；重新指定布局不会自动执行数据转换。
* 使用示例：
	```Python
	@T.prim_func
	def right_panel(A: T.Tensor((8, 16), "float32"),
	                B: T.Tensor((4, 8), "float32")):
	    with T.Kernel(1, threads=128):
	        panel = T.alias_buffer(A, (4, 8), strides=(16, 1), elem_offset=8)
	        T.copy(panel, B, prefer_instruction="sync")
	# B[i,j]=A[i,j+8]，取前 4 行的右半部分。
	# 行步长仍为 16 个元素，不能错误地写成 8。
	```

## `T.make_tensor`

```Python
T.make_tensor(
    ptr: Var | PrimExpr,
    shape: ShapeType,
    dtype: DType = 'float32',
    strides: tuple[PrimExpr, ...] | None = None,
) -> Buffer
```

* 功能：将已有设备地址解释为 Buffer；不分配内存，也不延长外部存储的生命周期。
* 参数：
	* `ptr`：已有设备指针。
	* `shape`：逻辑形状，按各维元素数给出。
	* `dtype`：元素数据类型，例如 "float32"、"float16" 或 "int32"。
	* `strides`：各维元素步长；None 表示紧密连续。
* 返回值：引用指定地址的 Buffer。
* 使用注意：该接口不验证裸地址背后的真实分配。调用者须保证地址空间、实际容量、对齐、步长和生命周期；视图不能越过原分配。
* 使用示例：
	```Python
	@T.prim_func
	def pointer_view(A: T.Tensor((128,), "float32"),
	                 B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        view = T.make_tensor(T.address_of(A[0]), (128,), "float32")
	        T.copy(view, B, prefer_instruction="sync")
	# view 仍引用 A 的存储；没有分配或复制一份新的源数组。
	```

## `T.make_tensor_from_addr`

```Python
T.make_tensor_from_addr(
    addr: PrimExpr,
    shape: ShapeType,
    dtype: DType = 'float32',
    strides: tuple[PrimExpr, ...] | None = None,
    storage_scope: str = 'global',
) -> Buffer
```

* 功能：将已有设备地址解释为 Buffer；不分配内存，也不延长外部存储的生命周期。
* 参数：
	* `addr`：表示设备地址的整数或指针表达式。
	* `shape`：逻辑形状，按各维元素数给出。
	* `dtype`：元素数据类型，例如 "float32"、"float16" 或 "int32"。
	* `strides`：各维元素步长；None 表示紧密连续。
	* `storage_scope`：地址所属存储空间，默认 global。
* 返回值：引用指定地址的 Buffer。
* 使用注意：该接口不验证裸地址背后的真实分配。调用者须保证地址空间、实际容量、对齐、步长和生命周期；视图不能越过原分配。
* 使用示例：
	```Python
	@T.prim_func
	def pointer_view(A: T.Tensor((128,), "float32"),
	                 B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        view = T.make_tensor_from_addr(T.address_of(A[0]), (128,), "float32")
	        T.copy(view, B, prefer_instruction="sync")
	# view 仍引用 A 的存储；没有分配或复制一份新的源数组。
	```

## `T.address_of`

```Python
T.address_of(obj: Buffer | BufferLoad, span: Span | None = None) -> PrimExpr
```

* 功能：取得缓冲区或元素的设备地址。
* 参数：
	* `obj`：Buffer 或具有确定索引的 BufferLoad。
	* `span`：可选源码位置信息，通常省略。
* 返回值：handle 类型地址表达式。
* 使用注意：地址不携带跨线程所有权或同步语义；被引用的存储必须在使用指针期间仍然有效，取地址不等于读取该元素。对于 global 中的 `float4_e2m1fn` 缓冲区，每两个逻辑元素共享一个字节，取地址的逻辑索引必须为偶数。例如 `T.address_of(Q[8])` 指向第 4 个字节；编译期可确定的奇数索引会报错，动态索引须由调用方保证对齐。
* 使用示例：
	```Python
	ptr = T.address_of(A[0])
	```

## `T.access_ptr`

```Python
T.access_ptr(
    base: BufferLikeType,
    access_type: str | int = 'r',
    *extents: PrimExpr | int | tuple[PrimExpr | int, ...] | list[PrimExpr | int],
    offset: PrimExpr | int = 0,
    extent: PrimExpr | int | None = None,
    ignore_last_ndim: int = 0,
) -> PrimExpr
```

* 功能：建立带读写用途和访问范围的指针表达式。
* 参数：
	* `base`：Buffer、区域或起始元素。
	* `access_type`："r"、"w"、"rw"，或对应访问位掩码。
	* `extents`：可选区域尺寸，单位为元素；与 extent 的形式不要混用。
	* `offset`：相对起点的额外元素偏移。
	* `extent`：一维访问元素数；不是字节数。
	* `ignore_last_ndim`：从多维地址信息中忽略的尾部维度数，通常为 0。
* 返回值：带访问范围信息的 handle 表达式。
* 使用注意：offset、extent 及区域尺寸均以元素计。读写用途必须符合实际调用，否则依赖分析可能错误；不会自动检查分配边界。
* 使用示例：
	```Python
	ptr = T.access_ptr(A[0], "r", extent=16)
	```

## `T.allocate`

```Python
T.allocate(shape, dtype="float32", scope="global", annotations=None)
```

* 功能：构造分配于当前 IR 块的缓冲区
* 参数：shape/dtype 为形状与类型；scope 为存储作用域；annotations 为分配注解。
* 返回值：Buffer。
* 使用注意：这是 TVM alloc_buffer 的兼容名称，不是字节数形式的裸内存分配；新代码优先选择 T.alloc_shared/T.alloc_local/T.alloc_fragment 等明确接口。
* 使用示例：
	```Python
	with T.Kernel(1, threads=32):
	    scratch = T.allocate((4,), "float32", scope="local")
	    for i in T.serial(4):
	        scratch[i] = 0.0
	```
