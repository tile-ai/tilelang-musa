# 内核定义与张量声明

这些接口描述内核与参数，不是设备端的内存分配操作。

## `T.prim_func`

```Python
T.prim_func(
    func: Callable[_P, _T] = None,
    *,
    eager_jit: bool = False,
) -> PrimFunc[_P, _T] | JITFunc[_P, _T]
```

* 功能：把带类型标注的 Python 函数定义为 TileLang 内核。
* 参数：
	* `func`：被装饰的 Python 函数；省略时可带关键字参数使用装饰器。
	* `eager_jit`：是否使用 eager JIT 定义模式，默认 False。
* 返回值：PrimFunc 或对应的 JIT 函数对象。
* 使用注意：装饰器构造内核，调用设备内核前还需通过 tilelang.compile 或 tilelang.jit 编译；类型标注的形状、类型及设备须与运行时实参匹配。
* 使用示例：
	```Python
	@T.prim_func
	def copy_kernel(A: T.Tensor((128,), "float32"),
	                B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        T.copy(A, B, prefer_instruction="sync")
	```

## `T.macro`

```Python
T.macro(func: Callable[_P, _T] = None) -> Macro[_P, _T]
```

* 功能：定义可以在内核或其他宏中复用的逻辑片段。
* 参数：
	* `func`：被装饰的 Python 函数。
* 返回值：宏对象。
* 使用注意：宏在内核构造时展开，不是另一次 GPU kernel launch；宏里的同步仍受调用点的线程参与范围约束。
* 使用示例：
	```Python
	@T.macro
	def clear_tile(tile):
	    T.fill(tile, 0)

	@T.prim_func
	def init(B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        clear_tile(B)
	```

## `T.Tensor`

```Python
T.Tensor(
    shape: ShapeType | PrimExpr | int,
    dtype: DType = 'float32',
    data = None,
    scope = None,
) -> Buffer
```

* 功能：声明连续的 global 张量参数。
* 参数：
	* `shape`：参数的逻辑形状，单位为元素。
	* `dtype`：元素类型，例如 "float32"。
	* `data`：可选的已有数据指针；省略时建立参数绑定。
	* `scope`：存储作用域；None 使用该类型的默认作用域。
* 返回值：对应的 Buffer 类型/声明对象。
* 使用注意：类型声明不分配、拷贝或初始化存储。传入 data、strides 或对齐约束时，调用者保证与实际存储一致；共享与私有类型不能作为任意 host 张量直接传入。
* 使用示例：
	```Python
	@T.prim_func
	def scale(A: T.Tensor((128,), "float32"),
	          B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        for i in T.Parallel(128):
	            B[i] = 2.0 * A[i]
	```

## `T.StridedTensor`

```Python
T.StridedTensor(
    shape: ShapeType,
    strides: tuple[Any],
    dtype: DType = 'float32',
    scope = None,
    *,
    data = None,
) -> Buffer
```

* 功能：声明各维物理步长明确的 global 张量参数。
* 参数：
	* `shape`：参数的逻辑形状，单位为元素。
	* `strides`：各维物理步长，单位为元素，维数须与 shape 相同。
	* `dtype`：元素类型，例如 "float32"。
	* `scope`：存储作用域；None 使用该类型的默认作用域。
	* `data`：可选的已有数据指针；省略时建立参数绑定。
* 返回值：对应的 Buffer 类型/声明对象。
* 使用注意：类型声明不分配、拷贝或初始化存储。传入 data、strides 或对齐约束时，调用者保证与实际存储一致；共享与私有类型不能作为任意 host 张量直接传入。
* 使用示例：
	```Python
	@T.prim_func
	def row_copy(A: T.StridedTensor((8, 16), (32, 1), "float32"),
	             B: T.Tensor((8, 16), "float32")):
	    with T.Kernel(1, threads=128):
	        T.copy(A, B)
	```

## `T.Buffer`

```Python
T.Buffer(
    shape: ShapeType,
    dtype: DType = 'float32',
    data = None,
    strides = None,
    elem_offset = None,
    scope = 'global',
    align = 0,
    offset_factor = 0,
    buffer_type = '',
    axis_separators = None,
) -> Buffer
```

* 功能：兼容的通用 Buffer 声明；新代码优先使用 Tensor 或相应存储类型。
* 参数：
	* `shape`：参数的逻辑形状，单位为元素。
	* `dtype`：元素类型，例如 "float32"。
	* `data`：可选的已有数据指针；省略时建立参数绑定。
	* `strides`：各维物理步长，单位为元素，维数须与 shape 相同。
	* `elem_offset`：相对数据指针的元素偏移。
	* `scope`：存储作用域；None 使用该类型的默认作用域。
	* `align`：地址对齐约束，单位为字节；必须符合真实地址。
	* `offset_factor`：元素偏移的整除约束；0 使用默认规则。
	* `buffer_type`：可选 Buffer 类型标记，通常保持空字符串。
	* `axis_separators`：可选物理轴分组位置；普通连续张量省略。
* 返回值：对应的 Buffer 类型/声明对象。
* 使用注意：类型声明不分配、拷贝或初始化存储。传入 data、strides 或对齐约束时，调用者保证与实际存储一致；共享与私有类型不能作为任意 host 张量直接传入。
* 使用示例：
	```Python
	A_type = T.Buffer((8, 16), "float32", strides=(32, 1))
	# 新代码可使用 T.StridedTensor((8, 16), (32, 1), "float32")
	```

## `T.SharedBuffer`

```Python
T.SharedBuffer(
    shape: ShapeType,
    dtype: DType = 'float32',
    data = None,
    strides = None,
    elem_offset = None,
    scope = None,
    align = None,
    offset_factor = None,
    buffer_type = '',
    axis_separators = None,
) -> Buffer
```

* 功能：声明 shared.dyn Buffer 类型。
* 参数：
	* `shape`：参数的逻辑形状，单位为元素。
	* `dtype`：元素类型，例如 "float32"。
	* `data`：可选的已有数据指针；省略时建立参数绑定。
	* `strides`：各维物理步长，单位为元素，维数须与 shape 相同。
	* `elem_offset`：相对数据指针的元素偏移。
	* `scope`：存储作用域；None 使用该类型的默认作用域。
	* `align`：地址对齐约束，单位为字节；必须符合真实地址。
	* `offset_factor`：元素偏移的整除约束；0 使用默认规则。
	* `buffer_type`：可选 Buffer 类型标记，通常保持空字符串。
	* `axis_separators`：可选物理轴分组位置；普通连续张量省略。
* 返回值：对应的 Buffer 类型/声明对象。
* 使用注意：类型声明不分配、拷贝或初始化存储。传入 data、strides 或对齐约束时，调用者保证与实际存储一致；共享与私有类型不能作为任意 host 张量直接传入。
* 使用示例：
	```Python
	shared_type = T.SharedBuffer((128,), "float32")
	# 内核中实际分配共享存储时使用 T.alloc_shared((128,), "float32")
	```

## `T.LocalBuffer`

```Python
T.LocalBuffer(
    shape: ShapeType,
    dtype: DType = 'float32',
    data = None,
    strides = None,
    elem_offset = None,
    scope = None,
    align = None,
    offset_factor = None,
    buffer_type = '',
    axis_separators = None,
) -> Buffer
```

* 功能：声明线程私有 local Buffer 类型。
* 参数：
	* `shape`：参数的逻辑形状，单位为元素。
	* `dtype`：元素类型，例如 "float32"。
	* `data`：可选的已有数据指针；省略时建立参数绑定。
	* `strides`：各维物理步长，单位为元素，维数须与 shape 相同。
	* `elem_offset`：相对数据指针的元素偏移。
	* `scope`：存储作用域；None 使用该类型的默认作用域。
	* `align`：地址对齐约束，单位为字节；必须符合真实地址。
	* `offset_factor`：元素偏移的整除约束；0 使用默认规则。
	* `buffer_type`：可选 Buffer 类型标记，通常保持空字符串。
	* `axis_separators`：可选物理轴分组位置；普通连续张量省略。
* 返回值：对应的 Buffer 类型/声明对象。
* 使用注意：类型声明不分配、拷贝或初始化存储。传入 data、strides 或对齐约束时，调用者保证与实际存储一致；共享与私有类型不能作为任意 host 张量直接传入。
* 使用示例：
	```Python
	local_type = T.LocalBuffer((4,), "float32")
	# 内核中实际分配线程私有存储时使用 T.alloc_local((4,), "float32")
	```

## `T.FragmentBuffer`

```Python
T.FragmentBuffer(
    shape: ShapeType,
    dtype: DType = 'float32',
    data = None,
    strides = None,
    elem_offset = None,
    scope = None,
    align = None,
    offset_factor = None,
    buffer_type = '',
    axis_separators = None,
) -> Buffer
```

* 功能：声明 local.fragment Buffer 类型。
* 参数：
	* `shape`：参数的逻辑形状，单位为元素。
	* `dtype`：元素类型，例如 "float32"。
	* `data`：可选的已有数据指针；省略时建立参数绑定。
	* `strides`：各维物理步长，单位为元素，维数须与 shape 相同。
	* `elem_offset`：相对数据指针的元素偏移。
	* `scope`：存储作用域；None 使用该类型的默认作用域。
	* `align`：地址对齐约束，单位为字节；必须符合真实地址。
	* `offset_factor`：元素偏移的整除约束；0 使用默认规则。
	* `buffer_type`：可选 Buffer 类型标记，通常保持空字符串。
	* `axis_separators`：可选物理轴分组位置；普通连续张量省略。
* 返回值：对应的 Buffer 类型/声明对象。
* 使用注意：类型声明不分配、拷贝或初始化存储。传入 data、strides 或对齐约束时，调用者保证与实际存储一致；共享与私有类型不能作为任意 host 张量直接传入。
* 使用示例：
	```Python
	fragment_type = T.FragmentBuffer((16, 16), "float32")
	# 内核中分配分布式逻辑区域时使用 T.alloc_fragment((16, 16), "float32")
	```

## `T.ptr`

```Python
T.ptr(
    dtype: DType | None = None,
    storage_scope: str = 'global',
    *,
    is_size_var: bool = False,
) -> Var
```

* 功能：声明具有元素类型及地址空间的指针参数。
* 参数：
	* `dtype`：指向的元素类型；None 为无类型指针。
	* `storage_scope`：所指存储空间，默认 global。
	* `is_size_var`：是否使用 size-var 形式；通常保持 False。
* 返回值：指针变量/类型标注。
* 使用注意：裸指针本身不携带分配大小；建立视图后所有访问范围、对齐与存储生命周期仍由调用者保证。
* 使用示例：
	```Python
	@T.prim_func
	def ptr_copy(src: T.ptr("float32"), dst: T.ptr("float32")):
	    A = T.make_tensor(src, (128,), "float32")
	    B = T.make_tensor(dst, (128,), "float32")
	    with T.Kernel(1, threads=128):
	        T.copy(A, B, prefer_instruction="sync")
	```

## `T.Ref`

```Python
T.Ref(bufload: BufferLoad) -> None
```

* 功能：将 BufferLoad 表示的位置以引用形式传给宏。
* 参数：
	* `bufload`：要引用的缓冲区元素，不是该元素的普通数值副本。
* 返回值：引用对象。
* 使用注意：只引用有存储位置的元素；引用不能越过被引用存储的有效作用域，不提供原子性或跨线程同步。
* 使用示例：
	```Python
	@T.macro
	def increment(x):
	    x += 1

	@T.prim_func
	def update(B: T.Tensor((128,), "int32")):
	    with T.Kernel(1, threads=128):
	        i = T.get_thread_binding()
	        increment(T.Ref(B[i]))
	```

## `T.has_let_value`

```Python
T.has_let_value(var: Var) -> bool
```

* 功能：查询符号变量在当前构造帧中是否有绑定
* 参数：var 为构造中的符号变量。
* 返回值：bool。
* 使用注意：这是 host 构造期元数据查询，不读取设备变量当前运行值；未记录绑定时分别返回 False/None。
* 使用示例：
	```Python
	if T.has_let_value(var):
	    value = T.get_let_value(var)
	```

## `T.get_let_value`

```Python
T.get_let_value(var: Var) -> PrimExpr | None
```

* 功能：取得当前构造帧记录的符号绑定
* 参数：var 为构造中的符号变量。
* 返回值：PrimExpr | None。
* 使用注意：这是 host 构造期元数据查询，不读取设备变量当前运行值；未记录绑定时分别返回 False/None。
* 使用示例：
	```Python
	value = T.get_let_value(var)
	```
