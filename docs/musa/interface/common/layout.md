# 逻辑布局与 MP31 矩阵布局

通用布局通过 `from tilelang.layout import Layout, Fragment` 使用；随后交给 T.annotate_layout。

## `Layout`

```Python
Layout(shape, forward_fn)
```

* 功能：定义逻辑索引到物理索引的映射，不分配存储，也不执行拷贝。
* 参数：
	* `shape`：逻辑形状，按各维元素数给出。
	* `forward_fn`：接收各维逻辑索引并返回物理索引的函数。
* 返回值：Layout 对象。
* 使用注意：映射必须覆盖有效逻辑域且不引入非预期物理重叠；构造 Layout 不会重新排列已经存在的数据。
* 使用示例：
	```Python
	layout = Layout((16, 16), lambda i, j: (j, i))
	```

## `Fragment`

```Python
Fragment(
    shape,
    forward_fn = None,
    forward_thread_fn = None,
    replicate = 1,
    forward_index_fn = None,
)
```

* 功能：定义逻辑元素在线程及线程私有存储中的分布。
* 参数：
	* `shape`：逻辑形状，按各维元素数给出。
	* `forward_fn`：同时提供线程及局部索引映射的可选函数；与拆分映射形式按接口约定使用。
	* `forward_thread_fn`：逻辑索引到线程编号的函数。
	* `replicate`：每个逻辑元素的复制数。
	* `forward_index_fn`：逻辑索引到线程局部索引的函数。
* 返回值：Fragment 对象。
* 使用注意：线程映射须落在实际参与线程内；replicate 表示相同值的副本，不应与 reducer 的不同部分值混淆。
* 使用示例：
	```Python
	fragment = Fragment((32, 4), forward_thread_fn=lambda i, j: i,
	                    forward_index_fn=lambda i, j: j)
	```

## `make_linear_layout`

```Python
make_linear_layout(buffer_or_load_or_region: BufferLikeType)
```

* 功能：构造行主序的连续物理布局。
* 参数：
	* `buffer_or_load_or_region`：用于提供形状的 Buffer 或 BufferLoad。
* 返回值：Layout、Fragment 或 PartialFragment 对象。
* 使用注意：复制值布局与部分归约布局不同：前者的副本应相等，后者的值需要 finalize 合并。指定布局前须核对线程数、逻辑形状和用途。
* 使用示例：
	```Python
	from tilelang.layout import make_linear_layout
	layout = make_linear_layout(A_shared)
	T.annotate_layout({A_shared: layout})
	```

## `make_fully_replicated_layout_fragment`

```Python
make_fully_replicated_layout_fragment(buffer: BufferLikeType, threads: int)
```

* 功能：将完整逻辑 fragment 复制到每个参与线程。
* 参数：
	* `buffer`：提供逻辑形状的 fragment Buffer。
	* `threads`：持有完整副本的线程数。
* 返回值：Layout、Fragment 或 PartialFragment 对象。
* 使用注意：复制值布局与部分归约布局不同：前者的副本应相等，后者的值需要 finalize 合并。指定布局前须核对线程数、逻辑形状和用途。
* 使用示例：
	```Python
	from tilelang.layout import make_fully_replicated_layout_fragment
	indices = T.alloc_fragment((8,), "int32")
	layout = make_fully_replicated_layout_fragment(indices, 128)
	T.annotate_layout({indices: layout})
	```

## `make_fully_replicated_partial_fragment`

```Python
make_fully_replicated_partial_fragment(shape, thread_extent) -> tilelang.layout.partial_fragment.PartialFragment
```

* 功能：构造每线程持有独立部分归约结果的布局。
* 参数：
	* `shape`：归约结果的逻辑形状。
	* `thread_extent`：参与的线程数。
* 返回值：Layout、Fragment 或 PartialFragment 对象。
* 使用注意：复制值布局与部分归约布局不同：前者的副本应相等，后者的值需要 finalize 合并。指定布局前须核对线程数、逻辑形状和用途。
* 使用示例：
	```Python
	from tilelang.layout import make_fully_replicated_partial_fragment
	partials = make_fully_replicated_partial_fragment((8,), 128)
	T.annotate_layout({reducer: partials})
	```

## `PartialFragment`

```Python
PartialFragment(
    shape,
    forward_fn = None,
    forward_thread_fn = None,
    replicate = 1,
    forward_index_fn = None,
    combine = None,
)
```

* 功能：描述 reducer 的每线程部分值布局；复制坐标可以表示不同加数，也可以分组表示相同副本。
* 参数：
	* `shape`：逻辑归约结果形状。
	* `forward_fn`：同时返回线程和线程内索引的映射函数。
	* `forward_thread_fn`：独立提供线程映射的函数。
	* `replicate`：每个逻辑结果的总副本数。
	* `forward_index_fn`：独立提供线程内索引的函数。
	* `combine`：每组需要合并的部分值数；None 等于 replicate。
* 返回值：PartialFragment 对象。
* 使用注意：combine 必须为正且整除 replicate；部分值不能当作已完成的结果读取，必须通过 finalize_reducer 写入独立结果。
* 使用示例：
	```Python
	from tilelang.layout import make_fully_replicated_partial_fragment
	layout = make_fully_replicated_partial_fragment((16,), 128)
	T.annotate_layout({reducer: layout})
	```

下列对象方法在 host 构造布局时调用。示例中 `layout = Layout((16, 16), lambda i, j: (j, i))`，`fragment = Fragment((32, 4), forward_thread_fn=lambda i, j: i, forward_index_fn=lambda i, j: j)`。

## `Layout.get_input_shape`

```Python
layout.get_input_shape()
```

* 功能：取得逻辑输入形状
* 参数：无。
* 返回值：维度表达式列表。
* 使用注意：只读取布局元数据，不读取 tensor。
* 使用示例：
	```Python
	print(layout.get_input_shape())
	```

## `Layout.get_output_shape`

```Python
layout.get_output_shape()
```

* 功能：取得物理输出形状
* 参数：无。
* 返回值：维度表达式列表。
* 使用注意：物理空间可能与逻辑维度数不同。
* 使用示例：
	```Python
	print(layout.get_output_shape())
	```

## `Layout.get_forward_vars`

```Python
layout.get_forward_vars()
```

* 功能：取得映射的符号输入变量
* 参数：无。
* 返回值：符号变量列表。
* 使用注意：用于组合或分析映射，不是设备中已经计算出的索引值。
* 使用示例：
	```Python
	print(layout.get_forward_vars())
	```

## `Layout.get_forward_index`

```Python
layout.get_forward_index()
```

* 功能：取得符号前向映射
* 参数：无。
* 返回值：物理索引表达式列表。
* 使用注意：与 get_forward_vars 中的输入变量对应。
* 使用示例：
	```Python
	print(layout.get_forward_index())
	```

## `Layout.get_linearized_forward_index`

```Python
layout.get_linearized_forward_index()
```

* 功能：取得线性化物理索引表达式
* 参数：无。
* 返回值：PrimExpr。
* 使用注意：单位是布局元素，不自动乘 dtype 字节数。
* 使用示例：
	```Python
	print(layout.get_linearized_forward_index())
	```

## `Layout.map_forward_index`

```Python
layout.map_forward_index(indices)
```

* 功能：将具体逻辑索引代入物理映射
* 参数：indices 为与输入维数一致的索引表达式列表。
* 返回值：物理索引表达式列表。
* 使用注意：索引应在逻辑定义域内。
* 使用示例：
	```Python
	print(layout.map_forward_index([1, 2]))
	```

## `Layout.map_linearized_forward_index`

```Python
layout.map_linearized_forward_index(indices)
```

* 功能：计算逻辑索引对应的线性物理位置
* 参数：indices 为逻辑索引列表。
* 返回值：PrimExpr。
* 使用注意：返回的是元素位置，不是可直接解引用的地址。
* 使用示例：
	```Python
	print(layout.map_linearized_forward_index([1, 2]))
	```

## `Layout.repeat`

```Python
layout.repeat(dim: int, factor: int) -> Layout
```

* 功能：沿一个逻辑维复制布局
* 参数：dim 为输入轴，允许负索引；factor 为正整数。
* 返回值：新的 Layout；factor=1 可返回原对象。
* 使用注意：新的物理映射增加表示复制组的维度，不是把已有数据复制 factor 次。Fragment 同名方法参数不同。
* 使用示例：
	```Python
	larger = layout.repeat(dim=0, factor=2)
	print(larger.get_input_shape())
	```

## `Layout.expand`

```Python
layout.expand(leading_shape) -> Layout
```

* 功能：在已有布局前增加逻辑维度
* 参数：leading_shape 为前导维度形状。
* 返回值：新 Layout。
* 使用注意：扩展只构造映射，不分配缓冲区。
* 使用示例：
	```Python
	expanded = layout.expand([2])
	```

## `Layout.inverse`

```Python
layout.inverse() -> Layout
```

* 功能：构造可逆布局的逆映射
* 参数：无。
* 返回值：逆 Layout。
* 使用注意：原映射必须可逆；非一一映射不能凭此恢复丢失的信息。
* 使用示例：
	```Python
	inverse = layout.inverse()
	```

## `Layout.reshape`

```Python
layout.reshape(shape, rescale_num=1, rescale_den=1) -> Layout
```

* 功能：调整布局的逻辑输入形状
* 参数：shape 为新形状；rescale_num/rescale_den 用于元素大小变化的比例。
* 返回值：新 Layout。
* 使用注意：形状与比例必须与实际存储解释一致；不是 dtype 转换或数据搬运。
* 使用示例：
	```Python
	reshaped = layout.reshape((256,))
	```

## `Layout.is_equal`

```Python
layout.is_equal(other) -> bool
```

* 功能：比较两个布局是否等价
* 参数：other 为待比较 Layout。
* 返回值：bool。
* 使用注意：比较映射关系，不比较所绑定缓冲区中的数值。
* 使用示例：
	```Python
	assert layout.is_equal(layout)
	```

## `Layout.map_region_bounds`

```Python
layout.map_region_bounds(region)
```

* 功能：取得逻辑区域对应的物理包围区域
* 参数：region 为每个逻辑维对应的 tvm.ir.Range 列表。
* 返回值：每个物理维的 Range 列表。
* 使用注意：包围区域不保证其中所有点都实际被逻辑区域访问。
* 使用示例：
	```Python
	from tilelang import tvm
	bounds = layout.map_region_bounds([tvm.ir.Range(0, 4), tvm.ir.Range(0, 8)])
	```

## `Layout.__call__`

```Python
layout(*indices)
```

* 功能：使用调用形式计算前向索引
* 参数：indices 为各维逻辑索引。
* 返回值：物理索引表达式列表。
* 使用注意：与 map_forward_index 的用途相同，不读取存储。
* 使用示例：
	```Python
	print(layout(1, 2))
	```

## `Layout.index`

```Python
layout.index
```

* 功能：读取布局的前向映射索引
* 参数：只读属性。
* 返回值：物理索引表达式或列表。
* 使用注意：它们是符号元数据，不是 runtime tensor。
* 使用示例：
	```Python
	print(layout.index)
	```

## `Fragment.get_thread_size`

```Python
fragment.get_thread_size()
```

* 功能：查询布局参与线程维的范围
* 参数：无。
* 返回值：线程范围表达式。
* 使用注意：须与实际 Kernel 中可用线程数相容。
* 使用示例：
	```Python
	print(fragment.get_thread_size())
	```

## `Fragment.map_forward_thread`

```Python
fragment.map_forward_thread(indices)
```

* 功能：计算逻辑元素所属线程
* 参数：indices 为逻辑索引列表。
* 返回值：线程索引表达式。
* 使用注意：有复制时还需考虑复制维的含义；不是执行线程间通信。
* 使用示例：
	```Python
	print(fragment.map_forward_thread([0, 1]))
	```

## `Fragment.repeat`

```Python
fragment.repeat(repeats, repeat_on_thread=False, lower_dim_first=True) -> Fragment
```

* 功能：扩展 fragment 的迭代空间
* 参数：repeats 为重复形状；repeat_on_thread 控制是否扩在线程维；lower_dim_first 控制维度优先顺序。
* 返回值：新 Fragment。
* 使用注意：与 Layout.repeat(dim, factor) 签名不同；扩线程维后检查总线程数。
* 使用示例：
	```Python
	expanded_fragment = fragment.repeat([2, 1])
	```

## `Fragment.replicate`

```Python
fragment.replicate(replicate: int) -> Fragment
```

* 功能：为 fragment 增加值的复制
* 参数：replicate 为复制因子。
* 返回值：新 Fragment。
* 使用注意：复制值应一致；归约部分值应使用 PartialFragment 并 finalize。
* 使用示例：
	```Python
	replicated = fragment.replicate(2)
	```

## `Fragment.condense_rep_var`

```Python
fragment.condense_rep_var() -> Fragment
```

* 功能：合并布局中的复制变量
* 参数：无。
* 返回值：新 Fragment。
* 使用注意：只改映射表达，不插入归约，也不把不同线程的部分值自动合并。
* 使用示例：
	```Python
	condensed = fragment.condense_rep_var()
	```

## `Fragment.thread`

```Python
fragment.thread
```

* 功能：读取线程映射的符号表达式
* 参数：只读属性。
* 返回值：PrimExpr。
* 使用注意：用于分析映射，不是当前执行线程 ID 的查询。
* 使用示例：
	```Python
	print(fragment.thread)
	```

## `Fragment.is_equal`

```Python
fragment.is_equal(other) -> bool
```

* 功能：比较 fragment 映射是否等价
* 参数：other 为 Fragment。
* 返回值：bool。
* 使用注意：只比较映射，不检验数据副本是否在运行时相同。
* 使用示例：
	```Python
	assert fragment.is_equal(fragment)
	```

## `PartialFragment.from_fragment`

```Python
PartialFragment.from_fragment(fragment) -> PartialFragment
```

* 功能：把已有 fragment 映射解释为部分归约布局
* 参数：fragment 为已有 Fragment。
* 返回值：PartialFragment。
* 使用注意：改变的是布局语义，不会生成归约操作；仍需正确初始化、更新和 finalize。
* 使用示例：
	```Python
	partial = PartialFragment.from_fragment(fragment)
	```

## `PartialFragment.as_post_collective`

```Python
partial.as_post_collective() -> Fragment
```

* 功能：取得完成跨线程合并后的结果布局
* 参数：无。
* 返回值：Fragment。
* 使用注意：只构造布局，不执行 collective；必须实际调用相应归约 finalize，不能用类型变换跳过计算。
* 使用示例：
	```Python
	result_layout = partial.as_post_collective()
	```

## `tilelang.tools.plot_layout`

```Python
plot_layout(layout, save_directory="./tmp", name="layout", colormap=None,
            verbose=False, formats="pdf", view="input", grid_shape=None)
```

* 功能：绘制 Layout 或 Fragment 的逻辑与物理映射
* 参数：layout 为布局对象；save_directory/name 为路径及文件名；colormap 为配色；verbose 控制文本；formats 为输出格式；view 选择 input/output；grid_shape 控制绘图网格。
* 返回值：None，写出图形文件。
* 使用注意：需要绘图依赖，支持的维度和视图受绘图方式限制；图形不替代布局合法性检查。
* 使用示例：
	```Python
	from tilelang.layout import Layout
	from tilelang.tools import plot_layout
	layout = Layout((16, 16), lambda i, j: (j, i))
	plot_layout(layout, formats="svg", save_directory="./artifacts")
	```
