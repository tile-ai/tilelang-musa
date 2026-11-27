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
