# 逻辑布局与 MP31 矩阵布局

MP31 布局通过 `import tilelang.musa.layout as ML` 使用；随后交给 T.annotate_layout。

## `ML.make_mp31_sqmma_shared_ab`

```Python
ML.make_mp31_sqmma_shared_ab(buffer: BufferLikeType, k_major: bool = True)
```

* 功能：构造 SQMMA 输入 shared 布局，满足操作数的主序及 leading stride 约束。
* 参数：
	* `buffer`：要应用该布局的 Buffer 或区域。
	* `k_major`：True 表示 K 连续方向，False 使用另一主序。
* 返回值：布局对象；通过 T.annotate_layout 应用。
* 使用注意：buffer 的类型、形状、主序、warp 分配和指令形状须一致；显式布局不会自动执行数据转换，使用该布局的 copy 与 GEMM 必须按同一映射访问。
* 使用示例：
	```Python
	layout = ML.make_mp31_sqmma_shared_ab(A_shared, k_major=True)
	```

## `ML.make_mp31_sqmma_fragment_c`

```Python
ML.make_mp31_sqmma_fragment_c(
    buffer: BufferLikeType,
    warp_m: int,
    warp_n: int,
    inst_shape: tuple[int, int, int] | list[int] | None = None,
)
```

* 功能：构造 SQMMA 的 C fragment 分布；线程配置、数据类型和指令形状须相互匹配。
* 参数：
	* `buffer`：要应用该布局的 Buffer 或区域。
	* `warp_m`：M 方向的 warp 分配参数。
	* `warp_n`：N 方向的 warp 分配参数。
	* `inst_shape`：矩阵指令的 (M, N, K) 形状；SQMMA 可省略以使用默认形状。
* 返回值：布局对象；通过 T.annotate_layout 应用。
* 使用注意：buffer 的类型、形状、主序、warp 分配和指令形状须一致；显式布局不会自动执行数据转换，使用该布局的 copy 与 GEMM 必须按同一映射访问。
* 使用示例：
	```Python
	layout = ML.make_mp31_sqmma_fragment_c(C_local, warp_m=2, warp_n=2)
	```

## `ML.make_mp31_wmma_fragment_a`

```Python
ML.make_mp31_wmma_fragment_a(
    buffer: BufferLikeType,
    warp_m: int,
    warp_n: int,
    element_size: int,
    transposed: bool,
    inst_shape: tuple[int, int, int] | list[int],
)
```

* 功能：构造 WMMA 的 A fragment 分布；线程配置、数据类型和指令形状须相互匹配。
* 参数：
	* `buffer`：要应用该布局的 Buffer 或区域。
	* `warp_m`：M 方向的 warp 分配参数。
	* `warp_n`：N 方向的 warp 分配参数。
	* `element_size`：操作数元素位数，与 buffer 数据类型一致。
	* `transposed`：是否按转置的操作数视图解释布局。
	* `inst_shape`：矩阵指令的 (M, N, K) 形状；SQMMA 可省略以使用默认形状。
* 返回值：布局对象；通过 T.annotate_layout 应用。
* 使用注意：buffer 的类型、形状、主序、warp 分配和指令形状须一致；显式布局不会自动执行数据转换，使用该布局的 copy 与 GEMM 必须按同一映射访问。
## `ML.make_mp31_wmma_fragment_b`

```Python
ML.make_mp31_wmma_fragment_b(
    buffer: BufferLikeType,
    warp_m: int,
    warp_n: int,
    element_size: int,
    transposed: bool,
    inst_shape: tuple[int, int, int] | list[int],
)
```

* 功能：构造 WMMA 的 B fragment 分布；线程配置、数据类型和指令形状须相互匹配。
* 参数：
	* `buffer`：要应用该布局的 Buffer 或区域。
	* `warp_m`：M 方向的 warp 分配参数。
	* `warp_n`：N 方向的 warp 分配参数。
	* `element_size`：操作数元素位数，与 buffer 数据类型一致。
	* `transposed`：是否按转置的操作数视图解释布局。
	* `inst_shape`：矩阵指令的 (M, N, K) 形状；SQMMA 可省略以使用默认形状。
* 返回值：布局对象；通过 T.annotate_layout 应用。
* 使用注意：buffer 的类型、形状、主序、warp 分配和指令形状须一致；显式布局不会自动执行数据转换，使用该布局的 copy 与 GEMM 必须按同一映射访问。
## `ML.make_mp31_wmma_fragment_c`

```Python
ML.make_mp31_wmma_fragment_c(
    buffer: BufferLikeType,
    warp_m: int,
    warp_n: int,
    inst_shape: tuple[int, int, int] | list[int],
)
```

* 功能：构造 WMMA 的 C fragment 分布；线程配置、数据类型和指令形状须相互匹配。
* 参数：
	* `buffer`：要应用该布局的 Buffer 或区域。
	* `warp_m`：M 方向的 warp 分配参数。
	* `warp_n`：N 方向的 warp 分配参数。
	* `inst_shape`：矩阵指令的 (M, N, K) 形状；SQMMA 可省略以使用默认形状。
* 返回值：布局对象；通过 T.annotate_layout 应用。
* 使用注意：buffer 的类型、形状、主序、warp 分配和指令形状须一致；显式布局不会自动执行数据转换，使用该布局的 copy 与 GEMM 必须按同一映射访问。
## `ML.make_sqmma_swizzled_layout`

```Python
ML.make_sqmma_swizzled_layout(
    buffer: BufferLikeType,
    continuity: int = None,
    k_major: bool = True,
    swizzle_granularity: int = 0,
)
```

* 功能：构造兼容的 SQMMA shared 操作数布局，可用 continuity 指定行内 panel；每个 panel 行宽不超过 256 字节。
* 参数：
	* `buffer`：要应用该布局的 Buffer 或区域。
	* `continuity`：连续 panel 的元素宽度；None 为完整行。不能超过行宽，且须满足 panel 整除和对齐条件。
	* `k_major`：True 表示 K 连续方向，False 使用另一主序。
	* `swizzle_granularity`：可选 swizzle 字节粒度；0 使用默认值，其余须满足支持的粒度及数据类型要求。
* 返回值：布局对象；通过 T.annotate_layout 应用。
* 使用注意：buffer 的类型、形状、主序、warp 分配和指令形状须一致；显式布局不会自动执行数据转换，使用该布局的 copy 与 GEMM 必须按同一映射访问。continuity 以元素计，panel 行宽不超过 256 字节并须满足整除/对齐约束。
* 使用示例：
	```Python
	layout = ML.make_sqmma_swizzled_layout(A_shared, continuity=64)
	```

## `make_wmma_a_permutation_layout`

```Python
make_wmma_a_permutation_layout(
    block_m: int,
    block_n: int,
    block_k: int,
    *,
    threads: int = 128,
    dtype: str = 'float16',
    accum_dtype: str = 'float32',
    transpose_A: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    m_permutation: Callable | None = None,
) -> Fragment
```

* 功能：构造 WMMA A 操作数布局，可对逻辑 M 空间轴进行置换，并推导对应累加器布局。
* 参数：
	* `block_m`：GEMM tile 的 M 大小。
	* `block_n`：GEMM tile 的 N 大小。
	* `block_k`：GEMM tile 的 K 大小。
	* `threads`：参与 GEMM 的线程数。
	* `dtype`：A/B 的元素类型。
	* `accum_dtype`：C 的累加类型。
	* `transpose_A`：A 的转置属性。
	* `transpose_B`：B 的转置属性。
	* `policy`：与实际 GEMM 相同的 warp 分配策略。
	* `m_permutation`：逻辑空间轴到原生布局槽位的双射函数；None 为原生布局。
* 返回值：Fragment 布局对象。
* 使用注意：构造时必须处于有效 MUSA target 上下文；形状、线程数、类型、转置与 policy 必须和 GEMM 一致。非恒等置换仅支持完整 FP16/BF16 寄存器 A/B、FP32 C，并须是可证明有界双射；不能改变 K 轴或复制 warp 所有权。
* 使用示例：
	```Python
	from tilelang.musa import make_wmma_a_permutation_layout

	with tilelang.tvm.target.Target({"kind": "musa", "arch": "mp_31"}):
	    operand_layout = make_wmma_a_permutation_layout(
	        32, 32, 16, threads=128, dtype="float16",
	        policy=T.GemmWarpPolicy.FullRow,
	        m_permutation=lambda x: x // 8 * 8 + x % 4 * 2 + x % 8 // 4,
	    )

	@T.prim_func
	def permuted_matmul(A: T.Tensor((32, 16), "float16"),
	                    B: T.Tensor((16, 32), "float16"),
	                    C: T.Tensor((32, 32), "float32")):
	    with T.Kernel(1, threads=128):
	        a = T.alloc_fragment((32, 16), "float16")
	        b = T.alloc_fragment((16, 32), "float16")
	        c = T.alloc_fragment((32, 32), "float32")
	        T.annotate_layout({a: operand_layout})
	        T.copy(A, a)
	        T.copy(B, b)
	        T.gemm(a, b, c, policy=T.GemmWarpPolicy.FullRow, clear_accum=True)
	        T.copy(c, C)
	# 置换改变物理存放位置，逻辑结果仍为 C=A@B；不手动覆盖 C 的推导布局。
	```

## `make_wmma_b_permutation_layout`

```Python
make_wmma_b_permutation_layout(
    block_m: int,
    block_n: int,
    block_k: int,
    *,
    threads: int = 128,
    dtype: str = 'float16',
    accum_dtype: str = 'float32',
    transpose_A: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    n_permutation: Callable | None = None,
) -> Fragment
```

* 功能：构造 WMMA B 操作数布局，可对逻辑 N 空间轴进行置换，并推导对应累加器布局。
* 参数：
	* `block_m`：GEMM tile 的 M 大小。
	* `block_n`：GEMM tile 的 N 大小。
	* `block_k`：GEMM tile 的 K 大小。
	* `threads`：参与 GEMM 的线程数。
	* `dtype`：A/B 的元素类型。
	* `accum_dtype`：C 的累加类型。
	* `transpose_A`：A 的转置属性。
	* `transpose_B`：B 的转置属性。
	* `policy`：与实际 GEMM 相同的 warp 分配策略。
	* `n_permutation`：逻辑空间轴到原生布局槽位的双射函数；None 为原生布局。
* 返回值：Fragment 布局对象。
* 使用注意：构造时必须处于有效 MUSA target 上下文；形状、线程数、类型、转置与 policy 必须和 GEMM 一致。非恒等置换仅支持完整 FP16/BF16 寄存器 A/B、FP32 C，并须是可证明有界双射；不能改变 K 轴或复制 warp 所有权。
* 使用示例：
	```Python
	from tilelang.musa import make_wmma_b_permutation_layout

	with tilelang.tvm.target.Target({"kind": "musa", "arch": "mp_31"}):
	    operand_layout = make_wmma_b_permutation_layout(
	        32, 32, 16, threads=128, dtype="float16",
	        policy=T.GemmWarpPolicy.FullRow,
	        n_permutation=lambda x: x // 8 * 8 + x % 4 * 2 + x % 8 // 4,
	    )

	@T.prim_func
	def permuted_matmul(A: T.Tensor((32, 16), "float16"),
	                    B: T.Tensor((16, 32), "float16"),
	                    C: T.Tensor((32, 32), "float32")):
	    with T.Kernel(1, threads=128):
	        a = T.alloc_fragment((32, 16), "float16")
	        b = T.alloc_fragment((16, 32), "float16")
	        c = T.alloc_fragment((32, 32), "float32")
	        T.annotate_layout({b: operand_layout})
	        T.copy(A, a)
	        T.copy(B, b)
	        T.gemm(a, b, c, policy=T.GemmWarpPolicy.FullRow, clear_accum=True)
	        T.copy(c, C)
	# 置换改变物理存放位置，逻辑结果仍为 C=A@B；不手动覆盖 C 的推导布局。
	```
