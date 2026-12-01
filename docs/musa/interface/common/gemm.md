# 矩阵乘与点积

## `T.gemm`

```Python
T.gemm(
    A: Buffer | BufferLoad | BufferRegion,
    B: Buffer | BufferLoad | BufferRegion,
    C: Buffer | BufferLoad | BufferRegion,
    transpose_A: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = T.GemmWarpPolicy.Square,
    clear_accum: bool = False,
    annotations: dict | None = None,
    *,
    wg_wait: int = 0,
) -> PrimExpr
```

* 功能：执行矩阵乘累加；自动选择适用的 SQMMA、WMMA 或普通 FMA。默认返回前由编译器安排所需等待。
* 参数：
	* `A`：左输入逻辑区域。
	* `B`：右输入逻辑区域。
	* `C`：输出累加 fragment；形状满足矩阵乘结果。
	* `transpose_A`：是否按转置后的 A 参与计算。
	* `transpose_B`：是否按转置后的 B 参与计算。
	* `policy`：warp 分配策略，取值见下方 T.GemmWarpPolicy。
	* `clear_accum`：True 从零开始；False 在现有 C 上累加。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
	* `wg_wait`：0 保持自动等待；-1 使用显式异步 SQMMA，用户须调用 wait_sqmma。仅支持 0 或 -1；-1 不与额外 annotations 混用。
* 返回值：矩阵乘操作表达式；结果写入 C。
* 使用注意：clear_accum=False 前须先初始化 C；transpose 改变逻辑参与矩阵形状。MP31 的 shared 输入也可使用覆盖完整列宽的合法行区域，无需为该行区域单独创建 alias。wg_wait=-1 仅用于可实现的显式 SQMMA，消费 C 或复用 A/B shared 前必须 wait_sqmma。
* 使用示例：
	```Python
	@T.prim_func
	def matmul(A: T.Tensor((64, 64), "float16"),
	           B: T.Tensor((64, 64), "float16"),
	           C: T.Tensor((64, 64), "float32")):
	    with T.Kernel(1, threads=128):
	        A_shared = T.alloc_shared((64, 64), "float16")
	        B_shared = T.alloc_shared((64, 64), "float16")
	        C_local = T.alloc_fragment((64, 64), "float32")
	        T.copy(A, A_shared)
	        T.copy(B, B_shared)
	        T.gemm(A_shared, B_shared, C_local, clear_accum=True)
	        T.copy(C_local, C)
	# C=A@B；clear_accum=True 避免读取未初始化的累加器。
	```

## `T.GemmWarpPolicy`

```Python
T.GemmWarpPolicy.Square
T.GemmWarpPolicy.FullRow
T.GemmWarpPolicy.FullCol
```

* 功能：选择 GEMM 在矩阵 M、N 方向的 warp 分配策略。
* 参数：这是枚举，不需要构造参数；通过 GEMM 的 `policy` 参数使用。
* 返回值：对应的策略枚举值。
* 使用注意：策略不改变 `T.Kernel` 启动的线程总数，也不直接强制选择 SQMMA 或 WMMA。实际 warp 分配仍须满足计算路径、tile 形状及线程数的约束，不能假定任意策略与形状组合都合法；性能需要在相同输入上测量。

| 策略 | 含义 |
| --- | --- |
| `Square` | 默认策略，结合矩阵形状选择较均衡的 M、N 方向分配 |
| `FullRow` | 优先沿 M 方向分配 warp，在适用约束内确定分配方式 |
| `FullCol` | 优先沿 N 方向分配 warp，在适用约束内确定分配方式 |

* 使用示例：
	```Python
	import torch
	import torch_musa
	import tilelang
	import tilelang.language as T

	def make_matmul(policy):
	    @T.prim_func
	    def matmul(A: T.Tensor((64, 64), "float16"),
	               B: T.Tensor((64, 64), "float16"),
	               C: T.Tensor((64, 64), "float32")):
	        with T.Kernel(1, threads=128):
	            a = T.alloc_shared((64, 64), "float16")
	            b = T.alloc_shared((64, 64), "float16")
	            c = T.alloc_fragment((64, 64), "float32")
	            T.copy(A, a)
	            T.copy(B, b)
	            T.gemm(a, b, c, policy=policy, clear_accum=True)
	            T.copy(c, C)
	    return matmul

	a = torch.ones((64, 64), device="musa", dtype=torch.float16)
	b = torch.ones_like(a)
	for policy in (T.GemmWarpPolicy.Square,
	               T.GemmWarpPolicy.FullRow,
	               T.GemmWarpPolicy.FullCol):
	    kernel = tilelang.compile(make_matmul(policy), target="musa", out_idx=[2])
	    c = kernel(a, b)
	    torch.testing.assert_close(c, torch.full_like(c, 64), atol=0, rtol=0)
	# 三种策略在这个配置上均计算 C=A@B；每个输出元素均为 64。
	```

## `T.dp4a`

```Python
T.dp4a(
    A: BufferLikeType,
    B: BufferLikeType,
    C: BufferLikeType,
) -> PrimExpr
```

* 功能：将成组的 4 个 8-bit 整数乘积累加到 int32 输出；源逻辑区域及累加布局须匹配。
* 参数：
	* `A`：左 int8/uint8 输入区域。
	* `B`：右 int8/uint8 输入区域。
	* `C`：int32 累加目标区域。
* 返回值：点积累加操作表达式。
* 使用注意：输入是成组的 8-bit 整数，累加值是 int32；调用前先初始化 C。按真实有符号/无符号类型解释输入，不能把浮点数据原样当作整数乘法。
* 使用示例：
	```Python
	T.dp4a(A_local, B_local, C_local)
	```
