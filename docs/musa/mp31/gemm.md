# 矩阵乘与点积

## `T.sqmma_gemm`

```Python
T.sqmma_gemm(
    A: BufferLikeType,
    B: BufferLikeType,
    C: BufferLikeType,
    transpose_A: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = T.GemmWarpPolicy.Square,
    clear_accum: bool = False,
) -> Call
```

* 功能：显式发起 SQMMA，不自动等待。访问 C 或复用输入 shared 前调用 wait_sqmma；参与 squad 的线程须一致执行发起和等待。自动流水可继续管理 stage，手写 producer/consumer 协议仍由用户负责。
* 参数：
	* `A`：左输入逻辑区域。
	* `B`：右输入逻辑区域。
	* `C`：输出累加 fragment；形状满足矩阵乘结果。
	* `transpose_A`：是否按转置后的 A 参与计算。
	* `transpose_B`：是否按转置后的 B 参与计算。
	* `policy`：warp 分配策略，例如 T.GemmWarpPolicy.Square。
	* `clear_accum`：True 从零开始；False 在现有 C 上累加。
* 返回值：异步 SQMMA 操作表达式。
* 使用注意：参与 squad 的线程须一致执行 issue/wait；接口本身不自动等待。使用 C、覆盖 A/B shared 或向 producer 宣布 buffer 可复用前先 wait_sqmma；跨 squad 通知仍需要自己的 barrier。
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
	        T.sqmma_gemm(A_shared, B_shared, C_local, clear_accum=True)
	        T.wait_sqmma()  # 消费 C_local 或复用输入 shared 前完成计算
	        T.copy(C_local, C)
	# C=A@B；clear_accum=True 避免读取未初始化的累加器。
	```

## `T.wait_sqmma`

```Python
T.wait_sqmma() -> Call
```

* 功能：等待当前调用 squad 此前发起的 SQMMA 完成；不等待异步搬运，不替代跨 squad 的 shared 复用屏障。
* 参数：无。
* 返回值：等待操作表达式。
* 使用注意：只等待调用 squad 的 SQMMA 计算；不等待 copy/TME，也不自动通知 producer。wait_wgmma 当前仅支持 id=0。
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
	        T.sqmma_gemm(A_shared, B_shared, C_local, clear_accum=True)
	        T.wait_sqmma()  # 消费 C_local 或复用输入 shared 前完成计算
	        T.copy(C_local, C)
	# C=A@B；clear_accum=True 避免读取未初始化的累加器。
	```

## `T.wmma_gemm`

```Python
T.wmma_gemm(
    A: BufferLikeType,
    B: BufferLikeType,
    C: BufferLikeType,
    transpose_A: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = T.GemmWarpPolicy.Square,
    clear_accum: bool = False,
) -> Call
```

* 功能：显式执行同步 WMMA；支持满足指令布局的 shared 或 fragment 操作数。无需额外 wait_sqmma。
* 参数：
	* `A`：左输入逻辑区域。
	* `B`：右输入逻辑区域。
	* `C`：输出累加 fragment；形状满足矩阵乘结果。
	* `transpose_A`：是否按转置后的 A 参与计算。
	* `transpose_B`：是否按转置后的 B 参与计算。
	* `policy`：warp 分配策略，例如 T.GemmWarpPolicy.Square。
	* `clear_accum`：True 从零开始；False 在现有 C 上累加。
* 返回值：WMMA 操作表达式；结果写入 C。
* 使用注意：A/B 必须同为 shared 或同为 fragment，C 为 fragment；不支持混合存储作用域后静默回退。shared 形式需完整二维 32-bit 累加器及匹配的线性输入布局；操作同步完成，不需要 SQMMA wait。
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
	        T.wmma_gemm(A_shared, B_shared, C_local, clear_accum=True)
	        T.copy(C_local, C)
	# C=A@B；clear_accum=True 避免读取未初始化的累加器。
	```

## `T.wait_wgmma`

```Python
T.wait_wgmma(id: int) -> Call
```

* 功能：SQMMA 等待的兼容接口；新代码优先使用 wait_sqmma。
* 参数：
	* `id`：当前只支持 0。
* 返回值：等待操作表达式。
* 使用注意：只等待调用 squad 的 SQMMA 计算；不等待 copy/TME，也不自动通知 producer。wait_wgmma 当前仅支持 id=0。
* 使用示例：
	```Python
	T.wait_wgmma(0)
	```

## `T.warpgroup_commit_batch`

```Python
T.warpgroup_commit_batch() -> Call
```

* 功能：提交此前 TCE 矩阵操作。
* 参数：无。
* 返回值：提交或等待操作表达式。
* 使用注意：这些等待/分组属于计算或 LMA 流程，不能代替 copy/TME 的等待。tag 组与旧式 TCE/SQMMA wait 不要在同一内核混用；共享存储复用仍需正确的 producer/consumer 通知。
* 使用示例：
	```Python
	T.warpgroup_commit_batch()
	```

## `T.warpgroup_wait`

```Python
T.warpgroup_wait(num_mma: int) -> Call
```

* 功能：等待此前 TCE 矩阵操作。
* 参数：
	* `num_mma`：允许保留的操作数量；常规完全等待使用 0。
* 返回值：提交或等待操作表达式。
* 使用注意：这些等待/分组属于计算或 LMA 流程，不能代替 copy/TME 的等待。tag 组与旧式 TCE/SQMMA wait 不要在同一内核混用；共享存储复用仍需正确的 producer/consumer 通知。
* 使用示例：
	```Python
	T.warpgroup_wait(0)
	```

## `T.lma_wait`

```Python
T.lma_wait() -> Call
```

* 功能：等待此前异步 LMA 操作。
* 参数：无。
* 返回值：提交或等待操作表达式。
* 使用注意：这些等待/分组属于计算或 LMA 流程，不能代替 copy/TME 的等待。tag 组与旧式 TCE/SQMMA wait 不要在同一内核混用；共享存储复用仍需正确的 producer/consumer 通知。
* 使用示例：
	```Python
	T.lma_wait()
	```

## `T.tce_commit_group`

```Python
T.tce_commit_group(group_id: int)
```

* 功能：提交指定 tag 的 TCE 计算组；与异步 copy 的 tag 接口相互独立。
* 参数：
	* `group_id`：非负编译期 int32 组号；同一组的提交与等待须匹配。
* 返回值：提交或等待操作表达式。
* 使用注意：这些等待/分组属于计算或 LMA 流程，不能代替 copy/TME 的等待。tag 组与旧式 TCE/SQMMA wait 不要在同一内核混用；共享存储复用仍需正确的 producer/consumer 通知。
* 使用示例：
	```Python
	T.tce_commit_group(0)
	```

## `T.tce_wait_group`

```Python
T.tce_wait_group(group_id: int)
```

* 功能：等待指定 tag 的 TCE 计算组；同组提交与等待须成对，不与同一内核中的旧式 TCE 等待混用。
* 参数：
	* `group_id`：非负编译期 int32 组号；同一组的提交与等待须匹配。
* 返回值：提交或等待操作表达式。
* 使用注意：这些等待/分组属于计算或 LMA 流程，不能代替 copy/TME 的等待。tag 组与旧式 TCE/SQMMA wait 不要在同一内核混用；共享存储复用仍需正确的 producer/consumer 通知。
* 使用示例：
	```Python
	T.tce_wait_group(0)
	```

## `T.WarpSpecialize`

```Python
T.WarpSpecialize(*warp_group_idx) -> WarpSpecializeFrame
```

* 功能：显式选择由 128 个线性化线程构成的 warp group 作用域。用户负责组间通信和屏障计数；不能在仅部分线程进入的区域调用全 block 屏障。
* 参数：
	* `warp_group_idx`：一个或多个非负编译期 group 编号；0 选择线程 0～127，1 选择 128～255，以此类推。
* 返回值：with 使用的 warp specialization 作用域。
* 使用注意：按 128 个线性化线程选组。只进入某一组时不能调用要求整个 block 参与的屏障；用户需设置与 producer/consumer 参与数一致的 barrier。
* 使用示例：
	```Python
	with T.WarpSpecialize(0):
	    T.sqmma_gemm(A_shared, B_shared, C_local)
	    T.wait_sqmma()
	```

## `T.ws`

```Python
T.ws(*warp_group_idx) -> WarpSpecializeFrame
```

* 功能：WarpSpecialize 的简写。用户负责组间通信和屏障计数；不能在仅部分线程进入的区域调用全 block 屏障。
* 参数：
	* `warp_group_idx`：一个或多个非负编译期 group 编号；0 选择线程 0～127，1 选择 128～255，以此类推。
* 返回值：with 使用的 warp specialization 作用域。
* 使用注意：按 128 个线性化线程选组。只进入某一组时不能调用要求整个 block 参与的屏障；用户需设置与 producer/consumer 参与数一致的 barrier。
* 使用示例：
	```Python
	with T.ws(0):
	    T.sqmma_gemm(A_shared, B_shared, C_local)
	    T.wait_sqmma()
	```

## `T.gemm_sp`

```Python
T.gemm_sp(
    A_sparse: BufferLikeType | Var,
    E: BufferLikeType | Var,
    B: BufferLikeType | Var,
    C: BufferLikeType | Var,
    transpose_A: bool = False,
    transpose_E: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = T.GemmWarpPolicy.Square,
    clear_accum: bool = False,
    annotations: dict | None = None,
) -> Call
```

* 功能：执行压缩结构化稀疏矩阵乘；MP31 使用软件运算路径，不表示硬件稀疏 SQMMA。低精度数据采用 2:4，FP32 采用 1:2，元数据须与压缩存储对应。
* 参数：
	* `A_sparse`：按约定压缩后的左矩阵。
	* `E`：打包稀疏索引元数据。
	* `B`：右输入逻辑区域。
	* `C`：输出累加 fragment；形状满足矩阵乘结果。
	* `transpose_A`：是否按转置后的 A 参与计算。
	* `transpose_E`：是否转置元数据的逻辑布局。
	* `transpose_B`：是否按转置后的 B 参与计算。
	* `policy`：warp 分配策略，例如 T.GemmWarpPolicy.Square。
	* `clear_accum`：True 从零开始；False 在现有 C 上累加。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：稀疏矩阵乘操作表达式；结果写入 C。
* 使用注意：输入必须是真实按约定压缩的数据，E 的编码与 A_sparse 匹配；此接口不表示 MP31 原生稀疏 SQMMA，不能据接口名推定硬件吞吐。
* 使用示例：
	```Python
	T.gemm_sp(A_sparse, metadata, B_shared, C_local, clear_accum=True)
	```
