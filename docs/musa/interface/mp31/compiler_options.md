# 编译选项

## `tl.disable_musa_double_barrier`

```Python
tilelang.compile(
    func,
    target="musa",
    pass_configs={"tl.disable_musa_double_barrier": False},
)
```

- 功能：控制自动 warp specialization 是否使用双 barrier 同步，规避 MP31 上同一 barrier ID 的不同 phase 等待可能被提前唤醒的问题。
- 参数：布尔值，默认 `False`。`False` 启用规避，`True` 关闭规避。
- 返回值：该选项不单独返回值；`tilelang.compile` 返回编译后的 kernel。
- 使用注意：
  - MP31 上应保留默认值或显式设置 `False`；关闭规避可能导致计算结果错误。
  - 每个逻辑流水级使用两套物理 barrier，shared buffer 的流水级数保持不变。
  - 只作用于自动 warp specialization；手动划分 producer、consumer 时，用户仍需自行安排同步。
  - 超过硬件 barrier 资源上限时编译报错，不能通过关闭此选项保证正确性。
  - 其他 MUSA 架构不会因此启用 MP31 自动 WS。
- 使用示例：

	```Python
	import torch
	import tilelang
	import tilelang.language as T

	@T.prim_func
	def accumulate(A: T.Tensor((8, 32, 72), T.float16), C: T.Tensor((32, 64), T.float32)):
	    with T.Kernel(1, threads=128):
	        shared = T.alloc_shared((32, 64), T.float16)
	        total = T.alloc_fragment((32, 64), T.float32)
	        T.clear(total)
	        for k in T.Pipelined(8, num_stages=2):
	            T.copy(A[k, :, :64], shared)
	            for i, j in T.Parallel(32, 64):
	                total[i, j] += T.cast(shared[i, j], T.float32)
	        T.copy(total, C)

	compiled = tilelang.compile(
	    accumulate,
	    target="musa",
	    out_idx=[1],
	    pass_configs={
	        "tl.disable_warp_specialized": False,
	        "tl.disable_musa_double_barrier": False,
	    },
	)
	a = torch.ones((8, 32, 72), device="musa", dtype=torch.float16)
	c = compiled(a)
	# 自动同步保证每次累加读取对应流水级的数据，输出的每个元素均为 8。
	torch.testing.assert_close(c, torch.full_like(c, 8), atol=0, rtol=0)
	```

公共编译参数的设置方式见[公共编译选项](../common/compiler_options.md)。以下 `func` 为已定义的 PrimFunc。

## `tl.disable_warp_specialized`

```Python
pass_configs = {"tl.disable_warp_specialized": True}
```

* 功能：关闭 MP31 自动 warp specialization
* 参数：bool；默认 False。
* 返回值：不单独返回值。
* 使用注意：False 允许编译器在满足条件时划分 producer/consumer；不保证每个流水循环都能自动 WS。用户显式 WarpSpecialize 的同步仍由用户负责。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_warp_specialized": True})
	```

## `tl.disable_sqmma`

```Python
pass_configs = {"tl.disable_sqmma": True}
```

* 功能：禁止普通 T.gemm 自动选择 SQMMA
* 参数：bool；默认 False。
* 返回值：不单独返回值。
* 使用注意：不修改显式 T.sqmma_gemm 的选择；关闭后只在其他实现条件满足时采用 WMMA/FMA，否则编译报错。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_sqmma": True})
	```

## `tl.disable_wmma`

```Python
pass_configs = {"tl.disable_wmma": True}
```

* 功能：禁止普通 T.gemm 自动选择 WMMA
* 参数：bool；默认 False。
* 返回值：不单独返回值。
* 使用注意：不修改显式 T.wmma_gemm 的选择；与禁用 SQMMA 同时设置也不保证所有输入都可用 FMA。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.disable_wmma": True})
	```

## `tl.enable_musa_tma_prefetch`

```Python
pass_configs = {"tl.enable_musa_tma_prefetch": True}
```

* 功能：在内核前部预取 MP31 tensor TME descriptor
* 参数：bool；默认 False。
* 返回值：不单独返回值。
* 使用注意：仅对使用 descriptor 的适用路径有意义；不预先搬入张量数据，不代替 TME 发起或等待，也不用于无 tensor descriptor 的 bulk 搬运。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.enable_musa_tma_prefetch": True})
	```

## `tl.musa_smem_budget_guard`

```Python
pass_configs = {"tl.musa_smem_budget_guard": True}
```

* 功能：在 MP31 编译期检查内核动态与静态共享内存总用量是否超过 192 KiB 硬件上限
* 参数：bool；默认 True。
* 返回值：不单独返回值。
* 使用注意：默认在超限时发出 `ResourceWarning`，配合 `tl.musa_smem_budget_strict=True` 可在编译期直接抛出 `ValueError`；设为 False 可关闭该检查。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={"tl.musa_smem_budget_guard": True})
	```

## `tl.musa_smem_budget_strict`

```Python
pass_configs = {"tl.musa_smem_budget_strict": True}
```

* 功能：控制 MP31 共享内存超限时是否直接以 `ValueError` 中止编译
* 参数：bool；默认 False。
* 返回值：不单独返回值。
* 使用注意：仅在 `tl.musa_smem_budget_guard` 为 True 时生效；设为 True 可在启动内核前尽早拦截超限配置。
* 使用示例：
	```Python
	kernel = tilelang.compile(func, target="musa",
	    pass_configs={
	        "tl.musa_smem_budget_guard": True,
	        "tl.musa_smem_budget_strict": True,
	    })
	```
