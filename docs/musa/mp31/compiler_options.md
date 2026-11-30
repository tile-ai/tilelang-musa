# 编译选项

## PassConfigKey.TL_DISABLE_MUSA_DOUBLE_BARRIER

```Python
tilelang.compile(
    func,
    target="musa",
    pass_configs={tilelang.PassConfigKey.TL_DISABLE_MUSA_DOUBLE_BARRIER: False},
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
	        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False,
	        tilelang.PassConfigKey.TL_DISABLE_MUSA_DOUBLE_BARRIER: False,
	    },
	)
	a = torch.ones((8, 32, 72), device="musa", dtype=torch.float16)
	c = compiled(a)
	# 自动同步保证每次累加读取对应流水级的数据，输出的每个元素均为 8。
	torch.testing.assert_close(c, torch.full_like(c, 8), atol=0, rtol=0)
	```
