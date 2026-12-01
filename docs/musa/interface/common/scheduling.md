# 元编程与 tile 调度

这些接口在 Python 构造内核时组织设备表达式，不是设备上的 Python 对象。需要手动 warp 分工时使用[MP31 同步接口](../mp31/synchronization.md)中的 `T.WarpSpecialize`。

## `T.inline`

```Python
T.inline(func)
```

* 功能：把类方法展开到调用处的设备 IR
* 参数：func 为方法定义，可作为装饰器使用。
* 返回值：可绑定到实例的内联方法。
* 使用注意：存储状态使用已分配的 Buffer，例如 self.value[0]；不是动态 Python 方法调用，也不生成额外 kernel。
* 使用示例：
	```Python
	@T.meta_class
	class Counter:
	    def __init__(self):
	        self.value = T.alloc_var("int32", init=0)
	
	    @T.inline
	    def advance(self):
	        self.value[0] += 1
	
	@T.prim_func
	def count(B: T.Tensor((32,), "int32")):
	    with T.Kernel(1, threads=32):
	        c = Counter()
	        for _ in T.serial(3):
	            c.advance()
	        B[T.get_thread_binding()] = c.value[0]
	# 每个线程分别维护 Counter，输出的每个元素均为 3。
	```

## `T.meta_class`

```Python
T.meta_class(cls)
```

* 功能：定义构造期的有状态内核辅助类
* 参数：cls 为 Python 类。
* 返回值：包装后的类。
* 使用注意：直接包含 Buffer store 的方法自动内联；只通过嵌套调用发出 IR 的方法需要显式 T.inline。对象状态应在有效内核作用域中分配；不是持久化的跨 kernel GPU 对象。
* 使用示例：
	```Python
	@T.meta_class
	class Scale:
	    def __init__(self, factor):
	        self.factor = factor
	
	    def apply(self, x):
	        return x * self.factor
	
	@T.prim_func
	def scale(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        s = Scale(2.0)
	        for i in T.Parallel(128):
	            B[i] = s.apply(A[i])
	# B=2*A，Scale 对象只参与内核构造。
	```

## `T.BaseTileScheduler`

```Python
T.BaseTileScheduler(stateful=True, name=None)
```

* 功能：提供 tile 调度器的状态和基本迭代协议
* 参数：stateful 控制状态分配；name 为状态缓冲区名称前缀。
* 返回值：构造期调度对象。
* 使用注意：是基类，子类需要实现 update_current_idx 并确定总 tile 数；不能直接作为完整的二维调度策略。stateful=False 不分配可写状态。
* 使用示例：
	```Python
	class MyScheduler(T.BaseTileScheduler):
	    def update_current_idx(self, linear_idx):
	        self._m_idx[0] = linear_idx
	        self._n_idx[0] = 0
	```

## `T.PersistentTileScheduler`

```Python
T.PersistentTileScheduler(
    num_m_tiles, num_n_tiles, num_workers=None, swizzle_size=1,
    column_major=True, cluster_size=1, stateful=True, name=None,
)
```

* 功能：按固定 worker 集合遍历二维 tile 网格
* 参数：num_m_tiles/num_n_tiles 为各维 tile 数；num_workers 为 worker 数；swizzle_size 为遍历分组宽度；column_major 控制优先维；cluster_size 为 M 维 cluster 大小；stateful 控制状态；name 为状态名。
* 返回值：二维持久化调度对象。
* 使用注意：MUSA 使用 cluster_size=1，并显式提供 num_workers，避免依赖默认的其他后端设备查询。worker 数须与实际启动配置一致；调度器不自动发起矩阵计算或创建同步。
* 使用示例：
	```Python
	import torch
	import torch_musa
	import tilelang
	import tilelang.language as T
	
	@T.prim_func
	def tiled_fill(B: T.Tensor((4, 32), "int32")):
	    with T.Kernel(2, threads=32) as worker:
	        sched = T.PersistentTileScheduler(4, 1, num_workers=2)
	        sched.init(worker)
	        while sched.valid():
	            for j in T.Parallel(32):
	                B[sched.m_idx, j] = sched.m_idx
	            sched.next_tile()
	
	kernel = tilelang.compile(tiled_fill, target="musa", out_idx=[0])
	b = kernel()
	expected = torch.arange(4, device="musa", dtype=torch.int32)[:, None].expand(4, 32)
	torch.testing.assert_close(b, expected, atol=0, rtol=0)
	```

## `PersistentTileScheduler.coord`

```Python
sched.coord(tile_id)
```

* 功能：把线性 tile 编号转换为二维坐标
* 参数：tile_id 为逻辑线性编号。
* 返回值：(m_idx, n_idx) 表达式元组。
* 使用注意：stateful=False 时也可用；调用方检查编号有效性，变换不插入边界谓词。
* 使用示例：
	```Python
	sched = T.PersistentTileScheduler(4, 8, num_workers=2, stateful=False)
	m_idx, n_idx = sched.coord(tile_id)
	```

## `PersistentTileScheduler.init`

```Python
sched.init(worker_id)
```

* 功能：初始化该 worker 的遍历位置
* 参数：worker_id 为当前 worker 的线性编号。
* 返回值：无独立数值返回。
* 使用注意：需要 stateful=True；初始化后再调用 valid 或读取当前位置。
* 使用示例：
	```Python
	sched.init(worker)
	```

## `PersistentTileScheduler.valid`

```Python
sched.valid()
```

* 功能：检查当前 tile 编号是否仍在网格内
* 参数：无。
* 返回值：设备布尔表达式。
* 使用注意：用于设备 while/if 条件；不是 host 提前得出的 Python 布尔结果。
* 使用示例：
	```Python
	while sched.valid():
	    process_tile(sched.m_idx, sched.n_idx)
	    sched.next_tile()
	```

## `PersistentTileScheduler.next_tile`

```Python
sched.next_tile()
```

* 功能：按 num_workers 步长推进当前 worker
* 参数：无。
* 返回值：无独立数值返回。
* 使用注意：每次迭代结束推进一次；手动异步计算的 buffer 生命周期不由它管理。
* 使用示例：
	```Python
	sched.next_tile()
	```

## `BaseTileScheduler.m_idx`

```Python
sched.m_idx
```

* 功能：当前 tile 的行坐标
* 参数：只读属性；需要有状态实例并完成 init。
* 返回值：标量设备表达式。
* 使用注意：直接读取属性，不加 [0]；修改状态通过调度方法，不能把迭代计数当成已完成异步操作的证明。
* 使用示例：
	```Python
	value = sched.m_idx
	```

## `BaseTileScheduler.n_idx`

```Python
sched.n_idx
```

* 功能：当前 tile 的列坐标
* 参数：只读属性；需要有状态实例并完成 init。
* 返回值：标量设备表达式。
* 使用注意：直接读取属性，不加 [0]；修改状态通过调度方法，不能把迭代计数当成已完成异步操作的证明。
* 使用示例：
	```Python
	value = sched.n_idx
	```

## `BaseTileScheduler.linear_idx`

```Python
sched.linear_idx
```

* 功能：当前 worker 的线性 tile 编号
* 参数：只读属性；需要有状态实例并完成 init。
* 返回值：标量设备表达式。
* 使用注意：直接读取属性，不加 [0]；修改状态通过调度方法，不能把迭代计数当成已完成异步操作的证明。
* 使用示例：
	```Python
	value = sched.linear_idx
	```

## `BaseTileScheduler.current_iter`

```Python
sched.current_iter
```

* 功能：从零开始的该 worker 迭代次数
* 参数：只读属性；需要有状态实例并完成 init。
* 返回值：标量设备表达式。
* 使用注意：直接读取属性，不加 [0]；修改状态通过调度方法，不能把迭代计数当成已完成异步操作的证明。
* 使用示例：
	```Python
	value = sched.current_iter
	```
