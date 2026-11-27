# 随机数

## `T.rng_init`

```Python
T.rng_init(
    seed,
    seq = None,
    off = 0,
    generator = 'murandStatePhilox4_32_10_t',
) -> PrimExpr
```

* 功能：初始化当前线程的随机状态；在同一使用作用域内先初始化，再生成随机数。不同线程可用不同序列避免重复。
* 参数：
	* `seed`：随机种子。
	* `seq`：线程随机序列号；None 使用默认线程序列。
	* `off`：序列内跳过的元素数，默认 0。
	* `generator`：支持 murandStatePhilox4_32_10_t、murandStateMRG32k3a_t、murandStateXORWOW_t；也接受对应 curand 名称作为兼容拼写。默认 Philox。
* 返回值：随机状态初始化操作表达式。
* 使用注意：同一词法作用域先初始化再抽样。默认序列包含真实 block/thread 坐标；手动为所有线程设置相同 seed/seq/off 会生成重复序列。
* 使用示例：
	```Python
	@T.prim_func
	def random_values(B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        T.rng_init(seed=123)  # 默认 seq 区分实际 block/thread 坐标
	        tx = T.get_thread_binding()
	        B[tx] = T.rng_rand_float(bit=32, dist="uniform")
	# 同一线程继续调用会推进序列；需要 uint32 随机值时调用 T.rng_rand()。
	```

## `T.rng_rand`

```Python
T.rng_rand() -> PrimExpr
```

* 功能：从当前线程已初始化的随机状态生成 uint32 值，并推进状态。
* 参数：无。
* 返回值：uint32 随机表达式。
* 使用注意：每次调用推进当前线程的 RNG 状态；控制流或调用次数变化会改变后续序列。rng_rand_float 的 bit 只支持 32/64，dist 只支持 uniform/normal。
* 使用示例：
	```Python
	@T.prim_func
	def random_values(B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        T.rng_init(seed=123)  # 默认 seq 区分实际 block/thread 坐标
	        tx = T.get_thread_binding()
	        B[tx] = T.rng_rand_float(bit=32, dist="uniform")
	# 同一线程继续调用会推进序列；需要 uint32 随机值时调用 T.rng_rand()。
	```

## `T.rng_rand_float`

```Python
T.rng_rand_float(bit = 32, dist = 'uniform') -> PrimExpr
```

* 功能：从当前线程随机状态生成浮点数，并推进状态。
* 参数：
	* `bit`：浮点位数，支持 32 或 64。
	* `dist`："uniform" 或 "normal"，分别表示均匀分布或标准正态分布。
* 返回值：对应位数的浮点随机表达式。
* 使用注意：每次调用推进当前线程的 RNG 状态；控制流或调用次数变化会改变后续序列。rng_rand_float 的 bit 只支持 32/64，dist 只支持 uniform/normal。
* 使用示例：
	```Python
	@T.prim_func
	def random_values(B: T.Tensor((128,), "float32")):
	    with T.Kernel(1, threads=128):
	        T.rng_init(seed=123)  # 默认 seq 区分实际 block/thread 坐标
	        tx = T.get_thread_binding()
	        B[tx] = T.rng_rand_float(bit=32, dist="uniform")
	# 同一线程继续调用会推进序列；需要 uint32 随机值时调用 T.rng_rand()。
	```
