# 设备间通信接口

这些设备端接口要求 host 侧已完成 peer 可访问性、rank 元数据或对称内存初始化。接口本身不会创建通信环境；用户负责发布、通知、等待及前向进展协议。

## `T.ldg128_peer`

```Python
T.ldg128_peer(src)
```

* 功能：使用通信缓存策略执行每线程 16 字节访问；地址须按 16 字节对齐。
* 参数：
	* `src`：peer 可访问的 global 读取起点。
* 返回值：uint32x4 原始位模式。
* 使用注意：每次访问 16 个字节，地址须 16 字节对齐且 peer 可访问；传输的是 uint32x4 位模式，缓存策略不等于通信完成通知。
* 使用示例：
	```Python
	value = T.ldg128_peer(peer_buffer[base])
	```

## `T.stg128_peer`

```Python
T.stg128_peer(dst, value)
```

* 功能：使用通信缓存策略执行每线程 16 字节访问；地址须按 16 字节对齐。
* 参数：
	* `dst`：peer 可访问的 global 写入起点。
	* `value`：uint32x4 原始位模式。
* 返回值：写入操作表达式。
* 使用注意：每次访问 16 个字节，地址须 16 字节对齐且 peer 可访问；传输的是 uint32x4 位模式，缓存策略不等于通信完成通知。
* 使用示例：
	```Python
	T.stg128_peer(peer_buffer[base], value)
	```

## `T.peer_warp_reduce128`

```Python
T.peer_warp_reduce128(
    value,
    scratch,
    dtype,
)
```

* 功能：每对 warp 汇总 8 份打包贡献；所有 block 线程须参与，block.x 为 64 的倍数且 y=z=1。贡献编号为 (warp%2)*4+lane//8，stripe=lane%8；结果仅在偶数 warp 的 lane<8 有效。低精度用 FP32 累加。
* 参数：
	* `value`：uint32x4 打包输入；FP16/BF16 含 8 元素，FP32 含 4 元素。
	* `scratch`：shared float32 工作区，至少 num_warps*8*lanes 个元素；lanes 为 8 或 4。
	* `dtype`："float16"、"bfloat16" 或 "float32"。
* 返回值：uint32x4 打包的求和结果，仅指定结果 lane 有效。
* 使用注意：所有 block 线程参加，block.x 为 64 的倍数且 y=z=1；scratch 按 num_warps*8*lanes 个 FP32 分配。只有偶数 warp 的 lane<8 持有有效结果，不能由其余 lane 直接消费返回值。
* 使用示例：
	```Python
	result = T.peer_warp_reduce128(value, scratch, "float32")
	```

## `T.peer_release_fence`

```Python
T.peer_release_fence()
```

* 功能：在发布 ready 标志前，协作完成 peer 写入的 fence。含 block 屏障，所有 block 线程须参加；不自动通知 peer。
* 参数：无。
* 返回值：协作 fence 操作表达式。
* 使用注意：含 block 屏障，不能只让一个线程或一个 warp 执行。数据 fence 完成后仍需用户发布信号，接收方也要执行匹配的等待协议。
* 使用示例：
	```Python
	T.peer_release_fence()
	```

## `T.sync_grid_mbarrier`

```Python
T.sync_grid_mbarrier(
    counter,
    expected_blocks,
    barrier,
    exit_barrier = None,
)
```

* 功能：通过计数器和 shared barrier 完成显式 grid 会合，可由 warp specialization 的线程子集参与。所有 expected_blocks 个 block 必须能同时驻留，避免调度死锁；不依赖隐式 cooperative launch。
* 参数：
	* `counter`：全局会合计数器指针；初值及复用由用户协议管理。
	* `expected_blocks`：须会合的 block 总数。
	* `barrier`：双槽 barrier Buffer，或单独的进入 barrier 元素。
	* `exit_barrier`：单独的退出 barrier；若省略，barrier 须提供两个槽。
* 返回值：grid 会合操作表达式；内部完成进入和退出等待。
* 使用注意：参与 block 必须可同时驻留，否则可能死锁；counter、进入/退出 barrier 及计数必须与实际线程子集匹配。不要用普通任意大网格直接套用该协议。
* 使用示例：
	```Python
	T.sync_grid_mbarrier(counter_ptr, num_blocks, sync_pair)
	```

## `T.multirank_sync`

```Python
T.multirank_sync(
    global_ptr,
    num_ranks,
    barrier,
    phase,
)
```

* 功能：在已准备的对称通信环境中同步各 rank；调用者先完成本 rank 的数据发布和所需 grid 会合。
* 参数：
	* `global_ptr`：对称分配中用于同步的 global 地址。
	* `num_ranks`：参与 rank 数，所有 rank 保持一致。
	* `barrier`：本 block 的同步 barrier。
	* `phase`：一致推进的同步阶段；所有 rank 按相同轮次调用。
* 返回值：多 rank 同步操作表达式。
* 使用注意：各 rank 按相同 phase/轮次调用；本 rank 的写入发布和所需 grid 会合在调用前完成。参与者缺失或阶段不一致会永久等待。
* 使用示例：
	```Python
	T.multirank_sync(sync_ptr, num_ranks, bar[0], phase)
	```

## `T.putmem_warp`

```Python
T.putmem_warp(
    width: int,
    src,
    dst,
    rank,
)
```

* 功能：由整个 warp 将一段连续元素写到目标 rank 的对称位置；不自动通知或等待对端消费。
* 参数：
	* `width`：编译期元素数量；不是字节数。
	* `src`：本地源位置。
	* `dst`：用于定位目标对称偏移的位置。
	* `rank`：目标 rank。
* 返回值：warp 协作写入操作表达式。
* 使用注意：width 是编译期元素数，不是字节数；整个 warp 一致参加，源/目标有效且目标是正确对称偏移。传输后仍须自行发布通知与等待对端。
* 使用示例：
	```Python
	T.putmem_warp(128, src, dst, peer_rank)
	```
