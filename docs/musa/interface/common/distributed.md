# 设备间通信接口

这些设备端接口要求 host 侧已完成 peer 可访问性、rank 元数据或对称内存初始化。接口本身不会创建通信环境；用户负责发布、通知、等待及前向进展协议。

## `T.get_rank`

```Python
T.get_rank()
```

* 功能：读取已初始化内核元数据中的本设备 rank。
* 参数：无。
* 返回值：int32 rank 表达式。
* 使用注意：只有通信元数据已初始化时 rank 才有约定含义；读取 rank 不建立 peer 映射或分配对称内存。
* 使用示例：
	```Python
	rank = T.get_rank()
	```

## `T.wait_eq`

```Python
T.wait_eq(value, expected)
```

* 功能：轮询 global 信号直至等于期望值。32-bit 整数使用 system scope 原子轮询；其他类型保留 volatile 轮询。不隐含 acquire，也不是 grid 屏障。
* 参数：
	* `value`：global 标量信号元素。
	* `expected`：期望值，会转换为信号类型。
* 返回值：轮询等待操作表达式。
* 使用注意：轮询不负责生产者发布，也不保证其他 kernel 得到调度。wait_ge 按 uint32 比较，计数器回绕和循环等待须由协议处理，避免占满设备后等待尚未启动的生产者。
* 使用示例：
	```Python
	T.wait_eq(flag[0], 1)
	```

## `T.wait_ge`

```Python
T.wait_ge(ptr, expected)
```

* 功能：将 global 32-bit 计数器按无符号值轮询，直至不小于期望值。
* 参数：
	* `ptr`：global 32-bit 计数器指针。
	* `expected`：无符号比较的期望计数。
* 返回值：轮询等待操作表达式。
* 使用注意：轮询不负责生产者发布，也不保证其他 kernel 得到调度。wait_ge 按 uint32 比较，计数器回绕和循环等待须由协议处理，避免占满设备后等待尚未启动的生产者。
* 使用示例：
	```Python
	T.wait_ge(T.address_of(counter[0]), expected)
	```

## `T.fence_sys_noflush`

```Python
T.fence_sys_noflush()
```

* 功能：提供不执行 cache flush 的 system scope 写入发布操作；仍须与符合缓存可见性要求的通信协议配合。
* 参数：无。
* 返回值：fence 操作表达式。
* 使用注意：不执行 cache flush，必须与实际使用的缓存一致性协议匹配；不发出 ready 通知，也不会等待远端消费。
* 使用示例：
	```Python
	T.fence_sys_noflush()
	```

## `T.remote_store`

```Python
T.remote_store(
    local_ptr,
    value,
    dst_rank,
)
```

* 功能：向 peer 对称分配中的对应偏移执行整数原子写入。本地指针用于定位远端同一偏移，不能传任意远端裸地址。
* 参数：
	* `local_ptr`：本 rank 对称分配中的位置指针。
	* `value`：32/64-bit 整数值，与目标类型一致。
	* `dst_rank`：目标 rank，须已初始化有效的 peer 元数据。
* 返回值：远端原子操作表达式。
* 使用注意：local_ptr 是本 rank 对称分配中的偏移锚点，不能传普通非对称内存冒充 peer 地址。rank、32/64-bit 整数类型、发布和前向进展由调用者保证。
* 使用示例：
	```Python
	T.remote_store(T.address_of(signal[0]), 1, peer_rank)
	```

## `T.remote_add`

```Python
T.remote_add(
    local_ptr,
    value,
    dst_rank,
)
```

* 功能：向 peer 对称分配中的对应偏移执行整数原子加。本地指针用于定位远端同一偏移，不能传任意远端裸地址。
* 参数：
	* `local_ptr`：本 rank 对称分配中的位置指针。
	* `value`：32/64-bit 整数值，与目标类型一致。
	* `dst_rank`：目标 rank，须已初始化有效的 peer 元数据。
* 返回值：远端原子操作表达式。
* 使用注意：local_ptr 是本 rank 对称分配中的偏移锚点，不能传普通非对称内存冒充 peer 地址。rank、32/64-bit 整数类型、发布和前向进展由调用者保证。
* 使用示例：
	```Python
	T.remote_add(T.address_of(signal[0]), 1, peer_rank)
	```
