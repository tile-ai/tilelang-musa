# 调试输出

## `T.print`

```Python
T.print(
    obj: Any = None,
    msg: str = '',
    warp_group_id: int = 0,
    warp_id: int = 0,
) -> None
```

* 功能：在设备执行中输出表达式或 Buffer，适合小范围调试。Buffer 输出会选择相应线程，输出不是线程同步协议。
* 参数：
	* `obj`：待打印的表达式或 Buffer；None 只打印消息。
	* `msg`：输出标签或消息。
	* `warp_group_id`：选择打印 fragment 的 warp group 编号。
	* `warp_id`：选择打印 fragment 的 warp 编号。
* 返回值：None；产生设备输出。
* 使用注意：输出用于调试，不保证不同线程或 block 的显示顺序；大量输出会影响执行耗时，不能据打印先后关系推断数据同步。
* 使用示例：
	```Python
	T.print(value, msg="value")
	```

## `T.device_assert`

```Python
T.device_assert(
    condition: PrimExpr,
    msg: str = '',
    no_stack_info = False,
)
```

* 功能：在设备侧检查条件，不满足时报告错误。仅用于检查，不可作为线程同步。
* 参数：
	* `condition`：需要为真的条件。
	* `msg`：可选错误消息。
	* `no_stack_info`：True 时省略调用位置信息，默认 False。
* 返回值：设备断言语句。
* 使用注意：仅检查实际执行到的路径；不是边界掩码或同步操作。调试信息可能影响运行开销，条件失败后不要依赖内核继续产生有效输出。
* 使用示例：
	```Python
	T.device_assert(index < N, "index out of bounds")
	```
