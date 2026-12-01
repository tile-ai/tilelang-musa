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

## `tilelang.set_log_level`

```Python
tilelang.set_log_level(level)
```

* 功能：设置 TileLang 日志级别
* 参数：level 为 DEBUG/INFO/WARNING/ERROR/CRITICAL 字符串或 logging 数值级别。
* 返回值：None。
* 使用注意：只影响日志过滤，不启用对应的编译诊断功能，也不改变设备 printf。
* 使用示例：
	```Python
	import tilelang
	tilelang.set_log_level("DEBUG")
	```

## `tilelang.analysis.LayoutVisual`

```Python
LayoutVisual(formats="")
```

* 功能：构造显式布局可视化 pass
* 参数：formats 为输出格式；后续传入待分析 IR。
* 返回值：可调用的 PrimFunc pass。
* 使用注意：格式接受 txt/png/pdf/svg/all 或序列；需要包含推断布局的 IR。完整编译时也可使用编译选项启用。
* 使用示例：
	```Python
	from tilelang.analysis import LayoutVisual
	visualize = LayoutVisual(formats="txt")
	# mod 是含布局信息的 IRModule。
	visualized = visualize(mod)
	```

## `tilelang.analysis.ASTPrinter`

```Python
ASTPrinter()
```

* 功能：构造 IR 语法结构打印 pass
* 参数：无；后续对待分析 IR 调用该 pass。
* 返回值：PrimFunc pass。
* 使用注意：它打印结构而不运行设备代码，不是需要 .visit 方法的对象。
* 使用示例：
	```Python
	from tilelang.analysis import ASTPrinter
	printed = ASTPrinter()(mod)
	```

## `tilelang.analysis.NestedLoopChecker`

```Python
NestedLoopChecker()
```

* 功能：检查并行循环嵌套、流水循环位置及并行体中的 tile 操作。
* 参数：无。
* 返回值：PrimFunc pass；检查失败时抛异常。
* 使用注意：只检查已有 IR，不自动重排循环；应把整块 tile 操作放到相应的并行标量循环之外。
* 使用示例：
	```Python
	from tilelang.analysis import NestedLoopChecker
	checked = NestedLoopChecker()(mod)
	```

## `tilelang.analysis.FragmentLoopChecker`

```Python
FragmentLoopChecker()
```

* 功能：检查 fragment 并行循环的形状与访问约束。
* 参数：无。
* 返回值：PrimFunc pass；检查失败时抛异常。
* 使用注意：检查针对编译前逻辑 IR，不能替代后续布局推断和实际执行验证。
* 使用示例：
	```Python
	from tilelang.analysis import FragmentLoopChecker
	checked = FragmentLoopChecker()(mod)
	```

## `tilelang.analysis.ParallelLocalIndexChecker`

```Python
ParallelLocalIndexChecker(index_predicate=None)
```

* 功能：检查线程私有 local 是否被不合法的并行索引访问。
* 参数：index_predicate 为可选的后端索引判定函数。
* 返回值：PrimFunc pass；检查失败时抛异常。
* 使用注意：index_predicate 是可选的 (buffer, loop, index) 判断函数；普通用户保持默认。MUSA 编译入口会配置匹配后端的检查。
* 使用示例：
	```Python
	from tilelang.analysis import ParallelLocalIndexChecker
	checked = ParallelLocalIndexChecker()(mod)
	```
