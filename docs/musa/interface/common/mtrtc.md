# MUSA 运行时编译

普通 TileLang 用户通过 `tilelang.compile(..., execution_backend="mtrtc")` 选择运行时编译。本页介绍直接处理 MUSA 设备源码的 host 侧辅助接口，均从 `tilelang.musa.mtrtc` 导入；它们不会自动定义、分配或执行 TileLang 张量。

```Python
from tilelang.musa import mtrtc
```

## `mtrtc.is_mtrtc_available`

```Python
mtrtc.is_mtrtc_available() -> bool
```

* 功能：检查运行时编译库能否加载
* 参数：无。
* 返回值：bool。
* 使用注意：成功不代表所有目标架构或编译选项均可用。
* 使用示例：
	```Python
	print(mtrtc.is_mtrtc_available())
	```

## `mtrtc.check_mtrtc_available`

```Python
mtrtc.check_mtrtc_available() -> None
```

* 功能：要求运行时编译库可用
* 参数：无。
* 返回值：可用时 None，不可用时抛异常。
* 使用注意：在开始运行时编译任务前给出明确的依赖错误；不安装 SDK。
* 使用示例：
	```Python
	mtrtc.check_mtrtc_available()
	```

## `mtrtc.get_mtrtc_version`

```Python
mtrtc.get_mtrtc_version() -> tuple[int, int]
```

* 功能：查询已加载运行时编译器版本
* 参数：无。
* 返回值：major、minor 元组。
* 使用注意：与命令行 mcc 的版本来源不同，应核对实际加载的 SDK。
* 使用示例：
	```Python
	major, minor = mtrtc.get_mtrtc_version()
	print(major, minor)
	```

## `mtrtc.get_supported_archs`

```Python
mtrtc.get_supported_archs() -> list[int]
```

* 功能：查询该运行时编译库可编译的架构编码
* 参数：无。
* 返回值：整数编码列表。
* 使用注意：列表来自编译库，不是当前机器已安装 GPU 的列表；能编译也不代表可以在当前卡执行。
* 使用示例：
	```Python
	print(mtrtc.get_supported_archs())
	```

## `mtrtc.normalize_arch`

```Python
mtrtc.normalize_arch(arch: str | int | None) -> str
```

* 功能：规范化直接编译所用的架构名称
* 参数：arch 接受 31、"31"、"3.1"、"mp_31" 等形式。
* 返回值：mp_<数字> 形式字符串。
* 使用注意：None 和不合法字符串会报错；规范化本身不验证 SDK 是否支持此架构。
* 使用示例：
	```Python
	assert mtrtc.normalize_arch("3.1") == "mp_31"
	```

## `mtrtc.compile_musa`

```Python
mtrtc.compile_musa(
    code: str, target_format="fatbin", arch=None, options=None,
    verbose=False, name_expressions=None, program_name="tilelang_musa_kernel",
) -> MTRTCCompilationResult
```

* 功能：把设备源码编译成可加载的设备二进制
* 参数：code 为源码；target_format 只支持 fatbin；arch 必须显式提供；options 为单个编译选项字符串或选项列表；verbose 控制成功日志；name_expressions 为需解析符号名的表达式列表；program_name 为诊断中的程序名。
* 返回值：MTRTCCompilationResult：fatbin 为 bytes，lowered_names 为原表达式到编译符号名的字典。
* 使用注意：字符串 options 作为一个选项传入，多项使用列表。编译错误抛 MTRTCError；结果不自动加载或启动，普通用户应优先使用 TileLang mtrtc 执行后端。
* 使用示例：
	```Python
	code = 'extern "C" __global__ void empty_kernel() {}'
	result = mtrtc.compile_musa(code, arch="mp_31",
	                            options=["-std=c++17"],
	                            name_expressions=["empty_kernel"])
	print(len(result.fatbin), result.lowered_names)
	```
