# 环境变量与缓存控制

环境变量也是用户配置入口。建议在启动 Python 前设置；显式编译参数通常优先于默认环境设置，已编译的 kernel 不会因后续修改变量自动重建。布尔变量通常接受 `1/true/yes/on`；各变量的特殊取值另行说明。

下面的命令只影响当前 shell。路径示例使用当前目录，可替换为任务自己的可写目录。设备 target、执行后端和详细参数见[编译入口](compilation.md)；修改代码后排查缓存时，应在新进程中验证实际加载的包。

## `TILELANG_DEFAULT_TARGET`

```Shell
export TILELANG_DEFAULT_TARGET=musa
```

* 功能：默认编译 target
* 参数：环境变量；默认 `auto`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：可设为 musa，或使用包含 kind 和目标属性的 JSON 字符串。显式 target 参数优先。
* 使用示例：
	```Shell
	export TILELANG_DEFAULT_TARGET=musa
	```

## `TILELANG_EXECUTION_BACKEND`

```Shell
export TILELANG_EXECUTION_BACKEND=tvm_ffi
```

* 功能：默认执行后端
* 参数：环境变量；默认 `auto`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：MUSA 可用 tvm_ffi、cython、mtrtc；显式 execution_backend 优先。
* 使用示例：
	```Shell
	export TILELANG_EXECUTION_BACKEND=tvm_ffi
	```

## `TILELANG_VERBOSE`

```Shell
export TILELANG_VERBOSE=1
```

* 功能：默认输出详细编译日志
* 参数：环境变量；默认 `0`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：显式 verbose 参数优先。
* 使用示例：
	```Shell
	export TILELANG_VERBOSE=1
	```

## `TILELANG_PRINT_ON_COMPILATION`

```Shell
export TILELANG_PRINT_ON_COMPILATION=0
```

* 功能：控制编译开始与完成提示
* 参数：环境变量；默认 `1`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：不等同于设备源码导出；缓存命中时不一定发生编译。
* 使用示例：
	```Shell
	export TILELANG_PRINT_ON_COMPILATION=0
	```

## `TILELANG_CACHE_DIR`

```Shell
export TILELANG_CACHE_DIR=./artifacts/cache
```

* 功能：设置编译与调优缓存根目录
* 参数：环境变量；默认 `~/.tilelang/cache`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：Linux 支持以冒号分隔多个根目录：按顺序查找，仅第一个根目录用于写入和本任务清理。不要包含空路径项；多根目录时建议另设 TILELANG_TMP_DIR。
* 使用示例：
	```Shell
	export TILELANG_CACHE_DIR=./artifacts/cache
	```

## `TILELANG_TMP_DIR`

```Shell
export TILELANG_TMP_DIR=./artifacts/tmp
```

* 功能：设置临时编译文件目录
* 参数：环境变量；默认 `缓存目录下的 tmp`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：离线 MUSA 编译路径也读取此变量；目录须可写并有足够空间。
* 使用示例：
	```Shell
	export TILELANG_TMP_DIR=./artifacts/tmp
	```

## `TILELANG_DISABLE_CACHE`

```Shell
export TILELANG_DISABLE_CACHE=1
```

* 功能：全局禁止 kernel 编译缓存复用
* 参数：环境变量；默认 `0`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：优先于 env.enable_cache()；不代表删除已有磁盘缓存。适合新进程排查旧编译产物。
* 使用示例：
	```Shell
	export TILELANG_DISABLE_CACHE=1
	```

## `TILELANG_KERNEL_CACHE_USE_LIB_STAMP`

```Shell
export TILELANG_KERNEL_CACHE_USE_LIB_STAMP=1
```

* 功能：把本地编译库内容标识加入缓存键
* 参数：环境变量；默认 `0`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：适合频繁重建本地编译库的开发场景，可能增加缓存检查成本。
* 使用示例：
	```Shell
	export TILELANG_KERNEL_CACHE_USE_LIB_STAMP=1
	```

## `TILELANG_CLEANUP_TEMP_FILES`

```Shell
export TILELANG_CLEANUP_TEMP_FILES=0
```

* 功能：控制支持清理流程的临时编译产物是否清理
* 参数：环境变量；默认 `1`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：不是删除所有后端临时文件的统一保证；需要保存生成的 MUSA C 源码时使用 kernel.export_sources。
* 使用示例：
	```Shell
	export TILELANG_CLEANUP_TEMP_FILES=0
	```

## `TILELANG_JIT_DIAGNOSTICS`

```Shell
export TILELANG_JIT_DIAGNOSTICS=1
```

* 功能：输出 JIT 各阶段诊断
* 参数：环境变量；默认 `0`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：用于区分构造、编译与调用准备耗时，不是 GPU 设备计时。
* 使用示例：
	```Shell
	export TILELANG_JIT_DIAGNOSTICS=1
	```

## `TILELANG_COMPILE_TIMEOUT_SECONDS`

```Shell
export TILELANG_COMPILE_TIMEOUT_SECONDS=300
```

* 功能：设置离线设备编译子进程的等待超时
* 参数：环境变量；默认 `空字符串，不额外指定超时`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：非负有限秒数；空字符串或 0 表示不设置额外超时。不控制设备 kernel 的运行时间。
* 使用示例：
	```Shell
	export TILELANG_COMPILE_TIMEOUT_SECONDS=300
	```

## `TILELANG_PASS_DIFF`

```Shell
export TILELANG_PASS_DIFF=html
```

* 功能：记录编译 pass 前后 IR 差异
* 参数：环境变量；默认 `0`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：可选 terminal、html、both；0 关闭。应在导入 TileLang 前设置。
* 使用示例：
	```Shell
	export TILELANG_PASS_DIFF=html
	```

## `TILELANG_PASS_DIFF_OUTPUT`

```Shell
export TILELANG_PASS_DIFF_OUTPUT=./artifacts/pass-diff
```

* 功能：设置 pass diff HTML 目录
* 参数：环境变量；默认 `tmp/pass_diff_output`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：与 TILELANG_PASS_DIFF=html/both 配合；各任务使用独立目录。
* 使用示例：
	```Shell
	export TILELANG_PASS_DIFF_OUTPUT=./artifacts/pass-diff
	```

## `TL_LOWER_TRACE`

```Shell
export TL_LOWER_TRACE=html
```

* 功能：开启 lowering 过程跟踪
* 参数：环境变量；默认 `0`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：1/on 使用 HTML，也可指定 terminal、html、both；在导入 TileLang 前设置。
* 使用示例：
	```Shell
	export TL_LOWER_TRACE=html
	```

## `TL_LOWER_TRACE_DIR`

```Shell
export TL_LOWER_TRACE_DIR=./artifacts/lower-trace
```

* 功能：设置 lowering 跟踪产物目录
* 参数：环境变量；默认 `./tmp/lower_trace_dir`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：只设置目录不会自动启用跟踪。
* 使用示例：
	```Shell
	export TL_LOWER_TRACE_DIR=./artifacts/lower-trace
	```

## `TILELANG_PASS_PROFILE`

```Shell
export TILELANG_PASS_PROFILE=1
```

* 功能：启用编译 pass 计时
* 参数：环境变量；默认 `0`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：可由显式 tl.pass_profile 配置覆盖；不是内核运行性能。
* 使用示例：
	```Shell
	export TILELANG_PASS_PROFILE=1
	```

## `TILELANG_PASS_PROFILE_THRESHOLD_MS`

```Shell
export TILELANG_PASS_PROFILE_THRESHOLD_MS=1
```

* 功能：设置 pass 计时显示阈值
* 参数：环境变量；默认 `0`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：非负有限毫秒数；0 显示全部，显式 pass 配置阈值优先。
* 使用示例：
	```Shell
	export TILELANG_PASS_PROFILE_THRESHOLD_MS=1
	```

## `TILELANG_ENABLE_IR_SPAN`

```Shell
export TILELANG_ENABLE_IR_SPAN=1
```

* 功能：保留前端源码位置信息
* 参数：环境变量；默认 `1`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：关闭可能减少构造开销，但会削弱错误定位和行号关联。
* 使用示例：
	```Shell
	export TILELANG_ENABLE_IR_SPAN=1
	```


## `TILELANG_LAYOUT_COST_MODEL`

```Shell
export TILELANG_LAYOUT_COST_MODEL=io-aware
```

* 功能：提供布局候选排序模型默认值
* 参数：环境变量；默认 `未设置，采用 register-count`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：支持 register-count/io-aware；显式 tl.layout_cost_model 优先。
* 使用示例：
	```Shell
	export TILELANG_LAYOUT_COST_MODEL=io-aware
	```

## `TILELANG_ENABLE_DATA_RACE_CHECK`

```Shell
export TILELANG_ENABLE_DATA_RACE_CHECK=1
```

* 功能：启用并行访问竞争检查
* 参数：环境变量；默认 `未设置，默认不启用`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：显式 tl.disable_data_race_check 优先；检查可能存在保守误报。
* 使用示例：
	```Shell
	export TILELANG_ENABLE_DATA_RACE_CHECK=1
	```

## `TILELANG_AUTO_TUNING_DISABLE_CACHE`

```Shell
export TILELANG_AUTO_TUNING_DISABLE_CACHE=1
```

* 功能：关闭调优结果缓存
* 参数：环境变量；默认 `0`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：与普通 kernel 编译缓存开关独立；不自动删除已有文件。
* 使用示例：
	```Shell
	export TILELANG_AUTO_TUNING_DISABLE_CACHE=1
	```

## `TILELANG_AUTO_TUNING_CPU_UTILITIES`

```Shell
export TILELANG_AUTO_TUNING_CPU_UTILITIES=0.5
```

* 功能：设置调优编译的 CPU 利用比例
* 参数：环境变量；默认 `0.9`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：用于自动推导编译工作数；它不控制 GPU 使用率。显式工作数及上限会共同影响最终并发。
* 使用示例：
	```Shell
	export TILELANG_AUTO_TUNING_CPU_UTILITIES=0.5
	```

## `TILELANG_AUTO_TUNING_CPU_COUNTS`

```Shell
export TILELANG_AUTO_TUNING_CPU_COUNTS=2
```

* 功能：指定调优编译工作数
* 参数：环境变量；默认 `-1`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：-1 自动推导；正整数手工指定，仍受资源与上限约束。
* 使用示例：
	```Shell
	export TILELANG_AUTO_TUNING_CPU_COUNTS=2
	```

## `TILELANG_AUTO_TUNING_MAX_CPU_COUNT`

```Shell
export TILELANG_AUTO_TUNING_MAX_CPU_COUNT=4
```

* 功能：限制自动调优编译工作数上限
* 参数：环境变量；默认 `-1`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：-1 不额外限制；用于避免编译占满 host 资源。
* 使用示例：
	```Shell
	export TILELANG_AUTO_TUNING_MAX_CPU_COUNT=4
	```

## `MUSA_HOME`

```Shell
export MUSA_HOME=/usr/local/musa
```

* 功能：指定 MUSA SDK 根目录
* 参数：环境变量；默认 `自动查找 SDK`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：路径应包含匹配的头文件和库；单独设置变量不安装 SDK。各构建路径应使用一致的编译器及头文件。
* 使用示例：
	```Shell
	export MUSA_HOME=/usr/local/musa
	```

## `MUSA_PATH`

```Shell
export MUSA_PATH=/usr/local/musa
```

* 功能：提供 MUSA SDK 的备选根目录
* 参数：环境变量；默认 `自动查找 SDK`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：存在 MUSA_HOME 时通常优先使用 MUSA_HOME；部分离线包装直接使用 MUSA_HOME，应同时保持一致。
* 使用示例：
	```Shell
	export MUSA_PATH=/usr/local/musa
	```

## `TVM_MUSA_COMPILER`

```Shell
export TVM_MUSA_COMPILER=/usr/local/musa/bin/mcc
```

* 功能：指定离线 MUSA 编译器
* 参数：环境变量；默认 `mcc`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：可用可执行文件名或绝对路径。不要只更换编译器而继续混用旧 SDK 头文件和库；MTRTC 不通过此项选择运行时编译库。
* 使用示例：
	```Shell
	export TVM_MUSA_COMPILER=/usr/local/musa/bin/mcc
	```

## `TVM_MUSA_FLAGS`

```Shell
export TVM_MUSA_FLAGS=-O2
```

* 功能：给离线 MUSA 编译追加参数
* 参数：环境变量；默认 `空`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：Cython 支持 shell 风格拆分，TVM-FFI 原生构建入口按空白拆分；含空格的路径优先通过 compile_flags 传递。MTRTC 不通过此变量统一接收离线参数。
* 使用示例：
	```Shell
	export TVM_MUSA_FLAGS=-O2
	```

## `TILELANG_OPT_LEVEL`

```Shell
export TILELANG_OPT_LEVEL=1
```

* 功能：启用 MUSA Cython 调试编译选择
* 参数：环境变量；默认 `未设置`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：该路径检查变量是否非空，非空时使用调试选项 -Od3；不是 0/1/2/3 优化级别枚举。
* 使用示例：
	```Shell
	export TILELANG_OPT_LEVEL=1
	```


## `TL_TEMPLATE_PATH`

```Shell
export TL_TEMPLATE_PATH=./src
```

* 功能：覆盖设备编译所用的 TileLang 头文件根目录
* 参数：环境变量；默认 `随包配置`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：开发用途；不匹配的源码、编译库与模板会产生错误。普通安装不要覆盖。
* 使用示例：
	```Shell
	export TL_TEMPLATE_PATH=./src
	```

## `TVM_IMPORT_PYTHON_PATH`

```Shell
export TVM_IMPORT_PYTHON_PATH=./3rdparty/tvm/python
```

* 功能：覆盖加载的 TVM Python 源码位置
* 参数：环境变量；默认 `随包配置`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：开发用途；必须匹配实际加载的 TVM 与 TileLang native library，不应将其他任务源码加入运行环境。
* 使用示例：
	```Shell
	export TVM_IMPORT_PYTHON_PATH=./3rdparty/tvm/python
	```

## `TVM_LIBRARY_PATH`

```Shell
export TVM_LIBRARY_PATH=./build
```

* 功能：覆盖 TVM native library 搜索位置
* 参数：环境变量；默认 `随包配置`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：开发用途；不要与不匹配的 TVM Python 源码或 TVM-FFI 混用。
* 使用示例：
	```Shell
	export TVM_LIBRARY_PATH=./build
	```

## `SKIP_LOADING_TILELANG_SO`

```Shell
export SKIP_LOADING_TILELANG_SO=1
```

* 功能：以不加载编译库的轻量方式导入包
* 参数：环境变量；默认 `0`。
* 返回值：无返回值；影响后续进程或读取该变量的阶段。
* 使用注意：用于只处理元数据等工具；启用后不能期待正常编译、布局或设备执行能力。
* 使用示例：
	```Shell
	export SKIP_LOADING_TILELANG_SO=1
	```

## `tilelang.env.enable_cache`

```Python
tilelang.env.enable_cache()
```

* 功能：启用进程内的缓存控制状态
* 参数：无。
* 返回值：None。
* 使用注意：不能覆盖 TILELANG_DISABLE_CACHE=1。
* 使用示例：
	```Python
	tilelang.env.enable_cache()
	print(tilelang.env.is_cache_enabled())
	```

## `tilelang.env.disable_cache`

```Python
tilelang.env.disable_cache()
```

* 功能：关闭进程内 kernel 缓存使用
* 参数：无。
* 返回值：None。
* 使用注意：不删除缓存，也不使已经取得的 kernel 对象失效。
* 使用示例：
	```Python
	tilelang.env.disable_cache()
	```

## `tilelang.env.is_cache_enabled`

```Python
tilelang.env.is_cache_enabled() -> bool
```

* 功能：查询当前缓存是否启用
* 参数：无。
* 返回值：bool。
* 使用注意：综合环境变量与进程内缓存状态。
* 使用示例：
	```Python
	print(tilelang.env.is_cache_enabled())
	```

## `tilelang.env.get_cache_read_dirs`

```Python
tilelang.env.get_cache_read_dirs() -> list[str]
```

* 功能：查询按查找顺序排列的缓存根目录
* 参数：无。
* 返回值：路径列表。
* 使用注意：只返回配置，不验证其中的缓存一定可用。
* 使用示例：
	```Python
	print(tilelang.env.get_cache_read_dirs())
	```

## `tilelang.env.get_cache_write_dir`

```Python
tilelang.env.get_cache_write_dir() -> str
```

* 功能：查询缓存写入根目录
* 参数：无。
* 返回值：路径字符串。
* 使用注意：多根目录中仅第一个用于写入，目录必须可写。
* 使用示例：
	```Python
	print(tilelang.env.get_cache_write_dir())
	```


## `tilelang.cache.cached`

```Python
cached(func=None, out_idx=None, *args, target=None, target_host=None,
       execution_backend=None, verbose=None, pass_configs=None, compile_flags=None)
```

* 功能：通过后端缓存构造或恢复 JITKernel
* 参数：func 为 PrimFunc；out_idx、target、target_host、execution_backend、verbose、pass_configs、compile_flags 同编译入口；args 为传递给缓存构造的额外位置参数。
* 返回值：JITKernel。
* 使用注意：普通用户优先 tilelang.compile，后者还合并函数级注解。缓存不会让错误的运行输入合法化。
* 使用示例：
	```Python
	from tilelang.cache import cached
	kernel = cached(func, target="musa", execution_backend="tvm_ffi", out_idx=[1])
	```

GPU 可见性由 MUSA 运行环境的 `MUSA_VISIBLE_DEVICES` 控制；修改可见设备后，Python 中的设备编号按可见设备重新编号。
