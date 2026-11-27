# 归约接口

逻辑区域归约写入目标缓冲区。batch 表示归约调度批量，不是额外的逻辑归约轴。

## `T.reduce_registers`

```Python
T.reduce_registers(
    src,
    dst,
    *,
    count,
    batch = 1,
    op = 'sum',
    group_size = 1,
    leaf_permutation = None,
)
```

* 功能：直接对每线程物理寄存器序列执行 FP32 sum/max。操作物理扁平位置，不进行逻辑 fragment 布局推断；跨线程分组须共同参与。
* 参数：
	* `src`：源 local/local.fragment FP32 缓冲区。
	* `dst`：目标 local/local.fragment FP32 缓冲区。
	* `count`：单组元素数，须为不小于 4 的二次幂。
	* `batch`：并行批量，支持 1、2、4。
	* `op`："sum" 或 "max"。
	* `group_size`：协作线程数，须为不超过 32 的二次幂。
	* `leaf_permutation`：底层叶子排列：None、"identity"、"rotate" 或 0～3 的排列元组。
* 返回值：寄存器归约操作表达式；结果写入 dst。
* 使用注意：这里的 src/dst 是每线程物理扁平 FP32 存储，不是逻辑 fragment 索引。count 为不小于 4 的二次幂，batch 为 1/2/4；group_size>1 时参与线程须一致执行。
* 使用示例：
	```Python
	src = T.alloc_local((16,), "float32")
	dst = T.alloc_local((1,), "float32")
	for i in T.unroll(16):
	    src[i] = T.float32(i + 1)
	T.reduce_registers(src, dst, count=16, batch=1, op="sum", group_size=1)
	# 每个线程独立归约自己的 16 个 FP32，dst[0]=136.0。
	# group_size=1 时不依赖其他线程，src/dst 是物理 local 存储。
	```
