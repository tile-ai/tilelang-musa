# 底层矩阵接口

需要手工管理每 lane 的寄存器排列及 shared 地址时使用；普通矩阵乘优先使用 gemm.md 中的接口。

## `T.ptx_ldmatrix`

```Python
T.ptx_ldmatrix(*args, **kwargs)
```

* 功能：整个 32-lane warp 协作装载原始 8×8 的 16-bit 矩阵；支持 1、2 或 4 个矩阵。用户保证行地址对齐与 shared 数据就绪；不插入异步等待或 block 同步。MUSA 支持下述四参数兼容形式，也接受标准八参数形式。
* 参数：
	* `args`：四参数形式为 (transpose, count, shared_pointer, local_pointer)：transpose 为常量 bool，count 为 1/2/4，两个指针分别指定 shared 源和每线程 local 目标。
	* `kwargs`：标准八参数形式的关键字参数；四参数兼容形式不接受关键字。
* 返回值：矩阵装载操作表达式。
* 使用注意：所有 32 lane 共同参与，count 只能为 1/2/4，元素是原始 16-bit 位模式。调用者先保证 shared 数据就绪，并提供符合行对齐与每 lane 寄存器排列的地址。
* 使用示例：
	```Python
	T.ptx_ldmatrix(False, 1, shared_ptr, local_ptr)
	```

## `T.ptx_mma`

```Python
T.ptx_mma(
    dtype,
    shape,
    A_layout,
    B_layout,
    A_dtype,
    B_dtype,
    C_dtype,
    multiplicand_a,
    a_index,
    multiplicand_b,
    b_index,
    accumulator,
    c_index,
    saturate,
    operator = None,
)
```

* 功能：按显式每 lane 寄存器布局执行 dense warp MMA。所有 32 个 lane 共同参与；不支持饱和或 bitwise MMA。
* 参数：
	* `dtype`：操作返回类型标记。
	* `shape`：MMA 形状字符串，如 "m16n8k16"。
	* `A_layout`：A 的主序字符串。
	* `B_layout`：B 的主序字符串。
	* `A_dtype`：A 的元素类型标记。
	* `B_dtype`：B 的元素类型标记。
	* `C_dtype`：累加类型标记。
	* `multiplicand_a`：A 的每线程操作数指针。
	* `a_index`：A 指针元素偏移。
	* `multiplicand_b`：B 的每线程操作数指针。
	* `b_index`：B 指针元素偏移。
	* `accumulator`：C 的每线程累加指针。
	* `c_index`：C 指针元素偏移。
	* `saturate`：须为 False；不支持饱和模式。
	* `operator`：可选运算模式；只使用支持的 dense 算术形式。
* 返回值：矩阵运算操作表达式；写入累加寄存器。
* 使用注意：所有 32 lane 共同参与；指针偏移按原始元素计。显式寄存器排列必须符合指定 shape/dtype；saturate 与 bitwise 形式不受支持，不自动推断普通 GEMM 布局。
