# 卷积展开搬运

显式 c2d_im2col_* 接口在 MP31 上将 global 图像展开到 shared。传 barrier 时由用户完成到达和等待；省略时使用自动同步形式。

## `T.im2col`

```Python
T.im2col(
    img: BufferLikeType,
    col: BufferLikeType,
    nhw_step: PrimExpr,
    c_step: PrimExpr,
    kernel: int,
    stride: int,
    dilation: int,
    pad: int,
    annotations: dict | None = None,
) -> PrimExpr
```

* 功能：为二维卷积展开输入图像并搬运到 shared；该便捷形式由编译器安排同步。
* 参数：
	* `img`：global 输入图像，按 NWC/NHWC/NDHWC 排列。
	* `col`：shared 输出展开块。
	* `nhw_step`：输出位置维的 tile 起点。
	* `c_step`：输入通道维的 tile 起点。
	* `kernel`：卷积核尺寸。
	* `stride`：卷积步长。
	* `dilation`：卷积膨胀率。
	* `pad`：输入边界的填充量。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：展开搬运操作表达式。
* 使用注意：输入按 NWC/NHWC/NDHWC 排列，源/目标类型一致。显式 dim_c 与 dim_nw/nhw/nhwd 是本次 tile 的列数/行数，不是整幅张量尺寸；输出尺寸及卷积参数须可在 host 侧确定。传入 barrier 时用户管理到达与等待。
* 使用示例：
	```Python
	@T.prim_func
	def convolution_tile(A: T.Tensor((1, 4, 4, 16), "float16"),
	                     B: T.Tensor((16, 16), "float16")):
	    with T.Kernel(1, threads=128):
	        shared = T.alloc_shared((16, 16), "float16")
	        T.im2col(A, shared, nhw_step=0, c_step=0,
	                 kernel=3, stride=1, dilation=1, pad=1)
	        T.copy(shared, B)
	# 搬运卷积展开的一个 16×16 tile；读取落在图像外的 padding 位置得到零。
	```

## `T.c2d_im2col_1d`

```Python
T.c2d_im2col_1d(
    img: BufferLikeType,
    col: BufferLikeType,
    coord_c: PrimExpr,
    coord_w: PrimExpr,
    coord_n: PrimExpr,
    dim_c: PrimExpr,
    dim_nw: PrimExpr,
    offset_s: PrimExpr,
    output_w: PrimExpr,
    kernel: int,
    stride: int,
    dilation: int,
    pad: int,
    *,
    barrier = None,
    inner_cache_policy: CachePolicy | int | None = None,
    outer_cache_policy: CachePolicy | int | None = None,
    annotations: dict | None = None,
) -> PrimExpr
```

* 功能：显式展开 1 维 NWC 图像；空间坐标、输出尺寸、步长等参数的顺序严格按签名传入。
* 参数：
	* `img`：global 输入图像，按 NWC/NHWC/NDHWC 排列。
	* `col`：shared 输出展开块。
	* `coord_c`：通道起始坐标。
	* `coord_w`：输出宽度空间的起始坐标；结合 stride/dilation/pad 映射到输入。
	* `coord_n`：batch 起始坐标。
	* `dim_c`：本次 tile 的通道元素数，对应 col 最后一维；不是整幅输入的通道数。
	* `dim_nw`：本次 tile 的展平输出位置数，对应 col 倒数第二维。
	* `offset_s`：一维卷积核采样点偏移。
	* `output_w`：卷积输出宽度。
	* `kernel`：卷积核尺寸。
	* `stride`：卷积步长。
	* `dilation`：卷积膨胀率。
	* `pad`：输入边界的填充量。
	* `barrier`：可选 shared barrier；传入时用户管理到达和等待，None 使用自动同步形式。
	* `inner_cache_policy`：内部缓存策略："cache_none"、"cache_once"、"cache_normal"、"cache_persist"，或对应的 0、1、2、3；None 使用默认策略。
	* `outer_cache_policy`：外部缓存策略："cache_none"、"cache_once"、"cache_normal"、"cache_persist"，或对应的 0、1、2、3；None 使用默认策略。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：展开搬运操作表达式。
* 使用注意：输入按 NWC/NHWC/NDHWC 排列，源/目标类型一致。显式 dim_c 与 dim_nw/nhw/nhwd 是本次 tile 的列数/行数，不是整幅张量尺寸；输出尺寸及卷积参数须可在 host 侧确定。传入 barrier 时用户管理到达与等待。
* 使用示例：
	```Python
	@T.prim_func
	def im2col_tile(A: T.Tensor((1, 4, 16), "float16"),
	                B: T.Tensor((4, 16), "float16")):
	    with T.Kernel(1, threads=128):
	        shared = T.alloc_shared((4, 16), "float16")
	        T.c2d_im2col_1d(A, shared, 0, 0, 0, 16, 4, 1, 4, 3, 1, 1, 1)
	        T.copy(shared, B)
	# 本次搬运 4 个输出位置、每个位置 16 个通道。
	# 选择核中心偏移，stride=dilation=1 且 pad=1；不传 barrier 使用自动同步。
	```

## `T.c2d_im2col_2d`

```Python
T.c2d_im2col_2d(
    img: BufferLikeType,
    col: BufferLikeType,
    coord_c: PrimExpr,
    coord_w: PrimExpr,
    coord_h: PrimExpr,
    coord_n: PrimExpr,
    dim_c: PrimExpr,
    dim_nhw: PrimExpr,
    offset_h: PrimExpr,
    offset_w: PrimExpr,
    output_w: PrimExpr,
    output_h: PrimExpr,
    stride_w: PrimExpr,
    stride_h: PrimExpr,
    dilation_w: PrimExpr,
    dilation_h: PrimExpr,
    pad_w: PrimExpr,
    pad_h: PrimExpr,
    *,
    barrier = None,
    inner_cache_policy: CachePolicy | int | None = None,
    outer_cache_policy: CachePolicy | int | None = None,
    annotations: dict | None = None,
) -> PrimExpr
```

* 功能：显式展开 2 维 NHWC 图像；空间坐标、输出尺寸、步长等参数的顺序严格按签名传入。
* 参数：
	* `img`：global 输入图像，按 NWC/NHWC/NDHWC 排列。
	* `col`：shared 输出展开块。
	* `coord_c`：通道起始坐标。
	* `coord_w`：输出宽度空间的起始坐标；结合 stride/dilation/pad 映射到输入。
	* `coord_h`：输出高度空间的起始坐标。
	* `coord_n`：batch 起始坐标。
	* `dim_c`：本次 tile 的通道元素数，对应 col 最后一维；不是整幅输入的通道数。
	* `dim_nhw`：本次 tile 的展平输出位置数，对应 col 倒数第二维。
	* `offset_h`：卷积核高度采样点偏移。
	* `offset_w`：卷积核宽度采样点偏移。
	* `output_w`：卷积输出宽度。
	* `output_h`：卷积输出高度。
	* `stride_w`：宽度方向的卷积步长。
	* `stride_h`：高度方向的卷积步长。
	* `dilation_w`：宽度方向的膨胀率。
	* `dilation_h`：高度方向的膨胀率。
	* `pad_w`：宽度方向的边界填充量。
	* `pad_h`：高度方向的边界填充量。
	* `barrier`：可选 shared barrier；传入时用户管理到达和等待，None 使用自动同步形式。
	* `inner_cache_policy`：内部缓存策略："cache_none"、"cache_once"、"cache_normal"、"cache_persist"，或对应的 0、1、2、3；None 使用默认策略。
	* `outer_cache_policy`：外部缓存策略："cache_none"、"cache_once"、"cache_normal"、"cache_persist"，或对应的 0、1、2、3；None 使用默认策略。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：展开搬运操作表达式。
* 使用注意：输入按 NWC/NHWC/NDHWC 排列，源/目标类型一致。显式 dim_c 与 dim_nw/nhw/nhwd 是本次 tile 的列数/行数，不是整幅张量尺寸；输出尺寸及卷积参数须可在 host 侧确定。传入 barrier 时用户管理到达与等待。
* 使用示例：
	```Python
	@T.prim_func
	def im2col_tile(A: T.Tensor((1, 4, 4, 16), "float16"),
	                B: T.Tensor((4, 16), "float16")):
	    with T.Kernel(1, threads=128):
	        shared = T.alloc_shared((4, 16), "float16")
	        T.c2d_im2col_2d(A, shared, 0, 0, 0, 0, 16, 4, 1, 1,
	                         4, 4, 1, 1, 1, 1, 1, 1)
	        T.copy(shared, B)
	# 本次搬运 4 个输出位置、每个位置 16 个通道。
	# 选择核中心偏移，stride=dilation=1 且 pad=1；不传 barrier 使用自动同步。
	```

## `T.c2d_im2col_3d`

```Python
T.c2d_im2col_3d(
    img: BufferLikeType,
    col: BufferLikeType,
    coord_c: PrimExpr,
    coord_w: PrimExpr,
    coord_h: PrimExpr,
    coord_d: PrimExpr,
    coord_n: PrimExpr,
    dim_c: PrimExpr,
    dim_nhwd: PrimExpr,
    offset_d: PrimExpr,
    offset_h: PrimExpr,
    offset_w: PrimExpr,
    output_w: PrimExpr,
    output_h: PrimExpr,
    output_d: PrimExpr,
    stride_w: PrimExpr,
    stride_h: PrimExpr,
    stride_d: PrimExpr,
    dilation_w: PrimExpr,
    dilation_h: PrimExpr,
    dilation_d: PrimExpr,
    pad_w: PrimExpr,
    pad_h: PrimExpr,
    pad_d: PrimExpr,
    *,
    barrier = None,
    inner_cache_policy: CachePolicy | int | None = None,
    outer_cache_policy: CachePolicy | int | None = None,
    annotations: dict | None = None,
) -> PrimExpr
```

* 功能：显式展开 3 维 NDHWC 图像；空间坐标、输出尺寸、步长等参数的顺序严格按签名传入。
* 参数：
	* `img`：global 输入图像，按 NWC/NHWC/NDHWC 排列。
	* `col`：shared 输出展开块。
	* `coord_c`：通道起始坐标。
	* `coord_w`：输出宽度空间的起始坐标；结合 stride/dilation/pad 映射到输入。
	* `coord_h`：输出高度空间的起始坐标。
	* `coord_d`：输出深度空间的起始坐标。
	* `coord_n`：batch 起始坐标。
	* `dim_c`：本次 tile 的通道元素数，对应 col 最后一维；不是整幅输入的通道数。
	* `dim_nhwd`：本次 tile 的展平输出位置数，对应 col 倒数第二维。
	* `offset_d`：卷积核深度采样点偏移。
	* `offset_h`：卷积核高度采样点偏移。
	* `offset_w`：卷积核宽度采样点偏移。
	* `output_w`：卷积输出宽度。
	* `output_h`：卷积输出高度。
	* `output_d`：卷积输出深度。
	* `stride_w`：宽度方向的卷积步长。
	* `stride_h`：高度方向的卷积步长。
	* `stride_d`：深度方向的卷积步长。
	* `dilation_w`：宽度方向的膨胀率。
	* `dilation_h`：高度方向的膨胀率。
	* `dilation_d`：深度方向的膨胀率。
	* `pad_w`：宽度方向的边界填充量。
	* `pad_h`：高度方向的边界填充量。
	* `pad_d`：深度方向的边界填充量。
	* `barrier`：可选 shared barrier；传入时用户管理到达和等待，None 使用自动同步形式。
	* `inner_cache_policy`：内部缓存策略："cache_none"、"cache_once"、"cache_normal"、"cache_persist"，或对应的 0、1、2、3；None 使用默认策略。
	* `outer_cache_policy`：外部缓存策略："cache_none"、"cache_once"、"cache_normal"、"cache_persist"，或对应的 0、1、2、3；None 使用默认策略。
	* `annotations`：可选操作注解字典；省略时使用默认行为。
* 返回值：展开搬运操作表达式。
* 使用注意：输入按 NWC/NHWC/NDHWC 排列，源/目标类型一致。显式 dim_c 与 dim_nw/nhw/nhwd 是本次 tile 的列数/行数，不是整幅张量尺寸；输出尺寸及卷积参数须可在 host 侧确定。传入 barrier 时用户管理到达与等待。
* 使用示例：
	```Python
	@T.prim_func
	def im2col_tile(A: T.Tensor((1, 2, 2, 2, 16), "float16"),
	                B: T.Tensor((4, 16), "float16")):
	    with T.Kernel(1, threads=128):
	        shared = T.alloc_shared((4, 16), "float16")
	        T.c2d_im2col_3d(A, shared, 0, 0, 0, 0, 0, 16, 4, 1, 1, 1,
	                         2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1)
	        T.copy(shared, B)
	# 本次搬运 4 个输出位置、每个位置 16 个通道。
	# 选择核中心偏移，stride=dilation=1 且 pad=1；不传 barrier 使用自动同步。
	```

## `T.c2d_im2col`

```Python
T.c2d_im2col(img, col, nhw_step, c_step, kernel, stride, dilation, pad,
             eviction_policy=None, annotations=None)
```

* 功能：保留旧版二维 im2col 的兼容入口
* 参数：逻辑参数与 T.im2col 相同；eviction_policy 为历史参数，不应作为 MP31 的 TME 缓存策略使用；annotations 为附加注解。
* 返回值：卷积展开搬运表达式。
* 使用注意：已弃用，新代码使用 T.im2col 或显式 T.c2d_im2col_2d。MP31 的 inner/outer cache policy 见显式接口。
* 使用示例：
	```Python
	T.im2col(A, shared, nhw_step=0, c_step=0,
	         kernel=3, stride=1, dilation=1, pad=1)
	```
