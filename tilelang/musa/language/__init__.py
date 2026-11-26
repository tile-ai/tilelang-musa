"""MUSA language dialect: common TileLang plus MUSA extensions."""

from __future__ import annotations

from tilelang.language.common import *  # noqa: F401,F403
from tilelang.language.common import __all__ as _COMMON_ALL
from tilelang.language.annotations import annotate_l2_hit_ratio, annotate_min_blocks_per_sm  # noqa: F401
from tilelang.language.builtin import (  # noqa: F401
    barrier_arrive,
    barrier_wait,
    get_lane_idx,
    get_warp_idx,
    get_warp_idx_sync,
    get_warp_group_idx,
    ldg128,
    ldg256,
    ldg32,
    ldg64,
    mbarrier_arrive,
    mbarrier_wait_parity,
    match_all_sync,
    match_any_sync,
    shuffle_elect,
    stg128,
    stg256,
    stg32,
    stg64,
)
from tilelang.language.math_intrinsics import (  # noqa: F401
    __cos,
    __exp,
    __exp10,
    __log,
    __log2,
    __log10,
    __sin,
    __tan,
    fast_rcp,
    ieee_add,
    ieee_fdiv,
    ieee_fmaf,
    ieee_frcp,
    ieee_frsqrt,
    ieee_fsqrt,
    ieee_mul,
    ieee_sub,
)

from .annotations import annotate_layout  # noqa: F401
from .gemm_op import gemm, wait_wgmma, warpgroup_commit_batch, warpgroup_wait, lma_wait  # noqa: F401
from .kernel import Kernel  # noqa: F401
from .warpgroup import WarpSpecialize, ws  # noqa: F401
from .cast_op import cast  # noqa: F401
from .loop import Unroll, unroll  # noqa: F401
from .math_intrinsics import fma2, fma4, mixed_mul, mixed_exp2, fp8_to_fp16, clamp  # noqa: F401
from .reduce_op import *  # noqa: F401,F403
from .reduce_op import __all__ as _REDUCE_ALL
from .builtin import *  # noqa: F401,F403
from .builtin import __all__ as _BUILTIN_ALL
from .print import *  # noqa: F401,F403
from .print import __all__ as _PRINT_ALL
from .fast_divmod import *  # noqa: F401,F403
from .fast_divmod import __all__ as _FAST_DIVMOD_ALL
from .sqmma import *  # noqa: F401,F403
from .sqmma import __all__ as _SQMMA_ALL
from .wmma import *  # noqa: F401,F403
from .wmma import __all__ as _WMMA_ALL
from .copy_op import *  # noqa: F401,F403
from .copy_op import __all__ as _COPY_ALL
from .robust import *  # noqa: F401,F403
from .robust import __all__ as _ROBUST_ALL
from .random import *  # noqa: F401,F403
from .random import __all__ as _RANDOM_ALL
from .atomic import *  # noqa: F401,F403
from .atomic import __all__ as _ATOMIC_ALL
from .distributed import *  # noqa: F401,F403
from .distributed import __all__ as _DISTRIBUTED_ALL

from .im2col_op import *  # noqa: F401,F403
from .im2col_op import __all__ as _IM2COL_ALL

_MUSA_API_ALL = (
    "annotate_layout",
    "annotate_l2_hit_ratio",
    "annotate_min_blocks_per_sm",
    "Kernel",
    "WarpSpecialize",
    "ws",
    "gemm",
    "wait_wgmma",
    "warpgroup_commit_batch",
    "warpgroup_wait",
    "lma_wait",
    "cast",
    "clamp",
    "mixed_mul",
    "mixed_exp2",
    "fp8_to_fp16",
    "Unroll",
    "unroll",
    "__cos",
    "__exp",
    "__exp10",
    "__log",
    "__log2",
    "__log10",
    "__sin",
    "__tan",
    "barrier_arrive",
    "barrier_wait",
    "fast_rcp",
    "fma4",
    "get_lane_idx",
    "get_warp_idx",
    "get_warp_idx_sync",
    "get_warp_group_idx",
    "ieee_add",
    "ieee_fdiv",
    "ieee_fmaf",
    "ieee_frcp",
    "ieee_frsqrt",
    "ieee_fsqrt",
    "ieee_mul",
    "ieee_sub",
    "ldg128",
    "ldg256",
    "ldg32",
    "ldg64",
    "mbarrier_arrive",
    "mbarrier_wait_parity",
    "match_all_sync",
    "match_any_sync",
    "shuffle_elect",
    "stg128",
    "stg256",
    "stg32",
    "stg64",
)

__tilelang_dialect__ = "musa"
__all__ = tuple(
    dict.fromkeys(
        (
            *_COMMON_ALL,
            *_MUSA_API_ALL,
            *_BUILTIN_ALL,
            *_PRINT_ALL,
            *_FAST_DIVMOD_ALL,
            *_SQMMA_ALL,
            *_WMMA_ALL,
            *_COPY_ALL,
            *_IM2COL_ALL,
            *_ROBUST_ALL,
            *_REDUCE_ALL,
            *_RANDOM_ALL,
            *_ATOMIC_ALL,
            *_DISTRIBUTED_ALL,
        )
    )
)

del (
    _COMMON_ALL,
    _MUSA_API_ALL,
    _BUILTIN_ALL,
    _PRINT_ALL,
    _FAST_DIVMOD_ALL,
    _SQMMA_ALL,
    _WMMA_ALL,
    _COPY_ALL,
    _IM2COL_ALL,
    _ROBUST_ALL,
    _REDUCE_ALL,
    _RANDOM_ALL,
    _ATOMIC_ALL,
    _DISTRIBUTED_ALL,
)
