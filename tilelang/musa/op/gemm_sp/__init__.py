from tilelang.musa.target import target_is_mp31
from tilelang.tileop.gemm_sp.registry import register_gemm_sp_impl

from .gemm_sp_fma import GEMM_SP_INST_FMA, GemmSPFMA


register_gemm_sp_impl("musa.mp31.fma.sp", GEMM_SP_INST_FMA, target_is_mp31, GemmSPFMA)
