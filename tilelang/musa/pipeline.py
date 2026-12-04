from __future__ import annotations

from tvm import IRModule, s_tir, tirx
from tvm.target import Target

import tilelang
from tilelang.backend.pass_pipeline import PassPipeline, register_pipeline
from tilelang.backend.pass_pipeline.pipeline_utils import (
    LayoutVisual,
    allow_vectorize,
    should_disable_shared_memory_reuse,
    should_enable_aggressive_merge,
    should_enable_race_check,
    should_force_let_inline,
)
from tilelang.musa.target import target_get_arch
from tilelang.musa.transform.fragment_vectorize import (
    LowerScalarFragmentLoops,
    MarkScalarFragmentLoops,
    RemoveScalarFragmentScopes,
    disable_fragment_vectorize,
)
from tilelang.musa.transform.legacy_sqmma_layout import ResolveLegacySQMMALayouts
from tilelang.musa.transform.legalize_fp4 import LegalizeFP4MemoryAccess
from tilelang.musa.transform.legalize_tf32 import LegalizeTF32Constants
from tilelang.musa.transform.random_scope import PreserveRandomScopes, VectorizeRandomDraws
from tilelang.musa.transform.shared_alignment import RecordSQMMAAlignment
from tilelang.musa.transform.shared_update_vectorize import GroupSharedUpdates


def _allow_warp_specialized(target: Target) -> bool:
    if target_get_arch(target) != "mp_31":
        return False
    pass_ctx = tilelang.transform.get_pass_context()
    return not pass_ctx.config.get("tl.disable_warp_specialized", False)


def MUSAPassPipelineBody(mod: IRModule, target: Target) -> IRModule:
    # tilelang.lower(target=...) is also a public entry point: unlike JIT
    # compilation it need not be called inside a Target context. Layout and
    # vectorization planners query Target.current(), so bind it for the full
    # MUSA pipeline and restore the caller's context on return.
    with target:
        return _lower_musa_module(mod, target)


def _lower_musa_module(mod: IRModule, target: Target) -> IRModule:
    pass_ctx = tilelang.transform.get_pass_context()
    enable_conjugate_bridge = (
        target_get_arch(target) == "mp_31" and bool(pass_ctx.config.get("tl.musa_conjugate_bridge", False))
    )
    cb_state = {}
    if enable_conjugate_bridge:
        mod = tilelang.musa.transform.ConjugateBridge(cb_state)(mod)

    mod = LegalizeTF32Constants(mod)
    mod = tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    mod = PreserveRandomScopes(mod)
    mod = tilelang.musa.transform.AnnotateRuntimePointerTMECopies()(mod)

    if should_force_let_inline():
        mod = tilelang.transform.LetInline()(mod)
    mod = tilelang.transform.AddWrapperForSingleBufStore()(mod)
    mod = tilelang.transform.LegalizeNegativeIndex()(mod)
    if should_enable_race_check():
        mod = tilelang.transform.VerifyParallelLoop()(mod)
    mod = tilelang.musa.transform.PrepareLSUCacheHint()(mod)
    mod = tilelang.transform.InjectAssumes()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.CanonicalizeLegacyReducer()(mod)
    mod = tilelang.transform.VerifyReducerEpoch()(mod)
    mod = tilelang.transform.VerifyBufferInit()(mod)
    if _allow_warp_specialized(target):
        mod = tilelang.musa.transform.ProducerConsumerWarpSpecialized()(mod)
    mod = tilelang.transform.IfStmtBinding()(mod)
    mod = tilelang.transform.PipelinePlanning()(mod)
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)
    mod = tilelang.transform.Simplify()(mod)

    mod = ResolveLegacySQMMALayouts(mod)
    mod = tilelang.musa.transform.LowerIEEEReciprocal()(mod)
    mod = tilelang.musa.transform.PrepareWmmaLayouts()(mod)
    mod = tilelang.transform.LayoutInference()(mod)
    mod = tilelang.transform.ReducerPlanAndMaterialize()(mod)
    LayoutVisual(mod)
    mod = MarkScalarFragmentLoops(disable_fragment_vectorize(pass_ctx))(mod)
    mod = VectorizeRandomDraws(mod)
    mod = tilelang.transform.LowerTileOp()(mod)
    mod = tilelang.musa.transform.LowerExplicitAsyncCopy()(mod)
    mod = LowerScalarFragmentLoops(mod)
    mod = tilelang.transform.VerifyReducerConsumed()(mod)
    mod = tilelang.musa.transform.LowerTMEIntrin()(mod)
    mod = tilelang.musa.transform.LowerL2Persistent()(mod)

    mod = GroupSharedUpdates()(mod)
    mod = tilelang.musa.transform.DecoupleTypeCast()(mod)
    mod = LegalizeFP4MemoryAccess()(mod)
    mod = tilelang.transform.LegalizeVectorizedLoop()(mod)
    mod = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    mod = tilelang.transform.LowerAccessPtr()(mod)
    mod = tilelang.transform.Simplify()(mod)
    if pass_ctx.config.get("tl.enable_musa_burst", False):
        mod = tilelang.musa.transform.LateVectorizePlanner()(mod)
    mod = RemoveScalarFragmentScopes(mod)
    mod = tilelang.transform.HoistNonRestrictParams()(mod)

    mod = tilelang.transform.PlanAndUpdateBufferAllocationLocation()(mod)
    mod = tilelang.transform.HoistGlobalBufferAllocations()(mod)
    mod = tilelang.transform.LowerOpaqueBlock()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tirx.transform.NarrowDataType(32)(mod)
    if pass_ctx.config.get("tl.disable_index_type_promotion", False):
        mod = tilelang.musa.transform.FlattenBufferWithoutPromotion()(mod)
    else:
        mod = tilelang.transform.FlattenBuffer()(mod)
        mod = tilelang.transform.ConfigIndexBitwidth()(mod)
    mod = tirx.transform.Simplify()(mod)
    mod = tilelang.transform.VectorizeLoop(enable_vectorize=allow_vectorize(pass_ctx=pass_ctx))(mod)
    mod = tilelang.transform.StorageRewrite()(mod)
    mod = tilelang.transform.LoopUnswitching()(mod)
    mod = tilelang.transform.UnrollLoop()(mod)
    mod = s_tir.transform.RenormalizeSplitPattern()(mod)
    mod = tirx.transform.Simplify()(mod)
    mod = tirx.transform.RemoveNoOp()(mod)
    mod = s_tir.transform.HoistIfThenElse()(mod)

    mod = tirx.transform.VerifyMemory()(mod)
    mod = tirx.transform.AnnotateEntryFunc()(mod)
    mod = s_tir.transform.InferFragment()(mod)
    mod = tilelang.transform.LowerThreadAllreduce()(mod)
    mod = tilelang.musa.transform.VectorizeSingleSide()(mod)
    mod = tilelang.musa.transform.LowerLegacyAsyncCopy()(mod)
    # Rewrite robust reads before LDG lowering so neither path can discard
    # the other one's source bounds. Host descriptors are prepared before
    # host/device splitting, just like the existing TME descriptor path.
    mod = tilelang.musa.transform.LowerRobustCopy()(mod)
    mod = tilelang.musa.transform.LowerLSUCopyHints()(mod)
    mod = tilelang.musa.transform.PrepareLSUCacheHint()(mod)
    mod = tilelang.musa.transform.LowerLSUCacheHint()(mod)
    mod = tilelang.musa.transform.LowerLDGSTG()(mod)
    # Run immediately before host/device splitting. Public fast-div markers
    # remain opaque until here so a fast_divmod pair can share its quotient;
    # host-side magic parameter setup must not be inlined into device code.
    mod = tilelang.musa.transform.LowerFastDivmod()(mod)

    mod = tilelang.transform.AnnotateDeviceRegions()(mod)
    mod = tilelang.transform.SplitHostDevice()(mod)
    mod = tilelang.transform.AnnotateReadOnlyParams()(mod)
    mod = RecordSQMMAAlignment(mod)

    enable_aggressive_merge = should_enable_aggressive_merge(pass_ctx=pass_ctx, target=target)
    disable_reuse = should_disable_shared_memory_reuse(pass_ctx=pass_ctx)
    mod = tilelang.transform.MergeSharedMemoryAllocations(
        enable_aggressive_merge=enable_aggressive_merge,
        disable_reuse=disable_reuse,
    )(mod)

    mod = tilelang.transform.ThreadSync("shared")(mod)
    mod = tilelang.transform.ThreadSync("shared.dyn")(mod)
    if enable_conjugate_bridge:
        mod = tilelang.musa.transform.PruneDisjointSharedSync(cb_state)(mod)
    if target_get_arch(target) == "mp_31":
        mod = tilelang.musa.transform.LowerPartialThreadSync()(mod)
    mod = tilelang.musa.transform.LowerAsyncCopy()(mod)
    mod = tilelang.musa.transform.MergeAsyncCopy()(mod)
    mod = tilelang.transform.LowerAccessPtr()(mod)
    mod = tilelang.transform.MergeIfStmt()(mod)
    mod = tilelang.musa.transform.MergeAsyncCopyGuards()(mod)
    mod = tilelang.transform.MakePackedAPI()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.musa.transform.LowerDeviceKernelLaunch()(mod)
    if enable_conjugate_bridge:
        mod = tilelang.musa.transform.VectorizeLocalMaxMerge()(mod)
        mod = tilelang.musa.transform.LowerMaskedConsumerBarrier(cb_state)(mod)
    return mod


register_pipeline(PassPipeline("musa", MUSAPassPipelineBody))
