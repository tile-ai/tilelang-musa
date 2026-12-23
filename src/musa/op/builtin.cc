/*!
 * \file tl/musa/op/builtin.cc
 * \brief Register thin bindings to MUSA C functions and templates.
 */

#include "musa/op/builtin.h"

#include <tvm/ir/transform.h>
#include <tvm/tirx/op_attr_types.h>

TVM_REGISTER_PASS_CONFIG_OPTION("tl.musa_lpt_grid_schedule", tvm::Bool);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.musa_adaptive_ws_demotion", tvm::Bool);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.musa_ws_demotion_min_spill_bytes",
                                tvm::Integer);

namespace tvm {
namespace tl {
namespace musa {

const Op &vectorized_rng_rand() {
  static const Op &op = Op::Get("tl.musa.vectorized_rng_rand");
  return op;
}

const Op &vectorized_rng_uniform() {
  static const Op &op = Op::Get("tl.musa.vectorized_rng_uniform");
  return op;
}

const Op &vectorized_rng_normal() {
  static const Op &op = Op::Get("tl.musa.vectorized_rng_normal");
  return op;
}

const Op &barrier_alloc() {
  static const Op &op = Op::Get("tl.musa.barrier_alloc");
  return op;
}

const Op &async_copy_commit_group() {
  static const Op &op = Op::Get("tl.musa.async_copy_commit_group");
  return op;
}

const Op &async_copy_wait_group() {
  static const Op &op = Op::Get("tl.musa.async_copy_wait_group");
  return op;
}

const Op &fma4() {
  static const Op &op = Op::Get("tl.musa.fma4");
  return op;
}

const Op &ffs() {
  static const Op &op = Op::Get("tl.musa.ffs");
  return op;
}

const Op &mul_half_float_to_bfloat16_x4() {
  static const Op &op = Op::Get("tl.musa.mul_half_float_to_bfloat16_x4");
  return op;
}

const Op &lsu_ld_cache_hint() {
  static const Op &op = Op::Get("tl.musa.lsu_ld_cache_hint");
  return op;
}

const Op &lsu_ld_volatile_cache_hint() {
  static const Op &op = Op::Get("tl.musa.lsu_ld_volatile_cache_hint");
  return op;
}

const Op &lsu_st_cache_hint() {
  static const Op &op = Op::Get("tl.musa.lsu_st_cache_hint");
  return op;
}

} // namespace musa
} // namespace tl
} // namespace tvm

using namespace tvm;
using namespace tvm::tirx;

// Carry the logical iteration through VectorizeLoop. Codegen advances the
// implicit RNG state once for each result lane, without scalarizing memory ops.
TVM_REGISTER_OP("tl.musa.vectorized_rng_rand")
    .set_num_inputs(-1)
    .set_attr<TVectorizable>("TVectorizable", true)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.vectorized_rng_uniform")
    .set_num_inputs(-1)
    .set_attr<TVectorizable>("TVectorizable", true)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.vectorized_rng_normal")
    .set_num_inputs(-1)
    .set_attr<TVectorizable>("TVectorizable", true)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.clamp")
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kPure));

TVM_REGISTER_OP("tl.musa.get_rank")
    .set_num_inputs(0)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kReadState));

TVM_REGISTER_OP("tl.musa.wait_eq")
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.ldg128_peer")
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque))
    .set_attr<TGlobalSymbol>("TGlobalSymbol", "tl::load_global_128_peer");

TVM_REGISTER_OP("tl.musa.stg128_peer")
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque))
    .set_attr<TGlobalSymbol>("TGlobalSymbol", "tl::store_global_128_peer");

TVM_REGISTER_OP("tl.musa.peer_warp_reduce128")
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.peer_release_fence")
    .set_num_inputs(0)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque))
    .set_attr<TGlobalSymbol>("TGlobalSymbol", "tl::peer_release_fence");

// Compiler allocation token, resolved per device function after splitting.
// EmbedInfo prevents ordinary arithmetic CSE from merging independent pools.
TVM_REGISTER_OP("tl.musa.barrier_alloc")
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kEmbedInfo));

TVM_REGISTER_OP("tl.musa.sched_boundary")
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque))
    .set_attr<TGlobalSymbol>("TGlobalSymbol", "tl::sched_boundary");

TVM_REGISTER_OP("tl.musa.async_copy_commit_group")
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.async_copy_wait_group")
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.fma4")
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kPure))
    .set_attr<TScriptPrinterName>("TScriptPrinterName", "fma4");

// Thread-local bit operation: no memory or execution-mask dependency.
TVM_REGISTER_OP("tl.musa.ffs")
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kPure))
    .set_attr<TScriptPrinterName>("TScriptPrinterName", "__ffs");

TVM_REGISTER_OP("tl.musa.mul_half_float_to_bfloat16_x4")
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kPure))
    .set_attr<TScriptPrinterName>("TScriptPrinterName",
                                  "mul_half_float_to_bfloat16_x4");

// A fence affects memory ordering and must not be removed as a pure call.
TVM_REGISTER_OP("tl.musa.fence_sys")
    .set_num_inputs(0)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque))
    .set_attr<TGlobalSymbol>("TGlobalSymbol", "tl::fence_sys")
    .set_attr<TScriptPrinterName>("TScriptPrinterName", "fence_sys");

TVM_REGISTER_OP("tl.musa.lsu_ld_cache_hint")
    .set_num_inputs(5)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kReadState));

// Volatile reads must survive dead-code elimination and common-subexpression
// elimination even when the returned value is unused.
TVM_REGISTER_OP("tl.musa.lsu_ld_volatile_cache_hint")
    .set_num_inputs(5)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.mulhi")
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kPure));

TVM_REGISTER_OP("tl.musa.memcpy")
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.load_volatile")
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.thread_async_copy")
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.barrier_arrive_noret")
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.depend")
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.local_load")
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.local_store")
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.reduce_registers")
    .set_num_inputs(10)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.tce_commit_group")
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.tce_wait_group")
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

// Explicit mixed operations can be widened without changing their native rounding.
TVM_REGISTER_OP("tl.musa.mixed_mul")
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kPure))
    .set_attr<TVectorizable>("TVectorizable", true);
TVM_REGISTER_OP("tl.musa.mixed_exp2")
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kPure))
    .set_attr<TVectorizable>("TVectorizable", true);

TVM_REGISTER_OP("tl.musa.fp8_to_fp16")
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kPure));

TVM_REGISTER_OP("tl.musa.lsu_st_cache_hint")
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.ldmatrix")
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.musa.sync_grid_mbarrier")
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque))
    .set_attr<TGlobalSymbol>("TGlobalSymbol", "tl::grid_sync_mbarrier");
TVM_REGISTER_OP("tl.musa.multirank_sync")
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kOpaque))
    .set_attr<TGlobalSymbol>("TGlobalSymbol", "tl::multirank_sync");

TVM_REGISTER_OP("tl.musa.ieee_frcp_rn")
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind", Integer(CallEffectKind::kPure))
    .set_attr<TVectorizable>("TVectorizable", true);
