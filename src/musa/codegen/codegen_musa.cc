/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file codegen_musa.cc
 */

#include "codegen_musa.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>
#include <tvm/s_tir/stmt.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/index_map.h>
#include <tvm/tirx/stmt_functor.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "literal/musa_half_t.h"
#include "literal/musa_int8_t.h"
#include "musa/op/builtin.h"
#include "musa/op/robust.h"
#include "op/builtin.h"
#include "runtime/pack_args.h"
#include "support/process_id.h"
#include "support/utils.h"
#include "target/build_common.h"
#include "target/source/codegen_source_base.h"
#include "target/cuda/ptx.h"
#include "tirx/transform/ir_utils.h"

#include "support/check.h"

namespace tvm {
namespace codegen {

namespace {

constexpr const char *kEnableFMAContraction = "tl.enable_fma_contraction";

// Enforce clamp's single-evaluation contract without changing other intrinsic
// lowering (in particular the existing per-lane RNG draw path).
// Local storage may use a native vector even when ordinary expression codegen
// uses an SDK aggregate or a packed integer. Keep bit-packed and wrapper-only
// formats on their existing storage path.
bool IsValueLocalElementType(DataType t) {
  return t.is_scalar() &&
         ((t.is_float() &&
           (t.bits() == 16 || t.bits() == 32 || t.bits() == 64)) ||
          t.is_bfloat16() ||
          ((t.is_int() || t.is_uint()) && (t.bits() == 8 || t.bits() == 16 ||
                                           t.bits() == 32 || t.bits() == 64)));
}

// A value vector has no addressable backing array. Reject every use that
// needs an address, a different buffer view, a dynamic lane, or a partial
// vector.
std::unordered_map<const VarNode *, Buffer>
FindValueLocalBuffers(const Stmt &body) {
  std::unordered_map<const VarNode *, Buffer> buffers;
  PostOrderVisit(body, [&](const ffi::ObjectRef &node) {
    const auto *alloc = node.as<AllocBufferNode>();
    if (!alloc)
      return;
    const Buffer &buffer = alloc->buffer;
    DataType dtype = buffer->dtype;
    auto size = ffi::GetRef<AllocBuffer>(alloc).ConstantAllocationSize();
    if (buffer.scope() == "local" && buffer->shape.size() == 1 &&
        buffer->strides.empty() && is_zero(buffer->elem_offset) &&
        alloc->annotations.empty() && IsValueLocalElementType(dtype) &&
        size.has_value() && (size.value() == 2 || size.value() == 4)) {
      buffers.emplace(buffer->data.get(), buffer);
    }
  });
  auto same_view = [](const Buffer &buffer, const Buffer &allocated) {
    return buffer->dtype == allocated->dtype &&
           buffer.scope() == allocated.scope() && buffer->shape.size() == 1 &&
           is_const_int(buffer->shape[0],
                        Downcast<IntImm>(allocated->shape[0])->value) &&
           buffer->strides.empty() && is_zero(buffer->elem_offset);
  };
  auto check_access = [&](const Buffer &buffer, const ffi::Array<PrimExpr> &indices,
                          DataType dtype, bool predicated) {
    auto it = buffers.find(buffer->data.get());
    if (it == buffers.end())
      return;
    bool valid = same_view(buffer, it->second) && indices.size() == 1 &&
                 !predicated && dtype.element_of() == buffer->dtype;
    if (valid) {
      int64_t size = Downcast<IntImm>(buffer->shape[0])->value;
      if (const auto *lane = indices[0].as<IntImmNode>()) {
        valid = dtype.is_scalar() && lane->value >= 0 && lane->value < size;
      } else if (const auto *ramp = indices[0].as<RampNode>()) {
        valid = is_zero(ramp->base) && is_one(ramp->stride) &&
                dtype.lanes() == size && ramp->dtype.lanes() == size;
      } else {
        valid = false;
      }
    }
    if (!valid)
      buffers.erase(it);
  };
  PostOrderVisit(body, [&](const ffi::ObjectRef &node) {
    if (const auto *var = node.as<VarNode>()) {
      // Buffer accesses do not visit their data Var; any explicit Var use
      // therefore requires an address (access_ptr, pointer alias, extern, ...).
      buffers.erase(var);
    } else if (const auto *load = node.as<BufferLoadNode>()) {
      check_access(load->buffer, load->indices, load->dtype,
                   load->predicate.defined());
    } else if (const auto *store = node.as<BufferStoreNode>()) {
      check_access(store->buffer, store->indices, store->value.dtype(),
                   store->predicate.defined());
    } else if (const auto *decl = node.as<DeclBufferNode>()) {
      auto it = buffers.find(decl->buffer->data.get());
      // Flattening introduces a DeclBuffer for the same scalar view. A
      // different dtype, extent, offset or stride still needs real storage.
      if (it != buffers.end() && !same_view(decl->buffer, it->second))
        buffers.erase(it);
    } else if (const auto *attr = node.as<AttrStmtNode>()) {
      if (const auto *var = attr->node.as<VarNode>())
        buffers.erase(var);
      if (const auto *buffer = attr->node.as<BufferNode>())
        buffers.erase(buffer->data.get());
    } else if (const auto *call = node.as<CallNode>()) {
      if (call->op.same_as(builtin::address_of())) {
        PostOrderVisit(ffi::GetRef<Call>(call), [&](const ffi::ObjectRef &arg) {
          if (const auto *load = arg.as<BufferLoadNode>())
            buffers.erase(load->buffer->data.get());
        });
      }
    }
  });
  return buffers;
}

bool IsPackedVectorLocalElementType(DataType t) {
  return t.is_scalar() &&
         ((t.is_float() && (t.bits() == 16 || t.bits() == 32)) ||
          t.is_bfloat16() || t.is_float8() ||
          ((t.is_int() || t.is_uint()) &&
           (t.bits() == 8 || t.bits() == 16 || t.bits() == 32)));
}

// Local arrays accessed exclusively via aligned 64/128-bit vector ramps can be
// declared directly as native packed vector arrays (e.g. `uint4 buf[N]`).
// Avoiding element-array pointer casts (`*(uint4*)(buf + offset)`) allows MCC's
// LLVM SROA to keep register-staging buffers (such as Sparse MLA KV tiles) in
// registers instead of spilling them into HBM local-memory stack frames.
std::unordered_map<const VarNode *, int> FindPackedVectorLocalBuffers(
    const Stmt &body,
    const std::unordered_map<const VarNode *, Buffer> &value_local_buffers) {
  struct Candidate {
    Buffer buffer;
    int64_t total_elems{0};
    int lanes{0};
  };
  std::unordered_map<const VarNode *, Candidate> candidates;
  PostOrderVisit(body, [&](const ffi::ObjectRef &node) {
    const auto *alloc = node.as<AllocBufferNode>();
    if (!alloc)
      return;
    const Buffer &buffer = alloc->buffer;
    if (value_local_buffers.count(buffer->data.get()))
      return;
    DataType dtype = buffer->dtype;
    auto size = ffi::GetRef<AllocBuffer>(alloc).ConstantAllocationSize();
    if (buffer.scope() == "local" && buffer->shape.size() == 1 &&
        buffer->strides.empty() && is_zero(buffer->elem_offset) &&
        alloc->annotations.empty() && IsPackedVectorLocalElementType(dtype) &&
        size.has_value() && size.value() > 0) {
      candidates.emplace(buffer->data.get(),
                         Candidate{buffer, size.value(), 0});
    }
  });
  if (candidates.empty())
    return {};

  auto same_view = [](const Buffer &buffer, const Buffer &allocated) {
    return buffer->dtype == allocated->dtype &&
           buffer.scope() == allocated.scope() && buffer->shape.size() == 1 &&
           is_const_int(buffer->shape[0],
                        Downcast<IntImm>(allocated->shape[0])->value) &&
           buffer->strides.empty() && is_zero(buffer->elem_offset);
  };
  arith::Analyzer analyzer;
  auto check_access = [&](const Buffer &buffer,
                          const ffi::Array<PrimExpr> &indices, DataType dtype,
                          bool predicated) {
    auto it = candidates.find(buffer->data.get());
    if (it == candidates.end())
      return;
    bool valid = same_view(buffer, it->second.buffer) && indices.size() == 1 &&
                 !predicated && dtype.element_of() == buffer->dtype;
    if (valid) {
      const auto *ramp = indices[0].as<RampNode>();
      int lanes = dtype.lanes();
      int vec_bits = lanes * buffer->dtype.bits();
      if (!ramp || !is_one(ramp->stride) || lanes <= 1 ||
          ramp->dtype.lanes() != lanes || (vec_bits != 64 && vec_bits != 128) ||
          (it->second.total_elems % lanes != 0) ||
          (it->second.lanes != 0 && it->second.lanes != lanes) ||
          !analyzer.CanProveEqual(
              FloorMod(ramp->base, IntImm(ramp->base.dtype(), lanes)), 0)) {
        valid = false;
      } else {
        it->second.lanes = lanes;
      }
    }
    if (!valid)
      candidates.erase(it);
  };
  PostOrderVisit(body, [&](const ffi::ObjectRef &node) {
    if (const auto *var = node.as<VarNode>()) {
      candidates.erase(var);
    } else if (const auto *load = node.as<BufferLoadNode>()) {
      check_access(load->buffer, load->indices, load->dtype,
                   load->predicate.defined());
    } else if (const auto *store = node.as<BufferStoreNode>()) {
      check_access(store->buffer, store->indices, store->value.dtype(),
                   store->predicate.defined());
    } else if (const auto *decl = node.as<DeclBufferNode>()) {
      auto it = candidates.find(decl->buffer->data.get());
      if (it != candidates.end() && !same_view(decl->buffer, it->second.buffer))
        candidates.erase(it);
    } else if (const auto *attr = node.as<AttrStmtNode>()) {
      if (const auto *var = attr->node.as<VarNode>())
        candidates.erase(var);
      if (const auto *buffer = attr->node.as<BufferNode>())
        candidates.erase(buffer->data.get());
    } else if (const auto *call = node.as<CallNode>()) {
      if (call->op.same_as(builtin::address_of())) {
        PostOrderVisit(ffi::GetRef<Call>(call), [&](const ffi::ObjectRef &arg) {
          if (const auto *load = arg.as<BufferLoadNode>())
            candidates.erase(load->buffer->data.get());
        });
      }
    }
  });
  std::unordered_map<const VarNode *, int> result;
  for (const auto &[var, cand] : candidates) {
    if (cand.lanes > 1) {
      result.emplace(var, cand.lanes);
    }
  }
  return result;
}

class ClampArgumentBinder : public ExprMutator {
  PrimExpr VisitExpr_(const BroadcastNode *op) final {
    auto broadcast = Downcast<Broadcast>(ExprMutator::VisitExpr_(op));
    if (SideEffect(broadcast->value) <= CallEffectKind::kPure) {
      return broadcast;
    }
    Var value("clamp_scalar", broadcast->value.dtype());
    return Let(value, broadcast->value, Broadcast(value, broadcast->lanes));
  }
};

std::string GetTmeCacheCallee(const CallNode *op, const char *callee) {
  const auto *inner = op->args[op->args.size() - 2].as<IntImmNode>();
  const auto *outer = op->args[op->args.size() - 1].as<IntImmNode>();
  ICHECK(inner && inner->value >= 0 && inner->value <= 3);
  ICHECK(outer && outer->value >= 0 && outer->value <= 3);
  // Keep the default spelling stable; the template defaults are CACHE_NORMAL.
  if (inner->value == 2 && outer->value == 2) {
    return callee;
  }
  constexpr const char *policies[] = {
      "tl::CacheHint::CACHE_NONE", "tl::CacheHint::CACHE_ONCE",
      "tl::CacheHint::CACHE_NORMAL", "tl::CacheHint::CACHE_PERSIST"};
  return std::string(callee) + "<" + policies[inner->value] + ", " +
         policies[outer->value] + ">";
}

std::optional<DataType> GetAsyncCopyElementType(const PrimExpr &expr) {
  const auto *ptr_call = expr.as<CallNode>();
  if (ptr_call == nullptr) {
    return std::nullopt;
  }
  if (ptr_call->op.same_as(builtin::address_of())) {
    const auto *buffer_load = ptr_call->args[0].as<BufferLoadNode>();
    ICHECK(buffer_load);
    return buffer_load->buffer->dtype;
  }
  if (ptr_call->op.same_as(builtin::tvm_access_ptr())) {
    ICHECK(!ptr_call->args.empty());
    return ptr_call->args[0].dtype();
  }
  if (ptr_call->op.same_as(tl::access_ptr())) {
    ICHECK_EQ(ptr_call->args.size(), 3U);
    const auto *buffer_load = ptr_call->args[0].as<BufferLoadNode>();
    ICHECK(buffer_load);
    return buffer_load->buffer->dtype;
  }
  return std::nullopt;
}

int GetAsyncCopyTransferBytes(const CallNode *op) {
  ICHECK(op->args.size() >= 3U && op->args.size() <= 5U);
  const auto *count = op->args[2].as<IntImmNode>();
  ICHECK(count);
  auto dst_type = GetAsyncCopyElementType(op->args[0]);
  auto src_type = GetAsyncCopyElementType(op->args[1]);
  ICHECK(dst_type.has_value() && src_type.has_value());

  int64_t dst_bits = count->value * dst_type->bits() * dst_type->lanes();
  int64_t src_bits = count->value * src_type->bits() * src_type->lanes();
  ICHECK_EQ(dst_bits, src_bits);
  ICHECK_EQ(dst_bits % 8, 0);
  int64_t bytes = dst_bits / 8;
  ICHECK(bytes == 4 || bytes == 8 || bytes == 16)
      << "T.async_copy requires a transfer width of 4, 8, or 16 bytes, got "
      << bytes;
  return static_cast<int>(bytes);
}

// Keep the existing narrow SDK types and packed arithmetic ABI unchanged.
bool UsePackedVectorStorage(DataType t) {
  const int lanes = t.lanes();
  return ((t.is_float16() || t.is_bfloat16()) &&
          ((lanes > 4 && lanes <= 8 && lanes % 2 == 0) || lanes == 12 ||
           lanes == 16)) ||
         (((t.is_float() && t.bits() == 32) || t.is_tfloat32()) &&
          (lanes == 6 || lanes == 8)) ||
         (t.is_float8() && (lanes == 2 || lanes == 4 || lanes == 8 ||
                            lanes == 16 || lanes == 32)) ||
         ((t.is_int() || t.is_uint()) && t.bits() == 8 &&
          (lanes == 4 || lanes == 8 || lanes == 16 || lanes == 32)) ||
         ((t.is_int() || t.is_uint()) && t.bits() == 16 &&
          (lanes == 6 || lanes == 8)) ||
         ((t.is_int() || t.is_uint()) && t.bits() == 32 && lanes == 8) ||
          ((t.is_int() || t.is_uint()) && t.bits() == 64 && lanes == 8) ||
         (t.is_int() && t.bits() == 32 && (lanes == 16 || lanes == 32)) ||
         (t.is_vector_bool() && (lanes == 6 || lanes == 8 || lanes == 12 ||
                                 lanes == 16 || lanes == 32));
}

// Wide predicates match byte-addressable scalar bool Buffer storage.
DataType VectorStorageElementType(DataType t) {
  if (t.is_tfloat32())
    return DataType::Float(32);
  return t.is_vector_bool() ? DataType::UInt(8) : t.element_of();
}

} // namespace

struct MUSAFastMath {
  std::string operator()(DataType type, const std::string &name) const {
    if (type.is_float()) {
      switch (type.bits()) {
      case 64:
        return name;
      case 32:
        return "__" + name + "f";
      case 16:
        return "h" + name;
      default:
        return "";
      }
    }
    if (type.is_bfloat16()) {
      return "h" + name;
    }
    return "";
  }
};

std::string MUSAGetFP8Type(DataType type) {
  std::stringstream stream;
  int32_t lanes = type.lanes();
  std::string vec;
  if (type.is_scalar()) {
    vec = "";
  } else if (lanes == 2) {
    vec = "x2";
  } else if (lanes == 4) {
    vec = "x4";
  } else if (lanes == 8) {
    vec = "x8";
  } else if (lanes == 16) {
    vec = "x16";
  } else {
    TVM_FFI_THROW(InternalError) << "Only support scalar and vector types of "
                                    "width (2, 4, 8, 16) for FP8";
  }
  stream << "__mt_fp8";
  std::string suffix;
  if (type.code() == DataType::kFloat8_e4m3 ||
      type.code() == DataType::kFloat8_e4m3fn) {
    suffix = "_e4m3";
  } else if (type.code() == DataType::kFloat8_e5m2) {
    suffix = "_e5m2";
  } else if (type.code() == DataType::kFloat8_e8m0fnu) {
    suffix = "_e8m0";
  } else {
    TVM_FFI_THROW(InternalError) << "Unsupported FP8 type in MUSA codegen";
  }
  stream << vec << suffix;
  return stream.str();
}

std::string MUSAGetFP6Type(DataType type) {
  std::stringstream stream;
  int32_t lanes = type.lanes();
  std::string vec;
  if (type.is_scalar()) {
    vec = "";
  } else if (lanes == 2) {
    vec = "x2";
  } else if (lanes == 4) {
    vec = "x4";
  } else if (lanes == 8) {
    vec = "x8";
  } else if (lanes == 16) {
    vec = "x16";
  } else {
    TVM_FFI_THROW(InternalError)
        << "Only support scalar and vector types of width (2, 4) for FP6";
  }
  stream << "__mt_fp6";
  std::string suffix;
  if (type.code() == DataType::kFloat6_e2m3fn) {
    suffix = "_e2m3";
  } else if (type.code() == DataType::kFloat6_e3m2fn) {
    suffix = "_e3m2";
  } else {
    TVM_FFI_THROW(InternalError) << "Unsupported FP6 type in MUSA codegen";
  }
  stream << vec << suffix;
  return stream.str();
}

std::string MUSAGetFP4Type(DataType type) {
  std::stringstream stream;
  int32_t lanes = type.lanes();
  std::string vec;
  if (type.is_scalar()) {
    vec = "";
  } else if (lanes == 2) {
    vec = "x2";
  } else if (lanes == 4) {
    vec = "x4";
  } else if (lanes == 8) {
    vec = "x8";
  } else if (lanes == 16) {
    vec = "x16";
  } else {
    TVM_FFI_THROW(InternalError)
        << "Only support scalar and vector types of width (2, 4) for FP4";
  }
  stream << "__mt_fp4";
  std::string suffix;
  if (type.code() == DataType::kFloat4_e2m1fn) {
    suffix = "_e2m1";
  } else {
    TVM_FFI_THROW(InternalError) << "Unsupported FP4 type in MUSA codegen";
  }
  stream << vec << suffix;
  return stream.str();
}

CodeGenMUSA::CodeGenMUSA(bool enable_fma_contraction)
    : enable_fma_contraction_(enable_fma_contraction) {
  restrict_keyword_ = "__restrict__";
}

void CodeGenMUSA::Init(bool output_ssa) { CodeGenC::Init(output_ssa); }

void CodeGenMUSA::InitFuncState(const PrimFunc &f) {
  CodeGenC::InitFuncState(f);
  // User variables must not hide SDK types used by casts and vector accesses.
  for (const char *type :
       {"half", "mt_bfloat16", "char", "uchar", "short", "ushort", "int",
        "uint", "long", "ulong", "longlong", "ulonglong", "float", "double"}) {
    name_supply_->ReserveName(type);
    for (int lanes : {2, 3, 4}) {
      name_supply_->ReserveName(std::string(type) + std::to_string(lanes));
    }
  }
  for (const char *type :
       {"half8", "mt_bfloat168", "int8_t", "uint8_t", "int16_t", "uint16_t",
        "int32_t", "uint32_t", "int64_t", "uint64_t", "dim3",
        "MUtensorDescriptor"}) {
    name_supply_->ReserveName(type);
  }
}

void CodeGenMUSA::VisitStmt_(const BindNode *op) {
  if (const auto *value = op->value.as<FloatImmNode>()) {
    if (op->var.dtype() == DataType::Float(32) && value->value == 1.0)
      unit_float_vars_.insert(op->var.get());
  }
  if (!op->var.dtype().is_handle() || !op->value.as<VarNode>()) {
    CodeGenC::VisitStmt_(op);
    return;
  }
  // Direct pointer aliases retain const on readonly parameters. Other handle
  // expressions keep CodeGenC's existing typed/shared-pointer declarations.
  std::string value = PrintExpr(op->value);
  if (print_ssa_form_) {
    ICHECK(!var_idmap_.count(op->var.get()));
    var_idmap_[op->var.get()] = value;
  } else {
    PrintIndent();
    stream << "auto " << AllocVarID(op->var.get()) << " = " << value << ";\n";
  }
}

void CodeGenMUSA::PrintFunctionSignature(const ffi::String &function_name,
                                         const PrimFunc &func,
                                         std::ostream &os) {
  unit_float_vars_.clear();
  value_local_buffers_ = FindValueLocalBuffers(func->body);
  packed_vector_local_buffers_ =
      FindPackedVectorLocalBuffers(func->body, value_local_buffers_);
  need_value_vector_h_ |= !value_local_buffers_.empty();
  // Pools are allocated per device function, not per generated source module.
  barrier_count_ = -1;
  random_state_.clear();
  shared_alignments_.clear();
  if (auto alignment_map = func->GetAttr<ffi::Map<ffi::String, IntImm>>(
          tl::kSmemAlignmentMap)) {
    for (const auto &[name, alignment] : alignment_map.value())
      shared_alignments_[std::string(name)] = static_cast<int>(alignment->value);
  }
  auto calling_conv = func->GetAttr<Integer>(
      tvm::attr::kCallingConv, Integer(tvm::CallingConv::kDefault));
  if (calling_conv == CallingConv::kDeviceKernelLaunch) {
    os << "extern \"C\" __global__ ";
  } else if (calling_conv == CallingConv::kDefault) {
    os << "extern \"C\" __device__ ";
  } else {
    TVM_FFI_THROW(InternalError)
        << "Unsupported calling convention for musa codegen: " << calling_conv;
  }
  CodeGenC::PrintType(func->ret_type, os);
  if (calling_conv == CallingConv::kDeviceKernelLaunch) {
    PrintExtraAttrs(func, os);
  }
  bool no_alias = func->HasNonzeroAttr(tirx::attr::kNoAlias);
  std::unordered_set<const VarNode *> non_restrict;
  if (auto opt =
          func->GetAttr<ffi::Array<tirx::Var>>(tl::attr::kNonRestrictParams)) {
    for (const tirx::Var &var : opt.value())
      non_restrict.insert(var.get());
  }
  std::unordered_set<size_t> readonly;
  if (auto indices =
          func->GetAttr<ffi::Array<Integer>>("tl.readonly_param_indices")) {
    for (const auto &index : indices.value())
      readonly.insert(static_cast<size_t>(index->value));
  }
  os << " " << function_name << "(";
  for (size_t i = 0; i < func->params.size(); ++i) {
    tirx::Var var = func->params[i];
    if (i != 0)
      os << ", ";
    std::string vid = AllocVarID(var.get());
    if (var.dtype().is_handle()) {
      if (auto *ptr = var->type_annotation.as<PointerTypeNode>()) {
        auto *prim = ptr->element_type.as<PrimTypeNode>();
        bool is_tensormap =
            ptr->element_type.as<TensorMapTypeNode>() != nullptr ||
            (prim != nullptr && prim->dtype == tl::MUTensorMapType());
        if (ptr->storage_scope == "grid_constant" && is_tensormap) {
          os << "__attribute__((grid_constant)) const MUtensorDescriptor "
             << vid;
          continue;
        }
        if (ptr->storage_scope == "grid_constant" && prim &&
            prim->dtype.is_int() && prim->dtype.bits() == 32 &&
            (prim->dtype.lanes() == 2 || prim->dtype.lanes() == 3)) {
          need_mp31_im2col_h_ = true;
          os << "__attribute__((grid_constant)) const __musa::i"
             << prim->dtype.lanes() << " " << vid;
          continue;
        }
        if (ptr->storage_scope == "grid_constant" && prim &&
            prim->dtype == tl::musa::RobustDescriptorType()) {
          need_robust_copy_h_ = true;
          os << "__attribute__((grid_constant)) const tl::robust_desc_t "
             << vid;
          continue;
        }
      }
      auto it = alloc_storage_scope_.find(var.get());
      if (it != alloc_storage_scope_.end())
        PrintStorageScope(it->second, os);
      if (readonly.count(i))
        os << "const ";
      CodeGenC::PrintType(GetType(var), os);
      if (no_alias && !non_restrict.count(var.get()))
        PrintRestrict(var, os);
    } else {
      CodeGenC::PrintType(GetType(var), os);
    }
    os << " " << vid;
  }
  os << ")";
}

class ThreadIdxExtractor : public tirx::StmtVisitor {
private:
  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (iv->var->name_hint == "threadIdx.x" ||
          iv->thread_tag == "threadIdx.x") {
        threadIdx_x_ext = op->value;
      }
      if (iv->var->name_hint == "threadIdx.y" ||
          iv->thread_tag == "threadIdx.y") {
        threadIdx_y_ext = op->value;
      }
      if (iv->var->name_hint == "threadIdx.z" ||
          iv->thread_tag == "threadIdx.z") {
        threadIdx_z_ext = op->value;
      }
    } else if (op->attr_key == tl::attr::kMinBlocksPerSM) {
      const auto *value = op->value.as<IntImmNode>();
      ICHECK(value && value->value > 0)
          << "min_blocks_per_sm must be a positive integer";
      min_blocks_per_sm = value->value;
    }
    StmtVisitor::VisitStmt_(op);
  }

public:
  PrimExpr threadIdx_x_ext = Integer(1);
  PrimExpr threadIdx_y_ext = Integer(1);
  PrimExpr threadIdx_z_ext = Integer(1);
  int64_t min_blocks_per_sm = 1;
};

void CodeGenMUSA::PrintExtraAttrs(const PrimFunc &f, std::ostream &os) {
  ThreadIdxExtractor extractor;
  extractor(f->body);
  arith::Analyzer analyzer;
  PrimExpr threadIdx_ext =
      analyzer.Simplify(extractor.threadIdx_x_ext * extractor.threadIdx_y_ext *
                        extractor.threadIdx_z_ext);
  if (const IntImmNode *const threadIdx_ext_int =
          threadIdx_ext.as<IntImmNode>()) {
    if (threadIdx_ext_int->value == 1) {
      // unable to extract the number of threads per block, hence directly
      // return
      return;
    }
    os << " __launch_bounds__(" << threadIdx_ext_int->value << ", "
       << extractor.min_blocks_per_sm << ")";
  }
}

std::string CodeGenMUSA::Finish() {
  decl_stream << "#ifndef __MUSACC_RTC__\n#include <musa.h>\n#endif\n";
  decl_stream << "#include <tl_templates/musa/common/intrin.h>\n";

  if (enable_fp16_) {
    decl_stream << "#if defined(__MUSA_ARCH_LIST__) && (__MUSA_ARCH_LIST__ >= 220)\n";
    decl_stream << "#include <musa_fp16.h>\n";
    decl_stream << "#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 220)\n";
    decl_stream << "__device__ half max"
                << "(half a, half b)\n"
                << "{\n  return __hmax(a, b);\n}\n";
    decl_stream << "__device__ half min(half a, half b)\n"
                << "{\n  return __hmin(a, b);\n}\n";
    decl_stream << "#endif\n";
    decl_stream << "#else\n";
    decl_stream << _musa_half_t_def;
    decl_stream << "#endif\n\n";

    decl_stream << _musa_half_util;
  }

  if (enable_bf16_) {
    decl_stream << "#if defined(__MUSA_ARCH_LIST__) && (__MUSA_ARCH_LIST__ >= 220)\n";
    decl_stream << "#include <musa_bf16.h>\n";
    decl_stream << "#endif\n";
    decl_stream << "#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 220)\n";
    decl_stream << "__device__ mt_bfloat16 max"
                << "(mt_bfloat16 a, mt_bfloat16 b)\n"
                << "{\n  return __hmax(a, b);\n}\n";
    decl_stream << "__device__ mt_bfloat16 min(mt_bfloat16 a, mt_bfloat16 b)\n"
                << "{\n  return __hmin(a, b);\n}\n";
    decl_stream << "#endif\n\n";
    decl_stream << _musa_bfloat16_util;
  }

  if (enable_fp8_e8m0_) {
    decl_stream << "#define TL_MUSA_ENABLE_FP8_E8M0\n";
  }
  if (enable_fp8_) {
    decl_stream << "#if defined(__MUSA_ARCH_LIST__) && (__MUSA_ARCH_LIST__ >= 220)\n";
    decl_stream << "#include <musa_fp8.h>\n";
    decl_stream << "using fp8_e4_t = __mt_fp8_e4m3;\n";
    decl_stream << "using fp8_e4x2_t = __mt_fp8x2_e4m3;\n";
    decl_stream << "using fp8_e4x4_t = __mt_fp8x4_e4m3;\n";
    decl_stream << "struct fp8_e4x8_t {\n fp8_e4_t data[8]; \n};\n";
    decl_stream << "struct fp8_e4x16_t {\n fp8_e4_t data[16]; \n};\n";
    decl_stream << "using fp8_e5_t = __mt_fp8_e5m2;\n";
    decl_stream << "using fp8_e5x2_t = __mt_fp8x2_e5m2;\n";
    decl_stream << "using fp8_e5x4_t = __mt_fp8x4_e5m2;\n";
    decl_stream << "struct fp8_e5x8_t {\n fp8_e5_t data[8]; \n};\n";
    decl_stream << "struct fp8_e5x16_t {\n fp8_e5_t data[16]; \n};\n";
    if (enable_fp8_e8m0_) {
      decl_stream << "using fp8_e8_t = __mt_fp8_e8m0;\n";
      decl_stream << "using fp8_e8x2_t = __mt_fp8x2_e8m0;\n";
      decl_stream << "using fp8_e8x4_t = __mt_fp8x4_e8m0;\n";
      decl_stream << "struct fp8_e8x8_t {\n fp8_e8_t data[8]; \n};\n";
      decl_stream << "struct fp8_e8x16_t {\n fp8_e8_t data[16]; \n};\n";
    }
    decl_stream << "#endif\n\n";
  }

  if (enable_fp6_) {
    decl_stream << "#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 1000)\n";
    decl_stream << "#include <musa_fp6.h>\n";
    decl_stream << "using fp6_e2_t = __mt_fp6_e2m3;\n";
    decl_stream << "using fp6_e2x2_t = __mt_fp6x2_e2m3;\n";
    decl_stream << "using fp6_e2x4_t = __mt_fp6x4_e2m3;\n";
    decl_stream << "struct fp6_e2x8_t {\n fp6_e2_t data[8]; \n};\n";
    decl_stream << "struct fp6_e2x16_t {\n fp6_e2_t data[16]; \n};\n";
    decl_stream << "using fp6_e3_t = __mt_fp6_e3m2;\n";
    decl_stream << "using fp6_e3x2_t = __mt_fp6x2_e3m2;\n";
    decl_stream << "using fp6_e3x4_t = __mt_fp6x4_e3m2;\n";
    decl_stream << "struct fp6_e3x8_t {\n fp6_e3_t data[8]; \n};\n";
    decl_stream << "struct fp6_e3x16_t {\n fp6_e3_t data[16]; \n};\n";
    decl_stream << "#endif\n\n";
  }

  if (enable_fp4_) {
    decl_stream
        << "#if defined(__MUSA_ARCH_LIST__) && (__MUSA_ARCH_LIST__ >= 220)\n";
    decl_stream << "#include <tl_templates/musa/common/fp4.h>\n";
    decl_stream << "using fp4_e2_t = __mt_fp4_e2m1;\n";
    decl_stream << "using fp4_e2x2_t = __mt_fp4x2_e2m1;\n";
    decl_stream << "using fp4_e2x4_t = __mt_fp4x4_e2m1;\n";
    decl_stream << "struct fp4_e2x8_t {\n fp4_e2_t data[8]; \n};\n";
    decl_stream << "struct fp4_e2x16_t {\n fp4_e2_t data[16]; \n};\n";
    decl_stream << "#endif\n\n";
  }
  musa_declare_vector_type_extensions(decl_stream, enable_fp16_, enable_bf16_,
                                      enable_fp8_, enable_fp4_);

  if (need_mp31_cvt_h_) {
    decl_stream << "#include <tl_templates/musa/mp31/cvt.h>\n";
  }

  if (need_mp31_mixed_math_h_) {
    decl_stream << "#include <tl_templates/musa/mp31/mixed_math.h>\n";
  }

  if (need_ptx_mma_h_) {
    decl_stream << "#include <tl_templates/musa/common/ptx_mma.h>\n";
  }

  if (need_matrix_memory_h_) {
    decl_stream << "#include <tl_templates/musa/common/matrix_memory.h>\n";
  }

  if (need_value_vector_h_) {
    decl_stream << "#include <tl_templates/musa/common/value_vector.h>\n";
  }

  if (need_bit_cast_h_) {
    decl_stream << "#include <tl_templates/musa/common/bit_cast.h>\n";
  }

  if (need_vector_h_) {
    decl_stream << "#include <tl_templates/musa/common/vector.h>\n";
  }

  if (enable_warp_shuffle_) {
    decl_stream << _musa_warp_intrinsic_util;
  }

  if (enable_int8_) {
    decl_stream << "#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 610)\n";
    decl_stream << "#include <sm_61_intrinsics.h>\n";
    decl_stream << _musa_int8_t_def;
    decl_stream << "#endif\n";
  }

  if (need_math_constants_h_) {
    decl_stream << "#include <math_constants.h>\n";
  }

  if (need_mp31_distributed_h_) {
    decl_stream << "#include <tl_templates/musa/mp31/distributed.h>\n";
  }
  if (need_distributed_h_) {
    decl_stream << "#include <tl_templates/musa/common/distributed.h>\n";
  }

  if (need_builtin_h_) {
    decl_stream << "#include <tl_templates/musa/common/builtin.h>\n";
  }
  if (need_random_h_) {
    decl_stream << "#include <tl_templates/musa/common/random.h>\n";
  }
  if (need_mp31_reduce_h_) {
    decl_stream << "#include <tl_templates/musa/mp31/reduce.h>\n";
  }
  if (need_mp31_builtin_h_) {
    if (enable_fp16_) {
      decl_stream << "#define TL_MUSA_ENABLE_FP16\n";
    }
    if (enable_bf16_) {
      decl_stream << "#define TL_MUSA_ENABLE_BF16\n";
    }
    decl_stream << "#include <tl_templates/musa/mp31/builtin.h>\n";
  }

  if (need_math_h_) {
    if (enable_fp16_) {
      decl_stream << "#define TL_MUSA_ENABLE_FP16\n";
    }
    if (enable_bf16_) {
      decl_stream << "#define TL_MUSA_ENABLE_BF16\n";
    }
    decl_stream << "#include <tl_templates/musa/common/math.h>\n";
  }
  // Fast-div/mod intrinsics can be discovered while emitting the body, after
  // this declaration preamble is assembled; include the lightweight header
  // unconditionally so generated kernels always see their declarations.
  decl_stream << "#include <tl_templates/musa/common/fast_divmod.h>\n";

  if (need_register_reduce_h_) {
    decl_stream << "#include <tl_templates/musa/common/register_reduce.h>\n";
  }

  if (need_mma_h_) {
    decl_stream << "#include <mma.h>\n";
  }

  if (need_atomic_h_) {
    if (enable_fp16_) {
      decl_stream << "#define TL_MUSA_ENABLE_FP16\n";
    }
    if (enable_bf16_) {
      decl_stream << "#define TL_MUSA_ENABLE_BF16\n";
    }
    decl_stream << "#include <tl_templates/musa/common/atomic.h>\n";
  }

  if (need_debug_h_) {
    if (enable_fp16_) {
      decl_stream << "#define TL_MUSA_ENABLE_FP16\n";
    }
    if (enable_bf16_) {
      decl_stream << "#define TL_MUSA_ENABLE_BF16\n";
    }
    decl_stream << "#include <tl_templates/musa/common/debug.h>\n";
  }

  if (need_reduce_h_) {
    if (enable_fp16_) {
      decl_stream << "#define TL_MUSA_ENABLE_FP16\n";
    }
    if (enable_bf16_) {
      decl_stream << "#define TL_MUSA_ENABLE_BF16\n";
    }
    decl_stream << "#include <tl_templates/musa/common/reduce.h>\n";
  }

  if (need_scan_h_) {
    if (enable_fp16_) {
      decl_stream << "#define TL_MUSA_ENABLE_FP16\n";
    }
    if (enable_bf16_) {
      decl_stream << "#define TL_MUSA_ENABLE_BF16\n";
    }
    decl_stream << "#include <tl_templates/musa/common/scan.h>\n";
  }

  if (need_async_copy_h_) {
    decl_stream << "#include <tl_templates/musa/common/async_copy.h>\n";
  }
  if (need_robust_copy_h_) {
    decl_stream << "#include <tl_templates/musa/common/robust_copy.h>\n";
  }
  if (need_ldg_stg_h_) {
    decl_stream << "#include <tl_templates/musa/common/ldg_stg.h>\n";
  }
  if (need_mp31_im2col_h_) {
    decl_stream << "#include <tl_templates/musa/mp31/im2col.h>\n";
  }
  if (need_mp31_tme_h_) {
    decl_stream << "#include <tl_templates/musa/mp31/tme.h>\n";
  }
  if (need_mp31_sqmma_h_) {
    decl_stream << "#include <tl_templates/musa/mp31/sqmma.h>\n";
  }
  if (need_mp31_wmma_h_) {
    decl_stream << "#include <tl_templates/musa/mp31/wmma.h>\n";
  }
  if (need_native_cvt_h_) {
    decl_stream << "#include <tl_templates/musa/common/vector_cast.h>\n";
  }
  if (need_cvt_h_) {
    decl_stream << "#include <tl_templates/musa/common/cvt.h>\n";
  }
  if (need_threadblock_swizzle_h_) {
    decl_stream
        << "#include <tl_templates/musa/common/threadblock_swizzle.h>\n";
  }
  if (need_dp4a_h_) {
    decl_stream << "#include <tl_templates/musa/common/dp4a.h>\n";
  }

  if (need_cast_smem_ptr_to_int_) {
    decl_stream << "__forceinline__ __device__ unsigned int\n";
    decl_stream << "cast_smem_ptr_to_int(const void* const smem_ptr)\n";
    decl_stream << "{\n";
    decl_stream << "  unsigned int smem_int;\n";
    decl_stream << "  asm volatile (\"{ .reg .u64 smem_int; cvta.to.shared.u64 "
                   "smem_int, %1; "
                   "cvt.u32.u64 %0, smem_int; }\"\n";
    decl_stream << "    : \"=r\"(smem_int) : \"l\"(smem_ptr));\n";
    decl_stream << "  return smem_int;\n";
    decl_stream << "}\n";
  }

  decl_stream << "\n#if defined(__MUSACC_VER_MAJOR__)\n";
  decl_stream << "#define TVM_ENABLE_L2_PREFETCH 1\n";
  decl_stream << "#else\n";
  decl_stream << "#define TVM_ENABLE_L2_PREFETCH 0\n";
  decl_stream << "#endif\n";

  decl_stream << "#include <cstdint>\n";
  decl_stream << "using uint = unsigned int;\n";
  decl_stream << "using uchar = unsigned char;\n";
  decl_stream << "using ushort = unsigned short;\n";

  decl_stream << imported_source_;
  return CodeGenC::Finish();
}

void CodeGenMUSA::VisitStmt_(const tirx::ForNode *op) {
  if (op->kind == tirx::ForKind::kUnrolled) {
    PrintIndent();
    stream << "#pragma unroll";
    if (auto it = unroll_factors_.find(op->loop_var.get());
        it != unroll_factors_.end()) {
      stream << " " << it->second;
    }
    stream << "\n";
  }
  Stmt body = op->body;
  while (const auto *attr = body.as<AttrStmtNode>()) {
    if (attr->attr_key != tl::attr::kLexicalAllocScope)
      break;
    body = attr->body;
  }
  if (body.same_as(op->body)) {
    CodeGenC::VisitStmt_(op);
  } else {
    // The loop's braces already delimit a scope spanning its entire body.
    For loop = ffi::GetRef<For>(op);
    loop.CopyOnWrite()->body = std::move(body);
    CodeGenC::VisitStmt_(loop.get());
  }
}

void CodeGenMUSA::BindThreadIndex(const IterVar &iv) {
  ICHECK(!var_idmap_.count(iv->var.get()));
  var_idmap_[iv->var.get()] =
      CastFromTo(iv->thread_tag, DataType::UInt(32), iv->var.dtype());
}

void CodeGenMUSA::PrintType(DataType t, std::ostream &os) { // NOLINT(*)
  int lanes = t.lanes();
  if (t.is_handle()) {
    ICHECK(t.is_scalar()) << "do not yet support vector types";
    os << "void*";
    return;
  }

  if (t.is_void()) {
    os << "void";
    return;
  }

  if (t == tl::MUTensorMapType()) {
    os << "MUtensorDescriptor";
    return;
  }

  // TF32 uses FP32-width storage; explicit casts round with the SDK helper.
  // Do not introduce a MUTLASS numeric type merely to carry these bits.
  if (t.is_tfloat32()) {
    PrintType(DataType::Float(32, lanes), os);
    return;
  }
  if ((t.is_int() || t.is_uint()) && t.bits() == 64 && lanes == 8) {
    need_vector_h_ = true;
    os << "tl::" << (t.is_uint() ? "uint64x8" : "int64x8");
    return;
  }
  bool fail = false;
  if (t.is_float()) {
    switch (t.bits()) {
    case 16:
      enable_fp16_ = true;
      if (t.is_scalar()) {
        os << "half";
      } else if (lanes <= 8) {
        ICHECK_EQ(lanes % 2, 0)
            << "Only support an even number of lanes for half type";
        if (lanes <= 4) {
          os << "half" << lanes;
        } else {
          os << "uint" << lanes / 2;
        }
      } else if (lanes == 12 || lanes == 16) {
        os << "ulonglong" << lanes / 4;
      } else {
        fail = true;
      }
      break;
    case 32:
      if (lanes <= 4) {
        os << "float";
      } else if (lanes <= 8) {
        // Emit MUSA code to access fp32 vector elements for 4 < lanes <= 8.
        //
        // float8 is stored as ulonglong4
        //
        // f8.v1 is emitted as *(float2*)(&(ul4.x)).x
        // f8.v2 is emitted as *(float2*)(&(ul4.x)).y
        //
        ICHECK_EQ(lanes % 2, 0)
            << "only support even lane for float type with lanes > 4";
        os << "ulonglong" << lanes / 2;
      } else {
        fail = true;
      }
      break;
    case 64:
      os << "double";
      break;
    default:
      fail = true;
      break;
    }
    if (!fail && (t.is_scalar() || t.bits() == 16))
      return;
    if (!fail && (lanes > 4 && lanes <= 8 && t.bits() == 32))
      return;
    if (!fail && (lanes >= 2 && lanes <= 4)) {
      os << lanes;
      return;
    }
  } else if (t.is_bfloat16()) {
    enable_bf16_ = true;
    if (t.is_scalar()) {
      os << "mt_bfloat16";
    } else if (lanes <= 8) {
      ICHECK_EQ(lanes % 2, 0) << "only support even lane for bfloat16 type";
      if (lanes <= 4) {
        os << "mt_bfloat16" << lanes;
      } else {
        os << "uint" << lanes / 2;
      }
    } else if (lanes == 12 || lanes == 16) {
      os << "ulonglong" << lanes / 4;
    } else {
      fail = true;
    }
    if (!fail)
      return;
  } else if (t.is_float8()) {
    enable_fp8_ = true;
    enable_fp8_e8m0_ |= t.code() == DataType::kFloat8_e8m0fnu;
    if (t.lanes() <= 4) {
      os << MUSAGetFP8Type(t);
    } else if (t.lanes() == 32) {
      os << "ulonglong4";
    } else {
      os << "uint" << t.lanes() / 4;
    }
    return;
  } else if (t.is_float6()) {
    enable_fp6_ = true;
    if (t.lanes() <= 4) {
      os << MUSAGetFP6Type(t);
    } else {
      fail = true;
    }
    return;
  } else if (t.is_float4_e2m1fn()) {
    enable_fp4_ = true;
    if (t.lanes() <= 4) {
      os << MUSAGetFP4Type(t);
    } else if (t.lanes() == 8) {
      os << "uint";
    } else {
      TVM_FFI_THROW(ValueError) << "Unsupported MUSA FP4 vector dtype: " << t;
    }
    return;
  } else if (t == DataType::Bool()) {
    os << "bool";
    return;
  } else if (t.is_vector_bool()) {
    // Preserve narrow SDK ushort predicates; wide predicates use bytes to
    // match scalar bool Buffer storage without compiler bit-packed vectors.
    int n = t.lanes();
    if (n <= 4) {
      os << "ushort" << n;
      return;
    } else if (UsePackedVectorStorage(t)) {
      need_vector_h_ = true;
      os << "tl::predicate_vector<" << n << ">";
      return;
    }
  } else if (t.is_uint() || t.is_int()) {
    if (t.is_uint()) {
      os << "u";
    }
    switch (t.bits()) {
    case 1: {
      if (t.is_scalar()) {
        os << "int";
        return;
      } else if (t.lanes() == 8) {
        os << "int8_t";
        return;
      } else if (t.lanes() == 16) {
        os << "int16_t";
        return;
      } else if (t.lanes() == 32) {
        os << "int";
        return;
      } else {
        TVM_FFI_THROW(InternalError)
            << "Cannot convert type " << t << " to MUSA type!";
      }
    }
    case 4: {
      if (t.is_scalar()) {
        os << "int";
        return;
      } else if (t.lanes() == 4) {
        os << "int16_t";
        return;
      } else if (t.lanes() == 8) {
        // directly 8 4-bit int in integer.
        os << "int";
        return;
      } else if (t.lanes() == 16) {
        os << "int2";
        return;
      } else if (t.lanes() == 32) {
        os << "int4";
        return;
      } else if (t.lanes() == 64) {
        os << "int8";
        return;
      } else {
        TVM_FFI_THROW(InternalError)
            << "Cannot convert type " << t << " to MUSA type!";
      }
    }
    case 8: {
      if (t.lanes() == 4) {
        // directly 4 8 bit int in integer.
        enable_int8_ = true;

        // We use int for int8x4 instead of char4 because using char4 is
        // likely to produce extra instructions to pack four int8 elements
        // into 32-bit data.
        os << "int";
        return;
      } else if (t.lanes() == 8) {
        enable_int8_ = true;
        os << "int2";
        return;
      } else if (t.lanes() == 16) {
        enable_int8_ = true;
        os << "int4";
        return;
      } else if (t.lanes() == 32) {
        enable_int8_ = true;
        os << "longlong4";
        return;
      } else if (!t.is_uint() && t.is_scalar()) {
        os << "signed char";
        break;
      } else {
        os << "char";
        break;
      }
    }
    case 16: {
      if (t.is_scalar()) {
        os << "short";
      } else if (t.lanes() <= 4) {
        os << "short" << lanes;
      } else if (t.lanes() <= 8) {
        // Emit MUSA code to access int16 vector elements.
        //
        // short4 is stored as int2
        //
        // s4.x is emitted as *(short2*)(&(i2.x)).x
        // s4.y is emitted as *(short2*)(&(i2.x)).y
        // s4.z is emitted as *(short2*)(&(i2.y)).x
        // s4.w is emitted as *(short2*)(&(i2.y)).y
        //
        ICHECK_EQ(t.lanes() % 2, 0)
            << "only support even lane for shorT type with lanes > 4";
        os << "int" << t.lanes() / 2;
      } else {
        fail = true;
      }
      if (!fail) {
        return;
      }
      break;
    }
    case 32: {
      if (t.is_int() && (lanes == 16 || lanes == 32)) {
        need_vector_h_ = true;
        os << "tl::int32x" << lanes;
      } else if (t.is_scalar()) {
        os << "int";
      } else if (t.lanes() <= 4) {
        os << "int" << t.lanes();
      } else if (t.lanes() <= 8) {
        // Emit MUSA code to access int32 vector elements for 4 < lanes <= 8.
        //
        // int8 is stored as longlong4
        //
        // i8.v1 is emitted as *(int2*)(&(l4.x)).x
        // i8.v2 is emitted as *(int2*)(&(l4.x)).y
        //
        ICHECK_EQ(lanes % 2, 0)
            << "only support even lane for int32 type with lanes > 4";
        os << "longlong" << lanes / 2;
      } else {
        fail = true;
      }
      if (!fail) {
        return;
      }
      break;
    }
    case 64: {
      if (t.is_scalar()) {
        os << "int64_t";
      } else if (t.lanes() == 2) {
        os << "longlong2";
      } else if (t.lanes() == 3) {
        os << "longlong3";
      } else if (t.lanes() == 4) {
        os << "longlong4";
      }
      return;
    }
    default:
      fail = true;
      break;
    }
    if (!fail && lanes == 1) {
      return;
    }
    if (!fail && (lanes >= 2 && lanes <= 4)) {
      os << lanes;
      return;
    }
  }
  TVM_FFI_THROW(InternalError)
      << "Cannot convert type " << t << " to MUSA type";
}

void CodeGenMUSA::PrintVecConstructor(DataType t, std::ostream &os) {
  if (t.is_tfloat32()) {
    PrintVecConstructor(DataType::Float(32, t.lanes()), os);
    return;
  }
  if (UsePackedVectorStorage(t)) {
    need_vector_h_ = true;
    os << "tl::make_vector<";
    PrintType(t, os);
    os << ", ";
    PrintType(VectorStorageElementType(t), os);
    os << ">";
    return;
  }
  if (t.is_float4_e2m1fn() && t.lanes() == 8) {
    os << "tl::make_fp4x8";
    return;
  }
  if (t.is_bfloat16() && t.lanes() > 1 && t.lanes() <= 4) {
    os << "make_mt_bfloat16" << t.lanes();
    return;
  }
  os << "make_";
  PrintType(t, os);
}

void CodeGenMUSA::PrintVecBinaryOp(const std::string &op, DataType t,
                                   PrimExpr lhs, PrimExpr rhs,
                                   std::ostream &os) { // NOLINT(*)
  // Consume existing vector expressions without changing vectorization policy.
  // Multiply-add contraction is opt-in because it changes rounding.
  const int lanes = t.lanes();
  if (op == "/" && t.is_float() && t.bits() == 32 &&
      (lanes == 2 || lanes == 4)) {
    const auto *broadcast = lhs.as<BroadcastNode>();
    const auto *one = broadcast ? broadcast->value.as<FloatImmNode>() : nullptr;
    const auto *var = broadcast ? broadcast->value.as<VarNode>() : nullptr;
    if ((one && one->value == 1.0) ||
        (var && unit_float_vars_.count(var))) {
      // Expressions keep their SDK aggregate ABI. Bridge by value so MTCC
      // sees a native vector reciprocal without scalar lane extraction.
      need_value_vector_h_ = true;
      std::ostringstream sdk_type;
      PrintType(t, sdk_type);
      const std::string native = "tl::local_vector<float, " +
                                 std::to_string(lanes) + ">";
      os << "tl::bit_cast<" << sdk_type.str() << ">(tl::bit_cast<" << native
         << ">(" << PrintExpr(lhs) << ") / tl::bit_cast<" << native << "> ("
         << PrintExpr(rhs) << "))";
      return;
    }
  }
  const bool lowp = t.is_float16() || t.is_bfloat16();
  if ((lanes == 2 || lanes == 4 || lanes == 6 || lanes == 8 ||
       (lowp && (lanes == 12 || lanes == 16))) &&
      lhs.dtype() == t && rhs.dtype() == t &&
      (lowp || (t.is_float() && t.bits() == 32))) {
    const char *name = op == "+"   ? "add"
                       : op == "-" ? "sub"
                       : op == "*" ? "mul"
                                   : nullptr;
    if (name != nullptr) {
      std::vector<PrimExpr> args = {lhs, rhs};
      bool subtract_addend = false;
      auto try_contract = [&](const PrimExpr &product, const PrimExpr &addend) {
        const auto *mul = product.as<MulNode>();
        if (!mul || mul->dtype != t || mul->a.dtype() != t ||
            mul->b.dtype() != t || addend.dtype() != t) {
          return false;
        }
        args = {mul->a, mul->b, addend};
        name = "fma";
        return true;
      };
      if (enable_fma_contraction_ && !(lowp && lanes == 6)) {
        if (op == "+") {
          if (!try_contract(lhs, rhs))
            try_contract(rhs, lhs);
        } else if (op == "-" && !lowp && lanes == 4) {
          // Multiply-subtract contraction is supported for packed FP32 x4.
          subtract_addend = try_contract(lhs, rhs);
        }
      }
      const bool use_fma = args.size() == 3;
      need_math_h_ = true;
      const int chunk_lanes = lanes % 4 == 0 ? 4 : 2;
      DataType chunk_dtype = t.with_lanes(chunk_lanes);
      std::ostringstream chunk_type;
      PrintType(chunk_dtype, chunk_type);
      std::string callee =
          "tl::" + std::string(name) + std::to_string(chunk_lanes);
      if (lowp && chunk_lanes == 4) {
        callee += t.is_float16() ? "<__half4>" : "<__mt_bfloat164>";
      }
      std::vector<bool> scalar(args.size(), false);
      if (use_fma && !lowp && lanes == 4) {
        const bool a_scalar = args[0].as<BroadcastNode>();
        const bool b_scalar = args[1].as<BroadcastNode>();
        if (a_scalar != b_scalar) {
          if (args[2].as<BroadcastNode>()) {
            // Native scalar/vector/scalar form.
            if (b_scalar)
              std::swap(args[0], args[1]);
            scalar[0] = scalar[2] = true;
          } else {
            // Native vector/scalar/vector form, independent of factor order.
            if (a_scalar)
              std::swap(args[0], args[1]);
            scalar[1] = true;
          }
        }
      } else if (!use_fma && !lowp && op == "*") {
        // Preserve the existing scalar FP32 multiply forms.
        const bool a_scalar = args[0].as<BroadcastNode>();
        const bool b_scalar = args[1].as<BroadcastNode>();
        scalar[0] = a_scalar && !b_scalar;
        scalar[1] = b_scalar && !a_scalar;
      }
      std::string result = name_supply_->FreshName("packed_result");
      PrintIndent();
      PrintType(t, stream);
      stream << ' ' << result << ";\n";
      // Operand SSA caches must not survive this expression: a later store
      // can change the same BufferLoad before the next arithmetic operation.
      int scope = BeginScope();
      auto operand = [&](PrimExpr value, bool scalar) {
        if (const auto *bcast = value.as<BroadcastNode>()) {
          std::string element =
              SSAGetID(PrintExpr(bcast->value), bcast->value.dtype());
          if (scalar)
            return element;
          std::ostringstream broadcast;
          PrintVecConstructor(value.dtype(), broadcast);
          broadcast << "(";
          for (int i = 0; i < lanes; ++i) {
            if (i != 0)
              broadcast << ", ";
            broadcast << element;
          }
          broadcast << ")";
          return SSAGetID(broadcast.str(), value.dtype());
        }
        return SSAGetID(PrintExpr(value), value.dtype());
      };
      std::vector<std::string> values;
      for (size_t i = 0; i < args.size(); ++i) {
        std::string value = operand(args[i], scalar[i]);
        if (subtract_addend && i == 2) {
          if (scalar[i]) {
            value = "-(" + value + ")";
          } else {
            // SDK float4 is an aggregate: negate each lane explicitly rather
            // than relying on an unavailable vector unary-minus operator.
            std::ostringstream negative;
            PrintVecConstructor(t, negative);
            negative << "(";
            for (int lane = 0; lane < lanes; ++lane) {
              if (lane != 0)
                negative << ", ";
              negative << "-(";
              PrintVecElemLoad(value, t, lane, negative);
              negative << ")";
            }
            negative << ")";
            value = SSAGetID(negative.str(), t);
          }
        }
        values.push_back(value);
      }
      auto print_call = [&](int index) {
        stream << callee << "(";
        for (size_t i = 0; i < values.size(); ++i) {
          if (i != 0)
            stream << ", ";
          if (scalar[i] || lanes == chunk_lanes) {
            stream << values[i];
          } else {
            stream << "tl::vector_get<" << chunk_type.str() << ">(" << values[i]
                   << ", " << index << ")";
          }
        }
        stream << ")";
      };
      if (lanes == chunk_lanes) {
        PrintIndent();
        stream << result << " = ";
        print_call(0);
        stream << ";\n";
      } else {
        need_vector_h_ = true;
        for (int i = 0; i < lanes / chunk_lanes; ++i) {
          PrintIndent();
          stream << "tl::vector_set<" << chunk_type.str() << ">(" << result
                 << ", " << i << ", ";
          print_call(i);
          stream << ");\n";
        }
      }
      EndScope(scope);
      os << result;
      return;
    }
  }

  // Declare the result.
  std::string sret = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(t, stream);
  stream << ' ' << sret << ";\n";
  int ssa_scope = BeginScope();
  {
    // Unpack into individual ops.
    std::string vlhs = SSAGetID(PrintExpr(lhs), lhs.dtype());
    std::string vrhs = SSAGetID(PrintExpr(rhs), rhs.dtype());

    for (int i = 0, lanes = t.lanes(); i < lanes; ++i) {
      std::ostringstream value_temp;
      auto print_lane = [&](const std::string &value, DataType dtype) {
        // SDK FP8 storage has explicit float conversion, not arithmetic
        // operators. Match the former wrapper's scalar FP32 computation.
        if (dtype.is_float8())
          value_temp << "static_cast<float>(";
        PrintVecElemLoad(value, dtype, i, value_temp);
        if (dtype.is_float8())
          value_temp << ")";
      };
      if (isalpha(op[0])) {
        value_temp << op << "(";
        print_lane(vlhs, lhs.dtype());
        value_temp << ", ";
        print_lane(vrhs, rhs.dtype());
        value_temp << ")";
      } else {
        value_temp << "(";
        print_lane(vlhs, lhs.dtype());
        value_temp << op;
        print_lane(vrhs, rhs.dtype());
        value_temp << ")";
      }
      PrintVecElemStore(sret, t, i, value_temp.str());
    }
  }
  EndScope(ssa_scope);
  os << sret;
}

void CodeGenMUSA::PrintVecElemLoad(const std::string &vec, DataType t, int i,
                                   std::ostream &os) { // NOLINT(*)
  if (t.is_tfloat32()) {
    PrintVecElemLoad(vec, DataType::Float(32, t.lanes()), i, os);
    return;
  }
  if (t.is_scalar()) {
    os << vec;
    return;
  }

  if (UsePackedVectorStorage(t)) {
    ICHECK(i >= 0 && i < t.lanes());
    need_vector_h_ = true;
    os << "tl::vector_get<";
    PrintType(VectorStorageElementType(t), os);
    os << ">(" << vec << ", " << i << ")";
    return;
  }

  if (t.is_float4_e2m1fn() && t.lanes() == 8) {
    ICHECK(i >= 0 && i < 8);
    os << "tl::fp4x8_get(" << vec << ", " << i << ")";
    return;
  }

  static const char access[] = {'x', 'y', 'z', 'w'};
  ICHECK(i >= 0 && i < (t.bits() == 8                        ? 16
                        : (t.bits() == 16 || t.bits() == 32) ? 8
                                                             : 4));
  if (t.bits() == 8 && (t.is_int() || t.is_uint())) {
    std::string type_name = t.is_int() ? "char" : "unsigned char";
    if (t.lanes() == 2 || t.lanes() == 3) {
      os << vec << "." << access[i % t.lanes()];
    } else {
      std::string ac = t.lanes() == 4 ? vec : (vec + "." + access[i / 4]);
      os << "((" << type_name << ")(" << ac << " >> " << i % 4 * 8 << "))";
    }
  } else if (t.is_float16()) {
    if (t.lanes() <= 4) {
      os << vec << "." << access[i];
    } else {
      os << "((half2*)(&(" << vec << "." << access[i / 2] << ")))->"
         << access[i % 2];
    }
  } else if (t.is_bfloat16()) {
    if (t.lanes() <= 4) {
      os << vec << "." << access[i];
    } else {
      os << "((mt_bfloat162*)(&(" << vec << "." << access[i / 2] << ")))->"
         << access[i % 2];
    }
  } else if (t.lanes() > 4 && t.lanes() <= 8) {
    std::string type_name;
    if (t.bits() == 16) {
      if (t.is_int()) {
        type_name = "short";
      } else if (t.is_uint()) {
        type_name = "ushort";
      }
    } else if (t.bits() == 32) {
      if (t.is_int()) {
        type_name = "int";
      } else if (t.is_uint()) {
        type_name = "uint";
      } else if (t.is_float()) {
        type_name = "float";
      }
    }
    ICHECK(!type_name.empty());
    os << "((" << type_name << "2*)(&(" << vec << "." << access[i / 2]
       << ")))->" << access[i % 2];
  } else if (t.is_float4_e2m1fn()) {
    os << "([](__mt_fp4_storage_t v) { __mt_fp4_e2m1 t; t.__x = v; return t; "
          "})(("
       << vec << ".__x >> " << i * 4 << ") & 0xF)";
  } else {
    os << vec << "." << access[i];
  }
}

void CodeGenMUSA::PrintVecElemStore(const std::string &vec, DataType t, int i,
                                    const std::string &value) {
  if (t.is_tfloat32()) {
    PrintVecElemStore(vec, DataType::Float(32, t.lanes()), i, value);
    return;
  }
  this->PrintIndent();
  if (UsePackedVectorStorage(t)) {
    ICHECK(i >= 0 && i < t.lanes());
    need_vector_h_ = true;
    std::ostringstream element;
    PrintType(VectorStorageElementType(t), element);
    stream << "tl::vector_set<" << element.str() << ">(" << vec << ", " << i
           << ", static_cast<" << element.str() << ">(" << value << "));\n";
    return;
  }
  if (t.is_float4_e2m1fn() && t.lanes() == 8) {
    ICHECK(i >= 0 && i < 8);
    if (i == 0) {
      stream << vec << " = 0;\n";
      PrintIndent();
    }
    stream << "tl::fp4x8_set(" << vec << ", " << i << ", " << value << ");\n";
    return;
  }
  static const char access[] = {'x', 'y', 'z', 'w'};
  ICHECK(i >= 0 && i < (t.bits() == 8                        ? 16
                        : (t.bits() == 16 || t.bits() == 32) ? 8
                                                             : 4));
  if (t.bits() == 8 && (t.is_int() || t.is_uint())) {
    if (t.lanes() == 2 || t.lanes() == 3) {
      stream << vec << '.' << access[i % t.lanes()] << "="
             << "(" << value << ");\n";
    } else {
      std::string ac = t.lanes() == 4 ? vec : (vec + "." + access[i / 4]);
      stream << ac << "=";
      // Do not read the first undef lane.
      if (i != 0) {
        stream << ac << " & ~(0x000000ff << " << i % 4 * 8 << ") |";
      }
      stream << "(" << value << " << " << i % 4 * 8 << ");\n";
    }
  } else if (t.is_float16()) {
    if (t.lanes() <= 4) {
      stream << vec << "." << access[i] << " = " << value << ";\n";
    } else {
      stream << "((half2*)(&(" << vec << "." << access[i / 2] << ")))->"
             << access[i % 2] << " = " << value << ";\n";
    }

  } else if (t.is_bfloat16()) {
    if (t.lanes() <= 4) {
      stream << vec << "." << access[i] << " = " << value << ";\n";
    } else {
      stream << "((mt_bfloat162*)(&(" << vec << "." << access[i / 2] << ")))->"
             << access[i % 2] << " = " << value << ";\n";
    }
  } else if (t.lanes() > 4 && t.lanes() <= 8) {
    std::string type_name;
    if (t.bits() == 16) {
      if (t.is_int()) {
        type_name = "short";
      } else if (t.is_uint()) {
        type_name = "ushort";
      }
    } else if (t.bits() == 32) {
      if (t.is_int()) {
        type_name = "int";
      } else if (t.is_uint()) {
        type_name = "uint";
      } else if (t.is_float()) {
        type_name = "float";
      }
    }
    ICHECK(!type_name.empty());
    stream << "((" << type_name << "2*)(&(" << vec << "." << access[i / 2]
           << ")))->" << access[i % 2] << " = " << value << ";\n";
  } else {
    stream << vec << "." << access[i] << " = " << value << ";\n";
  }
}

void CodeGenMUSA::PrintStorageSync(const CallNode *op) {
  const std::string &sync = op->args[0].as<StringImmNode>()->value;
  if (sync == "warp") {
    need_builtin_h_ = true;
    this->PrintIndent();
    this->stream << "tl::sync_warp();\n";
  } else if (sync == "shared" || sync == "shared.dyn") {
    this->PrintIndent();
    this->stream << "__syncthreads();\n";
  } else if (sync == "global") {
    TVM_FFI_THROW(InternalError)
        << "Global barrier is no longer supported. Use device-native "
           "synchronization primitives.";
  }
}

void CodeGenMUSA::PrintStorageScope(const std::string &scope,
                                    std::ostream &os) { // NOLINT(*)
  ICHECK_NE(scope, "global")
      << "Cannot allocate global memory when targeting MUSA. You must pass "
         "all global arrays as input instead";
  if (scope == "shared") {
    os << "__shared__ ";
  } else if (scope == "shared.dyn") {
    // MP31 TME requires the shared base to satisfy the descriptor transfer
    // alignment. Keep the dynamic shared arena over-aligned; sub-buffers are
    // laid out by the allocator after this base.
    os << "extern __shared__ __align__(4096) ";
  }
}

std::string CodeGenMUSA::CastFromTo(std::string value, DataType from,
                                    DataType target) {
  if (from == target)
    return value;
  if (target.is_tfloat32()) {
    ICHECK(target.is_scalar() && from.is_scalar());
    need_mma_h_ = true;
    return "mtmusa::wmma::__float_to_tf32(static_cast<float>(" + value + "))";
  }
  std::ostringstream os;
  os << "((";
  this->PrintType(target, os);
  os << ")";
  if (from.is_float16() && (target.is_int() || target.is_uint()) &&
      target.bits() == 8) {
    os << "(";
    if (target.is_uint()) {
      os << "u";
    }
    os << "int)";
  }
  os << value << ")";
  return os.str();
}

void CodeGenMUSA::VisitExpr_(const BufferLoadNode *op, std::ostream &os) {
  if (value_local_buffers_.count(op->buffer->data.get())) {
    const std::string value = GetVarID(op->buffer->data.get());
    os << "tl::bit_cast<";
    PrintType(op->dtype, os);
    os << ">(" << value;
    if (op->dtype.is_scalar())
      os << "[" << PrintExpr(op->indices[0]) << "]";
    os << ")";
    return;
  }

  if (auto it = packed_vector_local_buffers_.find(op->buffer->data.get());
      it != packed_vector_local_buffers_.end()) {
    const auto *ramp = op->indices[0].as<RampNode>();
    ICHECK(ramp != nullptr);
    arith::Analyzer analyzer;
    PrimExpr vec_idx = analyzer.Simplify(
        FloorDiv(ramp->base, IntImm(ramp->base.dtype(), it->second)));
    os << GetVarID(op->buffer->data.get()) << '[' << PrintExpr(vec_idx) << ']';
    return;
  }

  if (op->buffer.scope() == "global" && op->buffer->dtype.is_float4_e2m1fn() &&
      op->buffer->dtype.is_scalar() && op->dtype.is_scalar()) {
    ICHECK_EQ(op->indices.size(), 1)
        << "Load from non-flat memory not supported.";
    ICHECK(!op->predicate.defined())
        << "Predicated buffer load is not supported.";
    enable_fp4_ = true;
    const std::string index = PrintExpr(op->indices[0]);
    os << "tl::fp4_packed_load(";
    if (IsVolatile(op->buffer->data.get())) {
      os << "(const volatile unsigned char*)";
    }
    os << GetVarID(op->buffer->data.get()) << ", " << index << ")";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenMUSA::VisitStmt_(const BufferStoreNode *op) {
  if (value_local_buffers_.count(op->buffer->data.get())) {
    std::string value = PrintExpr(op->value);
    PrintIndent();
    stream << GetVarID(op->buffer->data.get());
    DataType dtype = op->value.dtype();
    if (dtype.is_scalar()) {
      stream << "[" << PrintExpr(op->indices[0]) << "] = ";
      if (dtype.is_float16() || dtype.is_bfloat16()) {
        stream << "tl::bit_cast<"
               << (dtype.is_float16() ? "tl::local_half_t"
                                      : "tl::local_bfloat16_t")
               << ">(" << value << ")";
      } else {
        stream << value;
      }
    } else {
      stream << " = tl::bit_cast<" << GetValueLocalVectorType(dtype)
             << ">(" << value << ")";
    }
    stream << ";\n";
    return;
  }

  if (auto it = packed_vector_local_buffers_.find(op->buffer->data.get());
      it != packed_vector_local_buffers_.end()) {
    const auto *ramp = op->indices[0].as<RampNode>();
    ICHECK(ramp != nullptr);
    arith::Analyzer analyzer;
    PrimExpr vec_idx = analyzer.Simplify(
        FloorDiv(ramp->base, IntImm(ramp->base.dtype(), it->second)));
    std::string value = PrintExpr(op->value);
    std::string index = PrintExpr(vec_idx);
    PrintIndent();
    stream << GetVarID(op->buffer->data.get()) << '[' << index
           << "] = " << value << ";\n";
    return;
  }

  if (op->buffer.scope() == "global" && op->buffer->dtype.is_float4_e2m1fn() &&
      op->buffer->dtype.is_scalar() && op->value.dtype().is_scalar()) {
    ICHECK_EQ(op->indices.size(), 1)
        << "Store to non-flat memory not supported.";
    ICHECK(!op->predicate.defined())
        << "Predicated buffer store is not supported.";
    enable_fp4_ = true;
    const std::string value = PrintExpr(op->value);
    const std::string index = PrintExpr(op->indices[0]);
    PrintIndent();
    stream << "tl::fp4_packed_store(";
    if (IsVolatile(op->buffer->data.get())) {
      stream << "(volatile unsigned char*)";
    }
    stream << GetVarID(op->buffer->data.get()) << ", " << index << ", " << value
           << ");\n";
    return;
  }
  CodeGenC::VisitStmt_(op);
}

void CodeGenMUSA::VisitExpr_(const CastNode *op, std::ostream &os) {
  DataType from_ty = op->value.dtype();
  DataType target_ty = op->dtype;
  ICHECK_EQ(target_ty.lanes(), from_ty.lanes());

  if ((from_ty.is_tfloat32() || target_ty.is_tfloat32()) &&
      !target_ty.is_scalar()) {
    std::string source = SSAGetID(PrintExpr(op->value), from_ty);
    std::string result = name_supply_->FreshName("tf32_cast");
    PrintIndent();
    PrintType(target_ty, stream);
    stream << " " << result << "{};\n";
    for (int i = 0; i < target_ty.lanes(); ++i) {
      std::ostringstream lane;
      PrintVecElemLoad(source, from_ty, i, lane);
      PrintVecElemStore(result, target_ty, i,
                        CastFromTo(lane.str(), from_ty.element_of(),
                                   target_ty.element_of()));
    }
    os << result;
    return;
  }

  // Emit simple C-style type conversion.
  if (from_ty.is_scalar())
    return CodeGenC::VisitExpr_(op, os);
  if (from_ty == target_ty) {
    os << PrintExpr(op->value);
    return;
  }

  auto cvt_type_name = [](DataType type) -> std::string {
    if (type.code() == DataType::kFloat && type.bits() == 32)
      return "float";
    if (type.code() == DataType::kFloat && type.bits() == 16)
      return "half";
    if (type.code() == DataType::kBFloat && type.bits() == 16)
      return "bfloat16";
    if (type.code() == DataType::kFloat8_e4m3 ||
        type.code() == DataType::kFloat8_e4m3fn)
      return "fp8e4m3";
    if (type.code() == DataType::kFloat8_e5m2)
      return "fp8e5m2";
    if (type.code() == DataType::kFloat8_e8m0fnu)
      return "fp8e8m0";
    return "";
  };
  const std::string from_name = cvt_type_name(from_ty);
  const std::string target_name = cvt_type_name(target_ty);
  const bool float_pair = (from_name == "float" || target_name == "float");
  const bool half_fp8_pair =
      (from_name == "half" &&
       (target_name == "fp8e4m3" || target_name == "fp8e5m2")) ||
      (target_name == "half" &&
       (from_name == "fp8e4m3" || from_name == "fp8e5m2"));
  const bool bfloat16_e8m0_pair =
      (from_name == "bfloat16" && target_name == "fp8e8m0") ||
      (target_name == "bfloat16" && from_name == "fp8e8m0");
  if (!from_name.empty() && !target_name.empty() &&
      (float_pair || half_fp8_pair || bfloat16_e8m0_pair)) {
    const int lanes = target_ty.lanes();
    const int max_lanes =
        (from_ty.is_float8() || target_ty.is_float8()) ? 4 : 8;
    ICHECK_EQ(lanes % 2, 0)
        << "MUSA vectorized cast requires an even lane count.";
    need_cvt_h_ = true;
    enable_fp16_ = true;
    enable_bf16_ = true;
    enable_fp8_ |= from_ty.is_float8() || target_ty.is_float8();
    enable_fp8_e8m0_ |= from_ty.code() == DataType::kFloat8_e8m0fnu ||
                       target_ty.code() == DataType::kFloat8_e8m0fnu;
    if ((lanes == 2 || lanes == 4) &&
        !(from_name == "fp8e8m0" && target_name == "float")) {
      need_native_cvt_h_ = true;
      auto native_type = [lanes](const std::string &name) {
        const std::string width = std::to_string(lanes);
        if (name == "float") return "tl::native_float" + width;
        if (name == "half") return "tl::native_half" + width;
        if (name == "bfloat16") return "tl::native_bfloat16" + width;
        return "tl::fp8_bits" + width;
      };
      std::ostringstream result_type;
      PrintType(target_ty, result_type);
      os << "tl::bit_cast<" << result_type.str() << ">(tl::cvt_" << from_name
         << "_to_" << target_name << "_x" << lanes << "(tl::bit_cast<"
         << native_type(from_name) << ">(" << PrintExpr(op->value) << ")))";
      return;
    }
    if (lanes > max_lanes) {
      // Keep SDK conversion/rounding semantics, but copy chunks by value
      // instead of aliasing packed storage through unrelated pointer types.
      ICHECK_EQ(lanes % 4, 0);
      need_vector_h_ = true;
      std::string result = name_supply_->FreshName("cast_result");
      PrintIndent();
      PrintType(target_ty, stream);
      stream << " " << result << ";\n";
      std::string src = SSAGetID(PrintExpr(op->value), from_ty);
      std::ostringstream src_chunk, dst_chunk;
      PrintType(from_ty.with_lanes(4), src_chunk);
      PrintType(target_ty.with_lanes(4), dst_chunk);
      for (int i = 0; i < lanes / 4; ++i) {
        PrintIndent();
        stream << "tl::vector_set<" << dst_chunk.str() << ">(" << result << ", "
               << i << ", tl::cvt_" << from_name << "_to_" << target_name
               << "_x4(tl::vector_get<" << src_chunk.str() << ">(" << src
               << ", " << i << ")));\n";
      }
      os << result;
      return;
    }
    os << "tl::cvt_" << from_name << "_to_" << target_name << "_x" << lanes
       << "(" << PrintExpr(op->value) << ")";
    return;
  }

  if ((from_ty.is_float4_e2m1fn() || target_ty.is_float4_e2m1fn()) &&
      target_ty.lanes() == 8) {
    const DataType other = from_ty.is_float4_e2m1fn() ? target_ty : from_ty;
    TVM_FFI_CHECK(other.is_float() && other.bits() == 32, ValueError)
        << "Eight-lane FP4 conversion requires FP32, got " << other;
    enable_fp4_ = true;
    need_vector_h_ = true;
    const std::string source = SSAGetID(PrintExpr(op->value), from_ty);
    const std::string result = name_supply_->FreshName("fp4_cast");
    PrintIndent();
    PrintType(target_ty, stream);
    stream << " " << result << "{};\n";
    std::ostringstream from_chunk, target_chunk;
    PrintType(from_ty.with_lanes(4), from_chunk);
    PrintType(target_ty.with_lanes(4), target_chunk);
    for (int i = 0; i < 2; ++i) {
      PrintIndent();
      stream << "tl::vector_set<" << target_chunk.str() << ">(" << result
             << ", " << i << ", (" << target_chunk.str() << ")(tl::vector_get<"
             << from_chunk.str() << ">(" << source << ", " << i << ")));\n";
    }
    os << result;
    return;
  }

  // Native FP8 vectors do not have integer-vector constructors. Unsupported
  // packed pairs use the same scalar SDK conversion as a one-lane cast.
  const bool scalar_fp8_cast =
      (from_ty.is_float8() || target_ty.is_float8()) &&
      !from_ty.is_float4_e2m1fn() && !target_ty.is_float4_e2m1fn();
  if (!scalar_fp8_cast &&
      (target_ty.is_float8() || from_ty.is_float8() ||
       target_ty.is_float4_e2m1fn() || from_ty.is_float4_e2m1fn())) {
    std::ostringstream val;
    if (target_ty.code() == DataType::kBFloat && target_ty.lanes() == 2) {
      val << "cast_to_mt_bfloat162(" << PrintExpr(op->value) << ")";
    } else {
      val << "(";
      PrintType(target_ty, val);
      val << ")(" << PrintExpr(op->value) << ")";
    }
    os << val.str();
    return;
  }

  // We could emit make_float4 like calls, but the emitted code looks
  // too compact to read. Emit this as vectorized unary ops.
  std::string sret = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(target_ty, stream);
  stream << ' ' << sret << ";\n";
  {
    std::string src = SSAGetID(PrintExpr(op->value), from_ty);
    for (int i = 0, lanes = from_ty.lanes(); i < lanes; ++i) {
      std::ostringstream val;
      val << "(";
      PrintType(target_ty.element_of(), val);
      val << ")(";
      if (from_ty.is_float8() && target_ty.is_float8()) {
        // SDK fp8 types have explicit conversion operators. Float is exact
        // for every finite fp8 source and bridges distinct fp8 formats.
        val << "(float)";
      }
      PrintVecElemLoad(src, from_ty, i, val);
      val << ")";
      PrintVecElemStore(sret, target_ty, i, val.str());
    }
  }
  os << sret;
}

void CodeGenMUSA::RecordAllReduceHeaders(const ffi::String &global_symbol) {
  if (static_cast<std::string>(global_symbol).rfind("tl::AllReduce<", 0) == 0) {
    need_reduce_h_ = true;
    if (global_symbol.find("tl::ReduceBarrier") != std::string::npos) {
      need_mp31_reduce_h_ = true;
    }
  }
}

void CodeGenMUSA::PrintCallExtern(Type ret_type, ffi::String global_symbol,
                                  const ffi::Array<PrimExpr> &args,
                                  bool skip_first_arg,
                                  std::ostream &os) { // NOLINT(*)
  DataType ret_dtype = GetRuntimeDataType(ret_type);
  const bool mixed_mul = global_symbol == "tl::musa::mixed_mul";
  const bool mixed_exp2 = global_symbol == "tl::musa::exp2";
  if (mixed_mul || mixed_exp2) {
    const size_t first = static_cast<size_t>(skip_first_arg);
    ICHECK_EQ(args.size(), first + (mixed_mul ? 2U : 1U))
        << "Invalid MUSA mixed intrinsic argument count";
    auto kind = [](DataType t) -> int {
      ICHECK(t.lanes() > 0 && (t.lanes() & (t.lanes() - 1)) == 0)
          << "MUSA mixed arithmetic requires power-of-two lanes";
      if (t.is_float16())
        return 0;
      if (t.is_bfloat16())
        return 1;
      ICHECK(t.is_float() && t.bits() == 32)
          << "MUSA mixed arithmetic requires FP16, BF16 or FP32 inputs";
      return 2;
    };
    const int lanes = ret_dtype.lanes();
    std::ostringstream callee;
    {
      const int dst_kind = kind(ret_dtype);
      ICHECK_LT(dst_kind, 2)
          << "MUSA mixed arithmetic output must be FP16 or BF16";
      const DataType x = args[first].dtype();
      const int x_kind = kind(x);
      if (mixed_mul) {
        const DataType y = args[first + 1].dtype();
        const int y_kind = kind(y);
        ICHECK(x.lanes() == 1 || x.lanes() == lanes)
            << "MUSA mixed_mul input/output lanes must match";
        ICHECK_EQ(y.lanes(), lanes)
            << "MUSA mixed_mul second operand must match output lanes";
        callee << "tl::musa::mixed_mul<" << dst_kind << ", " << x_kind << ", "
               << y_kind << ", " << lanes << ", "
               << (x.is_scalar() ? "true" : "false") << ", ";
      } else {
        ICHECK_EQ(x_kind, 2) << "MUSA mixed exp2 input must be FP32";
        ICHECK_EQ(x.lanes(), lanes)
            << "MUSA mixed exp2 input/output lanes must match";
        callee << "tl::musa::mixed_exp2<" << dst_kind << ", " << lanes << ", ";
      }
    }
    PrintType(ret_dtype, callee);
    callee << ">";
    need_mp31_mixed_math_h_ = true;
    os << callee.str() << "(";
    for (size_t i = first; i < args.size(); ++i) {
      if (i != first)
        os << ", ";
      os << PrintExpr(args[i]);
    }
    os << ")";
    return;
  }
  if (global_symbol.find("tl::mma_sync<") == 0 ||
      global_symbol.find("tl::detail::mma_fma<") == 0) {
    need_ptx_mma_h_ = true;
  }
  if (global_symbol == "tl::grid_sync_mbarrier" ||
      global_symbol == "tl::multirank_sync") {
    need_mp31_distributed_h_ = true;
    if (global_symbol == "tl::multirank_sync")
      need_distributed_h_ = true;
  }
  if (global_symbol.find("tl::putmem_warp<") == 0)
    need_distributed_h_ = true;
  if (global_symbol == "tl::fence_sys_noflush" ||
      global_symbol == "tl::wait_ge" || global_symbol == "tl::remote_ptr" ||
      global_symbol == "tl::remote_store" || global_symbol == "tl::remote_add") {
    need_distributed_h_ = true;
  }
  if (global_symbol == "tl::fence_sys" || global_symbol == "tl::sync_warp" ||
      global_symbol == "tl::sched_boundary") {
    need_builtin_h_ = true;
  }
  if (global_symbol == "tl::fast_div" || global_symbol == "tl::fast_mod") {
    need_fast_divmod_h_ = true;
  }
  if (global_symbol == "tl::clamp" ||
      global_symbol == "tl::RoundTiesAwayFromZero" ||
      global_symbol == "RoundTiesAwayFromZero" || global_symbol == "htan" ||
      global_symbol == "tl::max_nan" || global_symbol == "tl::min_nan" ||
      global_symbol == "tl::max2_nan" || global_symbol == "tl::min2_nan") {
    need_math_h_ = true;
  }
  if (global_symbol == "debug_print_var" ||
      global_symbol == "debug_print_buffer_value" ||
      global_symbol == "debug_print_msg") {
    need_debug_h_ = true;
  }
  RecordAllReduceHeaders(global_symbol);
  if (static_cast<std::string>(global_symbol).rfind("tl::CumSum", 0) == 0 ||
      static_cast<std::string>(global_symbol).rfind("tl::CumMax", 0) == 0) {
    need_scan_h_ = true;
  }
  if (static_cast<std::string>(global_symbol).rfind("tl::sqmma_", 0) == 0 ||
      global_symbol == "tl::wait_sqmma<0>") {
    need_mp31_sqmma_h_ = true;
  }
  if (static_cast<std::string>(global_symbol).rfind("tl::wmma_", 0) == 0) {
    need_mp31_wmma_h_ = true;
  }
  if (global_symbol == "mtmusa::wmma::__float_to_tf32") {
    need_mma_h_ = true;
  }
  if (global_symbol.find("tl::reduce_burst_") == 0 ||
      global_symbol.find("tl::AllReduce<tl::ReduceBurst") == 0) {
    const size_t arg_begin = static_cast<size_t>(skip_first_arg);
    const size_t arity = global_symbol.find("tl::AllReduce<") == 0 ? 1U : 2U;
    ICHECK(ret_dtype.is_float() && ret_dtype.bits() == 32 &&
           (ret_dtype.lanes() == 2 || ret_dtype.lanes() == 4));
    ICHECK_EQ(args.size(), arg_begin + arity);
    for (size_t i = arg_begin; i < args.size(); ++i) {
      ICHECK(args[i].dtype() == ret_dtype);
    }
    need_reduce_h_ = true;
    CodeGenC::PrintCallExtern(ret_type, global_symbol, args, skip_first_arg, os);
    return;
  }
  if (global_symbol == "tl::max2_nan" || global_symbol == "tl::min2_nan") {
    const size_t arg_begin = static_cast<size_t>(skip_first_arg);
    ICHECK(ret_dtype.lanes() == 2 &&
           (ret_dtype.is_float16() || ret_dtype.is_bfloat16()));
    ICHECK_EQ(args.size(), arg_begin + 2U);
    ICHECK(args[arg_begin].dtype() == ret_dtype &&
           args[arg_begin + 1].dtype() == ret_dtype);
    CodeGenC::PrintCallExtern(ret_type, global_symbol, args, skip_first_arg, os);
    return;
  }
  if (global_symbol == "tl::vec_exp2_f2" ||
      global_symbol == "tl::vec_exp2_f4") {
    const int lanes = global_symbol == "tl::vec_exp2_f2" ? 2 : 4;
    const size_t arg_begin = static_cast<size_t>(skip_first_arg);
    ICHECK(ret_dtype == DataType::Float(32, lanes));
    ICHECK_EQ(args.size(), arg_begin + 1U);
    ICHECK(args[arg_begin].dtype() == ret_dtype);
    need_math_h_ = true;
    // These helpers consume the entire vector, unlike scalar math externs.
    CodeGenC::PrintCallExtern(ret_type, global_symbol, args, skip_first_arg, os);
    return;
  }
  if (ret_dtype.is_fixed_length_vector()) {
    //
    // Emit an unsupported vector call
    //
    // v = intrin_f((float4*)A[0], (float4*)B[0])
    //
    // as
    //
    // float4 __ret;
    // {
    //   float4 __arg0 = ((float4*)A)[0];
    //   float4 __arg1 = ((float4*)B)[0];
    //   __ret.x = intrin_f(__arg0.x, __arg1.x);
    //   __ret.y = intrin_f(__arg0.y, __arg1.y);
    //   __ret.z = intrin_f(__arg0.z, __arg1.z);
    //   __ret.w = intrin_f(__arg0.w, __arg1.w);
    // }
    // v = __ret;
    //
    // Declare the result vector.
    std::string sret = name_supply_->FreshName("_");
    this->PrintIndent();
    this->PrintType(ret_dtype, stream);
    stream << ' ' << sret << ";\n";
    {
      // Load arguments.
      std::vector<std::string> sargs;
      size_t arg_begin = static_cast<size_t>(skip_first_arg);
      for (size_t i = arg_begin; i < args.size(); ++i) {
        std::string val = SSAGetID(PrintExpr(args[i]), args[i].dtype());
        sargs.push_back(std::move(val));
      }

      // Emit a scalar call for each lane.
      for (int i = 0; i < ret_dtype.lanes(); ++i) {
        std::ostringstream scall;
        scall << global_symbol << "(";
        for (size_t j = 0; j < sargs.size(); ++j) {
          if (j > 0)
            scall << ", ";
          PrintVecElemLoad(sargs[j], args[arg_begin + j].dtype(), i, scall);
        }
        scall << ")";
        PrintVecElemStore(sret, ret_dtype, i, scall.str());
      }
    }
    os << sret;
  } else {
    CodeGenC::PrintCallExtern(ret_type, global_symbol, args, skip_first_arg,
                              os);
  }
}

void CodeGenMUSA::VisitStmt_(const EvaluateNode *op) {
  if (is_const_int(op->value)) {
    return;
  }
  const CallNode *call = op->value.as<CallNode>();
  if (call && call->op.same_as(tvm::tl::device_assert())) {
    need_debug_h_ = true;
    std::string condition = PrintExpr(call->args[0]);
    this->PrintIndent();
    stream << "device_assert(" << condition << ");\n";
  } else if (call && call->op.same_as(tvm::tl::device_assert_with_msg())) {
    need_debug_h_ = true;
    std::string condition = PrintExpr(call->args[0]);
    std::string msg = PrintExpr(call->args[1]);
    this->PrintIndent();
    stream << "device_assert_with_msg(" << condition << ", " << msg << ");\n";
  } else {
    CodeGenC::VisitStmt_(op);
  }
}

std::string CodeGenMUSA::CurrentRandomState() {
  ICHECK(!random_state_.empty())
      << "Call rng_init in the current or an enclosing scope before drawing "
         "random values";
  return random_state_;
}

void CodeGenMUSA::PrintRandomDraw(DataType dtype, const std::string &draw,
                                  std::ostream &os) {
  need_random_h_ = true;
  if (dtype.is_scalar()) {
    os << draw;
    return;
  }
  const std::string result = name_supply_->FreshName("random_values");
  PrintIndent();
  PrintType(dtype, stream);
  stream << ' ' << result << ";\n";
  for (int lane = 0; lane < dtype.lanes(); ++lane) {
    PrintVecElemStore(result, dtype, lane, draw);
  }
  os << result;
}

bool CodeGenMUSA::PrintIEEEMath(const CallNode *op, std::ostream &os) {
  std::string name;
  size_t operands = 2;
  bool implicit_rn = false;
  if (op->op.same_as(Op::Get("tl.musa.ieee_frcp_rn"))) {
    name = "ieee_frcp";
    operands = 1;
    implicit_rn = true;
  } else if (op->op.same_as(tl::ieee_add()))
    name = "ieee_add";
  else if (op->op.same_as(tl::ieee_sub()))
    name = "ieee_sub";
  else if (op->op.same_as(tl::ieee_mul()))
    name = "ieee_mul";
  else if (op->op.same_as(tl::ieee_fmaf())) {
    name = "ieee_fmaf";
    operands = 3;
  } else if (op->op.same_as(tl::ieee_fdiv()))
    name = "ieee_fdiv";
  else if (op->op.same_as(tl::ieee_frcp())) {
    name = "ieee_frcp";
    operands = 1;
  } else if (op->op.same_as(tl::ieee_fsqrt())) {
    name = "ieee_fsqrt";
    operands = 1;
  } else if (op->op.same_as(tl::ieee_frsqrt())) {
    name = "ieee_frsqrt";
    operands = 1;
    implicit_rn = true;
  } else
    return false;

  ICHECK_EQ(op->args.size(), operands + (implicit_rn ? 0U : 1U));
  const DataType scalar = op->dtype.element_of();
  ICHECK(scalar == DataType::Float(32) || scalar == DataType::Float(64))
      << "MUSA IEEE math requires float32/float64, got " << op->dtype;
  ffi::Array<PrimExpr> values;
  for (size_t i = 0; i < operands; ++i) {
    ICHECK(op->args[i].dtype() == op->dtype)
        << "MUSA IEEE math requires matching operand dtypes";
    values.push_back(op->args[i]);
  }
  std::string mode = "rn";
  if (!implicit_rn) {
    const auto *rounding = op->args[operands].as<StringImmNode>();
    ICHECK(rounding) << "MUSA IEEE rounding mode must be a constant string";
    mode = rounding->value;
  }
  ICHECK(mode == "rn" || mode == "rz" || mode == "ru" || mode == "rd")
      << "MUSA IEEE rounding mode must be rn/rz/ru/rd";
  ICHECK(
      !(scalar.bits() == 32 && name == "ieee_sub" && mode != "rn") &&
      !(scalar.bits() == 64 && (name == "ieee_fdiv" || name == "ieee_frcp" ||
                                name == "ieee_fsqrt" || name == "ieee_frsqrt")))
      << "No public MUSA SDK IEEE binding for " << name << "(" << scalar << ", "
      << mode << ")";
  need_math_h_ = true;
  // Reuse MUSA's existing per-lane extern emission, including auto-vectorized
  // calls. Do not invent packed rounding instructions or lower the precision.
  PrintCallExtern(GetType(ffi::GetRef<PrimExpr>(op)),
                  "tl::" + name + "_" + mode, values, false, os);
  return true;
}

static bool PackedFmaRoundsTowardZero(const CallNode *op) {
  auto rounding = op->annotations.Get("musa_fma_rounding_mode");
  if (!rounding)
    return false;
  const auto *mode = rounding.value().as<StringImmNode>();
  ICHECK(mode && (mode->value == "rn" || mode->value == "rz"))
      << "MUSA packed FP32 FMA rounding mode must be rn or rz";
  ICHECK(op->dtype.is_float() && op->dtype.bits() == 32)
      << "MUSA packed rounding selection requires FP32";
  return mode->value == "rz";
}

void CodeGenMUSA::VisitExpr_(const CallNode *op, std::ostream &os) {
  if (op->op.same_as(builtin::address_of()) && op->args.size() == 1U) {
    const auto *load = op->args[0].as<BufferLoadNode>();
    if (load && load->buffer.scope() == "global" &&
        load->buffer->dtype.is_float4_e2m1fn() &&
        load->buffer->dtype.is_scalar()) {
      ICHECK_EQ(load->indices.size(), 1U);
      arith::Analyzer analyzer;
      const PrimExpr index = load->indices[0];
      TVM_FFI_CHECK(!analyzer.CanProve(floormod(index, 2) == 1), ValueError)
          << "A packed FP4 address requires an even element index";
      os << "((";
      if (IsVolatile(load->buffer->data.get()))
        os << "volatile ";
      os << "unsigned char*)" << GetVarID(load->buffer->data.get()) << " + ("
         << PrintExpr(index) << ") / 2)";
      return;
    }
  }

  if (op->op.same_as(Op::Get("tl.musa.ldmatrix")) ||
      op->op.same_as(tl::ptx_stmatrix())) {
    const bool store = op->op.same_as(tl::ptx_stmatrix());
    ICHECK_GE(op->args.size(), 2U);
    const auto *trans = op->args[0].as<IntImmNode>();
    const auto *count = op->args[1].as<IntImmNode>();
    ICHECK(trans && (trans->value == 0 || trans->value == 1));
    ICHECK(count && (count->value == 1 || count->value == 2 || count->value == 4));
    ICHECK_EQ(op->args.size(), store ? 3U + count->value : 4U);
    need_matrix_memory_h_ = true;
    os << (store ? "tl::musa::stmatrix_x" : "tl::musa::ldmatrix_x")
       << count->value << (trans->value ? "_trans(" : "(");
    for (size_t i = 2; i < op->args.size(); ++i) {
      if (i > 2)
        os << ", ";
      os << PrintExpr(op->args[i]);
    }
    os << ")";
    return;
  }

  if (op->op.same_as(Op::Get("tl.musa.fp8_to_fp16"))) {
    ICHECK_EQ(op->args.size(), 2U);
    ICHECK(op->dtype == DataType::Float(16, 4));
    ICHECK(op->args[0].dtype() == DataType::UInt(32));
    const auto *format = op->args[1].as<IntImmNode>();
    ICHECK(format && (format->value == 1 || format->value == 2));
    need_mp31_cvt_h_ = true;
    os << "tl::fp8_to_fp16<" << format->value << ", ";
    PrintType(op->dtype, os);
    os << ">(" << PrintExpr(op->args[0]) << ")";
    return;
  }

  if (op->op.same_as(Op::Get("tl.musa.mixed_mul")) ||
      op->op.same_as(Op::Get("tl.musa.mixed_exp2"))) {
    PrintCallExtern(GetType(ffi::GetRef<PrimExpr>(op)),
                    op->op.same_as(Op::Get("tl.musa.mixed_mul"))
                        ? "tl::musa::mixed_mul" : "tl::musa::exp2",
                    op->args, false, os);
    return;
  }

  if (op->op.same_as(Op::Get("tl.musa.tce_commit_group")) ||
      op->op.same_as(Op::Get("tl.musa.tce_wait_group"))) {
    ICHECK_EQ(op->args.size(), 1U);
    const auto *id = op->args[0].as<IntImmNode>();
    ICHECK(id && id->value >= 0 && id->value <= INT32_MAX)
        << "TCE group id must be a non-negative int32 immediate";
    need_mp31_builtin_h_ = true;
    os << (op->op.same_as(Op::Get("tl.musa.tce_commit_group"))
               ? "tl::tce_commit_group<" : "tl::tce_wait_group<")
       << id->value << ">()";
    return;
  }
  if (op->op.same_as(Op::Get("tl.musa.local_load"))) {
    ICHECK_EQ(op->args.size(), 2U);
    need_builtin_h_ = true;
    os << "tl::local_load<";
    PrintType(op->dtype, os);
    os << ">(" << PrintExpr(op->args[0]) << ", " << PrintExpr(op->args[1]) << ")";
    return;
  }
  if (op->op.same_as(Op::Get("tl.musa.local_store"))) {
    ICHECK_EQ(op->args.size(), 3U);
    need_builtin_h_ = true;
    CodeGenC::PrintCallExtern(GetType(ffi::GetRef<PrimExpr>(op)),
                              "tl::local_store", op->args, false, os);
    return;
  }
  if (op->op.same_as(Op::Get("tl.musa.reduce_registers"))) {
    ICHECK_EQ(op->args.size(), 10U);
    need_register_reduce_h_ = true;
    need_math_h_ = true;
    os << "tl::reduce_registers<";
    for (size_t i = 2; i < 10; ++i) {
      if (i != 2)
        os << ", ";
      os << Downcast<IntImm>(op->args[i])->value;
    }
    os << ">(" << PrintExpr(op->args[0]) << ", " << PrintExpr(op->args[1]) << ")";
    return;
  }
  if (op->op.same_as(Op::Get("tl.musa.depend"))) {
    ICHECK_GE(op->args.size(), 2U);
    ICHECK_LE(op->args.size(), 10U);
    const auto *distinct = op->args[0].as<IntImmNode>();
    ICHECK(distinct && (distinct->value == 0 || distinct->value == 1));
    need_builtin_h_ = true;
    os << "tl::depend<" << (distinct->value ? "true" : "false") << ">(";
    for (size_t i = 1; i < op->args.size(); ++i) {
      if (i > 1)
        os << ", ";
      os << PrintExpr(op->args[i]);
    }
    os << ")";
    return;
  }
  if (op->op.same_as(Op::Get("tl.musa.barrier_arrive_noret"))) {
    ICHECK_EQ(op->args.size(), 1U);
    need_mp31_builtin_h_ = true;
    os << "tl::barrier_arrive_noret(" << PrintExpr(op->args[0]) << ")";
    return;
  }
  if (op->op.same_as(Op::Get("tl.musa.thread_async_copy"))) {
    ICHECK(op->args.size() == 3U || op->args.size() == 4U);
    const auto *bytes = op->args[2].as<IntImmNode>();
    ICHECK(bytes && (bytes->value == 4 || bytes->value == 8 || bytes->value == 16))
        << "thread_async_copy requires a per-thread byte width of 4, 8 or 16";
    need_async_copy_h_ = true;
    const bool robust = op->args.size() == 4U;
    need_robust_copy_h_ |= robust;
    os << (robust ? "tl::cp_async_gs_robust<" : "tl::cp_async_gs<")
       << bytes->value << ">(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (robust)
      os << ", " << PrintExpr(op->args[3]);
    os << ")";
    return;
  }
  if (op->op.same_as(Op::Get("tl.musa.mulhi")) ||
      op->op.same_as(Op::Get("tl.musa.memcpy"))) {
    const bool copy = op->op.same_as(Op::Get("tl.musa.memcpy"));
    ICHECK_EQ(op->args.size(), copy ? 3U : 2U);
    need_builtin_h_ = true;
    CodeGenC::PrintCallExtern(GetType(ffi::GetRef<PrimExpr>(op)),
                              copy ? "tl::memcpy" : "tl::mulhi", op->args,
                              false, os);
    return;
  }
  if (op->op.same_as(Op::Get("tl.musa.load_volatile"))) {
    ICHECK_EQ(op->args.size(), 2U);
    need_builtin_h_ = true;
    const bool shared = Downcast<IntImm>(op->args[1])->value;
    os << "tl::load_volatile<" << (shared ? "true" : "false") << ", ";
    PrintType(op->dtype, os);
    os << ">(" << PrintExpr(op->args[0]) << ")";
    return;
  }
  if (op->op.same_as(builtin::call_extern()) &&
      op->dtype.is_fixed_length_vector()) {
    ICHECK_GE(op->args.size(), 1U);
    const auto symbol = Downcast<StringImm>(op->args[0]);
    RecordAllReduceHeaders(symbol->value);
    // Explicit extern calls declare the callee's vector ABI. Execute once,
    // unlike elementwise math calls, and preserve the returned storage bits.
    need_bit_cast_h_ = true;
    os << "tl::bit_cast<";
    PrintType(op->dtype, os);
    os << ">(";
    CodeGenC::PrintCallExtern(GetType(ffi::GetRef<PrimExpr>(op)),
                              symbol->value, op->args, true, os);
    os << ")";
    return;
  }
  if (op->op.same_as(tl::max_nan()) || op->op.same_as(tl::min_nan())) {
    ICHECK_EQ(op->args.size(), 2U);
    PrintCallExtern(GetType(ffi::GetRef<PrimExpr>(op)),
                    op->op.same_as(tl::max_nan()) ? "tl::max_nan"
                                                  : "tl::min_nan",
                    op->args, false, os);
    return;
  }
  if (op->op.same_as(tl::loop_break())) {
    ICHECK(op->args.empty());
    os << "break";
    return;
  }
  if (PrintIEEEMath(op, os))
    return;
  if (auto opt_call_opt = op->op.as<Op>()) {
    Op call_op = opt_call_opt.value();
    // This is only for backward compatibility with __shfl_{up/down}.
    // A macro will be used to replace *_sync calls to legacy ones.
    if (op_need_warp_shuffle_.get(call_op, false)) {
      enable_warp_shuffle_ = true;
    }
  }

  if (op->op.same_as(tl::rng_init())) {
    ICHECK_EQ(op->args.size(), 4U);
    ICHECK(op->dtype.is_void()) << "rng_init returns void";
    const auto *generator_node = op->args[3].as<StringImmNode>();
    ICHECK(generator_node) << "rng_init requires a constant generator name";
    std::string generator = generator_node->value;
    if (generator == "curandStatePhilox4_32_10_t")
      generator = "murandStatePhilox4_32_10_t";
    else if (generator == "curandStateMRG32k3a_t")
      generator = "murandStateMRG32k3a_t";
    else if (generator == "curandStateXORWOW_t")
      generator = "murandStateXORWOW_t";
    ICHECK(generator == "murandStatePhilox4_32_10_t" ||
           generator == "murandStateMRG32k3a_t" ||
           generator == "murandStateXORWOW_t")
        << "Unsupported MUSA random generator: " << generator;
    std::vector<std::string> counters;
    for (size_t i = 0; i < 3; ++i) {
      const DataType dtype = op->args[i].dtype();
      ICHECK(dtype.lanes() == 1 && (dtype.is_int() || dtype.is_uint()) &&
             dtype.bits() <= 64)
          << "rng_init seed, seq and off must be scalar integers";
      counters.push_back(PrintExpr(op->args[i]));
    }
    need_random_h_ = true;
    const std::string state = name_supply_->FreshName("musa_rng_state");
    random_state_ = state;
    PrintIndent();
    stream << generator << ' ' << state << ";\n";
    os << "tl::rng_init(" << counters[0] << ", " << counters[1] << ", "
       << counters[2] << ", &" << state << ')';
    return;
  } else if (op->op.same_as(tl::musa::vectorized_rng_rand()) ||
             op->op.same_as(tl::musa::vectorized_rng_uniform()) ||
             op->op.same_as(tl::musa::vectorized_rng_normal())) {
    ICHECK_GE(op->args.size(), 1U);
    const DataType scalar = op->dtype.element_of();
    std::string draw;
    if (op->op.same_as(tl::musa::vectorized_rng_rand())) {
      ICHECK(scalar == DataType::UInt(32));
      draw = "tl::rng_rand(&" + CurrentRandomState() + ")";
    } else {
      ICHECK(scalar == DataType::Float(32) || scalar == DataType::Float(64));
      draw = "tl::rng_rand_float<" + std::to_string(scalar.bits()) + ", " +
             (op->op.same_as(tl::musa::vectorized_rng_normal()) ? "true"
                                                                : "false") +
             ">(&" + CurrentRandomState() + ")";
    }
    PrintRandomDraw(op->dtype, draw, os);
    return;
  } else if (op->op.same_as(tl::rng_rand())) {
    ICHECK(op->args.empty() && op->dtype == DataType::UInt(32));
    need_random_h_ = true;
    os << "tl::rng_rand(&" << CurrentRandomState() << ')';
    return;
  } else if (op->op.same_as(tl::rng_rand_float())) {
    ICHECK_EQ(op->args.size(), 1U);
    ICHECK(op->dtype == DataType::Float(32) || op->dtype == DataType::Float(64))
        << "rng_rand_float supports scalar float32/float64";
    const auto *dist = op->args[0].as<StringImmNode>();
    ICHECK(dist && (dist->value == "uniform" || dist->value == "normal"))
        << "rng_rand_float supports uniform or normal distributions";
    need_random_h_ = true;
    os << "tl::rng_rand_float<" << op->dtype.bits() << ", "
       << (dist->value == "normal" ? "true" : "false") << ">(&"
       << CurrentRandomState() << ')';
    return;
  } else if (op->op.same_as(builtin::call_extern()) && !op->args.empty()) {
    const auto *name = op->args[0].as<StringImmNode>();
    if (name && name->value == "DP4A") {
      ICHECK_EQ(op->args.size(), 4U);
      need_dp4a_h_ = true;
      os << "tl::DP4A(";
      for (size_t i = 1; i < op->args.size(); ++i) {
        if (i != 1)
          os << ", ";
        os << PrintExpr(op->args[i]);
      }
      os << ")";
      return;
    }
  }

  if (op->op.same_as(tl::musa::mul_half_float_to_bfloat16_x4())) {
    ICHECK_EQ(op->args.size(), 2U);
    ICHECK(op->args[0].dtype().is_float16() &&
           op->args[0].dtype().lanes() == 4 && op->args[1].dtype().is_float() &&
           op->args[1].dtype().bits() == 32 &&
           op->args[1].dtype().lanes() == 4 && op->dtype.is_bfloat16() &&
           op->dtype.lanes() == 4)
        << "MUSA mul_half_float_to_bfloat16_x4 requires float16x4 * "
           "float32x4 -> bfloat16x4";
    need_builtin_h_ = true;
    enable_fp16_ = true;
    enable_bf16_ = true;
    os << "tl::mul_half_float_to_bfloat16_x4<";
    PrintType(op->dtype, os);
    os << ">(" << PrintExpr(op->args[0]) << ", " << PrintExpr(op->args[1])
       << ")";
    return;
  }

  if (op->op.same_as(tl::musa::fma4())) {
    ICHECK_EQ(op->args.size(), 3U);
    const DataType vector = op->dtype;
    const DataType scalar = DataType::Float(32);
    const bool is_fp32 = vector == DataType::Float(32, 4);
    const bool vvv = op->args[0].dtype() == vector &&
                     op->args[1].dtype() == vector && op->args[2].dtype() == vector;
    const bool svs = is_fp32 && op->args[0].dtype() == scalar &&
                     op->args[1].dtype() == vector && op->args[2].dtype() == scalar;
    const bool vsv = is_fp32 && op->args[0].dtype() == vector &&
                     op->args[1].dtype() == scalar && op->args[2].dtype() == vector;
    ICHECK(vector.lanes() == 4 &&
           (vector.is_float16() || vector.is_bfloat16() || is_fp32) &&
           (vvv || svs || vsv))
        << "MUSA fma4 requires matching FP16/BF16/FP32 x4 VVV or FP32 SVS/VSV operands";
    need_math_h_ = true;
    os << (PackedFmaRoundsTowardZero(op) ? "tl::fma4_rz" : "tl::fma4");
    if (vector.is_float16()) {
      enable_fp16_ = true;
      os << "<__half4>";
    } else if (vector.is_bfloat16()) {
      enable_bf16_ = true;
      os << "<__mt_bfloat164>";
    }
    os << "(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ", " << PrintExpr(op->args[2]) << ")";
    return;
  }

  if (op->op.same_as(tl::add2()) || op->op.same_as(tl::sub2()) ||
      op->op.same_as(tl::mul2()) || op->op.same_as(tl::fma2()) ||
      op->op.same_as(tl::max2()) || op->op.same_as(tl::min2()) ||
      op->op.same_as(tl::abs2())) {
    const DataType dtype = op->dtype;
    const bool is_fp32 = dtype.is_float() && dtype.bits() == 32;
    ICHECK(dtype.lanes() == 2 &&
           (dtype.is_float16() || dtype.is_bfloat16() || is_fp32))
        << "MUSA packed x2 intrinsics require float16x2, bfloat16x2 or "
           "float32x2, got "
        << dtype;
    const size_t arity = op->op.same_as(tl::abs2())   ? 1U
                         : op->op.same_as(tl::fma2()) ? 3U
                                                      : 2U;
    ICHECK_EQ(op->args.size(), arity);
    for (const auto &arg : op->args) {
      ICHECK(arg.dtype() == dtype)
          << "MUSA packed x2 arguments must match the result dtype " << dtype;
    }
    const char *name;
    if (op->op.same_as(tl::add2()))
      name = "add2";
    else if (op->op.same_as(tl::sub2()))
      name = "sub2";
    else if (op->op.same_as(tl::mul2()))
      name = "mul2";
    else if (op->op.same_as(tl::fma2()))
      name = PackedFmaRoundsTowardZero(op) ? "fma2_rz" : "fma2";
    else if (op->op.same_as(tl::max2()))
      name = "max2";
    else if (op->op.same_as(tl::min2()))
      name = "min2";
    else
      name = "abs2";
    need_math_h_ = true;
    os << "tl::" << name << "(";
    for (size_t i = 0; i < op->args.size(); ++i) {
      if (i != 0)
        os << ", ";
      os << PrintExpr(op->args[i]);
    }
    os << ")";
  } else if (op->op.same_as(tl::prefetch_tma_descriptor())) {
    ICHECK_EQ(op->args.size(), 1U);
    need_mp31_tme_h_ = true;
    os << "tl::prefetch_tma_descriptor(";
    this->PrintExpr(op->args[0], os);
    os << ")";
  } else if (op->op.same_as(tl::tma_load())) {
    if (op->args.size() == 6U) {
      // Block load: shared pointer, global pointer, barrier, bytes,
      // inner/outer.
      need_mp31_tme_h_ = true;
      os << GetTmeCacheCallee(op, "tl::tme_load") << "(";
      for (size_t i = 0; i < 4; ++i) {
        if (i != 0)
          os << ", ";
        this->PrintExpr(op->args[i], os);
      }
      os << ")";
      return;
    }
    // MP31 TME load arguments are descriptor, barrier, shared pointer,
    // rank coordinates, rank box dimensions, swizzle, and two cache policies.
    // The MP31 template exposes rank-specific overloads, so keep this
    // emission independent of T.copy.
    ICHECK_GE(op->args.size(), 10U);
    ICHECK_EQ((op->args.size() - 8) % 2, 0U);
    size_t rank = (op->args.size() - 8) / 2;
    ICHECK_GE(rank, 1U);
    ICHECK_LE(rank, 5U);
    need_mp31_tme_h_ = true;
    os << GetTmeCacheCallee(op, "tl::tme_load") << "(";
    const size_t swizzle_begin = op->args.size() - 5;
    for (size_t i = 0; i < swizzle_begin; ++i) {
      if (i != 0) {
        os << ", ";
      }
      this->PrintExpr(op->args[i], os);
    }
    os << ", tl::SwizzleLayout{";
    for (size_t i = swizzle_begin; i < swizzle_begin + 3; ++i) {
      if (i != swizzle_begin) {
        os << ", ";
      }
      this->PrintExpr(op->args[i], os);
    }
    os << "})";
  } else if (op->op.same_as(tl::tma_load_im2col()) &&
             op->annotations.count("musa_spatial_rank")) {
    int rank = Downcast<IntImm>(op->annotations.at("musa_spatial_rank"))->value;
    ICHECK_GE(rank, 1);
    ICHECK_LE(rank, 3);
    ICHECK_EQ(op->args.size(), static_cast<size_t>(14 + 2 * rank));
    need_mp31_im2col_h_ = true;
    static const char *callees[] = {"tl::tme_load_im2col_1d",
                                    "tl::tme_load_im2col_2d",
                                    "tl::tme_load_im2col_3d"};
    os << GetTmeCacheCallee(op, callees[rank - 1])
       << "(";
    const size_t scalar_count = op->args.size() - 5;
    for (size_t i = 0; i < scalar_count; ++i) {
      if (i != 0)
        os << ", ";
      this->PrintExpr(op->args[i], os);
    }
    os << ", tl::SwizzleLayout{";
    for (size_t i = scalar_count; i < scalar_count + 3; ++i) {
      if (i != scalar_count)
        os << ", ";
      this->PrintExpr(op->args[i], os);
    }
    os << "})";
  } else if (op->op.same_as(tl::tma_load_im2col())) {
    ICHECK(op->args.size() == 15U || op->args.size() == 18U);
    need_mp31_tme_h_ = true;
    os << "tl::tme_load_im2col(";
    for (size_t i = 0; i < 15; ++i) {
      if (i != 0) {
        os << ", ";
      }
      this->PrintExpr(op->args[i], os);
    }
    if (op->args.size() == 18U) {
      os << ", tl::SwizzleLayout{";
      for (size_t i = 15; i < 18; ++i) {
        if (i != 15)
          os << ", ";
        this->PrintExpr(op->args[i], os);
      }
      os << "}";
    }
    os << ")";
  } else if (op->op.same_as(tl::tma_store())) {
    if (op->args.size() == 5U) {
      // Block store: global pointer, shared pointer, bytes, inner/outer.
      need_mp31_tme_h_ = true;
      os << GetTmeCacheCallee(op, "tl::tme_store") << "(";
      for (size_t i = 0; i < 3; ++i) {
        if (i != 0)
          os << ", ";
        this->PrintExpr(op->args[i], os);
      }
      os << ")";
      return;
    }
    // MP31 TME store arguments are descriptor, shared pointer, rank
    // coordinates, rank box dimensions, swizzle, and two cache policies.
    ICHECK_GE(op->args.size(), 9U);
    ICHECK_EQ((op->args.size() - 7) % 2, 0U);
    size_t rank = (op->args.size() - 7) / 2;
    ICHECK_GE(rank, 1U);
    ICHECK_LE(rank, 5U);
    need_mp31_tme_h_ = true;
    os << GetTmeCacheCallee(op, "tl::tme_store") << "(";
    const size_t swizzle_begin = op->args.size() - 5;
    for (size_t i = 0; i < swizzle_begin; ++i) {
      if (i != 0) {
        os << ", ";
      }
      this->PrintExpr(op->args[i], os);
    }
    os << ", tl::SwizzleLayout{";
    for (size_t i = swizzle_begin; i < swizzle_begin + 3; ++i) {
      if (i != swizzle_begin) {
        os << ", ";
      }
      this->PrintExpr(op->args[i], os);
    }
    os << "})";
  } else if (op->op.same_as(tl::tma_store_arrive())) {
    ICHECK_EQ(op->args.size(), 0U);
    need_mp31_tme_h_ = true;
    os << "tl::tme_store_commit()";
  } else if (op->op.same_as(tl::tma_store_wait())) {
    ICHECK_EQ(op->args.size(), 2U);
    const auto *count = op->args[0].as<IntImmNode>();
    const auto *read = op->args[1].as<IntImmNode>();
    ICHECK(count && count->value == 0)
        << "MP31 TME store wait only supports count=0";
    ICHECK(read && read->value != 0)
        << "MP31 TME store wait only supports read=True";
    need_mp31_tme_h_ = true;
    os << "tl::tme_store_read_wait()";
  } else if (op->op.same_as(builtin::tvm_fill_fragment())) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 6U);
    os << "mtmusa::wmma::fill_fragment(";
    this->PrintExpr(op->args[0], os);
    os << "[";
    this->PrintExpr(op->args[4], os);
    os << "], ";
    this->PrintExpr(op->args[5], os);
    os << ")";
  } else if (op->op.same_as(builtin::tvm_load_matrix_sync())) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "mtmusa::wmma::load_matrix_sync(";
    this->PrintExpr(op->args[0], os);
    os << "[";
    this->PrintExpr(op->args[4], os);
    os << "], ";
    this->PrintExpr(op->args[5], os);
    os << ", ";
    this->PrintExpr(op->args[6], os);
    os << ")";
  } else if (op->op.same_as(builtin::tvm_store_matrix_sync())) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "mtmusa::wmma::store_matrix_sync(";
    this->PrintExpr(op->args[5], os);
    os << ", ";
    this->PrintExpr(op->args[0], os);
    os << "[";
    this->PrintExpr(op->args[4], os);
    os << "], ";
    this->PrintExpr(op->args[6], os);
    if (const StringImmNode *str = op->args[7].as<StringImmNode>()) {
      os << ", mtmusa::wmma::mem_" << str->value;
    } else {
      TVM_FFI_THROW(InternalError) << "Invalid parameters";
    }
    os << ")";
  } else if (op->op.same_as(builtin::tvm_mma_sync())) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "mtmusa::wmma::mma_sync(";
    for (int i = 0; i < 4; ++i) {
      this->PrintExpr(op->args[i * 2], os);
      os << "[";
      this->PrintExpr(op->args[i * 2 + 1], os);
      os << "]" << ((i < 3) ? ", " : ")");
    }
  } else if (op->op.same_as(builtin::tvm_bmma_sync())) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "mtmusa::wmma::bmma_sync(";
    for (int i = 0; i < 4; ++i) {
      this->PrintExpr(op->args[i * 2], os);
      os << "[";
      this->PrintExpr(op->args[i * 2 + 1], os);
      os << "]" << ((i < 3) ? ", " : ")");
    }
  } else if (op->op.same_as(builtin::ptx_mma())) {
    ICHECK(op->args.size() == 13U || op->args.size() == 14U);
    const std::string shape = Downcast<StringImm>(op->args[0])->value;
    int m = 0, n = 0, k = 0, consumed = 0;
    ICHECK_EQ(std::sscanf(shape.c_str(), "m%dn%dk%d%n", &m, &n, &k, &consumed), 3)
        << "Invalid MUSA register MMA shape: " << shape;
    ICHECK(consumed == static_cast<int>(shape.size()) && m > 0 && n > 0 && k > 0);
    const std::string a_layout = Downcast<StringImm>(op->args[1])->value;
    const std::string b_layout = Downcast<StringImm>(op->args[2])->value;
    ICHECK(a_layout == "row" || a_layout == "col");
    ICHECK(b_layout == "row" || b_layout == "col");
    static const std::unordered_map<std::string, const char *> types{
        {"fp16", "kFloat16"}, {"bf16", "kBFloat16"},
        {"fp32", "kFloat32"}, {"tf32", "kTensorFloat32"},
        {"e4m3", "kFloat8_e4m3"}, {"e5m2", "kFloat8_e5m2"},
        {"int8", "kInt8"}, {"int32", "kInt32"}};
    const std::string c_type = Downcast<StringImm>(op->args[5])->value;
    ICHECK(c_type == "fp32" || c_type == "fp16" || c_type == "int32");
    if (op->args.size() == 14U)
      ICHECK(Downcast<StringImm>(op->args[13])->value.empty())
          << "MUSA register MMA does not support bit operations";
    need_ptx_mma_h_ = true;
    os << "tl::mma_sync<";
    for (size_t i = 3; i < 6; ++i) {
      const std::string name = Downcast<StringImm>(op->args[i])->value;
      auto tag = types.find(name);
      ICHECK(tag != types.end()) << "Unsupported MUSA register MMA type: " << name;
      os << "tl::MmaDataType::" << tag->second << ", ";
    }
    os << m << ", " << n << ", " << k << ", "
       << (a_layout == "col" ? "true" : "false") << ", "
       << (b_layout == "col" ? "true" : "false") << ", "
       << (Downcast<Bool>(op->args[12])->value ? "true" : "false") << ">(("
       << (c_type == "fp32" ? "float" : "uint32_t") << "*)("
       << PrintExpr(op->args[10]) << " + " << PrintExpr(op->args[11])
       << "), (const uint32_t*)(" << PrintExpr(op->args[6]) << " + "
       << PrintExpr(op->args[7]) << "), (const uint32_t*)("
       << PrintExpr(op->args[8]) << " + " << PrintExpr(op->args[9]) << "))";
  } else if (op->op.same_as(builtin::ptx_mma_sp())) {
    // arg 0: shape: mXnXkX
    // arg 1: A layout: row/col
    // arg 2: B layout: row/col
    // arg 3: A precision: fp16, fp32, ...
    // arg 4: B precision: fp16, fp32, ...
    // arg 5: C precision: fp16, fp32, ...
    // arg 6: A multiplicand pointer
    // arg 7: A multiplicand index
    // arg 8: B multiplicand pointer
    // arg 9: B multiplicand index
    // arg 10: C accumulator pointer
    // arg 11: C accumulator index
    // arg 12: metadata
    // arg 13: metadata index
    // arg 14: sparse_selector
    // arg 15: saturate
    ICHECK_EQ(op->args.size(), 16U);
    std::string shape = Downcast<StringImm>(op->args[0])->value;
    std::string A_layout = Downcast<StringImm>(op->args[1])->value;
    std::string B_layout = Downcast<StringImm>(op->args[2])->value;
    std::string A_dtype = Downcast<StringImm>(op->args[3])->value;
    std::string B_dtype = Downcast<StringImm>(op->args[4])->value;
    std::string C_dtype = Downcast<StringImm>(op->args[5])->value;
    std::string a_ref = this->PrintExpr(op->args[6]);
    std::string a_offset = this->PrintExpr(op->args[7]);
    std::string b_ref = this->PrintExpr(op->args[8]);
    std::string b_offset = this->PrintExpr(op->args[9]);
    std::string c_ref = this->PrintExpr(op->args[10]);
    std::string c_offset = this->PrintExpr(op->args[11]);
    std::string metadata = this->PrintExpr(op->args[12]);
    std::string metadata_offset = this->PrintExpr(op->args[13]);
    std::string sparse_selector = this->PrintExpr(op->args[14]);
    bool saturate = Downcast<Bool>(op->args[15])->value;
    std::string asm_code = PrintMMAAssembly(
        shape, A_layout, B_layout, A_dtype, B_dtype, C_dtype, a_ref, a_offset,
        b_ref, b_offset, c_ref, c_offset, metadata, metadata_offset,
        sparse_selector, "", true, saturate);
    this->stream << asm_code;
  } else if (op->op.same_as(builtin::ptx_ldmatrix())) {
    // arg 0: whether the matrix is loaded in column major format or not.
    // arg 1: number of matrices to load.
    // arg 2: The data type in the matrix, .b16 is the only accepted data type.
    // arg 3: pointer to local buffer.
    // arg 4: The offset of the element to store in the local buffer.
    // arg 5: pointer to the shared memory buffer to load.
    // arg 6: The offset of the start element of the row to load in shared
    // memory.
    ICHECK_EQ(op->args.size(), 7U);
    bool trans = Downcast<Bool>(op->args[0])->value;
    int num = Downcast<Integer>(op->args[1])->value;
    std::string type = Downcast<StringImm>(op->args[2])->value;
    std::string local_ptr = this->PrintExpr(op->args[3]);
    std::string local_elem_offset = this->PrintExpr(op->args[4]);
    std::string smem_ptr = this->PrintExpr(op->args[5]);
    if (trans && op->dtype.bits() == 8) {
      // Since ldmatrix assumes that a matrix element is 16 bit, it cannot
      // properly transpose an int8 matrix.
      std::string smem_stride = this->PrintExpr(op->args[6]);
      ICHECK(num == 4);
      os << "for (int i = 0; i < 16; ++i) {\n";
      os << local_ptr << "[" + local_elem_offset + " + i] = " << smem_ptr
         << "[(i % 8) / 4 * " + smem_stride +
                " * 16 + (threadIdx.x % 4) * 4 * " + smem_stride +
                "+ (i % 4) * " + smem_stride +
                " + threadIdx.x / 4 +  (i / 8) * 8];\n";
      os << "}\n";
    } else {
      std::string smem_elem_offset = this->PrintExpr(op->args[6]);
      ICHECK(num == 1 || num == 2 || num == 4);
      ICHECK(type == ".b16" || type == "b16")
          << "MUSA matrix exchange requires raw 16-bit elements";
      need_matrix_memory_h_ = true;
      os << "tl::musa::ldmatrix_x" << num << (trans ? "_trans(" : "(")
         << "(const void*)(" << smem_ptr << " + " << smem_elem_offset << "), "
         << "(void*)(" << local_ptr << " + " << local_elem_offset << "))";

    }
  } else if (op->op.same_as(builtin::mma_store())) {
    int m = Downcast<Integer>(op->args[0])->value;
    int n = Downcast<Integer>(op->args[1])->value;
    std::string dst = this->PrintExpr(op->args[2]);
    std::string src = this->PrintExpr(op->args[3]);
    std::string src_offset = this->PrintExpr(op->args[4]);
    PrimExpr stride = op->args[5];

    ICHECK(m == 16 && n == 16)
        << "Only m == 16 && n == 16 case supported for now";

    // Each thread in a warp holds a certain number of elements of an MMA
    // output. For example, if we compute a 16x16 tile using MMA, each thread
    // holds 8 elements in its registers. So conceptually, a warp memory is
    // organized as a 32x8 block. A map from a 16x16 tile to a 32x8 block of
    // memory is specified by the index map below.

    // To store the 32x8 output back to a 16x16 tile in shared or global memory,
    // we invert this map to determine the output location for each 8 element.

    const auto index_map_func = tvm::ffi::Function::GetGlobal(
        "tir.index_map.shared_16x16_to_ldmatrix_32x8_layout");
    ICHECK(index_map_func.has_value());

    arith::Analyzer analyzer;
    auto inverse_index_map =
        IndexMap::FromFunc(2, *index_map_func)
            .Inverse({Range(0, m), Range(0, n)}, &analyzer);
    auto indices_16x16 = inverse_index_map->final_indices;

    // "//" and "%" in the index map are translated to FloorDiv/Mod, but the
    // plain Div/Mod are fine. FloorDiv/Mod are supposed to be lowered before
    // they reach codegen, so manually replace them to the plain ones here.
    class LowerFloorDivMod : public ExprMutator {
    public:
      PrimExpr VisitExpr_(const FloorDivNode *op) {
        return Div(this->VisitExpr(op->a), this->VisitExpr(op->b));
      }
      PrimExpr VisitExpr_(const FloorModNode *op) {
        return Mod(this->VisitExpr(op->a), this->VisitExpr(op->b));
      }
    };

    auto dst_ind =
        LowerFloorDivMod()(indices_16x16[0] * stride + indices_16x16[1]);

    var_idmap_[inverse_index_map->initial_indices[0].get()] = "threadIdx.x";
    var_idmap_[inverse_index_map->initial_indices[1].get()] = "local_id";

    os << "for (int local_id = 0; local_id < 8; ++local_id) {\n";
    os << dst << "[" + this->PrintExpr(dst_ind) + "] = " << src << "["
       << src_offset << " + local_id];\n";
    os << "}\n";

  } else if (op->op.same_as(builtin::mma_fill())) {
    std::string num_elem = this->PrintExpr(op->args[0]);
    std::string dst = this->PrintExpr(op->args[1]);
    std::string dst_offset = this->PrintExpr(op->args[2]);

    os << "for (int i = 0; i < " << num_elem << "; ++i) {\n";
    os << dst << "[" << dst_offset << " + i] = 0.0;";
    os << "}\n";
  } else if (op->op.same_as(builtin::ptx_cp_async())) {
    std::string dst = this->PrintExpr(op->args[0]);
    std::string dst_offset = this->PrintExpr(op->args[1]);
    std::string src = this->PrintExpr(op->args[2]);
    std::string src_offset = this->PrintExpr(op->args[3]);
    std::string size = this->PrintExpr(op->args[4]);
    need_async_copy_h_ = true;
    if (op->args.size() == 5) {
      os << "tl::cp_async_gs<" << size << ">(" << dst << " + " << dst_offset
         << ", " << src << " + " << src_offset << ")";
    } else {
      os << "tl::cp_async_gs_conditional<" << size << ">(" << dst << " + "
         << dst_offset << ", " << src << " + " << src_offset << ", "
         << this->PrintExpr(op->args[5]) << ")";
    }
  } else if (op->op.same_as(tl::musa::make_robust_desc())) {
    need_robust_copy_h_ = true;
    os << "tl::make_robust_desc(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::musa::robust_load())) {
    need_robust_copy_h_ = true;
    std::ostringstream type;
    PrintType(op->dtype, type);
    os << "tl::robust_load<" << type.str() << ">(" << PrintExpr(op->args[0])
       << ", " << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::musa::cp_async_robust())) {
    need_robust_copy_h_ = true;
    ICHECK(op->args.size() == 4U || op->args.size() == 5U);
    int size = GetAsyncCopyTransferBytes(op);
    os << (op->args.size() == 4U ? "tl::cp_async_gs_robust<"
                                 : "tl::cp_async_gs_robust_conditional<")
       << size << ">(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ", " << PrintExpr(op->args[3]);
    if (op->args.size() == 5U) {
      os << ", " << PrintExpr(op->args[4]);
    }
    os << ")";
  } else if (op->op.same_as(tl::ptx_cp_async())) {
    need_async_copy_h_ = true;
    int size = GetAsyncCopyTransferBytes(op);
    std::string dst = this->PrintExpr(op->args[0]);
    std::string src = this->PrintExpr(op->args[1]);
    if (op->args.size() == 3U) {
      os << "tl::cp_async_gs<" << size << ">(" << dst << ", " << src << ")";
    } else {
      os << "tl::cp_async_gs_conditional<" << size << ">(" << dst << ", " << src
         << ", " << this->PrintExpr(op->args[3]) << ")";
    }
  } else if (op->op.same_as(builtin::ptx_cp_async_bulk())) {
    need_cast_smem_ptr_to_int_ = true;
    std::string dst = this->PrintExpr(op->args[0]);
    std::string dst_offset = this->PrintExpr(op->args[1]);
    std::string src = this->PrintExpr(op->args[2]);
    std::string src_offset = this->PrintExpr(op->args[3]);
    std::string size = this->PrintExpr(op->args[4]);
    int barrier_id = Downcast<IntImm>(op->args[5])->value;
    ICHECK(barrier_id < barrier_count_);
    std::string barrier =
        barrier_name_ + "[" + std::to_string(barrier_id) + "]";
    this->stream << PrintCpAsyncBulkAsm(dst, dst_offset, src, src_offset, size,
                                        barrier);
  } else if (op->op.same_as(tl::musa::async_copy_commit_group()) ||
             op->op.same_as(tl::musa::async_copy_wait_group())) {
    ICHECK_EQ(op->args.size(), 1U);
    const auto *id = op->args[0].as<IntImmNode>();
    ICHECK(id && id->value >= 0 && id->value <= INT32_MAX)
        << "async copy group id must be a non-negative int32 immediate";
    need_async_copy_h_ = true;
    os << (op->op.same_as(tl::musa::async_copy_commit_group())
               ? "tl::async_copy_commit_group<"
               : "tl::async_copy_wait_group<")
       << id->value << ">()";
  } else if (op->op.same_as(builtin::ptx_commit_group())) {
    need_async_copy_h_ = true;
    os << "tl::cp_async_commit()";
  } else if (op->op.same_as(builtin::ptx_wait_group())) {
    int n = Downcast<IntImm>(op->args[0])->value;
    need_async_copy_h_ = true;
    os << "tl::cp_async_wait<" << n << ">()";
  } else if (op->op.same_as(builtin::ptx_cp_async_barrier())) {
    need_cast_smem_ptr_to_int_ = true;
    int barrier_id = Downcast<IntImm>(op->args[0])->value;
    ICHECK(barrier_id < barrier_count_);
    std::string barrier =
        barrier_name_ + "[" + std::to_string(barrier_id) + "]";
    this->stream << PrintCpAsyncBarrierAsm(barrier);
  } else if (op->op.same_as(builtin::ptx_init_barrier_thread_count())) {
    ICHECK(op->args.size() == 2U || op->args.size() == 3U);
    std::string barrier = this->PrintExpr(op->args[0]);
    std::string thread_count = this->PrintExpr(op->args[1]);
    std::string phase = op->args.size() == 3U ? PrintExpr(op->args[2]) : "0";
    need_mp31_tme_h_ = true;
    this->stream << "if (tl::tl_shuffle_elect<0>()) {\n"
                 << "  tl::tme_barrier_init_arrival(" << barrier << ", (("
                 << thread_count << " + 31) / 32), " << phase << ");\n"
                 << "}\n";
  } else if (op->op.same_as(builtin::ptx_arrive_barrier())) {
    ICHECK_EQ(op->args.size(), 1U);
    need_mp31_tme_h_ = true;
    this->stream << "tl::tme_barrier_arrive(" << this->PrintExpr(op->args[0])
                 << ");\n";
  } else if (op->op.same_as(builtin::ptx_arrive_barrier_expect_tx())) {
    ICHECK_EQ(op->args.size(), 2U);
    std::string barrier = this->PrintExpr(op->args[0]);
    std::string byte_count = this->PrintExpr(op->args[1]);
    need_mp31_tme_h_ = true;
    this->stream << "tl::tme_barrier_add_trans(" << barrier << ", "
                 << byte_count << ");\ntl::tme_barrier_arrive(" << barrier
                 << ");\n";
  } else if (op->op.same_as(builtin::ptx_wait_barrier())) {
    ICHECK_EQ(op->args.size(), 2U);
    need_mp31_tme_h_ = true;
    this->stream << "tl::tme_barrier_wait(" << this->PrintExpr(op->args[0])
                 << ", " << this->PrintExpr(op->args[1]) << ");\n";
  } else if (op->op.same_as(builtin::create_barriers())) {
    ICHECK_EQ(barrier_count_, -1);
    barrier_count_ = Downcast<IntImm>(op->args[0])->value;
    ICHECK_LE(barrier_count_, 63)
        << "MP31 hardware barrier allocation exceeds IDs [1, 63]: "
        << barrier_count_;
    need_mp31_tme_h_ = true;
    this->stream << "tl::tme_barrier_record(" << barrier_count_ << ");\n";
  } else if (op->op.same_as(tl::mbarrier_expect_tx())) {
    ICHECK_EQ(op->args.size(), 2U);
    need_mp31_tme_h_ = true;
    this->stream << "tl::tme_barrier_add_trans(" << this->PrintExpr(op->args[0])
                 << ", " << this->PrintExpr(op->args[1]) << ");\n";
  } else if (op->op.same_as(tl::mbarrier_wait_parity())) {
    ICHECK_EQ(op->args.size(), 2U);
    need_mp31_tme_h_ = true;
    this->stream << "tl::tme_barrier_wait(" << this->PrintExpr(op->args[0])
                 << ", " << this->PrintExpr(op->args[1]) << ");\n";
  } else if (op->op.same_as(tl::ptx_fence_barrier_init())) {
    // MP31 barrier initialization is ordered by the generated barrier record
    // and the producer/consumer synchronization; MTCC has no separate fence
    // C API for this operation.
  } else if (op->op.same_as(builtin::ptx_ldg32())) {
    /*
    asm volatile (
        "{.reg .pred p;\n"
        " setp.ne.b32 p, %2, 0;\n"
        // " @p ld.global.nc.f32 %0, [%1];}\n"t
        " @p ld.global.nc.L2::128B.f32 %0, [%1];}\n"
        : "=f"(reg)
        : "l"(addr), "r"((int)guard)
    );
    */

    // get local
    std::string reg = this->PrintExpr(op->args[0]);
    // get guard
    std::string guard = this->PrintExpr(op->args[1]);
    const BufferLoadNode *addr_buffer = op->args[2].as<BufferLoadNode>();
    std::string global_addr = this->PrintExpr(addr_buffer->indices[0]);
    std::string global_buffer = this->PrintExpr(addr_buffer->buffer->data);
    std::string local_addr = this->PrintExpr(op->args[3]);
    this->stream << "asm volatile (\n";
    this->stream << "\"{.reg .pred p;\\n\"\n";
    this->stream << "\" setp.ne.b32 p, %2, 0;\\n\"\n";
    this->stream << "\" @!p mov.b32 %0, 0;\\n\"\n";
    this->stream << "\" @p ld.global.nc.f32 %0, [%1];}\\n\"\n";
    // stream << "\" @p ld.global.nc.L2::128B.f32 %0, [%1];}\\n\"\n" ;
    stream << ": \"=f\"(" << reg << "[" << local_addr << "]"
           << ")\n";
    stream << ": \"l\"((void*)(" << global_buffer << "+" << global_addr
           << ")), \"r\"((int)" << guard << ")\n";
    stream << ");\n";
  } else if (op->op.same_as(tl::musa::lsu_ld_cache_hint()) ||
             op->op.same_as(tl::musa::lsu_ld_volatile_cache_hint()) ||
             op->op.same_as(tl::musa::lsu_st_cache_hint())) {
    const bool store = op->op.same_as(tl::musa::lsu_st_cache_hint());
    const size_t hint_offset = store ? 2 : 1;
    const bool predicated = store && op->args.size() == 7;
    ICHECK_EQ(op->args.size(), hint_offset + 4 + int(predicated));
    ICHECK(op->args[0].dtype().is_handle())
        << "LSU buffer accesses must be lowered before MUSA codegen";
    need_mp31_builtin_h_ = true;
    const int maxima[] = {5, 3, 1, 1};
    os << (store ? (predicated ? "tl::lsu_st_cache_hint_conditional<"
                               : "tl::lsu_st_cache_hint<")
                 : "tl::lsu_ld_cache_hint<");
    for (size_t i = 0; i < 4; ++i) {
      const auto *hint = op->args[hint_offset + i].as<IntImmNode>();
      ICHECK(hint && hint->value >= 0 && hint->value <= maxima[i]);
      if (i)
        os << ", ";
      os << hint->value;
    }
    if (!store)
      os << ", " << (op->op.same_as(tl::musa::lsu_ld_volatile_cache_hint())
                         ? "true" : "false");
    DataType dtype = store ? op->args[1].dtype() : op->dtype;
    os << ">((";
    if (!store)
      os << "const ";
    PrintType(dtype, os);
    os << "*)(" << PrintExpr(op->args[0]) << ")";
    if (store)
      os << ", " << PrintExpr(op->args[1]);
    if (predicated)
      os << ", " << PrintExpr(op->args[6]);
    os << ")";
  } else if (op->op.same_as(Op::Get("tl.musa.get_rank")) ||
             op->op.same_as(Op::Get("tl.musa.wait_eq"))) {
    need_distributed_h_ = true;
    os << (op->op.same_as(Op::Get("tl.musa.get_rank")) ? "tl::get_rank(" : "tl::wait_eq(");
    for (size_t i = 0; i < op->args.size(); ++i) {
      if (i != 0) os << ", ";
      PrintExpr(op->args[i], os);
    }
    os << ")";
  } else if (op->op.same_as(Op::Get("tl.musa.ldg128_peer")) ||
             op->op.same_as(Op::Get("tl.musa.stg128_peer")) ||
             op->op.same_as(Op::Get("tl.musa.peer_release_fence")) ||
             op->op.same_as(Op::Get("tl.musa.peer_warp_reduce128"))) {
    need_mp31_distributed_h_ = true;
    if (op->op.same_as(Op::Get("tl.musa.peer_warp_reduce128"))) {
      const auto *code = op->args[2].as<IntImmNode>();
      ICHECK(code && code->value >= 0 && code->value <= 2);
      static const char *types[] = {"half, 8", "mt_bfloat16, 8", "float, 4"};
      os << "tl::peer_warp_reduce128<" << types[code->value] << ">(";
      PrintExpr(op->args[0], os);
      os << ", reinterpret_cast<float *>(";
      PrintExpr(op->args[1], os);
      os << "))";
    } else {
      // These calls consume/produce one packed value. CodeGenC's generic
      // extern path scalarizes vector results and would issue four loads.
      const char *name = op->op.same_as(Op::Get("tl.musa.ldg128_peer"))
                             ? "tl::load_global_128_peer"
                         : op->op.same_as(Op::Get("tl.musa.stg128_peer"))
                             ? "tl::store_global_128_peer"
                             : "tl::peer_release_fence";
      os << name << "(";
      for (size_t i = 0; i < op->args.size(); ++i) {
        if (i != 0) os << ", ";
        PrintExpr(op->args[i], os);
      }
      os << ")";
    }
  } else if (op->op.same_as(tl::ldg32()) || op->op.same_as(tl::ldg64()) ||
             op->op.same_as(tl::ldg128()) || op->op.same_as(tl::ldg256())) {
    need_ldg_stg_h_ = true;
    ICHECK(op->args.size() == 1U || op->args.size() == 2U)
        << "T.ldg expects a pointer and an optional predicate.";

    int bits = 256;
    if (op->op.same_as(tl::ldg32())) {
      bits = 32;
    } else if (op->op.same_as(tl::ldg64())) {
      bits = 64;
    } else if (op->op.same_as(tl::ldg128())) {
      bits = 128;
    }
    os << "tl::load_global_" << bits;
    if (op->args.size() == 2U) {
      os << "_conditional";
    }
    os << "(";
    this->PrintExpr(op->args[0], os);
    if (op->args.size() == 2U) {
      os << ", ";
      this->PrintExpr(op->args[1], os);
    }
    os << ")";
  } else if (op->op.same_as(tl::stg32()) || op->op.same_as(tl::stg64()) ||
             op->op.same_as(tl::stg128()) || op->op.same_as(tl::stg256())) {
    need_ldg_stg_h_ = true;
    ICHECK(op->args.size() == 2U || op->args.size() == 3U)
        << "T.stg expects a pointer, a value, and an optional predicate.";

    int bits = 256;
    if (op->op.same_as(tl::stg32())) {
      bits = 32;
    } else if (op->op.same_as(tl::stg64())) {
      bits = 64;
    } else if (op->op.same_as(tl::stg128())) {
      bits = 128;
    }
    os << "tl::store_global_" << bits;
    if (op->args.size() == 3U) {
      os << "_conditional";
    }
    os << "(";
    this->PrintExpr(op->args[0], os);
    os << ", ";
    this->PrintExpr(op->args[1], os);
    if (op->args.size() == 3U) {
      os << ", ";
      this->PrintExpr(op->args[2], os);
    }
    os << ")";
  } else if (op->op.same_as(builtin::reinterpret())) {
    DataType tgt_dtype = op->dtype;
    DataType src_dtype = op->args[0]->dtype;
    PrimExpr value = op->args[0];

    auto print_value_bit_cast = [&]() {
      // Do not cache the source expression with SSAGetID: loads and opaque
      // calls must execute at each original site, including lazy branches.
      need_bit_cast_h_ = true;
      os << "tl::bit_cast<";
      PrintType(tgt_dtype, os);
      os << ">(";
      PrintExpr(value, os);
      os << ")";
    };

    // Handle float4_e2m1fn reinterpret.
    if (!src_dtype.is_float4_e2m1fn() && !tgt_dtype.is_float4_e2m1fn()) {
      ICHECK_EQ(tgt_dtype.bits() * tgt_dtype.lanes(),
                src_dtype.bits() * src_dtype.lanes())
          << "reinterpret requires the same total bit width";
      print_value_bit_cast();
      return;
    }
    if (src_dtype == tgt_dtype || tgt_dtype.lanes() * tgt_dtype.bits() ==
                                      src_dtype.lanes() * src_dtype.bits()) {
      print_value_bit_cast();
      return;
    }
    ICHECK_EQ(tgt_dtype.lanes(), src_dtype.lanes())
        << "E2M1 float4 reinterpret expects source and target to have the same "
           "number of lanes. "
        << "Source dtype: " << src_dtype << ", Target dtype: " << tgt_dtype;
    ICHECK_EQ(tgt_dtype.bytes(), src_dtype.bytes())
        << "E2M1 float4 reinterpret expects source and target to have the same "
           "number of bytes. "
        << "Source dtype: " << src_dtype << ", Target dtype: " << tgt_dtype;

    int lanes = tgt_dtype.lanes();

    int ssa_scope = BeginScope();
    if (lanes == 1) {
      // The case of lane=1 is same as the normal reinterpret,
      // except that we allow the src and dst dtype to have different number of
      // bits.
      print_value_bit_cast();
    } else if (lanes == 2) {
      if (tgt_dtype.is_float4_e2m1fn()) {
        // We view the source as an uint16, and then extract bits of two fp4
        // numbers, and finally reinterpret the result as fp4x2.
        value = Call(DataType::UInt(16), builtin::reinterpret(), {value});
        Var temp_var("temp_var", DataType::UInt(16));
        value =
            Let(temp_var, value,
                Cast(DataType::UInt(8),
                     (temp_var & IntImm(DataType::UInt(16), 0xF)) |
                         ((temp_var >> 4) & IntImm(DataType::UInt(16), 0xF0))));
      } else {
        value = Cast(DataType::UInt(16),
                     Call(DataType::UInt(8), builtin::reinterpret(), {value}));
        Var temp_var("temp_var", DataType::UInt(16));
        value = Let(temp_var, value,
                    (temp_var & IntImm(DataType::UInt(16), 0xF)) |
                        ((temp_var & IntImm(DataType::UInt(16), 0xF0)) << 4));
      }
      os << PrintExpr(Call(tgt_dtype, builtin::reinterpret(), {value}));
    } else if (lanes == 4) {
      if (tgt_dtype.is_float4_e2m1fn()) {
        // We view the source as an uint32, and then extract bits of four fp4
        // numbers, and finally reinterpret the result as fp4x4.
        value = Call(DataType::UInt(32), builtin::reinterpret(), {value});
        Var temp_var("temp_var", DataType::UInt(32));
        value = Let(
            temp_var, value,
            Cast(DataType::UInt(16),
                 (temp_var & IntImm(DataType::UInt(32), 0xF)) |
                     ((temp_var >> 4) & IntImm(DataType::UInt(32), 0xF0)) |
                     ((temp_var >> 8) & IntImm(DataType::UInt(32), 0xF00)) |
                     ((temp_var >> 12) & IntImm(DataType::UInt(32), 0xF000))));
      } else {
        value = Cast(DataType::UInt(32),
                     Call(DataType::UInt(16), builtin::reinterpret(), {value}));
        Var temp_var("temp_var", DataType::UInt(32));
        value =
            Let(temp_var, value,
                (temp_var & IntImm(DataType::UInt(32), 0xF)) |
                    ((temp_var & IntImm(DataType::UInt(32), 0xF0)) << 4) |
                    ((temp_var & IntImm(DataType::UInt(32), 0xF00)) << 8) |
                    ((temp_var & IntImm(DataType::UInt(32), 0xF000)) << 12));
      }
      os << PrintExpr(Call(tgt_dtype, builtin::reinterpret(), {value}));
    } else {
      TVM_FFI_THROW(InternalError)
          << "Invalid number of lanes for float4_e2m1fn reinterpret: " << lanes;
    }
    EndScope(ssa_scope);
  } else if (op->op.same_as(Op::Get("tl.musa.clamp"))) {
    ICHECK_EQ(op->args.size(), 3U);
    ffi::Array<PrimExpr> args;
    for (PrimExpr arg : op->args) {
      ICHECK(arg.dtype() == op->dtype)
          << "MUSA clamp operands must have matching types";
      if (!op->dtype.is_scalar() && SideEffect(arg) > CallEffectKind::kPure) {
        arg = ClampArgumentBinder()(arg);
        // Vector extern emission caches printed arguments. Distinct effectful
        // expressions must each execute once, even when they print identically.
        Var value("clamp_arg", arg.dtype());
        arg = Let(value, arg, value);
      }
      args.push_back(arg);
    }
    PrintCallExtern(GetType(ffi::GetRef<PrimExpr>(op)), "tl::clamp", args,
                    false, os);
  } else if (op->op.same_as(Op::Get("tl.get_lane_idx"))) {
    ICHECK_LE(op->args.size(), 1U)
        << "tl.get_lane_idx expects at most one argument <warp_size>.";
    os << "tl::get_lane_idx(";
    if (!op->args.empty()) {
      os << PrintExpr(op->args[0]);
    }
    os << ")";
  } else if (op->op.same_as(Op::Get("tl.get_warp_idx_sync"))) {
    ICHECK_LE(op->args.size(), 1U)
        << "tl.get_warp_idx_sync expects at most one argument <warp_size>.";
    os << "tl::get_warp_idx_sync(";
    if (!op->args.empty()) {
      os << PrintExpr(op->args[0]);
    }
    os << ")";
  } else if (op->op.same_as(Op::Get("tl.get_warp_idx"))) {
    ICHECK_LE(op->args.size(), 1U)
        << "tl.get_warp_idx expects at most one argument <warp_size>.";
    os << "tl::get_warp_idx(";
    if (!op->args.empty()) {
      os << PrintExpr(op->args[0]);
    }
    os << ")";
  } else if (op->op.same_as(Op::Get("tl.get_warp_group_idx"))) {
    ICHECK_LE(op->args.size(), 2U)
        << "tl.get_warp_group_idx expects <warp_size, warps_per_group>.";
    os << "tl::get_warp_group_idx(";
    for (size_t i = 0; i < op->args.size(); ++i) {
      if (i != 0) {
        os << ", ";
      }
      os << PrintExpr(op->args[i]);
    }
    os << ")";
  } else if (op->op.same_as(Op::Get("tl.tl_shuffle_elect"))) {
    ICHECK_EQ(op->args.size(), 1U)
        << "tl.shuffle_elect expects one argument <thread_extent>.";
    const auto *thread_extent = op->args[0].as<IntImmNode>();
    ICHECK(thread_extent)
        << "tl.shuffle_elect expects a compile-time constant thread_extent.";
    os << "tl::tl_shuffle_elect<" << thread_extent->value << ">()";
  } else if (op->op.same_as(tl::atomic_add_elem_op())) {
    need_atomic_h_ = true;
    os << "tl::AtomicAdd(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_add_ret_elem_op())) {
    need_atomic_h_ = true;
    os << "tl::AtomicAddRet(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_addx2_elem_op())) {
    need_atomic_h_ = true;
    os << "tl::AtomicAddx2(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_addx2_ret_elem_op())) {
    need_atomic_h_ = true;
    os << "tl::AtomicAddx2Ret(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_addx4_elem_op())) {
    need_atomic_h_ = true;
    os << "tl::AtomicAddx4(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_addx4_ret_elem_op())) {
    need_atomic_h_ = true;
    os << "tl::AtomicAddx4Ret(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_max_elem_op())) {
    need_atomic_h_ = true;
    os << "tl::AtomicMax(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_max_ret_elem_op())) {
    need_atomic_h_ = true;
    os << "tl::AtomicMaxRet(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_min_elem_op())) {
    need_atomic_h_ = true;
    os << "tl::AtomicMin(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_min_ret_elem_op())) {
    need_atomic_h_ = true;
    os << "tl::AtomicMinRet(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_load_elem_op())) {
    need_atomic_h_ = true;
    ICHECK_EQ(op->args.size(), 2U);
    os << "tl::AtomicLoad(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::atomic_store_elem_op())) {
    need_atomic_h_ = true;
    ICHECK_EQ(op->args.size(), 3U);
    os << "tl::AtomicStore(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ", " << PrintExpr(op->args[2]) << ")";
  } else if (op->op.same_as(Op::Get("tl.musa.atomic_and_elem_op")) ||
             op->op.same_as(Op::Get("tl.musa.atomic_or_elem_op")) ||
             op->op.same_as(Op::Get("tl.musa.atomic_xor_elem_op")) ||
             op->op.same_as(Op::Get("tl.musa.atomic_inc_elem_op")) ||
             op->op.same_as(Op::Get("tl.musa.atomic_dec_elem_op"))) {
    need_atomic_h_ = true;
    ICHECK_EQ(op->args.size(), 3U);
    const std::string name = Downcast<Op>(op->op)->name;
    const char *function = name == "tl.musa.atomic_and_elem_op"   ? "AtomicAnd"
                           : name == "tl.musa.atomic_or_elem_op"  ? "AtomicOr"
                           : name == "tl.musa.atomic_xor_elem_op" ? "AtomicXor"
                           : name == "tl.musa.atomic_inc_elem_op" ? "AtomicInc"
                                                                  : "AtomicDec";
    const DataType dtype = op->args[1].dtype();
    const bool wrap = name == "tl.musa.atomic_inc_elem_op" ||
                      name == "tl.musa.atomic_dec_elem_op";
    ICHECK(dtype.lanes() == 1 && (dtype.is_int() || dtype.is_uint()) &&
           (dtype.bits() == 32 || (!wrap && dtype.bits() == 64)))
        << "MUSA " << function << " requires scalar "
        << (wrap ? "int32/uint32" : "32-bit or 64-bit integer") << " values";
    os << "tl::" << function << "(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ", " << PrintExpr(op->args[2]) << ")";
  } else if (op->op.same_as(tl::atomic_or_elem_op())) {
    need_atomic_h_ = true;
    os << "tl::AtomicOr(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::warp_reduce_sum())) {
    need_reduce_h_ = true;
    os << "tl::warp_reduce_sum(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_max())) {
    need_reduce_h_ = true;
    os << "tl::warp_reduce_max(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_min())) {
    need_reduce_h_ = true;
    os << "tl::warp_reduce_min(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_bitand())) {
    need_reduce_h_ = true;
    os << "tl::warp_reduce_bitand(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_bitor())) {
    need_reduce_h_ = true;
    os << "tl::warp_reduce_bitor(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::__exp()) || op->op.same_as(tl::__exp10()) ||
             op->op.same_as(tl::__log()) || op->op.same_as(tl::__log2()) ||
             op->op.same_as(tl::__log10()) || op->op.same_as(tl::__tan()) ||
             op->op.same_as(tl::__cos()) || op->op.same_as(tl::__sin())) {
    ICHECK_EQ(op->args.size(), 1U);
    std::string name;
    if (op->op.same_as(tl::__exp())) {
      name = "exp";
    } else if (op->op.same_as(tl::__exp10())) {
      name = "exp10";
    } else if (op->op.same_as(tl::__log())) {
      name = "log";
    } else if (op->op.same_as(tl::__log2())) {
      name = "log2";
    } else if (op->op.same_as(tl::__log10())) {
      name = "log10";
    } else if (op->op.same_as(tl::__tan())) {
      name = "tan";
    } else if (op->op.same_as(tl::__cos())) {
      name = "cos";
    } else {
      name = "sin";
    }
    const std::string func_name = MUSAFastMath()(op->dtype, name);
    ICHECK(!func_name.empty())
        << "MUSA fast math " << name << " does not support dtype " << op->dtype;
    need_math_h_ = true;
    os << func_name << "(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::fast_rcp())) {
    ICHECK_EQ(op->args.size(), 1U);
    ICHECK(op->dtype.is_float() && op->dtype.bits() == 32 &&
           op->dtype.lanes() == 1)
        << "tl.fast_rcp currently supports scalar float32 only";
    need_math_h_ = true;
    os << "tl::fast_rcp(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::syncthreads_count()) ||
             op->op.same_as(tl::syncthreads_and()) ||
             op->op.same_as(tl::syncthreads_or())) {
    ICHECK_EQ(op->args.size(), 1U);
    const DataType predicate_dtype = op->args[0].dtype();
    ICHECK(predicate_dtype.is_scalar() &&
           (predicate_dtype.is_int() || predicate_dtype.is_uint() ||
            predicate_dtype.is_bool()))
        << "MUSA block predicate synchronization requires a scalar integer "
           "or boolean predicate";
    need_builtin_h_ = true;
    const char *name = "syncthreads_count";
    if (op->op.same_as(tl::syncthreads_and())) {
      name = "syncthreads_and";
    } else if (op->op.same_as(tl::syncthreads_or())) {
      name = "syncthreads_or";
    }
    // Normalize before converting to the SDK's int parameter, so a nonzero
    // 64-bit predicate with zero low bits cannot be truncated to false.
    os << "tl::" << name << "((" << PrintExpr(op->args[0]) << ") != 0)";
  } else if (op->op.same_as(tl::musa::ffs())) {
    ICHECK_EQ(op->args.size(), 1U) << "T.__ffs expects one argument";
    const DataType dtype = op->args[0].dtype();
    ICHECK(dtype.is_scalar() && (dtype.is_int() || dtype.is_uint()) &&
           (dtype.bits() == 32 || dtype.bits() == 64))
        << "MUSA T.__ffs requires a scalar 32-bit or 64-bit integer, got "
        << dtype;
    need_builtin_h_ = true;
    const bool wide = dtype.bits() == 64;
    // The SDK takes signed integers; preserve the input width/bit pattern,
    // including the sign bit of unsigned values, instead of widening to 64.
    os << "tl::" << (wide ? "ffsll" : "ffs") << "(static_cast<"
       << (wide ? "long long" : "int") << ">(" << PrintExpr(op->args[0])
       << "))";
  } else if (op->op.same_as(tl::any_sync()) || op->op.same_as(tl::all_sync()) ||
             op->op.same_as(tl::ballot_sync()) ||
             op->op.same_as(tl::ballot())) {
    const bool full_ballot = op->op.same_as(tl::ballot());
    ICHECK_EQ(op->args.size(), full_ballot ? 1U : 2U);
    for (const auto &arg : op->args) {
      const DataType dtype = arg.dtype();
      ICHECK(dtype.is_scalar() &&
             (dtype.is_int() || dtype.is_uint() || dtype.is_bool()))
          << "MUSA warp votes require scalar integer or boolean mask and "
             "predicate arguments";
    }
    need_builtin_h_ = true;
    const char *name = "any_sync";
    if (op->op.same_as(tl::all_sync())) {
      name = "all_sync";
    } else if (op->op.same_as(tl::ballot_sync()) || full_ballot) {
      name = "ballot_sync";
    }
    // Normalize the predicate before the SDK int conversion, as for block
    // predicate synchronization. The SDK mask is an unsigned 32-bit value.
    os << "tl::" << name << "(";
    if (full_ballot) {
      os << "0xffffffffu";
    } else {
      os << "static_cast<unsigned int>(" << PrintExpr(op->args[0]) << ")";
    }
    os << ", (" << PrintExpr(op->args[full_ballot ? 0 : 1]) << ") != 0)";
  } else if (op->op.same_as(tl::match_any_sync()) ||
             op->op.same_as(tl::match_all_sync())) {
    ICHECK_EQ(op->args.size(), 2U) << "MUSA warp match expects <mask, value>";
    const DataType dtype = op->args[1].dtype();
    ICHECK(dtype.is_scalar() &&
           (dtype.is_int() || dtype.is_uint() || dtype.is_float()) &&
           (dtype.bits() == 32 || dtype.bits() == 64))
        << "MUSA warp match requires a scalar 32-bit or 64-bit integer or "
           "floating-point value, got "
        << dtype;
    const DataType mask_dtype = op->args[0].dtype();
    ICHECK(mask_dtype.is_scalar() &&
           (mask_dtype.is_int() || mask_dtype.is_uint()))
        << "MUSA warp match mask must be a scalar integer";
    need_builtin_h_ = true;
    const char *name = op->op.same_as(tl::match_any_sync()) ? "match_any_sync"
                                                            : "match_all_sync";
    os << "tl::" << name << "<";
    PrintType(dtype, os);
    os << ">(static_cast<unsigned int>(" << PrintExpr(op->args[0]) << "), "
       << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::activemask())) {
    ICHECK(op->args.empty()) << "tl.activemask takes no arguments";
    need_builtin_h_ = true;
    os << "tl::activemask()";
  } else if (op->op.same_as(tl::shfl_sync()) ||
             op->op.same_as(tl::shfl_up_sync()) ||
             op->op.same_as(tl::shfl_down_sync()) ||
             op->op.same_as(tl::shfl_xor_sync())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "MUSA shuffle expects <mask, value, lane/delta, width>";
    const DataType dtype = op->args[1].dtype();
    ICHECK(dtype.is_scalar() &&
           (((dtype.is_int() || dtype.is_uint()) &&
             (dtype.bits() == 1 || dtype.bits() == 8 || dtype.bits() == 16 ||
              dtype.bits() == 32 || dtype.bits() == 64)) ||
            dtype.is_bool() || dtype.is_float16() || dtype.is_bfloat16() ||
            (dtype.is_float() && (dtype.bits() == 32 || dtype.bits() == 64))))
        << "MUSA shuffle requires a supported scalar integer, boolean, "
           "float16, bfloat16, float32 or float64 value, got "
        << dtype;
    ICHECK_EQ(op->dtype, dtype);
    for (int i : {0, 2, 3}) {
      const DataType arg_dtype = op->args[i].dtype();
      ICHECK(arg_dtype.is_scalar() &&
             (arg_dtype.is_int() || arg_dtype.is_uint()))
          << "MUSA shuffle mask, lane/delta and width must be scalar integers";
    }
    if (const auto *width = op->args[3].as<IntImmNode>()) {
      ICHECK(width->value > 0 && width->value <= 128 &&
             (width->value & (width->value - 1)) == 0)
          << "MUSA shuffle width must be a power of two up to the native warp "
             "size (at most 128)";
    }
    need_builtin_h_ = true;
    const char *name = "shfl_sync";
    bool unsigned_delta = false;
    if (op->op.same_as(tl::shfl_up_sync())) {
      name = "shfl_up_sync";
      unsigned_delta = true;
    } else if (op->op.same_as(tl::shfl_down_sync())) {
      name = "shfl_down_sync";
      unsigned_delta = true;
    } else if (op->op.same_as(tl::shfl_xor_sync())) {
      name = "shfl_xor_sync";
    }
    os << "tl::" << name << "<";
    PrintType(dtype, os);
    os << ">(static_cast<unsigned int>(" << PrintExpr(op->args[0]) << "), "
       << PrintExpr(op->args[1]) << ", static_cast<"
       << (unsigned_delta ? "unsigned int" : "int") << ">("
       << PrintExpr(op->args[2]) << "), static_cast<int>("
       << PrintExpr(op->args[3]) << "))";
  } else if (op->op.same_as(tl::sync_warp())) {
    ICHECK_LE(op->args.size(), 1U);
    need_builtin_h_ = true;
    os << "tl::sync_warp(";
    if (!op->args.empty()) {
      os << PrintExpr(op->args[0]);
    }
    os << ")";
  } else if (op->op.same_as(builtin::thread_return())) {
    os << "return";
  } else {
    CodeGenC::VisitExpr_(op, os);
  }
}

void CodeGenMUSA::VisitStmt_(const AttrStmtNode *op) {
  if (op->attr_key == tirx::attr::pragma_import_c) {
    const auto *source = op->value.as<StringImmNode>();
    ICHECK(source != nullptr) << "pragma_import_c expects a string-valued source";
    // Separate raw source from following declarations, including line splices.
    imported_source_ += source->value + "\n\n";
    PrintStmt(op->body);
    return;
  }
  if (op->attr_key == tl::attr::kLexicalAllocScope) {
    PrintIndent();
    stream << "{\n";
    int scope = BeginScope();
    PrintStmt(op->body);
    EndScope(scope);
    PrintIndent();
    stream << "}\n";
    return;
  }
  if (op->attr_key == "musa.rng_scope") {
    const std::string outer_state = random_state_;
    VisitStmt(op->body);
    random_state_ = outer_state;
    return;
  }
  if (op->attr_key == "pragma_unroll_factor") {
    const auto *factor = op->value.as<IntImmNode>();
    const auto *loop_var = op->node.as<VarNode>();
    ICHECK(factor && !op->value.dtype().is_bool() && factor->value > 0)
        << "MUSA pragma_unroll_factor must be a positive integer constant";
    ICHECK(loop_var)
        << "MUSA pragma_unroll_factor must annotate a loop variable";
    std::optional<int64_t> previous;
    if (auto it = unroll_factors_.find(loop_var); it != unroll_factors_.end()) {
      previous = it->second;
    }
    unroll_factors_[loop_var] = factor->value;
    VisitStmt(op->body);
    // A hint belongs to its attribute scope, not to subsequent loops/functions.
    if (previous.has_value()) {
      unroll_factors_[loop_var] = previous.value();
    } else {
      unroll_factors_.erase(loop_var);
    }
    return;
  }
  if (op->attr_key == s_tir::attr::fragment_shape) {
    const VarNode *buffer = op->node.as<VarNode>();
    const StringImmNode *shape_str = op->value.as<StringImmNode>();
    fragment_shapes[buffer] = shape_str->value;
  } else if (op->attr_key == s_tir::attr::fragment_layout) {
    const VarNode *buffer = op->node.as<VarNode>();
    const StringImmNode *layout_str = op->value.as<StringImmNode>();
    fragment_layouts[buffer] = layout_str->value;
  } else if (op->attr_key == s_tir::attr::async_commit_queue_scope) {
    const IntImmNode *queue_id = op->value.as<IntImmNode>();
    ICHECK(queue_id && queue_id->value == 0)
        << "For MUSA, the index of an async queue must be 0.";
    this->VisitStmt(op->body);
    auto commit_group = Call(DataType::Void(), builtin::ptx_commit_group(), {});
    this->VisitExpr(commit_group, this->stream);
    return;
  } else if (op->attr_key == s_tir::attr::async_wait_queue_scope) {
    auto wait_attrs = GetAsyncWaitAttributes(op);
    auto queue_id = wait_attrs.first.as<IntImmNode>();
    ICHECK(queue_id && queue_id->value == 0)
        << "For MUSA, the index of an async queue must be 0.";
    auto wait_cnt = wait_attrs.second;
    auto wait_group =
        Call(DataType::Void(), builtin::ptx_wait_group(), {wait_cnt});
    this->VisitExpr(wait_group, this->stream);
    auto inner = op->body.as<AttrStmtNode>();
    ICHECK(inner);
    this->VisitStmt(inner->body);
    return;
  } else if (op->attr_key == "threadblock_swizzle_pattern") {
    const auto *call = op->value.as<CallNode>();
    ICHECK(call && call->op.same_as(tirx::builtin::tvm_tuple()) &&
           call->args.size() >= 2)
        << "threadblock_swizzle_pattern expects tvm_tuple(device_func, "
           "panel_size)";
    const auto *name_node = call->args[0].as<StringImmNode>();
    const auto *size_node = call->args[1].as<IntImmNode>();
    ICHECK(name_node && size_node && size_node->value > 0)
        << "threadblock_swizzle_pattern expects a function name and positive "
           "panel size";
    ICHECK(name_node->value == "rasterization2DRow" ||
           name_node->value == "rasterization2DColumn")
        << "Unsupported MUSA threadblock swizzle function: "
        << name_node->value;
    need_threadblock_swizzle_h_ = true;
    PrintIndent();
    stream << "const dim3 blockIdx = tl::" << name_node->value << "<"
           << size_node->value << ">();\n";
    VisitStmt(op->body);
    return;
  }
  CodeGenC::VisitStmt_(op);
}

std::string CodeGenMUSA::GetValueLocalVectorType(DataType dtype) {
  std::ostringstream type;
  type << "tl::local_vector<";
  if (dtype.is_float16()) {
    enable_fp16_ = true;
    type << "tl::local_half_t";
  } else if (dtype.is_bfloat16()) {
    enable_bf16_ = true;
    type << "tl::local_bfloat16_t";
  } else {
    PrintType(dtype.element_of(), type);
  }
  type << ", " << dtype.lanes() << ">";
  return type.str();
}

void CodeGenMUSA::VisitStmt_(const AllocBufferNode *op) {
  ICHECK(op->buffer.defined());
  std::string vid = AllocVarID(op->buffer->data.get());

  this->PrintIndent();
  std::string scope = GetPtrStorageScope(op->buffer->data);
  const VarNode *buffer = op->buffer->data.as<VarNode>();
  DataType dtype = op->buffer->dtype;

  if (value_local_buffers_.count(buffer)) {
    int lanes = Downcast<IntImm>(op->buffer->shape[0])->value;
    stream << GetValueLocalVectorType(dtype.with_lanes(lanes)) << ' ' << vid
           << ";\n";
    RegisterHandleType(buffer, dtype);
    return;
  }

  if (auto it = packed_vector_local_buffers_.find(buffer);
      it != packed_vector_local_buffers_.end()) {
    int lanes = it->second;
    int64_t count = Downcast<IntImm>(op->buffer->shape[0])->value / lanes;
    PrintType(dtype.with_lanes(lanes), stream);
    stream << ' ' << vid << '[' << count << "];\n";
    RegisterHandleType(buffer, dtype.with_lanes(lanes));
    return;
  }

  if (scope.find("wmma.") == 0) {
    if (scope == "wmma.matrix_a" || scope == "wmma.matrix_b") {
      ICHECK(dtype == DataType::Float(16) || dtype == DataType::Int(8) ||
             dtype == DataType::UInt(8) || dtype == DataType::Int(4) ||
             dtype == DataType::UInt(4) || dtype == DataType::Int(1) ||
             dtype == DataType::BFloat(16))
          << "Matrix_a and matrix_b only support half or char or unsigned char "
          << "or uint4 or int4 or int1 type for now";
    } else {
      ICHECK(dtype == DataType::Float(16) || dtype == DataType::Float(32) ||
             dtype == DataType::Int(32))
          << "Accumulator only support half, float and int type for now";
    }
    PrintWmmaScope(scope, dtype, buffer, stream);
  } else {
    PrintStorageScope(scope, stream);
    auto alignment = shared_alignments_.find(std::string(buffer->name_hint));
    if (scope == "shared" && alignment != shared_alignments_.end())
      stream << "__align__(" << alignment->second << ") ";
    PrintType(dtype, stream);
  }

  if (scope == "shared.dyn") {
    stream << ' ' << vid << "[];\n";
  } else {
    size_t constant_size = 1;
    for (const auto &dim : op->buffer->shape) {
      const IntImmNode *dim_imm = dim.as<IntImmNode>();
      ICHECK(dim_imm)
          << "Can only handle constant size stack allocation for now";
      constant_size *= dim_imm->value;
    }
    ICHECK_GT(constant_size, 0)
        << "Can only handle constant size stack allocation for now";

    if (scope.find("wmma.") == 0) {
      constant_size = GetWmmaFragmentSize(scope, buffer, constant_size);
    }
    if ((dtype == DataType::Int(4) || dtype == DataType::UInt(4) ||
         dtype == DataType::Int(1)) &&
        scope == "shared") {
      constant_size = constant_size / (32 / dtype.bits());
    }
    stream << ' ' << vid << '[' << constant_size << ']';
    if (scope == "local.var") {
      ICHECK_EQ(constant_size, 1);
      PrimExpr init = tirx::make_const(dtype, 0);
      auto init_it = op->annotations.find(tl::attr::kLocalVarInit);
      if (init_it != op->annotations.end()) {
        init = Downcast<PrimExpr>((*init_it).second);
        if (!init.dtype().is_void() && init.dtype() != dtype)
          init = tirx::Cast(dtype, init);
      }
      stream << " = {" << PrintExpr(init) << '}';
    }
    stream << ";\n";
  }

  RegisterHandleType(op->buffer->data.get(), dtype);
  if (op->annotations.count(tirx::attr::kVolatile)) {
    MarkVolatile(op->buffer->data.get());
  }
}

void CodeGenMUSA::VisitExpr_(const RampNode *op, std::ostream &os) {
  int lanes = op->dtype.lanes();
  TVM_FFI_CHECK(lanes <= 4 || UsePackedVectorStorage(op->dtype), ValueError)
      << "Unsupported MUSA Ramp dtype: " << op->dtype;
  PrintVecConstructor(op->dtype, os);
  os << "(";
  for (int i = 0; i < lanes; i++) {
    os << "(" << PrintExpr(op->base) << ")"
       << "+(" << PrintExpr(op->stride) << "*" << i << ")";
    if (i != lanes - 1)
      os << ", ";
  }
  os << ")";
}

void CodeGenMUSA::VisitExpr_(const BroadcastNode *op,
                             std::ostream &os) { // NOLINT(*)
  int lanes = op->dtype.lanes();
  if (UsePackedVectorStorage(op->dtype)) {
    std::string value = SSAGetID(PrintExpr(op->value), op->value.dtype());
    PrintVecConstructor(op->dtype, os);
    os << "(";
    for (int i = 0; i < lanes; ++i) {
      if (i != 0)
        os << ", ";
      os << value;
    }
    os << ")";
    return;
  }
  if ((op->dtype.is_int() || op->dtype.is_uint()) && op->dtype.bits() == 8 &&
      lanes == 4) {
    // make_int8x4
    const int64_t *p = as_const_int(op->value);
    if (!p) {
      std::string value = SSAGetID(PrintExpr(op->value), op->value.dtype());
      os << (op->dtype.is_uint() ? "(uint)" : "(int)")
         << "((uint)((uchar)(" << value << ")) * 0x01010101u)";
      return;
    }
    int64_t v = *p & 0xFF;
    v = (v << 24) | (v << 16) | (v << 8) | v;
    if (op->dtype.is_uint()) {
      os << "(uint)" << v;
    } else {
      os << "(int)" << v;
    }
    return;
  }

  if (op->dtype.is_float16()) {
    std::string v = PrintExpr(op->value);
    PrintVecConstructor(op->dtype, os);
    os << '(';
    if (lanes <= 4) {
      for (int i = 0; i < lanes / 2; ++i) {
        if (i != 0)
          os << ", ";
        os << v << ", " << v;
      }
    } else {
      for (int i = 0; i < lanes / 2; ++i) {
        if (i != 0)
          os << ", ";
        os << "__pack_half2(" << v << ", " << v << ")";
      }
    }
    os << ')';
    return;
  }

  if (op->dtype.is_bfloat16()) {
    std::string v = PrintExpr(op->value);
    PrintVecConstructor(op->dtype, os);
    os << '(';
    if (lanes > 4) {
      for (int i = 0; i < lanes / 2; ++i) {
        if (i != 0)
          os << ", ";
        os << "__pack_mt_bfloat162(" << v << ", " << v << ")";
      }
    } else {
      for (int i = 0; i < lanes; ++i) {
        if (i != 0)
          os << ", ";
        os << v;
      }
    }
    os << ')';
    return;
  }

  if (op->dtype.is_float4_e2m1fn() && lanes == 8) {
    const std::string value = SSAGetID(PrintExpr(op->value), op->value.dtype());
    PrintVecConstructor(op->dtype, os);
    os << "(";
    for (int i = 0; i < lanes; ++i) {
      if (i != 0)
        os << ", ";
      os << value;
    }
    os << ")";
    return;
  }

  if (op->dtype.is_float8() || op->dtype.is_float4_e2m1fn()) {
    int lanes = op->dtype.lanes();
    ICHECK(lanes == 1 || lanes == 2 || lanes == 4);
    std::string v = PrintExpr(op->value);
    // Implicit conversion from float back to fp8
    PrintType(op->dtype, os);
    os << "(make_float" << lanes << "(";
    for (int i = 0; i < lanes; ++i) {
      if (i != 0)
        os << ", ";
      os << "static_cast<float>(" << v << ")";
    }
    os << "))";
    return;
  }

  if ((op->dtype.is_int() || op->dtype.is_uint()) && op->dtype.bits() == 4) {
    bool fail = false;
    const int64_t *p = as_const_int(op->value);
    ICHECK(p);
    int64_t v = *p & 0xF;

    if (lanes == 4) {
      v = (v << 12) | (v << 8) | (v << 4) | v;
      if (op->dtype.is_uint()) {
        os << "(uint16_t)" << v;
      } else {
        os << "(int16_t)" << v;
      }
    } else {
      v = (v << 28) | (v << 24) | (v << 20) | (v << 16) | (v << 12) | (v << 8) |
          (v << 4) | v;
      if (lanes == 8) {
        if (op->dtype.is_uint()) {
          os << "(uint)" << v;
        } else {
          os << "(int)" << v;
        }
      } else if (lanes == 16 || lanes == 32) {
        PrintVecConstructor(op->dtype, os);
        os << '(';
        for (int i = 0; i < lanes / 8; ++i) {
          if (i != 0)
            os << ", ";
          if (op->dtype.is_uint()) {
            os << "(uint)" << v;
          } else {
            os << "(int)" << v;
          }
        }
        os << ')';
      } else {
        fail = true;
      }
    }

    if (!fail) {
      return;
    }
  }

  std::string v = PrintExpr(op->value);
  PrintVecConstructor(op->dtype, os);
  os << '(';
  for (int i = 0; i < lanes; ++i) {
    if (i != 0)
      os << ", ";
    os << v;
  }
  os << ')';
}

void CodeGenMUSA::VisitExpr_(const SelectNode *op, std::ostream &os) {
  // Scalar predicates select whole values, including vectors.
  if (op->condition.dtype().is_scalar()) {
    CodeGenC::VisitExpr_(op, os);
    return;
  }

  // Codegen vector condition case by serializing the select op.
  ICHECK(op->false_value->dtype == op->dtype &&
         op->true_value->dtype == op->dtype &&
         op->dtype.lanes() == op->condition.dtype().lanes());

  std::string r_var = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(op->dtype, stream);
  stream << ' ' << r_var << ";\n";
  {
    std::string c_var =
        SSAGetID(PrintExpr(op->condition), op->condition.dtype());
    std::string t_var = SSAGetID(PrintExpr(op->true_value), op->dtype);
    std::string f_var = SSAGetID(PrintExpr(op->false_value), op->dtype);

    // Access predicate storage using its own dtype, not the result dtype.
    int lanes = op->dtype.lanes();

    for (int i = 0; i < lanes; ++i) {
      std::ostringstream item;
      item << "(bool(";
      PrintVecElemLoad(c_var, op->condition.dtype(), i, item);
      item << ")?";
      PrintVecElemLoad(t_var, op->dtype, i, item);
      item << ':';
      PrintVecElemLoad(f_var, op->dtype, i, item);
      item << ')';
      PrintVecElemStore(r_var, op->dtype, i, item.str());
    }
  }
  os << r_var;
}

void CodeGenMUSA::VisitExpr_(const ShuffleNode *op, std::ostream &os) {
  auto integer_vector = [](DataType dtype) {
    return (dtype.is_int() || dtype.is_uint()) && dtype.bits() >= 8 &&
           dtype.lanes() > 1;
  };
  bool packed = UsePackedVectorStorage(op->dtype) || integer_vector(op->dtype);
  for (const auto &value : op->vectors) {
    packed |=
        UsePackedVectorStorage(value.dtype()) || integer_vector(value.dtype());
  }
  if (!packed) {
    CodeGenC::VisitExpr_(op, os);
    return;
  }

  // Evaluate each operand once. SDK aggregates do not support the generic
  // multi-vector Shuffle visitor's operator[], so use logical lane access.
  int scope = BeginScope();
  std::vector<std::string> elements;
  for (const auto &value : op->vectors) {
    std::string source = SSAGetID(PrintExpr(value), value.dtype());
    for (int i = 0; i < value.dtype().lanes(); ++i) {
      std::ostringstream element;
      PrintVecElemLoad(source, value.dtype(), i, element);
      elements.push_back(element.str());
    }
  }
  auto get_element = [&](size_t index) -> const std::string & {
    const auto *lane = op->indices[index].as<IntImmNode>();
    ICHECK(lane && lane->value >= 0 &&
           lane->value < static_cast<int64_t>(elements.size()));
    return elements[lane->value];
  };
  if (op->dtype.is_scalar()) {
    os << get_element(0);
    EndScope(scope);
    return;
  }
  std::string result = name_supply_->FreshName("shuffle_vec");
  PrintIndent();
  PrintType(op->dtype, stream);
  stream << " " << result << "{};\n";
  for (int i = 0; i < op->dtype.lanes(); ++i) {
    if (integer_vector(op->dtype)) {
      // Narrow integers can live in wider words (e.g. uint8x4 in uint).
      // Pack bytes, not numeric constructor arguments or signed shifts.
      need_vector_h_ = true;
      std::ostringstream element;
      PrintType(op->dtype.element_of(), element);
      PrintIndent();
      stream << "tl::vector_set<" << element.str() << ">(" << result << ", "
             << i << ", static_cast<" << element.str() << ">(" << get_element(i)
             << "));\n";
    } else {
      PrintVecElemStore(result, op->dtype, i, get_element(i));
    }
  }
  EndScope(scope);
  os << result;
}

inline void PrintConst(const FloatImmNode *op, std::ostream &os,
                       CodeGenMUSA *p) { // NOLINT(*)
  // Type code is kBFloat
  if (op->dtype.is_bfloat16()) {
    os << "__float2bfloat16_rn(";
    FloatImm const_f32 = FloatImm(DataType::Float(32), op->value);
    PrintConst(const_f32.get(), os, p);
    os << ')';
    return;
  }
  // Type code is kFloat8_e5m2 or kE4M4Float
  if (op->dtype.is_float8() || op->dtype.is_float4_e2m1fn()) {
    p->PrintType(op->dtype, os);
    os << '(' << std::hexfloat << op->value << 'f';
    os << "/*" << std::scientific << op->value << "*/";
    os << ')';
    return;
  }
  // Type code is kFloat
  switch (op->dtype.bits()) {
  case 64: {
    std::ostringstream temp;
    if (std::isinf(op->value)) {
      if (op->value < 0) {
        temp << "-";
      }
      temp << "MUSART_INF";
      p->need_math_constants_h_ = true;
    } else if (std::isnan(op->value)) {
      temp << "MUSART_NAN";
      p->need_math_constants_h_ = true;
    } else {
      temp << std::fixed << std::setprecision(15) << op->value;
    }
    p->MarkConst(temp.str());
    os << temp.str();
    break;
  }
  case 32: {
    std::ostringstream temp;
    if (std::isinf(op->value)) {
      if (op->value < 0) {
        temp << "-";
      }
      temp << "MUSART_INF_F";
      p->need_math_constants_h_ = true;
    } else if (std::isnan(op->value)) {
      temp << "MUSART_NAN_F";
      p->need_math_constants_h_ = true;
    } else {
      temp << std::hexfloat << op->value << 'f';
      temp << "/*" << std::scientific << op->value << "*/";
    }
    p->MarkConst(temp.str());
    os << temp.str();
    break;
  }
  case 16: {
    os << "__float2half_rn" << '(';
    FloatImm const_f32 = FloatImm(DataType::Float(32), op->value);
    PrintConst(const_f32.get(), os, p);
    os << ')';
    break;
  }
  default:
    TVM_FFI_THROW(InternalError)
        << "Bad bit-width for float: " << op->dtype << "\n";
  }
}

void CodeGenMUSA::VisitExpr_(const FloatImmNode *op,
                             std::ostream &os) { // NOLINT(*)
  if (op->dtype.is_tfloat32()) {
    need_mma_h_ = true;
    os << "mtmusa::wmma::__float_to_tf32(";
    FloatImm value(DataType::Float(32), op->value);
    PrintConst(value.get(), os, this);
    os << ')';
    return;
  }
  PrintConst(op, os, this);
}

void CodeGenMUSA::PrintWmmaScope(const std::string &scope, DataType t,
                                 const VarNode *variable, std::ostream &os) {
  std::stringstream type;
  PrintType(t, type);
  ICHECK(fragment_shapes.count(variable))
      << "Cannot find shape of the wmma fragment " << variable->name_hint;
  std::string shape_str = fragment_shapes.at(variable);
  if ((t.is_int() || t.is_uint()) && t.bits() < 8 && t.lanes() == 1) {
    type.str(std::string());
    if (t.is_int()) {
      if (t.bits() == 4) {
        type << "mtmusa::wmma::experimental::precision::s4";
      } else if (t.bits() == 1) {
        type << "mtmusa::wmma::experimental::precision::b1";
      } else {
        TVM_FFI_THROW(InternalError)
            << "Unhandled interger type for wmma fragment!";
      }
    } else if (t.is_uint()) {
      if (t.bits() == 4) {
        type << "mtmusa::wmma::experimental::precision::u4";
      } else {
        TVM_FFI_THROW(InternalError)
            << "Unhandled interger type for wmma fragment!";
      }
    }
  }
  if (scope == "wmma.matrix_a") {
    need_mma_h_ = true;
    std::string layout_str = fragment_layouts[variable];
    ICHECK_NE(layout_str, "") << "Layout must be defined for matrix_a";
    os << "mtmusa::wmma::fragment<mtmusa::wmma::matrix_a, " << shape_str << ", "
       << type.str() << ", mtmusa::wmma::" << layout_str << ">";
  } else if (scope == "wmma.matrix_b") {
    need_mma_h_ = true;
    std::string layout_str = fragment_layouts[variable];
    ICHECK_NE(layout_str, "") << "Layout must be defined for matrix_b";
    os << "mtmusa::wmma::fragment<mtmusa::wmma::matrix_b, " << shape_str << ", "
       << type.str() << ", mtmusa::wmma::" << layout_str << ">";
  } else if (scope == "wmma.accumulator") {
    need_mma_h_ = true;
    os << "mtmusa::wmma::fragment<mtmusa::wmma::accumulator, " << shape_str
       << ", " << type.str() << ">";
  }
}

int32_t CodeGenMUSA::GetWmmaFragmentSize(const std::string &scope,
                                         const VarNode *variable,
                                         int32_t size) {
  ICHECK(fragment_shapes.count(variable))
      << "Cannot find shape of the wmma fragment " << variable->name_hint;
  std::string shape_str = fragment_shapes.at(variable);
  std::pair<int32_t, int32_t> dim = GetWmmaFragmentDimSize(shape_str, scope);
  if (dim.first * dim.second != 0)
    return size / dim.first / dim.second;
  else
    return 0;
}

void CodeGenMUSA::HandleVolatileLoads(const std::string &value,
                                      const BufferLoadNode *op,
                                      std::ostream &os) {
  // Cast away volatile qualifier for fp16 types. That is, only loads and
  // stores are volatile. The loaded objects are not marked as volatile.
  //
  if ((op->dtype.is_float16() || op->dtype.is_bfloat16()) &&
      IsVolatile(op->buffer->data.get())) {
    os << "(";
    PrintType(op->dtype, os);
    os << ")(" << value << ")";
  } else {
    os << value;
  }
}

void CodeGenMUSA::PrintVecElemLoadExpr(DataType t, int i,
                                       const std::string &value,
                                       std::ostream &os) {
  ICHECK_GT(t.lanes(), 1);
  if (UsePackedVectorStorage(t)) {
    if (i == 0) {
      PrintVecConstructor(t, os);
      os << "(";
    } else {
      os << ", ";
    }
    os << value;
    if (i == t.lanes() - 1)
      os << ")";
    return;
  }
  if (t.bits() == 8 && (t.is_int() || t.is_uint())) {
    if (!(t.lanes() == 2 || t.lanes() == 3)) {
      if (i != 0) {
        os << "|";
      }
      os << "((0x000000ff << " << i * 8 << ") & (" << value << " << " << i * 8
         << "))";
      return;
    }
  }

  if (t.is_float16()) {
    if (i == 0) {
      PrintVecConstructor(t, os);
      os << '(';
    }
    if (i == t.lanes() - 1) {
      os << value << ")";
    } else {
      os << value << ",";
    }
    return;
  }

  if (t.is_bfloat16()) {
    if (i == 0) {
      PrintVecConstructor(t, os);
      os << '(';
    }
    if (i == t.lanes() - 1) {
      os << value << ")";
    } else {
      os << value << ",";
    }
    return;
  }

  if (i == 0) {
    PrintVecConstructor(t, os);
    os << "(";
  }
  os << value;
  if (i != t.lanes() - 1) {
    os << ",";
  } else {
    os << ")";
  }
  return;
}

std::string MTCompile(const std::string &code, const Target &target) {
  static std::atomic<uint64_t> counter{0};

  std::filesystem::path base_dir =
      std::filesystem::temp_directory_path() / "tvm";
  if (const char *temporary_path = std::getenv("TILELANG_TMP_DIR")) {
    base_dir = temporary_path;
  } else if (const char *cache_path = std::getenv("TILELANG_CACHE_DIR")) {
    base_dir = std::filesystem::path(cache_path) / "tmp";
  }
  std::error_code dir_err;
  std::filesystem::create_directories(base_dir, dir_err);
  ICHECK(!dir_err) << "MTCompile: cannot create cache directory "
                   << base_dir.string() << ": " << dir_err.message();

  std::ostringstream name;
  name << "musa_kernel_" << support::GetProcessId() << "_"
       << counter.fetch_add(1);

  const std::string source_path = (base_dir / (name.str() + ".mu")).string();
  const std::string output_path = (base_dir / (name.str() + ".mubin")).string();

  {
    std::ofstream ofs(source_path, std::ios::out | std::ios::trunc);
    ICHECK(ofs.good()) << "MTCompile: cannot open temp source file "
                       << source_path;
    ofs << code;
    ofs.close();
    ICHECK(!ofs.fail()) << "MTCompile: failed to flush source file "
                        << source_path;
  }

  const char *compiler_env = std::getenv("TVM_MUSA_COMPILER");
  std::string compiler = compiler_env != nullptr ? compiler_env : "mcc";

  auto arch = target->GetAttr<ffi::String>("arch");
  TVM_FFI_CHECK(arch.has_value(), ValueError)
      << "MUSA target does not have arch attribute";

  std::vector<std::string> args;
  if (const char *template_path = std::getenv("TL_TEMPLATE_PATH")) {
    args.push_back("-I" + std::string(template_path));
  } else {
    auto repo_root = std::filesystem::path(__FILE__);
    for (int i = 0; i < 6; ++i) {
      repo_root = repo_root.parent_path();
    }
    args.push_back("-I" + (repo_root / "src").string());
  }
  args.push_back("--cuda-device-only");
  args.push_back("--cuda-gpu-arch=" + std::string(arch.value()));
  args.push_back("-std=c++17");
  // Match MUSA's Cython compiler path: the device shared-memory layout starts
  // at zero. Otherwise MCC can reserve a 4 KiB static prefix, preventing a
  // full-capacity dynamic shared-memory allocation.
  args.push_back("-mllvm");
  args.push_back("-mtgpu-alloc-shared-memory-from-zero=1");

  if (auto pass_ctx = tvm::transform::PassContext::Current();
      pass_ctx.defined() &&
      pass_ctx->GetConfig<Bool>(tl::kEnableFastMath, Bool(false)).value()) {
    args.push_back("-ffast-math");
  }

  if (const char *extra_env = std::getenv("TVM_MUSA_FLAGS")) {
    std::istringstream flags_stream(extra_env);
    std::string flag;
    while (flags_stream >> flag) {
      args.push_back(flag);
    }
  }

  args.push_back("-o");
  args.push_back(output_path);
  args.push_back(source_path);

  std::ostringstream cmd_builder;
  cmd_builder << compiler;
  for (const auto &arg : args) {
    cmd_builder << " " << arg;
  }

  if (auto run = ffi::Function::GetGlobal("tl.musa.run_compiler")) {
    ffi::Array<ffi::String> command{compiler};
    for (const auto &arg : args)
      command.push_back(arg);
    (*run)(command, code, target);
  } else {
    // Keep standalone C++ builds usable without the Python backend module.
    std::string err_msg;
    int ret_code = support::Execute(cmd_builder.str(), &err_msg);
    TVM_FFI_CHECK_EQ(ret_code, 0, RuntimeError)
        << "MTCompile failed (code " << ret_code << ")\n"
        << "Command: " << cmd_builder.str() << "\n"
        << err_msg;
  }

  std::string compiled;
  std::ifstream ifs(output_path, std::ios::binary);
  TVM_FFI_CHECK(ifs.good(), RuntimeError)
      << "MTCompile: cannot open output file " << output_path;
  compiled.assign(std::istreambuf_iterator<char>(ifs),
                  std::istreambuf_iterator<char>());
  return compiled;
}

ffi::Map<ffi::String, runtime::FunctionInfo>
ExtractMUSAFunctionInfo(const IRModule &mod) {
  auto info_map = ExtractFuncInfo(mod);
  for (const auto &[gvar, base_func] : mod->functions) {
    auto func = Downcast<PrimFunc>(base_func);
    auto symbol = func->GetAttr<ffi::String>(tvm::attr::kGlobalSymbol);
    if (!symbol) {
      continue;
    }
    auto info = info_map.at(symbol.value());
    auto types = info->arg_types;
    for (size_t i = 0; i < func->params.size(); ++i) {
      const auto *ptr = func->params[i]->type_annotation.as<PointerTypeNode>();
      const auto *prim = ptr ? ptr->element_type.as<PrimTypeNode>() : nullptr;
      if (ptr && ptr->storage_scope == "grid_constant" && prim &&
          prim->dtype.is_int() && prim->dtype.bits() == 32 &&
          (prim->dtype.lanes() == 2 || prim->dtype.lanes() == 3)) {
        types.Set(i, DLDataType{runtime::kDLGridConstant,
                                static_cast<uint8_t>(
                                    prim->dtype.lanes() == 2 ? 64 : 128),
                                1});
      }
      if (ptr && ptr->storage_scope == "grid_constant" && prim &&
          prim->dtype == tl::musa::RobustDescriptorType()) {
        // The common extractor recognizes tensor maps only. Reuse the
        // runtime's generic by-value reference ABI for this 128-bit blob;
        // otherwise the driver would receive the host pointer's bytes.
        types.Set(i, DLDataType{runtime::kDLGridConstant, 128, 1});
      }
    }
    info_map.Set(symbol.value(), runtime::FunctionInfo(info->name, types,
                                                       info->launch_param_tags,
                                                       info->arg_extra_tags));
  }
  return info_map;
}

ffi::Module BuildMUSA(IRModule mod, Target target, bool compile) {
  bool output_ssa = false;
  const bool enable_fma_contraction =
      tvm::transform::PassContext::Current()
          ->GetConfig<Bool>(kEnableFMAContraction, Bool(false))
          .value();
  CodeGenMUSA cg(enable_fma_contraction);
  cg.Init(output_ssa);

  ffi::Map<GlobalVar, PrimFunc> functions;
  for (auto [gvar, base_func] : mod->functions) {
    ICHECK(base_func->IsInstance<PrimFuncNode>())
        << "CodeGenMUSA: Can only take PrimFunc";
    auto prim_func = Downcast<PrimFunc>(base_func);
    auto calling_conv = prim_func->GetAttr<Integer>(
        tvm::attr::kCallingConv, Integer(tvm::CallingConv::kDefault));
    ICHECK(calling_conv == CallingConv::kDeviceKernelLaunch ||
           calling_conv == CallingConv::kDefault)
        << "CodeGenMUSA: expect calling_conv equals "
           "CallingConv::kDeviceKernelLaunch or "
           "CallingConv::kDefault";
    functions.Set(gvar, prim_func);
  }

  for (auto [gvar, prim_func] : functions) {
    cg.DeclareFunction(gvar, prim_func);
  }
  for (auto [gvar, prim_func] : functions) {
    cg.AddFunction(gvar, prim_func);
  }

  // MCC 5.3 defines __MUSA_ARCH__ only during device compilation and does
  // not supply __MUSA_ARCH_LIST__. Publish this compilation target for SDK
  // type/header selection in both phases, not for device execution dispatch.
  auto arch = target->GetAttr<ffi::String>("arch");
  ICHECK(arch.has_value());
  const int arch_value = std::stoi(std::string(arch.value()).substr(3)) * 10;
  std::string code = "#ifndef __MUSA_ARCH_LIST__\n#define __MUSA_ARCH_LIST__ " +
                     std::to_string(arch_value) + "\n#endif\n" + cg.Finish();
  if (auto f = ffi::Function::GetGlobal("tvm_callback_musa_postproc")) {
    code = (*f)(code, target).cast<std::string>();
  }

  if (!compile) {
    ffi::Array<ffi::String> names;
    for (const auto &[gvar, _] : functions) {
      names.push_back(gvar->name_hint);
    }
    return CSourceModuleCreate(code, "musa", names);
  }
  std::string mubin = MTCompile(code, target);
  ffi::Map<ffi::String, ffi::String> source_map;
  source_map.Set("musa", code);
  auto fcreate = ffi::Function::GetGlobal("ffi.Module.create.musa");
  TVM_FFI_CHECK(fcreate.has_value(), RuntimeError)
      << "ffi.Module.create.musa is not registered. Build TVM with "
         "USE_MUSA=ON.";
  return (*fcreate)(ffi::Bytes(mubin.data(), mubin.size()),
                    ffi::String("mubin"), ExtractMUSAFunctionInfo(mod),
                    std::move(source_map))
      .cast<ffi::Module>();
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("target.build.musa", [](IRModule mod, Target target) {
        return BuildMUSA(mod, target, true);
      })
      .def("target.build.musa_without_compile", [](IRModule mod, Target target) {
        return BuildMUSA(mod, target, false);
      });
}

TVM_REGISTER_PASS_CONFIG_OPTION("musa.kernels_output_dir", ffi::String);
TVM_REGISTER_PASS_CONFIG_OPTION(kEnableFMAContraction, Bool);

} // namespace codegen
} // namespace tvm
