/* Lower robust copy reads and hoist host-evaluable MUSA bounds descriptors. */

#include <tvm/ffi/extra/structural_hash.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "musa/op/robust.h"
#include "musa/runtime.h"
#include "op/builtin.h"
#include "support/check.h"

TVM_REGISTER_PASS_CONFIG_OPTION("tl.disable_safe_robust_copy_predication",
                                tvm::Bool);

namespace tvm {
namespace tl {
namespace musa {

using namespace tirx;
using namespace ffi;

namespace {

class DescriptorExprChecker : public ExprVisitor {
public:
  explicit DescriptorExprChecker(
      const std::unordered_set<const VarNode *> &allowed_vars,
      bool allow_device_loads = false)
      : allowed_vars_(allowed_vars), allow_device_loads_(allow_device_loads) {}

  bool Check(const PrimExpr &expr) {
    VisitExpr(expr);
    return valid_;
  }

private:
  void VisitExpr_(const VarNode *op) final {
    valid_ &= allowed_vars_.count(op) != 0;
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    // Host descriptors must never read the contents of device memory. Device
    // descriptor checks may also see scalar alloc_var bindings as local
    // buffer loads; their data vars are admitted only after the binding has
    // been proven uniform by the surrounding mutator.
    bool allowed_scope = op->buffer.scope() == "global" ||
                         op->buffer.scope() == "local" ||
                         op->buffer.scope().find("local.") == 0;
    if (!allow_device_loads_ || !allowed_scope ||
        (op->buffer.scope() == "global" &&
         !allowed_vars_.count(op->buffer->data.get()))) {
      valid_ = false;
      return;
    }
    // A local alloc_var is a block-local scalar binding. Its data pointer is
    // not a value dependency; only the access indices can vary by thread.
    if (op->buffer.scope() == "local" ||
        op->buffer.scope().find("local.") == 0) {
      for (const PrimExpr &index : op->indices) {
        VisitExpr(index);
      }
      return;
    }
    ExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::address_of()) && op->args.size() == 1U) {
      const auto *load = op->args[0].as<BufferLoadNode>();
      // Forming an address is not a device-memory read. Preserve host
      // descriptors for parameter buffers; device-only aliases may also form
      // a uniform address, but must not escape into host initialization.
      if (!load || load->buffer.scope() != "global" ||
          (!allow_device_loads_ &&
           !allowed_vars_.count(load->buffer->data.get()))) {
        valid_ = false;
        return;
      }
      for (const PrimExpr &index : load->indices) {
        VisitExpr(index);
      }
      return;
    }
    if (op->op.same_as(builtin::if_then_else()) ||
        op->op.same_as(builtin::handle_add_byte_offset())) {
      ExprVisitor::VisitExpr_(op);
      return;
    }
    // Device intrinsics are not host-evaluable just because their arguments
    // happen to be host Vars.
    valid_ = false;
  }

  const std::unordered_set<const VarNode *> &allowed_vars_;
  bool allow_device_loads_;
  bool valid_{true};
};

PrimExpr MakeHostBasePointer(const PrimExpr &base) {
  const auto *call = base.as<CallNode>();
  if (!call || !call->op.same_as(builtin::address_of())) {
    return base;
  }
  const auto *load = call->args[0].as<BufferLoadNode>();
  ICHECK(load && load->indices.size() == 1U);
  PrimExpr byte_offset =
      Cast(DataType::Int(64), load->indices[0]) * load->buffer->dtype.bytes();
  // Avoid introducing half/bfloat16 device types into the C host stub.
  return Call(DataType::Handle(), builtin::handle_add_byte_offset(),
              {load->buffer->data, byte_offset});
}

class RobustCopyLowerer : public StmtExprMutator {
public:
  static PrimFunc Lower(PrimFunc func) {
    std::unordered_set<const VarNode *> host_vars;
    for (const Var &param : func->params) {
      host_vars.insert(param.get());
    }
    for (const auto &[param, buffer] : func->buffer_map) {
      host_vars.insert(buffer->data.get());
      auto collect = [&host_vars](const PrimExpr &expr) {
        UsesVar(expr, [&host_vars](const VarNode *var) {
          host_vars.insert(var);
          return false;
        });
      };
      for (const PrimExpr &shape : buffer->shape) {
        collect(shape);
      }
      for (const PrimExpr &stride : buffer->strides) {
        collect(stride);
      }
      collect(buffer->elem_offset);
    }

    RobustCopyLowerer lowerer(std::move(host_vars));
    Stmt body = lowerer.VisitStmt(func->body);
    Array<Stmt> prologue;
    Map<Var, Array<PrimExpr>> init_args;
    for (const auto &[call, var] : lowerer.descriptors_) {
      Call alloc = Call(DataType::Handle(), builtin::tvm_stack_alloca(),
                        {StringImm("tvm_ffi_any"), 1});
      Array<PrimExpr> args{StringImm(tvm_musa_robust_descriptor_create), var,
                           MakeHostBasePointer(call->args[0]), call->args[1]};
      prologue.push_back(Bind(var, alloc));
      prologue.push_back(
          Evaluate(Call(DataType::Handle(), builtin::tvm_call_packed(), args)));
      init_args.Set(var, args);
    }
    if (!prologue.empty()) {
      prologue.push_back(body);
      body = SeqStmt(prologue);
    }
    func.CopyOnWrite()->body = body;
    if (!init_args.empty()) {
      func = WithAttr(std::move(func), "robust_descriptor_args", init_args);
    }
    return func;
  }

private:
  explicit RobustCopyLowerer(std::unordered_set<const VarNode *> host_vars)
      : host_vars_(std::move(host_vars)), uniform_vars_(host_vars_) {}

  Stmt VisitStmt_(const ForNode *op) final {
    bool uniform = DescriptorExprChecker(uniform_vars_, true).Check(op->min) &&
                   DescriptorExprChecker(uniform_vars_, true).Check(op->extent);
    if (uniform) {
      uniform_vars_.insert(op->loop_var.get());
    }
    Stmt result = StmtExprMutator::VisitStmt_(op);
    uniform_vars_.erase(op->loop_var.get());
    return result;
  }

  Stmt VisitStmt_(const BindNode *op) final {
    if (DescriptorExprChecker(uniform_vars_, true).Check(op->value)) {
      uniform_vars_.insert(op->var.get());
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == "thread_extent") {
      const auto *axis = op->node.as<IterVarNode>();
      if (axis && axis->thread_tag.substr(0, 9) == "blockIdx.") {
        uniform_vars_.insert(axis->var.get());
        Stmt result = StmtExprMutator::VisitStmt_(op);
        uniform_vars_.erase(axis->var.get());
        return result;
      }
    }
    if (op->attr_key != kSourceRobustDesc) {
      return StmtExprMutator::VisitStmt_(op);
    }
    PrimExpr previous = source_desc_;
    const VarNode *previous_buffer = source_buffer_;
    source_desc_ = VisitExpr(op->value);
    source_buffer_ = op->node.as<VarNode>();
    ICHECK(source_buffer_);
    Stmt body = VisitStmt(op->body);
    source_desc_ = previous;
    source_buffer_ = previous_buffer;
    return body;
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(make_robust_desc())) {
      ICHECK_EQ(op->args.size(), 2U);
      Call call = GetRef<Call>(op);
      if (!DescriptorExprChecker(host_vars_).Check(call->args[0]) ||
          !DescriptorExprChecker(host_vars_).Check(call->args[1])) {
        ICHECK(
            DescriptorExprChecker(uniform_vars_, true).Check(call->args[0]) &&
            DescriptorExprChecker(uniform_vars_, true).Check(call->args[1]))
            << "MUSA robust descriptor base and size must be block-uniform; "
               "thread-dependent descriptor ranges are not supported";
        return call;
      }
      auto it = descriptor_map_.find(call);
      if (it != descriptor_map_.end()) {
        return it->second;
      }
      Var var("musa_robust_desc_" + std::to_string(descriptors_.size()),
              PointerType(PrimType(RobustDescriptorType()), "grid_constant"));
      descriptor_map_.emplace(call, var);
      descriptors_.push_back({call, var});
      return var;
    }
    if (source_desc_.defined() && op->op.same_as(tl::ptx_cp_async())) {
      // Delay the robust intrinsic until after vectorization: the common
      // vectorizer understands ordinary cp_async transfer widths, but not
      // this backend-specific opcode. Commit/wait have already been inserted.
      ICHECK(op->args.size() == 3U || op->args.size() == 4U);
      Array<PrimExpr> args{op->args[0], op->args[1], op->args[2], source_desc_};
      bool omit_predicate =
          tvm::transform::PassContext::Current()
              ->GetConfig<Bool>("tl.disable_safe_robust_copy_predication",
                                Bool(false))
              .value();
      if (op->args.size() == 4U && !omit_predicate) {
        args.push_back(op->args[3]);
      }
      return Call(op->dtype, cp_async_robust(), args);
    }
    if (op->op.same_as(builtin::address_of()) ||
        op->op.same_as(builtin::tvm_access_ptr())) {
      // A pointer-forming expression is not a source-memory read.
      return GetRef<Call>(op);
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    if (!source_desc_.defined() ||
        !op->buffer->data.same_as(GetRef<Var>(source_buffer_))) {
      return StmtExprMutator::VisitExpr_(op);
    }
    ICHECK_EQ(op->indices.size(), 1U);
    const PrimExpr &index = op->indices[0];
    const auto *ramp = index.as<RampNode>();
    if (!index.dtype().is_fixed_length_vector() ||
        (ramp && is_const_int(ramp->stride, 1))) {
      PrimExpr base = ramp ? ramp->base : index;
      return MakeLoad(op->buffer, base, op->dtype);
    }
    Array<PrimExpr> values;
    Array<Integer> lanes;
    for (int i = 0; i < index.dtype().lanes(); ++i) {
      PrimExpr lane_index = ramp ? ramp->base + ramp->stride * i
                                 : PrimExpr(Shuffle({index}, {Integer(i)}));
      values.push_back(
          MakeLoad(op->buffer, lane_index, op->dtype.element_of()));
      lanes.push_back(Integer(i));
    }
    return Shuffle(values, lanes);
  }

  PrimExpr MakeLoad(const Buffer &buffer, const PrimExpr &index,
                    DataType dtype) {
    ICHECK_GE(dtype.bits(), 8);
    // Use an access pointer, not address_of(BufferLoad): later LDG passes
    // must not mistake the pointer-forming load for an ordinary memory read.
    PrimExpr address = buffer.access_ptr(1, DataType::Handle(), 1, index);
    return Call(dtype, robust_load(), {address, source_desc_});
  }

  std::unordered_set<const VarNode *> host_vars_;
  std::unordered_set<const VarNode *> uniform_vars_;
  PrimExpr source_desc_;
  const VarNode *source_buffer_{nullptr};
  // Structurally identical Buffer declarations may still refer to distinct
  // allocations. Descriptor reuse must preserve the source pointer identity.
  std::unordered_map<Call, Var, StructuralHash, tirx::ExprDeepEqual>
      descriptor_map_;
  std::vector<std::pair<Call, Var>> descriptors_;
};

} // namespace

tvm::transform::Pass LowerRobustCopy() {
  auto pass = [](PrimFunc func, IRModule, tvm::transform::PassContext) {
    return RobustCopyLowerer::Lower(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(pass, 0, "tl.musa.LowerRobustCopy",
                                             {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  reflection::GlobalDef().def("tl.musa.transform.LowerRobustCopy",
                              LowerRobustCopy);
}

} // namespace musa
} // namespace tl
} // namespace tvm
