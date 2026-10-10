#include "musa/op/robust.h"

#include <tvm/tirx/op_attr_types.h>

namespace tvm {
namespace tl {
namespace musa {

const Op &make_robust_desc() {
  static const Op &op = Op::Get("tl.musa.make_robust_desc");
  return op;
}

const Op &robust_load() {
  static const Op &op = Op::Get("tl.musa.robust_load");
  return op;
}

const Op &cp_async_robust() {
  static const Op &op = Op::Get("tl.musa.cp_async_robust");
  return op;
}

} // namespace musa
} // namespace tl
} // namespace tvm

using namespace tvm;
using namespace tvm::tirx;

TVM_REGISTER_OP("tl.musa.make_robust_desc")
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kPure));

TVM_REGISTER_OP("tl.musa.robust_load")
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kReadState));

TVM_REGISTER_OP("tl.musa.cp_async_robust")
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));
