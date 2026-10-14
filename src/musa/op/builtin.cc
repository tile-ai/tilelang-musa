/*!
 * \file tl/musa/op/builtin.cc
 * \brief Register thin bindings to MUSA C functions and templates.
 */

#include <tvm/ir/op.h>
#include <tvm/tirx/op_attr_types.h>

using namespace tvm;
using namespace tvm::tirx;

// A fence affects memory ordering and must not be removed as a pure call.
TVM_REGISTER_OP("tl.musa.fence_sys")
    .set_num_inputs(0)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque))
    .set_attr<TGlobalSymbol>("TGlobalSymbol", "tl::fence_sys")
    .set_attr<TScriptPrinterName>("TScriptPrinterName", "fence_sys");
