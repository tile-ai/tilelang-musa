/*!
 * \file musa/transform/lower_device_kernel_launch.cc
 * \brief Enable scalar-argument pruning during MUSA launch lowering.
 */
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>

namespace tvm {
namespace tl {
namespace transform {
tvm::transform::Pass LowerDeviceKernelLaunch(bool prune_unused_scalar_params);

TVM_FFI_STATIC_INIT_BLOCK() {
  ffi::reflection::GlobalDef().def(
      "tl.musa.transform.LowerDeviceKernelLaunch",
      []() { return LowerDeviceKernelLaunch(true); });
}
} // namespace transform
} // namespace tl
} // namespace tvm
