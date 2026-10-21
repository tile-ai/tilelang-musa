#pragma once

#include <tvm/tirx/stmt.h>

namespace tvm {
namespace tl {

struct MUSAAsyncCopyInjectResult {
  tvm::tirx::Stmt stmt;
  bool injected_ptx_async_copy{false};
};

// Preserve an explicit MUSA instruction choice until the late auto pass.
inline constexpr const char *kDisableMUSAAutoAsyncCopy =
    "tl.musa.disable_auto_async_copy";

struct MUSAAsyncCopyOptions {
  bool async_without_async_commit_wait{false};
  bool automatic_conversion{false};
  bool enable_auto_async_copy{true};
  bool disable_predicated_async_copy{true};
};

MUSAAsyncCopyInjectResult
InjectMUSAAsyncCopy(const tvm::tirx::Stmt &body,
                    const MUSAAsyncCopyOptions &options);

/*! \\brief Inject MUSA async-copy lowering patterns into a statement. */
MUSAAsyncCopyInjectResult
InjectMUSAAsyncCopy(const tvm::tirx::Stmt &body,
                    bool async_without_async_commit_wait = false);

} // namespace tl
} // namespace tvm
