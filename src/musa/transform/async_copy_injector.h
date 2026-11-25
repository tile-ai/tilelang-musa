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

// A per-thread scalar Copy may become a legal transfer only together with
// an enclosing vectorized loop, outside the individual TileOp's lowering.
inline constexpr const char *kExplicitMUSAScalarAsyncCopy =
    "tl.musa.explicit_scalar_async_copy";

// Legacy instruction selection leaves synchronization to the caller when
// thread-storage synchronization is disabled, unlike T.async_copy's commit.
inline constexpr const char *kForceMUSAAsyncCopy = "tl.musa.force_async_copy";

struct MUSAAsyncCopyOptions {
  bool explicit_markers_only{false};
  bool async_without_async_commit_wait{false};
  bool automatic_conversion{false};
  bool enable_auto_async_copy{true};
  bool disable_predicated_async_copy{true};
  bool lower_force_async_copy{false};
  bool disable_force_async_wait{false};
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
