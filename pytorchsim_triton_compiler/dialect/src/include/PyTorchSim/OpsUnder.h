#ifndef PYTORCHSIM_OPS_UNDER_H
#define PYTORCHSIM_OPS_UNDER_H

#include "mlir/IR/Operation.h"
#include "llvm/ADT/StringRef.h"

#include <string>
#include <vector>

namespace pytorchsim {

/// The ops under `op`, not itself, in pre-order, that one of `patterns` matches: an op name, `<dialect>.*` or `*`, each
/// alone or followed by `[<attribute>]`, which the op must then have.
std::vector<mlir::Operation *> opsNamed(mlir::Operation *op, const std::vector<std::string> &patterns);

/// The name of every op under `op`, not itself, each once.
std::vector<std::string> opNames(mlir::Operation *op);

/// What opsThat asks of an op.
enum class OpKind {
  ViewLike,        ///< it is a ViewLikeOpInterface op
  BankView,        ///< it declares BankView
  RetypedView,     ///< it declares RetypedView
  TakesMemRef,     ///< an operand is a ranked memref
  TakesScratchpad, ///< an operand is a memref of the scratchpad's space
  BoundsScratchpad ///< it states it allocates a scratchpad result or frees a scratchpad operand
};

/// The ops under `op`, not itself, in pre-order, of kind `kind`.
std::vector<mlir::Operation *> opsThat(mlir::Operation *op, OpKind kind);

/// The ops under `op`, not itself, in pre-order, none of whose results is read, that hold no op in a region and whose
/// name is none of `keep`.
std::vector<mlir::Operation *> opsUnread(mlir::Operation *op, const std::vector<std::string> &keep);

/// Whether `op` only begins or ends buffers' lives: no region, and all it states of each memref it takes or makes is
/// an allocate, or all of it a free.
bool boundsLivesOnly(mlir::Operation *op);

/// Whether `op` touches a memref it is given and makes none: an operand is a ranked memref and no result is.
bool usesMemRef(mlir::Operation *op);

} // namespace pytorchsim

#endif
