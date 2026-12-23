#ifndef PYTORCHSIM_OPS_UNDER_H
#define PYTORCHSIM_OPS_UNDER_H

#include "mlir/IR/Operation.h"
#include "llvm/ADT/StringRef.h"

#include <map>
#include <optional>
#include <string>
#include <utility>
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

/// The scratchpad buffer a value views, through every ViewLikeOpInterface op: its global's name, or the value an op
/// allocates it as.
struct ScratchpadBuffer {
  std::string global;
  mlir::Value allocated;
};
std::optional<ScratchpadBuffer> scratchpadBufferOf(mlir::Value v);

/// Where an op stands in its function: its position in program order, and the first and last position of its life there,
/// every loop that holds it whole.
struct Place {
  int at, first, last;
};

/// The lives of a function's scratchpad globals.
struct ScratchpadLives {
  std::string untold;                                       ///< the first op whose buffer cannot be told, or empty
  std::map<std::string, std::pair<int, int>> lives;         ///< global -> the first and last position it is touched at
  std::vector<std::pair<mlir::Operation *, Place>> places;  ///< every op named in `asked`, in program order
  int ops = 0;                                              ///< how many ops there are, `func` counted
};

/// What `func`'s ops touch, one op at a time: a view, a get_global and an op that only bounds a buffer's life touch
/// nothing. `asked`: the names of the ops whose place is wanted.
ScratchpadLives scratchpadLives(mlir::Operation *func, const std::vector<std::string> &asked);

} // namespace pytorchsim

#endif
