#ifndef PYTORCHSIM_CLEANBLOCK_H
#define PYTORCHSIM_CLEANBLOCK_H

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"

#include <functional>
#include <optional>
#include <vector>

namespace pytorchsim {

/// The buffers a value may be, each by a number: 0 is any that a function argument names.
struct Buffers {
  std::vector<int> numbers;
  bool global = false; ///< one of them is a global, which an argument may name too
};

/// What the form of an op without regions says of it (pytorchsimOpForms). A position is an operand's number, or a
/// result's behind all the operands.
struct OpFacts {
  bool value = false;                ///< it gives a value of its operands and touches nothing
  bool merges = false;               ///< a repeat of it is replaced by the first
  std::vector<int> reads;            ///< the buffers read, when to read them is all it does
  std::optional<std::vector<int>> writes = std::vector<int>(); ///< the buffers it may write; none: any
  bool writesArguments = false;      ///< and buffer 0
  int view = -1;                     ///< the buffer operand of a read or write of a run of elements, else -1
  int rank = 0;                      ///< the indices behind it
  bool whole = false;                ///< a write of every element of the run
  int popped = 0;                    ///< the registers of results it takes off queues of a unit
};

/// What a pass that cleans a block asks its caller.
struct CleanQuery {
  std::function<OpFacts(mlir::Operation *)> facts; ///< asked once a form
  std::function<Buffers(mlir::Value)> buffers;     ///< asked once a value
  /// The buffers an op with regions and the ops in it may write; none: any.
  std::function<std::optional<std::vector<int>>(mlir::Operation *)> writtenUnder;
  /// The queues, each by a number, an op with `popped` takes results off. A queue gives them in the order of its pops.
  std::function<std::vector<int>(mlir::Operation *)> queues;
};

/// Replaces each op of `block` that merges and repeats an earlier one (form, operands, what it reads not written
/// between) by it: the ops left with no use, for the caller to erase. An op made of scalars alone is not merged.
std::vector<mlir::Operation *> mergeRepeats(mlir::Block &block, const CleanQuery &query);

struct Forwarded {
  std::vector<mlir::Operation *> unused; ///< the reads replaced, for the caller to erase
  std::vector<int> buffers;              ///< the buffers with a run read or written since the last unknown write
};

/// Replaces each read in `block` of a run that a store before it wrote whole, with no write of those elements between,
/// by the value stored. Not where what reads it waits for a result that its queue gives more than `registers` registers
/// behind the last one the stored value waits for: the values stored in between would all be held until then, and be
/// spilled.
Forwarded forwardStores(mlir::Block &block, const CleanQuery &query, int registers);

} // namespace pytorchsim

#endif
