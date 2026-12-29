// The tensors a kernel finds, or leaves, in the scratchpad (kernel_spec.Arg.memory): the attributes their function
// arguments carry from the frontend on, and the accesses of one.
#pragma once
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::gpu {

inline constexpr llvm::StringLiteral kMemoryAttr = "pytorchsim.memory";
inline constexpr llvm::StringLiteral kSizesAttr = "pytorchsim.sizes";
inline constexpr llvm::StringLiteral kStridesAttr = "pytorchsim.strides";
inline constexpr llvm::StringLiteral kScratchpadMemory = "scratchpad";

// The function argument an address is computed from, through sums and ops that only carry it; null where it is none.
inline BlockArgument argumentOf(Value ptr) {
  while (Operation *def = ptr.getDefiningOp()) {
    if (!isa<AddPtrOp, ConvertLayoutOp, SplatOp, BroadcastOp, ExpandDimsOp, ReshapeOp, TransOp>(def))
      return {};
    ptr = def->getOperand(0);
  }
  return cast<BlockArgument>(ptr);
}

// The scratchpad argument the load or store `op` accesses, null for any other op or argument.
inline BlockArgument scratchpadArgumentOf(Operation *op) {
  Value ptr;
  if (auto load = dyn_cast_or_null<LoadOp>(op))
    ptr = load.getPtr();
  else if (auto store = dyn_cast_or_null<StoreOp>(op))
    ptr = store.getPtr();
  if (!ptr)
    return {};
  BlockArgument arg = argumentOf(ptr);
  auto func = arg ? dyn_cast<FunctionOpInterface>(arg.getOwner()->getParentOp()) : FunctionOpInterface();
  auto memory = func ? func.getArgAttrOfType<StringAttr>(arg.getArgNumber(), kMemoryAttr) : StringAttr();
  return memory && memory.getValue() == kScratchpadMemory ? arg : BlockArgument();
}

}
