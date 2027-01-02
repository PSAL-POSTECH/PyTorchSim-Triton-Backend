// A kernel's tensors (kernel_spec.Arg): the attributes their function arguments carry from the frontend on, the memory of
// one the scratchpad holds among them, and the accesses of such a one.
#pragma once
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "PyTorchSimExt/Utils/Utils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::gpu {

inline constexpr llvm::StringLiteral kMemoryAttr = "pytorchsim.memory";
inline constexpr llvm::StringLiteral kSizesAttr = "pytorchsim.sizes";
inline constexpr llvm::StringLiteral kStridesAttr = "pytorchsim.strides";
inline constexpr llvm::StringLiteral kReadersAttr = "pytorchsim.readers";
inline constexpr llvm::StringLiteral kAssignedAttr = "pytorchsim.assigned";
inline constexpr llvm::StringLiteral kLaneDimensionAttr = "pytorchsim.lane_dimension";
inline constexpr llvm::StringLiteral kScratchpadMemory = "scratchpad";

// Whether `op` is a cast of a pointer to one that steps by as many bytes, as a bool's i1 to i8.
inline bool isSameStepCast(Operation *op) {
  auto cast = dyn_cast<BitcastOp>(op);
  return cast && ptrCastElementRatio(cast) == 1;
}

// The function argument an address is computed from, through sums and ops that only carry it; null where it is none.
inline BlockArgument argumentOf(Value ptr) {
  while (Operation *def = ptr.getDefiningOp()) {
    if (!isSameStepCast(def) &&
        !isa<AddPtrOp, ConvertLayoutOp, SplatOp, BroadcastOp, ExpandDimsOp, ReshapeOp, TransOp>(def))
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
